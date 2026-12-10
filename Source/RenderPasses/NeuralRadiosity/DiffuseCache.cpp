#include "DiffuseCache.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <unordered_map>

using namespace Falcor;

namespace
{
    /// Version 4: the brick layout (DiffuseCache.h). File: this header, then indexWords words of the index,
    /// then valueCount values (all little-endian 32-bit words).
    /// Version 3: faces are weighted with n^8 (2: n^2), which a lookup has to match; a hash table.
    /// File: this header with slotCount and maxProbes in place of indexWords and valueCount, then slotCount
    /// keys, then 6 * slotCount values. Still read: the values are the same, only their arrangement differs.
    const char kMagic[8] = {'N', 'C', 'R', 'D', 'G', 'I', '4', '\0'};
    const char kMagicHash[8] = {'N', 'C', 'R', 'D', 'G', 'I', '3', '\0'};

    struct FileHeader
    {
        char magic[8];
        uint32_t indexWords;    // version 3: slotCount
        uint32_t levelCount;
        uint32_t valueCount;    // version 3: maxProbes
        uint32_t iterations;
        float origin[3];
        float cellSize;
        float fallback[3];
        float minWeight;
        float boundsMin[3];
        float denoise;
        float boundsMax[3];
        uint32_t gatherPasses;
        uint64_t sampleCount;
        uint32_t cells[DiffuseCache::kMaxLevels];
        uint32_t faces[DiffuseCache::kMaxLevels];
        uint32_t resolution;
        float bakeSeconds;
    };

    /// Shared-exponent RGB, 9 bits per mantissa. Never returns DiffuseCache::kEmpty.
    uint32_t encodeRGB9E5(const float c[3])
    {
        const float kMax = 65408.f; // (511 / 512) * 2^16
        const float r = std::clamp(c[0], 0.f, kMax), g = std::clamp(c[1], 0.f, kMax), b = std::clamp(c[2], 0.f, kMax);
        const float maxC = std::max(r, std::max(g, b));
        if (!(maxC > 0.f)) return 0;
        int exponent = std::max(-16, int(std::floor(std::log2(maxC)))) + 1 + 15;
        float denom = std::exp2(float(exponent - 24));
        if (int(std::floor(maxC / denom + 0.5f)) == 512)
        {
            denom *= 2.f;
            ++exponent;
        }
        const uint32_t rs = uint32_t(std::floor(r / denom + 0.5f));
        const uint32_t gs = uint32_t(std::floor(g / denom + 0.5f));
        const uint32_t bs = uint32_t(std::floor(b / denom + 0.5f));
        const uint32_t v = (uint32_t(exponent) << 27) | (bs << 18) | (gs << 9) | rs;
        return v == DiffuseCache::kEmpty ? v - 1 : v;
    }

    void decodeRGB9E5(uint32_t v, float c[3])
    {
        const float scale = std::exp2(float(v >> 27) - 24.f);
        c[0] = float(v & 0x1ffu) * scale;
        c[1] = float((v >> 9) & 0x1ffu) * scale;
        c[2] = float((v >> 18) & 0x1ffu) * scale;
    }
}

uint32_t DiffuseCache::hash(uint32_t key)
{
    key *= 0x9e3779b1u;
    key ^= key >> 15;
    key *= 0x85ebca77u;
    key ^= key >> 13;
    return key;
}

uint32_t DiffuseCache::find(uint32_t key) const
{
    uint32_t slot = hash(key) % mSlotCount;
    for (uint32_t i = 0; i < mMaxProbes; ++i)
    {
        const uint32_t k = mKeys[slot];
        if (k == key) return slot;
        if (k == kEmpty) break;
        slot = slot + 1 == mSlotCount ? 0 : slot + 1;
    }
    return kEmpty;
}

uint32_t DiffuseCache::topOffset(uint32_t level)
{
    uint32_t offset = 0;
    for (uint32_t l = 0; l < level; ++l)
    {
        const uint32_t bricks = kTopBricks >> (2 * l);
        offset += bricks * bricks * bricks;
    }
    return offset;
}

void DiffuseCache::pack()
{
    static_assert(kLevelStep == 4 && kBrickCells == 16 && kTopBricks >> (2 * (kMaxLevels - 1)) >= 1, "the index's shifts assume these");

    // One entry per value, sorted the way the table stores them: level, brick (z, y, x), sub-brick, face, cell.
    struct Entry
    {
        uint64_t key;
        uint32_t value;
    };
    std::vector<Entry> entries;
    entries.reserve(mKeys.size() / 2 + mKeys.size() / 8);
    for (size_t slot = 0; slot < mKeys.size(); ++slot)
    {
        const uint32_t key = mKeys[slot];
        if (key == kEmpty) continue;
        const uint64_t level = key >> 30;
        const uint32_t x = key & 1023u, y = (key >> 10) & 1023u, z = (key >> 20) & 1023u;
        const uint64_t brick = ((z >> 4) << 12) | ((y >> 4) << 6) | (x >> 4);
        const uint64_t sub = (((z >> 2) & 3u) << 4) | (((y >> 2) & 3u) << 2) | ((x >> 2) & 3u);
        const uint64_t bit = ((z & 3u) << 4) | ((y & 3u) << 2) | (x & 3u);
        for (uint64_t face = 0; face < 6; ++face)
        {
            const uint32_t value = mValues[slot * 6 + face];
            if (value == kEmpty) continue;
            entries.push_back({(level << 33) | (brick << 15) | (sub << 9) | (face << 6) | bit, value});
        }
    }
    std::sort(entries.begin(), entries.end(), [](const Entry& a, const Entry& b) { return a.key < b.key; });

    const size_t count = entries.size();
    mPacked.resize(count);
    mIndex.assign(topOffset(kMaxLevels), 0u);
    for (size_t i = 0; i < count;)
    {
        // A brick: its table of 64 words, then the records of its sub-bricks.
        const uint64_t brickKey = entries[i].key >> 15;
        const uint32_t level = uint32_t(brickKey >> 18);
        const uint32_t bx = uint32_t(brickKey) & 63u, by = uint32_t(brickKey >> 6) & 63u, bz = uint32_t(brickKey >> 12) & 63u;
        const uint32_t bricks = kTopBricks >> (2 * level);
        const size_t brickOffset = mIndex.size();
        mIndex[topOffset(level) + (bz * bricks + by) * bricks + bx] = uint32_t(brickOffset);
        mIndex.resize(brickOffset + 64, 0u);
        while (i < count && (entries[i].key >> 15) == brickKey)
        {
            const uint64_t subKey = entries[i].key >> 9;
            const size_t record = mIndex.size();
            mIndex[brickOffset + (subKey & 63u)] = uint32_t(record);
            mIndex.push_back(0u);
            uint32_t faces = 0;
            while (i < count && (entries[i].key >> 9) == subKey)
            {
                const uint64_t faceKey = entries[i].key >> 6;
                faces |= 1u << (faceKey & 7u);
                const size_t first = i;
                uint64_t mask = 0;
                for (; i < count && (entries[i].key >> 6) == faceKey; ++i)
                {
                    mask |= uint64_t(1) << (entries[i].key & 63u);
                    mPacked[i] = entries[i].value;
                }
                mIndex.push_back(uint32_t(first));
                mIndex.push_back(uint32_t(mask));
                mIndex.push_back(uint32_t(mask >> 32));
            }
            mIndex[record] = faces;
        }
    }
    FALCOR_CHECK(mIndex.size() < (uint64_t(1) << 32) && count < (uint64_t(1) << 32), "DiffuseCache: the table is too large for 32-bit offsets");
    mInfo.indexWords = uint32_t(mIndex.size());
    mInfo.valueCount = uint32_t(count);

    mKeys.clear();
    mKeys.shrink_to_fit();
    mValues.clear();
    mValues.shrink_to_fit();
    mSlotCount = 0;
    mMaxProbes = 0;
}

void DiffuseCache::beginBake(const AABB& bounds, float cellSize, uint32_t levelCount)
{
    const float3 extent = bounds.extent();
    const float longest = std::max(extent.x, std::max(extent.y, extent.z));
    cellSize = std::max(cellSize, longest / float(kMaxCellsPerAxis));
    // Samples sit on the bounds' faces, so the grid starts one cell before the bounds where a key's ten bits
    // per axis leave room for it. At the full kMaxCellsPerAxis cells there is none: the bake clamps the cell of
    // a sample, and a sample on a face stays in the outermost cell.
    const float margin = std::clamp(0.5f * (float(kMaxCellsPerAxis) - longest / cellSize), 0.f, 1.f) * cellSize;

    mInfo = {};
    mInfo.cellSize = cellSize;
    mInfo.origin = bounds.minPoint - float3(margin);
    mInfo.levelCount = std::clamp(levelCount, 1u, kMaxLevels);
    mInfo.boundsMin = bounds.minPoint;
    mInfo.boundsMax = bounds.maxPoint;

    mAccumCell.clear();
    mAccum.clear();
    mSampleCount = 0;
    mKeys.clear();
    mValues.clear();
    mFloatValues.clear();
    mIndex.clear();
    mPacked.clear();
    mLoadedVersion = 0;
    mpIndex = nullptr;
    mpValues = nullptr;
}

void DiffuseCache::setSums(const uint32_t* pKeys, const uint32_t* pSums, uint32_t slotCount, uint64_t sampleCount, float glossyWeight)
{
    mAccumCell.clear();
    mAccum.clear();
    for (uint32_t slot = 0; slot < slotCount; ++slot)
    {
        if (pKeys[slot] == kEmpty) continue;
        const uint32_t* words = pSums + size_t(slot) * kSumWordsPerSlot;
        Accum acc;
        for (int face = 0; face < 6; ++face)
        {
            const uint32_t* w = words + face * kSumWordsPerFace;
            const auto sum = [&](int i) { return double(uint64_t(w[i * 2]) | (uint64_t(w[i * 2 + 1]) << 32)); };
            for (int c = 0; c < 3; ++c) acc.sum[face][c] = sum(c) * kSumUnit;
            acc.weight[face] = sum(3) * kSumUnit;
            acc.square[face] = sum(4) * kSumUnit;
            acc.count[face] = (pKeys[slot] & kSumRoughCell) ? acc.weight[face] : acc.weight[face] / double(glossyWeight);
        }
        mAccumCell.push_back(pKeys[slot] & kSumCellMask);
        mAccum.push_back(acc);
    }
    mSampleCount = sampleCount;
}

float3 DiffuseCache::faceValue(uint32_t slot, uint32_t face, bool& valid) const
{
    const size_t index = size_t(slot) * 6 + face;
    valid = mValues[index] != kEmpty;
    if (!valid) return float3(0.f);
    float c[3];
    if (!mFloatValues.empty()) std::memcpy(c, &mFloatValues[index * 3], sizeof(c));
    else decodeRGB9E5(mValues[index], c);
    return float3(c[0], c[1], c[2]);
}

float3 DiffuseCache::eval(float3 posW, float3 normal, uint32_t firstLevel) const
{
    // diffuseCacheFaceWeights in DiffuseCache.slang.
    float w[3] = {normal.x * normal.x, normal.y * normal.y, normal.z * normal.z};
    for (float& v : w) v = (v * v) * (v * v);
    const float weightSum = w[0] + w[1] + w[2];
    for (float& v : w) v /= weightSum;
    const uint32_t face[3] = {normal.x < 0.f ? 1u : 0u, normal.y < 0.f ? 3u : 2u, normal.z < 0.f ? 5u : 4u};
    const float p[3] = {posW.x - mInfo.origin.x, posW.y - mInfo.origin.y, posW.z - mInfo.origin.z};

    float3 result(0.f);
    float remaining = 1.f;
    float scale = 1.f / mInfo.cellSize;
    for (uint32_t level = 0; level < mInfo.levelCount; ++level, scale *= 1.f / float(kLevelStep))
    {
        if (level < firstLevel) continue;
        float base[3], f[3];
        for (int a = 0; a < 3; ++a)
        {
            const float c = p[a] * scale - 0.5f;
            base[a] = std::floor(c);
            f[a] = c - base[a];
        }

        float3 sum(0.f);
        float weight = 0.f;
        for (uint32_t corner = 0; corner < 8; ++corner)
        {
            const uint32_t o[3] = {corner & 1u, (corner >> 1) & 1u, corner >> 2};
            float wc = 1.f;
            bool inside = true;
            uint32_t cell[3];
            for (int a = 0; a < 3; ++a)
            {
                wc *= o[a] ? f[a] : 1.f - f[a];
                const float c = base[a] + float(o[a]);
                inside = inside && c >= 0.f && c <= float(kMaxCellsPerAxis - 1);
                cell[a] = uint32_t(std::max(c, 0.f));
            }
            if (wc <= 0.f || !inside) continue;
            const uint32_t slot = find(makeKey(level, cell[0], cell[1], cell[2]));
            if (slot == kEmpty) continue;
            for (int a = 0; a < 3; ++a)
            {
                if (w[a] < 1e-3f) continue;
                bool valid;
                const float3 v = faceValue(slot, face[a], valid);
                if (!valid) continue;
                sum += (wc * w[a]) * v;
                weight += wc * w[a];
            }
        }

        if (weight > 1e-4f)
        {
            const float a = std::clamp(weight * 2.f, 0.f, 1.f);
            result += (remaining * a / weight) * sum;
            remaining *= 1.f - a;
            if (remaining < 1e-3f) return result;
        }
    }
    return result + remaining * mInfo.fallback;
}

void DiffuseCache::finishBake(float minWeight, float denoise, uint32_t iterations)
{
    const uint32_t levelCount = mInfo.levelCount;
    mInfo.minWeight = minWeight;
    mInfo.denoise = denoise;
    mInfo.iterations = iterations;
    mInfo.sampleCount = mSampleCount;

    // Sums per level: a coarser cell holds the sums of the cells it covers.
    std::vector<std::vector<uint32_t>> cells(levelCount);
    std::vector<std::vector<Accum>> accums(levelCount);
    // For each cell its index in the level above.
    std::vector<std::vector<uint32_t>> parents(levelCount);
    cells[0] = std::move(mAccumCell);
    accums[0] = std::move(mAccum);
    mAccumCell.clear();
    mAccum.clear();
    for (uint32_t level = 1; level < levelCount; ++level)
    {
        std::unordered_map<uint32_t, uint32_t> index;
        index.reserve(cells[level - 1].size() / 4 + 16);
        parents[level - 1].resize(cells[level - 1].size());
        for (size_t i = 0; i < cells[level - 1].size(); ++i)
        {
            const uint32_t key = cells[level - 1][i];
            const uint32_t parent = makeKey(0, (key & 1023u) / kLevelStep, ((key >> 10) & 1023u) / kLevelStep, ((key >> 20) & 1023u) / kLevelStep);
            auto [it, inserted] = index.try_emplace(parent, uint32_t(cells[level].size()));
            if (inserted)
            {
                cells[level].push_back(parent);
                accums[level].emplace_back();
            }
            parents[level - 1][i] = it->second;
            Accum& dst = accums[level][it->second];
            const Accum& src = accums[level - 1][i];
            for (int face = 0; face < 6; ++face)
            {
                for (int c = 0; c < 3; ++c) dst.sum[face][c] += src.sum[face][c];
                dst.weight[face] += src.weight[face];
                dst.square[face] += src.square[face];
                dst.count[face] += src.count[face];
            }
        }
    }

    // Mean of everything, for lookups where no level has data.
    {
        double sum[3] = {}, weight = 0.0;
        for (const Accum& acc : accums[0])
        {
            for (int face = 0; face < 6; ++face)
            {
                for (int c = 0; c < 3; ++c) sum[c] += acc.sum[face][c];
                weight += acc.weight[face];
            }
        }
        mInfo.fallback = weight > 0.0 ? float3(float(sum[0] / weight), float(sum[1] / weight), float(sum[2] / weight)) : float3(0.f);
    }

    // The table's keys: every cell with at least one face that has enough samples.
    const auto stored = [&](const Accum& acc)
    {
        for (int face = 0; face < 6; ++face)
            if (acc.count[face] >= minWeight) return true;
        return false;
    };
    uint64_t entries = 0;
    for (uint32_t level = 0; level < levelCount; ++level)
        for (const Accum& acc : accums[level]) entries += stored(acc) ? 1 : 0;

    // A hash table to finish the bake in (eval below reads the coarser levels from it); pack() makes the
    // table a lookup reads from it. Half full: a lookup of a cell that is not there ends at the first empty slot.
    mSlotCount = uint32_t(std::max<uint64_t>(1024, entries * 2));
    mMaxProbes = 1;
    mKeys.assign(mSlotCount, kEmpty);
    mValues.assign(size_t(mSlotCount) * 6, kEmpty);
    mFloatValues.assign(size_t(mSlotCount) * 18, 0.f);
    for (uint32_t level = 0; level < levelCount; ++level)
    {
        for (size_t i = 0; i < cells[level].size(); ++i)
        {
            if (!stored(accums[level][i])) continue;
            const uint32_t key = (level << 30) | cells[level][i];
            uint32_t slot = hash(key) % mSlotCount;
            uint32_t probes = 1;
            while (mKeys[slot] != kEmpty)
            {
                slot = slot + 1 == mSlotCount ? 0 : slot + 1;
                ++probes;
            }
            mKeys[slot] = key;
            mMaxProbes = std::max(mMaxProbes, probes);
        }
    }

    // Values, from the coarsest level down. A face keeps what sets it apart from the level above
    // only as far as that difference stands out of the noise of its own mean: where the lighting
    // is smooth the finer levels repeat the coarser one, which many more samples have averaged,
    // and where it changes within a few cells they keep their own values.
    for (uint32_t l = levelCount; l-- > 0;)
    {
        const float levelCell = mInfo.cellSize * std::pow(float(kLevelStep), float(l));
        for (size_t i = 0; i < cells[l].size(); ++i)
        {
            const Accum& acc = accums[l][i];
            if (!stored(acc)) continue;
            const uint32_t cell = cells[l][i];
            const uint32_t slot = find((l << 30) | cell);
            FALCOR_ASSERT(slot != kEmpty);
            const float3 center = mInfo.origin +
                levelCell * float3(float(cell & 1023u) + 0.5f, float((cell >> 10) & 1023u) + 0.5f, float((cell >> 20) & 1023u) + 0.5f);
            for (uint32_t face = 0; face < 6; ++face)
            {
                const double weight = acc.weight[face];
                const double count = acc.count[face];
                if (count < minWeight) continue;
                float value[3];
                for (int c = 0; c < 3; ++c) value[c] = float(acc.sum[face][c] / weight);
                if (l + 1 < levelCount && denoise > 0.f)
                {
                    float3 axis(0.f);
                    axis[face / 2] = (face & 1u) ? -1.f : 1.f;
                    const float3 coarse = eval(center, axis, l + 1);
                    const double mean = (double(value[0]) + value[1] + value[2]) / 3.0;
                    const double coarseMean = (double(coarse[0]) + coarse[1] + coarse[2]) / 3.0;
                    // The samples' variance. A face with few samples cannot tell its own (eight samples that all
                    // found no light would call themselves exact, and stay as a black dot on a lit wall), so the
                    // variance of the cell above counts as kPriorWeight samples' worth of evidence.
                    const double kPriorWeight = 16.0;
                    double variance = std::max(acc.square[face] / weight - mean * mean, 0.0);
                    const Accum& parent = accums[l + 1][parents[l][i]];
                    if (parent.weight[face] > 0.0)
                    {
                        const double parentMean = (parent.sum[face][0] + parent.sum[face][1] + parent.sum[face][2]) / (3.0 * parent.weight[face]);
                        const double parentVariance = std::max(parent.square[face] / parent.weight[face] - parentMean * parentMean, 0.0);
                        variance = (count * variance + kPriorWeight * parentVariance) / (count + kPriorWeight);
                    }
                    // Variance of the weighted mean: at most the samples' variance over their number (a sample counts at most 1).
                    const double noise = variance / count;
                    const double difference = (mean - coarseMean) * (mean - coarseMean);
                    const float keep = difference > 0.0 ? float(std::clamp(1.0 - double(denoise) * noise / difference, 0.0, 1.0)) : 0.f;
                    for (int c = 0; c < 3; ++c) value[c] = coarse[c] + (value[c] - coarse[c]) * keep;
                }
                const size_t index = size_t(slot) * 6 + face;
                std::memcpy(&mFloatValues[index * 3], value, sizeof(value));
                mValues[index] = encodeRGB9E5(value);
                ++mInfo.faces[l];
            }
            ++mInfo.cells[l];
        }
    }
    mFloatValues.clear();
    mFloatValues.shrink_to_fit();
    pack();
}

void DiffuseCache::save(const std::filesystem::path& path) const
{
    FileHeader h = {};
    std::memcpy(h.magic, kMagic, sizeof(kMagic));
    FALCOR_CHECK(!mIndex.empty(), "DiffuseCache: nothing to save");
    h.indexWords = mInfo.indexWords;
    h.levelCount = mInfo.levelCount;
    h.valueCount = mInfo.valueCount;
    h.iterations = mInfo.iterations;
    h.cellSize = mInfo.cellSize;
    h.minWeight = mInfo.minWeight;
    h.denoise = mInfo.denoise;
    h.gatherPasses = mInfo.gatherPasses;
    h.sampleCount = mInfo.sampleCount;
    h.resolution = mInfo.resolution;
    h.bakeSeconds = mInfo.bakeSeconds;
    for (int a = 0; a < 3; ++a)
    {
        h.origin[a] = mInfo.origin[a];
        h.fallback[a] = mInfo.fallback[a];
        h.boundsMin[a] = mInfo.boundsMin[a];
        h.boundsMax[a] = mInfo.boundsMax[a];
    }
    for (uint32_t l = 0; l < kMaxLevels; ++l)
    {
        h.cells[l] = mInfo.cells[l];
        h.faces[l] = mInfo.faces[l];
    }

    if (path.has_parent_path()) std::filesystem::create_directories(path.parent_path());
    // Written under another name first: a bake that is interrupted leaves the old table in place.
    std::filesystem::path partial = path;
    partial += ".part";
    {
        std::ofstream file(partial, std::ios::binary | std::ios::trunc);
        if (!file) FALCOR_THROW("DiffuseCache: cannot write '{}'", partial.string());
        file.write(reinterpret_cast<const char*>(&h), sizeof(h));
        file.write(reinterpret_cast<const char*>(mIndex.data()), mIndex.size() * sizeof(uint32_t));
        file.write(reinterpret_cast<const char*>(mPacked.data()), mPacked.size() * sizeof(uint32_t));
        if (!file) FALCOR_THROW("DiffuseCache: writing '{}' failed", partial.string());
    }
    std::error_code ec;
    std::filesystem::remove(path, ec);
    std::filesystem::rename(partial, path);
}

bool DiffuseCache::load(const std::filesystem::path& path, std::string& error)
{
    std::ifstream file(path, std::ios::binary);
    if (!file)
    {
        error = "no such file";
        return false;
    }
    FileHeader h = {};
    file.read(reinterpret_cast<char*>(&h), sizeof(h));
    const bool hashFile = file && std::memcmp(h.magic, kMagicHash, sizeof(kMagicHash)) == 0;
    if (!file || (!hashFile && std::memcmp(h.magic, kMagic, sizeof(kMagic)) != 0))
    {
        error = "not a diffuse GI table of this version";
        return false;
    }
    if (h.indexWords == 0 || h.levelCount == 0 || h.levelCount > kMaxLevels || !(h.cellSize > 0.f) || (!hashFile && h.indexWords < topOffset(kMaxLevels)))
    {
        error = "damaged header";
        return false;
    }

    // Version 4: the index and the values. Version 3: keys and six values per slot.
    std::vector<uint32_t> first(h.indexWords), second(hashFile ? size_t(h.indexWords) * 6 : size_t(h.valueCount));
    file.read(reinterpret_cast<char*>(first.data()), first.size() * sizeof(uint32_t));
    file.read(reinterpret_cast<char*>(second.data()), second.size() * sizeof(uint32_t));
    if (!file)
    {
        error = "file is shorter than its header says";
        return false;
    }

    mInfo = {};
    mInfo.levelCount = h.levelCount;
    mInfo.iterations = h.iterations;
    mInfo.cellSize = h.cellSize;
    mInfo.minWeight = h.minWeight;
    mInfo.denoise = h.denoise;
    mInfo.gatherPasses = h.gatherPasses;
    mInfo.sampleCount = h.sampleCount;
    mInfo.resolution = h.resolution;
    mInfo.bakeSeconds = h.bakeSeconds;
    for (int a = 0; a < 3; ++a)
    {
        mInfo.origin[a] = h.origin[a];
        mInfo.fallback[a] = h.fallback[a];
        mInfo.boundsMin[a] = h.boundsMin[a];
        mInfo.boundsMax[a] = h.boundsMax[a];
    }
    for (uint32_t l = 0; l < kMaxLevels; ++l)
    {
        mInfo.cells[l] = h.cells[l];
        mInfo.faces[l] = h.faces[l];
    }
    mFloatValues.clear();
    mAccumCell.clear();
    mAccum.clear();
    mpIndex = nullptr;
    mpValues = nullptr;
    if (hashFile)
    {
        mKeys = std::move(first);
        mValues = std::move(second);
        mSlotCount = h.indexWords;
        mMaxProbes = h.valueCount;
        pack();
        mLoadedVersion = 3;
    }
    else
    {
        mKeys.clear();
        mValues.clear();
        mIndex = std::move(first);
        mPacked = std::move(second);
        mInfo.indexWords = h.indexWords;
        mInfo.valueCount = h.valueCount;
        mLoadedVersion = kFileVersion;
    }
    return true;
}

void DiffuseCache::upload(const ref<Device>& pDevice)
{
    FALCOR_CHECK(!mIndex.empty(), "DiffuseCache: nothing to upload");
    mpIndex = pDevice->createStructuredBuffer(
        sizeof(uint32_t), uint32_t(mIndex.size()), ResourceBindFlags::ShaderResource, MemoryType::DeviceLocal, mIndex.data(), false
    );
    mpIndex->setName("NeuralRadiosity.DiffuseCacheIndex");
    // A table without a value (nothing had enough samples) still needs a buffer to bind.
    const uint32_t noValue = kEmpty;
    mpValues = pDevice->createStructuredBuffer(
        sizeof(uint32_t), std::max<uint32_t>(1u, uint32_t(mPacked.size())), ResourceBindFlags::ShaderResource, MemoryType::DeviceLocal,
        mPacked.empty() ? &noValue : mPacked.data(), false
    );
    mpValues->setName("NeuralRadiosity.DiffuseCacheValues");
}

void DiffuseCache::bind(const ShaderVar& var) const
{
    var["origin"] = mInfo.origin;
    var["invCellSize"] = 1.f / mInfo.cellSize;
    var["levelCount"] = mInfo.levelCount;
    var["fallback"] = mInfo.fallback;
    var["index"] = mpIndex;
    var["values"] = mpValues;
}

std::string DiffuseCache::describe() const
{
    std::string levels;
    for (uint32_t l = 0; l < mInfo.levelCount; ++l)
    {
        levels += fmt::format(
            "{}cell {:.4f}: {} cells / {} values", l ? ", " : "", mInfo.cellSize * std::pow(float(kLevelStep), float(l)), mInfo.cells[l],
            mInfo.faces[l]
        );
    }
    return fmt::format(
        "resolution {}, {} samples in the last of {} passes, baked in {:.0f} s; {}; index {:.1f} MB + values {:.1f} MB{}; mean value ({:.4f}, "
        "{:.4f}, {:.4f})",
        mInfo.resolution, mInfo.sampleCount, mInfo.gatherPasses + 1, mInfo.bakeSeconds, levels, double(mIndex.size()) * 4.0 / (1024.0 * 1024.0),
        double(mPacked.size()) * 4.0 / (1024.0 * 1024.0), mLoadedVersion == 3 ? " (packed from a version 3 file)" : "", mInfo.fallback.x,
        mInfo.fallback.y, mInfo.fallback.z
    );
}
