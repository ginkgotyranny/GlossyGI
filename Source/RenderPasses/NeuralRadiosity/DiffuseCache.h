#pragma once
#include "Falcor.h"
#include <array>
#include <filesystem>
#include <string>
#include <vector>

/** Baked diffuse GI table: the host side of DiffuseCache.slang.

    A bake sums surface samples per cell and face of a voxel grid (on the GPU, BakeDiffuse.cs.slang);
    this class divides the sums, derives the coarser levels, removes the noise the sums can tell
    from detail, and packs everything that has enough samples into the table a lookup reads.
    The table is stored in a file (".dgi") and uploaded as two buffers of 32-bit words.

    What a value is and how a lookup reads the table: DiffuseCache.slang.

    The table's layout (file version 4; DiffuseCacheTable.slang reads it). Two arrays:

        index   top grids, one per level, dense, in bricks of 16^3 cells: level l has
                (kTopBricks >> 2l)^3 entries, the levels one after the other. An entry is the word
                offset of the brick's table, 0 = no brick.
                brick table: 64 words, one per sub-brick of 4^3 cells
                ((z >> 2 & 3) << 4 | (y >> 2 & 3) << 2 | (x >> 2 & 3)): the word offset of the
                sub-brick's record, 0 = none.
                sub-brick record: one word with the faces that have data (bits 0-5), then for each
                such face, ascending, three words: the index of its first value, and the 64-bit
                mask of its cells ((z & 3) << 4 | (y & 3) << 2 | (x & 3)), low word first.
        values  RGB9E5 words. The values of one face of one sub-brick are contiguous, in cell
                order; a cell's value is the face's first plus the number of mask bits below its own.

    Why this and not a hash table (versions 1-3: key = level and cell, six value slots per key, half
    full): on the phone's GPU a read costs ten times as much once the pages a pass touches add up to
    more than about 32 MB, and a hash spreads the reads of one frame over the whole table, which was
    84% empty besides (bathroom: 178 MB, a DiffuseLookup of 23 ms). Here the eight cells of a lookup
    lie in one or two sub-bricks, neighbouring pixels read the same lines, and the table is 13-41 MB
    (bathroom 23 MB, the same lookups in 1.6 ms). The values and what a lookup returns are the same
    to the bit. A version 3 file is still read and packed on load.
*/
class DiffuseCache
{
public:
    static constexpr uint32_t kEmpty = 0xffffffffu;
    static constexpr uint32_t kMaxLevels = 4;
    /// A level's cells have this many times the edge of the level below.
    static constexpr uint32_t kLevelStep = 4;
    static constexpr uint32_t kMaxCellsPerAxis = 1024;
    /// The index's bricks: 16^3 cells, so the finest level's top grid has kTopBricks^3 entries.
    static constexpr uint32_t kBrickCells = 16;
    static constexpr uint32_t kTopBricks = kMaxCellsPerAxis / kBrickCells;
    /// File versions load() reads; save() writes kFileVersion.
    static constexpr uint32_t kFileVersion = 4;

    /// The bake's sum table (BakeDiffuse.cs.slang): 32-bit words per face and slot, and what one unit of a sum is.
    static constexpr uint32_t kSumWordsPerFace = 10;
    static constexpr uint32_t kSumWordsPerSlot = 6 * kSumWordsPerFace;
    static constexpr double kSumUnit = 1.0 / 65536.0;
    /// A key of the sum table: the cell, and whether a rough surface has put a sample into it.
    static constexpr uint32_t kSumCellMask = 0x3fffffffu;
    static constexpr uint32_t kSumRoughCell = 0x40000000u;

    struct Info
    {
        Falcor::float3 origin = Falcor::float3(0.f);
        float cellSize = 0.f;
        uint32_t levelCount = 0;
        /// Words of the index and number of values (the two buffers a lookup reads).
        uint32_t indexWords = 0;
        uint32_t valueCount = 0;
        Falcor::float3 fallback = Falcor::float3(0.f);
        Falcor::float3 boundsMin = Falcor::float3(0.f);
        Falcor::float3 boundsMax = Falcor::float3(0.f);
        /// Samples and iterations of the last bake pass, the one the table is made from.
        uint64_t sampleCount = 0;
        uint32_t iterations = 0;
        float minWeight = 0.f;
        float denoise = 0.f;
        /// How the table was baked: grid resolution asked for, final-gather passes, seconds it took.
        uint32_t resolution = 0;
        uint32_t gatherPasses = 0;
        float bakeSeconds = 0.f;
        /// Cells per level that hold at least one value, and the values (faces) in them.
        std::array<uint32_t, kMaxLevels> cells = {};
        std::array<uint32_t, kMaxLevels> faces = {};
    };

    /// Starts a bake pass over the given bounds. The cell edge is raised where the bounds would
    /// otherwise span more than kMaxCellsPerAxis cells. The table of the pass before stays usable on the
    /// GPU for as long as something holds its buffers.
    void beginBake(const Falcor::AABB& bounds, float cellSize, uint32_t levelCount);
    /// Takes over the sums of one bake pass: `slotCount` keys and kSumWordsPerSlot words per slot.
    /// `glossyWeight` is what the pass let a sample on a glossy surface weigh (a rough one weighs 1).
    void setSums(const uint32_t* pKeys, const uint32_t* pSums, uint32_t slotCount, uint64_t sampleCount, float glossyWeight);
    /** Builds the table from the sums set.
        \param[in] minWeight A face needs this many samples (one that faces the axis counts 1) to be stored.
        \param[in] denoise How strictly a face's difference from the coarser level must stand out of the noise of its
            mean to be kept: the difference is scaled by 1 - denoise * variance / difference^2 (0 = keep every mean as it is).
    */
    void finishBake(float minWeight, float denoise, uint32_t iterations);
    /// Records how the finished table was baked (stored in the file, shown by describe()).
    void noteBake(uint32_t resolution, uint32_t gatherPasses, float seconds)
    {
        mInfo.resolution = resolution;
        mInfo.gatherPasses = gatherPasses;
        mInfo.bakeSeconds = seconds;
    }

    void save(const std::filesystem::path& path) const;
    /// Returns false, with the reason in `error`, when the file is missing or not a table.
    /// A file of version 3 (the hash table) is packed into the current layout as it is loaded.
    bool load(const std::filesystem::path& path, std::string& error);
    /// Version of the file the table was loaded from (0: baked in this run).
    uint32_t loadedVersion() const { return mLoadedVersion; }

    void upload(const Falcor::ref<Falcor::Device>& pDevice);
    /// Binds the table to a shader variable of type `DiffuseCache`.
    void bind(const Falcor::ShaderVar& var) const;

    bool ready() const { return mpIndex && mpValues; }
    const Info& info() const { return mInfo; }
    /// Bytes of the two buffers a lookup reads.
    uint64_t tableBytes() const { return uint64_t(mIndex.size() + mPacked.size()) * sizeof(uint32_t); }
    std::string describe() const;

private:
    /// The table's value at a surface point, as DiffuseCache::eval in the shader computes it, from the
    /// unquantized values of the hash table a bake is finished in (finishBake only).
    Falcor::float3 eval(Falcor::float3 posW, Falcor::float3 normal, uint32_t firstLevel = 0) const;

    struct Accum
    {
        double sum[6][3] = {};
        double weight[6] = {};
        /// The samples the weight stands for: the weight itself where a rough surface is in the cell,
        /// the weight over the glossy samples' weight where there is none.
        double count[6] = {};
        /// Weighted sum of the squared mean channel, for the variance of a face's samples.
        double square[6] = {};
    };

    static uint32_t hash(uint32_t key);
    static uint32_t makeKey(uint32_t level, uint32_t x, uint32_t y, uint32_t z) { return (level << 30) | (z << 20) | (y << 10) | x; }
    uint32_t find(uint32_t key) const;
    Falcor::float3 faceValue(uint32_t slot, uint32_t face, bool& valid) const;
    /// Word offset of a level's top grid in the index, and the words of all top grids.
    static uint32_t topOffset(uint32_t level);
    /// Builds the index and the packed values from the hash table (mKeys, mValues), which it then drops.
    void pack();

    Info mInfo;

    // Bake state: the finest level's cells with their sums.
    std::vector<uint32_t> mAccumCell;
    std::vector<Accum> mAccum;
    uint64_t mSampleCount = 0;

    // The hash table a bake is finished in, and a version 3 file is read into: per slot a key (level and
    // cell) and six values. mFloatValues (three floats per face) exists only while a bake is being finished.
    // pack() turns it into the table below.
    std::vector<uint32_t> mKeys;
    std::vector<uint32_t> mValues;
    std::vector<float> mFloatValues;
    uint32_t mSlotCount = 0;
    uint32_t mMaxProbes = 0;

    // The table a lookup reads.
    std::vector<uint32_t> mIndex;
    std::vector<uint32_t> mPacked;
    uint32_t mLoadedVersion = 0;

    Falcor::ref<Falcor::Buffer> mpIndex;
    Falcor::ref<Falcor::Buffer> mpValues;
};
