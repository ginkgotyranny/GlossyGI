#pragma once
#include "Falcor.h"
#include <array>
#include <filesystem>
#include <string>
#include <vector>

/** Baked diffuse GI table: the host side of DiffuseCache.slang.

    A bake sums surface samples per cell and face of a voxel grid (on the GPU, BakeDiffuse.cs.slang);
    this class divides the sums, derives the coarser levels, removes the noise the sums can tell
    from detail, and packs everything that has enough samples into one open-addressing hash table.
    The table is stored in a file (".dgi") and uploaded as two buffers of 32-bit words.

    What a value is and how a lookup reads the table: DiffuseCache.slang.
*/
class DiffuseCache
{
public:
    static constexpr uint32_t kEmpty = 0xffffffffu;
    static constexpr uint32_t kMaxLevels = 4;
    /// A level's cells have this many times the edge of the level below.
    static constexpr uint32_t kLevelStep = 4;
    static constexpr uint32_t kMaxCellsPerAxis = 1024;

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
        uint32_t slotCount = 0;
        uint32_t maxProbes = 0;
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
    bool load(const std::filesystem::path& path, std::string& error);

    void upload(const Falcor::ref<Falcor::Device>& pDevice);
    /// Binds the table to a shader variable of type `DiffuseCache`.
    void bind(const Falcor::ShaderVar& var) const;

    bool ready() const { return mpKeys && mpValues; }
    const Info& info() const { return mInfo; }
    /// Bytes of the two buffers a lookup reads.
    uint64_t tableBytes() const { return uint64_t(mKeys.size() + mValues.size()) * sizeof(uint32_t); }
    std::string describe() const;

    /// The table's value at a surface point, as DiffuseCache::eval in the shader computes it
    /// (from the unquantized values while a bake is being finished, else from the stored ones).
    Falcor::float3 eval(Falcor::float3 posW, Falcor::float3 normal, uint32_t firstLevel = 0) const;

private:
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

    Info mInfo;

    // Bake state: the finest level's cells with their sums.
    std::vector<uint32_t> mAccumCell;
    std::vector<Accum> mAccum;
    uint64_t mSampleCount = 0;

    // The table. mFloatValues (three floats per face) exists only while a bake is being finished.
    std::vector<uint32_t> mKeys;
    std::vector<uint32_t> mValues;
    std::vector<float> mFloatValues;

    Falcor::ref<Falcor::Buffer> mpKeys;
    Falcor::ref<Falcor::Buffer> mpValues;
};
