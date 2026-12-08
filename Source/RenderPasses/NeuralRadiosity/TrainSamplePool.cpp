/** Training samples without rays (`trainSampling`): the glossy pixels of the frame's G-buffer plus a
    pool of glossy surface points baked offline and topped up from the screen. TrainSample.cs.slang
    says how a frame's batch is put together, BakeSamplePool.cs.slang how the pool is baked.
*/
#include "NeuralRadiosity.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <random>

namespace
{
const char kTrainSampleFile[] = "RenderPasses/NeuralRadiosity/TrainSample.cs.slang";
const char kBakeSamplePoolFile[] = "RenderPasses/NeuralRadiosity/BakeSamplePool.cs.slang";

/// The pool's file, "<scene file>.gsp": this header, then `count` records of kRecordWords words.
struct PoolHeader
{
    char magic[4];
    uint32_t version;
    uint32_t count;
    /// Geometry instances of the scene the records index into: a file of another scene is not used.
    uint32_t instanceCount;
};
const char kPoolMagic[4] = {'N', 'G', 'S', 'P'};
const uint32_t kPoolVersion = 1;
const uint32_t kRecordWords = 5;
const uint32_t kValidRecord = 1;

void say(const std::string& message)
{
    logInfo("{}", message);
    std::printf("%s\n", message.c_str());
    std::fflush(stdout);
}
} // namespace

bool NeuralRadiosity::poolSamplingWanted() const
{
    // Only where the specular network alone trains (the table shades the rough surfaces) and the
    // G-buffer is drawn: the diffuse network is asked all over the scene and needs its walks.
    return mTrainSampling != TrainSampling::Walk && mDiffuseBaked && !mDiffuseCacheTrainNetwork && mPrimaryRaster;
}

bool NeuralRadiosity::usePoolSampling() const
{
    return poolSamplingWanted() && mpTrainPoolBaked && mpTrainPoolSeen;
}

void NeuralRadiosity::prepareTrainPool(RenderContext* pRenderContext, const RenderData& renderData)
{
    std::filesystem::path path = mTrainPoolPath;
    if (path.empty())
    {
        path = mpScene->getPath();
        FALCOR_CHECK(!path.empty(), "NeuralRadiosity: the scene has no file to put the training sample pool next to; set 'trainPoolPath'");
        path += ".gsp";
    }

    const uint32_t instanceCount = mpScene->getGeometryInstanceCount();
    std::vector<uint32_t> records;
    std::string reason = "rebake requested";
    if (!mTrainPoolRebake)
    {
        reason = "no file";
        std::ifstream file(path, std::ios::binary);
        PoolHeader header = {};
        if (file && file.read(reinterpret_cast<char*>(&header), sizeof(header)))
        {
            if (std::memcmp(header.magic, kPoolMagic, 4) != 0 || header.version != kPoolVersion) reason = "not a pool file of this version";
            else if (header.instanceCount != instanceCount) reason = "baked for another scene";
            else
            {
                records.resize(size_t(header.count) * kRecordWords);
                if (!file.read(reinterpret_cast<char*>(records.data()), std::streamsize(records.size() * sizeof(uint32_t))))
                {
                    records.clear();
                    reason = "file too short";
                }
            }
        }
    }
    if (records.empty())
    {
        // The bake is a few dispatches of walks. With the viewpoints of the offline bake (bake_gi.bat)
        // the pool covers the camera's path; from here it covers what the walks reach from the camera.
        say(fmt::format("NeuralRadiosity: baking the training sample pool '{}' ({}) from {}", path.string(), reason,
            mDiffuseCacheViewpoints.empty() ? std::string("the camera only: bake_gi.bat <scene> --pool-only covers the camera's path")
                                            : fmt::format("{} viewpoints", mDiffuseCacheViewpoints.size())));
        bakeTrainPool(pRenderContext, renderData, records);
        mTrainPoolRebake = false;
        if (!records.empty())
        {
            PoolHeader header = {};
            std::memcpy(header.magic, kPoolMagic, 4);
            header.version = kPoolVersion;
            header.count = uint32_t(records.size() / kRecordWords);
            header.instanceCount = instanceCount;
            std::ofstream file(path, std::ios::binary);
            file.write(reinterpret_cast<const char*>(&header), sizeof(header));
            file.write(reinterpret_cast<const char*>(records.data()), std::streamsize(records.size() * sizeof(uint32_t)));
            if (!file) say(fmt::format("NeuralRadiosity: could not write '{}'", path.string()));
        }
    }

    mTrainPoolBakedCount = uint32_t(records.size() / kRecordWords);
    // A scene without a glossy surface in reach still gets its buffers: the screen fills the ring.
    if (records.empty()) records.assign(kRecordWords, 0u);
    mpTrainPoolBaked = mpDevice->createStructuredBuffer(
        sizeof(uint32_t), uint32_t(records.size()), ResourceBindFlags::ShaderResource, MemoryType::DeviceLocal, records.data(), false
    );
    mpTrainPoolBaked->setName("NeuralRadiosity.TrainPoolBaked");
    // A whole number of frames' writes, so that a frame's slots never wrap into the ones it reads.
    const uint32_t perFrame = std::max(mTrainSeenPerFrame, 1u);
    mTrainSeenCapacity = std::max(mTrainSeenCapacity, 2u * perFrame);
    mTrainSeenCapacity = (mTrainSeenCapacity + perFrame - 1) / perFrame * perFrame;
    mpTrainPoolSeen = mpDevice->createStructuredBuffer(
        sizeof(uint32_t), mTrainSeenCapacity * kRecordWords, ResourceBindFlags::ShaderResource | ResourceBindFlags::UnorderedAccess,
        MemoryType::DeviceLocal, nullptr, false
    );
    mpTrainPoolSeen->setName("NeuralRadiosity.TrainPoolSeen");
    pRenderContext->clearUAV(mpTrainPoolSeen->getUAV().get(), uint4(0));
    mTrainSeenFrames = 0;
    say(fmt::format("NeuralRadiosity: training samples from the screen and the pool '{}': {} baked records, a ring of {} for what the camera "
                    "sees ({} a frame); {} samples a frame, at most {} of them glossy pixels",
        path.string(), mTrainPoolBakedCount, mTrainSeenCapacity, mTrainSeenPerFrame, mBatchSize, trainScreenQuota()));
}

uint32_t NeuralRadiosity::trainScreenQuota() const
{
    return uint32_t(std::clamp(mTrainScreenShare, 0.f, 1.f) * float(mBatchSize) + 0.5f);
}

void NeuralRadiosity::bakeTrainPool(RenderContext* pRenderContext, const RenderData& renderData, std::vector<uint32_t>& records)
{
    const auto startTime = std::chrono::steady_clock::now();
    std::vector<float4> viewpoints;
    for (const float3& p : mDiffuseCacheViewpoints) viewpoints.push_back(float4(p, 1.f));
    if (viewpoints.empty()) viewpoints.push_back(float4(mpScene->getCamera()->getPosition(), 1.f));
    ref<Buffer> pViewpoints = mpDevice->createStructuredBuffer(
        sizeof(float4), uint32_t(viewpoints.size()), ResourceBindFlags::ShaderResource, MemoryType::DeviceLocal, viewpoints.data(), false
    );

    const uint32_t walks = 1u << 18;
    ref<Buffer> pRecords = mpDevice->createStructuredBuffer(
        sizeof(uint32_t), walks * kRecordWords, ResourceBindFlags::ShaderResource | ResourceBindFlags::UnorderedAccess, MemoryType::DeviceLocal,
        nullptr, false
    );

    ProgramDesc desc;
    desc.addShaderModules(mpScene->getShaderModules());
    desc.addTypeConformances(mpScene->getTypeConformances());
    desc.addShaderLibrary(kBakeSamplePoolFile).csEntry("main");
    DefineList defines;
    defines.add(mpScene->getSceneDefines());
    defines.add(mpSampleGenerator->getDefines());
    defines.add(getShaderDefines(renderData));
    ref<ComputePass> pPass = ComputePass::create(mpDevice, desc, defines, true);
    ShaderVar var = pPass->getRootVar();
    mpSampleGenerator->bindShaderData(var);
    mpScene->bindShaderDataForRaytracing(pRenderContext, var["gScene"]);
    var["viewpoints"] = pViewpoints;
    var["records"] = pRecords;
    var["gBakeSamplePool"]["walkCount"] = walks;
    var["gBakeSamplePool"]["viewpointCount"] = uint32_t(viewpoints.size());

    // Rounds of walks until there are enough glossy points, or it is plain that there are few to find.
    const uint32_t wanted = std::max(mTrainPoolSize, 1u);
    std::vector<uint32_t> found;
    uint32_t rounds = 0;
    for (; rounds < 32 && found.size() / kRecordWords < size_t(wanted) * 2; rounds++)
    {
        var["gBakeSamplePool"]["round"] = rounds;
        pPass->execute(pRenderContext, uint3(walks, 1, 1));
        pRenderContext->submit(true);
        const std::vector<uint32_t> words = pRenderContext->readBuffer<uint32_t>(pRecords.get());
        for (size_t i = 0; i + kRecordWords <= words.size(); i += kRecordWords)
        {
            if ((words[i + 4] & kValidRecord) != 0) found.insert(found.end(), words.begin() + i, words.begin() + i + kRecordWords);
        }
        if (rounds >= 3 && found.empty()) break;
    }

    // Any subset is as good as another: keep a random one of the wanted size.
    const size_t count = found.size() / kRecordWords;
    std::vector<uint32_t> order(count);
    for (size_t i = 0; i < count; i++) order[i] = uint32_t(i);
    std::mt19937 rng(20261207u);
    std::shuffle(order.begin(), order.end(), rng);
    const size_t kept = std::min(count, size_t(wanted));
    records.resize(kept * kRecordWords);
    for (size_t i = 0; i < kept; i++) std::memcpy(&records[i * kRecordWords], &found[size_t(order[i]) * kRecordWords], kRecordWords * sizeof(uint32_t));

    const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - startTime).count();
    say(fmt::format("NeuralRadiosity: training sample pool: {} of {} walks ended on a glossy surface ({:.1f}%) in {} rounds, {} records kept, {:.1f} s",
        count, uint64_t(walks) * rounds, rounds ? 100.0 * double(count) / (double(walks) * rounds) : 0.0, rounds, kept, seconds));
}

void NeuralRadiosity::trainSamplePass(RenderContext* pRenderContext, const RenderData& renderData)
{
    FALCOR_PROFILE(pRenderContext, "TrainSample");

    if (!mpTrainSample)
    {
        ProgramDesc desc;
        desc.addShaderModules(mpScene->getShaderModules());
        desc.addTypeConformances(mpScene->getTypeConformances());
        desc.addShaderLibrary(kTrainSampleFile).csEntry("main");
        DefineList defines;
        defines.add(mpScene->getSceneDefines());
        defines.add(mpSampleGenerator->getDefines());
        defines.add(getShaderDefines(renderData));
        mpTrainSample = ComputePass::create(mpDevice, desc, defines, true);
        mpSampleGenerator->bindShaderData(mpTrainSample->getRootVar());
    }

    // The ring: this frame writes mTrainSeenPerFrame slots from the cursor on, and reads the slots
    // written before, which the two ranges below keep apart (TrainSample.cs.slang).
    const uint64_t written = uint64_t(mTrainSeenFrames) * mTrainSeenPerFrame;
    const bool full = written >= mTrainSeenCapacity;
    const uint32_t cursor = uint32_t(written % mTrainSeenCapacity);
    const uint32_t seenCount = full ? mTrainSeenCapacity - mTrainSeenPerFrame : uint32_t(written);
    const uint32_t seenBase = full ? (cursor + mTrainSeenPerFrame) % mTrainSeenCapacity : 0u;

    ShaderVar var = mpTrainSample->getRootVar();
    const auto name = "gTrainSample";
    bindRayBatchData(var, mpTrainLHSBatch, name);
    var[name]["frameDim"] = mFrameDim;
    var[name]["screenQuota"] = trainScreenQuota();
    var[name]["bakedCount"] = mTrainPoolBakedCount;
    var[name]["seenCapacity"] = mTrainSeenCapacity;
    var[name]["seenCount"] = seenCount;
    var[name]["seenBase"] = seenBase;
    var[name]["seenCursor"] = cursor;
    var[name]["seenPerFrame"] = mTrainSeenPerFrame;
    var["gVBuffer"] = renderData.getTexture("vbuffer");
    var["gPos"] = renderData.getTexture("pos");
    var["gDir"] = renderData.getTexture("dir");
    var["gNormal"] = renderData.getTexture("normal");
    var["gAlbedo"] = renderData.getTexture("albedo");
    var["gRoughness"] = renderData.getTexture("roughness");
    var["screenSpecActive"] = mpRenderBatch->specActive;
    var["screenSpecIndex"] = mpRenderBatch->specIndex;
    var["screenCounts"] = mpRenderBatch->counts;
    var["poolBaked"] = mpTrainPoolBaked;
    var["poolSeen"] = mpTrainPoolSeen;
    mpScene->bindShaderData(var["gScene"]);

    executePass(pRenderContext, mpTrainSample, "TrainSample", uint3(mpTrainLHSBatch->size, 1, 1));
    ++mTrainSeenFrames;
}
