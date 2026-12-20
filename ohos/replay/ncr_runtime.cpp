// The NCR runtime (ncr_runtime.h). The frame is the bake's program; the network steps are done here:
//
// Inference of a batch, --networks tiles or npu:
//   GPU   EncodeInputs: grid lookups (EMA grids) into channel-planar tiles of 65,536 samples
//   NPU   the inference graph, tile by tile (CPU stand-in: CpuTileBackend)
//   GPU   DecodeOutputs: the outputs back as the rows the passes read
// A training step (a frame baked in a training mode has one):
//   GPU   EncodeInputs with the training grids, EncodeTargets          -> input and target tiles
//   NPU   the training graph, tile by tile                             -> dL/dw, dL/d(input)
//   GPU   ScatterGradients into the grids, GridOptimizer (Adam + EMA)  -> the grids' new weights
//   CPU   Adam + EMA for the two MLPs                                  -> the MLPs' new weights
// The prefix sums between the passes are a compute pass as well (shaders/PrefixSum).
//
// The G-buffer by rasterization (NeuralRadiosity's primaryRaster): the recorded frame holds two draws
// of raster programs where it used to hold the compute pass FirstSmoothPass: GBufferDepth (the depth
// pre-pass) and GBufferRaster (the G-buffer of the surfaces it found, depth test Equal). The runtime
// draws the bake's geometry with them (Bake::draw) into the G-buffer textures and a depth buffer of
// its own; GBufferFinish, a compute pass like the others, adds the sky, the view direction and the
// masks. What a draw wrote is only read afterwards: the Maleoon does not store a block of a render
// target again whose pixels the draw left as the draw before did (ohos/README.md).
//
// Diffuse GI from the baked table (diffuseGI = baked): the draw makes the G-buffer only, and the
// recorded call DiffuseLookup reads the table for the rough pixels from it. Falcor runs that call
// after the G-buffer; the runtime holds it back and gives it to the GPU when the host starts to wait
// for the NPU (the training step's gradients or the render batch's inference, whichever comes
// first), so the table is read while the networks run (State::deferredLookup; the setting
// parallelLookup = 0 runs it in the recorded place).
//
// Training samples from the screen and the pool (NeuralRadiosity's trainSampling, where the table
// shades the rough surfaces): the recorded frame has the call TrainSample where it had RandomSmooth,
// and the G-buffer's steps before it. The pool's baked part is an input of the bake. The ring the pass
// fills from the screen (named trainPool.seen) starts empty and is kept; the runtime counts the frames
// it was written in and sets the pass's ring uniforms from the count, as NeuralRadiosity::trainSamplePass
// does (State::prepare, poolSeenFrames). A frame that only trains still draws the G-buffer the samples come from.
//
// The cluster-reuse render path (NeuralRadiosity::clusterReuse) adds two host steps to the program:
//   readcounts  the host waits for the GPU and reads the specular count the next passes are sized by
//   saveprev    this frame's G-buffer and specular mask become the next frame's "previous" copies
//   clearstats  the ray budget's counters are cleared before ConeTraceScreen
// and the calls of its three passes alternate between the two history buffers from frame to frame.
// What the pass counts on the CPU for them (ClusterClock) is counted here and set in their uniforms.
//
// Since the stage4-ver5 snapshot the render batch passes the networks in windows (NeuralRadiosity::
// render): the recorded frame marks the loop with the host steps "windows <capacity>" and "endwindows",
// and the runtime runs the loop itself for each frame's counts with the calls recorded in between as
// templates (CompactPass from the second window on, ClusterSpatialReuse, inference, ResolvePass). On
// the Vulkan backend, which bakes, the online training step is recorded inside the first window
// ("train lhs" before the first render inference), and FirstSmoothPass with the render prefix sums in
// the middle of the training part; so a step belongs to the training part when it works on the lhs or
// rhs batch, and to the render part otherwise. The render batch's rows and the RHS batch's share one
// input and one output buffer (RayBatchBuffer::IOLayout).
#include "ncr_runtime.h"

#include "replay_bake.h"
#include "replay_nn.h"
#include "replay_nnrt.h"
#include "replay_own.h"

#include <fstream>
#include <map>
#include <set>

namespace replay
{
void writeFile(const std::string& path, const void* data, size_t size)
{
    std::ofstream f(path, std::ios::binary);
    f.write(static_cast<const char*>(data), (std::streamsize)size);
    if (!f.good()) fail("cannot write " + path);
}

void TrainSchedule::advance(uint32_t events)
{
    if (!enabled)
    {
        learningRate = lrHot;
        emaDecay = emaHot;
        return;
    }
    // NeuralRadiosity::updateTrainSchedule, line by line.
    float target = 0.0f;
    if ((events & kEventCamera) != 0)
    {
        target = cameraHeat;
        if ((events & (kEventEdit | kEventLight | kEventObject)) != 0) target = std::max(target, sceneHeat);
    }
    else
    {
        if ((events & kEventEdit) != 0) target = std::max(target, sceneHeat);
        if ((events & kEventLight) != 0) target = std::max(target, lightMotionHeat);
        if ((events & kEventObject) != 0) target = std::max(target, objectMotionHeat);
    }
    // Only a target above the heat raises it and sets the hold, so a hold counts down while the
    // same events repeat.
    if (target > heat)
    {
        heat = target;
        holdLeft = std::max(holdLeft, holdFrames);
    }
    else if (holdLeft > 0)
    {
        holdLeft--;
    }
    else
    {
        const float k = std::exp(-1.0f / std::max(coolFrames, 1.0f));
        heat = target + (heat - target) * k;
    }
    const float h = std::clamp(heat, 0.0f, 1.0f);
    learningRate = lrCold * std::pow(lrHot / lrCold, h);
    const float oneMinusDecay = (1.0f - emaCold) * std::pow((1.0f - emaHot) / (1.0f - emaCold), h);
    emaDecay = 1.0f - oneMinusDecay;
}

void TrainSchedule::reset()
{
    heat = 1.0f;
    holdLeft = initialHotFrames;
}

void ClusterClock::advance(bool geometryMoved, bool viewChanged, bool historyValid)
{
    // A sudden geometry edit is checked with the previous direction before its reference is replaced;
    // continuous motion still advances the windows.
    visibilityFrameAdvanced = !geometryMoved || geometryMovedPrevious;
    if (visibilityFrameAdvanced) ++visibilityFrame;
    // A short history can still carry the same isolated hit on the first still frame.
    viewJustStopped = !viewChanged && previousViewChanged && historyValid;
    previousViewChanged = viewChanged;
    if (viewChanged) motionFarWeightFrames = motionFarWeightFadeFrames + 1;
    else if (motionFarWeightFrames) --motionFarWeightFrames;
    if (!historyValid || viewChanged) frequencyFrames = 0;
    else if (geometryMoved) frequencyFrames = 200;
    else if (frequencyFrames) --frequencyFrames;
    geometryMovedPrevious = geometryMoved;
}

uint32_t ClusterClock::frequencySurveyFrame() const
{
    return checkFrequency && frequencyFrames >= 188 && frequencyFrames < 200 ? 200u - frequencyFrames : 0u;
}

float ClusterClock::motionFarWeightStrength() const
{
    return limitMotionFarWeight ? (float)std::min(motionFarWeightFrames, motionFarWeightFadeFrames) / (float)motionFarWeightFadeFrames : 0.0f;
}

namespace
{
/// Exclusive scan in place (Falcor's PrefixSum); returns the total.
uint32_t prefixSum(uint32_t* data, uint32_t count)
{
    // The buffer is memory shared with the GPU, slow to walk element by element: work on a copy.
    std::vector<uint32_t> local(data, data + count);
    uint32_t sum = 0;
    for (uint32_t i = 0; i < count; i++)
    {
        const uint32_t value = local[i];
        local[i] = sum;
        sum += value;
    }
    std::memcpy(data, local.data(), (size_t)count * sizeof(uint32_t));
    return sum;
}

/// The weight of every sample of a training batch in the target tiles. The training graph divides the
/// loss by the samples of a tile (the caller rescales to the batch), so a batch much smaller than a
/// tile would get gradients smaller than tiny-cuda-nn's by up to the tile size, down where the NPU's
/// fp16 loses them. Such a batch's samples weigh the largest power of two up to tile / samples
/// instead (exact in fp16), which brings the graph's gradients to within a factor of two of
/// tiny-cuda-nn's; 1 for a batch of half a tile or more.
float sampleWeight(uint32_t samples, uint32_t tile)
{
    float weight = 1.0f;
    while (samples > 0 && 2.0 * weight * samples <= tile) weight *= 2.0f;
    return weight;
}

uint32_t log2Exact(uint32_t value)
{
    uint32_t shift = 0;
    while ((1u << shift) < value) shift++;
    if ((1u << shift) != value) fail(format("%u is not a power of two", value));
    return shift;
}

bool fileExists(const std::string& path)
{
    std::ifstream f(path, std::ios::binary);
    return (bool)f;
}

/// NeuralRadiosity.cpp: how many specular samples ConeTrace and SpecPrimary are dispatched for when
/// this frame's count is still on the GPU. The previous frame's count plus headroom.
uint32_t specDispatchItems(uint32_t previousSpecCount, uint32_t batchSize)
{
    return std::min(batchSize, std::max(8192u, previousSpecCount + previousSpecCount / 8));
}

// Push constants of the runtime's own passes (ohos/replay/shaders).
struct EncodePush { uint32_t count, rowBase, tileShift, first; };
struct DecodePush { uint32_t count, rowBase; };
struct TargetPush { uint32_t count, rowBase, tileShift, slots; float weight; };
struct ScatterPush { uint32_t count, tileShift; float gradScale; };
struct OptimizerPush { uint32_t count; float learningRate, gradToFloat, emaDecay, emaDebiasOld, emaDebiasNew; };
struct PrefixPush { uint32_t count, stage, countIndex; };
struct DisplayPush { uint32_t width, height, bgra; };
constexpr uint32_t kPrefixBlock = 256;   // elements per block in shaders/PrefixSum

/// A ray batch (render, lhs, rhs) as the host sees it.
struct Batch
{
    std::string role;
    uint32_t size = 0;
    bool needDiff = false, needSpec = false;
    /// RayBatchBuffer::IOLayout. 0: own buffers for the diffuse and the specular rows. 1 (the render
    /// batch): one input and one output buffer, the specular rows of a window first, its diffuse rows
    /// after the padded specular rows. 2 (the RHS batch, diffuse only): its rows at the start of the
    /// render batch's buffers, which are free while the RHS is inferred and resolved.
    uint32_t ioLayout = 0;
    uint32_t ioChunks = 1;   // the render batch is processed in windows of size / ioChunks rows
    // The compacted counts as the host last read them (Falcor: at its sync with CUDA before an
    // inference or a training step). Until then they are the previous frame's.
    uint32_t diffSize = 0, specSize = 0;

    uint32_t ioCapacity() const { return size == 0 ? 0 : 1 + (size - 1) / std::max(ioChunks, 1u); }
    /// Where the diffuse rows start behind `specRows` specular rows (RayBatchBuffer::diffOutputOffset /
    /// diffInputOffset), each in rows of its own kind.
    uint32_t diffOutputOffset(uint32_t specRows) const { return ioLayout == 1 ? padUp(specRows, cfg::kBatchAlign) : 0; }
    uint32_t diffInputOffset(uint32_t specRows) const
    {
        if (ioLayout != 1) return 0;
        const uint64_t specBytes = (uint64_t)diffOutputOffset(specRows) * cfg::kSpecInputDim * 2;
        const uint32_t diffRowBytes = cfg::kDiffInputDim * 2;
        return (uint32_t)((specBytes + diffRowBytes - 1) / diffRowBytes);
    }
};

/// A window of the render batch (NeuralRadiosity::RenderIOWindow): rows of the compacted specular and
/// diffuse lists.
struct Window
{
    uint32_t specBegin = 0, specCount = 0, diffBegin = 0, diffCount = 0;
};

/// What one batch needs to send its samples through the networks as tiles.
struct TilePath
{
    Buffer specX, diffX, specY, diffY;
    OwnPass encodeSpec, encodeDiff, decodeSpec, decodeDiff;
};

/// A hash grid on the GPU. Inference reads `inference` (the fp16 EMA); the rest exists when the
/// replayed frame trains.
struct Grid
{
    uint32_t elements = 0;
    uint32_t steps = 0;   // optimizer steps taken
    Buffer inference, training, master, firstMoment, secondMoment, entrySteps, gradient;
    OwnPass optimizer;
};

/// What one batch needs to train one network on it.
struct TrainNet
{
    Buffer x, target, gradient;          // tiles: inputs, targets, dL/d(input)
    OwnPass encode, targets, scatter;
    std::vector<float> weightGradient;   // dL/dw of the batch
};
struct TrainPath { TrainNet diff, spec; };

/// The prefix sum of one mask of one batch on the GPU.
struct PrefixPath
{
    Buffer blockSums;
    OwnPass pass;
};

/// The host's time to set a call's uniforms and record it, for the timeline's CPU lane (replay_timeline.h).
struct RecordTime
{
    const std::string& pass;
    int64_t start = Timeline::now();
    ~RecordTime()
    {
        if (Timeline* t = recording()) t->host(Timeline::kCpu, "record", pass, start, Timeline::now());
    }
};
}  // namespace

struct Runtime::State
{
    Device& dev;
    RuntimeOptions options;
    Bake bake;
    Checkpoint checkpoint;
    Mlp diffNet, specNet;
    CpuNetworks cpuNetworks;
    std::unique_ptr<NetworkBackend> backend;
    std::map<std::string, Batch> batches;
    Grid primGrid, clsGrid;
    std::map<std::string, TilePath> tilePaths;
    std::map<std::string, TrainPath> trainPaths;
    std::map<std::string, PrefixPath> prefixPaths;
    std::map<std::string, OwnPass> secondDecodes;   // by output role: DecodeOutputs bound to the buffer's second instance
    VkDescriptorPool ownPool = VK_NULL_HANDLE;
    bool useTiles = true, training = false, sharedTiles = false, useSchedule = false;
    uint32_t trainShift = 0, inferShift = 0;
    TrainSchedule schedule;
    uint32_t frame = 0, trainSteps = 0;
    uint32_t outputTexture = 0;

    // What can change between frames (ncr_runtime.h).
    Settings settings;
    bool hasPostFilter = false, hasLights = false, hasRenderPath = false;
    bool hasTrainPart = false;        // the recorded frame has steps of the training part (isTrainStep)
    // The bake was made with diffuseGI = baked: rough surfaces take their radiance from the table its
    // shaders read (NeuralRadiosity's DiffuseCache), and DiffNet is neither queried nor trained.
    bool diffuseBaked = false;
    // The table's lookup for the rough pixels of the rasterized G-buffer (the recorded call
    // DiffuseLookup) reads the G-buffer and the table and writes the colour of rough pixels; the
    // networks' side reads and writes none of that until ResolvePass. So it need not run where Falcor,
    // with one GPU for everything, recorded it: the frame holds it back (this pointer) and gives it to
    // the GPU when the host is about to wait for the NPU (lookupBeside), which is time the GPU had
    // nothing to do in. If no network runs in the frame it is dispatched before ResolvePass (lookupNow).
    Call* deferredLookup = nullptr;
    // Training samples from the screen and the pool (the call TrainSample): the ring's size, what a frame
    // writes, the frames written so far, and the step of the call: the render steps before it are the
    // G-buffer the samples are taken from, which a frame that only trains needs too.
    bool poolSampling = false;
    uint32_t poolSeenCapacity = 0, poolSeenPerFrame = 0, poolSeenFrames = 0;
    size_t poolSampleStep = 0;
    // The render batch in windows (the recorded frame has the host step "windows"): the calls its loop is run with.
    bool windowed = false;
    Call* windowCompact = nullptr;    // CompactPass: the recorded first call, used for every window
    Call* windowSpatial = nullptr;    // ClusterSpatialReuse
    Call* windowResolve = nullptr;    // ResolvePass
    bool startFixedOnStop = false;    // ClusterReproject::startFixedOnStop may be raised (the pass's switches allow it)
    double animationTime = 0.0;       // within one loop of the track
    uint32_t sample = 0;              // the track sample the scene is at
    bool reapplySample = false;       // the track must write the scene again (the camera returns to its path)
    float bounds[6] = {};             // the scene bounds of that sample
    CameraPose setPose;               // the caller's camera, used while the camera does not follow the track
    bool poseSet = false;
    CameraPose appliedPose;           // the pose the scene's block holds while the caller's camera is in use
    bool poseApplied = false;
    uint32_t pendingEvents = 0;       // seen since the training schedule last advanced
    uint32_t lastEvents = 0;
    uint32_t glossyPixels = 0;        // the render batch's specular rows, as last read

    // The cluster-reuse render path's state across frames (NeuralRadiosity::clusterReuse).
    bool clusterReuse = false;         // the bake's render path is that one
    uint32_t clusterRuns = 0;          // frames its passes ran in
    bool clusterAlternate = false;     // this frame's calls bind the history pairs swapped against the baked frame
    bool clusterHistoryValid = false;  // a frame has written the history since it was last cleared (mClusterHistoryValid)
    bool clearClusterHistory = false;  // Runtime::clearHistory: before the next frame
    Bake::CameraHistory lastCamera;    // the camera of the last frame: the next frame's "previous" matrices
    bool haveLastCamera = false;
    ClusterClock clusterClock;         // what the pass counts on the CPU for its passes
    bool geometryMoved = false;        // the animation moved geometry for this frame (IScene::UpdateFlags::GeometryMoved)
    bool objectsMovedPrevious = false; // the track moved objects in the last frame
    bool hasRecovery = false, hasStats = false;   // the bake has the recovery countdown pair / the ray budget's counters

    // Calls are recorded into one command buffer until a host step needs their results.
    VkCommandBuffer cb = VK_NULL_HANDLE;
    std::map<std::string, VkCommandBuffer> groupCbs;   // one per group of passes, kept across frames
    bool keepCb = false;                               // the current one is kept, not freed at the submit
    std::string pendingNames;
    // Groups the GPU was given without a wait (flushAsync), until settle(); and the batches whose counts
    // are written by commands that are recorded but not yet run (the host must flush before it reads them).
    struct AsyncGroup
    {
        std::string names;
        Device::Pending pending;
        uint64_t serial = 0;
    };
    std::vector<AsyncGroup> asyncGroups;   // in submit order
    uint64_t asyncSerial = 0;
    // One training step's work per network, from trainPrepare (which encodes the inputs) to trainRun.
    struct TrainJob
    {
        bool spec;
        uint32_t size, tiles, rows;   // samples, tiles of the training graph, samples the loss is normalised by
        float weight;                 // of every sample in the target tiles (sampleWeight)
        TrainNet* net;
        Mlp* mlp;
        uint32_t inputBase, targetBase;
    };
    std::vector<TrainJob> trainJobs;
    Batch* trainJobsBatch = nullptr;
    // Settings::trainBesideCluster: the recorded step ("readcounts render") after which the training step's
    // inputs can be encoded (SIZE_MAX: the recorded frame does not allow it), its batch, and, within a
    // frame, that this was done (the frame's training step then only runs the rest) and in which group.
    size_t earlyTrainStep = SIZE_MAX;
    std::string earlyTrainBatch;
    bool trainEarly = false;
    uint64_t trainInputsSerial = 0;
    std::set<std::string> countsPending;
    // Batches taken as empty without reading their counts, checked when the group that writes the counts is
    // done: its serial, 0 while it is still being recorded.
    std::vector<std::pair<Batch*, uint64_t>> emptyBatchChecks;
    // Settings::frameOverlap: the passes that read the scene's data (which the start of a frame writes), whether
    // the group being recorded has one of them, the calls recorded in it, and what the last frame left on the
    // GPU for this one to run beside: `carried`, with the calls whose uniform blocks must not be written yet.
    std::set<std::string> scenePasses;
    bool groupReadsScene = false;
    std::set<const Call*> groupCalls, carriedCalls;
    bool carried = false;
    uint64_t carriedSerial = 0;
    // Settings::earlyNextFrame. A frame's start (startFrame: the scene, the clocks) and its first passes, up
    // to the first step that needs the host (earlyEnd), can run inside the frame before it (startNext):
    // `nextStarted` then, with the step to go on from, the group those passes were submitted in, and the
    // lookup they held back. `recFrame` is the frame the calls being recorded belong to (frame, or frame + 1
    // inside startNext), `trainPart` / `renderPart` its mode. The G-buffer the two frames would share has a
    // second instance (Bake::makeTwins): a frame uses the one of its parity.
    uint32_t recFrame = 0;
    bool trainPart = false, renderPart = false;
    bool nextStarted = false, nextTrainPart = false, nextRenderPart = false;
    size_t resumeIndex = 0;
    uint64_t earlySerial = 0;
    Call* earlyLookup = nullptr;
    bool recordingEarly = false;
    const std::function<double()>* nextInput = nullptr;   // the caller's, for the frame being run
    bool leaveTailNow = false, lastWindowNow = false;
    uint64_t lastSceneSerial = 0;        // the last group not waited for that reads the scene
    bool twinsMade = false, twinsRefused = false;
    bool outputTwin = false;             // the last finished frame's picture is in the second instance
    std::vector<std::pair<std::string, double>> timings;   // of the frame being replayed
    double lastFrameMs = 0.0;

    static constexpr VkBufferUsageFlags kStorage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;

    State(Device& device, const std::string& bakeDir, const std::string& model, const RuntimeOptions& opts)
        : dev(device), options(opts), bake(device, bakeDir), cpuNetworks(checkpoint, diffNet, specNet)
    {
        const auto start = std::chrono::steady_clock::now();
        bake.load();
        std::printf("bake %ux%u (Falcor frame %u) loaded in %.0f ms\n", bake.width, bake.height, bake.frameCount, msSince(start));
        diffuseBaked = bake.value("diffuseGI.baked", 0) != 0;
        poolSampling = bake.value("trainPool.active", 0) != 0;
        if (poolSampling)
        {
            poolSeenCapacity = (uint32_t)bake.value("trainPool.seenCapacity", 0);
            poolSeenPerFrame = (uint32_t)bake.value("trainPool.seenPerFrame", 0);
            if (poolSeenCapacity == 0 || !bake.hasBuffer("trainPool.seen")) fail("the bake's training sample pool has no ring (trainPool.seen)");
            for (size_t i = 0; i < bake.program.size(); i++)
                if (bake.program[i].isCall && bake.calls.at(bake.program[i].step).pass == "TrainSample") poolSampleStep = i;
            std::printf("training samples: %u a frame from the screen (at most %u glossy pixels) and the pool (%u baked points, a ring of %u "
                        "filled from the screen), no ray to find them\n",
                        (uint32_t)bake.value("lhs.size", 0), (uint32_t)bake.value("trainPool.screenQuota", 0),
                        (uint32_t)bake.value("trainPool.bakedCount", 0), poolSeenCapacity);
        }
        outputTexture = bake.textureBoundAs("gColor");

        // The model: the bake's own state, or a checkpoint loaded the way Falcor loads one.
        if (model == "bake")
        {
            checkpoint.load(bakeDir + "/before.ckpt");
            const std::string working = bakeDir + "/before_working.bin";
            if (fileExists(working))
            {
                checkpoint.loadWorking(working);
                std::printf("model: the bake's (before.ckpt, training copies from before_working.bin)\n");
            }
            else
            {
                std::printf("model: the bake's before.ckpt (the bake has no before_working.bin: training copies rebuilt from the masters)\n");
            }
        }
        else
        {
            checkpoint.load(model);
            // The NPU graphs and the bake belong to one network size: a checkpoint of another does not fit them.
            if (fileExists(bakeDir + "/before.ckpt"))
            {
                Checkpoint baked;
                baked.load(bakeDir + "/before.ckpt");
                if (std::memcmp(baked.counts, checkpoint.counts, sizeof(baked.counts)) != 0)
                    fail(format("%s has another network size than the bake (SpecNet %u hidden layers, the bake %u; DiffNet %u, the bake %u)",
                                model.c_str(), mlpHiddenLayers(cfg::kSpecInputDim, checkpoint.counts[3]), mlpHiddenLayers(cfg::kSpecInputDim, baked.counts[3]),
                                mlpHiddenLayers(cfg::kDiffInputDim, checkpoint.counts[2]), mlpHiddenLayers(cfg::kDiffInputDim, baked.counts[2])));
            }
            std::printf("model: %s (training copies rebuilt from the masters, as Falcor loads a checkpoint)\n", model.c_str());
        }
        diffNet.init(false, checkpoint.diffMaster, checkpoint.diffEma, checkpoint.diffWorking);
        specNet.init(true, checkpoint.specMaster, checkpoint.specEma, checkpoint.specWorking);
        std::printf("MLPs: DiffNet %u hidden layers (%zu weights), SpecNet %u hidden layers (%zu weights)\n", diffNet.hiddenLayers,
                    diffNet.master.size(), specNet.hiddenLayers, specNet.master.size());

        for (const char* role : {"render", "lhs", "rhs"})
        {
            const std::string prefix = std::string(role) + ".";
            if (bake.values.count(prefix + "size") == 0) continue;
            Batch b;
            b.role = role;
            b.size = (uint32_t)bake.value(prefix + "size");
            b.needDiff = bake.value(prefix + "needDiff") != 0;
            b.needSpec = bake.value(prefix + "needSpec") != 0;
            // Bakes before the stage4-ver5 snapshot only say whether the render batch shares its buffers.
            b.ioLayout = (uint32_t)bake.value(prefix + "ioLayout", bake.value(prefix + "sharedIO") != 0 ? 1 : 0);
            b.ioChunks = std::max(1u, (uint32_t)bake.value(prefix + "ioChunks", 1));
            // Diffuse GI from the baked table: the passes give no row to the diffuse network (readCounts checks it).
            if (diffuseBaked) b.needDiff = false;
            batches[role] = b;
        }
        if (diffuseBaked)
            std::printf("diffuse GI: the baked table (%.1f MB, cell %.4f), read for the rough pixels and by SampleRHS; the diffuse network gets no rows\n",
                        bake.value("diffuseGI.tableBytes", 0) / (1024.0 * 1024.0), bake.value("diffuseGI.cellSize", 0));

        const std::string& networks = options.networks;
        if (networks != "tiles" && networks != "npu" && networks != "rows") fail("unknown networks mode " + networks);
        useTiles = networks != "rows";
        bool recordedTraining = false;
        for (const Step& step : bake.program) recordedTraining = recordedTraining || (!step.isCall && step.host[0] == "train");
        if (recordedTraining && !useTiles) std::printf("note: networks rows does not train; the recorded training step is skipped\n");
        training = recordedTraining && useTiles && !options.noTrain;
        trainShift = log2Exact(options.trainTile);
        inferShift = log2Exact(cfg::kTile);
        setUpSchedule();
        setUpSettings();
        clusterReuse = bake.hasBuffer("cluster.history0");
        if (clusterReuse) std::printf("render path: cluster reuse (per-pixel cluster history, carried from frame to frame)\n");
        hasRecovery = bake.hasBuffer("cluster.vcdRecovery0") && bake.hasBuffer("cluster.vcdRecovery1");
        hasStats = bake.hasBuffer("cluster.farValidationStats");
        if (clusterReuse)
        {
            ClusterClock& k = clusterClock;
            k.visibilityFrame = (uint32_t)bake.value("cluster.visibilityFrame", 0);
            k.geometryMovedPrevious = bake.value("cluster.geometryMovedPrevious", 0) != 0;
            k.frequencyFrames = (uint32_t)bake.value("cluster.frequencyFrames", 0);
            k.checkFrequency = bake.value("cluster.checkFrequency", 1) != 0;
            k.motionFarWeightFrames = (uint32_t)bake.value("cluster.motionFarWeightFrames", 0);
            k.motionFarWeightFadeFrames = std::max(1u, (uint32_t)bake.value("cluster.motionFarWeightFadeFrames", 4));
            k.limitMotionFarWeight = bake.value("cluster.limitMotionFarWeight", 1) != 0;
            k.previousViewChanged = bake.value("cluster.previousViewChanged", 0) != 0;
            startFixedOnStop = bake.value("cluster.startFixedOnStop", 0) != 0;
            objectsMovedPrevious = k.geometryMovedPrevious;
            if (bake.hasBuffer("cluster.motionDepths"))
                std::printf("render path: a fixed-direction depth bank of %.1f MB, kept across frames (the Rolling modes)\n",
                            (double)bake.buffer("cluster.motionDepths").size / 1e6);
        }

        ownPool = makeOwnPool(dev, 64, 320);
        for (const auto& [name, p] : bake.passes)
            if (p.raster && p.targetCount)
                std::printf("G-buffer: rasterized (%s: %zu geometry instances into %u targets), no ray per pixel\n", name.c_str(), bake.geometry.size(), p.targetCount);
            else if (p.raster)
                std::printf("G-buffer: depth pre-pass (%s)\n", name.c_str());
        sharedTiles = networks == "npu" && !options.copyTiles && dev.sharedMemory;
        if (useTiles)
        {
            createGrid(primGrid, "primary grid", checkpoint.primGrid, checkpoint.primGridMaster, checkpoint.primGridWorking);
            createGrid(clsGrid, "cluster grid", checkpoint.clsGrid, checkpoint.clsGridMaster, checkpoint.clsGridWorking);
            if (networks == "npu")
            {
#ifdef __OHOS__
                backend = std::make_unique<NnrtBackend>(diffNet, specNet, options.modelDir);
#else
                fail("networks npu needs the OpenHarmony build");
#endif
            }
            else
            {
                backend = std::make_unique<CpuTileBackend>(cpuNetworks);
            }
        }
        std::printf("networks: %s%s\n", useTiles ? backend->name() : "CPU (float32) on the sample rows, lookups included",
                    networks != "npu" ? "" : sharedTiles ? ", tiles shared with the GPU" : ", tiles copied");
        if (training)
        {
            if (useSchedule)
                std::printf("training: tiles of %u samples, Falcor's schedule (heat %.3f, hold %u; learning rate %g, EMA decay %g in the baked frame)\n",
                            options.trainTile, schedule.heat, schedule.holdLeft, schedule.learningRate, schedule.emaDecay);
            else
                std::printf("training: tiles of %u samples, learning rate %g, EMA decay %g\n", options.trainTile, schedule.learningRate,
                            schedule.emaDecay);
        }
    }

    ~State()
    {
        vkDeviceWaitIdle(dev.device);
        backend.reset();   // its tensors lie over the tile buffers
        for (auto& [role, t] : tilePaths)
        {
            for (Buffer* b : {&t.specX, &t.diffX, &t.specY, &t.diffY}) dev.destroy(*b);
            for (OwnPass* p : {&t.encodeSpec, &t.encodeDiff, &t.decodeSpec, &t.decodeDiff}) p->destroy(dev);
        }
        for (auto& [role, t] : trainPaths)
        {
            for (TrainNet* n : {&t.diff, &t.spec})
            {
                for (Buffer* b : {&n->x, &n->target, &n->gradient}) dev.destroy(*b);
                for (OwnPass* p : {&n->encode, &n->targets, &n->scatter}) p->destroy(dev);
            }
        }
        for (auto& [key, p] : secondDecodes) p.destroy(dev);
        for (auto& [key, p] : prefixPaths)
        {
            dev.destroy(p.blockSums);
            p.pass.destroy(dev);
        }
        for (Grid* g : {&primGrid, &clsGrid})
        {
            for (Buffer* b : {&g->inference, &g->training, &g->master, &g->firstMoment, &g->secondMoment, &g->entrySteps, &g->gradient}) dev.destroy(*b);
            g->optimizer.destroy(dev);
        }
        if (ownPool) vkDestroyDescriptorPool(dev.device, ownPool, nullptr);
    }

    /// A member of a call's own uniform blocks (not the scene's), or null.
    void* passMember(Call& call, const std::string& member, uint32_t size)
    {
        for (auto& [block, members] : bake.passes.at(call.pass).uniforms)
        {
            if (block.rfind("gScene", 0) == 0) continue;
            if (void* at = bake.uniform(call, block, member, size)) return at;
        }
        return nullptr;
    }

    template <typename T> void setMember(Call& call, const char* member, const T& value)
    {
        if (void* at = passMember(call, member, sizeof(T))) std::memcpy(at, &value, sizeof(T));
    }

    uint32_t memberOr(Call& call, const char* member, uint32_t fallback)
    {
        void* at = passMember(call, member, sizeof(uint32_t));
        if (at) std::memcpy(&fallback, at, sizeof(uint32_t));
        return fallback;
    }

    /// A step of the frame's training part: it works on the training batches. The rest is the render
    /// part. (On the Vulkan backend the two interleave: FirstSmoothPass and the render prefix sums are
    /// recorded before the RHS inference, the training step inside the render's first window.)
    bool isTrainStep(const Step& step) const
    {
        if (step.isCall)
        {
            const std::string& batch = bake.calls.at(step.step).batch;
            return batch == "lhs" || batch == "rhs";
        }
        return step.host.size() > 1 && (step.host[1] == "lhs" || step.host[1] == "rhs");
    }

    /// The settings as they were in the baked frame, read from what Falcor set there.
    void setUpSettings()
    {
        bool inWindows = false;
        for (size_t i = 0; i < bake.program.size(); i++)
        {
            const Step& step = bake.program[i];
            if (isTrainStep(step)) hasTrainPart = true;
            else hasRenderPath = true;
            if (!step.isCall)
            {
                if (step.host[0] == "windows") windowed = inWindows = true;
                else if (step.host[0] == "endwindows") inWindows = false;
                continue;
            }
            Call& call = bake.calls.at(step.step);
            if (call.pass == "CompactPass" && !windowCompact) windowCompact = &call;
            if (inWindows && call.pass == "ClusterSpatialReuse") windowSpatial = &call;
            if (inWindows && call.pass == "ResolvePass") windowResolve = &call;
            if (call.pass == "SampleRHS")
            {
                settings.useNEE = memberOr(call, "useNEE", 1) != 0;
                settings.rhsGlossyBounces = memberOr(call, "maxGlossyBounces", settings.rhsGlossyBounces);
                hasLights = memberOr(call, "useEmissiveLights", 0) != 0 || memberOr(call, "useAnalyticLights", 0) != 0;
            }
            else if (call.pass == "RandomSmooth")
            {
                settings.diffTrainOnGlossy = memberOr(call, "diffTrainOnGlossy", 0) != 0;
            }
            else if (call.pass == "SpecPrimary" || call.pass == "ClusterSpatialReuse")
            {
                settings.mirrorAlbedo = memberOr(call, "enableMirrorAlbedo", 1) != 0;
                settings.envColorEncoding = memberOr(call, "envColorEncoding", settings.envColorEncoding);
            }
            else if (call.pass == "PostFXAAPass")
            {
                hasPostFilter = true;
                settings.fxaa = memberOr(call, "enableFXAA", 1) != 0;
            }
        }
        if (windowed && (!windowCompact || !windowResolve)) fail("the bake's render windows lack a CompactPass or ResolvePass call");
        // Settings::frameOverlap: the passes that bind anything of the scene (its block, buffers, textures, the
        // acceleration structure), and every raster pass.
        for (const auto& [name, pass] : bake.passes)
        {
            bool reads = pass.raster;
            for (const Binding& b : pass.bindings) reads = reads || b.name.rfind("gScene", 0) == 0;
            if (reads) scenePasses.insert(name);
        }
        // Settings::trainBesideCluster needs a recorded frame in which the training batch is complete when
        // the render counts are read: every step of the training part before "readcounts render", and the
        // training step itself after it.
        {
            size_t readRender = SIZE_MAX, trainAt = SIZE_MAX, lastTrainPart = 0;
            for (size_t i = 0; i < bake.program.size(); i++)
            {
                const Step& step = bake.program[i];
                if (!step.isCall && step.host[0] == "readcounts" && step.host.at(1) == "render" && readRender == SIZE_MAX) readRender = i;
                if (!step.isCall && step.host[0] == "train")
                {
                    if (trainAt != SIZE_MAX) trainAt = SIZE_MAX - 1;   // more than one training step: not this layout
                    else { trainAt = i; earlyTrainBatch = step.host.at(1); }
                }
                else if (isTrainStep(step)) lastTrainPart = i;
            }
            if (readRender != SIZE_MAX && trainAt < SIZE_MAX - 1 && lastTrainPart < readRender && readRender < trainAt) earlyTrainStep = readRender;
        }
        settings.postFilter = hasPostFilter;
        settings.mode = !hasRenderPath ? RenderMode::Train : hasTrainPart ? RenderMode::OnlineTrain : RenderMode::Render;
        settings.animate = settings.cameraAnimated = bake.track.samples > 0;
        if (bake.track.samples > 0) bake.track.bounds(0, bounds);
    }

    /// The scene for the frame that is about to run: the animation's sample for the time, the
    /// camera, and from both the events the training schedule grades. The GPU is idle here.
    void updateScene(double seconds)
    {
        const auto start = std::chrono::steady_clock::now();
        const int64_t hostStart = Timeline::now();
        uint32_t events = 0;
        bool moved = false;
        const Track& track = bake.track;
        if (track.samples > 0)
        {
            uint32_t passed = 0;   // samples the animation went through since the last frame
            if (settings.animate && seconds > 0.0)
            {
                animationTime = std::fmod(animationTime + seconds * (double)settings.timeScale, track.loopSeconds);
                if (animationTime < 0.0) animationTime += track.loopSeconds;
            }
            const uint32_t target = std::min((uint32_t)(animationTime * track.rate), track.samples - 1);
            if (target != sample || reapplySample)
            {
                passed = target >= sample ? target - sample : target + track.samples - sample;
                // Falcor raises the events of an animation in every frame it plays: those of the
                // samples this frame skipped are part of what changed since the last frame.
                for (uint32_t i = 0; i < std::min(passed, track.samples); i++) events |= track.events((sample + 1 + i) % track.samples);
                bake.applyTrackSample(target);
                track.bounds(target, bounds);
                sample = target;
                reapplySample = false;
                moved = true;
            }
        }
        // The frame after an animation stops, Falcor still reports moved geometry once: its animation
        // controller updates the previous-frame matrices then (Scene::update, "mTime != mPrevTime").
        const bool objectsMoved = (events & TrainSchedule::kEventObject) != 0;
        if (!objectsMoved && objectsMovedPrevious) events |= TrainSchedule::kEventObject;
        objectsMovedPrevious = objectsMoved;
        // Geometry that moved since the last frame, as the cluster passes' clock sees it.
        geometryMoved = (events & TrainSchedule::kEventObject) != 0;
        const bool followsTrack = track.samples > 0 && settings.cameraAnimated;
        if (!followsTrack)
        {
            events &= ~TrainSchedule::kEventCamera;
            if (!poseApplied)
            {
                // Where the camera is now is where it stays until the caller sets another pose.
                appliedPose = bake.camera();
                poseApplied = true;
                if (!poseSet) setPose = appliedPose;
                poseSet = true;
            }
            if (setPose != appliedPose)
            {
                if (moved) bake.setCamera(appliedPose);   // the track wrote its own camera: first the pose of the last frame, as the previous one
                bake.setCamera(setPose);
                appliedPose = setPose;
                events |= TrainSchedule::kEventCamera;
            }
            else if (moved)
            {
                bake.setCamera(appliedPose);
            }
        }
        else if (poseApplied)
        {
            // Back on the path: the track's camera returns with this frame's sample.
            poseApplied = poseSet = false;
            if (!moved) bake.applyTrackSample(sample);
            events |= TrainSchedule::kEventCamera;
        }
        lastEvents = events;
        pendingEvents |= events;
        if (moved || events != 0) timings.push_back({format("scene update (track sample %u)", sample), msSince(start)});
        if (Timeline* t = recording()) t->host(Timeline::kCpu, "cpu", moved ? "scene update (track sample, TLAS)" : "scene update", hostStart, Timeline::now());
    }

    /// The learning rate and EMA decay: fixed when asked for, otherwise Falcor's schedule continued
    /// from its state after the baked frame. The baked frame runs with the values Falcor used in it.
    void setUpSchedule()
    {
        schedule.learningRate = (float)bake.value("train.learningRate", 5e-3);
        schedule.emaDecay = (float)bake.value("train.emaDecay", 0.95);
        if (options.learningRate > 0.0f || options.emaDecay > 0.0f)
        {
            if (options.learningRate > 0.0f) schedule.learningRate = options.learningRate;
            if (options.emaDecay > 0.0f) schedule.emaDecay = options.emaDecay;
            return;
        }
        if (bake.values.count("train.schedule") == 0)
        {
            if (training) std::printf("note: the bake has no training schedule; the values of the baked frame are kept\n");
            return;
        }
        useSchedule = true;
        schedule.enabled = bake.value("train.schedule") != 0;
        schedule.heat = (float)bake.value("train.heat");
        schedule.holdLeft = (uint32_t)bake.value("train.holdLeft");
        schedule.lrHot = (float)bake.value("train.lrHot");
        schedule.lrCold = (float)bake.value("train.lrCold");
        schedule.emaHot = (float)bake.value("train.emaHot");
        schedule.emaCold = (float)bake.value("train.emaCold");
        // Bakes made before the stage 4 snapshots call it train.warmupFrames.
        schedule.initialHotFrames = (uint32_t)bake.value("train.initialHotFrames", bake.value("train.warmupFrames", 600));
        schedule.holdFrames = (uint32_t)bake.value("train.holdFrames");
        schedule.coolFrames = (float)bake.value("train.coolFrames");
        schedule.cameraHeat = (float)bake.value("train.cameraHeat");
        schedule.sceneHeat = (float)bake.value("train.sceneHeat");
        schedule.lightMotionHeat = (float)bake.value("train.lightMotionHeat");
        schedule.objectMotionHeat = (float)bake.value("train.objectMotionHeat");
    }

    Buffer zeroed(VkDeviceSize bytes)
    {
        Buffer b = dev.makeBuffer(bytes, kStorage, true);
        std::memset(b.data, 0, (size_t)bytes);
        return b;
    }

    // Tiles: what the GPU passes and the MLPs exchange. With the NPU they are shared memory.
    Buffer tileBuffer(VkDeviceSize bytes)
    {
        Buffer b = sharedTiles ? dev.makeSharedBuffer(bytes, kStorage) : dev.makeBuffer(bytes, kStorage, true);
        std::memset(b.data, 0, (size_t)bytes);
        return b;
    }

    static TileMemory tiles(const Buffer& b) { return TileMemory{b.as<uint16_t>(), b.fd, b.sharedSize}; }

    /// `name`: what its buffers are called in a frame capture.
    void createGrid(Grid& g, const std::string& name, const std::vector<uint16_t>& ema, const std::vector<float>& master, const std::vector<uint16_t>& working)
    {
        g.elements = (uint32_t)ema.size();
        g.inference = dev.makeBuffer(ema.size() * 2, kStorage, true);
        std::memcpy(g.inference.data, ema.data(), ema.size() * 2);
        dev.nameObject(g.inference, name + " (inference copy, EMA, fp16)");
        if (!training) return;
        g.master = dev.makeBuffer(master.size() * 4, kStorage, true);
        std::memcpy(g.master.data, master.data(), master.size() * 4);
        g.training = dev.makeBuffer(working.size() * 2, kStorage, true);
        std::memcpy(g.training.data, working.data(), working.size() * 2);
        g.firstMoment = zeroed(master.size() * 4);
        g.secondMoment = zeroed(master.size() * 4);
        g.entrySteps = zeroed(master.size() * 4);
        g.gradient = zeroed(master.size() * 4);
        dev.nameObject(g.master, name + " (master, fp32)");
        dev.nameObject(g.training, name + " (training copy, fp16)");
        dev.nameObject(g.firstMoment, name + " (Adam first moment)");
        dev.nameObject(g.secondMoment, name + " (Adam second moment)");
        dev.nameObject(g.entrySteps, name + " (Adam steps per entry)");
        dev.nameObject(g.gradient, name + " (gradient)");
        g.optimizer.create(dev, ownPool, options.shaderDir + "/GridOptimizer.spv", 7, sizeof(OptimizerPush), 256);
        const Buffer* bound[7] = {&g.gradient, &g.master, &g.firstMoment, &g.secondMoment, &g.entrySteps, &g.training, &g.inference};
        for (uint32_t i = 0; i < 7; i++) g.optimizer.bind(dev, i, *bound[i]);
    }

    // Tile buffers and the passes around them for one batch, created when the batch first needs them.
    TilePath& tilePath(const Batch& b)
    {
        auto it = tilePaths.find(b.role);
        if (it != tilePaths.end()) return it->second;
        TilePath& t = tilePaths[b.role];
        const uint32_t maxTiles = (b.size + cfg::kTile - 1) / cfg::kTile;
        const VkDeviceSize tile = (VkDeviceSize)cfg::kTile * 2;
        auto create = [&](bool spec, Buffer& x, Buffer& y, OwnPass& encode, OwnPass& decode) {
            x = tileBuffer(maxTiles * (spec ? cfg::kSpecInputDim : cfg::kDiffInputDim) * tile);
            y = tileBuffer(maxTiles * cfg::kOutputChannels * tile);
            dev.nameObject(x, b.role + (spec ? " specular" : " diffuse") + " network input tiles");
            dev.nameObject(y, b.role + (spec ? " specular" : " diffuse") + " network output tiles");
            encode.create(dev, ownPool, options.shaderDir + (spec ? "/EncodeSpec.spv" : "/EncodeDiff.spv"), 4, sizeof(EncodePush), 64);
            decode.create(dev, ownPool, options.shaderDir + "/DecodeOutputs.spv", 2, sizeof(DecodePush), 64);
            encode.bind(dev, 0, bake.buffer(b.role + (spec ? ".specInput" : ".diffInput")));
            encode.bind(dev, 1, primGrid.inference);
            encode.bind(dev, 2, clsGrid.inference);
            encode.bind(dev, 3, x);
            decode.bind(dev, 0, y);
            decode.bind(dev, 1, bake.buffer(b.role + (spec ? ".specColor" : ".diffColor")));
        };
        if (b.needSpec) create(true, t.specX, t.specY, t.encodeSpec, t.decodeSpec);
        if (b.needDiff) create(false, t.diffX, t.diffY, t.encodeDiff, t.decodeDiff);
        return t;
    }

    // The same for training: input, target and gradient tiles of the training graph's size.
    TrainPath& trainPath(const Batch& b)
    {
        auto it = trainPaths.find(b.role);
        if (it != trainPaths.end()) return it->second;
        TrainPath& t = trainPaths[b.role];
        const uint32_t trainTile = options.trainTile;
        const uint32_t maxTiles = (b.size + trainTile - 1) / trainTile;
        const VkDeviceSize tile = (VkDeviceSize)trainTile * 2;
        auto create = [&](bool spec, TrainNet& n) {
            const uint32_t channels = spec ? cfg::kSpecInputDim : cfg::kDiffInputDim;
            n.x = tileBuffer(maxTiles * channels * tile);
            n.target = tileBuffer(maxTiles * cfg::kOutputChannels * tile);
            n.gradient = tileBuffer(maxTiles * channels * tile);
            const std::string net = b.role + (spec ? " specular" : " diffuse") + " training ";
            dev.nameObject(n.x, net + "input tiles");
            dev.nameObject(n.target, net + "target tiles");
            dev.nameObject(n.gradient, net + "input gradient tiles");
            n.weightGradient.resize((spec ? specNet : diffNet).master.size());
            n.encode.create(dev, ownPool, options.shaderDir + (spec ? "/EncodeSpec.spv" : "/EncodeDiff.spv"), 4, sizeof(EncodePush), 64);
            n.targets.create(dev, ownPool, options.shaderDir + "/EncodeTargets.spv", 2, sizeof(TargetPush), 64);
            n.scatter.create(dev, ownPool, options.shaderDir + (spec ? "/ScatterSpec.spv" : "/ScatterDiff.spv"), spec ? 4 : 3, sizeof(ScatterPush), 64);
            n.encode.bind(dev, 0, bake.buffer(b.role + (spec ? ".specInput" : ".diffInput")));
            n.encode.bind(dev, 1, primGrid.training);
            n.encode.bind(dev, 2, clsGrid.training);
            n.encode.bind(dev, 3, n.x);
            n.targets.bind(dev, 0, bake.buffer(b.role + (spec ? ".specColor" : ".diffColor")));
            n.targets.bind(dev, 1, n.target);
            n.scatter.bind(dev, 0, n.x);
            n.scatter.bind(dev, 1, n.gradient);
            n.scatter.bind(dev, 2, primGrid.gradient);
            if (spec) n.scatter.bind(dev, 3, clsGrid.gradient);
        };
        if (b.needSpec) create(true, t.spec);
        if (b.needDiff) create(false, t.diff);
        return t;
    }

    /// Submits what is recorded and waits for it: afterwards the host (and the NPU) can read what the GPU
    /// wrote. With the setting fewerSubmits the frame calls it only where that is needed; the recorded
    /// frame has more host steps than that, because Falcor syncs with CUDA there. Left out then:
    ///   - the inference of a batch that cannot have rows (the RHS batch with the baked table), which
    ///     waited twice: to read a count that is zero, and for an encode pass of zero rows;
    ///   - the wait in front of the training step: it needs the training batch's counts, which the wait
    ///     at "readcounts render" already made readable (countsPending says when not);
    ///   - the wait after the grid optimizers: the CPU's MLP optimizer needs nothing from the GPU, so the
    ///     two run at the same time (flushAsync);
    ///   - the wait at the end of the frame, where the caller asks for it (Runtime::frame's leaveTail).
    void flush()
    {
        if (cb != VK_NULL_HANDLE)
        {
            // A failed submit says what it was running: a lost device otherwise names nothing.
            const std::string names = pendingNames;
            try
            {
                timings.push_back({pendingNames, dev.submit(cb, keepCb)});
            }
            catch (const std::exception& e)
            {
                cb = VK_NULL_HANDLE;
                fail(std::string(e.what()) + " while running: " + names);
            }
            cb = VK_NULL_HANDLE;
            keepCb = false;
            pendingNames.clear();
            groupReadsScene = false;
            groupCalls.clear();
        }
        for (auto& check : emptyBatchChecks)
            if (check.second == 0) check.second = asyncSerial;   // recorded in what was just waited for (or before)
        settle();
        countsPending.clear();
    }

    /// A batch that was taken as empty: its counter must say so, once the passes that wrote it have run.
    void checkEmptyBatches(uint64_t doneSerial)
    {
        for (size_t i = 0; i < emptyBatchChecks.size();)
        {
            if (emptyBatchChecks[i].second == 0 || emptyBatchChecks[i].second > doneSerial)
            {
                i++;
                continue;
            }
            const Batch* b = emptyBatchChecks[i].first;
            const uint32_t* counts = bake.buffer(b->role + ".counts").as<uint32_t>();
            if (counts[0] != 0 || counts[1] != 0)
                fail(format("the %s batch was taken as empty, but its counts are %u diffuse and %u specular rows", b->role.c_str(), counts[0], counts[1]));
            emptyBatchChecks.erase(emptyBatchChecks.begin() + (std::ptrdiff_t)i);
        }
    }

    /// Submits what is recorded without waiting for it: for passes whose results only later passes read.
    /// The queue keeps the order, so what is submitted next runs after it; settle() waits for it.
    /// Returns the group's serial for waitFor (0: nothing was recorded).
    uint64_t flushAsync()
    {
        if (cb == VK_NULL_HANDLE) return 0;
        asyncGroups.push_back({pendingNames, dev.submitAsync(cb, keepCb), ++asyncSerial});
        for (auto& check : emptyBatchChecks)
            if (check.second == 0) check.second = asyncSerial;
        if (groupReadsScene) lastSceneSerial = asyncSerial;
        cb = VK_NULL_HANDLE;
        keepCb = false;
        pendingNames.clear();
        groupReadsScene = false;
        groupCalls.clear();
        return asyncSerial;
    }

    /// Waits for the groups given to the GPU without a wait. After a submit that was waited for they are
    /// done already (the queue runs in order), and this only closes them.
    void settle() { waitFor(UINT64_MAX); }

    /// Waits for one group given to the GPU without a wait (and closes those submitted before it, which
    /// the queue has run by then); the groups submitted after it go on running. Afterwards the host and
    /// the NPU can read what that group wrote, and nothing else.
    void waitFor(uint64_t serial)
    {
        size_t done = 0;
        for (; done < asyncGroups.size() && asyncGroups[done].serial <= serial; done++)
        {
            AsyncGroup& g = asyncGroups[done];
            const auto t0 = std::chrono::steady_clock::now();
            const double whole = dev.finish(g.pending);
            timings.push_back({format("%s, submitted without a wait (%.2f ms from its submit), waited", g.names.c_str(), whole), msSince(t0)});
        }
        asyncGroups.erase(asyncGroups.begin(), asyncGroups.begin() + (std::ptrdiff_t)done);
        // Everything up to the last group closed is done (the queue runs in order).
        checkEmptyBatches(asyncGroups.empty() ? UINT64_MAX : asyncGroups.front().serial - 1);
        if (carried && (asyncGroups.empty() || asyncGroups.front().serial > carriedSerial))
        {
            carried = false;   // the last frame's tail, left for this frame to run beside, is done
            carriedCalls.clear();
        }
    }

    /// A call is about to be prepared and recorded: its uniform blocks are written now, which must not happen
    /// while the last frame's tail still runs it (Settings::frameOverlap).
    void beforeCall(const Call& call)
    {
        if (carried && carriedCalls.count(&call) != 0) settle();
        groupCalls.insert(&call);
        if (scenePasses.count(call.pass) != 0) groupReadsScene = true;
    }

    /// True when the batch cannot have a row for a network: it has no specular rows by its layout, and its
    /// diffuse rows go to the baked table (a bake made with diffuseGI = baked gives the diffuse network none).
    bool knownEmpty(const Batch& b) const { return !b.needSpec && (diffuseBaked || !b.needDiff); }

    /// The command buffer the frame's next group of passes is recorded into. A group keeps its command
    /// buffer and is recorded into it again next frame (setting keepCommandBuffers, on by default), because
    /// freeing one costs the phone a lot: binding ConeTraceScreen makes the Maleoon driver allocate 64 MB for
    /// that shader (it compiles to one function with over 3,000 locals and spills), the free gives the memory
    /// back, and the next bind takes 28-44 ms of kernel time whenever the driver's page pool - about 70 MB
    /// while the app runs - cannot serve it again. The commands recorded are the same either way.
    /// A group is named after its first pass; every frame records the same groups.
    /// `key`: the name the group's kept command buffer goes by, where a frame submits several groups
    /// that start with the same pass (the encode of each NPU tile).
    /// `label`: what a frame capture (FrameProfiler, RenderDoc) calls the pass, if not the key or the name:
    /// the pass's commands are recorded under it (Device::labelPass). `name` is the timeline's.
    VkCommandBuffer record(const std::string& name, const std::string& key = std::string(), const std::string& label = std::string())
    {
        if (!settings.keepCommandBuffers && !groupCbs.empty())
        {
            // The setting was turned off in mid-run: give the kept buffers, and the driver's memory, back.
            for (auto& [kept, c] : groupCbs) vkFreeCommandBuffers(dev.device, dev.pool, 1, &c);
            groupCbs.clear();
        }
        if (cb == VK_NULL_HANDLE && settings.keepCommandBuffers)
        {
            const std::string& cbKey = key.empty() ? name : key;
            auto it = groupCbs.find(cbKey);
            if (it == groupCbs.end())
            {
                VkCommandBufferAllocateInfo ai = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
                ai.commandPool = dev.pool;
                ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
                ai.commandBufferCount = 1;
                VkCommandBuffer fresh = VK_NULL_HANDLE;
                VK_CHECK(vkAllocateCommandBuffers(dev.device, &ai, &fresh));
                dev.nameObject(VK_OBJECT_TYPE_COMMAND_BUFFER, fresh, "group from " + cbKey);
                it = groupCbs.emplace(cbKey, fresh).first;
            }
            // Still on the GPU (a group that was not waited for, the last frame's tail): not before it is done.
            for (const AsyncGroup& g : asyncGroups)
                if (g.pending.cb == it->second)
                {
                    settle();
                    break;
                }
            cb = it->second;
            keepCb = true;
            VkCommandBufferBeginInfo bi = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
            VK_CHECK(vkBeginCommandBuffer(cb, &bi));   // the submit before waited for it, so it is free
            dev.labelsReset(cb);
            if (Timeline* t = recording()) t->cbBegin(cb, nullptr);
        }
        if (cb == VK_NULL_HANDLE) cb = dev.begin();
        pendingNames += (pendingNames.empty() ? "" : " + ") + name;
        if (Timeline* t = recording()) t->cbSegment(cb, name);   // the GPU time of each pass
        dev.labelPass(cb, !label.empty() ? label : !key.empty() ? key : name);
        return cb;
    }

    /// A call's name in a capture: its pass and the ray batch whose buffers it has bound, e.g.
    /// "CompactBatch (lhs)" and "CompactBatch (rhs)" for the two calls of one pass.
    static std::string callLabel(const Call& call)
    {
        return call.batch.empty() || call.batch == "-" ? call.pass : call.pass + " (" + call.batch + ")";
    }

    /// The held-back lookup, started on the GPU now, in a command buffer of its own that nobody waits
    /// for yet: call it when everything recorded so far is submitted and the host is about to work
    /// without the GPU (the NPU's inference or training step). lookupDone() waits for it.
    Device::Pending lookupBeside()
    {
        if (!deferredLookup) return {};
        Call& call = *deferredLookup;
        deferredLookup = nullptr;
        VkCommandBuffer side = dev.begin("DiffuseLookup (beside the networks)");
        bake.dispatch(side, call, call.dims[0], call.dims[1], call.dims[2], false);
        return dev.submitAsync(side);
    }

    /// After the host's work: what the frame still has to wait for the lookup is its cost.
    void lookupDone(Device::Pending& lookup)
    {
        if (!lookup) return;
        const auto t0 = std::chrono::steady_clock::now();
        const double whole = dev.finish(lookup);
        timings.push_back({format("DiffuseLookup beside the networks (%.2f ms from its submit), waited", whole), msSince(t0)});
    }

    /// The held-back lookup in the frame's own command buffer: nothing ran that it could go beside.
    void lookupNow()
    {
        if (!deferredLookup) return;
        Call& call = *deferredLookup;
        deferredLookup = nullptr;
        beforeCall(call);
        bake.dispatch(record(call.pass, std::string(), callLabel(call)), call, call.dims[0], call.dims[1], call.dims[2], false);
        if (options.perPass) flush();
    }

    // Mask -> compacted index, and the count into the batch's counts (NeuralRadiosity::computeBatchCounts).
    void prefixSumGpu(const std::string& role, bool spec, uint32_t count)
    {
        const std::string key = role + (spec ? ".spec" : ".diff") + (bake.twin ? ".second" : "");
        auto it = prefixPaths.find(key);
        if (it == prefixPaths.end())
        {
            PrefixPath& created = prefixPaths[key];
            created.blockSums = dev.makeBuffer((VkDeviceSize)(count / kPrefixBlock + 1) * 4, kStorage, false);
            dev.nameObject(created.blockSums, "prefix sum block sums (" + key + ")");
            created.pass.create(dev, ownPool, options.shaderDir + "/PrefixSum.spv", 3, sizeof(PrefixPush), 64);
            created.pass.bind(dev, 0, bake.bufferNow(role + (spec ? ".specIndex" : ".diffIndex")));
            created.pass.bind(dev, 1, created.blockSums);
            created.pass.bind(dev, 2, bake.buffer(role + ".counts"));
            it = prefixPaths.find(key);
        }
        VkCommandBuffer c = record("prefix sum (" + role + (spec ? ", spec)" : ", diff)"));
        countsPending.insert(role);
        const uint32_t index = spec ? 1 : 0;
        it->second.pass.dispatch(c, PrefixPush{count, 0, index}, (count + kPrefixBlock - 1) / kPrefixBlock);
        it->second.pass.dispatch(c, PrefixPush{count, 1, index}, 1);
        it->second.pass.dispatch(c, PrefixPush{count, 2, index}, count);
    }

    /// NeuralRadiosity::savePrevGBuffer: what the next frame's ClusterReproject reads as the previous frame.
    void savePreviousFrame()
    {
        VkCommandBuffer c = record("previous-frame copies");
        static const char* const pairs[4][2] = {
            {"gDir", "cluster.prevDir"}, {"gNormal", "cluster.prevNormal"}, {"gPos", "cluster.prevPos"}, {"gRoughness", "cluster.prevRoughness"}};
        // Since the stage4-ver5 snapshot ResolvePass writes the previous position, with the roughness in
        // its fourth channel; a bake from before has the roughness as a texture of its own and copies both.
        const size_t copies = bake.namedTextures.count("cluster.prevRoughness") != 0 ? 4 : 2;
        for (size_t i = 0; i < copies; i++)
        {
            const auto& pair = pairs[i];
            const Texture& from = bake.textureNow(bake.textureBoundAs(pair[0]));
            const Texture& to = bake.texture(pair[1]);
            VkImageCopy region = {};
            region.srcSubresource = region.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            region.extent = {std::min(from.width, to.width), std::min(from.height, to.height), 1};
            vkCmdCopyImage(c, from.image, VK_IMAGE_LAYOUT_GENERAL, to.image, VK_IMAGE_LAYOUT_GENERAL, 1, &region);
        }
        const Buffer& mask = bake.bufferNow("render.specActive");
        const Buffer& previousMask = bake.buffer("cluster.prevSpecActive");
        const VkBufferCopy copy = {0, 0, std::min(mask.size, previousMask.size)};
        vkCmdCopyBuffer(c, mask.buffer, previousMask.buffer, 1, &copy);
        VkMemoryBarrier barrier = {VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        vkCmdPipelineBarrier(c, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &barrier, 0, nullptr, 0, nullptr);
    }

    /// NeuralRadiosity::clearRenderTemporalHistory.
    void clearHistoryNow()
    {
        VkCommandBuffer c = record("clear cluster history");
        // The recovery countdown goes with the history; the frequency counters and the depth banks stay,
        // as in Falcor (a cleared lock state makes a pixel prime its bank again).
        for (const char* role : {"cluster.history0", "cluster.history1", "cluster.lockState0", "cluster.lockState1", "cluster.prevSpecActive",
                                 "cluster.vcdRecovery0", "cluster.vcdRecovery1"})
            if (bake.hasBuffer(role)) vkCmdFillBuffer(c, bake.buffer(role).buffer, 0, VK_WHOLE_SIZE, 0);
        clusterClock.motionFarWeightFrames = 0;
        clusterClock.previousViewChanged = clusterClock.viewJustStopped = false;
        VkMemoryBarrier barrier = {VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        vkCmdPipelineBarrier(c, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &barrier, 0, nullptr, 0, nullptr);
        clusterHistoryValid = false;
        clearClusterHistory = false;
    }

    /// Falcor reads the compacted counts back where it syncs with CUDA.
    void readCounts(Batch& b)
    {
        const uint32_t* counts = bake.buffer(b.role + ".counts").as<uint32_t>();
        if (diffuseBaked && counts[0] != 0)
            fail(format("the %s batch has %u diffuse rows, but the bake's diffuse GI is the baked table", b.role.c_str(), counts[0]));
        b.diffSize = b.needDiff ? counts[0] : 0;
        b.specSize = b.needSpec ? counts[1] : 0;
        if (b.role == "render")
        {
            glossyPixels = b.specSize;
            if (Timeline* t = recording()) t->value("glossyPixels", glossyPixels);
        }
    }

    /// The pass that writes a network's outputs back to the batch's rows: the batch's own, or, for the
    /// output buffer's second instance (Bake::makeTwins), one bound to that.
    OwnPass& decodePass(const Batch& b, TilePath& t, bool spec)
    {
        const std::string role = b.role + (spec ? ".specColor" : ".diffColor");
        if (!bake.twin || bake.bufferTwin.count(bake.named.at(role)) == 0) return spec ? t.decodeSpec : t.decodeDiff;
        OwnPass& second = secondDecodes[role];
        if (!second.pipeline)
        {
            second.create(dev, ownPool, options.shaderDir + "/DecodeOutputs.spv", 2, sizeof(DecodePush), 64);
            second.bind(dev, 0, spec ? t.specY : t.diffY);
            second.bind(dev, 1, bake.bufferNow(role));
        }
        return second;
    }

    // Network inference of one batch: the diffuse rows through DiffNet, the specular rows through SpecNet.
    void infer(Batch& b)
    {
        readCounts(b);
        inferRows(b, b.specSize, b.diffSize);
    }

    // The same for the rows that are in the batch's network buffers now: the whole batch, or one window
    // of the render batch (`specCount` specular rows from row 0, `diffCount` diffuse rows behind them).
    void inferRows(const Batch& b, uint32_t specCount, uint32_t diffCount)
    {
        if (!b.needSpec) specCount = 0;
        if (!b.needDiff) diffCount = 0;
        const uint32_t diffInputBase = b.diffInputOffset(specCount) * cfg::kDiffInputDim, diffOutputBase = b.diffOutputOffset(specCount);
        if (useTiles)
        {
            TilePath& t = tilePath(b);
            const uint32_t specTiles = (specCount + cfg::kTile - 1) / cfg::kTile, diffTiles = (diffCount + cfg::kTile - 1) / cfg::kTile;
            VkCommandBuffer c = VK_NULL_HANDLE;
            const bool startNextWanted = lastWindowNow && &b == &batches.at("render") && specCount + diffCount != 0 && canStartNext();
            if (settings.fewerSubmits && settings.encodePerTile && !options.perPass && (specTiles + diffTiles > 1 || startNextWanted))
            {
                // A submit per NPU tile, none waited for here: the NPU takes a tile when its encode is done,
                // and the GPU encodes the next tile meanwhile. What was recorded before (the passes that
                // wrote the rows) goes first.
                flushAsync();
                std::vector<uint64_t> encoded;
                for (uint32_t i = 0; i < specTiles + diffTiles; i++)
                {
                    const bool spec = i < specTiles;
                    const uint32_t tile = spec ? i : i - specTiles, count = spec ? specCount : diffCount;
                    const uint32_t first = tile * cfg::kTile, items = std::min(cfg::kTile, count - first);
                    c = record("grid lookups to tiles (" + b.role + ")", "grid lookups to tiles (" + b.role + "), tile " + std::to_string(i));
                    (spec ? t.encodeSpec : t.encodeDiff).dispatch(c, EncodePush{count, spec ? 0 : diffInputBase, inferShift, first}, items);
                    encoded.push_back(flushAsync());
                }
                Device::Pending lookup = lookupBeside();   // behind the encodes, if no training step took it
                // The GPU has the encodes to do and then nothing until the last tile is inferred: the next
                // frame's first passes go behind them now (Settings::earlyNextFrame).
                if (startNextWanted) startNext();
                if (Timeline* tl = recording()) tl->tag = b.role;
                double npuMs = 0.0;
                for (uint32_t i = 0; i < specTiles + diffTiles; i++)
                {
                    const bool spec = i < specTiles;
                    waitFor(encoded[i]);
                    const auto t0 = std::chrono::steady_clock::now();
                    if (spec) backend->infer(true, tiles(t.specX), tiles(t.specY), i, 1, specTiles);
                    else backend->infer(false, tiles(t.diffX), tiles(t.diffY), i - specTiles, 1, diffTiles);
                    npuMs += msSince(t0);
                }
                timings.push_back({"MLPs (" + b.role + "), " + std::to_string(specTiles) + " + " + std::to_string(diffTiles) + " tiles, each after its encode", npuMs});
                lookupDone(lookup);
            }
            else
            {
                c = record("grid lookups to tiles (" + b.role + ")");
                if (specCount) t.encodeSpec.dispatch(c, EncodePush{specCount, 0, inferShift, 0}, specCount);
                if (diffCount) t.encodeDiff.dispatch(c, EncodePush{diffCount, diffInputBase, inferShift, 0}, diffCount);
                flush();
                // The GPU is free until the outputs come back: the table's lookup for the rough pixels goes here.
                Device::Pending lookup = specCount + diffCount != 0 ? lookupBeside() : Device::Pending{};
                if (Timeline* tl = recording()) tl->tag = b.role;
                const auto t0 = std::chrono::steady_clock::now();
                if (specCount) backend->infer(true, tiles(t.specX), tiles(t.specY), 0, specTiles, specTiles);
                if (diffCount) backend->infer(false, tiles(t.diffX), tiles(t.diffY), 0, diffTiles, diffTiles);
                timings.push_back({"MLPs (" + b.role + "), " + std::to_string(specTiles) + " + " + std::to_string(diffTiles) + " tiles", msSince(t0)});
                lookupDone(lookup);
            }
            c = record("outputs to rows (" + b.role + ")");
            if (specCount) decodePass(b, t, true).dispatch(c, DecodePush{specCount, 0}, specCount);
            if (diffCount) decodePass(b, t, false).dispatch(c, DecodePush{diffCount, diffOutputBase}, diffCount);
        }
        else
        {
            flush();   // the host reads the rows
            const auto t0 = std::chrono::steady_clock::now();
            const int64_t hostStart = Timeline::now();
            if (specCount)
                cpuNetworks.inferSpec(bake.buffer(b.role + ".specInput").as<uint16_t>(), specCount, bake.buffer(b.role + ".specColor").as<float>());
            if (diffCount)
                cpuNetworks.inferDiff(bake.buffer(b.role + ".diffInput").as<uint16_t>() + (size_t)diffInputBase, diffCount,
                                      bake.buffer(b.role + ".diffColor").as<float>() + (size_t)diffOutputBase * cfg::kOutputDim);
            timings.push_back({"networks on the CPU (" + b.role + ")", msSince(t0)});
            if (Timeline* tl = recording()) tl->host(Timeline::kCpu, "cpu", "networks on the CPU (" + b.role + ")", hostStart, Timeline::now());
        }
    }

    // One training step on a batch whose color buffers hold the targets (NRModel::train).
    void train(Batch& b)
    {
        // The batch's counts must be the GPU's: a wait, unless one has made them readable already.
        if (!settings.fewerSubmits || options.perPass || countsPending.count(b.role) != 0) flush();
        if (!trainPrepare(b)) return;
        flush();
        trainRun();
    }

    /// The frame's training step where the recorded frame has it. With Settings::trainBesideCluster its
    /// inputs were encoded earlier (after "readcounts render", in a group of their own that was not
    /// waited for): what is recorded since then, the cluster passes, goes to the GPU now, with the
    /// table's lookup, and runs while the NPU computes the gradients.
    void trainStep(Batch& b)
    {
        if (!trainEarly)
        {
            train(b);
            return;
        }
        trainEarly = false;
        if (trainJobs.empty()) return;
        lookupNow();
        flushAsync();
        waitFor(trainInputsSerial);   // the tiles the NPU reads; the cluster passes go on
        trainRun();
    }

    /// The first part of a training step: reads the batch's counts (the caller has made them readable) and
    /// records the pass that encodes the inputs and targets into the NPU's tiles. False: the batch is empty.
    bool trainPrepare(Batch& b)
    {
        readCounts(b);
        TrainPath& t = trainPath(b);
        const uint32_t trainTile = options.trainTile;
        typedef TrainJob Job;
        std::vector<Job>& jobs = trainJobs;
        jobs.clear();
        trainJobsBatch = &b;
        // Falcor (Model/TrainingBatch.h) pads the batch to 256 rows for the MLP, but the padding has
        // no weight and the loss is divided by the samples of the batch. Here the slots of the last
        // tile beyond the batch have weight zero.
        if (b.needSpec && b.specSize > 0)
            jobs.push_back({true, b.specSize, (b.specSize + trainTile - 1) / trainTile, b.specSize, sampleWeight(b.specSize, trainTile), &t.spec,
                            &specNet, 0, 0});
        if (b.needDiff && b.diffSize > 0)
            jobs.push_back({false, b.diffSize, (b.diffSize + trainTile - 1) / trainTile, b.diffSize, sampleWeight(b.diffSize, trainTile), &t.diff,
                            &diffNet, b.diffInputOffset(b.specSize) * cfg::kDiffInputDim, b.diffOutputOffset(b.specSize)});
        if (jobs.empty()) return false;
        VkCommandBuffer c = record("training inputs and targets (" + b.role + ")");
        for (const Job& j : jobs)
        {
            j.net->encode.dispatch(c, EncodePush{j.size, j.inputBase, trainShift, 0}, j.size);
            j.net->targets.dispatch(c, TargetPush{j.size, j.targetBase, trainShift, j.tiles * trainTile, j.weight}, j.tiles * trainTile);
        }
        return true;
    }

    /// The rest of the training step, once the GPU has written the tiles trainPrepare recorded: the NPU's
    /// gradients, the grids' gradients and optimizers on the GPU, the MLPs' optimizer on the CPU.
    void trainRun()
    {
        Batch& b = *trainJobsBatch;
        typedef TrainJob Job;
        const std::vector<Job>& jobs = trainJobs;
        const uint32_t trainTile = options.trainTile;
        const float learningRate = schedule.learningRate, emaDecay = schedule.emaDecay;
        const bool dump = !options.dumpTrainDir.empty() && trainSteps == 0;
        VkCommandBuffer c = VK_NULL_HANDLE;

        if (options.lossInterval != 0 && frame % options.lossInterval == 0)
        {
            std::printf("frame %u loss:", frame);
            for (const Job& j : jobs)
            {
                const double sum = cpuNetworks.trainTiles(j.spec, trainTile, 1, j.net->x.as<uint16_t>(), j.net->target.as<uint16_t>(), nullptr, nullptr);
                std::printf(" %s %.4f", j.spec ? "specular" : "diffuse", sum / ((double)std::min(j.size, trainTile) * cfg::kOutputDim));
            }
            std::printf("  (learning rate %.4g, EMA decay %.5g)\n", learningRate, emaDecay);
        }

        // The GPU is free until the gradients come back (the frame's training step runs inside the render
        // part, after the G-buffer: the table's lookup for the rough pixels can go here).
        Device::Pending lookup = lookupBeside();
        if (Timeline* tl = recording()) tl->tag = b.role;
        auto t0 = std::chrono::steady_clock::now();
        std::string tileNote;
        for (const Job& j : jobs)
        {
            std::fill(j.net->weightGradient.begin(), j.net->weightGradient.end(), 0.0f);
            backend->train(j.spec, trainTile, j.tiles, tiles(j.net->x), tiles(j.net->target), j.net->weightGradient.data(), tiles(j.net->gradient));
            // Every tile normalised its loss by its own size and the samples carry their weight: bring
            // the sum to the batch.
            const float toBatch = (float)trainTile / ((float)j.rows * j.weight);
            for (float& g : j.net->weightGradient) g *= toBatch;
            tileNote += (tileNote.empty() ? "" : " + ") + std::to_string(j.tiles);
        }
        timings.push_back({"MLP gradients (" + b.role + "), " + tileNote + " tiles", msSince(t0)});
        lookupDone(lookup);

        c = record("grid gradients (" + b.role + ")");
        bool anySpec = false;
        for (const Job& j : jobs)
        {
            j.net->scatter.dispatch(c, ScatterPush{j.size, trainShift, adam::kGridGradientScale * (float)trainTile / ((float)j.rows * j.weight)}, j.size);
            anySpec = anySpec || j.spec;
        }
        if (dump)
        {
            flush();
            const std::string& dir = options.dumpTrainDir;
            for (const Job& j : jobs)
            {
                const std::string prefix = dir + "/train_" + (j.spec ? "spec" : "diff");
                const size_t channels = j.mlp->inputDim;
                writeFile(prefix + "_x.bin", j.net->x.data, (size_t)j.tiles * channels * trainTile * 2);
                writeFile(prefix + "_target.bin", j.net->target.data, (size_t)j.tiles * cfg::kOutputChannels * trainTile * 2);
                writeFile(prefix + "_gx.bin", j.net->gradient.data, (size_t)j.tiles * channels * trainTile * 2);
                writeFile(prefix + "_gw.bin", j.net->weightGradient.data(), j.net->weightGradient.size() * 4);
            }
            writeFile(dir + "/train_prim_grad.bin", primGrid.gradient.data, (size_t)primGrid.gradient.size);
            writeFile(dir + "/train_cls_grad.bin", clsGrid.gradient.data, (size_t)clsGrid.gradient.size);
            // The training copies the step started from, which train_check.py takes for the reference step.
            const uint16_t* working[4] = {primGrid.training.as<uint16_t>(), clsGrid.training.as<uint16_t>(), diffNet.training.data(), specNet.training.data()};
            std::ofstream f(dir + "/train_working.bin", std::ios::binary);
            Checkpoint::Header header = checkpoint.header();
            std::memcpy(header.magic, "NRWK", 4);
            header.version = 1;
            f.write(reinterpret_cast<const char*>(&header), sizeof(header));
            for (int i = 0; i < 4; i++) f.write(reinterpret_cast<const char*>(working[i]), (std::streamsize)header.counts[i] * 2);
            std::ofstream info(dir + "/train.txt");
            info << "tile " << trainTile << "\nlearning_rate " << learningRate << "\nema_decay " << emaDecay << "\n";
            for (const Job& j : jobs)
                info << (j.spec ? "spec" : "diff") << " " << j.size << " " << j.tiles << " " << j.rows << " " << j.weight << "\n";
        }
        auto optimize = [&](Grid& g, const char* name) {
            g.steps++;
            g.optimizer.dispatch(record(std::string("optimizer (") + name + ")"),
                                 OptimizerPush{g.elements, learningRate, 1.0f / (adam::kGridGradientScale * adam::kLossScale), emaDecay,
                                               adam::emaDebiasOld(emaDecay, g.steps), adam::emaDebiasNew(emaDecay, g.steps)},
                                 g.elements);
        };
        optimize(primGrid, "primary grid");
        if (anySpec) optimize(clsGrid, "cluster grid");
        // The MLPs' optimizer below is CPU work on what the NPU returned: the GPU does the grids meanwhile.
        if (settings.fewerSubmits && !options.perPass) flushAsync();
        else flush();

        t0 = std::chrono::steady_clock::now();
        const int64_t adamStart = Timeline::now();
        for (const Job& j : jobs)
        {
            j.mlp->step(j.net->weightGradient.data(), learningRate, emaDecay);
            backend->weightsChanged(j.spec);
        }
        timings.push_back({"optimizer (MLPs, CPU)", msSince(t0)});
        if (Timeline* tl = recording()) tl->host(Timeline::kCpu, "cpu", "MLP optimizer: Adam + EMA, weights to the NPU", adamStart, Timeline::now());
        trainSteps++;
    }

    // What Falcor sets anew every frame in a call's uniform block, for the frames after the baked
    // one (which runs with the values Falcor had): the frame counter that seeds the samplers, and
    // what depends on the sample counts the host knows at that point (NeuralRadiosity.cpp).
    void prepare(Call& call, uint32_t dims[3])
    {
        beforeCall(call);
        // The panel's switches, where Falcor puts them (NeuralRadiosity.cpp). Untouched, they are the baked values.
        if (call.pass == "SampleRHS")
        {
            if (hasLights) setMember(call, "useNEE", (uint32_t)(settings.useNEE ? 1 : 0));
            setMember(call, "maxGlossyBounces", settings.rhsGlossyBounces);
            setMember(call, "queryGlossyFallback", (uint32_t)((settings.diffTrainOnGlossy || settings.rhsGlossyBounces == 0) ? 1 : 0));
        }
        else if (call.pass == "RandomSmooth")
        {
            setMember(call, "diffTrainOnGlossy", (uint32_t)(settings.diffTrainOnGlossy ? 1 : 0));
        }
        else if (call.pass == "SpecPrimary" || call.pass == "ClusterSpatialReuse" || call.pass == "MirrorAlbedoHalf")
        {
            setMember(call, "enableMirrorAlbedo", (uint32_t)(settings.mirrorAlbedo ? 1 : 0));
            setMember(call, "envColorEncoding", settings.envColorEncoding);
        }
        else if (call.pass == "PostFXAAPass")
        {
            setMember(call, "enableFXAA", (uint32_t)(settings.fxaa ? 1 : 0));
        }
        else if (call.pass == "TrainSample")
        {
            // NeuralRadiosity::trainSamplePass: this frame writes poolSeenPerFrame slots from the cursor on and
            // reads the slots written before. The runtime's ring starts empty whatever frame was baked.
            const uint64_t written = (uint64_t)poolSeenFrames * poolSeenPerFrame;
            const bool full = written >= poolSeenCapacity;
            const uint32_t cursor = (uint32_t)(written % poolSeenCapacity);
            setMember(call, "seenCursor", cursor);
            setMember(call, "seenCount", full ? poolSeenCapacity - poolSeenPerFrame : (uint32_t)written);
            setMember(call, "seenBase", full ? (cursor + poolSeenPerFrame) % poolSeenCapacity : 0u);
            poolSeenFrames++;
        }
        // The scene bounds, which positions are normalised by, follow the animation.
        if (bake.track.samples > 0)
        {
            if (void* at = passMember(call, "bboxMin", 12)) std::memcpy(at, bounds, 12);
            if (void* at = passMember(call, "bboxMax", 12)) std::memcpy(at, bounds + 3, 12);
        }
        const std::string block = "g" + call.pass;
        auto set = [&](const char* member, uint32_t value) {
            if (bake.hasUniform(call, block, member)) bake.setUniform(call, block, member, value);
        };
        // The frame counter seeds the samplers. The baked frame keeps Falcor's own uniforms unless it
        // is replayed as another frame.
        const uint32_t firstCount = options.frameCount >= 0 ? (uint32_t)options.frameCount : bake.frameCount;
        const uint32_t frame = recFrame;   // the frame this call belongs to: the next one inside startNext
        if (frame > 0 || firstCount != bake.frameCount)
        {
            set("batchCount", firstCount + frame);
            set("frameCount", firstCount + frame);
        }
        // Whether there is a history to reproject from (the baked frame keeps what Falcor had), and the
        // frame the camera stops in (NeuralRadiosity::clusterReprojectPass).
        if (call.pass == "ClusterReproject" && frame > 0)
        {
            set("historyValid", clusterHistoryValid ? 1u : 0u);
            set("startFixedOnStop", clusterClock.viewJustStopped && startFixedOnStop ? 1u : 0u);
        }
        // What the pass counts on the CPU (NeuralRadiosity::coneTraceScreenPass, clusterSpatialReusePass).
        if (call.pass == "ConeTraceScreen" && frame > 0)
        {
            const ClusterClock& k = clusterClock;
            set("visibilityFrame", k.visibilityFrame);
            set("visibilityFrameAdvanced", k.visibilityFrameAdvanced ? 1u : 0u);
            set("checkFrequency", k.checkFrequency && k.frequencyFrames > 0 ? 1u : 0u);
            set("frequencySurveyFrame", k.frequencySurveyFrame());
        }
        if (call.pass == "ClusterSpatialReuse" && frame > 0) setMember(call, "motionFarWeightStrength", clusterClock.motionFarWeightStrength());
        auto it = batches.find(call.batch);
        if (it == batches.end()) return;
        const Batch& b = it->second;
        // The passes of the window loop get their rows from the loop. Where CompactPass was recorded it
        // is the first window's, dispatched before the host knows the counts: both sizes are the
        // window's capacity and the shader takes the specular count from the GPU's counter.
        if (call.pass == "CompactPass" && bake.hasUniform(call, block, "firstWindow"))
        {
            setWindow(call, b, Window{0, b.ioCapacity(), 0, b.ioCapacity()}, true);
            return;
        }
        if (windowed && (call.pass == "ResolvePass" || call.pass == "ClusterSpatialReuse")) return;
        if (frame == 0) return;
        set("diffSize", b.diffSize);
        set("specSize", b.specSize);
        set("diffColorOffset", b.diffOutputOffset(b.specSize));
        if (call.pass == "ConeTrace")
        {
            const uint32_t groups = specDispatchItems(b.specSize, b.size);
            set("dispatchGroupCount", groups);
            dims[0] = groups * bake.passes.at(call.pass).group[0];
        }
        else if (call.pass == "SpecPrimary")
        {
            dims[0] = specDispatchItems(b.specSize, b.size);
            set("dispatchThreadCount", dims[0]);
        }
        else if (call.pass == "ConeTraceScreen" || call.pass == "ClusterSpatialReuse")
        {
            dims[0] = b.specSize;   // read back just before (host step readcounts), as on the desktop
        }
    }

    /// The rows of a window in the uniforms of one of the loop's passes (NeuralRadiosity::compactPass,
    /// clusterSpatialReusePass, resolvePass).
    void setWindow(Call& call, const Batch& b, const Window& w, bool first)
    {
        const std::string block = "g" + call.pass;
        auto set = [&](const char* member, uint32_t value) {
            if (bake.hasUniform(call, block, member)) bake.setUniform(call, block, member, value);
        };
        set("specBegin", w.specBegin);
        set("specSize", w.specCount);
        set("diffBegin", w.diffBegin);
        set("diffSize", w.diffCount);
        set("diffOffset", b.diffInputOffset(w.specCount));        // CompactPass: the first diffuse row of the input
        set("diffColorOffset", b.diffOutputOffset(w.specCount));  // ResolvePass: of the output
        set("firstWindow", first ? 1u : 0u);
    }

    /// RuntimeOptions::uniforms, after everything else that sets this call's uniforms.
    void overrideUniforms(Call& call)
    {
        for (const RuntimeOptions::Uniform& u : options.uniforms)
            if (u.pass == call.pass && bake.hasUniform(call, "g" + call.pass, u.member)) bake.setUniform(call, "g" + call.pass, u.member, u.bits);
    }

    /// `windowNote`: which window, in the call's label, when the render batch has more than one.
    void dispatchWindowCall(Call& call, const Batch& b, const Window& w, uint32_t items, const std::string& windowNote)
    {
        const RecordTime recordTime{call.pass};
        uint32_t dims[3] = {call.dims[0], call.dims[1], call.dims[2]};
        prepare(call, dims);
        setWindow(call, b, w, false);
        overrideUniforms(call);
        if (items != UINT32_MAX) dims[0] = items;
        if (dims[0] == 0) return;
        bake.dispatch(record(call.pass, std::string(), callLabel(call) + windowNote), call, dims[0], dims[1], dims[2],
                      call.pass == "ClusterSpatialReuse" && clusterAlternate);
        if (options.perPass) flush();
    }

    /// NeuralRadiosity::render's loop over the windows of the render batch, for this frame's counts
    /// (read at "readcounts render"). `index` is the host step "windows <capacity>"; returns the index
    /// of "endwindows". The recorded steps in between are the baked frame's loop: its calls are the
    /// templates, and a "train" step among them is the frame's training step, deferred to the first
    /// window's network sync.
    size_t runWindows(size_t index, bool trainPart)
    {
        const uint32_t capacity = (uint32_t)std::stoul(bake.program[index].host.at(1));
        size_t end = index + 1;
        std::string trainBatch;
        for (; end < bake.program.size(); end++)
        {
            const Step& s = bake.program[end];
            if (s.isCall) continue;
            if (s.host[0] == "endwindows") break;
            if (s.host[0] == "train") trainBatch = s.host.at(1);
        }
        if (end == bake.program.size()) fail("the bake's render windows have no end");
        Batch& b = batches.at("render");
        if (capacity == 0) fail("the bake's render windows have no capacity");
        bool pendingTrain = trainPart && !trainBatch.empty();
        const uint32_t total = b.specSize + b.diffSize;
        const uint32_t windows = std::max(1u, (total + capacity - 1) / capacity);
        uint32_t begin = 0;
        do
        {
            const uint32_t count = std::min(total - begin, capacity);
            Window w;
            w.specBegin = std::min(begin, b.specSize);
            w.specCount = std::min(count, b.specSize - w.specBegin);
            w.diffBegin = begin - w.specBegin;
            w.diffCount = count - w.specCount;
            const std::string windowNote = windows > 1 ? format(", window %u of %u", begin / capacity + 1, windows) : std::string();
            if (begin != 0) dispatchWindowCall(*windowCompact, b, w, UINT32_MAX, windowNote);
            if (w.specCount != 0)
            {
                if (!windowSpatial) fail("the bake has no ClusterSpatialReuse call for a frame with specular pixels");
                dispatchWindowCall(*windowSpatial, b, w, w.specCount, windowNote);
            }
            lastWindowNow = begin + count >= total;
            // An empty render window still owes the online optimizer its update.
            if (count != 0 || pendingTrain)
            {
                // The host and the networks read what the passes wrote: train() and inferRows() wait where
                // they hand over (with fewerSubmits not here as well, where nothing is read yet).
                if (!settings.fewerSubmits) flush();
                if (pendingTrain)
                {
                    if (training) trainStep(batches.at(trainBatch));
                    pendingTrain = false;
                }
                if (count != 0) inferRows(b, w.specCount, w.diffCount);
            }
            lastWindowNow = false;
            lookupNow();   // if no network ran that it could go beside: ResolvePass shows what it writes
            dispatchWindowCall(*windowResolve, b, w, UINT32_MAX, windowNote);
            begin += count;
        } while (begin < total);
        return end;
    }

    /// The part of a frame before its program: the scene as it is `seconds` later, the camera's history, the
    /// clocks. For the frame `recFrame`, whose mode it latches (trainPart, renderPart).
    void startFrame(double seconds)
    {
        updateScene(seconds);
        // What the camera was in the last frame is this frame's "previous" camera, whichever way
        // the scene got its camera for this frame (the bake, a track sample, the caller).
        if (recFrame > 0 && haveLastCamera) bake.setCameraHistory(lastCamera);
        if (clearClusterHistory && clusterReuse) clearHistoryNow();
        // The pass's CPU-side counters for this frame; the baked frame ran with Falcor's.
        if (clusterReuse && recFrame > 0) clusterClock.advance(geometryMoved, bake.viewChanged(), clusterHistoryValid);
        if (Timeline* t = recording()) t->value(recFrame == frame ? "viewChanged" : "nextViewChanged", recFrame > 0 && bake.viewChanged() ? 1.0 : 0.0);
        const RenderMode mode = settings.mode;
        trainPart = mode == RenderMode::Train || mode == RenderMode::OnlineTrain;
        renderPart = mode == RenderMode::Render || mode == RenderMode::OnlineTrain;
        // Falcor updates the schedule before the frame's training step, with the events since the
        // last training frame; the baked frame keeps its values.
        if (trainPart && hasTrainPart)
        {
            if (useSchedule && recFrame > 0) schedule.advance(pendingEvents);
            pendingEvents = 0;
        }
    }

    /// A step the host has to wait for the GPU at (or does work of its own): where a frame's early part ends.
    bool waitsForHost(const Step& step)
    {
        if (step.isCall) return false;
        const std::string& what = step.host[0];
        if (what == "infer") return !knownEmpty(batches.at(step.host[1]));
        if (what == "clearcounts" || what == "prefixsum") return options.cpuPrefixSum;
        return what == "train" || what == "readcounts" || what == "windows";
    }

    /// Runs the recorded program from step `from`. `early`: only as far as the host need not wait, recording
    /// the passes without submitting them; returns the step to go on from.
    size_t runProgram(size_t from, bool early)
    {
        for (size_t index = from; index < bake.program.size(); index++)
        {
            const Step& step = bake.program[index];
            // The training samples come from this frame's G-buffer where the bake takes them from the screen:
            // the render steps before the sampling call run in a frame that only trains as well.
            const bool forSamples = poolSampling && trainPart && !renderPart && index < poolSampleStep && !isTrainStep(step) &&
                                    !(step.isCall && bake.calls.at(step.step).pass == "DiffuseLookup");
            if (!(isTrainStep(step) ? trainPart : renderPart) && !forSamples) continue;
            if (early && waitsForHost(step)) return index;
            if (step.isCall)
            {
                Call& call = bake.calls.at(step.step);
                const RecordTime recordTime{call.pass};
                if (bake.passes.at(call.pass).raster)
                {
                    // A draw of the scene as it is now (NeuralRadiosity::gbufferRasterPass).
                    // Measuring aid: with --per-pass, NCR_BENCH_REPEAT=K records the draw K times in its command
                    // buffer. A submit alone costs 1.2-1.5 ms on the phone, so a pass's own time is the
                    // difference of two runs: (time with K - time with 1) / (K - 1).
                    const int repeat = options.perPass && std::getenv("NCR_BENCH_REPEAT") ? std::max(1, std::atoi(std::getenv("NCR_BENCH_REPEAT"))) : 1;
                    beforeCall(call);
                    const std::string times = repeat > 1 ? " x" + std::to_string(repeat) : "";
                    VkCommandBuffer c = record(call.pass + times, std::string(), callLabel(call) + times);
                    for (int r = 0; r < repeat; r++) bake.draw(c, call);
                    if (options.perPass) flush();
                    continue;
                }
                if (!settings.postFilter && (call.pass == "PostFilterPass" || call.pass == "PostFXAAPass" || call.pass == "IsolatedHighlightPass"))
                    continue;
                // NeuralRadiosity::render runs the half-resolution mirror rays only with Mirror Albedo on.
                if (!settings.mirrorAlbedo && call.pass == "MirrorAlbedoHalf") continue;
                uint32_t dims[3] = {call.dims[0], call.dims[1], call.dims[2]};
                prepare(call, dims);
                overrideUniforms(call);
                if (call.pass == "ConeTrace")
                {
                    // One thread group per specular sample, and a group strides over further samples when
                    // there are fewer groups than samples. The desktop takes any number of groups; the phone
                    // runs 65,535 per dimension at most, so the count is capped and the shader told the stride.
                    const uint32_t groupSize = bake.passes.at(call.pass).group[0];
                    const uint32_t groups = std::min(bake.getUniform<uint32_t>(call, "gConeTrace", "dispatchGroupCount"), dev.maxGroupCount[0]);
                    bake.setUniform(call, "gConeTrace", "dispatchGroupCount", groups);
                    dims[0] = groups * groupSize;
                }
                if (call.pass == "ClusterReproject")
                {
                    // The history pairs swap roles every frame the cluster passes run (mClusterHistoryWriteIdx).
                    clusterAlternate = (clusterRuns & 1u) != 0;
                    clusterRuns++;
                    clusterHistoryValid = true;   // after this frame; prepare() has given the pass the value before it
                }
                if (dims[0] == 0) continue;   // nothing to do (a frame without specular pixels)
                if (call.pass == "DiffuseLookup" && settings.parallelLookup && useTiles && !options.perPass)
                {
                    // Not here: beside the networks (lookupBeside), or before ResolvePass if none runs.
                    (early ? earlyLookup : deferredLookup) = &call;
                    continue;
                }
                if (call.pass == "ResolvePass") lookupNow();
                const bool clusterCall = call.pass == "ClusterReproject" || call.pass == "ConeTraceScreen" || call.pass == "ClusterSpatialReuse";
                {
                    // The same aid for the two compute passes a G-buffer comes from, or, with NCR_BENCH_PASS=<name>,
                    // for that pass alone (one whose dispatch can be repeated: it must not count on from its own output).
                    const char* benchPass = std::getenv("NCR_BENCH_PASS");
                    const bool bench = options.perPass && std::getenv("NCR_BENCH_REPEAT") &&
                                       (benchPass && *benchPass ? call.pass == benchPass
                                                                : call.pass == "GBufferFinish" || call.pass == "FirstSmoothPass" || call.pass == "DiffuseLookup");
                    const int repeat = bench ? std::max(1, std::atoi(std::getenv("NCR_BENCH_REPEAT"))) : 1;
                    const std::string times = repeat > 1 ? " x" + std::to_string(repeat) : "";
                    VkCommandBuffer c = record(call.pass + times, std::string(), callLabel(call) + times);
                    for (int r = 0; r < repeat; r++) bake.dispatch(c, call, dims[0], dims[1], dims[2], clusterCall && clusterAlternate);
                }
                if (options.perPass) flush();
                continue;
            }
            const std::string& what = step.host[0];
            if (what == "clearcounts" && !options.cpuPrefixSum)
            {
                // On the GPU, in order with the calls around it: nothing has to wait for the host.
                VkCommandBuffer c = record("clear counts (" + step.host[1] + ")");
                countsPending.insert(step.host[1]);
                vkCmdFillBuffer(c, bake.buffer(step.host[1] + ".counts").buffer, 0, 2 * sizeof(uint32_t), 0);
                VkMemoryBarrier barrier = {VK_STRUCTURE_TYPE_MEMORY_BARRIER};
                barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
                vkCmdPipelineBarrier(c, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &barrier, 0, nullptr, 0, nullptr);
            }
            else if (what == "prefixsum" && !options.cpuPrefixSum)
            {
                prefixSumGpu(step.host[1], step.host[2] == "spec", (uint32_t)std::stoul(step.host[3]));
            }
            else if (what == "clearcounts")
            {
                flush();
                std::memset(bake.buffer(step.host[1] + ".counts").data, 0, 2 * sizeof(uint32_t));
            }
            else if (what == "prefixsum")
            {
                flush();
                const auto t0 = std::chrono::steady_clock::now();
                const int64_t hostStart = Timeline::now();
                const bool spec = step.host[2] == "spec";
                const uint32_t count = (uint32_t)std::stoul(step.host[3]);
                uint32_t* counts = bake.buffer(step.host[1] + ".counts").as<uint32_t>();
                counts[spec ? 1 : 0] = prefixSum(bake.buffer(step.host[1] + (spec ? ".specIndex" : ".diffIndex")).as<uint32_t>(), count);
                timings.push_back({"prefix sum on the CPU (" + step.host[1] + ", " + step.host[2] + ")", msSince(t0)});
                if (Timeline* tl = recording()) tl->host(Timeline::kCpu, "cpu", "prefix sum on the CPU (" + step.host[1] + ")", hostStart, Timeline::now());
            }
            else if (what == "infer")
            {
                Batch& b = batches.at(step.host[1]);
                if (settings.fewerSubmits && !options.perPass && knownEmpty(b))
                {
                    // No row can be there: nothing to read back, nothing to encode, nothing to wait for.
                    b.diffSize = b.specSize = 0;
                    emptyBatchChecks.push_back({&b, 0});
                }
                else
                {
                    flush();   // the host reads the counts
                    infer(b);
                }
            }
            else if (what == "train")
            {
                if (training) trainStep(batches.at(step.host[1]));   // waits for the counts itself
                else if (!settings.fewerSubmits) flush();
            }
            else if (what == "readcounts")
            {
                // The passes that follow are dispatched for this frame's count. Where the frame's first passes
                // went to the GPU early, only they are waited for: the frame before may still have its last ones there.
                if (earlySerial != 0 && cb == VK_NULL_HANDLE)
                {
                    waitFor(earlySerial);
                    countsPending.clear();
                }
                else flush();
                earlySerial = 0;
                readCounts(batches.at(step.host[1]));
                // The training batch is complete and its counts are readable now: its inputs can be encoded
                // here, ahead of the cluster passes, which then run beside the NPU (trainStep).
                if (index == earlyTrainStep && trainPart && training && settings.fewerSubmits && settings.trainBesideCluster && !options.perPass)
                {
                    trainEarly = true;
                    trainInputsSerial = trainPrepare(batches.at(earlyTrainBatch)) ? flushAsync() : 0;
                }
            }
            else if (what == "saveprev")
            {
                savePreviousFrame();
            }
            else if (what == "windows")
            {
                index = runWindows(index, trainPart);
            }
            else if (what == "endwindows")
            {
                // The end of a loop that was not run: only its training step was (Train mode).
            }
            else if (what == "clearstats")
            {
                // NeuralRadiosity::coneTraceScreenPass clears the ray budget's counters before every dispatch.
                if (hasStats)
                {
                    VkCommandBuffer c = record("clear ray-budget counters");
                    vkCmdFillBuffer(c, bake.buffer("cluster.farValidationStats").buffer, 0, VK_WHOLE_SIZE, 0);
                    VkMemoryBarrier barrier = {VK_STRUCTURE_TYPE_MEMORY_BARRIER};
                    barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                    barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
                    vkCmdPipelineBarrier(c, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &barrier, 0, nullptr, 0, nullptr);
                }
            }
            else
            {
                fail("unknown host step " + what);
            }
        }
        return bake.program.size();
    }

    /// The buffers and textures the next frame's first passes write and this frame's last passes still read
    /// get a second instance (once). False, with a line that says why, when the recorded frame shares
    /// something between the two that cannot have one.
    bool makeTwins(size_t earlyEnd)
    {
        if (twinsMade || twinsRefused) return twinsMade;
        auto bound = [&](const Call& c, std::set<uint32_t>& textures, std::set<uint32_t>& buffers) {
            for (const Element& e : c.elements)
            {
                if (e.kind == "texture") textures.insert(e.id);
                if (e.kind == "buffer") buffers.insert(e.id);
            }
            for (uint32_t target : c.targets) textures.insert(target);
        };
        // The first passes: the program up to where the host is needed. The last ones: after the last step the
        // host is needed at, and what the runtime adds to them (the outputs' rows, the previous-frame copies,
        // the picture the caller shows).
        std::set<uint32_t> earlyTextures, earlyBuffers, lateTextures, lateBuffers;
        size_t lastWait = 0;
        for (size_t i = 0; i < bake.program.size(); i++)
            if (waitsForHost(bake.program[i]) || (!bake.program[i].isCall && bake.program[i].host[0] == "infer")) lastWait = i;
        std::string lateScene;
        for (size_t i = 0; i < bake.program.size(); i++)
        {
            if (!bake.program[i].isCall) continue;
            const Call& c = bake.calls.at(bake.program[i].step);
            if (i < earlyEnd) bound(c, earlyTextures, earlyBuffers);
            if (i > lastWait)
            {
                bound(c, lateTextures, lateBuffers);
                if (scenePasses.count(c.pass) != 0) lateScene = c.pass;
            }
        }
        for (const char* path : {"gDir", "gNormal", "gPos", "gRoughness"}) lateTextures.insert(bake.textureBoundAs(path));
        lateTextures.insert(outputTexture);
        for (const char* role : {"render.specActive", "render.specColor", "render.diffColor"})
            if (bake.hasBuffer(role)) lateBuffers.insert(bake.named.at(role));
        std::set<uint32_t> textures, buffers;
        for (uint32_t id : earlyTextures) if (lateTextures.count(id) != 0) textures.insert(id);
        for (uint32_t id : earlyBuffers) if (lateBuffers.count(id) != 0) buffers.insert(id);
        // What may have a second instance: a texture the frame writes anew (not one the runtime keeps from
        // frame to frame), a buffer of the render batch.
        std::string refused = lateScene.empty() ? "" : lateScene + " among the frame's last passes reads the scene";
        for (uint32_t id : textures)
            if (!bake.textures.at(id).storage || bake.textureKept[id]) refused = format("texture %u is kept from frame to frame", id);
        for (uint32_t id : buffers)
        {
            bool renderBatch = false;
            for (const auto& [role, named] : bake.named) renderBatch = renderBatch || (named == id && role.rfind("render.", 0) == 0);
            if (!renderBatch || bake.bufferSwap.count(id) != 0) refused = format("buffer %u is not the render batch's own", id);
        }
        if (!refused.empty())
        {
            std::printf("early next frame: not with this bake (%s)\n", refused.c_str());
            twinsRefused = true;
            return false;
        }
        settle();   // nothing on the GPU while descriptor sets are made
        bake.makeTwins(textures, buffers);
        size_t bytes = 0;
        for (uint32_t id : textures) bytes += (size_t)bake.textures.at(id).width * bake.textures.at(id).height * bake.textures.at(id).bytesPerPixel;
        for (uint32_t id : buffers) bytes += (size_t)bake.buffers.at(id).size;
        std::printf("early next frame: a second instance of %zu textures and %zu buffers (%.1f MB), so that a frame's first passes can run "
                    "before the last passes of the frame before it\n", textures.size(), buffers.size(), (double)bytes / (1024.0 * 1024.0));
        twinsMade = true;
        return true;
    }

    /// Whether the next frame's first passes can go to the GPU now, from inside this frame (startNext).
    bool canStartNext()
    {
        if (!nextInput || !*nextInput || !leaveTailNow || nextStarted || recordingEarly) return false;
        if (!settings.fewerSubmits || !settings.frameOverlap || !settings.earlyNextFrame || options.perPass || options.cpuPrefixSum || !useTiles) return false;
        if (twinsRefused || clearClusterHistory) return false;
        // The scene's update must not need the GPU (a moving geometry's acceleration structure is rebuilt there
        // and waited for), and the next frame must render as this one does.
        if (bake.track.movesGeometry && settings.animate) return false;
        const RenderMode mode = settings.mode;
        if (!(mode == RenderMode::Render || mode == RenderMode::OnlineTrain) || !renderPart) return false;
        return true;
    }

    /// The next frame's start and first passes, from inside this frame: recorded and handed to the GPU behind
    /// what this frame has there, ahead of this frame's own last passes.
    void startNext()
    {
        // First whether it can be done at all, before anything of the next frame is touched: the passes up to
        // the first step that needs the host, and the second instances they write into.
        size_t end = 0;
        while (end < bake.program.size() && !waitsForHost(bake.program[end])) end++;
        if (end == 0 || !makeTwins(end)) return;
        // This frame's passes that read the scene must be done before the scene changes (the cluster passes).
        waitFor(lastSceneSerial);
        const bool nowTrain = trainPart, nowRender = renderPart;
        recFrame = frame + 1;
        if (gTimeline) gTimeline->owner = recFrame;
        // The scene block still holds this frame's camera: the next frame's "previous" one.
        lastCamera = bake.cameraHistory();
        haveLastCamera = true;
        const double seconds = (*nextInput)();
        startFrame(seconds);
        nextTrainPart = trainPart;
        nextRenderPart = renderPart;
        if (renderPart)
        {
            bake.twin = (recFrame & 1u) != 0;
            recordingEarly = true;
            resumeIndex = runProgram(0, true);
            recordingEarly = false;
            earlySerial = flushAsync();
        }
        else
        {
            resumeIndex = 0;   // the scene is the next frame's already; its program starts when its frame() does
            earlySerial = 0;
        }
        nextStarted = true;
        recFrame = frame;
        if (gTimeline) gTimeline->owner = recFrame;
        bake.twin = twinsMade && (frame & 1u) != 0;
        trainPart = nowTrain;
        renderPart = nowRender;
    }

    void runFrame(double seconds, bool leaveTail, const std::function<double()>* next)
    {
        // What the frame before left on the GPU (leaveTail), if the caller did not wait for it. With
        // Settings::frameOverlap it goes on running beside this frame's start: the first wait of the frame
        // closes it (the queue runs in order), and beforeCall and record guard what it still uses.
        if (!carried) settle();
        timings.clear();
        recFrame = frame;
        if (gTimeline) gTimeline->owner = recFrame;
        bake.twin = twinsMade && (frame & 1u) != 0;
        size_t from = 0;
        if (nextStarted)
        {
            // The frame before started this one (startNext): its scene and clocks are set, its first passes are on the GPU.
            nextStarted = false;
            trainPart = nextTrainPart;
            renderPart = nextRenderPart;
            from = resumeIndex;
            deferredLookup = earlyLookup;
            earlyLookup = nullptr;
        }
        else
        {
            startFrame(seconds);
        }
        nextInput = next;
        leaveTailNow = leaveTail;
        lastWindowNow = false;
        runProgram(from, false);
        nextInput = nullptr;
        if (trainEarly) trainStep(*trainJobsBatch);   // prepared, and the recorded frame never came to its training step
        lookupNow();
        // The last passes write what only the next frame and the caller's display pass read, both on the GPU.
        if (leaveTail && settings.fewerSubmits && !options.perPass)
        {
            // The next frame's start writes the scene's data (camera, animation) and the uniform blocks of its
            // first calls: the tail may run beside it when it reads none of the former (carriedCalls: the latter).
            const bool beside = settings.frameOverlap && cb != VK_NULL_HANDLE && !groupReadsScene && (asyncGroups.empty() || nextStarted);
            if (beside) carriedCalls = groupCalls;
            carriedSerial = flushAsync();
            carried = beside;
        }
        else flush();
        if (!nextStarted)   // else the scene block holds the next frame's camera already, and startNext kept this one's
        {
            lastCamera = bake.cameraHistory();
            haveLastCamera = true;
        }
        outputTwin = bake.twin;
        lastFrameMs = 0.0;
        for (const auto& [name, ms] : timings) lastFrameMs += ms;
        frame++;
    }

    void finishFrame()
    {
        const size_t before = timings.size();
        settle();
        for (size_t i = before; i < timings.size(); i++) lastFrameMs += timings[i].second;
    }
};

Runtime::Runtime(Device& dev, const std::string& bakeDir, const std::string& model, const RuntimeOptions& options)
    : s(std::make_unique<State>(dev, bakeDir, model, options))
{
}

Runtime::~Runtime()
{
    // What a frame left on the GPU (leaveTail) must be done before the resources go.
    if (s) vkDeviceWaitIdle(s->dev.device);
}

void Runtime::frame(double seconds, bool leaveTail, const std::function<double()>& nextFrame) { s->runFrame(seconds, leaveTail, nextFrame ? &nextFrame : nullptr); }
bool Runtime::nextFrameStarted() const { return s->nextStarted; }
void Runtime::finishFrame() { s->finishFrame(); }
bool Runtime::tailCarried() const { return s->carried; }
uint32_t Runtime::framesDone() const { return s->frame; }
uint32_t Runtime::width() const { return s->bake.width; }
uint32_t Runtime::height() const { return s->bake.height; }
uint32_t Runtime::bakedFrame() const { return s->bake.frameCount; }
double Runtime::lastFrameMs() const { return s->lastFrameMs; }
const std::vector<std::pair<std::string, double>>& Runtime::lastTimings() const { return s->timings; }
const Texture& Runtime::outputImage() const
{
    // Of the last finished frame: a frame writes the instance of its parity (Settings::earlyNextFrame).
    auto second = s->bake.textureTwin.find(s->outputTexture);
    return s->bake.textures.at(s->outputTwin && second != s->bake.textureTwin.end() ? second->second : s->outputTexture);
}
bool Runtime::trains() const { return s->training; }
uint32_t Runtime::trainSteps() const { return s->trainSteps; }
TrainSchedule& Runtime::schedule() { return s->schedule; }
const TrainSchedule& Runtime::schedule() const { return s->schedule; }
uint32_t Runtime::lastEvents() const { return s->lastEvents; }
Settings& Runtime::settings() { return s->settings; }
const Settings& Runtime::settings() const { return s->settings; }
bool Runtime::hasPostFilter() const { return s->hasPostFilter; }
bool Runtime::hasLights() const { return s->hasLights; }
bool Runtime::hasRenderPath() const { return s->hasRenderPath; }
bool Runtime::clusterReuse() const { return s->clusterReuse; }
bool Runtime::diffuseBaked() const { return s->diffuseBaked; }
bool Runtime::primaryRaster() const
{
    for (const auto& [name, p] : s->bake.passes)
        if (p.raster) return true;
    return false;
}

std::string Runtime::rasterSummary() const
{
    if (!primaryRaster() || s->bake.sceneTriangles == 0) return "";
    return format("G-buffer draw: %u of %zu geometry instances and %llu of %llu triangles could be in view (the last frame)",
                  s->bake.drawnGeometries, s->bake.geometry.size(), (unsigned long long)s->bake.drawnTriangles, (unsigned long long)s->bake.sceneTriangles);
}

const char* Runtime::clusterMode() const
{
    if (!s->clusterReuse) return "K-Means";
    if (s->bake.value("cluster.standalone", 0) != 0) return "ClusterRolling";
    return s->bake.value("cluster.fixedDirections", 0) != 0 ? "ClusterReuse+Rolling" : "ClusterReuse";
}
void Runtime::clearHistory() { s->clearClusterHistory = true; }
const ClusterClock& Runtime::clusterClock() const { return s->clusterClock; }
bool Runtime::animated() const { return s->bake.track.samples > 0; }
double Runtime::animationLength() const { return s->bake.track.loopSeconds; }
double Runtime::animationTime() const { return s->animationTime; }
uint32_t Runtime::trackSamples() const { return s->bake.track.samples; }
double Runtime::trackRate() const { return s->bake.track.rate; }
void RuntimeOptions::addUniforms(const std::string& text)
{
    std::istringstream parts(text);
    std::string part;
    while (std::getline(parts, part, ','))
    {
        const size_t dot = part.find('.'), colon = part.find(':');
        if (dot == std::string::npos || colon == std::string::npos || dot > colon) fail("a uniform is <pass>.<member>:<value>, not " + part);
        Uniform u;
        u.pass = part.substr(0, dot);
        u.member = part.substr(dot + 1, colon - dot - 1);
        const std::string value = part.substr(colon + 1);
        if (!value.empty() && value.back() == 'u')
        {
            u.bits = (uint32_t)std::stoul(value.substr(0, value.size() - 1));
        }
        else
        {
            const float f = std::stof(value);
            std::memcpy(&u.bits, &f, 4);
        }
        std::printf("uniform %s.%s is %s in every frame\n", u.pass.c_str(), u.member.c_str(), value.c_str());
        uniforms.push_back(u);
    }
}

uint32_t Runtime::trackSample() const { return s->sample; }
uint32_t Runtime::glossyPixels() const { return s->glossyPixels; }

void Runtime::setAnimationTime(double seconds)
{
    if (s->bake.track.samples == 0) return;
    s->animationTime = std::fmod(std::max(seconds, 0.0), s->bake.track.loopSeconds);
}

CameraPose Runtime::camera() const { return s->poseApplied ? s->appliedPose : s->bake.camera(); }

double Runtime::bakeValue(const std::string& name, double fallback) const { return s->bake.value(name, fallback); }

bool Runtime::sceneBounds(float minMax[6]) const
{
    if (s->bake.track.samples > 0)
    {
        std::memcpy(minMax, s->bounds, sizeof(s->bounds));
        return true;
    }
    for (auto& [step, call] : s->bake.calls)
    {
        void* low = s->passMember(call, "bboxMin", 12);
        void* high = s->passMember(call, "bboxMax", 12);
        if (!low || !high) continue;
        std::memcpy(minMax, low, 12);
        std::memcpy(minMax + 3, high, 12);
        return true;
    }
    return false;
}

void Runtime::setCamera(const CameraPose& pose)
{
    s->setPose = pose;
    s->poseSet = true;
}

namespace
{
/// The settings by name: where each lives, and how a number becomes its value.
struct Named
{
    const char* name;
    double (*get)(const Settings&, const TrainSchedule&);
    void (*set)(Settings&, TrainSchedule&, double);
};
#define NCR_SETTING(name, expression, type) \
    {name, [](const Settings& s, const TrainSchedule& t) { (void)s; (void)t; return (double)(expression); }, \
     [](Settings& s, TrainSchedule& t, double v) { (void)s; (void)t; expression = (type)v; }}
#define NCR_SWITCH(name, expression) \
    {name, [](const Settings& s, const TrainSchedule& t) { (void)s; (void)t; return (expression) ? 1.0 : 0.0; }, \
     [](Settings& s, TrainSchedule& t, double v) { (void)s; (void)t; expression = v != 0.0; }}
const Named kNamed[] = {
    {"mode", [](const Settings& s, const TrainSchedule&) { return (double)(uint32_t)s.mode; },
     [](Settings& s, TrainSchedule&, double v) { s.mode = (RenderMode)std::min((uint32_t)std::max(v, 0.0), 3u); }},
    NCR_SWITCH("useNEE", s.useNEE),
    NCR_SETTING("rhsGlossyBounces", s.rhsGlossyBounces, uint32_t),
    NCR_SWITCH("diffTrainOnGlossy", s.diffTrainOnGlossy),
    NCR_SWITCH("mirrorAlbedo", s.mirrorAlbedo),
    NCR_SETTING("envColorEncoding", s.envColorEncoding, uint32_t),
    NCR_SWITCH("postFilter", s.postFilter),
    NCR_SWITCH("fxaa", s.fxaa),
    NCR_SWITCH("animate", s.animate),
    NCR_SWITCH("cameraAnimated", s.cameraAnimated),
    NCR_SETTING("timeScale", s.timeScale, float),
    NCR_SWITCH("parallelLookup", s.parallelLookup),
    NCR_SWITCH("keepCommandBuffers", s.keepCommandBuffers),
    NCR_SWITCH("fewerSubmits", s.fewerSubmits),
    NCR_SWITCH("trainBesideCluster", s.trainBesideCluster),
    NCR_SWITCH("encodePerTile", s.encodePerTile),
    NCR_SWITCH("frameOverlap", s.frameOverlap),
    NCR_SWITCH("earlyNextFrame", s.earlyNextFrame),
    NCR_SWITCH("trainSchedule", t.enabled),
    NCR_SETTING("trainLrHot", t.lrHot, float),
    NCR_SETTING("trainLrCold", t.lrCold, float),
    NCR_SETTING("trainEmaHot", t.emaHot, float),
    NCR_SETTING("trainEmaCold", t.emaCold, float),
    NCR_SETTING("trainInitialHotFrames", t.initialHotFrames, uint32_t),
    NCR_SETTING("trainHoldFrames", t.holdFrames, uint32_t),
    NCR_SETTING("trainCoolFrames", t.coolFrames, float),
    NCR_SETTING("trainCameraHeat", t.cameraHeat, float),
    NCR_SETTING("trainSceneHeat", t.sceneHeat, float),
    NCR_SETTING("trainLightMotionHeat", t.lightMotionHeat, float),
    NCR_SETTING("trainObjectMotionHeat", t.objectMotionHeat, float),
};
#undef NCR_SETTING
#undef NCR_SWITCH
}  // namespace

const std::vector<std::string>& Runtime::settingNames()
{
    static const std::vector<std::string> names = [] {
        std::vector<std::string> list;
        for (const Named& n : kNamed) list.push_back(n.name);
        return list;
    }();
    return names;
}

bool Runtime::set(const std::string& name, double value)
{
    for (const Named& n : kNamed)
    {
        if (name != n.name) continue;
        const bool wasAnimated = s->settings.cameraAnimated;
        n.set(s->settings, s->schedule, value);
        // What the bake cannot do stays as it is.
        if (!s->hasPostFilter) s->settings.postFilter = false;
        if (s->bake.track.samples == 0) s->settings.animate = s->settings.cameraAnimated = false;
        if (!s->hasRenderPath) s->settings.mode = s->settings.mode == RenderMode::Idle ? RenderMode::Idle : RenderMode::Train;
        else if (!s->hasTrainPart && s->settings.mode != RenderMode::Idle) s->settings.mode = RenderMode::Render;
        if (s->settings.cameraAnimated && !wasAnimated) s->reapplySample = true;
        return true;
    }
    return false;
}

double Runtime::get(const std::string& name) const
{
    for (const Named& n : kNamed)
        if (name == n.name) return n.get(s->settings, s->schedule);
    fail("no setting named " + name);
}

void Runtime::writeResults(const std::string& dir) const
{
    size_t written = 0;
    for (auto& [id, texture] : s->bake.textures)
    {
        if (!texture.storage) continue;
        const std::vector<char> data = s->dev.readTexture(texture);
        writeFile(dir + "/texture" + std::to_string(id) + ".bin", data.data(), data.size());
        written++;
    }
    for (auto& [id, buffer] : s->bake.buffers)
    {
        if (s->bake.bufferLoaded[id]) continue;
        writeFile(dir + "/buffer" + std::to_string(id) + ".bin", buffer.data, (size_t)buffer.size);
        written++;
    }
    std::printf("wrote %zu results to %s\n", written, dir.c_str());
}

void Runtime::saveCheckpoint(const std::string& path) const
{
    s->settle();   // the grids are read on the host
    const State& st = *s;
    if (!st.training) fail("saveCheckpoint: nothing was trained (the grids' masters live on the GPU only when training)");
    const float* masters[4] = {st.primGrid.master.as<float>(), st.clsGrid.master.as<float>(), st.diffNet.master.data(), st.specNet.master.data()};
    const uint16_t* emas[4] = {st.primGrid.inference.as<uint16_t>(), st.clsGrid.inference.as<uint16_t>(), st.diffNet.inference.data(),
                               st.specNet.inference.data()};
    st.checkpoint.save(path, masters, emas);
}

void Runtime::printSummary() const
{
    const State& st = *s;
    if (st.frame == 1)
    {
        // Single frame: the counts must be Falcor's.
        for (const auto& [role, b] : st.batches)
        {
            const uint32_t bakedDiff = (uint32_t)st.bake.value(role + ".diffSize"), bakedSpec = (uint32_t)st.bake.value(role + ".specSize");
            const uint32_t off = (b.diffSize > bakedDiff ? b.diffSize - bakedDiff : bakedDiff - b.diffSize) +
                                 (b.specSize > bakedSpec ? b.specSize - bakedSpec : bakedSpec - b.specSize);
            std::printf("samples (%s): %u diffuse, %u specular (Falcor: %u, %u) %s\n", role.c_str(), b.diffSize, b.specSize, bakedDiff, bakedSpec,
                        off == 0 ? "OK" : ("differs by " + std::to_string(off)).c_str());
        }
    }
    if (st.training)
        std::printf("training: %u steps; schedule now: heat %.4f, hold %u, learning rate %.6g, EMA decay %.6g\n", st.trainSteps, st.schedule.heat,
                    st.schedule.holdLeft, st.schedule.learningRate, st.schedule.emaDecay);
#ifdef __OHOS__
    if (auto* npu = dynamic_cast<const NnrtBackend*>(st.backend.get()))
    {
        std::printf("NPU inference: %u runs, %.1f ms inside RunSync (%.2f ms per tile), %.1f ms around it\n", npu->runs, npu->runMs,
                    npu->runs ? npu->runMs / npu->runs : 0.0, npu->copyMs);
        if (npu->trainRuns)
            std::printf("NPU training: %u runs, %.1f ms inside RunSync (%.2f ms per tile of %u), %.1f ms around it\n", npu->trainRuns,
                        npu->trainRunMs, npu->trainRunMs / npu->trainRuns, st.options.trainTile, npu->trainCopyMs);
    }
#endif
}

struct Display::State
{
    const Device& dev;
    VkDescriptorPool pool = VK_NULL_HANDLE;
    OwnPass pass;
    Buffer pixels;
    uint32_t width = 0, height = 0, bgra = 0;

    explicit State(const Device& device) : dev(device) {}
};

Display::Display(const Device& dev, const std::string& shaderDir, const Texture& hdr, bool bgra) : s(std::make_unique<State>(dev))
{
    s->width = hdr.width;
    s->height = hdr.height;
    s->bgra = bgra ? 1 : 0;
    s->pool = makeOwnPool(dev, 1, 1, 1);
    s->pass.create(dev, s->pool, shaderDir + "/Display.spv", {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER},
                   sizeof(DisplayPush), 64);
    s->pixels = dev.makeBuffer((VkDeviceSize)s->width * s->height * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT, true);
    dev.nameObject(s->pixels, "display pixels (8 bits)");
    s->pass.bindImage(dev, 0, hdr.storageView);
    s->pass.bind(dev, 1, s->pixels);
}

Display::~Display()
{
    vkDeviceWaitIdle(s->dev.device);
    s->pass.destroy(s->dev);
    vkDestroyDescriptorPool(s->dev.device, s->pool, nullptr);
    s->dev.destroy(s->pixels);
}

void Display::record(VkCommandBuffer cb) const
{
    s->pass.dispatch(cb, DisplayPush{s->width, s->height, s->bgra}, s->width * s->height);
    VkMemoryBarrier barrier = {VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    barrier.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_HOST_READ_BIT;
    vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &barrier, 0,
                         nullptr, 0, nullptr);
}

const Buffer& Display::pixels() const { return s->pixels; }
uint32_t Display::width() const { return s->width; }
uint32_t Display::height() const { return s->height; }
}  // namespace replay
