// The NCR runtime: runs the frames of a Falcor bake, rendering and training, without Falcor.
//
// The bake is a recorded frame of the NeuralRadiosity pass (ohos/tools/bake_pack.py): the compute-pass
// calls in the order Falcor executed them, each with its bindings and uniform values, and the steps
// Falcor did on the host in between (prefix sums, network inference, the training step). The runtime
// executes that program again and again as consecutive frames, with the same SPIR-V and scene data;
// the frame counter advances.
//
// Between frames the scene can change as it does on the desktop: an animated scene's bake carries a
// track (the scene's data over one loop of its animation), which is played back by time; the camera
// follows the track or is set by the caller; and the switches of the pass's panel (Settings) set the
// same uniforms the pass sets. The training schedule sees the same event classes as in Falcor.
//
// A bake of the cluster-reuse render path (the desktop's enableTemporalSpecReuse: ClusterReproject,
// ConeTraceScreen and ClusterSpatialReuse instead of the per-frame K-Means cone trace) has state that
// lives across frames, which the runtime keeps as the pass does: the per-pixel cluster history and
// lock state in ping-pong pairs, swapped every frame, the previous frame's G-buffer and specular mask
// (copied at the end of the render part) and the previous frame's camera matrices. Since the desktop's
// stage 4 snapshots (ver2-ver4) the path also has what NeuralRadiosity::execute counts on the CPU
// (ClusterClock) and three more buffers: the visibility check's recovery countdown (a third ping-pong
// pair), the frequency check's counters and the ray budget's counters, cleared every frame.
// Since the stage4-ver5 snapshot the render batch goes through the networks in windows (the recorded
// frame marks the loop, the runtime runs its own for each frame's counts), the online training step is
// recorded inside the first window, the Rolling modes keep a per-pixel depth bank, and Mirror Albedo
// has a pass of its own at half resolution.
//
// Shared by the command-line replayer (ncr_replay.cpp, Windows and the phone's shell) and the
// HarmonyOS app (ohos/app). Errors are thrown as std::runtime_error.
#pragma once
#include <functional>
#include "replay_vk.h"

#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace replay
{
struct RuntimeOptions
{
    /// Where the MLPs run: "tiles" (the phone's data path with the MLPs on the CPU), "npu" (OpenHarmony:
    /// the MLPs on the NPU through NNRt) or "rows" (the float32 reference, inference only).
    std::string networks = "tiles";
    std::string shaderDir = "shaders";   // the runtime's own SPIR-V (ohos/replay/shaders)
    std::string modelDir = "models";     // the NPU models (ohos/npu/export_models.py)
    /// Samples per tile of the training graph. 8192 puts the whole batch in one tile: an execution of
    /// the graph is about 95% fixed cost (on the Maleoon 935 a tile of 8192 takes 10.0 ms against 9.55 ms
    /// for one of 4096), and the gradients do not depend on the tile size, because train() scales the
    /// weight gradient and the grid scatter by trainTile / (samples * sampleWeight). The NPU needs
    /// ncr_<net>_train_<N>_fp16.om for the size chosen.
    uint32_t trainTile = 8192;
    float learningRate = 0.0f;           // > 0: fixed, instead of the training schedule
    float emaDecay = 0.0f;               // > 0: fixed, instead of the training schedule
    bool noTrain = false;                // skip the recorded training step
    bool copyTiles = false;              // npu: copy tiles to NNRt instead of sharing the memory
    bool cpuPrefixSum = false;           // the prefix sums on the CPU instead of a compute pass
    bool perPass = false;                // submit every call on its own (for its time)
    uint32_t lossInterval = 0;           // every N frames, print the loss of the first training tile
    std::string dumpTrainDir;            // non-empty: write the tensors of the first training step there
    int64_t frameCount = -1;             // >= 0: Falcor's frame count for the first frame, instead of the baked frame's

    /// Values for uniforms of a pass that win over the bake's and the runtime's own, for experiments:
    /// "<pass>.<member>:<value>,..." with a value like 2u (an unsigned integer) or 1.5 (a float).
    struct Uniform
    {
        std::string pass, member;
        uint32_t bits = 0;
    };
    std::vector<Uniform> uniforms;
    void addUniforms(const std::string& text);
};

/// NeuralRadiosity::RenderMode, with its values.
enum class RenderMode : uint32_t { Idle = 0, Render = 1, Train = 2, OnlineTrain = 3 };

/// What the desktop sets in the pass's panel (NeuralRadiosity::renderUI) and in Mogwai's scene and
/// time controls, as far as the runtime has it. The values start as they were in the baked frame, so
/// an untouched runtime replays the bake. They take effect in the next frame.
struct Settings
{
    /// Online Train trains and renders, Render only renders, Train only trains (with the baked
    /// shaders: the desktop's Train mode compiles ConeTrace for more rays, which a bake made in
    /// Online Train does not hold), Idle does neither.
    RenderMode mode = RenderMode::OnlineTrain;
    bool useNEE = true;               // "Use NEE"
    uint32_t rhsGlossyBounces = 0;    // "RHS Glossy Bounces"
    bool diffTrainOnGlossy = true;    // "Diffuse Trains On Glossy"
    bool mirrorAlbedo = true;         // "Mirror Albedo"
    uint32_t envColorEncoding = 1;    // "Env Color Encoding": 0 linear, 1 signed log, 2 log
    bool postFilter = true;           // "Post Filter"
    bool fxaa = true;                 // "FXAA"
    bool animate = true;              // the scene's animation plays (Mogwai's clock)
    bool cameraAnimated = true;       // the camera follows its path (the camera's "Animated" box); off: setCamera()
    float timeScale = 1.0f;           // animation seconds per second
    /// The runtime's own switch (the desktop has one GPU for both): the baked table's lookup for the
    /// rough pixels (the call DiffuseLookup) is handed to the GPU while the networks run on the NPU,
    /// instead of where the bake recorded it, after the G-buffer. Off: in the recorded place.
    bool parallelLookup = true;
    /// Each group of passes keeps its command buffer and is recorded into it again next frame. Freeing one
    /// gives the driver back the memory it allocated for the shaders bound in it, and on the phone getting
    /// the 64 MB of ConeTraceScreen again costs 28-44 ms of kernel time in about half the frames (see
    /// Runtime::State::record). Off: a fresh command buffer for every group, as before.
    bool keepCommandBuffers = true;
    /// The frame waits for the GPU only where the host or the NPU reads what the GPU wrote. A submit that
    /// is waited for costs the phone about 1.4 ms beyond the GPU's own time, and the recorded frame has
    /// more of them than the data needs, because it follows the places where Falcor syncs with CUDA
    /// (Runtime::State::flush has the list of what is left out). The commands, and their order on the
    /// GPU, are the same. Off: a wait at every recorded host step, as before.
    bool fewerSubmits = true;
    /// With fewerSubmits: the training step's inputs are encoded right after the render counts are read,
    /// before the cluster passes instead of after them, and the cluster passes (and the table's lookup)
    /// are handed to the GPU when the NPU starts on the gradients: the GPU does them while the NPU
    /// trains. The two do not share data (the training step reads the LHS batch and the grids' training
    /// copies). Off: the cluster passes first, then the training inputs, and the GPU idle beside the NPU.
    bool trainBesideCluster = true;
    /// With fewerSubmits: the render batch's grid lookups are submitted one NPU tile at a time, and the NPU
    /// takes a tile as soon as it is encoded, while the GPU encodes the next. Off: all tiles are
    /// encoded, then all are inferred.
    bool encodePerTile = true;
    /// With fewerSubmits, for a caller that asks frame() to leave the frame's last passes on the GPU
    /// (leaveTail): the next frame does not wait for them either. It starts while the GPU still runs them
    /// and the caller's display pass, which lets the host prepare the next frame's first passes in that
    /// time. Only where those last passes read nothing the next frame's start writes (the scene's data:
    /// Runtime::tailCarried says whether a frame left its tail this way). Off: the next frame starts
    /// when the GPU has finished the last one.
    bool frameOverlap = true;
    /// With frameOverlap, for a caller that gives frame() a way to ask for the next frame's input
    /// (nextFrame): the next frame's first passes, the G-buffer and the training batch, are handed to
    /// the GPU while this frame's last NPU tile is inferred, ahead of this frame's own last passes. The
    /// GPU then has work through the whole frame. This frame's picture is shown later by the time those
    /// passes take, and the next frame's input is read that much earlier. It needs a second instance of
    /// the G-buffer targets the two frames would otherwise share (made at the first use), a still
    /// scene geometry, and a recorded frame whose first passes need no host step (Runtime says once
    /// why it cannot). Off: a frame starts when the frame before it has left the host.
    bool earlyNextFrame = true;
};

/// Falcor's online training schedule (NeuralRadiosity::updateTrainSchedule): a heat between 0 and 1
/// that sets the learning rate and the EMA decay. It holds after the events that raised it (the
/// initial hot frames after loading, camera motion, scene changes), then relaxes toward the level of
/// the current events. The bake holds the settings and the state after the baked frame.
struct TrainSchedule
{
    static constexpr uint32_t kEventCamera = 1u << 0, kEventEdit = 1u << 1, kEventLight = 1u << 2, kEventObject = 1u << 3;

    bool enabled = true;
    float heat = 1.0f;
    uint32_t holdLeft = 0;
    float lrHot = 5e-3f, lrCold = 2.5e-3f, emaHot = 0.95f, emaCold = 0.99f;
    uint32_t initialHotFrames = 600, holdFrames = 30;
    float coolFrames = 300.0f;
    float cameraHeat = 0.3f, sceneHeat = 1.0f, lightMotionHeat = 0.5f, objectMotionHeat = 0.1f;
    float learningRate = 5e-3f, emaDecay = 0.95f;   // the values of the current frame

    /// One frame's update, before its training step. `events`: kEvent* bits seen since the last frame.
    void advance(uint32_t events);
    /// NeuralRadiosity::resetTrainSchedule ("Reset schedule"): fully hot for the initial hot frames.
    void reset();
};

/// What NeuralRadiosity::execute counts from frame to frame for the cluster-reuse passes, whatever the
/// render mode: the bake holds the values after the baked frame, the runtime counts on.
struct ClusterClock
{
    uint32_t visibilityFrame = 0;          // the visibility check's window clock; held for the first frame of a geometry move
    bool visibilityFrameAdvanced = true;   // it advanced in this frame
    bool geometryMovedPrevious = false;    // geometry moved in the last frame
    uint32_t frequencyFrames = 0;          // the post-edit frequency check's countdown: 200 after geometry moved under a still camera
    uint32_t motionFarWeightFrames = 0;    // the far-weight limit at moving contours: full on a camera-motion frame, fading after
    uint32_t motionFarWeightFadeFrames = 4;
    bool checkFrequency = true, limitMotionFarWeight = true;   // the pass's switches for the two
    bool previousViewChanged = false;      // the camera moved in the last frame
    bool viewJustStopped = false;          // it moved in the last frame and is still in this one: the fixed-direction takeover starts

    /// One frame's update, before its passes (NeuralRadiosity::execute, line by line).
    void advance(bool geometryMoved, bool viewChanged, bool historyValid);
    uint32_t frequencySurveyFrame() const;     // 1-12 while the survey after an edit runs, else 0
    float motionFarWeightStrength() const;
};

class Runtime
{
public:
    /// `model`: "bake" for the model as it was at the start of the baked frame (before.ckpt and the
    /// training copies in before_working.bin), or the path of a checkpoint, loaded the way Falcor's
    /// loadModelPath does (training copies rebuilt from the masters).
    Runtime(Device& dev, const std::string& bakeDir, const std::string& model, const RuntimeOptions& options);
    ~Runtime();
    Runtime(const Runtime&) = delete;
    Runtime& operator=(const Runtime&) = delete;

    /// One frame: the recorded program once more, as the frame after the previous one. `seconds` is
    /// the time since the previous frame: an animated scene's animation advances by it (times
    /// Settings::timeScale, while Settings::animate is on).
    /// `leaveTail` (with Settings::fewerSubmits): the frame's last passes are handed to the GPU and not
    /// waited for, so the caller can go on (acquire the swapchain image, record its own pass) while they
    /// run. Whatever the caller submits to the same queue afterwards runs after them. The caller must
    /// call finishFrame() before it reads any of the frame's results on the host.
    /// `nextFrame` (with Settings::earlyNextFrame): called in the middle of the frame, when the next
    /// frame's first passes can go to the GPU. The caller sets the next frame's camera in it and returns
    /// the next frame's `seconds`; the next frame() then goes on from there and ignores its own `seconds`
    /// (nextFrameStarted says so). It is not called in a frame that cannot start the next one.
    void frame(double seconds = 0.0, bool leaveTail = false, const std::function<double()>& nextFrame = {});
    bool nextFrameStarted() const;
    /// Waits for what frame() left on the GPU (leaveTail). The next frame() does it too, unless the tail
    /// is carried into it (Settings::frameOverlap).
    void finishFrame();
    /// True after a frame() with leaveTail whose last passes the next frame will not wait for: the caller
    /// need not wait for its own pass behind them either, but must call finishFrame() (and wait for its
    /// own pass) before it reads the frame's results on the host.
    bool tailCarried() const;

    uint32_t framesDone() const;
    uint32_t width() const;
    uint32_t height() const;
    uint32_t bakedFrame() const;   // Falcor's frame count at the baked frame
    double lastFrameMs() const;
    const std::vector<std::pair<std::string, double>>& lastTimings() const;
    /// The final image of the last frame (what the pass writes to its gColor output): RGBA32F, in
    /// the GENERAL layout, readable as a storage image.
    const Texture& outputImage() const;
    bool trains() const;   // the bake has a training step and the networks can train
    uint32_t trainSteps() const;

    Settings& settings();
    const Settings& settings() const;
    bool hasPostFilter() const;   // the baked frame ran the post filter, so it can be switched
    bool hasLights() const;       // the scene has lights to sample, so NEE can be switched
    bool hasRenderPath() const;   // the baked frame rendered (it was not baked in Train mode)
    /// The render path is the cluster-reuse one: the specular cone clusters come from a per-pixel
    /// history that is carried from frame to frame.
    bool clusterReuse() const;
    /// The bake was made with the pass's diffuseGI = baked: rough surfaces take their radiance from the
    /// table baked offline (bake_gi.bat), which the bake carries as two buffers its shaders read; the
    /// diffuse network gets no rows and is not trained. bakeValue("diffuseGI.tableBytes") and
    /// ("diffuseGI.cellSize") describe the table.
    bool diffuseBaked() const;
    /// The bake was made with the pass's primaryRaster: its G-buffer is rasterized (the baked raster passes
    /// GBufferDepth and GBufferRaster, drawn by the runtime) and no ray is traced per pixel.
    bool primaryRaster() const;
    /// One line on the last frame's G-buffer draw (how much of the scene was in view), empty without one.
    std::string rasterSummary() const;
    /// The specular cluster mode the bake was made in (the desktop's clusterMode): "ClusterReuse",
    /// "ClusterReuse+Rolling" or "ClusterRolling"; "K-Means" without cluster reuse.
    const char* clusterMode() const;
    /// The pass's "Clear History": the next frame starts the cluster history empty.
    void clearHistory();
    /// The CPU-side counters of the cluster-reuse passes, as of the last frame.
    const ClusterClock& clusterClock() const;
    /// A setting or a training-schedule setting by name, as a number (booleans 0 or 1): what the
    /// command line and the app's panel go through. settingNames() lists them; set() is false for an
    /// unknown name, get() fails for one.
    static const std::vector<std::string>& settingNames();
    bool set(const std::string& name, double value);
    double get(const std::string& name) const;

    TrainSchedule& schedule();
    const TrainSchedule& schedule() const;
    /// The event classes (TrainSchedule::kEvent*) the last frame saw.
    uint32_t lastEvents() const;

    /// An animated scene: the bake has a track. The time is within one loop of the animation.
    bool animated() const;
    double animationLength() const;
    double animationTime() const;
    void setAnimationTime(double seconds);
    uint32_t trackSamples() const;
    double trackRate() const;
    uint32_t trackSample() const;   // the sample the scene is at
    uint32_t glossyPixels() const;  // of the last frame: the pixels the specular network answers for

    /// A number the bake recorded about the baked frame (replay.txt's value records), e.g. lhs.size
    /// (the training batch), numRHS, numSpecRays.
    double bakeValue(const std::string& name, double fallback = 0.0) const;
    /// The scene's bounding box (min, max), as the passes get it; false when the bake does not say.
    bool sceneBounds(float minMax[6]) const;

    /// The camera of the last frame, and a camera for the next frames. A set camera is used while
    /// the camera does not follow the track (Settings::cameraAnimated off, or a static scene).
    CameraPose camera() const;
    void setCamera(const CameraPose& pose);

    /// Every image and ray-batch buffer the passes wrote, as the bake holds Falcor's.
    void writeResults(const std::string& dir) const;
    /// The current weights as an NRCK checkpoint Falcor loads (loadModelPath).
    void saveCheckpoint(const std::string& path) const;
    /// Sample counts against Falcor's and the NPU's counters.
    void printSummary() const;

private:
    struct State;
    std::unique_ptr<State> s;
};

/// The pass's output as it is shown: Falcor's ToneMapper with the settings of the project's graphs
/// (no auto exposure, exposure compensation 0, ACES, clamp) and sRGB encoding, as 8-bit RGBA rows in a
/// buffer, ready to be copied into a swapchain image or saved (shaders/Display).
class Display
{
public:
    Display(const Device& dev, const std::string& shaderDir, const Texture& hdr, bool bgra);
    ~Display();
    Display(const Display&) = delete;
    Display& operator=(const Display&) = delete;

    /// Records the pass; a barrier makes the pixels ready for a copy or the host.
    void record(VkCommandBuffer cb) const;
    const Buffer& pixels() const;
    uint32_t width() const;
    uint32_t height() const;

private:
    struct State;
    std::unique_ptr<State> s;
};

/// Writes a file whole; throws on failure.
void writeFile(const std::string& path, const void* data, size_t size);
}  // namespace replay
