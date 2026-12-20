// NCR replayer, the command-line front end of the runtime (ncr_runtime.h): runs frames of a Falcor
// bake without Falcor and writes what the passes produced, for the comparison with Falcor.
//
//   ncr_replay <bake dir> <model> <output dir> [options]
//
// <model> is "bake" (the model as it was at the start of the baked frame: before.ckpt and the
// training copies in before_working.bin) or the path of a checkpoint (loaded as Falcor loads one).
//
// The output directory receives every image and ray-batch buffer the passes wrote in the last frame
// (ohos/tools/replay_compare.py compares them with Falcor's), display.bin (the final image as shown:
// tone mapped, sRGB, 8-bit RGBA rows) and, after training, trained.ckpt, which Falcor loads.
//
// The networks, --networks:
//   tiles  (default) the way the phone runs them: a GPU pass looks up the hash grids and lays the
//          samples out in NPU tiles (shaders/EncodeInputs), the MLPs run on those tiles, a GPU pass
//          writes the outputs back as rows (shaders/DecodeOutputs). The MLPs run on the CPU.
//   npu    the same with the MLPs on the NPU through NNRt (OpenHarmony only; --models is the folder
//          with the .om files from ohos/npu/export_models.py).
//   rows   the float32 reference on the CPU, lookups included, straight on the sample rows.
//          Inference only: a recorded training step is skipped.
//
// Options:
//   --frames N        replay the frame N times, as consecutive frames (default 1). The frame counter
//                     advances, so every frame draws new samples, and Falcor's training schedule
//                     continues from the baked frame. The camera and the scene stay as baked unless
//                     the options below move them.
//   --dt S            an animated scene (a bake with a track): seconds of animation between frames
//                     (default 0: the scene stands still)
//   --sample N        an animated scene: start at track sample N, which is the scene of Falcor's frame
//                     N after the baked one in the run the bake was made from
//   --camera px,py,pz,tx,ty,tz,ux,uy,uz   a camera position, target and up vector instead of the
//                     baked one (and --set cameraAnimated=0 for an animated scene)
//   --frame-count N   Falcor's frame count for the first replayed frame instead of the baked frame's:
//                     the samplers are seeded with it (to replay a later frame of an animated run)
//   --set name=value  a setting of the pass's panel or of the training schedule, as a number
//                     (--list-settings prints the names and the baked values)
//   --set-at F name=value   the same, set before frame F (counted from 0) instead of at the start, e.g.
//                     --set-at 20 animate=0 stops an animated scene where Falcor's clock stopped
//   --train-tile N    samples per tile of the training graph (default 8192, the whole batch in one
//                     tile; the NPU needs
//                     ncr_<net>_train_<N>_fp16.om)
//   --lr X, --ema X   fixed learning rate and EMA decay instead of the training schedule
//   --no-train        skip recorded training steps
//   --overlap         run the frames as the app does: a frame's last passes are not waited for, and the next
//                     frame's first passes may start inside it (Settings frameOverlap, earlyNextFrame)
//   --loss N          every N frames print the training loss of the first tile, computed on the CPU
//   --uniform P.M:V   a pass's uniform in every frame, e.g. ClusterSpatialReuse.numTaps:2u (for experiments; several: a comma between)
//   --dump-train      write the tensors of the first training step for ohos/tools/train_check.py
//   --copy-tiles      with npu: keep the tiles in ordinary memory and copy them to and from the NPU,
//                     instead of sharing one buffer between Vulkan and NNRt
//   --cpu-prefix-sum  do the prefix sums on the CPU instead of in a compute pass (shaders/PrefixSum)
//   --shaders <dir>   the runtime's own SPIR-V (default: shaders next to the executable)
//   --models <dir>    the NPU models
//   --per-pass        submit every call on its own and print the time of each (slower overall); with
//                     --frames also each one's average over the frames after the first. Each submit adds
//                     1.2-1.5 ms on the phone: with the environment variable NCR_BENCH_REPEAT=K the G-buffer's
//                     passes are recorded K times, and (time with K - time with 1) / (K - 1) is a pass's own time
//   --timeline <file> what the CPU, the GPU (a timestamp after every pass) and the NPU do in each frame
//                     after the first, as JSON for ohos/tools/timeline_chart.py; --timeline-frames F:N records
//                     the frames F .. F + N - 1 instead (counted from 0)
//
// Frame captures: every pass is a VK_EXT_debug_utils label and pipelines and resources have names
// (Device::labelPass), as in the app. On Windows, run under RenderDoc with the environment variable
// NCR_RENDERDOC_FRAME=N, frame N (counted from 0) is captured: the replayer presents nothing, so
// RenderDoc's own triggers never fire (renderdoccmd capture -w -c <file> ncr_replay.exe ...).
//
// The same source builds for Windows (build_pc.bat) and for OpenHarmony (run_device.sh).
#include "ncr_runtime.h"

#include <exception>
#include <map>

#if defined(_WIN32) && __has_include(<renderdoc_app.h>)   // build_pc.bat adds RenderDoc's folder when it is installed
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <renderdoc_app.h>
#define NCR_RENDERDOC 1
#endif

using namespace replay;

namespace
{
#ifdef NCR_RENDERDOC
/// RenderDoc's in-application API, when the replayer runs under RenderDoc and NCR_RENDERDOC_FRAME names a frame.
struct RenderDocCapture
{
    RENDERDOC_API_1_1_2* api = nullptr;
    int frame = -1;
    void* device = nullptr;

    explicit RenderDocCapture(VkInstance instance)
    {
        const char* wanted = std::getenv("NCR_RENDERDOC_FRAME");
        if (!wanted || !*wanted) return;
        HMODULE module = GetModuleHandleA("renderdoc.dll");
        pRENDERDOC_GetAPI getApi = module ? (pRENDERDOC_GetAPI)GetProcAddress(module, "RENDERDOC_GetAPI") : nullptr;
        if (!getApi || !getApi(eRENDERDOC_API_Version_1_1_2, (void**)&api))
        {
            api = nullptr;
            std::printf("renderdoc: NCR_RENDERDOC_FRAME is set, but the replayer does not run under RenderDoc\n");
            return;
        }
        frame = std::atoi(wanted);
        device = RENDERDOC_DEVICEPOINTER_FROM_VKINSTANCE(instance);
    }
    void begin(uint32_t f) const
    {
        if (api && (int)f == frame) api->StartFrameCapture(device, nullptr);
    }
    void end(uint32_t f) const
    {
        if (!api || (int)f != frame) return;
        const uint32_t ok = api->EndFrameCapture(device, nullptr);
        std::printf("renderdoc: frame %u %s\n", f, ok ? "captured" : "not captured");
    }
};
#else
struct RenderDocCapture
{
    explicit RenderDocCapture(VkInstance) {}
    void begin(uint32_t) const {}
    void end(uint32_t) const {}
};
#endif

int run(int argc, char** argv)
{
    if (argc < 4)
    {
        std::printf("usage: ncr_replay <bake dir> <bake|checkpoint.ckpt> <output dir> [--networks rows|tiles|npu] [--frames N] [--train-tile N]\n"
                    "                  [--lr X] [--ema X] [--no-train] [--loss N] [--dump-train] [--copy-tiles] [--cpu-prefix-sum]\n"
                    "                  [--shaders <dir>] [--models <dir>] [--per-pass] [--dt S] [--sample N]\n"
                    "                  [--camera px,py,pz,tx,ty,tz,ux,uy,uz] [--set name=value] [--list-settings] [--frame-count N]\n");
        return 2;
    }
    const std::string bakeDir = argv[1], model = argv[2], outDir = argv[3];
    const std::string executable = argv[0];
    const size_t slash = executable.find_last_of("/\\");
    RuntimeOptions options;
    options.shaderDir = (slash == std::string::npos ? std::string(".") : executable.substr(0, slash)) + "/shaders";
    options.modelDir = ".";
    uint32_t frames = 1;
    double dt = 0.0;
    int startSample = -1;
    bool listSettings = false, overlap = false;
    std::vector<std::pair<std::string, double>> settings;
    std::vector<std::pair<uint32_t, std::pair<std::string, double>>> settingsAt;   // frame, setting
    std::vector<float> cameraValues;
    std::string timelinePath;
    int timelineFirst = -1, timelineCount = -1;
    for (int i = 4; i < argc; i++)
    {
        const std::string arg = argv[i];
        const bool hasValue = i + 1 < argc;
        if (arg == "--per-pass") options.perPass = true;
        else if (arg == "--timeline" && hasValue) timelinePath = argv[++i];
        else if (arg == "--timeline-frames" && hasValue)
        {
            const std::string spec = argv[++i];
            const size_t colon = spec.find(':');
            if (colon == std::string::npos) fail("--timeline-frames takes first:count");
            timelineFirst = std::stoi(spec.substr(0, colon));
            timelineCount = std::stoi(spec.substr(colon + 1));
        }
        else if (arg == "--list-settings") listSettings = true;
        else if (arg == "--dt" && hasValue) dt = std::stod(argv[++i]);
        else if (arg == "--frame-count" && hasValue) options.frameCount = std::stoll(argv[++i]);
        else if (arg == "--sample" && hasValue) startSample = std::stoi(argv[++i]);
        else if (arg == "--set-at" && i + 2 < argc)
        {
            const uint32_t at = (uint32_t)std::stoul(argv[++i]);
            const std::string pair = argv[++i];
            const size_t equals = pair.find('=');
            if (equals == std::string::npos) fail("--set-at takes a frame and name=value");
            settingsAt.push_back({at, {pair.substr(0, equals), std::stod(pair.substr(equals + 1))}});
        }
        else if (arg == "--set" && hasValue)
        {
            const std::string pair = argv[++i];
            const size_t equals = pair.find('=');
            if (equals == std::string::npos) fail("--set takes name=value");
            settings.push_back({pair.substr(0, equals), std::stod(pair.substr(equals + 1))});
        }
        else if (arg == "--camera" && hasValue)
        {
            std::istringstream values(argv[++i]);
            std::string value;
            while (std::getline(values, value, ',')) cameraValues.push_back(std::stof(value));
            if (cameraValues.size() != 9) fail("--camera takes nine numbers: position, target, up");
        }
        else if (arg == "--no-train") options.noTrain = true;
        else if (arg == "--overlap") overlap = true;
        else if (arg == "--dump-train") options.dumpTrainDir = outDir;
        else if (arg == "--copy-tiles") options.copyTiles = true;
        else if (arg == "--cpu-prefix-sum") options.cpuPrefixSum = true;
        else if (arg == "--networks" && hasValue) options.networks = argv[++i];
        else if (arg == "--shaders" && hasValue) options.shaderDir = argv[++i];
        else if (arg == "--models" && hasValue) options.modelDir = argv[++i];
        else if (arg == "--frames" && hasValue) frames = (uint32_t)std::stoul(argv[++i]);
        else if (arg == "--train-tile" && hasValue) options.trainTile = (uint32_t)std::stoul(argv[++i]);
        else if (arg == "--loss" && hasValue) options.lossInterval = (uint32_t)std::stoul(argv[++i]);
        else if (arg == "--uniform" && hasValue) options.addUniforms(argv[++i]);
        else if (arg == "--lr" && hasValue) options.learningRate = std::stof(argv[++i]);
        else if (arg == "--ema" && hasValue) options.emaDecay = std::stof(argv[++i]);
        else fail("unknown option " + arg);
    }

    Device dev;
    dev.create();
    std::printf("device: %s\n", dev.name);
    Timeline timeline;
    if (!timelinePath.empty())
    {
        if (timelineFirst < 0) timelineFirst = frames > 1 ? 1 : 0;
        if (timelineCount < 0) timelineCount = (int)frames - timelineFirst;
        timeline.attach(dev.physical, dev.device, dev.queueFamily);
        timeline.plan((uint32_t)timelineFirst, (uint32_t)std::max(timelineCount, 1), timelinePath);
        timeline.info("bake", bakeDir);
        timeline.info("networks", options.networks);
        gTimeline = &timeline;
    }
    Runtime runtime(dev, bakeDir, model, options);
    for (const auto& [name, value] : settings)
        if (!runtime.set(name, value)) fail("no setting named " + name + " (--list-settings)");
    if (listSettings)
        for (const std::string& name : Runtime::settingNames()) std::printf("setting %s = %g\n", name.c_str(), runtime.get(name));
    if (startSample >= 0)
    {
        if (!runtime.animated()) fail("--sample: the bake has no track");
        runtime.setAnimationTime(((double)startSample + 0.5) / runtime.trackRate());
    }
    if (!cameraValues.empty())
    {
        CameraPose pose;
        std::memcpy(pose.position, cameraValues.data(), 12);
        std::memcpy(pose.target, cameraValues.data() + 3, 12);
        std::memcpy(pose.up, cameraValues.data() + 6, 12);
        runtime.setCamera(pose);
    }

    std::vector<double> frameMs;
    // With --per-pass: every segment's time summed over the frames after the first, in the order of their first appearance.
    std::vector<std::string> segmentOrder;
    std::map<std::string, std::pair<double, uint32_t>> segmentMs;
    uint32_t events = 0;
    const RenderDocCapture capture(dev.instance);
    for (uint32_t frame = 0; frame < frames; frame++)
    {
        for (const auto& [at, setting] : settingsAt)
            if (at == frame && !runtime.set(setting.first, setting.second)) fail("no setting named " + setting.first + " (--list-settings)");
        if (gTimeline) gTimeline->beginFrame();
        capture.begin(frame);
        // --overlap: as the app runs its frames. The next frame's time step is asked for inside the frame; the
        // last frame starts no next one.
        const std::function<double()> next = [&]() { return dt; };
        if (overlap) runtime.frame(frame == 0 ? 0.0 : dt, true, frame + 1 < frames ? next : std::function<double()>());
        else runtime.frame(frame == 0 ? 0.0 : dt);
        capture.end(frame);
        if (gTimeline) gTimeline->endFrame();
        frameMs.push_back(runtime.lastFrameMs());
        events |= runtime.lastEvents();
        if (options.perPass && frame > 0)
        {
            for (const auto& [name, ms] : runtime.lastTimings())
            {
                auto it = segmentMs.find(name);
                if (it == segmentMs.end())
                {
                    segmentOrder.push_back(name);
                    it = segmentMs.emplace(name, std::make_pair(0.0, 0u)).first;
                }
                it->second.first += ms;
                it->second.second++;
            }
        }
    }
    if (runtime.animated())
        std::printf("animation: %u samples at %g per second, now at sample %u (%.3f s); events seen: 0x%x\n", runtime.trackSamples(), runtime.trackRate(),
                    runtime.trackSample(), runtime.animationTime(), events);
    for (const auto& [name, ms] : runtime.lastTimings()) std::printf("  %8.1f ms  %s\n", ms, name.c_str());
    std::printf("frame: %.1f ms in %zu segments\n", frameMs.back(), runtime.lastTimings().size());
    if (!runtime.rasterSummary().empty()) std::printf("%s\n", runtime.rasterSummary().c_str());
    if (frames > 1)
    {
        double sum = 0.0;
        for (size_t i = 1; i < frameMs.size(); i++) sum += frameMs[i];
        std::printf("frames: %u, the first %.1f ms, the others %.1f ms on average\n", frames, frameMs[0], sum / (double)(frameMs.size() - 1));
        // A segment that runs several times in a frame (the render windows' passes) is summed per frame.
        for (const std::string& name : segmentOrder)
            std::printf("  average %8.2f ms  %s\n", segmentMs[name].first / (double)(frames - 1), name.c_str());
    }
    runtime.printSummary();

    // Everything the passes wrote, for the comparison with Falcor, and the image as it is shown.
    runtime.finishFrame();
    runtime.writeResults(outDir);
    Display display(dev, options.shaderDir, runtime.outputImage(), false);   // of the last frame: the instance its picture is in
    VkCommandBuffer cb = dev.begin();
    display.record(cb);
    dev.submit(cb);
    writeFile(outDir + "/display.bin", display.pixels().data, (size_t)display.width() * display.height() * 4);
    if (runtime.trainSteps() > 0)
    {
        runtime.saveCheckpoint(outDir + "/trained.ckpt");
        std::printf("training: weights written to %s/trained.ckpt\n", outDir.c_str());
        // The training schedule's state after the last frame (ohos/tools/train_compare.py).
        const TrainSchedule& schedule = runtime.schedule();
        std::string text = format("frames %u\nheat %.9g\nholdLeft %u\nlearningRate %.9g\nemaDecay %.9g\n", runtime.framesDone(), schedule.heat,
                                  schedule.holdLeft, schedule.learningRate, schedule.emaDecay);
        if (runtime.clusterReuse())
        {
            // The cluster passes' CPU-side counters, which train_compare.py checks against Falcor's.
            const replay::ClusterClock& k = runtime.clusterClock();
            text += format("visibilityFrame %u\ngeometryMovedPrevious %u\nfrequencyFrames %u\nmotionFarWeightFrames %u\n", k.visibilityFrame,
                           k.geometryMovedPrevious ? 1u : 0u, k.frequencyFrames, k.motionFarWeightFrames);
        }
        writeFile(outDir + "/schedule.txt", text.data(), text.size());
    }
    vkDeviceWaitIdle(dev.device);
    if (gTimeline && !gTimeline->written()) std::printf("timeline: fewer frames ran than it was to record, nothing written\n");
    gTimeline = nullptr;
    timeline.detach();
    return 0;
}
}  // namespace

int main(int argc, char** argv)
{
    std::setvbuf(stdout, nullptr, _IONBF, 0);   // unbuffered: MSVC rejects line buffering with a null buffer
    try
    {
        return run(argc, argv);
    }
    catch (const std::exception& e)
    {
        std::printf("FAIL %s\n", e.what());
        return 2;
    }
}
