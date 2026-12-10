#include "NeuralRadiosity.h"

#include "Utils/Math/VectorJson.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <nlohmann/json.hpp>
#include <random>
#include <sstream>

namespace
{
    // Render pass inputs and outputs.

    const Falcor::ChannelList kInputChannels =
    {
        // { kInputVBuffer,        "gVBuffer",         "Visibility buffer in packed format" },
        // { kInputViewDir,        "gViewW",           "World-space view direction (xyz float format)", true /* optional */ },
    };

    const std::string kOutputColor = "color";
    const std::string kOutputVBuffer = "vbuffer";
    const std::string kOutputActive = "active";
    const std::string kOutputPos = "pos";
    const std::string kOutputDir = "dir";
    const std::string kOutputNormal = "normal";
    const std::string kOutputAlbedo = "albedo";
    const std::string kOutputRoughness = "roughness";
    const std::string kOutputPrimaryPos = "primaryPos";
    const Falcor::ChannelList kOutputChannels =
    {
        { kOutputColor,         "gColor",       "Output color",                       false,  ResourceFormat::RGBA32Float },
        { kOutputVBuffer,       "gVBuffer",     "Visibility buffer in packed format", false,  ResourceFormat::RGBA32Uint },
        { kOutputActive,        "gActive",      "If the pixel is active",             false,  ResourceFormat::R32Uint },
        { kOutputPos,           "gPos",         "Output position",                    false,  ResourceFormat::RGBA32Float },
        { kOutputDir,           "gDir",         "Output direction",                   false,  ResourceFormat::RGBA32Float },
        { kOutputNormal,        "gNormal",      "Output normal",                      false,  ResourceFormat::RGBA32Float },
        { kOutputAlbedo,        "gAlbedo",      "Output albedo",                      false,  ResourceFormat::RGBA32Float },
        { kOutputRoughness,     "gRoughness",   "Output roughness",                   false,  ResourceFormat::R32Float },
        { kOutputPrimaryPos,    "gPrimaryPos",  "Primary hit position (xyz), valid flag (w)", false, ResourceFormat::RGBA32Float },
    };

    // Program files.
    const std::string kFirstSmoothPassFile = "RenderPasses/NeuralRadiosity/FirstSmoothPass.cs.slang";
    const std::string kBakeDiffuseFile = "RenderPasses/NeuralRadiosity/BakeDiffuse.cs.slang";
    const std::string kCompactPassFile = "RenderPasses/NeuralRadiosity/CompactPass.cs.slang";
    const std::string kResolvePassFile = "RenderPasses/NeuralRadiosity/ResolvePass.cs.slang";
    const std::string kPostFilterPassFile = "RenderPasses/NeuralRadiosity/PostFilterPass.cs.slang";

    const std::string kRandomSmoothFile = "RenderPasses/NeuralRadiosity/RandomSmooth.cs.slang";
    const std::string kSampleRHSFile = "RenderPasses/NeuralRadiosity/SampleRHS.cs.slang";
    const std::string kResolveRHSFile = "RenderPasses/NeuralRadiosity/ResolveRHS.cs.slang";
    const std::string kCompactBatchFile = "RenderPasses/NeuralRadiosity/CompactBatch.cs.slang";
    const std::string kResolveBatchFile = "RenderPasses/NeuralRadiosity/ResolveBatch.cs.slang";
    
    const std::string kConeTraceFile = "RenderPasses/NeuralRadiosity/ConeTrace.cs.slang";
    const std::string kSpecPrimaryFile = "RenderPasses/NeuralRadiosity/SpecPrimary.cs.slang";
    const std::string kClusterReprojectFile = "RenderPasses/NeuralRadiosity/ClusterReproject.cs.slang";
    const std::string kConeTraceScreenFile = "RenderPasses/NeuralRadiosity/ConeTraceScreen.cs.slang";
    const std::string kMirrorAlbedoHalfFile = "RenderPasses/NeuralRadiosity/MirrorAlbedoHalf.cs.slang";
    const std::string kClusterSpatialReuseFile = "RenderPasses/NeuralRadiosity/ClusterSpatialReuse.cs.slang";
    const std::string kPrefiltEnvCubemapFile = "RenderPasses/NeuralRadiosity/PrefiltEnvCubemap.slang";

    /// Thread group size of the two compacted-index cluster passes.
    constexpr uint32_t kClusterGroupSize = 64;
    /// Thread group size of SpecPrimary.
    constexpr uint32_t kSpecPrimaryGroupSize = 64;
    /// Byte offsets into RayBatchBuffer::counts.
    constexpr uint64_t kDiffCountOffset = 0;
    constexpr uint64_t kSpecCountOffset = sizeof(uint32_t);
    /// ConeTrace and SpecPrimary run before the CPU knows this frame's specular
    /// count, and this gfx build has no Vulkan indirect dispatch. The grid is sized
    /// from the previous frame's count plus headroom, and the shaders stride over
    /// any samples beyond it, so a count that grows is still fully covered. A grid
    /// much smaller than the count costs ConeTrace ~1 ms on living-room-2, because
    /// each group then runs many samples back to back.
    constexpr uint32_t kSpecDispatchMinItems = 8192;

    uint32_t specDispatchItems(uint32_t prevSpecCount, uint32_t batchSize)
    {
        const uint32_t withHeadroom = prevSpecCount + prevSpecCount / 8;
        return std::min(batchSize, std::max(kSpecDispatchMinItems, withHeadroom));
    }

    const FileDialogFilterVec kCameraJsonFilters = {
        {"json", "JSON Files"},
    };

    const FileDialogFilterVec kModelStateFilters = {
        {"ckpt", "Binary Files"},
    };

    const char kEnableTemporalSpecReuse[] = "enableTemporalSpecReuse";
    const char kEnableClusterSpatialReuse[] = "enableClusterSpatialReuse";
    const char kEnableClusterVisibilityCheck[] = "enableClusterVisibilityCheck";
    const char kUseReferenceConeTrace[] = "useReferenceConeTrace";
    const char kClusterMaxRays[] = "clusterMaxRays";
    const char kVCDAdjustThresholds[] = "clusterVCDAdjustThresholds";
    const char kVCDShorten[] = "clusterVCDShorten";
    const char kVCDScheduledShorten[] = "clusterVCDScheduledShorten";
    const char kCompactFixedDepths[] = "clusterCompactFixedDepths";
    const Gui::DropdownList kClusterModes = {{0, "ClusterReuse"}, {1, "ClusterReuse+Rolling"}, {2, "ClusterRolling"}};

    uint32_t clusterModeIndex(const std::string& name)
    {
        for (const auto& mode : kClusterModes)
            if (mode.label == name) return mode.value;
        FALCOR_THROW("Unknown clusterMode '{}'. Expected ClusterReuse, ClusterReuse+Rolling or ClusterRolling.", name);
    }
    const char kClusterFixedDirections[] = "clusterFixedDirections";
    const char kShortHistoryOnObjectMotion[] = "clusterShortHistoryOnObjectMotion";
    const char kGlobalHistoryShorten[] = "clusterGlobalHistoryShorten";
    const char kBrightHistoryShorten[] = "clusterBrightHistoryShorten";
    const char kBrightPixelThreshold[] = "clusterBrightPixelThreshold";
    const char kBrightSourceThreshold[] = "clusterBrightSourceThreshold";
    const char kVCDUnlock[] = "clusterVCDUnlock";
    const char kVCDClear[] = "clusterVCDClear";
    const char kVCDMaxCompressions[] = "clusterVCDMaxCompressions";
    const char kVCDAction[] = "clusterVCDAction";
    const char kVCDRecovery[] = "clusterVCDRecovery";
    const char kVCDRecoveryThreshold[] = "clusterVCDRecoveryThreshold";
    const char kVCDRecoveryUnlockRate[] = "clusterVCDRecoveryUnlockRate";
    const char kVCDRecoveryFrames[] = "clusterVCDRecoveryFrames";
    const char kClusterVisibilityResetSamples[] = "clusterVisibilityResetSamples";
    const char kClusterSigmaPriorScale[] = "clusterSigmaPriorScale";
    const char kClusterAssignThreshold[] = "clusterAssignThreshold";
    const char kClusterAlphaWeight[] = "clusterAlphaWeight";
    const char kClusterLockCount[] = "clusterLockCount";
    const char kClusterDetectThreshold[] = "clusterDetectThreshold";
    const char kClusterDetectRate[] = "clusterDetectRate";
    const char kClusterUnlockDrift[] = "clusterUnlockDrift";
    const char kClusterMotionDrift[] = "clusterMotionDrift";
    const char kClusterMotionMemory[] = "clusterMotionMemory";
    const char kClusterUnlockOutlierRate[] = "clusterUnlockOutlierRate";
    const char kEnablePostFilter[] = "enablePostFilter";
    const char kPostFilterColorWeight[] = "postFilterColorWeight";
    const char kPostFilterRadius[] = "postFilterRadius";
    const char kPostFilterStrength[] = "postFilterStrength";
    const char kEnableIsolatedHighlightFilter[] = "enableIsolatedHighlightFilter";
    const char kEnableFXAA[] = "enableFXAA";
    const char kEnableMirrorAlbedo[] = "enableMirrorAlbedo";
    const char kMirrorAlbedoHalfRes[] = "mirrorAlbedoHalfRes";
    const char kEnvColorEncoding[] = "envColorEncoding";
    const char kUseNEE[] = "useNEE";
    const char kDiffTrainOnGlossy[] = "diffTrainOnGlossy";
    const char kRandomTrainDir[] = "randomTrainDir";
    const char kPrimaryRaster[] = "primaryRaster";
    const char kGBufferPrePass[] = "gbufferPrePass";
    const char kGBufferRasterFile[] = "RenderPasses/NeuralRadiosity/GBufferRaster.3d.slang";
    const char kGBufferFinishFile[] = "RenderPasses/NeuralRadiosity/GBufferFinish.cs.slang";
    const char kDiffuseLookupFile[] = "RenderPasses/NeuralRadiosity/DiffuseLookup.cs.slang";
    // Diffuse GI from a baked table instead of the diffuse network (static scenes).
    const char kDiffuseGI[] = "diffuseGI";
    const char kDiffuseCachePath[] = "diffuseCachePath";
    const char kDiffuseCacheTrainNetwork[] = "diffuseCacheTrainNetwork";
    const char kDiffuseCacheRebake[] = "diffuseCacheRebake";
    const char kDiffuseCacheResolution[] = "diffuseCacheResolution";
    const char kDiffuseCacheLevels[] = "diffuseCacheLevels";
    const char kDiffuseCacheIterations[] = "diffuseCacheIterations";
    const char kDiffuseCacheSamplesPerCell[] = "diffuseCacheSamplesPerCell";
    const char kDiffuseCacheGatherPasses[] = "diffuseCacheGatherPasses";
    const char kDiffuseCacheLines[] = "diffuseCacheLines";
    const char kDiffuseCacheMinWeight[] = "diffuseCacheMinWeight";
    const char kDiffuseCacheDenoise[] = "diffuseCacheDenoise";
    const char kDiffuseCacheGlossyWeight[] = "diffuseCacheGlossyWeight";
    const char kDiffuseCacheDiffuseLobes[] = "diffuseCacheDiffuseLobes";
    const char kDiffuseCacheSampling[] = "diffuseCacheSampling";
    const char kDiffuseCacheViewpoints[] = "diffuseCacheViewpoints";
    const char kDiffuseCacheSeeds[] = "diffuseCacheSeeds";
    const char kDiffuseCacheBakeIfMissing[] = "diffuseCacheBakeIfMissing";
    const char kDiffuseCacheUpgrade[] = "diffuseCacheUpgrade";
    const char kDiffuseCacheMaxValue[] = "diffuseCacheMaxValue";
    const char kTrainSampling[] = "trainSampling";
    const char kTrainScreenShare[] = "trainScreenShare";
    const char kTrainPoolSize[] = "trainPoolSize";
    const char kTrainPoolPath[] = "trainPoolPath";
    const char kTrainPoolRebake[] = "trainPoolRebake";
    const char kTrainSeenCapacity[] = "trainSeenCapacity";
    const char kTrainSeenPerFrame[] = "trainSeenPerFrame";

    /// A warning about the diffuse GI table. Mogwai's default verbosity shows infos but not warnings
    /// (Logger::Level orders them that way), and these the user has to see: they also go to stdout.
    void warnDiffuseCache(const std::string& message)
    {
        logWarning(message);
        if (Logger::getVerbosity() < Logger::Level::Warning)
        {
            fmt::print("Warning: {}\n", message);
            std::fflush(stdout);
        }
    }
    const char kRhsGlossyBounces[] = "rhsGlossyBounces";
    const char kEnableTrainSchedule[] = "enableTrainSchedule";
    const char kTrainLrHot[] = "trainLrHot";
    const char kTrainLrCold[] = "trainLrCold";
    const char kTrainEmaHot[] = "trainEmaHot";
    const char kTrainEmaCold[] = "trainEmaCold";
    const char kTrainInitialHotFrames[] = "trainInitialHotFrames";
    const char kTrainHoldFrames[] = "trainHoldFrames";
    const char kTrainCoolFrames[] = "trainCoolFrames";
    const char kTrainCameraHeat[] = "trainCameraHeat";
    const char kTrainSceneHeat[] = "trainSceneHeat";
    const char kTrainLightMotionHeat[] = "trainLightMotionHeat";
    const char kTrainObjectMotionHeat[] = "trainObjectMotionHeat";
    const char kTrainHeatLogInterval[] = "trainHeatLogInterval";
    // Headless / scripted control: initial render mode, checkpoint auto-load, training schedule.
    const char kRenderMode[] = "renderMode";
    const char kLoadModelPath[] = "loadModelPath";
    const char kTotalTrainSteps[] = "totalTrainSteps";
    const char kSaveCkptInterval[] = "saveCkptInterval";
    const char kNumSpecRaysTrain[] = "numSpecRaysTrain";
    const char kNumSpecRaysRender[] = "numSpecRaysRender";
    const char kNumKMeansItersTrain[] = "numKMeansItersTrain";
    const char kNumKMeansItersRender[] = "numKMeansItersRender";
    const char kBatchSize[] = "batchSize";
    const char kNumRHS[] = "numRHS";
    const char kRsRRProb[] = "rsRRProb";
    const char kSpecularRoughnessThreshold[] = "specularRoughnessThreshold";
    const char kNormalizeClsScale[] = "normalizeClsScale";
    const char kNLevels[] = "nLevels";
    const char kNFeaturesPerLevel[] = "nFeaturesPerLevel";
    const char kLog2HashmapSize[] = "log2HashmapSize";
    const char kBaseResolution[] = "baseResolution";
    const char kPerLevelScale[] = "perLevelScale";
    const char kNLevelsSpec[] = "nLevelsSpec";
    const char kNFeaturesPerLevelSpec[] = "nFeaturesPerLevelSpec";
    const char kLog2HashmapSizeSpec[] = "log2HashmapSizeSpec";
    const char kBaseResolutionSpec[] = "baseResolutionSpec";
    const char kPerLevelScaleSpec[] = "perLevelScaleSpec";
    const char kInterpRatio[] = "interpRatio";
    const char kInitSeed[] = "initSeed";
    const char kInitGridScale[] = "initGridScale";
    const char kInitDiagnostics[] = "initDiagnostics";
    const char kDiffNNeurons[] = "diffNNeurons";
    const char kDiffNHiddenLayers[] = "diffNHiddenLayers";
    const char kSpecNNeurons[] = "specNNeurons";
    const char kSpecNHiddenLayers[] = "specNHiddenLayers";

    // Training-schedule event classes (bit mask), as graded and logged by updateTrainSchedule().
    constexpr uint32_t kTrainEventCamera = 1u << 0;
    constexpr uint32_t kTrainEventEdit = 1u << 1;
    constexpr uint32_t kTrainEventLight = 1u << 2;
    constexpr uint32_t kTrainEventObject = 1u << 3;

    float3 parseFloat3(const nlohmann::json& value, std::string_view key)
    {
        if (!value.is_array() || value.size() != 3)
        {
            FALCOR_THROW("Camera field '{}' must be an array of 3 numbers.", key);
        }

        return value.get<float3>();
    }

    uint32_t floorPowerOfTwo(uint32_t value)
    {
        if (value == 0) return 1;

        uint32_t result = 1;
        while ((result << 1) <= value)
            result <<= 1;
        return result;
    }

    uint32_t computePrefiltEnvFaceSize(const ref<Texture>& pEnvMap)
    {
        FALCOR_ASSERT(pEnvMap);
        const uint32_t angularSize = std::max(1u, std::min(pEnvMap->getWidth() / 4u, pEnvMap->getHeight() / 2u));
        return floorPowerOfTwo(angularSize);
    }

    /// Scene-scale epsilon guarding the cluster residual denominators. All three
    /// cluster passes must agree on this value or their gates disagree.
    float clusterSceneEpsilon(const AABB& aabb)
    {
        return 1e-4f * std::max(length(aabb.extent()), 1e-3f);
    }

    uint32_t computeMipCount(uint32_t faceSize)
    {
        uint32_t mipCount = 1;
        while (faceSize > 1)
        {
            faceSize >>= 1;
            mipCount++;
        }
        return mipCount;
    }
}

static void regNeuralRadiosity(pybind11::module& m)
{
    pybind11::class_<NeuralRadiosity, RenderPass, ref<NeuralRadiosity>> pass(m, "NeuralRadiosity");
    pass.def("setDiagnosticEagerFrequencySurvey", &NeuralRadiosity::setDiagnosticEagerFrequencySurvey);
    pass.def("setDiagnosticVCDImmediateUnlock", &NeuralRadiosity::setDiagnosticVCDImmediateUnlock);
    pass.def("setVCDAction", &NeuralRadiosity::setVCDAction);
    pass.def("setVCDRecovery", &NeuralRadiosity::setVCDRecovery);
    pass.def("getDiagnosticVCDRecovery", &NeuralRadiosity::getDiagnosticVCDRecovery);
    pass.def("clearHistory", &NeuralRadiosity::clearHistory);
    pass.def_property_readonly("trainHeat", &NeuralRadiosity::getTrainHeat);
    pass.def("configureDiagnostics", &NeuralRadiosity::configureDiagnostics);
    pass.def_property_readonly("diagnostics", &NeuralRadiosity::getDiagnostics);
    pass.def("inspectRenderPixel", &NeuralRadiosity::inspectRenderPixel);
    pass.def("getDiagnosticSpecInput", &NeuralRadiosity::getDiagnosticSpecInput);
    pass.def("getDiagnosticSpecIndex", &NeuralRadiosity::getDiagnosticSpecIndex);
    pass.def("getDiagnosticSpecActive", &NeuralRadiosity::getDiagnosticSpecActive);
    pass.def("getMemoryBreakdown", &NeuralRadiosity::getMemoryBreakdown);
    pass.def("getDiagnosticFixedDepthBuffer", &NeuralRadiosity::getDiagnosticFixedDepthBuffer);
    pass.def("getDiagnosticFixedLockBuffer", &NeuralRadiosity::getDiagnosticFixedLockBuffer);
    pass.def("setSmoothFixedTakeover", &NeuralRadiosity::setSmoothFixedTakeover);
    pass.def("setReflectionParallax", &NeuralRadiosity::setReflectionParallax);
    pass.def_property("clusterMode", &NeuralRadiosity::getClusterMode, &NeuralRadiosity::setClusterMode);
    pass.def_property("clusterCompactFixedDepths", &NeuralRadiosity::getCompactFixedDepths, &NeuralRadiosity::setCompactFixedDepths);
    pass.def_property("mirrorAlbedoHalfRes", &NeuralRadiosity::getMirrorAlbedoHalfRes, &NeuralRadiosity::setMirrorAlbedoHalfRes);
    pass.def("setClusterTrackingMode", &NeuralRadiosity::setClusterTrackingMode);
    pass.def_property("clusterFixedDirections", &NeuralRadiosity::getClusterFixedDirections, &NeuralRadiosity::setClusterFixedDirections);
    pass.def("getDiagnosticClusterHistory", &NeuralRadiosity::getDiagnosticClusterHistory);
    pass.def("inferDiagnosticSpecInputs", &NeuralRadiosity::inferDiagnosticSpecInputs);
    pass.def("setDiagnosticRenderOptions", &NeuralRadiosity::setDiagnosticRenderOptions);
    pass.def("setBrightReflectionRecovery", &NeuralRadiosity::setBrightReflectionRecovery);
    pass.def("setDiagnosticForceShortHistory", &NeuralRadiosity::setDiagnosticForceShortHistory);
    pass.def("setDiagnosticMotionFarWeights", &NeuralRadiosity::setDiagnosticMotionFarWeights);
    pass.def("setDiagnosticSpatialReuse", &NeuralRadiosity::setDiagnosticSpatialReuse);
    pass.def("setDiagnosticSpatialReuseLegacy", &NeuralRadiosity::setDiagnosticSpatialReuseLegacy);
    pass.def("setDiagnosticSamplingPeriod", &NeuralRadiosity::setDiagnosticSamplingPeriod);
    pass.def_property("visibilityResetSamples", &NeuralRadiosity::getVisibilityResetSamples, &NeuralRadiosity::setVisibilityResetSamples);
    pass.def("setDiagnosticFarModeValidation", &NeuralRadiosity::setDiagnosticFarModeValidation);
    pass.def("setDiagnosticClusterRayBudget", &NeuralRadiosity::setDiagnosticClusterRayBudget);
    pass.def("setDiagnosticGradualFrequencyUpdate", &NeuralRadiosity::setDiagnosticGradualFrequencyUpdate);
    pass.def("setDiagnosticFrequencyCheck", &NeuralRadiosity::setDiagnosticFrequencyCheck);
    pass.def("setDiagnosticFastRebuild", &NeuralRadiosity::setDiagnosticFastRebuild);
    pass.def("setDiagnosticMergeCountConservation", &NeuralRadiosity::setDiagnosticMergeCountConservation);
    pass.def("reapplyDiagnosticPostFilterPlacement", &NeuralRadiosity::reapplyDiagnosticPostFilterPlacement,
        pybind11::arg("placement"), pybind11::arg("minExcess") = 0.1f, pybind11::arg("requireQuietRing") = false);
    pass.def_property("postFilterColorWeight", &NeuralRadiosity::getPostFilterColorWeight, &NeuralRadiosity::setPostFilterColorWeight);
    pass.def_property("postFilterRadius", &NeuralRadiosity::getPostFilterRadius, &NeuralRadiosity::setPostFilterRadius);
    pass.def_property("postFilterStrength", &NeuralRadiosity::getPostFilterStrength, &NeuralRadiosity::setPostFilterStrength);
    pass.def("reapplyDiagnosticPostFilter", &NeuralRadiosity::reapplyDiagnosticPostFilter);
    pass.def("getDiagnosticPostFilterInput", &NeuralRadiosity::getDiagnosticPostFilterInput);
    pass.def("getFarModeValidationStats", &NeuralRadiosity::getFarModeValidationStats);
    pass.def("setDiagnosticHistoryFrozen", &NeuralRadiosity::setDiagnosticHistoryFrozen);
    pass.def_property("trainingPaused", &NeuralRadiosity::getTrainingPaused, &NeuralRadiosity::setTrainingPaused);
    pass.def("requestCameraTrainingHeat", &NeuralRadiosity::requestCameraTrainingHeat);
    pass.def_property_readonly("trainingBatchCount", &NeuralRadiosity::getTrainingBatchCount);
    pass.def_property_readonly("trainDiffuseCount", &NeuralRadiosity::getTrainDiffuseCount);
    pass.def_property_readonly("trainSpecularCount", &NeuralRadiosity::getTrainSpecularCount);
}

extern "C" FALCOR_API_EXPORT void registerPlugin(Falcor::PluginRegistry& registry)
{
    registry.registerClass<RenderPass, NeuralRadiosity>();
    ScriptBindings::registerBinding(regNeuralRadiosity);
}

static uint64_t gpuUsedMBs() {
    cudaDeviceSynchronize();
    size_t freeBytes = 0, totalBytes = 0;
    cudaMemGetInfo(&freeBytes, &totalBytes);
    return (totalBytes - freeBytes) / (1024 * 1024);
}

NeuralRadiosity::NeuralRadiosity(ref<Device> pDevice, const Properties& props) : RenderPass(pDevice)
{
    if (props.has(kVCDAction)) setVCDAction(props[kVCDAction]);
    else if (props.has(kVCDRecovery)) setVCDAction(bool(props[kVCDRecovery]) ? NCR_VCD_ADJUST_THRESHOLDS : NCR_VCD_CLEAR);
    // With the baked diffuse table a training path passes two glossy surfaces before it ends, unless
    // told otherwise: the table knows no view direction, so it cannot say what a glossy surface
    // reflects, which the diffuse network (trained on glossy samples) could. Measured in bathroom, seven
    // views: the glossy pixels are 0.5-3.2 dB below the network's with 0 and within 0.4 dB with 2.
    if (props.has(kDiffuseGI) && !props.has(kRhsGlossyBounces))
    {
        const std::string mode = props[kDiffuseGI];
        if (mode == "baked") mRhsGlossyBounces = 2;
    }
    for (const auto& [key, value] : props)
    {
        if (key == "clusterMode") continue; // Apply after reading legacy flags.
        // Not in the chain below: MSVC nests each `else if` one block deeper and stops at its limit (C1061).
        if (key == kDiffuseCacheUpgrade)
        {
            mDiffuseCacheUpgrade = value;
            continue;
        }
        if (key == kEnableTemporalSpecReuse)
            mEnableRenderSpecTemporalReuse = value;
        else if (key == kEnableClusterVisibilityCheck)
            mEnableClusterVisibilityCheck = value;
        else if (key == kEnableIsolatedHighlightFilter)
            mEnableIsolatedHighlightFilter = value;
        else if (key == kEnableFXAA)
            mEnableFXAA = value;
        else if (key == kEnableMirrorAlbedo)
            mEnableMirrorAlbedo = value;
        else if (key == kMirrorAlbedoHalfRes)
            mMirrorAlbedoHalfRes = value;
        else if (key == kEnvColorEncoding)
            mEnvColorEncoding = value;
        else if (key == kUseNEE)
            mUseNEE = value;
        else if (key == kDiffTrainOnGlossy)
            mDiffTrainOnGlossy = value;
        else if (key == kRandomTrainDir)
            mRandomTrainDir = value;
        else if (key == kPrimaryRaster)
            mPrimaryRaster = value;
        else if (key == kGBufferPrePass)
            mGBufferPrePass = value;
        else if (key == kDiffuseGI)
        {
            const std::string mode = value;
            FALCOR_CHECK(mode == "nn" || mode == "baked", "NeuralRadiosity: diffuseGI is 'nn' or 'baked', not '{}'", mode);
            mDiffuseBaked = mode == "baked";
        }
        else if (key == kDiffuseCachePath)
        {
            const std::string path = value;
            mDiffuseCachePath = path;
        }
        else if (key == kDiffuseCacheRebake)
            mDiffuseCacheRebake = value;
        else if (key == kDiffuseCacheTrainNetwork)
            mDiffuseCacheTrainNetwork = value;
        else if (key == kDiffuseCacheResolution)
            mDiffuseCacheResolution = value;
        else if (key == kDiffuseCacheLevels)
            mDiffuseCacheLevels = value;
        else if (key == kDiffuseCacheIterations)
            mDiffuseCacheIterations = value;
        else if (key == kDiffuseCacheSamplesPerCell)
            mDiffuseCacheSamplesPerCell = value;
        else if (key == kDiffuseCacheGatherPasses)
            mDiffuseCacheGatherPasses = value;
        else if (key == kDiffuseCacheLines)
            mDiffuseCacheLines = value;
        else if (key == kDiffuseCacheMinWeight)
            mDiffuseCacheMinWeight = value;
        else if (key == kDiffuseCacheDenoise)
            mDiffuseCacheDenoise = value;
        else if (key == kDiffuseCacheGlossyWeight)
            mDiffuseCacheGlossyWeight = value;
        else if (key == kDiffuseCacheDiffuseLobes)
            mDiffuseCacheDiffuseLobes = value;
        else if (key == kDiffuseCacheSampling)
        {
            const std::string mode = value;
            FALCOR_CHECK(mode == "walk" || mode == "lines", "NeuralRadiosity: diffuseCacheSampling is 'walk' or 'lines', not '{}'", mode);
            mDiffuseCacheWalk = mode == "walk";
        }
        else if (key == kDiffuseCacheSeeds)
            mDiffuseCacheSeeds = value;
        else if (key == kDiffuseCacheViewpoints)
        {
            // "x y z; x y z; ..."
            const std::string text = value;
            mDiffuseCacheViewpoints.clear();
            std::istringstream points(text);
            std::string point;
            while (std::getline(points, point, ';'))
            {
                std::istringstream numbers(point);
                float3 p;
                if (numbers >> p.x >> p.y >> p.z) mDiffuseCacheViewpoints.push_back(p);
            }
        }
        else if (key == kDiffuseCacheBakeIfMissing)
            mDiffuseCacheBakeIfMissing = value;
        else if (key == kDiffuseCacheMaxValue)
            mDiffuseCacheMaxValue = value;
        else if (key == kTrainSampling)
        {
            const std::string mode = value;
            FALCOR_CHECK(mode == "auto" || mode == "walk" || mode == "pool", "NeuralRadiosity: trainSampling is 'auto', 'walk' or 'pool', not '{}'", mode);
            mTrainSampling = mode == "walk" ? TrainSampling::Walk : mode == "pool" ? TrainSampling::Pool : TrainSampling::Auto;
        }
        else if (key == kTrainScreenShare)
            mTrainScreenShare = value;
        else if (key == kTrainPoolSize)
            mTrainPoolSize = value;
        else if (key == kTrainPoolPath)
        {
            const std::string path = value;
            mTrainPoolPath = path;
        }
        else if (key == kTrainPoolRebake)
            mTrainPoolRebake = value;
        else if (key == kTrainSeenCapacity)
            mTrainSeenCapacity = value;
        else if (key == kTrainSeenPerFrame)
            mTrainSeenPerFrame = value;
        else if (key == kRhsGlossyBounces)
            mRhsGlossyBounces = value;
        else if (key == kEnableTrainSchedule)
            mEnableTrainSchedule = value;
        else if (key == kTrainLrHot)
            mTrainLrHot = value;
        else if (key == kTrainLrCold)
            mTrainLrCold = value;
        else if (key == kTrainEmaHot)
            mTrainEmaHot = value;
        else if (key == kTrainEmaCold)
            mTrainEmaCold = value;
        else if (key == kTrainInitialHotFrames)
            mTrainInitialHotFrames = value;
        else if (key == kTrainHoldFrames)
            mTrainHoldFrames = value;
        else if (key == kTrainCoolFrames)
            mTrainCoolFrames = value;
        else if (key == kTrainCameraHeat)
            mTrainCameraHeat = value;
        else if (key == kTrainSceneHeat)
            mTrainSceneHeat = value;
        else if (key == kTrainLightMotionHeat)
            mTrainLightMotionHeat = value;
        else if (key == kTrainObjectMotionHeat)
            mTrainObjectMotionHeat = value;
        else if (key == kTrainHeatLogInterval)
            mTrainHeatLogInterval = value;
        else if (key == kNumSpecRaysTrain)
            mNumSpecRaysTrain = value;
        else if (key == kNumSpecRaysRender)
            mNumSpecRaysRender = value;
        else if (key == kNumKMeansItersTrain)
            mNumKMeansItersTrain = value;
        else if (key == kNumKMeansItersRender)
            mNumKMeansItersRender = value;
        else if (key == kBatchSize)
        {
            mBatchSizeInit = value;
            mBatchSizeGiven = true;
        }
        else if (key == kNumRHS)
            mNumRHSInit = value;
        else if (key == kRsRRProb)
            mRSRRProb = value;
        else if (key == kSpecularRoughnessThreshold)
            mSpecularRoughnessThreshold = value;
        else if (key == kNormalizeClsScale)
            mNormalizeClsScale = value;
        else if (key == kNLevels)
            mModelConfig.nLevels = value;
        else if (key == kNFeaturesPerLevel)
            mModelConfig.nFeaturesPerLevel = value;
        else if (key == kLog2HashmapSize)
            mModelConfig.log2HashmapSize = value;
        else if (key == kBaseResolution)
            mModelConfig.baseResolution = value;
        else if (key == kPerLevelScale)
            mModelConfig.perLevelScale = value;
        else if (key == kNLevelsSpec)
            mModelConfig.nLevelsSpec = value;
        else if (key == kNFeaturesPerLevelSpec)
            mModelConfig.nFeaturesPerLevelSpec = value;
        else if (key == kLog2HashmapSizeSpec)
            mModelConfig.log2HashmapSizeSpec = value;
        else if (key == kBaseResolutionSpec)
            mModelConfig.baseResolutionSpec = value;
        else if (key == kPerLevelScaleSpec)
            mModelConfig.perLevelScaleSpec = value;
        else if (key == kInterpRatio)
            mModelConfig.interpRatio = value;
        else if (key == kInitSeed)
            mModelConfig.initSeed = value;
        else if (key == kInitGridScale)
            mModelConfig.initGridScale = value;
        else if (key == kInitDiagnostics)
            mModelConfig.initDiagnostics = value;
        else if (key == kDiffNNeurons)
            mModelConfig.diffNNeurons = value;
        else if (key == kDiffNHiddenLayers)
            mModelConfig.diffNHiddenLayers = value;
        else if (key == kSpecNNeurons)
            mModelConfig.specNNeurons = value;
        else if (key == kSpecNHiddenLayers)
            mModelConfig.specNHiddenLayers = value;
        else if (key == kEnableClusterSpatialReuse)
            mEnableClusterSpatialReuse = value;
        else if (key == kUseReferenceConeTrace)
            mUseReferenceConeTrace = value;
        else if (key == kClusterVisibilityResetSamples)
            setVisibilityResetSamples(value);
        else if (key == kVCDAction || key == kVCDRecovery) continue; // Legacy defaults applied above.
        else if (key == kVCDAdjustThresholds) mVCDAdjustThresholds = value;
        else if (key == kVCDShorten) mVCDShorten = value;
        else if (key == kVCDScheduledShorten || key == kVCDMaxCompressions) continue; // Retired VCD schedule.
        else if (key == "mergeTrainRenderSync") mMergeTrainRenderSync = value;
        else if (key == "renderIOChunks") mRenderIOChunks = value;
        else if (key == kCompactFixedDepths) mCompactFixedDepths = value;
        else if (key == "clusterStandaloneFDCT") mStandaloneFDCT = value;
        else if (key == "clusterReprojection") mClusterReprojection = value;
        else if (key == kClusterFixedDirections) mClusterFixedDirections = value;
        else if (key == kShortHistoryOnObjectMotion || key == kGlobalHistoryShorten || key == kBrightHistoryShorten) continue;
        else if (key == kBrightPixelThreshold || key == kBrightSourceThreshold) continue; // Retired brightness gate.
        else if (key == kVCDUnlock) mVCDUnlock = value;
        else if (key == kVCDClear) mVCDClear = value;
        else if (key == kVCDRecoveryThreshold)
        {
            float v = value;
            FALCOR_CHECK(v >= 0.05f && v <= 8.f, "Invalid VCD recovery threshold.");
            mVCDRecoveryThreshold = v;
        }
        else if (key == kVCDRecoveryUnlockRate)
        {
            float v = value;
            FALCOR_CHECK(v >= 0.01f && v <= 1.f, "Invalid VCD recovery unlock rate.");
            mVCDRecoveryUnlockRate = v;
        }
        else if (key == kVCDRecoveryFrames)
        {
            uint32_t v = value;
            FALCOR_CHECK(v >= 1u && v <= 1024u, "Invalid VCD recovery frames.");
            mVCDRecoveryFrames = v;
        }
        else if (key == kClusterMaxRays)
            mClusterMaxRays = value;
        else if (key == kClusterSigmaPriorScale)
            mClusterSigmaPriorScale = value;
        else if (key == kClusterAssignThreshold)
            mClusterAssignThreshold = value;
        else if (key == kClusterAlphaWeight)
            mClusterAlphaWeight = value;
        else if (key == kClusterLockCount)
            mClusterLockCount = value;
        else if (key == kClusterDetectThreshold)
            mClusterDetectThreshold = value;
        else if (key == kClusterDetectRate)
            mClusterDetectRate = value;
        else if (key == kClusterUnlockDrift)
            mClusterUnlockDrift = value;
        else if (key == kClusterMotionDrift)
            mClusterMotionDrift = value;
        else if (key == kClusterMotionMemory)
            mClusterMotionMemory = value;
        else if (key == kClusterUnlockOutlierRate)
            mClusterUnlockOutlierRate = value;
        else if (key == "trainWarmupFrames")
            FALCOR_THROW("trainWarmupFrames was renamed to trainInitialHotFrames (learning-rate heat hold).");
        else if (key == kPostFilterColorWeight)
            mPostFilterColorWeight = value;
        else if (key == kPostFilterRadius)
            setPostFilterRadius(value);
        else if (key == kPostFilterStrength)
            setPostFilterStrength(value);
        else if (key == kEnablePostFilter)
            mEnablePostFilter = value;
        else if (key == kRenderMode)
        {
            const std::string mode = value;
            if (mode == "train") mRenderMode = RenderMode::Train;
            else if (mode == "onlineTrain") mRenderMode = RenderMode::OnlineTrain;
            else if (mode == "render") mRenderMode = RenderMode::Render;
            else if (mode == "idle") mRenderMode = RenderMode::Idle;
            else logWarning("Unknown renderMode '{}' (expected train|onlineTrain|render|idle).", mode);
        }
        else if (key == kLoadModelPath)
        {
            const std::string path = value;
            mLoadModelPath = path;
        }
        else if (key == kTotalTrainSteps)
            mTotalTrainSteps = value;
        else if (key == kSaveCkptInterval)
            mSaveCKPTInterval = value;
        else
            logWarning("Unknown property '{}' in NeuralRadiosity properties.", key);
    }

    if (props.has("clusterMode"))
    {
        const uint32_t mode = clusterModeIndex(props.get<std::string>("clusterMode"));
        mStandaloneFDCT = mode == 2;
        mClusterFixedDirections = mode == 1;
    }

    // Reject invalid startup values before allocating buffers or compiling shaders.
    auto require = [](bool valid, const char* message) { if (!valid) FALCOR_THROW("{}", message); };
    auto unit = [](float x) { return std::isfinite(x) && x >= 0.f && x <= 1.f; };
    require(!props.has("renderIOChunks") || mRenderIOChunks >= 1, "renderIOChunks must be positive.");
    require(unit(mTrainCameraHeat) && unit(mTrainSceneHeat) && unit(mTrainLightMotionHeat) && unit(mTrainObjectMotionHeat),
        "Training heat must be in [0, 1].");
    require(std::isfinite(mTrainLrHot) && mTrainLrHot > 0.f && std::isfinite(mTrainLrCold) && mTrainLrCold > 0.f,
        "Learning rates must be finite and positive.");
    require(unit(mTrainEmaHot) && mTrainEmaHot < 1.f && unit(mTrainEmaCold) && mTrainEmaCold < 1.f,
        "EMA decay must be in [0, 1).");
    require(std::isfinite(mTrainCoolFrames) && mTrainCoolFrames > 0.f, "Cooling time must be positive.");
    require(mNumSpecRaysTrain >= NCR_NUM_CLUSTERS && mNumSpecRaysTrain <= 1024 &&
        mNumSpecRaysRender >= NCR_NUM_CLUSTERS && mNumSpecRaysRender <= 1024, "Specular ray counts must be in [NUM_CLUSTERS, 1024].");
    require(mNumKMeansItersTrain > 0 && mNumKMeansItersRender > 0, "K-means iteration counts must be positive.");
    // Samples from the screen and the pool are all glossy ones (of 32,768 walks 7-49% were): a
    // quarter of the walks' number unless the batch size is given.
    if (poolSamplingWanted() && !mBatchSizeGiven) mBatchSizeInit = NCR_TRAIN_POOL_BATCH_SIZE;
    require(mBatchSizeInit >= kModelBatchAlign && mBatchSizeInit % kModelBatchAlign == 0 && mNumRHSInit > 0 &&
        uint64_t(mBatchSizeInit) * mNumRHSInit <= uint64_t(UINT32_MAX) - kModelBatchAlign && mNumRHSInit <= UINT32_MAX / 8,
        "Batch size must be a positive multiple of 256, with a non-overflowing RHS count.");
    require(unit(mRSRRProb) && mRSRRProb > 0.f && unit(mSpecularRoughnessThreshold), "Invalid RR probability or roughness threshold.");
    // Saved graphs could encode scheduled shortening as their immediate VCD action.
    if (props.has(kVCDScheduledShorten)) setVCDAction(NCR_VCD_ADJUST_THRESHOLDS);
    require(mEnvColorEncoding <= 2, "Environment encoding must be 0, 1 or 2.");
    auto checkGrid = [&](uint32_t levels, uint32_t features, uint32_t hash, uint32_t base, float scale) {
        require(levels >= 1 && levels <= 8 && (features == 2 || features == 4 || features == 8), "Grid levels must be 1..8 and features 2, 4 or 8.");
        require(hash >= 1 && hash <= 24 && base >= 1 && std::isfinite(scale) && scale > 1.f,
            "Grid hash size must be 1..24, base resolution positive, and level scale greater than 1.");
        require(double(base) * std::pow(double(scale), levels - 1) <= 1000000., "Grid resolution is too large.");
    };
    checkGrid(mModelConfig.nLevels, mModelConfig.nFeaturesPerLevel, mModelConfig.log2HashmapSize, mModelConfig.baseResolution, mModelConfig.perLevelScale);
    checkGrid(mModelConfig.nLevelsSpec, mModelConfig.nFeaturesPerLevelSpec, mModelConfig.log2HashmapSizeSpec, mModelConfig.baseResolutionSpec, mModelConfig.perLevelScaleSpec);
    auto width = [](uint32_t n) { return n == 16 || n == 32 || n == 64 || n == 128; };
    require(width(mModelConfig.diffNNeurons) && width(mModelConfig.specNNeurons), "Fused MLP width must be 16, 32, 64 or 128.");
    require(mModelConfig.diffNHiddenLayers > 0 && mModelConfig.specNHiddenLayers > 0, "MLPs need at least one hidden layer.");
    require(std::isfinite(mModelConfig.interpRatio) && mModelConfig.interpRatio > 0.f, "Interpolation ratio must be positive.");
    require(std::isfinite(mModelConfig.initGridScale) && mModelConfig.initGridScale > 0.f && mModelConfig.initGridScale <= 1.f,
        "Initialization grid scale must be in (0, 1].");
    mBatchSize = mBatchSizeInit;
    mNumRHS = mNumRHSInit;
    resetTrainSchedule();

    // Create random engine
    mpSampleGenerator = SampleGenerator::create(mpDevice, SAMPLE_GENERATOR_DEFAULT);

    // Pick the ConeTrace specialization that matches who still uses it. Must run
    // after the properties above, which can change who that is.
    setConeParameters(mRenderMode == RenderMode::Train);
}

Properties NeuralRadiosity::getProperties() const
{
    Properties props;
    props[kEnableTemporalSpecReuse] = mEnableRenderSpecTemporalReuse;
    props[kEnableClusterSpatialReuse] = mEnableClusterSpatialReuse;
    props[kEnableClusterVisibilityCheck] = mEnableClusterVisibilityCheck;
    props[kUseReferenceConeTrace] = mUseReferenceConeTrace;
    props[kClusterMaxRays] = mClusterMaxRays;
    props[kClusterVisibilityResetSamples] = mClusterVisibilityResetSamples;
    props[kClusterSigmaPriorScale] = mClusterSigmaPriorScale;
    if (immediateVCDAction()) props[kVCDAction] = immediateVCDAction();
    props[kVCDRecovery] = mVCDAdjustThresholds;
    props[kVCDAdjustThresholds] = mVCDAdjustThresholds;
    props[kVCDShorten] = mVCDShorten;
    props["mergeTrainRenderSync"] = mMergeTrainRenderSync;
    if (mRenderIOChunks) props["renderIOChunks"] = mRenderIOChunks;
    props[kCompactFixedDepths] = mCompactFixedDepths;
    props["clusterMode"] = getClusterMode();
    props["clusterReprojection"] = mClusterReprojection;
    props[kVCDUnlock] = mVCDUnlock;
    props[kVCDClear] = mVCDClear;
    props[kVCDRecoveryThreshold] = mVCDRecoveryThreshold;
    props[kVCDRecoveryUnlockRate] = mVCDRecoveryUnlockRate;
    props[kVCDRecoveryFrames] = mVCDRecoveryFrames;
    props[kClusterAssignThreshold] = mClusterAssignThreshold;
    props[kClusterAlphaWeight] = mClusterAlphaWeight;
    props[kClusterLockCount] = mClusterLockCount;
    props[kClusterDetectThreshold] = mClusterDetectThreshold;
    props[kClusterDetectRate] = mClusterDetectRate;
    props[kClusterUnlockDrift] = mClusterUnlockDrift;
    props[kClusterMotionDrift] = mClusterMotionDrift;
    props[kClusterMotionMemory] = mClusterMotionMemory;
    props[kClusterUnlockOutlierRate] = mClusterUnlockOutlierRate;
    props[kEnablePostFilter] = mEnablePostFilter;
    props[kPostFilterStrength] = mPostFilterStrength;
    props[kPostFilterRadius] = mPostFilterRadius;
    props[kPostFilterColorWeight] = mPostFilterColorWeight;
    props[kEnableIsolatedHighlightFilter] = mEnableIsolatedHighlightFilter;
    props[kEnableFXAA] = mEnableFXAA;
    props[kEnableMirrorAlbedo] = mEnableMirrorAlbedo;
    props[kMirrorAlbedoHalfRes] = mMirrorAlbedoHalfRes;
    props[kEnvColorEncoding] = mEnvColorEncoding;
    props[kUseNEE] = mUseNEE;
    props[kDiffTrainOnGlossy] = mDiffTrainOnGlossy;
    props[kRandomTrainDir] = mRandomTrainDir;
    props[kPrimaryRaster] = mPrimaryRaster;
    props[kGBufferPrePass] = mGBufferPrePass;
    props[kDiffuseGI] = mDiffuseBaked ? "baked" : "nn";
    if (!mDiffuseCachePath.empty()) props[kDiffuseCachePath] = mDiffuseCachePath;
    props[kDiffuseCacheTrainNetwork] = mDiffuseCacheTrainNetwork;
    props[kDiffuseCacheResolution] = mDiffuseCacheResolution;
    props[kDiffuseCacheLevels] = mDiffuseCacheLevels;
    props[kDiffuseCacheIterations] = mDiffuseCacheIterations;
    props[kDiffuseCacheSamplesPerCell] = mDiffuseCacheSamplesPerCell;
    props[kDiffuseCacheGatherPasses] = mDiffuseCacheGatherPasses;
    props[kDiffuseCacheLines] = mDiffuseCacheLines;
    props[kDiffuseCacheMinWeight] = mDiffuseCacheMinWeight;
    props[kDiffuseCacheDenoise] = mDiffuseCacheDenoise;
    props[kDiffuseCacheGlossyWeight] = mDiffuseCacheGlossyWeight;
    props[kDiffuseCacheDiffuseLobes] = mDiffuseCacheDiffuseLobes;
    props[kDiffuseCacheSampling] = mDiffuseCacheWalk ? "walk" : "lines";
    props[kDiffuseCacheSeeds] = mDiffuseCacheSeeds;
    props[kDiffuseCacheBakeIfMissing] = mDiffuseCacheBakeIfMissing;
    props[kDiffuseCacheMaxValue] = mDiffuseCacheMaxValue;
    props[kTrainSampling] = mTrainSampling == TrainSampling::Walk ? "walk" : mTrainSampling == TrainSampling::Pool ? "pool" : "auto";
    props[kTrainScreenShare] = mTrainScreenShare;
    props[kTrainPoolSize] = mTrainPoolSize;
    if (!mTrainPoolPath.empty()) props[kTrainPoolPath] = mTrainPoolPath;
    props[kTrainSeenCapacity] = mTrainSeenCapacity;
    props[kTrainSeenPerFrame] = mTrainSeenPerFrame;
    props[kRhsGlossyBounces] = mRhsGlossyBounces;
    props[kEnableTrainSchedule] = mEnableTrainSchedule;
    props[kTrainLrHot] = mTrainLrHot;
    props[kTrainLrCold] = mTrainLrCold;
    props[kTrainEmaHot] = mTrainEmaHot;
    props[kTrainEmaCold] = mTrainEmaCold;
    props[kTrainInitialHotFrames] = mTrainInitialHotFrames;
    props[kTrainHoldFrames] = mTrainHoldFrames;
    props[kTrainCoolFrames] = mTrainCoolFrames;
    props[kTrainCameraHeat] = mTrainCameraHeat;
    props[kTrainSceneHeat] = mTrainSceneHeat;
    props[kTrainLightMotionHeat] = mTrainLightMotionHeat;
    props[kTrainObjectMotionHeat] = mTrainObjectMotionHeat;
    props[kTrainHeatLogInterval] = mTrainHeatLogInterval;
    props[kTotalTrainSteps] = mTotalTrainSteps;
    props[kSaveCkptInterval] = mSaveCKPTInterval;
    if (!mLoadModelPath.empty()) props[kLoadModelPath] = mLoadModelPath;
    props[kNumSpecRaysTrain] = mNumSpecRaysTrain;
    props[kNumSpecRaysRender] = mNumSpecRaysRender;
    props[kNumKMeansItersTrain] = mNumKMeansItersTrain;
    props[kNumKMeansItersRender] = mNumKMeansItersRender;
    props[kBatchSize] = mBatchSizeInit;
    props[kNumRHS] = mNumRHSInit;
    props[kRsRRProb] = mRSRRProb;
    props[kSpecularRoughnessThreshold] = mSpecularRoughnessThreshold;
    props[kNormalizeClsScale] = mNormalizeClsScale;
    props[kNLevels] = mModelConfig.nLevels;
    props[kNFeaturesPerLevel] = mModelConfig.nFeaturesPerLevel;
    props[kLog2HashmapSize] = mModelConfig.log2HashmapSize;
    props[kBaseResolution] = mModelConfig.baseResolution;
    props[kPerLevelScale] = mModelConfig.perLevelScale;
    props[kNLevelsSpec] = mModelConfig.nLevelsSpec;
    props[kNFeaturesPerLevelSpec] = mModelConfig.nFeaturesPerLevelSpec;
    props[kLog2HashmapSizeSpec] = mModelConfig.log2HashmapSizeSpec;
    props[kBaseResolutionSpec] = mModelConfig.baseResolutionSpec;
    props[kPerLevelScaleSpec] = mModelConfig.perLevelScaleSpec;
    props[kInterpRatio] = mModelConfig.interpRatio;
    props[kInitSeed] = mModelConfig.initSeed;
    props[kInitGridScale] = mModelConfig.initGridScale;
    props[kInitDiagnostics] = mModelConfig.initDiagnostics;
    props[kDiffNNeurons] = mModelConfig.diffNNeurons;
    props[kDiffNHiddenLayers] = mModelConfig.diffNHiddenLayers;
    props[kSpecNNeurons] = mModelConfig.specNNeurons;
    props[kSpecNHiddenLayers] = mModelConfig.specNHiddenLayers;
    return props;
}

RenderPassReflection NeuralRadiosity::reflect(const CompileData& compileData)
{
    RenderPassReflection reflector;
    const uint2 sz = RenderPassHelpers::calculateIOSize(mOutputSizeSelection, mFixedOutputSize, compileData.defaultTexDims);

    addRenderPassInputs(reflector, kInputChannels);
    // The G-buffer channels are also the targets the rasterized G-buffer is drawn into.
    addRenderPassOutputs(reflector, kOutputChannels, ResourceBindFlags::UnorderedAccess | ResourceBindFlags::RenderTarget, sz);

    return reflector;
}

std::string NeuralRadiosity::getClusterMode() const
{
    return kClusterModes[mStandaloneFDCT ? 2 : (mClusterFixedDirections ? 1 : 0)].label;
}

void NeuralRadiosity::setClusterMode(const std::string& name)
{
    const uint32_t mode = clusterModeIndex(name);
    if ((mode == 2) != mStandaloneFDCT)
    {
        mClusterFixedDirections = mode == 1;
        setClusterTrackingMode(mode == 2, mClusterReprojection);
    }
    else if (!mStandaloneFDCT)
        setClusterFixedDirections(mode == 1);
}

void NeuralRadiosity::setClusterTrackingMode(bool standalone, bool reprojection)
{
    if (mStandaloneFDCT == standalone && mClusterReprojection == reprojection) return;
    clearHistory();
    mStandaloneFDCT = standalone;
    mClusterReprojection = reprojection;
    mClusterHistoryWriteIdx = 0;
    if (!usesFixedDepths()) mpClusterMotionDepths.reset();
    // Drop reflected bindings too, so disabled histories can actually be released.
    mpClusterReproject.reset();
    mpConeTraceScreen.reset();
    mpClusterSpatialReuse.reset();
    mpClusterHistory[0].reset();
    mVarsChanged = true;
}

void NeuralRadiosity::setCompactFixedDepths(bool enabled)
{
    if (mCompactFixedDepths == enabled) return;
    mCompactFixedDepths = enabled;
    if (!usesFixedDepths()) return;
    clearHistory();
    mFixedDepthScale = 0.f;
    mpConeTraceScreen.reset();
    mpClusterReproject.reset();
    mpClusterMotionDepths.reset();
    mpPreviousFixedDepths.reset();
    mpClusterHistory[0].reset(); // Recreate both depth banks at the selected stride.
    mVarsChanged = true;
}

void NeuralRadiosity::setClusterFixedDirections(bool enabled)
{
    if (mClusterFixedDirections == enabled) return;
    if (mStandaloneFDCT) { mClusterFixedDirections = enabled; return; }
    clearHistory();
    mClusterFixedDirections = enabled;
    mpConeTraceScreen.reset();
    mpClusterSpatialReuse.reset();
    mFixedDepthScale = 0.f;
    mpClusterMotionDepths.reset();
    mVarsChanged = true;
}

void NeuralRadiosity::execute(RenderContext* pRenderContext, const RenderData& renderData)
{
    // renderData holds the requested resources
    const auto& pOutput = renderData.getTexture(kOutputColor);
    FALCOR_ASSERT(pOutput);

    // Set output frame dimension.
    updateFrameDim(uint2(pOutput->getWidth(), pOutput->getHeight()));

    // If there is no scene, clear the output and return.
    if (mpScene == nullptr)
    {
        clearRenderPassChannels(pRenderContext, kOutputChannels, renderData);
        return;
    }

    // A sudden geometry edit must be checked with the previous direction before
    // replacing its reference. Continuous motion still advances the windows.
    // This clock is independent of the training schedule and works while paused.
    mClusterVisibilityFrameAdvanced = !mClusterGeometryMoved || mClusterGeometryMovedPreviousFrame;
    if (mClusterVisibilityFrameAdvanced) ++mClusterVisibilityFrame;
    // Two independent twelve-direction windows after a geometry edit.
    const auto& camera = mpScene->getCamera()->getData();
    const bool viewChanged = std::memcmp(&camera.viewProjMatNoJitter, &camera.prevViewProjMatNoJitter,
                                         sizeof(camera.viewProjMatNoJitter)) != 0;
    // A short history can still carry the same isolated hit on the first still frame.
    mViewJustStopped = !viewChanged && mPreviousViewChanged && mClusterHistoryValid;
    mPreviousViewChanged = viewChanged;
    if (viewChanged) mMotionFarWeightFrames = kMotionFarWeightFadeFrames + 1;
    else if (mMotionFarWeightFrames) --mMotionFarWeightFrames;
    if (!mClusterHistoryValid || viewChanged) mClusterFrequencyFrames = 0;
    else if (mClusterGeometryMoved) mClusterFrequencyFrames = 200;
    else if (mClusterFrequencyFrames) --mClusterFrequencyFrames;
    mClusterGeometryMovedPreviousFrame = mClusterGeometryMoved;
    mClusterGeometryMoved = false;

    // Prepare lighting data.
    prepareLighting(pRenderContext);

    // Update shader program specialization.
    updatePrograms(pRenderContext, renderData);

    // Prepare the roughness-addressable environment cubemap.
    // preparePrefiltEnvCubemap(pRenderContext);

    // Prepare resources.
    prepareResources(pRenderContext, renderData);
    if (usesFixedDepths() && mCompactFixedDepths && useClusterReuse())
    {
        const float diagonal = std::max(length(mpScene->getSceneBounds().extent()), 1e-3f);
        // Keep a bank's codebook fixed while it is live. The last code reaches
        // nearly 255 * scale; reinitialize before a growing scene exceeds it.
        if (mFixedDepthScale == 0.f || diagonal > 254.f * mFixedDepthScale)
        {
            if (mFixedDepthScale > 0.f) clearRenderTemporalHistory(pRenderContext);
            mFixedDepthScale = diagonal / 32.f;
        }
    }

    mVarsChanged = false;

    if (mDiffuseBaked && !mDiffuseCache.ready()) prepareDiffuseCache(pRenderContext, renderData);
    if (poolSamplingWanted() && !mpTrainPoolBaked) prepareTrainPool(pRenderContext, renderData);
    mRenderCountsPrepared = false;

    bakeBegin();

    const bool diagnose = mDiagnosticInterval && ((mFrameCount + 1) % mDiagnosticInterval == 0 || mFrameCount == 0);
    mpNRModel->setTrainingDiagnostics(diagnose);
    const bool mergeUpdate = mMergeTrainRenderSync && !mTrainingPaused && mRenderMode == RenderMode::OnlineTrain &&
        useClusterReuse() && mpDevice->getType() == Device::Type::Vulkan;
    // Train the model. Scripted pauses leave optimizer/EMA/schedule untouched.
    if (!mTrainingPaused && (mRenderMode == RenderMode::Train || mRenderMode == RenderMode::OnlineTrain))
    {
        updateTrainSchedule();
        train(pRenderContext, renderData, mergeUpdate);
        if (!mergeUpdate) ++mTrainingBatchCount;
    }

    // Render the scene.
    if (mRenderMode == RenderMode::Render || mRenderMode == RenderMode::OnlineTrain)
    {
        render(pRenderContext, renderData, mergeUpdate);
    }

    bakeExport(pRenderContext);
    if (diagnose) runDiagnostics(pRenderContext, renderData);
    bakeTrack(pRenderContext);
    mFrameCount++;
}

void NeuralRadiosity::renderUI(Gui::Widgets& widget)
{
    widget.text(fmt::format("Frame count: {}", mFrameCount));
    if (mDiffuseBaked)
    {
        // A startup choice (`diffuseGI`): the shaders are compiled for it.
        widget.text(mDiffuseCache.ready()
            ? fmt::format("Diffuse GI: baked table, cell {:.4f}, {:.1f} MB", mDiffuseCache.info().cellSize, double(mDiffuseCache.tableBytes()) / (1024.0 * 1024.0))
            : std::string("Diffuse GI: baked table (not loaded yet)"));
        if (usePoolSampling())
            widget.text(fmt::format("Training samples: {} a frame, up to {} glossy pixels, the rest from the pool ({} baked points, ring of {})",
                mBatchSize, trainScreenQuota(), mTrainPoolBakedCount, mTrainSeenCapacity));
    }
    if (widget.dropdown("Render Mode", mRenderMode))
    {
        mVarsChanged = true;
        if (mRenderMode == RenderMode::Train)
        {
            mFrameCount = 0;
            setConeParameters(true);
        }
        else if (mRenderMode == RenderMode::Render || mRenderMode == RenderMode::OnlineTrain)
        {
            setConeParameters(false);
        }
        if (mpNRModel) mpNRModel->setOnline(mRenderMode != RenderMode::Train);
    }


    if (widget.button("Load model state"))
    {
        std::filesystem::path path;
        if (mpNRModel && openFileDialog(kModelStateFilters, path))
        {
            mpNRModel->loadState(path.string());
        }
    }

    if (widget.button("Save model state"))
    {
        std::filesystem::path path;
        if (mpNRModel && saveFileDialog(kModelStateFilters, path))
        {
            mpNRModel->saveState(path.string());
        }
    }

    if (auto training = widget.group("Training", false))
    {
        if (training.button("Resume training from ckpt"))
        {
            mVarsChanged = true;
            std::filesystem::path path;
            if (mpNRModel && openFileDialog(kModelStateFilters, path))
            {
                uint32_t frameCountFromFile = 0;
                try
                {
                    frameCountFromFile = std::stoi(path.stem().string());
                    mFrameCount = frameCountFromFile;
                    mRenderMode = RenderMode::Train;
                    setConeParameters(true);
                }
                catch(const std::exception& e)
                {
                    logError(e.what());
                }

                mpNRModel->loadState(path.string());
            }
        }

        if (training.button("Load train cameras"))
        {
            std::filesystem::path path;
            if (openFileDialog(kCameraJsonFilters, path))
            {
                loadTrainCamerasFromFile(path);
                mVarsChanged = true;
            }
        }

        training.text(fmt::format("Train batchsize: {}, RHS samples: {}", mBatchSize, mNumRHS));
        training.text(fmt::format("Num spec rays: {}, clusters: {}, KMeans iters: {}", mNumSpecRays, mNumClusters, mNumKMeansIters));
        training.text(fmt::format("Train cameras: {}", mTrainCameras.size()));
        training.text(mTrainCameraPath.empty() ? "Camera file: N/A" : fmt::format("Camera file: {}", mTrainCameraPath.filename().string()));

        if (!mTrainCameraPath.empty())
        {
            training.tooltip(mTrainCameraPath.string());
        }

        if (training.checkbox("Use NEE", mUseNEE))
        {
            mVarsChanged = true;
        }
        if (training.checkbox("Rasterize G-Buffer", mPrimaryRaster))
        {
            // Also a compile-time switch of the training samples (mirrors and glass as glossy surfaces).
            mpRandomSmooth = nullptr;
            mVarsChanged = true;
        }
        training.tooltip(
            "The G-buffer comes from one draw of the scene instead of a traced path per pixel.\n"
            "Mirrors and glass are then glossy surfaces the specular network answers for.\n"
            "Off: FirstSmoothPass traces a ray per pixel and follows mirrors and glass."
        );
        if (mPrimaryRaster)
        {
            training.checkbox("G-Buffer Depth Pre-Pass", mGBufferPrePass);
            training.tooltip(
                "On: a depth-only draw first, then the G-buffer with the depth test Equal (this GPU).\n"
                "Off: one draw, as baked for tile-based GPUs, which reject hidden fragments themselves;\n"
                "here every covered fragment is then shaded."
            );
        }
        training.var("RHS Glossy Bounces", mRhsGlossyBounces, 0u, 8u);
        training.tooltip(
            "Maximum extra BSDF scatters at non-delta glossy hits on an RHS training path.\n"
            "0 queries the diffuse network at the first such hit."
        );
        training.checkbox("Diffuse Trains On Glossy", mDiffTrainOnGlossy);
        training.tooltip("Include glossy samples in diffuse training and query the diffuse network at glossy hits after the bounce budget is spent.");

        if (auto group = training.group("Training Schedule", false))
        {
            group.checkbox("Enable", mEnableTrainSchedule);
            group.tooltip("Off: always train with the hot learning rate and EMA decay.");
            group.text(fmt::format("Heat {:.2f}  hold {}", mTrainHeat, mTrainHoldLeft));
            group.var("Log every N frames", mTrainHeatLogInterval, 0u, 10000u);
            group.tooltip("Print heat, hold/cooling, LR, EMA decay and the events seen to the log every N training frames,\n"
                          "and at once when a camera or scene event raises the heat. 0 = off.");
            group.var("LR hot", mTrainLrHot, 1e-5f, 1e-1f, 1e-4f, false, "%.5f");
            group.var("LR cold", mTrainLrCold, 1e-5f, 1e-1f, 1e-4f, false, "%.5f");
            group.var("EMA hot", mTrainEmaHot, 0.f, 0.9999f, 0.001f, false, "%.4f");
            group.var("EMA cold", mTrainEmaCold, 0.f, 0.9999f, 0.001f, false, "%.4f");
            group.var("Initial hot frames", mTrainInitialHotFrames, 0u, 10000u);
            group.tooltip("Frames held fully hot after the scene loads or the schedule is reset.");
            group.var("Hold frames", mTrainHoldFrames, 0u, 10000u);
            group.tooltip("Minimum frames held after an event raises the heat.");
            group.var("Cool frames", mTrainCoolFrames, 1.f, 10000.f, 1.f);
            group.tooltip("Time constant of the decay toward cold once nothing changes.");
            group.var("Camera heat", mTrainCameraHeat, 0.f, 1.f, 0.05f);
            group.tooltip("Heat while the camera moves. The network is world-space, so this only speeds up newly seen regions.");
            group.var("Scene heat", mTrainSceneHeat, 0.f, 1.f, 0.05f);
            group.tooltip("Heat for scene edits, or scene changes while the camera moves.");
            group.var("Light motion heat", mTrainLightMotionHeat, 0.f, 1.f, 0.05f);
            group.tooltip("Fixed camera: moving analytic lights or emissive geometry.");
            group.var("Object motion heat", mTrainObjectMotionHeat, 0.f, 1.f, 0.05f);
            group.tooltip("Fixed camera: moving non-emissive geometry only.");
            if (group.button("Reset schedule")) resetTrainSchedule();
        }
    }

    if (auto inputs = widget.group("Model Inputs (Advanced)", false))
    {
        inputs.checkbox("Mirror Albedo", mEnableMirrorAlbedo);
        inputs.tooltip("Trace one mirror ray: ordinary surfaces use albedo; emissive surfaces use -log(1 + emission).");
        if (mEnableMirrorAlbedo)
        {
            if (inputs.checkbox("Mirror Albedo Half Resolution", mMirrorAlbedoHalfRes)) mVarsChanged = true;
            inputs.tooltip(
                "Render path with specular clusters: one mirror ray per 2x2 pixel block instead of one per specular pixel,\n"
                "interpolated along surfaces. Training samples always trace their own mirror ray."
            );
        }
        {
            static const Gui::DropdownList kEnvEncodings = {{0, "Linear"}, {1, "Signed log"}, {2, "Log"}};
            inputs.dropdown("Env Color Encoding", kEnvEncodings, mEnvColorEncoding);
            inputs.tooltip(
                "How a mirror-ray miss enters the shared env/albedo input channels.\n"
                "Signed log: -log(1 + env). Ordinary surfaces keep albedo; emissive surfaces always use -log(1 + emission)."
            );
        }
    }

    if (auto group = widget.group("Specular Clusters", true))
    {
        if (group.checkbox("Enable", mEnableRenderSpecTemporalReuse))
        {
            // Toggling changes whether ConeTrace is still on the render path, which
            // in turn changes its NUM_SPEC_RAYS specialization.
            setConeParameters(mRenderMode == RenderMode::Train);
            clearRenderTemporalHistory(mpDevice->getRenderContext());
            mVarsChanged = true;
        }
        group.tooltip(
            "Enable the selected cluster tracking mode. Disable to fit fresh samples with K-Means every frame."
        );

        if (mEnableRenderSpecTemporalReuse)
        {
            uint32_t mode = mStandaloneFDCT ? 2u : (mClusterFixedDirections ? 1u : 0u);
            if (group.dropdown("Mode", kClusterModes, mode)) setClusterMode(kClusterModes[mode].label);
            group.tooltip(
                "ClusterReuse accumulates samples into cluster history.\n"
                "ClusterReuse+Rolling switches eligible stationary receivers to rolling depth samples.\n"
                "ClusterRolling replaces one of 32 samples and refits each active glossy pixel every frame."
            );

            uint32_t ioChunks = mFullDiagnosticIO ? 1u : renderIOChunks();
            if (group.var("Render I/O Chunks", ioChunks, 1u, std::max(16u, mRenderIOChunks)))
            {
                mRenderIOChunks = ioChunks;
                mFullDiagnosticIO = false;
                mVarsChanged = true;
            }
            group.tooltip("1 uses full-frame network I/O. More chunks use less GPU memory and can increase frame time.");

            if (usesFixedDepths())
            {
                bool compact = mCompactFixedDepths;
                if (group.checkbox("12-bit Rolling Depths", compact)) setCompactFixedDepths(compact);
                group.tooltip("Store 32 rolling depth samples per pixel in 12 bits each. Switching encoding clears cluster history.");
            }
            if (group.button("Clear History")) clearHistory();
            if (auto settings = group.group("Reprojection Settings", false))
            {
                bool reprojection = mClusterReprojection;
                if (settings.checkbox("Reprojection", reprojection)) setClusterTrackingMode(mStandaloneFDCT, reprojection);
                if (mClusterReprojection)
                {
                    settings.var("Normal Threshold", mClusterNormalThreshold, 0.f, 1.f, 0.005f);
                    settings.var("Roughness Threshold", mClusterRoughnessThreshold, 0.f, 1.f, 0.005f);
                    settings.var("Position Tolerance", mClusterPosThresholdRel, 0.f, 0.5f, 0.001f);
                }
            }
            if (auto history = group.group("History Diagnostics", false))
            {
                history.checkbox("Clear On Geometry Moved", mClearHistoryOnGeometryMoved);
                history.tooltip("Clear render history on each frame with moving geometry.");
            }

            if (!mStandaloneFDCT)
            {
                if (auto reuse = group.group("ClusterReuse Settings", true)) renderClusterReuseUI(reuse);
            }
        }
        else if (auto diagnostics = group.group("Diagnostics", false))
        {
            if (diagnostics.checkbox("Use Training Ray Count", mUseReferenceConeTrace))
                setConeParameters(mRenderMode == RenderMode::Train);
            diagnostics.tooltip(fmt::format("Use the configured training ray count ({}) for the reference cone trace.", mNumSpecRaysTrain));
        }
    }

    if (auto filter = widget.group("Post Filter", false))
    {
        if (filter.checkbox("Enable", mEnablePostFilter)) mVarsChanged = true;
        if (mEnablePostFilter)
        {
            filter.var("Radius", mPostFilterRadius, 1u, 7u);
            filter.tooltip("Kernel width is 2*radius+1. Radius 3/4/5 uses 49/81/121 taps. Larger kernels cost more and can soften detail.");
            filter.var("Strength", mPostFilterStrength, 1.f, 16.f, 0.1f);
            filter.tooltip("1 preserves the original filter. Higher values relax albedo/color weights without more taps; fine textures may soften.");
            filter.checkbox("Color Weight", mPostFilterColorWeight);
            filter.tooltip("Use HDR radiance similarity; albedo, normal and spatial weights remain active when disabled.");
            filter.checkbox("Isolated Highlight Filter", mEnableIsolatedHighlightFilter);
            if (filter.checkbox("FXAA", mEnableFXAA)) mVarsChanged = true;
        }
    }
}

void NeuralRadiosity::renderClusterReuseUI(Gui::Widgets& group)
{
    if (auto vcd = group.group("Visibility Change Detection", true))
    {
        if (vcd.checkbox("Enable VCD", mEnableClusterVisibilityCheck)) clearHistory();
        vcd.tooltip("Enable visibility checks for cluster reuse and stationary rolling takeover.");
        const bool recoveryActive = mEnableClusterVisibilityCheck && mVCDAdjustThresholds;
        if (recoveryActive) vcd.text("1: normal   2: after VCD   (2 returns to 1)");
        vcd.var("lambda_d1", mClusterDetectThreshold, 0.1f, 8.f, 0.05f);
        vcd.tooltip("Normal detector distance threshold. Smaller values classify more hits as outliers. This does not change cluster assignment.");
        if (recoveryActive)
        {
            vcd.var("lambda_d2", mVCDRecoveryThreshold, 0.05f, 8.f, 0.01f);
            vcd.tooltip("Detector distance threshold immediately after VCD. Gradually returns to lambda_d1; VCD itself keeps counts and the mixture intact.");
        }
        vcd.var("Unlock Rate 1", mClusterUnlockOutlierRate, 0.05f, 1.f, 0.01f);
        vcd.tooltip("Normal outlier-score threshold for unlocking. Lower = easier to unlock. This is not the detector EMA update rate.");
        if (recoveryActive)
        {
            vcd.var("Unlock Rate 2", mVCDRecoveryUnlockRate, 0.01f, 1.f, 0.01f);
            vcd.tooltip("Outlier-score threshold after VCD. Gradually returns to Unlock Rate 1. Equal values disable this part of adaptation.");
            vcd.var("Recovery Frames (2 -> 1)", mVCDRecoveryFrames, 1u, 1024u);
            vcd.tooltip("Linear recovery of both thresholds from 2 to 1. Repeated VCD changes restart the countdown; beta is unchanged.");
        }

    }

    group.var("Lock Count (N_lock)", mClusterLockCount, 1.f, 255.f, 1.f);
    group.tooltip("Effective observations required before the cluster mixture freezes. This is not a frame count or samples per cluster.");

    if (auto advanced = group.group("Advanced", false))
    {
        advanced.var("Assign Threshold (lambda)", mClusterAssignThreshold, 0.05f, 8.f, 0.01f);
        advanced.tooltip("Depth-mode assignment threshold, separate from lambda_d1/d2. Smaller values split modes more finely. Clear History to compare a new partition from scratch.");
        advanced.var("Detect Rate (beta)", mClusterDetectRate, 0.02f, 0.5f, 0.005f);
        advanced.tooltip("EMA update rate of the outlier score per eligible detector observation, not per frame. It does not blend image colors.");
        advanced.var("Max Rays / Pixel", mClusterMaxRays, 1u, 4u);
        advanced.tooltip("Regular sampling loop limit. The global budget may limit extra rays.");
        advanced.var("Max Count (N_max)", mClusterMaxCount, 1.f, 255.f, 1.f);
        advanced.tooltip("Per-mode mean/variance count cap while accumulating; distinct from Lock Count.");
        advanced.var("Release Weight", mClusterWeakWeight, 0.f, 0.5f, 0.005f);
        advanced.tooltip("Release an individual mode when its weight falls below this threshold.");
        advanced.var("Sigma Prior Scale", mClusterSigmaPriorScale, 0.f, 2.f, 0.01f);
        advanced.tooltip("Initial spread of a new mode. 0 matches the training path's single-sample scale.");

        if (auto motion = advanced.group("Motion", false))
        {
            motion.var("Motion Memory", mClusterMotionMemory, 1.f, 32.f, 1.f);
            motion.tooltip("Effective history cap while moving. Shorter history follows motion faster but is noisier.");
            motion.var("Motion Drift", mClusterMotionDrift, 0.f, 1.f, 0.001f);
            motion.tooltip("Per-frame anchor drift in cone radii above which a pixel uses the moving-history cap.");
            motion.var("Unlock Drift", mClusterUnlockDrift, 0.05f, 4.f, 0.05f);
            motion.tooltip("Accumulated anchor drift in cone radii that unlocks a frozen mixture.");
        }
        if (auto spatial = advanced.group("Spatial Reuse", false))
        {
            spatial.checkbox("Enable", mEnableClusterSpatialReuse);
            if (mEnableClusterSpatialReuse)
            {
                spatial.var("Taps", mClusterNumTaps, 0u, 16u);
                spatial.var("Radius Scale", mClusterGatherRadiusScale, 0.f, 8.f, 0.05f);
                spatial.var("Max Radius (px)", mClusterMaxGatherRadius, 1.f, 32.f, 0.5f);
                spatial.var("Gamma Max", mClusterGammaMax, 0.f, 1.f, 0.01f);
                spatial.var("Gamma Min", mClusterGammaMin, 0.f, 1.f, 0.01f);
                spatial.var("Confidence Count", mClusterConfidenceCount, 1.f, 255.f, 1.f);
            }
        }
        if (auto diagnostics = advanced.group("Diagnostics", false))
        {
            diagnostics.checkbox("Bright Reflection Recovery", mBrightReflectionRecovery);
            diagnostics.tooltip("Use the existing visibility ray to detect a lost bright emitter or environment. During geometry motion, nearby bright pixels on the same surface can also shorten their history.");
            diagnostics.checkbox("Force Short History", mDiagnosticForceShortHistory);
            diagnostics.tooltip("Apply the Motion Memory observation cap to reprojected clusters every frame, even with a stationary camera.");
        }
    }
}

void NeuralRadiosity::setScene(RenderContext* pRenderContext, const ref<Scene>& pScene)
{
    mpScene = pScene;
    mDiffuseCache = {};
    mpTrainPoolBaked = nullptr;
    mpTrainPoolSeen = nullptr;
    mpTrainSample = nullptr;
    mDiffuseCacheMotionWarned = false;
    mFullDiagnosticIO = false;
    mDiagnosticHistoryFrozen = false;
    mDiagnosticSpatialReuseLegacy = false;
    mEnableFarModeValidation = true;
    mDiagnosticSamplingPeriod = 0;
    mDiagnosticVCDImmediateUnlock = false;
    mDiagnosticEagerFrequencySurvey = false;
    mConserveClusterMergeCounts = true;
    mEnableClusterFastRebuild = true;
    mEnableClusterRayBudget = true;
    mMotionFarWeightFrames = 0;
    mPreviousViewChanged = mViewJustStopped = false;
    mClusterVisibilityFrame = 0;
    mClusterVisibilityFrameAdvanced = true;
    mClusterGeometryMoved = false;
    mClusterGeometryMovedPreviousFrame = false;
    mFixedDepthScale = 0.f;
    mpPreviousFixedDepths.reset();
    mpClusterMotionDepths.reset();
    mpFarValidationStats.reset();
    mpClusterFrequencyCounts.reset();
    mClusterFrequencyFrames = 0;
    mpDiagnosticLHS.reset();
    mpDiagnosticRHS.reset();
    mpFirstSmoothPass = nullptr;
    mpGBufferRasterProgram = nullptr;
    mpGBufferRasterVars = nullptr;
    mpGBufferRasterState = nullptr;
    mpGBufferDepthProgram = nullptr;
    mpGBufferDepthVars = nullptr;
    mpGBufferDepthState = nullptr;
    mpGBufferSingleProgram = nullptr;
    mpGBufferSingleVars = nullptr;
    mpGBufferSingleState = nullptr;
    mpGBufferFinish = nullptr;
    mpDiffuseLookup = nullptr;
    mpTrainSample = nullptr;
    mpConeTrace = nullptr;
    mpSpecPrimary = nullptr;
    mpClusterReproject = nullptr;
    mpConeTraceScreen = nullptr;
    mpMirrorAlbedoHalfPass = nullptr;
    mpClusterSpatialReuse = nullptr;
    mpResolvePass = nullptr;
    mpPostFilterPass = nullptr;
    mpIsolatedHighlightPass = nullptr;
    mpPostFilterOutputColor.reset();
    mpPostFXAAPass = nullptr;
    mpPrefiltEnvInitPass = nullptr;
    mpPrefiltEnvDownsamplePass = nullptr;
    mpPrefiltEnvCubemap = nullptr;
    mpClusterHistory[0] = nullptr;
    mpClusterHistory[1] = nullptr;
    mClusterHistoryValid = false;
    mPrefiltEnvDirty = true;
    mVarsChanged = true;
    resetTrainSchedule();
}

void NeuralRadiosity::onSceneUpdates(RenderContext* pRenderContext, IScene::UpdateFlags sceneUpdates)
{
    // Consumed by the next updateTrainSchedule().
    mPendingSceneUpdates |= sceneUpdates;
    using F = IScene::UpdateFlags;
    mClusterGeometryMoved |= is_set(sceneUpdates, F::GeometryMoved) ||
        is_set(sceneUpdates, F::CurvesMoved) || is_set(sceneUpdates, F::CustomPrimitivesMoved);
    if (mDiffuseBaked && mDiffuseCache.ready() && !mDiffuseCacheMotionWarned &&
        (mClusterGeometryMoved || is_set(sceneUpdates, F::LightsMoved) || is_set(sceneUpdates, F::LightIntensityChanged) ||
         is_set(sceneUpdates, F::EnvMapChanged) || is_set(sceneUpdates, F::EnvMapPropertiesChanged)))
    {
        warnDiffuseCache("NeuralRadiosity: geometry or lights changed, but diffuse GI comes from a table baked for the scene as it was at one time.");
        mDiffuseCacheMotionWarned = true;
    }

    // Neither camera nor geometry motion invalidates history wholesale. Clusters
    // carry world anchors that are validated one at a time against the current
    // cone. The shared baseline visibility check detects reflected geometry
    // changes that keep hitting an old depth mode or escape to the environment.
    //
    // This deliberately does *not* clear on GeometryMoved: any scene with a
    // playing animation raises that flag every single frame, which would wipe the
    // history continuously and silently reduce the render path to one unfiltered
    // ray per pixel. That is exactly the failure mode this design replaces.
    if (mClearHistoryOnGeometryMoved && is_set(sceneUpdates, IScene::UpdateFlags::GeometryMoved))
    {
        clearRenderTemporalHistory(pRenderContext);
    }

    if (is_set(sceneUpdates, IScene::UpdateFlags::LightIntensityChanged) ||
        is_set(sceneUpdates, IScene::UpdateFlags::EnvMapChanged) ||
        is_set(sceneUpdates, IScene::UpdateFlags::EnvMapPropertiesChanged) ||
        is_set(sceneUpdates, IScene::UpdateFlags::RenderSettingsChanged))
    {
        // Light changed.
        mPrefiltEnvDirty = true;
    }
}

// Private methods

void NeuralRadiosity::resetTrainSchedule()
{
    mTrainHeat = 1.f;
    mTrainHoldLeft = mTrainInitialHotFrames;
    mPendingSceneUpdates = IScene::UpdateFlags::None;
    // Print on the first training frame after a reset.
    mTrainHeatLogFramesLeft = 0;
    mTrainHeatLogEvents = 0;
}

void NeuralRadiosity::updateTrainSchedule()
{
    using F = IScene::UpdateFlags;
    const F updates = mPendingSceneUpdates;
    mPendingSceneUpdates = F::None;
    if (!mpNRModel) return;
    if (!mEnableTrainSchedule)
    {
        mpNRModel->setOptimizerHyperparams(mTrainLrHot, mTrainEmaHot);
        logTrainSchedule(0, false, mTrainLrHot, mTrainEmaHot);
        return;
    }

    const F sceneEdit = F::LightIntensityChanged | F::LightPropertiesChanged | F::LightCountChanged |
                        F::MaterialsChanged | F::EmissiveMaterialsChanged | F::EnvMapChanged |
                        F::EnvMapPropertiesChanged | F::GeometryChanged | F::MeshesChanged |
                        F::DisplacementChanged | F::SDFGeometryChanged;
    const F lightMotion = F::LightsMoved | F::LightCollectionChanged;
    const F objectMotion = F::GeometryMoved | F::CurvesMoved | F::CustomPrimitivesMoved;
    const F cameraChange = F::CameraMoved | F::CameraSwitched | F::CameraPropertiesChanged;
    const bool cameraMoved = is_set(updates, cameraChange);
    const bool edited = is_set(updates, sceneEdit);
    const bool lightMoved = is_set(updates, lightMotion);
    const bool objectMoved = is_set(updates, objectMotion);

    float target = cameraMoved ? mTrainCameraHeat : 0.f;
    // Keep the existing fully-hot scene-change rule while the camera moves.
    if (edited || (cameraMoved && (lightMoved || objectMoved))) target = std::max(target, mTrainSceneHeat);
    else
    {
        if (lightMoved) target = std::max(target, mTrainLightMotionHeat);
        if (objectMoved) target = std::max(target, mTrainObjectMotionHeat);
    }

    // The event classes, for the schedule log and the OpenHarmony bake's track.
    uint32_t events = 0;
    if (cameraMoved) events |= kTrainEventCamera;
    if (edited) events |= kTrainEventEdit;
    if (lightMoved) events |= kTrainEventLight;
    if (objectMoved) events |= kTrainEventObject;
    mLastTrainEvents = events;

    const float prevHeat = mTrainHeat;
    // Count initial-hot/hold time even when repeated events equal the current heat.
    // Only an actual increase refreshes the hold; otherwise continuous motion
    // can keep a residual initial-hot counter alive forever.
    if (target > mTrainHeat)
    {
        mTrainHeat = target;
        mTrainHoldLeft = std::max(mTrainHoldLeft, mTrainHoldFrames);
    }
    else if (mTrainHoldLeft > 0)
        mTrainHoldLeft--;
    else
    {
        const float k = std::exp(-1.f / std::max(mTrainCoolFrames, 1.f));
        mTrainHeat = target + (mTrainHeat - target) * k;
    }

    // Interpolate log(lr) and log(1 - decay): each heat step changes the step size
    // and the EMA half-life by the same factor.
    const float h = std::clamp(mTrainHeat, 0.f, 1.f);
    const float lr = mTrainLrCold * std::pow(mTrainLrHot / mTrainLrCold, h);
    const float oneMinusDecay = (1.f - mTrainEmaCold) * std::pow((1.f - mTrainEmaHot) / (1.f - mTrainEmaCold), h);
    mpNRModel->setOptimizerHyperparams(lr, 1.f - oneMinusDecay);
    logTrainSchedule(events, mTrainHeat > prevHeat, lr, 1.f - oneMinusDecay);
}

void NeuralRadiosity::logTrainSchedule(uint32_t events, bool heatRaised, float lr, float emaDecay)
{
    if (mTrainHeatLogInterval == 0) return;
    // Events are reported for the whole span since the previous line, not just this frame.
    mTrainHeatLogEvents |= events;
    if (mTrainHeatLogFramesLeft > 0 && !heatRaised)
    {
        mTrainHeatLogFramesLeft--;
        return;
    }

    std::string state = "cooling";
    if (!mEnableTrainSchedule) state = "off";
    else if (mTrainHoldLeft > 0) state = fmt::format("hold {}", mTrainHoldLeft);
    static const std::pair<uint32_t, const char*> kEventNames[] = {
        {kTrainEventCamera, "camera"}, {kTrainEventEdit, "edit"}, {kTrainEventLight, "light"}, {kTrainEventObject, "object"}};
    std::string eventNames;
    for (const auto& [bit, name] : kEventNames)
    {
        if ((mTrainHeatLogEvents & bit) == 0) continue;
        if (!eventNames.empty()) eventNames += '+';
        eventNames += name;
    }
    if (eventNames.empty()) eventNames = "none";
    // With the schedule off the hot values are in use, i.e. an effective heat of 1.
    const float heat = mEnableTrainSchedule ? mTrainHeat : 1.f;
    logInfo("[TrainSchedule] frame {:>6}  heat {:.3f}  {:<9}  lr {:.2e}  ema {:.4f}  events {}{}", mFrameCount, heat, state, lr,
            emaDecay, eventNames, heatRaised ? "  <- raised" : "");

    mTrainHeatLogFramesLeft = mTrainHeatLogInterval - 1;
    mTrainHeatLogEvents = 0;
}

void NeuralRadiosity::prepareRenderCounts(RenderContext* pRenderContext, const RenderData& renderData)
{
    // Once a frame: the training samples from the screen need the G-buffer and its counts before the render does.
    if (mRenderCountsPrepared) return;
    mRenderCountsPrepared = true;
    firstSmoothPass(pRenderContext, renderData);
    pRenderContext->submit(false);
    computeBatchCounts(pRenderContext, mpRenderBatch, mFrameDim.x * mFrameDim.y);
    stageBatchCounts(pRenderContext, mpRenderBatch);
}

void NeuralRadiosity::render(RenderContext* pRenderContext, const RenderData& renderData, bool pendingUpdate)
{
    auto& batch = *mpRenderBatch;
    if (!pendingUpdate) prepareRenderCounts(pRenderContext, renderData);
    const uint32_t capacity = batch.ioCapacity();
    // Prefix sums already provide the first window's layout on the GPU.
    compactPass(pRenderContext, renderData, {0, capacity, 0, capacity});
    pRenderContext->submit(false);
    if (useClusterReuse())
    {
        if (!pendingUpdate) pRenderContext->submit(true);
        batch.readCounts();
        bakeHost("readcounts render");
        // The first compaction populated the full source map. Advance all
        // histories once, before any window overwrites the previous color.
        clusterReuse(pRenderContext, renderData);
        if (mEnableMirrorAlbedo && mpMirrorAlbedoHalf) mirrorAlbedoHalfPass(pRenderContext, renderData);

        const uint32_t total = batch.specSize + batch.diffSize;
        uint32_t begin = 0;
        // The loop below depends on this frame's counts; the phone's runtime runs its own from here to "endwindows".
        bakeHost(fmt::format("windows {}", capacity));
        do
        {
            const uint32_t count = std::min(total - begin, capacity);
            const uint32_t specBegin = std::min(begin, batch.specSize);
            const uint32_t specCount = std::min(count, batch.specSize - specBegin);
            const RenderIOWindow window{specBegin, specCount, begin - specBegin, count - specCount};
            if (begin) compactPass(pRenderContext, renderData, window);
            // A bake of a frame without specular pixels still records the pass, with zero items.
            if (specCount || (begin == 0 && bakeRecording())) clusterSpatialReusePass(pRenderContext, renderData, window);
            // An empty render window still owes the online optimizer its update.
            if (count || pendingUpdate)
            {
                FALCOR_PROFILE(pRenderContext, "ModelInferenceCUDA");
                pRenderContext->waitForFalcor(mpNRModel->stream(pendingUpdate));
                if (pendingUpdate)
                {
                    bakeHost("train lhs");
                    mpTrainLHSBatch->readCounts();
                    mpNRModel->trainThenSignalInference(mpTrainLHSBatch->getDiffPtrs(), mpTrainLHSBatch->getSpecPtrs());
                    ++mTrainingBatchCount;
                    pendingUpdate = false;
                }
                if (count) bakeHost(fmt::format("infer render {} {} {} {}", window.specBegin, window.specCount, window.diffBegin, window.diffCount));
                if (count) mpNRModel->inference(batch.getDiffPtrs(window.diffCount, specCount), batch.getSpecPtrs(specCount));
                pRenderContext->waitForCuda(mpNRModel->stream(false));
            }
            resolvePass(pRenderContext, renderData, window);
            begin += count;
        } while (begin < total);
        bakeHost("endwindows");
    }
    else
    {
        coneTraceBatch(pRenderContext, mpRenderBatch, renderData);
        modelInferenceCUDA(pRenderContext, mpRenderBatch);
        resolvePass(pRenderContext, renderData, {0, batch.specSize, 0, batch.diffSize});
    }
    pRenderContext->submit(false);
    // Post-process filtering pass.
    postFilterPass(pRenderContext, renderData);
    // Snapshot the G-Buffer for next frame's reprojection.
    if (useClusterReuse() && mClusterReprojection) savePrevGBuffer(pRenderContext, renderData);
}

void NeuralRadiosity::train(RenderContext* pRenderContext, const RenderData& renderData, bool deferUpdate)
{
    // submit(false) between passes lets the GPU start while the CPU records the
    // rest of the segment (see render()).
    // Sample random smooth points (LHS): by walks from the camera, or, where only the specular network
    // trains, without a ray from the frame's glossy pixels and the pool (TrainSample.cs.slang).
    if (usePoolSampling())
    {
        prepareRenderCounts(pRenderContext, renderData);
        trainSamplePass(pRenderContext, renderData);
    }
    else randomSmooth(pRenderContext, mpTrainLHSBatch);
    pRenderContext->submit(false);
    // Sample RHS
    sampleRHS(pRenderContext);
    pRenderContext->submit(false);

    // Render RHS
    {
        // 1. Compaction
        compactBatch(pRenderContext, mpTrainRHSBatch);
        // 2. Cone tracing (RHS is diffuse-only, so this is a no-op).
        if (mpTrainRHSBatch->needSpec)
            coneTraceBatch(pRenderContext, mpTrainRHSBatch, renderData);
        // 3. Model inference
        // Generate only masks, prefix sums and their readback here. RHS still
        // owns the shared network I/O until its predictions have been resolved.
        if (deferUpdate) prepareRenderCounts(pRenderContext, renderData);
        modelInferenceCUDA(pRenderContext, mpTrainRHSBatch);
        // 4. Resolve
        resolveBatch(pRenderContext, mpTrainRHSBatch);
        pRenderContext->submit(false);
    }

    // Train LHS with RHS results
    {
        // 1. Compaction
        compactBatch(pRenderContext, mpTrainLHSBatch);
        pRenderContext->submit(false);
        // 2. Cone tracing
        coneTraceBatch(pRenderContext, mpTrainLHSBatch, renderData);
        // 3. Resolve RHS color (write to lhs->diffColor/specColor)
        resolveRHS(pRenderContext);
        // 4. Model forward (target should be written to diffColor/specColor)
        if (!deferUpdate) modelTrainCUDA(pRenderContext, mpTrainLHSBatch);
    }

    if (mRenderMode == RenderMode::Train)
    {
        const uint32_t completedSteps = mFrameCount + 1;

        if (completedSteps % mSaveCKPTInterval == 0)
        {
            std::filesystem::path ckptPath = fmt::format("{:05d}.ckpt", completedSteps);
            if (mpNRModel)
            {
                mpNRModel->saveState(ckptPath.string());
                fmt::print("Saved checkpoint to '{}'\n", ckptPath.string());
            }
        }
        updateAdaptiveRHSState(completedSteps);

        if (completedSteps >= mTotalTrainSteps)
        {
            fmt::print("Finished training after {} steps.\n", completedSteps);
            mRenderMode = RenderMode::Idle;
            mVarsChanged = true;
        }
    }
}

void NeuralRadiosity::firstSmoothPass(RenderContext* pRenderContext, const RenderData& renderData)
{
    if (mPrimaryRaster)
    {
        gbufferRasterPass(pRenderContext, renderData);
        return;
    }
    FALCOR_PROFILE(pRenderContext, "FirstSmoothPass");

    ShaderVar var = mpFirstSmoothPass->getRootVar();
    bindScreenData(var, renderData, "gFirstSmoothPass");

    var["diffActive"] = mpRenderBatch->diffActive;
    var["diffIndex"] = mpRenderBatch->diffIndex;
    var["specActive"] = mpRenderBatch->specActive;
    var["specIndex"] = mpRenderBatch->specIndex;
    bindDiffuseCache(var["gFirstSmoothPass"]);

    mpScene->bindShaderDataForRaytracing(pRenderContext, var["gScene"]);

    executePass(pRenderContext, mpFirstSmoothPass, "FirstSmoothPass", uint3(mFrameDim, 1));
}

void NeuralRadiosity::gbufferRasterPass(RenderContext* pRenderContext, const RenderData& renderData)
{
    if (!mpGBufferDepth || mpGBufferDepth->getWidth() != mFrameDim.x || mpGBufferDepth->getHeight() != mFrameDim.y)
    {
        mpGBufferDepth = mpDevice->createTexture2D(mFrameDim.x, mFrameDim.y, ResourceFormat::D32Float, 1, 1, nullptr, ResourceBindFlags::DepthStencil);
        mpGBufferDepth->setName("NeuralRadiosity.GBufferDepth");
        mpGBufferRasterColor = mpDevice->createTexture2D(
            mFrameDim.x, mFrameDim.y, ResourceFormat::RGBA32Float, 1, 1, nullptr,
            ResourceBindFlags::RenderTarget | ResourceBindFlags::ShaderResource | ResourceBindFlags::UnorderedAccess
        );
        mpGBufferRasterColor->setName("NeuralRadiosity.GBufferRasterColor");
    }
    // The render targets, in the order of GBufferPSOut, and what each holds where no surface is drawn:
    // what FirstSmoothPass left for a ray that missed. No compute pass writes a target afterwards
    // (GBufferFinish.cs.slang says why), so the colour, which the later passes write, is drawn into a
    // texture of its own.
    struct Target { const char* name; float4 clear; };
    static const Target kTargets[] = {
        {nullptr, float4(0.f)}, // mpGBufferRasterColor
        {"vbuffer", float4(0.f)},
        {"pos", float4(0.f, 0.f, 0.f, 1.f)},
        {"normal", float4(0.f)},
        {"albedo", float4(0.f)},
        {"roughness", float4(1.f)},
        {"primaryPos", float4(0.f)},
        {"active", float4(0.f)},
    };
    std::vector<ref<Texture>> targets;
    std::vector<float4> clears;
    for (const Target& target : kTargets)
    {
        targets.push_back(target.name ? renderData.getTexture(target.name) : mpGBufferRasterColor);
        clears.push_back(target.clear);
    }
    // No culling unless forced: a ray hits a surface from either side.
    const RasterizerState::CullMode cullMode = mForceCullMode ? mCullMode : RasterizerState::CullMode::None;
    if (mGBufferPrePass)
    {
        // Depth only, with the alpha test: the nearest surface per pixel.
        FALCOR_PROFILE(pRenderContext, "GBufferDepth");
        pRenderContext->clearDsv(mpGBufferDepth->getDSV().get(), 1.f, 0);
        mpGBufferDepthFbo->attachDepthStencilTarget(mpGBufferDepth);
        mpGBufferDepthState->setFbo(mpGBufferDepthFbo); // sets the viewport
        ShaderVar var = mpGBufferDepthVars->getRootVar();
        var["gGBufferRaster"]["frameDim"] = mFrameDim;
        mpScene->rasterize(pRenderContext, mpGBufferDepthState.get(), mpGBufferDepthVars.get(), cullMode);
        bakeDraw(mpGBufferDepthProgram, mpGBufferDepthVars, "GBufferDepth", {}, {}, "less", true, true);
    }
    {
        // The G-buffer: with the pre-pass, of the surfaces it found (depth test Equal, each pixel's material
        // evaluated once); without it, in one draw that finds the nearest surface itself.
        FALCOR_PROFILE(pRenderContext, "GBufferRaster");
        const ref<GraphicsState>& pState = mGBufferPrePass ? mpGBufferRasterState : mpGBufferSingleState;
        const ref<ProgramVars>& pVars = mGBufferPrePass ? mpGBufferRasterVars : mpGBufferSingleVars;
        if (!mGBufferPrePass) pRenderContext->clearDsv(mpGBufferDepth->getDSV().get(), 1.f, 0);
        // Integer targets are cleared as UAVs (to zero).
        for (size_t i = 0; i < targets.size(); i++)
        {
            if (isIntegerFormat(targets[i]->getFormat())) pRenderContext->clearUAV(targets[i]->getUAV().get(), uint4(0));
            else pRenderContext->clearRtv(targets[i]->getRTV().get(), clears[i]);
        }
        for (uint32_t i = 0; i < targets.size(); i++) mpGBufferRasterFbo->attachColorTarget(targets[i], i);
        mpGBufferRasterFbo->attachDepthStencilTarget(mpGBufferDepth);
        pState->setFbo(mpGBufferRasterFbo); // sets the viewport

        ShaderVar var = pVars->getRootVar();
        var["gGBufferRaster"]["frameDim"] = mFrameDim;
        mpScene->rasterize(pRenderContext, pState.get(), pVars.get(), cullMode);
        if (mGBufferPrePass)
            bakeDraw(mpGBufferRasterProgram, mpGBufferRasterVars, "GBufferRaster", targets, clears, "equal", false, false);
        else
            // The runtime draws geometry without an alpha test first, with psMain: a tile-based GPU then
            // shades only what is seen of it.
            bakeDraw(mpGBufferSingleProgram, mpGBufferSingleVars, "GBufferRaster", targets, clears, "less", true, true, mpGBufferRasterProgram, mpGBufferRasterVars);
    }
    {
        FALCOR_PROFILE(pRenderContext, "GBufferFinish");
        ShaderVar var = mpGBufferFinish->getRootVar();
        var["gGBufferFinish"]["frameDim"] = mFrameDim;
        var["gVBuffer"] = renderData.getTexture(kOutputVBuffer);
        var["gActive"] = renderData.getTexture(kOutputActive);
        var["gRasterColor"] = mpGBufferRasterColor;
        var["gColor"] = renderData.getTexture(kOutputColor);
        var["gDir"] = renderData.getTexture(kOutputDir);
        var["gRoughness"] = renderData.getTexture(kOutputRoughness);
        var["diffActive"] = mpRenderBatch->diffActive;
        var["diffIndex"] = mpRenderBatch->diffIndex;
        var["specActive"] = mpRenderBatch->specActive;
        var["specIndex"] = mpRenderBatch->specIndex;
        mpScene->bindShaderData(var["gScene"]);
        executePass(pRenderContext, mpGBufferFinish, "GBufferFinish", uint3(mFrameDim, 1));
    }
    if (mDiffuseBaked && mpDiffuseLookup)
    {
        // Diffuse GI of the rough pixels, from the table: it reads the G-buffer only, and the network's
        // side reads nothing it writes, so where it runs between here and ResolvePass does not matter.
        // On one GPU it runs here. The phone's runtime moves it beside the NPU's inference
        // (ohos/replay/ncr_runtime.cpp, the call named DiffuseLookup).
        FALCOR_PROFILE(pRenderContext, "DiffuseLookup");
        ShaderVar var = mpDiffuseLookup->getRootVar();
        var["gDiffuseLookup"]["frameDim"] = mFrameDim;
        bindDiffuseCache(var["gDiffuseLookup"]);
        var["gActive"] = renderData.getTexture(kOutputActive);
        var["gRasterColor"] = mpGBufferRasterColor;
        var["gRoughness"] = renderData.getTexture(kOutputRoughness);
        var["gNormal"] = renderData.getTexture(kOutputNormal);
        var["gPrimaryPos"] = renderData.getTexture(kOutputPrimaryPos);
        var["gColor"] = renderData.getTexture(kOutputColor);
        executePass(pRenderContext, mpDiffuseLookup, "DiffuseLookup", uint3(mFrameDim, 1));
    }
}

void NeuralRadiosity::compactPass(RenderContext* pRenderContext, const RenderData& renderData, const RenderIOWindow& window)
{
    FALCOR_PROFILE(pRenderContext, "CompactPass");

    ShaderVar var = mpCompactPass->getRootVar();
    const auto name = "gCompactPass";
    bindScreenData(var, renderData, name);

    const AABB& aabb = mpScene->getSceneBounds();
    var[name]["bboxMin"] = aabb.minPoint;
    var[name]["bboxMax"] = aabb.maxPoint;

    var["diffActive"] = mpRenderBatch->diffActive;
    var["diffIndex"] = mpRenderBatch->diffIndex;
    var["diffInput"] = mpRenderBatch->diffInput;

    var["specActive"] = mpRenderBatch->specActive;
    var["specIndex"] = mpRenderBatch->specIndex;
    var["specInput"] = mpRenderBatch->specInput;
    var["specSrc"] = mpRenderBatch->specSrc;

    var[name]["specBegin"] = window.specBegin;
    var[name]["diffBegin"] = window.diffBegin;
    var[name]["diffSize"] = window.diffCount;
    var[name]["specSize"] = window.specCount;
    var[name]["diffOffset"] = mpRenderBatch->diffInputOffset(window.specCount);
    var["batchCounts"] = mpRenderBatch->counts;
    var[name]["firstWindow"] = uint32_t(window.first());
    executePass(pRenderContext, mpCompactPass, "CompactPass", uint3(mFrameDim, 1));
}

void NeuralRadiosity::resolvePass(RenderContext* pRenderContext, const RenderData& renderData, const RenderIOWindow& window)
{
    FALCOR_PROFILE(pRenderContext, "ResolvePass");

    ShaderVar var = mpResolvePass->getRootVar();
    const auto name = "gResolvePass";
    bindScreenData(var, renderData, name);

    var[name]["specBegin"] = window.specBegin;
    var[name]["diffBegin"] = window.diffBegin;
    var[name]["diffSize"] = window.diffCount;
    var[name]["specSize"] = window.specCount;
    var[name]["diffColorOffset"] = mpRenderBatch->diffOutputOffset(window.specCount);

    var["diffActive"] = mpRenderBatch->diffActive;
    var["diffIndex"] = mpRenderBatch->diffIndex;
    var["diffColor"] = mpRenderBatch->diffColor;

    var["specActive"] = mpRenderBatch->specActive;
    var["specIndex"] = mpRenderBatch->specIndex;
    var["specColor"] = mpRenderBatch->specColor;

    var["prevPosRoughness"] = mpPrevPos;
    var[name]["savePrevPos"] = uint32_t(useClusterReuse() && mClusterReprojection);
    var["tempColor"] = mpRenderTempColor;

    if (mRenderMode == RenderMode::Train || mRenderMode == RenderMode::OnlineTrain)
        var["debug"] = mpTrainRHSBatch->emission;

    executePass(pRenderContext, mpResolvePass, "ResolvePass", uint3(mFrameDim, 1));
}

void NeuralRadiosity::postFilterPass(RenderContext* pRenderContext, const RenderData& renderData)
{
    FALCOR_PROFILE(pRenderContext, "PostFilterPass");
    if (!mEnablePostFilter) return;
    mpPostFilterOutputColor = renderData.getTexture(kOutputColor);
    const auto name = "gPostFilterPass";
    {
        ShaderVar var = mpIsolatedHighlightPass->getRootVar();
        bindScreenData(var, renderData, name);
        var["specActive"] = mpRenderBatch->specActive;
        var["tempColor"] = mpRenderTempColor;
    }
    {
        ShaderVar var = mpPostFilterPass->getRootVar();
        bindScreenData(var, renderData, name);
        var[name]["kernelRadius"] = int32_t(mPostFilterRadius);
        var[name]["sigmaSpatial"] = 4.0f;
        var[name]["sigmaNormal"] = 0.05f;
        var[name]["sigmaAlbedo"] = 0.02f * mPostFilterStrength;
        var[name]["sigmaColor"] = 2.0f * mPostFilterStrength;
        var["diffActive"] = mpRenderBatch->diffActive;
        var["diffIndex"] = mpRenderBatch->diffIndex;
        var["specActive"] = mpRenderBatch->specActive;
        var["specIndex"] = mpRenderBatch->specIndex;
        var["gFilteredColor"] = mpPostFilterTempColor;
    }
    {
        ShaderVar var = mpPostFXAAPass->getRootVar();
        bindScreenData(var, renderData, name);
        var[name]["enableFXAA"] = mEnableFXAA ? 1u : 0u;
        var["gFxaaInput"] = mpPostFilterTempColor;
    }
    dispatchPostFilters(pRenderContext, mEnableIsolatedHighlightFilter);
}

void NeuralRadiosity::dispatchPostFilters(RenderContext* pRenderContext, bool isolatedHighlight, uint32_t placement, float minExcess, bool requireQuietRing)
{
    // Ping-pong existing output/scratch textures. Raw resolve stays immutable for
    // exact A/B replay; each dispatch has distinct input and output resources.
    const auto bilateral = [&](const ref<Texture>& input, const ref<Texture>& output)
    {
        auto var = mpPostFilterPass->getRootVar();
        var["gPostFilterPass"]["kernelRadius"] = int32_t(mPostFilterRadius);
        var["gPostFilterPass"]["sigmaAlbedo"] = 0.02f * mPostFilterStrength;
        var["gPostFilterPass"]["sigmaColor"] = 2.0f * mPostFilterStrength;
        var["gPostFilterPass"]["enableColorWeight"] = mPostFilterColorWeight ? 1u : 0u;
        var["tempColor"] = input;
        var["gFilteredColor"] = output;
        executePass(pRenderContext, mpPostFilterPass, "PostFilterPass", uint3(mFrameDim, 1));
        pRenderContext->uavBarrier(output.get());
    };
    const auto fxaa = [&](const ref<Texture>& input, const ref<Texture>& output)
    {
        auto var = mpPostFXAAPass->getRootVar();
        var["gFxaaInput"] = input;
        var["gColor"] = output;
        executePass(pRenderContext, mpPostFXAAPass, "PostFXAAPass", uint3(mFrameDim, 1));
        pRenderContext->uavBarrier(output.get());
    };
    const auto suppress = [&](const ref<Texture>& input, const ref<Texture>& output)
    {
        FALCOR_PROFILE(pRenderContext, "IsolatedHighlightFilter");
        auto var = mpIsolatedHighlightPass->getRootVar();
        var["gPostFilterPass"]["highlightMinExcess"] = minExcess;
        var["gPostFilterPass"]["highlightRequireQuietRing"] = (placement < 3 || requireQuietRing) ? 1u : 0u;
        var["tempColor"] = input;
        var["gColor"] = output;
        executePass(pRenderContext, mpIsolatedHighlightPass, "IsolatedHighlightPass", uint3(mFrameDim, 1));
        pRenderContext->uavBarrier(output.get());
    };
    if (!isolatedHighlight || placement == 0)
    {
        bilateral(mpRenderTempColor, mpPostFilterTempColor);
        fxaa(mpPostFilterTempColor, mpPostFilterOutputColor);
    }
    else if (placement == 1) // Diagnostic: previous implementation.
    {
        suppress(mpRenderTempColor, mpPostFilterOutputColor);
        bilateral(mpPostFilterOutputColor, mpPostFilterTempColor);
        fxaa(mpPostFilterTempColor, mpPostFilterOutputColor);
    }
    else if (placement == 2) // Diagnostic: before FXAA.
    {
        bilateral(mpRenderTempColor, mpPostFilterTempColor);
        suppress(mpPostFilterTempColor, mpPostFilterOutputColor);
        fxaa(mpPostFilterOutputColor, mpPostFilterTempColor);
        pRenderContext->copyResource(mpPostFilterOutputColor.get(), mpPostFilterTempColor.get());
    }
    else
    {
        // Default: judge the actual post-filtered image, including FXAA.
        bilateral(mpRenderTempColor, mpPostFilterOutputColor);
        fxaa(mpPostFilterOutputColor, mpPostFilterTempColor);
        suppress(mpPostFilterTempColor, mpPostFilterOutputColor);
    }
}

void NeuralRadiosity::reapplyDiagnosticPostFilter(bool isolatedHighlight)
{
    FALCOR_CHECK(mTrainingPaused, "Post-filter comparisons require a frozen network.");
    FALCOR_CHECK(mEnablePostFilter && mpPostFilterOutputColor && mpIsolatedHighlightPass,
        "Render a frame with post filtering enabled before replaying it.");
    dispatchPostFilters(mpDevice->getRenderContext(), isolatedHighlight);
}

void NeuralRadiosity::reapplyDiagnosticPostFilterPlacement(uint32_t placement, float minExcess, bool requireQuietRing)
{
    FALCOR_CHECK(placement <= 3, "Invalid highlight filter placement.");
    FALCOR_CHECK(std::isfinite(minExcess) && minExcess > 0.f, "Invalid highlight excess threshold.");
    FALCOR_CHECK(mTrainingPaused && mEnablePostFilter && mpPostFilterOutputColor && mpIsolatedHighlightPass,
        "Render a post-filtered frame and pause training before replaying it.");
    dispatchPostFilters(mpDevice->getRenderContext(), placement != 0, placement, minExcess, requireQuietRing);
}


void NeuralRadiosity::randomSmooth(RenderContext* pRenderContext, std::shared_ptr<RayBatchBuffer> pRayBatch)
{
    FALCOR_PROFILE(pRenderContext, "RandomSmooth");

    // Sample a random camera (offline training)
    if (mRenderMode == RenderMode::Train && (mTrainCameras.size() > 0))
    {
        std::mt19937 rng(mFrameCount);
        std::uniform_int_distribution<uint32_t> dist(0, mTrainCameras.size() - 1);
        setCamera(dist(rng));
    }

    ShaderVar var = mpRandomSmooth->getRootVar();
    bindRayBatchData(var, pRayBatch, "gRandomSmooth");
    var["gRandomSmooth"]["diffTrainOnGlossy"] = mDiffTrainOnGlossy ? 1u : 0u;

    mpScene->bindShaderDataForRaytracing(pRenderContext, var["gScene"]);

    executePass(pRenderContext, mpRandomSmooth, "RandomSmooth", uint3(pRayBatch->size, 1, 1));
}

void NeuralRadiosity::sampleRHS(RenderContext* pRenderContext)
{
    sampleRHSForBatch(pRenderContext, mpTrainLHSBatch, mpTrainRHSBatch, mFrameCount);
}

void NeuralRadiosity::sampleRHSForBatch(RenderContext* pRenderContext, const std::shared_ptr<RayBatchBuffer>& lhs,
    const std::shared_ptr<RayBatchBuffer>& rhs, uint32_t sampleFrame)
{
    FALCOR_PROFILE(pRenderContext, "SampleRHS");

    ShaderVar var = mpSampleRHS->getRootVar();
    const auto name = "gSampleRHS";

    // Bind parameters
    var[name]["maxGlossyBounces"] = mRhsGlossyBounces;
    var[name]["queryGlossyFallback"] = (mDiffTrainOnGlossy || mRhsGlossyBounces == 0) ? 1u : 0u;
    var[name]["batchSize"] = lhs->size;
    var[name]["batchCount"] = sampleFrame;

    // LHS buffers
    {
        var["lhsPos"] = lhs->pos;
        var["lhsDir"] = lhs->dir;
        var["lhsVBuffer"] = lhs->vbuffer;
        var["lhsDiffActive"] = lhs->diffActive;
        var["lhsSpecActive"] = lhs->specActive;
    }

    // RHS buffers
    {
        var["rhsPos"] = rhs->pos;
        var["rhsDir"] = rhs->dir;
        var["rhsNormal"] = rhs->normal;
        var["rhsAlbedo"] = rhs->albedo;
        var["rhsRoughness"] = rhs->roughness;
        var["rhsVBuffer"] = rhs->vbuffer;
        var["rhsColor"] = rhs->color;
        var["rhsEmission"] = rhs->emission;

        var["rhsDiffActive"] = rhs->diffActive;
        var["rhsDiffIndex"] = rhs->diffIndex;
    }

    var[name]["useNEE"] = false;
    if (mpEmissiveSampler)
    {
        var[name]["useNEE"] = mUseNEE;
        mpEmissiveSampler->bindShaderData(var[name]["emissiveSampler"]);
        var[name]["useEmissiveLights"] = true;
    }
    if (mpScene->getLightCount() > 0)
    {
        var[name]["useNEE"] = mUseNEE;
        var[name]["useAnalyticLights"] = true;
    }

    bindDiffuseCache(var[name]);
    mpScene->bindShaderDataForRaytracing(pRenderContext, var["gScene"]);

    executePass(pRenderContext, mpSampleRHS, "SampleRHS", uint3(lhs->size * mNumRHS, 1, 1));
}

void NeuralRadiosity::resolveRHS(RenderContext* pRenderContext)
{
    FALCOR_PROFILE(pRenderContext, "ResolveRHS");

    ShaderVar var = mpResolveRHS->getRootVar();
    const auto name = "gResolveRHS";
    
    bindRayBatchData(var, mpTrainLHSBatch, name);
    var["rhsColor"] = mpTrainRHSBatch->color;

    executePass(pRenderContext, mpResolveRHS, "ResolveRHS", uint3(mBatchSize, 1, 1));
}

void NeuralRadiosity::compactBatch(RenderContext* pRenderContext, std::shared_ptr<RayBatchBuffer> pRayBatch)
{
    FALCOR_PROFILE(pRenderContext, "CompactBatch");

    // Prefix sum from active mask to index. The counts stay on the GPU.
    computeBatchCounts(pRenderContext, pRayBatch, pRayBatch->size);

    ShaderVar var = mpCompactBatch->getRootVar();
    const auto name = "gCompactBatch";
    bindRayBatchData(var, pRayBatch, name);

    const AABB& aabb = mpScene->getSceneBounds();
    var[name]["bboxMin"] = aabb.minPoint;
    var[name]["bboxMax"] = aabb.maxPoint;

    executePass(pRenderContext, mpCompactBatch, "CompactBatch", uint3(pRayBatch->size, 1, 1));

    stageBatchCounts(pRenderContext, pRayBatch);
}

void NeuralRadiosity::computeBatchCounts(RenderContext* pRenderContext, std::shared_ptr<RayBatchBuffer> pRayBatch, uint32_t elementCount)
{
    // A disabled group keeps its count at zero.
    pRenderContext->clearUAV(pRayBatch->counts->getUAV().get(), uint4(0));
    bakeHost(fmt::format("clearcounts {}", batchRole(pRayBatch.get())));

    // Passing a CPU pointer here would make PrefixSum read the total back, which
    // flushes and waits for the GPU. The total goes to `counts` instead.
    if (pRayBatch->needDiff)
    {
        mpPrefixSum->execute(pRenderContext, pRayBatch->diffIndex, elementCount, nullptr, pRayBatch->counts, kDiffCountOffset);
        bakeHost(fmt::format("prefixsum {} diff {}", batchRole(pRayBatch.get()), elementCount));
    }
    if (pRayBatch->needSpec)
    {
        mpPrefixSum->execute(pRenderContext, pRayBatch->specIndex, elementCount, nullptr, pRayBatch->counts, kSpecCountOffset);
        bakeHost(fmt::format("prefixsum {} spec {}", batchRole(pRayBatch.get()), elementCount));
    }
}

void NeuralRadiosity::stageBatchCounts(RenderContext* pRenderContext, std::shared_ptr<RayBatchBuffer> pRayBatch)
{
    // The CPU copy is read after the next CUDA interop sync, which already waits
    // for the GPU, so this costs no extra stall.
    pRenderContext->copyBufferRegion(pRayBatch->countsReadback.get(), 0, pRayBatch->counts.get(), 0, 2 * sizeof(uint32_t));
}

void NeuralRadiosity::readBatchCountsAfterSync(RenderContext* pRenderContext, std::shared_ptr<RayBatchBuffer> pRayBatch)
{
    // waitForFalcor() blocks the CPU until the GPU is idle only on Vulkan. D3D12
    // uses a shared fence and returns immediately, so wait explicitly there.
    if (mpDevice->getType() != Device::Type::Vulkan)
        pRenderContext->submit(true);
    pRayBatch->readCounts();
}

void NeuralRadiosity::resolveBatch(RenderContext* pRenderContext, std::shared_ptr<RayBatchBuffer> pRayBatch)
{
    FALCOR_PROFILE(pRenderContext, "ResolveBatch");

    ShaderVar var = mpResolveBatch->getRootVar();
    bindRayBatchData(var, pRayBatch, "gResolveBatch");

    executePass(pRenderContext, mpResolveBatch, "ResolveBatch", uint3(pRayBatch->size, 1, 1));
}

bool NeuralRadiosity::useClusterReuse() const
{
    return mEnableRenderSpecTemporalReuse && mpClusterHistory[0] && mpClusterLockState[0];
}

void NeuralRadiosity::coneTraceBatch(RenderContext* pRenderContext, std::shared_ptr<RayBatchBuffer> pRayBatch, const RenderData& renderData, uint32_t sampleFrame)
{
    // Training can size its dispatch using the previous readback. The shader
    // always bounds its work with the current compacted GPU count.
    if (!pRayBatch->needSpec) return;

    {
        FALCOR_PROFILE(pRenderContext, "ConeTrace");

        const uint32_t numGroups = specDispatchItems(pRayBatch->specSize, pRayBatch->size);

        ShaderVar var = mpConeTrace->getRootVar();
        const auto name = "gConeTrace";
        // Bind parameters
        var[name]["batchSize"] = pRayBatch->size;
        var[name]["batchCount"] = sampleFrame == UINT32_MAX ? mFrameCount : sampleFrame;
        var[name]["dispatchGroupCount"] = numGroups;
        var[name]["frameDim"] = mFrameDim;
        var[name]["useScreenGBuffer"] = pRayBatch->needAll ? 0u : 1u;

        const AABB& aabb = mpScene->getSceneBounds();
        var[name]["bboxMin"] = aabb.minPoint;
        var[name]["bboxMax"] = aabb.maxPoint;

        var["specSrc"] = pRayBatch->specSrc;
        var["specInput"] = pRayBatch->specInput;
        var["gBatchCounts"] = pRayBatch->counts;

        var["allPos"] = pRayBatch->pos ? pRayBatch->pos : mpBindDummyBatch->pos;
        var["allDir"] = pRayBatch->dir ? pRayBatch->dir : mpBindDummyBatch->dir;
        var["allRoughness"] = pRayBatch->roughness ? pRayBatch->roughness : mpBindDummyBatch->roughness;
        var["allVBuffer"] = pRayBatch->vbuffer ? pRayBatch->vbuffer : mpBindDummyBatch->vbuffer;

        var["gVBuffer"] = renderData.getTexture(kOutputVBuffer);
        var["gPos"] = renderData.getTexture(kOutputPos);
        var["gDir"] = renderData.getTexture(kOutputDir);
        var["gRoughness"] = renderData.getTexture(kOutputRoughness);

        mpScene->bindShaderDataForRaytracing(pRenderContext, var["gScene"]);

        // Groups of NUM_SPEC_RAYS threads, each handling one glossy sample at a time.
        executePass(pRenderContext, mpConeTrace, "ConeTrace", uint3(numGroups * mNumSpecRays, 1, 1));
    }

    // Cluster slots and the envColor slot are different fields of the same element.
    pRenderContext->uavBarrier(pRayBatch->specInput.get());
    specPrimaryPass(pRenderContext, pRayBatch, renderData);
}

void NeuralRadiosity::specPrimaryPass(RenderContext* pRenderContext, std::shared_ptr<RayBatchBuffer> pRayBatch, const RenderData& renderData)
{
    FALCOR_PROFILE(pRenderContext, "SpecPrimary");

    ShaderVar var = mpSpecPrimary->getRootVar();
    const auto name = "gSpecPrimary";
    const uint32_t numThreads = specDispatchItems(pRayBatch->specSize, pRayBatch->size);
    var[name]["dispatchThreadCount"] = numThreads;
    var[name]["frameDim"] = mFrameDim;
    var[name]["useScreenGBuffer"] = pRayBatch->needAll ? 0u : 1u;
    var[name]["enableMirrorAlbedo"] = mEnableMirrorAlbedo ? 1u : 0u;
    var[name]["envColorEncoding"] = mEnvColorEncoding;

    const AABB& aabb = mpScene->getSceneBounds();
    var[name]["bboxMin"] = aabb.minPoint;
    var[name]["bboxMax"] = aabb.maxPoint;

    var["specSrc"] = pRayBatch->specSrc;
    var["specInput"] = pRayBatch->specInput;
    var["gBatchCounts"] = pRayBatch->counts;

    var["allPos"] = pRayBatch->pos ? pRayBatch->pos : mpBindDummyBatch->pos;
    var["allDir"] = pRayBatch->dir ? pRayBatch->dir : mpBindDummyBatch->dir;
    var["allRoughness"] = pRayBatch->roughness ? pRayBatch->roughness : mpBindDummyBatch->roughness;
    var["allVBuffer"] = pRayBatch->vbuffer ? pRayBatch->vbuffer : mpBindDummyBatch->vbuffer;

    var["gVBuffer"] = renderData.getTexture(kOutputVBuffer);
    var["gPos"] = renderData.getTexture(kOutputPos);
    var["gDir"] = renderData.getTexture(kOutputDir);
    var["gRoughness"] = renderData.getTexture(kOutputRoughness);

    bindPrefiltEnv(var);
    mpScene->bindShaderDataForRaytracing(pRenderContext, var["gScene"]);

    executePass(pRenderContext, mpSpecPrimary, "SpecPrimary", uint3(numThreads, 1, 1));
}

void NeuralRadiosity::clusterReuse(RenderContext* pRenderContext, const RenderData& renderData)
{
    FALCOR_PROFILE(pRenderContext, "ClusterReuse");

    // Reproject the authoritative history: clusters in hybrid mode, raw depth
    // observations in FDCT-only mode. Screen-space histories update in place.
    if (!mDiagnosticHistoryFrozen)
    {
        if (mClusterReprojection && !mStandaloneFDCT) mClusterHistoryWriteIdx ^= 1u;
        if (mStandaloneFDCT && mClusterReprojection)
        {
            std::swap(mpPreviousFixedDepths, mpClusterMotionDepths);
            std::swap(mpClusterLockState[0], mpClusterLockState[1]);
        }

        clusterReprojectPass(pRenderContext, renderData);
        if (mStandaloneFDCT && mClusterReprojection) pRenderContext->uavBarrier(mpClusterMotionDepths.get());
        pRenderContext->uavBarrier(mpClusterHistory[mClusterHistoryWriteIdx].get());
        pRenderContext->uavBarrier(mpClusterLockState[mClusterHistoryWriteIdx].get());
        if (!mStandaloneFDCT) pRenderContext->uavBarrier(mpVCDRecovery[mClusterHistoryWriteIdx].get());

        coneTraceScreenPass(pRenderContext, renderData);
        pRenderContext->uavBarrier(mpClusterHistory[mClusterHistoryWriteIdx].get());
        pRenderContext->uavBarrier(mpClusterLockState[mClusterHistoryWriteIdx].get());
        if (!mStandaloneFDCT) pRenderContext->uavBarrier(mpVCDRecovery[mClusterHistoryWriteIdx].get());
    }

    mClusterHistoryValid = true;
}

void NeuralRadiosity::clusterReprojectPass(RenderContext* pRenderContext, const RenderData& renderData)
{
    FALCOR_PROFILE(pRenderContext, "ClusterReproject");

    const AABB& aabb = mpScene->getSceneBounds();
    const float epsScene = clusterSceneEpsilon(aabb);

    ShaderVar var = mpClusterReproject->getRootVar();
    const auto name = "gClusterReproject";

    var[name]["frameDim"] = mFrameDim;
    var[name]["frameCount"] = mFrameCount;
    var[name]["reproject"] = uint32_t(mClusterReprojection);
    var[name]["standalone"] = uint32_t(mStandaloneFDCT);
    var[name]["reflectionParallax"] = uint32_t(mReflectionParallax);
    var[name]["depthWords"] = mCompactFixedDepths ? 12u : 16u;
    var["depthsIn"] = mpPreviousFixedDepths;
    var["depthsOut"] = mStandaloneFDCT ? mpClusterMotionDepths : nullptr;
    var[name]["historyValid"] = mClusterHistoryValid ? 1u : 0u;
    var[name]["epsScene"] = epsScene;
    var[name]["normalThreshold"] = mClusterNormalThreshold;
    var[name]["roughnessThreshold"] = mClusterRoughnessThreshold;
    var[name]["posThresholdRel"] = mClusterPosThresholdRel;
    var[name]["motionDrift"] = mClusterMotionDrift;
    var[name]["motionMemory"] = mClusterMotionMemory;
    var[name]["startFixedOnStop"] = mViewJustStopped && mClusterFixedDirections && mEnableClusterRayBudget &&
        mEnableClusterVisibilityCheck && immediateVCDAction() == NCR_VCD_ADJUST_THRESHOLDS &&
        !mDiagnosticForceShortHistory && !mBrightReflectionRecovery && mClusterVisibilityResetSamples == 0u ? 1u : 0u;
    var[name]["forceShortHistory"] = mDiagnosticForceShortHistory ? 1u : 0u;

    var["gPos"] = renderData.getTexture(kOutputPos);
    var["gDir"] = renderData.getTexture(kOutputDir);
    var["gNormal"] = renderData.getTexture(kOutputNormal);
    var["gRoughness"] = renderData.getTexture(kOutputRoughness);
    var["gPrimaryPos"] = renderData.getTexture(kOutputPrimaryPos);

    var["gPrevPos"] = mpPrevPos;
    var["gPrevDir"] = mpPrevDir;
    var["gPrevNormal"] = mpPrevNormal;
    var["prevSpecActive"] = mpPrevSpecActive;

    var["specActive"] = mpRenderBatch->specActive;
    var["clusterHistoryIn"] = mpClusterHistory[1 - mClusterHistoryWriteIdx];
    var["clusterHistoryOut"] = mpClusterHistory[mClusterHistoryWriteIdx];
    var["vcdRecoveryIn"] = mpVCDRecovery[1 - mClusterHistoryWriteIdx];
    var["vcdRecoveryOut"] = mpVCDRecovery[mClusterHistoryWriteIdx];
    var["clusterLockStateIn"] = mpClusterLockState[1 - mClusterHistoryWriteIdx];
    var["clusterLockStateOut"] = mpClusterLockState[mClusterHistoryWriteIdx];

    mpScene->bindShaderData(var["gScene"]);

    executePass(pRenderContext, mpClusterReproject, "ClusterReproject", uint3(mFrameDim, 1));
}

void NeuralRadiosity::coneTraceScreenPass(RenderContext* pRenderContext, const RenderData& renderData)
{
    FALCOR_PROFILE(pRenderContext, "ConeTraceScreen");

    const AABB& aabb = mpScene->getSceneBounds();
    const float epsScene = clusterSceneEpsilon(aabb);

    if (!mpFarValidationStats)
        mpFarValidationStats = mpDevice->createStructuredBuffer(sizeof(uint32_t), 17,
            ResourceBindFlags::ShaderResource | ResourceBindFlags::UnorderedAccess, MemoryType::DeviceLocal, nullptr, false);
    pRenderContext->clearUAV(mpFarValidationStats->getUAV().get(), uint4(0));
    bakeHost("clearstats");

    ShaderVar var = mpConeTraceScreen->getRootVar();
    const auto name = "gConeTraceScreen";

    var[name]["frameDim"] = mFrameDim;
    var[name]["frameCount"] = mFrameCount;
    var[name]["specSize"] = mpRenderBatch->specSize;
    var[name]["epsScene"] = epsScene;
    var[name]["assignThreshold"] = mClusterAssignThreshold;
    var[name]["maxCount"] = mClusterMaxCount;
    var[name]["weakWeight"] = mClusterWeakWeight;
    var[name]["sigmaPriorScale"] = mClusterSigmaPriorScale;
    var[name]["lockCount"] = mClusterLockCount;
    var[name]["detectThreshold"] = mClusterDetectThreshold;
    var[name]["detectRate"] = mClusterDetectRate;
    var[name]["unlockDrift"] = mClusterUnlockDrift;
    var[name]["unlockOutlierRate"] = mClusterUnlockOutlierRate;
    var[name]["maxRays"] = mClusterMaxRays;
    var[name]["standalone"] = uint32_t(mStandaloneFDCT);
    var[name]["enableVisibilityCheck"] = mEnableClusterVisibilityCheck ? 1u : 0u;

    var[name]["diagnosticVCDImmediateUnlock"] = mDiagnosticVCDImmediateUnlock ? 1u : 0u;
    var[name]["vcdAction"] = immediateVCDAction();
    var[name]["adjustVCDThresholds"] = mVCDAdjustThresholds ? 1u : 0u;
    var[name]["motionMemory"] = mClusterMotionMemory;
    var[name]["recoveryThreshold"] = mVCDRecoveryThreshold;
    var[name]["recoveryUnlockRate"] = mVCDRecoveryUnlockRate;
    var[name]["recoveryFrames"] = mVCDRecoveryFrames;
    var["vcdRecovery"] = mpVCDRecovery[mClusterHistoryWriteIdx];
    var[name]["visibilityFrame"] = mClusterVisibilityFrame;
    var[name]["visibilityFrameAdvanced"] = mClusterVisibilityFrameAdvanced ? 1u : 0u;
    var[name]["enableRayBudget"] = mEnableClusterRayBudget ? 1u : 0u;
    if (usesFixedDepths())
    {
        // Reprojection finished reading this bank. Reuse it for display-only partial fits.
        const bool smooth = mSmoothFixedTakeover && mClusterReprojection && !mStandaloneFDCT;
        var[name]["smoothTakeover"] = uint32_t(smooth);
        var["partialFit"] = smooth ? mpClusterHistory[1 - mClusterHistoryWriteIdx] : nullptr;
        var[name]["allowFixedTracking"] = !mDiagnosticForceShortHistory && !mBrightReflectionRecovery && mClusterVisibilityResetSamples == 0u ? 1u : 0u;
    }
    var[name]["conserveMergeCounts"] = mConserveClusterMergeCounts ? 1u : 0u;
    var[name]["enableFastRebuild"] = mEnableClusterFastRebuild ? 1u : 0u;
    var[name]["visibilityResetSamples"] = mClusterVisibilityResetSamples;
    var[name]["enableFarModeValidation"] = mEnableFarModeValidation ? 1u : 0u;
    var[name]["diagnosticSamplingPeriod"] = mDiagnosticSamplingPeriod;
    const uint32_t pixelCount = mFrameDim.x * mFrameDim.y;
    if (!mStandaloneFDCT && (!mpClusterFrequencyCounts || mpClusterFrequencyCounts->getElementCount() != pixelCount))
    {
        mpClusterFrequencyCounts = mpDevice->createStructuredBuffer(sizeof(uint32_t), pixelCount,
            ResourceBindFlags::UnorderedAccess, MemoryType::DeviceLocal, nullptr, false);
        pRenderContext->clearUAV(mpClusterFrequencyCounts->getUAV().get(), uint4(0));
    }
    if (usesFixedDepths())
    {
        const uint32_t wordCount = (mCompactFixedDepths ? 12u : 16u) * pixelCount;
        if (!mpClusterMotionDepths || mpClusterMotionDepths->getElementCount() != wordCount)
        {
            mpClusterMotionDepths = mpDevice->createStructuredBuffer(sizeof(uint32_t), wordCount,
                ResourceBindFlags::UnorderedAccess, MemoryType::DeviceLocal, nullptr, false);
            if (mCompactFixedDepths) pRenderContext->clearUAV(mpClusterMotionDepths->getUAV().get(), uint4(0u));
        }
        if (mCompactFixedDepths) var[name]["fixedDepthScale"] = mFixedDepthScale;
        var["motionDepths"] = mpClusterMotionDepths;
    }
    var["frequencyCounts"] = mpClusterFrequencyCounts;
    var["previousColor"] = mpRenderTempColor;
    var["previousLockState"] = mpClusterLockState[1 - mClusterHistoryWriteIdx];
    var["previousPos"] = mpPrevPos;
    var["previousNormal"] = mpPrevNormal;
    var[name]["checkBrightReflections"] = mBrightReflectionRecovery && mClusterHistoryValid ? 1u : 0u;
    var[name]["shareLightLoss"] = mClusterReprojection && mBrightReflectionRecovery && mClusterHistoryValid && mClusterFrequencyFrames == 200 ? 1u : 0u;
    var[name]["diagnosticEagerFrequencySurvey"] = mDiagnosticEagerFrequencySurvey ? 1u : 0u;
    var[name]["gradualFrequencyUpdate"] = mGradualFrequencyUpdate ? 1u : 0u;
    var[name]["checkFrequency"] = mCheckClusterFrequency && mClusterFrequencyFrames > 0 ? 1u : 0u;
    var[name]["frequencySurveyFrame"] = mCheckClusterFrequency && mClusterFrequencyFrames >= 188 &&
        mClusterFrequencyFrames < 200 ? 200u - mClusterFrequencyFrames : 0u;
    var["farValidationStats"] = mpFarValidationStats;
    var["specSrc"] = mpRenderBatch->specSrc;

    var["gVBuffer"] = renderData.getTexture(kOutputVBuffer);
    var["gPos"] = renderData.getTexture(kOutputPos);
    var["gDir"] = renderData.getTexture(kOutputDir);
    var["gNormal"] = renderData.getTexture(kOutputNormal);
    var["gRoughness"] = renderData.getTexture(kOutputRoughness);
    var["clusterHistory"] = mpClusterHistory[mClusterHistoryWriteIdx];
    var["clusterLockState"] = mpClusterLockState[mClusterHistoryWriteIdx];

    mpScene->bindShaderDataForRaytracing(pRenderContext, var["gScene"]);

    if (mpRenderBatch->specSize == 0)
    {
        bakeSkippedPass(mpConeTraceScreen, "ConeTraceScreen");
        return;
    }

    executePass(pRenderContext, mpConeTraceScreen, "ConeTraceScreen", uint3(mpRenderBatch->specSize, 1, 1));
}

void NeuralRadiosity::mirrorAlbedoHalfPass(RenderContext* pRenderContext, const RenderData& renderData)
{
    FALCOR_PROFILE(pRenderContext, "MirrorAlbedoHalf");

    ShaderVar var = mpMirrorAlbedoHalfPass->getRootVar();
    const auto name = "gMirrorAlbedoHalf";
    var[name]["frameDim"] = mFrameDim;
    var[name]["envColorEncoding"] = mEnvColorEncoding;

    var["specActive"] = mpRenderBatch->specActive;
    var["gPos"] = renderData.getTexture(kOutputPos);
    var["gDir"] = renderData.getTexture(kOutputDir);
    var["gNormal"] = renderData.getTexture(kOutputNormal);
    var["gRoughness"] = renderData.getTexture(kOutputRoughness);
    var["mirrorAlbedo"] = mpMirrorAlbedoHalf;

    bindPrefiltEnv(var);
    mpScene->bindShaderDataForRaytracing(pRenderContext, var["gScene"]);

    executePass(pRenderContext, mpMirrorAlbedoHalfPass, "MirrorAlbedoHalf", uint3((mFrameDim + 1u) / 2u, 1));
}

void NeuralRadiosity::clusterSpatialReusePass(RenderContext* pRenderContext, const RenderData& renderData, const RenderIOWindow& window)
{
    FALCOR_PROFILE(pRenderContext, "ClusterSpatialReuse");

    const AABB& aabb = mpScene->getSceneBounds();
    const float epsScene = clusterSceneEpsilon(aabb);

    ShaderVar var = mpClusterSpatialReuse->getRootVar();
    const auto name = "gClusterSpatialReuse";

    var[name]["frameDim"] = mFrameDim;
    var[name]["specBegin"] = window.specBegin;
    var[name]["specSize"] = window.specCount;
    var[name]["bboxMin"] = aabb.minPoint;
    var[name]["bboxMax"] = aabb.maxPoint;
    var[name]["epsScene"] = epsScene;
    var[name]["assignThreshold"] = mClusterAssignThreshold;
    var[name]["lockCount"] = mClusterLockCount;
    var[name]["motionFarWeightStrength"] = !mStandaloneFDCT && mLimitMotionFarWeight
        ? float(std::min(mMotionFarWeightFrames, kMotionFarWeightFadeFrames)) / float(kMotionFarWeightFadeFrames)
        : 0.f;
    var[name]["enableSpatialReuse"] = !mStandaloneFDCT && mEnableClusterSpatialReuse ? 1u : 0u;
    var[name]["diagnosticLegacyReuse"] = mDiagnosticSpatialReuseLegacy ? 1u : 0u;
    var[name]["enableMirrorAlbedo"] = mEnableMirrorAlbedo ? 1u : 0u;
    var[name]["mirrorAlbedoHalfRes"] = mpMirrorAlbedoHalf ? 1u : 0u;
    var["mirrorAlbedo"] = mpMirrorAlbedoHalf;
    var[name]["envColorEncoding"] = mEnvColorEncoding;
    var[name]["numTaps"] = mClusterNumTaps;
    var[name]["gatherRadiusScale"] = mClusterGatherRadiusScale;
    var[name]["maxGatherRadius"] = mClusterMaxGatherRadius;
    var[name]["gammaMax"] = mClusterGammaMax;
    var[name]["gammaMin"] = mClusterGammaMin;
    var[name]["confidenceCount"] = mClusterConfidenceCount;

    var[name]["standalone"] = uint32_t(mStandaloneFDCT);
    if (usesFixedDepths())
    {
        const bool smooth = mSmoothFixedTakeover && mClusterReprojection && !mStandaloneFDCT;
        var[name]["smoothTakeover"] = uint32_t(smooth);
        var["partialFit"] = smooth ? mpClusterHistory[1 - mClusterHistoryWriteIdx] : nullptr;
        var["clusterLockState"] = mpClusterLockState[mClusterHistoryWriteIdx];
    }
    var["specSrc"] = mpRenderBatch->specSrc;
    var["specInput"] = mpRenderBatch->specInput;
    var["specActive"] = mpRenderBatch->specActive;

    var["gPos"] = renderData.getTexture(kOutputPos);
    var["gDir"] = renderData.getTexture(kOutputDir);
    var["gNormal"] = renderData.getTexture(kOutputNormal);
    var["gRoughness"] = renderData.getTexture(kOutputRoughness);
    var["clusterHistory"] = mpClusterHistory[mClusterHistoryWriteIdx];

    bindPrefiltEnv(var);

    mpScene->bindShaderDataForRaytracing(pRenderContext, var["gScene"]);

    if (window.specCount == 0)
    {
        bakeSkippedPass(mpClusterSpatialReuse, "ClusterSpatialReuse");
        return;
    }

    executePass(pRenderContext, mpClusterSpatialReuse, "ClusterSpatialReuse", uint3(window.specCount, 1, 1));
}

void NeuralRadiosity::savePrevGBuffer(RenderContext* pRenderContext, const RenderData& renderData)
{
    FALCOR_PROFILE(pRenderContext, "SavePrevGBuffer");

    pRenderContext->copyResource(mpPrevDir.get(), renderData.getTexture(kOutputDir).get());
    pRenderContext->copyResource(mpPrevNormal.get(), renderData.getTexture(kOutputNormal).get());

    // RayBatchBuffer never shrinks, so specActive can be larger than one frame
    // of pixels. Copy exactly the region the history is indexed over.
    pRenderContext->copyBufferRegion(
        mpPrevSpecActive.get(), 0, mpRenderBatch->specActive.get(), 0, mpPrevSpecActive->getSize()
    );
    bakeHost("saveprev");
}

void NeuralRadiosity::modelInferenceCUDA(RenderContext* pRenderContext, std::shared_ptr<RayBatchBuffer> pRayBatch)
{
    FALCOR_PROFILE(pRenderContext, "ModelInferenceCUDA");
    bakeHost(fmt::format("infer {}", batchRole(pRayBatch.get())));

    pRenderContext->waitForFalcor(mpNRModel->stream(false));
    readBatchCountsAfterSync(pRenderContext, pRayBatch);
    mpNRModel->inference(pRayBatch->getDiffPtrs(), pRayBatch->getSpecPtrs());
    pRenderContext->waitForCuda(mpNRModel->stream(false));
}

void NeuralRadiosity::modelTrainCUDA(RenderContext* pRenderContext, std::shared_ptr<RayBatchBuffer> pRayBatch)
{
    FALCOR_PROFILE(pRenderContext, "ModelTrainCUDA");
    bakeHost(fmt::format("train {}", batchRole(pRayBatch.get())));

    pRenderContext->waitForFalcor(mpNRModel->stream(true));
    readBatchCountsAfterSync(pRenderContext, pRayBatch);
    const auto diffPtrs = pRayBatch->getDiffPtrs();
    const auto specPtrs = pRayBatch->getSpecPtrs();
    mpNRModel->train(diffPtrs, specPtrs);
    pRenderContext->waitForCuda(mpNRModel->stream(true));
}

void NeuralRadiosity::updateFrameDim(const uint2 frameDim)
{
    FALCOR_ASSERT(frameDim.x > 0 && frameDim.y > 0);

    if (any(mFrameDim != frameDim))
    {
        // A different row stride invalidates screen-space banks even at equal pixel count.
        if (mClusterHistoryValid) clearHistory();
        mVarsChanged = true;
    }
    mFrameDim = frameDim;
}

void NeuralRadiosity::updatePrograms(RenderContext* pRenderContext, const RenderData& renderData)
{
    if (!mVarsChanged) return;
    const auto startTime = std::chrono::steady_clock::now();

    if (!mpPrefixSum)
    {
        mpPrefixSum = std::make_unique<PrefixSum>(mpDevice);
    }

    ProgramDesc baseDesc;
    baseDesc.addShaderModules(mpScene->getShaderModules());
    baseDesc.addTypeConformances(mpScene->getTypeConformances());

    DefineList defines;
    defines.add(mpScene->getSceneDefines());
    defines.add(mpSampleGenerator->getDefines());
    if (mpEmissiveSampler)
    {
        defines.add(mpEmissiveSampler->getDefines());
    }
    defines.add(getShaderDefines(renderData));

    if (!mpPrefiltEnvInitPass)
    {
        ProgramDesc desc = baseDesc;
        desc.addShaderLibrary(kPrefiltEnvCubemapFile).csEntry("init");

        DefineList buildDefines = defines;
        buildDefines.add("PREFILT_ENV_CUBEMAP_BUILD_PASS", "1");
        mpPrefiltEnvInitPass = ComputePass::create(mpDevice, desc, buildDefines, true);

        ShaderVar var = mpPrefiltEnvInitPass->getRootVar();
        mpScene->bindShaderData(var["gScene"]);
    }

    if (!mpPrefiltEnvDownsamplePass)
    {
        ProgramDesc desc = baseDesc;
        desc.addShaderLibrary(kPrefiltEnvCubemapFile).csEntry("downsample");

        DefineList buildDefines = defines;
        buildDefines.add("PREFILT_ENV_CUBEMAP_BUILD_PASS", "1");
        mpPrefiltEnvDownsamplePass = ComputePass::create(mpDevice, desc, buildDefines, true);
    }

    if (!mpGBufferRasterProgram)
    {
        ProgramDesc desc = baseDesc;
        desc.addShaderLibrary(kGBufferRasterFile).vsEntry("vsMain").psEntry("psMain");
        mpGBufferRasterProgram = Program::create(mpDevice, desc, defines);
        mpGBufferRasterVars = ProgramVars::create(mpDevice, mpGBufferRasterProgram.get());
        mpGBufferRasterState = GraphicsState::create(mpDevice);
        mpGBufferRasterState->setProgram(mpGBufferRasterProgram);
        // Only the surface the depth pre-pass found is shaded (of two in one place, both: the later draw stays).
        DepthStencilState::Desc depth;
        depth.setDepthFunc(ComparisonFunc::Equal).setDepthWriteMask(false);
        mpGBufferRasterState->setDepthStencilState(DepthStencilState::create(depth));
        mpGBufferRasterFbo = Fbo::create(mpDevice);
    }

    if (!mpGBufferSingleProgram)
    {
        // The one-draw form: the nearest surface wins, and the stage makes the alpha test.
        ProgramDesc desc = baseDesc;
        desc.addShaderLibrary(kGBufferRasterFile).vsEntry("vsMain").psEntry("psMainAlphaTest");
        mpGBufferSingleProgram = Program::create(mpDevice, desc, defines);
        mpGBufferSingleVars = ProgramVars::create(mpDevice, mpGBufferSingleProgram.get());
        mpGBufferSingleState = GraphicsState::create(mpDevice);
        mpGBufferSingleState->setProgram(mpGBufferSingleProgram);
        DepthStencilState::Desc depth;
        depth.setDepthFunc(ComparisonFunc::Less).setDepthWriteMask(true);
        mpGBufferSingleState->setDepthStencilState(DepthStencilState::create(depth));
    }

    if (!mpGBufferDepthProgram)
    {
        // The depth pre-pass: the same vertex stage, so the second draw's depths are equal to the bit.
        ProgramDesc desc = baseDesc;
        desc.addShaderLibrary(kGBufferRasterFile).vsEntry("vsMain").psEntry("psDepth");
        mpGBufferDepthProgram = Program::create(mpDevice, desc, defines);
        mpGBufferDepthVars = ProgramVars::create(mpDevice, mpGBufferDepthProgram.get());
        mpGBufferDepthState = GraphicsState::create(mpDevice);
        mpGBufferDepthState->setProgram(mpGBufferDepthProgram);
        // The nearest surface wins.
        DepthStencilState::Desc depth;
        depth.setDepthFunc(ComparisonFunc::Less).setDepthWriteMask(true);
        mpGBufferDepthState->setDepthStencilState(DepthStencilState::create(depth));
        mpGBufferDepthFbo = Fbo::create(mpDevice);
    }

    if (!mpGBufferFinish)
    {
        ProgramDesc desc = baseDesc;
        desc.addShaderLibrary(kGBufferFinishFile).csEntry("main");
        mpGBufferFinish = ComputePass::create(mpDevice, desc, defines, true);
    }

    if (!mpDiffuseLookup && mDiffuseBaked)
    {
        ProgramDesc desc = baseDesc;
        desc.addShaderLibrary(kDiffuseLookupFile).csEntry("main");
        mpDiffuseLookup = ComputePass::create(mpDevice, desc, defines, true);
    }

    if (!mpFirstSmoothPass)
    {
        ProgramDesc desc = baseDesc;
        desc.addShaderLibrary(kFirstSmoothPassFile).csEntry("main");

        mpFirstSmoothPass = ComputePass::create(mpDevice, desc, defines, true);

        // Bind static resources
        ShaderVar var = mpFirstSmoothPass->getRootVar();
        mpScene->bindShaderDataForRaytracing(pRenderContext, var["gScene"]);
        mpSampleGenerator->bindShaderData(var);
    }

    if (!mpCompactPass)
    {
        ProgramDesc desc = baseDesc;
        desc.addShaderLibrary(kCompactPassFile).csEntry("main");

        mpCompactPass = ComputePass::create(mpDevice, desc, defines, true);

        // Bind static resources
        ShaderVar var = mpCompactPass->getRootVar();
        mpScene->bindShaderDataForRaytracing(pRenderContext, var["gScene"]);
        mpSampleGenerator->bindShaderData(var);
    }

    if (!mpResolvePass)
    {
        ProgramDesc desc = baseDesc;
        desc.addShaderLibrary(kResolvePassFile).csEntry("main");

        mpResolvePass = ComputePass::create(mpDevice, desc, defines, true);

        // Bind static resources
        ShaderVar var = mpResolvePass->getRootVar();
        mpScene->bindShaderDataForRaytracing(pRenderContext, var["gScene"]);
        mpSampleGenerator->bindShaderData(var);
    }

    if (!mpIsolatedHighlightPass)
    {
        ProgramDesc desc = baseDesc;
        desc.addShaderLibrary(kPostFilterPassFile).csEntry("mainIsolatedHighlight");
        mpIsolatedHighlightPass = ComputePass::create(mpDevice, desc, defines, true);
        ShaderVar var = mpIsolatedHighlightPass->getRootVar();
        mpScene->bindShaderData(var["gScene"]);
    }

    if (!mpPostFilterPass)
    {
        ProgramDesc desc = baseDesc;
        desc.addShaderLibrary(kPostFilterPassFile).csEntry("main");

        mpPostFilterPass = ComputePass::create(mpDevice, desc, defines, true);

        // Bind static resources
        ShaderVar var = mpPostFilterPass->getRootVar();
        mpScene->bindShaderDataForRaytracing(pRenderContext, var["gScene"]);
        mpSampleGenerator->bindShaderData(var);
    }

    if (!mpPostFXAAPass)
    {
        ProgramDesc desc = baseDesc;
        desc.addShaderLibrary(kPostFilterPassFile).csEntry("mainFXAA");

        mpPostFXAAPass = ComputePass::create(mpDevice, desc, defines, true);

        // Bind static resources
        ShaderVar var = mpPostFXAAPass->getRootVar();
        mpScene->bindShaderDataForRaytracing(pRenderContext, var["gScene"]);
        mpSampleGenerator->bindShaderData(var);
    }

    const auto passEndTime = std::chrono::steady_clock::now();
    const auto passElapsedMs = std::chrono::duration_cast<std::chrono::milliseconds>(passEndTime - startTime).count();
    logInfo("Screen passes created: \t{} ms", passElapsedMs);

    if (!mpRandomSmooth)
    {
        ProgramDesc desc = baseDesc;
        desc.addShaderLibrary(kRandomSmoothFile).csEntry("main");

        mpRandomSmooth = ComputePass::create(mpDevice, desc, defines, true);

        // Bind static resources
        ShaderVar var = mpRandomSmooth->getRootVar();
        mpScene->bindShaderDataForRaytracing(pRenderContext, var["gScene"]);
        mpSampleGenerator->bindShaderData(var);
    }

    if (!mpSampleRHS)
    {
        ProgramDesc desc = baseDesc;
        desc.addShaderLibrary(kSampleRHSFile).csEntry("main");

        mpSampleRHS = ComputePass::create(mpDevice, desc, defines, true);

        // Bind static resources
        ShaderVar var = mpSampleRHS->getRootVar();
        mpScene->bindShaderDataForRaytracing(pRenderContext, var["gScene"]);
        mpSampleGenerator->bindShaderData(var);
    }

    if (!mpResolveRHS)
    {
        ProgramDesc desc = baseDesc;
        desc.addShaderLibrary(kResolveRHSFile).csEntry("main");

        mpResolveRHS = ComputePass::create(mpDevice, desc, defines, true);

        // Bind static resources
        ShaderVar var = mpResolveRHS->getRootVar();
        mpScene->bindShaderDataForRaytracing(pRenderContext, var["gScene"]);
        mpSampleGenerator->bindShaderData(var);
    }

    if (!mpCompactBatch)
    {
        ProgramDesc desc = baseDesc;
        desc.addShaderLibrary(kCompactBatchFile).csEntry("main");

        mpCompactBatch = ComputePass::create(mpDevice, desc, defines, true);

        // Bind static resources
        ShaderVar var = mpCompactBatch->getRootVar();
        mpScene->bindShaderDataForRaytracing(pRenderContext, var["gScene"]);
        mpSampleGenerator->bindShaderData(var);
    }

    if (!mpResolveBatch)
    {
        ProgramDesc desc = baseDesc;
        desc.addShaderLibrary(kResolveBatchFile).csEntry("main");

        mpResolveBatch = ComputePass::create(mpDevice, desc, defines, true);

        // Bind static resources
        ShaderVar var = mpResolveBatch->getRootVar();
        mpScene->bindShaderDataForRaytracing(pRenderContext, var["gScene"]);
        mpSampleGenerator->bindShaderData(var);
    }

    if (!mpConeTrace)
    {
        ProgramDesc desc = baseDesc;
        desc.addShaderLibrary(kConeTraceFile).csEntry("main");

        mpConeTrace = ComputePass::create(mpDevice, desc, defines, true);

        // Bind static resources
        ShaderVar var = mpConeTrace->getRootVar();
        mpScene->bindShaderDataForRaytracing(pRenderContext, var["gScene"]);
        mpSampleGenerator->bindShaderData(var);
    }

    if (!mpSpecPrimary)
    {
        ProgramDesc desc = baseDesc;
        desc.addShaderLibrary(kSpecPrimaryFile).csEntry("main");

        DefineList primaryDefines = defines;
        primaryDefines.add("SPEC_PRIMARY_GROUP_SIZE", std::to_string(kSpecPrimaryGroupSize));
        mpSpecPrimary = ComputePass::create(mpDevice, desc, primaryDefines, true);

        ShaderVar var = mpSpecPrimary->getRootVar();
        mpScene->bindShaderDataForRaytracing(pRenderContext, var["gScene"]);
        mpSampleGenerator->bindShaderData(var);
    }

    if (!mpClusterReproject)
    {
        ProgramDesc desc = baseDesc;
        desc.addShaderLibrary(kClusterReprojectFile).csEntry("main");

        mpClusterReproject = ComputePass::create(mpDevice, desc, defines, true);

        // Bind static resources
        ShaderVar var = mpClusterReproject->getRootVar();
        mpScene->bindShaderData(var["gScene"]);
        mpSampleGenerator->bindShaderData(var);
    }

    if (!mpConeTraceScreen)
    {
        ProgramDesc desc = baseDesc;
        desc.addShaderLibrary(kConeTraceScreenFile).csEntry("main");

        DefineList screenDefines = defines;
        screenDefines.add("COMPACT_FIXED_DEPTHS", mCompactFixedDepths ? "1" : "0");
        screenDefines.add("CLUSTER_FIXED_RAYS", usesFixedDepths() ? "1" : "0");
        screenDefines.add("CONE_TRACE_SCREEN_GROUP_SIZE", std::to_string(kClusterGroupSize));
        mpConeTraceScreen = ComputePass::create(mpDevice, desc, screenDefines, true);

        // Bind static resources
        ShaderVar var = mpConeTraceScreen->getRootVar();
        mpScene->bindShaderDataForRaytracing(pRenderContext, var["gScene"]);
        mpSampleGenerator->bindShaderData(var);
    }

    if (!mpMirrorAlbedoHalfPass)
    {
        ProgramDesc desc = baseDesc;
        desc.addShaderLibrary(kMirrorAlbedoHalfFile).csEntry("main");

        mpMirrorAlbedoHalfPass = ComputePass::create(mpDevice, desc, defines, true);

        // Bind static resources
        ShaderVar var = mpMirrorAlbedoHalfPass->getRootVar();
        mpScene->bindShaderDataForRaytracing(pRenderContext, var["gScene"]);
    }

    if (!mpClusterSpatialReuse)
    {
        ProgramDesc desc = baseDesc;
        desc.addShaderLibrary(kClusterSpatialReuseFile).csEntry("main");

        DefineList spatialDefines = defines;
        spatialDefines.add("CLUSTER_FIXED_RAYS", usesFixedDepths() ? "1" : "0");
        spatialDefines.add("CLUSTER_SPATIAL_REUSE_GROUP_SIZE", std::to_string(kClusterGroupSize));
        mpClusterSpatialReuse = ComputePass::create(mpDevice, desc, spatialDefines, true);

        // Bind static resources
        ShaderVar var = mpClusterSpatialReuse->getRootVar();
        mpScene->bindShaderDataForRaytracing(pRenderContext, var["gScene"]);
        mpSampleGenerator->bindShaderData(var);
    }

    const auto batchEndTime = std::chrono::steady_clock::now();
    const auto batchElapsedMs = std::chrono::duration_cast<std::chrono::milliseconds>(batchEndTime - passEndTime).count();
    logInfo("Batch passes created: \t{} ms", batchElapsedMs);

    if (!mpNRModel)
    {
        mpNRModel = std::make_unique<NRModel>(mModelConfig);
        mpNRModel->setOnline(mRenderMode != RenderMode::Train);

        if (!mLoadModelPath.empty())
        {
            logInfo("NeuralRadiosity: loading model state from '{}'", mLoadModelPath);
            try
            {
                mpNRModel->loadState(mLoadModelPath);
            }
            catch (const std::exception& e)
            {
                logError("NeuralRadiosity: failed to load model state '{}': {}", mLoadModelPath, e.what());
            }
        }
    }

    const auto modelEndTime = std::chrono::steady_clock::now();
    const auto modelElapsedMs = std::chrono::duration_cast<std::chrono::milliseconds>(modelEndTime - batchEndTime).count();
    logInfo("NRModel created: \t{} ms", modelElapsedMs);
    logInfo("NeuralRadiosity::updatePrograms() took {} ms", passElapsedMs + batchElapsedMs + modelElapsedMs);
}

void NeuralRadiosity::prepareResources(RenderContext* pRenderContext, const RenderData& renderData)
{
    if (!mVarsChanged) return;
    const auto startTime = std::chrono::steady_clock::now();

    ShaderVar var = mpRandomSmooth->getRootVar();

    if (!mpBindDummyBatch)
        mpBindDummyBatch = std::make_shared<RayBatchBuffer>(mpDevice, var, 1, mNumClusters, "BindDummy", true, true, true);
    const uint32_t ioChunks = mEnableRenderSpecTemporalReuse && !mFullDiagnosticIO ? renderIOChunks() : 1u;
    if (!mpRenderBatch || mpRenderBatch->ioChunks != ioChunks)
        mpRenderBatch = std::make_shared<RayBatchBuffer>(mpDevice, var, mFrameDim.x * mFrameDim.y, mNumClusters, "RenderBatch", false, true, true, RayBatchBuffer::IOLayout::RenderWindow, ioChunks);
    if (!mpTrainLHSBatch)
        mpTrainLHSBatch = std::make_shared<RayBatchBuffer>(mpDevice, var, mBatchSize, mNumClusters, "LHSBatch", true, true, true);
    if (!mpTrainRHSBatch)
        mpTrainRHSBatch = std::make_shared<RayBatchBuffer>(mpDevice, var, mBatchSize * mNumRHS, mNumClusters, "RHSBatch", true, true, false, RayBatchBuffer::IOLayout::DiffuseRHS);

    if (mRenderMode == RenderMode::Render || mRenderMode == RenderMode::OnlineTrain)
    {
        mpRenderBatch->resize(mFrameDim.x * mFrameDim.y, mNumClusters);
    }
    if (mRenderMode == RenderMode::Train || mRenderMode == RenderMode::OnlineTrain)
    {
        mpTrainLHSBatch->resize(mBatchSize, mNumClusters);
        mpTrainRHSBatch->resize(mBatchSize * mNumRHS, mNumClusters);
    }

    // RHS inference and resolve finish before rendering reuses these CUDA buffers.
    mpRenderBatch->shareWorkspaceWithRHS(*mpTrainRHSBatch);

    // Spatiotemporal cluster reuse resources. The history is addressed per pixel
    // (not per compacted index) because both the reprojection and the spatial
    // gather need to reach arbitrary neighbouring pixels. With reuse off the
    // render path uses ConeTrace, so these copies are released.
    if (!mStandaloneFDCT || !mClusterReprojection || !mEnableRenderSpecTemporalReuse) mpPreviousFixedDepths.reset();
    if (mStandaloneFDCT || !mEnableRenderSpecTemporalReuse) mpClusterFrequencyCounts.reset();
    if (!mEnableRenderSpecTemporalReuse)
    {
        for (uint32_t i = 0; i < 2; ++i)
        {
            mpClusterHistory[i] = nullptr;
            mpClusterLockState[i] = nullptr;
            mpVCDRecovery[i] = nullptr;
        }
        if (mpClusterMotionDepths)
        {
            mpClusterMotionDepths.reset();
            mpConeTraceScreen->getRootVar()["motionDepths"] = mpClusterMotionDepths;
        }
        mpPrevSpecActive = nullptr;
        mpPrevPos = nullptr;
        mpPrevDir = nullptr;
        mpPrevNormal = nullptr;
        mClusterHistoryValid = false;
    }
    else
    {
        const uint32_t pixelCount = mFrameDim.x * mFrameDim.y;

        const bool historyResized =
            !mpClusterHistory[0] || mpClusterHistory[0]->getElementCount() != pixelCount ||
            !mpClusterLockState[0] || mpClusterLockState[0]->getElementCount() != pixelCount ||
            (!mStandaloneFDCT && (!mpVCDRecovery[0] || mpVCDRecovery[0]->getElementCount() != pixelCount));

        if (pixelCount > 0 && historyResized)
        {
            ShaderVar reprojectVar = mpClusterReproject->getRootVar();
            for (uint32_t i = 0; i < 2; ++i)
            {
                mpClusterHistory[i].reset();
                mpClusterLockState[i].reset();
                mpVCDRecovery[i].reset();
                if (i == 1 && !mClusterReprojection) continue;
                if (i == 0 || !mStandaloneFDCT)
                {
                    mpClusterHistory[i] = mpDevice->createStructuredBuffer(
                        reprojectVar["clusterHistoryOut"],
                        pixelCount,
                        ResourceBindFlags::ShaderResource | ResourceBindFlags::UnorderedAccess,
                        MemoryType::DeviceLocal,
                        nullptr,
                        false
                    );
                    mpClusterHistory[i]->setName(fmt::format("NeuralRadiosity.ClusterHistory{}", i));
                }
                mpClusterLockState[i] = mpDevice->createStructuredBuffer(
                    reprojectVar["clusterLockStateOut"],
                    pixelCount,
                    ResourceBindFlags::ShaderResource | ResourceBindFlags::UnorderedAccess,
                    MemoryType::DeviceLocal,
                    nullptr,
                    false
                );
                if (!mStandaloneFDCT)
                {
                    mpVCDRecovery[i] = mpDevice->createStructuredBuffer(sizeof(uint32_t), pixelCount,
                        ResourceBindFlags::ShaderResource | ResourceBindFlags::UnorderedAccess, MemoryType::DeviceLocal, nullptr, false);
                    mpVCDRecovery[i]->setName(fmt::format("NeuralRadiosity.VCDRecovery{}", i));
                }
                mpClusterLockState[i]->setName(fmt::format("NeuralRadiosity.ClusterLockState{}", i));
            }

            if (mClusterReprojection)
            {
                mpPrevSpecActive = mpDevice->createStructuredBuffer(
                    reprojectVar["prevSpecActive"],
                    pixelCount,
                    ResourceBindFlags::ShaderResource | ResourceBindFlags::UnorderedAccess,
                    MemoryType::DeviceLocal,
                    nullptr,
                    false
                );
                mpPrevSpecActive->setName("NeuralRadiosity.PrevSpecActive");
            }
            else
            {
                mpPrevSpecActive.reset();
                mpPrevPos.reset();
                mpPrevNormal.reset();
                mpPrevDir.reset();
            }
            if (mStandaloneFDCT)
            {
                const uint32_t words = pixelCount * (mCompactFixedDepths ? 12u : 16u);
                auto bank = [&]() { return mpDevice->createStructuredBuffer(sizeof(uint32_t), words,
                    ResourceBindFlags::ShaderResource | ResourceBindFlags::UnorderedAccess, MemoryType::DeviceLocal, nullptr, false); };
                mpClusterMotionDepths = bank();
                pRenderContext->clearUAV(mpClusterMotionDepths->getUAV().get(), uint4(0));
                if (mClusterReprojection)
                {
                    mpPreviousFixedDepths = bank();
                    pRenderContext->clearUAV(mpPreviousFixedDepths->getUAV().get(), uint4(0));
                }
            }
            clearRenderTemporalHistory(pRenderContext);
        }

        const bool prevResized =
            !mpPrevPos || mpPrevPos->getWidth() != mFrameDim.x || mpPrevPos->getHeight() != mFrameDim.y;

        if (mClusterReprojection && pixelCount > 0 && prevResized)
        {
            // Resolve stores roughness in previous position.w at full precision.
            // Direction and normal are copied verbatim after rendering.
            const auto createPrev = [&](ResourceFormat format, const char* name)
            {
                ref<Texture> pTex = mpDevice->createTexture2D(
                    mFrameDim.x, mFrameDim.y, format, 1, 1, nullptr,
                    ResourceBindFlags::ShaderResource | ResourceBindFlags::UnorderedAccess
                );
                pTex->setName(name);
                return pTex;
            };

            mpPrevPos = createPrev(ResourceFormat::RGBA32Float, "NeuralRadiosity.PrevPos");
            mpPrevDir = createPrev(ResourceFormat::RGBA32Float, "NeuralRadiosity.PrevDir");
            mpPrevNormal = createPrev(ResourceFormat::RGBA32Float, "NeuralRadiosity.PrevNormal");

            clearRenderTemporalHistory(pRenderContext);
        }
    }

    const uint2 mirrorDim = (mFrameDim + 1u) / 2u;
    if (!mEnableRenderSpecTemporalReuse || !mMirrorAlbedoHalfRes)
        mpMirrorAlbedoHalf = nullptr;
    else if (!mpMirrorAlbedoHalf || mpMirrorAlbedoHalf->getWidth() != mirrorDim.x || mpMirrorAlbedoHalf->getHeight() != mirrorDim.y)
    {
        // Half precision is what the network input stores.
        mpMirrorAlbedoHalf = mpDevice->createTexture2D(
            mirrorDim.x, mirrorDim.y, ResourceFormat::RGBA16Float, 1, 1, nullptr,
            ResourceBindFlags::ShaderResource | ResourceBindFlags::UnorderedAccess);
        mpMirrorAlbedoHalf->setName("NeuralRadiosity.MirrorAlbedoHalf");
    }

    if (!mpRenderTempColor ||
        mpRenderTempColor->getWidth() != mFrameDim.x ||
        mpRenderTempColor->getHeight() != mFrameDim.y)
    {
        mpRenderTempColor = mpDevice->createTexture2D(
            mFrameDim.x, mFrameDim.y, ResourceFormat::RGBA32Float, 1, 1, nullptr,
            ResourceBindFlags::ShaderResource | ResourceBindFlags::UnorderedAccess);
    }

    if (!mpPostFilterTempColor ||
        mpPostFilterTempColor->getWidth() != mFrameDim.x ||
        mpPostFilterTempColor->getHeight() != mFrameDim.y)
    {
        mpPostFilterTempColor = mpDevice->createTexture2D(
            mFrameDim.x, mFrameDim.y, ResourceFormat::RGBA32Float, 1, 1, nullptr,
            ResourceBindFlags::ShaderResource | ResourceBindFlags::UnorderedAccess);
    }

    const auto endTime = std::chrono::steady_clock::now();
    const auto elapsedMs = std::chrono::duration_cast<std::chrono::milliseconds>(endTime - startTime).count();
    logInfo("NeuralRadiosity::prepareResources() took {} ms", elapsedMs);
}

void NeuralRadiosity::clearRenderTemporalHistory(RenderContext* pRenderContext)
{
    // Note: camera motion deliberately does *not* land here. World-anchored
    // clusters are validated one at a time against the current cone, so a global
    // clear is only needed when the anchors themselves become meaningless
    // (scene geometry moved, resource resize, or an explicit user request).
    if (!pRenderContext) return;

    for (uint32_t i = 0; i < 2; ++i)
    {
        if (mpClusterHistory[i]) pRenderContext->clearUAV(mpClusterHistory[i]->getUAV().get(), uint4(0));
        if (mpClusterLockState[i]) pRenderContext->clearUAV(mpClusterLockState[i]->getUAV().get(), uint4(0));
        if (mpVCDRecovery[i]) pRenderContext->clearUAV(mpVCDRecovery[i]->getUAV().get(), uint4(0));
    }

    if (mpPrevSpecActive) pRenderContext->clearUAV(mpPrevSpecActive->getUAV().get(), uint4(0));

    mMotionFarWeightFrames = 0;
    mPreviousViewChanged = mViewJustStopped = false;
    mClusterHistoryValid = false;
}

bool NeuralRadiosity::prepareLighting(RenderContext* pRenderContext)
{
    bool lightingChanged = false;

    // Request the light collection if emissive lights are enabled.
    if (mpScene->getRenderSettings().useEmissiveLights)
    {
        mpScene->getILightCollection(pRenderContext);
    }

    if (mpScene->useEmissiveLights())
    {
        if (!mpEmissiveSampler)
        {
            const auto& pLights = mpScene->getILightCollection(pRenderContext);
            FALCOR_ASSERT(pLights && pLights->getActiveLightCount(pRenderContext) > 0);

            mpEmissiveSampler = std::make_unique<EmissiveUniformSampler>(pRenderContext, mpScene->getILightCollection(pRenderContext));

            lightingChanged = true;
        }
    }

    if (mpEmissiveSampler)
    {
        lightingChanged |= mpEmissiveSampler->update(pRenderContext, mpScene->getILightCollection(pRenderContext));
    }

    return lightingChanged;
}

void NeuralRadiosity::preparePrefiltEnvCubemap(RenderContext* pRenderContext)
{
    if (!mPrefiltEnvDirty)
        return;

    if (!mpScene || !mpScene->useEnvLight() || !mpScene->getEnvMap() || !mpScene->getEnvMap()->getEnvMap())
    {
        mpPrefiltEnvCubemap = nullptr;
        mPrefiltEnvDirty = false;
        return;
    }

    const auto& pEnvMapTexture = mpScene->getEnvMap()->getEnvMap();
    const uint32_t faceSize = computePrefiltEnvFaceSize(pEnvMapTexture);
    const uint32_t mipCount = computeMipCount(faceSize);

    if (!mpPrefiltEnvCubemap ||
        mpPrefiltEnvCubemap->getWidth() != faceSize ||
        mpPrefiltEnvCubemap->getHeight() != faceSize ||
        mpPrefiltEnvCubemap->getMipCount() != mipCount)
    {
        mpPrefiltEnvCubemap = mpDevice->createTexture2D(
            faceSize,
            faceSize,
            ResourceFormat::RGBA32Float,
            6,
            mipCount,
            nullptr,
            ResourceBindFlags::ShaderResource | ResourceBindFlags::UnorderedAccess
        );
        mpPrefiltEnvCubemap->setName("NeuralRadiosity.PrefiltEnvCubemap");
    }

    if (!mpPrefiltEnvSampler)
    {
        Sampler::Desc desc;
        desc.setFilterMode(TextureFilteringMode::Linear, TextureFilteringMode::Linear, TextureFilteringMode::Linear);
        desc.setAddressingMode(TextureAddressingMode::Clamp, TextureAddressingMode::Clamp, TextureAddressingMode::Clamp);
        mpPrefiltEnvSampler = mpDevice->createSampler(desc);
    }

    {
        ShaderVar var = mpPrefiltEnvInitPass->getRootVar();
        ShaderVar passVar = var["gPrefiltEnvCubemapPass"];

        passVar["outputDim"] = uint2(faceSize, faceSize);
        passVar["output"].setUav(mpPrefiltEnvCubemap->getUAV(0, 0, 6));
        mpScene->bindShaderData(var["gScene"]);

        mpPrefiltEnvInitPass->execute(pRenderContext, uint3(faceSize, faceSize, 6));
        pRenderContext->uavBarrier(mpPrefiltEnvCubemap.get());
    }

    for (uint32_t mip = 1; mip < mipCount; ++mip)
    {
        const uint32_t mipWidth = mpPrefiltEnvCubemap->getWidth(mip);
        const uint32_t mipHeight = mpPrefiltEnvCubemap->getHeight(mip);

        ShaderVar var = mpPrefiltEnvDownsamplePass->getRootVar();
        ShaderVar passVar = var["gPrefiltEnvCubemapPass"];

        passVar["outputDim"] = uint2(mipWidth, mipHeight);
        passVar["source"].setSrv(mpPrefiltEnvCubemap->getSRV(mip - 1, 1, 0, 6));
        passVar["sampler"].setSampler(mpPrefiltEnvSampler);
        passVar["output"].setUav(mpPrefiltEnvCubemap->getUAV(mip, 0, 6));

        mpPrefiltEnvDownsamplePass->execute(pRenderContext, uint3(mipWidth, mipHeight, 6));
        pRenderContext->uavBarrier(mpPrefiltEnvCubemap.get());
    }

    logInfo("NeuralRadiosity: prefiltered environment cubemap is {}x{} with {} mip levels.", faceSize, faceSize, mipCount);
    mPrefiltEnvDirty = false;
}

void NeuralRadiosity::bindScreenData(ShaderVar& var, const RenderData& renderData, const std::string& name)
{
    // Bind parameters
    var[name]["frameDim"] = mFrameDim;
    var[name]["frameCount"] = mFrameCount;
    // Bind input & output textures
    for (const auto& channel : kInputChannels)
        var[channel.texname] = renderData.getTexture(channel.name);
    for (const auto& channel : kOutputChannels)
        var[channel.texname] = renderData.getTexture(channel.name);
}

void NeuralRadiosity::bindDiffuseCache(const ShaderVar& block) const
{
    if (mDiffuseBaked && mDiffuseCache.ready()) mDiffuseCache.bind(block["diffuseCache"]);
}

void NeuralRadiosity::prepareDiffuseCache(RenderContext* pRenderContext, const RenderData& renderData)
{
    std::filesystem::path path = mDiffuseCachePath;
    if (path.empty())
    {
        path = mpScene->getPath();
        FALCOR_CHECK(!path.empty(), "NeuralRadiosity: the scene has no file to put the diffuse GI table next to; set 'diffuseCachePath'");
        path += ".dgi";
    }

    // The table is baked offline (bake_gi.bat, which sets diffuseCacheRebake) and only read here.
    std::string error = "rebake requested";
    if (mDiffuseCacheRebake || !mDiffuseCache.load(path, error))
    {
        FALCOR_CHECK(mDiffuseCacheRebake || mDiffuseCacheBakeIfMissing,
            "NeuralRadiosity: diffuseGI = 'baked' needs the diffuse GI table '{}' ({}). Bake it first: bake_gi.bat <scene> "
            "(or pass the property diffuseCacheBakeIfMissing to bake at startup).", path.string(), error);
        logInfo("NeuralRadiosity: baking the diffuse GI table '{}' ({})", path.string(), error);
        bakeDiffuseCache(pRenderContext, renderData, path);
        mDiffuseCacheRebake = false;
    }
    else
    {
        // A table of another scene would light this one wrongly without any error.
        const AABB& bounds = mpScene->getSceneBounds();
        const float tolerance = 1e-3f * length(bounds.extent());
        const auto& info = mDiffuseCache.info();
        if (length(info.boundsMin - bounds.minPoint) > tolerance || length(info.boundsMax - bounds.maxPoint) > tolerance)
            warnDiffuseCache(fmt::format("NeuralRadiosity: the diffuse GI table '{}' was baked for other scene bounds; bake it again (bake_gi.bat).", path.string()));

        // A file of the version before (a hash table, six to nine times the size) was packed as it was read.
        // The values are the same; writing it back saves the packing at every start, and disk space.
        if (mDiffuseCache.loadedVersion() != DiffuseCache::kFileVersion)
        {
            if (mDiffuseCacheUpgrade)
            {
                std::filesystem::path old = path;
                old += fmt::format(".v{}", mDiffuseCache.loadedVersion());
                std::error_code ec;
                if (!std::filesystem::exists(old)) std::filesystem::copy_file(path, old, ec);
                FALCOR_CHECK(!ec, "NeuralRadiosity: cannot keep the old diffuse GI table as '{}': {}", old.string(), ec.message());
                mDiffuseCache.save(path);
                fmt::print("NeuralRadiosity: diffuse GI table '{}' rewritten in version {} (the version {} file is kept as '{}')\n", path.string(),
                    DiffuseCache::kFileVersion, mDiffuseCache.loadedVersion(), old.string());
            }
            else
            {
                fmt::print("NeuralRadiosity: diffuse GI table '{}' is a version {} file and was packed for this run; bake_gi.bat <scene> --upgrade "
                           "rewrites it in version {} (same values, a fraction of the size).\n", path.string(), mDiffuseCache.loadedVersion(),
                    DiffuseCache::kFileVersion);
            }
        }
    }
    mDiffuseCache.upload(mpDevice);
    logInfo("NeuralRadiosity: diffuse GI table '{}': {}", path.string(), mDiffuseCache.describe());
    fmt::print("NeuralRadiosity: diffuse GI table '{}': {}\n", path.string(), mDiffuseCache.describe());
    std::fflush(stdout);
}

void NeuralRadiosity::bakeDiffuseCache(RenderContext* pRenderContext, const RenderData& renderData, const std::filesystem::path& path)
{
    const auto startTime = std::chrono::steady_clock::now();
    const auto secondsSince = [](std::chrono::steady_clock::time_point t) { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count(); };

    const AABB& bounds = mpScene->getSceneBounds();
    const float3 extent = bounds.extent();
    const uint32_t resolution = std::clamp(mDiffuseCacheResolution, 8u, DiffuseCache::kMaxCellsPerAxis);
    const float cellSize = std::max(extent.x, std::max(extent.y, extent.z)) / float(resolution);

    // Slots of the GPU's sum table. A surface crosses a few cells per cell of its extent, so this
    // many is ample for most scenes; a pass that runs out of slots is repeated with twice as many.
    uint32_t slotCount = std::max(1u << 18, 8u * resolution * resolution);
    ref<Buffer> pKeys, pSums;
    ref<Buffer> pStats = mpDevice->createStructuredBuffer(sizeof(uint32_t), 6);
    const auto readStats = [&](uint64_t& added, uint64_t& lost, uint64_t& cells)
    {
        uint32_t words[6] = {};
        pStats->getBlob(words, 0, sizeof(words));
        added = uint64_t(words[0]) | (uint64_t(words[1]) << 32);
        lost = uint64_t(words[2]) | (uint64_t(words[3]) << 32);
        cells = uint64_t(words[4]) | (uint64_t(words[5]) << 32);
    };

    const float glossyWeight = std::clamp(mDiffuseCacheGlossyWeight, 1.f / 1024.f, 1.f);

    // Where the walks start.
    std::vector<float4> viewpoints;
    for (const float3& p : mDiffuseCacheViewpoints) viewpoints.push_back(float4(p, 1.f));
    if (viewpoints.empty()) viewpoints.push_back(float4(mpScene->getCamera()->getPosition(), 1.f));
    ref<Buffer> pViewpoints = mpDevice->createStructuredBuffer(
        sizeof(float4), uint32_t(viewpoints.size()), ResourceBindFlags::ShaderResource, MemoryType::DeviceLocal, viewpoints.data(), false
    );
    const auto makePass = [&](bool gather, bool seeds)
    {
        ProgramDesc desc;
        desc.addShaderModules(mpScene->getShaderModules());
        desc.addTypeConformances(mpScene->getTypeConformances());
        desc.addShaderLibrary(kBakeDiffuseFile).csEntry("main");
        DefineList defines;
        defines.add(mpScene->getSceneDefines());
        defines.add(mpSampleGenerator->getDefines());
        if (mpEmissiveSampler) defines.add(mpEmissiveSampler->getDefines());
        defines.add(getShaderDefines(renderData));
        defines.add("BAKE_GATHER", gather ? "1" : "0");
        defines.add("BAKE_SEEDS", seeds ? "1" : "0");
        defines.add("BAKE_DIFFUSE_LOBES", mDiffuseCacheDiffuseLobes ? "1" : "0");
        defines.add("BAKE_WALK", mDiffuseCacheWalk ? "1" : "0");
        ref<ComputePass> pPass = ComputePass::create(mpDevice, desc, defines, true);
        ShaderVar var = pPass->getRootVar();
        mpSampleGenerator->bindShaderData(var);
        mpScene->bindShaderDataForRaytracing(pRenderContext, var["gScene"]);
        var["bakeStats"] = pStats;
        const auto name = "gBakeDiffuse";
        var[name]["boundsMin"] = bounds.minPoint;
        var[name]["boundsMax"] = bounds.maxPoint;
        var[name]["sphereCenter"] = bounds.center();
        var[name]["sphereRadius"] = 0.5f * length(extent) * 1.001f;
        var[name]["maxValue"] = mDiffuseCacheMaxValue;
        var[name]["glossyWeight"] = glossyWeight;
        var[name]["useNEE"] = false;
        if (mpEmissiveSampler)
        {
            var[name]["useNEE"] = mUseNEE;
            mpEmissiveSampler->bindShaderData(var[name]["emissiveSampler"]);
            var[name]["useEmissiveLights"] = true;
        }
        if (mpScene->getLightCount() > 0)
        {
            var[name]["useNEE"] = mUseNEE;
            var[name]["useAnalyticLights"] = true;
        }
        return pPass;
    };

    // The walks start all over the space the given viewpoints can see into, not at them alone:
    // three rounds, each taking points of the air the points of the round before look into; the
    // bake starts from the last round's points. A table baked from one camera position then
    // serves the others.
    const size_t givenViewpoints = viewpoints.size();
    if (mDiffuseCacheWalk && mDiffuseCacheSeeds > 0)
    {
        ref<ComputePass> pPass = makePass(false, true);
        ShaderVar var = pPass->getRootVar();
        ref<Buffer> pSeeds = mpDevice->createStructuredBuffer(sizeof(float4), mDiffuseCacheSeeds);
        var["bakeSeeds"] = pSeeds;
        var["gBakeDiffuse"]["lineCount"] = mDiffuseCacheSeeds;
        std::vector<float4> seeds(mDiffuseCacheSeeds);
        for (uint32_t round = 0; round < 3; ++round)
        {
            var["bakeViewpoints"] = pViewpoints;
            var["gBakeDiffuse"]["viewpointCount"] = uint32_t(viewpoints.size());
            var["gBakeDiffuse"]["iteration"] = 0x40000000u + round;
            pPass->execute(pRenderContext, uint3(mDiffuseCacheSeeds, 1, 1));
            pSeeds->getBlob(seeds.data(), 0, seeds.size() * sizeof(float4));
            viewpoints.resize(givenViewpoints);
            for (const float4& s : seeds)
                if (s.w > 0.f) viewpoints.push_back(s);
            pViewpoints = mpDevice->createStructuredBuffer(
                sizeof(float4), uint32_t(viewpoints.size()), ResourceBindFlags::ShaderResource, MemoryType::DeviceLocal, viewpoints.data(), false
            );
        }
    }

    const bool fixedLength = mDiffuseCacheIterations > 0;
    fmt::print("NeuralRadiosity: diffuse GI bake: resolution {}, {} of {} {}, {} viewpoint(s) given, first ({:.3f}, {:.3f}, {:.3f}), {} start points\n",
        resolution, fixedLength ? fmt::format("{} iterations", mDiffuseCacheIterations) : fmt::format("{} samples per cell, iterations", mDiffuseCacheSamplesPerCell),
        mDiffuseCacheLines, mDiffuseCacheWalk ? "walks" : "lines", givenViewpoints, viewpoints[0].x, viewpoints[0].y, viewpoints[0].z, viewpoints.size());

    // Pass 0 traces full paths. Every later pass is a final gather: a path ends at the first rough
    // surface with the table of the pass before, which removes most of the noise of the long paths.
    // The last pass is twice as long as each of the others. A pass ends when its cells hold enough
    // samples on average: how many samples an iteration yields depends on the scene (a camera
    // outside an open box loses most walks), and too few of them leave the table blurred and dark.
    const uint32_t passCount = 1 + mDiffuseCacheGatherPasses;
    const uint32_t lastIterations = passCount > 1 ? mDiffuseCacheIterations - mDiffuseCacheIterations / 2 : mDiffuseCacheIterations;
    const uint32_t kMaxIterations = 2000000;
    uint32_t iterationBase = 0;
    for (uint32_t pass = 0; pass < passCount; ++pass)
    {
        const bool gather = pass > 0;
        const bool last = pass + 1 == passCount;
        const uint32_t iterations = !fixedLength ? kMaxIterations
            : last ? lastIterations : std::max(1u, (mDiffuseCacheIterations - lastIterations) / (passCount - 1));
        const uint64_t samplesPerCell = last ? mDiffuseCacheSamplesPerCell : std::max(1u, mDiffuseCacheSamplesPerCell / 2);

        ref<ComputePass> pPass = makePass(gather, false);
        ShaderVar var = pPass->getRootVar();
        const auto name = "gBakeDiffuse";
        // The table of the pass before. The program keeps its buffers alive; beginBake() below drops the host's copy.
        if (gather) mDiffuseCache.bind(var[name]["diffuseCache"]);
        var["bakeViewpoints"] = pViewpoints;
        var[name]["viewpointCount"] = uint32_t(viewpoints.size());
        var[name]["lineCount"] = mDiffuseCacheLines;

        mDiffuseCache.beginBake(bounds, cellSize, mDiffuseCacheLevels);
        var[name]["gridOrigin"] = mDiffuseCache.info().origin;
        var[name]["invCellSize"] = 1.f / mDiffuseCache.info().cellSize;

        uint64_t added = 0, lost = 0, cellCount = 0;
        uint32_t iterationsDone = 0;
        while (true)
        {
            const auto passTime = std::chrono::steady_clock::now();
            if (!pKeys || pKeys->getElementCount() != slotCount)
            {
                pKeys = mpDevice->createStructuredBuffer(sizeof(uint32_t), slotCount);
                pSums = mpDevice->createStructuredBuffer(sizeof(uint32_t), slotCount * DiffuseCache::kSumWordsPerSlot);
            }
            pRenderContext->clearUAV(pKeys->getUAV().get(), uint4(DiffuseCache::kEmpty));
            pRenderContext->clearUAV(pSums->getUAV().get(), uint4(0));
            pRenderContext->clearUAV(pStats->getUAV().get(), uint4(0));
            var["bakeKeys"] = pKeys;
            var["bakeSums"] = pSums;
            var[name]["slotCount"] = slotCount;

            // The counters are read every `checkEvery` iterations; every fourth reading is printed.
            const uint32_t checkEvery = fixedLength ? std::max(1u, iterations / 16) : 250;
            bool enough = false;
            for (uint32_t i = 0; i < iterations && !enough; ++i)
            {
                var[name]["iteration"] = iterationBase + i;
                pPass->execute(pRenderContext, uint3(mDiffuseCacheLines, 1, 1));
                iterationsDone = i + 1;
                const bool check = iterationsDone % checkEvery == 0 || iterationsDone == iterations;
                if (check || iterationsDone % 8 == 0) pRenderContext->submit(check);
                if (!check) continue;
                readStats(added, lost, cellCount);
                enough = !fixedLength && added >= samplesPerCell * cellCount;
                if (enough || lost || iterationsDone == iterations || (iterationsDone / checkEvery) % 4 == 0)
                {
                    fmt::print("NeuralRadiosity: diffuse GI bake, pass {}/{} ({}), {} iterations, {} samples in {} cells ({} per cell), {:.1f} s\n",
                        pass + 1, passCount, gather ? "final gather" : "path tracing", iterationsDone, added, cellCount,
                        cellCount ? added / cellCount : 0, secondsSince(passTime));
                    std::fflush(stdout);
                }
                if (lost) break;
            }
            if (!lost) break;
            // 2^24 slots are 4.0e9 bytes of sums, just below what a storage buffer can be bound with.
            FALCOR_CHECK(slotCount < (1u << 24), "NeuralRadiosity: the diffuse GI bake needs more than {} cells; lower diffuseCacheResolution", slotCount);
            slotCount *= 2;
            fmt::print("NeuralRadiosity: diffuse GI bake: the sum table was full, repeating the pass with {} slots\n", slotCount);
        }
        iterationBase += iterationsDone;
        if (!fixedLength && added < samplesPerCell * cellCount)
            warnDiffuseCache(fmt::format("NeuralRadiosity: the diffuse GI bake stopped at {} iterations with {} of {} samples per cell.", iterationsDone,
                cellCount ? added / cellCount : 0, samplesPerCell));

        {
            std::vector<uint32_t> keys(slotCount), sums(size_t(slotCount) * DiffuseCache::kSumWordsPerSlot);
            pKeys->getBlob(keys.data(), 0, keys.size() * sizeof(uint32_t));
            pSums->getBlob(sums.data(), 0, sums.size() * sizeof(uint32_t));
            mDiffuseCache.setSums(keys.data(), sums.data(), slotCount, added, glossyWeight);
        }
        // Drop the pass first: its program holds the old table's buffers.
        pPass = nullptr;
        mDiffuseCache.finishBake(mDiffuseCacheMinWeight, mDiffuseCacheDenoise, iterationsDone);
        if (pass + 1 < passCount) mDiffuseCache.upload(mpDevice);
    }

    mDiffuseCache.noteBake(resolution, mDiffuseCacheGatherPasses, float(secondsSince(startTime)));
    mDiffuseCache.save(path);
    fmt::print("NeuralRadiosity: diffuse GI bake finished in {:.1f} s\n", secondsSince(startTime));
    std::fflush(stdout);
}

void NeuralRadiosity::bindPrefiltEnv(ShaderVar& var)
{
    var["gPrefiltEnv"]["mipCount"] = mpPrefiltEnvCubemap ? mpPrefiltEnvCubemap->getMipCount() : 0u;
    var["gPrefiltEnv"]["faceSize"] = mpPrefiltEnvCubemap ? mpPrefiltEnvCubemap->getWidth() : 0u;
    var["gPrefiltEnv"]["valid"] = mpPrefiltEnvCubemap ? 1u : 0u;
    var["gPrefiltEnv"]["fallbackValid"] = (mpScene && mpScene->useEnvLight()) ? 1u : 0u;
    var["gPrefiltEnv"]["cubemap"].setTexture(mpPrefiltEnvCubemap);
    var["gPrefiltEnv"]["sampler"].setSampler(mpPrefiltEnvSampler);
}

void NeuralRadiosity::bindRayBatchData(ShaderVar& var, std::shared_ptr<RayBatchBuffer> pRayBatch, const std::string &name)
{
    FALCOR_ASSERT(mpBindDummyBatch);

    // Bind parameters
    var[name]["batchSize"] = pRayBatch->size;
    var[name]["batchCount"] = mFrameCount;
    var[name]["diffSize"] = pRayBatch->diffSize;
    var[name]["specSize"] = pRayBatch->specSize;
    var[name]["enableDiff"] = pRayBatch->needDiff ? 1u : 0u;
    var[name]["enableSpec"] = pRayBatch->needSpec ? 1u : 0u;

    const auto bind = [&](const char* field, const ref<Buffer>& buf, const ref<Buffer>& dummy)
    {
        var[field] = buf ? buf : dummy;
    };

    bind("allPos", pRayBatch->pos, mpBindDummyBatch->pos);
    bind("allDir", pRayBatch->dir, mpBindDummyBatch->dir);
    bind("allNormal", pRayBatch->normal, mpBindDummyBatch->normal);
    bind("allAlbedo", pRayBatch->albedo, mpBindDummyBatch->albedo);
    bind("allRoughness", pRayBatch->roughness, mpBindDummyBatch->roughness);
    bind("allVBuffer", pRayBatch->vbuffer, mpBindDummyBatch->vbuffer);
    bind("allColor", pRayBatch->color, mpBindDummyBatch->color);
    bind("allEmission", pRayBatch->emission, mpBindDummyBatch->emission);

    bind("diffActive", pRayBatch->diffActive, mpBindDummyBatch->diffActive);
    bind("diffIndex", pRayBatch->diffIndex, mpBindDummyBatch->diffIndex);
    bind("diffInput", pRayBatch->diffInput, mpBindDummyBatch->diffInput);
    bind("diffColor", pRayBatch->diffColor, mpBindDummyBatch->diffColor);

    bind("specActive", pRayBatch->specActive, mpBindDummyBatch->specActive);
    bind("specIndex", pRayBatch->specIndex, mpBindDummyBatch->specIndex);
    bind("specInput", pRayBatch->specInput, mpBindDummyBatch->specInput);
    bind("specColor", pRayBatch->specColor, mpBindDummyBatch->specColor);
    bind("specSrc", pRayBatch->specSrc, mpBindDummyBatch->specSrc);
}

DefineList NeuralRadiosity::getShaderDefines(const RenderData& renderData) const
{
    DefineList defines;

    // Seed the sample generator without 64-bit integers (same sequence): the OpenHarmony port replays
    // these shaders on a GPU that has none.
    defines.add("FALCOR_SPLITMIX64_32BIT", "1");
    defines.add("USE_ALPHA_TEST", mUseAlphaTest ? "1" : "0");
    defines.add("ADJUST_SHADING_NORMALS", mAdjustShadingNormals ? "1" : "0");
    defines.add("USE_ENV_LIGHT", mUseEnvLight ? "1" : "0");
    defines.add("SPECULAR_ROUGHNESS_THRESHOLD", std::to_string(mSpecularRoughnessThreshold));
    // Add cone trace parameters
    defines.add("NORMALIZE_CLS_SCALE", mNormalizeClsScale ? "1" : "0");
    defines.add("NUM_KMEANS_ITERS", std::to_string(mNumKMeansIters));
    defines.add("NUM_SPEC_RAYS", std::to_string(mNumSpecRays));
    defines.add("NUM_CLUSTERS", std::to_string(mNumClusters));
    defines.add("N_LEVELS", std::to_string(mModelConfig.nLevels));
    defines.add("N_FEATURES_PER_LEVEL", std::to_string(mModelConfig.nFeaturesPerLevel));
    defines.add("N_LEVELS_SPEC", std::to_string(mModelConfig.nLevelsSpec));
    defines.add("N_FEATURES_PER_LEVEL_SPEC", std::to_string(mModelConfig.nFeaturesPerLevelSpec));
    defines.add("OUTPUT_DIM", std::to_string(NCR_OUTPUT_DIM));
    defines.add("NR_USE_FP16", std::to_string(NCR_USE_FP16));
    // Add sample RHS parameters
    defines.add("NUM_RHS", std::to_string(mNumRHS));
    // Add random smooth parameters
    defines.add("RS_RR_PROB", std::to_string(mRSRRProb));
    defines.add("RS_RANDOM_WI", mRandomTrainDir ? "1" : "0");
    defines.add("DIFFUSE_CACHE", mDiffuseBaked ? (mDiffuseCacheTrainNetwork ? "2" : "1") : "0");
    defines.add("DELTA_AS_GLOSSY", mPrimaryRaster ? "1" : "0");
    // Setup ray flags.
    RayFlags rayFlags = RayFlags::None;
    if (mForceCullMode && mCullMode == RasterizerState::CullMode::Front)
        rayFlags = RayFlags::CullFrontFacingTriangles;
    else if (mForceCullMode && mCullMode == RasterizerState::CullMode::Back)
        rayFlags = RayFlags::CullBackFacingTriangles;
    defines.add("RAY_FLAGS", std::to_string((uint32_t)rayFlags));

    // Set 'is_valid_<name>' defines to inform the program of which ones it can access.
    defines.add(getValidResourceDefines(kInputChannels, renderData));
    defines.add(getValidResourceDefines(kOutputChannels, renderData));
    return defines;
}

bool NeuralRadiosity::loadTrainCamerasFromFile(const std::filesystem::path& path)
{
    try
    {
        std::ifstream ifs(path);
        if (!ifs)
        {
            FALCOR_THROW("Failed to open file '{}'.", path.string());
        }

        const nlohmann::json json = nlohmann::json::parse(ifs);
        if (!json.is_array())
        {
            FALCOR_THROW("Camera file '{}' must contain a JSON array.", path.string());
        }

        std::vector<ref<Camera>> cameras;
        cameras.reserve(json.size());

        for (size_t i = 0; i < json.size(); ++i)
        {
            const auto& entry = json.at(i);
            if (!entry.is_object())
            {
                FALCOR_THROW("Camera entry {} must be a JSON object.", i);
            }

            auto camera = Camera::create(fmt::format("train_camera_{}", i));
            camera->setPosition(parseFloat3(entry.at("position"), "position"));
            camera->setTarget(parseFloat3(entry.at("target"), "target"));
            camera->setUpVector(parseFloat3(entry.at("up"), "up"));
            camera->setFocalLength(entry.at("focalLength").get<float>());
            camera->setFocalDistance(entry.at("focalDistance").get<float>());
            camera->setApertureRadius(entry.at("apertureRadius").get<float>());

            if (entry.contains("aspectRatio")) camera->setAspectRatio(entry.at("aspectRatio").get<float>());
            if (entry.contains("nearPlane")) camera->setNearPlane(entry.at("nearPlane").get<float>());
            if (entry.contains("farPlane")) camera->setFarPlane(entry.at("farPlane").get<float>());

            cameras.push_back(camera);
        }

        mTrainCameras = std::move(cameras);
        mTrainCameraPath = path;
        logInfo("Loaded {} training cameras from '{}'.", mTrainCameras.size(), path.string());
        return true;
    }
    catch (const std::exception& e)
    {
        logError("Failed to load training cameras from '{}': {}", path.string(), e.what());
        return false;
    }
}

void NeuralRadiosity::setCamera(uint32_t cameraIdx)
{
    if (!mpScene)
    {
        logWarning("NeuralRadiosity::setCamera() called without an active scene.");
        return;
    }

    if (cameraIdx >= mTrainCameras.size())
    {
        logWarning("NeuralRadiosity::setCamera() camera index {} is out of range ({} cameras loaded).", cameraIdx, mTrainCameras.size());
        return;
    }

    const auto& pSrcCamera = mTrainCameras[cameraIdx];
    const auto& pDstCamera = mpScene->getCamera();
    if (!pSrcCamera || !pDstCamera)
    {
        logWarning("NeuralRadiosity::setCamera() source or destination camera is null.");
        return;
    }

    pDstCamera->setPosition(pSrcCamera->getPosition());
    pDstCamera->setTarget(pSrcCamera->getTarget());
    pDstCamera->setUpVector(pSrcCamera->getUpVector());
    pDstCamera->setAspectRatio(pSrcCamera->getAspectRatio());
    pDstCamera->setFocalLength(pSrcCamera->getFocalLength());
    pDstCamera->setFrameHeight(pSrcCamera->getFrameHeight());
    pDstCamera->setFocalDistance(pSrcCamera->getFocalDistance());
    pDstCamera->setApertureRadius(pSrcCamera->getApertureRadius());
    pDstCamera->setShutterSpeed(pSrcCamera->getShutterSpeed());
    pDstCamera->setISOSpeed(pSrcCamera->getISOSpeed());
    pDstCamera->setNearPlane(pSrcCamera->getNearPlane());
    pDstCamera->setFarPlane(pSrcCamera->getFarPlane());
}

void NeuralRadiosity::setConeParameters(bool train)
{
    // With cluster reuse enabled, ConeTrace is only reached by the training
    // batches, so it can stay specialized for T=128 even in Render/OnlineTrain
    // mode. Without it the render path still needs the cheaper T=32 variant,
    // unless the user explicitly asked for the T=128 reference.
    const bool useTrainConfig = train || mEnableRenderSpecTemporalReuse || mUseReferenceConeTrace;

    const uint32_t numSpecRays = useTrainConfig ? mNumSpecRaysTrain : mNumSpecRaysRender;
    const uint32_t numKMeansIters = useTrainConfig ? mNumKMeansItersTrain : mNumKMeansItersRender;

    if (mNumSpecRays != numSpecRays || mNumKMeansIters != numKMeansIters)
    {
        mNumSpecRays = numSpecRays;
        mNumKMeansIters = numKMeansIters;
        mpConeTrace = nullptr;
        mVarsChanged = true;
    }

    if (train) updateAdaptiveRHSState(0, true);
}

uint32_t NeuralRadiosity::getAdaptiveRHSStage(uint32_t completedSteps) const
{
    if (!mAdaptiveRHS || mTotalTrainSteps == 0) return 0;

    uint32_t stage = 0;
    for (uint32_t quarter = 1; quarter <= 3; ++quarter)
    {
        const uint32_t threshold = static_cast<uint32_t>(((uint64_t)mTotalTrainSteps * quarter + 3ull) / 4ull);
        if (completedSteps >= threshold) ++stage;
    }

    return stage;
}

void NeuralRadiosity::updateAdaptiveRHSState(uint32_t completedSteps, bool force)
{
    const uint32_t stage = getAdaptiveRHSStage(completedSteps);
    if (!force && stage == mAdaptiveRHSStage) return;

    mAdaptiveRHSStage = stage;

    const uint32_t targetNumRHS = mNumRHSInit << stage;
    const uint32_t targetBatchSize = std::max(1u, mBatchSizeInit >> stage);
    const bool rhsChanged = targetNumRHS != mNumRHS;
    const bool batchChanged = targetBatchSize != mBatchSize;

    mNumRHS = targetNumRHS;
    mBatchSize = targetBatchSize;

    if (mpTrainLHSBatch) mpTrainLHSBatch->size = mBatchSize;

    if (rhsChanged)
    {
        mpSampleRHS = nullptr;
        mpResolveRHS = nullptr;
    }

    if (rhsChanged || batchChanged)
    {
        mVarsChanged = true;
    }
}


void NeuralRadiosity::configureDiagnostics(uint32_t interval, uint32_t x, uint32_t y)
{
    mDiagnosticInterval = interval;
    mDiagnosticPixel = uint2(x, y);
    mpDiagnosticLHS.reset();
    mpDiagnosticRHS.reset();
    mLastDiagnostics = "{}";
}

std::string NeuralRadiosity::getMemoryBreakdown() const
{
    // Logical bytes of resident resources. Shared CUDA I/O is counted once;
    // allocator reservations and the CUDA context are measured at process level.
    using Json = nlohmann::json;
    auto batch = [](const std::shared_ptr<RayBatchBuffer>& b)
    {
        if (!b) return uint64_t(0);
        uint64_t bytes = 0;
        std::vector<const Buffer*> seen;
        for (const auto& buffer : {b->pos, b->dir, b->normal, b->albedo, b->roughness, b->vbuffer, b->color, b->emission,
            b->diffActive, b->diffIndex, b->diffInput, b->diffColor, b->specSrc, b->specActive, b->specIndex, b->specInput,
            b->specColor, b->counts})
        {
            if (!buffer || std::find(seen.begin(), seen.end(), buffer.get()) != seen.end()) continue;
            seen.push_back(buffer.get());
            // The render workspace already accounts for the RHS network input and output.
            if (b->ioLayout == RayBatchBuffer::IOLayout::DiffuseRHS && (buffer == b->diffInput || buffer == b->diffColor)) continue;
            bytes += buffer->getSize();
        }
        return bytes;
    };
    const auto bytes = [](const auto& r) -> uint64_t { return r ? r->getSize() : 0; };
    const auto textureBytes = [](const ref<Texture>& t) -> uint64_t { return t ? t->getTextureSizeInBytes() : 0; };
    uint64_t outputs = 0;
    for (const auto& channel : kOutputChannels)
        outputs += uint64_t(mFrameDim.x) * mFrameDim.y * getFormatBytesPerBlock(channel.format);
    return Json{{"graph_output_logical_bytes", outputs}, {"render_batch", batch(mpRenderBatch)}, {"train_lhs", batch(mpTrainLHSBatch)},
        {"train_rhs", batch(mpTrainRHSBatch)}, {"diagnostic_batches", batch(mpDiagnosticLHS) + batch(mpDiagnosticRHS)},
        {"render_io_row_capacity", mpRenderBatch ? mpRenderBatch->ioCapacity() : 0},
        {"render_shared_io", mpRenderBatch ? bytes(mpRenderBatch->specInput) + bytes(mpRenderBatch->specColor) : 0},
        {"cluster_banks", bytes(mpClusterHistory[0]) + bytes(mpClusterHistory[1])},
        {"lock_banks", bytes(mpClusterLockState[0]) + bytes(mpClusterLockState[1])},
        {"vcd_banks", bytes(mpVCDRecovery[0]) + bytes(mpVCDRecovery[1])},
        {"previous_active", bytes(mpPrevSpecActive)}, {"frequency", bytes(mpClusterFrequencyCounts)},
        {"previous_gbuffer", textureBytes(mpPrevPos) + textureBytes(mpPrevDir) + textureBytes(mpPrevNormal)},
        {"color_scratch", textureBytes(mpRenderTempColor) + textureBytes(mpPostFilterTempColor)},
        {"fixed_depths", bytes(mpClusterMotionDepths) + bytes(mpPreviousFixedDepths)},
        {"mirror_albedo", textureBytes(mpMirrorAlbedoHalf)},
        {"env_cubemap", textureBytes(mpPrefiltEnvCubemap)}, {"fixed_depth_scale", mFixedDepthScale}}.dump();
}

std::string NeuralRadiosity::getFarModeValidationStats()
{
    uint32_t counts[17] = {};
    if (mpFarValidationStats) mpDevice->getRenderContext()->readBuffer(mpFarValidationStats.get(), counts, 0, sizeof(counts));
    const uint32_t n = mpRenderBatch ? mpRenderBatch->specSize : 0u;
    return nlohmann::json({{"validated_pixels", counts[0]}, {"extra_samples", 32ull * counts[0]},
        {"specular_pixels", n}, {"budget_enabled", mEnableClusterRayBudget},
        {"regular_reserved", counts[1]}, {"validation_reserved", counts[2]},
        {"traced_rays", counts[3]}, {"ray_limit", uint64_t(n) + n / 2u + (mClusterVisibilityResetSamples ? n / 2u : 0u)},
        {"regular_denied", counts[4]}, {"validation_denied", counts[5]},
        {"fixed_direction_refits", counts[16]}, {"fixed_direction_bytes", (mpClusterMotionDepths ? mpClusterMotionDepths->getSize() : 0u) + (mpPreviousFixedDepths ? mpPreviousFixedDepths->getSize() : 0u)},
        {"global_history_compressions", 0}, {"bright_history_compressions", 0}, {"scheduled_compressions", 0}, {"visibility_resets", counts[6]}, {"deferred_resets", counts[7]},
        {"visibility_batch_pixels", counts[10]}, {"visibility_batch_reserved", counts[11]},
        {"visibility_batch_denied", counts[12]}, {"visibility_batch_rays", counts[14]},
        {"visibility_batch_limit", mClusterVisibilityResetSamples ? n / 2u : 0u},
        {"visibility_batch_pending_pixels", counts[15]},
        {"visibility_reset_samples", mClusterVisibilityResetSamples}}).dump();
}

void NeuralRadiosity::setDiagnosticRenderOptions(bool postFilter, bool temporalReuse, bool mirrorAlbedo, uint32_t rays, uint32_t kMeansIters)
{
    FALCOR_CHECK(mTrainingPaused, "Render ablations require a frozen network.");
    FALCOR_CHECK(!mDiagnosticHistoryFrozen, "Release the history pin before changing render-path settings.");
    FALCOR_CHECK(rays >= NCR_NUM_CLUSTERS && rays <= 1024 && kMeansIters > 0, "Invalid diagnostic cone sampling parameters.");
    if (mEnableRenderSpecTemporalReuse != temporalReuse) clearHistory();
    mEnablePostFilter = postFilter;
    mEnableRenderSpecTemporalReuse = temporalReuse;
    mEnableMirrorAlbedo = mirrorAlbedo;
    mUseReferenceConeTrace = false;
    mNumSpecRaysRender = rays;
    mNumKMeansItersRender = kMeansIters;
    setConeParameters(false);
    mVarsChanged = true;
}

std::vector<float> NeuralRadiosity::inferDiagnosticSpecInputs(const std::vector<uint8_t>& inputs)
{
    FALCOR_CHECK(mpRenderBatch && mpNRModel && mpRandomSmooth, "Render a frame before replaying inputs.");
    const uint32_t stride = mpRenderBatch->specInput->getStructSize();
    FALCOR_CHECK(!inputs.empty() && inputs.size() % stride == 0, "Invalid diagnostic input layout.");
    const size_t count = inputs.size() / stride;
    FALCOR_CHECK(count <= 16384, "Diagnostic replay is limited to 16384 rows.");
    auto* ctx = mpDevice->getRenderContext();
    ShaderVar reflection = mpRandomSmooth->getRootVar();
    RayBatchBuffer scratch(mpDevice, reflection, padUp(uint32_t(count), kModelBatchAlign), mNumClusters,
        "DiagnosticInputReplay", false, false, true);
    scratch.specSize = uint32_t(count);
    ctx->clearUAV(scratch.specInput->getUAV().get(), uint4(0));
    ctx->updateBuffer(scratch.specInput.get(), inputs.data(), 0, inputs.size());
    ctx->waitForFalcor(mpNRModel->stream(false));
    mpNRModel->inference({nullptr, nullptr, 0}, scratch.getSpecPtrs());
    ctx->waitForCuda(mpNRModel->stream(false));
    std::vector<float> result(count * scratch.specColor->getStructSize() / sizeof(float));
    ctx->readBuffer(scratch.specColor.get(), result.data(), 0, result.size() * sizeof(float));
    return result;
}

ref<Buffer> NeuralRadiosity::getDiagnosticSpecInput()
{
    if (!mpRenderBatch || mpRenderBatch->ioChunks == 1) return mpRenderBatch ? mpRenderBatch->specInput : nullptr;

    // Raw diagnostic readers index the entire frame and can retain the buffer
    // across frames. Materialize that view on demand using the last dispatch's
    // G-buffer and history bindings, without advancing either history or training.
    auto& batch = *mpRenderBatch;
    auto* ctx = mpDevice->getRenderContext();
    ctx->submit(true);
    mFullDiagnosticIO = true;
    batch.ioChunks = 1;
    batch.shareWorkspaceWithRHS(*mpTrainRHSBatch);
    if (batch.specSize) replayDiagnosticSpecRows(batch, 0, batch.specSize);
    return batch.specInput;
}

void NeuralRadiosity::replayDiagnosticSpecRows(RayBatchBuffer& output, uint32_t begin, uint32_t count)
{
    auto* ctx = mpDevice->getRenderContext();
    auto compact = mpCompactPass->getRootVar();
    compact["specInput"] = output.specInput;
    compact["diffInput"] = mpRenderBatch->diffInput;
    auto range = compact["gCompactPass"];
    range["specBegin"] = begin;
    range["specSize"] = count;
    range["diffSize"] = 0u;
    range["firstWindow"] = 0u;
    mpCompactPass->execute(ctx, uint3(mFrameDim, 1));

    auto spatial = mpClusterSpatialReuse->getRootVar();
    spatial["specInput"] = output.specInput;
    spatial["gClusterSpatialReuse"]["specBegin"] = begin;
    spatial["gClusterSpatialReuse"]["specSize"] = count;
    mpClusterSpatialReuse->execute(ctx, uint3(count, 1, 1));
    ctx->waitForFalcor(mpNRModel->stream(false));
    mpNRModel->inference({nullptr, nullptr, 0}, output.getSpecPtrs(count));
    ctx->waitForCuda(mpNRModel->stream(false));
}

std::string NeuralRadiosity::inspectRenderPixel(uint32_t x, uint32_t y)
{
    using Json = nlohmann::json;
    FALCOR_CHECK(mpRenderBatch && mpNRModel && x < mFrameDim.x && y < mFrameDim.y, "No rendered pixel at the requested coordinates.");
    auto* ctx = mpDevice->getRenderContext();
    const size_t pixel = size_t(y) * mFrameDim.x + x;
    uint32_t active = 0, index = 0;
    ctx->readBuffer(mpRenderBatch->specActive.get(), &active, pixel * sizeof(uint32_t), sizeof(uint32_t));
    Json result = {{"pixel", {x, y}}, {"frame", mFrameCount}, {"training_batches", mTrainingBatchCount}, {"spec_active", active}};
    if (!active) return result.dump();
    ctx->readBuffer(mpRenderBatch->specIndex.get(), &index, pixel * sizeof(uint32_t), sizeof(uint32_t));
    FALCOR_CHECK(index < mpRenderBatch->specSize, "Invalid compacted specular index in diagnostic readback.");
    // A single-pixel probe needs only one padded CUDA batch and keeps the
    // renderer's normal window size. Bulk diagnostic readers opt into full I/O.
    auto source = mpRenderBatch;
    uint32_t localRow = index;
    if (source->ioChunks != 1)
    {
        ShaderVar reflection = mpRandomSmooth->getRootVar();
        source = std::make_shared<RayBatchBuffer>(mpDevice, reflection, kModelBatchAlign, mNumClusters,
            "DiagnosticPixel", false, false, true);
        replayDiagnosticSpecRows(*source, index, 1);
        localRow = 0;
    }
    const uint32_t stride = source->specInput->getStructSize();
    std::vector<uint8_t> input(stride);
    ctx->readBuffer(source->specInput.get(), input.data(), size_t(localRow) * stride, stride);
    result["input_bytes"] = input;
    result["input_fp16"] = bool(NCR_USE_FP16);
    result["input_stride"] = stride;
    result["index"] = index;
    result["cone_rays"] = mNumSpecRays;
    result["cone_kmeans_iters"] = mNumKMeansIters;
    result["primary_encoding_dim"] = mModelConfig.nFeaturesPerLevel * mModelConfig.nLevels;
    result["cluster_encoding_dim"] = mModelConfig.nFeaturesPerLevelSpec * mNumClusters;
    result["cluster_count"] = mNumClusters;
    const auto bounds = mpScene->getSceneBounds();
    result["bounds_min"] = {bounds.minPoint.x, bounds.minPoint.y, bounds.minPoint.z};
    result["bounds_max"] = {bounds.maxPoint.x, bounds.maxPoint.y, bounds.maxPoint.z};
    const uint32_t outputStride = source->specColor->getStructSize();
    std::vector<float> prediction(outputStride / sizeof(float));
    ctx->readBuffer(source->specColor.get(), prediction.data(), size_t(localRow) * outputStride, outputStride);
    result["prediction"] = prediction;
    if (useClusterReuse() && mClusterHistoryValid)
    {
        const auto& history = mpClusterHistory[mClusterHistoryWriteIdx];
        std::vector<uint32_t> packed(history->getStructSize() / sizeof(uint32_t));
        ctx->readBuffer(history.get(), packed.data(), pixel * history->getStructSize(), history->getStructSize());
        uint32_t lock = 0;
        ctx->readBuffer(mpClusterLockState[mClusterHistoryWriteIdx].get(), &lock, pixel * sizeof(uint32_t), sizeof(uint32_t));
        result["packed_cluster_history"] = packed;
        result["packed_lock_state"] = lock;
        if (mpClusterFrequencyCounts)
        {
            uint32_t counts = 0;
            ctx->readBuffer(mpClusterFrequencyCounts.get(), &counts, pixel * sizeof(counts), sizeof(counts));
            result["frequency_counts"] = counts;
            result["frequency_frames"] = mClusterFrequencyFrames;
        }
    }
    return result.dump();
}

void NeuralRadiosity::runDiagnostics(RenderContext* ctx, const RenderData& renderData)
{
    using Json = nlohmann::json;
    constexpr uint32_t kProbeCount = 256;
    constexpr uint32_t kProbeSeed = 104729;
    if (!mpDiagnosticLHS) {
        if (mDiagnosticPixel.x >= mFrameDim.x || mDiagnosticPixel.y >= mFrameDim.y)
            throw std::runtime_error("Diagnostic pixel is outside the image");
        const size_t pixel = size_t(mDiagnosticPixel.y)*mFrameDim.x+mDiagnosticPixel.x;
        uint32_t active = 0;
        ctx->readBuffer(mpRenderBatch->specActive.get(), &active, pixel*sizeof(uint32_t), sizeof(uint32_t));
        if (!active) throw std::runtime_error("Diagnostic pixel is not a valid glossy surface");
        ShaderVar reflection = mpRandomSmooth->getRootVar();
        mpDiagnosticLHS = std::make_shared<RayBatchBuffer>(mpDevice, reflection, kProbeCount, mNumClusters, "DiagnosticLHS", true, true, true);
        mpDiagnosticRHS = std::make_shared<RayBatchBuffer>(mpDevice, reflection, kProbeCount*mNumRHS, mNumClusters, "DiagnosticRHS", true, true, false);
        Json metadata = {{"pixel",{mDiagnosticPixel.x,mDiagnosticPixel.y}}, {"copies",kProbeCount}, {"rhs_samples",kProbeCount*mNumRHS}, {"fixed_rng_seed",kProbeSeed}};
        auto copyPixel = [&](const std::string& channel, const ref<Buffer>& destination, size_t elementSize, bool floats) {
            const auto bytes = ctx->readTextureSubresource(renderData.getTexture(channel).get(), 0);
            const uint8_t* source = bytes.data()+pixel*elementSize;
            std::vector<uint8_t> repeated(kProbeCount*elementSize);
            for (size_t i=0;i<kProbeCount;++i) std::memcpy(repeated.data()+i*elementSize,source,elementSize);
            ctx->updateBuffer(destination.get(),repeated.data(),0,repeated.size());
            if (floats) {
                std::vector<float> value(elementSize/sizeof(float));
                std::memcpy(value.data(),source,elementSize);
                metadata[channel] = value;
            }
        };
        copyPixel(kOutputPos,mpDiagnosticLHS->pos,16,true);
        copyPixel(kOutputDir,mpDiagnosticLHS->dir,16,true);
        copyPixel(kOutputNormal,mpDiagnosticLHS->normal,16,true);
        copyPixel(kOutputAlbedo,mpDiagnosticLHS->albedo,16,true);
        copyPixel(kOutputRoughness,mpDiagnosticLHS->roughness,4,true);
        copyPixel(kOutputVBuffer,mpDiagnosticLHS->vbuffer,16,false);
        ctx->clearUAV(mpDiagnosticLHS->diffActive->getUAV().get(),uint4(0));
        ctx->clearUAV(mpDiagnosticLHS->specActive->getUAV().get(),uint4(1));
        ctx->clearUAV(mpDiagnosticLHS->diffInput->getUAV().get(),uint4(0));
        ctx->clearUAV(mpDiagnosticLHS->specInput->getUAV().get(),uint4(0));
        mProbeMetadata = metadata.dump();
    }
    // PrefixSum consumes the index buffer; restore it from the frozen active mask.
    ctx->copyResource(mpDiagnosticLHS->diffIndex.get(),mpDiagnosticLHS->diffActive.get());
    ctx->copyResource(mpDiagnosticLHS->specIndex.get(),mpDiagnosticLHS->specActive.get());
    sampleRHSForBatch(ctx, mpDiagnosticLHS, mpDiagnosticRHS, kProbeSeed);
    // Preserve the raw throughputs / finished radiance and direct term before resolve.
    auto rawColor = ctx->readBuffer<float4>(mpDiagnosticRHS->color.get());
    auto direct = ctx->readBuffer<float4>(mpDiagnosticRHS->emission.get());
    auto active = ctx->readBuffer<uint32_t>(mpDiagnosticRHS->diffActive.get());
    compactBatch(ctx,mpDiagnosticRHS);
    modelInferenceCUDA(ctx,mpDiagnosticRHS);
    resolveBatch(ctx,mpDiagnosticRHS);
    auto resolved = ctx->readBuffer<float4>(mpDiagnosticRHS->color.get());
    double directLum=0, terminalLum=0, bootstrapLum=0, sum=0, square=0;
    auto luminance=[](float4 v) { return .2126*double(v.x)+.7152*double(v.y)+.0722*double(v.z); };
    size_t nonfinite=0, bootstrapCount=0;
    for(size_t i=0;i<resolved.size();++i) {
        const double d=luminance(direct[i]), r=luminance(resolved[i]);
        if (!std::isfinite(d) || !std::isfinite(r)) { ++nonfinite; continue; }
        directLum+=d; sum+=r; square+=r*r;
        if(active[i]) { bootstrapLum+=r-d; ++bootstrapCount; }
        else terminalLum+=luminance(rawColor[i]);
    }
    const double n=double(resolved.size()), mean=sum/n;
    compactBatch(ctx,mpDiagnosticLHS);
    coneTraceBatch(ctx,mpDiagnosticLHS,renderData,kProbeSeed);
    ctx->waitForFalcor(mpNRModel->stream(false));
    readBatchCountsAfterSync(ctx,mpDiagnosticLHS);
    if (mpDiagnosticLHS->specSize != kProbeCount) throw std::runtime_error("Diagnostic probe count changed");
    const auto predictions=Json::parse(mpNRModel->probeDiagnostics(mpDiagnosticLHS->getSpecPtrs()));
    ctx->waitForCuda(mpNRModel->stream(false));
    Json result = {{"frame",mFrameCount+1},{"training_batches",mTrainingBatchCount}, {"heat",mTrainHeat},
        {"training_paused",mTrainingPaused},
        {"probe",Json::parse(mProbeMetadata)}, {"prediction",predictions},
        {"rhs",{{"mean",mean},{"std",std::sqrt(std::max(0.0,square/n-mean*mean))},
                {"direct",directLum/n},{"terminal",terminalLum/n},{"bootstrap",bootstrapLum/n},
                {"bootstrap_count",bootstrapCount},{"sample_count",resolved.size()},{"nonfinite",nonfinite}}}};
    if (!mTrainingPaused) {
        result["training"] = Json::parse(mpNRModel->trainingDiagnostics());
        result["training"]["sampled_spec_count"] = mpTrainLHSBatch->specSize;
        const auto positions = ctx->readBuffer<float4>(mpTrainLHSBatch->pos.get(),0,mBatchSize);
        const auto directions = ctx->readBuffer<float4>(mpTrainLHSBatch->dir.get(),0,mBatchSize);
        const auto normals = ctx->readBuffer<float4>(mpTrainLHSBatch->normal.get(),0,mBatchSize);
        const auto valid = ctx->readBuffer<uint32_t>(mpTrainLHSBatch->specActive.get(),0,mBatchSize);
        const Json metadata=Json::parse(mProbeMetadata);
        const float3 p(metadata["pos"][0].get<float>(),metadata["pos"][1].get<float>(),metadata["pos"][2].get<float>());
        const float3 d=normalize(float3(metadata["dir"][0].get<float>(),metadata["dir"][1].get<float>(),metadata["dir"][2].get<float>()));
        uint32_t near=0, aligned=0, invalidNormal=0, invalidDirection=0;
        Json firstInvalid=nullptr;
        Json invalidSamples=Json::array();
        const auto hits = ctx->readBuffer<uint4>(mpTrainLHSBatch->vbuffer.get(),0,mBatchSize);
        const auto hitDefines = mpScene->getHitInfo().getDefines();
        const uint32_t instanceBits = std::stoul(hitDefines.at("HIT_INFO_INSTANCE_ID_BITS"));
        const uint32_t primitiveBits = std::stoul(hitDefines.at("HIT_INFO_PRIMITIVE_INDEX_BITS"));
        const uint32_t typeBits = std::stoul(hitDefines.at("HIT_INFO_TYPE_BITS"));
        const bool shortHeader = instanceBits + primitiveBits + typeBits <= 32;
        const auto mask = [](uint32_t bits) { return uint32_t((uint64_t(1) << bits) - 1); };
        const auto viewProj = mpScene->getCamera()->getViewProjMatrixNoJitter();
        auto finite3=[](float4 v) { return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z); };
        for(uint32_t i=0;i<mBatchSize;++i) {
            if(!valid[i]) continue;
            const bool badN=!finite3(normals[i]), badD=!finite3(directions[i]);
            invalidNormal+=badN; invalidDirection+=badD;
            if ((badN || badD) && invalidSamples.size() < 256)
            {
                const auto hit = hits[i];
                const uint32_t instanceID = (shortHeader ? uint32_t(uint64_t(hit.x) >> primitiveBits) : hit.x) & mask(instanceBits);
                const uint32_t primitiveID = shortHeader ? hit.x & mask(primitiveBits) : hit.y;
                const float4 projected = mul(viewProj, float4(positions[i].x,positions[i].y,positions[i].z,1.f));
                Json sample = {{"position",{positions[i].x,positions[i].y,positions[i].z}},
                    {"raw_index",i},{"instance_id",instanceID},{"primitive_id",primitiveID},
                    {"invalid_normal",badN},{"invalid_direction",badD}};
                if (std::isfinite(projected.w) && projected.w > 0.f)
                    sample["pixel"] = {(projected.x/projected.w*.5f+.5f)*mFrameDim.x,
                        (.5f-projected.y/projected.w*.5f)*mFrameDim.y};
                if (instanceID < mpScene->getGeometryInstanceCount())
                {
                    const auto& instance = mpScene->getGeometryInstance(instanceID);
                    sample["geometry_id"] = instance.geometryID;
                    sample["material"] = mpScene->getMaterial(MaterialID{instance.materialID})->getName();
                    if (instance.getType() == GeometryType::TriangleMesh && mpScene->hasMesh(instance.geometryID))
                        sample["mesh"] = mpScene->getMeshName(instance.geometryID);
                }
                invalidSamples.push_back(sample);
            }
            if((badN || badD) && firstInvalid.is_null()) {
                uint32_t compact=0;
                uint4 hit;
                ctx->readBuffer(mpTrainLHSBatch->specIndex.get(),&compact,size_t(i)*sizeof(uint32_t),sizeof(uint32_t));
                ctx->readBuffer(mpTrainLHSBatch->vbuffer.get(),&hit,size_t(i)*sizeof(uint4),sizeof(uint4));
                firstInvalid={{"raw_index",i},{"compact_index",compact},
                    {"position",{positions[i].x,positions[i].y,positions[i].z}},
                    {"direction",{directions[i].x,directions[i].y,directions[i].z}},
                    {"normal",{normals[i].x,normals[i].y,normals[i].z}},
                    {"packed_hit",{hit.x,hit.y,hit.z,hit.w}}};
            }
        }
        result["training"]["source_attributes"]={{"invalid_normal_rows",invalidNormal},{"invalid_direction_rows",invalidDirection},{"first_invalid",firstInvalid},{"invalid_samples",invalidSamples}};
        for(uint32_t i=0;i<mBatchSize;++i) {
            if(!valid[i] || length(float3(positions[i].x,positions[i].y,positions[i].z)-p)>.25f) continue;
            ++near;
            aligned += dot(normalize(float3(directions[i].x,directions[i].y,directions[i].z)),d)>=.95f;
        }
        result["training"]["near_probe"]={{"radius",.25},{"direction_cos",.95},{"position_count",near},{"position_and_direction_count",aligned}};
    }
    mLastDiagnostics = result.dump();
}
