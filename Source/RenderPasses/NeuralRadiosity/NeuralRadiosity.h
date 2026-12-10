/***************************************************************************
 # Copyright (c) 2015-23, NVIDIA CORPORATION. All rights reserved.
 #
 # Redistribution and use in source and binary forms, with or without
 # modification, are permitted provided that the following conditions
 # are met:
 #  * Redistributions of source code must retain the above copyright
 #    notice, this list of conditions and the following disclaimer.
 #  * Redistributions in binary form must reproduce the above copyright
 #    notice, this list of conditions and the following disclaimer in the
 #    documentation and/or other materials provided with the distribution.
 #  * Neither the name of NVIDIA CORPORATION nor the names of its
 #    contributors may be used to endorse or promote products derived
 #    from this software without specific prior written permission.
 #
 # THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS "AS IS" AND ANY
 # EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 # IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR
 # PURPOSE ARE DISCLAIMED.  IN NO EVENT SHALL THE COPYRIGHT OWNER OR
 # CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL,
 # EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO,
 # PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR
 # PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY
 # OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
 # (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
 # OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 **************************************************************************/
#pragma once
#include "Falcor.h"
#include "RenderGraph/RenderPass.h"
#include "RenderGraph/RenderPassHelpers.h"
#include "Rendering/Lights/EmissiveUniformSampler.h"
#include "Utils/CudaUtils.h"
#include "Utils/Algorithm/PrefixSum.h"
#include "Model/Model.h"
#include "NCRConfig.h"
#include "DiffuseCache.h"

#include <filesystem>
#include <memory>

using namespace Falcor;

struct RayBatchBuffer
{
    ref<Device> pDevice;
    ShaderVar var;
    uint32_t size = 0;
    /// Compacted counts on the CPU. Only valid after readCounts(), which needs the
    /// GPU to have finished the compaction (the CUDA interop sync guarantees that).
    uint32_t diffSize = 0;
    uint32_t specSize = 0;
    uint32_t numClusters = 0;
    std::string name;
    /// G-buffer (pos/dir/normal/albedo/roughness/vbuffer/color/emission).
    bool needAll = true;
    /// Compacted diffuse network I/O.
    bool needDiff = true;
    /// Compacted specular network I/O and specSrc (G-Buffer is gathered on demand).
    bool needSpec = true;
    /// Render windows pack specular rows first, followed by aligned diffuse
    /// rows. Vulkan takes the stride from each shader binding.
    enum class IOLayout { Independent, RenderWindow, DiffuseRHS };
    IOLayout ioLayout;
    uint32_t diffStride = 0;
    uint32_t ioChunks = 1;
    uint32_t ioCapacity() const { return 1 + (size - 1) / ioChunks; }

    /// G-buffer
    ref<Buffer> pos;
    ref<Buffer> dir;
    ref<Buffer> normal;
    ref<Buffer> albedo;
    ref<Buffer> roughness;
    ref<Buffer> vbuffer;
    ref<Buffer> color;
    ref<Buffer> emission;           // NEE color
    /// Diffuse buffer
    ref<Buffer> diffActive;         // Compaction Input
    ref<Buffer> diffIndex;          // Compaction Output
    ref<Buffer> diffInput;          // Diffuse input for neural network
    ref<Buffer> diffColor;
    /// Specular buffer
    /// Render: y * width + x. Train: pre-compact raw sample index.
    ref<Buffer> specSrc;
    ref<Buffer> specActive;       // Compaction Input
    ref<Buffer> specIndex;        // Compaction Output
    ref<Buffer> specInput;        // Specular input for neural network
    ref<Buffer> specColor;
    /// Compacted counts: [0] diffuse, [1] specular. Written by PrefixSum on the GPU.
    ref<Buffer> counts;
    /// Host-visible copy of `counts`, filled by a copy recorded after compaction.
    ref<Buffer> countsReadback;

    RayBatchBuffer(
        ref<Device> pDevice,
        ShaderVar& var,
        uint32_t size,
        uint32_t numClusters,
        const std::string& name,
        bool needAll = true,
        bool needDiff = true,
        bool needSpec = true,
        IOLayout ioLayout = IOLayout::Independent,
        uint32_t ioChunks = 1
    )
        : pDevice(pDevice)
        , var(var)
        , size(size)
        , numClusters(numClusters)
        , name(name)
        , needAll(needAll)
        , needDiff(needDiff)
        , needSpec(needSpec)
        , ioLayout(ioLayout)
        , ioChunks(ioChunks)
    {
        initBuffers();
    }

    void resize(uint32_t newSize, uint32_t newNumClusters)
    {
        uint32_t oldSize = size;
        uint32_t oldNumClusters = numClusters;

        size = newSize;
        numClusters = newNumClusters;

        if (size > oldSize || (numClusters * size) > (oldNumClusters * oldSize))
        {
            // Recreate buffers if the new size exceeds the old size
            initBuffers();
        }
    }

    void initBuffers()
    {
        // Only the four CUDA I/O buffers need exportable memory. Everything else
        // stays on the Vulkan heap so it can be suballocated.
        const auto kBind = ResourceBindFlags::ShaderResource | ResourceBindFlags::UnorderedAccess;
        const auto kBindCuda = kBind | ResourceBindFlags::Shared;

        if (needAll)
        {
            pos = pDevice->createStructuredBuffer(var["allPos"], size, kBind, MemoryType::DeviceLocal, nullptr, false);
            dir = pDevice->createStructuredBuffer(var["allDir"], size, kBind, MemoryType::DeviceLocal, nullptr, false);
            normal = pDevice->createStructuredBuffer(var["allNormal"], size, kBind, MemoryType::DeviceLocal, nullptr, false);
            albedo = pDevice->createStructuredBuffer(var["allAlbedo"], size, kBind, MemoryType::DeviceLocal, nullptr, false);
            roughness = pDevice->createStructuredBuffer(var["allRoughness"], size, kBind, MemoryType::DeviceLocal, nullptr, false);
            vbuffer = pDevice->createStructuredBuffer(var["allVBuffer"], size, kBind, MemoryType::DeviceLocal, nullptr, false);
            color = pDevice->createStructuredBuffer(var["allColor"], size, kBind, MemoryType::DeviceLocal, nullptr, false);
            emission = pDevice->createStructuredBuffer(var["allEmission"], size, kBind, MemoryType::DeviceLocal, nullptr, false);
        }

        if (needDiff)
        {
            diffActive = pDevice->createStructuredBuffer(var["diffActive"], size, kBind, MemoryType::DeviceLocal, nullptr, false);
            diffIndex = pDevice->createStructuredBuffer(var["diffIndex"], size, kBind, MemoryType::DeviceLocal, nullptr, false);
            if (ioLayout == IOLayout::Independent)
            {
                diffInput = pDevice->createStructuredBuffer(var["diffInput"], size, kBindCuda, MemoryType::DeviceLocal, nullptr, false);
                diffColor = pDevice->createStructuredBuffer(var["diffColor"], size, kBindCuda, MemoryType::DeviceLocal, nullptr, false);
            }
        }

        if (needSpec)
        {
            specSrc = pDevice->createStructuredBuffer(var["specSrc"], size, kBind, MemoryType::DeviceLocal, nullptr, false);
            specActive = pDevice->createStructuredBuffer(var["specActive"], size, kBind, MemoryType::DeviceLocal, nullptr, false);
            specIndex = pDevice->createStructuredBuffer(var["specIndex"], size, kBind, MemoryType::DeviceLocal, nullptr, false);
            if (ioLayout == IOLayout::Independent)
            {
                specInput = pDevice->createStructuredBuffer(var["specInput"], size, kBindCuda, MemoryType::DeviceLocal, nullptr, false);
                specColor = pDevice->createStructuredBuffer(var["specColor"], size, kBindCuda, MemoryType::DeviceLocal, nullptr, false);
            }
        }

        counts = pDevice->createBuffer(2 * sizeof(uint32_t), kBind, MemoryType::DeviceLocal, nullptr);
        countsReadback = pDevice->createBuffer(2 * sizeof(uint32_t), ResourceBindFlags::None, MemoryType::ReadBack, nullptr);
    }

    void shareWorkspaceWithRHS(RayBatchBuffer& rhs)
    {
        const auto kBindCuda = ResourceBindFlags::ShaderResource | ResourceBindFlags::UnorderedAccess | ResourceBindFlags::Shared;
        // Both networks pad to a CUDA batch boundary. The diffuse input also
        // starts at a whole diffuse row after the padded specular inputs.
        FALCOR_CHECK(ioLayout == IOLayout::RenderWindow && rhs.ioLayout == IOLayout::DiffuseRHS && !rhs.needSpec,
            "Only the diffuse-only RHS batch can borrow the render workspace.");
        const uint32_t rhsRows = padUp(rhs.size, kModelBatchAlign);
        const uint32_t outputRows = std::max(ioCapacity() + 2 * kModelBatchAlign, rhsRows);
        diffStride = (uint32_t)var["diffInput"].getType()->unwrapArray()->asResourceType()->getStructType()->getSlangTypeLayout()->getStride();
        const uint32_t specStride = (uint32_t)var["specInput"].getType()->unwrapArray()->asResourceType()->getStructType()->getSlangTypeLayout()->getStride();
        FALCOR_CHECK(diffStride <= specStride, "Diffuse rows exceed the shared input stride.");
        const uint32_t rhsInputRows = uint32_t((uint64_t(rhsRows) * diffStride + specStride - 1) / specStride);
        const uint32_t inputRows = std::max(ioCapacity() + 2 * kModelBatchAlign + 1, rhsInputRows);
        if (!specInput || specInput->getElementCount() < inputRows)
            specInput = pDevice->createStructuredBuffer(var["specInput"], inputRows, kBindCuda, MemoryType::DeviceLocal, nullptr, false);
        if (!specColor || specColor->getElementCount() < outputRows)
            specColor = pDevice->createStructuredBuffer(var["specColor"], outputRows, kBindCuda, MemoryType::DeviceLocal, nullptr, false);
        rhs.diffInput = specInput;
        rhs.diffColor = specColor;
        rhs.diffStride = diffStride;
        diffInput = specInput;
        diffColor = specColor;
    }

    /// Load diffSize/specSize from countsReadback. The caller must make sure the GPU
    /// has executed the copy into countsReadback, otherwise the values are stale.
    void readCounts()
    {
        const uint32_t* pCounts = static_cast<const uint32_t*>(countsReadback->map());
        diffSize = needDiff ? pCounts[0] : 0;
        specSize = needSpec ? pCounts[1] : 0;
        countsReadback->unmap();
    }

    /// First diffuse output in a window, measured in NetworkOutput rows.
    uint32_t diffOutputOffset(uint32_t specRows) const { return ioLayout == IOLayout::RenderWindow ? padUp(specRows, kModelBatchAlign) : 0; }

    /// First diffuse row in the shared input buffer (DiffNetInput rows): the end of
    /// the padded specular rows, rounded up to a whole diffuse row.
    uint32_t diffInputOffset(uint32_t specRows) const
    {
        if (ioLayout != IOLayout::RenderWindow)
            return 0;
        const uint64_t specBytes = uint64_t(diffOutputOffset(specRows)) * specInput->getStructSize();
        // Not named diffStride: MSVC (C4458, /WX) rejects a local hiding the member.
        const uint32_t rowStride = diffInputStride();
        return uint32_t((specBytes + rowStride - 1) / rowStride);
    }

    /// Bytes per DiffNetInput row. With sharedIO the buffer was created for
    /// SpecNetInput, so this stride is taken from the shader reflection.
    uint32_t diffInputStride() const { return ioLayout != IOLayout::Independent ? diffStride : diffInput->getStructSize(); }

    ModelIOPtrs getDiffPtrs() { return getDiffPtrs(diffSize, specSize); }

    ModelIOPtrs getDiffPtrs(uint32_t diffRows, uint32_t specRows)
    {
        if (!needDiff || !diffInput || !diffColor)
            return { nullptr, nullptr, 0 };
        uint8_t* input = (uint8_t*) diffInput->getCudaMemory()->getMappedData();
        float* output = (float*) diffColor->getCudaMemory()->getMappedData();
        if (ioLayout == IOLayout::RenderWindow)
        {
            input += uint64_t(diffInputOffset(specRows)) * diffInputStride();
            output += uint64_t(diffOutputOffset(specRows)) * (diffColor->getStructSize() / sizeof(float));
        }
        return { (precision_t*) input, output, diffRows };
    }

    ModelIOPtrs getSpecPtrs() { return getSpecPtrs(specSize); }

    ModelIOPtrs getSpecPtrs(uint32_t specRows)
    {
        if (!needSpec || !specInput || !specColor)
            return { nullptr, nullptr, 0 };
        return {
            (precision_t*) specInput->getCudaMemory()->getMappedData(),
            (float*) specColor->getCudaMemory()->getMappedData(),
            specRows
        };
    }
};

enum class RenderMode
{
    Idle,
    Render,
    Train,
    OnlineTrain
};

FALCOR_ENUM_INFO(
    RenderMode,
    {
        {RenderMode::Idle, "Idle"},
        {RenderMode::Render, "Render"},
        {RenderMode::Train, "Train"},
        {RenderMode::OnlineTrain, "Online Train"}
    }
);
FALCOR_ENUM_REGISTER(RenderMode);

class NeuralRadiosity : public RenderPass
{
public:
    FALCOR_PLUGIN_CLASS(NeuralRadiosity, "NeuralRadiosity", "Neural Radiosity Render Pass. (S. Hadadan, ToG 2021)");

    static ref<NeuralRadiosity> create(ref<Device> pDevice, const Properties& props)
    {
        return make_ref<NeuralRadiosity>(pDevice, props);
    }

    NeuralRadiosity(ref<Device> pDevice, const Properties& props);

    virtual Properties getProperties() const override;
    virtual RenderPassReflection reflect(const CompileData& compileData) override;
    virtual void compile(RenderContext* pRenderContext, const CompileData& compileData) override {}
    virtual void execute(RenderContext* pRenderContext, const RenderData& renderData) override;
    virtual void renderUI(Gui::Widgets& widget) override;
    virtual void setScene(RenderContext* pRenderContext, const ref<Scene>& pScene) override;
    virtual void onSceneUpdates(RenderContext* pRenderContext, IScene::UpdateFlags sceneUpdates) override;
    virtual bool onMouseEvent(const MouseEvent& mouseEvent) override { return false; }
    virtual bool onKeyEvent(const KeyboardEvent& keyEvent) override { return false; }

    /// Drop the render-path cluster history (same as the "Clear History" button). Scriptable.
    void clearHistory()
    {
        mDiagnosticHistoryFrozen = false;
        clearRenderTemporalHistory(mpDevice->getRenderContext());
    }
    /// Current training-schedule heat (0 = cold/settled, 1 = hot/adapting).
    float getTrainHeat() const { return mTrainHeat; }

    /// Script controls for camera-motion experiments. Pausing preserves the model,
    /// optimizer, EMA and schedule; scene update flags accumulate until resumed.
    bool getTrainingPaused() const { return mTrainingPaused; }
    void setTrainingPaused(bool paused)
    {
        if (!paused && mDiagnosticHistoryFrozen) clearHistory();
        mTrainingPaused = paused;
    }
    void requestCameraTrainingHeat() { mPendingSceneUpdates |= IScene::UpdateFlags::CameraMoved; }
    uint64_t getTrainingBatchCount() const { return mTrainingBatchCount; }
    // Last submitted LHS batch; stale while training is paused.
    uint32_t getTrainDiffuseCount() const { return mpTrainLHSBatch ? mpTrainLHSBatch->diffSize : 0; }
    uint32_t getTrainSpecularCount() const { return mpTrainLHSBatch ? mpTrainLHSBatch->specSize : 0; }
    void configureDiagnostics(uint32_t interval, uint32_t x, uint32_t y);
    const std::string& getDiagnostics() const { return mLastDiagnostics; }

    /// Explicit, synchronous readback of one glossy pixel; no work during normal rendering.
    std::string getMemoryBreakdown() const;
    ref<Buffer> getDiagnosticFixedDepthBuffer() const { return mpClusterMotionDepths; }
    ref<Buffer> getDiagnosticFixedLockBuffer() const { return mpClusterLockState[mClusterHistoryWriteIdx]; }
    bool getClusterFixedDirections() const { return mClusterFixedDirections; }
    bool getCompactFixedDepths() const { return mCompactFixedDepths; }
    void setCompactFixedDepths(bool enabled);
    void setClusterFixedDirections(bool enabled);
    bool getMirrorAlbedoHalfRes() const { return mMirrorAlbedoHalfRes; }
    void setMirrorAlbedoHalfRes(bool enabled)
    {
        mMirrorAlbedoHalfRes = enabled;
        mVarsChanged = true;
    }
    void setReflectionParallax(bool enabled)
    {
        if (mReflectionParallax != enabled) clearHistory();
        mReflectionParallax = enabled;
    }
    void setSmoothFixedTakeover(bool enabled)
    {
        if (mSmoothFixedTakeover != enabled) clearHistory();
        mSmoothFixedTakeover = enabled;
    }
    std::string getClusterMode() const;
    void setClusterMode(const std::string& name);
    void setClusterTrackingMode(bool standalone, bool reprojection);
    std::string inspectRenderPixel(uint32_t x, uint32_t y);
    // Explicit readback/replay diagnostics; never used by normal execution.
    ref<Buffer> getDiagnosticSpecInput();
    ref<Buffer> getDiagnosticSpecIndex() const { return mpRenderBatch ? mpRenderBatch->specIndex : nullptr; }
    ref<Buffer> getDiagnosticSpecActive() const { return mpRenderBatch ? mpRenderBatch->specActive : nullptr; }
    ref<Buffer> getDiagnosticClusterHistory() const { return mClusterHistoryValid ? mpClusterHistory[mClusterHistoryWriteIdx] : nullptr; }
    std::vector<float> inferDiagnosticSpecInputs(const std::vector<uint8_t>& inputs);
    void setBrightReflectionRecovery(bool enabled) { mBrightReflectionRecovery = enabled; }
    void setDiagnosticForceShortHistory(bool enabled) { mDiagnosticForceShortHistory = enabled; }
    /// Render-only weight correction toggle for paired camera-motion diagnostics.
    void setDiagnosticMotionFarWeights(bool enabled) { mLimitMotionFarWeight = enabled; }
    /// Frozen-model ablations. Changes render settings only; never recreates or trains the model.
    void setDiagnosticRenderOptions(bool postFilter, bool temporalReuse, bool mirrorAlbedo, uint32_t rays, uint32_t kMeansIters);
    void setDiagnosticSpatialReuse(bool enabled)
    {
        FALCOR_CHECK(mTrainingPaused, "Render ablations require a frozen network.");
        mEnableClusterSpatialReuse = enabled;
    }
    /// Reproduce the pre-fix spatial policy for controlled comparisons only.
    void setDiagnosticSpatialReuseLegacy(bool enabled)
    {
        FALCOR_CHECK(mTrainingPaused, "Render ablations require a frozen network.");
        mDiagnosticSpatialReuseLegacy = enabled;
    }
    /// Frozen-model RNG ablation. Zero preserves the production random streams.
    /// Reset the render clocks/history so paired runs start at the same phase.
    void setDiagnosticSamplingPeriod(uint32_t period, uint32_t firstFrame)
    {
        FALCOR_CHECK(mTrainingPaused, "Sampling ablations require a frozen network.");
        FALCOR_CHECK(!mDiagnosticHistoryFrozen, "Release the history pin first.");
        FALCOR_CHECK(period == 0u || period == 32u, "Supported diagnostic periods: 0 and 32.");
        clearHistory();
        mDiagnosticSamplingPeriod = period;
        mFrameCount = firstFrame;
        mClusterVisibilityFrame = firstFrame;
        mClusterFrequencyFrames = 0;
        mClusterGeometryMoved = false;
        mClusterGeometryMovedPreviousFrame = false;
    }
    uint32_t getVisibilityResetSamples() const { return mClusterVisibilityResetSamples; }
    void setVisibilityResetSamples(uint32_t samples)
    {
        FALCOR_CHECK(samples <= 32, "Visibility reset samples must be 0..32 (0 disables the extra batch).");
        mClusterVisibilityResetSamples = samples;
    }
    void setDiagnosticFarModeValidation(bool enabled)
    {
        FALCOR_CHECK(mTrainingPaused, "Render ablations require a frozen network.");
        mEnableFarModeValidation = enabled;
    }
    /// Legacy tracing is available only for frozen-model comparisons.
    void setDiagnosticClusterRayBudget(bool enabled)
    {
        FALCOR_CHECK(mTrainingPaused, "Render ablations require a frozen network.");
        FALCOR_CHECK(!mDiagnosticHistoryFrozen, "Release the history pin before changing tracing.");
        if (mEnableClusterRayBudget != enabled) clearHistory();
        mEnableClusterRayBudget = enabled;
    }
    /// Compare fixed-camera rebuild sampling with identical frozen weights.
    void setDiagnosticGradualFrequencyUpdate(bool enabled) { mGradualFrequencyUpdate = enabled; }
    void setDiagnosticFrequencyCheck(bool enabled) { mCheckClusterFrequency = enabled; }
    void setDiagnosticFastRebuild(bool enabled)
    {
        FALCOR_CHECK(mTrainingPaused, "Render ablations require a frozen network.");
        FALCOR_CHECK(!mDiagnosticHistoryFrozen, "Release the history pin before changing tracing.");
        if (mEnableClusterFastRebuild != enabled) clearHistory();
        mEnableClusterFastRebuild = enabled;
    }
    void setDiagnosticMergeCountConservation(bool enabled)
    {
        FALCOR_CHECK(mTrainingPaused, "Render ablations require a frozen network.");
        FALCOR_CHECK(!mDiagnosticHistoryFrozen, "Release the history pin before changing tracing.");
        if (mConserveClusterMergeCounts != enabled) clearHistory();
        mConserveClusterMergeCounts = enabled;
    }
    std::string getFarModeValidationStats();
    /// Re-run only post processing on the last immutable resolve output for exact A/B tests.
    void reapplyDiagnosticPostFilter(bool isolatedHighlight);
    void setDiagnosticEagerFrequencySurvey(bool enabled)
    {
        FALCOR_CHECK(mTrainingPaused, "Frequency-survey comparisons require a frozen network.");
        FALCOR_CHECK(!mDiagnosticHistoryFrozen, "Release the history pin before changing the survey.");
        if (mDiagnosticEagerFrequencySurvey != enabled) clearHistory();
        mDiagnosticEagerFrequencySurvey = enabled;
    }
    void setDiagnosticVCDImmediateUnlock(bool enabled)
    {
        FALCOR_CHECK(mTrainingPaused, "VCD comparisons require a frozen network.");
        FALCOR_CHECK(!mDiagnosticHistoryFrozen, "Release the history pin before changing VCD.");
        if (mDiagnosticVCDImmediateUnlock != enabled) clearHistory();
        mDiagnosticVCDImmediateUnlock = enabled;
    }
    void setVCDAction(uint32_t action)
    {
        FALCOR_CHECK(action >= NCR_VCD_CLEAR && action <= NCR_VCD_ADJUST_THRESHOLDS, "VCD action must be 1..4.");
        mVCDAdjustThresholds = action == NCR_VCD_ADJUST_THRESHOLDS;
        mVCDShorten = action == NCR_VCD_SHORTEN;
        mVCDUnlock = action == NCR_VCD_UNLOCK;
        mVCDClear = action == NCR_VCD_CLEAR;
    }
    void setVCDRecovery(bool enabled, float threshold, float unlockRate, uint32_t frames)
    {
        FALCOR_CHECK(threshold >= 0.05f && threshold <= 8.f, "VCD recovery gate must be 0.05..8.");
        FALCOR_CHECK(unlockRate >= 0.01f && unlockRate <= 1.f, "VCD recovery unlock rate must be 0.01..1.");
        FALCOR_CHECK(frames >= 1u && frames <= 1024u, "VCD recovery frames must be 1..1024.");
        setVCDAction(enabled ? NCR_VCD_ADJUST_THRESHOLDS : NCR_VCD_CLEAR);
        mVCDRecoveryThreshold = threshold;
        mVCDRecoveryUnlockRate = unlockRate;
        mVCDRecoveryFrames = frames;
        clearHistory();
    }
    ref<Buffer> getDiagnosticVCDRecovery() const { return mpVCDRecovery[mClusterHistoryWriteIdx]; }
    uint32_t getPostFilterRadius() const { return mPostFilterRadius; }
    void setPostFilterRadius(uint32_t radius)
    {
        FALCOR_CHECK(radius >= 1u && radius <= 7u, "Post filter radius must be 1..7.");
        mPostFilterRadius = radius;
    }
    bool getPostFilterColorWeight() const { return mPostFilterColorWeight; }
    void setPostFilterColorWeight(bool enabled) { mPostFilterColorWeight = enabled; }
    float getPostFilterStrength() const { return mPostFilterStrength; }
    void setPostFilterStrength(float strength)
    {
        FALCOR_CHECK(strength >= 1.f && strength <= 16.f, "Post filter strength must be 1..16.");
        mPostFilterStrength = strength;
    }
    /// 0=off, 1=before bilateral, 2=after bilateral, 3=after FXAA (default).
    void reapplyDiagnosticPostFilterPlacement(uint32_t placement, float minExcess = 0.1f, bool requireQuietRing = false);
    ref<Texture> getDiagnosticPostFilterInput() const { return mpRenderTempColor; }
    /// Pin the current cluster buffers for a fixed-camera spatial ablation.
    /// Releasing the pin clears history because the repeated-ray epoch advanced.
    void setDiagnosticHistoryFrozen(bool frozen)
    {
        FALCOR_CHECK(mTrainingPaused, "History ablations require a frozen network.");
        FALCOR_CHECK(!frozen || mClusterHistoryValid, "No cluster history to freeze.");
        if (mDiagnosticHistoryFrozen && !frozen) clearHistory();
        mDiagnosticHistoryFrozen = frozen;
    }


private:
    void render(RenderContext* pRenderContext, const RenderData& renderData, bool pendingUpdate);
    void train(RenderContext* pRenderContext, const RenderData& renderData, bool deferUpdate);
    // Screen rendering passes
    void replayDiagnosticSpecRows(RayBatchBuffer& output, uint32_t begin, uint32_t count);
    void prepareRenderCounts(RenderContext* pRenderContext, const RenderData& renderData);
    void firstSmoothPass(RenderContext* pRenderContext, const RenderData& renderData);
    struct RenderIOWindow
    {
        uint32_t specBegin, specCount, diffBegin, diffCount;
        bool first() const { return specBegin == 0 && diffBegin == 0; }
    };
    void compactPass(RenderContext* pRenderContext, const RenderData& renderData, const RenderIOWindow& window);
    void resolvePass(RenderContext* pRenderContext, const RenderData& renderData, const RenderIOWindow& window);
    void postFilterPass(RenderContext* pRenderContext, const RenderData& renderData);
    void dispatchPostFilters(RenderContext* pRenderContext, bool isolatedHighlight, uint32_t placement = 3, float minExcess = 0.1f, bool requireQuietRing = false);
    // Ray-batch rendering passes
    void randomSmooth(RenderContext* pRenderContext, std::shared_ptr<RayBatchBuffer> pRayBatch);
    void sampleRHS(RenderContext* pRenderContext);
    void sampleRHSForBatch(RenderContext* pRenderContext, const std::shared_ptr<RayBatchBuffer>& lhs,
        const std::shared_ptr<RayBatchBuffer>& rhs, uint32_t sampleFrame);
    void runDiagnostics(RenderContext* pRenderContext, const RenderData& renderData);
    void resolveRHS(RenderContext* pRenderContext);
    void compactBatch(RenderContext* pRenderContext, std::shared_ptr<RayBatchBuffer> pRayBatch);
    // Batch counts stay on the GPU until the next full sync.
    void computeBatchCounts(RenderContext* pRenderContext, std::shared_ptr<RayBatchBuffer> pRayBatch, uint32_t elementCount);
    void stageBatchCounts(RenderContext* pRenderContext, std::shared_ptr<RayBatchBuffer> pRayBatch);
    void readBatchCountsAfterSync(RenderContext* pRenderContext, std::shared_ptr<RayBatchBuffer> pRayBatch);
    void resolveBatch(RenderContext* pRenderContext, std::shared_ptr<RayBatchBuffer> pRayBatch);
    // Common rendering passes
    void coneTraceBatch(RenderContext* pRenderContext, std::shared_ptr<RayBatchBuffer> pRayBatch, const RenderData& renderData, uint32_t sampleFrame = UINT32_MAX);
    void specPrimaryPass(RenderContext* pRenderContext, std::shared_ptr<RayBatchBuffer> pRayBatch, const RenderData& renderData);
    /// What the OpenHarmony port replays on the phone (BakeExport.cpp). With the environment variable
    /// NCR_BAKE_DIR set, one frame is recorded as it executes: bakeBegin() starts the recording,
    /// executePass() runs a compute pass and records the call with its bindings, bakeHost() records a
    /// step done on the CPU or in CUDA, bakeExport() writes the resources. Without the variable these
    /// only run the pass.
    void bakeBegin();
    void executePass(RenderContext* pRenderContext, const ref<ComputePass>& pPass, const char* name, const uint3& dims);
    /// A pass this frame had nothing to do for (no specular pixel yet): the bake still needs its
    /// shader and bindings, since later frames of the replay run it. Recorded with zero items.
    void bakeSkippedPass(const ref<ComputePass>& pPass, const char* name);
    /// Records a draw of the scene with a raster program, its bindings and its render targets.
    /// `depthFunc`: "less" or "equal"; `depthClear`: the draw starts from a cleared depth buffer (otherwise
    /// from the one the draw before it left). `pOpaqueProgram`: the same program with a fragment stage
    /// for geometry that needs no alpha test, which the runtime draws first with it.
    void bakeDraw(
        const ref<Program>& pProgram,
        const ref<ProgramVars>& pVars,
        const char* name,
        const std::vector<ref<Texture>>& targets,
        const std::vector<float4>& clears,
        const char* depthFunc,
        bool depthWrite,
        bool depthClear,
        const ref<Program>& pOpaqueProgram = nullptr,
        const ref<ProgramVars>& pOpaqueVars = nullptr
    );
    void bakeHost(const std::string& step);
    bool bakeRecording() const;   // this frame is being recorded
    void bakeExport(RenderContext* pRenderContext);
    const char* batchRole(const RayBatchBuffer* pBatch) const;
    /// Animated scenes (NCR_BAKE_TRACK_RATE): every frame after the baked one adds a sample to the
    /// bake's track, the scene's data over one loop of its animation.
    void bakeTrack(RenderContext* pRenderContext);
    void modelInferenceCUDA(RenderContext* pRenderContext, std::shared_ptr<RayBatchBuffer> pRayBatch);
    void modelTrainCUDA(RenderContext* pRenderContext, std::shared_ptr<RayBatchBuffer> pRayBatch);
    // Spatiotemporal cluster reuse (render path only)
    void clusterReuse(RenderContext* pRenderContext, const RenderData& renderData);
    void clusterReprojectPass(RenderContext* pRenderContext, const RenderData& renderData);
    void coneTraceScreenPass(RenderContext* pRenderContext, const RenderData& renderData);
    void mirrorAlbedoHalfPass(RenderContext* pRenderContext, const RenderData& renderData);
    void clusterSpatialReusePass(RenderContext* pRenderContext, const RenderData& renderData, const RenderIOWindow& window);
    void savePrevGBuffer(RenderContext* pRenderContext, const RenderData& renderData);
    bool useClusterReuse() const;

    void updateFrameDim(const uint2 frameDim);
    void updatePrograms(RenderContext* pRenderContext, const RenderData& renderData);
    void prepareResources(RenderContext* pRenderContext, const RenderData& renderData);
    bool prepareLighting(RenderContext* pRenderContext);
    void preparePrefiltEnvCubemap(RenderContext* pRenderContext);
    void clearRenderTemporalHistory(RenderContext* pRenderContext);
    void resetTrainSchedule();
    void updateTrainSchedule();
    void logTrainSchedule(uint32_t events, bool heatRaised, float lr, float emaDecay);
    void bindScreenData(ShaderVar& var, const RenderData& renderData, const std::string &name);
    void bindPrefiltEnv(ShaderVar& var);
    void bindRayBatchData(ShaderVar& var, std::shared_ptr<RayBatchBuffer> pRayBatch, const std::string &name);
    DefineList getShaderDefines(const RenderData& renderData) const;
    bool loadTrainCamerasFromFile(const std::filesystem::path& path);
    void setCamera(uint32_t cameraIdx);
    void setConeParameters(bool train);
    uint32_t getAdaptiveRHSStage(uint32_t completedSteps) const;
    void updateAdaptiveRHSState(uint32_t completedSteps, bool force = false);

    // Internal state & parameters
    uint32_t mFrameCount = 0;
    uint2 mFrameDim = {};
    /// Shader variables changed flag
    bool mVarsChanged = false;
    /// Startup parameters default to NCRConfig.h and can be overridden by pass properties.
    NRModelConfig mModelConfig;
    uint32_t mNumSpecRaysTrain = NCR_NUM_SPEC_RAYS_TRAIN;
    uint32_t mNumSpecRaysRender = NCR_NUM_SPEC_RAYS_RENDER;
    uint32_t mNumKMeansItersTrain = NCR_NUM_KMEANS_ITERS_TRAIN;
    uint32_t mNumKMeansItersRender = NCR_NUM_KMEANS_ITERS_RENDER;
    bool mNormalizeClsScale = NCR_NORMALIZE_CLS_SCALE != 0;
    uint32_t mNumSpecRays = NCR_NUM_SPEC_RAYS_RENDER;
    uint32_t mNumKMeansIters = NCR_NUM_KMEANS_ITERS_RENDER;
    uint32_t mNumClusters = NCR_NUM_CLUSTERS;
    /// Russian Roulette probability for random smooth.
    float mRSRRProb = NCR_RS_RR_PROB;
    /// Enable alpha test.
    bool mUseAlphaTest = true;
    /// Use environment lighting.
    bool mUseEnvLight = true;
    /// User next event estimation.
    bool mUseNEE = true;
    /// Adjust shading normals.
    bool mAdjustShadingNormals = true;
    /// Specular roughness threshold
    float mSpecularRoughnessThreshold = NCR_SPECULAR_ROUGHNESS_THRESHOLD;
    /// Replace the specular environment color with mirror-hit albedo or signed-log emission.
    bool mEnableMirrorAlbedo = true;
    /// Render path with cluster reuse: trace the mirror rays once per 2x2 pixel block (MirrorAlbedoHalf.cs.slang).
    /// Training samples and the K-Means render path keep one mirror ray per sample.
    bool mMirrorAlbedoHalfRes = NCR_MIRROR_ALBEDO_HALF_RES != 0;
    /// kEnvColorEncoding* in MirrorAlbedo.slang: how a mirror miss enters the shared
    /// env/albedo channels. 1 = signed log, which keeps 10-1000 sky radiance and [0, 1]
    /// albedo on comparable scales. Emissive hits always use signed-log emission.
    uint32_t mEnvColorEncoding = 1;

    /// Online training schedule. "Heat" h in [0, 1] interpolates log(lr) and
    /// log(1 - emaDecay) between the cold (settled) and hot (adapting) settings.
    /// h starts at 1, holds for mTrainInitialHotFrames, then relaxes toward 0 with time
    /// constant mTrainCoolFrames. Camera motion pulls it up to mTrainCameraHeat and
    /// edits to mTrainSceneHeat; fixed-camera light/object motion has lower targets.
    /// An increase in heat starts a hold of at least mTrainHoldFrames.
    ///
    /// Tuned on the 10 eval scenes (static 2400 frames, animation, stop 600 frames,
    /// vs ptdn 4096 spp): flicker between frames halves (static and after stopping);
    /// mean PSNR equal to the fixed hot setting. A cold LR of 1e-3 or a 300-frame
    /// initial hot hold stops the network while it is still improving (-0.3 to -0.5 dB static).
    /// Camera heat 0 loses ~1 dB on camera-only paths (bathroom2).
    /// Those measurements used camera heat 0.5. The lower NCRConfig event defaults
    /// follow the client tuning; the full evaluation has not been repeated.
    bool mEnableTrainSchedule = true;
    float mTrainLrHot = NCR_ADAM_LR;
    float mTrainLrCold = NCR_ADAM_LR_COLD;
    float mTrainEmaHot = NCR_EMA_DECAY;
    float mTrainEmaCold = NCR_EMA_DECAY_COLD;
    uint32_t mTrainInitialHotFrames = NCR_TRAIN_INITIAL_HOT_FRAMES;
    uint32_t mTrainHoldFrames = NCR_TRAIN_HOLD_FRAMES;
    float mTrainCoolFrames = NCR_TRAIN_COOL_FRAMES;
    float mTrainCameraHeat = NCR_TRAIN_CAMERA_HEAT;
    float mTrainSceneHeat = NCR_TRAIN_SCENE_HEAT;
    // Fixed-camera motion targets. Scene edits still use mTrainSceneHeat.
    float mTrainLightMotionHeat = NCR_TRAIN_LIGHT_MOTION_HEAT;
    float mTrainObjectMotionHeat = NCR_TRAIN_OBJECT_MOTION_HEAT;
    uint32_t mDiagnosticInterval = 0;
    bool mDiagnosticHistoryFrozen = false;
    bool mDiagnosticSpatialReuseLegacy = false;
    static constexpr uint32_t kMotionFarWeightFadeFrames = 4;
    uint32_t mMotionFarWeightFrames = 0;
    bool mPreviousViewChanged = false;
    bool mViewJustStopped = false;
    bool mLimitMotionFarWeight = true;
    bool mDiagnosticForceShortHistory = false;
    bool mBrightReflectionRecovery = false;
    bool mEnableClusterFastRebuild = true;
    bool mConserveClusterMergeCounts = true;
    bool mEnableFarModeValidation = true;
    uint32_t mDiagnosticSamplingPeriod = 0;
    ref<Buffer> mpFarValidationStats;
    ref<Buffer> mpClusterFrequencyCounts;
    uint2 mDiagnosticPixel = uint2(735, 650);
    std::string mLastDiagnostics = "{}";
    std::string mProbeMetadata = "{}";
    std::shared_ptr<RayBatchBuffer> mpDiagnosticLHS, mpDiagnosticRHS;
    bool mTrainingPaused = false;
    bool mMergeTrainRenderSync = true;
    uint64_t mTrainingBatchCount = 0;
    float mTrainHeat = 1.f;
    uint32_t mTrainHoldLeft = NCR_TRAIN_INITIAL_HOT_FRAMES;
    IScene::UpdateFlags mPendingSceneUpdates = IScene::UpdateFlags::None;
    /// The event classes updateTrainSchedule() saw in its last call (kTrainEvent* bits); the bake's
    /// track records them per sample.
    uint32_t mLastTrainEvents = 0;
    /// Schedule log (local addition, not in the Linux snapshots): every this many
    /// training frames, and on the frame an event raises the heat, print frame, heat,
    /// hold/cooling, LR, EMA decay and the events seen since the previous line. 0 = off.
    uint32_t mTrainHeatLogInterval = 30;
    uint32_t mTrainHeatLogFramesLeft = 0;
    uint32_t mTrainHeatLogEvents = 0;
    /// Extra non-delta glossy scatters on RHS training paths before the fallback.
    uint32_t mRhsGlossyBounces = 0;
    /// Include glossy LHS samples in diffuse training and allow glossy RHS fallback queries.
    bool mDiffTrainOnGlossy = true;
    /// RandomSmooth gives a training sample a random direction instead of the direction the path
    /// arrived with. Off: every sample is shaded from the side it was reached from (`randomTrainDir`).
    bool mRandomTrainDir = true;

    /// The G-buffer by rasterization (`primaryRaster`, default on), as a deferred renderer makes it: one
    /// draw of the scene (GBufferRaster.3d.slang) writes what each pixel sees, a small compute pass
    /// (GBufferFinish.cs.slang) the sky and the masks, and no ray is traced for it. A mirror or glass is
    /// then a glossy surface the specular network answers for, in the render and in the training samples.
    /// Off: FirstSmoothPass, which traces a path per pixel and follows mirrors and glass.
    bool mPrimaryRaster = true;
    ref<GraphicsState> mpGBufferRasterState;
    ref<Program> mpGBufferRasterProgram;
    ref<ProgramVars> mpGBufferRasterVars;
    ref<Fbo> mpGBufferRasterFbo;
    /// How the rasterized G-buffer shades each pixel once (GBufferRaster.3d.slang): true = a depth pre-pass
    /// and the depth test Equal (immediate-mode GPUs: the desktop); false = one draw, relying on a
    /// tile-based GPU's hidden surface removal (the phone's bakes: ohos/tools/bake_scene.py sets it).
    bool mGBufferPrePass = true;
    /// The one-draw form: everything with the alpha-testing fragment stage (entry psMainAlphaTest).
    ref<GraphicsState> mpGBufferSingleState;
    ref<Program> mpGBufferSingleProgram;
    ref<ProgramVars> mpGBufferSingleVars;
    /// The depth pre-pass of the rasterized G-buffer (same file and vertex stage, entry psDepth).
    ref<GraphicsState> mpGBufferDepthState;
    ref<Program> mpGBufferDepthProgram;
    ref<ProgramVars> mpGBufferDepthVars;
    ref<Fbo> mpGBufferDepthFbo;
    ref<Texture> mpGBufferDepth;
    ref<Texture> mpGBufferRasterColor;   ///< The draw's colour target; GBufferFinish copies it into the colour output.
    ref<ComputePass> mpGBufferFinish;
    /// `diffuseGI` = "baked": the table's value for the rasterized G-buffer's rough pixels, a pass of its
    /// own that reads the G-buffer only (DiffuseLookup.cs.slang), so it can run beside the networks.
    ref<ComputePass> mpDiffuseLookup;

    /// Training samples without rays (`trainSampling`, TrainSamplePool.cpp; the user's design of
    /// 2026-12-07): a fixed number of glossy samples a frame, most of them glossy pixels of the
    /// frame's G-buffer (`trainScreenShare`), the rest from a pool of glossy surface points: one part
    /// baked offline next to the scene ("<scene file>.gsp", `trainPoolSize` records), one a ring the
    /// screen samples fill (`trainSeenCapacity`, `trainSeenPerFrame`). It stands in for RandomSmooth
    /// where only the specular network trains (diffuseGI = baked) and the G-buffer is drawn; "auto"
    /// uses it there, "walk" keeps RandomSmooth. The batch is then 8,192 samples unless `batchSize` says otherwise.
    enum class TrainSampling { Auto, Walk, Pool };
    TrainSampling mTrainSampling = TrainSampling::Auto;
    float mTrainScreenShare = 0.8f;
    uint32_t mTrainPoolSize = 1u << 16;
    uint32_t mTrainSeenCapacity = 1u << 14;
    uint32_t mTrainSeenPerFrame = 256;
    std::string mTrainPoolPath;
    bool mTrainPoolRebake = false;
    bool mBatchSizeGiven = false;
    ref<ComputePass> mpTrainSample;
    ref<Buffer> mpTrainPoolBaked;
    ref<Buffer> mpTrainPoolSeen;
    uint32_t mTrainPoolBakedCount = 0;
    /// Frames the ring was written in (its cursor and fill follow from it; the phone's runtime counts on).
    uint32_t mTrainSeenFrames = 0;
    /// The frame's G-buffer and render counts are there (the training samples need them before the render).
    bool mRenderCountsPrepared = false;
    bool poolSamplingWanted() const;
    bool usePoolSampling() const;
    uint32_t trainScreenQuota() const;
    void prepareTrainPool(RenderContext* pRenderContext, const RenderData& renderData);
    void bakeTrainPool(RenderContext* pRenderContext, const RenderData& renderData, std::vector<uint32_t>& records);
    void trainSamplePass(RenderContext* pRenderContext, const RenderData& renderData);

    void gbufferRasterPass(RenderContext* pRenderContext, const RenderData& renderData);

    /// Diffuse GI without the diffuse network (`diffuseGI` = "baked", for static scenes): rough pixels
    /// and the end of every RHS path read a world-space table baked offline (DiffuseCache.h). The
    /// diffuse network then gets no rows: it is neither evaluated nor trained, and the primary hash
    /// grid learns from the specular samples alone. The specular path is unchanged.
    bool mDiffuseBaked = false;
    /// Diagnostic (`diffuseCacheTrainNetwork`): the diffuse network, unused for shading, still trains on
    /// its samples, so the primary hash grid gets the gradients of both networks as without the table.
    bool mDiffuseCacheTrainNetwork = false;
    /// The table's file; empty = next to the scene file, "<scene file>.dgi" (`diffuseCachePath`).
    std::string mDiffuseCachePath;
    /// The table is baked offline (bake_gi.bat) and only read at run time: a missing file is an
    /// error unless `diffuseCacheBakeIfMissing` is set. `diffuseCacheRebake` bakes even when the
    /// file exists; it is what the offline bake passes.
    bool mDiffuseCacheRebake = false;
    bool mDiffuseCacheBakeIfMissing = false;
    /// A table file of an older version is read and packed into the current layout at every start;
    /// with `diffuseCacheUpgrade` the pass writes it back in the current version (the old file is
    /// kept as "<file>.v3"). bake_gi.bat <scene> --upgrade does that; the values do not change.
    bool mDiffuseCacheUpgrade = false;
    /// Finest cells along the longest axis of the scene's bounds (`diffuseCacheResolution`).
    uint32_t mDiffuseCacheResolution = 1024;
    uint32_t mDiffuseCacheLevels = DiffuseCache::kMaxLevels;
    /// Bake length: the last pass runs until the finest cells hold this many samples on average
    /// (`diffuseCacheSamplesPerCell`), each pass before it half as long. `diffuseCacheIterations`
    /// (0 = off) fixes the total number of iterations instead; one iteration is `diffuseCacheLines` walks.
    uint32_t mDiffuseCacheSamplesPerCell = 8000;
    uint32_t mDiffuseCacheIterations = 0;
    /// Final-gather passes after the path-traced one (`diffuseCacheGatherPasses`); 0 = path tracing only.
    uint32_t mDiffuseCacheGatherPasses = 2;
    uint32_t mDiffuseCacheLines = 1u << 17;
    /// Sample weight a face needs to be stored (`diffuseCacheMinWeight`), and how strictly a face's
    /// difference from the coarser level must stand out of its noise to be kept
    /// (`diffuseCacheDenoise`, 0 = off; DiffuseCache::finishBake).
    float mDiffuseCacheMinWeight = 8.f;
    float mDiffuseCacheDenoise = 3.f;
    /// What a bake sample on a glossy surface weighs against one on a rough surface, so that a rough surface's
    /// value is its own where the two share cells (`diffuseCacheGlossyWeight`; 1 = all samples alike).
    float mDiffuseCacheGlossyWeight = 1.f / 64.f;
    /// A bake sample's own surface answers with its diffuse lobes only, where it has any
    /// (`diffuseCacheDiffuseLobes`; BakeDiffuse.cs.slang). Made no difference in bathroom.
    bool mDiffuseCacheDiffuseLobes = false;
    /// Where the bake's samples are (`diffuseCacheSampling`): "walk" = on random walks from the
    /// viewpoints, i.e. where the pipeline asks the table; "lines" = on random lines through the
    /// whole scene, every surface by area (BakeDiffuse.cs.slang says why that is worse).
    bool mDiffuseCacheWalk = true;
    /// Start points of the walks (`diffuseCacheViewpoints`, "x y z; x y z; ..."): empty = the
    /// camera's position when the bake runs. The offline bake passes points along a camera path.
    std::vector<float3> mDiffuseCacheViewpoints;
    /// Start points the bake spreads from the viewpoints over the space they see into
    /// (`diffuseCacheSeeds`, 0 = start at the viewpoints only).
    uint32_t mDiffuseCacheSeeds = 16384;
    /// Clamp of one bake sample (in units of the table's values); 0 = none.
    float mDiffuseCacheMaxValue = 0.f;
    DiffuseCache mDiffuseCache;
    bool mDiffuseCacheMotionWarned = false;
    /// Loads the table, or bakes and saves it, once per scene.
    void prepareDiffuseCache(RenderContext* pRenderContext, const RenderData& renderData);
    void bakeDiffuseCache(RenderContext* pRenderContext, const RenderData& renderData, const std::filesystem::path& path);
    /// Binds the table to the `diffuseCache` member of a pass's parameter block.
    void bindDiffuseCache(const ShaderVar& block) const;
    /// Enable spatiotemporal cluster reuse on the render path. When off, the render
    /// path falls back to the original per-frame group-wide K-Means cone trace.
    bool mEnableRenderSpecTemporalReuse = NCR_ENABLE_CLUSTER_REUSE != 0;
    /// Enable the neighbourhood gather stage of the cluster reuse pipeline.
    bool mEnableClusterSpatialReuse = true;
    /// Detect changed reflected geometry by sharing the baseline ray when locked.
    bool mEnableClusterVisibilityCheck = true;
    bool mVCDAdjustThresholds = true;
    bool mVCDShorten = false;
    bool mReflectionParallax = true;
    bool mSmoothFixedTakeover = true;
    void renderClusterReuseUI(Gui::Widgets& group);
    bool mStandaloneFDCT = false;
    bool mClusterReprojection = true;
    bool usesFixedDepths() const { return mStandaloneFDCT || mClusterFixedDirections; }
    bool mClusterFixedDirections = true;
    bool mCompactFixedDepths = true;
    float mFixedDepthScale = 0.f;
    ref<Buffer> mpPreviousFixedDepths;
    ref<Buffer> mpClusterMotionDepths;
    bool mVCDUnlock = false;
    bool mVCDClear = false;
    uint32_t immediateVCDAction() const
    {
        if (mVCDClear) return NCR_VCD_CLEAR;
        if (mVCDUnlock) return NCR_VCD_UNLOCK;
        if (mVCDShorten) return NCR_VCD_SHORTEN;
        return mVCDAdjustThresholds ? NCR_VCD_ADJUST_THRESHOLDS : 0u;
    }
    bool mDiagnosticVCDImmediateUnlock = false;
    float mVCDRecoveryThreshold = 0.1f;
    float mVCDRecoveryUnlockRate = 0.1f;
    uint32_t mVCDRecoveryFrames = 64;
    // Stationary-primary recovery countdown, reprojected only onto the same surface.
    ref<Buffer> mpVCDRecovery[2];
    bool mEnableClusterRayBudget = true;
    uint32_t mClusterVisibilityFrame = 0;
    bool mClusterVisibilityFrameAdvanced = true;
    bool mCheckClusterFrequency = true;
    bool mGradualFrequencyUpdate = true;
    bool mDiagnosticEagerFrequencySurvey = false;
    uint32_t mClusterFrequencyFrames = 0;
    bool mClusterGeometryMoved = false;
    bool mClusterGeometryMovedPreviousFrame = false;
    /// Wipe all history whenever the scene reports moved geometry. Off by default:
    /// a playing animation raises that flag every frame, which would leave the
    /// render path permanently un-accumulated.
    bool mClearHistoryOnGeometryMoved = false;
    /// With cluster reuse off, run the render path at the training ray count so its
    /// clusters can be compared against the T=128 reference. Very slow.
    bool mUseReferenceConeTrace = false;
    /// lambda: normalized residual below which a depth sample joins an existing mode.
    /// Also sets how finely the cone is partitioned, because a sample that fails the
    /// gate starts a new mode. Tuned against the T=32/T=128 K-Means reference on the
    /// living-room scene: lambda=0.4 gives 3.64 live modes vs the reference's 3.70 and
    /// matches its clsScale/(tanLobe*t) to within 2%, at 1.06 rays/pixel. Larger values
    /// collapse the mixture toward a single wide mode and visibly coarsen the hash grid
    /// query, which shifts the tone of every glossy pixel.
    float mClusterAssignThreshold = 0.1f;
    /// alpha_w kept for property compatibility; accumulation is 1/(n+1) until lock.
    float mClusterAlphaWeight = 0.1f;
    /// N_max: caps the per-mode (mu, sigma) count during accumulation.
    float mClusterMaxCount = 64.0f;
    /// Observation count at which the mixture hard-locks (α = 0). Aligns with old T=32.
    float mClusterLockCount = 32.0f;
    /// Change detector for locked pixels (see ClusterLockState in ClusterHistory.slang).
    /// lambda_d: residual gate of the detector. Must be well above the assignment gate
    /// lambda: with lambda = 0.1 a converged static pixel already puts ~30% of its rays
    /// outside every gate, while lambda_d = 1 leaves ~1%.
    float mClusterDetectThreshold = 1.0f;
    /// beta: EMA rate of the detector shares (~2/beta frames of memory).
    float mClusterDetectRate = 0.125f;
    /// Outlier share at which a locked pixel unlocks to grow new modes.
    float mClusterUnlockOutlierRate = 0.05f;
    /// Lateral drift of the frozen anchors since lock, in cone radii, at which a locked
    /// pixel unlocks. Catches smooth camera motion, which the per-frame cone test misses.
    float mClusterUnlockDrift = 0.5f;
    /// Per-frame drift (cone radii) above which a pixel counts as moving with the camera.
    /// A still camera gives ~1e-6 (float round-off); on the bathroom2 camera path 0.02
    /// missed many moving pixels.
    float mClusterMotionDrift = 0.002f;
    /// Observation cap for moving pixels: they re-accumulate from ~this many recent samples
    /// and cannot lock until the camera holds still, so no motion trail gets frozen.
    float mClusterMotionMemory = 4.0f;
    /// Modes below this weight release their slot.
    float mClusterWeakWeight = 0.02f;
    /// Newborn sigma = mClusterSigmaPriorScale * tanLobe * t.
    /// 0 makes a single-sample mode produce exactly the training path's singleton
    /// clsScale of tanLobe*t/2; Welford then grows sigma from later hits. Measured
    /// converged sigma/(tanLobe*t) has a median of 0.21, so any prior much above
    /// that biases every fresh cluster toward a coarser hash grid level.
    float mClusterSigmaPriorScale = 0.0f;
    /// Ray budget per glossy pixel per frame. 1 baseline, more only on outliers.
    uint32_t mClusterMaxRays = 4;
    uint32_t mClusterVisibilityResetSamples = 0;
    /// Reprojection rejection thresholds.
    float mClusterNormalThreshold = 0.9f;
    float mClusterRoughnessThreshold = 0.05f;
    float mClusterPosThresholdRel = 0.02f;
    /// Spatial gather configuration.
    uint32_t mClusterNumTaps = 5;
    float mClusterGatherRadiusScale = 1.0f;
    float mClusterMaxGatherRadius = 8.0f;
    float mClusterGammaMax = 0.6f;
    float mClusterGammaMin = 0.05f;
    float mClusterConfidenceCount = 32.0f;
    /// Post filter switch
    bool mEnablePostFilter = true;
    float mPostFilterStrength = 1.f;
    uint32_t mPostFilterRadius = 3;
    bool mPostFilterColorWeight = true;
    /// FXAA switch for post filter.
    bool mEnableFXAA = true;
    bool mEnableIsolatedHighlightFilter = false;
    /// Force cull mode for all geometry, otherwise set it based on the scene.
    bool mForceCullMode = false;
    /// Cull mode to use for when mForceCullMode is true.
    RasterizerState::CullMode mCullMode = RasterizerState::CullMode::Back;
    /// UI variables
    RenderPassHelpers::IOSize mOutputSizeSelection = RenderPassHelpers::IOSize::Default;
    uint2 mFixedOutputSize = {512, 512};

    // Resources
    uint32_t mRenderIOChunks = 0; // Zero selects the mode default until explicitly overridden.
    uint32_t renderIOChunks() const { return mRenderIOChunks ? mRenderIOChunks : (usesFixedDepths() ? 2u : 1u); }
    bool mFullDiagnosticIO = false;
    std::shared_ptr<RayBatchBuffer> mpRenderBatch;
    std::shared_ptr<RayBatchBuffer> mpTrainLHSBatch;
    std::shared_ptr<RayBatchBuffer> mpTrainRHSBatch;
    /// 1-element stand-in so shaders that declare the full RayBatch layout can
    /// still be bound when a group (usually RHS spec) is not allocated.
    std::shared_ptr<RayBatchBuffer> mpBindDummyBatch;
    ref<Texture> mpRenderTempColor;
    ref<Texture> mpPostFilterTempColor;
    ref<Texture> mpPostFilterOutputColor; // Alias of graph output, not another allocation.
    ref<Texture> mpPrefiltEnvCubemap;
    ref<Sampler> mpPrefiltEnvSampler;
    bool mPrefiltEnvDirty = true;

    /// Per-pixel cluster mixture, ping-ponged: [1 - write] holds the previous frame.
    ref<Buffer> mpClusterHistory[2];
    /// Packed change-detector state (one u32 per pixel), ping-ponged with the mixture.
    ref<Buffer> mpClusterLockState[2];
    uint32_t mClusterHistoryWriteIdx = 0;
    /// False until one full frame of history exists (after a clear or a resize).
    bool mClusterHistoryValid = false;
    /// Previous frame G-Buffer copies, needed to rebuild the writer's cone frame.
    ref<Texture> mpPrevPos;
    ref<Texture> mpPrevDir;
    ref<Texture> mpPrevNormal;

    ref<Buffer> mpPrevSpecActive;
    /// Mirror albedo of every 2x2 pixel block, null with mMirrorAlbedoHalfRes off.
    ref<Texture> mpMirrorAlbedoHalf;

    // Scene & Compute Passes
    ref<Scene> mpScene;
    ref<ComputePass> mpFirstSmoothPass;
    ref<ComputePass> mpCompactPass;
    ref<ComputePass> mpResolvePass;
    ref<ComputePass> mpPostFilterPass;
    ref<ComputePass> mpIsolatedHighlightPass;
    ref<ComputePass> mpPostFXAAPass;
    ref<ComputePass> mpRandomSmooth;
    ref<ComputePass> mpSampleRHS;
    ref<ComputePass> mpResolveRHS;
    ref<ComputePass> mpCompactBatch;
    ref<ComputePass> mpResolveBatch;
    ref<ComputePass> mpConeTrace;
    ref<ComputePass> mpSpecPrimary;
    ref<ComputePass> mpClusterReproject;
    ref<ComputePass> mpConeTraceScreen;
    ref<ComputePass> mpMirrorAlbedoHalfPass;
    ref<ComputePass> mpClusterSpatialReuse;
    ref<ComputePass> mpPrefiltEnvInitPass;
    ref<ComputePass> mpPrefiltEnvDownsamplePass;
    ref<SampleGenerator> mpSampleGenerator;
    std::unique_ptr<PrefixSum> mpPrefixSum;
    std::unique_ptr<EmissiveLightSampler> mpEmissiveSampler;    ///< Emissive light sampler or nullptr if not used.

    // CUDA
    ref<cuda_utils::CudaDevice> mpCudaDevice;
    std::unique_ptr<NRModel> mpNRModel;

    // Train mode parameters
    RenderMode mRenderMode = RenderMode::OnlineTrain;
    /// LHS and RHS
    // Training samples per frame and RHS paths per sample (pass properties `trainBatchSize`, `numRHS`).
    uint32_t mBatchSizeInit = NCR_BATCH_SIZE_INIT;
    uint32_t mNumRHSInit = NCR_NUM_RHS_INIT;
    uint32_t mBatchSize = mBatchSizeInit;
    uint32_t mNumRHS = mNumRHSInit;
    /// Cameras used for training.
    std::vector<ref<Camera>> mTrainCameras;
    std::filesystem::path mTrainCameraPath;
    /// Total training steps.
    uint32_t mTotalTrainSteps = 20000;
    uint32_t mSaveCKPTInterval = 1000;
    bool mAdaptiveRHS = true;
    uint32_t mAdaptiveRHSStage = 0;
    /// Checkpoint to load right after the model is created (property `loadModelPath`).
    std::string mLoadModelPath;
};
