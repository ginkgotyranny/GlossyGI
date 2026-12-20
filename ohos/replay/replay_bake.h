// A packed Falcor bake as live Vulkan objects: see ohos/tools/bake_pack.py for the index format.
//
// The bake is a recorded frame: an ordered list of compute-pass calls, each with the resources it
// had bound, and of the steps Falcor did on the host in between. A pass is a pipeline; every call of
// it has its own descriptor sets and its own copy of the pass's uniform block.
//
// A bake of the cluster-reuse render path (enableTemporalSpecReuse) has state that lives across
// frames: two history buffers and two lock-state buffers used as ping-pong pairs, and copies of the
// previous frame's G-buffer. The bake names them (cluster.*). The calls that bind a pair get a
// second group of descriptor sets with the pair swapped, for every other frame.
//
// The scene can change between frames in two ways. An animated scene comes with a track: what its
// data is at evenly spaced times over one loop of the animation, which applyTrackSample() writes
// into the scene's buffers, its uniform block and the top-level acceleration structure. And the
// camera can be set (setCamera), computed the way Falcor's Camera computes its shader data.
#pragma once
#if defined(__OHOS__) || defined(__linux__)
#include <dirent.h>
#include <sys/resource.h>
#include <time.h>
#endif
#include <thread>
#include "replay_vk.h"

namespace replay
{
struct Binding
{
    uint32_t set = 0, binding = 0, count = 1;
    VkDescriptorType type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    std::string name;   // shader path, e.g. gScene.materials.materialTextures
};

struct Element
{
    uint32_t set = 0, binding = 0, index = 0;
    std::string kind;   // buffer, texture, sampler, uniform, accel, null
    uint32_t id = 0;    // buffer / texture / sampler id; byte size of a uniform block
    std::string file;   // uniform block contents
};

struct Geometry
{
    uint32_t id, tlasInstance, geometryIndex, vbOffset, ibOffset, vertexCount, indexCount, index16, frontFaceCW, opaque;
    float transform[12];
};

struct Pass
{
    std::string name;
    uint32_t group[3] = {1, 1, 1};
    std::vector<Binding> bindings;
    std::map<std::string, std::map<std::string, std::pair<uint32_t, uint32_t>>> uniforms;   // block -> member -> (offset, size)
    std::vector<VkDescriptorSetLayout> setLayouts;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VkPipeline pipeline = VK_NULL_HANDLE;
    double createMs = 0.0;
    // A raster program (a vertex and a fragment module) that draws the scene into textures of the bake,
    // instead of a compute module: Falcor's rasterized G-buffer (GBufferRaster.3d.slang).
    bool raster = false;
    std::map<std::string, uint32_t> inputs;   // vertex attribute -> location: pos, texC, instanceID
    // The same program with the fragment module for geometry without an alpha test (spirv/<Pass>.opaque.ps.spv):
    // that geometry is drawn first with it, and the GPU's hidden surface removal shades only what is seen.
    bool opaqueStage = false;
    VkPipeline opaquePipeline = VK_NULL_HANDLE;
    VkRenderPass renderPass = VK_NULL_HANDLE;
    VkFramebuffer framebuffer = VK_NULL_HANDLE;
    VkFramebuffer framebufferTwin = VK_NULL_HANDLE;   // of the targets' second instances (Bake::makeTwins)
    std::vector<VkImageView> framebufferExtraViews;   // the depth view behind the targets, for that framebuffer
    Buffer instanceIds;                       // 0, 1, 2, ...: the per-instance attribute a draw's first instance selects
    uint32_t width = 0, height = 0, targetCount = 0;
};

/// One execution of a pass in the recorded frame.
struct Call
{
    uint32_t step = 0;
    std::string pass;
    uint32_t dims[3] = {1, 1, 1};                    // as Falcor dispatched it; group counts are dims / group size, rounded up
    std::string batch;                               // render, lhs, rhs or -: the ray batch whose buffers it has bound
    std::vector<Element> elements;
    std::vector<VkDescriptorSet> sets;
    std::vector<VkDescriptorSet> altSets;            // the same with the ping-pong pairs swapped; empty if it binds none
    std::vector<VkDescriptorSet> twinSets, twinAltSets;   // both again with the second instances (Bake::makeTwins); empty if it binds none
    std::vector<uint32_t> targets;                   // a draw of a raster pass: the textures it draws into, by SV_TARGET
    std::vector<std::array<float, 4>> clears;        // and what each is cleared to before the draw
    // How a draw uses the depth buffer the raster passes share: a depth pre-pass (no targets) clears it and
    // writes the nearest surfaces, the G-buffer draw after it tests for an equal depth and writes none.
    std::string depthFunc = "less";
    bool depthWrite = true, depthClear = true;
    uint32_t depthWidth = 0, depthHeight = 0;
    std::map<std::string, Buffer*> uniformBlocks;    // block path -> its buffer
};

/// One entry of the recorded frame: a call, or a host step with its arguments.
struct Step
{
    uint32_t step = 0;
    bool isCall = false;
    std::vector<std::string> host;   // e.g. {"prefixsum", "render", "diff", "230400"}
};

/// A part of the scene's data that an animated scene changes.
struct TrackRange
{
    std::string kind;   // uniform (the scene's block), buffer, geometry (3x4 transforms, 48 bytes per global instance)
    uint32_t id = 0, offset = 0, bytes = 0, recordOffset = 0;
};

/// The track of an animated scene (BakeExport.cpp): one record per sample.
struct Track
{
    static constexpr uint32_t kHeaderBytes = 28;   // of a record: events (uint32), scene bounds (6 floats)
    uint32_t samples = 0, recordBytes = 0;
    double rate = 0.0, loopSeconds = 0.0;
    std::vector<TrackRange> ranges;
    std::vector<char> data;
    bool movesGeometry = false;

    const char* record(uint32_t sample) const { return data.data() + (size_t)sample * recordBytes; }
    /// The training schedule's event classes Falcor saw in the frame of that sample.
    uint32_t events(uint32_t sample) const
    {
        uint32_t e = 0;
        std::memcpy(&e, record(sample), sizeof(e));
        return e;
    }
    void bounds(uint32_t sample, float minMax[6]) const { std::memcpy(minMax, record(sample) + 4, 6 * sizeof(float)); }
};

class Bake
{
public:
    Device& dev;
    std::string dir;
    uint32_t width = 0, height = 0, frameCount = 0;
    std::map<uint32_t, Buffer> buffers;
    std::map<uint32_t, bool> bufferLoaded;      // false: a ray-batch buffer the passes write
    std::map<uint32_t, Texture> textures;
    std::map<uint32_t, VkSampler> samplers;
    std::vector<Geometry> geometry;
    uint32_t vertexBuffer = UINT32_MAX, vertexStride = 0, indexBuffer = UINT32_MAX;
    // The depth buffer of the raster passes (createRasterPipeline).
    VkImage depthImage = VK_NULL_HANDLE;
    VkDeviceMemory depthMemory = VK_NULL_HANDLE;
    VkImageView depthView = VK_NULL_HANDLE;
    VkFormat depthFormat = VK_FORMAT_UNDEFINED;
    uint32_t depthWidth = 0, depthHeight = 0;
    std::vector<std::array<float, 6>> geometryBounds;   // per entry of `geometry`: min and max of its vertices, its own space
    std::vector<std::string> passOrder;
    std::map<std::string, Pass> passes;
    std::map<uint32_t, Call> calls;             // by step
    std::vector<Step> program;                  // the frame, in execution order
    std::map<std::string, uint32_t> named;      // role, e.g. render.specInput -> buffer id
    std::map<std::string, uint32_t> namedTextures;   // role, e.g. cluster.prevPos -> texture id
    std::map<uint32_t, bool> textureKept;       // a texture the runtime keeps (starts cleared, nothing to load)
    std::map<uint32_t, uint32_t> bufferSwap;    // ping-pong pairs: each buffer id -> its partner
    // A second instance of some buffers and textures (makeTwins), for a frame that starts while the frame
    // before it still reads its own: id -> the second instance's id. `twin`: the calls and draws recorded now
    // use the second instances.
    std::map<uint32_t, uint32_t> bufferTwin, textureTwin;
    bool twin = false;
    std::map<std::string, double> values;
    VkAccelerationStructureKHR tlas = VK_NULL_HANDLE;
    Track track;
    std::vector<float> geometryTransforms;      // 12 floats per global geometry instance id

    Bake(Device& device, const std::string& folder) : dev(device), dir(folder) {}
    Bake(const Bake&) = delete;
    Bake& operator=(const Bake&) = delete;

    ~Bake()
    {
        if (!dev.device) return;
        vkDeviceWaitIdle(dev.device);
        if (depthView) vkDestroyImageView(dev.device, depthView, nullptr);
        if (depthImage) vkDestroyImage(dev.device, depthImage, nullptr);
        if (depthMemory) vkFreeMemory(dev.device, depthMemory, nullptr);
        for (auto& [name, p] : passes)
        {
            if (p.pipeline) vkDestroyPipeline(dev.device, p.pipeline, nullptr);
            if (p.opaquePipeline) vkDestroyPipeline(dev.device, p.opaquePipeline, nullptr);
            if (p.framebuffer) vkDestroyFramebuffer(dev.device, p.framebuffer, nullptr);
            if (p.framebufferTwin) vkDestroyFramebuffer(dev.device, p.framebufferTwin, nullptr);
            if (p.renderPass) vkDestroyRenderPass(dev.device, p.renderPass, nullptr);
            if (p.instanceIds.buffer) dev.destroy(p.instanceIds);
            if (p.layout) vkDestroyPipelineLayout(dev.device, p.layout, nullptr);
            for (VkDescriptorSetLayout l : p.setLayouts) vkDestroyDescriptorSetLayout(dev.device, l, nullptr);
        }
        if (mPool) vkDestroyDescriptorPool(dev.device, mPool, nullptr);
        if (tlas) dev.destroyAS(dev.device, tlas, nullptr);
        for (VkAccelerationStructureKHR blas : mBlas) dev.destroyAS(dev.device, blas, nullptr);
        for (Buffer& b : mAccelerationStorage) dev.destroy(b);
        dev.destroy(mTlasInstanceBuffer);
        dev.destroy(mTlasScratch);
        for (auto& [id, b] : buffers) dev.destroy(b);
        for (auto& [id, t] : textures) dev.destroy(t);
        for (auto& [id, sampler] : samplers) vkDestroySampler(dev.device, sampler, nullptr);
        for (auto& [key, b] : mUniformBuffers) dev.destroy(b);
        dev.destroy(mDummyBuffer);
        dev.destroy(mDummyTexture);
        if (mDummySampler) vkDestroySampler(dev.device, mDummySampler, nullptr);
    }

    void load()
    {
        parseIndex();
        // The pairs that trade places every frame (NeuralRadiosity::clusterReuse). The Reuse modes swap
        // the history, the lock state and the recovery countdown. ClusterRolling (cluster.standalone)
        // swaps its two depth banks and the lock state while the history stays. Without reprojection
        // nothing is swapped.
        auto swapPair = [&](const std::string& a, const std::string& b) {
            if (named.count(a) == 0 || named.count(b) == 0) return;
            bufferSwap[named[a]] = named[b];
            bufferSwap[named[b]] = named[a];
        };
        if (value("cluster.reprojection", 1) != 0)
        {
            swapPair("cluster.lockState0", "cluster.lockState1");
            if (value("cluster.standalone", 0) != 0)
            {
                swapPair("cluster.previousFixedDepths", "cluster.motionDepths");
            }
            else
            {
                swapPair("cluster.history0", "cluster.history1");
                swapPair("cluster.vcdRecovery0", "cluster.vcdRecovery1");
            }
        }
        createResources();
        nameResources();
        buildAccelerationStructures();
        createPasses();
        loadTrack();
    }

    /// What a buffer or texture of the bake is called in a frame capture (Device::nameObject): its role in the
    /// bake (render.specInput, cluster.prevPos) or else the shader variable it is first bound to, and its id.
    std::map<uint32_t, std::string> bufferNames, textureNames;

    void nameResources()
    {
        if (!dev.setObjectName) return;
        std::map<uint32_t, std::string> buffer, texture;
        for (const auto& [role, id] : named) buffer[id] += (buffer[id].empty() ? "" : ", ") + role;
        for (const auto& [role, id] : namedTextures) texture[id] += (texture[id].empty() ? "" : ", ") + role;
        if (vertexBuffer != UINT32_MAX && buffer.count(vertexBuffer) == 0) buffer[vertexBuffer] = "scene vertices";
        if (indexBuffer != UINT32_MAX && buffer.count(indexBuffer) == 0) buffer[indexBuffer] = "scene indices";
        for (const auto& [step, c] : calls)
        {
            const Pass& p = passes.at(c.pass);
            for (const Element& e : c.elements)
            {
                if (e.kind != "buffer" && e.kind != "texture") continue;
                std::map<uint32_t, std::string>& names = e.kind == "buffer" ? buffer : texture;
                if (names.count(e.id) != 0) continue;
                for (const Binding& b : p.bindings)
                    if (b.set == e.set && b.binding == e.binding) names[e.id] = b.name + (b.count > 1 ? "[" + std::to_string(e.index) + "]" : "");
            }
        }
        for (const auto& [id, b] : buffers)
        {
            const auto it = buffer.find(id);
            bufferNames[id] = (it != buffer.end() ? it->second + " " : std::string()) + "(buffer " + std::to_string(id) + ")";
            dev.nameObject(b, bufferNames[id]);
        }
        for (const auto& [id, t] : textures)
        {
            const auto it = texture.find(id);
            textureNames[id] = (it != texture.end() ? it->second + " " : std::string()) + "(texture " + std::to_string(id) + ")";
            dev.nameObject(t, textureNames[id]);
        }
    }

    /// The scene as it is at one sample of the track: its buffers, its uniform block, the instance
    /// transforms. The GPU must be idle.
    void applyTrackSample(uint32_t sample)
    {
        const char* record = track.record(sample);
        for (const TrackRange& r : track.ranges)
        {
            char* target = r.kind == "uniform" ? sceneBlock().as<char>()
                         : r.kind == "buffer" ? buffers.at(r.id).as<char>()
                                              : reinterpret_cast<char*>(geometryTransforms.data());
            std::memcpy(target + r.offset, record + r.recordOffset, r.bytes);
        }
        if (track.movesGeometry) buildTlas();
    }

    /// The uniform block of the scene (gScene), one buffer for every call.
    Buffer& sceneBlock()
    {
        auto it = mUniformBuffers.find("gScene");
        if (it == mUniformBuffers.end()) fail("the bake has no scene uniform block (gScene)");
        return it->second;
    }

    /// A member of the scene's uniform block, e.g. camera.data.posW; null when the block has none of that name and size.
    void* sceneMember(const std::string& member, uint32_t size)
    {
        if (!mSceneMembers)
        {
            for (auto& [name, p] : passes)
            {
                auto block = p.uniforms.find("gScene");
                if (block != p.uniforms.end()) mSceneMembers = &block->second;
            }
            if (!mSceneMembers) fail("the bake does not describe the scene's uniform block");
        }
        auto m = mSceneMembers->find(member);
        if (m == mSceneMembers->end() || m->second.second < size) return nullptr;
        return sceneBlock().as<char>() + m->second.first;
    }

    /// The camera's view-projection matrix as the scene's block holds it (camera.data.viewProjMat: 16
    /// floats, row by row, jitter included), which Falcor's raster passes and primary rays share.
    const float* viewProj() { return static_cast<const float*>(cameraMember("viewProjMat", 64)); }

    CameraPose camera()
    {
        CameraPose pose;
        std::memcpy(pose.position, cameraMember("posW", 12), 12);
        std::memcpy(pose.target, cameraMember("target", 12), 12);
        std::memcpy(pose.up, cameraMember("up", 12), 12);
        return pose;
    }

    /// Falcor's Camera::calculateCameraParameters for a new pose: the lens stays as baked. What was
    /// current becomes the previous frame's (prevViewMat, prevViewProjMatNoJitter, prevPosW).
    void setCamera(const CameraPose& pose)
    {
        auto get = [&](const char* name) {
            float value = 0.0f;
            std::memcpy(&value, cameraMember(name, 4), 4);
            return (double)value;
        };
        std::memcpy(cameraMember("prevViewMat", 64), cameraMember("viewMat", 64), 64);
        std::memcpy(cameraMember("prevViewProjMatNoJitter", 64), cameraMember("viewProjMatNoJitter", 64), 64);
        std::memcpy(cameraMember("prevPosW", 12), cameraMember("posW", 12), 12);

        const double focalLength = get("focalLength"), aspect = get("aspectRatio"), nearZ = get("nearZ"), farZ = get("farZ");
        const double frameHeight = get("frameHeight"), focalDistance = get("focalDistance"), jitterX = get("jitterX"), jitterY = get("jitterY");
        double eye[3], center[3], up[3];
        for (int i = 0; i < 3; i++)
        {
            eye[i] = pose.position[i];
            center[i] = pose.target[i];
            up[i] = pose.up[i];
        }
        auto dot = [](const double* a, const double* b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; };
        auto cross = [](const double* a, const double* b, double* out) {
            out[0] = a[1] * b[2] - a[2] * b[1];
            out[1] = a[2] * b[0] - a[0] * b[2];
            out[2] = a[0] * b[1] - a[1] * b[0];
        };
        auto normalize = [&](double* v) {
            const double length = std::sqrt(dot(v, v));
            for (int i = 0; i < 3; i++) v[i] /= length;
        };
        // math::matrixFromLookAt, right-handed; matrices are stored row by row.
        double f[3] = {eye[0] - center[0], eye[1] - center[1], eye[2] - center[2]}, r[3], u[3];
        normalize(f);
        cross(up, f, r);
        normalize(r);
        cross(f, r, u);
        double view[16] = {r[0], r[1], r[2], -dot(r, eye), u[0], u[1], u[2], -dot(u, eye), f[0], f[1], f[2], -dot(f, eye), 0, 0, 0, 1};
        // math::perspective; a focal length of 0 would be an orthographic camera, which no scene here has.
        const double fovY = 2.0 * std::atan(0.5 * frameHeight / focalLength);
        const double tanHalf = std::tan(fovY * 0.5);
        double proj[16] = {};
        proj[0] = 1.0 / (aspect * tanHalf);
        proj[5] = 1.0 / tanHalf;
        proj[10] = farZ / (nearZ - farZ);
        proj[14] = -1.0;
        proj[11] = -(farZ * nearZ) / (farZ - nearZ);
        double jitter[16] = {1, 0, 0, 2.0 * jitterX, 0, 1, 0, 2.0 * jitterY, 0, 0, 1, 0, 0, 0, 0, 1};
        double viewProjNoJitter[16], projJittered[16], viewProj[16], inverse[16];
        multiply(proj, view, viewProjNoJitter);
        multiply(jitter, proj, projJittered);
        multiply(projJittered, view, viewProj);
        invert(viewProj, inverse);
        writeMatrix("viewMat", view);
        writeMatrix("projMat", projJittered);
        writeMatrix("viewProjMat", viewProj);
        writeMatrix("invViewProj", inverse);
        writeMatrix("viewProjMatNoJitter", viewProjNoJitter);
        writeMatrix("projMatNoJitter", proj);
        std::memcpy(cameraMember("posW", 12), pose.position, 12);
        std::memcpy(cameraMember("target", 12), pose.target, 12);
        std::memcpy(cameraMember("up", 12), pose.up, 12);
        // The vectors the primary rays are built from.
        double w[3] = {center[0] - eye[0], center[1] - eye[1], center[2] - eye[2]}, cu[3], cv[3];
        normalize(w);
        for (double& x : w) x *= focalDistance;
        cross(w, up, cu);
        normalize(cu);
        cross(cu, w, cv);
        normalize(cv);
        for (int i = 0; i < 3; i++)
        {
            cu[i] *= focalDistance * tanHalf * aspect;
            cv[i] *= focalDistance * tanHalf;
        }
        writeVector("cameraU", cu);
        writeVector("cameraV", cv);
        writeVector("cameraW", w);
    }

    /// What a frame leaves for the next one: the camera's matrices, which become the "previous
    /// frame" members of the camera's shader data (reprojection reads prevViewProjMatNoJitter).
    struct CameraHistory
    {
        float view[16] = {}, viewProjNoJitter[16] = {}, position[3] = {};
    };

    CameraHistory cameraHistory()
    {
        CameraHistory h;
        std::memcpy(h.view, cameraMember("viewMat", 64), 64);
        std::memcpy(h.viewProjNoJitter, cameraMember("viewProjMatNoJitter", 64), 64);
        std::memcpy(h.position, cameraMember("posW", 12), 12);
        return h;
    }

    void setCameraHistory(const CameraHistory& h)
    {
        std::memcpy(cameraMember("prevViewMat", 64), h.view, 64);
        std::memcpy(cameraMember("prevViewProjMatNoJitter", 64), h.viewProjNoJitter, 64);
        std::memcpy(cameraMember("prevPosW", 12), h.position, 12);
    }

    /// The camera differs from the previous frame's (NeuralRadiosity::execute compares the same two
    /// matrices of the camera's shader data).
    bool viewChanged() { return std::memcmp(cameraMember("viewProjMatNoJitter", 64), cameraMember("prevViewProjMatNoJitter", 64), 64) != 0; }

    bool hasBuffer(const std::string& role) const { return named.count(role) != 0; }

    Texture& texture(const std::string& role)
    {
        auto it = namedTextures.find(role);
        if (it == namedTextures.end()) fail("the bake has no texture named " + role);
        return textures.at(it->second);
    }

    Buffer& buffer(const std::string& role)
    {
        auto it = named.find(role);
        if (it == named.end()) fail("the bake has no buffer named " + role);
        return buffers.at(it->second);
    }

    /// The texture the recorded frame has bound at a shader path, e.g. gColor, the pass's output.
    uint32_t textureBoundAs(const std::string& path) const
    {
        for (const auto& [step, c] : calls)
        {
            const Pass& p = passes.at(c.pass);
            for (const Element& e : c.elements)
            {
                if (e.kind != "texture") continue;
                for (const Binding& b : p.bindings)
                    if (b.set == e.set && b.binding == e.binding && b.name == path) return e.id;
            }
        }
        fail("the bake has no texture bound as " + path);
    }

    double value(const std::string& name, double fallback = 0.0) const
    {
        auto it = values.find(name);
        return it == values.end() ? fallback : it->second;
    }

    /// Location of a uniform member of a call, or null.
    void* uniform(Call& c, const std::string& block, const std::string& member, uint32_t size)
    {
        Pass& p = passes.at(c.pass);
        auto b = p.uniforms.find(block);
        if (b == p.uniforms.end()) return nullptr;
        auto m = b->second.find(member);
        auto buffer = c.uniformBlocks.find(block);
        if (m == b->second.end() || buffer == c.uniformBlocks.end() || m->second.second < size) return nullptr;
        return buffer->second->as<char>() + m->second.first;
    }

    bool hasUniform(Call& c, const std::string& block, const std::string& member) { return uniform(c, block, member, 1) != nullptr; }

    template <typename T> T getUniform(Call& c, const std::string& block, const std::string& member)
    {
        T value = {};
        void* at = uniform(c, block, member, sizeof(T));
        if (!at) fail(c.pass + " has no uniform " + block + "." + member);
        std::memcpy(&value, at, sizeof(T));
        return value;
    }

    template <typename T> void setUniform(Call& c, const std::string& block, const std::string& member, const T& value)
    {
        void* at = uniform(c, block, member, sizeof(T));
        if (!at) fail(c.pass + " has no uniform " + block + "." + member);
        std::memcpy(at, &value, sizeof(T));
    }

    /// Records one dispatch of a call over `dims` items (Falcor's ComputePass::execute convention:
    /// the group counts are the dimensions divided by the thread group size, rounded up), followed
    /// by a barrier so that the next pass sees what this one wrote. `alternate`: with the ping-pong
    /// pairs swapped against the baked frame (a call that binds none has only one group of sets).
    void dispatch(VkCommandBuffer cb, Call& c, uint32_t dimX, uint32_t dimY = 1, uint32_t dimZ = 1, bool alternate = false)
    {
        Pass& p = passes.at(c.pass);
        const uint32_t groups[3] = {(dimX + p.group[0] - 1) / p.group[0], (dimY + p.group[1] - 1) / p.group[1], (dimZ + p.group[2] - 1) / p.group[2]};
        for (int a = 0; a < 3; a++)
        {
            // A driver runs only as many groups as it supports and drops the rest without a word.
            if (groups[a] > dev.maxGroupCount[a])
                fail(format("%s: %u thread groups in dimension %d, the device runs at most %u", p.name.c_str(), groups[a], a, dev.maxGroupCount[a]));
        }
        static const bool bindDiag = std::getenv("NCR_BIND_DIAG") && *std::getenv("NCR_BIND_DIAG") == '1';
        if (bindDiag) bindDiagnosed(cb, p);
        else vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p.pipeline);
        const std::vector<VkDescriptorSet>& sets = twin && !c.twinSets.empty() ? (alternate && !c.twinAltSets.empty() ? c.twinAltSets : c.twinSets)
                                                                               : (alternate && !c.altSets.empty() ? c.altSets : c.sets);
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p.layout, 0, (uint32_t)sets.size(), sets.data(), 0, nullptr);
        vkCmdDispatch(cb, groups[0], groups[1], groups[2]);
        VkMemoryBarrier barrier = {VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT;
        vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                             0, 1, &barrier, 0, nullptr, 0, nullptr);
    }

    /// DIAG (temporary): one vkCmdBindPipeline, with what the thread and the process did meanwhile.
    void bindDiagnosed(VkCommandBuffer cb, Pass& p)
    {
#if defined(__OHOS__) || defined(__linux__)
        struct ThreadTimes
        {
            std::map<std::string, std::pair<long long, std::string>> run;   // tid -> (run ns, name)
        };
        auto sample = [](ThreadTimes& t) {
            DIR* dir = opendir("/proc/self/task");
            if (!dir) return;
            while (dirent* e = readdir(dir))
            {
                if (e->d_name[0] == '.') continue;
                const std::string base = std::string("/proc/self/task/") + e->d_name;
                long long ns = 0;
                if (FILE* f = std::fopen((base + "/schedstat").c_str(), "r"))
                {
                    if (std::fscanf(f, "%lld", &ns) != 1) ns = 0;
                    std::fclose(f);
                }
                char comm[64] = {};
                if (FILE* f = std::fopen((base + "/comm").c_str(), "r"))
                {
                    if (!std::fgets(comm, sizeof(comm), f)) comm[0] = 0;
                    std::fclose(f);
                }
                std::string name = comm;
                while (!name.empty() && (unsigned char)name.back() < 32) name.pop_back();
                t.run[e->d_name] = {ns, name};
            }
            closedir(dir);
        };
        static const bool threads = std::getenv("NCR_BIND_THREADS") && *std::getenv("NCR_BIND_THREADS") == '1';
        static const bool twice = std::getenv("NCR_BIND_TWICE") && *std::getenv("NCR_BIND_TWICE") == '1';
        ThreadTimes before, after;
        if (threads) sample(before);
        rusage r0 = {}, r1 = {};
        timespec c0 = {}, c1 = {};
        getrusage(RUSAGE_THREAD, &r0);
        clock_gettime(CLOCK_THREAD_CPUTIME_ID, &c0);
        const int64_t w0 = Timeline::now();
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p.pipeline);
        const int64_t w1 = Timeline::now();
        clock_gettime(CLOCK_THREAD_CPUTIME_ID, &c1);
        getrusage(RUSAGE_THREAD, &r1);
        if (threads) sample(after);
        auto ms = [](const timeval& a, const timeval& b) { return (b.tv_sec - a.tv_sec) * 1e3 + (b.tv_usec - a.tv_usec) / 1e3; };
        const double wall = (w1 - w0) / 1e6;
        const double cpu = (c1.tv_sec - c0.tv_sec) * 1e3 + (c1.tv_nsec - c0.tv_nsec) / 1e6;
        std::printf("binddiag %s wall %.3f cpu %.3f user %.1f sys %.1f minflt %ld majflt %ld nvcsw %ld nivcsw %ld\n", p.name.c_str(), wall, cpu,
                    ms(r0.ru_utime, r1.ru_utime), ms(r0.ru_stime, r1.ru_stime), (long)(r1.ru_minflt - r0.ru_minflt), (long)(r1.ru_majflt - r0.ru_majflt),
                    (long)(r1.ru_nvcsw - r0.ru_nvcsw), (long)(r1.ru_nivcsw - r0.ru_nivcsw));
        if (threads && wall > 1.0)
        {
            for (const auto& [tid, v] : after.run)
            {
                auto b = before.run.find(tid);
                const long long d = v.first - (b == before.run.end() ? 0 : b->second.first);
                if (d > 500000) std::printf("binddiag-thread %s tid %s ran %.2f ms during the bind\n", v.second.c_str(), tid.c_str(), d / 1e6);
            }
        }
        if (twice)
        {
            const int64_t a = Timeline::now();
            vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p.pipeline);
            std::printf("binddiag2 %s wall %.3f\n", p.name.c_str(), (Timeline::now() - a) / 1e6);
        }
#else
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p.pipeline);
#endif
    }

private:
    VkCommandBuffer mKeepAlive = VK_NULL_HANDLE;   // DIAG
    Buffer mDummyBuffer;
    Texture mDummyTexture;
    VkSampler mDummySampler = VK_NULL_HANDLE;
    std::map<std::string, Buffer> mUniformBuffers;   // key: see uniformKey()
    std::vector<Buffer> mAccelerationStorage;
    std::vector<VkAccelerationStructureKHR> mBlas;
    // The top-level structure is built again when instances move: its instances, the global id of
    // each one's first geometry (whose transform is the instance's), and the build's buffers.
    std::vector<VkAccelerationStructureInstanceKHR> mTlasInstances;
    std::vector<uint32_t> mTlasGeometry;
    Buffer mTlasInstanceBuffer, mTlasScratch;
    VkDescriptorPool mPool = VK_NULL_HANDLE;
    std::map<std::string, std::pair<uint32_t, uint32_t>>* mSceneMembers = nullptr;

    void* cameraMember(const char* name, uint32_t size)
    {
        void* at = sceneMember(std::string("camera.data.") + name, size);
        if (!at) fail(std::string("the scene's uniform block has no camera.data.") + name);
        return at;
    }

    void writeMatrix(const char* name, const double* m)
    {
        float values[16];
        for (int i = 0; i < 16; i++) values[i] = (float)m[i];
        std::memcpy(cameraMember(name, 64), values, 64);
    }

    void writeVector(const char* name, const double* v)
    {
        const float values[3] = {(float)v[0], (float)v[1], (float)v[2]};
        std::memcpy(cameraMember(name, 12), values, 12);
    }

    static void multiply(const double* a, const double* b, double* out)
    {
        for (int row = 0; row < 4; row++)
            for (int col = 0; col < 4; col++)
            {
                double sum = 0.0;
                for (int k = 0; k < 4; k++) sum += a[row * 4 + k] * b[k * 4 + col];
                out[row * 4 + col] = sum;
            }
    }

    /// Inverse of a 4x4 matrix by Gauss-Jordan elimination with partial pivoting.
    static void invert(const double* m, double* out)
    {
        double a[4][8];
        for (int row = 0; row < 4; row++)
            for (int col = 0; col < 4; col++)
            {
                a[row][col] = m[row * 4 + col];
                a[row][col + 4] = row == col ? 1.0 : 0.0;
            }
        for (int col = 0; col < 4; col++)
        {
            int pivot = col;
            for (int row = col + 1; row < 4; row++)
                if (std::fabs(a[row][col]) > std::fabs(a[pivot][col])) pivot = row;
            if (a[pivot][col] == 0.0) fail("the camera's view-projection matrix is singular");
            for (int k = 0; k < 8; k++) std::swap(a[col][k], a[pivot][k]);
            const double scale = 1.0 / a[col][col];
            for (int k = 0; k < 8; k++) a[col][k] *= scale;
            for (int row = 0; row < 4; row++)
            {
                if (row == col) continue;
                const double factor = a[row][col];
                for (int k = 0; k < 8; k++) a[row][k] -= factor * a[col][k];
            }
        }
        for (int row = 0; row < 4; row++)
            for (int col = 0; col < 4; col++) out[row * 4 + col] = a[row][col + 4];
    }

    void loadTrack()
    {
        if (track.samples == 0) return;
        uint32_t at = Track::kHeaderBytes;
        for (TrackRange& r : track.ranges)
        {
            r.recordOffset = at;
            at += r.bytes;
            const size_t size = r.kind == "uniform" ? (size_t)sceneBlock().size
                              : r.kind == "buffer" ? (buffers.count(r.id) ? (size_t)buffers.at(r.id).size : 0)
                              : r.kind == "geometry" ? geometryTransforms.size() * sizeof(float) : 0;
            if ((size_t)r.offset + r.bytes > size) fail(format("the track writes beyond its target (%s %u, offset %u, %u bytes)", r.kind.c_str(), r.id, r.offset, r.bytes));
            track.movesGeometry = track.movesGeometry || r.kind == "geometry";
        }
        const std::vector<char> file = readFile(dir + "/track.bin");
        if (at != track.recordBytes || file.size() != 20 + (size_t)track.samples * track.recordBytes || std::memcmp(file.data(), "NRTK", 4) != 0)
            fail("track.bin is not what replay.txt describes");
        track.data.assign(file.begin() + 20, file.end());
        std::printf("track: %u samples at %g per second (%g s), %zu ranges, %u bytes per sample%s\n", track.samples, track.rate, track.loopSeconds,
                    track.ranges.size(), track.recordBytes, track.movesGeometry ? ", instances move" : "");
    }

    void parseIndex()
    {
        std::ifstream index(dir + "/replay.txt");
        if (!index) fail("cannot read " + dir + "/replay.txt (run ohos/tools/bake_pack.py on the bake)");
        std::string line;
        while (std::getline(index, line))
        {
            std::istringstream in(line);
            std::string kind;
            in >> kind;
            if (kind == "frame")
            {
                in >> width >> height >> frameCount;
            }
            else if (kind == "buffer")
            {
                uint32_t id, structSize, load;
                uint64_t bytes;
                in >> id >> bytes >> structSize >> load;
                Buffer b;
                b.size = bytes;
                buffers[id] = b;
                bufferLoaded[id] = load != 0;
            }
            else if (kind == "texture")
            {
                uint32_t id, format, storage;
                std::string type;
                Texture t;
                in >> id >> type >> format >> t.bytesPerPixel >> t.width >> t.height >> t.depth >> t.mips >> t.layers >> storage;
                t.format = (VkFormat)format;
                t.cube = type == "Cube";
                t.storage = storage == 1;
                textures[id] = t;
                textureKept[id] = storage == 2;
            }
            else if (kind == "sampler")
            {
                uint32_t id, minFilter, magFilter, mipFilter, addressU, addressV, addressW, anisotropy;
                float lodBias, minLod, maxLod;
                in >> id >> minFilter >> magFilter >> mipFilter >> addressU >> addressV >> addressW >> anisotropy >> lodBias >> minLod >> maxLod;
                // Falcor: filtering Point 0 / Linear 1; addressing Wrap, Mirror, Clamp, Border, MirrorOnce.
                static const VkSamplerAddressMode modes[5] = {VK_SAMPLER_ADDRESS_MODE_REPEAT, VK_SAMPLER_ADDRESS_MODE_MIRRORED_REPEAT,
                                                              VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER,
                                                              VK_SAMPLER_ADDRESS_MODE_MIRROR_CLAMP_TO_EDGE};
                VkSamplerCreateInfo ci = {VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
                ci.minFilter = minFilter ? VK_FILTER_LINEAR : VK_FILTER_NEAREST;
                ci.magFilter = magFilter ? VK_FILTER_LINEAR : VK_FILTER_NEAREST;
                ci.mipmapMode = mipFilter ? VK_SAMPLER_MIPMAP_MODE_LINEAR : VK_SAMPLER_MIPMAP_MODE_NEAREST;
                ci.addressModeU = modes[std::min(addressU, 4u)];
                ci.addressModeV = modes[std::min(addressV, 4u)];
                ci.addressModeW = modes[std::min(addressW, 4u)];
                ci.anisotropyEnable = anisotropy > 1;
                ci.maxAnisotropy = (float)anisotropy;
                ci.mipLodBias = lodBias;
                ci.minLod = std::max(minLod, 0.0f);
                ci.maxLod = maxLod;
                VK_CHECK(vkCreateSampler(dev.device, &ci, nullptr, &samplers[id]));
            }
            else if (kind == "scene")
            {
                std::string what;
                in >> what;
                if (what == "vertices") in >> vertexBuffer >> vertexStride;
                else if (what == "indices") in >> indexBuffer;
            }
            else if (kind == "geometry")
            {
                Geometry g;
                in >> g.id >> g.tlasInstance >> g.geometryIndex >> g.vbOffset >> g.ibOffset >> g.vertexCount >> g.indexCount >> g.index16 >>
                    g.frontFaceCW >> g.opaque;
                for (float& f : g.transform) in >> f;
                geometry.push_back(g);
            }
            else if (kind == "pass")
            {
                Pass p;
                in >> p.name >> p.group[0] >> p.group[1] >> p.group[2];
                passOrder.push_back(p.name);
                passes[p.name] = p;
            }
            else if (kind == "rasterpass")
            {
                Pass p;
                in >> p.name;
                p.raster = true;
                passOrder.push_back(p.name);
                passes[p.name] = p;
            }
            else if (kind == "rasteropaque")
            {
                std::string passName;
                in >> passName;
                passes[passName].opaqueStage = true;
            }
            else if (kind == "input")
            {
                std::string passName, attribute;
                uint32_t location;
                in >> passName >> location >> attribute;
                passes[passName].inputs[attribute] = location;
            }
            else if (kind == "draw")
            {
                Call c;
                in >> c.step >> c.pass;
                c.dims[0] = c.dims[1] = c.dims[2] = 0;
                c.batch = "-";
                calls[c.step] = c;
                Step s;
                s.step = c.step;
                s.isCall = true;
                program.push_back(s);
            }
            else if (kind == "depth")
            {
                uint32_t step;
                in >> step;
                Call& c = calls[step];
                int write = 1, clear = 1;
                in >> c.depthFunc >> write >> clear >> c.depthWidth >> c.depthHeight;
                c.depthWrite = write != 0;
                c.depthClear = clear != 0;
            }
            else if (kind == "target")
            {
                uint32_t step, index, texture;
                std::array<float, 4> clear = {};
                in >> step >> index >> texture >> clear[0] >> clear[1] >> clear[2] >> clear[3];
                Call& c = calls[step];
                if (c.targets.size() <= index)
                {
                    c.targets.resize(index + 1, UINT32_MAX);
                    c.clears.resize(index + 1);
                }
                c.targets[index] = texture;
                c.clears[index] = clear;
            }
            else if (kind == "binding")
            {
                std::string passName;
                uint32_t type;
                Binding b;
                in >> passName >> b.set >> b.binding >> type >> b.count >> b.name;
                b.type = (VkDescriptorType)type;
                passes[passName].bindings.push_back(b);
            }
            else if (kind == "uniform")
            {
                std::string passName, block, member;
                uint32_t offset, size;
                in >> passName >> block >> member >> offset >> size;
                passes[passName].uniforms[block][member] = {offset, size};
            }
            else if (kind == "call")
            {
                Call c;
                in >> c.step >> c.pass >> c.dims[0] >> c.dims[1] >> c.dims[2] >> c.batch;
                calls[c.step] = c;
                Step s;
                s.step = c.step;
                s.isCall = true;
                program.push_back(s);
            }
            else if (kind == "element")
            {
                uint32_t step;
                Element e;
                in >> step >> e.set >> e.binding >> e.index >> e.kind;
                if (e.kind == "uniform") in >> e.id >> e.file;
                else if (e.kind != "accel" && e.kind != "null") in >> e.id;
                calls[step].elements.push_back(e);
            }
            else if (kind == "host")
            {
                Step s;
                in >> s.step;
                std::string word;
                while (in >> word) s.host.push_back(word);
                program.push_back(s);
            }
            else if (kind == "named")
            {
                std::string role;
                uint32_t id;
                in >> role >> id;
                named[role] = id;
            }
            else if (kind == "namedtexture")
            {
                std::string role;
                uint32_t id;
                in >> role >> id;
                namedTextures[role] = id;
            }
            else if (kind == "value")
            {
                std::string name;
                double value;
                in >> name >> value;
                values[name] = value;
            }
            else if (kind == "track")
            {
                in >> track.samples >> track.rate >> track.recordBytes >> track.loopSeconds;
            }
            else if (kind == "trackrange")
            {
                TrackRange r;
                in >> r.kind >> r.id >> r.offset >> r.bytes;
                track.ranges.push_back(r);
            }
        }
    }

    void createResources()
    {
        // Every storage buffer can also feed an acceleration structure build, be copied, and be bound as
        // vertices or indices of a draw (the scene's are: Bake::draw; without the usage the Maleoon loses the device).
        const VkBufferUsageFlags usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                                         VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | VK_BUFFER_USAGE_INDEX_BUFFER_BIT |
                                         VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR;
        size_t loadedBytes = 0, scratchBytes = 0;
        for (auto& [id, b] : buffers)
        {
            const VkDeviceSize size = std::max<VkDeviceSize>(b.size, 16);
            b = dev.makeBuffer(size, usage, true);
            std::memset(b.data, 0, (size_t)size);
            if (bufferLoaded[id])
            {
                // Straight into the buffer's memory: a baked diffuse GI table is hundreds of megabytes.
                const std::string path = dir + "/data/buffer" + std::to_string(id) + ".bin";
                std::ifstream f(path, std::ios::binary | std::ios::ate);
                if (!f) fail("cannot read " + path);
                const size_t bytes = std::min<size_t>((size_t)f.tellg(), (size_t)size);
                f.seekg(0);
                f.read(static_cast<char*>(b.data), (std::streamsize)bytes);
                if (!f.good()) fail("cannot read " + path);
                loadedBytes += bytes;
            }
            else
            {
                scratchBytes += (size_t)size;
            }
        }
        size_t textureBytes = 0;
        for (auto& [id, t] : textures)
        {
            // What a raster pass draws into is a colour attachment as well.
            bool attachment = false;
            for (const auto& [step, c] : calls)
                attachment = attachment || std::find(c.targets.begin(), c.targets.end(), id) != c.targets.end();
            Texture created = dev.makeTexture(t.format, t.bytesPerPixel, t.width, t.height, t.depth, t.mips, t.layers, t.cube, t.storage, attachment);
            if (t.storage || textureKept[id])
            {
                dev.initTexture(created, nullptr);   // an output, or the runtime's own: starts cleared
            }
            else
            {
                const std::vector<char> data = readFile(dir + "/data/texture" + std::to_string(id) + ".bin");
                dev.initTexture(created, &data);
                textureBytes += data.size();
            }
            t = created;
        }
        mDummyBuffer = dev.makeBuffer(4096, usage | VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, true);
        std::memset(mDummyBuffer.data, 0, 4096);
        mDummyTexture = dev.makeTexture(VK_FORMAT_R32G32B32A32_SFLOAT, 16, 1, 1, 1, 1, 1, false, true);
        dev.initTexture(mDummyTexture, nullptr);
        VkSamplerCreateInfo sci = {VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
        VK_CHECK(vkCreateSampler(dev.device, &sci, nullptr, &mDummySampler));
        std::printf("bake: %zu buffers (%.1f MB loaded, %.1f MB written by the passes), %zu textures (%.1f MB loaded), %zu samplers\n",
                    buffers.size(), loadedBytes / 1e6, scratchBytes / 1e6, textures.size(), textureBytes / 1e6, samplers.size());
    }

    VkAccelerationStructureKHR buildAS(VkAccelerationStructureTypeKHR type, const std::vector<VkAccelerationStructureGeometryKHR>& geometries,
                                       const std::vector<uint32_t>& primitiveCounts)
    {
        VkAccelerationStructureBuildGeometryInfoKHR info = {VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR};
        info.type = type;
        info.flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR;
        info.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
        info.geometryCount = (uint32_t)geometries.size();
        info.pGeometries = geometries.data();
        VkAccelerationStructureBuildSizesInfoKHR sizes = {VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR};
        dev.getBuildSizes(dev.device, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR, &info, primitiveCounts.data(), &sizes);

        mAccelerationStorage.push_back(dev.makeBuffer(
            sizes.accelerationStructureSize, VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT, false));
        VkAccelerationStructureCreateInfoKHR ci = {VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR};
        ci.buffer = mAccelerationStorage.back().buffer;
        ci.size = sizes.accelerationStructureSize;
        ci.type = type;
        VkAccelerationStructureKHR as;
        VK_CHECK(dev.createAS(dev.device, &ci, nullptr, &as));
        const std::string asName = format("bottom-level structure %zu", mAccelerationStorage.size());
        dev.nameObject(VK_OBJECT_TYPE_ACCELERATION_STRUCTURE_KHR, as, asName);
        dev.nameObject(mAccelerationStorage.back(), asName + " (storage)");

        Buffer scratch = dev.makeBuffer(sizes.buildScratchSize + 256, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT, false);
        info.dstAccelerationStructure = as;
        info.scratchData.deviceAddress = (dev.address(scratch) + 255) & ~VkDeviceAddress(255);
        std::vector<VkAccelerationStructureBuildRangeInfoKHR> ranges(geometries.size());
        for (size_t i = 0; i < ranges.size(); i++) ranges[i] = {primitiveCounts[i], 0, 0, 0};
        const VkAccelerationStructureBuildRangeInfoKHR* pRanges = ranges.data();
        VkCommandBuffer cb = dev.begin();
        dev.cmdBuildAS(cb, 1, &info, &pRanges);
        dev.submit(cb);
        dev.destroy(scratch);
        return as;
    }

    /// Falcor's layout: one bottom-level structure per top-level instance, its geometries in
    /// geometryIndex order, and the instance's custom index the global id of its first geometry,
    /// so that InstanceID() + GeometryIndex() of a hit is the global geometry instance id.
    void buildAccelerationStructures()
    {
        if (geometry.empty() || vertexBuffer == UINT32_MAX) fail("the bake has no geometry");
        const auto start = std::chrono::steady_clock::now();
        const VkDeviceAddress vertices = dev.address(buffers.at(vertexBuffer));
        const VkDeviceAddress indices = indexBuffer != UINT32_MAX ? dev.address(buffers.at(indexBuffer)) : 0;
        std::map<uint32_t, std::vector<Geometry>> instances;
        uint32_t maxId = 0;
        for (const Geometry& g : geometry)
        {
            instances[g.tlasInstance].push_back(g);
            maxId = std::max(maxId, g.id);
        }
        geometryTransforms.assign((size_t)(maxId + 1) * 12, 0.0f);
        for (const Geometry& g : geometry) std::memcpy(&geometryTransforms[(size_t)g.id * 12], g.transform, sizeof(float) * 12);

        uint64_t triangles = 0;
        for (auto& [index, list] : instances)
        {
            std::sort(list.begin(), list.end(), [](const Geometry& a, const Geometry& b) { return a.geometryIndex < b.geometryIndex; });
            std::vector<VkAccelerationStructureGeometryKHR> geometries;
            std::vector<uint32_t> counts;
            for (const Geometry& g : list)
            {
                VkAccelerationStructureGeometryKHR geo = {VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR};
                geo.geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR;
                geo.flags = g.opaque ? VK_GEOMETRY_OPAQUE_BIT_KHR : 0;
                auto& t = geo.geometry.triangles;
                t.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR;
                t.vertexFormat = VK_FORMAT_R32G32B32_SFLOAT;
                t.vertexData.deviceAddress = vertices + (VkDeviceAddress)g.vbOffset * vertexStride;
                t.vertexStride = vertexStride;
                t.maxVertex = g.vertexCount - 1;
                if (g.indexCount > 0)
                {
                    t.indexType = g.index16 ? VK_INDEX_TYPE_UINT16 : VK_INDEX_TYPE_UINT32;
                    t.indexData.deviceAddress = indices + (VkDeviceAddress)g.ibOffset * 4;
                }
                else
                {
                    t.indexType = VK_INDEX_TYPE_NONE_KHR;
                }
                geometries.push_back(geo);
                counts.push_back((g.indexCount > 0 ? g.indexCount : g.vertexCount) / 3);
                triangles += counts.back();
            }
            VkAccelerationStructureKHR blas = buildAS(VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR, geometries, counts);
            mBlas.push_back(blas);
            VkAccelerationStructureDeviceAddressInfoKHR addressInfo = {VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR};
            addressInfo.accelerationStructure = blas;
            VkAccelerationStructureInstanceKHR instance = {};
            instance.instanceCustomIndex = list[0].id;
            instance.mask = 0xff;
            instance.flags = list[0].frontFaceCW ? VK_GEOMETRY_INSTANCE_TRIANGLE_FRONT_COUNTERCLOCKWISE_BIT_KHR : 0;
            instance.accelerationStructureReference = dev.getASAddress(dev.device, &addressInfo);
            mTlasInstances.push_back(instance);
            mTlasGeometry.push_back(list[0].id);
        }
        mTlasInstanceBuffer = dev.makeBuffer(
            mTlasInstances.size() * sizeof(VkAccelerationStructureInstanceKHR),
            VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT, true);
        buildTlas();
        std::printf("acceleration structures: %zu geometries, %llu triangles, %zu instances, built in %.1f ms\n", geometry.size(),
                    (unsigned long long)triangles, mTlasInstances.size(), msSince(start));
    }

    /// Builds the top-level structure from the current geometry transforms: the first time, and
    /// again, into the same structure, whenever instances have moved. The GPU must be idle.
    void buildTlas()
    {
        for (size_t i = 0; i < mTlasInstances.size(); i++)
            std::memcpy(mTlasInstances[i].transform.matrix, &geometryTransforms[(size_t)mTlasGeometry[i] * 12], sizeof(float) * 12);
        std::memcpy(mTlasInstanceBuffer.data, mTlasInstances.data(), (size_t)mTlasInstanceBuffer.size);

        VkAccelerationStructureGeometryKHR geo = {VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR};
        geo.geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR;
        geo.geometry.instances.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR;
        geo.geometry.instances.data.deviceAddress = dev.address(mTlasInstanceBuffer);
        VkAccelerationStructureBuildGeometryInfoKHR info = {VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR};
        info.type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR;
        info.flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR;
        info.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
        info.geometryCount = 1;
        info.pGeometries = &geo;
        const uint32_t count = (uint32_t)mTlasInstances.size();
        if (tlas == VK_NULL_HANDLE)
        {
            VkAccelerationStructureBuildSizesInfoKHR sizes = {VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR};
            dev.getBuildSizes(dev.device, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR, &info, &count, &sizes);
            mAccelerationStorage.push_back(dev.makeBuffer(
                sizes.accelerationStructureSize, VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT, false));
            VkAccelerationStructureCreateInfoKHR ci = {VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR};
            ci.buffer = mAccelerationStorage.back().buffer;
            ci.size = sizes.accelerationStructureSize;
            ci.type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR;
            VK_CHECK(dev.createAS(dev.device, &ci, nullptr, &tlas));
            mTlasScratch = dev.makeBuffer(sizes.buildScratchSize + 256, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT, false);
            dev.nameObject(VK_OBJECT_TYPE_ACCELERATION_STRUCTURE_KHR, tlas, "top-level structure");
            dev.nameObject(mAccelerationStorage.back(), "top-level structure (storage)");
            dev.nameObject(mTlasScratch, "top-level structure (build scratch)");
            dev.nameObject(mTlasInstanceBuffer, "top-level structure (instances)");
        }
        info.dstAccelerationStructure = tlas;
        info.scratchData.deviceAddress = (dev.address(mTlasScratch) + 255) & ~VkDeviceAddress(255);
        const VkAccelerationStructureBuildRangeInfoKHR range = {count, 0, 0, 0};
        const VkAccelerationStructureBuildRangeInfoKHR* pRange = &range;
        VkCommandBuffer cb = dev.begin("TLAS rebuild");
        dev.cmdBuildAS(cb, 1, &info, &pRange);
        dev.submit(cb);
    }

    /// The scene's blocks are the same data in every call: one buffer for all of them, so that the
    /// camera is updated in one place. A pass's own block belongs to the call: the same pass runs
    /// with different values at different points of the frame.
    static std::string uniformKey(const Call& c, const std::string& block)
    {
        return block.rfind("gScene", 0) == 0 ? block : "call" + std::to_string(c.step) + ":" + block;
    }

    void allocateSets(const Pass& p, std::vector<VkDescriptorSet>& sets)
    {
        sets.resize(p.setLayouts.size());
        for (size_t set = 0; set < p.setLayouts.size(); set++)
        {
            VkDescriptorSetAllocateInfo da = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
            da.descriptorPool = mPool;
            da.descriptorSetCount = 1;
            da.pSetLayouts = &p.setLayouts[set];
            VK_CHECK(vkAllocateDescriptorSets(dev.device, &da, &sets[set]));
        }
    }

public:
    /// The buffer or texture a role or id stands for in the calls recorded now: its second instance while
    /// `twin` is set and it has one.
    Buffer& bufferNow(const std::string& role)
    {
        auto it = named.find(role);
        if (it == named.end()) fail("the bake has no buffer named " + role);
        auto second = bufferTwin.find(it->second);
        return buffers.at(twin && second != bufferTwin.end() ? second->second : it->second);
    }
    Texture& textureNow(uint32_t id)
    {
        auto second = textureTwin.find(id);
        return textures.at(twin && second != textureTwin.end() ? second->second : id);
    }

    /// Makes a second instance of the given textures and buffers (starting cleared) and, for every call that
    /// binds one of them, descriptor sets with the second instances; a raster pass that draws into one gets
    /// a second framebuffer. Afterwards `twin` chooses the instances for what is recorded. For a frame whose
    /// first passes are handed to the GPU while the frame before it still reads its own G-buffer
    /// (Runtime, Settings::earlyNextFrame). Nothing may be on the GPU while this runs.
    void makeTwins(const std::set<uint32_t>& textureIds, const std::set<uint32_t>& bufferIds)
    {
        const VkBufferUsageFlags usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                                         VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | VK_BUFFER_USAGE_INDEX_BUFFER_BIT |
                                         VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR;
        for (uint32_t id : bufferIds)
        {
            if (bufferTwin.count(id) != 0) continue;
            if (bufferSwap.count(id) != 0) fail("makeTwins: a buffer of a ping-pong pair");
            const uint32_t second = buffers.rbegin()->first + 1;
            Buffer b = dev.makeBuffer(std::max<VkDeviceSize>(buffers.at(id).size, 16), usage, true);
            std::memset(b.data, 0, (size_t)b.size);
            buffers[second] = b;
            bufferLoaded[second] = false;
            bufferTwin[id] = second;
            if (bufferNames.count(id) != 0) dev.nameObject(b, bufferNames.at(id) + ", second instance");
        }
        for (uint32_t id : textureIds)
        {
            if (textureTwin.count(id) != 0) continue;
            const Texture& t = textures.at(id);
            bool attachment = false;
            for (const auto& [step, c] : calls)
                attachment = attachment || std::find(c.targets.begin(), c.targets.end(), id) != c.targets.end();
            const uint32_t second = textures.rbegin()->first + 1;
            Texture created = dev.makeTexture(t.format, t.bytesPerPixel, t.width, t.height, t.depth, t.mips, t.layers, t.cube, t.storage, attachment);
            dev.initTexture(created, nullptr);
            textures[second] = created;
            textureKept[second] = true;
            textureTwin[id] = second;
            if (textureNames.count(id) != 0) dev.nameObject(created, textureNames.at(id) + ", second instance");
        }
        for (auto& [step, c] : calls)
        {
            bool binds = false;
            for (const Element& e : c.elements)
                binds = binds || (e.kind == "buffer" && bufferTwin.count(e.id) != 0) || (e.kind == "texture" && textureTwin.count(e.id) != 0);
            if (!binds || !c.twinSets.empty()) continue;
            Pass& p = passes.at(c.pass);
            allocateSets(p, c.twinSets);
            writeDescriptors(p, c, c.twinSets, false, true);
            if (swaps(c))
            {
                allocateSets(p, c.twinAltSets);
                writeDescriptors(p, c, c.twinAltSets, true, true);
            }
        }
        for (auto& [name, p] : passes)
        {
            if (!p.raster || p.framebufferTwin) continue;
            const Call* draw = nullptr;
            for (const auto& [step, c] : calls)
                if (c.pass == name) draw = &c;
            bool any = false;
            std::vector<VkImageView> views;
            for (uint32_t i = 0; draw && i < p.targetCount; i++)
            {
                any = any || textureTwin.count(draw->targets[i]) != 0;
                const auto second = textureTwin.find(draw->targets[i]);
                views.push_back(textures.at(second != textureTwin.end() ? second->second : draw->targets[i]).storageView);
            }
            if (!any) continue;
            views.insert(views.end(), p.framebufferExtraViews.begin(), p.framebufferExtraViews.end());
            VkFramebufferCreateInfo fb = {VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO};
            fb.renderPass = p.renderPass;
            fb.attachmentCount = (uint32_t)views.size();
            fb.pAttachments = views.data();
            fb.width = p.width;
            fb.height = p.height;
            fb.layers = 1;
            VK_CHECK(vkCreateFramebuffer(dev.device, &fb, nullptr, &p.framebufferTwin));
            dev.nameObject(VK_OBJECT_TYPE_FRAMEBUFFER, p.framebufferTwin, p.name + " targets, second instances");
        }
    }

private:
    /// Whether a call binds a buffer of a ping-pong pair.
    bool swaps(const Call& c) const
    {
        for (const Element& e : c.elements)
            if (e.kind == "buffer" && bufferSwap.count(e.id) != 0) return true;
        return false;
    }

    void createPasses()
    {
        // One pool for the descriptor sets of every call (two groups for a call with swapped pairs).
        std::map<VkDescriptorType, uint32_t> totals;
        uint32_t setCount = 0;
        for (auto& [step, c] : calls)
        {
            const uint32_t groups = (swaps(c) ? 2 : 1) * 2;   // and each again for the second instances (makeTwins)
            uint32_t maxSet = 0;
            for (const Binding& b : passes.at(c.pass).bindings)
            {
                totals[b.type] += b.count * groups;
                maxSet = std::max(maxSet, b.set);
            }
            setCount += (maxSet + 1) * groups;
        }
        std::vector<VkDescriptorPoolSize> sizes;
        for (auto& [type, count] : totals) sizes.push_back({type, count});
        VkDescriptorPoolCreateInfo pci = {VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        pci.maxSets = setCount;
        pci.poolSizeCount = (uint32_t)sizes.size();
        pci.pPoolSizes = sizes.data();
        VK_CHECK(vkCreateDescriptorPool(dev.device, &pci, nullptr, &mPool));

        double totalMs = 0.0;
        for (const std::string& name : passOrder)
        {
            Pass& p = passes[name];
            uint32_t maxSet = 0;
            for (const Binding& b : p.bindings) maxSet = std::max(maxSet, b.set);
            p.setLayouts.resize(maxSet + 1);
            for (uint32_t set = 0; set <= maxSet; set++)
            {
                std::vector<VkDescriptorSetLayoutBinding> layoutBindings;
                for (const Binding& b : p.bindings)
                    if (b.set == set)
                        layoutBindings.push_back({b.binding, b.type, b.count,
                                                  p.raster ? VkShaderStageFlags(VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT)
                                                           : VkShaderStageFlags(VK_SHADER_STAGE_COMPUTE_BIT), nullptr});
                VkDescriptorSetLayoutCreateInfo sl = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
                sl.bindingCount = (uint32_t)layoutBindings.size();
                sl.pBindings = layoutBindings.data();
                VK_CHECK(vkCreateDescriptorSetLayout(dev.device, &sl, nullptr, &p.setLayouts[set]));
            }
            VkPipelineLayoutCreateInfo pl = {VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
            pl.setLayoutCount = (uint32_t)p.setLayouts.size();
            pl.pSetLayouts = p.setLayouts.data();
            VK_CHECK(vkCreatePipelineLayout(dev.device, &pl, nullptr, &p.layout));

            if (p.raster)
            {
                const auto start = std::chrono::steady_clock::now();
                createRasterPipeline(p);
                p.createMs = msSince(start);
                totalMs += p.createMs;
                continue;
            }
            const std::vector<char> code = readFile(dir + "/spirv/" + name + ".spv");
            VkShaderModuleCreateInfo sm = {VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
            sm.codeSize = code.size();
            sm.pCode = reinterpret_cast<const uint32_t*>(code.data());
            VkShaderModule module;
            VK_CHECK(vkCreateShaderModule(dev.device, &sm, nullptr, &module));
            VkComputePipelineCreateInfo ci = {VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
            ci.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_COMPUTE_BIT, module, "main", nullptr};
            ci.layout = p.layout;
            if (dev.pipelineStats) ci.flags |= VK_PIPELINE_CREATE_CAPTURE_STATISTICS_BIT_KHR;   // DIAG
            const auto start = std::chrono::steady_clock::now();
            VK_CHECK(vkCreateComputePipelines(dev.device, VK_NULL_HANDLE, 1, &ci, nullptr, &p.pipeline));
            p.createMs = msSince(start);
            totalMs += p.createMs;
            dev.nameObject(VK_OBJECT_TYPE_PIPELINE, p.pipeline, name);
            if (std::getenv("NCR_BIND_DIAG")) std::printf("diag: pipeline %s created in %.0f ms (%zu bytes of SPIR-V)\n", name.c_str(), p.createMs, code.size());
            if (dev.pipelineStats) dev.printPipelineStats(p.pipeline, name);
            vkDestroyShaderModule(dev.device, module, nullptr);
        }
        for (auto& [step, c] : calls)
        {
            Pass& p = passes.at(c.pass);
            allocateSets(p, c.sets);
            writeDescriptors(p, c, c.sets, false, false);
            if (swaps(c))
            {
                allocateSets(p, c.altSets);
                writeDescriptors(p, c, c.altSets, true, false);
            }
        }
        std::printf("pipelines: %zu passes created in %.0f ms; %zu calls in the recorded frame\n", passOrder.size(), totalMs, calls.size());
        if (const char* e = std::getenv("NCR_BIND_EXPERIMENT"); e && *e) bindExperiment(e);
        if (const char* k = std::getenv("NCR_KEEPALIVE"); k && *k)
        {
            // DIAG: one command buffer that binds the named pipelines, never submitted and never freed.
            VkCommandBufferAllocateInfo ai = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
            ai.commandPool = dev.pool;
            ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
            ai.commandBufferCount = 1;
            VK_CHECK(vkAllocateCommandBuffers(dev.device, &ai, &mKeepAlive));
            VkCommandBufferBeginInfo bi = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
            VK_CHECK(vkBeginCommandBuffer(mKeepAlive, &bi));
            std::stringstream names(k);
            std::string n;
            while (std::getline(names, n, ','))
            {
                const int64_t a = Timeline::now();
                vkCmdBindPipeline(mKeepAlive, VK_PIPELINE_BIND_POINT_COMPUTE, passes.at(n).pipeline);
                std::printf("keepalive: bound %s in %.3f ms\n", n.c_str(), (Timeline::now() - a) / 1e6);
            }
            VK_CHECK(vkEndCommandBuffer(mKeepAlive));
        }
    }

    /// DIAG (temporary): when does binding a pipeline cost kernel time, and how much memory goes with it.
    void bindExperiment(const std::string& passName)
    {
#if defined(__OHOS__) || defined(__linux__)
        Pass& p = passes.at(passName);
        auto memAvailable = []() {
            long long kb = -1;
            if (FILE* f = std::fopen("/proc/meminfo", "r"))
            {
                char line[256];
                while (std::fgets(line, sizeof(line), f))
                    if (std::sscanf(line, "MemAvailable: %lld kB", &kb) == 1) break;
                std::fclose(f);
            }
            return kb;
        };
        auto bindTimed = [&](VkCommandBuffer cb, const char* what) {
            const long long m0 = memAvailable();
            timespec c0 = {}, c1 = {};
            clock_gettime(CLOCK_THREAD_CPUTIME_ID, &c0);
            const int64_t w0 = Timeline::now();
            vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p.pipeline);
            const int64_t w1 = Timeline::now();
            clock_gettime(CLOCK_THREAD_CPUTIME_ID, &c1);
            const long long m1 = memAvailable();
            std::printf("bindexp %-44s bind %8.3f ms (thread cpu %8.3f ms), MemAvailable %+.1f MB\n", what, (w1 - w0) / 1e6,
                        (c1.tv_sec - c0.tv_sec) * 1e3 + (c1.tv_nsec - c0.tv_nsec) / 1e6, (m1 - m0) / 1024.0);
        };
        auto fresh = [&]() {
            VkCommandBufferAllocateInfo ai = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
            ai.commandPool = dev.pool;
            ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
            ai.commandBufferCount = 1;
            VkCommandBuffer cb;
            VK_CHECK(vkAllocateCommandBuffers(dev.device, &ai, &cb));
            VkCommandBufferBeginInfo bi = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
            VK_CHECK(vkBeginCommandBuffer(cb, &bi));
            return cb;
        };
        auto submitTimed = [&](VkCommandBuffer cb, const char* what) {
            VkFenceCreateInfo fi = {VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
            VkFence fence;
            VK_CHECK(vkCreateFence(dev.device, &fi, nullptr, &fence));
            VkSubmitInfo si = {VK_STRUCTURE_TYPE_SUBMIT_INFO};
            si.commandBufferCount = 1;
            si.pCommandBuffers = &cb;
            const long long m0 = memAvailable();
            const int64_t w0 = Timeline::now();
            VK_CHECK(vkQueueSubmit(dev.queue, 1, &si, fence));
            const int64_t w1 = Timeline::now();
            VK_CHECK(vkWaitForFences(dev.device, 1, &fence, VK_TRUE, 10ull * 1000 * 1000 * 1000));
            const int64_t w2 = Timeline::now();
            std::printf("bindexp %-44s submit %8.3f ms, wait %8.3f ms, MemAvailable %+.1f MB\n", what, (w1 - w0) / 1e6, (w2 - w1) / 1e6,
                        (memAvailable() - m0) / 1024.0);
            vkDestroyFence(dev.device, fence, nullptr);
        };
        std::printf("bindexp pass %s, MemAvailable %.1f MB\n", passName.c_str(), memAvailable() / 1024.0);
        // A. Alternating with another pass in fresh command buffers, both with real dispatches.
        if (const char* other = std::getenv("NCR_BIND_ALTERNATE"); other && *other)
        {
            auto run = [&](const std::string& name, const char* what) {
                Pass& q = passes.at(name);
                Call* c = nullptr;
                for (auto& [step, x] : calls)
                    if (x.pass == name && !c) c = &x;
                VkCommandBuffer x = fresh();
                const long long m0 = memAvailable();
                const int64_t w0 = Timeline::now();
                vkCmdBindPipeline(x, VK_PIPELINE_BIND_POINT_COMPUTE, q.pipeline);
                const int64_t w1 = Timeline::now();
                std::printf("bindexp %-44s bind %8.3f ms, MemAvailable %+.1f MB\n", what, (w1 - w0) / 1e6, (memAvailable() - m0) / 1024.0);
                if (c)
                {
                    vkCmdBindDescriptorSets(x, VK_PIPELINE_BIND_POINT_COMPUTE, q.layout, 0, (uint32_t)c->sets.size(), c->sets.data(), 0, nullptr);
                    vkCmdDispatch(x, (c->dims[0] + q.group[0] - 1) / q.group[0], (c->dims[1] + q.group[1] - 1) / q.group[1], (c->dims[2] + q.group[2] - 1) / q.group[2]);
                }
                VK_CHECK(vkEndCommandBuffer(x));
                submitTimed(x, format("%s submitted", name.c_str()).c_str());
                vkFreeCommandBuffers(dev.device, dev.pool, 1, &x);
            };
            for (int i = 0; i < 5; i++)
            {
                run(other, format("A%d: %s", i, other).c_str());
                run(passName, format("A%d: %s after %s", i, passName.c_str(), other).c_str());
            }
        }
        // V. The frame's order: ClusterReproject's dispatch, the counters' fill, then the bind of this pass.
        if (const char* v = std::getenv("NCR_BIND_VARIANTS"); v && *v == '1')
        {
            Call* reproject = nullptr;
            Call* self = nullptr;
            for (auto& [step, c] : calls)
            {
                if (c.pass == "ClusterReproject" && !reproject) reproject = &c;
                if (c.pass == passName && !self) self = &c;
            }
            auto fill = [&](VkCommandBuffer x) {
                if (!hasBuffer("cluster.farValidationStats")) return;
                vkCmdFillBuffer(x, buffer("cluster.farValidationStats").buffer, 0, VK_WHOLE_SIZE, 0);
                VkMemoryBarrier barrier = {VK_STRUCTURE_TYPE_MEMORY_BARRIER};
                barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
                vkCmdPipelineBarrier(x, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &barrier, 0, nullptr, 0, nullptr);
            };
            for (int round = 0; round < 3; round++)
            {
                for (int variant = 0; variant < 4; variant++)
                {
                    VkCommandBuffer x = fresh();
                    const char* names[4] = {"bind first", "after ClusterReproject", "after the fill", "after ClusterReproject + fill"};
                    if ((variant == 1 || variant == 3) && reproject) dispatch(x, *reproject, reproject->dims[0], reproject->dims[1], reproject->dims[2]);
                    if (variant >= 2) fill(x);
                    bindTimed(x, format("V%d.%d %s", round, variant, names[variant]).c_str());
                    if (self)
                    {
                        vkCmdBindDescriptorSets(x, VK_PIPELINE_BIND_POINT_COMPUTE, p.layout, 0, (uint32_t)self->sets.size(), self->sets.data(), 0, nullptr);
                        vkCmdDispatch(x, (self->dims[0] + p.group[0] - 1) / p.group[0], (self->dims[1] + p.group[1] - 1) / p.group[1],
                                      (self->dims[2] + p.group[2] - 1) / p.group[2]);
                    }
                    VK_CHECK(vkEndCommandBuffer(x));
                    submitTimed(x, format("V%d.%d submitted", round, variant).c_str());
                    vkFreeCommandBuffers(dev.device, dev.pool, 1, &x);
                }
            }
        }
        // 0. With real dispatches of the pass's first recorded call: bind, dispatch, submit, wait, free; again.
        Call* call = nullptr;
        for (auto& [step, c] : calls)
            if (c.pass == passName && !call) call = &c;
        if (call)
        {
            const int repeats = std::getenv("NCR_BIND_EXPERIMENT_REPEATS") ? std::atoi(std::getenv("NCR_BIND_EXPERIMENT_REPEATS")) : 6;
            for (int i = 0; i < repeats; i++)
            {
                VkCommandBuffer x = fresh();
                bindTimed(x, format("E%d: fresh, bind before dispatch", i).c_str());
                vkCmdBindDescriptorSets(x, VK_PIPELINE_BIND_POINT_COMPUTE, p.layout, 0, (uint32_t)call->sets.size(), call->sets.data(), 0, nullptr);
                const uint32_t g[3] = {(call->dims[0] + p.group[0] - 1) / p.group[0], (call->dims[1] + p.group[1] - 1) / p.group[1],
                                       (call->dims[2] + p.group[2] - 1) / p.group[2]};
                vkCmdDispatch(x, g[0], g[1], g[2]);
                VK_CHECK(vkEndCommandBuffer(x));
                submitTimed(x, format("E%d: dispatch %ux%ux%u groups", i, g[0], g[1], g[2]).c_str());
                vkFreeCommandBuffers(dev.device, dev.pool, 1, &x);
                if (i == 2)
                {
                    VkCommandBuffer y = fresh();
                    bindTimed(y, "E: fresh, bind only, after a dispatch");
                    VK_CHECK(vkEndCommandBuffer(y));
                    vkFreeCommandBuffers(dev.device, dev.pool, 1, &y);
                    VkCommandBuffer z = fresh();
                    bindTimed(z, "E: fresh, bind only, again");
                    VK_CHECK(vkEndCommandBuffer(z));
                    vkFreeCommandBuffers(dev.device, dev.pool, 1, &z);
                }
                if (i == 3) std::this_thread::sleep_for(std::chrono::milliseconds(200));
            }
        }
        // 1. A command buffer, bound once, ended, submitted three times without recording again.
        VkCommandBuffer a = fresh();
        bindTimed(a, "A: first bind in a fresh command buffer");
        bindTimed(a, "A: second bind, same command buffer");
        VK_CHECK(vkEndCommandBuffer(a));
        submitTimed(a, "A: submitted (1)");
        submitTimed(a, "A: submitted again (2)");
        submitTimed(a, "A: submitted again (3)");
        // 2. Another command buffer while A is alive.
        VkCommandBuffer b = fresh();
        bindTimed(b, "B: fresh command buffer while A is alive");
        VK_CHECK(vkEndCommandBuffer(b));
        // 3. A freed, then a new one; then the same after a pause.
        vkFreeCommandBuffers(dev.device, dev.pool, 1, &a);
        VkCommandBuffer c = fresh();
        bindTimed(c, "C: fresh after A was freed (B alive)");
        VK_CHECK(vkEndCommandBuffer(c));
        vkFreeCommandBuffers(dev.device, dev.pool, 1, &b);
        vkFreeCommandBuffers(dev.device, dev.pool, 1, &c);
        for (int pause : {0, 0, 20, 100, 300})
        {
            if (pause) std::this_thread::sleep_for(std::chrono::milliseconds(pause));
            VkCommandBuffer d = fresh();
            bindTimed(d, format("D: fresh, all freed, after %d ms", pause).c_str());
            VK_CHECK(vkEndCommandBuffer(d));
            vkFreeCommandBuffers(dev.device, dev.pool, 1, &d);
        }
        // 4. Every other pass once, fresh command buffers, for comparison.
        for (auto& [name, q] : passes)
        {
            if (q.raster || !q.pipeline) continue;
            VkCommandBuffer x = fresh();
            const long long m0 = memAvailable();
            const int64_t w0 = Timeline::now();
            vkCmdBindPipeline(x, VK_PIPELINE_BIND_POINT_COMPUTE, q.pipeline);
            const int64_t w1 = Timeline::now();
            std::printf("bindexp other %-26s bind %8.3f ms, MemAvailable %+.1f MB\n", name.c_str(), (w1 - w0) / 1e6, (memAvailable() - m0) / 1024.0);
            VK_CHECK(vkEndCommandBuffer(x));
            vkFreeCommandBuffers(dev.device, dev.pool, 1, &x);
        }
#endif
    }

    /// The graphics pipeline of a baked raster pass, with the render pass and framebuffer of the textures
    /// its draw was recorded with. The vertex stage reads Falcor's vertex layout: per vertex the scene's
    /// packed vertices (position at byte 0, texture coordinate at byte 24), per instance the geometry
    /// instance's id, which a draw selects with its first instance.
    void createRasterPipeline(Pass& p)
    {
        const Call* draw = nullptr;
        for (const auto& [step, c] : calls)
            if (c.pass == p.name) draw = &c;
        if (!draw) fail(p.name + ": the bake records no draw for this raster pass");
        if (vertexBuffer == UINT32_MAX) fail(p.name + ": the bake has no scene vertices to draw");
        p.targetCount = (uint32_t)draw->targets.size();   // none: a depth pre-pass
        p.width = draw->depthWidth;
        p.height = draw->depthHeight;
        if (p.targetCount > dev.maxColorAttachments)
            fail(format("%s draws into %u targets, the device has %u colour attachments", p.name.c_str(), p.targetCount, dev.maxColorAttachments));
        std::vector<VkImageView> views;
        std::vector<VkAttachmentDescription> attachments;
        std::vector<VkAttachmentReference> colorRefs;
        for (uint32_t i = 0; i < p.targetCount; i++)
        {
            if (draw->targets[i] == UINT32_MAX) fail(format("%s: no texture recorded for target %u", p.name.c_str(), i));
            const Texture& t = textures.at(draw->targets[i]);
            p.width = t.width;
            p.height = t.height;
            views.push_back(t.storageView);
            // A target stays in GENERAL, the layout the compute passes read and write it in.
            VkAttachmentDescription a = {};
            a.format = t.format;
            a.samples = VK_SAMPLE_COUNT_1_BIT;
            a.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
            a.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
            a.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
            a.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
            a.initialLayout = a.finalLayout = VK_IMAGE_LAYOUT_GENERAL;
            attachments.push_back(a);
            colorRefs.push_back({i, VK_IMAGE_LAYOUT_GENERAL});
        }

        if (p.width == 0 || p.height == 0) fail(p.name + ": the bake records no size for this raster pass");

        // One depth buffer for all raster passes of the bake: a draw either clears it or goes on from what
        // the draw before it left (the G-buffer draw after the depth pre-pass).
        if (!depthImage)
        {
            for (VkFormat candidate : {VK_FORMAT_D32_SFLOAT, VK_FORMAT_X8_D24_UNORM_PACK32, VK_FORMAT_D24_UNORM_S8_UINT, VK_FORMAT_D16_UNORM})
            {
                VkFormatProperties properties;
                vkGetPhysicalDeviceFormatProperties(dev.physical, candidate, &properties);
                if (properties.optimalTilingFeatures & VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT)
                {
                    depthFormat = candidate;
                    break;
                }
            }
            if (depthFormat == VK_FORMAT_UNDEFINED) fail(p.name + ": the device has no depth format");
            VkImageCreateInfo ici = {VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
            ici.imageType = VK_IMAGE_TYPE_2D;
            ici.format = depthFormat;
            ici.extent = {p.width, p.height, 1};
            ici.mipLevels = ici.arrayLayers = 1;
            ici.samples = VK_SAMPLE_COUNT_1_BIT;
            ici.tiling = VK_IMAGE_TILING_OPTIMAL;
            ici.usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT;
            VK_CHECK(vkCreateImage(dev.device, &ici, nullptr, &depthImage));
            VkMemoryRequirements requirements;
            vkGetImageMemoryRequirements(dev.device, depthImage, &requirements);
            VkMemoryAllocateInfo allocate = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
            allocate.allocationSize = requirements.size;
            allocate.memoryTypeIndex = dev.memoryType(requirements.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
            VK_CHECK(vkAllocateMemory(dev.device, &allocate, nullptr, &depthMemory));
            VK_CHECK(vkBindImageMemory(dev.device, depthImage, depthMemory, 0));
            VkImageViewCreateInfo vi = {VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
            vi.image = depthImage;
            vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
            vi.format = depthFormat;
            vi.subresourceRange = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1};
            VK_CHECK(vkCreateImageView(dev.device, &vi, nullptr, &depthView));
            depthWidth = p.width;
            depthHeight = p.height;
            dev.nameObject(VK_OBJECT_TYPE_IMAGE, depthImage, "depth of the raster passes");
            dev.nameObject(VK_OBJECT_TYPE_IMAGE_VIEW, depthView, "depth of the raster passes");
        }
        if (depthWidth != p.width || depthHeight != p.height)
            fail(format("%s draws %ux%u pixels, the bake's depth buffer has %ux%u", p.name.c_str(), p.width, p.height, depthWidth, depthHeight));
        views.push_back(depthView);
        VkAttachmentDescription depthAttachment = {};
        depthAttachment.format = depthFormat;
        depthAttachment.samples = VK_SAMPLE_COUNT_1_BIT;
        depthAttachment.loadOp = draw->depthClear ? VK_ATTACHMENT_LOAD_OP_CLEAR : VK_ATTACHMENT_LOAD_OP_LOAD;
        // Depth goes back to memory only if the next draw of the frame goes on from it (the G-buffer draw
        // after a depth pre-pass).
        bool depthUsedLater = false;
        for (const auto& [step, c] : calls)
        {
            if (step <= draw->step || !passes.at(c.pass).raster) continue;
            depthUsedLater = !c.depthClear;
            break;
        }
        depthAttachment.storeOp = depthUsedLater ? VK_ATTACHMENT_STORE_OP_STORE : VK_ATTACHMENT_STORE_OP_DONT_CARE;
        depthAttachment.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        depthAttachment.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
        depthAttachment.initialLayout = draw->depthClear ? VK_IMAGE_LAYOUT_UNDEFINED : VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
        depthAttachment.finalLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
        attachments.push_back(depthAttachment);
        const VkAttachmentReference depthRef = {p.targetCount, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL};

        VkSubpassDescription subpass = {};
        subpass.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
        subpass.colorAttachmentCount = p.targetCount;
        subpass.pColorAttachments = p.targetCount ? colorRefs.data() : nullptr;
        subpass.pDepthStencilAttachment = &depthRef;
        // Compute passes and copies touch the targets before the draw, and compute passes read them after it;
        // the depth buffer goes from one raster pass to the next.
        const VkPipelineStageFlags depthStages = VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT;
        const VkAccessFlags depthAccess = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
        VkSubpassDependency dependencies[2] = {};
        dependencies[0].srcSubpass = VK_SUBPASS_EXTERNAL;
        dependencies[0].dstSubpass = 0;
        dependencies[0].srcStageMask = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT | depthStages;
        dependencies[0].dstStageMask = VK_PIPELINE_STAGE_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT |
                                       VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
        dependencies[0].srcAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT |
                                        VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
        dependencies[0].dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | depthAccess;
        dependencies[1].srcSubpass = 0;
        dependencies[1].dstSubpass = VK_SUBPASS_EXTERNAL;
        dependencies[1].srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | depthStages;
        dependencies[1].dstStageMask = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT | depthStages;
        dependencies[1].srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
        dependencies[1].dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT | depthAccess;
        VkRenderPassCreateInfo rp = {VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO};
        rp.attachmentCount = (uint32_t)attachments.size();
        rp.pAttachments = attachments.data();
        rp.subpassCount = 1;
        rp.pSubpasses = &subpass;
        rp.dependencyCount = 2;
        rp.pDependencies = dependencies;
        VK_CHECK(vkCreateRenderPass(dev.device, &rp, nullptr, &p.renderPass));
        VkFramebufferCreateInfo fb = {VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO};
        fb.renderPass = p.renderPass;
        fb.attachmentCount = (uint32_t)views.size();
        fb.pAttachments = views.data();
        fb.width = p.width;
        fb.height = p.height;
        fb.layers = 1;
        VK_CHECK(vkCreateFramebuffer(dev.device, &fb, nullptr, &p.framebuffer));
        p.framebufferExtraViews.assign(views.begin() + p.targetCount, views.end());
        dev.nameObject(VK_OBJECT_TYPE_RENDER_PASS, p.renderPass, p.name);
        dev.nameObject(VK_OBJECT_TYPE_FRAMEBUFFER, p.framebuffer, p.name + " targets");

        // The geometry instance ids, one per instance: a draw's first instance picks its own.
        uint32_t maxId = 0;
        for (const Geometry& g : geometry) maxId = std::max(maxId, g.id);
        p.instanceIds = dev.makeBuffer((VkDeviceSize)(maxId + 1) * 4, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, true);
        for (uint32_t i = 0; i <= maxId; i++) p.instanceIds.as<uint32_t>()[i] = i;
        dev.nameObject(p.instanceIds, p.name + " instance ids");

        VkShaderModule modules[2];
        const char* stages[2] = {".vs.spv", ".ps.spv"};
        for (int i = 0; i < 2; i++)
        {
            const std::vector<char> code = readFile(dir + "/spirv/" + p.name + stages[i]);
            VkShaderModuleCreateInfo sm = {VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
            sm.codeSize = code.size();
            sm.pCode = reinterpret_cast<const uint32_t*>(code.data());
            VK_CHECK(vkCreateShaderModule(dev.device, &sm, nullptr, &modules[i]));
        }
        VkPipelineShaderStageCreateInfo stageInfos[2] = {
            {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT, modules[0], "main", nullptr},
            {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_FRAGMENT_BIT, modules[1], "main", nullptr}};
        // Falcor's PackedStaticVertexData: position (3 floats), packed normal and tangent (3 floats), texture coordinate (2 floats).
        // One interleaved vertex buffer, as Falcor has it. Positions and texture coordinates in tight buffers
        // of their own, which the vendor's material recommends for the binning stage, made no measurable
        // difference on the Maleoon 955 (bathroom 2.90-2.98 ms against 2.95 ms, sponza 3.90 against 4.05).
        const VkVertexInputBindingDescription vertexBindings[2] = {{0, vertexStride, VK_VERTEX_INPUT_RATE_VERTEX}, {1, 4, VK_VERTEX_INPUT_RATE_INSTANCE}};
        std::vector<VkVertexInputAttributeDescription> vertexAttributes;
        for (const auto& [attribute, location] : p.inputs)
        {
            if (attribute == "pos") vertexAttributes.push_back({location, 0, VK_FORMAT_R32G32B32_SFLOAT, 0});
            else if (attribute == "packedNormalTangentCurveRadius") vertexAttributes.push_back({location, 0, VK_FORMAT_R32G32B32_SFLOAT, 12});
            else if (attribute == "texC") vertexAttributes.push_back({location, 0, VK_FORMAT_R32G32_SFLOAT, 24});
            else if (attribute == "instanceID") vertexAttributes.push_back({location, 1, VK_FORMAT_R32_UINT, 0});
            else fail(p.name + ": the vertex stage reads an attribute the runtime does not know: " + attribute);
        }
        VkPipelineVertexInputStateCreateInfo vertexInput = {VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
        vertexInput.vertexBindingDescriptionCount = 2;
        vertexInput.pVertexBindingDescriptions = vertexBindings;
        vertexInput.vertexAttributeDescriptionCount = (uint32_t)vertexAttributes.size();
        vertexInput.pVertexAttributeDescriptions = vertexAttributes.data();
        VkPipelineInputAssemblyStateCreateInfo assembly = {VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
        assembly.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
        // Falcor's clip space has y up, Vulkan's framebuffer y down: the viewport is flipped, as Falcor's Vulkan backend does.
        const VkViewport viewport = {0.0f, (float)p.height, (float)p.width, -(float)p.height, 0.0f, 1.0f};
        const VkRect2D scissor = {{0, 0}, {p.width, p.height}};
        VkPipelineViewportStateCreateInfo viewports = {VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
        viewports.viewportCount = 1;
        viewports.pViewports = &viewport;
        viewports.scissorCount = 1;
        viewports.pScissors = &scissor;
        // No culling: the pass's default (a ray hits either side); its forced cull modes are not baked for the phone.
        VkPipelineRasterizationStateCreateInfo rasterization = {VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
        rasterization.polygonMode = VK_POLYGON_MODE_FILL;
        rasterization.cullMode = VK_CULL_MODE_NONE;
        rasterization.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
        rasterization.lineWidth = 1.0f;
        VkPipelineMultisampleStateCreateInfo multisample = {VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
        multisample.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
        // As Falcor drew it: "less" with depth writes finds the nearest surface (of two in one place, the one
        // drawn first), "equal" without them shades the surface a pre-pass found.
        if (draw->depthFunc != "less" && draw->depthFunc != "equal") fail(p.name + ": depth test the runtime does not know: " + draw->depthFunc);
        VkPipelineDepthStencilStateCreateInfo depthState = {VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
        depthState.depthTestEnable = VK_TRUE;
        depthState.depthWriteEnable = draw->depthWrite ? VK_TRUE : VK_FALSE;
        depthState.depthCompareOp = draw->depthFunc == "equal" ? VK_COMPARE_OP_EQUAL : VK_COMPARE_OP_LESS;
        VkPipelineColorBlendAttachmentState blendAttachment = {};
        blendAttachment.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT | VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
        const std::vector<VkPipelineColorBlendAttachmentState> blendAttachments(p.targetCount, blendAttachment);
        VkPipelineColorBlendStateCreateInfo blend = {VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
        blend.attachmentCount = p.targetCount;
        blend.pAttachments = p.targetCount ? blendAttachments.data() : nullptr;
        VkGraphicsPipelineCreateInfo ci = {VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
        ci.stageCount = 2;
        ci.pStages = stageInfos;
        ci.pVertexInputState = &vertexInput;
        ci.pInputAssemblyState = &assembly;
        ci.pViewportState = &viewports;
        ci.pRasterizationState = &rasterization;
        ci.pMultisampleState = &multisample;
        ci.pDepthStencilState = &depthState;
        ci.pColorBlendState = &blend;
        ci.layout = p.layout;
        ci.renderPass = p.renderPass;
        VK_CHECK(vkCreateGraphicsPipelines(dev.device, VK_NULL_HANDLE, 1, &ci, nullptr, &p.pipeline));
        dev.nameObject(VK_OBJECT_TYPE_PIPELINE, p.pipeline, p.opaqueStage ? p.name + " (alpha-tested geometry)" : p.name);
        if (p.opaqueStage)
        {
            const std::vector<char> code = readFile(dir + "/spirv/" + p.name + ".opaque.ps.spv");
            VkShaderModuleCreateInfo sm = {VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
            sm.codeSize = code.size();
            sm.pCode = reinterpret_cast<const uint32_t*>(code.data());
            VkShaderModule opaque = VK_NULL_HANDLE;
            VK_CHECK(vkCreateShaderModule(dev.device, &sm, nullptr, &opaque));
            stageInfos[1].module = opaque;
            VK_CHECK(vkCreateGraphicsPipelines(dev.device, VK_NULL_HANDLE, 1, &ci, nullptr, &p.opaquePipeline));
            vkDestroyShaderModule(dev.device, opaque, nullptr);
            dev.nameObject(VK_OBJECT_TYPE_PIPELINE, p.opaquePipeline, p.name + " (geometry without alpha test)");
        }
        for (VkShaderModule m : modules) vkDestroyShaderModule(dev.device, m, nullptr);
    }

    /// The bounds of each entry of `geometry` in its own space, from its vertices.
    void computeGeometryBounds()
    {
        const char* vertices = buffers.at(vertexBuffer).as<char>();
        std::map<std::pair<uint32_t, uint32_t>, std::array<float, 6>> known;   // instances of one mesh share it
        geometryBounds.clear();
        for (const Geometry& g : geometry)
        {
            const auto key = std::make_pair(g.vbOffset, g.vertexCount);
            auto it = known.find(key);
            if (it == known.end())
            {
                std::array<float, 6> b = {FLT_MAX, FLT_MAX, FLT_MAX, -FLT_MAX, -FLT_MAX, -FLT_MAX};
                for (uint32_t v = 0; vertices && v < g.vertexCount; v++)
                {
                    float position[3];
                    std::memcpy(position, vertices + (size_t)(g.vbOffset + v) * vertexStride, sizeof(position));
                    for (int k = 0; k < 3; k++)
                    {
                        b[k] = std::min(b[k], position[k]);
                        b[3 + k] = std::max(b[3 + k], position[k]);
                    }
                }
                it = known.emplace(key, b).first;
            }
            geometryBounds.push_back(it->second);
        }
    }

    /// Whether geometry `index`, where its transform has it now, lies wholly outside one plane of the
    /// view frustum (`viewProjection`: the camera's matrix, row by row; clip space with z from 0 to w).
    bool outsideView(size_t index, const float* viewProjection) const
    {
        const std::array<float, 6>& b = geometryBounds[index];
        if (b[0] > b[3]) return false;   // no vertices read: not judged
        const float* m = &geometryTransforms[(size_t)geometry[index].id * 12];
        int outside[6] = {0, 0, 0, 0, 0, 0};
        for (int corner = 0; corner < 8; corner++)
        {
            const float local[3] = {b[(corner & 1) ? 3 : 0], b[(corner & 2) ? 4 : 1], b[(corner & 4) ? 5 : 2]};
            float world[3], clip[4];
            for (int r = 0; r < 3; r++) world[r] = m[r * 4] * local[0] + m[r * 4 + 1] * local[1] + m[r * 4 + 2] * local[2] + m[r * 4 + 3];
            for (int r = 0; r < 4; r++)
                clip[r] = viewProjection[r * 4] * world[0] + viewProjection[r * 4 + 1] * world[1] + viewProjection[r * 4 + 2] * world[2] + viewProjection[r * 4 + 3];
            outside[0] += clip[0] < -clip[3];
            outside[1] += clip[0] > clip[3];
            outside[2] += clip[1] < -clip[3];
            outside[3] += clip[1] > clip[3];
            outside[4] += clip[2] < 0.0f;
            outside[5] += clip[2] > clip[3];
        }
        for (int plane = 0; plane < 6; plane++)
            if (outside[plane] == 8) return true;
        return false;
    }

public:
    /// What the last draw of a raster pass drew, of `geometry.size()` instances and `sceneTriangles`.
    uint32_t drawnGeometries = 0;
    uint64_t drawnTriangles = 0, sceneTriangles = 0;

    /// One draw of a baked raster pass: the geometry instances of the bake that can be in view, as the
    /// scene's buffers have them now (the vertex stage takes the world matrices and the camera from the
    /// scene's block). Falcor draws them all; leaving out what lies outside the view frustum changes no
    /// pixel (NCR_REPLAY_NO_CULL=1 draws all, for comparing).
    void draw(VkCommandBuffer cb, Call& c)
    {
        Pass& p = passes.at(c.pass);
        // What a pixel without a surface holds, per target. An integer target is cleared to zero ("nothing
        // drawn here"), which is the same bits either way.
        std::vector<VkClearValue> clears(p.targetCount + 1);
        for (uint32_t i = 0; i < p.targetCount && i < c.clears.size(); i++)
            for (int k = 0; k < 4; k++) clears[i].color.float32[k] = c.clears[i][k];
        clears[p.targetCount].depthStencil = {1.0f, 0};
        VkRenderPassBeginInfo begin = {VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO};
        begin.renderPass = p.renderPass;
        begin.framebuffer = twin && p.framebufferTwin ? p.framebufferTwin : p.framebuffer;
        begin.renderArea = {{0, 0}, {p.width, p.height}};
        begin.clearValueCount = (uint32_t)clears.size();
        begin.pClearValues = clears.data();
        vkCmdBeginRenderPass(cb, &begin, VK_SUBPASS_CONTENTS_INLINE);
        const std::vector<VkDescriptorSet>& drawSets = twin && !c.twinSets.empty() ? c.twinSets : c.sets;
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, p.layout, 0, (uint32_t)drawSets.size(), drawSets.data(), 0, nullptr);
        const VkBuffer vertexBuffers[2] = {buffers.at(vertexBuffer).buffer, p.instanceIds.buffer};
        const VkDeviceSize offsets[2] = {0, 0};
        vkCmdBindVertexBuffers(cb, 0, 2, vertexBuffers, offsets);
        if (geometryBounds.size() != geometry.size())
        {
            computeGeometryBounds();
            sceneTriangles = 0;
            for (const Geometry& g : geometry) sceneTriangles += (g.indexCount ? g.indexCount : g.vertexCount) / 3;
        }
        static const bool cull = !(std::getenv("NCR_REPLAY_NO_CULL") && std::atoi(std::getenv("NCR_REPLAY_NO_CULL")) != 0);
        // A copy: viewProj() points into the scene block's mapped memory, which is slow to read on the phone
        // (uncached), and the test below reads the matrix eight times for every geometry.
        float viewProjection[16];
        std::memcpy(viewProjection, viewProj(), sizeof(viewProjection));
        drawnGeometries = 0;
        drawnTriangles = 0;
        int boundIndexType = -1;
        // With a fragment stage for geometry without an alpha test: that geometry first, with it, then the
        // alpha-tested geometry (a stage that can discard switches the GPU's hidden surface removal off for
        // its draw and the draws after it in the render pass).
        for (int round = 0; round < (p.opaquePipeline ? 2 : 1); round++)
        {
            bool bound = false;
            for (size_t i = 0; i < geometry.size(); i++)
            {
                const Geometry& g = geometry[i];
                if (p.opaquePipeline && (g.opaque != 0) != (round == 0)) continue;
                if (cull && outsideView(i, viewProjection)) continue;
                if (!bound)
                {
                    // In a capture the two rounds are parts of the pass's label.
                    if (p.opaquePipeline) dev.pushLabel(cb, p.name + (round == 0 ? ": geometry without alpha test" : ": alpha-tested geometry"));
                    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, (p.opaquePipeline && round == 0) ? p.opaquePipeline : p.pipeline);
                    bound = true;
                }
                drawnGeometries++;
                drawnTriangles += (g.indexCount ? g.indexCount : g.vertexCount) / 3;
                if (g.indexCount == 0)
                {
                    vkCmdDraw(cb, g.vertexCount, 1, g.vbOffset, g.id);
                    continue;
                }
                // 16-bit indices lie two to a 32-bit word of the scene's index buffer; ibOffset counts words.
                if (boundIndexType != (int)g.index16)
                {
                    vkCmdBindIndexBuffer(cb, buffers.at(indexBuffer).buffer, 0, g.index16 ? VK_INDEX_TYPE_UINT16 : VK_INDEX_TYPE_UINT32);
                    boundIndexType = (int)g.index16;
                }
                vkCmdDrawIndexed(cb, g.indexCount, 1, g.index16 ? g.ibOffset * 2 : g.ibOffset, (int32_t)g.vbOffset, g.id);
            }
            if (bound && p.opaquePipeline) dev.popLabel(cb);
        }
        vkCmdEndRenderPass(cb);
    }

private:
    /// `swapped`: a buffer of a ping-pong pair is replaced by its partner.
    void writeDescriptors(Pass& p, Call& c, const std::vector<VkDescriptorSet>& sets, bool swapped, bool second)
    {
        for (const Element& e : c.elements)
        {
            const Binding* binding = nullptr;
            for (const Binding& b : p.bindings)
                if (b.set == e.set && b.binding == e.binding) binding = &b;
            if (!binding) continue;

            VkDescriptorBufferInfo bufferInfo = {mDummyBuffer.buffer, 0, VK_WHOLE_SIZE};
            VkDescriptorImageInfo imageInfo = {mDummySampler, VK_NULL_HANDLE, VK_IMAGE_LAYOUT_GENERAL};
            VkWriteDescriptorSetAccelerationStructureKHR accelInfo = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR};
            accelInfo.accelerationStructureCount = 1;
            accelInfo.pAccelerationStructures = &tlas;
            VkWriteDescriptorSet w = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
            w.dstSet = sets[e.set];
            w.dstBinding = e.binding;
            w.dstArrayElement = e.index;
            w.descriptorCount = 1;
            w.descriptorType = binding->type;

            switch (binding->type)
            {
            case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER:
                if (e.kind == "buffer")
                {
                    uint32_t id = swapped && bufferSwap.count(e.id) != 0 ? bufferSwap.at(e.id) : e.id;
                    if (second && bufferTwin.count(id) != 0) id = bufferTwin.at(id);
                    bufferInfo.buffer = buffers.at(id).buffer;
                }
                w.pBufferInfo = &bufferInfo;
                break;
            case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER:
                if (e.kind == "uniform")
                {
                    const std::string key = uniformKey(c, binding->name);
                    auto it = mUniformBuffers.find(key);
                    if (it == mUniformBuffers.end())
                    {
                        Buffer b = dev.makeBuffer(std::max<VkDeviceSize>(e.id, 16), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, true);
                        const std::vector<char> data = readFile(dir + "/" + e.file);
                        std::memcpy(b.data, data.data(), std::min<size_t>(data.size(), (size_t)b.size));
                        dev.nameObject(b, key == binding->name ? binding->name + " (scene uniforms)"
                                                               : binding->name + " (uniforms of " + c.pass + ", step " + std::to_string(c.step) + ")");
                        it = mUniformBuffers.emplace(key, b).first;
                    }
                    c.uniformBlocks[binding->name] = &it->second;
                    bufferInfo.buffer = it->second.buffer;
                }
                w.pBufferInfo = &bufferInfo;
                break;
            case VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE:
            case VK_DESCRIPTOR_TYPE_STORAGE_IMAGE:
            {
                const bool storage = binding->type == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
                const Texture& t = e.kind == "texture" ? textures.at(second && textureTwin.count(e.id) != 0 ? textureTwin.at(e.id) : e.id) : mDummyTexture;
                imageInfo.sampler = VK_NULL_HANDLE;
                imageInfo.imageView = storage ? t.storageView : t.view;
                w.pImageInfo = &imageInfo;
                break;
            }
            case VK_DESCRIPTOR_TYPE_SAMPLER:
                if (e.kind == "sampler") imageInfo.sampler = samplers.at(e.id);
                w.pImageInfo = &imageInfo;
                break;
            case VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR:
                w.pNext = &accelInfo;
                break;
            default:
                fail(format("%s: descriptor type %d of %s is not handled", p.name.c_str(), (int)binding->type, binding->name.c_str()));
            }
            vkUpdateDescriptorSets(dev.device, 1, &w, 0, nullptr);   // the infos above are alive until here
        }
    }
};
}  // namespace replay
