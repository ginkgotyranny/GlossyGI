// Vulkan side of the NCR replayer: loads a packed Falcor bake (ohos/tools/bake_pack.py) and creates
// what it describes: buffers, textures, samplers, acceleration structures, and one compute pipeline
// per baked pass with its descriptor sets bound as Falcor had them.
//
// Header-only and platform-neutral: the same code is built for Windows (parity checks against
// Falcor) and for OpenHarmony (the phone). Everything is compute; a surface to present to is optional
// (DeviceOptions::createSurface), for the app.
//
// Errors are exceptions (replay::fail): the command-line tools print them, the app shows them.
#pragma once
#ifdef __OHOS__
#define VK_USE_PLATFORM_OHOS   // vulkan_ohos.h: VK_OHOS_external_memory
#include <native_buffer/native_buffer.h>
#include <native_window/buffer_handle.h>
#include <native_window/external_window.h>
#endif
#include <vulkan/vulkan.h>

#include "replay_timeline.h"

#include <algorithm>
#include <array>
#include <cfloat>
#include <chrono>
#include <cmath>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace replay
{
/// printf into a std::string.
inline std::string format(const char* fmt, ...)
{
    va_list args;
    va_start(args, fmt);
    char small[512];
    const int n = std::vsnprintf(small, sizeof(small), fmt, args);
    va_end(args);
    if (n < (int)sizeof(small)) return std::string(small, n > 0 ? (size_t)n : 0);
    std::string text((size_t)n + 1, '\0');
    va_start(args, fmt);
    std::vsnprintf(&text[0], text.size(), fmt, args);
    va_end(args);
    text.resize((size_t)n);
    return text;
}

[[noreturn]] inline void fail(const std::string& what) { throw std::runtime_error(what); }

inline void vkCheck(VkResult result, const char* expression, const char* file, int line)
{
    if (result != VK_SUCCESS) fail(format("%s -> %d (%s:%d)", expression, (int)result, file, line));
}
}  // namespace replay

#define VK_CHECK(x) ::replay::vkCheck((x), #x, __FILE__, __LINE__)

namespace replay
{
inline double msSince(std::chrono::steady_clock::time_point start)
{
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
}

inline std::vector<char> readFile(const std::string& path)
{
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) fail("cannot read " + path);
    std::vector<char> data((size_t)f.tellg());
    f.seekg(0);
    f.read(data.data(), (std::streamsize)data.size());
    return data;
}

/// Where the camera is, as Falcor's Camera holds it.
struct CameraPose
{
    float position[3] = {}, target[3] = {}, up[3] = {};
    bool operator==(const CameraPose& o) const { return std::memcmp(this, &o, sizeof(CameraPose)) == 0; }
    bool operator!=(const CameraPose& o) const { return !(*this == o); }
};

struct Buffer
{
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkDeviceSize size = 0;
    void* data = nullptr;   // mapped for the buffer's lifetime, when host-visible
    // A buffer shared with the NPU (Device::makeSharedBuffer): the dma-buf behind it and its size,
    // and the native buffer (OH_NativeBuffer, OHNativeWindowBuffer) the memory belongs to.
    int fd = -1;
    size_t sharedSize = 0;
    void* native = nullptr;
    void* nativeWindow = nullptr;
    template <typename T> T* as() const { return static_cast<T*>(data); }
};

struct Texture
{
    VkImage image = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;        // all mips and layers: sampling
    VkImageView storageView = VK_NULL_HANDLE; // mip 0: storage images
    VkFormat format = VK_FORMAT_UNDEFINED;
    uint32_t bytesPerPixel = 0, width = 0, height = 0, depth = 1, mips = 1, layers = 1;
    bool cube = false, storage = false;
};

/// What a device needs beyond compute and ray queries. The app presents: it asks for the surface and
/// swapchain extensions and creates its surface once the instance exists.
struct DeviceOptions
{
    std::vector<const char*> instanceExtensions;
    std::vector<const char*> deviceExtensions;
    std::function<VkSurfaceKHR(VkInstance)> createSurface;   // if set, the queue must also present to it
};

struct Device
{
    uint32_t maxColorAttachments = 0;
    VkInstance instance = VK_NULL_HANDLE;
    VkPhysicalDevice physical = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    uint32_t queueFamily = 0;
    VkSurfaceKHR surface = VK_NULL_HANDLE;   // the one DeviceOptions::createSurface made, if any
    VkCommandPool pool = VK_NULL_HANDLE;
    VkPhysicalDeviceMemoryProperties memory = {};
    char name[VK_MAX_PHYSICAL_DEVICE_NAME_SIZE] = {};
    uint32_t maxGroupCount[3] = {65535, 65535, 65535};   // maxComputeWorkGroupCount
    bool rayPipeline = false;
    bool sharedMemory = false;   // VK_OHOS_external_memory: buffers shared with the NPU
    // DIAG (temporary, NCR_BIND_DIAG=1): pipeline statistics, command buffer reuse (NCR_CB_REUSE=1).
    bool pipelineStats = false;
    bool cbReuse = false;
    mutable std::vector<VkCommandBuffer> spareCbs;

    PFN_vkGetAccelerationStructureBuildSizesKHR getBuildSizes = nullptr;
    PFN_vkCreateAccelerationStructureKHR createAS = nullptr;
    PFN_vkDestroyAccelerationStructureKHR destroyAS = nullptr;
    PFN_vkCmdBuildAccelerationStructuresKHR cmdBuildAS = nullptr;
    PFN_vkGetAccelerationStructureDeviceAddressKHR getASAddress = nullptr;

    // Names for frame capture tools (FrameProfiler, RenderDoc): VK_EXT_debug_utils, which the phone's Vulkan
    // offers without a capture layer (Mate 90 Pro Max, 2026-12-16). Every pass the runtime records is a label
    // around its commands (labelPass), and pipelines, resources and kept command buffers have names
    // (nameObject). Where the instance does not offer the extension, or with NCR_DEBUG_LABELS=0, all of it
    // does nothing. Labels and names change no command.
    PFN_vkCmdBeginDebugUtilsLabelEXT cmdBeginLabel = nullptr;
    PFN_vkCmdEndDebugUtilsLabelEXT cmdEndLabel = nullptr;
    PFN_vkSetDebugUtilsObjectNameEXT setObjectName = nullptr;
    mutable std::set<VkCommandBuffer> labelled;   // command buffers whose current pass label is open

    void create(const DeviceOptions& options = DeviceOptions())
    {
        VkApplicationInfo app = {VK_STRUCTURE_TYPE_APPLICATION_INFO};
        app.apiVersion = VK_API_VERSION_1_2;
        std::vector<const char*> instanceExtensions = options.instanceExtensions;
        const char* labelsSetting = std::getenv("NCR_DEBUG_LABELS");
        bool labels = !(labelsSetting && *labelsSetting == '0');
        if (labels)
        {
            uint32_t n = 0;
            vkEnumerateInstanceExtensionProperties(nullptr, &n, nullptr);
            std::vector<VkExtensionProperties> offered(n);
            vkEnumerateInstanceExtensionProperties(nullptr, &n, offered.data());
            labels = false;
            for (const auto& e : offered) labels = labels || !std::strcmp(e.extensionName, VK_EXT_DEBUG_UTILS_EXTENSION_NAME);
            bool requested = false;
            for (const char* e : instanceExtensions) requested = requested || !std::strcmp(e, VK_EXT_DEBUG_UTILS_EXTENSION_NAME);
            if (labels && !requested) instanceExtensions.push_back(VK_EXT_DEBUG_UTILS_EXTENSION_NAME);
        }
        VkInstanceCreateInfo ici = {VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
        ici.pApplicationInfo = &app;
        ici.enabledExtensionCount = (uint32_t)instanceExtensions.size();
        ici.ppEnabledExtensionNames = instanceExtensions.data();
        VK_CHECK(vkCreateInstance(&ici, nullptr, &instance));
        if (labels)
        {
            cmdBeginLabel = (PFN_vkCmdBeginDebugUtilsLabelEXT)vkGetInstanceProcAddr(instance, "vkCmdBeginDebugUtilsLabelEXT");
            cmdEndLabel = (PFN_vkCmdEndDebugUtilsLabelEXT)vkGetInstanceProcAddr(instance, "vkCmdEndDebugUtilsLabelEXT");
            setObjectName = (PFN_vkSetDebugUtilsObjectNameEXT)vkGetInstanceProcAddr(instance, "vkSetDebugUtilsObjectNameEXT");
            if (!cmdBeginLabel || !cmdEndLabel)
            {
                cmdBeginLabel = nullptr;
                cmdEndLabel = nullptr;
            }
        }
        std::printf("vulkan: pass labels and object names for frame captures %s\n",
                    cmdBeginLabel ? "on (VK_EXT_debug_utils)" : labelsSetting && *labelsSetting == '0' ? "off (NCR_DEBUG_LABELS=0)" : "unavailable (no VK_EXT_debug_utils)");
        if (options.createSurface) surface = options.createSurface(instance);

        // A device that has ray queries. A desktop may list an integrated GPU as well, and in an order
        // that changes (2026-12-05: a laptop's integrated Radeon came first, has ray queries too, and
        // the replays stopped matching Falcor's frames to the bit): discrete GPUs are tried first, and
        // NCR_REPLAY_GPU, a part of a device's name, limits the choice to the devices it names.
        uint32_t count = 0;
        vkEnumeratePhysicalDevices(instance, &count, nullptr);
        std::vector<VkPhysicalDevice> devices(count);
        vkEnumeratePhysicalDevices(instance, &count, devices.data());
        const char* wantedName = std::getenv("NCR_REPLAY_GPU");
        std::vector<VkPhysicalDevice> ordered;
        for (int discrete = 1; discrete >= 0; discrete--)
        {
            for (VkPhysicalDevice candidate : devices)
            {
                VkPhysicalDeviceProperties p;
                vkGetPhysicalDeviceProperties(candidate, &p);
                if ((p.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) != (discrete == 1)) continue;
                if (wantedName && *wantedName && !std::strstr(p.deviceName, wantedName)) continue;
                ordered.push_back(candidate);
            }
        }
        std::vector<const char*> enabled;
        for (VkPhysicalDevice candidate : ordered)
        {
            uint32_t n = 0;
            vkEnumerateDeviceExtensionProperties(candidate, nullptr, &n, nullptr);
            std::vector<VkExtensionProperties> extensions(n);
            vkEnumerateDeviceExtensionProperties(candidate, nullptr, &n, extensions.data());
            auto has = [&](const char* e) {
                for (const auto& x : extensions) if (!std::strcmp(x.extensionName, e)) return true;
                return false;
            };
            bool hasRequested = true;
            for (const char* e : options.deviceExtensions) hasRequested = hasRequested && has(e);
            if (has(VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME) && has(VK_KHR_RAY_QUERY_EXTENSION_NAME) &&
                has(VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME) && hasRequested)
            {
                physical = candidate;
                enabled = {VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME, VK_KHR_RAY_QUERY_EXTENSION_NAME,
                           VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME};
                enabled.insert(enabled.end(), options.deviceExtensions.begin(), options.deviceExtensions.end());
                // The baked modules declare the RayTracingKHR capability next to RayQueryKHR.
                rayPipeline = has(VK_KHR_RAY_TRACING_PIPELINE_EXTENSION_NAME);
                if (rayPipeline) enabled.push_back(VK_KHR_RAY_TRACING_PIPELINE_EXTENSION_NAME);
#ifdef __OHOS__
                // Buffers the GPU and the NPU both work on (makeSharedBuffer).
                sharedMemory = has(VK_OHOS_EXTERNAL_MEMORY_EXTENSION_NAME);
                if (sharedMemory) enabled.push_back(VK_OHOS_EXTERNAL_MEMORY_EXTENSION_NAME);
#endif
                if (const char* d = std::getenv("NCR_BIND_DIAG"); d && *d == '1')
                {
                    std::printf("diag: %u device extensions:", n);
                    for (const auto& x : extensions) std::printf(" %s", x.extensionName);
                    std::printf("\n");
                    pipelineStats = has(VK_KHR_PIPELINE_EXECUTABLE_PROPERTIES_EXTENSION_NAME);
                    if (pipelineStats) enabled.push_back(VK_KHR_PIPELINE_EXECUTABLE_PROPERTIES_EXTENSION_NAME);
                    std::printf("diag: VK_KHR_pipeline_executable_properties %s\n", pipelineStats ? "yes" : "no");
                }
                if (const char* r = std::getenv("NCR_CB_REUSE"); r && *r == '1') cbReuse = true;
                break;
            }
        }
        if (!physical) fail("no Vulkan device with ray queries and the requested extensions");
        VkPhysicalDeviceProperties properties;
        vkGetPhysicalDeviceProperties(physical, &properties);
        std::memcpy(name, properties.deviceName, sizeof(name));
        std::memcpy(maxGroupCount, properties.limits.maxComputeWorkGroupCount, sizeof(maxGroupCount));
        maxColorAttachments = properties.limits.maxColorAttachments;
        vkGetPhysicalDeviceMemoryProperties(physical, &memory);

        // Everything the driver offers: the baked modules use 16-bit types and storage, ray queries,
        // descriptor arrays, storage images without format.
        VkPhysicalDeviceRayTracingPipelineFeaturesKHR pipelineFeatures = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_PIPELINE_FEATURES_KHR};
        VkPhysicalDeviceRayQueryFeaturesKHR rayQuery = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR, rayPipeline ? &pipelineFeatures : nullptr};
        VkPhysicalDeviceAccelerationStructureFeaturesKHR accel = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR, &rayQuery};
        VkPhysicalDeviceVulkan12Features v12 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, &accel};
        VkPhysicalDeviceVulkan11Features v11 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES, &v12};
        VkPhysicalDeviceFeatures2 features = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &v11};
        VkPhysicalDevicePipelineExecutablePropertiesFeaturesKHR executableInfo = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_EXECUTABLE_PROPERTIES_FEATURES_KHR};
        if (pipelineStats)
        {
            executableInfo.pNext = features.pNext;
            features.pNext = &executableInfo;
        }
        vkGetPhysicalDeviceFeatures2(physical, &features);
        if (pipelineStats) std::printf("diag: pipelineExecutableInfo feature %u\n", executableInfo.pipelineExecutableInfo);
        // What a rasterized G-buffer needs of the device (NCR_REPLAY_CAPS=1 prints it).
        if (const char* caps = std::getenv("NCR_REPLAY_CAPS"); caps && *caps == '1')
        {
            auto renderable = [&](VkFormat f) {
                VkFormatProperties p;
                vkGetPhysicalDeviceFormatProperties(physical, f, &p);
                return (p.optimalTilingFeatures & VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT) != 0;
            };
            std::printf("caps: maxColorAttachments %u, maxFragmentOutputAttachments %u, maxVertexInputAttributes %u, maxDrawIndirectCount %u\n",
                        properties.limits.maxColorAttachments, properties.limits.maxFragmentOutputAttachments, properties.limits.maxVertexInputAttributes,
                        properties.limits.maxDrawIndirectCount);
            std::printf("caps: colour attachment RGBA32F %d, RGBA16F %d, R32F %d, RGBA32UI %d, RG32UI %d, R32UI %d\n", renderable(VK_FORMAT_R32G32B32A32_SFLOAT),
                        renderable(VK_FORMAT_R16G16B16A16_SFLOAT), renderable(VK_FORMAT_R32_SFLOAT), renderable(VK_FORMAT_R32G32B32A32_UINT),
                        renderable(VK_FORMAT_R32G32_UINT), renderable(VK_FORMAT_R32_UINT));
            const VkPhysicalDeviceFeatures& f = features.features;
            std::printf("caps: geometryShader %u, fragmentStoresAndAtomics %u, multiDrawIndirect %u, drawIndirectFirstInstance %u, independentBlend %u, depthClamp %u\n",
                        f.geometryShader, f.fragmentStoresAndAtomics, f.multiDrawIndirect, f.drawIndirectFirstInstance, f.independentBlend, f.depthClamp);
        }

        uint32_t families = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(physical, &families, nullptr);
        std::vector<VkQueueFamilyProperties> queues(families);
        vkGetPhysicalDeviceQueueFamilyProperties(physical, &families, queues.data());
        uint32_t family = UINT32_MAX;
        for (uint32_t i = 0; i < families && family == UINT32_MAX; i++)
        {
            VkBool32 present = VK_TRUE;
            if (surface) vkGetPhysicalDeviceSurfaceSupportKHR(physical, i, surface, &present);
            if ((queues[i].queueFlags & VK_QUEUE_COMPUTE_BIT) && present) family = i;
        }
        if (family == UINT32_MAX) fail(surface ? "no queue that computes and presents to the surface" : "no compute queue");
        queueFamily = family;

        float priority = 1.0f;
        VkDeviceQueueCreateInfo qci = {VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
        qci.queueFamilyIndex = family;
        qci.queueCount = 1;
        qci.pQueuePriorities = &priority;
        VkDeviceCreateInfo dci = {VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
        dci.pNext = &features;
        dci.queueCreateInfoCount = 1;
        dci.pQueueCreateInfos = &qci;
        dci.enabledExtensionCount = (uint32_t)enabled.size();
        dci.ppEnabledExtensionNames = enabled.data();
        VK_CHECK(vkCreateDevice(physical, &dci, nullptr, &device));
        vkGetDeviceQueue(device, family, 0, &queue);
        VkCommandPoolCreateInfo pci = {VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        pci.queueFamilyIndex = family;
        pci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        VK_CHECK(vkCreateCommandPool(device, &pci, nullptr, &pool));

        getBuildSizes = (PFN_vkGetAccelerationStructureBuildSizesKHR)vkGetDeviceProcAddr(device, "vkGetAccelerationStructureBuildSizesKHR");
        createAS = (PFN_vkCreateAccelerationStructureKHR)vkGetDeviceProcAddr(device, "vkCreateAccelerationStructureKHR");
        destroyAS = (PFN_vkDestroyAccelerationStructureKHR)vkGetDeviceProcAddr(device, "vkDestroyAccelerationStructureKHR");
        cmdBuildAS = (PFN_vkCmdBuildAccelerationStructuresKHR)vkGetDeviceProcAddr(device, "vkCmdBuildAccelerationStructuresKHR");
        getASAddress = (PFN_vkGetAccelerationStructureDeviceAddressKHR)vkGetDeviceProcAddr(device, "vkGetAccelerationStructureDeviceAddressKHR");
    }

    uint32_t memoryType(uint32_t bits, VkMemoryPropertyFlags want) const
    {
        for (uint32_t i = 0; i < memory.memoryTypeCount; i++)
            if ((bits & (1u << i)) && (memory.memoryTypes[i].propertyFlags & want) == want) return i;
        return UINT32_MAX;
    }

    /// Host-visible buffers stay mapped. On the phone every memory type is device-local, so mapping
    /// costs the GPU nothing; on a desktop the shared buffers live in system memory, which is slower
    /// but keeps one code path.
    Buffer makeBuffer(VkDeviceSize size, VkBufferUsageFlags usage, bool hostVisible) const
    {
        Buffer b;
        b.size = size;
        VkBufferCreateInfo ci = {VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        ci.size = size;
        ci.usage = usage;
        VK_CHECK(vkCreateBuffer(device, &ci, nullptr, &b.buffer));
        VkMemoryRequirements req;
        vkGetBufferMemoryRequirements(device, b.buffer, &req);
        VkMemoryAllocateFlagsInfo flags = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO};
        flags.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
        VkMemoryAllocateInfo ai = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        if (usage & VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT) ai.pNext = &flags;
        ai.allocationSize = req.size;
        if (hostVisible)
        {
            const VkMemoryPropertyFlags host = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
            ai.memoryTypeIndex = memoryType(req.memoryTypeBits, host | VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
            if (ai.memoryTypeIndex == UINT32_MAX) ai.memoryTypeIndex = memoryType(req.memoryTypeBits, host);
        }
        else
        {
            ai.memoryTypeIndex = memoryType(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        }
        if (ai.memoryTypeIndex == UINT32_MAX) fail(format("no memory type for a %s buffer", hostVisible ? "host-visible" : "device-local"));
        VK_CHECK(vkAllocateMemory(device, &ai, nullptr, &b.memory));
        VK_CHECK(vkBindBufferMemory(device, b.buffer, b.memory, 0));
        if (hostVisible) VK_CHECK(vkMapMemory(device, b.memory, 0, VK_WHOLE_SIZE, 0, &b.data));
        return b;
    }

    /// A storage buffer the GPU, the CPU and the NPU all work on without copies: an OH_NativeBuffer
    /// (dma-buf) imported into Vulkan through VK_OHOS_external_memory, mapped for the CPU, and handed
    /// to NNRt by its file descriptor (OH_NNTensor_CreateWithFd). Where there is no such memory
    /// (the desktop) it is an ordinary host-visible buffer, with fd -1.
    Buffer makeSharedBuffer(VkDeviceSize size, VkBufferUsageFlags usage) const
    {
#ifdef __OHOS__
        if (sharedMemory)
        {
            Buffer b;
            b.size = size;
            // Whole pages: the memory goes to another device by file descriptor.
            b.sharedSize = (size_t)((size + 4095) / 4096 * 4096);
            OH_NativeBuffer_Config config = {};
            config.width = (int32_t)b.sharedSize;
            config.height = 1;
            config.format = NATIVEBUFFER_PIXEL_FMT_BLOB;
            config.usage = NATIVEBUFFER_USAGE_CPU_READ | NATIVEBUFFER_USAGE_CPU_WRITE | NATIVEBUFFER_USAGE_MEM_DMA | NATIVEBUFFER_USAGE_HW_RENDER |
                           NATIVEBUFFER_USAGE_HW_TEXTURE;
            OH_NativeBuffer* native = OH_NativeBuffer_Alloc(&config);
            if (!native) fail(format("cannot allocate a native buffer of %zu bytes", b.sharedSize));
            // The file descriptor is only reachable through the window-buffer view of the buffer.
            OHNativeWindowBuffer* window = OH_NativeWindow_CreateNativeWindowBufferFromNativeBuffer(native);
            BufferHandle* handle = window ? OH_NativeWindow_GetBufferHandleFromNative(window) : nullptr;
            if (!handle || handle->fd < 0) fail("a native buffer without a file descriptor");
            b.fd = handle->fd;
            b.native = native;
            b.nativeWindow = window;

            VkExternalMemoryBufferCreateInfo external = {VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO};
            external.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OHOS_NATIVE_BUFFER_BIT_OHOS;
            VkBufferCreateInfo ci = {VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
            ci.pNext = &external;
            ci.size = size;
            ci.usage = usage;
            VK_CHECK(vkCreateBuffer(device, &ci, nullptr, &b.buffer));
            VkNativeBufferPropertiesOHOS properties = {VK_STRUCTURE_TYPE_NATIVE_BUFFER_PROPERTIES_OHOS};
            VK_CHECK(vkGetNativeBufferPropertiesOHOS(device, native, &properties));
            VkImportNativeBufferInfoOHOS import = {VK_STRUCTURE_TYPE_IMPORT_NATIVE_BUFFER_INFO_OHOS};
            import.buffer = native;
            VkMemoryAllocateInfo ai = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
            ai.pNext = &import;
            ai.allocationSize = properties.allocationSize;
            ai.memoryTypeIndex = 0;
            while (ai.memoryTypeIndex < 32 && !(properties.memoryTypeBits & (1u << ai.memoryTypeIndex))) ai.memoryTypeIndex++;
            VK_CHECK(vkAllocateMemory(device, &ai, nullptr, &b.memory));
            VK_CHECK(vkBindBufferMemory(device, b.buffer, b.memory, 0));
            if (OH_NativeBuffer_Map(native, &b.data) != 0 || !b.data) fail("cannot map a native buffer");
            return b;
        }
#endif
        return makeBuffer(size, usage, true);
    }

    void destroy(Buffer& b) const
    {
        if (b.buffer) vkDestroyBuffer(device, b.buffer, nullptr);
        if (b.memory) vkFreeMemory(device, b.memory, nullptr);
#ifdef __OHOS__
        if (b.native)
        {
            OH_NativeBuffer_Unmap(static_cast<OH_NativeBuffer*>(b.native));
            if (b.nativeWindow) OH_NativeWindow_DestroyNativeWindowBuffer(static_cast<OHNativeWindowBuffer*>(b.nativeWindow));
            OH_NativeBuffer_Unreference(static_cast<OH_NativeBuffer*>(b.native));
        }
#endif
        b = Buffer();
    }

    void destroy(Texture& t) const
    {
        if (t.view) vkDestroyImageView(device, t.view, nullptr);
        if (t.storageView) vkDestroyImageView(device, t.storageView, nullptr);
        if (t.image) vkDestroyImage(device, t.image, nullptr);
        if (t.memory) vkFreeMemory(device, t.memory, nullptr);
        t = Texture();
    }

    VkDeviceAddress address(const Buffer& b) const
    {
        VkBufferDeviceAddressInfo info = {VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
        info.buffer = b.buffer;
        return vkGetBufferDeviceAddress(device, &info);
    }

    /// DIAG (temporary): what the driver reports about a pipeline created with CAPTURE_STATISTICS.
    void printPipelineStats(VkPipeline pipeline, const std::string& label) const
    {
        auto getProps = (PFN_vkGetPipelineExecutablePropertiesKHR)vkGetDeviceProcAddr(device, "vkGetPipelineExecutablePropertiesKHR");
        auto getStats = (PFN_vkGetPipelineExecutableStatisticsKHR)vkGetDeviceProcAddr(device, "vkGetPipelineExecutableStatisticsKHR");
        if (!getProps || !getStats) return;
        VkPipelineInfoKHR pi = {VK_STRUCTURE_TYPE_PIPELINE_INFO_KHR};
        pi.pipeline = pipeline;
        uint32_t n = 0;
        getProps(device, &pi, &n, nullptr);
        std::vector<VkPipelineExecutablePropertiesKHR> props(n, {VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_PROPERTIES_KHR});
        getProps(device, &pi, &n, props.data());
        for (uint32_t e = 0; e < n; e++)
        {
            VkPipelineExecutableInfoKHR ei = {VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_INFO_KHR};
            ei.pipeline = pipeline;
            ei.executableIndex = e;
            uint32_t m = 0;
            getStats(device, &ei, &m, nullptr);
            std::vector<VkPipelineExecutableStatisticKHR> stats(m, {VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_STATISTIC_KHR});
            getStats(device, &ei, &m, stats.data());
            std::printf("pipestats %s [%s, subgroup %u]:", label.c_str(), props[e].name, props[e].subgroupSize);
            for (const auto& s : stats)
            {
                switch (s.format)
                {
                case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_BOOL32_KHR: std::printf(" %s=%u;", s.name, s.value.b32); break;
                case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_INT64_KHR: std::printf(" %s=%lld;", s.name, (long long)s.value.i64); break;
                case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_UINT64_KHR: std::printf(" %s=%llu;", s.name, (unsigned long long)s.value.u64); break;
                default: std::printf(" %s=%g;", s.name, s.value.f64); break;
                }
            }
            std::printf("\n");
        }
    }

    /// The pass `name` starts in `cb`: the label of the pass recorded before it in `cb` ends, this one begins.
    /// A capture tool (FrameProfiler, RenderDoc) shows the commands recorded until the next pass, or until
    /// the command buffer ends (endPassLabel, called by submit and submitAsync), under this name.
    void labelPass(VkCommandBuffer cb, const std::string& name) const
    {
        if (!cmdBeginLabel || cb == VK_NULL_HANDLE) return;
        if (!labelled.insert(cb).second) cmdEndLabel(cb);
        VkDebugUtilsLabelEXT label = {VK_STRUCTURE_TYPE_DEBUG_UTILS_LABEL_EXT};
        label.pLabelName = name.c_str();
        cmdBeginLabel(cb, &label);
    }

    /// Ends the pass label open in `cb`, if any: before vkEndCommandBuffer.
    void endPassLabel(VkCommandBuffer cb) const
    {
        if (labelled.erase(cb) != 0) cmdEndLabel(cb);
    }

    /// After a vkBeginCommandBuffer the device did not make (a kept command buffer begun again): the
    /// recording before it had its labels ended, and this one has none open yet.
    void labelsReset(VkCommandBuffer cb) const { labelled.erase(cb); }

    /// A label inside the current pass's label (a part of one pass), ended by popLabel in the same pass.
    void pushLabel(VkCommandBuffer cb, const std::string& name) const
    {
        if (!cmdBeginLabel) return;
        VkDebugUtilsLabelEXT label = {VK_STRUCTURE_TYPE_DEBUG_UTILS_LABEL_EXT};
        label.pLabelName = name.c_str();
        cmdBeginLabel(cb, &label);
    }
    void popLabel(VkCommandBuffer cb) const
    {
        if (cmdEndLabel) cmdEndLabel(cb);
    }

    /// A name for a Vulkan object (a pipeline, a buffer, an image, a command buffer), for capture tools.
    template <typename Handle> void nameObject(VkObjectType type, Handle handle, const std::string& name) const
    {
        if (!setObjectName || handle == VK_NULL_HANDLE) return;
        VkDebugUtilsObjectNameInfoEXT info = {VK_STRUCTURE_TYPE_DEBUG_UTILS_OBJECT_NAME_INFO_EXT};
        info.objectType = type;
        info.objectHandle = (uint64_t)handle;
        info.pObjectName = name.c_str();
        setObjectName(device, &info);
    }
    void nameObject(const Buffer& b, const std::string& name) const { nameObject(VK_OBJECT_TYPE_BUFFER, b.buffer, name); }
    void nameObject(const Texture& t, const std::string& name) const
    {
        nameObject(VK_OBJECT_TYPE_IMAGE, t.image, name);
        nameObject(VK_OBJECT_TYPE_IMAGE_VIEW, t.view, name);
        if (t.storageView != t.view) nameObject(VK_OBJECT_TYPE_IMAGE_VIEW, t.storageView, name + " (mip 0)");
    }

    /// `label`: what the command buffer does, for the timeline (replay_timeline.h) when nothing names its
    /// parts, and the pass label it starts with in a capture.
    VkCommandBuffer begin(const char* label = nullptr) const
    {
        VkCommandBufferAllocateInfo ai = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        ai.commandPool = pool;
        ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        ai.commandBufferCount = 1;
        VkCommandBuffer cb;
        if (cbReuse && !spareCbs.empty())
        {
            cb = spareCbs.back();
            spareCbs.pop_back();
        }
        else
            VK_CHECK(vkAllocateCommandBuffers(device, &ai, &cb));
        VkCommandBufferBeginInfo bi = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        static const VkCommandBufferUsageFlags usage = std::getenv("NCR_CB_FLAGS") ? (VkCommandBufferUsageFlags)std::atoi(std::getenv("NCR_CB_FLAGS")) : 0;   // DIAG
        bi.flags = usage;
        VK_CHECK(vkBeginCommandBuffer(cb, &bi));
        labelsReset(cb);
        if (label) labelPass(cb, label);
        if (Timeline* t = recording()) t->cbBegin(cb, label);
        return cb;
    }

    /// Submits, waits for completion and frees the command buffer. Returns the wall time.
    /// `keep`: the caller owns the command buffer and records into it again (Runtime: keepCommandBuffers).
    double submit(VkCommandBuffer cb, bool keep = false) const
    {
        Timeline* timeline = recording();
        if (timeline) timeline->cbClose(cb);
        endPassLabel(cb);
        VK_CHECK(vkEndCommandBuffer(cb));
        VkFenceCreateInfo fi = {VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        VkFence fence;
        VK_CHECK(vkCreateFence(device, &fi, nullptr, &fence));
        VkSubmitInfo si = {VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cb;
        const auto start = std::chrono::steady_clock::now();
        const int64_t t0 = timeline ? Timeline::now() : 0;
        VK_CHECK(vkQueueSubmit(queue, 1, &si, fence));
        const int64_t t1 = timeline ? Timeline::now() : 0;
        VK_CHECK(vkWaitForFences(device, 1, &fence, VK_TRUE, 120ull * 1000 * 1000 * 1000));
        if (timeline)
        {
            const int64_t t2 = Timeline::now();
            timeline->cbSubmitted(cb, t0, t1, false);
            timeline->cbDone(cb, t1, t2);
        }
        const double ms = msSince(start);
        vkDestroyFence(device, fence, nullptr);
        if (keep) return ms;
        if (cbReuse) spareCbs.push_back(cb);
        else vkFreeCommandBuffers(device, pool, 1, &cb);
        return ms;
    }

    /// A command buffer the GPU is working on while the host does something else (submitAsync, finish).
    struct Pending
    {
        VkCommandBuffer cb = VK_NULL_HANDLE;
        VkFence fence = VK_NULL_HANDLE;
        std::chrono::steady_clock::time_point start;
        bool keep = false;   // the caller owns the command buffer: finish() does not free it
        explicit operator bool() const { return cb != VK_NULL_HANDLE; }
    };

    /// Submits without waiting. The queue runs its submits in order, so a later submit may depend on
    /// this one; the caller must finish() it before the host reads what it wrote, before the command
    /// buffer is recorded again, and before the frame ends.
    /// `keep`: the caller owns the command buffer and records into it again (Runtime: keepCommandBuffers).
    Pending submitAsync(VkCommandBuffer cb, bool keep = false) const
    {
        Timeline* timeline = recording();
        if (timeline) timeline->cbClose(cb);
        endPassLabel(cb);
        VK_CHECK(vkEndCommandBuffer(cb));
        Pending p;
        p.cb = cb;
        p.keep = keep;
        VkFenceCreateInfo fi = {VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        VK_CHECK(vkCreateFence(device, &fi, nullptr, &p.fence));
        VkSubmitInfo si = {VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cb;
        p.start = std::chrono::steady_clock::now();
        const int64_t t0 = timeline ? Timeline::now() : 0;
        VK_CHECK(vkQueueSubmit(queue, 1, &si, p.fence));
        if (timeline) timeline->cbSubmitted(cb, t0, Timeline::now(), true);
        return p;
    }

    /// Waits for a submitAsync and frees it. Returns the wall time since the submit.
    double finish(Pending& p) const
    {
        Timeline* timeline = recording();
        const int64_t waitStart = timeline ? Timeline::now() : 0;
        VK_CHECK(vkWaitForFences(device, 1, &p.fence, VK_TRUE, 120ull * 1000 * 1000 * 1000));
        if (timeline) timeline->cbDone(p.cb, waitStart, Timeline::now());
        const double ms = msSince(p.start);
        vkDestroyFence(device, p.fence, nullptr);
        if (p.keep) {}
        else if (cbReuse) spareCbs.push_back(p.cb);
        else vkFreeCommandBuffers(device, pool, 1, &p.cb);
        p = {};
        return ms;
    }

    /// `attachment`: the image is also drawn into (a target of a baked raster pass, Bake::draw).
    Texture makeTexture(VkFormat format, uint32_t bytesPerPixel, uint32_t width, uint32_t height, uint32_t depth, uint32_t mips,
                        uint32_t layers, bool cube, bool storage, bool attachment = false) const
    {
        Texture t;
        t.format = format; t.bytesPerPixel = bytesPerPixel; t.width = width; t.height = height; t.depth = depth;
        t.mips = mips; t.layers = layers; t.cube = cube; t.storage = storage;
        VkImageCreateInfo ci = {VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
        ci.flags = cube ? VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT : 0;
        ci.imageType = depth > 1 ? VK_IMAGE_TYPE_3D : VK_IMAGE_TYPE_2D;
        ci.format = format;
        ci.extent = {width, height, depth};
        ci.mipLevels = mips;
        ci.arrayLayers = layers;
        ci.samples = VK_SAMPLE_COUNT_1_BIT;
        ci.tiling = VK_IMAGE_TILING_OPTIMAL;
        ci.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                   (storage ? VK_IMAGE_USAGE_STORAGE_BIT : 0) | (attachment ? VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT : 0);
        ci.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        VK_CHECK(vkCreateImage(device, &ci, nullptr, &t.image));
        VkMemoryRequirements req;
        vkGetImageMemoryRequirements(device, t.image, &req);
        VkMemoryAllocateInfo ai = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        ai.allocationSize = req.size;
        ai.memoryTypeIndex = memoryType(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        VK_CHECK(vkAllocateMemory(device, &ai, nullptr, &t.memory));
        VK_CHECK(vkBindImageMemory(device, t.image, t.memory, 0));

        VkImageViewCreateInfo vi = {VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
        vi.image = t.image;
        vi.viewType = cube ? VK_IMAGE_VIEW_TYPE_CUBE : depth > 1 ? VK_IMAGE_VIEW_TYPE_3D : VK_IMAGE_VIEW_TYPE_2D;
        vi.format = format;
        vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, mips, 0, layers};
        VK_CHECK(vkCreateImageView(device, &vi, nullptr, &t.view));
        vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, layers};
        VK_CHECK(vkCreateImageView(device, &vi, nullptr, &t.storageView));
        return t;
    }

    /// Moves the whole image to GENERAL, the layout it keeps: it is valid for sampling, storage and
    /// copies, so no pass has to track layouts. `data`, if given, holds every mip of every layer in
    /// the bake's order (for each layer, for each mip) and is uploaded; otherwise the image is cleared.
    void initTexture(const Texture& t, const std::vector<char>* data) const
    {
        Buffer staging;
        std::vector<VkBufferImageCopy> regions;
        if (data)
        {
            staging = makeBuffer(data->size(), VK_BUFFER_USAGE_TRANSFER_SRC_BIT, true);
            std::memcpy(staging.data, data->data(), data->size());
            VkDeviceSize offset = 0;
            for (uint32_t layer = 0; layer < t.layers; layer++)
            {
                for (uint32_t mip = 0; mip < t.mips; mip++)
                {
                    const uint32_t w = std::max(1u, t.width >> mip), h = std::max(1u, t.height >> mip), d = std::max(1u, t.depth >> mip);
                    VkBufferImageCopy region = {};
                    region.bufferOffset = offset;
                    region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, mip, layer, 1};
                    region.imageExtent = {w, h, d};
                    regions.push_back(region);
                    offset += (VkDeviceSize)w * h * d * t.bytesPerPixel;
                }
            }
            if (offset != data->size()) fail(format("texture data is %zu bytes, the image needs %llu", data->size(), (unsigned long long)offset));
        }
        VkCommandBuffer cb = begin();
        VkImageMemoryBarrier barrier = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
        barrier.srcQueueFamilyIndex = barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barrier.image = t.image;
        barrier.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, t.mips, 0, t.layers};
        barrier.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        barrier.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        barrier.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &barrier);
        if (data)
        {
            vkCmdCopyBufferToImage(cb, staging.buffer, t.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, (uint32_t)regions.size(), regions.data());
        }
        else
        {
            const VkClearColorValue zero = {};
            vkCmdClearColorImage(cb, t.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &zero, 1, &barrier.subresourceRange);
        }
        barrier.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        barrier.newLayout = VK_IMAGE_LAYOUT_GENERAL;
        barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, nullptr, 0, nullptr, 1, &barrier);
        submit(cb);
        if (data) destroy(staging);
    }

    /// Mip 0 of layer 0 as raw texels.
    std::vector<char> readTexture(const Texture& t) const
    {
        const VkDeviceSize size = (VkDeviceSize)t.width * t.height * t.depth * t.bytesPerPixel;
        Buffer staging = makeBuffer(size, VK_BUFFER_USAGE_TRANSFER_DST_BIT, true);
        VkBufferImageCopy region = {};
        region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        region.imageExtent = {t.width, t.height, t.depth};
        VkCommandBuffer cb = begin();
        vkCmdCopyImageToBuffer(cb, t.image, VK_IMAGE_LAYOUT_GENERAL, staging.buffer, 1, &region);
        submit(cb);
        std::vector<char> data((size_t)size);
        std::memcpy(data.data(), staging.data, data.size());
        destroy(staging);
        return data;
    }
};
}  // namespace replay
