// Primary visibility by rasterization in the runtime: the draw that fills the target FirstSmoothPass
// reads for the first segment of its paths (NeuralRadiosity's "primaryRaster"; on the desktop Falcor
// draws it with PrimaryRaster.3d.slang, here the runtime does with its own shaders/PrimaryRaster).
//
// The target is a texture of the bake (RG32Uint; the bake names it primary.id): x = 0 where nothing
// is, 1 where a surface that is not opaque is in front (FirstSmoothPass traces those pixels as it
// did), else the geometry instance's id + 2 with the triangle's index in y.
//
// One draw per geometry instance of the bake, from the scene's own vertex and index buffers bound
// as storage buffers (no vertex layout), with the instance's transform as it is now.
#pragma once
#include "replay_vk.h"

namespace replay
{
struct PrimaryRaster
{
    struct Push
    {
        float viewProj[16];   // Falcor's camera.data.viewProjMat, row by row
        float world[12];      // the instance's 3x4 world matrix, row by row
        uint32_t vertexWord, vertexWords, indexWord, id;
    };
    /// One draw: a geometry instance of the bake.
    struct Draw
    {
        uint32_t geometry;   // global geometry instance id: its transform is transforms[12 * geometry]
        uint32_t vertexWord, indexWord, vertices, id;
    };
    static constexpr uint32_t kTraceRay = 1, kFirstInstance = 2, kIndex16 = 0x80000000u, kNotIndexed = 0xffffffffu;

    VkRenderPass renderPass = VK_NULL_HANDLE;
    VkFramebuffer framebuffer = VK_NULL_HANDLE;
    VkDescriptorSetLayout setLayout = VK_NULL_HANDLE;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VkPipeline pipeline = VK_NULL_HANDLE;
    VkDescriptorSet set = VK_NULL_HANDLE;
    VkImage depthImage = VK_NULL_HANDLE;
    VkDeviceMemory depthMemory = VK_NULL_HANDLE;
    VkImageView depthView = VK_NULL_HANDLE;
    uint32_t width = 0, height = 0, vertexWords = 0;
    std::vector<Draw> draws;

    bool created() const { return pipeline != VK_NULL_HANDLE; }

    /// `target` must have been created as a colour attachment (Device::makeTexture) and is in the
    /// GENERAL layout, as every texture of a bake is. `indices` may be null (no indexed geometry).
    void create(const Device& dev, VkDescriptorPool pool, const std::string& shaderDir, const Texture& target, const Buffer& vertices,
                const Buffer* indices, uint32_t vertexStride)
    {
        if (target.format != VK_FORMAT_R32G32_UINT) fail("the primary visibility target is not RG32Uint");
        if (vertexStride % 4 != 0) fail("the scene's vertex stride is not a multiple of four bytes");
        width = target.width;
        height = target.height;
        vertexWords = vertexStride / 4;

        // A depth buffer of the runtime's own.
        VkFormat depthFormat = VK_FORMAT_UNDEFINED;
        for (VkFormat f : {VK_FORMAT_D32_SFLOAT, VK_FORMAT_X8_D24_UNORM_PACK32, VK_FORMAT_D24_UNORM_S8_UINT, VK_FORMAT_D16_UNORM})
        {
            VkFormatProperties p;
            vkGetPhysicalDeviceFormatProperties(dev.physical, f, &p);
            if (p.optimalTilingFeatures & VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT)
            {
                depthFormat = f;
                break;
            }
        }
        if (depthFormat == VK_FORMAT_UNDEFINED) fail("no depth format to rasterize the primary visibility with");
        VkImageCreateInfo ici = {VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
        ici.imageType = VK_IMAGE_TYPE_2D;
        ici.format = depthFormat;
        ici.extent = {width, height, 1};
        ici.mipLevels = ici.arrayLayers = 1;
        ici.samples = VK_SAMPLE_COUNT_1_BIT;
        ici.tiling = VK_IMAGE_TILING_OPTIMAL;
        ici.usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT;
        VK_CHECK(vkCreateImage(dev.device, &ici, nullptr, &depthImage));
        VkMemoryRequirements req;
        vkGetImageMemoryRequirements(dev.device, depthImage, &req);
        VkMemoryAllocateInfo ai = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        ai.allocationSize = req.size;
        ai.memoryTypeIndex = dev.memoryType(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        VK_CHECK(vkAllocateMemory(dev.device, &ai, nullptr, &depthMemory));
        VK_CHECK(vkBindImageMemory(dev.device, depthImage, depthMemory, 0));
        VkImageViewCreateInfo vi = {VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
        vi.image = depthImage;
        vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
        vi.format = depthFormat;
        vi.subresourceRange = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1};
        VK_CHECK(vkCreateImageView(dev.device, &vi, nullptr, &depthView));

        // The target stays in GENERAL, the layout the compute passes read it in; the depth buffer is
        // cleared every time and not kept.
        VkAttachmentDescription attachments[2] = {};
        attachments[0].format = target.format;
        attachments[0].samples = VK_SAMPLE_COUNT_1_BIT;
        attachments[0].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        attachments[0].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        attachments[0].stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        attachments[0].stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
        attachments[0].initialLayout = attachments[0].finalLayout = VK_IMAGE_LAYOUT_GENERAL;
        attachments[1].format = depthFormat;
        attachments[1].samples = VK_SAMPLE_COUNT_1_BIT;
        attachments[1].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        attachments[1].storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
        attachments[1].stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        attachments[1].stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
        attachments[1].initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        attachments[1].finalLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
        const VkAttachmentReference colorRef = {0, VK_IMAGE_LAYOUT_GENERAL};
        const VkAttachmentReference depthRef = {1, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL};
        VkSubpassDescription subpass = {};
        subpass.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
        subpass.colorAttachmentCount = 1;
        subpass.pColorAttachments = &colorRef;
        subpass.pDepthStencilAttachment = &depthRef;
        // Compute passes wrote and read the target before, and FirstSmoothPass reads it right after.
        VkSubpassDependency dependencies[2] = {};
        dependencies[0].srcSubpass = VK_SUBPASS_EXTERNAL;
        dependencies[0].dstSubpass = 0;
        dependencies[0].srcStageMask = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT;
        dependencies[0].dstStageMask = VK_PIPELINE_STAGE_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
        dependencies[0].srcAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
        dependencies[0].dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
                                        VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
        dependencies[1].srcSubpass = 0;
        dependencies[1].dstSubpass = VK_SUBPASS_EXTERNAL;
        dependencies[1].srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
        dependencies[1].dstStageMask = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT;
        dependencies[1].srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
        dependencies[1].dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT;
        VkRenderPassCreateInfo rp = {VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO};
        rp.attachmentCount = 2;
        rp.pAttachments = attachments;
        rp.subpassCount = 1;
        rp.pSubpasses = &subpass;
        rp.dependencyCount = 2;
        rp.pDependencies = dependencies;
        VK_CHECK(vkCreateRenderPass(dev.device, &rp, nullptr, &renderPass));
        const VkImageView views[2] = {target.storageView, depthView};
        VkFramebufferCreateInfo fb = {VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO};
        fb.renderPass = renderPass;
        fb.attachmentCount = 2;
        fb.pAttachments = views;
        fb.width = width;
        fb.height = height;
        fb.layers = 1;
        VK_CHECK(vkCreateFramebuffer(dev.device, &fb, nullptr, &framebuffer));

        // The scene's vertices and indices, read by the vertex shader.
        const VkDescriptorSetLayoutBinding bindings[2] = {
            {0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_VERTEX_BIT, nullptr},
            {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_VERTEX_BIT, nullptr}};
        VkDescriptorSetLayoutCreateInfo sl = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        sl.bindingCount = 2;
        sl.pBindings = bindings;
        VK_CHECK(vkCreateDescriptorSetLayout(dev.device, &sl, nullptr, &setLayout));
        const VkPushConstantRange range = {VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(Push)};
        VkPipelineLayoutCreateInfo pl = {VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        pl.setLayoutCount = 1;
        pl.pSetLayouts = &setLayout;
        pl.pushConstantRangeCount = 1;
        pl.pPushConstantRanges = &range;
        VK_CHECK(vkCreatePipelineLayout(dev.device, &pl, nullptr, &layout));
        VkDescriptorSetAllocateInfo da = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        da.descriptorPool = pool;
        da.descriptorSetCount = 1;
        da.pSetLayouts = &setLayout;
        VK_CHECK(vkAllocateDescriptorSets(dev.device, &da, &set));
        const VkDescriptorBufferInfo infos[2] = {{vertices.buffer, 0, VK_WHOLE_SIZE}, {(indices ? *indices : vertices).buffer, 0, VK_WHOLE_SIZE}};
        VkWriteDescriptorSet writes[2] = {{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET}, {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET}};
        for (uint32_t i = 0; i < 2; i++)
        {
            writes[i].dstSet = set;
            writes[i].dstBinding = i;
            writes[i].descriptorCount = 1;
            writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            writes[i].pBufferInfo = &infos[i];
        }
        vkUpdateDescriptorSets(dev.device, 2, writes, 0, nullptr);

        VkShaderModule modules[2];
        const char* files[2] = {"/PrimaryRasterVS.spv", "/PrimaryRasterPS.spv"};
        for (int i = 0; i < 2; i++)
        {
            const std::vector<char> code = readFile(shaderDir + files[i]);
            VkShaderModuleCreateInfo sm = {VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
            sm.codeSize = code.size();
            sm.pCode = reinterpret_cast<const uint32_t*>(code.data());
            VK_CHECK(vkCreateShaderModule(dev.device, &sm, nullptr, &modules[i]));
        }
        const VkPipelineShaderStageCreateInfo stages[2] = {
            {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT, modules[0], "main", nullptr},
            {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_FRAGMENT_BIT, modules[1], "main", nullptr}};
        VkPipelineVertexInputStateCreateInfo vertexInput = {VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
        VkPipelineInputAssemblyStateCreateInfo assembly = {VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
        assembly.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
        const VkViewport viewport = {0.0f, 0.0f, (float)width, (float)height, 0.0f, 1.0f};
        const VkRect2D scissor = {{0, 0}, {width, height}};
        VkPipelineViewportStateCreateInfo viewports = {VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
        viewports.viewportCount = 1;
        viewports.pViewports = &viewport;
        viewports.scissorCount = 1;
        viewports.pScissors = &scissor;
        // No culling: a ray hits either side (the pass's default; its forced cull modes are not baked for the phone).
        VkPipelineRasterizationStateCreateInfo raster = {VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
        raster.polygonMode = VK_POLYGON_MODE_FILL;
        raster.cullMode = VK_CULL_MODE_NONE;
        raster.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
        raster.lineWidth = 1.0f;
        VkPipelineMultisampleStateCreateInfo multisample = {VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
        multisample.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
        // The nearest surface wins; of two in one place, the one drawn first.
        VkPipelineDepthStencilStateCreateInfo depth = {VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
        depth.depthTestEnable = VK_TRUE;
        depth.depthWriteEnable = VK_TRUE;
        depth.depthCompareOp = VK_COMPARE_OP_LESS;
        VkPipelineColorBlendAttachmentState blendAttachment = {};
        blendAttachment.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT;
        VkPipelineColorBlendStateCreateInfo blend = {VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
        blend.attachmentCount = 1;
        blend.pAttachments = &blendAttachment;
        VkGraphicsPipelineCreateInfo ci = {VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
        ci.stageCount = 2;
        ci.pStages = stages;
        ci.pVertexInputState = &vertexInput;
        ci.pInputAssemblyState = &assembly;
        ci.pViewportState = &viewports;
        ci.pRasterizationState = &raster;
        ci.pMultisampleState = &multisample;
        ci.pDepthStencilState = &depth;
        ci.pColorBlendState = &blend;
        ci.layout = layout;
        ci.renderPass = renderPass;
        VK_CHECK(vkCreateGraphicsPipelines(dev.device, VK_NULL_HANDLE, 1, &ci, nullptr, &pipeline));
        for (VkShaderModule m : modules) vkDestroyShaderModule(dev.device, m, nullptr);
    }

    /// Draws the scene as it is now into the target. `viewProj` is Falcor's camera.data.viewProjMat
    /// (16 floats, row by row), `transforms` the instances' 3x4 world matrices (12 floats per id).
    void record(VkCommandBuffer cb, const float* viewProj, const float* transforms) const
    {
        VkClearValue clears[2] = {};
        clears[1].depthStencil = {1.0f, 0};
        VkRenderPassBeginInfo begin = {VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO};
        begin.renderPass = renderPass;
        begin.framebuffer = framebuffer;
        begin.renderArea = {{0, 0}, {width, height}};
        begin.clearValueCount = 2;
        begin.pClearValues = clears;
        vkCmdBeginRenderPass(cb, &begin, VK_SUBPASS_CONTENTS_INLINE);
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, layout, 0, 1, &set, 0, nullptr);
        Push push;
        std::memcpy(push.viewProj, viewProj, sizeof(push.viewProj));
        push.vertexWords = vertexWords;
        for (const Draw& d : draws)
        {
            std::memcpy(push.world, transforms + (size_t)d.geometry * 12, sizeof(push.world));
            push.vertexWord = d.vertexWord;
            push.indexWord = d.indexWord;
            push.id = d.id;
            vkCmdPushConstants(cb, layout, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(Push), &push);
            vkCmdDraw(cb, d.vertices, 1, 0, 0);
        }
        vkCmdEndRenderPass(cb);
    }

    void destroy(const Device& dev)
    {
        if (pipeline) vkDestroyPipeline(dev.device, pipeline, nullptr);
        if (layout) vkDestroyPipelineLayout(dev.device, layout, nullptr);
        if (setLayout) vkDestroyDescriptorSetLayout(dev.device, setLayout, nullptr);
        if (framebuffer) vkDestroyFramebuffer(dev.device, framebuffer, nullptr);
        if (renderPass) vkDestroyRenderPass(dev.device, renderPass, nullptr);
        if (depthView) vkDestroyImageView(dev.device, depthView, nullptr);
        if (depthImage) vkDestroyImage(dev.device, depthImage, nullptr);
        if (depthMemory) vkFreeMemory(dev.device, depthMemory, nullptr);
        pipeline = VK_NULL_HANDLE;
        set = VK_NULL_HANDLE;   // freed with its pool
    }
};
}  // namespace replay
