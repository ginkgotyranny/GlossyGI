/** Diffuse GI of the rasterized G-buffer's rough pixels, from the baked table (diffuseGI = baked).

    The flow the pass belongs to (2026-12-07, the user's design):

        GBufferRaster      draws the G-buffer and nothing else: position, normal, albedo, roughness, ...
        GBufferFinish      sorts the pixels by roughness: glossy ones get a row of the specular network
        DiffuseLookup      rough pixels: the table's value at the pixel's position and normal   } side by
        the network        glossy pixels: SpecNet's answer                                      } side
        ResolvePass        puts both into the picture

    This pass reads the G-buffer and the table, no geometry, no material and no camera, and nothing
    the network's side writes; the network's side reads nothing this pass writes. So the two can run
    at the same time. On the desktop both are on one GPU and the order does not matter. On the phone
    the network runs on the NPU, the GPU has nothing to do meanwhile, and the runtime submits this
    pass just before the NPU call instead of where the bake recorded it (ohos/replay/ncr_runtime.cpp).
    Before, the lookup was part of GBufferRaster's fragment stage and the NPU could only start after it.

    What a rough pixel shows is reflectance x table value. The reflectance depends on the material and
    the view direction (diffuseCacheReflectance), so the draw writes it: the colour target holds it in
    rgb for a rough pixel, and 1 in alpha when the surface is seen from behind (the table files a
    surface under its normal on the side it is seen from). gColor is written for rough pixels only;
    a glossy pixel keeps what GBufferFinish gave it, which ResolvePass multiplies the network's answer into.

    Like GBufferFinish, the pass only reads what the rasterizer drew (no compute pass may write a
    render target: GBufferFinish.cs.slang).
*/
import DiffuseCacheTable;

#include "NCRConfig.h"

#ifndef SPECULAR_ROUGHNESS_THRESHOLD
#define SPECULAR_ROUGHNESS_THRESHOLD NCR_SPECULAR_ROUGHNESS_THRESHOLD
#endif

// Drawn by GBufferRaster, read only.
RWTexture2D<uint> gActive;
RWTexture2D<float4> gRasterColor;
RWTexture2D<float> gRoughness;
RWTexture2D<float4> gNormal;
RWTexture2D<float4> gPrimaryPos;
// Written here, for rough pixels.
RWTexture2D<float4> gColor;

struct DiffuseLookup
{
    static const float kSpecularRoughnessThreshold = SPECULAR_ROUGHNESS_THRESHOLD;

    uint2 frameDim = {};
    // A member of this block, as in the other passes (a block of its own left a pass without output on Vulkan).
    DiffuseCache diffuseCache;

    void execute(const uint2 pixel)
    {
        if (any(pixel >= frameDim)) return;
        // The same test as GBufferFinish's masks: a surface a network or the table shades, and rough.
        const bool rough = gActive[pixel] != 0u && gRoughness[pixel] > kSpecularRoughnessThreshold;
        if (!rough) return;

        const float4 surface = gRasterColor[pixel];   // rgb: reflectance; a: 1 when seen from behind
        const float3 n = gNormal[pixel].xyz;
        const float3 normal = surface.a != 0.f ? -n : n;
        const float3 radiance = surface.rgb * diffuseCache.eval(gPrimaryPos[pixel].xyz, normal);
        gColor[pixel] = float4(radiance, 0.f);
    }
};

ParameterBlock<DiffuseLookup> gDiffuseLookup;

[numthreads(16, 16, 1)]
void main(uint3 dispatchThreadId : SV_DispatchThreadID)
{
    gDiffuseLookup.execute(dispatchThreadId.xy);
}
