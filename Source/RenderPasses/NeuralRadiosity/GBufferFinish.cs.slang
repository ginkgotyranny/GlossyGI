/** What the rasterized G-buffer (GBufferRaster.3d.slang) cannot write, per pixel:
    - the view direction of a pixel a network or the table shades (the rasterizer has no target left for it);
    - the pixels no surface was drawn at: the environment map's colour, and the values FirstSmoothPass
      left for a ray that missed;
    - the masks that say which pixels get a row of the diffuse and of the specular network.
    It reads the camera and the environment map and no geometry or material.

    It only reads what the rasterizer drew. No compute pass may write a render target: the phone's
    GPU (Maleoon 955) does not store a block of 8x8 pixels of a render target again when the draw
    produced what the previous draw left there, so whatever a compute pass wrote into such a block
    in between stays (found 2026-12-06: with the pixel's colour drawn straight into gColor, glossy
    pixels, which the draw always gives the colour 1, kept the previous frame's resolved colour and
    the networks' answers multiplied up frame after frame). So the draw's colour has a texture of
    its own, gRasterColor, which this pass copies into gColor, and the targets are cleared to what
    a pixel without a surface must hold (gPos, gRoughness) instead of being completed here.
*/
import Scene.Scene;
import Scene.HitInfo;
import Utils.Math.Ray;

#ifndef USE_ENV_LIGHT
#define USE_ENV_LIGHT 1
#endif

#include "NCRConfig.h"

#ifndef SPECULAR_ROUGHNESS_THRESHOLD
#define SPECULAR_ROUGHNESS_THRESHOLD NCR_SPECULAR_ROUGHNESS_THRESHOLD
#endif

// 1: rough pixels take their radiance from the baked diffuse GI table (DiffuseLookup.cs.slang) and get no network row.
#ifndef DIFFUSE_CACHE
#define DIFFUSE_CACHE 0
#endif

// Drawn by GBufferRaster, read only.
RWTexture2D<PackedHitInfo> gVBuffer;
RWTexture2D<uint> gActive;
RWTexture2D<float4> gRasterColor;
RWTexture2D<float> gRoughness;
// Written here.
RWTexture2D<float4> gColor;
RWTexture2D<float4> gDir;

RWStructuredBuffer<uint> diffActive;
RWStructuredBuffer<uint> diffIndex;
RWStructuredBuffer<uint> specActive;
RWStructuredBuffer<uint> specIndex;

struct GBufferFinish
{
    static const bool kUseEnvLight = USE_ENV_LIGHT;
    static const float kSpecularRoughnessThreshold = SPECULAR_ROUGHNESS_THRESHOLD;

    uint2 frameDim = {};

    void execute(const uint2 pixel)
    {
        if (any(pixel >= frameDim)) return;
        const uint pixIdx = pixel.y * frameDim.x + pixel.x;

        const Ray ray = gScene.camera.computeRayPinhole(pixel, frameDim);
        const bool active = gActive[pixel] != 0u;
        const float roughness = gRoughness[pixel];   // 1 where nothing was drawn: the target is cleared to it

        // The pixel's colour before a network's answer: the surface's, or the sky's where nothing was drawn.
        float4 color = gRasterColor[pixel];
        const HitInfo hit = HitInfo(gVBuffer[pixel]);
        if (!hit.isValid()) color = float4(kUseEnvLight ? gScene.envMap.eval(ray.dir) : float3(0.f), 0.f);
        // The colour's alpha is 0 (with diffuseGI = baked the draw uses it for a flag DiffuseLookup reads,
        // and that pass then writes the rough pixels).
        gColor[pixel] = float4(color.rgb, 0.f);
        gDir[pixel] = float4(active ? ray.dir : float3(0.f), 0.f);

        uint diffAct = (active && roughness > kSpecularRoughnessThreshold) ? 1 : 0;
#if DIFFUSE_CACHE
        diffAct = 0;
#endif
        const uint specAct = (active && roughness <= kSpecularRoughnessThreshold) ? 1 : 0;
        diffActive[pixIdx] = diffAct;
        diffIndex[pixIdx] = diffAct;
        specActive[pixIdx] = specAct;
        specIndex[pixIdx] = specAct;
    }
};

ParameterBlock<GBufferFinish> gGBufferFinish;

[numthreads(16, 16, 1)]
void main(uint3 dispatchThreadId : SV_DispatchThreadID)
{
    gGBufferFinish.execute(dispatchThreadId.xy);
}
