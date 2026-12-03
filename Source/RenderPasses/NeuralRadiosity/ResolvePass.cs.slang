import Scene.Shading;
import NetworkParams;

// Output channels
RWTexture2D<PackedHitInfo> gVBuffer;
RWTexture2D<uint> gActive;
RWTexture2D<float4> gColor;

RWTexture2D<float4> tempColor;
RWTexture2D<float4> prevPosRoughness;

// Output G-Buffer channels
RWTexture2D<float4> gPos;
RWTexture2D<float4> gDir;
RWTexture2D<float4> gNormal;
RWTexture2D<float4> gAlbedo;
RWTexture2D<float> gRoughness;
RWTexture2D<float4> gPrimaryPos;

// First smooth buffers
RWStructuredBuffer<uint> diffActive;
RWStructuredBuffer<uint> diffIndex;
RWStructuredBuffer<NetworkOutput> diffColor;

// Specular buffers
RWStructuredBuffer<uint> specActive;
RWStructuredBuffer<uint> specIndex;
RWStructuredBuffer<NetworkOutput> specColor;

// debug
RWStructuredBuffer<float4> debug;


#ifndef RAY_FLAGS
#define RAY_FLAGS true
#endif

#include "NCRConfig.h"

#ifndef NUM_CLUSTERS
#define NUM_CLUSTERS NCR_NUM_CLUSTERS
#endif

struct ResolvePass
{
    static const uint kRayFlags = RAY_FLAGS;
    static const uint numClusters = NUM_CLUSTERS;

    uint2 frameDim = {};
    uint frameCount = 0;
    uint savePrevPos;
    uint diffBegin;
    uint specBegin;
    uint diffSize = 0;
    uint specSize = 0;
    /// First diffuse row in diffColor; nonzero when it shares a buffer with specColor.
    uint diffColorOffset = 0;

    void execute(const uint2 pixel)
    {
        if (any(pixel >= frameDim)) return;

        uint pixIdx = pixel.y * frameDim.x + pixel.x;
        // The pixel holds the path throughput. The result is kept in a local and written to both
        // images: loading gColor again after storing to it returns the value from before the store
        // on the Maleoon 955 driver (ohos/probes/gpu, test "readback").
        float4 color = gColor[pixel];

        // Which rows of this window hold the pixel, if any; a pixel without a network row belongs to
        // the first window. The pass decides this first and leaves in one place: with a `return` inside
        // each branch, the Maleoon 955 driver zeroed `color` for the pixels without a row whenever
        // their subgroup (two rows of 16 pixels) also held a diffuse pixel of the window, so emitters
        // lost their rim (ohos/README.md).
        const bool spec = specActive[pixIdx] != 0;
        const bool diff = !spec && diffActive[pixIdx] != 0;
        uint row = 0;
        bool inWindow = specBegin == 0 && diffBegin == 0;
        if (spec)
        {
            row = specIndex[pixIdx] - specBegin;
            inWindow = row < specSize;
        }
        else if (diff)
        {
            row = diffIndex[pixIdx] - diffBegin;
            inWindow = row < diffSize;
        }
        if (!inWindow) return;

        if (spec) color *= specColor[row].toFloat4();
        else if (diff) color *= diffColor[diffColorOffset + row].toFloat4();
        if (spec || diff) gColor[pixel] = color;

        if (savePrevPos != 0) prevPosRoughness[pixel] = float4(gPos[pixel].xyz, gRoughness[pixel]);
        tempColor[pixel] = color;
    }
}


ParameterBlock<ResolvePass> gResolvePass;


[numthreads(16, 16, 1)]
void main(uint3 dispatchThreadId: SV_DispatchThreadID)
{
    gResolvePass.execute(dispatchThreadId.xy);
}
