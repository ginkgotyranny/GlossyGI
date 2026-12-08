/** The frame's training samples without a ray ("trainSampling" = pool; the user's design of 2026-12-07).

    With diffuse GI from the baked table only the specular network trains, so only glossy surface
    points are of use, and RandomSmooth's walks from the camera find them by chance: 7% to 49% of
    32,768 walks ended on one in the ten scenes, the rest was thrown away. This pass fills the
    batch with glossy points only, a fixed number per frame (the batch size), from two sources:

    - The screen. The rasterized G-buffer holds every glossy pixel of the frame with its position,
      normal, roughness and view direction: exactly what the specular network is asked for when the
      frame is shown. Up to `screenQuota` samples (80% of the batch by default) are glossy pixels,
      spread evenly over them (stratified over the pixels' rows, with one offset per frame). If
      the screen has fewer glossy pixels than the quota, the rest of the quota goes to the pool,
      so the batch keeps its size.
    - The pool: glossy surface points off the screen, so that a surface the camera turns to has
      been trained before it is seen. It is a list of hit records (which triangle, where on it)
      in two parts: one baked offline by walks from points along the camera's path
      (BakeSamplePool.cs.slang, the file <scene file>.gsp), and a ring the pass itself fills from
      the screen samples it takes (a few hundred a frame: what the camera has seen). A pool sample
      gets a random view direction on the side its surface was seen from.

    A record is five words: the packed hit and a flag word (bit 0: valid, bit 1: seen from behind).
    The surface is evaluated from the record every frame, so a point follows its object.

    The ring is read and written in the same dispatch, never the same slot: this frame's writes go
    to the `seenPerFrame` slots from `seenCursor` on, and the readable slots are the `seenCount`
    slots from `seenBase` on, which the host keeps apart. A slot nobody wrote holds zeros, which is
    no hit: such a sample takes a baked record instead.

    The pass traces nothing and writes the batch as RandomSmooth does, with no diffuse sample.
*/
import Scene.Shading;
import PathState;
import RayTraceHelper;
import NetworkParams;
import Utils.Sampling.SampleGenerator;
import Utils.Math.MathHelpers;

// The training batch (as RandomSmooth).
RWStructuredBuffer<float4> allPos;
RWStructuredBuffer<float4> allDir;
RWStructuredBuffer<float4> allNormal;
RWStructuredBuffer<float4> allAlbedo;
RWStructuredBuffer<float> allRoughness;
RWStructuredBuffer<PackedHitInfo> allVBuffer;
RWStructuredBuffer<float4> allColor;
RWStructuredBuffer<float4> allEmission;

RWStructuredBuffer<uint> diffActive;
RWStructuredBuffer<uint> diffIndex;
RWStructuredBuffer<DiffNetInput> diffInput;
RWStructuredBuffer<NetworkOutput> diffColor;

RWStructuredBuffer<uint> specActive;
RWStructuredBuffer<uint> specIndex;
RWStructuredBuffer<SpecNetInput> specInput;
RWStructuredBuffer<NetworkOutput> specColor;
RWStructuredBuffer<uint> specSrc;

// The frame's G-buffer and the render batch's specular mask, its prefix sum and its count. Read only.
RWTexture2D<PackedHitInfo> gVBuffer;
RWTexture2D<float4> gPos;
RWTexture2D<float4> gDir;
RWTexture2D<float4> gNormal;
RWTexture2D<float4> gAlbedo;
RWTexture2D<float> gRoughness;
RWStructuredBuffer<uint> screenSpecActive;
RWStructuredBuffer<uint> screenSpecIndex;   // exclusive prefix sum of the mask: a glossy pixel's row
ByteAddressBuffer screenCounts;             // word 1: the number of glossy pixels

// The pool: five words per record.
StructuredBuffer<uint> poolBaked;
RWStructuredBuffer<uint> poolSeen;

#ifndef ADJUST_SHADING_NORMALS
#define ADJUST_SHADING_NORMALS true
#endif

#include "NCRConfig.h"

#ifndef SPECULAR_ROUGHNESS_THRESHOLD
#define SPECULAR_ROUGHNESS_THRESHOLD NCR_SPECULAR_ROUGHNESS_THRESHOLD
#endif

struct TrainSample
{
    static const bool kAdjustShadingNormals = ADJUST_SHADING_NORMALS;
    static const float kSpecularRoughnessThreshold = SPECULAR_ROUGHNESS_THRESHOLD;
    static const uint kRecordWords = 5;
    static const uint kValid = 1u;
    static const uint kBackSide = 2u;

    // Set with the batch (NeuralRadiosity::bindRayBatchData).
    uint batchSize = 0;
    uint batchCount = 0;
    uint diffSize = 0;
    uint specSize = 0;
    uint enableDiff = 1;
    uint enableSpec = 1;

    uint2 frameDim = {};
    /// Most samples the screen gives.
    uint screenQuota = 0;
    /// Records of the baked pool.
    uint bakedCount = 0;
    /// The ring: its size, the slots readable in this frame, and where this frame writes.
    uint seenCapacity = 0;
    uint seenCount = 0;
    uint seenBase = 0;
    uint seenCursor = 0;
    uint seenPerFrame = 0;

    /// The pixel that has row `row` of the glossy pixels: the last one whose prefix sum is not above it.
    uint pixelOfRow(const uint row)
    {
        uint lo = 0;
        uint hi = frameDim.x * frameDim.y - 1;
        for (uint i = 0; i < 32; i++)
        {
            if (lo >= hi) break;
            const uint mid = lo + (hi - lo + 1) / 2;
            if (screenSpecIndex[mid] <= row) lo = mid;
            else hi = mid - 1;
        }
        return lo;
    }

    void execute(const uint idx)
    {
        if (idx >= batchSize) return;

        SampleGenerator sg = SampleGenerator(uint2(idx & 0xFFFu, idx >> 12), batchCount);
        // One offset for all screen samples of the frame.
        SampleGenerator frameSg = SampleGenerator(uint2(0u, 0u), batchCount);
        const float offset = sampleNext1D(frameSg);

        const uint screenCount = screenCounts.Load(4);
        const uint quota = min(screenQuota, screenCount);

        float3 pos = float3(0.f);
        float3 dir = float3(0.f);
        float3 normal = float3(0.f);
        float3 albedo = float3(0.f);
        float roughness = 1.f;
        uint4 packed = uint4(0u);
        bool active = false;

        if (idx < quota)
        {
            // A glossy pixel of this frame, as the specular network will be asked for it.
            const uint row = min(uint((float(idx) + offset) * (float(screenCount) / float(quota))), screenCount - 1);
            const uint pixIdx = pixelOfRow(row);
            const uint2 pixel = uint2(pixIdx % frameDim.x, pixIdx / frameDim.x);
            if (screenSpecActive[pixIdx] != 0u)
            {
                packed = gVBuffer[pixel];
                pos = gPos[pixel].xyz;
                dir = gDir[pixel].xyz;
                normal = gNormal[pixel].xyz;
                albedo = gAlbedo[pixel].xyz;
                roughness = gRoughness[pixel];
                active = true;

                // What the camera has seen goes into the ring, for the frames after it has turned away.
                if (idx < seenPerFrame && seenCapacity != 0u)
                {
                    const HitInfo hit = HitInfo(packed);
                    const ShadingData sd = loadShadingData(hit, pos - dir, dir);
                    const uint slot = ((seenCursor + idx) % seenCapacity) * kRecordWords;
                    poolSeen[slot + 0] = packed.x;
                    poolSeen[slot + 1] = packed.y;
                    poolSeen[slot + 2] = packed.z;
                    poolSeen[slot + 3] = packed.w;
                    poolSeen[slot + 4] = kValid | (sd.frontFacing ? 0u : kBackSide);
                }
            }
        }
        else
        {
            // A glossy surface point of the pool, seen from a random direction.
            const uint readable = bakedCount + seenCount;
            uint flags = 0u;
            if (readable != 0u)
            {
                const uint entry = min(uint(sampleNext1D(sg) * float(readable)), readable - 1);
                if (entry < bakedCount)
                {
                    const uint slot = entry * kRecordWords;
                    packed = uint4(poolBaked[slot + 0], poolBaked[slot + 1], poolBaked[slot + 2], poolBaked[slot + 3]);
                    flags = poolBaked[slot + 4];
                }
                else
                {
                    const uint slot = ((seenBase + (entry - bakedCount)) % seenCapacity) * kRecordWords;
                    packed = uint4(poolSeen[slot + 0], poolSeen[slot + 1], poolSeen[slot + 2], poolSeen[slot + 3]);
                    flags = poolSeen[slot + 4];
                    // A slot of the ring nobody wrote (a frame with fewer glossy pixels than it writes, or
                    // the first lap): a baked record instead, so that the batch keeps its size.
                    if ((flags & kValid) == 0u && bakedCount != 0u)
                    {
                        const uint baked = min(uint(sampleNext1D(sg) * float(bakedCount)), bakedCount - 1) * kRecordWords;
                        packed = uint4(poolBaked[baked + 0], poolBaked[baked + 1], poolBaked[baked + 2], poolBaked[baked + 3]);
                        flags = poolBaked[baked + 4];
                    }
                }
            }
            const HitInfo hit = HitInfo(packed);
            if ((flags & kValid) != 0u && hit.isValid())
            {
                // The surface's side first (it does not depend on the view), then a view direction on it.
                const ShadingData geometry = loadShadingData(hit, float3(0.f), float3(0.f, 0.f, 1.f));
                const float3 side = (flags & kBackSide) != 0u ? -geometry.faceN : geometry.faceN;
                float pdf = 0.f;
                const float3 local = sample_cosine_hemisphere_concentric(sampleNext2D(sg), pdf);
                const float3 tangent = perp_stark(side);
                const float3 toViewer = normalize(tangent * local.x + cross(side, tangent) * local.y + side * max(local.z, 0.05f));
                dir = -toViewer;

                const ShadingData sd = loadShadingData(hit, geometry.posW + toViewer, dir);
                let lod = ExplicitLodTextureSampler(0.f);
                let hints = getMaterialInstanceHints(hit, true, kAdjustShadingNormals);
                const IMaterialInstance mi = gScene.materials.getMaterialInstance(sd, lod, hints);
                const BSDFProperties bsdfProperties = mi.getProperties(sd);

                // As the G-buffer: no emitter, no back of a single-sided surface; and glossy still.
                const bool shown = !any(bsdfProperties.emission > 0.f) && (sd.mtl.isDoubleSided() || sd.frontFacing);
                if (shown && bsdfProperties.roughness <= kSpecularRoughnessThreshold)
                {
                    pos = sd.computeRayOrigin();
                    normal = sd.frame.N;
                    roughness = bsdfProperties.roughness;
                    albedo = all(bsdfProperties.diffuseReflectionAlbedo < 0.01f) ? bsdfProperties.specularReflectionAlbedo : bsdfProperties.diffuseReflectionAlbedo;
                    active = true;
                }
            }
        }

        if (!active)
        {
            pos = float3(0.f);
            dir = float3(0.f);
            normal = float3(0.f);
            albedo = float3(0.f);
            roughness = 1.f;
            packed = uint4(0u);
        }

        allColor[idx] = float4(active ? float3(1.f) : float3(0.f), 0.f);
        allEmission[idx] = float4(0.f);
        allVBuffer[idx] = packed;
        allPos[idx] = float4(pos, 1.f);
        allDir[idx] = float4(dir, 0.f);
        allNormal[idx] = float4(normal, 0.f);
        allAlbedo[idx] = float4(albedo, 0.f);
        allRoughness[idx] = roughness;

        const uint specAct = active ? 1u : 0u;
        diffActive[idx] = 0u;
        diffIndex[idx] = 0u;
        specActive[idx] = specAct;
        specIndex[idx] = specAct;
    }
};

ParameterBlock<TrainSample> gTrainSample;

[numthreads(256, 1, 1)]
void main(uint3 dispatchThreadId : SV_DispatchThreadID)
{
    gTrainSample.execute(dispatchThreadId.x);
}
