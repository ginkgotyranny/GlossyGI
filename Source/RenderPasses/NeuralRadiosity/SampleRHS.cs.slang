import Scene.Shading;
import Scene.RaytracingInline;
import Rendering.Lights.EmissiveLightSampler;
import Utils.Sampling.SampleGenerator;
import PathState;
import RayTraceHelper;
import NetworkParams;

// LHS batch buffers
RWStructuredBuffer<float4> lhsPos;
RWStructuredBuffer<float4> lhsDir;
RWStructuredBuffer<PackedHitInfo> lhsVBuffer;
RWStructuredBuffer<uint> lhsDiffActive;
RWStructuredBuffer<uint> lhsSpecActive;

// RHS batch buffers
RWStructuredBuffer<float4> rhsPos;
RWStructuredBuffer<float4> rhsDir;
RWStructuredBuffer<float4> rhsNormal;
RWStructuredBuffer<float4> rhsAlbedo;
RWStructuredBuffer<float> rhsRoughness;
RWStructuredBuffer<PackedHitInfo> rhsVBuffer;
RWStructuredBuffer<float4> rhsColor;
RWStructuredBuffer<float4> rhsEmission;

RWStructuredBuffer<uint> rhsDiffActive;
RWStructuredBuffer<uint> rhsDiffIndex;


#define is_valid(name) (is_valid_##name != 0)

#ifndef USE_ALPHA_TEST
#define USE_ALPHA_TEST true
#endif

#ifndef ADJUST_SHADING_NORMALS
#define ADJUST_SHADING_NORMALS true
#endif

#ifndef USE_ENV_LIGHT
#define USE_ENV_LIGHT true
#endif

#ifndef RAY_FLAGS
#define RAY_FLAGS true
#endif

#include "NCRConfig.h"

#ifndef SPECULAR_ROUGHNESS_THRESHOLD
#define SPECULAR_ROUGHNESS_THRESHOLD NCR_SPECULAR_ROUGHNESS_THRESHOLD
#endif

#ifndef NUM_RHS
#define NUM_RHS NCR_NUM_RHS_INIT
#endif

// 1: a path ends with a lookup in the baked diffuse GI table instead of a query of the diffuse network.
#ifndef DIFFUSE_CACHE
#define DIFFUSE_CACHE 0
#endif
#if DIFFUSE_CACHE
import DiffuseCache;
#endif


struct SampleRHS
{
    static const bool kUseAlphaTest = USE_ALPHA_TEST;
    static const bool kAdjustShadingNormals = ADJUST_SHADING_NORMALS;
    static const bool kUseEnvLight = USE_ENV_LIGHT;
    static const uint kRayFlags = RAY_FLAGS;
    static const float kEnvMapDepth = 100000000.0f; // Arbitrary big number
    static const int kMaxRecursionDepth = 16;
    static const float kSpecularRoughnessThreshold = SPECULAR_ROUGHNESS_THRESHOLD;
    static const uint kRandomBase = 2654435761u;
    static const uint numRHS = NUM_RHS;

    uint batchSize = 0;
    uint batchCount = 0;

    bool useNEE = false;
    /// Glossy RHS hits (roughness <= threshold) continue along a BSDF sample, like
    /// delta hits, up to this many times before the diffuse network is queried.
    /// The diffuse network then only has to represent rough surfaces. 0 queries it
    /// at the first non-delta hit (legacy).
    uint maxGlossyBounces = 0;
    /// What a glossy hit does once the glossy budget is spent: nonzero queries the
    /// diffuse network there, zero ends the path (keeping the NEE gathered so far).
    /// Querying is only safe when the diffuse network also trains on glossy samples;
    /// otherwise it extrapolates and, e.g., lit the kitchen floor under the table 2x.
    uint queryGlossyFallback = 1;
    bool useEmissiveLights = false;
    bool useAnalyticLights = false;
    bool useEnvLights = false;
    EmissiveLightSampler emissiveSampler;
#if DIFFUSE_CACHE
    DiffuseCache diffuseCache;
#endif

    void generatePath(const uint idx, out PathState path)
    {
        // `out` parameters are undefined on entry; the caller's `= {}` does not carry
        // over. Fully initialize before touching the flag bits (DXIL otherwise folds
        // the undefined flags and isActive() reads back false).
        path = {};
        path.setActive();
        path.id = idx;
        path.thp = float3(1.f);

        // Create sample generator.
        path.sg = SampleGenerator(uint2(idx & 0xFFFu, idx >> 12), batchCount);

        // Unspecified:
        // - path.origin
        // - path.dir
        // - path.setHit(hit);
    }

    /// Probability that sampleDirect picks the emissive geometry.
    float emissiveSelectionPdf()
    {
        const float n = (useEnvLights ? 1.f : 0.f) + (useEmissiveLights ? 1.f : 0.f) + (useAnalyticLights ? 1.f : 0.f);
        return (useEmissiveLights && n > 0.f) ? 1.f / n : 0.f;
    }

    /// Next-event estimation at one surface vertex: MIS-weighted direct light toward
    /// the outgoing direction of sd, not yet multiplied by the path throughput.
    /// Environment light selection returns zero (no env NEE); misses carry it instead.
    float3 sampleDirect(const ShadingData sd, const IMaterialInstance mi, inout SampleGenerator sg)
    {
        uint lightType;
        float selectionPdf;
        if (!selectLightType(lightType, selectionPdf, sg, useEmissiveLights, useAnalyticLights, useEnvLights)) return float3(0.f);

        LightSample ls = {};
        bool ok = false;
        if (lightType == (uint)LightType::Analytic) ok = generateAnalyticLightSample(sd, sg, ls);
        else if (lightType == (uint)LightType::Emissive) ok = generateEmissiveSample(emissiveSampler, sd, true, sg, ls);
        if (!ok) return float3(0.f);

        ls.pdf *= selectionPdf;
        ls.Li /= selectionPdf;
        SceneRayQuery<kUseAlphaTest> visibilityQuery;
        if (!visibilityQuery.traceVisibilityRay(ls.getVisibilityRay(), kRayFlags)) return float3(0.f);

        const float mis = (lightType == (uint)LightType::Analytic) ? 1.f : ls.pdf / (ls.pdf + mi.evalPdf(sd, ls.dir, true));
        return ls.Li * mi.eval(sd, ls.dir, sg) * mis;
    }

    void execute(const uint idx, const uint rhsIdx)
    {
        if (any(idx >= batchSize))
            return;

        const uint rayIdx = idx * numRHS + rhsIdx;

        // Load LHS data.
        // loadLHSData(idx, rhsIdx);
        float3 lPos = lhsPos[idx].xyz;
        float3 lDir = lhsDir[idx].xyz;
        HitInfo lHit = unpackHitInfo(lhsVBuffer[idx]);
        bool valid = lhsDiffActive[idx] != 0 || lhsSpecActive[idx] != 0;

        // Load shading data.
        ShadingData lSd = loadShadingData(lHit, lPos, lDir);
        lSd.posW = lPos;

        // Create material instance.
        let lod = ExplicitLodTextureSampler(0.f);
        let hints = getMaterialInstanceHints(lHit, true, kAdjustShadingNormals);
        IMaterialInstance lMi = gScene.materials.getMaterialInstance(lSd, lod, hints);
        BSDFProperties lBsdfProperties = lMi.getProperties(lSd);

        // Initialize path state.
        PathState path = {};
        generatePath(rayIdx, path);
        path.origin = lPos;
        path.dir = lDir;
        path.setHit(lHit);

        // Prepare ray query structures.
        SceneRayQuery<kUseAlphaTest> sceneRayQuery;
        HitInfo hit;
        float3 color = float3(0.f);

        // G-Buffer values.
        float3 pos = float3(0.f);
        float3 dir = float3(0.f);
        float3 normal = float3(0.f);
        float3 albedo = float3(0.f);
        float roughness = 1.f;

#if DIFFUSE_CACHE
        // What the path's last vertex looks up in the baked table.
        // The lookup itself runs after the loop. Inside it, in a scene with two material types
        // (kitchen), the pass wrote nothing at all on Vulkan (NVIDIA 5070 Ti; D3D12 was fine).
        bool baked = false;
        float3 bakedPos = float3(0.f);
        float3 bakedNormal = float3(0.f);
        float3 bakedReflectance = float3(0.f);
#endif

        // NEE terms of every scatter vertex, already times the path throughput.
        float3 direct = float3(0.f);
        if (valid && useNEE) direct = sampleDirect(lSd, lMi, path.sg);

        // Sample BSDF.
        BSDFSample bs = {};
        bool bsdfValid = false;
        if (valid) bsdfValid = lMi.sample(lSd, path.sg, bs);
        if (bsdfValid) bsdfValid = generateScatterRay(bs, lSd, lMi, path, kSpecularRoughnessThreshold);

        // MIS state of the last scatter vertex, used when its BSDF ray hits an emitter.
        float3 misPos = lSd.posW;
        float3 misFaceN = lSd.getOrientedFaceNormal();
        float misBsdfPdf = bs.pdf;
        bool misNeeDone = valid && useNEE && !bs.isLobe(LobeType::Delta);

        // Update ray.
        Ray ray = path.getScatterRay();

        uint glossyBounces = 0;
        if (bsdfValid)
        {
            // Trace the "first smooth" ray
            for (int i = 0; i < kMaxRecursionDepth; i++)
            {
                float rayT = 0;
                hit = sceneRayQuery.traceRay(ray, rayT, kRayFlags);

                // Miss: Write background color. Environment NEE is not implemented, so
                // the BSDF sample carries the full weight.
                if (!hit.isValid())
                {
                    if (kUseEnvLight)
                    {
                        color = gScene.envMap.eval(ray.dir) * path.thp;
                    }
                    path.terminate();
                    break;
                }

                // Load shading data. This is a long latency operation.
                ShadingData sd = loadShadingData(hit, ray.origin, ray.dir);

                // Create material instance.
                let lod = ExplicitLodTextureSampler(0.f);
                let hints = getMaterialInstanceHints(hit, i == 0, kAdjustShadingNormals);
                const IMaterialInstance mi = gScene.materials.getMaterialInstance(sd, lod, hints);
                const BSDFProperties bsdfProperties = mi.getProperties(sd);

                // Update path state.
                path.setHit(hit);
                path.incrementVertexIndex();
                path.sceneLength += float16_t(rayT);
                path.origin = sd.computeRayOrigin();
                path.dir = ray.dir;

                // Emissive surface: terminate path and write emitted radiance, MIS-weighted
                // against the NEE done at the vertex the ray left from.
                if (any(bsdfProperties.emission > 0.f))
                {
                    float mis = 1.f;
                    if (misNeeDone)
                    {
                        const float lightPdf = emissiveSelectionPdf() *
                            emissiveSampler.evalPdf(misPos, misFaceN, true, getTriangleLightHit(hit, sd));
                        mis = misBsdfPdf / (misBsdfPdf + lightPdf);
                    }
                    color = bsdfProperties.emission * path.thp * mis;
                    path.terminate();
                    break;
                }

                // Backside surface: terminate path.
                if (!sd.mtl.isDoubleSided() && !sd.frontFacing)
                {
                    path.terminate();
                    break;
                }

                // Query the network at the first rough hit. Delta hits and glossy hits
                // within the budget continue the path; a glossy hit past the budget
                // either queries the network or ends the path (queryGlossyFallback).
                const bool isDelta = sd.mtl.isDeltaSpecular();
                const bool isGlossy = bsdfProperties.roughness <= kSpecularRoughnessThreshold;
                const bool budgetSpent = isGlossy && glossyBounces >= maxGlossyBounces;
                if (!isDelta && budgetSpent && queryGlossyFallback == 0)
                {
                    path.terminate();
                    break;
                }
                if (!isDelta && (!isGlossy || budgetSpent))
                {
                    pos = path.origin;
                    dir = path.dir;
                    normal = sd.frame.N;
                    roughness = bsdfProperties.roughness;
                    albedo = all(bsdfProperties.diffuseReflectionAlbedo < 0.01f) ? 
                        bsdfProperties.specularReflectionAlbedo : bsdfProperties.diffuseReflectionAlbedo;

                    color = path.thp;
#if DIFFUSE_CACHE
                    baked = true;
                    bakedPos = sd.posW;
                    bakedNormal = diffuseCacheNormal(sd);
                    bakedReflectance = diffuseCacheReflectance(bsdfProperties, sd);
#endif
                    break;
                }

                // Glossy pass-through vertex: it needs its own NEE, or light that only
                // NEE can reach (analytic lights) is lost on every glossy reflection.
                if (!isDelta)
                {
                    glossyBounces++;
                    if (useNEE) direct += path.thp * sampleDirect(sd, mi, path.sg);
                }

                // Sample next ray segment.
                BSDFSample result = {};
                bool valid = mi.sample(sd, path.sg, result);
                if (valid) valid = generateScatterRay(result, sd, mi, path, kSpecularRoughnessThreshold);

                // Break the loop if the BSDF sample is invalid.
                if (!valid)
                {
                    path.terminate();
                    break;
                }

                misPos = sd.posW;
                misFaceN = sd.getOrientedFaceNormal();
                misBsdfPdf = result.pdf;
                misNeeDone = !isDelta && useNEE && !result.isLobe(LobeType::Delta);

                // Update ray.
                ray = path.getScatterRay();
            }
        }
        else
        {
            path.terminate();
        }

#if DIFFUSE_CACHE
        // The table completes the path's radiance; an inactive path asks for no network row.
        if (baked)
        {
            color *= bakedReflectance * diffuseCache.eval(bakedPos, bakedNormal);
            path.terminate();
        }
#endif

        // RHS supervision queries the diffuse network at the vertex the loop stopped on.
        uint diffAct = path.isActive() ? 1 : 0;
#if DIFFUSE_CACHE
        // With the table no path asks the network. One that is still active here ran out of bounces
        // before it met a rough surface (between mirrors: 7 of 262,144 paths in a frame of bathroom);
        // its colour is zero, and its row would be the only kind the unused diffuse network gets.
        diffAct = 0;
#endif

        // Write outputs
        rhsColor[rayIdx] = float4(color, 0.f);
        rhsEmission[rayIdx] = float4(direct, 0.f);
        rhsVBuffer[rayIdx] = hit.pack();

        // Write G-Buffer
        rhsPos[rayIdx] = float4(pos, 1.f);
        rhsDir[rayIdx] = float4(dir, 0.f);
        rhsNormal[rayIdx] = float4(normal, 0.f);
        rhsAlbedo[rayIdx] = float4(albedo, 0.f);
        rhsRoughness[rayIdx] = roughness;

        // Write active mask
        rhsDiffActive[rayIdx] = diffAct;
        rhsDiffIndex[rayIdx] = diffAct;
    }
};


ParameterBlock<SampleRHS> gSampleRHS;


[numthreads(NUM_RHS, 1, 1)]
void main(uint3 groupID: SV_GroupID, uint3 groupThreadID: SV_GroupThreadID)
{
    gSampleRHS.execute(groupID.x, groupThreadID.x);
}
