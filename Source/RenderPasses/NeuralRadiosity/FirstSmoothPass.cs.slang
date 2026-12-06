import Scene.Shading;
import Scene.RaytracingInline;
import PathState;
import RayTraceHelper;

// 1: the first segment of a pixel's path comes from the rasterized primary visibility target
// (PrimaryRaster.3d.slang) instead of a ray; a ray is traced only where that target does not decide
// (a surface that is not opaque in front) and from the first hit on (mirrors, glass).
#ifndef PRIMARY_RASTER
#define PRIMARY_RASTER 0
#endif
// 1: count what the first segment did, for tests (the pass property primaryRasterStats).
#ifndef PRIMARY_RASTER_STATS
#define PRIMARY_RASTER_STATS 0
#endif
#if PRIMARY_RASTER
import PrimaryVisibility;
#endif

// Input channels
#if PRIMARY_RASTER
Texture2D<uint2> gPrimaryID;
#endif
#if PRIMARY_RASTER_STATS
// 0: pixels answered by the rasterized target (a triangle or nothing), 1: pixels it left to a ray,
// 2: pixels whose triangle gave no usable hit and were traced instead, 3: rays after the first hit.
RWStructuredBuffer<uint> gPrimaryStats;
#endif

// Output channels
RWTexture2D<PackedHitInfo> gVBuffer;
RWTexture2D<uint> gActive;
RWTexture2D<float4> gColor;

// Output G-Buffer channels
RWTexture2D<float4> gPos;
RWTexture2D<float4> gDir;
RWTexture2D<float4> gNormal;
RWTexture2D<float4> gAlbedo;
RWTexture2D<float> gRoughness;
RWTexture2D<float4> gPrimaryPos;

// Active buffers
RWStructuredBuffer<uint> diffActive;
RWStructuredBuffer<uint> diffIndex;
RWStructuredBuffer<uint> specActive;
RWStructuredBuffer<uint> specIndex;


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

// 1: rough pixels take their radiance from the baked diffuse GI table and get no network row.
#ifndef DIFFUSE_CACHE
#define DIFFUSE_CACHE 0
#endif
#if DIFFUSE_CACHE
import DiffuseCache;
#endif

struct FirstSmoothPass
{
    static const bool kUseAlphaTest = USE_ALPHA_TEST;
    static const bool kAdjustShadingNormals = ADJUST_SHADING_NORMALS;
    static const bool kUseEnvLight = USE_ENV_LIGHT;
    static const uint kRayFlags = RAY_FLAGS;
    static const float kEnvMapDepth = 100000000.0f; // Arbitrary big number
    static const int kMaxRecursionDepth = 16;
    static const float kSpecularRoughnessThreshold = SPECULAR_ROUGHNESS_THRESHOLD;
    static const uint kRandomBase = 2654435761u;

    uint2 frameDim = {};
    uint frameCount = 0;
#if DIFFUSE_CACHE
    // A member of this block, as the emissive sampler is in SampleRHS: a parameter block of its own
    // left the pass without output on Vulkan in one scene (kitchen).
    DiffuseCache diffuseCache;
#endif

    void generatePath(const uint2 pixel, out PathState path)
    {
        // `out` parameters are undefined on entry; the caller's `= {}` does not carry
        // over. Fully initialize before touching the flag bits (DXIL otherwise folds
        // the undefined flags and isActive() reads back false).
        path = {};
        path.setActive();
        path.id = pixel.x | (pixel.y << 12);  // | (sampleIdx << 24);
        path.thp = float3(1.f);

        // Create sample generator.
        path.sg = SampleGenerator(pixel, frameCount);

        // Unspecified:
        // - path.origin
        // - path.dir
        // - path.setHit(hit);
    }

    void execute(const uint2 pixel)
    {
        if (any(pixel >= frameDim))
            return;
        const uint pixIdx = pixel.y * frameDim.x + pixel.x;

        // Compute primary ray.
        Ray ray = gScene.camera.computeRayPinhole(pixel, frameDim);
        
        // Trace rays.
        SceneRayQuery<kUseAlphaTest> sceneRayQuery;
        HitInfo hit;
        float3 color = float3(0.f);

        // G-Buffer values.
        float3 pos = float3(0.f);
        float3 dir = float3(0.f);
        float3 normal = float3(0.f);
        float3 albedo = float3(0.f);
        float roughness = 1.f;

        // World position of the primary hit. The loop below recurses through delta specular
        // surfaces, so `pos` can end up behind a mirror and is not a valid reprojection
        // address. Temporal reuse addresses history with the primary hit instead.
        float3 primaryPos = float3(0.f);
        float primaryValid = 0.f;

        // Initialize path state.
        PathState path = {};
        generatePath(pixel, path);
#if DIFFUSE_CACHE
        // What a rough pixel looks up in the baked table: where, facing which way, times which reflectance.
        // The lookup itself runs after the loop. Inside it, in a scene with two material types
        // (kitchen), the pass wrote nothing at all on Vulkan (NVIDIA 5070 Ti; D3D12 was fine).
        bool baked = false;
        float3 bakedPos = float3(0.f);
        float3 bakedNormal = float3(0.f);
        float3 bakedReflectance = float3(0.f);
#endif

        for (int i = 0; i < kMaxRecursionDepth; i++)
        {
            float rayT = 0;
#if PRIMARY_RASTER
            // The first segment: what the rasterizer saw at the pixel's centre. A ray only where it
            // does not decide, or where its triangle gives no usable hit.
            bool traceSegment = i > 0;
            if (i == 0)
            {
                const uint2 id = gPrimaryID[pixel];
                if (id.x == kPrimaryNothing) hit = HitInfo();
                else if (id.x == kPrimaryTraceRay) traceSegment = true;
                else traceSegment = !primaryRasterHit(id, ray, hit, rayT);
#if PRIMARY_RASTER_STATS
                uint old;
                InterlockedAdd(gPrimaryStats[!traceSegment ? 0 : id.x == kPrimaryTraceRay ? 1 : 2], 1u, old);
#endif
            }
#if PRIMARY_RASTER_STATS
            else
            {
                uint old;
                InterlockedAdd(gPrimaryStats[3], 1u, old);
            }
#endif
            if (traceSegment) hit = sceneRayQuery.traceRay(ray, rayT, kRayFlags);
#else
            hit = sceneRayQuery.traceRay(ray, rayT, kRayFlags);
#endif

            // Miss: Write background color.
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

            if (i == 0)
            {
                primaryPos = sd.posW;
                primaryValid = 1.f;
            }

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

            // Emissive surface: terminate path and write emitted radiance.
            if (any(bsdfProperties.emission > 0.f))
            {
                color = bsdfProperties.emission * path.thp;
                path.terminate();
                break;
            }

            // Backside surface: terminate path.
            if (!sd.mtl.isDoubleSided() && !sd.frontFacing)
            {
                path.terminate();
                break;
            }

            // Break the loop if the hit is not on delta only material
            if (!sd.mtl.isDeltaSpecular())
            {
                pos = path.origin;
                dir = path.dir;
                normal = sd.frame.N;
                roughness = bsdfProperties.roughness;
                albedo = all(bsdfProperties.diffuseReflectionAlbedo < 0.01f) ? 
                    bsdfProperties.specularReflectionAlbedo : bsdfProperties.diffuseReflectionAlbedo;

                color = path.thp;
#if DIFFUSE_CACHE
                if (roughness > kSpecularRoughnessThreshold)
                {
                    baked = true;
                    bakedPos = sd.posW;
                    bakedNormal = diffuseCacheNormal(sd);
                    bakedReflectance = diffuseCacheReflectance(bsdfProperties, sd);
                }
#endif
                break;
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

            // Update ray.
            ray = path.getScatterRay();
        }

        // Active mask
        uint diffAct = (path.isActive() && (roughness > kSpecularRoughnessThreshold)) ? 1 : 0;
#if DIFFUSE_CACHE
        // A rough pixel takes its radiance from the table and gets no network row.
        if (baked) color *= bakedReflectance * diffuseCache.eval(bakedPos, bakedNormal);
        // Nor does any other pixel. One that left the loop still active (mirror after mirror, to the
        // last bounce) has the colour zero and would be a row at the origin, the only kind of row the
        // unused diffuse network would get.
        diffAct = 0;
#endif
        uint specAct = (path.isActive() && (roughness <= kSpecularRoughnessThreshold)) ? 1 : 0;

        // Write outputs
        gColor[pixel] = float4(color, 0.f);
        gVBuffer[pixel] = hit.pack();
        gActive[pixel] = path.isActive();

        // Write G-Buffer
        gPos[pixel] = float4(pos, 1.f);
        gDir[pixel] = float4(dir, 0.f);
        gNormal[pixel] = float4(normal, 0.f);
        gAlbedo[pixel] = float4(albedo, 0.f);
        gRoughness[pixel] = roughness;
        gPrimaryPos[pixel] = float4(primaryPos, primaryValid);

        // Write active mask
        diffActive[pixIdx] = diffAct;
        diffIndex[pixIdx] = diffAct;
        specActive[pixIdx] = specAct;
        specIndex[pixIdx] = specAct;
    }
};

ParameterBlock<FirstSmoothPass> gFirstSmoothPass;


[numthreads(16, 16, 1)]
void main(uint3 dispatchThreadId: SV_DispatchThreadID)
{
    gFirstSmoothPass.execute(dispatchThreadId.xy);
}