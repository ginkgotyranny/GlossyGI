/** Bake of the diffuse GI table (DiffuseCache.slang): surface samples where the pipeline will
    look the table up, each with a path-traced estimate of the light leaving it.

    Where the samples are (BAKE_WALK = 1, the default): on the surfaces random walks reach that
    start at a viewpoint (the camera, or points along its path) towards a random point of the
    scene's bounds and scatter with the surfaces' own BSDFs, eight hits long. That is where the table is asked: at what the
    camera sees and at what paths from there hit. After a few bounces the hits are spread over all
    surfaces of the space the camera is in, roughly by area, and nowhere else. The first
    version drew uniformly random lines through the scene's bounding sphere instead (BAKE_WALK = 0):
    every surface by area, also outside the room and behind its walls. That put surfaces nobody
    looks at into the cells of surfaces everybody looks at: the part of bathroom's window frame
    that sticks out of the wall towards the light is 20 times as bright as the part inside, the two
    share cells, and the frame got a bright rim that no resolution removed. The lines also needed a
    rule against hidden surfaces (kept for them below); a walk does not reach those.

    A sample's value is the radiance leaving the surface back along the ray that found it,
    estimated with one path (next-event estimation and BSDF sampling with MIS at every vertex,
    Russian roulette from the third vertex on) and divided by the surface's reflectance. A cell's
    mean is the mean over the directions its surfaces were reached from. The real BSDF is what
    makes this right: Falcor's diffuse lobe is not Lambertian (a surface of roughness 1 returns
    about 0.7 of its albedo), so irradiance times albedo, tried first, came out 48% too bright.

    Lines only: surfaces nothing can see would darken the cells they share with visible ones (the
    carcass behind a cupboard door, the table under a plate, the inside of a board). A line reaches
    such a surface only through the one in front of it, after a very short flight, so a sample
    counts in proportion to how far the line flew before it (full weight from one cell edge on;
    from four cell edges on where it left the front and now meets the back of one object, i.e. is
    inside a solid), except behind a surface that transmits light.

    The samples are summed on the GPU, per cell and face of the finest grid, in a hash table of
    64-bit fixed-point sums (atomic adds); the host reads the table once per pass and divides.

    BAKE_GATHER = 1 is the final gather of the later passes: a path ends at the first rough surface
    it reaches, with the value the table of the pass before holds there. What is left of a sample's
    noise is then its direct light and the choice of one direction, not a whole random walk.
*/
import Scene.Shading;
import Scene.RaytracingInline;
import Rendering.Lights.EmissiveLightSampler;
import Utils.Sampling.SampleGenerator;
import Utils.Math.MathHelpers;
import PathState;
import RayTraceHelper;
import DiffuseCache;

/// Per slot the key of a finest-level cell (z << 20 | y << 10 | x), or DiffuseCache::kEmpty.
/// Bit 30 is set once a rough surface has put a sample into the cell (BakeDiffuse::kRoughCell).
RWStructuredBuffer<uint> bakeKeys;
/// Per slot and face (+x, -x, +y, -y, +z, -z) five 64-bit sums, low word first, in units of
/// 1 / kFixedPoint: the weighted value's R, G, B, the weight, and the weighted square of the
/// value's mean channel (for the noise of the mean). A sample's weight: accumulate().
RWStructuredBuffer<uint> bakeSums;
/// 64-bit counters: [0] samples added, [2] samples lost because the table was full, [4] cells found.
RWStructuredBuffer<uint> bakeStats;
/// Where the walks start (xyz).
StructuredBuffer<float4> bakeViewpoints;
/// BAKE_SEEDS: one point per thread on the way of its walk (xyz), w = 1 if the walk hit anything.
RWStructuredBuffer<float4> bakeSeeds;

/// Atomic 64-bit add: the carry of this thread's own add goes to the high word.
void add64(RWStructuredBuffer<uint> buffer, uint index, uint value)
{
    uint before;
    InterlockedAdd(buffer[index], value, before);
    if (before + value < before) InterlockedAdd(buffer[index + 1], 1u);
}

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

#ifndef BAKE_HITS_PER_LINE
#define BAKE_HITS_PER_LINE 8
#endif

#ifndef BAKE_GATHER
#define BAKE_GATHER 0
#endif

// 1: samples along random walks from the viewpoints; 0: along random lines through the scene.
#ifndef BAKE_WALK
#define BAKE_WALK 1
#endif

// 1: nothing is baked; every thread leaves one point of the air its start point looks into in
// bakeSeeds. The host starts the bake's walks from such points, so that the samples spread over the
// whole space the camera can get to and not mostly over what is near it (veach-ajar's far walls
// had too few).
#ifndef BAKE_SEEDS
#define BAKE_SEEDS 0
#endif

// 1: a sample's own vertex answers with its diffuse lobes only, where it has any.
#ifndef BAKE_DIFFUSE_LOBES
#define BAKE_DIFFUSE_LOBES 1
#endif

struct BakeDiffuse
{
    static const bool kUseAlphaTest = USE_ALPHA_TEST;
    static const bool kAdjustShadingNormals = ADJUST_SHADING_NORMALS;
    static const bool kUseEnvLight = USE_ENV_LIGHT;
    static const uint kRayFlags = RAY_FLAGS;
    static const float kSpecularRoughnessThreshold = SPECULAR_ROUGHNESS_THRESHOLD;
    static const uint kHitsPerLine = BAKE_HITS_PER_LINE;
    static const int kMaxPathLength = 24;
    static const float kFixedPoint = 65536.f;
    /// One sample's value is cut here, and its mean channel there before it is squared, so that
    /// the fixed-point forms fit 32 bits.
    static const float kMaxSampleValue = 60000.f;
    static const float kMaxSquaredValue = 250.f;
    static const uint kMaxInsertProbes = 64;
    /// A slot's key in bakeKeys: the cell, and whether a rough surface has put a sample into it.
    static const uint kCellMask = 0x3fffffffu;
    static const uint kRoughCell = 0x40000000u;
    /// Sum words per face, and per slot.
    static const uint kFaceWords = 10;
    /// Final gather: glossy surfaces a path may pass before one of them has to stand in for a rough one.
    static const uint kMaxGlossyBounces = 4;

    /// Walks (or lines) per dispatch.
    uint lineCount = 0;
    uint iteration = 0;
    uint viewpointCount = 0;
    float3 boundsMin;
    float3 boundsMax;
    /// The finest grid (DiffuseCache: origin, 1 / cell edge) and the sum table's slot count.
    float3 gridOrigin;
    float invCellSize;
    uint slotCount;
    float3 sphereCenter;
    float sphereRadius;
    /// Upper bound of one sample's value; 0 = none.
    float maxValue = 0.f;
    /// What a sample on a glossy surface weighs; one on a rough surface weighs 1 (accumulate()).
    float glossyWeight = 1.f;

    bool useNEE = false;
    bool useEmissiveLights = false;
    bool useAnalyticLights = false;
    bool useEnvLights = false;
    EmissiveLightSampler emissiveSampler;
#if BAKE_GATHER
    /// The table of the pass before.
    DiffuseCache diffuseCache;
#endif

    /// Probability that a light sample picks the emissive geometry.
    float emissiveSelectionPdf()
    {
        const float n = (useEnvLights ? 1.f : 0.f) + (useEmissiveLights ? 1.f : 0.f) + (useAnalyticLights ? 1.f : 0.f);
        return (useEmissiveLights && n > 0.f) ? 1.f / n : 0.f;
    }

    /// Next-event estimation at one vertex of the path, as in SampleRHS: MIS-weighted direct light
    /// toward the outgoing direction of sd, not yet multiplied by the path throughput.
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

    /// The value of the sample at (hit, sd): see the top of the file.
    float3 traceSample(
        const HitInfo startHit, const ShadingData startSd, const IMaterialInstance startMi, const BSDFProperties startProperties,
        inout SampleGenerator sg)
    {
        // The sample's own vertex. Where the surface has a diffuse lobe, only that lobe answers:
        // the value is then what the table's users expect of it, independent of the direction it
        // is seen from, and the mirror image of a nearby light is not averaged into it.
        ShadingData start = startSd;
        float3 reflectance = diffuseCacheReflectance(startProperties, startSd);
#if BAKE_DIFFUSE_LOBES
        const float3 diffuse = startProperties.diffuseReflectionAlbedo + startProperties.diffuseTransmissionAlbedo;
        if (any(diffuse > 0.02f))
        {
            start.mtl.setActiveLobes((uint)LobeType::Diffuse);
            reflectance = max(diffuse, float3(0.02f));
        }
#endif

        PathState path = {};
        path.setActive();
        path.thp = float3(1.f);
        path.sg = sg;
        path.origin = start.computeRayOrigin();
        path.dir = -start.V;
        path.setHit(startHit);

        float3 L = float3(0.f);
        if (useNEE) L += sampleDirect(start, startMi, path.sg);

        BSDFSample bs = {};
        bool valid = startMi.sample(start, path.sg, bs);
        if (valid) valid = generateScatterRay(bs, start, startMi, path, kSpecularRoughnessThreshold);

        // MIS state of the last scatter vertex, used when its BSDF ray hits an emitter.
        float3 misPos = start.posW;
        float3 misFaceN = start.getOrientedFaceNormal();
        float misBsdfPdf = bs.pdf;
        bool misNeeDone = useNEE && !bs.isLobe(LobeType::Delta);

        SceneRayQuery<kUseAlphaTest> sceneRayQuery;
        Ray ray = path.getScatterRay();
        uint glossyBounces = 0;
#if BAKE_GATHER
        // Where the path ends in the table of the pass before. The lookup runs after the loop
        // (FirstSmoothPass.cs.slang has the reason).
        bool gathered = false;
        float3 gatherPos = float3(0.f);
        float3 gatherNormal = float3(0.f);
        float3 gatherWeight = float3(0.f);
#endif
        for (int i = 1; valid && i < kMaxPathLength; i++)
        {
            float rayT = 0;
            const HitInfo hit = sceneRayQuery.traceRay(ray, rayT, kRayFlags);
            if (!hit.isValid())
            {
                // No environment NEE, so this sample carries the full weight.
                if (kUseEnvLight) L += gScene.envMap.eval(ray.dir) * path.thp;
                break;
            }

            ShadingData sd = loadShadingData(hit, ray.origin, ray.dir);
            let lod = ExplicitLodTextureSampler(0.f);
            let hints = getMaterialInstanceHints(hit, false, kAdjustShadingNormals);
            const IMaterialInstance mi = gScene.materials.getMaterialInstance(sd, lod, hints);
            const BSDFProperties bsdfProperties = mi.getProperties(sd);

            path.setHit(hit);
            path.incrementVertexIndex();
            path.origin = sd.computeRayOrigin();
            path.dir = ray.dir;

            if (any(bsdfProperties.emission > 0.f))
            {
                float mis = 1.f;
                if (misNeeDone)
                {
                    const float lightPdf = emissiveSelectionPdf() *
                        emissiveSampler.evalPdf(misPos, misFaceN, true, getTriangleLightHit(hit, sd));
                    mis = misBsdfPdf / (misBsdfPdf + lightPdf);
                }
                L += bsdfProperties.emission * path.thp * mis;
                break;
            }
            if (!sd.mtl.isDoubleSided() && !sd.frontFacing) break;

            const bool isDelta = sd.mtl.isDeltaSpecular();
#if BAKE_GATHER
            if (!isDelta)
            {
                if (bsdfProperties.roughness > kSpecularRoughnessThreshold || glossyBounces >= kMaxGlossyBounces)
                {
                    gathered = true;
                    gatherPos = sd.posW;
                    gatherNormal = diffuseCacheNormal(sd);
                    gatherWeight = path.thp * diffuseCacheReflectance(bsdfProperties, sd);
                    break;
                }
                glossyBounces++;
            }
#endif
            if (!isDelta && useNEE) L += path.thp * sampleDirect(sd, mi, path.sg);

            // Russian roulette on the throughput.
            if (i >= 2)
            {
                const float q = clamp(max(path.thp.x, max(path.thp.y, path.thp.z)), 0.05f, 0.95f);
                if (sampleNext1D(path.sg) >= q) break;
                path.thp /= q;
            }

            BSDFSample result = {};
            valid = mi.sample(sd, path.sg, result);
            if (valid) valid = generateScatterRay(result, sd, mi, path, kSpecularRoughnessThreshold);
            if (!valid) break;

            misPos = sd.posW;
            misFaceN = sd.getOrientedFaceNormal();
            misBsdfPdf = result.pdf;
            misNeeDone = !isDelta && useNEE && !result.isLobe(LobeType::Delta);
            ray = path.getScatterRay();
        }

#if BAKE_GATHER
        if (gathered) L += gatherWeight * diffuseCache.eval(gatherPos, gatherNormal);
#endif
        sg = path.sg;
        return L / reflectance;
    }

    /** Adds one sample to its cell. Returns false when the table has no room for a new cell.

        A cell holds one value per face, but the surfaces in it can be of two kinds: rough ones,
        whose pixels the table shades, and glossy ones, which only the end of a training path asks.
        Their values are not alike (a glossy surface's holds what it mirrors), and where the two
        share cells the rough surface got the mixture: the bath mats on bathroom2's polished floor
        came out blotchy and 13% too dark. So a glossy sample weighs `glossyWeight` only. Where both
        kinds meet, the rough surface decides the value; where a glossy surface is alone, its mean
        is what any other weight gives. The cell's key gets kRoughCell once a rough sample is in it:
        from that the host knows how many samples a cell's weight stands for.

        \param[in] rough The surface is one the pipeline shades from the table (roughness above the threshold).
        \param[in] u Uniform random number. The fixed-point forms are rounded at random: rounding to
            the nearest would bias the sums of samples with small weights.
    */
    bool accumulate(const float3 posW, const float3 normal, const float3 value, const float weight, const bool rough, const float u, inout uint newCells)
    {
        const int3 cell = clamp(int3(floor((posW - gridOrigin) * invCellSize)), 0, 1023);
        const uint key = (uint(cell.z) << 20) | (uint(cell.y) << 10) | uint(cell.x);
        uint slot = DiffuseCache::hash(key) % slotCount;
        bool found = false;
        for (uint i = 0; i < kMaxInsertProbes; i++)
        {
            uint before;
            InterlockedCompareExchange(bakeKeys[slot], DiffuseCache::kEmpty, key, before);
            if (before == DiffuseCache::kEmpty || (before & kCellMask) == key)
            {
                if (before == DiffuseCache::kEmpty) newCells++;
                if (rough && (before == DiffuseCache::kEmpty || (before & kRoughCell) == 0u)) InterlockedOr(bakeKeys[slot], kRoughCell);
                found = true;
                break;
            }
            slot = slot + 1 == slotCount ? 0 : slot + 1;
        }
        if (!found) return false;

        const float3 clamped = min(value, float3(kMaxSampleValue));
        const float mean = min((clamped.x + clamped.y + clamped.z) / 3.f, kMaxSquaredValue);
        const float3 faceWeights = diffuseCacheFaceWeights(normal) * weight;
        const float kind = rough ? 1.f : glossyWeight;
        for (uint a = 0; a < 3; a++)
        {
            if (faceWeights[a] < 1e-3f) continue;
            const float w = faceWeights[a] * kind * kFixedPoint;
            const uint base = (slot * 6 + a * 2 + (normal[a] < 0.f ? 1u : 0u)) * kFaceWords;
            const float3 v = clamped * w + u;
            add64(bakeSums, base + 0, uint(v.x));
            add64(bakeSums, base + 2, uint(v.y));
            add64(bakeSums, base + 4, uint(v.z));
            add64(bakeSums, base + 6, uint(w + u));
            add64(bakeSums, base + 8, uint(mean * mean * w + u));
        }
        return true;
    }

    void execute(const uint idx)
    {
        if (idx >= lineCount) return;

        SampleGenerator sg = SampleGenerator(uint2(idx & 0xFFFu, idx >> 12), iteration);
        uint added = 0;
        uint lost = 0;
        uint newCells = 0;
        SceneRayQuery<kUseAlphaTest> sceneRayQuery;

#if BAKE_WALK
        // Towards a random point of the scene's bounds: from inside them that is every direction,
        // from outside (cornell-box's camera) no walk is aimed past the scene.
        const uint viewpoint = min(uint(sampleNext1D(sg) * viewpointCount), viewpointCount - 1);
        const float3 start = bakeViewpoints[viewpoint].xyz;
        const float3 target = lerp(boundsMin, boundsMax, sampleNext3D(sg));
        Ray ray = Ray(start, normalize(target - start), 0.f, kRayTMax);
#if BAKE_SEEDS
        float4 seed = float4(0.f);
#endif
        for (uint h = 0; h < kHitsPerLine; h++)
        {
            float rayT = 0;
            const HitInfo hit = sceneRayQuery.traceRay(ray, rayT, kRayFlags);
            if (!hit.isValid()) break;
#if BAKE_SEEDS
            // A point in the middle part of the first segment: air the start point looks into. Later
            // segments are not used: walks get through the gaps of bathroom's blinds, and start points
            // out there put the surfaces behind the wall back into the table.
            seed = float4(ray.origin + ray.dir * (rayT * lerp(0.25f, 0.75f, sampleNext1D(sg))), 1.f);
            break;
#endif

            ShadingData sd = loadShadingData(hit, ray.origin, ray.dir);
            let lod = ExplicitLodTextureSampler(0.f);
            let hints = getMaterialInstanceHints(hit, h == 0, kAdjustShadingNormals);
            const IMaterialInstance mi = gScene.materials.getMaterialInstance(sd, lod, hints);
            const BSDFProperties bsdfProperties = mi.getProperties(sd);

            // A path of the pipeline ends at an emitter and at the back of one-sided geometry.
            if (any(bsdfProperties.emission > 0.f) || (!sd.mtl.isDoubleSided() && !sd.frontFacing)) break;

            // Ideal mirrors and glass are passed, not asked.
#if !BAKE_SEEDS
            if (!sd.mtl.isDeltaSpecular())
            {
                float3 value = traceSample(hit, sd, mi, bsdfProperties, sg);
                if (maxValue > 0.f) value = min(value, float3(maxValue));
                if (!any(isnan(value) | isinf(value)))
                {
                    const bool rough = bsdfProperties.roughness > kSpecularRoughnessThreshold;
                    if (accumulate(sd.posW, diffuseCacheNormal(sd), max(value, float3(0.f)), 1.f, rough, sampleNext1D(sg), newCells)) added++;
                    else lost++;
                }
            }
#endif

            // On with a direction of the surface's BSDF; its weight plays no part in where samples go.
            BSDFSample bs = {};
            if (!mi.sample(sd, sg, bs)) break;
            ray = Ray(sd.computeRayOrigin(!bs.isLobe(LobeType::Transmission)), bs.wo, 0.f, kRayTMax);
        }
#if BAKE_SEEDS
        bakeSeeds[idx] = seed;
#endif
#else
        // A uniformly random line through the bounding sphere: a uniform point on it and a
        // cosine-distributed direction around the inward normal there.
        const float3 outward = sample_sphere(sampleNext2D(sg));
        float pdf = 0.f;
        const float3 local = sample_cosine_hemisphere_concentric(sampleNext2D(sg), pdf);
        const float3 t = perp_stark(outward);
        const float3 b = cross(outward, t);
        const float3 dir = normalize(local.x * t + local.y * b - local.z * outward);
        float3 origin = sphereCenter + sphereRadius * outward;

        // The instance whose front the line crossed last, if it has not left it since, and whether
        // the surface crossed last lets no light through.
        uint enteredInstance = 0xffffffffu;
        bool behindOpaque = false;
        for (uint h = 0; h < kHitsPerLine; h++)
        {
            float rayT = 0;
            const HitInfo hit = sceneRayQuery.traceRay(Ray(origin, dir, 0.f, 2.f * sphereRadius), rayT, kRayFlags);
            if (!hit.isValid()) break;

            ShadingData sd = loadShadingData(hit, origin, dir);
            let lod = ExplicitLodTextureSampler(0.f);
            let hints = getMaterialInstanceHints(hit, false, kAdjustShadingNormals);
            const IMaterialInstance mi = gScene.materials.getMaterialInstance(sd, lod, hints);
            const BSDFProperties bsdfProperties = mi.getProperties(sd);

            // How much the sample counts: by the flight since the surface before (see the top).
            const uint instance = hit.getType() == HitType::Triangle ? hit.getTriangleHit().instanceID.index : 0xffffffffu;
            const bool insideSolid = !sd.frontFacing && instance == enteredInstance && instance != 0xffffffffu;
            const float flight = behindOpaque ? saturate(rayT * invCellSize * (insideSolid ? 0.25f : 1.f)) : 1.f;
            const float weight = flight * flight;
            enteredInstance = sd.frontFacing ? instance : 0xffffffffu;
            behindOpaque = !any(bsdfProperties.diffuseTransmissionAlbedo > 0.f) && !any(bsdfProperties.specularTransmissionAlbedo > 0.f);

            // The surfaces the pipeline queries the table at: neither emitters nor the
            // back of one-sided geometry (both end a path) nor ideal mirrors (paths go through).
            const bool queried = !any(bsdfProperties.emission > 0.f) &&
                (sd.mtl.isDoubleSided() || sd.frontFacing) && !sd.mtl.isDeltaSpecular() && weight >= 1e-3f;
            if (queried)
            {
                float3 value = traceSample(hit, sd, mi, bsdfProperties, sg);
                if (maxValue > 0.f) value = min(value, float3(maxValue));
                if (!any(isnan(value) | isinf(value)))
                {
                    const bool rough = bsdfProperties.roughness > kSpecularRoughnessThreshold;
                    if (accumulate(sd.posW, diffuseCacheNormal(sd), max(value, float3(0.f)), weight, rough, sampleNext1D(sg), newCells)) added++;
                    else lost++;
                }
            }
            // Continue behind the surface.
            origin = sd.computeRayOrigin(false);
        }
#endif
        if (added > 0) add64(bakeStats, 0, added);
        if (lost > 0) add64(bakeStats, 2, lost);
        if (newCells > 0) add64(bakeStats, 4, newCells);
    }
};

ParameterBlock<BakeDiffuse> gBakeDiffuse;

[numthreads(256, 1, 1)]
void main(uint3 dispatchThreadId: SV_DispatchThreadID)
{
    gBakeDiffuse.execute(dispatchThreadId.x);
}
