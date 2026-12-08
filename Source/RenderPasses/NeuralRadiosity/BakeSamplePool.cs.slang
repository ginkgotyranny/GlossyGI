/** Offline bake of the training sample pool (TrainSample.cs.slang; the file <scene file>.gsp):
    glossy surface points the camera can get to see.

    Each thread walks from one of the viewpoints (points along the camera's path, as the diffuse GI
    bake takes them) in a random direction and from surface to surface as RandomSmooth does, and
    stops on a glossy surface with RandomSmooth's probability; a rough surface is walked past. So
    a surface gets points by how much of it is seen from the path, directly or around a corner.
    The host collects the records of the threads that ended on a glossy surface.

    A record is five words: the packed hit, and a flag word (bit 0: valid, bit 1: seen from behind).
*/
import Scene.Shading;
import Scene.RaytracingInline;
import PathState;
import RayTraceHelper;
import Utils.Sampling.SampleGenerator;
import Utils.Math.MathHelpers;

StructuredBuffer<float4> viewpoints;
RWStructuredBuffer<uint> records;

#ifndef USE_ALPHA_TEST
#define USE_ALPHA_TEST true
#endif
#ifndef ADJUST_SHADING_NORMALS
#define ADJUST_SHADING_NORMALS true
#endif
#ifndef RAY_FLAGS
#define RAY_FLAGS true
#endif

#include "NCRConfig.h"

#ifndef SPECULAR_ROUGHNESS_THRESHOLD
#define SPECULAR_ROUGHNESS_THRESHOLD NCR_SPECULAR_ROUGHNESS_THRESHOLD
#endif
#ifndef RS_RR_PROB
#define RS_RR_PROB NCR_RS_RR_PROB
#endif

struct BakeSamplePool
{
    static const bool kUseAlphaTest = USE_ALPHA_TEST;
    static const bool kAdjustShadingNormals = ADJUST_SHADING_NORMALS;
    static const uint kRayFlags = RAY_FLAGS;
    static const int kMaxDepth = 16;
    static const float kSpecularRoughnessThreshold = SPECULAR_ROUGHNESS_THRESHOLD;
    static const float kStopProbability = RS_RR_PROB;
    static const uint kRecordWords = 5;

    uint walkCount = 0;
    uint viewpointCount = 0;
    /// Another number for every dispatch.
    uint round = 0;

    void start(const uint idx, const uint attempt, out PathState path, out Ray ray)
    {
        path = {};
        path.setActive();
        path.id = idx;
        path.thp = float3(1.f);
        path.sg = SampleGenerator(uint2(idx & 0xFFFu, idx >> 12), round * uint(kMaxDepth + 1) + attempt);
        const uint v = min(uint(sampleNext1D(path.sg) * float(viewpointCount)), viewpointCount - 1);
        ray = Ray(viewpoints[v].xyz, sample_sphere(sampleNext2D(path.sg)), 0.f, 1e30f);
    }

    void execute(const uint idx)
    {
        if (idx >= walkCount) return;

        SceneRayQuery<kUseAlphaTest> sceneRayQuery;
        PathState path;
        Ray ray;
        start(idx, 0, path, ray);

        uint4 packed = uint4(0u);
        uint flags = 0u;
        for (int i = 0; i < kMaxDepth; i++)
        {
            float rayT = 0.f;
            const HitInfo hit = sceneRayQuery.traceRay(ray, rayT, kRayFlags);
            bool restart = !hit.isValid();
            if (!restart)
            {
                const ShadingData sd = loadShadingData(hit, ray.origin, ray.dir);
                let lod = ExplicitLodTextureSampler(0.f);
                let hints = getMaterialInstanceHints(hit, false, kAdjustShadingNormals);
                const IMaterialInstance mi = gScene.materials.getMaterialInstance(sd, lod, hints);
                const BSDFProperties bsdfProperties = mi.getProperties(sd);

                path.setHit(hit);
                path.incrementVertexIndex();
                path.origin = sd.computeRayOrigin();
                path.dir = ray.dir;

                if (any(bsdfProperties.emission > 0.f) || (!sd.mtl.isDoubleSided() && !sd.frontFacing))
                {
                    restart = true;
                }
                else if (bsdfProperties.roughness <= kSpecularRoughnessThreshold && sampleNext1D(path.sg) < kStopProbability)
                {
                    packed = hit.pack();
                    flags = 1u | (sd.frontFacing ? 0u : 2u);
                    break;
                }
                else
                {
                    BSDFSample result = {};
                    bool valid = mi.sample(sd, path.sg, result);
                    if (valid) valid = generateScatterRay(result, sd, mi, path, kSpecularRoughnessThreshold);
                    restart = !valid;
                    ray = path.getScatterRay();
                }
            }
            if (restart) start(idx, uint(i + 1), path, ray);
        }

        const uint slot = idx * kRecordWords;
        records[slot + 0] = packed.x;
        records[slot + 1] = packed.y;
        records[slot + 2] = packed.z;
        records[slot + 3] = packed.w;
        records[slot + 4] = flags;
    }
};

ParameterBlock<BakeSamplePool> gBakeSamplePool;

[numthreads(256, 1, 1)]
void main(uint3 dispatchThreadId : SV_DispatchThreadID)
{
    gBakeSamplePool.execute(dispatchThreadId.x);
}
