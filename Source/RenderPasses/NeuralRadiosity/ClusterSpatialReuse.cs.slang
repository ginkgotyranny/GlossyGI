/** Spatial cluster reuse and specInput assembly for the render path.

    Temporal accumulation converges too slowly on freshly disoccluded pixels, so
    the neighbourhood fills in the missing modes for the current frame. Taps are
    gathered inside the cone's screen-space projection. Surface and roughness
    compatibility is checked before testing world anchors against our cone.
    Cone inclusion alone does not establish compatible sampling distributions
    or visibility. Rejected cluster mass falls back to the pixel's own mixture,
    rather than becoming false environment probability.

    The merged mixture is a convex combination, `M = (1-g) M_self + g M_neigh`,
    with g rising as the pixel's own evidence (sum n_k) falls. It is written to
    specInput only and deliberately *not* stored back into history: otherwise the
    blend would diffuse across reflection silhouettes frame after frame and decay
    into an average depth.

    Locked pixels skip the gather entirely. A neighbour still accumulating would
    otherwise leak jitter into an already-frozen mixture. Tap rotation is a
    per-pixel hash, not `frameCount`, so an unlocked pixel's ring does not
    crawl across the screen every frame.
*/
import Scene.Shading;
import NetworkParams;
import PrefiltEnvCubemap;
import ClusterHistory;
import MirrorAlbedo;

#include "Utils/Math/MathConstants.slangh"

#ifndef CLUSTER_SPATIAL_REUSE_GROUP_SIZE
#define CLUSTER_SPATIAL_REUSE_GROUP_SIZE 64
#endif

/// Golden angle in radians; used with a per-pixel hash, not the frame index.
static const float kGoldenAngle = 2.39996323f;

// Compacted specular source index (screen pixIdx). G-Buffer is gathered below.
RWStructuredBuffer<uint> specSrc;
RWStructuredBuffer<SpecNetInput> specInput;
RWStructuredBuffer<uint> specActive;

// Screen G-Buffer channels, used for self and neighbour cone frames.
RWTexture2D<float4> gPos;
RWTexture2D<float4> gDir;
RWTexture2D<float4> gNormal;
RWTexture2D<float> gRoughness;

/// MirrorAlbedoHalf's result: rgb = encoded reflected color, a = the traced pixel of the 2x2 block (-1: none).
Texture2D<float4> mirrorAlbedo;

// Cluster history (read only here).
StructuredBuffer<SpecClusterHistory> clusterHistory;
#if CLUSTER_FIXED_RAYS
StructuredBuffer<uint> clusterLockState;
StructuredBuffer<SpecClusterHistory> partialFit;
#endif


struct ClusterSpatialReuse
{
    uint standalone;
    uint smoothTakeover;
    uint2 frameDim = {};
    uint specBegin;
    uint specSize = 0;

    float3 bboxMin;
    float3 bboxMax;

    /// Scene-scale epsilon, guards the residual denominators.
    float epsScene = 1e-4f;
    /// lambda: residual below which a neighbour depth joins one of our modes.
    float assignThreshold = 0.1f;
    /// Observation count at which the pixel's own mixture is frozen.
    float lockCount = 32.0f;

    /// 0 disables the gather and writes the temporal result unchanged.
    uint enableSpatialReuse = 1;
    float motionFarWeightStrength = 0.f;
    /// Explicit frozen-model diagnostic only; normal rendering uses the new policy.
    uint diagnosticLegacyReuse = 0;
    /// 0 keeps the environment color and skips the mirror ray.
    uint enableMirrorAlbedo = 1;
    /// Nonzero: mirror rays were traced once per 2x2 pixel block (mirrorAlbedo).
    uint mirrorAlbedoHalfRes = 0;
    /// kEnvColorEncoding* in MirrorAlbedo.slang.
    uint envColorEncoding = 1;
    /// Number of taps on the gather ring.
    uint numTaps = 5;
    /// Gather radius scale applied to the cone's screen-space projection.
    float gatherRadiusScale = 1.0f;
    /// Clamp on the gather radius, in pixels.
    float maxGatherRadius = 8.0f;
    /// g when the pixel has no evidence of its own.
    float gammaMax = 0.6f;
    /// g when the pixel is fully converged.
    float gammaMin = 0.05f;
    /// sum n_k at which the pixel is considered fully converged.
    float confidenceCount = 32.0f;

    /** World size of one pixel at `worldPos`, used to convert the cone's world
        footprint into a screen-space gather radius.
    */
    float pixelFootprint(const float3 worldPos)
    {
        const float camDist = length(worldPos - gScene.camera.getPosition());
        const float tanHalfFovY = 0.5f * gScene.camera.data.frameHeight / max(gScene.camera.data.focalLength, 1e-6f);
        return max(2.f * camDist * tanHalfFovY / max(float(frameDim.y), 1.f), 1e-8f);
    }

    /** Smooth compatibility avoids a binary gate flickering on near-threshold
        surfaces. Alpha is roughness squared, so this compares NDF widths.
        The plane test permits tangential neighbours but rejects depth steps.
        It is a local surface test, not a reflected-ray visibility test.
    */
    float tapCompatibility(float3 pos, float3 normal, float roughness,
                           float3 tapPos, float3 tapNormal, float tapRoughness)
    {
        const float alpha = max(roughness * roughness, 1e-4f);
        const float tapAlpha = max(tapRoughness * tapRoughness, 1e-4f);
        const float widthRatio = min(alpha, tapAlpha) / max(alpha, tapAlpha);
        const float widthWeight = smoothstep(0.5f, 0.8f, widthRatio);
        const float normalWeight = smoothstep(0.9f, 0.98f, dot(normal, tapNormal));
        const float3 delta = tapPos - pos;
        const float planeDistance = max(abs(dot(delta, normal)), abs(dot(delta, tapNormal)));
        const float footprint = max(max(pixelFootprint(pos), pixelFootprint(tapPos)), epsScene);
        const float planeWeight = 1.f - smoothstep(1.f, 2.f, planeDistance / footprint);
        return widthWeight * normalWeight * planeWeight;
    }

    /** Reflected color from the half-resolution trace.

        A traced pixel keeps its own value, the others interpolate the traced pixels
        around them on the same surface. The channels hold an albedo (a surface was hit)
        or a negated log radiance (emitter, sky). A blend of the two is neither, so the
        larger group is used alone. Without a compatible neighbour the pixel takes the
        value of the most similar surface among the 3x3 blocks around it.
    */
    float3 gatherMirrorAlbedo(const uint2 pixel, const float3 pos, const float3 normal, const float roughness)
    {
        const int2 blockDim = int2((frameDim + 1u) / 2u);
        const int2 own = int2(pixel / 2u);
        const int2 side = 2 * int2(pixel & 1u) - 1;

        float4 surfaces = float4(0.f);
        float4 radiance = float4(0.f);
        for (uint i = 0; i < 4; ++i)
        {
            const int2 block = own + side * int2(i & 1u, i >> 1u);
            if (any(block < 0) || any(block >= blockDim)) continue;
            const float4 value = mirrorAlbedo[uint2(block)];
            if (value.w < 0.f) continue;

            const uint traced = uint(value.w);
            const uint2 tap = uint2(block) * 2u + uint2(traced & 1u, traced >> 1u);
            if (all(tap == pixel)) return value.xyz;

            const float2 tent = max(1.f - 0.5f * abs(float2(tap) - float2(pixel)), 0.f);
            if (tent.x * tent.y <= 0.f) continue;
            // What a mirror ray meets does not depend on the roughness, only on position and normal.
            const float weight = tent.x * tent.y *
                tapCompatibility(pos, normal, roughness, gPos[tap].xyz, normalize(gNormal[tap].xyz), roughness);
            if (any(value.xyz < 0.f)) radiance += weight * float4(value.xyz, 1.f);
            else surfaces += weight * float4(value.xyz, 1.f);
        }

        const float4 sum = surfaces.w >= radiance.w ? surfaces : radiance;
        if (sum.w > 1e-3f) return sum.xyz / sum.w;

        float3 best = mirrorAlbedo[uint2(own)].xyz;
        float bestScore = -FLT_MAX;
        for (uint i = 0; i < 9; ++i)
        {
            const int2 block = own + int2(i % 3u, i / 3u) - 1;
            if (any(block < 0) || any(block >= blockDim)) continue;
            const float4 value = mirrorAlbedo[uint2(block)];
            if (value.w < 0.f) continue;

            const uint traced = uint(value.w);
            const uint2 tap = uint2(block) * 2u + uint2(traced & 1u, traced >> 1u);
            const float3 tapNormal = normalize(gNormal[tap].xyz);
            const float3 delta = gPos[tap].xyz - pos;
            const float planeDistance = max(abs(dot(delta, normal)), abs(dot(delta, tapNormal)));
            const float score = dot(normal, tapNormal) - 0.1f * planeDistance / max(pixelFootprint(pos), epsScene);
            if (score > bestScore)
            {
                bestScore = score;
                best = value.xyz;
            }
        }
        return best;
    }

    // At a moving contour one retained hit can carry most of a short history's
    // weight. Transfer only the excess to nearer hits in the output mixture.
    void limitIsolatedFarWeight(inout ClusterSet cs, uint2 pixel, float3 pos, float3 normal)
    {
        uint far = 0;
        float nextDepth = 0.f;
        float farDepth = 0.f;
        [unroll]
        for (uint k = 0; k < kClusterCount; ++k)
        {
            if (cs.w[k] <= 0.f) continue;
            if (cs.t[k] > farDepth)
            {
                nextDepth = farDepth;
                farDepth = cs.t[k];
                far = k;
            }
            else nextDepth = max(nextDepth, cs.t[k]);
        }
        if (nextDepth <= epsScene || cs.n[far] != 1.f) return;
        float hits = clusterCountSum(cs);
        float total = clusterWeightSum(cs);
        float nearWeight = total - cs.w[far];
        if (hits < 3.f || nearWeight <= 0.f) return;

        float observations = hits / max(total, 1e-3f);
        float separation = smoothstep(2.f, 5.f, farDepth / nextDepth);
        float shortHistory = 1.f - smoothstep(5.f, 9.f, observations);
        // At full strength, cap an isolated singleton at a quarter of a fresh sample weight.
        float excess = max(0.f, cs.w[far] - 0.25f / (observations + 1.f));
        if (excess * separation * shortHistory <= 0.f) return;

        float edge = 0.f;
        float footprint = max(pixelFootprint(pos), epsScene);
        const int2 offsets[4] = { int2(-1, 0), int2(1, 0), int2(0, -1), int2(0, 1) };
        [unroll]
        for (uint i = 0; i < 4; ++i)
        {
            int2 q = clamp(int2(pixel) + offsets[i], int2(0), int2(frameDim) - 1);
            float3 delta = gPos[q].xyz - pos;
            float planeGap = abs(dot(delta, normal)) / footprint;
            float normalGap = 1.f - dot(normal, gNormal[q].xyz);
            edge = max(edge, max(smoothstep(2.f, 6.f, planeGap), smoothstep(0.12f, 0.4f, normalGap)));
        }

        float transfer = excess * separation * shortHistory * edge * motionFarWeightStrength;
        [unroll]
        for (uint k = 0; k < kClusterCount; ++k)
            cs.w[k] += k == far ? -transfer : transfer * cs.w[k] / nearWeight;
    }

    void execute(const uint idx)
    {
        if (idx >= specSize) return;

        const uint2 pixel = decodeSpecSrcPixel(specSrc[specBegin + idx], frameDim);
        if (any(pixel >= frameDim)) return;
        const uint pixIdx = pixel.y * frameDim.x + pixel.x;

        const float3 pos = gPos[pixel].xyz;
        const float3 rayDir = gDir[pixel].xyz;
        const float roughness = gRoughness[pixel];
        const float3 normal = normalize(gNormal[pixel].xyz);
        const float3 reflectDir = normalize(reflect(rayDir, normal));

        float tanLobe = 0.f;
        float cosLobe = 1.f;
        evalConeLobe(roughness, tanLobe, cosLobe);

#if CLUSTER_FIXED_RAYS
        const bool fitted = standalone != 0u || (clusterLockState[pixIdx] >> 16) == kFixedDirectionFitted;
#else
        const bool fitted = standalone != 0u;
#endif
        const ClusterSet self = unpackClusterSet(clusterHistory[pixIdx]);
        ClusterSet merged = self;

        // Locked pixels keep the frozen mixture. Gathering from neighbours that
        // are still accumulating would write their jitter into specInput.
        if (!fitted && enableSpatialReuse != 0 && numTaps > 0 && !isClusterLocked(self, lockCount))
        {
            ClusterAccum acc = emptyClusterAccum();

            const float meanT = clusterMeanDepth(self);
            const float radius = clamp(
                gatherRadiusScale * tanLobe * meanT / pixelFootprint(pos), 1.f, maxGatherRadius
            );
            const uint hash = pixel.x * 1664525u + pixel.y * 1013904223u;
            const float baseAngle = float(hash % 64u) * kGoldenAngle;

            float validTapWeight = 0.f;

            [loop]
            for (uint i = 0; i < numTaps; ++i)
            {
                const float theta = baseAngle + M_2PI * float(i) / float(numTaps);
                const int2 offset = int2(round(radius * float2(cos(theta), sin(theta))));
                if (all(offset == int2(0, 0))) continue;

                const int2 tapI = int2(pixel) + offset;
                if (any(tapI < int2(0, 0)) || any(tapI >= int2(frameDim))) continue;

                const uint2 tap = uint2(tapI);
                const uint tapIdx = tap.y * frameDim.x + tap.x;
                if (specActive[tapIdx] == 0) continue;

                const float3 tapPos = gPos[tap].xyz;
                const float3 tapNormal = normalize(gNormal[tap].xyz);
                const float compatibility = diagnosticLegacyReuse != 0 ? 1.f :
                    tapCompatibility(pos, normal, roughness, tapPos, tapNormal, gRoughness[tap]);
                if (compatibility <= 0.f) continue;
                const float3 tapReflect = normalize(reflect(gDir[tap].xyz, tapNormal));
                const ClusterSet neighbor = unpackClusterSet(clusterHistory[tapIdx]);

                uint neighborModes = 0;
                uint accepted = 0;
                float rejectedWeight = 0.f;

                [unroll]
                for (uint k = 0; k < kClusterCount; ++k)
                {
                    if (!isClusterActive(neighbor, k) || neighbor.w[k] <= 0.f) continue;
                    ++neighborModes;

                    const float3 anchor = clusterAnchor(tapPos, tapReflect, neighbor.t[k]);

                    float tCur = 0.f;
                    if (!clusterInCone(anchor, pos, reflectDir, cosLobe, tCur))
                    {
                        rejectedWeight += neighbor.w[k];
                        continue;
                    }
                    const int slot = routeNeighborCluster(self, acc, tCur, tanLobe, epsScene, assignThreshold, diagnosticLegacyReuse == 0);
                    if (slot < 0)
                    {
                        rejectedWeight += neighbor.w[k];
                        continue;
                    }
                    ++accepted;
                    accumulateNeighborCluster(acc, slot, compatibility * neighbor.w[k], tCur, neighbor.sigma[k]);
                }

                // Entirely incompatible taps provide no evidence. For partial
                // rejection, replace only rejected hit mass by our own mixture;
                // keep the neighbour's actual environment probability unchanged.
                if (accepted > 0 || neighborModes == 0)
                {
                    validTapWeight += compatibility;
                    if (diagnosticLegacyReuse == 0 && rejectedWeight > 0.f)
                    {
                        [unroll]
                        for (uint k = 0; k < kClusterCount; ++k)
                        {
                            if (!isClusterActive(self, k)) continue;
                            accumulateNeighborCluster(acc, k, compatibility * rejectedWeight * self.w[k], self.t[k], self.sigma[k]);
                        }
                    }
                }
            }

            if (validTapWeight > 0.f)
            {
                const float confidence = saturate(clusterCountSum(self) / max(confidenceCount, 1e-3f));
                // A single weakly compatible neighbour must not get the full
                // influence of a complete ring after normalization.
                const float support = diagnosticLegacyReuse != 0 ? 1.f : saturate(validTapWeight / float(numTaps));
                const float gamma = lerp(gammaMax, gammaMin, confidence) * support;
                const float invTaps = 1.f / validTapWeight;

                [unroll]
                for (uint k = 0; k < kClusterCount; ++k)
                {
                    if (acc.sumW[k] > 1e-6f)
                    {
                        const float neighborT = acc.sumWT[k] / acc.sumW[k];
                        const float neighborSigma = acc.sumWSigma[k] / acc.sumW[k];

                        if (isClusterActive(self, k))
                        {
                            merged.t[k] = lerp(merged.t[k], neighborT, gamma);
                            merged.sigma[k] = lerp(merged.sigma[k], neighborSigma, gamma);
                        }
                        else
                        {
                            merged.t[k] = neighborT;
                            merged.sigma[k] = neighborSigma;
                        }
                    }

                    // Convex combination keeps sum(w_k) <= 1 automatically.
                    merged.w[k] = (1.f - gamma) * merged.w[k] + gamma * (acc.sumW[k] * invTaps);
                }
            }
        }

        if (motionFarWeightStrength > 0.f) limitIsolatedFarWeight(merged, pixel, pos, normal);

        // Restore the training path's slot convention (slot 0 nearest) before the
        // mixture reaches the network. History keeps its own stable slot identity.
        // A fixed-direction refit already uses the reference Lloyd slot order, including empty cells.
        ClusterSet outCs = merged;
        if (!fitted) outCs = sortClusterSetByDepth(merged);

#if CLUSTER_FIXED_RAYS
        if (smoothTakeover != 0u && (clusterLockState[pixIdx] >> 16) == kFixedDirectionPriming)
        {
            ClusterSet target = unpackClusterSet(partialFit[pixIdx]);
            // Keep the first stopped frame on the ordinary path. Ease in
            // while there are few directions and ease out into the full fit.
            float fraction = smoothstep(1.f, 32.f, target.n[0]);
            for (uint k = 0; k < kClusterCount; ++k)
            {
                float oldMass = (1.f - fraction) * outCs.w[k];
                float newMass = fraction * target.w[k];
                float w = oldMass + newMass;
                float f = newMass / max(w, 1e-12f);
                float delta = target.t[k] - outCs.t[k];
                float variance = lerp(outCs.sigma[k] * outCs.sigma[k], target.sigma[k] * target.sigma[k], f)
                    + f * (1.f - f) * delta * delta;
                outCs.t[k] = w > 0.f ? outCs.t[k] + f * delta : 0.f;
                outCs.sigma[k] = w > 0.f ? sqrt(max(variance, 0.f)) : 0.f;
                outCs.w[k] = w;
            }
        }
#endif

        [unroll]
        for (uint k = 0; k < kClusterCount; ++k)
        {
            const ClusterOutput o = evalClusterOutput(
                pos, reflectDir, tanLobe, outCs.t[k], outCs.sigma[k], outCs.w[k], bboxMin, bboxMax
            );

            writeSpecInputClsBuffer(
                specInput, idx, k, (Real3)o.clsPos, (Real)o.clsScale, (Real)o.clsWeight
            );
        }

        float3 reflected;
        if (enableMirrorAlbedo != 0 && mirrorAlbedoHalfRes != 0)
        {
            reflected = gatherMirrorAlbedo(pixel, pos, normal, roughness);
        }
        else
        {
            const float3 envColor = gPrefiltEnv.valid != 0 ? gPrefiltEnv.eval(reflectDir, roughness) :
                (gPrefiltEnv.fallbackValid != 0 ? gScene.envMap.eval(reflectDir) : float3(0.f));
            reflected = sampleMirrorAlbedo(pos, reflectDir, envColor, enableMirrorAlbedo, envColorEncoding);
        }
        writeSpecPrimaryOutput(specInput, idx, pos, reflected, bboxMin, bboxMax);
    }
}


ParameterBlock<ClusterSpatialReuse> gClusterSpatialReuse;


[numthreads(CLUSTER_SPATIAL_REUSE_GROUP_SIZE, 1, 1)]
void main(uint3 dispatchThreadId: SV_DispatchThreadID)
{
    gClusterSpatialReuse.execute(dispatchThreadId.x);
}
