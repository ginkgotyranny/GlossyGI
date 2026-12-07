/** The G-buffer by rasterization ("primaryRaster", the default): what a deferred renderer does.

    One draw of the scene writes, for the surface each pixel's centre sees, everything the rest of
    the pipeline reads about it: where it is, its normal, albedo and roughness, the hit record the
    later passes reload its material from, and its colour so far (1 for a surface a network will
    shade, the emitted radiance of an emitter, and with diffuseGI = baked the reflectance of a rough
    surface, which DiffuseLookup.cs.slang multiplies the baked table's value into: the draw makes the
    G-buffer and looks nothing up). No ray is traced. GBufferFinish.cs.slang then fills in what does not come
    from a surface (the sky, the view direction) and writes the masks. The targets are only read
    after the draw (GBufferFinish.cs.slang says why): the colour is drawn into a texture of its own
    and copied into gColor, which the later passes write.

    It replaces FirstSmoothPass, which found the same by tracing a path per pixel. One thing that
    pass did is gone with it: it followed a mirror or a pane of glass to the surface seen in it and
    shaded that. Here a mirror is a glossy surface like any other with a small roughness: the
    specular network answers for what it reflects, and what lies behind glass is not seen. The
    training samples follow (RandomSmooth, DELTA_AS_GLOSSY): the network is trained on those
    surfaces too.

    The fragment shader evaluates the surface exactly as the compute passes do: it makes the
    triangle hit a ray would have returned (PrimaryVisibility.slang) and goes through the same
    loadShadingData and material instance. So a pixel's inputs to the networks are those of the
    training samples on the same surface.

    The projection is the camera's, jitter included, as Camera::computeRayPinhole has it, which is
    also where the pixel's view direction comes from.

    The material must be evaluated once per pixel, for the surface the pixel shows, not for every
    fragment the triangles cover. Two forms do that (pass property gbufferPrePass):

    - With a depth pre-pass (the default, for immediate-mode GPUs: the desktop). The first draw
      (psDepth) writes depth only and makes the alpha test a ray would make; the second (psMain)
      runs with the depth test Equal and writes no depth.
    - In one draw (for tile-based GPUs: what the phone's bakes use). Such a GPU sorts out the
      hidden fragments itself before shading, whatever the draw order, as long as the fragment
      stage cannot discard. So geometry without an alpha test is drawn first with psMain, and
      alpha-tested geometry after it with psMainAlphaTest. The geometry is then processed once,
      which is most of what a draw costs on the phone (2026-12-06: bathroom, 591,288 triangles at
      640x360, 1.7 + 2.9 ms with the pre-pass, 3.0 ms in one draw). Falcor itself cannot split its
      draw by material, so on the desktop this form draws everything with psMainAlphaTest: the
      same picture, with every covered fragment shaded; the bake records psMain for the runtime.

    What does not work is one draw with a discard in every fragment stage: nothing rejects the
    hidden fragments then (the phone took 68 ms a frame for sponza with the table that way).

    The OpenHarmony runtime replays this program as it is (the bake holds its two SPIR-V modules and
    what they have bound; ohos/README.md): the vertex stage reads Falcor's vertex layout, of which
    only the position, the texture coordinate and the draw's instance id are used.
*/
import Scene.Raster;
import RayTraceHelper;
import PrimaryVisibility;

#ifndef USE_ALPHA_TEST
#define USE_ALPHA_TEST 1
#endif
#ifndef ADJUST_SHADING_NORMALS
#define ADJUST_SHADING_NORMALS 1
#endif

#include "NCRConfig.h"

#ifndef SPECULAR_ROUGHNESS_THRESHOLD
#define SPECULAR_ROUGHNESS_THRESHOLD NCR_SPECULAR_ROUGHNESS_THRESHOLD
#endif

// 1: a rough surface takes its radiance from the baked diffuse GI table. The lookup is a pass of its
// own (DiffuseLookup.cs.slang); this one writes what that pass cannot get from the G-buffer.
#ifndef DIFFUSE_CACHE
#define DIFFUSE_CACHE 0
#endif
#if DIFFUSE_CACHE
import DiffuseCache;   // diffuseCacheReflectance; the table itself is not bound here
#endif

struct GBufferRaster
{
    static const bool kAdjustShadingNormals = ADJUST_SHADING_NORMALS;
    static const float kSpecularRoughnessThreshold = SPECULAR_ROUGHNESS_THRESHOLD;

    uint2 frameDim = {};
};

ParameterBlock<GBufferRaster> gGBufferRaster;

struct GBufferVSOut
{
    float2 texC : TEXCRD;
    nointerpolation GeometryInstanceID instanceID : INSTANCE_ID;
    nointerpolation uint materialID : MATERIAL_ID;
    float4 posH : SV_POSITION;
};

/// The render targets, in the order the pass attaches them (NeuralRadiosity::gbufferRasterPass).
struct GBufferPSOut
{
    float4 color : SV_TARGET0;            // the pass's own texture, copied to gColor: what the pixel shows before a network's answer (or the table's, see gbufferOf) is multiplied in
    PackedHitInfo vbuffer : SV_TARGET1;   // gVBuffer: the triangle hit, as a ray would have returned it
    float4 pos : SV_TARGET2;              // gPos: where rays leave the surface from (the hit, offset along the normal)
    float4 normal : SV_TARGET3;           // gNormal: shading normal
    float4 albedo : SV_TARGET4;           // gAlbedo
    float roughness : SV_TARGET5;         // gRoughness
    float4 primaryPos : SV_TARGET6;       // gPrimaryPos: the hit itself, and 1
    uint active : SV_TARGET7;             // gActive: a network or the table shades this pixel
};

GBufferVSOut vsMain(VSIn vsIn)
{
    GBufferVSOut vsOut;
    const GeometryInstanceID instanceID = { vsIn.instanceID };
    const float3 posW = mul(gScene.getWorldMatrix(instanceID), float4(vsIn.pos, 1.f)).xyz;
    vsOut.posH = mul(gScene.camera.getViewProj(), float4(posW, 1.f));
    vsOut.texC = vsIn.texC;
    vsOut.instanceID = instanceID;
    vsOut.materialID = gScene.getMaterialID(instanceID);
    return vsOut;
}

/// The depth pre-pass: the nearest surface per pixel.
void psDepth(GBufferVSOut vsOut)
{
#if USE_ALPHA_TEST
    // As the ray's alpha test: the alpha texture at its finest level.
    VertexData v = {};
    v.texC = vsOut.texC;
    if (gScene.materials.alphaTest(v, vsOut.materialID, 0.f)) discard;
#endif
}

GBufferPSOut gbufferOf(GBufferVSOut vsOut, uint triangleIndex);

/// The G-buffer without an alpha test: of the surface the pre-pass found (depth test Equal: a fragment
/// the pre-pass discarded has another surface's depth behind it), and in the one-draw form of geometry
/// that has no alpha test.
GBufferPSOut psMain(GBufferVSOut vsOut, uint triangleIndex : SV_PrimitiveID)
{
    return gbufferOf(vsOut, triangleIndex);
}

/// The one-draw form's stage for alpha-tested geometry.
GBufferPSOut psMainAlphaTest(GBufferVSOut vsOut, uint triangleIndex : SV_PrimitiveID)
{
#if USE_ALPHA_TEST
    VertexData v = {};
    v.texC = vsOut.texC;
    if (gScene.materials.alphaTest(v, vsOut.materialID, 0.f)) discard;
#endif
    return gbufferOf(vsOut, triangleIndex);
}

GBufferPSOut gbufferOf(GBufferVSOut vsOut, uint triangleIndex)
{
    // The hit of the pixel's ray on this triangle, and from it what a compute pass would load.
    const uint2 pixel = uint2(vsOut.posH.xy);
    const Ray ray = gScene.camera.computeRayPinhole(pixel, gGBufferRaster.frameDim);
    const HitInfo hit = primaryTriangleHit(vsOut.instanceID, triangleIndex, ray);
    const ShadingData sd = loadShadingData(hit, ray.origin, ray.dir);

    let lod = ExplicitLodTextureSampler(0.f);
    let hints = getMaterialInstanceHints(hit, true, GBufferRaster::kAdjustShadingNormals);
    const IMaterialInstance mi = gScene.materials.getMaterialInstance(sd, lod, hints);
    const BSDFProperties bsdfProperties = mi.getProperties(sd);

    GBufferPSOut o;
    o.vbuffer = hit.pack();
    o.primaryPos = float4(sd.posW, 1.f);
    o.color = float4(0.f);
    o.pos = float4(0.f, 0.f, 0.f, 1.f);
    o.normal = float4(0.f);
    o.albedo = float4(0.f);
    o.roughness = 1.f;
    o.active = 0u;

    // An emitter shows what it emits; the back of a single-sided surface shows nothing.
    if (any(bsdfProperties.emission > 0.f))
    {
        o.color = float4(bsdfProperties.emission, 0.f);
        return o;
    }
    if (!sd.mtl.isDoubleSided() && !sd.frontFacing) return o;

    o.pos = float4(sd.computeRayOrigin(), 1.f);
    o.normal = float4(sd.frame.N, 0.f);
    o.roughness = bsdfProperties.roughness;
    o.albedo = float4(all(bsdfProperties.diffuseReflectionAlbedo < 0.01f) ? bsdfProperties.specularReflectionAlbedo : bsdfProperties.diffuseReflectionAlbedo, 0.f);
    o.color = float4(1.f, 1.f, 1.f, 0.f);
    o.active = 1u;
#if DIFFUSE_CACHE
    // A rough pixel takes its radiance from the table and gets no network row (GBufferFinish writes no
    // mask for it). DiffuseLookup looks the table up, at primaryPos and the normal on the side the
    // surface is seen from (diffuseCacheNormal), and multiplies by the reflectance, which depends on
    // the material and the view and so comes from here: rgb, with 1 in alpha for a surface seen from behind.
    if (o.roughness > GBufferRaster::kSpecularRoughnessThreshold)
        o.color = float4(diffuseCacheReflectance(bsdfProperties, sd), sd.frontFacing ? 0.f : 1.f);
#endif
    return o;
}
