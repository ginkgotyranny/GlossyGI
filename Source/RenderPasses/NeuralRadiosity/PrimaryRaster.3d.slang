/** Primary visibility by rasterization ("primaryRaster"): which triangle each pixel's centre sees.

    FirstSmoothPass used to find that with one ray per pixel. This pass draws the scene once into
    an integer target instead, and FirstSmoothPass reads it for the first segment of its path
    (FirstSmoothPass.cs.slang, PRIMARY_RASTER). Everything after the first hit is as before: the
    hit's shading data, and the rays a path still needs when the first surface is a mirror or glass.

    The target holds, per pixel (kPrimary* in PrimaryVisibility.slang):
      x = 0                nothing was drawn there: the ray would miss
      x = 1                the nearest surface is not opaque (an alpha-tested material): the pass
                           does not decide such a pixel, FirstSmoothPass traces its ray as before
      x = instance + 2     an opaque triangle: the geometry instance, and in y the triangle's index
                           in its mesh. FirstSmoothPass gets the barycentrics by intersecting the
                           pixel's ray with that triangle's plane, so no barycentric interpolant is
                           needed (the OpenHarmony runtime draws the same target with its own
                           shaders, ohos/replay/shaders/PrimaryRaster, on a GPU without one).

    The projection is the camera's, jitter included, as Camera::computeRayPinhole has it, and the
    near and far planes clip as the ray's tMin and tMax do.
*/
import Scene.Raster;
import PrimaryVisibility;

struct PrimaryVSOut
{
    nointerpolation GeometryInstanceID instanceID : INSTANCE_ID;
    nointerpolation uint materialID : MATERIAL_ID;
    float4 posH : SV_POSITION;
};

PrimaryVSOut vsMain(VSIn vsIn)
{
    PrimaryVSOut vsOut;
    const GeometryInstanceID instanceID = { vsIn.instanceID };
    const float3 posW = mul(gScene.getWorldMatrix(instanceID), float4(vsIn.pos, 1.f)).xyz;
    vsOut.posH = mul(gScene.camera.getViewProj(), float4(posW, 1.f));
    vsOut.instanceID = instanceID;
    vsOut.materialID = gScene.getMaterialID(instanceID);
    return vsOut;
}

uint2 psMain(PrimaryVSOut vsOut, uint triangleIndex : SV_PrimitiveID) : SV_TARGET0
{
    // What the acceleration structure marks as not opaque (Material::isOpaque): the ray decides.
    if (gScene.materials.getMaterialHeader(vsOut.materialID).getAlphaMode() != AlphaMode::Opaque) return uint2(kPrimaryTraceRay, 0u);
    return uint2(vsOut.instanceID.index + kPrimaryFirstInstance, triangleIndex);
}
