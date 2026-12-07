/** The hit a pixel's ray has on the triangle the rasterizer drew for the pixel (GBufferRaster.3d.slang).
*/
import Scene.Scene;
import Scene.HitInfo;
import Utils.Math.Ray;

/** The triangle hit of a pixel's ray, for a triangle the rasterizer has found to cover the pixel's centre.
    What is left to find is where on the triangle, which is where the ray meets the triangle's plane
    (Moeller-Trumbore without its inside test). The barycentrics are those a ray hit has: the weights
    of the second and third vertex. No barycentric interpolant of the rasterizer is needed for it, and
    the hit is the one the compute passes get for the same ray.
    \param[in] instanceID The geometry instance the fragment belongs to.
    \param[in] triangleIndex The triangle's index in its mesh (SV_PrimitiveID).
    \param[in] ray The pixel's primary ray.
    \return The triangle hit.
*/
HitInfo primaryTriangleHit(const GeometryInstanceID instanceID, const uint triangleIndex, const Ray ray)
{
    float3 p[3];
    gScene.getVertexPositionsW(instanceID, triangleIndex, p);

    const float3 e1 = p[1] - p[0];
    const float3 e2 = p[2] - p[0];
    const float3 pv = cross(ray.dir, e2);
    const float det = dot(e1, pv);

    // A triangle seen edge-on has no such point (the rasterizer hardly ever draws one): its middle.
    float u = 1.f / 3.f;
    float v = 1.f / 3.f;
    if (abs(det) > 1e-12f * length(e1) * length(e2))
    {
        const float invDet = 1.f / det;
        const float3 tv = ray.origin - p[0];
        // The centre of a pixel on a triangle's edge can come out a rounding error outside of it.
        u = saturate(dot(tv, pv) * invDet);
        v = clamp(dot(ray.dir, cross(tv, e1)) * invDet, 0.f, 1.f - u);
    }

    TriangleHit triangleHit;
    triangleHit.instanceID = instanceID;
    triangleHit.primitiveIndex = triangleIndex;
    triangleHit.barycentrics = float2(u, v);
    return HitInfo(triangleHit);
}
