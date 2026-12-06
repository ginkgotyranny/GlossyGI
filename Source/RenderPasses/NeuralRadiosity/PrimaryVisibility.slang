/** What the rasterized primary visibility target holds, and how a pixel's entry becomes the hit
    a ray would have returned (PrimaryRaster.3d.slang has the pass and the reason for it).
*/
import Scene.Scene;
import Scene.HitInfo;
import Utils.Math.Ray;

/// x of a pixel: nothing was drawn there (the ray misses).
static const uint kPrimaryNothing = 0u;
/// x of a pixel the rasterizer does not decide (a surface that is not opaque is in front): trace the ray.
static const uint kPrimaryTraceRay = 1u;
/// x of a pixel that sees an opaque triangle: the geometry instance plus this; y is the triangle's index.
static const uint kPrimaryFirstInstance = 2u;

/** The hit of a pixel's ray on the triangle the rasterizer found for it.
    The rasterizer has decided that the pixel's centre is covered; what is left is where on the
    triangle, which is where the ray meets the triangle's plane (Moeller-Trumbore without its
    inside test). The barycentrics are those a ray hit has: the weights of the second and third vertex.
    \param[in] id The pixel's entry, with id.x >= kPrimaryFirstInstance.
    \param[in] ray The pixel's primary ray.
    \param[out] hit The triangle hit.
    \param[out] rayT Distance along the ray.
    \return False where the plane gives no usable answer (a triangle seen edge-on, a distance outside
        the ray's range): the caller traces the ray instead.
*/
bool primaryRasterHit(const uint2 id, const Ray ray, out HitInfo hit, out float rayT)
{
    // `out` parameters are undefined on entry (DXIL does not keep a caller's initialization).
    hit = HitInfo();
    rayT = 0.f;

    const GeometryInstanceID instanceID = { id.x - kPrimaryFirstInstance };
    float3 p[3];
    gScene.getVertexPositionsW(instanceID, id.y, p);

    const float3 e1 = p[1] - p[0];
    const float3 e2 = p[2] - p[0];
    const float3 pv = cross(ray.dir, e2);
    const float det = dot(e1, pv);
    // Relative to the triangle's size, so that small triangles are not turned away.
    if (abs(det) <= 1e-12f * length(e1) * length(e2)) return false;

    const float invDet = 1.f / det;
    const float3 tv = ray.origin - p[0];
    const float3 qv = cross(tv, e1);
    const float t = dot(e2, qv) * invDet;
    if (!(t > 0.f) || t < 0.5f * ray.tMin || t > 2.f * ray.tMax) return false;

    // The centre of a pixel on a triangle's edge can come out a rounding error outside of it.
    const float u = saturate(dot(tv, pv) * invDet);
    const float v = clamp(dot(ray.dir, qv) * invDet, 0.f, 1.f - u);

    TriangleHit triangleHit;
    triangleHit.instanceID = instanceID;
    triangleHit.primitiveIndex = id.y;
    triangleHit.barycentrics = float2(u, v);
    hit = HitInfo(triangleHit);
    rayT = t;
    return true;
}
