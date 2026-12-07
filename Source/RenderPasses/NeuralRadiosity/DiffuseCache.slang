/** Baked diffuse GI: a world-space lookup table that stands in for the diffuse network
    ("diffuseGI" = "baked"; DiffuseCache.h has the file format and the bake).

    The table holds, for the surfaces of a static scene, the radiance they send out, averaged
    over the directions they are seen from and divided by their reflectance (BakeDiffuse.cs.slang
    has the exact definition; for a Lambertian surface it is irradiance over pi). A lookup returns
    that value; the caller multiplies it by the reflectance of the point it shades
    (`diffuseCacheReflectance`), so texture detail comes from the material and the table only has
    to hold the lighting. The table knows no view direction.

    Layout: a sparse voxel grid in an open-addressing hash table. A key is the cell's level
    and integer coordinates; a slot holds six values, one per axis direction a surface in the
    cell can face. A surface with normal n reads the three faces on n's side with the weights
    `diffuseCacheFaceWeights(n)` (the bake wrote its samples with the same weights), trilinearly
    between the eight nearest cell centres. Level l has cells 4^l times the finest size; a lookup
    falls back to a coarser level where the finer one has no data.
*/

// The table itself (struct DiffuseCache, diffuseCacheFaceWeights): a file of its own, without the scene.
__exported import DiffuseCacheTable;
import Scene.Shading;

/** What a table value is divided by in the bake and multiplied with in a lookup: everything the
    surface reflects and transmits, as seen from sd.V. The floor is what a black surface still returns.

    The view direction enters through the diffuse lobe of Falcor's standard material (Frostbite's
    renormalized Disney diffuse, FrostbiteDiffuseBRDF.slang): f = albedo / pi * F(light) * F(view) *
    energy, F(w) = 1 + (fd90 - 1) (1 - cos)^5. A rough floor seen at a grazing angle is up to a third
    brighter than seen from above; without this factor the table, which holds one value for all
    views, came out too dark there and slightly too bright head-on (veach-ajar's floor and walls).
    fd90 depends on both directions; here the light's is averaged out (cosine-distributed light).
    Because the bake divides by the same function, a wrong factor would cost accuracy, not energy.
*/
float3 diffuseCacheReflectance(const BSDFProperties p, const ShadingData sd)
{
    float3 diffuse = p.diffuseReflectionAlbedo;
    if (sd.mtl.getMaterialType() == MaterialType::Standard)
    {
        const float cosView = saturate(dot(p.guideNormal, sd.V));
        const float fd90 = p.roughness * (1.5f + cosView * (2.f / 3.f));
        float m = 1.f - cosView;
        m = (m * m) * (m * m) * m;
        diffuse *= max(1.f + (fd90 - 1.f) * m, 0.05f);
    }
    return max(diffuse + p.specularReflectionAlbedo + p.diffuseTransmissionAlbedo + p.specularTransmissionAlbedo, float3(0.02f));
}

/** Normal a surface point is filed under: the interpolated normal on the side it is seen from.
*/
float3 diffuseCacheNormal(const ShadingData sd)
{
    return sd.frontFacing ? sd.frame.N : -sd.frame.N;
}
