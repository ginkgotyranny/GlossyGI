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

import Scene.Shading;

/** How much a surface with unit normal n belongs to the faces of the three axes: n^8, normalized.
    A plane reads back exactly what it wrote, whatever the power. The power decides how much two
    differently oriented surfaces in one cell see of each other: with n^2 a bevel at 60 degrees to
    a face, lit 50 times as strongly, put a quarter of its weight into that face (the sash bars of
    kitchen's window came out too bright); with n^8 it is about 1%.
*/
float3 diffuseCacheFaceWeights(const float3 n)
{
    float3 w = n * n;
    w = w * w;
    w = w * w;
    return w / (w.x + w.y + w.z);
}

struct DiffuseCache
{
    static const uint kEmpty = 0xffffffffu;

    /// World position of the grid's corner.
    float3 origin;
    /// 1 / (edge of a level-0 cell).
    float invCellSize;
    uint slotCount;
    uint levelCount;
    /// Longest probe sequence of the table.
    uint maxProbes;
    /// Returned where no level has data: the mean of all values.
    float3 fallback;

    /// Per slot: level << 30 | z << 20 | y << 10 | x, or kEmpty.
    StructuredBuffer<uint> keys;
    /// Per slot six RGB9E5 values (+x, -x, +y, -y, +z, -z), kEmpty where a face has no data.
    StructuredBuffer<uint> values;

    static float3 decode(uint v)
    {
        const float scale = exp2(float(v >> 27) - 24.f);
        return float3(float(v & 0x1ffu), float((v >> 9) & 0x1ffu), float((v >> 18) & 0x1ffu)) * scale;
    }

    static uint hash(uint key)
    {
        key *= 0x9e3779b1u;
        key ^= key >> 15;
        key *= 0x85ebca77u;
        key ^= key >> 13;
        return key;
    }

    /// Slot of a key, or kEmpty.
    uint find(uint key)
    {
        uint slot = hash(key) % slotCount;
        for (uint i = 0; i < maxProbes; i++)
        {
            const uint k = keys[slot];
            if (k == key) return slot;
            if (k == kEmpty) break;
            slot = slot + 1 == slotCount ? 0 : slot + 1;
        }
        return kEmpty;
    }

    /** The table's value at a surface point.
        \param[in] posW Surface position.
        \param[in] normal Unit normal on the side the point is seen from.
    */
    float3 eval(const float3 posW, const float3 normal)
    {
        const float3 w = diffuseCacheFaceWeights(normal);
        const uint3 face = uint3(normal.x < 0.f ? 1u : 0u, normal.y < 0.f ? 3u : 2u, normal.z < 0.f ? 5u : 4u);

        float3 result = float3(0.f);
        float remaining = 1.f;
        float scale = invCellSize;
        for (uint level = 0; level < levelCount; level++)
        {
            const float3 c = (posW - origin) * scale - 0.5f;
            const float3 base = floor(c);
            const float3 f = c - base;

            float3 sum = float3(0.f);
            float weight = 0.f;
            for (uint corner = 0; corner < 8; corner++)
            {
                const uint3 o = uint3(corner & 1u, (corner >> 1) & 1u, corner >> 2);
                const float3 t = lerp(1.f - f, f, float3(o));
                const float wc = t.x * t.y * t.z;
                const float3 cell = base + float3(o);
                if (wc <= 0.f || any(cell < 0.f) || any(cell > 1023.f)) continue;

                const uint3 ci = uint3(cell);
                const uint slot = find((level << 30) | (ci.z << 20) | (ci.y << 10) | ci.x);
                if (slot == kEmpty) continue;

                for (uint a = 0; a < 3; a++)
                {
                    if (w[a] < 1e-3f) continue;
                    const uint v = values[slot * 6 + face[a]];
                    if (v == kEmpty) continue;
                    sum += (wc * w[a]) * decode(v);
                    weight += wc * w[a];
                }
            }

            if (weight > 1e-4f)
            {
                // Full weight once half of the footprint has data, a blend with the coarser level below that.
                const float a = saturate(weight * 2.f);
                result += (remaining * a / weight) * sum;
                remaining *= 1.f - a;
                if (remaining < 1e-3f) return result;
            }
            scale *= 0.25f;
        }
        return result + remaining * fallback;
    }
};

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
