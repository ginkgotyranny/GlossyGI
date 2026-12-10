/** The baked diffuse GI table and its lookup (DiffuseCache.slang describes what the table holds).

    This file needs nothing of the scene: a lookup takes a position and a normal. DiffuseLookup.cs.slang
    imports it alone and reads both from the G-buffer; the passes that shade a hit themselves import
    DiffuseCache.slang, which adds what depends on the material.
*/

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

/** The table: a sparse voxel grid of up to four levels, each cell with up to six values, one per axis
    direction a surface in it can face (+x, -x, +y, -y, +z, -z).

    Layout (DiffuseCache.h has it word by word, and why it is this): `index` starts with a dense grid
    of bricks per level (16^3 cells a brick; 64^3 bricks at level 0, 16^3, 4^3, 1 above it). A brick
    leads to a table of its 64 sub-bricks of 4^3 cells, a sub-brick to a record: which faces have
    data, and per such face where its values start and a 64-bit mask of the cells that have one. A
    cell's value is at the start plus the number of mask bits below its own. Nothing is hashed or
    searched: the eight cells of a lookup lie in one or two sub-bricks, and the pixels next to it
    read the same words. That is what the phone's GPU needs (a read is cheap only while the memory a
    pass touches stays small), and it makes no difference to what a lookup returns.
*/
struct DiffuseCache
{
    /// The sum table of a bake (BakeDiffuse.cs.slang) marks an empty slot with it.
    static const uint kEmpty = 0xffffffffu;
    /// Bricks along an axis of the finest level's top grid (DiffuseCache::kTopBricks).
    static const uint kTopBricks = 64u;

    /// World position of the grid's corner.
    float3 origin;
    /// 1 / (edge of a level-0 cell).
    float invCellSize;
    uint levelCount;
    /// Returned where no level has data: the mean of all values.
    float3 fallback;

    /// Top grids, brick tables and sub-brick records (32-bit words; an offset of 0 means "none").
    StructuredBuffer<uint> index;
    /// RGB9E5 values, the ones of a sub-brick's face next to each other.
    StructuredBuffer<uint> values;

    static float3 decode(uint v)
    {
        const float scale = exp2(float(v >> 27) - 24.f);
        return float3(float(v & 0x1ffu), float((v >> 9) & 0x1ffu), float((v >> 18) & 0x1ffu)) * scale;
    }

    /// Hash of a cell key, for the sum table of a bake.
    static uint hash(uint key)
    {
        key *= 0x9e3779b1u;
        key ^= key >> 15;
        key *= 0x85ebca77u;
        key ^= key >> 13;
        return key;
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
        // This level's top grid: where it starts in the index, and its bricks along an axis.
        uint topOffset = 0u;
        uint bricks = kTopBricks;
        for (uint level = 0; level < levelCount; level++)
        {
            const float3 c = (posW - origin) * scale - 0.5f;
            const float3 base = floor(c);
            const float3 f = c - base;
            const float lastCell = float(bricks * 16u - 1u);

            float3 sum = float3(0.f);
            float weight = 0.f;
            for (uint corner = 0; corner < 8; corner++)
            {
                const uint3 o = uint3(corner & 1u, (corner >> 1) & 1u, corner >> 2);
                const float3 t = lerp(1.f - f, f, float3(o));
                const float wc = t.x * t.y * t.z;
                const float3 cell = base + float3(o);
                if (wc <= 0.f || any(cell < 0.f) || any(cell > lastCell)) continue;

                // Brick, sub-brick, record.
                const uint3 ci = uint3(cell);
                const uint3 b = ci >> 4;
                const uint brick = index[topOffset + (b.z * bricks + b.y) * bricks + b.x];
                if (brick == 0u) continue;
                const uint3 s = (ci >> 2) & 3u;
                const uint record = index[brick + ((s.z << 4) | (s.y << 2) | s.x)];
                if (record == 0u) continue;
                const uint faces = index[record];

                // The cell's bit in a face's mask (two words).
                const uint bit = ((ci.z & 3u) << 4) | ((ci.y & 3u) << 2) | (ci.x & 3u);
                const uint m = 1u << (bit & 31u);
                for (uint a = 0; a < 3; a++)
                {
                    if (w[a] < 1e-3f || ((faces >> face[a]) & 1u) == 0u) continue;
                    // The face's three words: first value, mask low, mask high.
                    const uint p = record + 1u + 3u * countbits(faces & ((1u << face[a]) - 1u));
                    const uint word = index[p + 1u + (bit >> 5)];
                    if ((word & m) == 0u) continue;
                    uint rank = countbits(word & (m - 1u));
                    if (bit >= 32u) rank += countbits(index[p + 1u]);
                    const uint v = values[index[p] + rank];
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
            topOffset += bricks * bricks * bricks;
            bricks >>= 2;
        }
        return result + remaining * fallback;
    }
};
