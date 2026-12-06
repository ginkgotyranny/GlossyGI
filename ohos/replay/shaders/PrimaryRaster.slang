// Primary visibility by rasterization: the runtime's own draw of the target that Falcor's
// PrimaryRaster.3d.slang draws on the desktop (Source/RenderPasses/NeuralRadiosity; PrimaryVisibility.slang
// has what a pixel holds). FirstSmoothPass, a baked pass, reads the target for the first segment of
// its paths instead of tracing one ray per pixel.
//
// One draw per geometry instance, without a vertex layout: the vertex shader takes the triangle's
// index and corner from gl_VertexIndex and reads the scene's index and vertex buffers, which the
// bake holds as plain buffers, itself. The triangle's index then is a flat interpolant, so neither
// gl_PrimitiveID (a geometry-shader feature on Vulkan) nor a barycentric interpolant is needed.
[[vk::binding(0, 0)]] StructuredBuffer<float> gVertices;   // the scene's packed vertices, read as floats: a position is the first three of a vertex
[[vk::binding(1, 0)]] StructuredBuffer<uint> gIndices;     // the scene's indices, 32-bit words (16-bit indices lie two to a word)

struct Params
{
    float4 viewProj[4];      // the camera's view-projection matrix as Falcor stores it: row by row, y up, depth 0 to 1
    float4 world[3];         // the instance's 3x4 world matrix, row by row
    uint vertexWord;         // first word of the instance's first vertex in gVertices
    uint vertexWords;        // words per vertex
    uint indexWord;          // first word of the instance's indices in gIndices, or 0xffffffff: not indexed
    uint id;                 // bit 31: the indices are 16-bit; the rest: what the target's x gets
};
[[vk::push_constant]] ConstantBuffer<Params> gParams;

struct VSOut
{
    float4 posH : SV_Position;
    nointerpolation uint triangleIndex : TRIANGLE;
};

[shader("vertex")]
VSOut vsMain(uint vertexIndex : SV_VertexID)
{
    uint index = vertexIndex;
    if (gParams.indexWord != 0xffffffffu)
    {
        if ((gParams.id & 0x80000000u) != 0u)
            index = (gIndices[gParams.indexWord + (vertexIndex >> 1)] >> ((vertexIndex & 1u) * 16u)) & 0xffffu;
        else
            index = gIndices[gParams.indexWord + vertexIndex];
    }
    const uint at = gParams.vertexWord + index * gParams.vertexWords;
    const float4 pos = float4(gVertices[at], gVertices[at + 1], gVertices[at + 2], 1.f);
    const float4 posW = float4(dot(gParams.world[0], pos), dot(gParams.world[1], pos), dot(gParams.world[2], pos), 1.f);

    VSOut o;
    o.posH = float4(dot(gParams.viewProj[0], posW), dot(gParams.viewProj[1], posW), dot(gParams.viewProj[2], posW), dot(gParams.viewProj[3], posW));
    // Falcor's clip space has y up; Vulkan's framebuffer has y down.
    o.posH.y = -o.posH.y;
    o.triangleIndex = vertexIndex / 3u;
    return o;
}

[shader("fragment")]
uint2 psMain(VSOut i) : SV_Target0
{
    // As on the desktop, a pixel left to a ray (1) carries no triangle.
    const uint id = gParams.id & 0x7fffffffu;
    return uint2(id, id == 1u ? 0u : i.triangleIndex);
}
