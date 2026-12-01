/** Mirror albedo at half resolution, for the cluster-reuse render path.

    One mirror ray per 2x2 pixel block that holds a specular pixel, instead of one per
    specular pixel: a quarter of the rays, plus the blocks on the border of a glossy area
    (about 1% of the specular pixels). ClusterSpatialReuse interpolates the traced values
    (gatherMirrorAlbedo).

    The ray starts from the block's first specular pixel in a fixed order. A still view
    therefore repeats its rays every frame (no temporal filter follows that would hide a
    rotating pattern), and a fully specular area is sampled on a regular grid.
*/
import Scene.Shading;
import PrefiltEnvCubemap;
import MirrorAlbedo;

/// Specular mask, one entry per pixel.
RWStructuredBuffer<uint> specActive;

// Screen G-Buffer channels.
RWTexture2D<float4> gPos;
RWTexture2D<float4> gDir;
RWTexture2D<float4> gNormal;
RWTexture2D<float> gRoughness;

/// rgb: encoded reflected color. a: the pixel of the block it was traced from (0..3), -1 without a specular pixel.
RWTexture2D<float4> mirrorAlbedo;


struct MirrorAlbedoHalf
{
    uint2 frameDim;
    /// kEnvColorEncoding* in MirrorAlbedo.slang.
    uint envColorEncoding;

    void execute(const uint2 block)
    {
        if (any(block >= (frameDim + 1u) / 2u)) return;

        for (uint i = 0; i < 4; ++i)
        {
            const uint2 pixel = block * 2u + uint2(i & 1u, i >> 1u);
            if (any(pixel >= frameDim) || specActive[pixel.y * frameDim.x + pixel.x] == 0) continue;

            const float3 pos = gPos[pixel].xyz;
            const float3 reflectDir = normalize(reflect(gDir[pixel].xyz, normalize(gNormal[pixel].xyz)));
            const float3 envColor = gPrefiltEnv.valid != 0 ? gPrefiltEnv.eval(reflectDir, gRoughness[pixel]) :
                (gPrefiltEnv.fallbackValid != 0 ? gScene.envMap.eval(reflectDir) : float3(0.f));

            mirrorAlbedo[block] = float4(sampleMirrorAlbedo(pos, reflectDir, envColor, 1u, envColorEncoding), float(i));
            return;
        }
        mirrorAlbedo[block] = float4(0.f, 0.f, 0.f, -1.f);
    }
}


ParameterBlock<MirrorAlbedoHalf> gMirrorAlbedoHalf;


[numthreads(8, 8, 1)]
void main(uint3 dispatchThreadId: SV_DispatchThreadID)
{
    gMirrorAlbedoHalf.execute(dispatchThreadId.xy);
}
