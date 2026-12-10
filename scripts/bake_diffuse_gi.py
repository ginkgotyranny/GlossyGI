"""Offline bake of NeuralRadiosity's diffuse GI table (pass property diffuseGI = 'baked').

Run through bake_gi.bat, or directly from the repository root:

    Mogwai --headless [--device-type d3d12|vulkan] --script scripts/bake_diffuse_gi.py

The table is written next to the scene file (<scene file>.dgi) and read from there by every later
run with diffuseGI = 'baked' (run.bat ncr <scene> --diffuse-gi baked). The scene is baked as it is at
one point in time: geometry and lights must not move afterwards. The camera may.

Environment:
    NCR_GI_SCENE       scene file, e.g. media/scenes/bathroom/scene-v4.pyscene
    NCR_GI_TIME        scene time in seconds the scene is baked at (default 0)
    NCR_GI_VIEWPOINTS  camera positions taken along the scene's animation as start points of the
                       bake's random walks (default 32; a scene without animation has the one camera)
    NCR_GI_PROPS       more pass properties as a Python dict literal, e.g.
                       "{'diffuseCacheResolution': 1024, 'diffuseCacheSamplesPerCell': 8000}"
    NCR_GI_UPGRADE     1: bake nothing; read the table and, if its file is of an older version, write it
                       back in the current one (same values; the old file is kept as <file>.v3).
                       bake_gi.bat <scene> --upgrade.
    NCR_GI_POOL        1: bake the training sample pool instead (<scene file>.gsp: glossy surface
                       points the camera can get to see, which the pass takes training samples
                       from where the table shades the rough surfaces; TrainSample.cs.slang).
                       The table must exist. bake_gi.bat runs this after the table, with
                       NCR_STATIC_CAMERA_PATH=1 so that a static scene has its camera path too.
"""
import os
from falcor import *

scene = os.environ["NCR_GI_SCENE"]
bake_time = float(os.environ.get("NCR_GI_TIME", "0"))
viewpoint_count = int(os.environ.get("NCR_GI_VIEWPOINTS", "32"))

m.loadScene(scene)
# The frame after the bake is thrown away, so it can be small.
m.resizeFrameBuffer(320, 180)
m.ui = False
m.clock.framerate = 60
m.clock.pause()

# Where the camera gets to. The scene only follows the clock while a render graph runs, so a
# cheap one runs while the positions are collected.
probe = RenderGraph("Viewpoints")
probe.addPass(createPass("VBufferRT", {}), "VBufferRT")
probe.markOutput("VBufferRT.viewW")
m.addGraph(probe)
points = []
duration = max([a.duration for a in m.scene.animations] + [0.0])
if duration > 0 and viewpoint_count > 1:
    for i in range(viewpoint_count):
        m.clock.time = duration * i / viewpoint_count
        m.renderFrame()
        p = m.scene.camera.position
        points.append((p.x, p.y, p.z))
m.clock.time = bake_time
m.renderFrame()
p = m.scene.camera.position
points.append((p.x, p.y, p.z))
points = sorted(set(points))
m.removeGraph(probe)
print(f"[bake_gi] {scene} at {bake_time} s, {len(points)} viewpoint(s)")

pool = os.environ.get("NCR_GI_POOL", "0") == "1"
upgrade = os.environ.get("NCR_GI_UPGRADE", "0") == "1" and not pool
props = {
    "diffuseGI": "baked",
    # The table's run leaves the pool alone, the pool's run reads the table.
    "diffuseCacheRebake": not pool and not upgrade,
    "diffuseCacheUpgrade": upgrade,
    "trainSampling": "pool" if pool else "walk",
    "trainPoolRebake": pool,
    "diffuseCacheViewpoints": "; ".join(f"{x:.6f} {y:.6f} {z:.6f}" for x, y, z in points),
    "renderMode": "idle",
}
props.update(eval(os.environ.get("NCR_GI_PROPS", "{}")))

g = RenderGraph("NeuralRadiosity")
g.addPass(createPass("NeuralRadiosity", props), "NeuralRadiosity")
g.addPass(createPass("ToneMapper", {"autoExposure": False, "exposureCompensation": 0.0}), "ToneMapper")
g.addEdge("NeuralRadiosity.color", "ToneMapper.src")
g.markOutput("ToneMapper.dst")
m.addGraph(g)
m.renderFrame()  # the pass bakes in its first frame
print("[bake_gi] done")
exit()
