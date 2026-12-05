import os
from falcor import *

def render_graph_PathTracer():
    g = RenderGraph("NeuralRadiosity")

    # Launcher options (run.bat / run.sh), each 1 or 0; unset leaves the pass's default, which is on.
    #   NCR_MIRROR_ALBEDO    the pass's "Mirror Albedo" box
    #   NCR_TRAIN_SCHEDULE   "Enable" under "Training Schedule": the learning rate and EMA decay follow
    #                        the heat; off keeps the hot values
    #   NCR_DIFFUSE_GI       nn | baked (default nn): baked takes diffuse GI from a world-space table
    #                        instead of the diffuse network (static scenes; the table is baked offline
    #                        with bake_gi.bat / scripts/bake_diffuse_gi.py and only read here)
    #   NCR_RHS_GLOSSY_BOUNCES  the pass's rhsGlossyBounces (default 0)
    props = {}
    if "NCR_MIRROR_ALBEDO" in os.environ:
        props["enableMirrorAlbedo"] = os.environ["NCR_MIRROR_ALBEDO"] == "1"
    if "NCR_TRAIN_SCHEDULE" in os.environ:
        props["enableTrainSchedule"] = os.environ["NCR_TRAIN_SCHEDULE"] == "1"
    if "NCR_DIFFUSE_GI" in os.environ:
        props["diffuseGI"] = os.environ["NCR_DIFFUSE_GI"]
    if "NCR_RHS_GLOSSY_BOUNCES" in os.environ:
        props["rhsGlossyBounces"] = int(os.environ["NCR_RHS_GLOSSY_BOUNCES"])

    NeuralRadiosity = createPass("NeuralRadiosity", props)
    g.addPass(NeuralRadiosity, "NeuralRadiosity")
    ToneMapper = createPass("ToneMapper", {'autoExposure': False, 'exposureCompensation': 0.0})
    g.addPass(ToneMapper, "ToneMapper")
    # OptixDenoiser = createPass("OptixDenoiser", {'enabled': False})
    # g.addPass(OptixDenoiser, "Denoiser")

    g.addEdge("NeuralRadiosity.color", "ToneMapper.src")
    # g.addEdge("NeuralRadiosity.color", "Denoiser.color")
    # g.addEdge("Denoiser.output", "ToneMapper.src")

    g.markOutput("ToneMapper.dst")

    return g

PathTracer = render_graph_PathTracer()
try: m.addGraph(PathTracer)
except NameError: None
