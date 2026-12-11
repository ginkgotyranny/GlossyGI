#!/usr/bin/env python
"""Bakes a scene for the phone: Falcor records frame 0 of the NeuralRadiosity pass in Online Train mode,
and the bake is packed for the runtime.

    python ohos/tools/bake_scene.py <scene> [static|anim] [--diffuse-gi nn|baked] [--frame N] [--res WxH] [--props "{...}"] [--rate HZ] [--out <dir>]
    python ohos/tools/bake_scene.py --all          every scene and variant under media/scenes, with either diffuse GI
    python ohos/tools/bake_scene.py --all --diffuse-gi baked      only the bakes with the diffuse GI table (or nn: only those without)
    python ohos/tools/bake_scene.py --list         what --all would bake

<scene> is a folder under media/scenes; the variant is the scene file, as for run.bat: static is
scene-v4.pyscene, anim is scene-animation.pyscene (the default is static when the scene has it).
The bake goes to ohos/_build/scenes/<scene>/<variant> unless --out says otherwise;
ohos/app/tools/push_scenes.py takes the scenes from there.

--diffuse-gi baked bakes the scene with the pass's diffuseGI = baked (run.bat's --diffuse-gi baked):
rough surfaces take their radiance from the table baked offline (bake_gi.bat <scene> [anim], the
file <scene file>.dgi), which goes into the bake as two buffers, and the diffuse network is neither
queried nor trained. Such a bake is a variant of its own, <variant>-dgi (static-dgi, anim-dgi), next
to the one with the diffuse network; --all makes it for every scene file that has its table.
Such a bake takes its training samples from the screen and the training sample pool
(<scene file>.gsp, which bake_gi.bat makes with the table; trainSampling in CLAUDE.md), and the
pool goes into the bake. Without the file Falcor bakes a pool from the camera alone and says so.

Falcor runs headless on the Vulkan backend
(the bake needs SPIR-V) with the pass properties of the project's defaults plus --props, and also
captures the frame (<out>/frames) for ohos/tools/display_check.py. Mogwai is
build/windows-vs2022/bin/Release/Mogwai.exe unless MOGWAI is set.

Frame 0 is what the runtime should start from: Falcor's model is fresh then, its optimizer moments
empty, as the runtime's are.

An animated scene also gets its track: Falcor plays one loop of the scene's animation at --rate
samples per second (default 30) and the bake records what the scene's data is at every sample
(BakeExport.cpp), which the runtime plays back.
"""
import argparse
import ast
import os
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.realpath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))


SCENE_FILES = {"static": "scene-v4.pyscene", "anim": "scene-animation.pyscene"}


def variants(diffuse_gi=None):
    """Every (scene, variant, diffuse GI) under media/scenes that has its scene file, and for the baked
    diffuse GI the scene file's table. diffuse_gi limits the list to "nn" or "baked"."""
    root = os.path.join(REPO, "media", "scenes")
    found = []
    for scene in sorted(os.listdir(root)):
        for variant, file in SCENE_FILES.items():
            if not os.path.exists(os.path.join(root, scene, file)):
                continue
            if diffuse_gi in (None, "nn"):
                found.append((scene, variant, "nn"))
            if diffuse_gi in (None, "baked") and os.path.exists(os.path.join(root, scene, file + ".dgi")):
                found.append((scene, variant, "baked"))
    return found


def variant_dir(variant, diffuse_gi):
    """The bake's folder name, which is also the variant the app lists."""
    return variant + ("-dgi" if diffuse_gi == "baked" else "")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("scene", nargs="?")
    parser.add_argument("variant", nargs="?", choices=sorted(SCENE_FILES))
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--diffuse-gi", choices=["nn", "baked"],
                        help="the diffuse network (default for one scene) or the table baked offline; with --all: only those bakes")
    parser.add_argument("--frame", type=int, default=0)
    parser.add_argument("--res", default="640x360")
    parser.add_argument("--props", default="", help="extra pass properties, a Python dict literal")
    parser.add_argument("--rate", type=int, default=30, help="track samples per second of an animated scene")
    parser.add_argument("--out")
    args = parser.parse_args()

    if args.list:
        for scene, variant, diffuse_gi in variants(args.diffuse_gi):
            print(scene, variant_dir(variant, diffuse_gi))
        return
    if args.all:
        failed = []
        for scene, variant, diffuse_gi in variants(args.diffuse_gi):
            if not bake(args, scene, variant, diffuse_gi, None):
                # Seen twice on 2026-12-06, both times bathroom anim right after bathroom's bake with the
                # diffuse GI table: Falcor dies with an access violation in the baked frame, and the same
                # bake alone never does (six runs). Probably the GPU memory of the process before it;
                # not proven. One more try after a pause.
                time.sleep(15)
                print(f"{scene} {variant_dir(variant, diffuse_gi)}: trying once more")
                if not bake(args, scene, variant, diffuse_gi, None):
                    failed.append(f"{scene} {variant_dir(variant, diffuse_gi)}")
        if failed:
            sys.exit("failed: " + ", ".join(failed))
        return
    if not args.scene:
        parser.error("a scene, --all or --list")
    diffuse_gi = args.diffuse_gi or "nn"
    available = [v for s, v, g in variants(diffuse_gi) if s == args.scene]
    if not available:
        if diffuse_gi == "baked" and any(s == args.scene for s, v, g in variants("nn")):
            sys.exit(f"no diffuse GI table for {args.scene} (media/scenes/{args.scene}/<scene file>.dgi): bake_gi.bat {args.scene} [anim]")
        sys.exit(f"no scene file for {args.scene} under media/scenes")
    variant = args.variant or ("static" if "static" in available else available[0])
    if variant not in available:
        sys.exit(f"{args.scene} has no {SCENE_FILES[variant]}" + (".dgi" if diffuse_gi == "baked" else ""))
    if not bake(args, args.scene, variant, diffuse_gi, args.out):
        sys.exit(1)


def bake(args, scene, variant, diffuse_gi, out):
    scene_file = os.path.join(REPO, "media", "scenes", scene, SCENE_FILES[variant])
    name = variant_dir(variant, diffuse_gi)
    out = os.path.abspath(out or os.path.join(REPO, "ohos", "_build", "scenes", scene, name))
    if os.path.exists(out):
        shutil.rmtree(out)
    os.makedirs(out)
    mogwai = os.environ.get("MOGWAI", os.path.join(REPO, "build", "windows-vs2022", "bin", "Release", "Mogwai.exe"))
    # The phone's GPU is tile-based: the G-buffer in one draw, without the desktop's depth pre-pass
    # (GBufferRaster.3d.slang). The render batch goes through the networks in one window, not the
    # desktop default of two: one NPU run instead of two, and the rows no longer round up to a tile
    # twice (bathroom 640x360: NPU inference 12.9 -> 7.0 ms, the second window's compaction, spatial
    # reuse and resolve gone, a frame 9.5 ms shorter), for 16.6 MB more in the shared network I/O.
    # --props can say otherwise.
    values = {"gbufferPrePass": False, "renderIOChunks": 1}
    if diffuse_gi == "baked":
        # The table is only read (the pass fails with the bake_gi.bat command when it is missing).
        values["diffuseGI"] = "baked"
    values.update(ast.literal_eval(args.props.strip()) if args.props.strip() else {})
    props = repr(values)
    env = dict(os.environ)
    env.update({
        "NCR_BAKE_DIR": out,
        "NCR_BAKE_FRAME": str(args.frame),
        "NCR_SMOKE_SCENE": scene_file,
        "NCR_SMOKE_FRAMES": str(args.frame + 1),
        "NCR_SMOKE_RES": args.res,
        "NCR_SMOKE_MODE": "onlineTrain",
        "NCR_SMOKE_OUT": os.path.join(out, "frames"),
        "NCR_SMOKE_PROPS": props if props else "{}",
    })
    if variant == "anim":
        env["NCR_BAKE_TRACK_RATE"] = repr(args.rate)
    log = out + ".log"
    with open(log, "w") as f:
        result = subprocess.run([mogwai, "--headless", "--device-type", "vulkan", "--script", os.path.join(REPO, "scripts", "ncr_smoke.py")],
                                cwd=REPO, env=env, stdout=f, stderr=subprocess.STDOUT)
    if result.returncode != 0 or not os.path.exists(os.path.join(out, "bake.txt")):
        print(f"{scene} {name}: Falcor failed (exit {result.returncode}); see {log}")
        return False
    if subprocess.run([sys.executable, os.path.join(HERE, "bake_pack.py"), out]).returncode != 0:
        print(f"{scene} {name}: packing failed")
        return False
    print(f"{scene} {name}: frame {args.frame} baked to {out} (Falcor's log: {log})")
    return True


if __name__ == "__main__":
    main()
