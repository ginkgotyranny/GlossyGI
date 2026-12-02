"""Pictures and videos for comparing ncr, ptdn and ptnrd, scene by scene (Windows, Vulkan, headless).

For each scene (its animated variant, media/scenes/<name>/scene-animation.pyscene) and five views on its camera
path, written to <out>/<scene>/:
  ncr_view<k>.png            ncr: after a 2-minute warm-up with the camera moving in real time, it moves on along
                             the path to the view, stops there, and is captured 2 s later
  ptdn_view<k>_noacc.png     ptdn: the frame in which the camera arrives at the view (no temporal accumulation)
  ptdn_view<k>_acc30s.png    ptdn: after 30 s of accumulation at the view
  ncr.mp4, ptnrd.mp4         2 minutes at 60 fps (the camera path loops); frame j of both videos shows the scene at
                             the same time, so the camera is in the same place. ncr warms up for 2 minutes first.
                             Each algorithm renders a multiple k of 60 frames per second close to its real-time
                             frame rate (ncr 120 with every second frame kept, ptnrd 60 in sibenik).
  <job>.json                 settings, camera positions, frame counts and measured frame rates
ncr runs with Mirror Albedo off in living-room and living-room-2 and on elsewhere (the user's choice; --mirror-albedo
overrides it); ptdn and ptnrd have no such setting.
  overview.png               all pictures, one row per view
  logs/<job>.log             Mogwai's output
The jobs run one after another; nothing else should use the GPU meanwhile, since the warm-up, the 30 s of
accumulation and the choice of k depend on the real frame rate.

Usage, from Falcor-stage3:
  python scripts/compare_capture_run.py sibenik [kitchen ...] [--out DIR] [--jobs ncr_shots,ptdn_shots,ncr_video,ptnrd_video]
         [--views 3.2,9.6,16,22.4,28.8] [--warmup 120] [--settle 2] [--accum 30] [--video-seconds 120] [--video-fps 60]
         [--build windows-vs2022-vk]
Tools (defaults under ../captures/_tools): an ffmpeg with libx264 (pip package imageio-ffmpeg in _tools/venv) and
numpy for Mogwai's Python 3.10 (_tools/mogwai_site, from `pip install --target ... numpy<2` for cp310).
"""
import argparse
import glob
import json
import os
import subprocess
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
JOBS = ["ncr_shots", "ptdn_shots", "ncr_video", "ptnrd_video"]
MIRROR_ALBEDO_OFF = {"living-room", "living-room-2"}  # ncr's Mirror Albedo is off in these scenes, on elsewhere


def mirror_albedo(scene, override=None):
    return override or ("off" if scene in MIRROR_ALBEDO_OFF else "on")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("scenes", nargs="+")
    ap.add_argument("--out", default=os.path.normpath(os.path.join(REPO, "..", "captures")))
    ap.add_argument("--tools", default=os.path.normpath(os.path.join(REPO, "..", "captures", "_tools")))
    ap.add_argument("--build", default="windows-vs2022-vk")
    ap.add_argument("--device", default="vulkan")
    ap.add_argument("--jobs", default=",".join(JOBS))
    ap.add_argument("--mirror-albedo", choices=("on", "off"), help="ncr's Mirror Albedo (default: off in living-room and living-room-2, on elsewhere)")
    for name in ("views", "warmup", "settle", "approach", "accum", "video-fps", "step", "preroll", "measure", "width", "height", "crf", "video-seconds"):
        ap.add_argument("--" + name)
    a = ap.parse_args()

    exe = os.path.join(REPO, "build", a.build, "bin", "Release", "Mogwai.exe")
    ffmpeg = (glob.glob(os.path.join(a.tools, "venv", "Lib", "site-packages", "imageio_ffmpeg", "binaries", "ffmpeg*.exe")) or [None])[0]
    site = os.path.join(a.tools, "mogwai_site")
    for what, path in (("Mogwai", exe), ("ffmpeg", ffmpeg), ("numpy for Mogwai", os.path.join(site, "numpy"))):
        if not path or not os.path.exists(path):
            sys.exit(f"{what} not found ({path})")
    running = subprocess.run(["tasklist", "/FI", "IMAGENAME eq Mogwai.exe"], capture_output=True, text=True).stdout
    if "Mogwai.exe" in running:
        print("Warning: another Mogwai is running; it shares the GPU and changes the real-time frame rates.")

    for scene in a.scenes:
        pyscene = os.path.join(REPO, "media", "scenes", scene, "scene-animation.pyscene")
        if not os.path.exists(pyscene):
            sys.exit(f"{pyscene} not found")
        out = os.path.join(a.out, scene)
        os.makedirs(os.path.join(out, "logs"), exist_ok=True)
        mirror = mirror_albedo(scene, a.mirror_albedo)
        print(f"{scene}: ncr Mirror Albedo {mirror}", flush=True)
        for job in a.jobs.split(","):
            # scripts/NeuralRadiosity.py turns NCR_MIRROR_ALBEDO into the pass's enableMirrorAlbedo, as run.bat --mirror-albedo does.
            env = dict(os.environ, CAP_JOB=job, CAP_SCENE=pyscene, CAP_OUT=out, CAP_SITE=site, CAP_FFMPEG=ffmpeg, NCR_MIRROR_ALBEDO="1" if mirror == "on" else "0")
            for name in ("views", "warmup", "settle", "approach", "accum", "video-fps", "step", "preroll", "measure", "width", "height", "crf", "video-seconds"):
                value = getattr(a, name.replace("-", "_"))
                if value is not None:
                    env["CAP_" + name.replace("-", "_").upper()] = value
            log = os.path.join(out, "logs", job + ".log")
            t0 = time.time()
            print(f"{scene}: {job} ...", flush=True)
            with open(log, "w", encoding="utf-8", errors="replace") as f:
                r = subprocess.run([exe, "--headless", "--device-type", a.device, "--script", os.path.join(REPO, "scripts", "compare_capture.py")],
                                   cwd=REPO, env=env, stdout=f, stderr=subprocess.STDOUT)
            text = open(log, encoding="utf-8", errors="replace").read()
            errors = [l for l in text.splitlines() if l.startswith("(Error)") or l.startswith("(Fatal)") or "Traceback" in l]
            ok = r.returncode == 0 and not errors and os.path.exists(os.path.join(out, job + ".json"))
            print(f"{scene}: {job} {'done' if ok else 'FAILED'} in {time.time() - t0:.0f} s" + ("" if ok else f" (exit {r.returncode}; see {log})"), flush=True)
            for l in text.splitlines():
                if l.startswith("[capture]"):
                    print("   " + l[10:])
            if not ok:
                for l in errors[:5]:
                    print("   " + l)
                sys.exit(1)
            if job.startswith("ncr"):
                path = os.path.join(out, job + ".json")
                data = json.load(open(path, encoding="utf-8"))
                data["mirror_albedo"] = mirror
                with open(path, "w", encoding="utf-8") as f:
                    json.dump(data, f, indent=1)
        overview(out)


def overview(out):
    try:
        from PIL import Image, ImageDraw
    except ImportError:
        return
    views = sorted(glob.glob(os.path.join(out, "ncr_view*.png")))
    if not views:
        return
    acc = sorted(glob.glob(os.path.join(out, "ptdn_view1_acc*s.png")))
    acc_pattern = "ptdn_view{}_" + os.path.basename(acc[0]).split("_", 2)[2] if acc else "ptdn_view{}_acc30s.png"
    cols = [("ncr", "ncr_view{}.png"), ("ptdn, no accumulation", "ptdn_view{}_noacc.png"), ("ptdn, " + acc_pattern.split("_acc")[1][:-4] + " accumulation", acc_pattern)]
    w, h = 640, 360
    sheet = Image.new("RGB", (w * len(cols), h * len(views)), (40, 40, 40))
    d = ImageDraw.Draw(sheet)
    for r in range(len(views)):
        for c, (label, pattern) in enumerate(cols):
            p = os.path.join(out, pattern.format(r + 1))
            if os.path.exists(p):
                sheet.paste(Image.open(p).convert("RGB").resize((w, h), Image.LANCZOS), (c * w, r * h))
            text = f"view {r + 1}: {label}"
            d.rectangle((c * w, r * h, c * w + 7 * len(text) + 8, r * h + 15), fill=(0, 0, 0))
            d.text((c * w + 4, r * h + 2), text, fill=(255, 255, 0))
    sheet.save(os.path.join(out, "overview.png"))


if __name__ == "__main__":
    main()
