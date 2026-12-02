"""Mogwai script: one capture job for comparing ncr, ptdn and ptnrd on a scene (headless).

Started by scripts/compare_capture_run.py with the environment below; see that script for the overview.
Scene times are seconds of the scene clock. "Wall clock" means real seconds of running.

Jobs (CAP_JOB):
  ncr_shots    NeuralRadiosity runs CAP_WARMUP s (wall clock) with the camera moving in real time, so the
               network trains on the moving camera. It then moves on along the path, still in real time,
               to each view, stops there and is captured CAP_SETTLE s (wall clock) later; training goes on
               all the time.                                         -> ncr_view<k>.png
  ptdn_shots   PathTracer + OptiX denoiser. For each view: CAP_APPROACH s of real-time motion up to the view;
               the frame at the view, which the accumulation starts again with because the camera moved
               into it; then CAP_ACCUM s (wall clock) with the camera still.
                                                                     -> ptdn_view<k>_noacc.png, ptdn_view<k>_acc<N>s.png
  ncr_video    The same warm-up as ncr_shots, continued in real time to the start time T0, then
               CAP_VIDEO_SECONDS of the scene (the camera path loops) with a fixed time step.   -> ncr.mp4
  ptnrd_video  PathTracer + NRD. CAP_MEASURE s of real-time motion (frame rate), CAP_PREROLL s with the fixed
               step up to T0 (NRD's history), then the same CAP_VIDEO_SECONDS.                  -> ptnrd.mp4

Both videos show the scene at time T0 + j / CAP_VIDEO_FPS in frame j, so the camera and every animated object
are in the same place in both. Each algorithm renders k frames per video frame, k = round(real-time frame rate
/ video frame rate), at least 1: it gets about as many frames per second of motion as when it runs in real
time. T0 is the first multiple of the scene's animation length after the warm-up plus a margin; the scene
repeats with that length, so the views and the videos are the same whichever loop they are taken from.

Environment: CAP_JOB, CAP_SCENE (pyscene), CAP_OUT (directory), CAP_SITE (a folder with numpy for Mogwai's
Python 3.10), CAP_FFMPEG (videos only), CAP_VIEWS (times on the camera path, comma-separated; default five
evenly spaced, (k + 0.5) / 5 of the path), CAP_WARMUP (120), CAP_SETTLE (2; a comma list writes the later
ones to extra/), CAP_APPROACH (2), CAP_ACCUM (30), CAP_VIDEO_FPS (60), CAP_STEP (k, overrides the measured
one), CAP_PREROLL (2), CAP_MEASURE (5), CAP_WIDTH (1280), CAP_HEIGHT (720), CAP_CRF (12), CAP_VIDEO_SECONDS (120).
"""
import json
import math
import os
import struct
import subprocess
import sys
import time
import zlib

sys.path.append(os.environ["CAP_SITE"])
import numpy as np
from falcor import *

JOB = os.environ["CAP_JOB"]
OUT = os.path.abspath(os.environ["CAP_OUT"])
SCENE = os.environ["CAP_SCENE"]
W, H = int(os.environ.get("CAP_WIDTH", "1280")), int(os.environ.get("CAP_HEIGHT", "720"))
WARMUP = float(os.environ.get("CAP_WARMUP", "120"))
SETTLE = [float(s) for s in os.environ.get("CAP_SETTLE", "2").split(",")]
APPROACH = float(os.environ.get("CAP_APPROACH", "2"))
ACCUM = float(os.environ.get("CAP_ACCUM", "30"))
VIDEO_FPS = int(os.environ.get("CAP_VIDEO_FPS", "60"))
PREROLL = float(os.environ.get("CAP_PREROLL", "2"))
MEASURE = float(os.environ.get("CAP_MEASURE", "5"))
MARGIN = 5.0  # scene seconds between the end of a warm-up and the first target it moves to

GRAPHS = {
    "ncr": ("scripts/NeuralRadiosity.py", "ToneMapper.dst"),
    "ptdn": ("scripts/OptixDenoiser.py", "ToneMapper.dst"),
    "ptnrd": ("scripts/PathTracerNRD_VK.py", "ToneMapperNRD.dst"),
}
ALGO = JOB.split("_")[0]
GRAPH_SCRIPT, OUTPUT = GRAPHS[ALGO]
os.makedirs(OUT, exist_ok=True)
info = {"job": JOB, "scene": SCENE, "graph": GRAPH_SCRIPT, "output": OUTPUT, "resolution": [W, H]}


def log(msg):
    print("[capture] " + msg, flush=True)


m.loadScene(SCENE)
exec(compile(open(GRAPH_SCRIPT, encoding="utf-8").read(), GRAPH_SCRIPT, "exec"), globals())
graph = m.activeGraph
m.resizeFrameBuffer(W, H)
m.ui = False
if ALGO == "ncr":  # as set by the graph script (NCR_MIRROR_ALBEDO)
    info["enableMirrorAlbedo"] = bool(graph.getPass("NeuralRadiosity").properties["enableMirrorAlbedo"])

animations = list(m.scene.animations)
camera_paths = [a for a in animations if a.name == "CameraPath"]
LOOP = max(a.duration for a in animations) if animations else 0.0
PATH = camera_paths[0].duration if camera_paths else LOOP
if PATH <= 0:
    raise RuntimeError("The scene has no camera animation; use its animated variant.")
VIEWS = [float(v) for v in os.environ["CAP_VIEWS"].split(",")] if os.environ.get("CAP_VIEWS") else [PATH * (k + 0.5) / 5 for k in range(5)]
T0 = math.ceil((WARMUP + MARGIN) / LOOP) * LOOP
info.update({"loop": LOOP, "path": PATH, "views": VIEWS, "T0": T0})


def write_png(path, rgba):
    h, w = rgba.shape[:2]
    raw = b"".join(b"\x00" + rgba[y].tobytes() for y in range(h))
    chunk = lambda tag, data: struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
    with open(path, "wb") as f:
        f.write(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 6, 0, 0, 0)) + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b""))


def grab():
    tex = graph.getOutput(OUTPUT)
    a = tex.to_numpy()  # 8-bit sRGB formats come back as raw bytes
    if a.dtype != np.uint8 or a.size != H * W * 4:
        raise RuntimeError(f"Unexpected output {a.dtype} {a.shape} ({tex.format})")
    a = a.reshape(H, W, 4)
    a = a[..., [2, 1, 0, 3]].copy() if "BGRA" in str(tex.format) else a.copy()  # the default output format is BGRA8UnormSrgb
    a[..., 3] = 255
    return a


def camera_pose():
    c = m.scene.camera
    return {"position": [c.position.x, c.position.y, c.position.z], "target": [c.target.x, c.target.y, c.target.z]}


def run_wall(seconds):
    """Renders frames for `seconds` of wall-clock time; returns the frame count."""
    t0, n = time.perf_counter(), 0
    while time.perf_counter() - t0 < seconds:
        m.renderFrame()
        n += 1
    return n


def realtime_from(t):
    """Puts the clock at `t` (one frame rendered there) and lets it run in real time."""
    m.clock.pause()
    m.clock.framerate = 0
    m.clock.time = t
    m.renderFrame()
    m.clock.play()


def advance_to(target):
    """Real-time motion until the clock reaches `target`; the last frame lands exactly on it and the clock stays paused."""
    m.clock.framerate = 0
    m.clock.play()
    n, dt = 0, 1.0 / 60
    while True:
        now = m.clock.time
        if now + dt >= target:
            m.clock.pause()
            m.clock.time = target
            m.renderFrame()
            return n + 1
        m.renderFrame()
        n += 1
        dt = max(1e-4, m.clock.time - now)


def next_time(view, after):
    """First time >= after at which the camera path is at `view`."""
    return view + math.ceil((after - view) / LOOP) * LOOP


def warmup():
    realtime_from(0.0)
    t0, n = time.perf_counter(), 0
    while time.perf_counter() - t0 < WARMUP:
        m.renderFrame()
        n += 1
    el = time.perf_counter() - t0
    info["warmup"] = {"wall_seconds": round(el, 2), "frames": n, "fps": round(n / el, 1), "scene_time": round(m.clock.time, 3)}
    log(f"warm-up: {n} frames in {el:.1f} s ({n / el:.1f} fps), scene time {m.clock.time:.2f}")
    return n / el


def fixed_step(fps):
    m.clock.pause()
    m.clock.framerate = fps


def record(name, k):
    """Records CAP_VIDEO_SECONDS from T0 (the frame at T0 has just been rendered) with k frames per video frame."""
    step_fps = k * VIDEO_FPS
    fixed_step(step_fps)
    m.clock.play()
    cmd = [os.environ["CAP_FFMPEG"], "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgba", "-s", f"{W}x{H}", "-r", str(VIDEO_FPS), "-i", "-",
           "-vf", "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p,setparams=color_primaries=bt709:color_trc=bt709:colorspace=bt709:range=tv", "-c:v", "libx264", "-preset", "slow", "-crf", os.environ.get("CAP_CRF", "12"),
           "-pix_fmt", "yuv420p", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-movflags", "+faststart", os.path.join(OUT, name)]
    enc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    total = int(round(float(os.environ.get("CAP_VIDEO_SECONDS", "120")) * VIDEO_FPS))
    t0 = time.perf_counter()
    times = []
    enc.stdin.write(grab().tobytes())
    times.append(m.clock.time)
    for i in range(1, total * k):
        m.renderFrame()
        if i % k == 0:
            enc.stdin.write(grab().tobytes())
            times.append(m.clock.time)
    enc.stdin.close()
    if enc.wait() != 0:
        raise RuntimeError("ffmpeg failed")
    expected = [T0 + j / VIDEO_FPS for j in range(total)]
    err = max(abs(a - b) for a, b in zip(times, expected))
    info["video"] = {"file": name, "video_fps": VIDEO_FPS, "frames": total, "seconds": total / VIDEO_FPS, "render_fps": step_fps, "k": k,
                     "start": T0, "max_time_error": err, "wall_seconds": round(time.perf_counter() - t0, 1)}
    log(f"{name}: {total} frames at {VIDEO_FPS} fps, rendered at {step_fps} fps (k = {k}), largest deviation from T0 + j/fps {err:.2e} s")


def choose_k(fps):
    return int(os.environ["CAP_STEP"]) if os.environ.get("CAP_STEP") else max(1, int(round(fps / VIDEO_FPS)))


shots = []
if JOB == "ncr_shots":
    warmup()
    if len(SETTLE) > 1:
        os.makedirs(os.path.join(OUT, "extra"), exist_ok=True)
    for k, v in enumerate(VIEWS, 1):
        target = next_time(v, m.clock.time + (MARGIN if k == 1 else 0.5))
        advance_to(target)
        pose = camera_pose()
        still, files = 0.0, []
        for j, s in enumerate(SETTLE):
            run_wall(s - still)
            still = s
            name = f"ncr_view{k}.png" if j == 0 else os.path.join("extra", f"ncr_view{k}_still{s:g}s.png")
            write_png(os.path.join(OUT, name), grab())
            files.append(name)
        shots.append({"view": k, "path_time": v, "scene_time": target, "camera": pose, "files": files, "settle_seconds": SETTLE})
        log(f"view {k}: path time {v:.2f}, {files}")
elif JOB == "ptdn_shots":
    for k, v in enumerate(VIEWS, 1):
        target = next_time(v, LOOP + APPROACH)
        realtime_from(target - APPROACH)
        advance_to(target)
        pose = camera_pose()
        write_png(os.path.join(OUT, f"ptdn_view{k}_noacc.png"), grab())
        n = run_wall(ACCUM)
        acc_name = f"ptdn_view{k}_acc{ACCUM:g}s.png"
        write_png(os.path.join(OUT, acc_name), grab())
        shots.append({"view": k, "path_time": v, "scene_time": target, "camera": pose, "files": [f"ptdn_view{k}_noacc.png", acc_name],
                      "accumulated_frames": n + 1, "accumulation_seconds": ACCUM})
        log(f"view {k}: path time {v:.2f}, {n + 1} frames accumulated in {ACCUM:g} s")
elif JOB == "ncr_video":
    fps = warmup()
    advance_to(T0)
    record("ncr.mp4", choose_k(fps))
elif JOB == "ptnrd_video":
    realtime_from(T0 - PREROLL - MEASURE - 1.0)
    run_wall(1.0)
    t0, n0 = time.perf_counter(), 0
    while time.perf_counter() - t0 < MEASURE:
        m.renderFrame()
        n0 += 1
    fps = n0 / (time.perf_counter() - t0)
    info["measured_fps"] = round(fps, 1)
    k = choose_k(fps)
    fixed_step(k * VIDEO_FPS)
    m.clock.time = T0 - PREROLL
    m.renderFrame()
    m.clock.play()
    for i in range(int(round(PREROLL * k * VIDEO_FPS)) - 1):
        m.renderFrame()
    m.clock.pause()
    m.clock.time = T0
    m.renderFrame()
    log(f"ptnrd: {fps:.1f} fps in real time, k = {k}, pre-roll {PREROLL:g} s")
    record("ptnrd.mp4", k)
else:
    raise RuntimeError("Unknown CAP_JOB " + JOB)

if shots:
    info["shots"] = shots
with open(os.path.join(OUT, f"{JOB}.json"), "w", encoding="utf-8") as f:
    json.dump(info, f, indent=1)
log("done")
exit()
