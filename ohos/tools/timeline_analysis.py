"""Reads timeline.json files written by the runtime's recorder (ohos/replay/replay_timeline.h: the app's
--timeline, ncr_replay --timeline) and turns them into what the chart shows: per frame the events of the
three lanes on one clock (ms from the frame's start), and over all frames the medians of every pass, NPU
run and CPU activity, and the split of the frame's wall time into GPU/NPU work, CPU-only work and time in
which nothing works.

The GPU's timestamps are mapped onto the host clock per frame: a command buffer cannot start before its
vkQueueSubmit began, nor end after the host saw its fence signalled; the offset is the middle of the window
those bounds leave (its width is reported).

    python ohos/tools/timeline_analysis.py <timeline.json> [more.json ...]     # prints the summary
"""
import json
import statistics
import sys
from collections import defaultdict

# What the CPU does, from the host events; where several cover an instant, the first in this list wins.
# The time no event covers is the runtime's own bookkeeping between the marked steps.
CPU_KINDS = ["wait-gpu", "wait-npu", "present", "submit", "npu-io", "cpu", "record", "app"]
CPU_WAITING = {"wait-gpu", "wait-npu"}

# The phases of the frame, by the GPU pass that opens each (in time order). The bake's program fixes the order.
PHASES = [
    ("gbuffer", "G-buffer 与训练样本", ["GBufferRaster", "GBufferDepth", "FirstSmoothPass"]),
    ("rhs", "RHS 路径：训练目标", ["SampleRHS"]),
    ("lhs", "LHS 批：镜面锥追踪", ["clear counts (lhs)"]),
    ("cluster", "簇复用：屏幕镜面渲染", ["CompactPass"]),
    ("train", "训练一步", ["training inputs and targets (lhs)"]),
    ("infer", "推理窗口", ["grid lookups to tiles (render)"]),
    ("post", "后处理", ["PostFilterPass", "PostFXAAPass"]),
    ("present", "显示与呈现", ["Display: tone mapping to 8 bits"]),
]


def union_length(intervals):
    total, end = 0.0, None
    start = None
    for a, b in sorted(intervals):
        if end is None or a > end:
            if end is not None:
                total += end - start
            start, end = a, b
        else:
            end = max(end, b)
    if end is not None:
        total += end - start
    return total


def merge(intervals):
    out = []
    for a, b in sorted(intervals):
        if out and a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return out


def intersect_length(xs, ys):
    xs, ys = merge(xs), merge(ys)
    i = j = 0
    total = 0.0
    while i < len(xs) and j < len(ys):
        a = max(xs[i][0], ys[j][0])
        b = min(xs[i][1], ys[j][1])
        if b > a:
            total += b - a
        if xs[i][1] < ys[j][1]:
            i += 1
        else:
            j += 1
    return total


def subtract(xs, ys):
    """xs minus ys, both lists of [a, b]."""
    ys = merge(ys)
    out = []
    for a, b in merge(xs):
        cur = a
        for c, d in ys:
            if d <= cur or c >= b:
                continue
            if c > cur:
                out.append([cur, c])
            cur = max(cur, d)
            if cur >= b:
                break
        if cur < b:
            out.append([cur, b])
    return out


def cpu_states(events, wall):
    """Exclusive CPU timeline: list of (a, b, kind, name) covering [0, wall], gaps as 'other'."""
    host = [e for e in events if e["lane"] == "cpu"]
    points = sorted({0.0, wall} | {e["a"] for e in host} | {e["b"] for e in host})
    rank = {k: i for i, k in enumerate(CPU_KINDS)}
    out = []
    for a, b in zip(points, points[1:]):
        if b <= a:
            continue
        mid = (a + b) / 2
        best = None
        for e in host:
            if e["a"] <= mid < e["b"] and (best is None or rank.get(e["kind"], 99) < rank.get(best["kind"], 99)):
                best = e
        kind, name = (best["kind"], best["name"]) if best else ("other", "")
        if out and out[-1][2] == kind and out[-1][3] == name and abs(out[-1][1] - a) < 1e-9:
            out[-1] = (out[-1][0], b, kind, name)
        else:
            out.append((a, b, kind, name))
    return out


def phase_of_segments(segments):
    """Assigns each GPU segment (time order) a phase key by the marker sequence."""
    order = sorted(range(len(segments)), key=lambda i: segments[i]["a"])
    current = PHASES[0][0]
    seen = set()
    for i in order:
        s = segments[i]
        name = s["name"]
        if name.startswith("DiffuseLookup"):
            s["phase"] = "train"   # runs beside the training step's NPU work
            continue
        for key, _, markers in PHASES:
            if key not in seen and name in markers:
                # A phase opens once; markers of earlier phases do not go back.
                if [k for k, _, _ in PHASES].index(key) >= [k for k, _, _ in PHASES].index(current):
                    current = key
                    seen.add(key)
                break
        s["phase"] = current


def load(path):
    d = json.load(open(path, encoding="utf-8"))
    period = d["timestampPeriod"]
    frames = []
    for fr in d["frames"]:
        t0 = fr["t0"]
        wall = (fr["t1"] - t0) / 1e6
        cbs = [c for c in fr["cbs"] if c["ticks"] and all(t > 0 for t in c["ticks"])]
        lo = max((c["submit"][0] - c["ticks"][0] * period for c in cbs), default=0.0)
        hi = min((c["done"] - c["ticks"][-1] * period for c in cbs), default=0.0)
        offset = (lo + hi) / 2 if lo <= hi else hi
        events = []
        for lane, kind, name, a, b in fr["host"]:
            events.append({"lane": "cpu" if lane == 0 else "npu", "kind": kind, "name": name, "a": (a - t0) / 1e6, "b": (b - t0) / 1e6})
        segments = []
        for ci, c in enumerate(cbs):
            ticks = c["ticks"]
            for i, n in enumerate(c["names"]):
                a = (ticks[i] * period + offset - t0) / 1e6
                b = (ticks[i + 1] * period + offset - t0) / 1e6
                segments.append({"lane": "gpu", "kind": "pass", "name": n, "a": a, "b": max(a, b), "cb": ci, "async": c["async"]})
        phase_of_segments(segments)
        events += segments
        frames.append({"index": fr["index"], "wall": wall, "events": events, "window_us": (hi - lo) / 1e3, "aligned": lo <= hi,
                       "overflow": fr["overflow"], "cbs": len(cbs)})
    return d, frames


def frame_metrics(f):
    ev = f["events"]
    wall = f["wall"]
    gpu = [[e["a"], e["b"]] for e in ev if e["lane"] == "gpu"]
    npu = [[e["a"], e["b"]] for e in ev if e["lane"] == "npu"]
    states = cpu_states(ev, wall)
    cpu_work = [[a, b] for a, b, k, _ in states if k not in CPU_WAITING]
    accel = merge(gpu + npu)
    m = {
        "wall": wall,
        "gpu": union_length(gpu),
        "npu": union_length(npu),
        "gpu_npu": intersect_length(gpu, npu),
        "accel": union_length(accel),
        "cpu_work": union_length(cpu_work),
        "cpu_only": union_length(subtract(cpu_work, accel)),
        "cpu_with_accel": intersect_length(cpu_work, accel),
    }
    m["idle"] = wall - m["accel"] - m["cpu_only"]
    by_kind = defaultdict(float)
    for a, b, k, _ in states:
        by_kind[k] += b - a
    m["cpu_kinds"] = dict(by_kind)
    rec = defaultdict(float)
    for e in ev:
        if e["lane"] == "cpu" and e["kind"] == "record":
            rec[e["name"]] += e["b"] - e["a"]
    m["record"] = dict(rec)
    passes, counts = defaultdict(float), defaultdict(int)
    phase_gpu = defaultdict(float)
    for e in ev:
        if e["lane"] == "gpu":
            passes[e["name"]] += e["b"] - e["a"]
            counts[e["name"]] += 1
            phase_gpu[e["phase"]] += e["b"] - e["a"]
    m["passes"], m["pass_counts"], m["phase_gpu"] = dict(passes), dict(counts), dict(phase_gpu)
    npu_items = defaultdict(float)
    for e in ev:
        if e["lane"] == "npu":
            key = e["name"].split(", tile")[0]
            npu_items[key] += e["b"] - e["a"]
    m["npu_items"] = dict(npu_items)
    cpu_named = defaultdict(float)
    for e in ev:
        if e["lane"] == "cpu" and e["kind"] in ("cpu", "present", "app"):
            cpu_named[e["name"]] += e["b"] - e["a"]
    m["cpu_named"] = dict(cpu_named)
    # Host time around each sync: from the submit's start to the GPU's start, and from its end to the wake-up.
    return m


def medians(metrics, key):
    keys = set()
    for m in metrics:
        keys |= set(m[key])
    return {k: statistics.median([m[key].get(k, 0.0) for m in metrics]) for k in keys}


def summary(path):
    d, frames = load(path)
    metrics = [frame_metrics(f) for f in frames]
    med = {k: statistics.median([m[k] for m in metrics]) for k in ("wall", "gpu", "npu", "gpu_npu", "accel", "cpu_work", "cpu_only", "cpu_with_accel", "idle")}
    return d, frames, metrics, med


def main():
    for path in sys.argv[1:]:
        d, frames, metrics, med = summary(path)
        info = d.get("info", {})
        print(f"== {path}: {info.get('scene')} {info.get('variant')} {info.get('size')} on {d['device']}, {len(frames)} frames")
        widths = sorted(f["window_us"] for f in frames)
        print(f"   GPU clock window: median {statistics.median(widths):.0f} us, max {widths[-1]:.0f} us; misaligned frames {sum(1 for f in frames if not f['aligned'])}")
        for k, v in med.items():
            print(f"   {k:16s} {v:8.2f} ms (median)")
        print("   CPU by kind (median ms):", {k: round(v, 2) for k, v in sorted(medians(metrics, 'cpu_kinds').items(), key=lambda kv: -kv[1])})
        print("   GPU by phase:", {k: round(v, 2) for k, v in medians(metrics, 'phase_gpu').items()})
        print("   NPU items:", {k: round(v, 2) for k, v in medians(metrics, 'npu_items').items()})
        print("   recording (median / mean ms):")
        rec_med = medians(metrics, "record")
        for k, v in sorted(rec_med.items(), key=lambda kv: -statistics.mean([m['record'].get(kv[0], 0) for m in metrics]))[:6]:
            print(f"      {k:24s} median {v:6.2f}  mean {statistics.mean([m['record'].get(k, 0) for m in metrics]):6.2f}")
        print("   GPU passes (median ms per frame, count):")
        pm = medians(metrics, "passes")
        for k, v in sorted(pm.items(), key=lambda kv: -kv[1])[:22]:
            print(f"      {v:7.2f}  x{statistics.median([m['pass_counts'].get(k, 0) for m in metrics]):.0f}  {k}")


if __name__ == "__main__":
    main()
