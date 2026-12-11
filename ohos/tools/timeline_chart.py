"""Writes the timeline chart: one self-contained HTML page (Chinese) that shows what the CPU, the GPU and the
NPU do in a frame of the phone runtime, from the timeline.json the recorder wrote (ohos/replay/replay_timeline.h;
the app's --timeline=<first>:<count>, pulled back by deploy.sh --pull-out).

    python ohos/tools/timeline_chart.py <out.html> <timeline.json> [<more timeline.json> ...] [--meta <meta.json>]
                                        [--save-summary <summary.json>]

The first file is the run the page is about; further files add a row each to the comparison at the top.
--meta names a JSON file with what the data cannot say:
    "runs":   {"<file name>": {"label": "...", "role": "now" | "again" | "before" | "beforeAgain" | "pinned"}}
              now = the run of the page, again = a repeat of it, before / beforeAgain = the flow before the
              change recorded in the same session (the page's text compares now with before), pinned = now
              with the GPU's and the memory's frequency pinned
    "prior":  [<summary.json>, ...]   runs saved earlier with --save-summary (their timeline.json is gone or
              not wanted); each file holds a list of summaries with a "label"; they are rows under
              "priorTitle" in the order given, and no text is computed from them
    "what", "change", "governor", "governorAdvice", "conclusion", "cmpNote", "priorTitle", "gpuNote",
    "overlapNote", "waitNote", "cullFixed" (the culling reads a copy of the camera matrix: what that gave): sentences,
    "method": [bullets]
--save-summary writes the runs' figures without the per-frame data, for a later page's "prior".
The page before this layout of the comparison (2026-12-10 morning) and its tools: ohos/_build/timeline_chart.
The analysis is timeline_analysis.py; the page draws itself from the data embedded in it.
"""
import json
import os
import statistics as st
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import timeline_analysis as ta  # noqa: E402

# Short Chinese titles for a GPU command buffer, by the first rule whose pass it holds.
CB_TITLES = [
    ("SampleRHS", "G-buffer、训练样本、RHS 路径"),
    ("FirstSmoothPass", "G-buffer（逐像素光线）"),
    ("RandomSmooth", "训练样本随机游走"),
    ("ConeTrace", "LHS 批、锥追踪、渲染批压缩"),
    ("ConeTraceScreen", "簇复用：屏幕镜面"),
    ("training inputs and targets", "训练输入与目标"),
    ("DiffuseLookup", "DiffuseLookup：粗糙像素查表"),
    ("grid gradients", "网格梯度与网格 Adam"),
    ("grid lookups to tiles (rhs)", "RHS 推理输入（本配置 0 行）"),
    ("PostFilterPass", "写回、Resolve、后处理"),
    ("grid lookups to tiles (render)", "推理输入：网格编码"),
    ("CompactPass", "写回、Resolve、窗口 2 准备"),
    ("Display", "色调映射、拷贝到交换链"),
    ("TLAS", "TLAS 重建"),
]
# CPU work that gets its own step in the flowchart (record times of these passes, the named host work).
CPU_STEP_RECORDS = {"ConeTraceScreen": "录制簇复用 pass：驱动卡顿",
                    "GBufferRaster": "录制 G-buffer 的绘制命令",
                    "ClusterSpatialReuse": "录制窗口 2：驱动卡顿"}
CPU_STEP_NAMES = {"MLP optimizer: Adam + EMA, weights to the NPU": "MLP Adam + EMA（CPU）",
                  "vkAcquireNextImageKHR": "取交换链图像",
                  "vkQueuePresentKHR": "vkQueuePresentKHR",
                  "scene update (track sample, TLAS)": "场景更新（动画、TLAS）"}


def cb_title(names):
    joined = " | ".join(names)
    # Groups that the runtime's setting fewerSubmits hands to the GPU in one submit.
    if "SampleRHS" in names and "ConeTrace" in names:
        return "G-buffer、RHS 路径、LHS 批"
    if "ConeTraceScreen" in names and any(n.startswith("training inputs") for n in names):
        return "簇复用、训练输入与目标"
    if "ConeTraceScreen" in names and any(n.startswith("DiffuseLookup") for n in names):
        return "簇复用、粗糙像素查表"
    for key, title in CB_TITLES:
        if key == "ConeTrace":
            if any(n == "ConeTrace" for n in names):
                return title
            continue
        if key in joined:
            return title
    return names[0]


def frame_steps(f, record_keys):
    """The frame as a sequence of steps: GPU command buffers, NPU run groups, CPU work; overlapping items of
    different units form one parallel step."""
    ev = f["events"]
    items = []
    cbs = {}
    for e in ev:
        if e["lane"] == "gpu":
            c = cbs.setdefault(e["cb"], {"lane": "gpu", "a": e["a"], "b": e["b"], "names": [], "parts": [], "async": e["async"]})
            c["a"], c["b"] = min(c["a"], e["a"]), max(c["b"], e["b"])
            c["names"].append(e["name"])
            c["parts"].append((e["name"], e["b"] - e["a"]))
    for c in cbs.values():
        c["title"] = cb_title(c["names"])
        c["key"] = "gpu:" + c["title"]
        items.append(c)
    npu = sorted([e for e in ev if e["lane"] == "npu"], key=lambda e: e["a"])
    group = None
    for e in npu:
        kind = "train" if e["kind"] == "npu-train" else "infer"
        if group and group["kind"] == kind and e["a"] - group["b"] < 1.0:
            group["b"] = e["b"]
            group["tiles"] += 1
            group["busy"] += e["b"] - e["a"]
        else:
            tag = e["name"].split("(")[1].split(")")[0] if "(" in e["name"] else ""
            group = {"lane": "npu", "kind": kind, "a": e["a"], "b": e["b"], "tiles": 1, "busy": e["b"] - e["a"],
                     "net": e["name"].split(" ")[0], "batch": "" if tag == "forward + backward" else tag}
            items.append(group)
    for g in [i for i in items if i["lane"] == "npu"]:
        what = "训练（前向 + 反向）" if g["kind"] == "train" else "推理"
        g["title"] = f"{g['net']} {what}"
        g["key"] = f"npu:{g['net']}:{g['kind']}"
    for e in ev:
        if e["lane"] != "cpu":
            continue
        if e["kind"] == "record" and e["name"] in record_keys:
            items.append({"lane": "cpu", "a": e["a"], "b": e["b"], "title": CPU_STEP_RECORDS[e["name"]], "key": "cpu:rec:" + e["name"], "stall": e["name"] != "GBufferRaster"})
        elif e["kind"] in ("cpu", "present") and e["name"] in CPU_STEP_NAMES:
            items.append({"lane": "cpu", "a": e["a"], "b": e["b"], "title": CPU_STEP_NAMES[e["name"]], "key": "cpu:" + e["name"]})
    items.sort(key=lambda i: i["a"])
    # Several items of one kind in a frame (the encode and the inference of each NPU tile) are numbered.
    seen, total = {}, {}
    for it in items:
        total[it["key"]] = total.get(it["key"], 0) + 1
    for it in items:
        if total[it["key"]] > 1:
            seen[it["key"]] = seen.get(it["key"], 0) + 1
            it["title"] += f"（{seen[it['key']]} / {total[it['key']]}）"
    steps = []
    for it in items:
        last = steps[-1] if steps else None
        if last and any(o["lane"] != it["lane"] and it["a"] < o["b"] - 0.05 for o in last["items"]) and all(o["lane"] != it["lane"] for o in last["items"]):
            last["items"].append(it)
        else:
            steps.append({"items": [it]})
    return steps


def compact_events(f):
    """The events a timeline drawing needs: GPU passes, NPU runs and the CPU's exclusive states."""
    out = []
    for e in f["events"]:
        if e["lane"] == "gpu":
            out.append(["g", "pass", e["name"], round(e["a"], 3), round(e["b"], 3), e.get("phase", "")])
        elif e["lane"] == "npu":
            out.append(["n", e["kind"], e["name"], round(e["a"], 3), round(e["b"], 3), ""])
    for a, b, kind, name in ta.cpu_states(f["events"], f["wall"]):
        out.append(["c", kind, name, round(a, 3), round(b, 3), ""])
    return out


def build(path):
    d, frames, metrics, med = ta.summary(path)
    n = len(frames)
    mean = lambda key: st.mean(m[key] for m in metrics)
    walls = sorted(m["wall"] for m in metrics)
    rec_mean = {k: st.mean(m["record"].get(k, 0.0) for m in metrics) for k in set().union(*[m["record"] for m in metrics])}
    record_keys = {k for k in CPU_STEP_RECORDS if rec_mean.get(k, 0.0) > 1.0}

    # Steps of every frame; averaged where the frames have the same sequence.
    seqs = [frame_steps(f, record_keys) for f in frames]
    sig = lambda s: tuple(tuple(i["key"] for i in step["items"]) for step in s)
    sigs = [sig(s) for s in seqs]
    common = max(set(sigs), key=sigs.count)
    same = [s for s, g in zip(seqs, sigs) if g == common]
    steps = []
    for si, step in enumerate(same[0]):
        out = []
        for ii, it in enumerate(step["items"]):
            vals = [s[si]["items"][ii] for s in same]
            o = {"lane": it["lane"], "title": it["title"], "ms": st.mean(v["b"] - v["a"] for v in vals),
                 "max": max(v["b"] - v["a"] for v in vals), "min": min(v["b"] - v["a"] for v in vals)}
            if it["lane"] == "gpu":
                parts = {}
                for v in vals:
                    for name, ms in v["parts"]:
                        parts[name] = parts.get(name, 0.0) + ms / len(vals)
                o["parts"] = sorted(([k, round(x, 3)] for k, x in parts.items()), key=lambda kv: -kv[1])
                o["async"] = it["async"]
            if it["lane"] == "npu":
                o["tiles"] = it["tiles"]
                o["busy"] = st.mean(v["busy"] for v in vals)
                o["batch"] = it["batch"]
            if it["lane"] == "cpu":
                o["stall"] = it.get("stall", False)
                o["often"] = sum(1 for v in vals if v["b"] - v["a"] > 5.0)
            out.append(o)
        # CPU work too short to matter in the flowchart (the same record that stalls in another place of the frame).
        out = [o for o in out if not (o["lane"] == "cpu" and o["ms"] < 0.3)]
        if out:
            steps.append(out)
    # The waits of a frame: the times the host sat in a fence wait for the GPU (a group that had finished
    # before the host asked takes no time and is no wait). What a wait costs beyond the GPU's work is its
    # length less the time the GPU was busy in it: launch and wake-up latency.
    raw = d["frames"]
    lat, calls, waits, submits = [], [], [], []
    for fr, f in zip(raw, frames):
        gpu = [[e["a"], e["b"]] for e in f["events"] if e["lane"] == "gpu"]
        # Fence waits that follow each other at once are one wait (the host closes the groups in submit order).
        ws = []
        for e in sorted((e for e in f["events"] if e["lane"] == "cpu" and e["kind"] == "wait-gpu"), key=lambda e: e["a"]):
            if ws and e["a"] - ws[-1][1] < 0.1:
                ws[-1][1] = e["b"]
            else:
                ws.append([e["a"], e["b"]])
        ws = [w for w in ws if w[1] - w[0] >= 0.1]
        waits.append(len(ws))
        lat += [(b - a) - ta.intersect_length([[a, b]], gpu) for a, b in ws]
        cbs = [c for c in fr["cbs"] if c["ticks"]]
        submits.append(len(cbs))
        calls += [(c["submit"][1] - c["submit"][0]) / 1e6 for c in cbs]
    syncs = st.median(waits)
    unwaited = st.median(submits) - syncs

    # Frames to draw: the median one, the fastest, the slowest, and the median one of those without a stall.
    by_wall = sorted(range(n), key=lambda i: metrics[i]["wall"])
    pick = {"median": by_wall[n // 2], "fast": by_wall[0], "slow": by_wall[-1]}
    calm = [i for i in by_wall if metrics[i]["record"].get("ConeTraceScreen", 0.0) < 5.0]
    if calm:
        pick["calm"] = calm[len(calm) // 2]
    shown = {k: {"index": frames[i]["index"], "wall": round(frames[i]["wall"], 2), "events": compact_events(frames[i])} for k, i in pick.items()}

    per_frame = []
    for f, m in zip(frames, metrics):
        rec = [[e["a"], e["b"]] for e in f["events"] if e["lane"] == "cpu" and e["kind"] == "record"]
        accel = [[e["a"], e["b"]] for e in f["events"] if e["lane"] in ("gpu", "npu")]
        rec_only = ta.union_length(ta.subtract(rec, accel))
        per_frame.append({"i": f["index"], "wall": round(m["wall"], 2), "gpuOnly": round(m["gpu"] - m["gpu_npu"], 2), "both": round(m["gpu_npu"], 2),
                          "npuOnly": round(m["npu"] - m["gpu_npu"], 2), "cpuRec": round(rec_only, 2), "cpuOther": round(m["cpu_only"] - rec_only, 2),
                          "idle": round(m["idle"], 2)})

    # The table's lookup goes by one name, in a command buffer of its own or in the cluster passes' (the
    # runtime's trainBesideCluster): the page compares it across recordings.
    lookup = "DiffuseLookup (beside the networks)"
    for m in metrics:
        for key in ("passes", "pass_counts"):
            if "DiffuseLookup" in m[key]:
                m[key][lookup] = m[key].get(lookup, 0) + m[key].pop("DiffuseLookup")
    passes = {k: st.mean(m["passes"].get(k, 0.0) for m in metrics) for k in set().union(*[m["passes"] for m in metrics])}
    counts = {k: st.median([m["pass_counts"].get(k, 0) for m in metrics]) for k in passes}
    phase_of = {}
    for f in frames[:1]:
        for e in f["events"]:
            if e["lane"] == "gpu":
                phase_of.setdefault(e["name"], e["phase"])
    npu_items = {k: st.mean(m["npu_items"].get(k, 0.0) for m in metrics) for k in set().union(*[m["npu_items"] for m in metrics])}
    npu_runs = {}
    for f in frames:
        for e in f["events"]:
            if e["lane"] == "npu":
                key = e["name"].split(", tile")[0]
                npu_runs.setdefault(key, []).append(e["b"] - e["a"])
    cpu_kinds = {k: st.mean(m["cpu_kinds"].get(k, 0.0) for m in metrics) for k in set().union(*[m["cpu_kinds"] for m in metrics])}
    cpu_named = {k: st.mean(m["cpu_named"].get(k, 0.0) for m in metrics) for k in set().union(*[m["cpu_named"] for m in metrics])}

    info = d.get("info", {})
    return {
        "file": os.path.basename(path),
        "device": d["device"],
        "period": d["timestampPeriod"],
        "info": info,
        "frames": n,
        "first": frames[0]["index"],
        "windowUs": round(st.median(f["window_us"] for f in frames), 1),
        "wall": {"mean": round(mean("wall"), 2), "median": round(st.median(walls), 2), "p10": round(walls[int(0.1 * (n - 1))], 2),
                 "p90": round(walls[int(0.9 * (n - 1))], 2), "min": round(walls[0], 2), "max": round(walls[-1], 2)},
        "split": {k: round(mean(k), 2) for k in ("gpu", "npu", "gpu_npu", "accel", "cpu_only", "idle", "cpu_work")},
        "stall": {"frames": sum(1 for m in metrics if m["record"].get("ConeTraceScreen", 0.0) > 5.0),
                  "mean": round(rec_mean.get("ConeTraceScreen", 0.0), 2),
                  "whenPresent": round(st.mean([m["record"]["ConeTraceScreen"] for m in metrics if m["record"].get("ConeTraceScreen", 0.0) > 5.0] or [0.0]), 2),
                  "max": round(max(m["record"].get("ConeTraceScreen", 0.0) for m in metrics), 2)},
        "record": {k: round(v, 3) for k, v in sorted(rec_mean.items(), key=lambda kv: -kv[1])},
        "sync": {"perFrame": syncs, "latency": round(st.mean(lat), 3), "call": round(st.mean(calls), 3), "unwaited": unwaited},
        "passes": sorted([[k, round(v, 3), counts[k], phase_of.get(k, "")] for k, v in passes.items()], key=lambda r: -r[1]),
        "npu": sorted([[k, round(v, 3), round(st.mean(npu_runs[k]), 3), round(len(npu_runs[k]) / n, 2)] for k, v in npu_items.items()], key=lambda r: -r[1]),
        "cpuKinds": {k: round(v, 3) for k, v in cpu_kinds.items()},
        "cpuNamed": {k: round(v, 3) for k, v in cpu_named.items()},
        "steps": steps,
        "stepsFrames": len(same),
        "shown": shown,
        "perFrame": per_frame,
        "phases": [[k, t] for k, t, _ in ta.PHASES],
    }


def main():
    if len(sys.argv) < 3:
        print(__doc__)
        sys.exit(2)
    args, opts = [], {}
    it = iter(sys.argv[1:])
    for a in it:
        if a in ("--meta", "--save-summary"):
            opts[a] = next(it)
        else:
            args.append(a)
    out = args[0]
    runs = [build(p) for p in args[1:]]
    meta = json.load(open(opts["--meta"], encoding="utf-8")) if "--meta" in opts else {}
    for r in runs:
        r.update(meta.get("runs", {}).get(r["file"], {}))
    for r in runs[1:]:   # only the first run is drawn; the others are rows of the comparison
        for k in ("shown", "perFrame", "steps"):
            r.pop(k, None)
    prior = []
    for p in meta.get("prior", []):
        prior += json.load(open(os.path.join(os.path.dirname(os.path.abspath(opts["--meta"])), p), encoding="utf-8"))
    meta = {k: v for k, v in meta.items() if k != "runs"}
    meta["prior"] = prior
    if "--save-summary" in opts:
        light = [{k: v for k, v in r.items() if k not in ("shown", "perFrame", "steps")} for r in runs]
        with open(opts["--save-summary"], "w", encoding="utf-8", newline="\n") as f:
            json.dump(light, f, ensure_ascii=False, indent=1)
    template = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "timeline_chart.html"), encoding="utf-8").read()
    dump = lambda o: json.dumps(o, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    assert template.count("/*DATA*/null") == 1 and template.count("/*META*/null") == 1
    page = template.replace("/*DATA*/null", dump(runs)).replace("/*META*/null", dump(meta))
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        f.write(page)
    print(f"wrote {out} ({len(page) / 1024:.0f} KB) from {len(runs)} run(s)")


if __name__ == "__main__":
    main()
