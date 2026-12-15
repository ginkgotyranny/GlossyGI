"""Writes the timeline chart: one self-contained HTML page (Chinese) that shows what the CPU, the GPU and the
NPU do in a frame of the phone runtime, from the timeline.json the recorder wrote (ohos/replay/replay_timeline.h;
the app's --timeline=<first>:<count>, pulled back by deploy.sh --pull-out).

    python ohos/tools/timeline_chart.py <out.html> <timeline.json> [<more timeline.json> ...] [--meta <meta.json>]
                                        [--save-summary <summary.json>]

The first file is the run the page is about; further files add a row each to the comparison at the top.
--meta names a JSON file with what the data cannot say:
    "runs":   {"<file name>": {"label": "...", "role": "now" | "again" | "before" | "beforeAgain" | "pinned"
              | "phone" | "phoneAgain" | "phonePinned" | "phoneOff" | "phoneOffAgain" | "off" | "offAgain"}}
              now = the run of the page, again = a repeat of it, before / beforeAgain = the flow before the
              change recorded in the same session (the page's text compares now with before), pinned = now
              with the GPU's and the memory's frequency pinned; phone... = the same flow on another phone: with
              a "phone" run the page's text compares now with it, and the pass tables and the flowchart's hover
              text give both; off... = the flow without the frame overlap, rows only
    "phones": {"now": "...", "other": "..."}   the two phones' names, with a "phone" run
    "moves":  [{"label": "...", "moving": "<file>", "still": "<file>", "movingAgain": ..., "stillAgain": ...,
              "change": "<file>"}, ...]   the same view with the camera moving and still, one entry per view (files
              next to the meta file): the section with the flowchart of a moving camera, the still camera's times
              beside it; "change" is a run in which the camera starts and stops, for the chart of its frames
              "main": true marks the view of the page's own run: its moving times are a column of the main flowchart
    "prior":  [<summary.json>, ...]   runs saved earlier with --save-summary (their timeline.json is gone or
              not wanted); each file holds a list of summaries with a "label"; they are rows under
              "priorTitle" in the order given, and no text is computed from them
    "what", "change", "governor", "governorAdvice", "conclusion", "cmpNote", "priorTitle", "gpuNote",
    "overlapNote", "waitNote", "cullFixed" (the culling reads a copy of the camera matrix: what that gave),
    "moveSpeed", "moveNote", "moveFix" (the section on the moving camera): sentences,
    "moveFind": {"v", "t", "g", "p", "s"}   an item for the list of what is left to gain, measured apart
    "method": [bullets]
--save-summary writes the runs' figures without the per-frame data, for a later page's "prior".
The flowchart is one frame by the runtime's count: every GPU pass of that frame with its own time, also those
that ran before its loop iteration began (its first passes, earlyNextFrame) or after it ended (its last
passes, frameOverlap), its NPU runs and its named CPU work, and, as context, what other frames had on the GPU
and the NPU while it ran. Where the GPU has nothing to do for 1 ms or more after a submit, the flowchart says
so under it. The other parts of the page are by loop iteration.
The page before this layout of the comparison (2026-12-10 morning) and its tools: ohos/_build/timeline_chart.
The analysis is timeline_analysis.py; the page draws itself from the data embedded in it.
"""
import bisect
import json
import os
import re
import statistics as st
import sys
from collections import Counter, defaultdict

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
# Passes the runtime runs beside the NPU's training (trainBesideCluster) that are not part of it: their phase in
# the table of passes. The brackets over the timeline go by when a pass runs.
BESIDE_TRAINING = {"ClusterReproject": "cluster", "clear ray-budget counters": "cluster", "ConeTraceScreen": "cluster",
                   "MirrorAlbedoHalf": "cluster", "ClusterSpatialReuse": "cluster", "DiffuseLookup (beside the networks)": "粗糙像素查表"}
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


def pass_parts(segs):
    """The passes of one command buffer in order, (label, ms). A name that comes twice in it (CompactBatch of
    the RHS and of the LHS batch) gets the batch of the passes before it."""
    names = [g["name"] for g in segs]
    twice = {n for n in names if names.count(n) > 1}
    out, batch = [], ""
    for g in segs:
        m = re.search(r"\((render|rhs|lhs)\b", g["name"])
        if m:
            batch = m.group(1)
        label = f"{g['name']} ({batch})" if g["name"] in twice and batch else g["name"]
        out.append((label, (g["t1"] - g["t"]) / 1e6))
    return out


def number_items(items):
    """Items in time order; several of one kind (the encode of each NPU tile) get a number, and so every item
    of a frame a key of its own."""
    items.sort(key=lambda i: i["a"])
    seen, total = {}, {}
    for it in items:
        total[it["key"]] = total.get(it["key"], 0) + 1
    for it in items:
        if total[it["key"]] > 1:
            seen[it["key"]] = seen.get(it["key"], 0) + 1
            it["title"] += f"（{seen[it['key']]} / {total[it['key']]}）"
            it["key"] += f"#{seen[it['key']]}"
    return items


def make_steps(items):
    """Items in time order as a sequence of steps, lists of items. An item joins the step before it if it starts
    while an item of another unit there still runs; a second item of a unit only if it has also ended by then
    (two inference runs, one after the other, beside the next frame's first passes)."""
    steps = []
    for it in sorted(items, key=lambda i: i["a"]):
        step = steps[-1] if steps else []
        until = max((o["b"] for o in step if o["lane"] != it["lane"]), default=it["a"])
        first = all(o["lane"] != it["lane"] for o in step)
        if it["a"] < until - 0.05 and (first or it["b"] <= until + 0.05):
            step.append(it)
        else:
            steps.append([it])
    return steps


def average_item(vals):
    """One item of the flowchart from the same item of several frames."""
    it = vals[0]
    o = {"lane": it["lane"], "title": it["title"], "rel": it["rel"], "a": st.mean(v["a"] for v in vals), "b": st.mean(v["b"] for v in vals),
         "ms": st.mean(v["b"] - v["a"] for v in vals), "max": max(v["b"] - v["a"] for v in vals), "min": min(v["b"] - v["a"] for v in vals)}
    if it["lane"] == "gpu":
        # Each pass by its label and its occurrence in the command buffer, in the order it runs.
        order, times = [], defaultdict(list)
        for v in vals:
            occurrence = Counter()
            for label, t in v["parts"]:
                key = (label, occurrence[label])
                occurrence[label] += 1
                if key not in times:
                    order.append(key)
                times[key].append(t)
        o["passes"] = [[k[0], round(sum(times[k]) / len(vals), 3), round(min(times[k]), 3), round(max(times[k]), 3)] for k in order]
        o["parts"] = [[p[0], p[1]] for p in o["passes"]]
        o["async"] = it["async"]
        o["idle"] = round(st.mean(v["idle"] for v in vals), 3)
    if it["lane"] == "npu":
        o["tiles"] = it["tiles"]
        o["busy"] = st.mean(v["busy"] for v in vals)
        o["batch"] = it["batch"]
    if it["lane"] == "cpu":
        o["stall"] = it.get("stall", False)
        o["often"] = sum(1 for v in vals if v["b"] - v["a"] > 5.0)
    return o


def logical_flows(d, record_keys):
    """One flow per frame of the recording whose neighbours were recorded too: the frame's work by the
    runtime's count (the command buffers' and windows' "owner"), wherever on the clock it ran, as items.
    GPU items are command buffers with their passes, whole; NPU items are runs of one kind; CPU items the
    named host work and the records that take long. Other frames' GPU and NPU work that runs while this
    frame's GPU work does is added as context (rel -1: the frame before, +1: the next one). Times in ms
    from the frame's first GPU pass."""
    raw, owners = d["frames"], d["owners"]
    # A record of a pass belongs to the frame whose command buffer the pass ends up in: the first submit
    # after the record that holds a pass of that name.
    subs = sorted((c["submit"][0], c["names"], c.get("owner", owners[i])) for i, fr in enumerate(raw) for c in fr["cbs"])
    times = [x[0] for x in subs]

    def record_owner(name, end, fallback):
        for k in range(bisect.bisect_left(times, end), len(subs)):
            if name in subs[k][1]:
                return subs[k][2]
        return fallback

    host = []
    for i, fr in enumerate(raw):
        for lane, kind, name, a, b in fr["host"]:
            owner = owners[i]
            if lane != 0:
                host.append({"owner": owner, "lane": "npu", "kind": kind, "name": name, "t": a, "t1": b})
            elif kind == "record" and name in record_keys:
                host.append({"owner": record_owner(name, b, owner), "lane": "cpu", "kind": kind, "name": name, "t": a, "t1": b})
            elif kind in ("cpu", "present") and name in CPU_STEP_NAMES:
                host.append({"owner": owner, "lane": "cpu", "kind": kind, "name": name, "t": a, "t1": b})
    by_cb = defaultdict(list)
    for g in d["segments"]:
        by_cb[g["cb"]].append(g)
    cbs = []
    for segs in by_cb.values():
        segs.sort(key=lambda g: g["t"])
        cbs.append({"owner": segs[0]["owner"], "t": segs[0]["t"], "t1": max(g["t1"] for g in segs), "segs": segs, "async": segs[0]["async"]})

    # How long the GPU has nothing to do after a command buffer, whichever frame the next one belongs to.
    cbs.sort(key=lambda c: c["t"])
    for c, following in zip(cbs, cbs[1:]):
        c["idle"] = max(0.0, (following["t"] - c["t1"]) / 1e6)
    # A tile of the inference that has an encode submit of its own (the runtime's encodePerTile) is a run of its
    # own in the flow, also where it follows the tile before at once: something else runs beside each.
    encodes = Counter(c["owner"] for c in cbs if cb_title([g["name"] for g in c["segs"]]) == "推理输入：网格编码")

    suffix = {-1: "（上一帧的）", 1: "（下一帧的）"}
    flows = []
    for i in range(1, len(raw) - 1):
        frame = owners[i]
        mine = [c for c in cbs if c["owner"] == frame]
        if not mine:
            continue
        t0, t1 = min(c["t"] for c in mine), max(c["t1"] for c in mine)

        def ms(t):
            return (t - t0) / 1e6

        def rel_of(owner):
            return max(-1, min(1, owner - frame))

        def beside(a, b):
            # Another frame's work counts when half of it, or 2 ms of it, ran while this frame's GPU work did:
            # less is an overlap at the edge of the two, where the end of a run varies from frame to frame.
            overlap = min(b, t1) - max(a, t0)
            return overlap >= 0.2e6 and overlap >= min(0.5 * (b - a), 2e6)

        items = []
        for c in cbs:
            rel = 0 if c["owner"] == frame else rel_of(c["owner"])
            if rel and not beside(c["t"], c["t1"]):
                continue
            names = [g["name"] for g in c["segs"]]
            title = cb_title(names) + suffix.get(rel, "")
            items.append({"lane": "gpu", "a": ms(c["t"]), "b": ms(c["t1"]), "names": names, "parts": pass_parts(c["segs"]),
                          "async": c["async"], "idle": c.get("idle", 0.0), "rel": rel, "title": title, "key": "gpu:" + title})
        group = None
        npu = sorted((h for h in host if h["lane"] == "npu" and (h["owner"] == frame or beside(h["t"], h["t1"]))), key=lambda h: h["t"])
        for h in npu:
            kind = "train" if h["kind"] == "npu-train" else "infer"
            tile = re.search(r"tile (\d+) of (\d+)", h["name"])
            own_encode = kind == "infer" and encodes[h["owner"]] > 1
            if group and group["owner"] == h["owner"] and group["kind"] == kind and not own_encode and ms(h["t"]) - group["b"] < 1.0:
                group["b"] = ms(h["t1"])
                group["busy"] += (h["t1"] - h["t"]) / 1e6
                group["last"] = tile
                group["tiles"] += 1
                continue
            tag = h["name"].split("(")[1].split(")")[0] if "(" in h["name"] else ""
            group = {"lane": "npu", "kind": kind, "owner": h["owner"], "a": ms(h["t"]), "b": ms(h["t1"]), "tiles": 1, "first": tile, "last": tile,
                     "busy": (h["t1"] - h["t"]) / 1e6, "net": h["name"].split(" ")[0], "batch": tag, "rel": rel_of(h["owner"])}
            items.append(group)
        for g in [it for it in items if it["lane"] == "npu"]:
            what = "训练（前向 + 反向）" if g["kind"] == "train" else "推理"
            of = int(g["first"].group(2)) if g["first"] else g["tiles"]
            if g["kind"] == "infer" and of > 1:
                lo, hi = int(g["first"].group(1)), int(g["last"].group(1))
                what += f"（{lo} / {of}）" if lo == hi else f"（{lo}–{hi} / {of}）"
            g["title"] = f"{g['net']} {what}" + suffix.get(g["rel"], "")
            g["key"] = "npu:" + g["title"]
            del g["first"], g["last"]
        for h in host:
            if h["lane"] != "cpu" or h["owner"] != frame:
                continue
            if h["kind"] == "record":
                items.append({"lane": "cpu", "a": ms(h["t"]), "b": ms(h["t1"]), "title": CPU_STEP_RECORDS[h["name"]], "key": "cpu:rec:" + h["name"],
                              "stall": h["name"] != "GBufferRaster", "rel": 0})
            else:
                items.append({"lane": "cpu", "a": ms(h["t"]), "b": ms(h["t1"]), "title": CPU_STEP_NAMES[h["name"]], "key": "cpu:" + h["name"], "rel": 0})
        flows.append(number_items(items))
    return flows


def compact_events(f):
    """The events a timeline drawing needs: GPU passes, NPU runs and the CPU's exclusive states."""
    out = []
    for e in f["events"]:
        if e["lane"] == "gpu":
            out.append(["g", "pass", e["name"], round(e["a"], 3), round(e["b"], 3), e.get("phase", ""), e.get("rel", 0)])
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

    # The NPU's time with the GPU idle beside it, by what the NPU runs: training or inference.
    npu_alone = {"train": [], "infer": []}
    for f in frames:
        gpu = [[e["a"], e["b"]] for e in f["events"] if e["lane"] == "gpu"]
        alone = {"train": 0.0, "infer": 0.0}
        for e in f["events"]:
            if e["lane"] == "npu":
                alone["train" if e["kind"] == "npu-train" else "infer"] += (e["b"] - e["a"]) - ta.intersect_length([[e["a"], e["b"]]], gpu)
        for k in npu_alone:
            npu_alone[k].append(alone[k])
    # The flowchart: one frame, averaged over the frames that hold the same work (nearly all; the number of NPU
    # tiles can differ): every item's mean place on the clock and length, and the steps those make. Another
    # frame's work is in it if more than half of the frames have it beside them.
    flows = logical_flows(d, record_keys)
    own = [frozenset(it["key"] for it in items if not it["rel"]) for items in flows]
    common = Counter(own).most_common(1)[0][0]
    same = [items for items, keys in zip(flows, own) if keys == common]
    by_key = defaultdict(list)
    for items in same:
        for it in items:
            by_key[it["key"]].append(it)
    averaged = [average_item(vals) for vals in by_key.values() if 2 * len(vals) > len(same)]
    # CPU work too short to matter in the flowchart (the same record that stalls in another place of the frame).
    averaged = [o for o in averaged if not (o["lane"] == "cpu" and o["ms"] < 0.3)]
    steps = make_steps(averaged)
    for o in averaged:
        del o["a"], o["b"]
    # The frame's own items and passes over all the frames, whatever the order of their steps: for setting the
    # runs side by side.
    item_ms, item_idle, pass_ms = defaultdict(list), defaultdict(list), defaultdict(list)
    for items in flows:
        for it in (it for it in items if not it["rel"]):
            item_ms[(it["lane"], it["title"])].append(it["b"] - it["a"])
            if it["lane"] == "gpu":
                item_idle[(it["lane"], it["title"])].append(it["idle"])
                occurrence = Counter()
                for label, t in it["parts"]:
                    pass_ms[(it["title"], label, occurrence[label])].append(t)
                    occurrence[label] += 1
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

    # Whether the camera moved in a frame: the runtime says it where the frame's scene update ran, which with
    # earlyNextFrame is the loop iteration before ("nextViewChanged").
    moved, coming = [], None
    for fr in raw:
        values = fr.get("values", {})
        moved.append(values.get("viewChanged", coming))
        coming = values.get("nextViewChanged")
    glossy = [fr["values"]["glossyPixels"] for fr in raw if "glossyPixels" in fr.get("values", {})]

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
    phase_of = dict(BESIDE_TRAINING)
    for f in frames:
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
        "clock": d["clock"],
        "wall": {"mean": round(mean("wall"), 2), "median": round(st.median(walls), 2), "p10": round(walls[int(0.1 * (n - 1))], 2),
                 "p90": round(walls[int(0.9 * (n - 1))], 2), "min": round(walls[0], 2), "max": round(walls[-1], 2)},
        "split": {k: round(mean(k), 2) for k in ("gpu", "npu", "gpu_npu", "accel", "cpu_only", "idle", "cpu_work")},
        "npuAlone": {k: round(st.mean(v), 2) for k, v in npu_alone.items()},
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
        "flowFrames": len(flows),
        # The frame's own passes in order, [submit, pass, ms], and its items on every unit, [unit, title, ms, how
        # long the GPU then has nothing to do].
        "flowPasses": [[k[0], k[1], round(st.mean(v), 3)] for k, v in pass_ms.items()],
        "flowItems": [[k[0], k[1], round(st.mean(v), 3), round(st.mean(item_idle.get(k) or [0.0]), 3)] for k, v in item_ms.items()],
        "shown": shown,
        "perFrame": per_frame,
        "glossy": {"mean": round(st.mean(glossy)), "min": round(min(glossy)), "max": round(max(glossy))} if glossy else None,
        # [frame, wall ms, ClusterSpatialReuse ms, ConeTraceScreen ms, the camera moved, GPU busy ms]
        "series": [[f["index"], round(m["wall"], 2), round(m["passes"].get("ClusterSpatialReuse", 0.0), 2), round(m["passes"].get("ConeTraceScreen", 0.0), 2), 1 if v else 0,
                    round(m["gpu"], 2)] for f, m, v in zip(frames, metrics, moved)],
        "phases": [[k, t] for k, t, _ in ta.PHASES],
    }


def after_stop(series):
    """The frames after the camera's last move that are still slow (until five in a row are within 15% of the
    frames before the move), as one state: {"frames", "seconds", "wall", "reuse", "cone", "gpu"}; None without a move."""
    moves = [i for i, f in enumerate(series) if f[4]]
    if not moves or moves[0] == 0 or moves[-1] + 5 >= len(series):
        return None
    usual = st.median(f[1] for f in series[:moves[0]])
    after = series[moves[-1] + 1:]
    k = next((i for i in range(len(after) - 4) if all(f[1] < 1.15 * usual for f in after[i:i + 5])), len(after))
    slow = after[:k]
    if not slow:
        return None
    return {"first": series[moves[0]][0], "last": series[moves[-1]][0], "frames": k, "seconds": round(sum(f[1] for f in slow) / 1000, 2),
            "wall": round(st.median(f[1] for f in slow), 2), "reuse": round(st.mean(f[2] for f in slow), 2), "cone": round(st.mean(f[3] for f in slow), 2),
            "gpu": round(st.mean(f[5] for f in slow), 2)}


def build_move(entry, folder):
    """A view with the camera moving and still (meta "moves"), as the page takes it."""
    runs = {k: build(os.path.join(folder, entry[k])) for k in ("moving", "movingAgain", "still", "stillAgain", "change") if k in entry}
    out = {k: v for k, v in entry.items() if k not in runs}
    heavy = ("perFrame", "series", "shown", "steps")
    for k, r in runs.items():
        out[k] = {key: v for key, v in r.items() if key not in heavy}
    out["moving"]["steps"] = runs["moving"]["steps"]
    out["moving"]["shown"] = {"median": runs["moving"]["shown"]["median"]}
    if "change" in runs:
        out["series"] = runs["change"]["series"]
        out["after"] = after_stop(out["series"])
        del out["change"]
    return out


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
    for r in runs:
        r.pop("series", None)
    folder = os.path.dirname(os.path.abspath(opts["--meta"])) if "--meta" in opts else "."
    moves = [build_move(m, folder) for m in meta.pop("moves", [])]
    prior = []
    for p in meta.get("prior", []):
        prior += json.load(open(os.path.join(folder, p), encoding="utf-8"))
    meta = {k: v for k, v in meta.items() if k != "runs"}
    meta["prior"] = prior
    if "--save-summary" in opts:
        light = [{k: v for k, v in r.items() if k not in ("shown", "perFrame", "steps")} for r in runs]
        with open(opts["--save-summary"], "w", encoding="utf-8", newline="\n") as f:
            json.dump(light, f, ensure_ascii=False, indent=1)
    template = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "timeline_chart.html"), encoding="utf-8").read()
    dump = lambda o: json.dumps(o, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    for slot, data in (("/*DATA*/null", runs), ("/*META*/null", meta), ("/*MOVES*/null", moves)):
        assert template.count(slot) == 1
        template = template.replace(slot, dump(data))
    page = template
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        f.write(page)
    print(f"wrote {out} ({len(page) / 1024:.0f} KB) from {len(runs)} run(s)")


if __name__ == "__main__":
    main()
