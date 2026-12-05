"""M6 step 4b and 4c: tables, the camera bootstrap for the pass rules, and the curve plot (CPU).

    uv run --with matplotlib python dev/research/m6_curve/report.py

Reads results.jsonl (one line per finished student, written by curve.py). The bootstrap resamples
the 13 W015 test cameras (one test video = one camera), as M5's report does: COCO matches boxes
frame by frame, so each frame's matches are computed once per student and a resample only re-sorts
and accumulates them (AP50, 101 recall points). Rows for 4c appear once its students exist.
"""
import contextlib
import io
import json
import statistics as st
from collections import defaultdict
from pathlib import Path

import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

from curve import OUT, TRUTH, m

SAM3_EVAL = "20261201-211527-evaluate.coco-64fb"   # SAM3 "yellow cart" on the checked test (m6_stock_teacher)
RESAMPLES = 2000
NAMES = {"random_turns": "random in turns", "transporter_turns": "SAM3's Transporter frames in turns",
         "box_variety": "varied boxes (DINOv3 groups)", "sam3": "SAM3 (teacher)",
         "transporter_turns@5pct": "Transporter frames in turns, 5% pool", "random_turns@5pct": "random in turns, 5% pool",
         "transporter_turns@1pct": "Transporter frames in turns, 1% pool", "random_turns@1pct": "random in turns, 1% pool",
         "reviewed_turns@1pct": "Transporter frames in turns, 1% pool, reviewed by group"}

latest = {}
for line in (OUT / "results.jsonl").read_text().splitlines():
    r = json.loads(line)
    latest[(r["train"], r["m6"], r["n"])] = r  # 4e: a budget above the frames left reuses the all-frames student
runs = defaultdict(list)  # (selection, n) -> students, seeds 0-2; 4d's selections carry their pool: "name@5pct"
for r in latest.values():
    if r["m6"] in ("step4b", "step4c"):
        runs[(r["selection"], r["n"])].append(r)
    elif r["m6"] in ("step4d", "step4e"):
        runs[(f"{r['selection']}@{r['rarity']}", r["n"])].append(r)
for k, rs in runs.items():
    rs.sort(key=lambda r: r["seed"])
    if [r["seed"] for r in rs] != [0, 1, 2]:
        raise RuntimeError(f"{k} has seeds {[r['seed'] for r in rs]}, not 0-2")

print("## Test AP50 on the 600 checked W015 frames\n")
print("| Selection | N | AP50, seeds 0, 1, 2 | mean | mAP50-95 mean | SAM3 boxes in the picks | W020 false alarms per frame |")
print("|---|---|---|---|---|---|---|")
for (sel, n), rs in sorted(runs.items(), key=lambda kv: (list(NAMES).index(kv[0][0]), kv[0][1])):
    aps = [r["AP50"] for r in rs]
    print(f"| {NAMES[sel]} | {n} | {', '.join(f'{a:.3f}' for a in aps)} | {st.mean(aps):.3f} | "
          f"{st.mean(r['mAP'] for r in rs):.3f} | {', '.join(str(r['boxes']) for r in rs)} | "
          f"{', '.join(f'{r['fp_W020']:.2f}' for r in rs)} |")

# ---- The camera bootstrap ----
doc = json.loads((m.layout.run_dir(TRUTH.id) / "files" / "annotations.json").read_text())
truth_coco = COCO()
truth_coco.dataset = doc
with contextlib.redirect_stdout(io.StringIO()):
    truth_coco.createIndex()
cat = {c["name"]: c["id"] for c in doc["categories"]}
image_of = {(im["rin_media_id"], im["rin_frame_idx"]): im for im in doc["images"]}
image_ids = [im["id"] for im in doc["images"]]
camera_of = {im["id"]: im["rin_media_id"] for im in doc["images"]}
cameras = sorted(set(camera_of.values()))
frames_of = {c: [i for i in image_ids if camera_of[i] == c] for c in cameras}
EMPTY = (np.zeros(0), np.zeros(0, bool), np.zeros(0, bool))


def per_frame(evaluation: str | None) -> dict:
    """{image id: (scores, matched at IoU 0.5, ignored, real truth boxes)}; None: no evaluation (a student with no box)."""
    n_gt = {i: int(sum(not a.get("iscrowd", 0) for a in truth_coco.imgToAnns[i])) for i in image_ids}
    if evaluation is None:
        return {i: (*EMPTY, n_gt[i]) for i in image_ids}
    preds = m.run(evaluation).inputs[0]
    rename = json.loads(m.sql("SELECT config FROM runs WHERE run_id = ?", [evaluation]).fetchall()[0][0]).get("rename") or {}
    dets = []
    for mid, idx, cls, score, x0, y0, x1, y1 in m.sql(
            "SELECT media_id, frame_idx, class, score, x0, y0, x1, y1 FROM instances WHERE run_id = ?", [preds]).fetchall():
        im = image_of.get((mid, idx))
        if im is None or rename.get(cls, cls) not in cat:
            continue
        w, h = im["width"], im["height"]
        dets.append({"image_id": im["id"], "category_id": cat[rename.get(cls, cls)], "score": score,
                     "bbox": [x0 * w, y0 * h, (x1 - x0) * w, (y1 - y0) * h]})
    if not dets:  # a student with no box on the test (pycocotools' loadRes fails on an empty list)
        return {i: (*EMPTY, n_gt[i]) for i in image_ids}
    with contextlib.redirect_stdout(io.StringIO()):
        e = COCOeval(truth_coco, truth_coco.loadRes(dets), "bbox")
        e.params.maxDets = [1, 10, 100]
        e.evaluate()
    out = {i: (*EMPTY, n_gt[i]) for i in image_ids}
    for r in e.evalImgs[:len(e.params.imgIds)]:  # one class; area "all" comes first
        if r is None:
            continue
        keep = np.argsort(-np.array(r["dtScores"]), kind="mergesort")[:100]
        out[r["image_id"]] = (np.array(r["dtScores"])[keep], r["dtMatches"][0][keep] > 0,
                              np.array(r["dtIgnore"][0], bool)[keep], int((~np.array(r["gtIgnore"], bool)).sum()))
    return out


def ap50(frames: dict, ids: list[int]) -> float:
    """COCO's AP at IoU 0.5 over the frames `ids` (a frame may come more than once)."""
    parts = [frames[i] for i in ids]
    n_gt = sum(p[3] for p in parts)
    if n_gt == 0:
        raise ValueError("these frames hold no truth box: AP is undefined")
    scores = np.concatenate([p[0] for p in parts])
    order = np.argsort(-scores, kind="mergesort")
    tp = np.concatenate([p[1] & ~p[2] for p in parts])[order]
    fp = np.concatenate([~p[1] & ~p[2] for p in parts])[order]
    tps, fps = np.cumsum(tp), np.cumsum(fp)
    recall = tps / n_gt
    precision = tps / np.maximum(tps + fps, np.spacing(1))
    if len(precision):
        precision = np.maximum.accumulate(precision[::-1])[::-1]
    at = np.searchsorted(recall, np.linspace(0, 1, 101), side="left")
    return float(np.mean([precision[k] if k < len(precision) else 0.0 for k in at]))


matched = {k: [per_frame(r["eval"]) for r in rs] for k, rs in runs.items()}
matched[("sam3", 0)] = [per_frame(SAM3_EVAL)]
stored = dict(m.sql("SELECT run_id, value FROM metrics WHERE name = 'mAP50'").fetchall())  # results.jsonl rounds
off = max(abs(ap50(f, image_ids) - stored.get(r["eval"], 0.0)) for k, rs in runs.items() for f, r in zip(matched[k], rs))
if off > 1e-6:
    raise RuntimeError(f"the bootstrap's AP50 differs from evaluate.coco's by up to {off}")

COMPARE = [  # (A, B): A's AP50 minus B's, each the mean over its seeds
    *[(("transporter_turns", n), ("random_turns", n)) for n in (25, 50, 100, 250)],
    *[(("transporter_turns", n), ("random_turns", 500)) for n in (25, 50, 100, 250)],
    (("transporter_turns", 250), ("sam3", 0)), (("transporter_turns", 100), ("sam3", 0)),
    *[(("box_variety", n), ("transporter_turns", n)) for n in (25, 50, 100, 150)],
    *[((f"transporter_turns@{lv}", n), (f"random_turns@{lv}", n)) for lv in ("5pct", "1pct") for n in (25, 50, 100, 250)],
    *[((f"transporter_turns@{lv}", n), ("transporter_turns", n)) for lv in ("5pct", "1pct") for n in (25, 50, 100, 250)],
    *[(("reviewed_turns@1pct", n), ("transporter_turns@1pct", n)) for n in (25, 50, 100, 250)],
    *[(("reviewed_turns@1pct", n), ("transporter_turns", n)) for n in (25, 50, 100, 250)],
]
rng = np.random.default_rng(0)
draws = []
while len(draws) < RESAMPLES:  # a draw of only the 3 cameras without a Transporter has no AP: drawn again
    d = [i for c in rng.integers(len(cameras), size=len(cameras)) for i in frames_of[cameras[c]]]
    if sum(matched[("sam3", 0)][0][i][3] for i in d):
        draws.append(d)


def named(k) -> str:
    return NAMES[k[0]] if k[0] == "sam3" else f"{NAMES[k[0]]}, {k[1]}"


print(f"\n## A minus B, test AP50 (seed means), {RESAMPLES} resamples of the {len(cameras)} test cameras\n")
print("| A | B | A − B | 95% interval | Share of resamples A > B |\n|---|---|---|---|---|")
for a, b in COMPARE:
    if a not in matched or b not in matched:
        continue
    A, B = matched[a], matched[b]
    point = st.mean(ap50(f, image_ids) for f in A) - st.mean(ap50(f, image_ids) for f in B)
    diffs = np.array([np.mean([ap50(f, d) for f in A]) - np.mean([ap50(f, d) for f in B]) for d in draws])
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    print(f"| {named(a)} | {named(b)} | {point:+.3f} | [{lo:+.3f}, {hi:+.3f}] | {(diffs > 0).mean():.0%} |")

# ---- The plot: AP50 against frames and against SAM3 boxes in the picks ----
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402

COLORS = {"random_turns": "#eb6834", "transporter_turns": "#008300", "box_variety": "#6250d6"}
fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True)
for ax, x_of, label in ((axes[0], lambda n, rs: n, "Training frames (log scale)"),
                        (axes[1], lambda n, rs: st.mean(r["boxes"] for r in rs), "SAM3 boxes in the training frames (log scale)")):
    for sel, color in COLORS.items():
        pts = sorted((n, rs) for (s, n), rs in runs.items() if s == sel)
        if not pts:
            continue
        xs = [x_of(n, rs) for n, rs in pts]
        ax.plot(xs, [st.mean(r["AP50"] for r in rs) for _, rs in pts], "-o", color=color, label=NAMES[sel])
        for x, (_, rs) in zip(xs, pts):
            ax.plot([x] * 3, [r["AP50"] for r in rs], ".", color=color, alpha=0.35)
    ax.axhline(ap50(matched[("sam3", 0)][0], image_ids), color="#555555", ls="--", lw=1, label="SAM3 (teacher)")
    ax.set_xscale("log")
    ax.xaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xlabel(label)
    ax.grid(alpha=0.3)
axes[0].set_xticks([25, 50, 100, 150, 250, 500])
axes[0].set_ylabel("Test AP50, W015 (600 checked frames)")
axes[0].legend(loc="lower right", fontsize=9)
fig.suptitle("M6 step 4: students on SAM3's Transporter labels (dots: seeds; line: mean)")
fig.tight_layout()
out = Path(__file__).with_name("curve.png")
fig.savefig(out, dpi=110)
print(f"\nwrote {out}")

fig, ax = plt.subplots(figsize=(10, 4.8))
for sel, color in (("transporter_turns", COLORS["transporter_turns"]), ("random_turns", COLORS["random_turns"])):
    for level, style, share in (("", "-o", "31%"), ("@5pct", "--s", "5%"), ("@1pct", ":^", "1%")):
        if sel == "transporter_turns" and level == "@1pct":  # 4e beside it
            pts = sorted((n, rs) for (s_, n), rs in runs.items() if s_ == "reviewed_turns@1pct")
            if pts:
                ax.plot([n for n, _ in pts], [st.mean(r["AP50"] for r in rs) for _, rs in pts], "-.D", color="#6250d6",
                        label="the same, reviewed by group (4e)")
        pts = sorted((n, rs) for (s_, n), rs in runs.items() if s_ == sel + level and n <= 250)
        if pts:
            ax.plot([n for n, _ in pts], [st.mean(r["AP50"] for r in rs) for _, rs in pts], style, color=color,
                    label=f"{NAMES[sel]}, pool {share}")
ax.axhline(ap50(matched[("sam3", 0)][0], image_ids), color="#555555", ls="--", lw=1, label="SAM3 (teacher)")
ax.set_xscale("log")
ax.set_xticks([25, 50, 100, 250])
ax.xaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
ax.set_xlabel("Training frames (log scale)")
ax.set_ylabel("Test AP50, W015 (mean of 3 seeds)")
ax.set_title("M6 steps 4d-4e: the pool thinned to 5% and 1% Transporter frames")
ax.grid(alpha=0.3)
ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1))
fig.tight_layout()
out = Path(__file__).with_name("rarity.png")
fig.savefig(out, dpi=110)
print(f"wrote {out}")

# ---- What the picks hold (4c's diagnosis): SAM3 boxes checked against the dataset's own boxes ----
from curve import CANDS, POSITIVE, SAM3, existing, rare_selection, selection, thinned  # noqa: E402


def picks_of(name: str, seed: int):
    if "@" in name:
        sel, level = name.split("@")
        return rare_selection(thinned(level, seed), sel, seed)
    return selection(name, seed)

from rin.curate.streams import stream_sql  # noqa: E402

DATASET = existing("truth.smartspaces", [CANDS.id])  # the dataset's Transporter boxes on the pool, any size
fa_streams = {s for (s,) in m.sql(f"""SELECT DISTINCT {stream_sql()} FROM instances i JOIN media d USING (media_id)
                                      WHERE i.run_id = ? AND ({POSITIVE})""", [SAM3.id]).fetchall()} - {
    s for (s,) in m.sql(f"""SELECT DISTINCT {stream_sql()} FROM instances i JOIN media d USING (media_id)
                            WHERE i.run_id = ? AND i.class = 'transporter'""", [DATASET]).fetchall()}
print(f"\n## What the picks hold: SAM3 boxes (>= 0.3) against the dataset's Transporter boxes (IoU >= 0.5), seeds 0-2 summed\n")
print("| Selection | N | SAM3 boxes per frame | boxes matching a dataset Transporter | frames on the parked-forklift streams | frames from the 2026 warehouse (W012, W013) | median box height px |")
print("|---|---|---|---|---|---|---|")
for sel in ("transporter_turns", "box_variety", "transporter_turns@5pct", "transporter_turns@1pct"):
    for n in ((25, 50, 100, 250) if "@" in sel else (25, 50, 100, 150)):
        rows = []
        for seed in (0, 1, 2):
            picks = picks_of(sel, seed)
            rows += m.sql(f"""
                WITH f AS (SELECT media_id, frame_idx FROM frame_sets WHERE run_id = ? ORDER BY rank LIMIT ?),
                     s AS (SELECT i.* FROM instances i JOIN f USING (media_id, frame_idx) WHERE i.run_id = ? AND ({POSITIVE}))
                SELECT s.media_id, s.frame_idx, {stream_sql()} AS stream, (s.y1 - s.y0) * d.height AS h,
                       EXISTS (SELECT 1 FROM instances t WHERE t.run_id = ? AND t.class = 'transporter'
                               AND t.media_id = s.media_id AND t.frame_idx = s.frame_idx
                               AND (least(s.x1, t.x1) - greatest(s.x0, t.x0)) > 0 AND (least(s.y1, t.y1) - greatest(s.y0, t.y0)) > 0
                               AND (least(s.x1, t.x1) - greatest(s.x0, t.x0)) * (least(s.y1, t.y1) - greatest(s.y0, t.y0))
                                   / ((s.x1 - s.x0) * (s.y1 - s.y0) + (t.x1 - t.x0) * (t.y1 - t.y0)
                                      - (least(s.x1, t.x1) - greatest(s.x0, t.x0)) * (least(s.y1, t.y1) - greatest(s.y0, t.y0))) >= 0.5)
                , ? AS seed, d.site LIKE '%smartspaces-2026%' AS y2026
                FROM s JOIN media d USING (media_id)""", [picks.id, n, SAM3.id, DATASET, seed]).fetchall()
        frames = {(r[5], r[0], r[1]) for r in rows}  # per seed: seeds may share a frame
        fa_frames = {(r[5], r[0], r[1]) for r in rows if r[2] in fa_streams}
        y2026 = {(r[5], r[0], r[1]) for r in rows if r[6]}
        print(f"| {NAMES[sel]} | {n} | {len(rows) / (3 * n):.2f} | {np.mean([r[4] for r in rows]):.0%} | "
              f"{len(fa_frames) / len(frames):.0%} | {len(y2026) / len(frames):.0%} | {np.median([r[3] for r in rows]):.0f} |")
