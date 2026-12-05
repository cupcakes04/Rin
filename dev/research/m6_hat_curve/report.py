"""M6 step 6d: tables, the camera bootstrap for the pass rule, the curve plot, and what the picks hold (CPU).

    uv run --with matplotlib python dev/research/m6_hat_curve/report.py

Reads results.jsonl (one line per finished student, written by curve.py). The bootstrap resamples the
16 W020 test cameras (one test video = one camera), as m6_curve's report does: COCO matches boxes
frame by frame, so each frame's matches are computed once per student and a resample only re-sorts
and accumulates them (AP50, 101 recall points). Stock and the teacher are 6b's evaluations.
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

from curve import HAT_GATE, OUT, POOL, RULE, TEST_TRUTH, hardhat_boxes, labels, m, selection

STOCK_EVAL = "20261204-175943-evaluate.coco-e345"    # stock yolo26s person boxes as hardhat (m6_hat_test, 6b)
TEACHER_EVAL = "20261204-175944-evaluate.coco-d924"  # SAM3 + rule on the test (6b; an upper bound)
RESAMPLES = 2000
NAMES = {"random_turns": "random in turns", "hat_turns": "teacher's hard-hat frames in turns",
         "stock": "stock yolo26s (person as hardhat)", "teacher": "teacher (SAM3 + rule)"}

latest = {}
for line in (OUT / "results.jsonl").read_text().splitlines():
    r = json.loads(line)
    latest[(r["train"], r["n"])] = r
runs = defaultdict(list)  # (selection, n) -> students, seeds 0-2
for r in latest.values():
    if r["m6"] == "step6d" and r.get("rule") == RULE:
        runs[(r["selection"], r["n"])].append(r)
for k, rs in runs.items():
    rs.sort(key=lambda r: r["seed"])
    if [r["seed"] for r in rs] != [0, 1, 2]:
        print(f"(partial: {k} has seeds {[r['seed'] for r in rs]})")

print("## Test AP50 on the 176 checked W020 frames\n")
print("| Selection | N | AP50, seeds 0, 1, 2 | mean | mAP50-95 mean | teacher boxes in the picks |")
print("|---|---|---|---|---|---|")
for (sel, n), rs in sorted(runs.items(), key=lambda kv: (list(NAMES).index(kv[0][0]), kv[0][1])):
    aps = [r["AP50"] for r in rs]
    print(f"| {NAMES[sel]} | {n} | {', '.join(f'{a:.3f}' for a in aps)} | {st.mean(aps):.3f} | "
          f"{st.mean(r['mAP'] for r in rs):.3f} | {', '.join(str(r['boxes']) for r in rs)} |")

# ---- The camera bootstrap ----
truth_run = m.run(TEST_TRUTH)
doc = json.loads((m.layout.run_dir(truth_run.id) / "files" / "annotations.json").read_text())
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
matched[("stock", 0)] = [per_frame(STOCK_EVAL)]
matched[("teacher", 0)] = [per_frame(TEACHER_EVAL)]
stored = dict(m.sql("SELECT run_id, value FROM metrics WHERE name = 'mAP50'").fetchall())  # results.jsonl rounds
checks = [(f, r["eval"]) for k, rs in runs.items() for f, r in zip(matched[k], rs) if r["eval"] is not None]
checks += [(matched[("stock", 0)][0], STOCK_EVAL), (matched[("teacher", 0)][0], TEACHER_EVAL)]
off = max(abs(ap50(f, image_ids) - stored[e]) for f, e in checks)
if off > 1e-6:
    raise RuntimeError(f"the bootstrap's AP50 differs from evaluate.coco's by up to {off}")

COMPARE = [  # (A, B): A's AP50 minus B's, each the mean over its seeds
    *[(("hat_turns", n), ("random_turns", n)) for n in (25, 50, 100, 250)],
    *[(("hat_turns", n), ("random_turns", 500)) for n in (25, 50, 100, 250)],   # D-17's pass rule
    *[(("random_turns", n), ("stock", 0)) for n in (25, 100, 500)],
    (("hat_turns", 250), ("stock", 0)), (("random_turns", 500), ("teacher", 0)),
]
rng = np.random.default_rng(0)
draws = []
while len(draws) < RESAMPLES:  # a draw of only cameras without a hard-hatted person has no AP: drawn again
    d = [i for c in rng.integers(len(cameras), size=len(cameras)) for i in frames_of[cameras[c]]]
    if sum(matched[("stock", 0)][0][i][3] for i in d):
        draws.append(d)


def named(k) -> str:
    return NAMES[k[0]] if k[0] in ("stock", "teacher") else f"{NAMES[k[0]]}, {k[1]}"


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

# ---- The plot ----
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402

COLORS = {"random_turns": "#eb6834", "hat_turns": "#008300"}
fig, ax = plt.subplots(figsize=(8, 4.8))
for sel, color in COLORS.items():
    pts = sorted((n, rs) for (s, n), rs in runs.items() if s == sel)
    if not pts:
        continue
    ax.plot([n for n, _ in pts], [st.mean(r["AP50"] for r in rs) for _, rs in pts], "-o", color=color, label=NAMES[sel])
    for n, rs in pts:
        ax.plot([n] * len(rs), [r["AP50"] for r in rs], ".", color=color, alpha=0.35)
for key, style in (("teacher", "--"), ("stock", ":")):
    ax.axhline(ap50(matched[(key, 0)][0], image_ids), color="#555555", ls=style, lw=1, label=NAMES[key])
ax.set_xscale("log")
ax.set_xticks([25, 50, 100, 250, 500])
ax.xaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
ax.set_xlabel("Training frames (log scale)")
ax.set_ylabel("Test AP50, W020 (176 checked frames)")
ax.set_title("M6 step 6d: hard-hat students (dots: seeds; line: mean)")
ax.grid(alpha=0.3)
ax.legend(fontsize=9, loc="lower right")
fig.tight_layout()
out = Path(__file__).with_name("curve.png")
fig.savefig(out, dpi=110)
print(f"\nwrote {out}")

# ---- What the picks hold: teacher hardhat boxes per frame, and the share of 2026 frames ----
rule_pool = hardhat_boxes(labels(POOL))
print("\n## What the picks hold (seeds 0-2 summed)\n")
print("| Selection | N | teacher hardhat boxes per frame | frames without one | frames from the 2026 scenes |")
print("|---|---|---|---|---|")
for sel in COLORS:
    for n in sorted(n for s, n in runs if s == sel):
        rows = []
        for seed in (0, 1, 2):
            picks = selection(sel, seed, rule_pool)
            rows += m.sql(f"""
                WITH f AS (SELECT media_id, frame_idx FROM frame_sets WHERE run_id = ? ORDER BY rank LIMIT ?)
                SELECT (SELECT count(*) FROM instances i WHERE i.run_id = ? AND i.score >= {HAT_GATE}
                          AND i.media_id = f.media_id AND i.frame_idx = f.frame_idx) AS hats,
                       d.path LIKE '%MTMC_Tracking_2026%' AS y2026
                FROM f JOIN media d USING (media_id)""", [picks.id, n, rule_pool.id]).fetchall()
        hats = np.array([r[0] for r in rows])
        print(f"| {NAMES[sel]} | {n} | {hats.mean():.1f} | {(hats == 0).mean():.0%} | {np.mean([r[1] for r in rows]):.0%} |")
