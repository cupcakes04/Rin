"""M5 step 5 report: the curve tables and plot, read back from the store (no GPU).

    uv run --with matplotlib python dev/research/m5_curve/report.py

Prints markdown tables (per method and budget: mean and range over the three seeds, every metric
evaluate.coco stores) and what each method's ranking holds (streams, scenes, forklift boxes, SAM3
scores), per-scene AP50 (W015 and W020), a camera-cluster bootstrap for the verdict's comparisons
(the 29 test cameras resampled), and writes two plots of test AP50 against frames and against
forklift boxes: curve.png (the first five methods, over raw and deduped frames) and
curve_after.png (random in turns against the methods added after: centred vectors and the ones
that read SAM3's labels).
matplotlib comes in with --with for this script only; the core environment doesn't need it.
"""
import json
import statistics as st
from collections import defaultdict
from pathlib import Path

from rin import Master

m = Master("workspace/store")
SAM3 = "20261128-161751-sam3.concept-119f"
RAW_SAM3 = "20261129-160859-sam3.concept-4a4f"
GATE = 0.5
METHODS = ("random_raw", "random", "kcenter", "kmeans_stratified", "top_motion",
           "forklift_turns", "forklift_mix", "kcenter_centred", "kmeans_centred", "forklift_pool")
NAMES = {"random_raw": "random over raw frames", "random": "random in turns", "kcenter": "kcenter",
         "kmeans_stratified": "kmeans_stratified", "top_motion": "top motion",
         "forklift_turns": "forklift frames, in turns", "forklift_mix": "forklift frames + 20% empty",
         "kcenter_centred": "kcenter, centred vectors", "kmeans_centred": "kmeans_stratified, centred vectors",
         "forklift_pool": "forklift frames, no turns"}
BUDGETS, SEEDS = (25, 50, 100, 250, 500), (0, 1, 2)
# the methods added after the first curve skip 500 frames, as in curve.py's SKIP: the curve was flat there
LATE = {"forklift_turns", "forklift_mix", "kcenter_centred", "kmeans_centred", "forklift_pool"}


def budgets(meth: str) -> tuple[int, ...]:
    return tuple(n for n in BUDGETS if not (meth in LATE and n == 500))

STOCK, TEACHER = 0.362, 0.891  # m5_stock_teacher: stock yolo26s (truck as forklift), SAM3 at 0.5
OUT = Path(__file__).with_name("curve.png")


def tagged(step: str) -> dict:
    """{(method, seed, n): run_id} for step 5's runs of `step`."""
    found = {}
    for run_id, tags in m.sql("SELECT run_id, tags FROM runs WHERE step = ? ORDER BY run_id", [step]).fetchall():
        t = json.loads(tags or "{}")
        if t.get("m5") == "step5":
            found[(t["method"], t["seed"], t["n"])] = run_id
    return found


evals, exports = tagged("evaluate.coco"), tagged("export.yolo")
want = {(meth, s, n) for meth in METHODS for s in SEEDS for n in budgets(meth)}
if missing := want - set(evals):
    raise RuntimeError(f"{len(missing)} step 5 results missing, e.g. {sorted(missing)[0]}: run curve.py first")

metrics = {k: dict(m.sql("SELECT name, value FROM metrics WHERE run_id = ?", [evals[k]]).fetchall()) for k in want}
# The ranking each export came from: its dataset's frame set (the selection run).
selections, train_boxes = {}, {}
for k in want:
    cfg = json.loads(m.sql("SELECT config FROM runs WHERE run_id = ?", [exports[k]]).fetchall()[0][0])["train"]
    selections[k] = cfg["frames"]
    # the boxes the student trained on: the dataset rebuilt, overlapping boxes merged as at training
    train_boxes[k] = len(m.dataset(labels=[m.run(r) for r in cfg["labels"]], frames=m.run(cfg["frames"]), top=cfg["top"],
                                   gate=cfg["gate"], duplicate_iou=cfg["duplicate_iou"]).boxes)


def boxes(selection: str, n: int) -> tuple[int, int, float]:
    """Forklift boxes SAM3 keeps (score >= 0.5) on the first n frames, before overlapping boxes are merged;
    the frames holding one; the boxes' mean score."""
    return m.sql(f"""
        WITH picks AS (SELECT media_id, frame_idx FROM frame_sets WHERE run_id = ? AND rank < ?),
             kept AS (SELECT DISTINCT i.media_id, i.frame_idx, i.x0, i.y0, i.x1, i.y1, i.score FROM instances i
                      JOIN picks USING (media_id, frame_idx)
                      WHERE i.run_id IN (?, ?) AND i.class = 'forklift' AND i.score >= {GATE})
        SELECT count(*), count(DISTINCT (media_id, frame_idx)), coalesce(avg(score), 0) FROM kept""",
                 [selection, n, SAM3, RAW_SAM3]).fetchall()[0]


rows = defaultdict(dict)
for meth in METHODS:
    for n in budgets(meth):
        ks = [(meth, s, n) for s in SEEDS]
        for name in metrics[ks[0]]:
            vals = [metrics[k][name] for k in ks]
            rows[(meth, n)][name] = (st.mean(vals), min(vals), max(vals))
        b = [train_boxes[k] for k in ks]
        rows[(meth, n)]["boxes"] = (st.mean(b), min(b), max(b))

print("## Test AP50, mean [min-max] over seeds 0-2\n")
print("| Method | " + " | ".join(f"N={n}" for n in BUDGETS) + " |\n|---|" + "---|" * len(BUDGETS))
for meth in METHODS:
    print(f"| {NAMES[meth]} | " + " | ".join("{:.3f} [{:.2f}–{:.2f}]".format(*rows[(meth, n)]["mAP50"])
                                             if (meth, n) in rows else "–" for n in BUDGETS) + " |")

print("\n## Every metric at each budget, mean over seeds\n")
names = [k for k in rows[(METHODS[0], 25)] if k != "boxes"]
print("| Method | N | boxes | " + " | ".join(names) + " |\n|---|---|---|" + "---|" * len(names))
for meth in METHODS:
    for n in budgets(meth):
        r = rows[(meth, n)]
        print(f"| {NAMES[meth]} | {n} | {r['boxes'][0]:.0f} | " + " | ".join(f"{r[k][0]:.3f}" for k in names) + " |")

print("\n## What each ranking's first N frames hold, N its largest budget (seed 0; top motion has one ranking)\n")
print("| Method | N | Streams | Scenes | Most frames from one stream | Frames with a forklift | Forklift boxes | Mean SAM3 score |")
print("|---|---|---|---|---|---|---|---|")
for meth in METHODS:
    n = budgets(meth)[-1]
    sel = selections[(meth, 0, n)]
    streams, scenes, most = m.sql("""
        SELECT count(DISTINCT media_id), count(DISTINCT site), max(c) FROM
          (SELECT media_id, count(*) OVER (PARTITION BY media_id) c FROM frame_sets WHERE run_id = ? AND rank < ?)
        JOIN media USING (media_id)""", [sel, n]).fetchall()[0]
    nb, nf, score = boxes(sel, n)
    print(f"| {NAMES[meth]} | {n} | {streams} | {scenes} | {most} | {nf} | {nb} | {score:.3f} |")

# ---- Per scene, and spread over test cameras (M5 step 6; audit 2026-11-30 §1.1, §1.5) ----
# COCO matches boxes frame by frame, so each frame's matches are computed once per student; a
# resample of cameras then only re-sorts and accumulates them (pycocotools' AP50, 101 recall points).
import contextlib  # noqa: E402
import io  # noqa: E402

import numpy as np  # noqa: E402
from pycocotools.coco import COCO  # noqa: E402
from pycocotools.cocoeval import COCOeval  # noqa: E402

TRUTH = "20261128-131834-export.coco-b9ed"
RESAMPLES = 2000
doc = json.loads((m.layout.run_dir(TRUTH) / "files" / "annotations.json").read_text())
truth_coco = COCO()
truth_coco.dataset = doc
with contextlib.redirect_stdout(io.StringIO()):
    truth_coco.createIndex()
cat = {c["name"]: c["id"] for c in doc["categories"]}
image_of = {(im["rin_media_id"], im["rin_frame_idx"]): im for im in doc["images"]}
image_ids = [im["id"] for im in doc["images"]]
site_of = dict(m.sql("SELECT media_id, site FROM media").fetchall())
camera_of = {im["id"]: im["rin_media_id"] for im in doc["images"]}  # one test video = one camera of one scene
scene_of = {im["id"]: site_of[im["rin_media_id"]].split("/")[-1] for im in doc["images"]}
cameras = sorted(set(camera_of.values()))
frames_of = {c: [i for i in image_ids if camera_of[i] == c] for c in cameras}


def per_frame(evaluation: str) -> dict:
    """{image id: (scores, matched at IoU 0.5, ignored, real truth boxes)} for an evaluate.coco run's predictions."""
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
    with contextlib.redirect_stdout(io.StringIO()):
        e = COCOeval(truth_coco, truth_coco.loadRes(dets), "bbox")
        e.params.maxDets = [1, 10, 100]
        e.evaluate()
    out = {i: (np.zeros(0), np.zeros(0, bool), np.zeros(0, bool), 0) for i in image_ids}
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
    if n_gt == 0:  # AP is undefined; a sparser test set can draw cameras with no object at all
        raise ValueError("these frames hold no truth box: AP is undefined (draw again, or resample frames, not cameras)")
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


step2 = {json.loads(t)["what"]: r for r, t in m.sql(
    "SELECT run_id, tags FROM runs WHERE step = 'evaluate.coco' AND tags->>'m5' = 'step2'").fetchall()}
matched = {k: per_frame(evals[k]) for k in want}
matched[("stock", 0, 0)] = per_frame(step2["stock truck as forklift"])
matched[("sam3", 0, 0)] = per_frame(step2["sam3 forklift"])
off = max(abs(ap50(matched[k], image_ids) - metrics[k]["mAP50"]) for k in want)
if off > 1e-6:
    raise RuntimeError(f"the bootstrap's AP50 differs from evaluate.coco's by up to {off}")

print("\n## Test AP50 per scene, mean over seeds\n")
scenes = sorted(set(scene_of.values()))
by_scene = {sc: [i for i in image_ids if scene_of[i] == sc] for sc in scenes}
print("| Method | N | " + " | ".join(scenes) + " |\n|---|---|" + "---|" * len(scenes))
for name, key in (("stock yolo26s", ("stock", 0, 0)), ("SAM3", ("sam3", 0, 0))):
    print(f"| {name} | | " + " | ".join(f"{ap50(matched[key], by_scene[sc]):.3f}" for sc in scenes) + " |")
for meth in METHODS:
    for n in budgets(meth):
        print(f"| {NAMES[meth]} | {n} | " + " | ".join(
            f"{st.mean(ap50(matched[(meth, s, n)], by_scene[sc]) for s in SEEDS):.3f}" for sc in scenes) + " |")


def seeds_of(meth: str, n: int) -> list[dict]:
    return [matched[(meth, 0, 0)]] if meth in ("stock", "sam3") else [matched[(meth, s, n)] for s in SEEDS]


COMPARE = [  # (A, B): A's AP50 minus B's, each the mean over its seeds
    (("forklift_turns", 25), ("random", 25)), (("forklift_turns", 50), ("random", 50)),
    (("forklift_turns", 100), ("random", 100)), (("forklift_turns", 250), ("random", 250)),
    (("forklift_turns", 50), ("random", 500)), (("forklift_turns", 100), ("random", 500)),
    (("forklift_turns", 250), ("random", 500)), (("forklift_turns", 50), ("random_raw", 500)),
    (("forklift_turns", 250), ("random_raw", 500)), (("random", 250), ("random_raw", 500)),
    (("forklift_turns", 250), ("sam3", 0)), (("forklift_mix", 250), ("forklift_turns", 250)),
    (("forklift_pool", 25), ("forklift_turns", 25)), (("forklift_pool", 50), ("forklift_turns", 50)),
    (("forklift_pool", 100), ("forklift_turns", 100)), (("forklift_pool", 250), ("forklift_turns", 250)),
    (("forklift_pool", 50), ("random", 500)), (("forklift_pool", 250), ("random", 500)),
]
rng = np.random.default_rng(0)
draws = [[i for c in rng.integers(len(cameras), size=len(cameras)) for i in frames_of[cameras[c]]]
         for _ in range(RESAMPLES)]
LABEL = {"stock": "stock yolo26s", "sam3": "SAM3"}


def named(meth: str, n: int) -> str:
    return LABEL[meth] if meth in LABEL else f"{NAMES[meth]}, {n}"


print(f"\n## A minus B, test AP50 (seed means), {RESAMPLES} resamples of the {len(cameras)} test cameras\n")
print("| A | B | A − B | 95% interval | Share of resamples A > B |\n|---|---|---|---|---|")
for (a, na), (b, nb) in COMPARE:
    A, B = seeds_of(a, na), seeds_of(b, nb)
    point = st.mean(ap50(f, image_ids) for f in A) - st.mean(ap50(f, image_ids) for f in B)
    diffs = np.array([np.mean([ap50(f, d) for f in A]) - np.mean([ap50(f, d) for f in B]) for d in draws])
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    print(f"| {named(a, na)} | {named(b, nb)} | {point:+.3f} | [{lo:+.3f}, {hi:+.3f}] | {(diffs > 0).mean():.0%} |")

import matplotlib  # noqa: E402  (only this script needs it)
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402

# dataviz reference palette; a method keeps its colour in both plots
COLORS = {"random_raw": "#2a78d6", "random": "#eb6834", "kcenter": "#1baf7a", "kmeans_stratified": "#eda100",
          "top_motion": "#e87ba4", "forklift_turns": "#008300", "forklift_mix": "#6250d6",
          "kcenter_centred": "#1baf7a", "kmeans_centred": "#eda100", "forklift_pool": "#9a5b13"}  # centred: the raw method's hue, dashed


def plot(methods: tuple[str, ...], out: Path, title: str) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True)
    for ax, x_of, label in ((axes[0], lambda meth, n: n, "Training frames (log scale)"),
                            (axes[1], lambda meth, n: rows[(meth, n)]["boxes"][0], "Forklift boxes in the training set (log scale)")):
        for meth in methods:
            c, ns = COLORS[meth], budgets(meth)
            xs = [x_of(meth, n) for n in ns]
            mean, lo, hi = zip(*(rows[(meth, n)]["mAP50"] for n in ns))
            ax.fill_between(xs, lo, hi, color=c, alpha=0.08, linewidth=0)
            ax.plot(xs, mean, color=c, linewidth=2, marker="o", markersize=5, label=NAMES[meth],
                    linestyle="--" if meth.endswith("_centred") else "-")
        for y, text in ((STOCK, "stock yolo26s"), (TEACHER, "SAM3 (teacher)")):
            ax.axhline(y, color="#9a9994", linewidth=1, linestyle=":")
            ax.text(0.01, y + 0.01, text, transform=ax.get_yaxis_transform(), fontsize=8, color="#52514e")
        ax.set_xscale("log")
        ax.set_xlabel(label)
        ax.grid(axis="y", color="#e6e5e0", linewidth=0.8)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    axes[0].set_xticks(BUDGETS, [str(n) for n in BUDGETS])
    ticks = [t for t in (5, 10, 25, 50, 100, 200, 400) if t <= max(rows[(meth, n)]["boxes"][0] for meth in methods for n in budgets(meth)) * 1.5]
    axes[1].set_xticks(ticks, [str(t) for t in ticks])
    axes[0].set_ylabel("Test AP50 (person-checked truth)")
    axes[0].set_ylim(0.1, 0.98)
    axes[0].legend(loc="lower right", fontsize=8, frameon=False)
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    print(f"wrote {out}")


print()
plot(METHODS[:5], OUT, "M5 step 5: forklift students by selection method (line: mean of 3 seeds; band: min–max)")
plot(("random", "kcenter_centred", "kmeans_centred", "forklift_turns", "forklift_mix", "forklift_pool"), OUT.with_name("curve_after.png"),
     "M5 step 5, added methods against random in turns (line: mean of 3 seeds; band: min–max)")
