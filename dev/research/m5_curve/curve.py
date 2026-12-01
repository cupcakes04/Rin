"""M5 step 5: the curves. Five selection methods x budgets 25-500 x seeds 0-2, every student on D-40's recipe.

    uv run python dev/research/m5_curve/curve.py

Methods (README; D-38 as amended 2026-11-29):
  random_raw         curate.random over every 1 fps pool frame, near-duplicates included (no Rin)
  random             curate.select random over the candidates, cameras in turns (order shuffled by seed)
  kcenter            curate.select kcenter over the whole candidate pool (DINOv3 CLS)
  kmeans_stratified  curate.select kmeans_stratified over the whole pool, 25 clusters (the smallest budget)
  top_motion         curate.top by motion (1 s brightness change) over the whole pool; no seed, so its
                     three seeds differ only in training
  forklift_turns     random in turns over the candidates where SAM3 saw a forklift (score >= 0.5,
                     curate.with_labels): the first method that reads the teacher's labels. Budgets
                     25-250 only, since every curve is flat above 250 (step 5's first results)
  forklift_mix       forklift_turns' frames and frames without a forklift, 80/20 in every budget
                     (curate.mix): empty means SAM3's best forklift box is below 0.3, so frames where
                     it hesitates (some hidden forklifts) stay out. Budgets 25-250
  kcenter_centred    kcenter and kmeans_stratified again, on vectors with each stream's mean removed
  kmeans_centred     (curate.center): over 212 cameras, raw distance mostly separates the views
                     (the README's centred vectors). Budgets 25-250
  forklift_pool      forklift_turns' frames at random over the whole pool, no turns (M5 step 6, audit
                     2026-11-30 §1.1): separates skipping empty frames from turns rebalancing the
                     scenes, and leaves SAM3's false-positive streams their share of frames (§1.2).
                     Budgets 25-250
Each ranks 500 frames; budget N is the first N. random_raw's frames outside the candidates get SAM3
first (same prompt and floor). Order: method by method (the user's order for the added ones), then
seed, then budget. Resumable: a run with the same step, inputs and config (or tags) is reused.
"""
import json
import time

from rin import Master, curate, evaluate, export
from rin.servants import sam3, yolo

m = Master("workspace/store")
POOL_FRAMES = m.run("20261128-145143-curate.union-1097")   # 1 fps, 63,600 pool frames
CANDS = m.run("20261128-160352-curate.dedupe-c39b")          # 51,119 candidates
EMB = m.run("20261128-145143-dinov3.embed-43da")
CENTRED = m.run("20261130-091723-curate.center-db3f")  # EMB minus each stream's mean
SAM3 = m.run("20261128-161751-sam3.concept-119f")
VAL_PICKS = m.run("20261129-123658-curate.random-8877")
TEST_FRAMES = m.run("20261128-113621-curate.random-0390")
TRUTH = m.run("20261128-131834-export.coco-b9ed")
YOLO = "workspace/checkpoints/yolo/yolo26s.pt"
SAM3_CKPT = "workspace/checkpoints/sam3/sam3.pt"
GATE, DUP, N_MAX, CLUSTERS = "score >= 0.5", 0.7, 500, 25
SEEDS, BUDGETS = (0, 1, 2), (25, 50, 100, 250, 500)
METHODS = ("random_raw", "random", "kcenter", "kmeans_stratified", "top_motion", "forklift_turns", "forklift_mix",
           "kcenter_centred", "kmeans_centred", "forklift_pool")
SKIP = {(m_, 500) for m_ in ("forklift_turns", "forklift_mix", "kcenter_centred", "kmeans_centred", "forklift_pool")}
NO_FORKLIFT = "class = 'forklift' AND score >= 0.3"  # frames with such a box are not "empty"
MIX = [0.8, 0.2]
FORKLIFT = "class = 'forklift' AND score >= 0.5"


def existing(step: str, inputs: list[str], **config) -> str | None:
    """The latest run of `step` on exactly these inputs whose config holds these values."""
    for run_id, cfg in m.sql("SELECT run_id, config FROM runs WHERE step = ? AND inputs = ? ORDER BY run_id DESC",
                             [step, inputs]).fetchall():
        if all(json.loads(cfg).get(k) == v for k, v in config.items()):
            return run_id
    return None


def reuse(run_id, make):
    return m.run(run_id) if run_id else make()


def tagged(step: str, tags: dict) -> str | None:
    return next((r for r, t in m.sql("SELECT run_id, tags FROM runs WHERE step = ? ORDER BY run_id DESC", [step]).fetchall()
                 if json.loads(t or "{}") == tags), None)


def selection(method: str, seed: int):
    if method == "random_raw":
        return reuse(existing("curate.random", [POOL_FRAMES.id], n=N_MAX, seed=seed),
                     lambda: curate.random(m, POOL_FRAMES, n=N_MAX, seed=seed))
    if method == "top_motion":
        found, waited = existing("curate.score_frames", [POOL_FRAMES.id], names=["motion"]), 0
        while not found:  # scored on the CPU alongside; wait for it, loudly, at most 2 h
            if waited >= 7200:
                raise RuntimeError(f"No motion scores on {POOL_FRAMES.id}: run curate.score_frames first")
            print(f"waiting for motion scores on {POOL_FRAMES.id} ({waited // 60} min so far)", flush=True)
            time.sleep(300)
            waited += 300
            found = existing("curate.score_frames", [POOL_FRAMES.id], names=["motion"])
        scores = m.run(found)
        return reuse(existing("curate.top", [CANDS.id, scores.id], name="motion", n_max=N_MAX),
                     lambda: curate.top(m, CANDS, scores, name="motion", n_max=N_MAX))
    if method == "forklift_mix":
        some = reuse(existing("curate.with_labels", [CANDS.id, SAM3.id], where=NO_FORKLIFT),
                     lambda: curate.with_labels(m, CANDS, SAM3, where=NO_FORKLIFT))
        empty = reuse(existing("curate.difference", [CANDS.id, some.id]), lambda: curate.difference(m, CANDS, [some]))
        empty_ranked = reuse(existing("curate.select", [empty.id], method="random", n_max=N_MAX, seed=seed, scope="stream"),
                             lambda: curate.select(m, empty, None, method="random", n_max=N_MAX, seed=seed, scope="stream"))
        positives = selection("forklift_turns", seed)
        return reuse(existing("curate.mix", [positives.id, empty_ranked.id], shares=MIX),
                     lambda: curate.mix(m, [positives, empty_ranked], shares=MIX))
    if method in ("forklift_turns", "forklift_pool"):
        held = reuse(existing("curate.with_labels", [CANDS.id, SAM3.id], where=FORKLIFT),
                     lambda: curate.with_labels(m, CANDS, SAM3, where=FORKLIFT))
        scope = "stream" if method == "forklift_turns" else "pool"
        return reuse(existing("curate.select", [held.id], method="random", n_max=N_MAX, seed=seed, scope=scope),
                     lambda: curate.select(m, held, None, method="random", n_max=N_MAX, seed=seed, scope=scope))
    emb, scope = (None, "stream") if method == "random" else (CENTRED if method.endswith("_centred") else EMB, "pool")
    method = {"kcenter_centred": "kcenter", "kmeans_centred": "kmeans_stratified"}.get(method, method)
    extra = {"clusters": CLUSTERS} if method == "kmeans_stratified" else {}
    inputs = [CANDS.id] if emb is None else [CANDS.id, emb.id]
    return reuse(existing("curate.select", inputs, method=method, n_max=N_MAX, seed=seed, scope=scope, **extra),
                 lambda: curate.select(m, CANDS, emb, method=method, n_max=N_MAX, seed=seed, scope=scope, **extra))


# random_raw's frames that dedupe dropped have no SAM3 labels yet: label them once, for all seeds.
raws = [selection("random_raw", s) for s in SEEDS]
raw_all = reuse(existing("curate.union", [r.id for r in raws]), lambda: curate.union(m, raws))
outside = reuse(existing("curate.difference", [raw_all.id, CANDS.id]), lambda: curate.difference(m, raw_all, [CANDS]))
raw_labels = reuse(existing("sam3.concept", [outside.id], prompts={"forklift": "forklift"}), lambda: sam3.concept(
    m, outside, prompts={"forklift": "forklift"}, checkpoint=SAM3_CKPT, score_floor=0.1, masks=False))
print("RAW", [r.id for r in raws], "outside the candidates", outside.id, len(outside), "SAM3", raw_labels.id, flush=True)

val = m.dataset(labels=[SAM3], frames=VAL_PICKS, gate=GATE, duplicate_iou=DUP)
done, total, started = 0, len(SEEDS) * (len(BUDGETS) * len(METHODS) - len(SKIP)), time.time()
for method in METHODS:
    for seed in SEEDS:
        picks = {}
        for n in BUDGETS:
            if (method, n) in SKIP:
                continue
            t = time.time()
            tags = {"m5": "step5", "method": method, "seed": seed, "n": n}
            labels = [SAM3, raw_labels] if method == "random_raw" else [SAM3]
            if method not in picks:
                picks[method] = selection(method, seed)
                print("SELECTION", method, seed, picks[method].id, flush=True)
            ds = m.dataset(labels=labels, frames=picks[method], top=n, gate=GATE, duplicate_iou=DUP)
            exp = reuse(tagged("export.yolo", tags), lambda: export.yolo(m, ds, classes=["forklift"], val=val, tags=tags))
            student = reuse(existing("yolo.train", [exp.id], epochs=50, imgsz=1280, batch=8, seed=seed, epoch_images=500),
                            lambda: yolo.train(m, exp, model=YOLO, epochs=50, imgsz=1280, batch=8, seed=seed,
                                               epoch_images=500, tags=tags))
            preds = reuse(existing("yolo.predict", [student.id, TEST_FRAMES.id], imgsz=1280, max_det=100, conf=0.001),
                          lambda: yolo.predict(m, student, TEST_FRAMES, imgsz=1280, classes=["forklift"], tags=tags))
            ev = reuse(existing("evaluate.coco", [preds.id, TRUTH.id]), lambda: evaluate.coco(m, preds, TRUTH, tags=tags))
            scores = dict(m.sql("SELECT name, round(value, 4) FROM metrics WHERE run_id = ?", [ev.id]).fetchall())
            done += 1
            print("RESULT", tags, f"boxes {len(ds.boxes)}", exp.id, student.id, ev.id,
                  f"AP50 {scores['mAP50']} mAP {scores['mAP50-95']} fp/empty {scores['fp_per_empty_frame']}",
                  f"[{done}/{total}, {(time.time() - t) / 60:.1f} min, {(time.time() - started) / 3600:.1f} h so far]",
                  flush=True)
