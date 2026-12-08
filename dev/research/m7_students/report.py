"""M7 step 4d: the curve's scores, with intervals that resample both the test clips and the seeds.

    uv run python dev/research/m7_students/report.py ltd     # every curve student and stock on LTD's labels (GPU, minutes)
    uv run python dev/research/m7_students/report.py test    # the checked test: points, per group, intervals (CPU)

Students are the per-camera curve's (`stream: camera`, 2026-12-08). The test part scores every model four ways:
  - truth: as filed, or with people under FAR_PX tall as ignore regions too (the crowd edge two checks disagreed
    on, m7_test_set 2e: every person both checks kept is >= 17.5 px; 27 of the 35 they disagreed on are < 16 px);
  - boxes: all a model kept, or only those >= 0.1, SAM3's floor (audit 2026-12-07 §2.1: YOLO's tail down to 0.001
    adds AP that SAM3, stored from 0.1, could not earn).
Intervals (step 3a's bootstrap, m7_test_set/score.py): each draw resamples the 24 test clips, the same draw for
every model, so differences are paired, and for each method and budget draws its 3 seeds with replacement, so seed
luck is in the interval too (audit §2.2). Writes workspace/research/m7_students/report.json.
"""
import json
import random
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1] / "m7_test_set"))
import score  # noqa: E402  (step 3a's bootstrap: ap, detections, part, season)
from curve import BUDGETS, IMGSZ_CURVE, OUT, SEEDS, TRUTH, TRUTH_RUN  # noqa: E402
from pool import existing, m  # noqa: E402
from rin import evaluate, export  # noqa: E402
from rin.servants import yolo  # noqa: E402

METHODS = ("random_turns", "people_turns")
STOCK, SAM3 = "stock@640", "sam3"
SAM3_RUN = "20261206-081935-sam3.concept-1022"  # SAM3 person on the test clips, floor 0.1 (3a)
FAR_PX, FLOOR = 16, 0.1
TRUTHS = ("as filed", f"under {FAR_PX} px ignored")
BOXES = ("all", f">= {FLOOR}")
LTD_TRUTH = "20261207-082101-research.m7_ltd_truth_clips-1ed1"
LTD_COCO = "20261207-082102-export.coco-0428"


def students() -> dict[tuple, dict]:
    """(method, n, seed) -> the latest result line at the curve's imgsz; refuses a missing one."""
    found = {}
    for line in (OUT / "results.jsonl").read_text().splitlines():
        r = json.loads(line)
        if r["imgsz"] == IMGSZ_CURVE and r.get("stream") == "camera":
            found[(r["selection"], r["n"], r["seed"])] = r
    missing = [(a, n, s) for a in METHODS for n in BUDGETS for s in SEEDS if (a, n, s) not in found]
    if missing:
        raise RuntimeError(f"{len(missing)} curve students have no result yet, e.g. {missing[:3]}")
    return found


def stock_predict(frames_id: str) -> str:
    pid = existing("yolo.predict", [frames_id], classes=["person"], imgsz=640)
    if pid is None:
        raise RuntimeError(f"no stock@640 prediction on {frames_id}")
    return pid


def ltd() -> None:
    truth, gt = m.run(LTD_TRUTH), m.run(LTD_COCO)
    rows = {}
    for key, r in sorted(students().items()):
        st = m.run(r["train"])
        pid = existing("yolo.predict", [st.id, truth.id], imgsz=IMGSZ_CURVE)
        preds = m.run(pid) if pid else yolo.predict(m, st, truth, imgsz=IMGSZ_CURVE, classes=["person"])
        eid = existing("evaluate.coco", [preds.id, gt.id])
        ev = m.run(eid) if eid else evaluate.coco(m, preds, gt, tags={"m7": "4d", "what": "ltd"})
        rows[key] = dict(m.sql("SELECT name, value FROM metrics WHERE run_id = ?", [ev.id]).fetchall())["mAP50"]
    pid = existing("yolo.predict", [truth.id], classes=["person"], imgsz=640)
    preds = m.run(pid) if pid else yolo.predict(m, "workspace/checkpoints/yolo/yolo26s.pt", truth, imgsz=640,
                                                classes=["person"])
    eid = existing("evaluate.coco", [preds.id, gt.id])
    ev = m.run(eid) if eid else evaluate.coco(m, preds, gt, tags={"m7": "4d", "what": "ltd"})
    stock = dict(m.sql("SELECT name, value FROM metrics WHERE run_id = ?", [ev.id]).fetchall())["mAP50"]
    table = {f"{a} {n}": round(float(np.mean([rows[(a, n, s)] for s in SEEDS])), 4) for a in METHODS for n in BUDGETS}
    out = {"stock@640": round(stock, 4), "seed_mean_AP50": table}
    print("LTD", json.dumps(out), flush=True)
    (OUT / "ltd.json").write_text(json.dumps(out, indent=1))


def one_resample(args) -> dict[str, float]:
    """One draw: the clips resampled; every model's AP50 on them, for each truth (all boxes only)."""
    docs, dets, clips, seed = args
    rng = random.Random(seed)
    keys = sorted(clips)
    ids = [i for k in (rng.choice(keys) for _ in keys) for i in clips[k]]
    return {(t, name): score.ap(docs[t], d, ids)[0] for t in docs for name, d in dets.items()}


def interval(v: np.ndarray) -> list[float]:
    return [round(float(np.percentile(v, 2.5)), 4), round(float(np.percentile(v, 97.5)), 4)]


def truth_docs() -> dict[str, dict]:
    gt = m.run(TRUTH)
    far = existing("export.coco", [TRUTH_RUN], min_height_px=FAR_PX)
    far = m.run(far) if far else export.coco(m, m.run(TRUTH_RUN), classes=["person"], crowd={"crowd": "person"},
                                             min_height_px=FAR_PX, tags={"m7": "4d", "what": "far band ignored"})
    return {t: json.loads((m.layout.run_dir(r.id) / "files" / "annotations.json").read_text())
            for t, r in zip(TRUTHS, (gt, far))}


def test() -> None:
    found = students()
    docs = truth_docs()
    doc = docs[TRUTHS[0]]  # the images are the same in both
    clips: dict[str, list[int]] = defaultdict(list)
    for im in doc["images"]:
        clips[im["rin_media_id"]].append(im["id"])
    dets = {f"{a} {n} {s}": score.detections(doc, r["predict"]) for (a, n, s), r in found.items()}
    dets[STOCK] = score.detections(doc, stock_predict(TRUTH_RUN))
    dets[SAM3] = score.detections(doc, SAM3_RUN)
    floored = {name: {k: [x for x in v if x["score"] >= FLOOR] for k, v in d.items()} for name, d in dets.items()}

    def mean_of(get, a, n, seeds=SEEDS):  # a method's score at a budget: the mean over its seeds
        return float(np.mean([get(f"{a} {n} {s}") for s in seeds]))

    # Points: every truth x boxes, all frames and per part of day and season; AP50 and mAP50-95.
    started = dict(m.sql("SELECT media_id, started_at FROM media WHERE media_id IN (SELECT DISTINCT media_id "
                         "FROM frame_sets WHERE run_id = ?)", [TRUTH_RUN]).fetchall())
    groups = {"all": list(clips)}
    for mid, t in started.items():
        groups.setdefault(score.part(t.hour), []).append(mid)
        groups.setdefault(score.season(t.month), []).append(mid)
    points = {}
    for t, d_truth in docs.items():
        for b, models in zip(BOXES, (dets, floored)):
            for g, mids in groups.items():
                ids = [i for mid in mids for i in clips[mid]]
                both = {name: score.ap(d_truth, d, ids) for name, d in models.items()}
                for k, metric in enumerate(("AP50", "mAP50-95")):
                    row = {"clips": len(mids), "frames": len(ids), STOCK: round(both[STOCK][k], 4),
                           SAM3: round(both[SAM3][k], 4),
                           **{f"{a} {n}": round(mean_of(lambda x: both[x][k], a, n), 4)
                              for a in METHODS for n in BUDGETS}}
                    points[f"{t} | {b} | {metric} | {g}"] = row
                print("RESULT points", t, "|", b, "|", g, json.dumps({x: points[f"{t} | {b} | AP50 | {g}"][x]
                                                               for x in (STOCK, SAM3, "random_turns 25",
                                                                         "people_turns 25", "people_turns 500")}),
                      flush=True)

    # Intervals: clips and seeds resampled; paired across models through the shared clip draw.
    with ProcessPoolExecutor(max_workers=12) as pool:
        draws = []
        for d in pool.map(one_resample, [(docs, {k: v for k, v in dets.items() if k != SAM3}, dict(clips), k)
                                          for k in range(score.RESAMPLES)], chunksize=10):
            draws.append(d)
            if len(draws) % 50 == 0:
                print(f"RESULT draws {len(draws)}/{score.RESAMPLES}", flush=True)
    rng = np.random.default_rng(0)
    spread = {}
    for t in TRUTHS:
        stock = np.array([d[(t, STOCK)] for d in draws])
        spread[f"{t} | {STOCK}"] = interval(stock)
        for n in BUDGETS:
            per = {a: np.array([mean_of(lambda x: d[(t, x)], a, n, rng.choice(SEEDS, len(SEEDS))) for d in draws])
                   for a in METHODS}
            for a in METHODS:
                spread[f"{t} | {a} {n}"] = interval(per[a])
                v = per[a] - stock
                spread[f"{t} | {a} {n} - stock"] = interval(v) + [round(float((v > 0).mean()), 3)]
            v = per["people_turns"] - per["random_turns"]
            spread[f"{t} | people - random {n}"] = interval(v) + [round(float((v > 0).mean()), 3)]
    seeds = {f"{a} {n}": [round(found[(a, n, s)]["AP50"], 4) for s in SEEDS] for a in METHODS for n in BUDGETS}
    for k, v in spread.items():
        print("SPREAD", k, v, flush=True)
    out = OUT / "report.json"
    out.write_text(json.dumps({"truth": TRUTH, "far_px": FAR_PX, "floor": FLOOR, "imgsz": IMGSZ_CURVE,
                               "resamples": score.RESAMPLES, "points": points, "spread": spread, "seeds": seeds},
                              indent=1))
    print("WROTE", out, flush=True)


if __name__ == "__main__":
    if sys.argv[1:] == ["ltd"]:
        ltd()
    elif sys.argv[1:] == ["test"]:
        test()
    else:
        raise SystemExit("usage: report.py ltd | test")
