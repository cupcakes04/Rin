"""M7 step 4d: the curve's scores, with intervals from resampling the 24 test clips.

    uv run python dev/research/m7_students/report.py ltd     # every curve student and stock on LTD's labels (GPU, minutes)
    uv run python dev/research/m7_students/report.py test    # the checked test: points, per group, paired intervals (CPU)

The test part reuses step 3a's bootstrap (m7_test_set/score.py): whole clips resampled, the same draw for every
model, so differences are paired. A method's score at a budget is the mean of its 3 seeds, per resample too:
the interval is the clips' spread of that mean; seed luck is averaged over 3, not resampled. Writes workspace/research/m7_students/report.json.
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
from rin import evaluate  # noqa: E402
from rin.servants import yolo  # noqa: E402

METHODS = ("random_turns", "people_turns")
STOCK = "stock@640"
LTD_TRUTH = "20261207-082101-research.m7_ltd_truth_clips-1ed1"
LTD_COCO = "20261207-082102-export.coco-0428"


def students() -> dict[tuple, dict]:
    """(method, n, seed) -> the latest result line at the curve's imgsz; refuses a missing one."""
    found = {}
    for line in (OUT / "results.jsonl").read_text().splitlines():
        r = json.loads(line)
        if r["imgsz"] == IMGSZ_CURVE:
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
    doc, dets, clips, seed = args
    rng = random.Random(seed)
    keys = sorted(clips)
    ids = [i for k in (rng.choice(keys) for _ in keys) for i in clips[k]]
    return {name: score.ap(doc, d, ids)[0] for name, d in dets.items()}


def interval(v: np.ndarray) -> list[float]:
    return [round(float(np.percentile(v, 2.5)), 4), round(float(np.percentile(v, 97.5)), 4)]


def test() -> None:
    found = students()
    gt = m.run(TRUTH)
    doc = json.loads((m.layout.run_dir(gt.id) / "files" / "annotations.json").read_text())
    clips: dict[str, list[int]] = defaultdict(list)
    for im in doc["images"]:
        clips[im["rin_media_id"]].append(im["id"])
    dets = {f"{a} {n} {s}": score.detections(doc, r["predict"]) for (a, n, s), r in found.items()}
    dets[STOCK] = score.detections(doc, stock_predict(TRUTH_RUN))

    def mean_of(get, a, n):  # a method's score at a budget: the mean over its seeds
        return float(np.mean([get(f"{a} {n} {s}") for s in SEEDS]))

    # Points, all frames and per part of day and season.
    started = dict(m.sql("SELECT media_id, started_at FROM media WHERE media_id IN (SELECT DISTINCT media_id "
                         "FROM frame_sets WHERE run_id = ?)", [TRUTH_RUN]).fetchall())
    groups = {"all": list(clips)}
    for mid, t in started.items():
        groups.setdefault(score.part(t.hour), []).append(mid)
        groups.setdefault(score.season(t.month), []).append(mid)
    points = {}
    for g, mids in groups.items():
        ids = [i for mid in mids for i in clips[mid]]
        ap = {name: score.ap(doc, d, ids)[0] for name, d in dets.items()}
        points[g] = {"clips": len(mids), "frames": len(ids), STOCK: round(ap[STOCK], 4),
                     **{f"{a} {n}": round(mean_of(ap.get, a, n), 4) for a in METHODS for n in BUDGETS}}
        print("AP50", g, json.dumps(points[g]), flush=True)

    # Paired intervals: each method-budget against stock, and the two methods against each other.
    with ProcessPoolExecutor(max_workers=12) as pool:
        draws = list(pool.map(one_resample, [(doc, dets, dict(clips), k) for k in range(score.RESAMPLES)],
                              chunksize=20))
    spread = {}
    for n in BUDGETS:
        per = {a: np.array([mean_of(d.get, a, n) for d in draws]) for a in METHODS}
        stock = np.array([d[STOCK] for d in draws])
        for a in METHODS:
            spread[f"{a} {n}"] = interval(per[a])
            v = per[a] - stock
            spread[f"{a} {n} - stock"] = interval(v) + [round(float((v > 0).mean()), 3)]
        v = per["people_turns"] - per["random_turns"]
        spread[f"people - random {n}"] = interval(v) + [round(float((v > 0).mean()), 3)]
    spread[STOCK] = interval(np.array([d[STOCK] for d in draws]))
    seeds = {f"{a} {n}": [round(found[(a, n, s)]["AP50"], 4) for s in SEEDS] for a in METHODS for n in BUDGETS}
    for k, v in spread.items():
        print("SPREAD", k, v, flush=True)
    out = OUT / "report.json"
    out.write_text(json.dumps({"truth": gt.id, "imgsz": IMGSZ_CURVE, "resamples": score.RESAMPLES, "points": points,
                               "spread": spread, "seeds": seeds}, indent=1))
    print("WROTE", out, flush=True)


if __name__ == "__main__":
    if sys.argv[1:] == ["ltd"]:
        ltd()
    elif sys.argv[1:] == ["test"]:
        test()
    else:
        raise SystemExit("usage: report.py ltd | test")
