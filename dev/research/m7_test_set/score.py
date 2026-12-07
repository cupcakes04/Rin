"""M7 step 3a: SAM3 and stock scored on the checked test frames (ranks 0-150), and how wide the
spread of those scores is when the clips are resampled.

    uv run python dev/research/m7_test_set/score.py          # export, stock (GPU, a minute), scores, spread

The bootstrap resamples whole clips (frames of one clip aren't independent), the same draw for every
model, so a difference between two models is paired. Parts of day by the clip's start hour, as in 2b.
"""
import contextlib
import io
import json
import random
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

from rin import Master, evaluate, export
from rin.servants import yolo

HERE = Path(__file__).parent
TRUTH = "20261207-004943-human.annotate-3c62"   # all 312 test frames, the person's check
SAM3_RUN = "20261206-081935-sam3.concept-1022"  # SAM3 person on the test clips at 5 fps, floor 0.1
YOLO = "workspace/checkpoints/yolo/yolo26s.pt"
RESAMPLES = 1000
SEED = 0

m = Master("workspace/store")


def existing(step: str, inputs: list[str], **config) -> str | None:
    for run_id, cfg in m.sql("SELECT run_id, config FROM runs WHERE step = ? AND inputs = ? ORDER BY run_id DESC",
                             [step, inputs]).fetchall():
        if all(json.loads(cfg).get(k) == v for k, v in config.items()):
            return run_id
    return None


def part(hour: int) -> str:
    return "day" if 9 <= hour < 17 else "night" if hour >= 21 or hour < 6 else "twilight"


def season(month: int) -> str:
    return "summer 2020" if month >= 5 else "winter 2021"


def runs() -> tuple:
    truth = m.run(TRUTH)
    gid = existing("export.coco", [truth.id], classes=["person"], crowd={"crowd": "person"})
    gt = m.run(gid) if gid else export.coco(m, truth, classes=["person"], crowd={"crowd": "person"})
    preds = {"sam3": m.run(SAM3_RUN)}
    for size in (640, 1280):
        pid = existing("yolo.predict", [truth.id], classes=["person"], imgsz=size)
        preds[f"stock@{size}"] = m.run(pid) if pid else yolo.predict(m, YOLO, truth, imgsz=size, classes=["person"])
    for name, run in preds.items():
        if not existing("evaluate.coco", [run.id, gt.id]):
            evaluate.coco(m, run, gt, tags={"m7": "3a", "what": name})
    return gt, preds


def detections(doc: dict, run_id: str) -> dict[int, list]:
    """Per image id, the run's boxes in COCO form (pixels), as evaluate.coco builds them."""
    image_of = {(im["rin_media_id"], im["rin_frame_idx"]): im for im in doc["images"]}
    out = defaultdict(list)
    for media_id, idx, score, x0, y0, x1, y1 in m.sql(
            "SELECT media_id, frame_idx, score, x0, y0, x1, y1 FROM instances WHERE run_id = ? AND class = 'person'",
            [run_id]).fetchall():
        im = image_of.get((media_id, idx))
        if im is not None:
            w, h = im["width"], im["height"]
            out[im["id"]].append({"category_id": 1, "score": score,
                                  "bbox": [x0 * w, y0 * h, (x1 - x0) * w, (y1 - y0) * h]})
    return out


def ap(doc: dict, dets: dict[int, list], image_ids: list[int]) -> tuple[float, float]:
    """AP50 and mAP50-95 on `image_ids`, which may repeat (a resample): each copy gets its own id."""
    anns_of = defaultdict(list)
    for a in doc["annotations"]:
        anns_of[a["image_id"]].append(a)
    image_by_id = {im["id"]: im for im in doc["images"]}
    images, anns, ds = [], [], []
    for new, old in enumerate(image_ids, start=1):
        im = {**image_by_id[old], "id": new}
        images.append(im)
        anns += [{**a, "id": len(anns) + k + 1, "image_id": new} for k, a in enumerate(anns_of[old])]
        ds += [{**d, "image_id": new} for d in dets.get(old, [])]
    if not any(not a.get("iscrowd") for a in anns):
        return float("nan"), float("nan")
    if not ds:
        return 0.0, 0.0
    gt = COCO()
    gt.dataset = {"images": images, "annotations": anns, "categories": doc["categories"]}
    with contextlib.redirect_stdout(io.StringIO()):
        gt.createIndex()
        dt = gt.loadRes(ds)
        ev = COCOeval(gt, dt, "bbox")
        ev.params.maxDets = [1, 10, 100]
        ev.evaluate()
        ev.accumulate()
        ev.summarize()
    return float(ev.stats[1]), float(ev.stats[0])


def one_resample(args) -> dict[str, tuple[float, float]]:
    doc, dets, clips, seed = args
    rng = random.Random(seed)
    keys = sorted(clips)
    ids = [i for k in (rng.choice(keys) for _ in keys) for i in clips[k]]
    return {name: ap(doc, d, ids) for name, d in dets.items()}


def main() -> None:
    gt, preds = runs()
    doc = json.loads((m.layout.run_dir(gt.id) / "files" / "annotations.json").read_text())
    started = dict(m.sql("SELECT media_id, started_at FROM media WHERE media_id IN (SELECT DISTINCT media_id "
                         "FROM frame_sets WHERE run_id = ?)", [TRUTH]).fetchall())
    clips: dict[str, list[int]] = defaultdict(list)
    for im in doc["images"]:
        clips[im["rin_media_id"]].append(im["id"])
    dets = {name: detections(doc, run.id) for name, run in preds.items()}
    people = sum(not a.get("iscrowd") for a in doc["annotations"])
    print(f"TRUTH {gt.id}: {len(doc['images'])} frames, {len(clips)} clips, {people} people", flush=True)

    # Point scores, all frames and per group of clips.
    groups = {"all": list(clips)}
    for mid, t in started.items():
        groups.setdefault(part(t.hour), []).append(mid)
        groups.setdefault(season(t.month), []).append(mid)
    table = []
    for g, mids in groups.items():
        ids = [i for mid in mids for i in clips[mid]]
        n_people = sum(not a.get("iscrowd") and a["image_id"] in set(ids) for a in doc["annotations"])
        row = {"group": g, "clips": len(mids), "frames": len(ids), "people": n_people}
        for name, d in dets.items():
            row[name] = ap(doc, d, ids)[0]
        table.append(row)
        print("AP50", row, flush=True)

    # The spread: clips resampled with replacement, the same draw for every model.
    with ProcessPoolExecutor(max_workers=12) as pool:
        draws = list(pool.map(one_resample, [(doc, dets, dict(clips), SEED * 100_000 + k) for k in range(RESAMPLES)],
                              chunksize=20))
    spread = {}
    for name in dets:
        for j, metric in enumerate(("AP50", "mAP50-95")):
            v = np.array([d[name][j] for d in draws])
            spread[f"{name} {metric}"] = [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
    for a, b in (("sam3", "stock@640"), ("sam3", "stock@1280"), ("stock@640", "stock@1280")):
        v = np.array([d[a][0] - d[b][0] for d in draws])
        spread[f"{a} - {b} AP50"] = [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5)), float((v > 0).mean())]
    for k, v in spread.items():
        print("SPREAD", k, [round(x, 3) for x in v], flush=True)
    out = Path("workspace/research/m7_test_set/score_3a.json")
    out.write_text(json.dumps({"truth": gt.id, "preds": {k: r.id for k, r in preds.items()},
                               "table": table, "spread": spread, "resamples": RESAMPLES}, indent=1, default=str))
    print("WROTE", out, flush=True)


if __name__ == "__main__":
    if sys.argv[1:]:
        raise SystemExit("usage: score.py")
    main()
