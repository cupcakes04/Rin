"""Does M5's verdict hold on moving forklifts alone? W020's AP50 with its parked forklifts as ignore regions.

    uv run python dev/research/m5_curve/parked.py

A forklift is parked when its 3D location never changes over the scene's clip (from
`ground_truth.json`). Each checked W020 forklift box is matched to the dataset's box of the same
frame (the dataset's box is the full extent, the checked one the visible part: most of the checked
box inside it, best IoU among those); a box on a parked forklift becomes an ignore region, so a
detection on it neither scores nor counts against. W015 is left out: both its forklifts are parked.
Reads the store only; writes nothing.
"""
import contextlib
import copy
import io
import json
import statistics as st
from collections import defaultdict
from pathlib import Path

import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

from rin import Master

m = Master("workspace/store")
TRUTH = "20261128-131834-export.coco-b9ed"          # the checked test truth, as COCO
DATASET = "20261128-113629-truth.smartspaces-fbeb"   # the dataset's boxes on the same frames, with object ids
SCENE = Path("workspace/media/smartspaces/d38193be60906679124732a4be9a6516821e2bed/MTMC_Tracking_2026/val/Warehouse_020")
METHODS = {"random_raw": "random over raw frames", "random": "random in turns",
           "forklift_turns": "forklift frames, in turns", "forklift_pool": "forklift frames, no turns"}

gt3d = json.loads((SCENE / "ground_truth.json").read_text())
where = defaultdict(set)
for objs in gt3d.values():
    for o in objs:
        if o["object type"] == "Forklift":
            where[o["object id"]].add(tuple(o["3d location"]))
parked = {int(i) for i, spots in where.items() if len(spots) == 1}
print(f"W020 forklifts: {len(where)}, parked: {sorted(parked)}")

doc = json.loads((m.layout.run_dir(TRUTH) / "files" / "annotations.json").read_text())
site = dict(m.sql("SELECT media_id, site FROM media").fetchall())
w020 = {im["id"]: im for im in doc["images"] if site[im["rin_media_id"]].endswith("Warehouse_020")}
data = defaultdict(list)
for mid, idx, x0, y0, x1, y1, tid in m.sql("""SELECT media_id, frame_idx, x0, y0, x1, y1, track_id FROM instances
                                             WHERE run_id = ? AND class = 'forklift'""", [DATASET]).fetchall():
    data[(mid, idx)].append((np.array([x0, y0, x1, y1]), tid))


def object_of(ann: dict, im: dict):
    x, y, w, h = ann["bbox"]
    b = np.array([x / im["width"], y / im["height"], (x + w) / im["width"], (y + h) / im["height"]])
    best, best_iou = None, 0.0
    for d, tid in data[(im["rin_media_id"], im["rin_frame_idx"])]:
        iw, ih = max(0, min(b[2], d[2]) - max(b[0], d[0])), max(0, min(b[3], d[3]) - max(b[1], d[1]))
        inter, area_b = iw * ih, (b[2] - b[0]) * (b[3] - b[1])
        iou = inter / (area_b + (d[2] - d[0]) * (d[3] - d[1]) - inter)
        if inter >= 0.8 * area_b and iou > best_iou:
            best, best_iou = tid, iou
    return best


def truth(ignore_parked: bool):
    d = copy.deepcopy(doc)
    d["images"] = list(w020.values())
    anns, counts = [], defaultdict(int)
    for a in d["annotations"]:
        if a["image_id"] not in w020:
            continue
        if not a["iscrowd"]:
            tid = object_of(a, w020[a["image_id"]])
            kind = "unmatched" if tid is None else ("parked" if int(tid) in parked else "moving")
            counts[kind] += 1
            if ignore_parked and kind == "parked":
                a = {**a, "iscrowd": 1}
        anns.append(a)
    d["annotations"] = anns
    c = COCO()
    c.dataset = d
    with contextlib.redirect_stdout(io.StringIO()):
        c.createIndex()
    return c, dict(counts)


def ap50(coco: COCO, evaluation: str) -> float:
    preds = m.run(evaluation).inputs[0]
    rename = json.loads(m.sql("SELECT config FROM runs WHERE run_id = ?", [evaluation]).fetchall()[0][0]).get("rename") or {}
    by_key = {(im["rin_media_id"], im["rin_frame_idx"]): im for im in w020.values()}
    dets = []
    for mid, idx, cls, score, x0, y0, x1, y1 in m.sql(
            "SELECT media_id, frame_idx, class, score, x0, y0, x1, y1 FROM instances WHERE run_id = ?", [preds]).fetchall():
        im = by_key.get((mid, idx))
        if im is None or rename.get(cls, cls) != "forklift":
            continue
        dets.append({"image_id": im["id"], "category_id": 1, "score": score,
                     "bbox": [x0 * im["width"], y0 * im["height"], (x1 - x0) * im["width"], (y1 - y0) * im["height"]]})
    with contextlib.redirect_stdout(io.StringIO()):
        e = COCOeval(coco, coco.loadRes(dets), "bbox")
        e.params.maxDets = [1, 10, 100]
        e.evaluate()
        e.accumulate()
        e.summarize()
    return float(e.stats[1])


all_gt, counts = truth(False)
moving_gt, _ = truth(True)
print(f"checked W020 forklift boxes: {counts}")

evals = {}
for run_id, tags in m.sql("SELECT run_id, tags FROM runs WHERE step = 'evaluate.coco' ORDER BY run_id").fetchall():
    t = json.loads(tags or "{}")
    if t.get("m5") == "step5" and t.get("method") in METHODS:
        evals[(t["method"], t["n"], t["seed"])] = run_id
    if t.get("m5") == "step2":
        evals[(t["what"], 0, 0)] = run_id

print("\n| Method | N | W020, all forklifts | W020, moving only |\n|---|---|---|---|")
for name in ("stock truck as forklift", "sam3 forklift"):
    print(f"| {name} | | {ap50(all_gt, evals[(name, 0, 0)]):.3f} | {ap50(moving_gt, evals[(name, 0, 0)]):.3f} |")
for meth, label in METHODS.items():
    for n in sorted({k[1] for k in evals if k[0] == meth}):
        runs = [evals[(meth, n, s)] for s in (0, 1, 2) if (meth, n, s) in evals]
        a = [ap50(all_gt, r) for r in runs]
        b = [ap50(moving_gt, r) for r in runs]
        print(f"| {label} | {n} | {st.mean(a):.3f} [{min(a):.2f}–{max(a):.2f}] | {st.mean(b):.3f} [{min(b):.2f}–{max(b):.2f}] |")
