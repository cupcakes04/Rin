"""evaluate.coco: COCO's box evaluation (pycocotools) of a predictions run against an
export.coco run. Crowd regions (`iscrowd = 1`, D-34) neither reward nor punish a detection.

Metrics (over all classes): mAP50-95, mAP50, mAP75, mAP_small / _medium / _large (COCO's
sizes: under 32² px, up to 96² px, above), AR1, AR10, AR100 and AR by size, and fp_per_empty_frame:
boxes scoring at least 0.5 on frames with no box and no crowd region, per such frame. A size
with no checked box has no mAP; that row is left out rather than stored as COCO's -1.
A predictions run with no box on the truth frames scores 0 on every metric (a weak student can draw
none).
"""

from __future__ import annotations

import contextlib
import io
import json
from typing import Any

import pyarrow as pa
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

from rin.dataset import frame_set_of
from rin.master import Master
from rin.run import Run

STATS = ["mAP50-95", "mAP50", "mAP75", "mAP_small", "mAP_medium", "mAP_large",
         "AR1", "AR10", "AR100", "AR_small", "AR_medium", "AR_large"]
"""COCOeval.stats, in its order."""
EMPTY_FRAME_SCORE = 0.5
"""The confidence above which a box on an empty frame counts as a false positive."""


def coco(m: Master, predictions: Run, truth: Run, *, rename: dict[str, str] | None = None,
         tags: dict[str, Any] | None = None) -> Run:
    """Score `predictions` (an instances run, e.g. yolo.predict, made on every truth frame)
    against `truth` (an export.coco run).

    rename: predicted class -> truth class, for a model whose names differ from the truth's, e.g.
            {"truck": "forklift"} to score stock COCO weights on forklifts. Each target must be a
            truth class; it is stored in the run's config. Without it, a predicted class the truth
            doesn't know is refused."""
    if truth.step != "export.coco":
        raise TypeError(f"truth must be an export.coco run; {truth.id} is {truth.step}")
    if "instances" not in predictions.tables:
        raise TypeError(f"predictions must be a run with boxes; {predictions.id} wrote {predictions.tables}")
    doc = json.loads((m.layout.run_dir(truth.id) / "files" / "annotations.json").read_text())
    image_of = {(im["rin_media_id"], im["rin_frame_idx"]): im for im in doc["images"]}
    category = {c["name"]: c["id"] for c in doc["categories"]}
    if not any(not a.get("iscrowd") for a in doc["annotations"]):
        raise ValueError(f"{truth.id} holds no box outside an ignore region: there is nothing to score")
    rename = dict(rename or {})
    if any(not isinstance(k, str) or v not in category for k, v in rename.items()):
        raise ValueError(f"rename must map predicted classes to truth classes {sorted(category)}, got {rename}")

    fs = frame_set_of(m, predictions)  # its own frame set (a derived run), else the one it was given
    if fs is None:
        raise ValueError(f"{predictions.id} has no frame set of its own or among its inputs: "
                         "which frames it was asked about can't be told")
    predicted = set(m.sql("SELECT media_id, frame_idx FROM frame_sets WHERE run_id = ?", [fs]).fetchall())
    unseen = [k for k in image_of if k not in predicted]
    if unseen:
        raise ValueError(f"{len(unseen)} truth frames were not given to {predictions.id}, e.g. {unseen[:3]}")
    rows = [
        (media_id, idx, rename.get(cls, cls), *rest)
        for media_id, idx, cls, *rest in m.sql(
            "SELECT media_id, frame_idx, class, score, x0, y0, x1, y1 FROM instances WHERE run_id = ?", [predictions.id]
        ).fetchall()
    ]
    other = sorted({r[2] for r in rows} - set(category))
    if other:
        raise ValueError(f"{predictions.id} has boxes of classes {other}; truth knows {sorted(category)}")
    if any(r[3] is None for r in rows):
        raise ValueError(f"{predictions.id} has boxes without a score; COCO's evaluation ranks by score")
    dets = []
    for media_id, idx, cls, score, x0, y0, x1, y1 in rows:
        im = image_of.get((media_id, idx))
        if im is None:
            continue  # predicted on a frame the truth doesn't hold
        w, h = im["width"], im["height"]
        dets.append({"image_id": im["id"], "category_id": category[cls], "score": score,
                     "bbox": [x0 * w, y0 * h, (x1 - x0) * w, (y1 - y0) * h]})
    printed = io.StringIO()
    if dets:
        gt = COCO()
        gt.dataset = doc
        with contextlib.redirect_stdout(io.StringIO()):
            gt.createIndex()
            dt = gt.loadRes(dets)
        ev = COCOeval(gt, dt, "bbox")
        ev.params.maxDets = [1, 10, 100]
        with contextlib.redirect_stdout(printed):
            ev.evaluate()
            ev.accumulate()
            ev.summarize()
        values = {name: float(v) for name, v in zip(STATS, ev.stats, strict=True) if v >= 0}
    else:  # no box on any truth frame (a weak student can draw none): every score is 0, as COCO would give
        areas = [a["area"] for a in doc["annotations"] if not a.get("iscrowd")]
        has = {"small": any(a < 32**2 for a in areas), "medium": any(32**2 <= a <= 96**2 for a in areas),
               "large": any(a > 96**2 for a in areas)}
        values = {name: 0.0 for name in STATS if name.split("_")[-1] not in has or has[name.split("_")[-1]]}
        print(f"evaluate.coco: {predictions.id} has no box on the truth frames; it scores 0")

    empty = {im["id"] for im in doc["images"]} - {a["image_id"] for a in doc["annotations"]}
    if empty:
        wrong = sum(d["score"] >= EMPTY_FRAME_SCORE and d["image_id"] in empty for d in dets)
        values["fp_per_empty_frame"] = wrong / len(empty)

    config = {"empty_frame_score": EMPTY_FRAME_SCORE, "max_dets": 100, "rename": rename}
    with m.writer(step="evaluate.coco", config=config, inputs=[predictions.id, truth.id], tags=tags) as w:
        w.write("metrics", pa.table({
            "name": list(values), "class": pa.nulls(len(values), pa.string()),
            "value": pa.array(list(values.values()), pa.float64()),
        }))
        print(printed.getvalue(), end="")
        print(f"evaluate.coco: mAP50-95 {values['mAP50-95']:.3f}, mAP50 {values['mAP50']:.3f}"
              + (f", {values['fp_per_empty_frame']:.2f} false positives per empty frame" if "fp_per_empty_frame" in values else ""))
    return m.run(w.run_id)
