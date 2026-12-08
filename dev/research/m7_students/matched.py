"""M7 step 4d: idle-clip boxes with each model's cut matched by recall, so stock isn't flattered by a fixed 0.5
(at 0.5 stock finds a quarter of the checked test's people, the students about three quarters).

    uv run python dev/research/m7_students/matched.py   # CPU, seconds; writes workspace/research/m7_students/matched.json

For 50 / 70 / 80% recall on the 312 checked frames, the score cut each 500-frame student (both methods, 3 seeds,
the per-camera curve) and stock@640 needs, and their boxes at or above it on the idle clips, per idle hour. Raw
counts: the person judged only the students' boxes at 0.5 (idle_check.py).

A person is found by a box at IoU >= 0.5, matched greedily by score per frame (COCO's order); people in crowd
regions are not counted. Greedy in score order means a box's match doesn't depend on the cut, so each person gets
the score of the box that finds them, and recall at a cut is a count.
"""
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1] / "m7_test_set"))
import score  # noqa: E402  (step 3a's helpers)
from curve import OUT, TRUTH, TRUTH_RUN  # noqa: E402
from pool import m  # noqa: E402
from report import stock_predict, students  # noqa: E402

RECALLS, MATCH = (0.5, 0.7, 0.8), 0.5


def iou(a: list, b: list) -> float:  # COCO xywh
    ix = max(0.0, min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1]))
    inter = ix * iy
    return inter / (a[2] * a[3] + b[2] * b[3] - inter)


def found_at(doc: dict, dets: dict[int, list]) -> np.ndarray:
    """Per checked person (crowds left out), the score of the box that finds them, or 0 if none does."""
    people: dict[int, list] = {}
    for a in doc["annotations"]:
        if not a.get("iscrowd"):
            people.setdefault(a["image_id"], []).append(a["bbox"])
    out = []
    for im in doc["images"]:
        truth = people.get(im["id"], [])
        taken = [0.0] * len(truth)
        for d in sorted(dets.get(im["id"], []), key=lambda d: -d["score"]):
            best = max(range(len(truth)), key=lambda k: -1 if taken[k] else iou(d["bbox"], truth[k]), default=None)
            if best is not None and not taken[best] and iou(d["bbox"], truth[best]) >= MATCH:
                taken[best] = d["score"]
        out += taken
    return np.array(out)


def main() -> None:
    doc = json.loads((m.layout.run_dir(m.run(TRUTH).id) / "files" / "annotations.json").read_text())
    idle = json.loads((OUT / "idle_camera.json").read_text())
    test_preds = {f"{a} seed {s}": r["predict"] for (a, n, s), r in students().items() if n == 500}
    test_preds["stock@640"] = stock_predict(TRUTH_RUN)
    out = {"idle_hours": idle["idle_hours"], "match_iou": MATCH, "models": {}}
    for name, pid in sorted(test_preds.items()):
        found = found_at(doc, score.detections(doc, pid))
        row = {"recall_at_0.5": round(float((found >= 0.5).mean()), 3), "people": len(found)}
        for r in RECALLS:
            need = math.ceil(r * len(found))
            hits = np.sort(found[found > 0])[::-1]
            if need > len(hits):
                row[f"{r:.0%}"] = None  # never reached at any score the run kept
                continue
            cut = float(hits[need - 1])
            (n,) = m.sql("SELECT count(*) FROM instances WHERE run_id = ? AND score >= ?",
                         [idle["students"][name]["predict"], cut]).fetchall()[0]
            row[f"{r:.0%}"] = {"cut": round(cut, 4), "idle_boxes": n, "per_idle_hour": round(n / idle["idle_hours"], 1)}
        out["models"][name] = row
        print(name, json.dumps(row), flush=True)
    (OUT / "matched.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
