"""M5 step 2: the person's check of the 300 test frames (D-30, D-42), starting from Smart Spaces' forklift boxes.

Starts from the dataset's forklift boxes at least 32 px tall; SAM3's boxes above 0.5 shown as a hint
layer; marks on the dataset boxes most likely hidden: at least half behind a nearer labelled object
(from the 3D locations), or with no SAM3 box above 0.5 at IoU >= 0.3. Frames with a mark are tagged
"maybe_hidden". Then, in a terminal:  uv run --project src/rin/viewer fiftyone app launch m5_test_check
"""
import json
from pathlib import Path

import numpy as np

from rin import Master, viewer

m = Master("workspace/store")
REV = "d38193be60906679124732a4be9a6516821e2bed"
FRAMES = m.run("20261128-113621-curate.random-0390")
TRUTH = m.run("20261128-113629-truth.smartspaces-fbeb")
SAM3 = m.run("20261128-114018-sam3.concept-ca31")
MIN_H = 32

rows = m.sql("""SELECT s.media_id, s.frame_idx, d.path, d.width, d.height FROM frame_sets s JOIN media d USING (media_id)
                WHERE s.run_id = ?""", [FRAMES.id]).df()
sam = m.sql("SELECT media_id, frame_idx, x0, y0, x1, y1 FROM instances WHERE run_id = ? AND score > 0.5", [SAM3.id]).df()
labels, centres = {}, {}


def iou(a, b):
    ix = np.clip(np.minimum(a[2], b[:, 2]) - np.maximum(a[0], b[:, 0]), 0, None)
    iy = np.clip(np.minimum(a[3], b[:, 3]) - np.maximum(a[1], b[:, 1]), 0, None)
    inter = ix * iy
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]) - inter)


marks = []
for r in rows.itertuples():
    scene = Path(r.path).parent.parent
    if scene not in labels:
        labels[scene] = json.loads((Path("workspace") / scene / "ground_truth.json").read_text())
        cal = json.loads((Path("workspace") / scene / "calibration.json").read_text())
        centres[scene] = {s["id"]: -np.array(s["extrinsicMatrix"])[:, :3].T @ np.array(s["extrinsicMatrix"])[:, 3]
                          for s in cal["sensors"] if s.get("type") == "camera"}
    cam = Path(r.path).stem
    c = centres[scene][cam]
    objs = [(np.linalg.norm(np.array(o["3d location"]) - c), o["object type"],
             np.array(o["2d bounding box visible"][cam], float) + [0, 0, 1, 1])
            for o in labels[scene][str(r.frame_idx)] if cam in o["2d bounding box visible"]]
    s = sam[(sam.media_id == r.media_id) & (sam.frame_idx == r.frame_idx)][["x0", "y0", "x1", "y1"]].to_numpy()
    s = s * [r.width, r.height, r.width, r.height]
    for dist, kind, b in objs:
        if kind != "Forklift" or b[3] - b[1] < MIN_H:
            continue
        hidden = np.zeros((int(b[3] - b[1]), int(b[2] - b[0])), bool)
        for d2, _, b2 in objs:
            if d2 < dist:
                x0, y0 = int(max(b2[0], b[0]) - b[0]), int(max(b2[1], b[1]) - b[1])
                x1, y1 = int(min(b2[2], b[2]) - b[0]), int(min(b2[3], b[3]) - b[1])
                if x1 > x0 and y1 > y0:
                    hidden[y0:y1, x0:x1] = True
        reasons = []
        if hidden.mean() >= 0.5:
            reasons.append(f"{hidden.mean():.0%} behind nearer")
        if not len(s) or iou(b, s).max() < 0.3:
            reasons.append("no SAM3")
        if reasons:
            marks.append({"media_id": r.media_id, "frame_idx": int(r.frame_idx), "reason": " + ".join(reasons),
                          "x0": b[0] / r.width, "y0": b[1] / r.height, "x1": b[2] / r.width, "y1": b[3] / r.height})

print(f"{len(marks)} marked boxes on {len({(b['media_id'], b['frame_idx']) for b in marks})} frames")
viewer.show(m, FRAMES, name="m5_test_check", draw="checked", classes=("forklift", "unsure"),
            start_from=TRUTH, start_above=0.0, start_where=f"class = 'forklift' AND h_px >= {MIN_H}",
            labels=[SAM3], label_scores=(0.5, 1.0), marks={"maybe_hidden": marks}, tags={"maybe_hidden": marks})
