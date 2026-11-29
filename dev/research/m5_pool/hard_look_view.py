"""M5 step 3: 30 pool candidates where SAM3 and the dataset disagree or SAM3 hesitates, for a person's look.

Three groups of 10, each a frame tag (the first look, look_view.py, was 30 random frames, mostly easy):
  borderline   SAM3's best forklift box scores 0.3-0.5 (where it hesitates)
  sam3_missed  the dataset has a forklift >= 32 px tall, SAM3's best box is below 0.3
  sam3_extra   SAM3 has a box above 0.5, the dataset has no forklift on that camera-frame at all
SAM3's boxes shown from 0.3; the dataset's forklift boxes >= 32 px as a read-only mark layer (they
include hidden forklifts, M5 step 2). Then:  uv run --project src/rin/viewer fiftyone app launch m5_pool_hard
"""
import json
from pathlib import Path

import numpy as np
import pyarrow as pa

from rin import Master, viewer

m = Master("workspace/store")
CANDS = m.run("20261128-160352-curate.dedupe-c39b")
SAM3 = m.run("20261128-161751-sam3.concept-119f")
MIN_H, PER_GROUP, SEED = 32, 10, 1

rows = m.sql("""SELECT s.media_id, s.frame_idx, d.path, d.width, d.height FROM frame_sets s JOIN media d USING (media_id)
                WHERE s.run_id = ? ORDER BY s.media_id, s.frame_idx""", [CANDS.id]).df()
best = dict(((a, b), s) for a, b, s in m.sql(
    "SELECT media_id, frame_idx, max(score) FROM instances WHERE run_id = ? GROUP BY ALL", [SAM3.id]).fetchall())

labels, groups, dataset_boxes = {}, {"borderline": [], "sam3_missed": [], "sam3_extra": []}, {}
for r in rows.itertuples():
    scene = Path(r.path).parent.parent
    if scene not in labels:
        labels[scene] = json.loads((Path("workspace") / scene / "ground_truth.json").read_text())
    cam = Path(r.path).stem
    fk = [np.array(o["2d bounding box visible"][cam], float) + [0, 0, 1, 1]
          for o in labels[scene][str(r.frame_idx)] if o["object type"] == "Forklift" and cam in o["2d bounding box visible"]]
    tall = [b for b in fk if b[3] - b[1] >= MIN_H]
    key, score = (r.media_id, int(r.frame_idx)), best.get((r.media_id, r.frame_idx), 0.0)
    dataset_boxes[key] = [{"media_id": key[0], "frame_idx": key[1], "reason": "dataset",
                           "x0": b[0] / r.width, "y0": b[1] / r.height, "x1": b[2] / r.width, "y1": b[3] / r.height}
                          for b in tall]
    if 0.3 <= score < 0.5:
        groups["borderline"].append(key)
    if tall and score < 0.3:
        groups["sam3_missed"].append(key)
    if score >= 0.5 and not fk:
        groups["sam3_extra"].append(key)

rng = np.random.default_rng(SEED)
picked = {}
for name, keys in groups.items():
    if len(keys) < PER_GROUP:
        raise ValueError(f"{name} has only {len(keys)} candidates, fewer than {PER_GROUP}")
    picked[name] = [keys[i] for i in rng.choice(len(keys), PER_GROUP, replace=False)]
    print(f"{name}: {len(keys)} of {len(rows)} candidates ({len(keys) / len(rows):.1%})")
order = [k for keys in picked.values() for k in keys]
if len(set(order)) != len(order):
    raise ValueError("a frame fell in two groups")

with m.writer(step="research.m5_pool_hard", inputs=[CANDS.id, SAM3.id],
              config={"groups": list(groups), "per_group": PER_GROUP, "seed": SEED, "min_height_px": MIN_H}) as w:
    w.write("frame_sets", pa.table({"media_id": [k[0] for k in order],
                                    "frame_idx": pa.array([k[1] for k in order], pa.int64()),
                                    "rank": pa.array(range(len(order)), pa.int64())}))
frames = m.run(w.run_id)
viewer.show(m, frames, name="m5_pool_hard", labels=[SAM3], label_scores=(0.3, 1.0), classes=("forklift",),
            marks={"dataset": [b for k in order for b in dataset_boxes[k]]},
            tags={name: [{"media_id": k[0], "frame_idx": k[1]} for k in keys] for name, keys in picked.items()})
print("FRAMES", frames.id)
