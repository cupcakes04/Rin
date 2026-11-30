"""M5 step 5: a person's spot-check of what each method picked (carried-in row, audit 2026-11-26 §3.6).

20 frames at random from the first 500 of each seed-0 ranking: kcenter, kmeans_stratified, top
motion, and random in turns as the reference (random over raw frames looks the same). Each group
is a frame tag; a frame in two rankings carries both tags. SAM3's forklift boxes shown from 0.3
(training keeps those >= 0.5). Then:  uv run --project src/rin/viewer fiftyone app launch m5_spot_check
"""
import numpy as np
import pyarrow as pa

from rin import Master, viewer

m = Master("workspace/store")
SAM3 = m.run("20261128-161751-sam3.concept-119f")
RANKINGS = {"random_in_turns": "20261129-163000-curate.select-5d89", "kcenter": "20261129-164447-curate.select-61a8",
            "kmeans_stratified": "20261129-165811-curate.select-4139", "top_motion": "20261129-171130-curate.top-819c"}
PER_GROUP, FIRST, SEED = 20, 500, 0

rng = np.random.default_rng(SEED)
picked = {}
for name, run_id in RANKINGS.items():
    keys = m.sql("SELECT media_id, frame_idx FROM frame_sets WHERE run_id = ? AND rank < ? ORDER BY rank",
                 [run_id, FIRST]).fetchall()
    if len(keys) != FIRST:
        raise ValueError(f"{run_id} ranks {len(keys)} frames, not {FIRST}")
    picked[name] = [keys[i] for i in sorted(rng.choice(FIRST, PER_GROUP, replace=False))]
order = list(dict.fromkeys(k for keys in picked.values() for k in keys))  # in group order, each frame once

with m.writer(step="research.m5_spot_check", inputs=[*RANKINGS.values(), SAM3.id],
              config={"groups": list(RANKINGS), "per_group": PER_GROUP, "first": FIRST, "seed": SEED}) as w:
    w.write("frame_sets", pa.table({"media_id": [k[0] for k in order],
                                    "frame_idx": pa.array([k[1] for k in order], pa.int64()),
                                    "rank": pa.array(range(len(order)), pa.int64())}))
frames = m.run(w.run_id)
viewer.show(m, frames, name="m5_spot_check", labels=[SAM3], label_scores=(0.3, 1.0), classes=("forklift",),
            tags={name: [{"media_id": k[0], "frame_idx": k[1]} for k in keys] for name, keys in picked.items()})
print("FRAMES", frames.id, len(order), "frames")
