"""M5 step 3: what the pool and val chains kept, per scene.

    uv run python dev/research/m5_pool/measure.py <pool frames> <pool cands> <val frames> <val cands> <sam3 run>

Per scene: sampled frames, candidates after dedupe, the share of candidates with a forklift at least
32 px tall by the dataset's own boxes (an over-count: they include hidden forklifts, M5 step 2), and
the share with a SAM3 box above 0.5.
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

from rin import Master

m = Master("workspace/store")
pool_frames, pool_cands, val_frames, val_cands, sam_id = sys.argv[1:6]
MIN_H = 32


def per_scene(frame_set: str):
    return m.sql("""SELECT d.site, d.path, d.height, s.media_id, s.frame_idx FROM frame_sets s JOIN media d USING (media_id)
                    WHERE s.run_id = ?""", [frame_set]).df()


sam = {(r[0], r[1]) for r in m.sql("SELECT DISTINCT media_id, frame_idx FROM instances WHERE run_id = ? AND score > 0.5",
                                   [sam_id]).fetchall()}
labels: dict[Path, dict] = {}
print("split\tscene\tframes\tcands\tkept\tforklift(dataset)\tforklift(SAM3>0.5)")
for split, fs, cs in (("pool", pool_frames, pool_cands), ("val", val_frames, val_cands)):
    frames, cands = per_scene(fs), per_scene(cs)
    for site, g in cands.groupby("site"):
        n_frames = int((frames.site == site).sum())
        with_fk = 0
        for r in g.itertuples():
            scene = Path(r.path).parent.parent
            if scene not in labels:
                labels[scene] = json.loads((Path("workspace") / scene / "ground_truth.json").read_text())
            cam = Path(r.path).stem
            with_fk += any(o["object type"] == "Forklift" and cam in o["2d bounding box visible"]
                           and o["2d bounding box visible"][cam][3] - o["2d bounding box visible"][cam][1] + 1 >= MIN_H
                           for o in labels[scene][str(r.frame_idx)])
        with_sam = sum((r.media_id, r.frame_idx) in sam for r in g.itertuples())
        print(f"{split}\t{site}\t{n_frames}\t{len(g)}\t{len(g) / n_frames:.0%}\t{with_fk / len(g):.0%}\t{with_sam / len(g):.0%}",
              flush=True)
