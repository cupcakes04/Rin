"""M8 step 3e: can the ReID fingerprint tell the pointed person from others? (CPU, core environment)

    uv run python dev/research/m8_edge/separation.py SAM3_RUN EDGE_RUN EMBED_RUN

Per target of SAM3_RUN: the reference is the ReID vector of the edge box best overlapping the
pointed box on the point frame (as handoff.py's appearance follower takes it). On every later frame,
each tracked edge box whose best truth match (IoU >= 0.3, hidden people left out) is the target
counts as "same", one matched to another person as "other"; its cosine similarity to the reference
is recorded. Prints the quantiles of both and the AUC (the chance a random "same" box is more
similar than a random "other" one; 0.5 is no better than chance).
"""

from __future__ import annotations

import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "m8_sam3"))
from score import NO_TRACK, ROOT, STATE, TRUTH, iou  # noqa: E402

from rin import Master  # noqa: E402

if len(sys.argv) != 4:
    raise SystemExit(__doc__)
m = Master(ROOT / "workspace" / "store")
targets, edge, embed = m.run(sys.argv[1]).config["targets"], sys.argv[2], m.run(sys.argv[3])
wanted = sorted({t["media_id"] for t in targets})
truth = defaultdict(list)
for mid, fi, tr, occ, *b in m.sql("""SELECT i.media_id, i.frame_idx, i.track_id, d.answer, i.x0, i.y0, i.x1, i.y1
   FROM instances i LEFT JOIN decisions d ON d.run_id = i.run_id AND d.instance_idx = i.instance_idx
        AND d.question = 'occlusion' WHERE i.run_id = ? AND list_contains(?, i.media_id)""", [TRUTH, wanted]).fetchall():
    truth[(mid, fi)].append((NO_TRACK if tr is None else tr, STATE[occ], np.array(b)))
vectors = embed.vectors()
boxes = defaultdict(list)
for mid, fi, row, *b in m.sql("""SELECT i.media_id, i.frame_idx, e.row, i.x0, i.y0, i.x1, i.y1 FROM instances i
   JOIN embeddings e ON e.run_id = ? AND e.instance_idx = i.instance_idx
   WHERE i.run_id = ? AND list_contains(?, i.media_id)""", [embed.id, edge, wanted]).fetchall():
    boxes[(mid, fi)].append((np.array(b), row))
same, other = [], []
for t in targets:
    here = boxes[(t["media_id"], t["point_frame"])]
    if not here:
        continue
    ious = iou(np.array(t["box"]), np.stack([b for b, _ in here]))
    if ious.max() < 0.3:
        continue
    ref = np.asarray(vectors[here[int(ious.argmax())][1]], dtype=np.float32)
    track = t["target"] // 10
    for fi in range(t["point_frame"] + 1, t["stop_frame"] + 1):
        people = truth[(t["media_id"], fi)]
        seen = [p for p in people if p[0] == track or p[1] != "hidden"]
        if not seen:
            continue
        for b, row in boxes[(t["media_id"], fi)]:
            k = iou(b, np.stack([p[2] for p in seen]))
            if k.max() < 0.3:
                continue
            sim = float(np.asarray(vectors[row], dtype=np.float32) @ ref)
            (same if seen[int(k.argmax())][0] == track else other).append(sim)
same, other = np.array(same), np.array(other)
q = [0.1, 0.25, 0.5, 0.75, 0.9]
print(f"same person: {len(same)} boxes, quantiles {np.quantile(same, q).round(2).tolist()}")
print(f"other people: {len(other)} boxes, quantiles {np.quantile(other, q).round(2).tolist()}")
rng = np.random.default_rng(0)
a, b = rng.choice(same, 200_000), rng.choice(other, 200_000)
print(f"AUC {np.mean(a > b) + 0.5 * np.mean(a == b):.3f}")
