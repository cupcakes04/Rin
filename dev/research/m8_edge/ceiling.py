"""M8 step 3: how much of the target an edge pair could ever hold (CPU, core environment).

    uv run python dev/research/m8_edge/ceiling.py SAM3_RUN EDGE_RUN [EDGE_RUN ...]

On the targets of SAM3_RUN (a sam3.stream run), per target, the share of its visible frames where
the edge run has a box whose best truth match (score.py's rule: hidden people left out, IoU >= 0.3)
is the target: any detection, and a box in a track. No hand-off or re-anchoring can put the id on
the target more often than the tracked share.
"""

from __future__ import annotations

import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "m8_sam3"))
from score import NO_TRACK, ROOT, STATE, TRUTH, iou  # noqa: E402

from rin import Master  # noqa: E402

if len(sys.argv) < 3:
    raise SystemExit(__doc__)
m = Master(ROOT / "workspace" / "store")
targets = m.run(sys.argv[1]).config["targets"]
wanted = sorted({t["media_id"] for t in targets})
truth = defaultdict(list)
for mid, fi, tr, occ, *b in m.sql("""SELECT i.media_id, i.frame_idx, i.track_id, d.answer, i.x0, i.y0, i.x1, i.y1 FROM instances i
   LEFT JOIN decisions d ON d.run_id=i.run_id AND d.instance_idx=i.instance_idx AND d.question='occlusion'
   WHERE i.run_id=? AND list_contains(?, i.media_id)""", [TRUTH, wanted]).fetchall():
    truth[(mid, fi)].append((NO_TRACK if tr is None else tr, STATE[occ], np.array(b)))
for edge in sys.argv[2:]:
    boxes = defaultdict(list)
    for mid, fi, tr, *b in m.sql("SELECT media_id, frame_idx, track_id, x0,y0,x1,y1 FROM instances WHERE run_id=? AND list_contains(?, media_id)", [edge, wanted]).fetchall():
        boxes[(mid, fi)].append((tr, np.array(b)))
    per = []
    for t in targets:
        track = t["target"] // 10; n = det = trk = 0
        for fi in range(t["point_frame"] + 1, t["stop_frame"] + 1):
            people = truth[(t["media_id"], fi)]
            mine = [p for p in people if p[0] == track]
            if not mine or mine[0][1] != "visible": continue
            seen = [p for p in people if p[0] == track or p[1] != "hidden"]
            n += 1; hit_det = hit_trk = False
            for tr, b in boxes[(t["media_id"], fi)]:
                ious = iou(b, np.stack([p[2] for p in seen])); k = ious.argmax()
                if ious[k] >= 0.3 and seen[k][0] == track:
                    hit_det = True; hit_trk = hit_trk or tr is not None
            det += hit_det; trk += hit_trk
        if n: per.append((det / n, trk / n))
    per = np.array(per)
    print(edge[-4:], "per target, visible frames: a detection on the target %.3f, a tracked box on it %.3f" % tuple(per.mean(0)))
