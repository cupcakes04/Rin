"""M5 step 2: what does stock yolo26s (every COCO class) call a forklift?

Each forklift box in the truth (at least 32 px tall) is matched to the stock box of any class that
overlaps it most (IoU >= 0.5, score >= 0.25). Prints the classes those boxes carry, and the share of
forklifts no stock box covers.

    uv run python dev/research/m5_stock_teacher/what_stock_calls_forklifts.py <truth run> <all-class predict run>
"""
import sys
from collections import Counter

import numpy as np

from rin import Master

m = Master("workspace/store")
truth_id, preds_id = sys.argv[1:3]
MIN_HEIGHT_PX, IOU, SCORE = 32, 0.5, 0.25

gt = m.sql("""SELECT i.media_id, i.frame_idx, i.x0, i.y0, i.x1, i.y1 FROM instances i JOIN media d USING (media_id)
              WHERE i.run_id = ? AND i.class = 'forklift' AND (i.y1 - i.y0) * d.height >= ?""",
           [truth_id, MIN_HEIGHT_PX]).df()
pr = m.sql("SELECT media_id, frame_idx, class, x0, y0, x1, y1 FROM instances WHERE run_id = ? AND score >= ?",
           [preds_id, SCORE]).df()
by_frame = {k: g for k, g in pr.groupby(["media_id", "frame_idx"])}


def iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ix = np.clip(np.minimum(a[2], b[:, 2]) - np.maximum(a[0], b[:, 0]), 0, None)
    iy = np.clip(np.minimum(a[3], b[:, 3]) - np.maximum(a[1], b[:, 1]), 0, None)
    inter = ix * iy
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]) - inter)


called = Counter()
for row in gt.itertuples():
    cand = by_frame.get((row.media_id, row.frame_idx))
    if cand is None:
        called["(nothing)"] += 1
        continue
    ious = iou(np.array([row.x0, row.y0, row.x1, row.y1]), cand[["x0", "y0", "x1", "y1"]].to_numpy())
    best = int(ious.argmax())
    called[cand["class"].iloc[best] if ious[best] >= IOU else "(nothing)"] += 1
n = len(gt)
print(f"{n} forklifts >= {MIN_HEIGHT_PX} px; stock's best box at IoU >= {IOU}, score >= {SCORE}:")
for cls, k in called.most_common():
    print(f"  {cls:12s} {k:4d}  {100 * k / n:5.1f}%")
