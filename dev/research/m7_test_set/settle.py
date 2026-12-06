"""M7 2c: an `unanswered` box that the person covered with a crowd box is answered by that crowd.

    uv run --project src/rin/viewer python dev/research/m7_test_set/settle.py   # before check.py file

The person, faced with many routed boxes on one group, drew one `crowd` box over them instead of
setting each (the user, 2026-12-06). D-34: a crowd box is an ignore region, so an `unanswered`
box at least half inside one is removed on frames tagged done. Any other `unanswered` box stays,
and `check.py file` refuses its frame. Safe to run again.
"""
import fiftyone as fo

VIEW, FIELD, INSIDE = "m7_test_check", "checked", 0.5


def corners(det):
    x, y, w, h = det.bounding_box
    return [x, y, x + w, y + h]


def share_inside(a, b):
    w = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    area = (a[2] - a[0]) * (a[3] - a[1])
    return w * h / area if area > 0 else 0.0


frames = fo.load_dataset(VIEW).select_group_slices("frame").match_tags("done")
removed, left = 0, []
for sample in frames.iter_samples(autosave=True):
    if sample[FIELD] is None:
        continue
    dets = sample[FIELD].detections
    crowds = [corners(d) for d in dets if d.label == "crowd"]
    keep = [d for d in dets if not (d.label == "unanswered" and any(share_inside(corners(d), c) >= INSIDE for c in crowds))]
    if len(keep) != len(dets):
        removed += len(dets) - len(keep)
        sample[FIELD] = fo.Detections(detections=keep)
    left += [sample["rin_rank"]] * sum(d.label == "unanswered" for d in keep)
print(f"{removed} unanswered boxes inside a crowd removed; {len(left)} still unanswered on done frames, "
      f"ranks {sorted(set(left))}")
