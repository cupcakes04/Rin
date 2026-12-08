"""M7 2c: write the person's blind answers (dispute.py score) into the check view m7_test_check.

    uv run --project src/rin/viewer python dev/research/m7_test_set/apply_blind.py   # FiftyOne's environment
    uv run python dev/research/m7_test_set/check.py file                             # then file again

Agreed by the user 2026-12-06 (m7_test_set README, 2c): each box of the blind look gets the class the person
gave it blind. Per box, the person box of the check that matches it best (IoU >= 0.5), if any:
- person:     kept; if none matches, the box is added as a person;
- not_person: the match is removed;
- crowd:      the match is removed and the box is added as a crowd (an ignore region, D-34).
Runs once: it refuses if the view already holds the marker tag.
"""
import json
from pathlib import Path

import fiftyone as fo

ANSWERS = Path("workspace/research/m7_test_set/dispute_answers.json")
VIEW, FIELD, MARK = "m7_test_check", "checked", "blind_applied"


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def corners(det):
    x, y, w, h = det.bounding_box
    return [x, y, x + w, y + h]


rows = json.loads(ANSWERS.read_text())
by_frame: dict[tuple[str, int], list[dict]] = {}
for r in rows:
    by_frame.setdefault((r["media_id"], r["frame_idx"]), []).append(r)

frames = fo.load_dataset(VIEW).select_group_slices("frame")
if len(frames.match_tags(MARK)):
    raise SystemExit(f"{VIEW} already holds the blind answers (tag {MARK!r})")
counts = {"kept": 0, "added person": 0, "removed": 0, "added crowd": 0}
seen = set()
for sample in frames.iter_samples(autosave=True):
    key = (sample["rin_media_id"], sample["rin_frame_idx"])
    if key not in by_frame:
        continue
    seen.add(key)
    dets = list(sample[FIELD].detections) if sample[FIELD] is not None else []
    for r in by_frame[key]:
        people = [d for d in dets if d.label == "person"]
        best = max(people, key=lambda d: iou(corners(d), r["box"]), default=None)
        match = best if best is not None and iou(corners(best), r["box"]) >= 0.5 else None
        x0, y0, x1, y1 = r["box"]
        box = [x0, y0, x1 - x0, y1 - y0]
        if r["person"] == "person":
            if match is None:
                dets.append(fo.Detection(label="person", bounding_box=box))
                counts["added person"] += 1
            else:
                counts["kept"] += 1
        elif r["person"] in ("not_person", "crowd"):
            if match is not None:
                dets.remove(match)
                counts["removed"] += 1
            if r["person"] == "crowd":
                dets.append(fo.Detection(label="crowd", bounding_box=box))
                counts["added crowd"] += 1
        else:
            raise ValueError(f"Unknown answer {r['person']!r} on {key}")
    sample[FIELD] = fo.Detections(detections=dets)
    sample.tags.append(MARK)
missing = set(by_frame) - seen
if missing:
    raise ValueError(f"{len(missing)} frames of the blind look aren't in {VIEW}, e.g. {sorted(missing)[:3]}")
print(f"{len(rows)} blind answers on {len(seen)} frames: {counts}")
