"""M7 2c, ranks 39-311: Sonnet's answers route boxes to the person (D-55); they never answer in the view.

    uv run --project src/rin/viewer python dev/research/m7_test_set/route.py   # FiftyOne's environment

Reads Sonnet's files (workspace/research/m7_test_set/judge/sonnet_*.json, made from judge.py's inputs)
and edits `checked` in m7_test_check, which starts from SAM3's boxes above 0.5 (D-33):
- a box above 0.5 that Sonnet calls a person stays `person` (one the person already deleted stays deleted); any other answer (not a person,
  duplicate, unsure, crowd, badly placed) makes it `unanswered`;
- a hint (0.3-0.5) or a track mark Sonnet calls a person, crowd, badly placed or unsure is added
  as `unanswered`; one it calls not a person or a duplicate is left out;
- each person or crowd Sonnet says nobody covers is added as `unanswered`.
Frames holding an `unanswered` box are tagged `check`. The person decides each one (person, crowd,
or delete it), with no default; `check.py file` refuses a done frame that still holds one.
Runs once: it refuses if the view already holds the marker tag.
"""
import json
from pathlib import Path

import fiftyone as fo

JUDGE = Path("workspace/research/m7_test_set/judge")
VIEW, FIELD, MARK = "m7_test_check", "checked", "routed"
FIRST, LAST = 39, 311
CLASSES = ["person", "crowd", "unanswered"]
VERDICTS = {"person", "wrong_box", "duplicate", "crowd", "not_person", "unsure"}
SAME = 0.9  # a box of the view that is this candidate (both are SAM3's box)


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def corners(det):
    x, y, w, h = det.bounding_box
    return [x, y, x + w, y + h]


def unanswered(box):
    x0, y0, x1, y1 = box
    return fo.Detection(label="unanswered", bounding_box=[x0, y0, x1 - x0, y1 - y0])


# Sonnet's answers, checked complete before anything is touched.
answers = {}
for path in sorted(JUDGE.glob("sonnet_*.json")):
    for f in json.loads(path.read_text())["frames"]:
        if FIRST <= f["rank"] <= LAST:
            answers[f["rank"]] = f
lacking = [r for r in range(FIRST, LAST + 1) if r not in answers]
if lacking:
    raise ValueError(f"Sonnet has no answer for {len(lacking)} ranks, e.g. {lacking[:5]}")
cands = {}
for r in range(FIRST, LAST + 1):
    cands[r] = json.loads((JUDGE / f"r{r}" / "candidates.json").read_text())
    ids = {c["id"] for c in cands[r]["candidates"]}
    got = answers[r]["candidates"]
    if set(got) != ids:
        raise ValueError(f"Rank {r}: Sonnet answered {sorted(set(got) ^ ids)} wrongly (missing or unknown ids)")
    bad = {c: a["verdict"] for c, a in got.items() if a["verdict"] not in VERDICTS}
    if bad:
        raise ValueError(f"Rank {r}: unknown verdicts {bad}")

dataset = fo.load_dataset(VIEW)
frames = dataset.select_group_slices("frame")
if len(frames.match_tags(MARK)):
    raise SystemExit(f"{VIEW} is already routed (tag {MARK!r})")
schema = dataset.generate_label_schemas(FIELD, scan_samples=False)
schema.update(classes=CLASSES, component="dropdown", default=CLASSES[0])
dataset.set_label_schemas({FIELD: schema})
dataset.activate_label_schemas(FIELD)

counts = {"kept": 0, "doubted": 0, "already deleted by the person": 0, "hint or mark": 0, "missed": 0, "frames to check": 0}
done = set()
for sample in frames.iter_samples(autosave=True):
    r = sample["rin_rank"]
    if not FIRST <= r <= LAST:
        continue
    done.add(r)
    dets = list(sample[FIELD].detections) if sample[FIELD] is not None else []
    got = answers[r]["candidates"]
    for c in cands[r]["candidates"]:
        verdict = got[c["id"]]["verdict"]
        if c["kind"] == "S":
            same = [d for d in dets if d.label == "person" and iou(corners(d), c["box"]) >= SAME]
            if len(same) > 1:
                raise ValueError(f"Rank {r}: candidate {c['id']} matches {len(same)} boxes of the view, not 1")
            if not same:  # the person already deleted it (rank 39, drawn in the first pass): their call stands
                counts["already deleted by the person"] += 1
            elif verdict == "person":
                counts["kept"] += 1
            else:
                same[0].label = "unanswered"
                counts["doubted"] += 1
        elif verdict in ("person", "wrong_box", "crowd", "unsure"):
            dets.append(unanswered(c["box"]))
            counts["hint or mark"] += 1
    for miss in answers[r]["missed"]:
        dets.append(unanswered(miss["box"]))
        counts["missed"] += 1
    sample[FIELD] = fo.Detections(detections=dets)
    sample.tags.append(MARK)
    if any(d.label == "unanswered" for d in dets):
        sample.tags.append("check")
        counts["frames to check"] += 1
if done != set(range(FIRST, LAST + 1)):
    raise ValueError(f"{VIEW} lacks ranks {sorted(set(range(FIRST, LAST + 1)) - done)[:5]}")
print(f"routed ranks {FIRST}-{LAST}: {counts}")
