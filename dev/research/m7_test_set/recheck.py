"""M7 close: how consistent is the checked test set when the person checks the same frames again?

    uv run python dev/research/m7_test_set/recheck.py prepare   # 30 frames as check "m7_recheck"
    uv run python dev/research/m7_test_set/recheck.py compare   # files the check (who: nic), then compares (CPU)

The frames: 10 per part of day (day, twilight, night by the clip's start hour, as in 2a), drawn at random (seed 0)
from the checked frames holding at least one person, at most 3 per clip (only 4 night clips have people), in
shuffled order. They start as the person's usual check does: SAM3's boxes >= 0.5 (2b's run), each open to answer,
with the ±2 s clip; no judge, no flags. `compare` matches the recheck with the filing (IoU >= 0.5): the share of
people and crowds both agree on is the test set's noise floor, against which M7's small gaps (+0.02 to +0.05) are read.
A blind redraw was tried first and dropped (the user, 2026-12-08): drawing blind misses about a tenth (M3's pilot),
so it is no yardstick, and crowds from scratch are slow.
"""
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow as pa

sys.path.insert(0, str(Path(__file__).parents[1] / "m7_students"))
from pool import existing, m  # noqa: E402
from rin import check, export, human  # noqa: E402

import score  # noqa: E402  (2d's COCO scoring: detections, ap)

TRUTH = "20261207-004943-human.annotate-3c62"
SAM3 = "20261206-081935-sam3.concept-1022"
CLIPS = json.loads((Path(__file__).parent / "test_clips.json").read_text())
PER_PART, PER_CLIP, SEED, NAME = 10, 3, 0, "m7_recheck"


def frames():
    rid = existing("research.m7_blind", [TRUTH], seed=SEED, per_part=PER_PART, per_clip=PER_CLIP)  # (its first name)
    if rid:
        return m.run(rid)
    part_of = {c["media_id"]: c["part"] for c in CLIPS}
    rows = m.sql("""SELECT DISTINCT media_id, frame_idx FROM instances WHERE run_id = ? AND class = 'person'
                    ORDER BY 1, 2""", [TRUTH]).fetchall()
    rng = random.Random(SEED)
    by_part = defaultdict(list)
    for mid, idx in rows:
        by_part[part_of[mid]].append((mid, int(idx)))
    picks = []
    for part in ("day", "twilight", "night"):
        pool, per_clip, taken = by_part[part][:], defaultdict(int), []
        rng.shuffle(pool)
        for mid, idx in pool:
            if per_clip[mid] < PER_CLIP and len(taken) < PER_PART:
                per_clip[mid] += 1
                taken.append((mid, idx))
        if len(taken) < PER_PART:
            raise ValueError(f"only {len(taken)} {part} frames with a person")
        picks += taken
    rng.shuffle(picks)
    with m.writer(step="research.m7_blind", config={"seed": SEED, "per_part": PER_PART, "per_clip": PER_CLIP},
                  inputs=[TRUTH]) as w:
        w.write("frame_sets", pa.table({"media_id": [a for a, _ in picks], "frame_idx": pa.array([b for _, b in picks], pa.int64()),
                                        "rank": pa.array(range(len(picks)), pa.int64())}))
    return m.run(w.run_id)


def prepare() -> None:
    fs = frames()
    check.prepare(m, fs, name=NAME, classes=["person"], crowd_class="crowd", start_from=m.run(SAM3),
                  start_above=0.5, start_open=True, clip_seconds=2)
    print("RESULT frames", fs.id)


OUT = Path("workspace/research/m7_test_set/recheck.json")
INSIDE = 0.5  # a box with this share of its area inside a crowd box is "in the crowd" (the check's INSIDE_CROWD)


def _boxes(run_id: str) -> dict[tuple[str, int], dict[str, list]]:
    out: dict = defaultdict(lambda: {"person": [], "crowd": []})
    for mid, idx, cls, x0, y0, x1, y1 in m.sql(
            "SELECT media_id, frame_idx, class, x0, y0, x1, y1 FROM instances WHERE run_id = ?", [run_id]).fetchall():
        out[(mid, int(idx))][cls].append((x0, y0, x1, y1))
    return out


def _iou(a, b) -> float:
    w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    inter = max(w, 0) * max(h, 0)
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def _in_crowd(b, crowds) -> bool:
    area = (b[2] - b[0]) * (b[3] - b[1])
    return any(max(min(b[2], c[2]) - max(b[0], c[0]), 0) * max(min(b[3], c[3]) - max(b[1], c[1]), 0) >= INSIDE * area
               for c in crowds)


def _match(a: list, b: list) -> tuple[list, list, int]:
    """Greedy by IoU >= 0.5: the unmatched of a, the unmatched of b, the number matched."""
    pairs = sorted(((_iou(x, y), i, j) for i, x in enumerate(a) for j, y in enumerate(b)), reverse=True)
    used_a, used_b = set(), set()
    for v, i, j in pairs:
        if v >= 0.5 and i not in used_a and j not in used_b:
            used_a.add(i)
            used_b.add(j)
    return [x for i, x in enumerate(a) if i not in used_a], [y for j, y in enumerate(b) if j not in used_b], len(used_a)


def compare() -> None:
    fs = frames()
    rid = next((r for (r,) in m.sql("SELECT run_id FROM runs WHERE step = 'human.annotate' AND inputs = ? "
                                    "ORDER BY run_id DESC", [[fs.id]]).fetchall()), None)
    again = m.run(rid) if rid else human.annotate(m, fs, check=NAME, who="nic")
    keys = [(a, int(b)) for a, b in m.sql("SELECT media_id, frame_idx FROM frame_sets WHERE run_id = ?", [again.id]).fetchall()]
    if len(keys) != PER_PART * 3:
        raise ValueError(f"{again.id} files {len(keys)} frames, not {PER_PART * 3}: finish the check first")
    first, second = _boxes(TRUTH), _boxes(again.id)

    # Box by box: people both checks drew; the rest, and whether the other check's crowd covers it.
    t = defaultdict(int)
    for k in keys:
        a, b = first[k], second[k]
        only_a, only_b, both = _match(a["person"], b["person"])
        t["people both"] += both
        t["people first only"] += len(only_a)
        t["people first only, in the recheck's crowd"] += sum(_in_crowd(x, b["crowd"]) for x in only_a)
        t["people recheck only"] += len(only_b)
        t["people recheck only, in the first's crowd"] += sum(_in_crowd(x, a["crowd"]) for x in only_b)
        t["crowds first"] += len(a["crowd"])
        t["crowds recheck"] += len(b["crowd"])

    # What it does to scores: each model's AP50 on these frames against either check.
    gid = existing("export.coco", [again.id], classes=["person"], crowd={"crowd": "person"})
    gt2 = m.run(gid) if gid else export.coco(m, again, classes=["person"], crowd={"crowd": "person"})
    docs = {name: json.loads((m.layout.run_dir(r) / "files" / "annotations.json").read_text())
            for name, r in (("first", "20261207-021039-export.coco-69be"), ("recheck", gt2.id))}
    ids = {name: [im["id"] for im in d["images"] if (im["rin_media_id"], im["rin_frame_idx"]) in set(keys)]
           for name, d in docs.items()}
    models = {"sam3": score.SAM3_RUN,
              "stock@640": score.existing("yolo.predict", [TRUTH], classes=["person"], imgsz=640)}
    rows = [json.loads(line) for line in Path("workspace/research/m7_students/results.jsonl").read_text().splitlines()]
    for r in rows:
        if r.get("part") == "4c" and "stream" not in r and r["n"] in (25, 500):
            models[f"{r['selection']} {r['n']} seed {r['seed']}"] = r["predict"]
    ap50 = {name: {d: round(score.ap(docs[d], score.detections(docs[d], run), ids[d])[0], 4) for d in docs}
            for name, run in models.items()}
    shifts = [v["recheck"] - v["first"] for v in ap50.values()]
    out = {"recheck": again.id, "frames": fs.id, "boxes": dict(t), "ap50": ap50,
           "ap50 shift (recheck - first)": {"mean": round(float(np.mean(shifts)), 4),
                                            "max abs": round(float(np.max(np.abs(shifts))), 4)}}
    for k, v in out["boxes"].items():
        print(f"{k:45s} {v}")
    for k, v in ap50.items():
        print(f"{k:28s} first {v['first']:.3f}  recheck {v['recheck']:.3f}  shift {v['recheck'] - v['first']:+.3f}")
    OUT.write_text(json.dumps(out, indent=1))
    print("WROTE", OUT)


if __name__ == "__main__":
    if sys.argv[1:] == ["prepare"]:
        prepare()
    elif sys.argv[1:] == ["compare"]:
        compare()
    else:
        raise SystemExit("usage: recheck.py prepare | compare")
