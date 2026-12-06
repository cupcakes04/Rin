"""M7 2c: a blind second look at the boxes where Sonnet and the filed check of ranks 0-38 disagree.

    uv run python dev/research/m7_test_set/dispute.py view     # build the view (refuses if it exists)
    uv run --project src/rin/viewer fiftyone app launch m7_test_dispute   # the person answers
    uv run python dev/research/m7_test_set/dispute.py score    # who the person sided with

Why: the person kept every person box Gemini left (D-55's anchoring risk), so the filed check
can't tell "Gemini was right" from "the person accepted it". Sonnet never saw Gemini's work.
Where Sonnet and the check disagree, the person answers again from scratch, not knowing who said
what. Disputed boxes, all on the frames of ranks 0-38:
- a candidate the check calls a person that Sonnet said no to, or was unsure of;
- a candidate the check calls no one that Sonnet said yes to, or was unsure of;
- a box Sonnet added (a missed person) that matches no one in the check.
Candidates the check leaves inside a crowd are scored by nobody, so they aren't asked; of two
boxes on the same spot only one is asked. Beside them,
CONTROLS agreed boxes (half people, half not), so not every box asked is a disputed one and the
person's consistency shows. Every box starts as class "unanswered"; the person sets each to
person, not_person or crowd, and tags the frame done. The view shows the ±2 s clip and track
paths, not the check, not SAM3's scores, not the judges.
"""
import json
import random
import sys
import tempfile
from pathlib import Path

import pyarrow as pa

sys.path.insert(0, str(Path(__file__).parent))
from check import CLIP_S, ordered, track_context  # noqa: E402
from judge import OUT, _answers, _iou, _inside, m  # noqa: E402

from rin import viewer  # noqa: E402

CHECKED = "20261206-153520-human.annotate-a627"  # the person's review of ranks 0-38, after Gemini
VIEW, FIELD = "m7_test_dispute", "answer"
CLASSES = ("unanswered", "person", "not_person", "crowd")
CONTROLS, SEED = 10, 0
SAVE = Path("workspace/research/m7_test_set/dispute_key.json")  # which box is which; not for the person


def disputed() -> list[dict]:
    frames = ordered()
    rank = {(a, b): r for a, b, r in m.sql("SELECT media_id, frame_idx, rank FROM frame_sets WHERE run_id = ?",
                                           [frames.id]).fetchall()}
    key = {r: k for k, r in rank.items()}
    truth: dict[int, dict[str, list]] = {}
    for mid, fi, cls, *box in m.sql("SELECT media_id, frame_idx, class, x0, y0, x1, y1 FROM instances WHERE run_id = ?",
                                    [CHECKED]).fetchall():
        truth.setdefault(rank[(mid, fi)], {"person": [], "crowd": []})[cls].append(box)
    sonnet = _answers("sonnet")
    out, agreed = [], []
    for r in range(39):
        t = truth.get(r, {"person": [], "crowd": []})
        a = sonnet[r]
        cands = json.loads((OUT / f"r{r}" / "candidates.json").read_text())["candidates"]
        real = set()  # as judge.score: a person's best candidate, if IoU >= 0.5; a second box on them is a duplicate
        for p in t["person"]:
            best = max(cands, key=lambda c: _iou(c["box"], p), default=None)
            if best is not None and _iou(best["box"], p) >= 0.5:
                real.add(best["id"])
        base = {"rank": r, "media_id": key[r][0], "frame_idx": key[r][1]}
        for c in cands:
            if c["id"] not in real and any(_inside(c["box"], g) >= 0.5 for g in t["crowd"]):
                continue
            said = "yes" if c["id"] in a["yes"] else "no" if c["id"] in a["no"] else "unsure"
            check = "person" if c["id"] in real else "not_person"
            row = {**base, "box": c["box"], "id": c["id"], "check": check, "sonnet": said}
            if (check, said) in (("person", "yes"), ("not_person", "no")):
                agreed.append({**row, "control": True})
            else:
                out.append({**row, "control": False})
        for i, b in enumerate(a["missed"]):
            if not any(_iou(b, p) >= 0.3 for p in t["person"]) and not any(_inside(b, g) >= 0.5 for g in t["crowd"]):
                out.append({**base, "box": b, "id": f"added{i}", "check": "not_person", "sonnet": "yes", "control": False})
    # Two boxes asked on the same spot would be one question answered twice: keep the first
    # (a candidate the check calls a person comes first).
    out.sort(key=lambda x: (x["rank"], x["check"] != "person"))
    kept: list[dict] = []
    for x in out:
        if not any(y["rank"] == x["rank"] and _iou(y["box"], x["box"]) >= 0.3 for y in kept):
            kept.append(x)
    out = kept
    agreed = [x for x in agreed if not any(y["rank"] == x["rank"] and _iou(y["box"], x["box"]) >= 0.3 for y in out)]
    rng = random.Random(SEED)
    people = [x for x in agreed if x["check"] == "person"]
    others = [x for x in agreed if x["check"] == "not_person"]
    return out + rng.sample(people, CONTROLS // 2) + rng.sample(others, CONTROLS // 2)


def view() -> None:
    if SAVE.exists():
        raise SystemExit(f"{SAVE} exists: the view was built already")
    boxes = disputed()
    keys = sorted({(b["rank"], b["media_id"], b["frame_idx"]) for b in boxes})
    with m.writer(step="research.m7_dispute", config={"checked": CHECKED, "judge": "sonnet", "controls": CONTROLS,
                                                       "seed": SEED}, inputs=[CHECKED]) as w:
        w.write("frame_sets", pa.table({"media_id": [k[1] for k in keys], "frame_idx": pa.array([k[2] for k in keys], pa.int64()),
                                        "rank": pa.array(range(len(keys)), pa.int64())}))
        n = len(boxes)
        w.write("instances", pa.table({
            "instance_idx": pa.array(range(n), pa.int64()),
            "media_id": [b["media_id"] for b in boxes], "frame_idx": pa.array([b["frame_idx"] for b in boxes], pa.int64()),
            "class": ["unanswered"] * n, "score": pa.nulls(n, pa.float64()),
            **{c: pa.array([b["box"][j] for b in boxes], pa.float64()) for j, c in enumerate(("x0", "y0", "x1", "y1"))},
            "mask_rle": pa.nulls(n, pa.string()), "keypoints": pa.nulls(n), "track_id": pa.nulls(n, pa.int64()),
        }))
    run = m.run(w.run_id)
    lines, _ = track_context(run)
    SAVE.write_text(json.dumps({"run": run.id, "boxes": boxes}))
    print(f"DISPUTE {run.id}: {sum(not b['control'] for b in boxes)} disputed + {CONTROLS} control boxes on {len(keys)} frames")
    viewer.show(m, run, name=VIEW, draw=FIELD, classes=CLASSES, start_from=run, lines={"paths": lines},
                clip_seconds=CLIP_S)


def score() -> None:
    saved = json.loads(SAVE.read_text())
    with tempfile.TemporaryDirectory() as tmp:
        drawn = viewer.drawn_boxes(VIEW, FIELD, Path(tmp))
    by_frame = {(f["media_id"], f["frame_idx"]): f for f in drawn["frames"]}
    open_ = [k for k, f in by_frame.items() if "done" not in f["tags"]]
    if open_:
        raise ValueError(f"{len(open_)} frames of {VIEW} aren't tagged done, e.g. {open_[:3]}")
    tally: dict[str, dict[str, int]] = {}
    rows = []
    for b in saved["boxes"]:
        f = by_frame[(b["media_id"], b["frame_idx"])]
        answers = [(d["class"], [d["xywh"][0], d["xywh"][1], d["xywh"][0] + d["xywh"][2], d["xywh"][1] + d["xywh"][3]])
                   for d in f["boxes"]]
        best = max(answers, key=lambda a: _iou(a[1], b["box"]), default=None)
        if best is None or _iou(best[1], b["box"]) < 0.5:
            raise ValueError(f"Box {b['id']} on rank {b['rank']} was deleted or moved away: set its class, don't delete it")
        if best[0] == "unanswered":
            raise ValueError(f"Box {b['id']} on rank {b['rank']} is still unanswered")
        person = best[0]
        group = "control" if b["control"] else f"check {b['check']}, sonnet {b['sonnet']}"
        sided = ("crowd" if person == "crowd" else "check" if person == b["check"] else "sonnet")
        tally.setdefault(group, {"check": 0, "sonnet": 0, "crowd": 0})[sided] += 1
        rows.append({**b, "person": person})
    (SAVE.parent / "dispute_answers.json").write_text(json.dumps(rows))
    for group, t in sorted(tally.items()):
        print(f"{group}: the person agrees with the check {t['check']}, against it {t['sonnet']}, crowd {t['crowd']}")


if __name__ == "__main__":
    {"view": view, "score": score}[sys.argv[1]]()
