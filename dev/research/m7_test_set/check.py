"""M7 step 2c: the person's check of the 312 test frames, per frame, with tracks as context (m7_test_set README, 2c).

    uv run python dev/research/m7_test_set/check.py view    # order the frames, build the viewer
                                                            # (--replace rebuilds it: drawn work is lost)
    uv run --project src/rin/viewer fiftyone app launch m7_test_check   # the person checks
    uv run python dev/research/m7_test_set/check.py file    # file the checked prefix, and the effort

`view`: the test frames ranked clip by clip: first one day, one twilight and one night clip (the
effort is measured on these 39 frames before the rest), then the other 21 clips; each clip in
time order. The view starts from SAM3's boxes above 0.5 (D-33) and shows, read-only:
- `hints_sam3_..._0_3_to_0_5`: SAM3's boxes the gate leaves out;
- `lines_paths`: every track's path (the feet, bottom centre of the box) over ±5 s around the frame;
- `marks_track`: where a track says a person is but no box above the gate is: a tracked box below
  0.5 ("tracked 0.31"), or a gap in a track across the frame ("track gap", the box halfway);
- `marks_suspects`: `human.suspects` (the same spot on many frames, near-duplicates).
Frames with a track mark or a suspect are tagged `track_hint` or `flagged`. Each frame sits in a
group beside a ±2 s clip at 25 fps.

D-55: an AI may pre-check first and tag frames `ai_done`; only the person's `done` files a frame.

`file`: the frames tagged "done" must be the first k of the ranking (whole clips, in order); then
human.annotate, and per clip: minutes per frame (from when each frame last changed), boxes kept,
deleted, added, and crowd regions drawn. Pace comes from the view, and for ranks 0-38 from PACE_FROM (their times before tagging),
and only frames the person changed have one.
"""
import json
import random
import sys
import tempfile
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np
import pyarrow as pa

from rin import Master, human, viewer

HERE = Path(__file__).parent
SEED = 0
FRAMES = "20261206-081926-research.m7_test_frames-6835"  # 312 test frames, 13 per clip (2b)
SAM3 = "20261206-081935-sam3.concept-1022"               # "person" on the 24 clips at 5 fps
TRACKS = "20261206-090239-boxmot.track-b958"             # ByteTrack over SAM3's boxes
GATE, HINT_LOW = 0.5, 0.3
PATH_S, CLIP_S, GAP_S = 5.0, 2.0, 1.0  # path window; clip window; a track gap counts if both ends are within 1 s
VIEW, FIELD, CLASSES = "m7_test_check", "checked", ("person", "crowd")
ASSISTED_BY = ("gemini-4-hydrogen, answers applied into the view; 45 boxes then re-answered blind "
               "(20261206-154039-research.m7_dispute-e76c)")  # ranks 0-38; snapshot in workspace/research/m7_test_set/
ASSISTED_BY_39 = (ASSISTED_BY + " on ranks 0-38; ranks 39+: claude-sonnet routing only (D-55, route.py), crowd "
                  "boxes over routed groups settled by settle.py; done tags on 39-150 set by the agent at the user's request")
ASSISTED_BY_151 = (ASSISTED_BY_39 + "; done tags on 151-176 set by the agent at the user's request; 155 and 177-311 "
                   "checked in the quick page (quick.py, D-16), where 135 of 136 frames were marked approved by the "
                   "agent on the user's word (the user moved on with D, which didn't approve; see answers.json)")
MATCH_IOU = 0.5  # a filed box matching a start box at least this well counts as kept
# When each frame last changed, saved before the user tagged ranks 0-38 done (tagging moves the time)
PACE_FROM = Path("workspace/research/m7_test_set/review_2026-12-06_before_tagging.json")
PACE_FROM_39 = Path("workspace/research/m7_test_set/review_2026-12-06_39-150_before_tagging.json")  # ranks 39-150
PACE_FROM_151 = Path("workspace/research/m7_test_set/review_2026-12-07_151-176_before_tagging.json")  # ranks 151-176
QUICK = Path("workspace/research/m7_test_set/quick/answers.json")  # 155, 177-311: the user's last change per frame

m = Master("workspace/store")


def existing(step: str, inputs: list[str], **config) -> str | None:
    """The latest run of `step` on exactly these inputs whose config holds these values."""
    for run_id, cfg in m.sql("SELECT run_id, config FROM runs WHERE step = ? AND inputs = ? ORDER BY run_id DESC",
                             [step, inputs]).fetchall():
        if all(json.loads(cfg).get(k) == v for k, v in config.items()):
            return run_id
    return None


def ordered():
    """The test frames ranked: one clip per part of day first (seed 0), then the rest, each in time order."""
    clips = json.loads((HERE / "test_clips.json").read_text())
    rng = random.Random(SEED)
    first = [rng.choice([c for c in clips if c["part"] == p])["media_id"] for p in ("day", "twilight", "night")]
    rest = [c["media_id"] for c in clips if c["media_id"] not in first]
    rng.shuffle(rest)
    order = first + rest
    rid = existing("research.m7_check_order", [FRAMES], order=order)
    if rid:
        return m.run(rid)
    rows = m.sql("""SELECT s.media_id, s.frame_idx FROM frame_sets s JOIN frames f USING (media_id, frame_idx)
                    WHERE s.run_id = ? ORDER BY f.pts""", [FRAMES]).fetchall()
    ranked = sorted(rows, key=lambda r: order.index(r[0]))  # stable: time order within a clip
    if len(ranked) != 312:
        raise ValueError(f"expected 312 test frames, got {len(ranked)}")
    with m.writer(step="research.m7_check_order", config={"order": order, "seed": SEED}, inputs=[FRAMES]) as w:
        w.write("frame_sets", pa.table({"media_id": [r[0] for r in ranked], "frame_idx": [r[1] for r in ranked],
                                        "rank": pa.array(range(len(ranked)), pa.int64())}))
    return m.run(w.run_id)


def track_context(frames) -> tuple[list[dict], list[dict]]:
    """Per test frame: the paths of tracks seen within ±PATH_S, and the marks where a track says a
    person is but the check doesn't start from a box (a tracked box below the gate, or a gap)."""
    test = m.sql("""SELECT s.media_id, s.frame_idx, f.pts FROM frame_sets s JOIN frames f USING (media_id, frame_idx)
                    WHERE s.run_id = ?""", [frames.id]).fetchall()
    boxes = m.sql("""SELECT i.media_id, i.track_id, f.pts, i.frame_idx, i.score, i.x0, i.y0, i.x1, i.y1
                     FROM instances i JOIN frames f USING (media_id, frame_idx)
                     WHERE i.run_id = ? AND i.track_id IS NOT NULL ORDER BY f.pts""", [TRACKS]).fetchall()
    tracks: dict[tuple[str, int], list] = defaultdict(list)
    for r in boxes:
        tracks[(r[0], r[1])].append(r)
    by_media = defaultdict(list)
    for (mid, tid), seq in tracks.items():
        by_media[mid].append((tid, seq))
    lines, marks = [], []
    for mid, fi, t in test:
        for tid, seq in by_media[mid]:
            near = [r for r in seq if abs(r[2] - t) <= PATH_S]
            if len(near) >= 2:
                lines.append({"media_id": mid, "frame_idx": fi, "label": f"track {tid}",
                              "points": [[(r[5] + r[7]) / 2, r[8]] for r in near]})
            on = [r for r in seq if r[3] == fi]
            if on and on[0][4] <= GATE:
                r = on[0]
                marks.append({"media_id": mid, "frame_idx": fi, "reason": f"tracked {r[4]:.2f}",
                              "x0": r[5], "y0": r[6], "x1": r[7], "y1": r[8]})
            elif not on:
                before = [r for r in seq if t - GAP_S <= r[2] < t]
                after = [r for r in seq if t < r[2] <= t + GAP_S]
                if before and after:
                    a, b = before[-1], after[0]
                    k = (t - a[2]) / (b[2] - a[2])
                    marks.append({"media_id": mid, "frame_idx": fi, "reason": "track gap",
                                  **{c: a[5 + j] + k * (b[5 + j] - a[5 + j]) for j, c in enumerate(("x0", "y0", "x1", "y1"))}})
    return lines, marks


def view(replace: bool = False) -> None:
    frames = ordered()
    sam = m.run(SAM3)
    lines, marks = track_context(frames)
    suspects = human.suspects(m, frames, sam, above=GATE)
    print(f"ORDER {frames.id}; {len(lines)} paths; track marks {len(marks)} "
          f"({sum(k['reason'] == 'track gap' for k in marks)} gaps) on {len({(k['media_id'], k['frame_idx']) for k in marks})} "
          f"frames; {len(suspects)} suspects on {len({(s['media_id'], s['frame_idx']) for s in suspects})} frames", flush=True)
    viewer.show(m, frames, name=VIEW, draw=FIELD, classes=CLASSES, start_from=sam, start_above=GATE,
                labels=[sam], label_scores=(HINT_LOW, GATE), lines={"paths": lines},
                marks={"track": marks, "suspects": suspects}, tags={"track_hint": marks, "flagged": suspects},
                clip_seconds=CLIP_S, replace=replace)


def _iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.prod(np.clip(rb - lt, 0, None), axis=2)
    area = lambda x: np.prod(x[:, 2:] - x[:, :2], axis=1)  # noqa: E731
    return inter / (area(a)[:, None] + area(b)[None, :] - inter)


def file() -> None:
    frames = ordered()
    with tempfile.TemporaryDirectory() as tmp:
        drawn = viewer.drawn_boxes(VIEW, FIELD, Path(tmp))
    rank = {(a, b): r for a, b, r in m.sql("SELECT media_id, frame_idx, rank FROM frame_sets WHERE run_id = ?",
                                           [frames.id]).fetchall()}
    done = sorted(rank[(f["media_id"], f["frame_idx"])] for f in drawn["frames"] if "done" in f["tags"])
    if not done:
        raise ValueError(f"No frame of {VIEW} is tagged done")
    if done != list(range(len(done))):
        gaps = sorted(set(range(done[-1] + 1)) - set(done))
        raise ValueError(f"The {len(done)} done frames aren't the first {len(done)} of the ranking: "
                         f"ranks {gaps[:10]} are not done (of up to rank {done[-1]}). Tag them, or untag the later ones")
    open_ = [rank[(f["media_id"], f["frame_idx"])] for f in drawn["frames"]
             if "done" in f["tags"] and any(b["class"] == "unanswered" for b in f["boxes"])]
    if open_:
        raise ValueError(f"Done frames still hold an 'unanswered' box (D-55), ranks {sorted(open_)[:10]}: "
                         "set each to person or crowd, or delete it (run settle.py first for those under a crowd)")
    checked = human.annotate(m, frames, view=VIEW, field=FIELD, who="nic", crowd_class="crowd",
                             assisted_by=ASSISTED_BY if len(done) <= 39 else ASSISTED_BY_39 if len(done) <= 151
                             else ASSISTED_BY_151)

    # Effort per clip: the pace is the median gap between frames finished in turn (a median, so a
    # break doesn't count as work), and what changed against the start boxes.
    when = {(f["media_id"], f["frame_idx"]): datetime.fromisoformat(f["modified_at"]) for f in drawn["frames"]}
    when.update({(f["media_id"], f["frame_idx"]): datetime.fromisoformat(f["modified_at"])  # ranks 0-38: before tagging
                 for f in json.loads(PACE_FROM.read_text())["frames"] if rank[(f["media_id"], f["frame_idx"])] < 39})
    when.update({(f["media_id"], f["frame_idx"]): datetime.fromisoformat(f["modified_at"])  # ranks 39-150: before tagging
                 for f in json.loads(PACE_FROM_39.read_text())["frames"] if 39 <= rank[(f["media_id"], f["frame_idx"])] <= 150})
    when.update({(f["media_id"], f["frame_idx"]): datetime.fromisoformat(f["modified_at"])  # ranks 151-176: before tagging
                 for f in json.loads(PACE_FROM_151.read_text())["frames"] if 151 <= rank[(f["media_id"], f["frame_idx"])] <= 176})
    if QUICK.exists():  # the quick page: its saved_at is the user's last change (UTC); applying moved the view's time
        quick = json.loads(QUICK.read_text())
        by_rank = {r: k for k, r in rank.items()}
        prev_t = None
        for r in range(177, len(done)):
            k, saved = by_rank[r], quick.get(str(r), {}).get("saved_at")
            # an untouched frame has no time of its own: it takes the one before, so it adds no gap
            when[k] = datetime.fromisoformat(saved).replace(tzinfo=None) if saved else (prev_t or when[k])
            prev_t = when[k]
    start = defaultdict(list)
    for mid, fi, *box in m.sql("SELECT media_id, frame_idx, x0, y0, x1, y1 FROM instances WHERE run_id = ? AND score > ?",
                               [SAM3, GATE]).fetchall():
        start[(mid, fi)].append(box)
    filed = defaultdict(list)
    for mid, fi, cls, *box in m.sql("SELECT media_id, frame_idx, class, x0, y0, x1, y1 FROM instances WHERE run_id = ?",
                                    [checked.id]).fetchall():
        filed[(mid, fi)].append((cls, box))
    keys = sorted(((k for k in rank if rank[k] < len(done))), key=rank.get)
    by_clip = defaultdict(lambda: defaultdict(float))
    gaps = defaultdict(list)
    prev = None
    for k in keys:
        c = by_clip[k[0]]
        c["frames"] += 1
        if prev is not None and when[k] > when[prev]:
            gaps[k[0]].append((when[k] - when[prev]).total_seconds() / 60)
        prev = k
        s = np.array(start[k]).reshape(-1, 4)
        p = np.array([b for cls, b in filed[k] if cls == "person"]).reshape(-1, 4)
        matched = (_iou(s, p) >= MATCH_IOU).any(axis=1).sum() if len(s) and len(p) else 0
        c["start"] += len(s)
        c["kept"] += matched
        c["deleted_or_moved"] += len(s) - matched
        c["added_or_moved"] += len(p) - matched
        c["crowd"] += sum(cls == "crowd" for cls, _ in filed[k])
    print(f"CHECKED {checked.id}: {len(done)} frames (ranks 0-{done[-1]})")
    paths = dict(m.sql("SELECT media_id, path FROM media WHERE list_contains(?, media_id)", [list(by_clip)]).fetchall())
    for mid, c in by_clip.items():
        pace = float(np.median(gaps[mid])) if gaps[mid] else float("nan")
        print(f"{paths[mid][-28:]}: {c['frames']:.0f} frames, {pace:.2f} min/frame; start {c['start']:.0f}, kept "
              f"{c['kept']:.0f}, deleted/moved {c['deleted_or_moved']:.0f}, added/moved {c['added_or_moved']:.0f}, "
              f"crowd {c['crowd']:.0f}")


if __name__ == "__main__":
    if sys.argv[1] == "view":
        view(replace=sys.argv[2:] == ["--replace"])
    else:
        {"file": file}[sys.argv[1]]()
