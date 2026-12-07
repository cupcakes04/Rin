"""human.annotate: boxes a person answered in a check page (`rin.check`) -> a run with that person in `who`."""

from __future__ import annotations

import pyarrow as pa

from rin import check as checks
from rin.master import Master
from rin.run import Run


def annotate(m: Master, frames: Run, *, check: str, who: str, assisted_by: str | None = None) -> Run:
    """File the frames of check `check` that the person approved, with their boxes.

    The run writes two tables:
    - frame_sets: the approved frames. Approved means every object on it has a box, so an
      approved frame with no box is a frame with nothing on it, which a missing frame is not.
    - instances: the boxes on those frames; no score (a person's box).
    frames: the frame set the check was written from; another is refused.
    Frames not approved yet are left out (the count is printed), so a check can be filed part-way
    and filed again when it is finished. An approved frame never holds an open box (the page
    refuses that approval).
    Ignore boxes (the check's `crowd_class`, D-34; "crowd" for people who can't be told apart,
    "unsure" for M5's forklifts): a box of another class inside one is kept, as a person the
    person could tell apart (the count of boxes at least half inside is printed). Scoring (COCO)
    matches a detection to such a box first; the ignore box only absorbs detections that match
    nobody.
    A box past the image edge is clipped to it (the count is printed).
    who:    the person who answered (D-27).
    assisted_by: who or what pre-checked the frames before the person reviewed every one (D-55),
            e.g. "claude-sonnet-5-5"; recorded in the config. None: the person worked alone.
    The run's inputs are the frame set and the run the check started from (D-33), its config says
    how it started, and its files keep the check's task and answers with their times (the pace).
    """
    if not isinstance(who, str) or not who.strip():
        raise ValueError(f"who must name the person who answered, got {who!r}")
    if assisted_by is not None and (not isinstance(assisted_by, str) or not assisted_by.strip()):
        raise ValueError(f"assisted_by must name who pre-checked the frames, or be None, got {assisted_by!r}")
    if "frame_sets" not in frames.tables:
        raise TypeError(f"annotate needs the frame set the check was written from; {frames.id} wrote {frames.tables}")
    task, answers = checks.load(m, check)
    if task["frames"] != frames.id:
        raise ValueError(f"Check {check!r} was written from frame set {task['frames']}, not {frames.id}")
    if task["start_from"]:
        m.run(task["start_from"])  # raises if the check names a run this store doesn't have
    crowd_class = task["crowd_class"]
    items = {str(i["rank"]): i for i in task["items"]}
    unknown = sorted(set(answers) - set(items))
    if unknown:
        raise ValueError(f"Check {check!r} has answers for frames it doesn't hold: {unknown[:3]}")
    done = [(items[k], a) for k, a in sorted(answers.items(), key=lambda kv: int(kv[0])) if a.get("approved_at")]
    if not done:
        raise ValueError(f"No frame of check {check!r} is approved; nothing to file")
    still_open = [k for k, a in answers.items() if a.get("approved_at") and any(b["class"] == checks.OPEN for b in a["boxes"])]
    if still_open:
        raise ValueError(f"Approved frames {still_open[:3]} hold open boxes; the page should have refused that")
    inputs = [frames.id, *([task["start_from"]] if task["start_from"] else [])]
    config = {
        "check": check, "start_from": task["start_from"], "start_above": task["start_above"],
        "start_where": task["start_where"], "start_open": task["start_open"], "classes": task["classes"],
        "crowd_class": crowd_class, "inside_crowd": "kept",
        **({"assisted_by": assisted_by} if assisted_by is not None else {}),
    }
    with m.writer(step="human.annotate", config=config, inputs=inputs, who=who) as w:
        done = [({"media_id": item["media_id"], "frame_idx": item["frame_idx"]}, a) for item, a in done]
        rows: dict[str, list] = {k: [] for k in ("media_id", "frame_idx", "class", "x0", "y0", "x1", "y1")}
        clipped = in_crowd = 0
        for frame, answer in done:
            boxes = []
            for box in answer["boxes"]:
                if not box["class"]:
                    raise ValueError(f"A box on {frame['media_id']} frame {frame['frame_idx']} has no class")
                x, y, bw, bh = box["xywh"]
                raw = (x, y, x + bw, y + bh)
                # A box may run past the image edge (a starting box, or an old page's drag);
                # what is visible ends at the edge, so clip. A box with no area left inside the
                # image is still refused by the store's box check.
                corners = [min(max(v, 0.0), 1.0) for v in raw]
                clipped += corners != list(raw)
                boxes.append((box["class"], corners))
            crowds = [c for cls, c in boxes if cls == crowd_class]
            for cls, corners in boxes:
                in_crowd += cls != crowd_class and any(_share_inside(corners, c) >= checks.INSIDE_CROWD for c in crowds)
                for name, value in zip(
                    ("media_id", "frame_idx", "class", "x0", "y0", "x1", "y1"),
                    (frame["media_id"], frame["frame_idx"], cls, *corners), strict=True,
                ):
                    rows[name].append(value)
        n = len(rows["media_id"])
        checks.archive_answers(m, check, w.tmp_dir / "files")
        w.write("frame_sets", pa.table({
            "media_id": [f["media_id"] for f, _ in done],
            "frame_idx": pa.array([f["frame_idx"] for f, _ in done], pa.int64()),
            "rank": pa.nulls(len(done), pa.int64()),
        }))
        w.write("instances", pa.table({
            "instance_idx": pa.array(range(n), pa.int64()),
            "media_id": rows["media_id"], "frame_idx": pa.array(rows["frame_idx"], pa.int64()),
            "class": rows["class"], "score": pa.nulls(n, pa.float64()),
            **{c: pa.array(rows[c], pa.float64()) for c in ("x0", "y0", "x1", "y1")},
            "mask_rle": pa.nulls(n, pa.string()), "keypoints": pa.nulls(n), "track_id": pa.nulls(n, pa.int64()),
        }))
        print(
            f"human.annotate: {n} boxes on {len(done)} approved frames (of {len(items)} in the check), "
            f"by {who}; {clipped} boxes ran past the image edge and were clipped to it; "
            f"{in_crowd} boxes inside a {crowd_class!r} box kept"
        )
        if len(done) < len(items):
            print(f"{len(items) - len(done)} frames not approved yet were left out")
    return m.run(w.run_id)


def _share_inside(box: list[float], outer: list[float]) -> float:
    """The share of `box`'s area that lies inside `outer` (both x0, y0, x1, y1)."""
    w = max(0.0, min(box[2], outer[2]) - max(box[0], outer[0]))
    h = max(0.0, min(box[3], outer[3]) - max(box[1], outer[1]))
    area = (box[2] - box[0]) * (box[3] - box[1])
    return w * h / area if area > 0 else 0.0

