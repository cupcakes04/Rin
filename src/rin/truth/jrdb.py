"""truth.jrdb: JRDB's own 2D person tracks -> a run (D-62).

JRDB (Stanford's JackRabbot robot among people) labels every person on every frame of 5 cameras with
a track id that holds across the sequence and across cameras, plus how hidden each person is. People
fully hidden behind others are still boxed (16% of boxes), so the visibility is filed beside each box
as a decision (D-58), and what counts for scoring is decided when scoring, not here.

The media are JRDB's per-camera JPG folders encoded to MP4 by `dev/scripts/encode_jrdb.sh`.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import pyarrow as pa

from rin.master import Master
from rin.run import Run
from rin.store.schema import TABLES

RELEASE = "train_dataset_with_activity"
"""The folder JRDB's train split unpacks to; labels are read from `<release>/labels/labels_2d/`."""

MEDIA_RE = re.compile(r"^media/jrdb/mp4/([^/]+)/image_(\d)\.mp4$")
CAMERAS = (0, 2, 4, 6, 8)
"""JRDB's five cameras. 0 faces forward; 8 and 2 about 72 degrees to its sides, 6 and 4 behind."""

OCCLUSION = {"Fully_visible": "fully_visible", "Mostly_visible": "mostly_visible",
             "Severely_occluded": "severely_occluded", "Fully_occluded": "fully_occluded"}
"""JRDB's occlusion levels -> the answers of the `occlusion` decision."""

FLAGS = ("truncated", "no_eval", "interpolated")
"""Yes/no attributes filed as decisions of the same name. `interpolated`: the box was filled in
between two hand-drawn keyframes; `no_eval`: JRDB leaves the box out of its own benchmark."""

TRACK_STRIDE = 1000
"""track_id = (the sequence's place among all sequences, from 1) * 1000 + JRDB's id, so a track is
one person across a sequence's cameras and never collides with another sequence's."""

MAX_OVERHANG_PX = 40.0
"""Boxes may run past the frame edge by up to this (JRDB's largest is 32 px) and are clipped to it."""


def _flag(value: Any, *, where: str) -> str:
    if value in (True, "true"):
        return "yes"
    if value in (False, "false"):
        return "no"
    raise ValueError(f"{where}: expected true or false, got {value!r}")


def jrdb(m: Master, frames: Run) -> Run:
    """File JRDB's person boxes for every frame of `frames`, a frame set on ingested JRDB videos.

    Each media must sit at `workspace/media/jrdb/mp4/<sequence>/image_<n>.mp4`, and its labels at
    `workspace/media/jrdb/train_dataset_with_activity/labels/labels_2d/<sequence>_image<n>.json`.

    The run writes:
    - frame_sets: the same frames (every frame is labelled, so one without boxes is empty);
    - instances: class `person`, no score, `track_id` as in TRACK_STRIDE; null for an id JRDB gives
      to two boxes on one frame of a camera, everywhere in that sequence (its identity can't be
      trusted);
    - decisions on each box: `occlusion` (OCCLUSION's answers) and FLAGS (yes / no), p = 1. A box
      JRDB gave no attributes gets none;
    - metrics: what was cleaned (boxes dropped for no width or lying wholly past the frame's edge, boxes
      clipped, ids nulled).

    JRDB's frame key is the frame: each box's `file_id` is 2 frames later in every file, and the boxes
    fit the key's frame (stock YOLO IoU 0.86-0.88 at the key against 0.56-0.80 at +-2, M8 step 1).
    Refused: a media outside the layout, labels whose frame count differs from the video's or whose
    keys aren't 0 .. n - 1, an id other than `pedestrian:<n>`, a box overhanging by more than
    MAX_OVERHANG_PX, an unknown occlusion level.
    """
    if "frame_sets" not in frames.tables:
        raise TypeError(f"truth.jrdb needs a frame set; {frames.id} wrote {frames.tables}")
    rows = m.sql(
        """SELECT s.media_id, s.frame_idx, s.rank, d.path, d.width, d.height, d.n_frames
           FROM frame_sets s JOIN media d USING (media_id) WHERE s.run_id = ? ORDER BY s.media_id, s.frame_idx""",
        [frames.id],
    ).fetchall()
    if not rows:
        raise ValueError(f"{frames.id} holds no frames")

    label_dir = m.layout.workspace / "media" / "jrdb" / RELEASE / "labels" / "labels_2d"
    all_sequences = sorted({p.name.rsplit("_image", 1)[0] for p in label_dir.glob("*_image*.json")})
    media: dict[str, tuple[str, int, int, int, int]] = {}  # media_id -> sequence, camera, w, h, n
    wanted: dict[str, list[int]] = defaultdict(list)
    for media_id, idx, _, path, w, h, n in rows:
        match = MEDIA_RE.match(path)
        if not match or int(match.group(2)) not in CAMERAS:
            raise ValueError(f"{path} is not a JRDB camera video (media/jrdb/mp4/<sequence>/image_<n>.mp4)")
        sequence, camera = match.group(1), int(match.group(2))
        if sequence not in all_sequences:
            raise ValueError(f"{path}: no labels for sequence {sequence!r} in {label_dir}")
        media[media_id] = (sequence, camera, w, h, n)
        wanted[media_id].append(idx)

    # Read every camera of each sequence touched: an id given to two boxes on one frame in any camera
    # is nulled in all of them, since the cameras share ids.
    labels: dict[tuple[str, int], dict[str, list[dict]]] = {}
    config: dict[str, Any] = {"release": RELEASE, "sequences": all_sequences, "labels": {}}
    bad_ids: dict[str, set[int]] = defaultdict(set)
    for sequence in sorted({s for s, *_ in media.values()}):
        for camera in CAMERAS:
            f = label_dir / f"{sequence}_image{camera}.json"
            raw = f.read_bytes()
            config["labels"][f.name] = hashlib.sha256(raw).hexdigest()
            per_frame = json.loads(raw)["labels"]
            labels[(sequence, camera)] = per_frame
            for boxes in per_frame.values():
                counts = Counter(b["label_id"] for b in boxes)
                bad_ids[sequence] |= {_track(lid, where=str(f)) for lid, c in counts.items() if c > 1}

    instances: list[dict[str, Any]] = []
    decisions: list[dict[str, Any]] = []
    dropped = outside = clipped = nulled = no_attributes = 0
    for media_id, (sequence, camera, w, h, n) in sorted(media.items()):
        per_frame = labels[(sequence, camera)]
        where = f"{sequence}_image{camera}.json"
        if sorted(per_frame) != [f"{i:06d}.jpg" for i in range(n)]:
            raise ValueError(f"{where}: {len(per_frame)} frames keyed {sorted(per_frame)[:2]}..., "
                             f"the video has {n} frames 0 .. {n - 1}")
        offset = TRACK_STRIDE * (all_sequences.index(sequence) + 1)
        for idx in wanted[media_id]:
            for b in per_frame[f"{idx:06d}.jpg"]:
                x, y, bw, bh = b["box"]
                if bw <= 0 or bh <= 0:
                    dropped += 1
                    continue
                x0, y0, x1, y1 = x, y, x + bw, y + bh
                over = max(-x0, -y0, x1 - w, y1 - h)
                if over > MAX_OVERHANG_PX:
                    raise ValueError(f"{where}: frame {idx}: box {b['box']} runs {over:.1f} px past a {w}x{h} frame")
                if over > 0:
                    x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, w), min(y1, h)
                    if x0 >= x1 or y0 >= y1:  # wholly past the edge: nothing of it is in this camera
                        outside += 1
                        continue
                    clipped += 1
                jrdb_id = _track(b["label_id"], where=where)
                if jrdb_id in bad_ids[sequence]:
                    nulled += 1
                    track = None
                else:
                    track = offset + jrdb_id
                k = len(instances)
                instances.append({
                    "instance_idx": k, "media_id": media_id, "frame_idx": idx, "class": "person", "score": None,
                    "x0": x0 / w, "y0": y0 / h, "x1": x1 / w, "y1": y1 / h,
                    "mask_rle": None, "keypoints": None, "track_id": track,
                })
                attributes = b.get("attributes") or {}
                if not attributes:
                    no_attributes += 1
                    continue
                answers = {"occlusion": OCCLUSION.get(attributes["occlusion"])}
                if answers["occlusion"] is None:
                    raise ValueError(f"{where}: frame {idx}: unknown occlusion {attributes['occlusion']!r}")
                answers |= {flag: _flag(attributes[flag], where=f"{where}: frame {idx}: {flag}") for flag in FLAGS}
                decisions += [{"media_id": media_id, "frame_idx": idx, "instance_idx": k,
                               "question": q, "answer": a, "p": 1.0} for q, a in answers.items()]

    frame_set = pa.table({
        "media_id": [r[0] for r in rows], "frame_idx": pa.array([r[1] for r in rows], pa.int64()),
        "rank": pa.array([r[2] for r in rows], pa.int64()),
    })
    metrics = pa.table({
        "name": ["boxes_dropped_no_width", "boxes_dropped_outside_frame", "boxes_clipped_to_frame",
                 "boxes_track_nulled", "boxes_without_attributes", "track_ids_nulled"],
        "class": pa.array([None] * 6, pa.string()),
        "value": [float(dropped), float(outside), float(clipped), float(nulled), float(no_attributes),
                  float(sum(len(v) for v in bad_ids.values()))],
    })
    with m.writer(step="truth.jrdb", config=config, inputs=[frames.id], checkpoint=f"jrdb/{RELEASE}") as w:
        w.write("frame_sets", frame_set)
        w.write("instances", pa.Table.from_pylist(instances, schema=TABLES["instances"]))
        w.write("decisions", pa.Table.from_pylist(decisions, schema=TABLES["decisions"]))
        w.write("metrics", metrics)
        print(f"truth.jrdb: {len(rows)} frames, {len(instances)} boxes on {len(media)} media; dropped {dropped} "
              f"with no width and {outside} wholly past the edge, clipped {clipped}, {nulled} boxes of "
              f"{int(metrics['value'][5].as_py())} doubled ids left trackless, {no_attributes} without attributes")
    return m.run(w.run_id)


def _track(label_id: str, *, where: str) -> int:
    kind, _, number = label_id.partition(":")
    if kind != "pedestrian" or not number.isdigit():
        raise ValueError(f"{where}: unexpected id {label_id!r} (JRDB's 2D labels are pedestrian:<n>)")
    if int(number) >= TRACK_STRIDE:
        raise ValueError(f"{where}: id {label_id!r} doesn't fit under TRACK_STRIDE {TRACK_STRIDE}")
    return int(number)
