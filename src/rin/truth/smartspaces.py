"""truth.smartspaces: NVIDIA Physical AI Smart Spaces' own labels -> a run (D-42).

The dataset renders its labels, so they are complete: every object a camera sees has a box. This
step files them as they are, one immutable run; what counts for scoring (a minimum size, which
classes) is decided later, at export, not here.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

import pyarrow as pa

from rin.master import Master
from rin.run import Run
from rin.store.schema import TABLES

REPO = "nvidia/PhysicalAI-SmartSpaces"

CLASSES = {
    "Person": "person", "Forklift": "forklift", "PalletTruck": "pallet_truck", "Transporter": "transporter",
    "NovaCarter": "nova_carter", "FourierGR1T2": "fourier_gr1t2", "AgilityDigit": "agility_digit",
}
"""The dataset's object types -> Rin's class names (plain text, D-25). An unknown type is refused."""

KEYS = ("object type", "object id", "2d bounding box visible")
"""The label files write these keys with spaces; the dataset card shows underscores."""


def _path_re(revision: str) -> re.Pattern[str]:
    return re.compile(
        rf"^media/smartspaces/{re.escape(revision)}/(MTMC_Tracking_\d{{4}}/[^/]+/[^/]+)/videos/([^/]+)\.mp4$"
    )


def smartspaces(m: Master, frames: Run, *, revision: str) -> Run:
    """File Smart Spaces' boxes for every frame of `frames`, a frame set on ingested Smart Spaces videos.

    revision: the dataset's 40-character commit; every media must sit under
              `workspace/media/smartspaces/<revision>/<year>/<split>/<scene>/videos/<camera>.mp4`
              (as `dev/scripts/pull_smartspaces.sh` lays them out), and the scene's
              `ground_truth.json` beside `videos/` is read.

    The run writes:
    - frame_sets: the same frames (all of them are labelled, so a frame without boxes is empty);
    - instances: one box per object per camera, from "2d bounding box visible", with no score and
      the dataset's object id as `track_id`.
    Pixel corners are inclusive indices (the largest seen is 1919 on a 1920-wide frame), so a box
    from x0 to x1 covers x0 .. x1 + 1 and a 1-pixel box keeps its width.
    Refused: a media outside that layout or under another revision, a scene whose labels hold a
    different number of frames than the video, an unknown object type, a box outside the frame.
    """
    if not isinstance(revision, str) or not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError(f"revision must be the dataset's 40-character commit, got {revision!r}")
    if "frame_sets" not in frames.tables:
        raise TypeError(f"truth.smartspaces needs a frame set; {frames.id} wrote {frames.tables}")
    rows = m.sql(
        """SELECT s.media_id, s.frame_idx, s.rank, d.path, d.width, d.height, d.n_frames
           FROM frame_sets s JOIN media d USING (media_id) WHERE s.run_id = ? ORDER BY s.media_id, s.frame_idx""",
        [frames.id],
    ).fetchall()
    if not rows:
        raise ValueError(f"{frames.id} holds no frames")

    pattern = _path_re(revision)
    by_scene: dict[str, dict[str, tuple[str, int, int, int]]] = defaultdict(dict)  # scene -> camera -> media
    wanted: dict[str, list[int]] = defaultdict(list)
    for media_id, idx, _, path, w, h, n in rows:
        match = pattern.match(path)
        if not match:
            raise ValueError(f"{path} is not a Smart Spaces video under revision {revision}")
        scene, camera = match.groups()
        by_scene[scene][camera] = (media_id, w, h, n)
        wanted[media_id].append(idx)

    media_root = m.layout.workspace / "media" / "smartspaces" / revision
    config: dict[str, Any] = {"revision": revision, "classes": CLASSES, "labels": {}}
    instances: list[dict[str, Any]] = []
    for scene, cameras in sorted(by_scene.items()):
        label_file = media_root / scene / "ground_truth.json"
        raw = label_file.read_bytes()
        config["labels"][scene] = hashlib.sha256(raw).hexdigest()
        labels = json.loads(raw)
        n_label_frames = len(labels)
        if set(labels) != {str(i) for i in range(n_label_frames)}:
            raise ValueError(f"{label_file}: frame keys aren't 0..{n_label_frames - 1}")
        for camera, (media_id, w, h, n) in sorted(cameras.items()):
            if n != n_label_frames:
                raise ValueError(f"{scene}/{camera}: the video has {n} frames, its labels {n_label_frames}")
            for idx in wanted[media_id]:
                for obj in labels[str(idx)]:
                    missing = [k for k in KEYS if k not in obj]
                    if missing:
                        raise ValueError(f"{label_file}: frame {idx}: an object without {missing}")
                    box = obj["2d bounding box visible"].get(camera)
                    if box is None:
                        continue
                    kind = obj["object type"]
                    if kind not in CLASSES:
                        raise ValueError(f"{label_file}: unknown object type {kind!r}; known: {sorted(CLASSES)}")
                    x0, y0, x1, y1 = box
                    if not (0 <= x0 <= x1 < w and 0 <= y0 <= y1 < h):
                        raise ValueError(f"{label_file}: frame {idx}, {camera}: box {box} doesn't fit a {w}x{h} frame")
                    instances.append({
                        "instance_idx": len(instances), "media_id": media_id, "frame_idx": idx,
                        "class": CLASSES[kind], "score": None,
                        "x0": x0 / w, "y0": y0 / h, "x1": (x1 + 1) / w, "y1": (y1 + 1) / h,
                        "mask_rle": None, "keypoints": None, "track_id": int(obj["object id"]),
                    })

    frame_set = pa.table({
        "media_id": [r[0] for r in rows], "frame_idx": pa.array([r[1] for r in rows], pa.int64()),
        "rank": pa.array([r[2] for r in rows], pa.int64()),
    })
    with m.writer(step="truth.smartspaces", config=config, inputs=[frames.id], checkpoint=f"{REPO}@{revision}") as w:
        w.write("frame_sets", frame_set)
        w.write("instances", pa.Table.from_pylist(instances, schema=TABLES["instances"]))
        print(f"truth.smartspaces: {len(rows)} frames, {len(instances)} boxes from {len(by_scene)} scenes")
    return m.run(w.run_id)

