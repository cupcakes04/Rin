"""Tracking job: links one detection run's boxes into tracks with a BoxMOT tracker. Runs in this
folder's own environment; imports nothing from Rin. CPU, or the GPU for a ReID model on "cuda".

    uv run --project src/rin/servants/boxmot python job.py <spec.json>

Reads spec.json: {tracker, settings, reid_weights, reid_device, media: [{media_id, max_lost_frames,
width, height, frames: [[det_id, x0, y0, x1, y1, score], ...] per frame in time order, frame_files:
[path per frame] or null}]} and writes job.json next to it: {"tracks": {det_id: track}} for every
detection the tracker put in a track (track ids numbered per media from 0), plus versions and cost.
A detection missing from "tracks" is in none: a new track's first box (a track is confirmed on its
second hit), or a low-score box the tracker didn't need.
Frames go to BoxMOT as BGR uint8 (H, W, 3), detections as contiguous float32 (N, 6), (0, 6) when
a frame has none. The ReID model loads from the local file only (download off).
"""

from __future__ import annotations

import json
import sys
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np
from boxmot import BotSort, BotSortConfig, ByteTrack, ByteTrackConfig
from boxmot.reid.specs import ReIDConfig
from PIL import Image

TRACKERS = {"bytetrack": (ByteTrack, ByteTrackConfig), "botsort": (BotSort, BotSortConfig)}


def _bgr(path: str, width: int, height: int) -> np.ndarray:
    rgb = np.asarray(Image.open(path).convert("RGB"))
    if rgb.shape != (height, width, 3):
        raise ValueError(f"{path} is {rgb.shape}, expected {(height, width, 3)}")
    return np.ascontiguousarray(rgb[..., ::-1])


def main(spec_file: Path) -> None:
    spec = json.loads(spec_file.read_text())
    tracker_cls, config_cls = TRACKERS[spec["tracker"]]
    extra = {}
    if spec["reid_weights"] is not None:
        extra["reid"] = ReIDConfig(model=Path(spec["reid_weights"]), device=spec["reid_device"], allow_download=False)
    tracks: dict[str, int] = {}
    started = time.perf_counter()
    for k, media in enumerate(spec["media"]):
        # A fresh tracker per media: no track crosses two recordings.
        tracker = tracker_cls(config_cls(**spec["settings"], max_lost_frames=media["max_lost_frames"]), **extra)
        files = media["frame_files"]
        if files is not None and len(files) != len(media["frames"]):
            raise ValueError(f"{media['media_id']}: {len(files)} frame files for {len(media['frames'])} frames")
        ids: dict[int, int] = {}  # BoxMOT's id -> 0, 1, 2, ... in order of first appearance
        for j, dets in enumerate(media["frames"]):
            rows = np.ascontiguousarray([d[1:] + [0] for d in dets], dtype=np.float32).reshape(-1, 6)  # class 0
            image = None if files is None else _bgr(files[j], media["width"], media["height"])
            out = tracker.update(rows, image)
            for x in out:  # [x0, y0, x1, y1, id, conf, cls, det_ind]
                det = int(x[7])
                if not 0 <= det < len(dets):
                    raise RuntimeError(f"{media['media_id']}: the tracker returned det_ind {det} for {len(dets)} boxes")
                track = ids.setdefault(int(x[4]), len(ids))
                det_id = str(dets[det][0])
                if det_id in tracks:
                    raise RuntimeError(f"{media['media_id']}: detection {det_id} was put in two tracks")
                tracks[det_id] = track
        if k % 10 == 9 or k == len(spec["media"]) - 1:
            print(f"{k + 1}/{len(spec['media'])} media, {len(tracks)} boxes in tracks", flush=True)
    (spec_file.parent / "job.json").write_text(json.dumps({
        "tracks": tracks,
        "versions": {"boxmot_version": version("boxmot"), "numpy": np.__version__, "torch": version("torch")},
        "seconds": time.perf_counter() - started,
    }))


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: job.py <spec.json>")
    main(Path(sys.argv[1]))
