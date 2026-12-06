"""Tracking job: links one detection run's boxes into tracks with a BoxMOT tracker. Runs in this
folder's own environment; imports nothing from Rin. CPU only (no appearance model).

    uv run --project src/rin/servants/boxmot python job.py <spec.json>

Reads spec.json: {tracker, settings, media: [{media_id, frames: [[det_id, x0, y0, x1, y1, score], ...]
per frame, in time order]}} and writes job.json next to it: {"tracks": {det_id: track}} for every
detection the tracker put in a track (track ids numbered per media from 0), plus versions and cost.
A detection missing from "tracks" is in none: a new track's first box (a track is confirmed on its
second hit), or a low-score box the tracker didn't need.
"""

from __future__ import annotations

import json
import sys
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np
from boxmot import ByteTrack, ByteTrackConfig

TRACKERS = {"bytetrack": (ByteTrack, ByteTrackConfig)}


def main(spec_file: Path) -> None:
    spec = json.loads(spec_file.read_text())
    tracker_cls, config_cls = TRACKERS[spec["tracker"]]
    config = config_cls(**spec["settings"])
    tracks: dict[str, list] = {}
    started = time.perf_counter()
    for k, media in enumerate(spec["media"]):
        tracker = tracker_cls(config)  # a fresh tracker per media: no track crosses two recordings
        ids: dict[int, int] = {}       # BoxMOT's id -> 0, 1, 2, ... in order of first appearance
        for dets in media["frames"]:
            rows = np.array([d[1:] + [0] for d in dets], dtype=float).reshape(-1, 6)  # class 0: one class
            out = tracker.update(rows, None)
            for x in out:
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
        "versions": {"boxmot_version": version("boxmot"), "numpy": np.__version__},
        "seconds": time.perf_counter() - started,
    }))


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: job.py <spec.json>")
    main(Path(sys.argv[1]))
