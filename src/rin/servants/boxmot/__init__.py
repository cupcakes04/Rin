"""boxmot.track: links a detection run's boxes into tracks with a BoxMOT tracker (CPU).

The caller (this file) runs in the core environment. The job (job.py) runs in this folder's own
environment, on BoxMOT in vendors/boxmot (upstream, never modified), and imports nothing from Rin:

    caller: read the boxes per frame in time order, write spec.json  ->  job: write job.json
    caller: copy the detections with their track ids, file the run
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import pyarrow as pa

from rin.master import Master
from rin.run import Run
from rin.servants.launch import run_job
from rin.store import vendor_commit

JOB_DIR = Path(__file__).resolve().parent
BOXMOT_DIR = JOB_DIR.parents[3] / "vendors" / "boxmot"
TRACKERS = ("bytetrack",)
MAX_GAP_RATIO = 3.0  # a gap between two frames of a media over 3x its median step: not a steady sample


def track(m: Master, detections: Run, *, tracker: str, settings: dict[str, Any]) -> Run:
    """The same boxes as `detections`, each with the track it belongs to (`track_id`, unique in
    the run), or null when the tracker put it in none: a new track's first box (a track is
    confirmed on its second hit), or a low-score box it didn't need.

    detections: a detection run (e.g. sam3.concept) of one class, on a frame set sampled at a
                steady rate (core.sample, or a subset of whole recordings of one): the tracker
                steps once per frame, so a frame set with holes would make jumps look like motion.
    tracker:    "bytetrack" (motion only; no appearance model).
    settings:   the tracker's settings by BoxMOT's names (e.g. ByteTrack's `track_thresh`,
                `min_conf`). Those not given take BoxMOT's defaults at the vendored commit, which
                the run records.
    """
    if tracker not in TRACKERS:
        raise ValueError(f"tracker must be one of {TRACKERS}, got {tracker!r}")
    if not isinstance(settings, dict):
        raise TypeError(f"settings must be a dict, got {type(settings).__name__}")
    if "instances" not in detections.tables:
        raise TypeError(f"boxmot.track needs a detection run; {detections.id} wrote {detections.tables}")
    if len(detections.inputs) != 1 or "frame_sets" not in m.run(detections.inputs[0]).tables:
        raise TypeError(f"{detections.id} must have one input, a frame set; it has {detections.inputs}")
    frames = m.run(detections.inputs[0])
    classes = [c for (c,) in m.sql('SELECT DISTINCT "class" FROM instances WHERE run_id = ?', [detections.id]).fetchall()]
    if len(classes) != 1:
        raise ValueError(f"boxmot.track tracks one class at a time; {detections.id} has {sorted(classes)}")

    order = m.sql("""SELECT s.media_id, s.frame_idx, f.pts FROM frame_sets s
                     JOIN frames f USING (media_id, frame_idx)
                     WHERE s.run_id = ? ORDER BY s.media_id, f.pts""", [frames.id]).fetchall()
    steps: dict[str, list[tuple[int, float]]] = defaultdict(list)
    for media_id, frame_idx, pts in order:
        steps[media_id].append((frame_idx, pts))
    for media_id, seq in steps.items():
        gaps = sorted(b[1] - a[1] for a, b in zip(seq, seq[1:]))
        if gaps and gaps[-1] > MAX_GAP_RATIO * gaps[len(gaps) // 2]:
            raise ValueError(f"{media_id}: frame set {frames.id} has a {gaps[-1]:.2f} s gap against a "
                             f"{gaps[len(gaps) // 2]:.2f} s step; tracking needs a steady sample")

    sizes = {mid: (w, h) for mid, w, h in m.sql("SELECT media_id, width, height FROM media").fetchall()}
    boxes: dict[tuple[str, int], list[list]] = defaultdict(list)
    for idx, media_id, frame_idx, score, x0, y0, x1, y1 in m.sql(
        "SELECT instance_idx, media_id, frame_idx, score, x0, y0, x1, y1 FROM instances WHERE run_id = ?",
        [detections.id],
    ).fetchall():
        if score is None:
            raise ValueError(f"{detections.id}: instance {idx} has no score; a tracker ranks boxes by score")
        w, h = sizes[media_id]
        boxes[(media_id, frame_idx)].append([idx, x0 * w, y0 * h, x1 * w, y1 * h, score])
    in_set = {(mid, fi) for mid, seq in steps.items() for fi, _ in seq}
    stray = set(boxes) - in_set
    if stray:
        raise ValueError(f"{detections.id} has boxes on frames outside its frame set: {sorted(stray)[:3]}")

    config = {"tracker": tracker, "settings": settings}
    with m.writer(step="boxmot.track", config=config, inputs=[detections.id], model=tracker) as w:
        w.add_provenance(boxmot=vendor_commit(BOXMOT_DIR))
        spec = {**config, "media": [
            {"media_id": mid, "frames": [boxes.get((mid, fi), []) for fi, _ in seq]}
            for mid, seq in sorted(steps.items())
        ]}
        spec_file = w.tmp_dir / "spec.json"
        spec_file.write_text(json.dumps(spec))
        run_job(JOB_DIR, spec_file)
        report = json.loads((w.tmp_dir / "job.json").read_text())
        w.add_provenance(**report["versions"])

        # Per-media track numbers -> unique in the run, media by media in spec order.
        media_of = {d[0]: mid for mid, seq in steps.items() for fi, _ in seq for d in boxes.get((mid, fi), [])}
        per_media: dict[str, int] = defaultdict(int)
        for det_id, t in report["tracks"].items():
            per_media[media_of[int(det_id)]] = max(per_media[media_of[int(det_id)]], t + 1)
        offset, start = 0, {}
        for mid, _ in sorted(steps.items()):
            start[mid] = offset
            offset += per_media[mid]
        track_of = {int(d): start[media_of[int(d)]] + t for d, t in report["tracks"].items()}

        table = m.sql("SELECT * EXCLUDE (run_id, track_id) FROM instances WHERE run_id = ? ORDER BY instance_idx",
                      [detections.id]).arrow()
        if hasattr(table, "read_all"):  # newer DuckDB hands back a reader
            table = table.read_all()
        ids = [track_of.get(i) for i in table.column("instance_idx").to_pylist()]
        w.write("instances", table.append_column("track_id", pa.array(ids, pa.int64())))
        untracked = sum(t is None for t in ids)
        print(f"boxmot.track: {offset} tracks over {len(steps)} media; {len(ids) - untracked} of {len(ids)} "
              f"boxes in a track; job {report['seconds']:.0f} s")
        spec_file.unlink()
        (w.tmp_dir / "job.json").unlink()
    return m.run(w.run_id)
