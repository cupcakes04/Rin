"""boxmot.track: links a detection run's boxes into tracks with a BoxMOT tracker.

The caller (this file) runs in the core environment. The job (job.py) runs in this folder's own
environment, on BoxMOT in vendors/boxmot (upstream, never modified), and imports nothing from Rin:

    caller: read the boxes per frame in time order (and the cached frames, when the tracker
            looks at images), write spec.json  ->  job: write job.json
    caller: copy the detections with their track ids, file the run

BoxMOT counts a lost track's memory in tracker steps (`max_lost_frames`), whatever the frame rate;
its `timestamp_s` only changes the motion model's time step, with `variable_dt` on. So Rin takes the
memory in seconds and turns it into steps per media, from that media's frame step.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import pyarrow as pa

from rin.dataset import frame_set_of
from rin.master import Master
from rin.run import Run
from rin.servants.checksum import file_sha256
from rin.servants.frame_cache import cache_frames
from rin.servants.launch import run_job
from rin.store import vendor_commit

JOB_DIR = Path(__file__).resolve().parent
BOXMOT_DIR = JOB_DIR.parents[3] / "vendors" / "boxmot"
TRACKERS = ("bytetrack", "botsort")
DEVICES = ("cpu", "cuda")
MAX_GAP_RATIO = 3.0  # a gap between two frames of a media over 3x its median step: not a steady sample


def track(m: Master, detections: Run, *, tracker: str, settings: dict[str, Any], memory_s: float,
          reid_weights: Path | None = None, reid_device: str | None = None) -> Run:
    """The same boxes as `detections`, each with the track it belongs to (`track_id`, unique in
    the run), or null when the tracker put it in none: a new track's first box (a track is
    confirmed on its second hit), or a low-score box it didn't need.

    detections: a detection run (e.g. sam3.concept, a student's yolo.predict) of one class or none, on a
                frame set (`dataset.frame_set_of`) sampled at a
                steady rate (core.sample, or a subset of whole recordings of one): the tracker
                steps once per frame, so a frame set with holes would make jumps look like motion.
    tracker:    "bytetrack" (motion only) or "botsort" (motion plus appearance: a ReID model's
                embedding of each box, and camera-motion compensation by default).
    settings:   the tracker's settings by BoxMOT's names (e.g. ByteTrack's `track_thresh`,
                `min_conf`, `use_cmc`). Those not given take BoxMOT's defaults at the vendored
                commit, which the run records. Not `max_lost_frames`: give `memory_s`.
    memory_s:   how long a lost track is kept, in seconds; per media, `max_lost_frames` is this
                over the media's median frame step, rounded (at least 1).
    reid_weights, reid_device: the ReID model file (a local file: BoxMOT's download is off; the
                run records its SHA-256) and "cpu" or "cuda", for a tracker that uses appearance
                (botsort, unless `use_embeddings` is False); refused otherwise.
    A tracker that looks at images (camera-motion compensation, `use_cmc`, on by default in botsort;
    or ReID) is given the frames from the frame cache, as BGR uint8 arrays (what BoxMOT's camera-motion and ReID code expect).
    """
    if tracker not in TRACKERS:
        raise ValueError(f"tracker must be one of {TRACKERS}, got {tracker!r}")
    if not isinstance(settings, dict):
        raise TypeError(f"settings must be a dict, got {type(settings).__name__}")
    if "max_lost_frames" in settings:
        raise ValueError("give a lost track's memory as memory_s (seconds), not max_lost_frames (tracker steps)")
    if isinstance(memory_s, bool) or not isinstance(memory_s, (int, float)) or not memory_s > 0:
        raise ValueError(f"memory_s must be a number of seconds above 0, got {memory_s!r}")
    uses_reid = tracker == "botsort" and settings.get("use_embeddings", True) is not False
    cmc_default = tracker == "botsort"  # BoxMOT's defaults: BotSort compensates camera motion, ByteTrack doesn't
    uses_frames = uses_reid or settings.get("use_cmc", cmc_default) is True
    if uses_reid:
        if reid_weights is None or not Path(reid_weights).is_file():
            raise FileNotFoundError(f"{tracker} with appearance needs reid_weights, a local file; got {reid_weights}")
        if reid_device not in DEVICES:
            raise ValueError(f"reid_device must be one of {DEVICES}, got {reid_device!r}")
    elif reid_weights is not None or reid_device is not None:
        raise ValueError(f"{tracker} with these settings uses no appearance model; leave reid_weights and reid_device out")
    if "instances" not in detections.tables:
        raise TypeError(f"boxmot.track needs a detection run; {detections.id} wrote {detections.tables}")
    frame_set = frame_set_of(m, detections)  # a student's yolo.predict has two inputs, the model and the frames
    if frame_set is None:
        raise TypeError(f"{detections.id} covers no frame set (inputs {detections.inputs}); the tracker steps through one")
    frames = m.run(frame_set)
    classes = [c for (c,) in m.sql('SELECT DISTINCT "class" FROM instances WHERE run_id = ?', [detections.id]).fetchall()]
    if len(classes) > 1:  # none is fine: an idle clip, a weak student; the run is then empty too
        raise ValueError(f"boxmot.track tracks one class at a time; {detections.id} has {sorted(classes)}")

    order = m.sql("""SELECT s.media_id, s.frame_idx, f.pts FROM frame_sets s
                     JOIN frames f USING (media_id, frame_idx)
                     WHERE s.run_id = ? ORDER BY s.media_id, f.pts""", [frames.id]).fetchall()
    steps: dict[str, list[tuple[int, float]]] = defaultdict(list)
    for media_id, frame_idx, pts in order:
        steps[media_id].append((frame_idx, pts))
    max_lost: dict[str, int] = {}
    for media_id, seq in steps.items():
        gaps = sorted(b[1] - a[1] for a, b in zip(seq, seq[1:]))
        if gaps and gaps[-1] > MAX_GAP_RATIO * gaps[len(gaps) // 2]:
            raise ValueError(f"{media_id}: frame set {frames.id} has a {gaps[-1]:.2f} s gap against a "
                             f"{gaps[len(gaps) // 2]:.2f} s step; tracking needs a steady sample")
        # One frame (an image) has no step and nothing to lose: any memory does.
        max_lost[media_id] = max(1, round(memory_s / gaps[len(gaps) // 2])) if gaps else 1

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

    config: dict[str, Any] = {"tracker": tracker, "settings": settings, "memory_s": memory_s}
    if uses_reid:
        config.update(reid_weights=m.layout.relative_media_path(Path(reid_weights).resolve()), reid_device=reid_device)
    files: dict[tuple[str, int], Path] = {}
    if uses_frames:
        files = {(mid, fi): p for mid, fi, p in cache_frames(m, sorted(in_set))}
    # The frame set as an input too, so frame_set_of (and evaluate, curate, m.dataset) finds the frames
    # the tracked boxes cover; unless the detections hold it themselves (human.annotate), when it's one input.
    inputs = [detections.id] if frames.id == detections.id else [frames.id, detections.id]
    with m.writer(step="boxmot.track", config=config, inputs=inputs, model=tracker) as w:
        w.add_provenance(boxmot=vendor_commit(BOXMOT_DIR))
        if uses_reid:
            w.add_provenance(reid_weights_sha256=file_sha256(Path(reid_weights)))
        spec = {"tracker": tracker, "settings": settings,
                "reid_weights": str(Path(reid_weights).resolve()) if uses_reid else None,
                "reid_device": reid_device if uses_reid else None,
                "media": [
                    {"media_id": mid, "max_lost_frames": max_lost[mid], "width": sizes[mid][0], "height": sizes[mid][1],
                     "frames": [boxes.get((mid, fi), []) for fi, _ in seq],
                     "frame_files": [str(files[(mid, fi)]) for fi, _ in seq] if uses_frames else None}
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
from rin.servants.boxmot.embed import embed_boxes  # noqa: E402  (boxmot.embed_boxes beside boxmot.track)
