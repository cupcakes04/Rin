"""sam3.stream: SAM3 holds pointed objects through recorded frames fed as if live (S2, M8).

The caller (this file) runs in the core environment; the job (stream_job.py) in SAM3's own, on the
engine's StreamingTrackSession (Transformers' port of SAM 3):

    caller: check the targets, cache their frames, write spec.json  ->  job: write job.json
    caller: turn pixels into [0, 1] boxes, write the processed frames and the boxes, file the run
"""

from __future__ import annotations

import json
import re
import statistics
from pathlib import Path
from typing import Any

import pyarrow as pa

from rin.master import Master
from rin.run import Run
from rin.servants.checksum import file_sha256
from rin.servants.frame_cache import cache_frames
from rin.servants.launch import run_job
from rin.store import vendor_commit
from rin.store.schema import TABLES

JOB_DIR = Path(__file__).resolve().parent
ENGINE_DIR = JOB_DIR.parents[3] / "vendors" / "sam3_engine"
TARGET_KEYS = {"target", "class", "media_id", "point_frame", "stop_frame", "box"}


def stream(
    m: Master,
    frames: Run,
    targets: list[dict[str, Any]],
    *,
    model_dir: str | Path,
    image_checkpoint: str | Path,
    memory_frame_selection: str,
    memory_stride_frames: int,
    clean_masks: bool,
    every_nth: int = 1,
    masks: bool = True,
) -> Run:
    """Point at each target once, then let SAM3 hold it through the frames that follow (GPU).

    frames:           a frame set holding every frame a target is fed (each from its point frame to
                      its stop frame, every `every_nth`).
    targets:          one dict per object pointed at: `target` (an int, stored as `track_id`),
                      `class`, `media_id`, `point_frame`, `stop_frame` (the last frame fed, at most),
                      `box` (x0, y0, x1, y1) in [0, 1] on the point frame: what a person points with.
                      Each target gets its own session, so targets never interfere.
    model_dir:        SAM 3 in Hugging Face format (the engine's streaming model), inside the
                      workspace, with a REVISION file naming its facebook/sam3 commit, and its
                      model.safetensors a link into the Hugging Face cache (which names the file by its
                      SHA-256, recorded as the run's checkpoint hash).
    image_checkpoint: sam3.pt inside the workspace, for the point (ImageSession turns the box into a
                      mask); its path is in config and its SHA-256 in the run's code versions.
    memory_frame_selection: which tracked frames fill the tracker's 6 memory slots (the engine's
                      `StreamingTrackSession`): "recent", the last frames processed (Transformers'
                      tracker; a person hidden for 6 processed frames is often not found again, M8), or
                      "present", the latest frames where the object was seen (Meta SAM 3's default).
    memory_stride_frames: remember only every r-th processed frame (1: every one).
    clean_masks:      SAM 3's own clean-up of the masks returned (holes filled, stray specks removed,
                      as `Sam3VideoModel` does; the engine's `clean_masks`). Without it, a speck far from
                      the person stretches the box (about 7% of masks on JRDB, M8). Output only: the
                      tracker's memory is the same either way.
    every_nth:        1 feeds every frame; n feeds every n-th frame from the point, the frames a live
                      feed would leave between them dropped.
    masks:            store each box's mask as COCO RLE.

    The run writes frame_sets (the frames fed, unranked), instances (the box around SAM3's mask on
    each frame fed where the mask isn't empty; `track_id` = the target, `score` = the tracker's), and
    metrics (seconds per frame in the session: median and 90th percentile; peak VRAM over the job and
    while tracking alone, after the image model is unloaded; frames fed; frames without a mask). A fed frame with no box is a frame where SAM3 lost the target; the
    targets and `every_nth` are in config, so the frames fed per target can be rebuilt.
    """
    model_dir, image_checkpoint = Path(model_dir).resolve(), Path(image_checkpoint).resolve()
    if not (model_dir / "REVISION").is_file():
        raise FileNotFoundError(f"{model_dir} has no REVISION file naming its facebook/sam3 commit")
    weights = model_dir / "model.safetensors"
    if not weights.is_file():
        raise FileNotFoundError(f"{model_dir} has no model.safetensors")
    sha = weights.resolve().name  # the Hugging Face cache names each file by its SHA-256
    if not re.fullmatch(r"[0-9a-f]{64}", sha):
        raise ValueError(f"{weights} must link into the Hugging Face cache (a file named by its SHA-256), "
                         f"but it resolves to {sha!r}")
    if not image_checkpoint.is_file():
        raise FileNotFoundError(f"No SAM3 checkpoint at {image_checkpoint}")
    if not isinstance(every_nth, int) or isinstance(every_nth, bool) or every_nth < 1:
        raise ValueError(f"every_nth must be a positive integer, got {every_nth!r}")
    if not isinstance(masks, bool):
        raise ValueError(f"masks must be True or False, got {masks!r}")
    if memory_frame_selection not in ("recent", "present"):
        raise ValueError(f"memory_frame_selection must be 'recent' or 'present', got {memory_frame_selection!r}")
    if not isinstance(memory_stride_frames, int) or isinstance(memory_stride_frames, bool) or memory_stride_frames < 1:
        raise ValueError(f"memory_stride_frames must be a positive integer, got {memory_stride_frames!r}")
    if not isinstance(clean_masks, bool):
        raise ValueError(f"clean_masks must be True or False, got {clean_masks!r}")
    if "frame_sets" not in frames.tables:
        raise TypeError(f"sam3.stream needs a frame set; {frames.id} wrote {frames.tables}")
    if not targets:
        raise ValueError("no targets")
    ids = [t.get("target") for t in targets]
    if len(set(ids)) != len(ids):
        raise ValueError("target ids must be unique")
    in_set = {(mid, fi) for mid, fi in m.sql("SELECT media_id, frame_idx FROM frame_sets WHERE run_id = ?",
                                              [frames.id]).fetchall()}
    sizes = {mid: (w, h) for mid, w, h in m.sql("SELECT media_id, width, height FROM media").fetchall()}
    fed: list[list[int]] = []
    for t in targets:
        if set(t) != TARGET_KEYS:
            raise ValueError(f"a target needs exactly {sorted(TARGET_KEYS)}, got {sorted(t)}")
        if (not isinstance(t["target"], int) or isinstance(t["target"], bool) or not isinstance(t["class"], str)
                or not t["class"]):
            raise ValueError(f"target {t['target']!r}: `target` must be an int and `class` a name")
        x0, y0, x1, y1 = t["box"]
        if not (0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1):
            raise ValueError(f"target {t['target']}: box {t['box']} isn't inside [0, 1] with an area")
        if not t["point_frame"] + every_nth <= t["stop_frame"]:
            raise ValueError(f"target {t['target']}: stop_frame {t['stop_frame']} leaves no frame to track after "
                             f"point_frame {t['point_frame']} at every_nth {every_nth}")
        idx = list(range(t["point_frame"], t["stop_frame"] + 1, every_nth))
        missing = [i for i in idx if (t["media_id"], i) not in in_set]
        if missing:
            raise ValueError(f"target {t['target']}: frames {missing[:5]} of {t['media_id']} aren't in {frames.id}")
        fed.append(idx)

    config = {"every_nth": every_nth, "memory_frame_selection": memory_frame_selection,
              "memory_stride_frames": memory_stride_frames, "clean_masks": clean_masks, "masks": masks,
              "image_checkpoint": m.layout.relative_media_path(image_checkpoint), "targets": targets}
    revision = (model_dir / "REVISION").read_text().strip()
    with m.writer(step="sam3.stream", config=config, inputs=[frames.id], model="sam3-streaming",
                  checkpoint=m.layout.relative_media_path(model_dir)) as w:
        w.add_provenance(facebook_sam3_revision=revision, checkpoint_sha256=sha,
                         image_checkpoint_sha256=file_sha256(image_checkpoint), sam3_engine=vendor_commit(ENGINE_DIR))
        keys = sorted({(t["media_id"], i) for t, idx in zip(targets, fed, strict=True) for i in idx})
        paths = {(mid, fi): p for mid, fi, p in cache_frames(m, keys)}
        spec = {"model_dir": str(model_dir), "image_checkpoint": str(image_checkpoint), "masks": masks,
                "memory_frame_selection": memory_frame_selection, "memory_stride_frames": memory_stride_frames,
                "clean_masks": clean_masks, "targets": []}
        for t, idx in zip(targets, fed, strict=True):
            width, height = sizes[t["media_id"]]
            x0, y0, x1, y1 = t["box"]
            spec["targets"].append({
                "target": t["target"], "width": width, "height": height,
                "box_px": [x0 * width, y0 * height, x1 * width, y1 * height],
                "frames": [str(paths[(t["media_id"], i)]) for i in idx],
            })
        spec_file = w.tmp_dir / "spec.json"
        spec_file.write_text(json.dumps(spec))
        run_job(JOB_DIR, spec_file, script="stream_job.py")
        report = json.loads((w.tmp_dir / "job.json").read_text())

        rows: list[dict[str, Any]] = []
        seconds: list[float] = []
        lost = 0
        for t, idx, got in zip(targets, fed, report["targets"], strict=True):
            if got["target"] != t["target"] or len(got["results"]) != len(idx):
                raise RuntimeError(f"target {t['target']}: the job returned {len(got['results'])} frames for "
                                   f"{len(idx)} fed (target {got['target']})")
            width, height = sizes[t["media_id"]]
            seconds += got["seconds"][1:]  # the point frame also seeds the session: not a tracking step
            for r in got["results"]:
                if r["box"] is None:
                    lost += 1
                    continue
                bx0, by0, bx1, by1 = r["box"]
                if not (0 <= bx0 < bx1 <= width and 0 <= by0 < by1 <= height):
                    raise RuntimeError(f"target {t['target']}, frame {idx[r['i']]}: box {r['box']} isn't inside "
                                       f"the {width}x{height} frame (a mask of the wrong size?)")
                rows.append({
                    "instance_idx": len(rows), "media_id": t["media_id"], "frame_idx": idx[r["i"]],
                    "class": t["class"], "score": r["score"],
                    "x0": bx0 / width, "y0": by0 / height, "x1": bx1 / width, "y1": by1 / height,
                    "mask_rle": r["mask_rle"], "keypoints": None, "track_id": t["target"],
                })
        w.add_provenance(**report["versions"])
        frame_set = pa.table({"media_id": [k[0] for k in keys], "frame_idx": pa.array([k[1] for k in keys], pa.int64()),
                              "rank": pa.nulls(len(keys), pa.int64())})
        w.write("frame_sets", frame_set)
        w.write("instances", pa.Table.from_pylist(rows, schema=TABLES["instances"]))
        per_frame = sorted(seconds)
        p90 = per_frame[int(0.9 * (len(per_frame) - 1))]
        n_fed = sum(len(i) for i in fed)
        w.write("metrics", pa.table({
            "name": ["seconds_per_frame_median", "seconds_per_frame_p90", "peak_vram_gib", "peak_vram_tracking_gib",
                     "frames_fed", "frames_without_mask", "job_seconds"],
            "class": pa.nulls(7, pa.string()),
            "value": [statistics.median(per_frame), p90, report["peak_vram_gib"], report["peak_vram_tracking_gib"],
                      float(n_fed), float(lost), report["seconds"]],
        }))
        print(f"sam3.stream: {len(targets)} targets, {n_fed} frames fed, {lost} without a mask; "
              f"{statistics.median(per_frame):.3f} s/frame (median), "
              f"peak VRAM {report['peak_vram_gib']:.1f} GiB ({report['peak_vram_tracking_gib']:.1f} tracking), "
              f"job {report['seconds']:.0f} s")
        spec_file.unlink()
        (w.tmp_dir / "job.json").unlink()
    return m.run(w.run_id)
