"""SAM3 streaming job: hold pointed objects through recorded frames fed as if live (M8). Runs in this
folder's own environment; imports nothing from Rin.

    uv run --project src/rin/servants/sam3 python stream_job.py <spec.json>

Reads spec.json: {model_dir, image_checkpoint, masks, memory_frame_selection, memory_stride_frames,
targets: [{target, width, height, box_px,
frames: [path, ...]}]}, where a target's frames are the ones to feed, the point frame first. Per target:
ImageSession turns the box into a mask on the point frame, then a fresh StreamingTrackSession starts
from that mask and is fed the other frames in order. Writes job.json next to it: per target, one
result per fed frame ({i, box, score, mask_rle}, or box null when the mask is empty), the seconds
each frame took in the session, plus library versions, peak VRAM and the job's own time.
"""

from __future__ import annotations

import json
import sys
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np
import sam3_engine as se
import torch
from PIL import Image
from pycocotools import mask as mask_util

TARGET_OBJ_ID = 0


def _record(i: int, result: se.FrameResult, masks: bool) -> dict:
    if not result.has_object(TARGET_OBJ_ID):  # an empty mask on this frame: lost
        return {"i": i, "box": None, "score": None, "mask_rle": None}
    obj = result.object(TARGET_OBJ_ID)
    if obj.mask_box_xyxy_px is None:
        return {"i": i, "box": None, "score": None, "mask_rle": None}
    rle = None
    if masks:
        rle = mask_util.encode(np.asfortranarray(obj.mask.astype(np.uint8)))["counts"].decode("ascii")
    return {"i": i, "box": [float(v) for v in obj.mask_box_xyxy_px], "score": float(obj.score), "mask_rle": rle}


def main(spec_file: Path) -> None:
    spec = json.loads(spec_file.read_text())
    engine = se.Sam3Engine(se.EngineConfig(
        image_checkpoint_path=spec["image_checkpoint"],
        streaming_model_dir_path=spec["model_dir"],
    ))
    out: list[dict] = []
    started = time.perf_counter()
    with engine:
        for k, t in enumerate(spec["targets"]):
            point = Image.open(t["frames"][0]).convert("RGB")
            if point.size != (t["width"], t["height"]):
                raise ValueError(f"target {t['target']}: frame {t['frames'][0]} is {point.size}, "
                                 f"expected {(t['width'], t['height'])}")
            with engine.open_image_session(images=[point]) as img:
                seed = img.segment_object(
                    image_idx=0, obj_id=TARGET_OBJ_ID, points_xy_px=None, point_labels=None,
                    box_xyxy_px=tuple(t["box_px"]), keep_previous_prompts=False, use_previous_mask=False,
                )
            if seed.mask_box_xyxy_px is None:
                raise RuntimeError(f"target {t['target']}: SAM3 made an empty mask from the point box {t['box_px']}")
            session = engine.open_streaming_track_session(
                frame_width_px=t["width"], frame_height_px=t["height"], evict_after_missing_frames=None,
                memory_stride_frames=spec["memory_stride_frames"], memory_frame_selection=spec["memory_frame_selection"],
            )
            results, seconds = [], []
            try:
                tic = time.perf_counter()
                first = session.add_object_masks(frame=point, obj_ids=[TARGET_OBJ_ID], masks=[seed.mask.copy()],
                                                 labels=["target"])
                seconds.append(time.perf_counter() - tic)
                results.append(_record(0, first, spec["masks"]))
                for i, path in enumerate(t["frames"][1:], start=1):
                    frame = Image.open(path).convert("RGB")
                    tic = time.perf_counter()
                    result = session.process_frame(frame=frame)
                    seconds.append(time.perf_counter() - tic)
                    results.append(_record(i, result, spec["masks"]))
            finally:
                session.close()
            out.append({"target": t["target"], "seed_area_px": int(seed.mask.sum()), "results": results,
                        "seconds": seconds})
            lost = sum(r["box"] is None for r in results)
            print(f"target {k + 1}/{len(spec['targets'])} ({t['target']}): {len(results)} frames, "
                  f"{lost} without a mask, {np.median(seconds):.3f} s/frame", flush=True)
    (spec_file.parent / "job.json").write_text(json.dumps({
        "targets": out,
        "versions": {name: version(name) for name in ("sam3_engine", "torch", "transformers", "numpy")},
        "peak_vram_gib": torch.cuda.max_memory_allocated() / 2**30,
        "seconds": time.perf_counter() - started,
    }))


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: stream_job.py <spec.json>")
    main(Path(sys.argv[1]))
