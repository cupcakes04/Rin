"""ReID embedding job: one vector per box, from BoxMOT's ReID runtime. Runs in this folder's own
environment; imports nothing from Rin.

    uv run --project src/rin/servants/boxmot python embed_job.py <spec.json>

Reads spec.json: {reid_weights, reid_device, images: [path], sizes: [[width, height]],
boxes: [[[x0, y0, x1, y1] in [0, 1], ...] per image]} and writes, next to it, embeddings.npy
(float16, one L2-normalised row per box, images in order, boxes in order within an image) and
job.json (versions, cost). Frames go to the model as BGR uint8, as BoxMOT's trackers give them.
The ReID model loads from the local file only.
"""

from __future__ import annotations

import json
import sys
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np
from boxmot.reid.core.runtime import ReID
from PIL import Image


def main(spec_file: Path) -> None:
    spec = json.loads(spec_file.read_text())
    weights = Path(spec["reid_weights"])
    if not weights.is_file():
        raise FileNotFoundError(weights)
    reid = ReID(weights=weights, device=spec["reid_device"])
    rows: list[np.ndarray] = []
    started = time.perf_counter()
    for k, (path, (width, height), boxes) in enumerate(zip(spec["images"], spec["sizes"], spec["boxes"], strict=True)):
        rgb = np.asarray(Image.open(path).convert("RGB"))
        if rgb.shape != (height, width, 3):
            raise ValueError(f"{path} is {rgb.shape}, expected {(height, width, 3)}")
        bgr = np.ascontiguousarray(rgb[..., ::-1])
        px = np.ascontiguousarray(np.array(boxes, dtype=np.float32) * [width, height, width, height], dtype=np.float32)
        feats = reid(bgr, px)
        if feats.shape[0] != len(boxes):
            raise RuntimeError(f"{path}: {feats.shape[0]} vectors for {len(boxes)} boxes")
        rows.append(feats.astype(np.float16))
        if k % 2000 == 1999 or k == len(spec["images"]) - 1:
            print(f"{k + 1}/{len(spec['images'])} frames", flush=True)
    np.save(spec_file.parent / "embeddings.npy", np.concatenate(rows))
    (spec_file.parent / "job.json").write_text(json.dumps({
        "versions": {"boxmot_version": version("boxmot"), "torch": version("torch"), "numpy": np.__version__},
        "seconds": time.perf_counter() - started,
    }))


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: embed_job.py <spec.json>")
    main(Path(sys.argv[1]))
