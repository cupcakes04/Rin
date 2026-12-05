"""DINOv3 embedding job. Runs in this folder's own environment; imports nothing from Rin.

    uv run --project src/rin/servants/dinov3 python job.py <spec.json>

Reads spec.json (model, revision, size, what, batch_size, images) and writes, next to it:
- embeddings.npy: float16, (len(what) * len(images), dim). Rows are grouped by kind in the
  order of `what`; within a kind, in the order of `images`. With `boxes` (what = ["box_pooled"]),
  one row per box instead, image by image, each image's boxes in their order.
- job.json: the model revision and library versions, for the run's provenance.
"""

from __future__ import annotations

import json
import sys
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import transformers
from huggingface_hub import try_to_load_from_cache
from PIL import Image
from transformers import AutoImageProcessor, AutoModel

PREFETCH = 3
"""Batches read and preprocessed ahead on CPU threads while the GPU works."""


def main(spec_file: Path) -> None:
    spec = json.loads(spec_file.read_text())
    out_dir = spec_file.parent
    width, height = spec["size"]
    what, paths, batch_size = spec["what"], spec["images"], spec["batch_size"]
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is not available to the DINOv3 job")

    # Offline, at the pinned commit: a run never quietly downloads a newer model.
    pinned = {"revision": spec["revision"], "local_files_only": True}
    # One processor per prefetch thread: a shared one isn't documented as thread-safe.
    local = threading.local()

    def processor() -> AutoImageProcessor:
        if not hasattr(local, "processor"):
            local.processor = AutoImageProcessor.from_pretrained(spec["model"], **pinned)
        return local.processor

    # float32 weights + float16 autocast: matrix products run in float16, while the steps that
    # can overflow stay in float32. Weights loaded *as* float16 overflow inside the network and
    # every vector comes out NaN (measured here); this setting matches float32 (cosine 1.0000).
    model = AutoModel.from_pretrained(spec["model"], dtype=torch.float32, attn_implementation="sdpa", **pinned)
    model = model.cuda().eval()
    registers = model.config.num_register_tokens
    patch = model.config.patch_size
    if height % patch or width % patch:
        raise SystemExit(f"size {width}x{height} isn't a multiple of the model's patch size {patch}")
    n = len(paths)
    boxes = spec.get("boxes")
    if boxes is not None and (what != ["box_pooled"] or len(boxes) != n):
        raise SystemExit("boxes needs what = ['box_pooled'] and one list of boxes per image")
    first_row = np.concatenate([[0], np.cumsum([len(b) for b in boxes])]) if boxes is not None else None
    rows = int(first_row[-1]) if boxes is not None else len(what) * n
    vectors = np.lib.format.open_memmap(
        out_dir / "embeddings.npy", mode="w+", dtype=np.float16, shape=(rows, model.config.hidden_size)
    )

    def prepare(batch: list[str]) -> torch.Tensor:
        images = []
        for p in batch:
            with Image.open(p) as image:
                images.append(image.convert("RGB"))
        inputs = processor()(images=images, size={"height": height, "width": width}, return_tensors="pt")
        return inputs["pixel_values"]

    starts = range(0, n, batch_size)
    started = time.perf_counter()
    autocast = torch.autocast("cuda", dtype=torch.float16)
    with ThreadPoolExecutor(max_workers=PREFETCH) as pool, torch.inference_mode(), autocast:
        pending: list[Future[torch.Tensor]] = [pool.submit(prepare, paths[s : s + batch_size]) for s in starts[:PREFETCH]]
        for b, s in enumerate(starts):
            pixels = pending.pop(0).result()
            if b + PREFETCH < len(starts):
                nxt = starts[b + PREFETCH]
                pending.append(pool.submit(prepare, paths[nxt : nxt + batch_size]))
            if pixels.shape[-2:] != (height, width):
                raise RuntimeError(f"The processor made {tuple(pixels.shape[-2:])}, not {(height, width)}")
            tokens = model(pixel_values=pixels.to("cuda")).last_hidden_state.float()
            if not torch.isfinite(tokens).all():
                raise RuntimeError(f"Non-finite DINOv3 output in the batch starting at image {s}")
            # tokens: [CLS, `registers` register tokens, patch tokens...]
            if boxes is not None:
                grid = tokens[:, 1 + registers :].reshape(len(pixels), height // patch, width // patch, -1).permute(0, 3, 1, 2)
                for j in range(len(pixels)):
                    pooled = pool_boxes(grid[j], boxes[s + j], spec["margin"], spec["grid"])
                    vectors[first_row[s + j] : first_row[s + j + 1]] = pooled.to(torch.float16).cpu().numpy()
            else:
                by_kind = {"cls": tokens[:, 0], "mean_patch": tokens[:, 1 + registers :].mean(dim=1)}
                for k, kind in enumerate(what):
                    vectors[k * n + s : k * n + s + len(pixels)] = by_kind[kind].to(torch.float16).cpu().numpy()
            if (b + 1) % 20 == 0 or b + 1 == len(starts):
                done = min(s + batch_size, n)
                print(f"{done}/{n} frames, {done / (time.perf_counter() - started):.1f} frames/s", flush=True)
    vectors.flush()
    del vectors

    (out_dir / "job.json").write_text(json.dumps({
        "model_revision": _revision(spec["model"], spec["revision"]),
        "versions": {"torch": torch.__version__, "transformers": transformers.__version__},
    }))


def pool_boxes(grid: torch.Tensor, boxes: list[list[float]], margin: float, bins: int) -> torch.Tensor:
    """RoIAlign of each box on one image's patch grid (C, h, w), as v1's pooler: the box widened
    by `margin` of its size on each side and clamped to the image, `bins` x `bins` bin centres
    sampled bilinearly (grid_sample with align_corners=False, so -1 and +1 are the image's edges
    and normalized u maps to 2u - 1; samples past an edge take the border patch), then averaged.
    boxes: [x0, y0, x1, y1] in [0, 1]. Returns (len(boxes), C)."""
    b = torch.tensor(boxes, dtype=torch.float32, device=grid.device)
    w, h = b[:, 2] - b[:, 0], b[:, 3] - b[:, 1]
    x0, x1 = (b[:, 0] - margin * w).clamp(0, 1), (b[:, 2] + margin * w).clamp(0, 1)
    y0, y1 = (b[:, 1] - margin * h).clamp(0, 1), (b[:, 3] + margin * h).clamp(0, 1)
    centres = (torch.arange(bins, device=grid.device, dtype=torch.float32) + 0.5) / bins
    gx = 2 * (x0[:, None] + centres[None] * (x1 - x0)[:, None]) - 1          # (n, bins)
    gy = 2 * (y0[:, None] + centres[None] * (y1 - y0)[:, None]) - 1
    mesh = torch.stack([gx[:, None, :].expand(-1, bins, -1), gy[:, :, None].expand(-1, -1, bins)], dim=-1)
    sample = mesh.reshape(1, len(boxes), bins * bins, 2)                      # one row of samples per box
    out = F.grid_sample(grid[None].float(), sample, mode="bilinear", padding_mode="border", align_corners=False)
    return out[0].mean(dim=2).T                                               # (C, n, bins²) -> (n, C)


def _revision(model: str, revision: str) -> str:
    """The Hugging Face commit the weights came from: the cache keeps each download under
    snapshots/<commit>/, so the folder holding config.json names it."""
    config = try_to_load_from_cache(model, "config.json", revision=revision)
    if not isinstance(config, str):
        raise RuntimeError(f"{model} loaded, but its config.json at {revision} isn't in the Hugging Face cache")
    return Path(config).parent.name


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: job.py <spec.json>")
    main(Path(sys.argv[1]))
