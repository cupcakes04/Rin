"""M6 step 3, the query side: every vector the shortlist methods compare frames against.

Runs in the Gemma servant's environment and imports nothing from Rin (as a servant's job):

    uv run --locked --project src/rin/servants/gemma python dev/research/m6_shortlist/queries_job.py <spec.json>

Reads spec.json (written by `run.py prepare`) and writes queries.npz beside it:
- search:  text queries, `search` task, query side          (n_search, 768)
- labels:  label descriptions, `similarity` task             (n_labels, 768)
- crops:   example crops of the concept, image-only          (n_crops, 768)
- mixed:   "<text>" + each crop in one query item, `search`  (n_crops, 768)
- tiles:   2 x 2 tiles of each subsample frame, image-only   (n_frames, 4, 768), top-left, top-right,
           bottom-left, bottom-right
An image-only item has no task prefix, so crops and tiles sit in the same space as the stored
frame vectors (measured: cosine 1.0 across tasks).
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

import embeddinggemma_engine as eg


def crop(path: str, box: list[float]) -> Image.Image:
    with Image.open(path) as image:
        return image.convert("RGB").crop(tuple(box))


def tiles(path: str) -> list[Image.Image]:
    with Image.open(path) as image:
        image = image.convert("RGB")
        w, h = image.size
        return [image.crop((x, y, x + w // 2, y + h // 2)) for y in (0, h // 2) for x in (0, w // 2)]


def main(spec_file: Path) -> None:
    spec = json.loads(spec_file.read_text())
    config = eg.EngineConfig(revision=spec["revision"], modalities=("text", "image"), image_tokens=280,
                             batch_size=8, device="cuda", dtype="bfloat16")
    out = {}
    with eg.EmbeddingEngine(config) as engine:
        out["search"] = engine.embed_queries(spec["search"], task="search").vectors
        out["labels"] = engine.embed(spec["labels"], task="similarity").vectors
        crops = [crop(c["path"], c["box"]) for c in spec["crops"]]
        out["crops"] = engine.embed_documents([eg.Item.image(c) for c in crops], task="search").vectors
        out["mixed"] = engine.embed_queries([eg.Item.of(spec["mixed_text"], eg.Image(c)) for c in crops],
                                            task="search").vectors
        frames, started, chunk = spec["tile_frames"], time.perf_counter(), 128
        tile_vectors = np.zeros((len(frames), 4, out["search"].shape[1]), np.float32)
        for s in range(0, len(frames), chunk):
            items = [eg.Item.image(t) for p in frames[s : s + chunk] for t in tiles(p)]
            tile_vectors[s : s + chunk] = engine.embed_documents(items, task="search").vectors.reshape(-1, 4, tile_vectors.shape[2])
            done = min(s + chunk, len(frames))
            print(f"tiles: {done}/{len(frames)} frames, {4 * done / (time.perf_counter() - started):.1f} tiles/s", flush=True)
        out["tiles"] = tile_vectors
    np.savez(spec_file.parent / "queries.npz", **out)
    print("wrote", {k: v.shape for k, v in out.items()}, flush=True)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: queries_job.py <spec.json>")
    main(Path(sys.argv[1]))
