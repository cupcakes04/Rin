"""EmbeddingGemma 2 embedding job. Runs in this folder's own environment; imports nothing from Rin.

    uv run --project src/rin/servants/gemma python job.py <spec.json>

Reads spec.json (revision, image_tokens, batch_size, images) and writes, next to it:
- embeddings.npy: float16, (len(images), 768), one unit vector per image, in the order of `images`;
- job.json: the model revision and library versions, for the run's provenance.
Each image is an image-only item (no task prefix), embedded through the user's engine, which
checks every input and refuses NaN output.
"""

from __future__ import annotations

import json
import sys
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np

import embeddinggemma_engine as eg

CHUNK = 512
"""Images handed to the engine per call: progress lines, and a bounded list of open items."""


def main(spec_file: Path) -> None:
    spec = json.loads(spec_file.read_text())
    out_dir = spec_file.parent
    paths = spec["images"]
    config = eg.EngineConfig(revision=spec["revision"], modalities=("text", "image"),
                             image_tokens=spec["image_tokens"], batch_size=spec["batch_size"],
                             device="cuda", dtype="bfloat16")
    n = len(paths)
    vectors = None
    revision = None
    started = time.perf_counter()
    with eg.EmbeddingEngine(config) as engine:
        for s in range(0, n, CHUNK):
            # embed_documents and embed give the same vector for an image-only item; documents
            # is the side a frame plays when a query searches the pool.
            out = engine.embed_documents([eg.Item.image(p) for p in paths[s : s + CHUNK]], task="search")
            if vectors is None:
                vectors = np.lib.format.open_memmap(out_dir / "embeddings.npy", mode="w+", dtype=np.float16,
                                                    shape=(n, out.vectors.shape[1]))
                revision = out.revision
            vectors[s : s + len(out.vectors)] = out.vectors.astype(np.float16)
            done = min(s + CHUNK, n)
            print(f"{done}/{n} frames, {done / (time.perf_counter() - started):.1f} frames/s", flush=True)
    vectors.flush()
    del vectors

    (out_dir / "job.json").write_text(json.dumps({
        "model_revision": revision,
        "versions": {p: version(p) for p in ("torch", "transformers", "sentence-transformers")},
    }))


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: job.py <spec.json>")
    main(Path(sys.argv[1]))
