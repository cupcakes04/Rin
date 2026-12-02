"""gemma.embed: one EmbeddingGemma 2 vector per frame, computed by a batch job in the Gemma
environment, on the user's engine in vendors/gemma_emb_engine.

The caller (this file) runs in the core environment. The job (job.py) runs in this folder's own
environment and imports nothing from Rin. They meet in the run's temporary folder:

    caller: open the run, cache the frames, write spec.json  ->  job: write embeddings.npy, job.json
    caller: check the array, write the embeddings table, file the run

A frame is embedded as an image-only item, which the model reads as just `<|image|>` with no task
prefix: the vector is the same whichever task a query later uses (measured, cosine 1.0), so one
embedding of the pool serves every query. The engine's vectors are unit length; they are stored
as float16, kind `image`.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pyarrow as pa

from rin.master import Master
from rin.run import Run
from rin.servants.frame_cache import cached_frames
from rin.servants.launch import run_job
from rin.store import vendor_commit

JOB_DIR = Path(__file__).resolve().parent
ENGINE_DIR = JOB_DIR.parents[3] / "vendors" / "gemma_emb_engine"
IMAGE_TOKENS = (70, 140, 280, 560, 1120)
"""The image budgets the model offers (soft tokens per image)."""


def embed(
    m: Master,
    frames: Run,
    *,
    revision: str,
    image_tokens: int = 280,
    batch_size: int = 8,
) -> Run:
    """Embed every frame of a frame set with EmbeddingGemma 2 (GPU).

    revision:     the model's commit (40 hex characters), already in the Hugging Face cache: the
                  engine loads offline, so a run never quietly uses a newer model.
    image_tokens: soft tokens per image, from IMAGE_TOKENS. More tokens see more detail but cost
                  more: 280 embeds about 16 frames/s on the RTX 4070 Ti SUPER, 1120 about 4
                  (measured, M6 step 3). Vectors made with different budgets don't mix.
    batch_size:   items per forward pass.
    """
    if not isinstance(revision, str) or len(revision) != 40 or any(c not in "0123456789abcdef" for c in revision):
        raise ValueError(f"revision must be a 40-character commit hash, got {revision!r}")
    if image_tokens not in IMAGE_TOKENS or isinstance(image_tokens, bool):
        raise ValueError(f"image_tokens must be one of {IMAGE_TOKENS}, got {image_tokens!r}")
    if not isinstance(batch_size, int) or isinstance(batch_size, bool) or batch_size < 1:
        raise ValueError(f"batch_size must be a positive integer, got {batch_size!r}")
    if "frame_sets" not in frames.tables:
        raise TypeError(f"gemma.embed needs a frame set; {frames.id} wrote {frames.tables}")
    if not len(frames):
        raise ValueError(f"{frames.id} holds no frames")

    config = {"image_tokens": image_tokens, "batch_size": batch_size}
    with m.writer(step="gemma.embed", config=config, inputs=[frames.id], model="google/embeddinggemma-2") as w:
        images = cached_frames(m, frames)  # inside the run: decoding is part of what the step costs
        spec = {"revision": revision, **config, "images": [str(p.resolve()) for _, _, p in images]}
        spec_file = w.tmp_dir / "spec.json"
        spec_file.write_text(json.dumps(spec))
        w.add_provenance(embeddinggemma_engine=vendor_commit(ENGINE_DIR))
        run_job(JOB_DIR, spec_file)

        report = json.loads((w.tmp_dir / "job.json").read_text())
        vectors = np.load(w.tmp_dir / "embeddings.npy", mmap_mode="r")
        n = len(images)
        if vectors.ndim != 2 or vectors.shape[0] != n or vectors.dtype != np.float16:
            raise RuntimeError(f"The job wrote {vectors.shape} {vectors.dtype}; expected ({n}, dim) float16")
        if not np.isfinite(vectors).all():
            raise RuntimeError("The job wrote non-finite values (NaN or inf) into embeddings.npy")
        norms = np.linalg.norm(np.asarray(vectors, dtype=np.float32), axis=1)
        if np.abs(norms - 1).max() > 0.01:
            raise RuntimeError(f"The job's vectors aren't unit length (norms {norms.min():.3f} to {norms.max():.3f})")
        del vectors
        if report["model_revision"] != revision:
            raise RuntimeError(f"The job loaded EmbeddingGemma 2 at {report['model_revision']}, not {revision}")
        w.add_provenance(checkpoint=revision, **report["versions"])
        w.write("embeddings", pa.table({
            "row": pa.array(range(n), pa.int64()),
            "media_id": [media_id for media_id, _, _ in images],
            "frame_idx": pa.array([idx for _, idx, _ in images], pa.int64()),
            "instance_idx": pa.nulls(n, pa.int64()),
            "kind": ["image"] * n,
        }))
        spec_file.unlink()  # absolute paths to cached frames: derived, not provenance
        (w.tmp_dir / "job.json").unlink()
    return m.run(w.run_id)
