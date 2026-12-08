"""dinov3.embed: one DINOv3 vector per frame; dinov3.embed_boxes: one per box of a labels run.
Both computed by a batch job in the DINOv3 environment.

The caller (this file) runs in the core environment. The job (job.py) runs in this folder's own
environment and imports nothing from Rin. They meet in the run's temporary folder:

    caller: open the run, cache the frames, write spec.json  ->  job: write embeddings.npy, job.json
    caller: check the array, write the embeddings table, file the run
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pyarrow as pa

from rin.servants.frame_cache import cache_frames, cached_frames
from rin.servants.launch import run_job
from rin.master import Master
from rin.run import Run

JOB_DIR = Path(__file__).resolve().parent
KINDS = ("cls", "mean_patch")
"""cls: the class token. mean_patch: the mean of the patch tokens, register tokens left out."""
POOL_GRID = 7
"""embed_boxes samples each box at POOL_GRID x POOL_GRID bin centres (RoIAlign, one sample per bin)."""


def _check_model(model: str, revision: str, size, batch_size: int) -> None:
    if not isinstance(model, str) or not model:
        raise ValueError(f"model must be a Hugging Face model id, got {model!r}")
    if not isinstance(revision, str) or len(revision) != 40 or any(c not in "0123456789abcdef" for c in revision):
        raise ValueError(f"revision must be a 40-character commit hash, got {revision!r}")
    if len(size) != 2 or any(not isinstance(s, int) or isinstance(s, bool) or s < 16 or s % 16 for s in size):
        raise ValueError(f"size must be (width, height), each a multiple of 16, got {size!r}")
    if not isinstance(batch_size, int) or isinstance(batch_size, bool) or batch_size < 1:
        raise ValueError(f"batch_size must be a positive integer, got {batch_size!r}")


def embed(
    m: Master,
    frames: Run,
    *,
    model: str,
    revision: str,
    size: tuple[int, int] = (896, 512),
    what: list[str] | tuple[str, ...] = ("cls",),
    batch_size: int = 32,
) -> Run:
    """Embed every frame of a frame set with DINOv3 (GPU).

    model:      a Hugging Face DINOv3 id, e.g. "facebook/dinov3-vitl16-pretrain-lvd1689m".
    revision:   the model's commit (40 hex characters), already in the Hugging Face cache: the
                job loads offline, so a run never quietly uses a newer model. The cached commit
                is the folder name under ~/.cache/huggingface/hub/models--<org>--<name>/snapshots/.
    size:       (width, height) the frames are resized to; multiples of 16 (the patch size).
                The default keeps 16:9, so a person 100 px tall at 1080p spans about 3 patches.
    what:       vector kinds, from KINDS. One row per frame and kind in embeddings.npy.
    batch_size: frames per forward pass.
    """
    _check_model(model, revision, size, batch_size)
    what = list(what)
    if not what or any(k not in KINDS for k in what) or len(set(what)) != len(what):
        raise ValueError(f"what must be distinct kinds from {KINDS}, got {what!r}")
    if "frame_sets" not in frames.tables:
        raise TypeError(f"dinov3.embed needs a frame set; {frames.id} wrote {frames.tables}")
    if not m.sql("SELECT 1 FROM frame_sets WHERE run_id = ? LIMIT 1", [frames.id]).fetchall():
        raise ValueError(f"Frame set {frames.id} is empty")  # else the job fails late, on a (0, dim) array

    config = {"size": list(size), "what": what, "batch_size": batch_size}
    with m.writer(step="dinov3.embed", config=config, inputs=[frames.id], model=model) as w:
        images = cached_frames(m, frames)  # inside the run: decoding is part of what the step costs
        spec = {"model": model, "revision": revision, **config, "images": [str(p) for _, _, p in images]}
        spec_file = w.tmp_dir / "spec.json"
        spec_file.write_text(json.dumps(spec))
        run_job(JOB_DIR, spec_file)

        report = json.loads((w.tmp_dir / "job.json").read_text())
        vectors = np.load(w.tmp_dir / "embeddings.npy", mmap_mode="r")
        n = len(images)
        if vectors.ndim != 2 or vectors.shape[0] != n * len(what) or vectors.dtype != np.float16:
            raise RuntimeError(
                f"The job wrote {vectors.shape} {vectors.dtype}; expected ({n * len(what)}, dim) float16"
            )
        if not np.isfinite(vectors).all():
            raise RuntimeError("The job wrote non-finite values (NaN or inf) into embeddings.npy")
        del vectors
        if report["model_revision"] != revision:
            raise RuntimeError(f"The job loaded {model} at {report['model_revision']}, not {revision}")
        w.add_provenance(checkpoint=revision, **report["versions"])
        w.write("embeddings", pa.table({
            "row": pa.array(range(n * len(what)), pa.int64()),
            "media_id": [media_id for media_id, _, _ in images] * len(what),
            "frame_idx": pa.array([idx for _, idx, _ in images] * len(what), pa.int64()),
            "instance_idx": pa.nulls(n * len(what), pa.int64()),
            "kind": [k for k in what for _ in range(n)],
        }))
        spec_file.unlink()  # absolute paths to cached frames: derived, not provenance
        (w.tmp_dir / "job.json").unlink()
    return m.run(w.run_id)


def embed_boxes(
    m: Master,
    frames: Run,
    labels: Run,
    *,
    where: str,
    model: str,
    revision: str,
    size: tuple[int, int] = (1792, 1008),
    margin: float = 0.3,
    batch_size: int = 8,
) -> Run:
    """One DINOv3 vector per box (kind `box_pooled`): the patch tokens pooled inside each box of
    `labels` passing `where` (an SQL condition on the instances columns, e.g. "score >= 0.3"), on
    the frames of `frames` (GPU). Frames without such a box get no vector. Each row's
    `instance_idx` is the box's in `labels`, the run's second input.

    The pooling is RoIAlign on the patch grid, as v1's (rin_v1/src/rin/data/transform/pooler.py):
    the box widened by `margin` of its width and height on each side (clamped to the frame), so
    a small object keeps some context; then POOL_GRID x POOL_GRID bin centres, each sampled
    bilinearly between the patches around it, and averaged.
    size: (width, height) the frames are resized to, multiples of 16. The default is twice
          dinov3.embed's: a 68 px tall object in a 1080p frame spans about 4 patches, not 2.
    """
    _check_model(model, revision, size, batch_size)
    if not isinstance(margin, (int, float)) or isinstance(margin, bool) or not 0 <= margin <= 1:
        raise ValueError(f"margin must be a number in [0, 1], got {margin!r}")
    if not isinstance(where, str) or not where.strip():
        raise ValueError(f"where must be an SQL condition, got {where!r}")
    if "frame_sets" not in frames.tables:
        raise TypeError(f"embed_boxes needs a frame set; {frames.id} wrote {frames.tables}")
    if "instances" not in labels.tables:
        raise TypeError(f"embed_boxes needs a labels run; {labels.id} wrote {labels.tables}")
    boxes = m.sql(
        f"""SELECT i.media_id, i.frame_idx, i.instance_idx, i.x0, i.y0, i.x1, i.y1
            FROM instances i JOIN (SELECT DISTINCT media_id, frame_idx FROM frame_sets WHERE run_id = ?) s
                 USING (media_id, frame_idx)
            WHERE i.run_id = ? AND ({where})
            ORDER BY i.media_id, i.frame_idx, i.instance_idx""",
        [frames.id, labels.id],
    ).fetchall()
    if not boxes:
        raise ValueError(f"{labels.id} has no box passing {where!r} on the frames of {frames.id}")

    config = {"size": list(size), "margin": margin, "grid": POOL_GRID, "where": where, "batch_size": batch_size}
    with m.writer(step="dinov3.embed_boxes", config=config, inputs=[frames.id, labels.id], model=model) as w:
        by_frame: dict[tuple[str, int], list] = {}
        for media_id, idx, inst, *corners in boxes:
            by_frame.setdefault((media_id, idx), []).append((inst, corners))
        images = [((a, b), p) for a, b, p in cache_frames(m, list(by_frame))]  # only frames holding a box
        order = [(k, inst) for k, _ in images for inst, _ in by_frame[k]]  # the job's row order
        spec = {"model": model, "revision": revision, "size": list(size), "what": ["box_pooled"],
                "batch_size": batch_size, "margin": margin, "grid": POOL_GRID,
                "images": [str(p) for _, p in images],
                "boxes": [[c for _, c in by_frame[k]] for k, _ in images]}  # [x0, y0, x1, y1] in [0, 1]
        spec_file = w.tmp_dir / "spec.json"
        spec_file.write_text(json.dumps(spec))
        run_job(JOB_DIR, spec_file)

        report = json.loads((w.tmp_dir / "job.json").read_text())
        vectors = np.load(w.tmp_dir / "embeddings.npy", mmap_mode="r")
        n = len(order)
        if vectors.ndim != 2 or vectors.shape[0] != n or vectors.dtype != np.float16:
            raise RuntimeError(f"The job wrote {vectors.shape} {vectors.dtype}; expected ({n}, dim) float16")
        if not np.isfinite(vectors).all():
            raise RuntimeError("The job wrote non-finite values (NaN or inf) into embeddings.npy")
        del vectors
        if report["model_revision"] != revision:
            raise RuntimeError(f"The job loaded {model} at {report['model_revision']}, not {revision}")
        w.add_provenance(checkpoint=revision, **report["versions"])
        w.write("embeddings", pa.table({
            "row": pa.array(range(n), pa.int64()),
            "media_id": [k[0] for k, _ in order],
            "frame_idx": pa.array([k[1] for k, _ in order], pa.int64()),
            "instance_idx": pa.array([inst for _, inst in order], pa.int64()),
            "kind": ["box_pooled"] * n,
        }))
        spec_file.unlink()
        (w.tmp_dir / "job.json").unlink()
    return m.run(w.run_id)
