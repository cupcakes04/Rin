"""boxmot.embed_boxes: one ReID vector per box, from BoxMOT's ReID model (the caller; the job is
embed_job.py, in the BoxMOT environment).

A ReID model is trained so that two crops of the same person sit close together and crops of two
people sit apart; trackers with appearance (BotSort) use it to tell people apart. Here it gives
each box a fingerprint that later steps can compare (M8: does a new track look like the person
pointed at?).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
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
DEVICES = ("cpu", "cuda")
KIND = "reid"


def embed_boxes(m: Master, labels: Run, *, where: str, reid_weights: Path, reid_device: str) -> Run:
    """One ReID vector per box of `labels` passing `where` (an SQL condition on the instances
    columns, e.g. "track_id IS NOT NULL"), on the frames of `labels`' frame set; kind `reid`,
    `instance_idx` the box's in `labels`. L2-normalised, so a dot product is the cosine similarity.

    reid_weights: the ReID model file, local (the run records its path and SHA-256); BoxMOT's
                  stock one is `osnet_x0_25_msmt17.pt` (docs/install.md).
    reid_device:  "cpu" or "cuda".
    """
    if not isinstance(where, str) or not where.strip():
        raise ValueError(f"where must be an SQL condition, got {where!r}")
    if not Path(reid_weights).is_file():
        raise FileNotFoundError(f"reid_weights must be a local file; got {reid_weights}")
    if reid_device not in DEVICES:
        raise ValueError(f"reid_device must be one of {DEVICES}, got {reid_device!r}")
    if "instances" not in labels.tables:
        raise TypeError(f"embed_boxes needs a labels run; {labels.id} wrote {labels.tables}")
    frame_set = frame_set_of(m, labels)
    if frame_set is None:
        raise TypeError(f"{labels.id} covers no frame set (inputs {labels.inputs})")
    boxes = m.sql(
        f"""SELECT i.media_id, i.frame_idx, i.instance_idx, i.x0, i.y0, i.x1, i.y1
            FROM instances i JOIN (SELECT DISTINCT media_id, frame_idx FROM frame_sets WHERE run_id = ?) s
                 USING (media_id, frame_idx)
            WHERE i.run_id = ? AND ({where})
            ORDER BY i.media_id, i.frame_idx, i.instance_idx""",
        [frame_set, labels.id],
    ).fetchall()
    if not boxes:
        raise ValueError(f"{labels.id} has no box passing {where!r} on the frames of {frame_set}")
    sizes = {mid: (w, h) for mid, w, h in m.sql("SELECT media_id, width, height FROM media").fetchall()}

    weights = Path(reid_weights).resolve()
    config = {"where": where, "reid_weights": m.layout.relative_media_path(weights), "reid_device": reid_device}
    inputs = [labels.id] if frame_set == labels.id else [frame_set, labels.id]  # a run holding both is one input
    with m.writer(step="boxmot.embed_boxes", config=config, inputs=inputs, model=weights.stem) as w:
        w.add_provenance(boxmot=vendor_commit(BOXMOT_DIR), reid_weights_sha256=file_sha256(weights))
        by_frame: dict[tuple[str, int], list] = {}
        for media_id, idx, inst, *corners in boxes:
            by_frame.setdefault((media_id, idx), []).append((inst, corners))
        images = [((a, b), p) for a, b, p in cache_frames(m, list(by_frame))]  # only frames holding a box
        order = [(k, inst) for k, _ in images for inst, _ in by_frame[k]]  # the job's row order
        spec = {"reid_weights": str(weights), "reid_device": reid_device,
                "images": [str(p) for _, p in images], "sizes": [list(sizes[k[0]]) for k, _ in images],
                "boxes": [[c for _, c in by_frame[k]] for k, _ in images]}  # [x0, y0, x1, y1] in [0, 1]
        spec_file = w.tmp_dir / "spec.json"
        spec_file.write_text(json.dumps(spec))
        run_job(JOB_DIR, spec_file, script="embed_job.py")

        report = json.loads((w.tmp_dir / "job.json").read_text())
        vectors = np.load(w.tmp_dir / "embeddings.npy", mmap_mode="r")
        n = len(order)
        if vectors.ndim != 2 or vectors.shape[0] != n or vectors.dtype != np.float16:
            raise RuntimeError(f"The job wrote {vectors.shape} {vectors.dtype}; expected ({n}, dim) float16")
        if not np.isfinite(vectors).all():
            raise RuntimeError("The job wrote non-finite values (NaN or inf) into embeddings.npy")
        del vectors
        w.add_provenance(**report["versions"])
        w.write("embeddings", pa.table({
            "row": pa.array(range(n), pa.int64()),
            "media_id": [k[0] for k, _ in order],
            "frame_idx": pa.array([k[1] for k, _ in order], pa.int64()),
            "instance_idx": pa.array([inst for _, inst in order], pa.int64()),
            "kind": [KIND] * n,
        }))
        print(f"boxmot.embed_boxes: {n} boxes on {len(images)} frames; job {report['seconds']:.0f} s")
        spec_file.unlink()  # absolute paths to cached frames: derived, not provenance
        (w.tmp_dir / "job.json").unlink()
    return m.run(w.run_id)
