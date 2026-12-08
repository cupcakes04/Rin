"""The DINOv3 callers, on generated media (CPU; the job is faked, so no GPU and no DINOv3
environment). The job's pooling itself is checked in its own environment (see dinov3/job.py)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pytest

from rin import Master, Run, core
from rin.servants import dinov3

DINOV3_MODULE = sys.modules["rin.servants.dinov3"]
MODEL, REV = "facebook/dinov3-vitl16-pretrain-lvd1689m", "ea8dc2863c51be0a264bab82070e3e8836b02d51"


@pytest.fixture
def frames(m: Master, clips: Path) -> Run:
    return core.sample(m, core.ingest(m, clips, split="pool"), fps=4)


@pytest.fixture
def labels(m: Master, frames: Run) -> Run:
    """A stand-in SAM3 run: on every second frame, a box at 0.9 and one at 0.2; nothing elsewhere."""
    keys = [k for k in frames.frame_set().df()[["media_id", "frame_idx"]].values.tolist()][::2]
    rows = [(k, s) for k in keys for s in (0.9, 0.2)]
    n = len(rows)
    with m.writer(step="sam3.concept", config={}, inputs=[frames.id]) as w:
        w.write("instances", pa.table({
            "instance_idx": list(range(n)), "media_id": [k[0] for k, _ in rows],
            "frame_idx": [int(k[1]) for k, _ in rows], "class": ["cart"] * n, "score": [s for _, s in rows],
            "x0": [0.1] * n, "y0": [0.2] * n, "x1": [0.3] * n, "y1": [0.6] * n,
            "mask_rle": pa.nulls(n, pa.string()), "keypoints": pa.nulls(n), "track_id": pa.nulls(n, pa.int64()),
        }))
    return m.run(w.run_id)


def _fake_job(seen: dict, *, rows_off: int = 0) -> object:
    """Stands in for job.py: box j (counted over all images) gets the vector [j, 1, 1, 1]."""

    def run(_job_dir: Path, spec_file: Path) -> None:
        spec = json.loads(spec_file.read_text())
        seen.update(spec)
        n = sum(len(b) for b in spec["boxes"]) + rows_off
        vectors = np.ones((n, 4), np.float16)
        vectors[:, 0] = np.arange(n)
        np.save(spec_file.parent / "embeddings.npy", vectors)
        (spec_file.parent / "job.json").write_text(json.dumps({"model_revision": REV, "versions": {"torch": "fake"}}))

    return run


def test_embed_boxes_files_one_vector_per_box_passing_where(m: Master, frames: Run, labels: Run,
                                                            monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict = {}
    monkeypatch.setattr(DINOV3_MODULE, "run_job", _fake_job(seen))
    run = dinov3.embed_boxes(m, frames, labels, where="score >= 0.5", model=MODEL, revision=REV)

    kept = m.sql("SELECT media_id, frame_idx, instance_idx FROM instances WHERE run_id = ? AND score >= 0.5 "
                 "ORDER BY media_id, frame_idx, instance_idx", [labels.id]).fetchall()
    table = m.sql("SELECT row, media_id, frame_idx, instance_idx, kind FROM embeddings WHERE run_id = ? ORDER BY row",
                  [run.id]).fetchall()
    assert [r[1:4] for r in table] == kept and all(r[4] == "box_pooled" for r in table)
    vectors = np.load(m.layout.run_dir(run.id) / "embeddings.npy")
    assert list(vectors[:, 0]) == list(range(len(kept)))  # row j is the job's box j
    assert len(seen["images"]) == len(kept) and all(b == [[0.1, 0.2, 0.3, 0.6]] for b in seen["boxes"])
    assert seen["what"] == ["box_pooled"] and seen["size"] == [1792, 1008] and seen["margin"] == 0.3
    assert run.inputs == [frames.id, labels.id] and run.config["where"] == "score >= 0.5"
    # Only frames holding a box are decoded into the cache (audit 2026-12-04 §2.3).
    all_frames = m.sql("SELECT media_id, frame_idx FROM frame_sets WHERE run_id = ?", [frames.id]).fetchall()
    cached = {k for k in all_frames if m.layout.frame_file(*k).exists()}
    assert cached == {tuple(k[:2]) for k in kept} and len(cached) < len(all_frames)


def test_embed_boxes_refuses_a_job_with_the_wrong_row_count(m: Master, frames: Run, labels: Run,
                                                           monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(DINOV3_MODULE, "run_job", _fake_job({}, rows_off=1))
    with pytest.raises(RuntimeError, match="expected"):
        dinov3.embed_boxes(m, frames, labels, where="score >= 0.5", model=MODEL, revision=REV)
    assert not m.sql("SELECT * FROM runs WHERE step = 'dinov3.embed_boxes'").fetchall()


@pytest.mark.parametrize("kwargs, error, message", [
    ({"where": "score >= 0.95"}, ValueError, "no box passing"),
    ({"where": "score >= 0.5", "margin": 2.0}, ValueError, "margin"),
    ({"where": "score >= 0.5", "size": (1000, 1008)}, ValueError, "multiple of 16"),
])
def test_embed_boxes_refuses_bad_arguments(m: Master, frames: Run, labels: Run, kwargs, error, message) -> None:
    with pytest.raises(error, match=message):
        dinov3.embed_boxes(m, frames, labels, model=MODEL, revision=REV, **kwargs)


def test_embed_refuses_an_empty_frame_set(m: Master, frames: Run) -> None:
    """Else the job fails late, on a (0, dim) array (audit 2026-12-07 §1.7)."""
    with m.writer(step="research.none", config={}, inputs=[frames.id]) as w:
        w.write("frame_sets", pa.table({"media_id": pa.array([], pa.string()), "frame_idx": pa.array([], pa.int64()),
                                        "rank": pa.array([], pa.int64())}))
    with pytest.raises(ValueError, match="is empty"):
        dinov3.embed(m, m.run(w.run_id), model=MODEL, revision=REV)
