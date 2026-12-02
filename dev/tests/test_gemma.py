"""The EmbeddingGemma 2 caller, on generated media (CPU; the job is faked, so no GPU and no Gemma
environment)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

from rin import Master, Run, core
from rin.servants import gemma

GEMMA_MODULE = sys.modules["rin.servants.gemma"]
REV = "f9972ac22e696a105c482202646979e33e4b5a1e"


@pytest.fixture
def frames(m: Master, clips: Path) -> Run:
    return core.sample(m, core.ingest(m, clips, split="test"), fps=4)


@pytest.fixture(autouse=True)
def fixed_engine_commit(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(GEMMA_MODULE, "vendor_commit", lambda _repo: "engine123")


def _fake_job(*, revision: str = REV, scale: float = 1.0, dtype=np.float16) -> object:
    """Stands in for job.py: image i gets the unit vector along axis i % 8 (times `scale`)."""

    def run(_job_dir: Path, spec_file: Path) -> None:
        spec = json.loads(spec_file.read_text())
        assert all(Path(p).is_absolute() and Path(p).is_file() for p in spec["images"])
        vectors = np.zeros((len(spec["images"]), 8), dtype=dtype)
        vectors[np.arange(len(vectors)), np.arange(len(vectors)) % 8] = scale
        np.save(spec_file.parent / "embeddings.npy", vectors)
        (spec_file.parent / "job.json").write_text(json.dumps({
            "model_revision": revision, "versions": {"torch": "fake", "transformers": "fake"},
        }))

    return run


def test_embed_files_one_image_vector_per_frame(m: Master, frames: Run, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(GEMMA_MODULE, "run_job", _fake_job())
    run = gemma.embed(m, frames, revision=REV)

    table = m.sql("SELECT row, media_id, frame_idx, instance_idx, kind FROM embeddings WHERE run_id = ? ORDER BY row",
                  [run.id]).df()
    assert len(table) == len(frames) and list(table["row"]) == list(range(len(frames)))
    assert (table["kind"] == "image").all() and table["instance_idx"].isna().all()
    assert set(map(tuple, table[["media_id", "frame_idx"]].values.tolist())) == set(
        map(tuple, frames.frame_set().df()[["media_id", "frame_idx"]].values.tolist())
    )
    vectors = np.load(m.layout.run_dir(run.id) / "embeddings.npy")
    assert vectors.shape == (len(frames), 8) and vectors.dtype == np.float16
    assert run.config == {"image_tokens": 280, "batch_size": 8}
    info = run.info
    assert info["model"] == "google/embeddinggemma-2" and info["checkpoint"] == REV
    assert info["code"]["embeddinggemma_engine"] == "engine123" and info["code"]["torch"] == "fake"


@pytest.mark.parametrize("job, message", [
    (_fake_job(revision="0" * 40), "not f9972ac"),
    (_fake_job(scale=2.0), "aren't unit length"),
    (_fake_job(dtype=np.float32), "expected"),
])
def test_embed_refuses_a_bad_job_output(m: Master, frames: Run, monkeypatch: pytest.MonkeyPatch, job, message) -> None:
    monkeypatch.setattr(GEMMA_MODULE, "run_job", job)
    with pytest.raises(RuntimeError, match=message):
        gemma.embed(m, frames, revision=REV)
    assert not m.sql("SELECT * FROM runs WHERE step = 'gemma.embed'").fetchall()


@pytest.mark.parametrize("kwargs, message", [
    ({"revision": "main"}, "40-character"),
    ({"revision": REV, "image_tokens": 300}, "image_tokens"),
    ({"revision": REV, "batch_size": 0}, "batch_size"),
])
def test_embed_refuses_bad_arguments(m: Master, frames: Run, kwargs, message) -> None:
    with pytest.raises(ValueError, match=message):
        gemma.embed(m, frames, **kwargs)
