"""The sam3.stream caller, on a generated clip (CPU; the job is faked, so no GPU and no SAM3 environment)."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pytest
from conftest import SIZE, make_avi_with_bframes

from rin import Master, Run, core
from rin.servants import sam3

STREAM_MODULE = sys.modules["rin.servants.sam3.stream"]
MEMORY = {"memory_frame_selection": "present", "memory_stride_frames": 1, "clean_masks": True}


@pytest.fixture
def frames(m: Master, workspace: Path) -> Run:
    folder = workspace / "media" / "walk"
    folder.mkdir()
    make_avi_with_bframes(folder / "cam.mp4", 12, rate=10)
    return core.sample(m, core.ingest(m, folder, split="test"), fps=10)  # every frame


@pytest.fixture
def models(workspace: Path) -> tuple[Path, Path]:
    model_dir = workspace / "checkpoints" / "sam3-hf"
    model_dir.mkdir(parents=True)
    blob = workspace / "checkpoints" / ("ab" * 32)  # the cache names a file by its SHA-256
    blob.write_bytes(b"not really weights")
    (model_dir / "model.safetensors").symlink_to(blob)
    (model_dir / "REVISION").write_text("3c879f39\n")
    checkpoint = workspace / "checkpoints" / "sam3.pt"
    checkpoint.write_bytes(b"not really weights")
    return model_dir, checkpoint


def _target(m: Master, **over) -> dict:
    ((media_id,),) = m.sql("SELECT media_id FROM media").fetchall()
    return {"target": 7, "class": "person", "media_id": media_id, "point_frame": 2, "stop_frame": 9,
            "box": [0.25, 0.25, 0.5, 0.75]} | over


def _fake_job(seen: dict) -> object:
    """Stands in for stream_job.py: a box on every fed frame but the third, where the mask is empty."""

    def run(_job_dir: Path, spec_file: Path, script: str) -> None:
        assert script == "stream_job.py"
        spec = json.loads(spec_file.read_text())
        seen["spec"] = spec
        out = []
        for t in spec["targets"]:
            results = [{"i": i, "box": None if i == 2 else [8.0, 8.0, 40.0, 56.0], "score": 0.9,
                        "mask_rle": "fake-rle"} for i in range(len(t["frames"]))]
            out.append({"target": t["target"], "seed_area_px": 100, "results": results,
                        "seconds": [0.5] + [0.25] * (len(t["frames"]) - 1)})
        (spec_file.parent / "job.json").write_text(json.dumps({
            "targets": out, "versions": {"transformers": "fake", "sam3_engine_version": "0.2.0"},
            "peak_vram_gib": 3.0, "peak_vram_tracking_gib": 2.5, "seconds": 2.0}))

    return run


@pytest.fixture(autouse=True)
def fixed_engine_commit(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(STREAM_MODULE, "vendor_commit", lambda _repo: "engine123")


def test_stream_files_boxes_on_the_frames_fed(m: Master, frames: Run, models, monkeypatch) -> None:
    seen: dict = {}
    monkeypatch.setattr(STREAM_MODULE, "run_job", _fake_job(seen))
    run = sam3.stream(m, frames, [_target(m)], model_dir=models[0], image_checkpoint=models[1], **MEMORY, every_nth=3)
    (t,) = seen["spec"]["targets"]
    assert len(t["frames"]) == 3  # frames 2, 5, 8
    assert (seen["spec"]["memory_frame_selection"], seen["spec"]["memory_stride_frames"]) == ("present", 1)
    assert run.config["memory_frame_selection"] == "present" and run.config["clean_masks"] is True
    assert seen["spec"]["clean_masks"] is True
    assert t["box_px"] == [0.25 * SIZE[0], 0.25 * SIZE[1], 0.5 * SIZE[0], 0.75 * SIZE[1]]
    boxes = run.instances().df().sort_values("frame_idx")
    assert boxes["frame_idx"].tolist() == [2, 5]  # frame 8's mask was empty: lost
    assert (boxes["track_id"] == 7).all() and (boxes["class"] == "person").all()
    assert boxes.iloc[0][["x0", "y0", "x1", "y1"]].tolist() == [8 / SIZE[0], 8 / SIZE[1], 40 / SIZE[0], 56 / SIZE[1]]
    assert sorted(run.frame_set().df()["frame_idx"]) == [2, 5, 8]
    metrics = dict(zip(*(run.table("metrics").df()[c] for c in ("name", "value"))))
    assert metrics["frames_fed"] == 3 and metrics["frames_without_mask"] == 1
    assert metrics["seconds_per_frame_median"] == 0.25  # the seeding frame isn't a tracking step
    ((sha, code),) = m.sql("SELECT checkpoint_sha256, code FROM runs WHERE run_id = ?", [run.id]).fetchall()
    assert sha == "ab" * 32
    code = json.loads(code)
    assert code["facebook_sam3_revision"] == "3c879f39"
    assert code["sam3_engine"] == "engine123" and code["sam3_engine_version"] == "0.2.0"  # the commit isn't overwritten
    assert code["image_checkpoint_sha256"] == hashlib.sha256(b"not really weights").hexdigest()
    assert run.config["image_checkpoint"] == "checkpoints/sam3.pt"
    assert metrics["peak_vram_tracking_gib"] == 2.5


def test_stream_refuses_a_box_outside_the_frame(m: Master, frames: Run, models, monkeypatch) -> None:
    fake = _fake_job({})

    def wide(job_dir: Path, spec_file: Path, script: str) -> None:
        fake(job_dir, spec_file, script)
        job = json.loads((spec_file.parent / "job.json").read_text())
        job["targets"][0]["results"][0]["box"] = [8.0, 8.0, SIZE[0] + 5.0, 56.0]
        (spec_file.parent / "job.json").write_text(json.dumps(job))

    monkeypatch.setattr(STREAM_MODULE, "run_job", wide)
    with pytest.raises(RuntimeError, match="isn't inside"):
        sam3.stream(m, frames, [_target(m)], model_dir=models[0], image_checkpoint=models[1], **MEMORY, every_nth=3)


def test_stream_needs_weights_named_by_their_hash(m: Master, frames: Run, models) -> None:
    (models[0] / "model.safetensors").unlink()
    (models[0] / "model.safetensors").write_bytes(b"a copy, not a cache link")
    with pytest.raises(ValueError, match="SHA-256"):
        sam3.stream(m, frames, [_target(m)], model_dir=models[0], image_checkpoint=models[1], **MEMORY)


@pytest.mark.parametrize(("over", "error"), [
    ({"stop_frame": 3}, "leaves no frame to track"),
    ({"stop_frame": 20}, "aren't in"),
    ({"box": [0.5, 0.2, 0.4, 0.9]}, "isn't inside"),
    ({"target": "a"}, "must be an int"),
    ({"target": True}, "must be an int"),
])
def test_stream_refusals(m: Master, frames: Run, models, over: dict, error: str) -> None:
    with pytest.raises(ValueError, match=error):
        sam3.stream(m, frames, [_target(m, **over)], model_dir=models[0], image_checkpoint=models[1], **MEMORY, every_nth=3)


def test_stream_refuses_twin_ids_and_odd_keys(m: Master, frames: Run, models) -> None:
    with pytest.raises(ValueError, match="unique"):
        sam3.stream(m, frames, [_target(m), _target(m)], model_dir=models[0], image_checkpoint=models[1], **MEMORY)
    with pytest.raises(ValueError, match="needs exactly"):
        sam3.stream(m, frames, [_target(m) | {"extra": 1}], model_dir=models[0], image_checkpoint=models[1], **MEMORY)


def test_stream_needs_the_model_revision(m: Master, frames: Run, models) -> None:
    (models[0] / "REVISION").unlink()
    with pytest.raises(FileNotFoundError, match="REVISION"):
        sam3.stream(m, frames, [_target(m)], model_dir=models[0], image_checkpoint=models[1], **MEMORY)


@pytest.mark.parametrize(("memory", "error"), [
    ({"memory_frame_selection": "latest", "memory_stride_frames": 1, "clean_masks": True}, "'recent' or 'present'"),
    ({"memory_frame_selection": "present", "memory_stride_frames": 0, "clean_masks": True}, "positive integer"),
    ({"memory_frame_selection": "present", "memory_stride_frames": 1, "clean_masks": 1}, "True or False"),
])
def test_stream_memory_settings(m: Master, frames: Run, models, memory: dict, error: str) -> None:
    with pytest.raises(ValueError, match=error):
        sam3.stream(m, frames, [_target(m)], model_dir=models[0], image_checkpoint=models[1], **memory)
