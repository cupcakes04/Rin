"""truth.smartspaces on a tiny fake Smart Spaces scene: one 4-frame MP4 and its labels (CPU)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from conftest import make_avi_with_bframes

from rin import Master, core, truth

REV = "d38193be60906679124732a4be9a6516821e2bed"


def _scene(workspace: Path, labels: dict, *, rev: str = REV) -> Path:
    scene = workspace / "media" / "smartspaces" / rev / "MTMC_Tracking_2026" / "val" / "Warehouse_020"
    (scene / "videos").mkdir(parents=True)
    make_avi_with_bframes(scene / "videos" / "Camera_0000.mp4", 4, rate=10)  # 64 x 64
    (scene / "ground_truth.json").write_text(json.dumps(labels))
    return scene


def _obj(kind: str, oid: int, boxes: dict) -> dict:
    return {"object type": kind, "object id": oid, "2d bounding box visible": boxes}


LABELS = {
    "0": [_obj("Forklift", 7, {"Camera_0000": [0, 0, 31, 15], "Camera_0001": [5, 5, 9, 9]}),
          _obj("Person", 9, {"Camera_0001": [1, 1, 2, 2]})],
    "1": [],
    "2": [_obj("PalletTruck", 3, {"Camera_0000": [63, 63, 63, 63]})],
    "3": [],
}


def _frames(m: Master, scene: Path):
    return core.sample(m, core.ingest(m, scene / "videos", split="test"), fps=10)


def test_truth_files_inclusive_pixel_boxes_per_camera(m: Master, workspace: Path) -> None:
    frames = _frames(m, _scene(workspace, LABELS))
    run = truth.smartspaces(m, frames, revision=REV)
    ((checkpoint,),) = m.sql("SELECT checkpoint FROM runs WHERE run_id = ?", [run.id]).fetchall()
    assert checkpoint == f"nvidia/PhysicalAI-SmartSpaces@{REV}"
    assert len(run.frame_set()) == 4  # every frame, the empty ones too
    boxes = run.instances().df().sort_values("frame_idx")
    assert boxes["class"].tolist() == ["forklift", "pallet_truck"]  # Camera_0001's boxes aren't this video's
    assert boxes[["x0", "y0", "x1", "y1"]].values.tolist() == [[0, 0, 0.5, 0.25], [63 / 64, 63 / 64, 1.0, 1.0]]
    assert boxes["track_id"].tolist() == [7, 3] and boxes["score"].isna().all()


def test_truth_refuses_another_revision(m: Master, workspace: Path) -> None:
    frames = _frames(m, _scene(workspace, LABELS, rev="0" * 40))
    with pytest.raises(ValueError, match="not a Smart Spaces video under revision"):
        truth.smartspaces(m, frames, revision=REV)


@pytest.mark.parametrize(("labels", "error"), [
    ({k: v for k, v in LABELS.items() if k != "3"}, "the video has 4 frames, its labels 3"),
    ({**LABELS, "1": [_obj("Drone", 1, {"Camera_0000": [0, 0, 5, 5]})]}, "unknown object type 'Drone'"),
    ({**LABELS, "1": [_obj("Forklift", 1, {"Camera_0000": [0, 0, 64, 5]})]}, "doesn't fit a 64x64 frame"),
    ({**LABELS, "1": [{"object_type": "Forklift", "object id": 1, "2d bounding box visible": {}}]}, "without"),
    ({str(int(k) + 1): v for k, v in LABELS.items()}, "frame keys aren't 0..3"),  # 1-indexed: frame 0 would go missing
])
def test_truth_refuses_labels_that_dont_fit(m: Master, workspace: Path, labels: dict, error: str) -> None:
    frames = _frames(m, _scene(workspace, labels))
    with pytest.raises(ValueError, match=error):
        truth.smartspaces(m, frames, revision=REV)


def test_truth_refuses_a_short_revision(m: Master, workspace: Path) -> None:
    frames = _frames(m, _scene(workspace, LABELS))
    with pytest.raises(ValueError, match="40-character commit"):
        truth.smartspaces(m, frames, revision="d38193be")
