"""truth.jrdb on a tiny fake JRDB layout: 4-frame 64 x 64 MP4s per camera and their labels (CPU)."""

from __future__ import annotations

import json
from pathlib import Path

import pyarrow as pa
import pytest
import numpy as np
from conftest import SIZE, make_avi_with_bframes, make_clip

from rin import Master, core, truth
from rin.store.schema import conform

SEQ = "huang-lane-2019-02-12_0"
OTHER = "bytes-cafe-2019-02-07_0"  # sorts first, so SEQ's tracks start at 2000


def _box(lid: str, box: list[float], *, occlusion: str = "Fully_visible", **flags) -> dict:
    attributes = {"area": 1.0, "interpolated": False, "no_eval": False, "occlusion": occlusion, "truncated": "false"}
    return {"box": box, "label_id": lid, "file_id": "000099.jpg", "attributes": attributes | flags}


def _layout(workspace: Path, cam0: dict[int, list[dict]], cam2: dict[int, list[dict]] | None = None,
            n_labels: int = 4) -> Path:
    labels = workspace / "media" / "jrdb" / "train_dataset_with_activity" / "labels" / "labels_2d"
    labels.mkdir(parents=True)
    for seq in (SEQ, OTHER):
        for cam in (0, 2, 4, 6, 8):
            per_cam = {0: cam0, 2: cam2 or {}}.get(cam, {}) if seq == SEQ else {}
            frames = {f"{i:06d}.jpg": per_cam.get(i, []) for i in range(n_labels)}
            (labels / f"{seq}_image{cam}.json").write_text(json.dumps({"labels": frames}))
    videos = workspace / "media" / "jrdb" / "mp4" / SEQ
    videos.mkdir(parents=True)
    make_avi_with_bframes(videos / "image_0.mp4", 4, rate=15)
    make_clip(videos / "image_2.mp4", [0, 67, 133, 200], rate=15,  # other pixels: ingest refuses twin files
              pixels_of=lambda i: np.full((SIZE[1], SIZE[0], 3), 200 - 8 * i, dtype=np.uint8))
    return videos


def _frames(m: Master, videos: Path):
    return core.sample(m, core.ingest(m, videos, split="test"), fps=15)


def test_boxes_tracks_and_decisions(m: Master, workspace: Path) -> None:
    videos = _layout(workspace,
                     {0: [_box("pedestrian:7", [0, 0, 32, 16]),
                          _box("pedestrian:3", [48, 0, 16, 64], occlusion="Fully_occluded", interpolated=True)]},
                     {1: [_box("pedestrian:7", [8, 8, 8, 8], truncated="true")]})
    run = truth.jrdb(m, _frames(m, videos))
    boxes = run.instances().df().sort_values("instance_idx")
    assert len(boxes) == 3 and set(boxes["class"]) == {"person"} and boxes["score"].isna().all()
    first = boxes[boxes["track_id"] == 2007]
    assert len(first) == 2  # pedestrian:7 is one track across cameras 0 and 2
    assert boxes.iloc[0][["x0", "y0", "x1", "y1"]].tolist() == [0, 0, 0.5, 0.25]  # key 000000 -> frame 0
    d = run.decisions().df()
    assert len(d) == 3 * 4 and (d["p"] == 1.0).all()
    hidden = d[d["instance_idx"] == boxes[boxes["track_id"] == 2003]["instance_idx"].item()]
    assert dict(zip(hidden["question"], hidden["answer"])) == {
        "occlusion": "fully_occluded", "truncated": "no", "no_eval": "no", "interpolated": "yes"}
    assert d[(d["question"] == "truncated") & (d["answer"] == "yes")].shape[0] == 1


def test_cleaning_drops_clips_and_nulls_doubled_ids(m: Master, workspace: Path) -> None:
    videos = _layout(workspace, {
        0: [_box("pedestrian:1", [40, 0, -10, 20]),                        # no width: dropped
            _box("pedestrian:2", [50, 50, 20, 20]),                        # 6 px over: clipped
            _box("pedestrian:4", [64, 10, 10, 10])],                       # wholly past the edge: dropped
        1: [_box("pedestrian:5", [0, 0, 8, 8]), _box("pedestrian:5", [20, 20, 8, 8])],  # one id, two boxes
    }, {3: [_box("pedestrian:5", [0, 0, 8, 8])]})
    run = truth.jrdb(m, _frames(m, videos))
    boxes = run.instances().df()
    assert len(boxes) == 4
    clipped = boxes[boxes["track_id"] == 2002]
    assert clipped[["x1", "y1"]].values.tolist() == [[1.0, 1.0]]
    assert boxes[boxes["track_id"].isna()].shape[0] == 3  # pedestrian:5 everywhere, camera 2 too
    metrics = dict(zip(*(run.table("metrics").df()[c] for c in ("name", "value"))))
    assert metrics["boxes_dropped_no_width"] == 1 and metrics["boxes_dropped_outside_frame"] == 1
    assert metrics["boxes_clipped_to_frame"] == 1
    assert metrics["track_ids_nulled"] == 1 and metrics["boxes_track_nulled"] == 3


def test_box_without_attributes_gets_no_decisions(m: Master, workspace: Path) -> None:
    bare = {"box": [0, 0, 8, 8], "label_id": "pedestrian:9", "file_id": "x", "attributes": {}}
    videos = _layout(workspace, {0: [bare]})
    run = truth.jrdb(m, _frames(m, videos))
    assert len(run.instances().df()) == 1 and len(run.decisions().df()) == 0


@pytest.mark.parametrize(("cam0", "n_labels", "error"), [
    ({}, 3, "3 frames keyed"),
    ({0: [_box("pedestrian:1", [0, 0, 8, 8])]}, 4, None),  # the same layout, accepted
    ({0: [_box("car:1", [0, 0, 8, 8])]}, 4, "unexpected id 'car:1'"),
    ({0: [_box("pedestrian:1", [30, 0, 80, 8])]}, 4, "runs 46.0 px past"),
    ({0: [_box("pedestrian:1", [0, 0, 8, 8], occlusion="Partly")]}, 4, "unknown occlusion"),
    ({0: [_box("pedestrian:1", [0, 0, 8, 8], truncated="maybe")]}, 4, "expected true or false"),
])
def test_refusals(m: Master, workspace: Path, cam0: dict, n_labels: int, error: str | None) -> None:
    frames = _frames(m, _layout(workspace, cam0, n_labels=n_labels))
    if error is None:
        truth.jrdb(m, frames)
        return
    with pytest.raises(ValueError, match=error):
        truth.jrdb(m, frames)


def test_refuses_media_outside_the_layout(m: Master, workspace: Path) -> None:
    _layout(workspace, {})
    elsewhere = workspace / "media" / "other"
    elsewhere.mkdir(parents=True)
    make_avi_with_bframes(elsewhere / "image_0.mp4", 4, rate=15)
    with pytest.raises(ValueError, match="not a JRDB camera video"):
        truth.jrdb(m, _frames(m, elsewhere))


def test_decisions_p_must_be_a_probability() -> None:
    row = {"media_id": "a", "frame_idx": 0, "instance_idx": 0, "question": "occlusion", "answer": "x"}
    conform("decisions", pa.Table.from_pylist([row | {"p": 1.0}]))
    with pytest.raises(ValueError, match="p outside"):
        conform("decisions", pa.Table.from_pylist([row | {"p": 1.5}]))
