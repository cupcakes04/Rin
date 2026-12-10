"""The tracking caller, on generated media (CPU; the job is faked, so no BoxMOT environment)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pyarrow as pa
import pytest

from rin import Master, Run, core
from rin.dataset import frame_set_of
from rin.servants import boxmot

BOXMOT_MODULE = sys.modules["rin.servants.boxmot"]
SETTINGS = {"min_conf": 0.1, "track_thresh": 0.5}
MEMORY_S = 2.0


@pytest.fixture
def frames(m: Master, clips: Path) -> Run:
    return core.sample(m, core.ingest(m, clips, split="test"), fps=4)


@pytest.fixture(autouse=True)
def fixed_commit(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(BOXMOT_MODULE, "vendor_commit", lambda _repo: "boxmot123")


def _boxes(m: Master, frames: Run, *, skip_second: bool = True, classes: tuple[str, ...] = ("person",),
           model: Run | None = None) -> Run:
    """A stand-in for SAM3: one box per class on every frame, except each media's second frame
    (an empty frame the tracker must still step over). With `model`, a stand-in for a student's
    yolo.predict instead, whose inputs are the model and the frames."""
    rows = m.sql("""SELECT s.media_id, s.frame_idx, row_number() OVER (PARTITION BY s.media_id ORDER BY f.pts) AS k
                    FROM frame_sets s JOIN frames f USING (media_id, frame_idx) WHERE s.run_id = ?
                    ORDER BY s.media_id, f.pts""", [frames.id]).fetchall()
    rows = [(mid, fi) for mid, fi, k in rows if not (skip_second and k == 2)]
    out = [(mid, fi, c) for mid, fi in rows for c in classes]
    n = len(out)
    step, inputs = ("sam3.concept", [frames.id]) if model is None else ("yolo.predict", [model.id, frames.id])
    with m.writer(step=step, config={}, inputs=inputs) as w:
        w.write("instances", pa.table({
            "instance_idx": list(range(n)), "media_id": [r[0] for r in out], "frame_idx": [r[1] for r in out],
            "class": [r[2] for r in out], "score": [0.8] * n,
            "x0": [0.25] * n, "y0": [0.0] * n, "x1": [0.5] * n, "y1": [1.0] * n,
            "mask_rle": pa.nulls(n, pa.string()), "keypoints": pa.nulls(n), "track_id": pa.nulls(n, pa.int64()),
        }))
    return m.run(w.run_id)


def _fake_job(sent: dict) -> object:
    """Stands in for job.py: per media, every box after the first frame goes in track 0 (the first
    box of a track is never confirmed, as in ByteTrack)."""

    def run(_job_dir: Path, spec_file: Path) -> None:
        spec = json.loads(spec_file.read_text())
        sent.update(spec)
        tracks = {}
        for media in spec["media"]:
            for dets in media["frames"][1:]:
                for d in dets:
                    tracks[str(d[0])] = 0
        (spec_file.parent / "job.json").write_text(json.dumps({
            "tracks": tracks, "versions": {"boxmot_version": "fake", "numpy": "fake"}, "seconds": 0.1,
        }))

    return run


def test_track_ids_are_unique_in_the_run_and_first_boxes_stay_untracked(
    m: Master, frames: Run, monkeypatch: pytest.MonkeyPatch
) -> None:
    sent: dict = {}
    monkeypatch.setattr(BOXMOT_MODULE, "run_job", _fake_job(sent))
    dets = _boxes(m, frames)
    tracked = boxmot.track(m, dets, tracker="bytetrack", settings=SETTINGS, memory_s=MEMORY_S)

    before = m.sql("SELECT * EXCLUDE (run_id, track_id) FROM instances WHERE run_id = ? ORDER BY instance_idx",
                   [dets.id]).df()
    after = m.sql("SELECT * EXCLUDE (run_id) FROM instances WHERE run_id = ? ORDER BY instance_idx",
                  [tracked.id]).df()
    assert before.equals(after.drop(columns="track_id"))  # the boxes themselves are untouched
    per_media = after.dropna(subset=["track_id"]).groupby("media_id")["track_id"].unique()
    # Two clips with tracks (the image has one frame, so its box is a first box), one id each, not shared.
    assert sorted(len(v) for v in per_media) == [1, 1]
    assert len({int(v[0]) for v in per_media}) == 2
    assert after["track_id"].isna().sum() == 3  # each media's first box
    assert tracked.info["config"] == {"tracker": "bytetrack", "settings": SETTINGS, "memory_s": MEMORY_S}
    assert tracked.info["code"]["boxmot"] == "boxmot123"


def test_the_spec_steps_through_every_frame_in_time_order_with_empty_frames(
    m: Master, frames: Run, monkeypatch: pytest.MonkeyPatch
) -> None:
    sent: dict = {}
    monkeypatch.setattr(BOXMOT_MODULE, "run_job", _fake_job(sent))
    boxmot.track(m, _boxes(m, frames), tracker="bytetrack", settings=SETTINGS, memory_s=MEMORY_S)
    n_frames = dict(m.sql("SELECT media_id, count(*) FROM frame_sets WHERE run_id = ? GROUP BY media_id",
                          [frames.id]).fetchall())
    sizes = {mid: (w, h) for mid, w, h in m.sql("SELECT media_id, width, height FROM media").fetchall()}
    for media in sent["media"]:
        assert len(media["frames"]) == n_frames[media["media_id"]]
        if len(media["frames"]) > 1:
            assert media["frames"][1] == []  # the skipped second frame is still a step
        w, h = sizes[media["media_id"]]
        assert media["frames"][0][0][1:] == [0.25 * w, 0.0, 0.5 * w, float(h), 0.8]  # in pixels


def test_two_classes_are_refused(m: Master, frames: Run, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(BOXMOT_MODULE, "run_job", _fake_job({}))
    with pytest.raises(ValueError, match="one class at a time"):
        boxmot.track(m, _boxes(m, frames, classes=("person", "car")), tracker="bytetrack", settings=SETTINGS, memory_s=MEMORY_S)


def test_a_frame_set_with_a_hole_is_refused(m: Master, frames: Run, monkeypatch: pytest.MonkeyPatch) -> None:
    """Dropping a stretch of frames would make the jump across it look like motion."""
    monkeypatch.setattr(BOXMOT_MODULE, "run_job", _fake_job({}))
    rows = m.sql("""SELECT s.media_id, s.frame_idx FROM frame_sets s JOIN frames f USING (media_id, frame_idx)
                    WHERE s.run_id = ? ORDER BY s.media_id, f.pts""", [frames.id]).fetchall()
    by_media: dict[str, list[int]] = {}
    for mid, fi in rows:
        by_media.setdefault(mid, []).append(fi)
    longest = max(by_media, key=lambda k: len(by_media[k]))
    keep = [(mid, fi) for mid, fis in by_media.items() for j, fi in enumerate(fis)
            if not (mid == longest and 1 <= j <= 4)]
    with m.writer(step="research.subset", config={}, inputs=[frames.id]) as w:
        w.write("frame_sets", pa.table({"media_id": [k[0] for k in keep], "frame_idx": [k[1] for k in keep],
                                        "rank": pa.nulls(len(keep), pa.int64())}))
    holed = m.run(w.run_id)
    with pytest.raises(ValueError, match="steady sample"):
        boxmot.track(m, _boxes(m, holed, skip_second=False), tracker="bytetrack", settings=SETTINGS, memory_s=MEMORY_S)


def test_an_unknown_tracker_is_refused(m: Master, frames: Run) -> None:
    with pytest.raises(ValueError, match="tracker must be one of"):
        boxmot.track(m, _boxes(m, frames), tracker="occluboost", settings=SETTINGS, memory_s=MEMORY_S)


def test_a_students_detections_are_tracked_and_keep_their_frame_set(
    m: Master, frames: Run, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A trained student's yolo.predict has two inputs, the model and the frames (audit 2026-12-07 §1.4);
    the tracked run must still lead to the frame set, or evaluate and curate can't read it."""
    monkeypatch.setattr(BOXMOT_MODULE, "run_job", _fake_job({}))
    model = m.run(frames.inputs[0])  # any run without a frame set stands in for the yolo.train run
    assert "frame_sets" not in model.tables
    tracked = boxmot.track(m, _boxes(m, frames, model=model), tracker="bytetrack", settings=SETTINGS, memory_s=MEMORY_S)
    assert frame_set_of(m, tracked) == frames.id


def test_a_run_with_no_boxes_tracks_to_an_empty_run(m: Master, frames: Run, monkeypatch: pytest.MonkeyPatch) -> None:
    """An idle clip or a weak student gives no boxes; that is an empty result, not an error."""
    sent: dict = {}
    monkeypatch.setattr(BOXMOT_MODULE, "run_job", _fake_job(sent))
    tracked = boxmot.track(m, _boxes(m, frames, classes=()), tracker="bytetrack", settings=SETTINGS, memory_s=MEMORY_S)
    assert m.sql("SELECT count(*) FROM instances WHERE run_id = ?", [tracked.id]).fetchall() == [(0,)]
    assert all(f == [] for media in sent["media"] for f in media["frames"])
    assert frame_set_of(m, tracked) == frames.id


def test_memory_in_seconds_becomes_steps_per_media(m: Master, frames: Run, monkeypatch: pytest.MonkeyPatch) -> None:
    """BoxMOT counts memory in tracker steps; at about 4 fps, 2 s is about 8 (audit 2026-12-07 §4.4)."""
    sent: dict = {}
    monkeypatch.setattr(BOXMOT_MODULE, "run_job", _fake_job(sent))
    boxmot.track(m, _boxes(m, frames), tracker="bytetrack", settings=SETTINGS, memory_s=MEMORY_S)
    pts: dict[str, list[float]] = {}
    for mid, t in m.sql("""SELECT s.media_id, f.pts FROM frame_sets s JOIN frames f USING (media_id, frame_idx)
                           WHERE s.run_id = ? ORDER BY s.media_id, f.pts""", [frames.id]).fetchall():
        pts.setdefault(mid, []).append(t)
    for media in sent["media"]:
        gaps = sorted(b - a for a, b in zip(pts[media["media_id"]], pts[media["media_id"]][1:]))
        expected = round(MEMORY_S / gaps[len(gaps) // 2]) if gaps else 1  # the one-frame image has no step
        assert media["max_lost_frames"] == expected
    assert sorted(media["max_lost_frames"] for media in sent["media"])[-1] in (7, 8)  # about 2 s at about 4 fps
    assert all(media["frame_files"] is None for media in sent["media"])  # bytetrack without cmc sees no images
    assert sent["reid_weights"] is None and sent["reid_device"] is None


@pytest.mark.parametrize("bad", [0, -1.0, True, "2"])
def test_memory_must_be_seconds_above_zero(m: Master, frames: Run, bad: object) -> None:
    with pytest.raises(ValueError, match="memory_s"):
        boxmot.track(m, _boxes(m, frames), tracker="bytetrack", settings=SETTINGS, memory_s=bad)


def test_memory_in_tracker_steps_is_refused(m: Master, frames: Run) -> None:
    with pytest.raises(ValueError, match="memory_s"):
        boxmot.track(m, _boxes(m, frames), tracker="bytetrack", settings={**SETTINGS, "max_lost_frames": 30},
                     memory_s=MEMORY_S)


def test_camera_motion_compensation_gets_the_cached_frames(m: Master, frames: Run, monkeypatch: pytest.MonkeyPatch) -> None:
    sent: dict = {}
    monkeypatch.setattr(BOXMOT_MODULE, "run_job", _fake_job(sent))
    boxmot.track(m, _boxes(m, frames), tracker="bytetrack", settings={**SETTINGS, "use_cmc": True}, memory_s=MEMORY_S)
    for media in sent["media"]:
        assert len(media["frame_files"]) == len(media["frames"])
        assert all(Path(f).is_file() for f in media["frame_files"])


def _weights(m: Master) -> Path:
    path = m.layout.workspace / "checkpoints" / "boxmot" / "reid.pt"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"not really a model")
    return path


def test_botsort_records_its_reid_weights_and_gets_frames(m: Master, frames: Run, monkeypatch: pytest.MonkeyPatch) -> None:
    sent: dict = {}
    monkeypatch.setattr(BOXMOT_MODULE, "run_job", _fake_job(sent))
    weights = _weights(m)
    tracked = boxmot.track(m, _boxes(m, frames), tracker="botsort", settings={}, memory_s=MEMORY_S,
                           reid_weights=weights, reid_device="cpu")
    assert tracked.info["config"]["reid_weights"] == "checkpoints/boxmot/reid.pt"
    assert tracked.info["config"]["reid_device"] == "cpu"
    assert len(tracked.info["code"]["reid_weights_sha256"]) == 64
    assert sent["reid_weights"] == str(weights.resolve())
    assert all(media["frame_files"] is not None for media in sent["media"])


def test_botsort_without_reid_weights_is_refused(m: Master, frames: Run) -> None:
    with pytest.raises(FileNotFoundError, match="reid_weights"):
        boxmot.track(m, _boxes(m, frames), tracker="botsort", settings={}, memory_s=MEMORY_S)
    with pytest.raises(ValueError, match="reid_device"):
        boxmot.track(m, _boxes(m, frames), tracker="botsort", settings={}, memory_s=MEMORY_S,
                     reid_weights=_weights(m), reid_device="gpu")


def test_reid_weights_for_a_tracker_without_appearance_are_refused(m: Master, frames: Run) -> None:
    with pytest.raises(ValueError, match="no appearance model"):
        boxmot.track(m, _boxes(m, frames), tracker="bytetrack", settings=SETTINGS, memory_s=MEMORY_S,
                     reid_weights=_weights(m), reid_device="cpu")
    with pytest.raises(ValueError, match="no appearance model"):
        boxmot.track(m, _boxes(m, frames), tracker="botsort", settings={"use_embeddings": False}, memory_s=MEMORY_S,
                     reid_weights=_weights(m), reid_device="cpu")


EMBED_MODULE = sys.modules["rin.servants.boxmot.embed"]


def _fake_embed_job(sent: dict) -> object:
    """Stands in for embed_job.py: a 4-dim unit vector per box."""

    def run(_job_dir: Path, spec_file: Path, script: str) -> None:
        assert script == "embed_job.py"
        spec = json.loads(spec_file.read_text())
        sent.update(spec)
        n = sum(len(b) for b in spec["boxes"])
        import numpy as np
        np.save(spec_file.parent / "embeddings.npy", np.tile(np.array([1, 0, 0, 0], np.float16), (n, 1)))
        (spec_file.parent / "job.json").write_text(json.dumps({"versions": {"boxmot_version": "fake"}, "seconds": 0.1}))

    return run


def test_embed_boxes_gives_one_vector_per_box_with_its_instance(m: Master, frames: Run,
                                                               monkeypatch: pytest.MonkeyPatch) -> None:
    sent: dict = {}
    monkeypatch.setattr(EMBED_MODULE, "run_job", _fake_embed_job(sent))
    monkeypatch.setattr(EMBED_MODULE, "vendor_commit", lambda _repo: "boxmot123")
    dets = _boxes(m, frames)
    run = boxmot.embed_boxes(m, dets, where="score >= 0.5", reid_weights=_weights(m), reid_device="cpu")
    rows = m.sql("SELECT instance_idx, kind FROM embeddings WHERE run_id = ? ORDER BY row", [run.id]).fetchall()
    n_boxes = m.sql("SELECT count(*) FROM instances WHERE run_id = ?", [dets.id]).fetchall()[0][0]
    assert len(rows) == n_boxes and {k for _, k in rows} == {"reid"}
    assert sorted(i for i, _ in rows) == list(range(n_boxes))
    assert run.vectors().shape == (n_boxes, 4)
    assert run.inputs == [frames.id, dets.id]
    assert run.info["config"]["reid_weights"] == "checkpoints/boxmot/reid.pt"
    assert len(run.info["code"]["reid_weights_sha256"]) == 64
    assert len(sent["images"]) == len(sent["sizes"]) == len(sent["boxes"])


def test_embed_boxes_refuses_bad_arguments(m: Master, frames: Run) -> None:
    dets = _boxes(m, frames)
    with pytest.raises(ValueError, match="reid_device"):
        boxmot.embed_boxes(m, dets, where="true", reid_weights=_weights(m), reid_device="gpu")
    with pytest.raises(FileNotFoundError):
        boxmot.embed_boxes(m, dets, where="true", reid_weights=m.layout.workspace / "nope.pt", reid_device="cpu")
    with pytest.raises(ValueError, match="no box passing"):
        boxmot.embed_boxes(m, dets, where="score > 2", reid_weights=_weights(m), reid_device="cpu")


def test_botsort_without_cmc_or_reid_needs_no_frames(m: Master, frames: Run, monkeypatch: pytest.MonkeyPatch) -> None:
    sent: dict = {}
    monkeypatch.setattr(BOXMOT_MODULE, "run_job", _fake_job(sent))
    boxmot.track(m, _boxes(m, frames), tracker="botsort", settings={"use_cmc": False, "use_embeddings": False},
                 memory_s=MEMORY_S)
    assert all(media["frame_files"] is None for media in sent["media"])
