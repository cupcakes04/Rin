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
    tracked = boxmot.track(m, dets, tracker="bytetrack", settings=SETTINGS)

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
    assert tracked.info["config"] == {"tracker": "bytetrack", "settings": SETTINGS}
    assert tracked.info["code"]["boxmot"] == "boxmot123"


def test_the_spec_steps_through_every_frame_in_time_order_with_empty_frames(
    m: Master, frames: Run, monkeypatch: pytest.MonkeyPatch
) -> None:
    sent: dict = {}
    monkeypatch.setattr(BOXMOT_MODULE, "run_job", _fake_job(sent))
    boxmot.track(m, _boxes(m, frames), tracker="bytetrack", settings=SETTINGS)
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
        boxmot.track(m, _boxes(m, frames, classes=("person", "car")), tracker="bytetrack", settings=SETTINGS)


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
        boxmot.track(m, _boxes(m, holed, skip_second=False), tracker="bytetrack", settings=SETTINGS)


def test_an_unknown_tracker_is_refused(m: Master, frames: Run) -> None:
    with pytest.raises(ValueError, match="tracker must be one of"):
        boxmot.track(m, _boxes(m, frames), tracker="occluboost", settings=SETTINGS)


def test_a_students_detections_are_tracked_and_keep_their_frame_set(
    m: Master, frames: Run, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A trained student's yolo.predict has two inputs, the model and the frames (audit 2026-12-07 §1.4);
    the tracked run must still lead to the frame set, or evaluate and curate can't read it."""
    monkeypatch.setattr(BOXMOT_MODULE, "run_job", _fake_job({}))
    model = m.run(frames.inputs[0])  # any run without a frame set stands in for the yolo.train run
    assert "frame_sets" not in model.tables
    tracked = boxmot.track(m, _boxes(m, frames, model=model), tracker="bytetrack", settings=SETTINGS)
    assert frame_set_of(m, tracked) == frames.id


def test_a_run_with_no_boxes_tracks_to_an_empty_run(m: Master, frames: Run, monkeypatch: pytest.MonkeyPatch) -> None:
    """An idle clip or a weak student gives no boxes; that is an empty result, not an error."""
    sent: dict = {}
    monkeypatch.setattr(BOXMOT_MODULE, "run_job", _fake_job(sent))
    tracked = boxmot.track(m, _boxes(m, frames, classes=()), tracker="bytetrack", settings=SETTINGS)
    assert m.sql("SELECT count(*) FROM instances WHERE run_id = ?", [tracked.id]).fetchall() == [(0,)]
    assert all(f == [] for media in sent["media"] for f in media["frames"])
    assert frame_set_of(m, tracked) == frames.id
