"""The viewer's caller and human.annotate, on generated media (CPU; the FiftyOne job is faked)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from rin import Master, Run, core, curate, human, viewer

VIEWER_MODULE = sys.modules["rin.viewer"]


@pytest.fixture
def frames(m: Master, clips: Path) -> Run:
    return curate.random(m, core.sample(m, core.ingest(m, clips, split="test"), fps=4), n=6, seed=0)


def _boxes_run(m: Master, frames: Run) -> Run:
    """A stand-in for SAM3: one box per frame, the left half of the image."""
    import pyarrow as pa

    rows = frames.frame_set().df()
    n = len(rows)
    with m.writer(step="sam3.concept", config={}, inputs=[frames.id]) as w:
        w.write("instances", pa.table({
            "instance_idx": list(range(n)), "media_id": rows["media_id"].tolist(),
            "frame_idx": rows["frame_idx"].tolist(), "class": ["person"] * n, "score": [0.8] * n,
            "x0": [0.0] * n, "y0": [0.0] * n, "x1": [0.5] * n, "y1": [1.0] * n,
            "mask_rle": pa.nulls(n, pa.string()), "keypoints": pa.nulls(n), "track_id": pa.nulls(n, pa.int64()),
        }))
    return m.run(w.run_id)


def test_show_sends_frames_in_rank_order_with_each_runs_boxes(
    m: Master, frames: Run, monkeypatch: pytest.MonkeyPatch
) -> None:
    sent: dict = {}

    def capture(_job_dir: Path, spec_file: Path) -> None:
        sent.update(json.loads(spec_file.read_text()))

    monkeypatch.setattr(VIEWER_MODULE, "run_job", capture)
    labels = _boxes_run(m, frames)
    viewer.show(m, frames, name="pilot", labels=[labels], draw="drawn")

    ranked = frames.frame_set().df().sort_values("rank")[["media_id", "frame_idx"]].values.tolist()
    assert [[f["media_id"], f["frame_idx"]] for f in sent["frames"]] == ranked
    field = f"run_sam3_concept_{labels.id[-4:]}"
    assert sent["label_fields"] == [field] and sent["draw_field"] == "drawn" and sent["classes"] == ["person"]
    first = sent["frames"][0]
    assert first["labels"][field] == [{"class": "person", "score": 0.8, "xywh": [0.0, 0.0, 0.5, 1.0]}]
    assert Path(first["path"]).is_file()  # the cached JPEG
    assert [f["rank"] for f in sent["frames"]] == list(range(len(ranked)))
    assert first["source"].startswith("clips/") and first["seconds"] >= 0  # folder/file, time in it


@pytest.mark.parametrize(("kwargs", "error"), [
    ({"name": "has space"}, "name"), ({"draw": "run_x"}, "draw"), ({"draw": "hints_x"}, "draw"),
    ({"draw": "marks_x"}, "draw"), ({"classes": []}, "classes"),
])
def test_show_refuses_bad_arguments(m: Master, frames: Run, kwargs: dict, error: str) -> None:
    args = {"name": "pilot", "draw": "drawn", **kwargs}
    with pytest.raises(ValueError, match=error):
        viewer.show(m, frames, **args)


def _fake_dump(frames: Run, boxes_per_frame: list, *, done: object = "all", extra_frame: bool = False, info: dict | None = None):
    """Stands in for the viewer job's dump: the frames of `frames` in rank order, cycling through
    `boxes_per_frame`; `done` = "all" or the ranks tagged done."""
    rows = frames.frame_set().df().sort_values("rank")[["media_id", "frame_idx"]].values.tolist()
    if extra_frame:
        rows = [*rows, ["m-elsewhere", 0]]

    def run(_job_dir: Path, spec_file: Path) -> None:
        spec = json.loads(spec_file.read_text())
        assert spec["command"] == "dump"
        Path(spec["out"]).write_text(json.dumps({
            "fiftyone": "fake", "info": info if info is not None else {"frames": frames.id},
            "frames": [
                {"media_id": mid, "frame_idx": int(idx),
                 "tags": ["done"] if done == "all" or k in done else [],
                 "boxes": boxes_per_frame[k % len(boxes_per_frame)]}
                for k, (mid, idx) in enumerate(rows)
            ],
        }))

    return run


BOX = {"class": "person", "xywh": [0.1, 0.2, 0.3, 0.4]}


def test_annotate_files_finished_frames_and_their_boxes(m: Master, frames: Run, monkeypatch: pytest.MonkeyPatch) -> None:
    drawn = [[BOX], [], [{"class": "person", "xywh": [0.5, 0.5, 0.5, 0.5]}]]
    monkeypatch.setattr(VIEWER_MODULE, "run_job", _fake_dump(frames, drawn))
    run = human.annotate(m, frames, view="pilot", field="drawn", who="nic")

    df = run.instances().df()
    assert len(df) == 4  # 6 frames cycling through 1, 0, 1 boxes
    assert len(run) == 6  # the empty finished frames are filed too: "nothing here" is an answer
    assert df["score"].isna().all() and (df["class"] == "person").all()
    first = df.sort_values("x0").iloc[0]
    assert first[["x0", "y0"]].tolist() == pytest.approx([0.1, 0.2]) and first[["x1", "y1"]].tolist() == pytest.approx([0.4, 0.6])
    assert df["x1"].max() == 1.0  # 0.5 + 0.5 lands exactly on the edge
    assert run.info["who"] == "nic" and run.info["code"]["fiftyone"] == "fake" and run.inputs == [frames.id]
    assert run.config == {"view": "pilot", "field": "drawn", "done_tag": "done",
                          "start_from": None, "start_above": None, "start_where": None, "label_scores": None,
                          "crowd_class": "crowd", "inside_crowd": "kept"}


def test_annotate_files_only_the_frames_tagged_done(m: Master, frames: Run, monkeypatch: pytest.MonkeyPatch) -> None:
    drawn = [[BOX], [], [], [], [], []]  # boxes only on rank 0
    monkeypatch.setattr(VIEWER_MODULE, "run_job", _fake_dump(frames, drawn, done={0, 1}))
    run = human.annotate(m, frames, view="pilot", field="drawn", who="nic")
    ranked = frames.frame_set().df().sort_values("rank")[["media_id", "frame_idx"]].values.tolist()
    assert sorted(run.frame_set().df()[["media_id", "frame_idx"]].values.tolist()) == sorted(ranked[:2])
    assert len(run.instances().df()) == 1


def test_annotate_refuses_boxes_on_an_unfinished_frame(m: Master, frames: Run, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(VIEWER_MODULE, "run_job", _fake_dump(frames, [[BOX]], done={0}))
    with pytest.raises(ValueError, match="no 'done' tag"):
        human.annotate(m, frames, view="pilot", field="drawn", who="nic")
    assert not any(m.layout.tmp.iterdir())


def test_annotate_refuses_nothing_done_and_frames_from_elsewhere(m: Master, frames: Run, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(VIEWER_MODULE, "run_job", _fake_dump(frames, [[]], done=set()))
    with pytest.raises(ValueError, match="No frame"):
        human.annotate(m, frames, view="pilot", field="drawn", who="nic")
    monkeypatch.setattr(VIEWER_MODULE, "run_job", _fake_dump(frames, [[]], extra_frame=True))
    with pytest.raises(ValueError, match="not in"):
        human.annotate(m, frames, view="pilot", field="drawn", who="nic")


def test_annotate_clips_a_box_drawn_past_the_edge_but_refuses_one_outside(
    m: Master, frames: Run, monkeypatch: pytest.MonkeyPatch
) -> None:
    past_edge = [[{"class": "person", "xywh": [-0.0024, 0.5, 0.1, 0.6]}]]  # as drawn in the pilot
    monkeypatch.setattr(VIEWER_MODULE, "run_job", _fake_dump(frames, past_edge))
    run = human.annotate(m, frames, view="pilot", field="drawn", who="nic")
    assert run.instances().df()[["x0", "y1"]].values.tolist()[0] == [0.0, 1.0]

    outside = [[{"class": "person", "xywh": [1.05, 0.0, 0.1, 0.5]}]]  # nothing left inside the image
    monkeypatch.setattr(VIEWER_MODULE, "run_job", _fake_dump(frames, outside))
    with pytest.raises(ValueError, match="outside"):
        human.annotate(m, frames, view="pilot", field="drawn", who="nic")


def test_annotate_needs_a_person(m: Master, frames: Run) -> None:
    with pytest.raises(ValueError, match="who"):
        human.annotate(m, frames, view="pilot", field="drawn", who=" ")


def _scored_run(m: Master, frames: Run, scores: list[float]) -> Run:
    """A stand-in for SAM3 with one box per score on every frame."""
    import pyarrow as pa

    rows = frames.frame_set().df()
    keys = [(r.media_id, int(r.frame_idx), s) for r in rows.itertuples() for s in scores]
    n = len(keys)
    with m.writer(step="sam3.concept", config={}, inputs=[frames.id]) as w:
        w.write("instances", pa.table({
            "instance_idx": list(range(n)), "media_id": [k[0] for k in keys], "frame_idx": [k[1] for k in keys],
            "class": ["person"] * n, "score": [k[2] for k in keys],
            "x0": [0.1] * n, "y0": [0.1] * n, "x1": [0.2 + k[2] / 2 for k in keys], "y1": [0.9] * n,
            "mask_rle": pa.nulls(n, pa.string()), "keypoints": pa.nulls(n), "track_id": pa.nulls(n, pa.int64()),
        }))
    return m.run(w.run_id)


def test_show_starts_from_a_runs_boxes_above_the_gate_and_shows_a_band_as_hints(
    m: Master, frames: Run, monkeypatch: pytest.MonkeyPatch
) -> None:
    sent: dict = {}
    monkeypatch.setattr(VIEWER_MODULE, "run_job", lambda _d, spec: sent.update(json.loads(spec.read_text())))
    sam = _scored_run(m, frames, [0.2, 0.4, 0.8])
    viewer.show(m, frames, name="check", draw="checked", start_from=sam, start_above=0.5,
                labels=[sam], label_scores=(0.3, 0.5))
    frame = sent["frames"][0]
    assert [b["score"] for b in frame["start"]] == [0.8]
    assert [b["score"] for b in frame["labels"][f"hints_sam3_{sam.id[-4:]}_0_3_to_0_5"]] == [0.4]
    assert sent["info"] == {"frames": frames.id, "labels": [sam.id], "label_scores": [0.3, 0.5],
                            "start_from": sam.id, "start_above": 0.5, "start_where": None, "clip_seconds": None}


def test_show_starts_only_from_boxes_passing_start_where(
    m: Master, frames: Run, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A dataset's labels hold every class and size: start the check from the ones that count (D-42)."""
    sent: dict = {}
    monkeypatch.setattr(VIEWER_MODULE, "run_job", lambda _d, spec: sent.update(json.loads(spec.read_text())))
    sam = _scored_run(m, frames, [0.2, 0.4, 0.8])  # widths grow with the score
    first = frames.frame_set().df().sort_values(["rank", "media_id", "frame_idx"]).iloc[0]
    ((width,),) = m.sql("SELECT width FROM media WHERE media_id = ?", [first.media_id]).fetchall()
    cut = (0.1 + 0.4 / 2) * width - 0.5  # keeps the 0.4 and 0.8 boxes, not the 0.2 one
    viewer.show(m, frames, name="check", draw="checked", start_from=sam, start_above=0.0,
                start_where=f"class = 'person' AND w_px >= {cut}")
    assert [b["score"] for b in sent["frames"][0]["start"]] == [0.4, 0.8]
    assert sent["info"]["start_where"] == f"class = 'person' AND w_px >= {cut}"
    with pytest.raises(ValueError, match="start_where needs start_from"):
        viewer.show(m, frames, name="check", draw="checked", start_where="h_px >= 32")


def test_show_refuses_start_from_without_a_draw_field(m: Master, frames: Run) -> None:
    sam = _scored_run(m, frames, [0.8])
    with pytest.raises(ValueError, match="draw field"):
        viewer.show(m, frames, name="check", start_from=sam)


def test_annotate_records_the_runs_the_view_showed_and_started_from(
    m: Master, frames: Run, monkeypatch: pytest.MonkeyPatch
) -> None:
    sam = _scored_run(m, frames, [0.8])
    info = {"frames": frames.id, "labels": [sam.id], "label_scores": [0.3, 0.5], "start_from": sam.id, "start_above": 0.5}
    monkeypatch.setattr(VIEWER_MODULE, "run_job", _fake_dump(frames, [[BOX]], info=info))
    run = human.annotate(m, frames, view="check", field="checked", who="nic")
    assert run.inputs == [frames.id, sam.id]
    assert run.config["start_from"] == sam.id and run.config["start_above"] == 0.5


def test_annotate_refuses_a_view_built_from_another_frame_set(
    m: Master, frames: Run, monkeypatch: pytest.MonkeyPatch
) -> None:
    other = curate.random(m, frames, n=3, seed=1)
    monkeypatch.setattr(VIEWER_MODULE, "run_job", _fake_dump(frames, [[]], info={"frames": other.id}))
    with pytest.raises(ValueError, match="was built from"):
        human.annotate(m, frames, view="check", field="checked", who="nic")



def test_show_can_compare_two_runs_of_one_servant_in_a_score_band(
    m: Master, frames: Run, monkeypatch: pytest.MonkeyPatch
) -> None:
    sent: dict = {}
    monkeypatch.setattr(VIEWER_MODULE, "run_job", lambda _d, spec: sent.update(json.loads(spec.read_text())))
    a, b = _scored_run(m, frames, [0.4]), _scored_run(m, frames, [0.4])
    viewer.show(m, frames, name="cmp", labels=[a, b], label_scores=(0.3, 0.5))
    assert len(sent["label_fields"]) == 2


def test_show_puts_marks_in_a_layer_and_tags_frames(
    m: Master, frames: Run, monkeypatch: pytest.MonkeyPatch
) -> None:
    sent: dict = {}
    monkeypatch.setattr(VIEWER_MODULE, "run_job", lambda _d, spec: sent.update(json.loads(spec.read_text())))
    first = frames.frame_set().df().sort_values("rank").iloc[0]
    mark = {"media_id": first.media_id, "frame_idx": int(first.frame_idx), "x0": 0.1, "y0": 0.2, "x1": 0.3, "y1": 0.6,
            "reason": "same spot on 5 of 6 frames"}
    viewer.show(m, frames, name="check", marks={"suspects": [mark]})
    shown = sent["frames"][0]
    assert all(f["tags"] == [] for f in sent["frames"])
    assert shown["labels"]["marks_suspects"] == [
        {"class": "same spot on 5 of 6 frames", "score": None, "xywh": pytest.approx([0.1, 0.2, 0.2, 0.4])}
    ]
    assert "marks_suspects" in sent["label_fields"]
    with pytest.raises(ValueError, match="isn't in"):
        viewer.show(m, frames, name="check", marks={"suspects": [mark | {"media_id": "m-elsewhere"}]})

    viewer.show(m, frames, name="check", tags={"flagged": [mark, mark]})
    assert sent["frames"][0]["tags"] == ["flagged"] and all(f["tags"] == [] for f in sent["frames"][1:])
    assert sent["label_fields"] == []
    with pytest.raises(ValueError, match="isn't in"):
        viewer.show(m, frames, name="check", tags={"flagged": [mark | {"media_id": "m-elsewhere"}]})
    with pytest.raises(ValueError, match="done"):
        viewer.show(m, frames, name="check", tags={"done": [mark]})


def test_annotate_from_a_run_files_the_done_frames_and_leaves_the_rest(
    m: Master, frames: Run, monkeypatch: pytest.MonkeyPatch
) -> None:
    sam = _scored_run(m, frames, [0.8])
    info = {"frames": frames.id, "labels": [], "label_scores": None, "start_from": sam.id, "start_above": 0.5}
    monkeypatch.setattr(VIEWER_MODULE, "run_job", _fake_dump(frames, [[BOX]], done={0, 1}, info=info))
    run = human.annotate(m, frames, view="check", field="checked", who="nic")
    assert len(run) == 2 and len(run.instances().df()) == 2


def test_annotate_refuses_a_view_that_doesnt_name_its_frame_set(
    m: Master, frames: Run, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(VIEWER_MODULE, "run_job", _fake_dump(frames, [[]], info={}))
    with pytest.raises(ValueError, match="frame set"):
        human.annotate(m, frames, view="check", field="checked", who="nic")


def test_a_crowd_box_keeps_the_people_drawn_inside_it(m: Master, frames: Run, monkeypatch: pytest.MonkeyPatch,
                                                      capsys: pytest.CaptureFixture[str]) -> None:
    """D-34 as changed 2026-12-06: a person drawn inside a crowd is one the person could tell apart."""
    crowd = {"class": "crowd", "xywh": [0.0, 0.0, 0.5, 0.5]}
    inside = {"class": "person", "xywh": [0.1, 0.1, 0.1, 0.1]}
    mostly_in = {"class": "person", "xywh": [0.35, 0.1, 0.2, 0.1]}  # three quarters inside
    mostly_out = {"class": "person", "xywh": [0.45, 0.1, 0.2, 0.1]}  # a quarter inside
    monkeypatch.setattr(VIEWER_MODULE, "run_job", _fake_dump(frames, [[crowd, inside, mostly_in, mostly_out]]))
    run = human.annotate(m, frames, view="pilot", field="drawn", who="nic")
    df = run.instances().df()
    assert len(df) == 24 and (df["class"] == "person").sum() == 18  # 6 frames, every box kept
    assert "12 boxes inside a 'crowd' box kept" in capsys.readouterr().out


def test_the_ignore_class_is_named_by_the_caller(m: Master, frames: Run, monkeypatch: pytest.MonkeyPatch) -> None:
    """M5's forklifts used "unsure" as the ignore class (audit 2026-11-30 §2.5)."""
    unsure = {"class": "unsure", "xywh": [0.0, 0.0, 0.5, 0.5]}
    inside = {"class": "forklift", "xywh": [0.1, 0.1, 0.1, 0.1]}
    monkeypatch.setattr(VIEWER_MODULE, "run_job", _fake_dump(frames, [[unsure, inside]]))
    run = human.annotate(m, frames, view="pilot", field="drawn", who="nic", crowd_class="unsure")
    assert run.config["crowd_class"] == "unsure" and len(run.instances().df()) == 12
    kept = human.annotate(m, frames, view="pilot", field="drawn", who="nic", crowd_class=None)
    assert kept.config["crowd_class"] is None and len(kept.instances().df()) == 12


def test_show_puts_lines_in_a_layer_and_a_clip_beside_each_frame(
    m: Master, frames: Run, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Track paths as read-only lines; each frame grouped with a clip around it, cut from the media."""
    sent: dict = {}
    monkeypatch.setattr(VIEWER_MODULE, "run_job", lambda _d, spec: sent.update(json.loads(spec.read_text())))
    videos = m.sql("""SELECT s.media_id, s.frame_idx FROM frame_sets s JOIN media d USING (media_id)
                      WHERE s.run_id = ? AND d.n_frames > 1""", [frames.id]).fetchall()
    images = m.sql("""SELECT s.media_id, s.frame_idx FROM frame_sets s JOIN media d USING (media_id)
                      WHERE s.run_id = ? AND d.n_frames = 1""", [frames.id]).fetchall()
    assert videos and not images, "the fixture draws video frames only; a clip of an image is refused"
    mid, idx = videos[0]
    line = {"media_id": mid, "frame_idx": idx, "label": "track 3", "points": [[0.1, 0.9], [0.2, 0.8]]}
    viewer.show(m, frames, name="check", draw="checked", lines={"paths": [line]}, clip_seconds=0.5)

    assert "lines_paths" in sent["label_fields"] and sent["info"]["clip_seconds"] == 0.5
    (frame,) = [f for f in sent["frames"] if (f["media_id"], f["frame_idx"]) == (mid, idx)]
    assert frame["lines"] == {"lines_paths": [{"label": "track 3", "points": [[0.1, 0.9], [0.2, 0.8]]}]}
    assert all(Path(f["clip"]).is_file() for f in sent["frames"])
    ((rate, n),) = m.sql("""SELECT (count(*) - 1) / (max(pts) - min(pts)),
                                   count(*) FILTER (WHERE abs(pts - (SELECT pts FROM frames WHERE media_id = ? AND frame_idx = ?)) <= 0.5)
                            FROM frames WHERE media_id = ?""", [mid, idx, mid]).fetchall()
    assert frame["clip_meta"] == {"frames": n, "rate": pytest.approx(rate)}
    import av
    with av.open(frame["clip"]) as clip:
        assert sum(1 for _ in clip.decode(video=0)) == n  # every frame within ±0.5 s, at the media's own rate


@pytest.mark.parametrize(("kwargs", "error"), [
    ({"lines": {"paths": [{"media_id": "x", "frame_idx": 0, "label": "t", "points": [[0, 0]]}]}}, "2\\+ points"),
    ({"lines": {"bad name": []}}, "lines names"),
    ({"clip_seconds": 2, "draw": None}, "clip_seconds needs a draw field"),
])
def test_show_refuses_bad_lines_and_clips(m: Master, frames: Run, kwargs: dict, error: str) -> None:
    with pytest.raises(ValueError, match=error):
        viewer.show(m, frames, **{"name": "pilot", "draw": "drawn", **kwargs})


def test_annotate_records_who_pre_checked_the_view(m: Master, frames: Run, monkeypatch: pytest.MonkeyPatch) -> None:
    """D-55: an AI may go first, the person reviews every frame; the run says so."""
    monkeypatch.setattr(VIEWER_MODULE, "run_job", _fake_dump(frames, [[BOX]]))
    run = human.annotate(m, frames, view="pilot", field="drawn", who="nic", assisted_by="gemini-4-hydrogen")
    assert run.config["assisted_by"] == "gemini-4-hydrogen" and run.info["who"] == "nic"
    with pytest.raises(ValueError, match="assisted_by"):
        human.annotate(m, frames, view="pilot", field="drawn", who="nic", assisted_by=" ")
