"""The check page (rin.check) and human.annotate, on generated media (CPU)."""

from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request
from pathlib import Path

import pyarrow as pa
import pytest

from rin import Master, Run, check, core, curate, human


@pytest.fixture
def frames(m: Master, clips: Path) -> Run:
    return curate.random(m, core.sample(m, core.ingest(m, clips, split="test"), fps=4), n=6, seed=0)


def _scored_run(m: Master, frames: Run, scores: list[float], cls: str = "person") -> Run:
    """A stand-in for SAM3 with one box per score on every frame; a higher score, a wider box."""
    rows = frames.frame_set().df()
    keys = [(r.media_id, int(r.frame_idx), s) for r in rows.itertuples() for s in scores]
    n = len(keys)
    with m.writer(step="sam3.concept", config={}, inputs=[frames.id]) as w:
        w.write("instances", pa.table({
            "instance_idx": list(range(n)), "media_id": [k[0] for k in keys], "frame_idx": [k[1] for k in keys],
            "class": [cls] * n, "score": [k[2] for k in keys],
            "x0": [0.1] * n, "y0": [0.1] * n, "x1": [0.2 + k[2] / 2 for k in keys], "y1": [0.9] * n,
            "mask_rle": pa.nulls(n, pa.string()), "keypoints": pa.nulls(n), "track_id": pa.nulls(n, pa.int64()),
        }))
    return m.run(w.run_id)


def _answer(m: Master, name: str, per_rank: dict[int, list[dict]], approved: set[int] | None = None) -> None:
    """Stands in for the page: answers saved as the server saves them."""
    folder = m.layout.checks / name
    doc = {str(k): {"boxes": b, "saved_at": "2026-12-07T00:00:00+00:00",
                    "approved_at": "2026-12-07T00:00:01+00:00" if approved is None or k in approved else None}
           for k, b in per_rank.items()}
    (folder / "answers.json").write_text(json.dumps(doc))


BOX = {"class": "person", "xywh": [0.1, 0.2, 0.3, 0.4]}


# --- prepare ---------------------------------------------------------------------------------


def test_prepare_writes_the_frames_in_rank_order_with_their_cached_images(m: Master, frames: Run) -> None:
    folder = check.prepare(m, frames, name="pilot")
    task, answers = check.load(m, "pilot")
    ranked = frames.frame_set().df().sort_values("rank")[["media_id", "frame_idx"]].values.tolist()
    assert [[i["media_id"], i["frame_idx"]] for i in task["items"]] == ranked
    assert [i["rank"] for i in task["items"]] == list(range(len(ranked)))
    first = task["items"][0]
    assert m.layout.frame_file(first["media_id"], first["frame_idx"]).is_file() and first["boxes"] == []
    assert "image" not in first and "clip" not in first  # no paths: the store can move (v1's CR-9)
    assert first["source"].startswith("clips/") and first["seconds"] >= 0 and first["width"] == 64
    assert task["classes"] == ["person"] and task["crowd_class"] == "crowd" and answers == {}
    assert folder == m.layout.checks / "pilot"


def test_prepare_starts_from_a_runs_boxes_above_the_gate_open_or_as_their_class(m: Master, frames: Run) -> None:
    sam = _scored_run(m, frames, [0.3, 0.8])
    check.prepare(m, frames, name="open", start_from=sam, start_above=0.5)
    task, _ = check.load(m, "open")
    assert all([b["class"] for b in i["boxes"]] == ["open"] for i in task["items"])  # D-55: the person answers each
    assert task["start_from"] == sam.id and task["start_open"] is True
    check.prepare(m, frames, name="kept", start_from=sam, start_above=0.2, start_open=False)
    assert [b["class"] for b in check.load(m, "kept")[0]["items"][0]["boxes"]] == ["person", "person"]


def test_prepare_starts_only_from_boxes_passing_start_where(m: Master, frames: Run) -> None:
    sam = _scored_run(m, frames, [0.6, 0.9])  # 64 px wide frames: boxes 25.6 and 35.2 px wide
    check.prepare(m, frames, name="wide", start_from=sam, start_where="w_px >= 30")
    assert all(len(i["boxes"]) == 1 for i in check.load(m, "wide")[0]["items"])


def test_prepare_refuses_a_starting_class_it_cant_show_as_answered(m: Master, frames: Run) -> None:
    cars = _scored_run(m, frames, [0.9], cls="car")
    with pytest.raises(ValueError, match="'car'"):
        check.prepare(m, frames, name="cars", start_from=cars, start_open=False)
    check.prepare(m, frames, name="cars", start_from=cars)  # open: the person decides


@pytest.mark.parametrize(("kwargs", "error"), [
    ({"name": "has space"}, "name"), ({"classes": []}, "classes"), ({"classes": ["open"]}, "classes"),
    ({"classes": ["a", "a"]}, "classes"), ({"crowd_class": "person"}, "crowd_class"),
    ({"start_where": "w_px > 1"}, "start_where needs start_from"), ({"start_above": 1}, "start_above"),
    ({"lines": [{"media_id": "x", "frame_idx": 0, "label": "t", "points": [[0, 0]]}]}, "2\\+ points"),
    ({"marks": [{"media_id": "x", "frame_idx": 0}]}, "marks"),
])
def test_prepare_refuses_bad_arguments(m: Master, frames: Run, kwargs: dict, error: str) -> None:
    with pytest.raises(ValueError, match=error):
        check.prepare(m, frames, **{"name": "pilot", **kwargs})


def test_prepare_puts_marks_and_lines_on_their_frames_and_refuses_other_frames(m: Master, frames: Run) -> None:
    first = frames.frame_set().df().sort_values("rank").iloc[0]
    where = {"media_id": first.media_id, "frame_idx": int(first.frame_idx)}
    mark = {**where, "x0": 0.1, "y0": 0.2, "x1": 0.3, "y1": 0.6, "reason": "same spot on 5 of 6 frames"}
    line = {**where, "label": "track 3", "points": [[0.1, 0.9], [0.2, 0.8]]}
    check.prepare(m, frames, name="marked", marks=[mark], lines=[line])
    shown = check.load(m, "marked")[0]["items"][0]
    assert shown["marks"] == [{"reason": "same spot on 5 of 6 frames", "xywh": pytest.approx([0.1, 0.2, 0.2, 0.4])}]
    assert shown["lines"] == [{"label": "track 3", "points": [[0.1, 0.9], [0.2, 0.8]]}]
    with pytest.raises(ValueError, match="isn't in"):
        check.prepare(m, frames, name="elsewhere", marks=[mark | {"media_id": "m-elsewhere"}])


def test_prepare_cuts_a_clip_around_each_frame(m: Master, frames: Run) -> None:
    check.prepare(m, frames, name="clips", clip_seconds=0.5)
    task, _ = check.load(m, "clips")
    assert task["clip_seconds"] == 0.5
    assert all(m.layout.clip_file(i["media_id"], i["frame_idx"], 0.5).is_file() for i in task["items"])


def test_prepare_never_overwrites_answers(m: Master, frames: Run) -> None:
    check.prepare(m, frames, name="pilot")
    with pytest.raises(FileExistsError, match="replace"):
        check.prepare(m, frames, name="pilot")
    check.prepare(m, frames, name="pilot", replace=True)  # no answers yet: fine
    _answer(m, "pilot", {0: [BOX]})
    with pytest.raises(FileExistsError, match="person's work"):
        check.prepare(m, frames, name="pilot", replace=True)


# --- the page's server -----------------------------------------------------------------------


@pytest.fixture
def server(m: Master, frames: Run):
    check.prepare(m, frames, name="live", start_from=_scored_run(m, frames, [0.9]))
    srv = check.serve(m, "live", port=0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()


def _post(url: str, body: dict) -> tuple[int, str]:
    req = urllib.request.Request(url + "/save", data=json.dumps(body).encode(), method="POST")
    try:
        with urllib.request.urlopen(req) as r:
            return r.status, r.read().decode()
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode()


def test_the_page_serves_the_task_and_images_and_saves_answers(m: Master, server: str) -> None:
    with urllib.request.urlopen(server + "/") as r:
        assert b"Rin check" in r.read()
    with urllib.request.urlopen(server + "/data") as r:
        d = json.loads(r.read())
    assert len(d["task"]["items"]) == 6 and "image" not in d["task"]["items"][0] and d["answers"] == {}
    with urllib.request.urlopen(server + "/image/0") as r:
        assert r.read()[:2] == b"\xff\xd8"  # a JPEG
    assert _post(server, {"rank": 0, "approve": False, "boxes": [{"class": "open", "xywh": [0.1, 0.1, 0.2, 0.2]}]})[0] == 200
    assert check.load(m, "live")[1]["0"]["approved_at"] is None
    assert _post(server, {"rank": 0, "approve": True, "boxes": [BOX]})[0] == 200
    assert check.load(m, "live")[1]["0"]["approved_at"]


@pytest.mark.parametrize(("body", "error"), [
    ({"rank": 0, "approve": True, "boxes": [{"class": "open", "xywh": [0, 0, 0.1, 0.1]}]}, "open boxes"),
    ({"rank": 0, "approve": False, "boxes": [{"class": "car", "xywh": [0, 0, 0.1, 0.1]}]}, "classes"),
    ({"rank": 0, "approve": False, "boxes": [{"class": "person", "xywh": [0, 0]}]}, "no area"),
    ({"rank": 0, "approve": False, "boxes": [{"class": "person", "xywh": [1.0, 0.2, 1e-4, 0.3]}]}, "no area"),
    ({"rank": 0, "approve": False, "boxes": [{"class": "person", "xywh": [0.1, 0.2, float("nan"), 0.3]}]}, "no area"),
    ({"rank": 99, "approve": False, "boxes": []}, "no such frame"),
])
def test_the_page_refuses_bad_answers(m: Master, server: str, body: dict, error: str) -> None:
    code, text = _post(server, body)
    assert code == 400 and error in text and check.load(m, "live")[1] == {}


# --- human.annotate --------------------------------------------------------------------------


def test_annotate_files_the_approved_frames_and_their_boxes(m: Master, frames: Run) -> None:
    check.prepare(m, frames, name="pilot")
    _answer(m, "pilot", {0: [BOX], 1: [], 2: [{"class": "person", "xywh": [0.5, 0.5, 0.5, 0.5]}], 3: [BOX]}, approved={0, 1, 2})
    run = human.annotate(m, frames, check="pilot", who="nic")
    df = run.instances().df()
    assert len(run) == 3 and len(df) == 2  # the empty approved frame is filed: "nothing here" is an answer
    assert df["score"].isna().all() and (df["class"] == "person").all() and df["x1"].max() == 1.0
    first = df.sort_values("x0").iloc[0]
    assert first[["x0", "y0", "x1", "y1"]].tolist() == pytest.approx([0.1, 0.2, 0.4, 0.6])
    assert run.info["who"] == "nic" and run.inputs == [frames.id]
    assert run.config == {"check": "pilot", "start_from": None, "start_above": None, "start_where": None,
                          "start_open": None, "classes": ["person"], "crowd_class": "crowd", "inside_crowd": "kept"}
    kept = m.layout.run_dir(run.id) / "files"
    assert json.loads((kept / "check_answers.json").read_text())["3"]["approved_at"] is None  # the pace, kept


def test_annotate_records_the_run_the_check_started_from(m: Master, frames: Run) -> None:
    sam = _scored_run(m, frames, [0.8])
    check.prepare(m, frames, name="check", start_from=sam)
    _answer(m, "check", {0: [BOX], 1: []})
    run = human.annotate(m, frames, check="check", who="nic")
    assert run.inputs == [frames.id, sam.id] and run.config["start_from"] == sam.id and run.config["start_above"] == 0.5


def test_annotate_refuses_nothing_approved_another_frame_set_and_no_person(m: Master, frames: Run) -> None:
    check.prepare(m, frames, name="pilot")
    with pytest.raises(ValueError, match="approved"):
        human.annotate(m, frames, check="pilot", who="nic")
    _answer(m, "pilot", {0: [BOX]})
    other = curate.random(m, frames, n=3, seed=1)
    with pytest.raises(ValueError, match="frame set"):
        human.annotate(m, other, check="pilot", who="nic")
    with pytest.raises(ValueError, match="who"):
        human.annotate(m, frames, check="pilot", who=" ")
    with pytest.raises(ValueError, match="assisted_by"):
        human.annotate(m, frames, check="pilot", who="nic", assisted_by=" ")
    with pytest.raises(FileNotFoundError, match="check.prepare"):
        human.annotate(m, frames, check="nowhere", who="nic")


def test_annotate_refuses_an_approved_open_box(m: Master, frames: Run) -> None:
    check.prepare(m, frames, name="pilot")
    _answer(m, "pilot", {0: [{"class": "open", "xywh": [0.1, 0.1, 0.1, 0.1]}]})
    with pytest.raises(ValueError, match="open boxes"):
        human.annotate(m, frames, check="pilot", who="nic")


def test_annotate_clips_a_box_past_the_edge_but_refuses_one_outside(m: Master, frames: Run) -> None:
    check.prepare(m, frames, name="pilot")
    _answer(m, "pilot", {0: [{"class": "person", "xywh": [-0.0024, 0.5, 0.1, 0.6]}]})
    run = human.annotate(m, frames, check="pilot", who="nic")
    assert run.instances().df()[["x0", "y1"]].values.tolist()[0] == [0.0, 1.0]
    _answer(m, "pilot", {0: [{"class": "person", "xywh": [1.05, 0.0, 0.1, 0.5]}]})  # nothing left inside the image
    with pytest.raises(ValueError, match="outside"):
        human.annotate(m, frames, check="pilot", who="nic")


def test_a_crowd_box_keeps_the_people_drawn_inside_it(m: Master, frames: Run, capsys: pytest.CaptureFixture[str]) -> None:
    """D-34 as changed 2026-12-06: a person drawn inside a crowd is one the person could tell apart."""
    crowd = {"class": "crowd", "xywh": [0.0, 0.0, 0.5, 0.5]}
    inside = {"class": "person", "xywh": [0.1, 0.1, 0.1, 0.1]}
    mostly_in = {"class": "person", "xywh": [0.35, 0.1, 0.2, 0.1]}  # three quarters inside
    mostly_out = {"class": "person", "xywh": [0.45, 0.1, 0.2, 0.1]}  # a quarter inside
    check.prepare(m, frames, name="pilot")
    _answer(m, "pilot", {k: [crowd, inside, mostly_in, mostly_out] for k in range(6)})
    df = human.annotate(m, frames, check="pilot", who="nic").instances().df()
    assert len(df) == 24 and (df["class"] == "person").sum() == 18
    assert "12 boxes inside a 'crowd' box kept" in capsys.readouterr().out


def test_the_ignore_class_is_named_by_the_check(m: Master, frames: Run) -> None:
    """M5's forklifts used "unsure" as the ignore class (audit 2026-11-30 §2.5)."""
    check.prepare(m, frames, name="forklifts", classes=["forklift"], crowd_class="unsure")
    _answer(m, "forklifts", {0: [{"class": "unsure", "xywh": [0.0, 0.0, 0.5, 0.5]}, {"class": "forklift", "xywh": [0.1, 0.1, 0.1, 0.1]}]})
    run = human.annotate(m, frames, check="forklifts", who="nic")
    assert run.config["crowd_class"] == "unsure" and len(run.instances().df()) == 2


def test_annotate_records_who_pre_checked_the_frames(m: Master, frames: Run) -> None:
    """D-55: an AI may go first, the person reviews every frame; the run says so."""
    check.prepare(m, frames, name="pilot")
    _answer(m, "pilot", {0: [BOX]})
    run = human.annotate(m, frames, check="pilot", who="nic", assisted_by="claude-sonnet-5-5")
    assert run.config["assisted_by"] == "claude-sonnet-5-5" and run.info["who"] == "nic"


def test_an_open_box_back_on_an_approved_frame_opens_it_again(m: Master, server: str) -> None:
    """An undo after approving brings an open box back; a still-approved frame would hold it, and
    human.annotate would refuse the whole check (audit 2026-12-07 §1.2)."""
    assert _post(server, {"rank": 0, "approve": True, "boxes": [BOX]})[0] == 200
    assert _post(server, {"rank": 0, "approve": False, "boxes": [BOX]})[0] == 200
    assert check.load(m, "live")[1]["0"]["approved_at"]  # an edit keeps the approval
    assert _post(server, {"rank": 0, "approve": False, "boxes": [{"class": "open", "xywh": [0.1, 0.1, 0.2, 0.2]}]})[0] == 200
    assert check.load(m, "live")[1]["0"]["approved_at"] is None


def test_saves_at_once_lose_nothing(m: Master, server: str) -> None:
    """The server handles each request on its own thread (audit 2026-12-07 §1.1)."""
    def save(k: int) -> None:
        for _ in range(10):
            assert _post(server, {"rank": k, "approve": False, "boxes": [BOX]})[0] == 200
    threads = [threading.Thread(target=save, args=(k,)) for k in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert sorted(check.load(m, "live")[1]) == [str(k) for k in range(6)]
    assert not list((m.layout.checks / "live").glob("*.partial"))


def test_a_deleted_cache_is_cut_again_and_ranges_are_served(m: Master, frames: Run) -> None:
    check.prepare(m, frames, name="clips", clip_seconds=0.5)
    task, _ = check.load(m, "clips")
    first = task["items"][0]
    m.layout.frame_file(first["media_id"], first["frame_idx"]).unlink()
    clip = m.layout.clip_file(first["media_id"], first["frame_idx"], 0.5)
    clip.unlink()
    srv = check.serve(m, "clips", port=0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{srv.server_address[1]}"
    try:
        with urllib.request.urlopen(url + "/image/0") as r:
            assert r.read()[:2] == b"\xff\xd8"
        with urllib.request.urlopen(url + "/clip/0") as r:  # cut again on the way
            assert r.read() == clip.read_bytes()
        size = clip.stat().st_size
        with urllib.request.urlopen(urllib.request.Request(url + "/clip/0", headers={"Range": "bytes=-10"})) as r:
            assert r.status == 206 and r.headers["Content-Range"] == f"bytes {size - 10}-{size - 1}/{size}"
            assert r.read() == clip.read_bytes()[-10:]
        with urllib.request.urlopen(urllib.request.Request(url + "/clip/0", headers={"Range": f"bytes=0-{size + 99}"})) as r:
            assert r.headers["Content-Range"] == f"bytes 0-{size - 1}/{size}" and len(r.read()) == size
    finally:
        srv.shutdown()


def test_prepare_refuses_a_bad_clip_length_before_caching(m: Master, frames: Run) -> None:
    with pytest.raises(ValueError, match="clip_seconds"):
        check.prepare(m, frames, name="clips", clip_seconds=0)
    assert not m.layout.frames.exists() or not any(m.layout.frames.iterdir())
