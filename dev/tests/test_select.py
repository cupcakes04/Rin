"""curate.select on generated media with hand-made vectors (CPU)."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import numpy as np
import pyarrow as pa
import pytest
from conftest import CFR_STARTS_MS, make_clip

from rin import Master, Run, core, curate


@pytest.fixture
def frames(m: Master, workspace: Path) -> Run:
    """Camera A: 16 frames; camera B: 12 frames; one day, one split."""
    folder = workspace / "media" / "two_cameras"
    folder.mkdir()
    make_clip(folder / "A.mkv", CFR_STARTS_MS, rate=10)
    make_clip(folder / "B.mkv", CFR_STARTS_MS[:12], rate=10)

    def describe(path: Path) -> dict:
        return {"site": "gym", "camera": path.stem, "started_at": datetime(2018, 3, 7, 10, 0)}

    return core.sample(m, core.ingest(m, folder, split="pool", describe=describe), fps=10)


def _keys(m: Master, frames: Run) -> list[tuple[str, int, str]]:
    """(media_id, frame_idx, camera) of every frame, in (camera, frame_idx) order."""
    return m.sql(
        """SELECT s.media_id, s.frame_idx, d.camera FROM frame_sets s JOIN media d USING (media_id)
           WHERE s.run_id = ? ORDER BY d.camera, s.frame_idx""",
        [frames.id],
    ).fetchall()


def _embedding(m: Master, frames: Run, vectors: dict[tuple[str, int], list[float]]) -> Run:
    """A stand-in for dinov3.embed: the given CLS vector for each (camera, frame_idx)."""
    keys = _keys(m, frames)
    with m.writer(step="dinov3.embed", config={}, inputs=[frames.id]) as w:
        np.save(w.tmp_dir / "embeddings.npy", np.array([vectors[(c, i)] for _, i, c in keys], np.float16))
        w.write("embeddings", pa.table({
            "row": pa.array(range(len(keys)), pa.int64()),
            "media_id": [k[0] for k in keys],
            "frame_idx": pa.array([k[1] for k in keys], pa.int64()),
            "instance_idx": pa.nulls(len(keys), pa.int64()),
            "kind": ["cls"] * len(keys),
        }))
    return m.run(w.run_id)


def _picks(m: Master, sel: Run) -> list[tuple[str, int]]:
    """(camera, frame_idx) of a selection, in rank order."""
    return [tuple(r) for r in m.sql(
        """SELECT d.camera, s.frame_idx FROM frame_sets s JOIN media d USING (media_id)
           WHERE s.run_id = ? ORDER BY s.rank""",
        [sel.id],
    ).fetchall()]


def _on_a_line(m: Master, frames: Run) -> Run:
    """Frame i of each camera sits at distance i along one axis (B shifted far away)."""
    return _embedding(m, frames, {(c, i): [i + (100 if c == "B" else 0), 0] for _, i, c in _keys(m, frames)})


def test_random_takes_cameras_in_turns_and_needs_no_vectors(m: Master, frames: Run) -> None:
    sel = curate.select(m, frames, None, method="random", n_max=28, seed=3)
    picks = _picks(m, sel)
    turns = [c for c, _ in picks[:24]]
    assert turns == [turns[0], turns[1]] * 12 and set(turns[:2]) == {"A", "B"}  # B's 12 run out, A's last 4 follow
    assert sorted(picks) == sorted((c, i) for _, i, c in _keys(m, frames))
    assert sel.config == {"method": "random", "n_max": 28, "seed": 3, "scope": "stream", "stream_order": "seeded",
                          "stream": "camera"}
    assert sel.inputs == [frames.id]
    assert _picks(m, curate.select(m, frames, None, method="random", n_max=28, seed=3)) == picks
    assert _picks(m, curate.select(m, frames, None, method="random", n_max=28, seed=4)) != picks


def test_random_refuses_vectors_and_the_others_need_them(m: Master, frames: Run) -> None:
    with pytest.raises(ValueError, match="emb=None"):
        curate.select(m, frames, _on_a_line(m, frames), method="random", n_max=5, seed=0)
    with pytest.raises(TypeError, match="needs an embedding run"):
        curate.select(m, frames, None, method="kcenter", n_max=5, seed=0)


def test_select_reads_only_pool_frames(m: Master, workspace: Path) -> None:
    folder = workspace / "media" / "val_clip"
    folder.mkdir()
    make_clip(folder / "V.mkv", CFR_STARTS_MS[:6], rate=10)
    val = core.sample(m, core.ingest(m, folder, split="val", describe=lambda _: {
        "site": "gym", "camera": "A", "started_at": datetime(2018, 3, 7, 11, 0)}), fps=10)
    with pytest.raises(ValueError, match="selection reads only pool frames"):
        curate.select(m, val, None, method="random", n_max=3, seed=0)


def test_kcenter_picks_the_farthest_frame_each_time_per_camera_in_turns(m: Master, frames: Run) -> None:
    sel = curate.select(m, frames, _on_a_line(m, frames), method="kcenter", n_max=20, seed=0)
    picks = _picks(m, sel)
    assert {c for c, _ in picks[0:2]} == {c for c, _ in picks[2:4]} == {"A", "B"}  # cameras take turns
    for cam, last in (("A", 15), ("B", 11)):
        order = [i for c, i in picks if c == cam]
        for k in range(1, len(order)):  # each pick is a farthest frame from the earlier ones
            dist = {i: min(abs(i - p) for p in order[:k]) for i in range(last + 1) if i not in order[:k]}
            assert dist[order[k]] == max(dist.values())
    assert len(set(picks)) == len(picks) == 20


def test_kcenter_never_repeats_a_frame_among_identical_vectors(m: Master, frames: Run) -> None:
    emb = _embedding(m, frames, {(c, i): [1.0, 1.0] for _, i, c in _keys(m, frames)})
    picks = _picks(m, curate.select(m, frames, emb, method="kcenter", n_max=28, seed=1))
    assert len(set(picks)) == 28


def test_kmeans_stratified_takes_one_frame_per_cluster_first(m: Master, frames: Run) -> None:
    """Four tight blobs per camera: the first round holds one frame of each blob."""
    blob = {i: i // 4 for i in range(16)}
    emb = _embedding(m, frames, {(c, i): [10 * blob[i] + 0.01 * i, 0] for _, i, c in _keys(m, frames)})
    sel = curate.select(m, frames, emb, method="kmeans_stratified", n_max=28, seed=2, clusters=4)
    picks = _picks(m, sel)
    first_round = picks[:8]  # 4 clusters per camera, cameras in turns
    assert sorted(blob[i] for c, i in first_round if c == "A") == [0, 1, 2, 3]
    # B has 12 frames, so only 3 blobs: one of its 4 clusters is half a blob.
    assert {blob[i] for c, i in first_round if c == "B"} == {0, 1, 2}
    assert len(set(picks)) == 28 and sel.config["clusters"] == 4


def test_a_cameras_days_take_no_turns(m: Master, workspace: Path) -> None:
    """Camera A on two days and camera B on one: the turns are A, B, A, B, ... (per camera), not
    A's first day, A's second day, B (audit 2026-12-07 §2.3)."""
    folder = workspace / "media" / "days"
    folder.mkdir()
    for name in ("A1", "A2", "B1"):
        make_clip(folder / f"{name}.mkv", CFR_STARTS_MS[:6], rate=10)

    def describe(path: Path) -> dict:
        return {"site": "gym", "camera": path.stem[0], "started_at": datetime(2018, 3, 6 + int(path.stem[1]), 10, 0)}

    frames = core.sample(m, core.ingest(m, folder, split="pool", describe=describe), fps=10)
    turns = [c for c, _ in _picks(m, curate.select(m, frames, None, method="random", n_max=18, seed=0))]
    assert turns[:12] == [turns[0], turns[1]] * 6 and set(turns[:2]) == {"A", "B"}  # B's 6 run out, A's other 6 follow
    assert turns[12:] == ["A"] * 6


def test_streams_take_turns_in_an_order_the_seed_shuffles(m: Master, frames: Run) -> None:
    firsts = {_picks(m, curate.select(m, frames, None, method="random", n_max=2, seed=s))[0][0] for s in range(12)}
    assert firsts == {"A", "B"}  # name order would always start with A


def test_pool_scope_ranks_all_frames_as_one(m: Master, frames: Run) -> None:
    """Pool scope: kcenter's farthest-point order over both cameras, no turns. B sits 100 away,
    so the second pick is B's far end or A's, wherever the first was; then the farthest again."""
    sel = curate.select(m, frames, _on_a_line(m, frames), method="kcenter", n_max=6, seed=0, scope="pool")
    picks = _picks(m, sel)
    pos = {(c, i): i + (100 if c == "B" else 0) for c, i in picks}
    for k in range(1, len(picks)):
        everything = {(c, i): i + (100 if c == "B" else 0) for _, i, c in _keys(m, frames)}
        dist = {f: min(abs(v - pos[p]) for p in picks[:k]) for f, v in everything.items() if f not in picks[:k]}
        assert dist[picks[k]] == max(dist.values())
    assert sel.config["scope"] == "pool" and "stream_order" not in sel.config
    blob = {i: i // 4 for i in range(16)}
    emb = _embedding(m, frames, {(c, i): [10 * blob[i] + 0.01 * i + (1000 if c == "B" else 0), 0]
                                 for _, i, c in _keys(m, frames)})
    sel = curate.select(m, frames, emb, method="kmeans_stratified", n_max=7, seed=2, clusters=7, scope="pool")
    groups = {(c, blob[i]) for c, i in _picks(m, sel)}
    assert len(groups) == 7  # A's 4 blobs and B's 3, one frame each


def test_the_same_seed_picks_the_same_frames(m: Master, frames: Run) -> None:
    emb = _on_a_line(m, frames)
    for method, extra in (("kcenter", {}), ("kmeans_stratified", {"clusters": 3})):
        a = curate.select(m, frames, emb, method=method, n_max=12, seed=5, **extra)
        b = curate.select(m, frames, emb, method=method, n_max=12, seed=5, **extra)
        assert _picks(m, a) == _picks(m, b)


@pytest.mark.parametrize(
    ("kwargs", "error"),
    [
        ({"method": "coreset"}, "method must be"),
        ({"method": "kcenter", "clusters": 4}, "only for kmeans_stratified"),
        ({"method": "kmeans_stratified"}, "needs clusters"),
        ({"method": "random", "n_max": 29}, "n_max must be between"),
        ({"method": "random", "seed": True}, "seed must be"),
        ({"method": "random", "scope": "camera"}, "scope must be"),
    ],
)
def test_select_checks_arguments(m: Master, frames: Run, kwargs: dict, error: str) -> None:
    emb = None if kwargs["method"] == "random" else _on_a_line(m, frames)
    with pytest.raises(ValueError, match=error):
        curate.select(m, frames, emb, **{"n_max": 5, "seed": 0, **kwargs})


def _box_embedding(m: Master, frames: Run, boxes: dict[tuple[str, int], list[list[float]]]) -> Run:
    """A stand-in for dinov3.embed_boxes: the given vectors, one per box, for each (camera, frame_idx)."""
    keys = [(mid, i, c) for mid, i, c in _keys(m, frames) if (c, i) in boxes]
    rows = [(mid, i, b, v) for mid, i, c in keys for b, v in enumerate(boxes[(c, i)])]
    with m.writer(step="dinov3.embed_boxes", config={}, inputs=[frames.id]) as w:
        np.save(w.tmp_dir / "embeddings.npy", np.array([v for *_, v in rows], np.float16))
        w.write("embeddings", pa.table({
            "row": pa.array(range(len(rows)), pa.int64()),
            "media_id": [r[0] for r in rows],
            "frame_idx": pa.array([r[1] for r in rows], pa.int64()),
            "instance_idx": pa.array([r[2] for r in rows], pa.int64()),
            "kind": ["box_pooled"] * len(rows),
        }))
    return m.run(w.run_id)


def test_box_vectors_rank_boxes_and_place_a_frame_at_its_first_box(m: Master, frames: Run) -> None:
    """Every frame holds a box near the others; A's frame 0 also holds a far box at +1000, B's frame 0 one at
    -1000. Per box, kcenter reaches both far boxes within its first three picks, whatever box it starts from."""
    boxes = {(c, i): [[float(i), 0.0]] for _, i, c in _keys(m, frames)}
    boxes[("A", 0)].append([1000.0, 0.0])
    boxes[("B", 0)].append([-1000.0, 0.0])
    emb = _box_embedding(m, frames, boxes)
    for seed in range(5):
        sel = curate.select(m, frames, emb, method="kcenter", n_max=28, seed=seed, kind="box_pooled", scope="pool")
        picks = _picks(m, sel)
        assert len(picks) == len(set(picks)) == 28  # each frame once, though 30 boxes
        assert {("A", 0), ("B", 0)} <= set(picks[:3])
    assert sel.config["kind"] == "box_pooled"
    full = curate.select(m, frames, emb, method="kcenter", n_max=28, seed=0, kind="box_pooled", scope="pool")
    short = curate.select(m, frames, emb, method="kcenter", n_max=5, seed=0, kind="box_pooled", scope="pool")
    assert _picks(m, short) == _picks(m, full)[:5]  # the budget counts frames, not boxes


def test_box_vectors_keep_streams_in_turns(m: Master, frames: Run) -> None:
    """Audit 2026-12-04 §2.2: camera A's frame 0 holds 4 far-apart boxes. Frames are de-duplicated inside each
    camera before the cameras take turns, so A's extra boxes on frame 0 don't cost A its turns."""
    boxes = {(c, i): [[float(i), 0.0]] for _, i, c in _keys(m, frames)}
    boxes[("A", 0)] += [[1000.0, 0.0], [-1000.0, 0.0], [0.0, 1000.0]]
    emb = _box_embedding(m, frames, boxes)
    for method, kw in (("kcenter", {}), ("random", {}), ("kmeans_stratified", {"clusters": 3})):
        for seed in range(3):
            if method == "random":
                sel = curate.select(m, frames, None, method="random", n_max=6, seed=seed, scope="stream")
            else:
                sel = curate.select(m, frames, emb, method=method, n_max=6, seed=seed, kind="box_pooled", scope="stream", **kw)
            cams = [c for c, _ in _picks(m, sel)]
            assert sorted(cams) == ["A"] * 3 + ["B"] * 3, (method, seed, cams)
            assert len(set(_picks(m, sel))) == 6


def test_box_vectors_refuse_a_frame_without_a_box(m: Master, frames: Run) -> None:
    boxes = {(c, i): [[float(i), 0.0]] for _, i, c in _keys(m, frames) if (c, i) != ("B", 3)}
    emb = _box_embedding(m, frames, boxes)
    with pytest.raises(ValueError, match="no 'box_pooled' vector for 1 frames"):
        curate.select(m, frames, emb, method="kmeans_stratified", n_max=10, seed=0, clusters=3, kind="box_pooled",
                      scope="pool")
