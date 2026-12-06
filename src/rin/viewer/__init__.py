"""viewer: frames and boxes shown in FiftyOne, a throwaway copy (D-16), where a person also draws boxes.

The caller (this file) runs in the core environment; job.py runs in this folder's own
environment (FiftyOne and its database) and imports nothing from Rin. Nothing here writes a
run: a view is a copy for looking, never data. What a person draws comes back into the store
through `human.annotate`.

    viewer.show(m, frames, name="check", draw="checked", start_from=sam, start_above=0.5,
                labels=[sam], label_scores=(0.3, 0.5), tags={"flagged": human.suspects(m, frames, sam)},
                clip_seconds=2)
    #   then, in a terminal:  uv run --project src/rin/viewer fiftyone app launch check
    #   draw, and tag each frame "done" once every object on it has a box
    human.annotate(m, frames, view="check", field="checked", who="nic")
"""

from __future__ import annotations

import json
import re
import tempfile
from pathlib import Path
from typing import Any

from rin.master import Master
from rin.run import Run
from rin.servants.frame_cache import cache_clips, cached_frames
from rin.servants.launch import run_job

JOB_DIR = Path(__file__).resolve().parent
NAME = re.compile(r"^[A-Za-z0-9_-]+$")


def show(
    m: Master,
    frames: Run,
    *,
    name: str,
    labels: list[Run] | tuple[Run, ...] = (),
    label_scores: tuple[float, float] | None = None,
    draw: str | None = None,
    start_from: Run | None = None,
    start_above: float = 0.5,
    start_where: str | None = None,
    classes: list[str] | tuple[str, ...] = ("person",),
    marks: dict[str, list[dict[str, Any]]] | None = None,
    lines: dict[str, list[dict[str, Any]]] | None = None,
    tags: dict[str, list[dict[str, Any]]] | None = None,
    clip_seconds: float | None = None,
    replace: bool = False,
) -> None:
    """Build FiftyOne dataset `name` from a frame set, ordered by `rank` when it has one.

    labels:       runs whose boxes on these frames are shown, read-only, one field per run
                  (named `run_<step>_<4 chars>`).
    label_scores: (low, high): of those, only boxes scoring above low and up to high, e.g.
                  (0.3, 0.5) for a hint layer of the boxes a gate leaves out, named
                  `hints_<servant>_<4 chars>_<low>_to_<high>`. Boxes without a score are
                  always shown.
    draw:         the name of a field to draw boxes into, with `classes` to pick from;
                  None to only look.
    start_from:   a run whose boxes scoring above `start_above` (and any without a score) are
                  copied into `draw` to start from (D-33): the person deletes, fixes, adds.
    start_where:  only those of start_from's boxes passing this SQL condition on the instances
                  columns plus `w_px` and `h_px` (the box in pixels), e.g.
                  "class = 'forklift' AND h_px >= 32" to start from one class of a dataset's
                  labels (D-42). Kept in the view's info, so `human.annotate` records it.
    marks:        named read-only layers of boxes that aren't a run, e.g. {"suspects":
                  human.suspects(...)}: each box {media_id, frame_idx, x0, y0, x1, y1, reason},
                  shown in field `marks_<name>` with its reason as the label.
    lines:        named read-only layers of open lines, e.g. {"paths": ...} for where tracks went:
                  each {media_id, frame_idx, points: [[x, y], ...] in [0, 1], label}, shown in
                  field `lines_<name>`; lines with the same label share a colour.
    tags:         frame tags to filter on, e.g. {"flagged": human.suspects(...)}: each item
                  names a frame (media_id, frame_idx); no layer is added.
    clip_seconds: a clip of the media from this many seconds before each frame to as many after
                  (`cache_clips`), shown beside it: each frame becomes a group of two slices,
                  "frame" (the still, where the person draws) and "clip". None: stills only.
    replace:      rebuild `name` if it exists. Refused by default: it may hold unsaved work.

    Each frame carries `rin_rank` (its place in this order, to sort on), `rin_source` (the media's
    folder and file name) and `rin_seconds` (its time in the media), so a person can find it.
    The dataset remembers the frame set and what it started from; `human.annotate` records them.
    """
    if not isinstance(name, str) or not NAME.match(name):
        raise ValueError(f"name must be letters, digits, '-' or '_', got {name!r}")
    if draw is not None and (not isinstance(draw, str) or not NAME.match(draw) or draw.startswith(("run_", "hints_", "marks_"))):
        raise ValueError(
            f"draw must be a field name (letters, digits, '-', '_', not 'run_...', 'hints_...' or 'marks_...'), got {draw!r}"
        )
    classes = list(classes)
    if draw is not None and (not classes or not all(isinstance(c, str) and c for c in classes)):
        raise ValueError(f"classes must be non-empty class names, got {classes!r}")
    if label_scores is not None and not (
        len(label_scores) == 2 and all(isinstance(s, (int, float)) and not isinstance(s, bool) for s in label_scores)
        and 0 <= label_scores[0] < label_scores[1] <= 1
    ):
        raise ValueError(f"label_scores must be (low, high) with 0 <= low < high <= 1, got {label_scores!r}")
    if start_where is not None and (start_from is None or not isinstance(start_where, str) or not start_where.strip()):
        raise ValueError("start_where needs start_from, and is an SQL condition, e.g. \"class = 'forklift' AND h_px >= 32\"")
    if start_from is not None and draw is None:
        raise ValueError("start_from needs a draw field to copy the boxes into")
    if not isinstance(start_above, (int, float)) or isinstance(start_above, bool) or not 0 <= start_above < 1:
        raise ValueError(f"start_above must be in [0, 1), got {start_above!r}")
    for run in [*labels, *([start_from] if start_from is not None else [])]:
        if "instances" not in run.tables:
            raise TypeError(f"labels and start_from must be runs with boxes; {run.id} wrote {run.tables}")
    if "frame_sets" not in frames.tables:
        raise TypeError(f"show needs a frame set; {frames.id} wrote {frames.tables}")
    marks = dict(marks or {})
    for mark_name, boxes in marks.items():
        if not isinstance(mark_name, str) or not NAME.match(mark_name):
            raise ValueError(f"marks names must be letters, digits, '-' or '_', got {mark_name!r}")
        if not all(isinstance(b, dict) and {"media_id", "frame_idx", "x0", "y0", "x1", "y1", "reason"} <= b.keys() for b in boxes):
            raise ValueError(f"marks[{mark_name!r}] must be boxes with media_id, frame_idx, x0, y0, x1, y1, reason")
    lines = dict(lines or {})
    for line_name, items in lines.items():
        if not isinstance(line_name, str) or not NAME.match(line_name):
            raise ValueError(f"lines names must be letters, digits, '-' or '_', got {line_name!r}")
        if not all(isinstance(i, dict) and {"media_id", "frame_idx", "points", "label"} <= i.keys()
                   and len(i["points"]) >= 2 for i in items):
            raise ValueError(f"lines[{line_name!r}] must be lines with media_id, frame_idx, label and 2+ points")
    if clip_seconds is not None and draw is None:
        raise ValueError("clip_seconds needs a draw field: a view with clips is for checking")
    tags = dict(tags or {})
    for tag, items in tags.items():
        if not isinstance(tag, str) or not NAME.match(tag) or tag == "done":
            raise ValueError(f"tags must be letters, digits, '-' or '_' and not 'done', got {tag!r}")
        if not all(isinstance(i, dict) and {"media_id", "frame_idx"} <= i.keys() for i in items):
            raise ValueError(f"tags[{tag!r}] must name frames by media_id and frame_idx")

    order = {
        (media_id, idx): k for k, (media_id, idx) in enumerate(m.sql(
            "SELECT media_id, frame_idx FROM frame_sets WHERE run_id = ? ORDER BY rank NULLS LAST, media_id, frame_idx",
            [frames.id],
        ).fetchall())
    }
    sizes = dict((mid, (w, h)) for mid, w, h in m.sql("SELECT media_id, width, height FROM media").fetchall())
    # What a person needs to find a frame in the App: where it is from (the file's folder and
    # name) and when in it (seconds).
    where = {(mid, idx): ("/".join(Path(path).parts[-2:]), pts) for mid, idx, path, pts in m.sql(
        """SELECT s.media_id, s.frame_idx, d.path, f.pts FROM frame_sets s JOIN media d USING (media_id)
           JOIN frames f USING (media_id, frame_idx) WHERE s.run_id = ?""", [frames.id]).fetchall()}
    if label_scores is None:
        fields = {run.id: f"run_{run.step.replace('.', '_')}_{run.id[-4:]}" for run in labels}
    else:  # a hint layer says what it is: whose boxes, which scores
        band = "_to_".join(str(s).replace(".", "_") for s in label_scores)
        fields = {run.id: f"hints_{run.step.split('.')[0]}_{run.id[-4:]}_{band}" for run in labels}
    if len(set(fields.values())) != len(fields):
        raise ValueError(f"Two label runs would share a field name: {fields}")
    low, high = label_scores if label_scores is not None else (None, None)
    layers = {key: {f: [] for f in fields.values()} for key in order}
    for run in labels:
        for key, box in _boxes(m, run, frames, above=low, up_to=high):
            layers[key][fields[run.id]].append(box)
    for mark_name, boxes in marks.items():
        field = f"marks_{mark_name}"
        for key in layers:
            layers[key][field] = []
        for b in boxes:
            key = (b["media_id"], b["frame_idx"])
            if key not in layers:
                raise ValueError(f"marks[{mark_name!r}] has a box on {key}, which isn't in {frames.id}")
            layers[key][field].append(
                {"class": b["reason"], "score": None, "xywh": [b["x0"], b["y0"], b["x1"] - b["x0"], b["y1"] - b["y0"]]}
            )
    paths: dict[tuple[str, int], dict[str, list[dict[str, Any]]]] = {key: {f"lines_{n}": [] for n in lines} for key in order}
    for line_name, items in lines.items():
        for i in items:
            key = (i["media_id"], i["frame_idx"])
            if key not in paths:
                raise ValueError(f"lines[{line_name!r}] has a line on {key}, which isn't in {frames.id}")
            paths[key][f"lines_{line_name}"].append({"label": i["label"], "points": [list(map(float, p)) for p in i["points"]]})
    frame_tags: dict[tuple[str, int], list[str]] = {key: [] for key in order}
    for tag, items in tags.items():
        for key in sorted({(i["media_id"], i["frame_idx"]) for i in items}):
            if key not in frame_tags:
                raise ValueError(f"tags[{tag!r}] names {key}, which isn't in {frames.id}")
            frame_tags[key].append(tag)
    start: dict[tuple[str, int], list[dict[str, Any]]] = {key: [] for key in order}
    if start_from is not None:
        for key, box in _boxes(m, start_from, frames, above=start_above, up_to=None, where=start_where):
            start[key].append(box)

    images = sorted(cached_frames(m, frames), key=lambda t: order[(t[0], t[1])])
    clips = {} if clip_seconds is None else {(mid, i): str(p) for mid, i, p in cache_clips(m, list(order), clip_seconds)}
    clip_meta: dict[tuple[str, int], dict[str, float]] = {}
    if clip_seconds is not None:  # what the App needs to play a clip: its rate and length, from the store
        for mid, idx, n, rate in m.sql("""
                SELECT s.media_id, s.frame_idx, count(*), any_value(r.rate)
                FROM frame_sets s JOIN frames c USING (media_id, frame_idx)
                JOIN frames f ON f.media_id = s.media_id AND abs(f.pts - c.pts) <= ?
                JOIN (SELECT media_id, (count(*) - 1) / (max(pts) - min(pts)) AS rate FROM frames GROUP BY media_id) r
                  ON r.media_id = s.media_id
                WHERE s.run_id = ? GROUP BY s.media_id, s.frame_idx""", [clip_seconds, frames.id]).fetchall():
            clip_meta[(mid, idx)] = {"frames": n, "rate": rate}
    spec = {
        "command": "load", "name": name, "replace": replace, "draw_field": draw, "classes": classes,
        "label_fields": sorted([*fields.values(), *(f"marks_{n}" for n in marks), *(f"lines_{n}" for n in lines)]),
        "info": {
            "frames": frames.id, "labels": [run.id for run in labels], "label_scores": label_scores,
            "start_from": start_from.id if start_from is not None else None,
            "start_above": start_above if start_from is not None else None,
            "start_where": start_where, "clip_seconds": clip_seconds,
        },
        "frames": [
            {"path": str(path), "media_id": media_id, "frame_idx": idx, "rank": order[(media_id, idx)],
             "source": where[(media_id, idx)][0], "seconds": round(where[(media_id, idx)][1], 2),
             "width": sizes[media_id][0], "height": sizes[media_id][1],
             "labels": layers[(media_id, idx)], "start": start[(media_id, idx)],
             "lines": paths[(media_id, idx)], "tags": frame_tags[(media_id, idx)],
             "clip": clips.get((media_id, idx)), "clip_meta": clip_meta.get((media_id, idx))}
            for media_id, idx, path in images
        ],
    }
    with tempfile.TemporaryDirectory() as tmp:
        spec_file = Path(tmp) / "spec.json"
        spec_file.write_text(json.dumps(spec))
        run_job(JOB_DIR, spec_file)
    print(f"Open it:  uv run --project src/rin/viewer fiftyone app launch {name}")


def _boxes(
    m: Master, run: Run, frames: Run, *, above: float | None, up_to: float | None, where: str | None = None
) -> list[tuple[tuple[str, int], dict[str, Any]]]:
    """A run's boxes on the frames of a frame set, as ((media_id, frame_idx), box). With a band,
    only boxes scoring above `above` and up to `up_to`; boxes without a score always. With
    `where`, only boxes passing that SQL condition (instances columns, plus w_px and h_px)."""
    rows = m.sql(
        f"""SELECT media_id, frame_idx, class, score, x0, y0, x1, y1 FROM (
              SELECT i.*, (i.x1 - i.x0) * d.width AS w_px, (i.y1 - i.y0) * d.height AS h_px
              FROM instances i JOIN frame_sets s USING (media_id, frame_idx) JOIN media d USING (media_id)
              WHERE i.run_id = ? AND s.run_id = ?
                AND (i.score IS NULL OR ((? IS NULL OR i.score > ?) AND (? IS NULL OR i.score <= ?))))
            WHERE ({where or "TRUE"})
            ORDER BY instance_idx""",
        [run.id, frames.id, above, above, up_to, up_to],
    ).fetchall()
    return [
        ((media_id, idx), {"class": cls, "score": score, "xywh": [x0, y0, x1 - x0, y1 - y0]})
        for media_id, idx, cls, score, x0, y0, x1, y1 in rows
    ]


def drawn_boxes(name: str, field: str, out_dir: Path) -> dict[str, Any]:
    """What a person drew in `field` of FiftyOne dataset `name`: {"frames": [{media_id,
    frame_idx, tags, boxes: [{class, xywh}], modified_at}], "info": what `show` built it from,
    "fiftyone": version}. Boxes are [0, 1], x y w h. `modified_at` (ISO time, UTC) is the frame's
    last change, a box or a tag: the gaps between frames tagged done in turn are the check's pace."""
    spec_file = out_dir / "dump_spec.json"
    out = out_dir / "drawn.json"
    spec_file.write_text(json.dumps({"command": "dump", "name": name, "field": field, "out": str(out)}))
    run_job(JOB_DIR, spec_file)
    result = json.loads(out.read_text())
    spec_file.unlink()
    out.unlink()
    return result
