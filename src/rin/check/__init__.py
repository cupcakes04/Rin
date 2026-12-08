"""check: a person checks boxes on frames in Rin's own page (D-16), one key per box and one per frame.

    task = check.prepare(m, frames, name="test", start_from=sam, start_above=0.5, clip_seconds=2)
    #   then, in a terminal:  uv run python -m rin.check serve test      (http://localhost:8765)
    #   answer every open box, approve each frame (Space, or D on a clear frame)
    human.annotate(m, frames, check="test", who="nic")

`prepare` writes what the page shows into `store/checks/<name>/task.json`; the page saves every answer at
once, with its time, into `answers.json` beside it (the gaps between approvals are the pace). Nothing
here writes a run: the answers are a person's work in progress, and `human.annotate` files the approved
frames as one. The page reads only those two files and the frame and clip caches; a cached frame or
clip deleted while a check is open is cut again when the page asks for it.

The page: the frame (zoom with the wheel, pan with the middle button), a clip around it when asked for,
and the boxes. A box is open (yellow: to answer), one of `classes`, the ignore class (`crowd_class`,
D-34) or "not this" (removed when saved). Right-click cycles a box's class; left-click selects it to
move or resize; drag on empty space draws a missed one. An open box at least INSIDE_CROWD inside an
ignore box is answered by it and dropped on approval. A frame is approved once no box is open.
"""

from __future__ import annotations

import json
import math
import mimetypes
import os
import re
import shutil
import threading
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from rin.master import Master
from rin.run import Run
from rin.servants.frame_cache import cache_clips, cache_frames, cached_frames
from rin.store import write_durably

NAME = re.compile(r"^[A-Za-z0-9_-]+$")
OPEN = "open"            # a box nobody has answered yet
INSIDE_CROWD = 0.5       # an open box with this share of its area inside an ignore box is answered by it
PAGE = Path(__file__).resolve().parent / "page.html"

__all__ = ["INSIDE_CROWD", "OPEN", "archive_answers", "load", "prepare", "serve"]


def prepare(
    m: Master,
    frames: Run,
    *,
    name: str,
    classes: list[str] | tuple[str, ...] = ("person",),
    crowd_class: str | None = "crowd",
    start_from: Run | None = None,
    start_above: float = 0.5,
    start_where: str | None = None,
    start_open: bool = True,
    marks: list[dict[str, Any]] | None = None,
    lines: list[dict[str, Any]] | None = None,
    clip_seconds: float | None = None,
    replace: bool = False,
) -> Path:
    """Write check `name` for a frame set, in `rank` order when it has one; returns its folder.

    classes:      what a box can be, in key order (1, 2, ...); the first is what a drawn box starts as.
    crowd_class:  the ignore class (D-34): "crowd" for people who can't be told apart, "unsure" for
                  M5's forklifts; None for none.
    start_from:   a run whose boxes scoring at least `start_above` (and any without a score) the frames
                  start with (D-33), only those passing `start_where` when given (SQL on the instances
                  columns plus `w_px`, `h_px`, e.g. "class = 'forklift' AND h_px >= 32").
    start_open:   True: every starting box is open, so the person answers each (D-55: a judge routes,
                  the person decides). False: they start as their own class (which must be one of
                  `classes` or `crowd_class`), and the person fixes what is wrong.
    marks:        boxes worth a second look that aren't a run (e.g. `human.suspects`), drawn thin
                  with their reason: {media_id, frame_idx, x0, y0, x1, y1, reason}.
    lines:        open lines drawn on a frame, e.g. where tracks went: {media_id, frame_idx, label,
                  points: [[x, y], ...] in [0, 1]}; lines with the same label share a colour.
    clip_seconds: a clip of the media from this many seconds before each frame to as many after
                  (`cache_clips`), shown beside it. None: stills only.
    replace:      write `name` again. Refused while it holds answers: they are a person's work.
    """
    if not isinstance(name, str) or not NAME.match(name):
        raise ValueError(f"name must be letters, digits, '-' or '_', got {name!r}")
    classes = list(classes)
    if not classes or not all(isinstance(c, str) and c.strip() and c != OPEN for c in classes) or len(set(classes)) < len(classes):
        raise ValueError(f"classes must be distinct non-empty class names (not {OPEN!r}), got {classes!r}")
    if crowd_class is not None and (not isinstance(crowd_class, str) or not crowd_class.strip() or crowd_class in classes + [OPEN]):
        raise ValueError(f"crowd_class must be a class name not in classes, or None, got {crowd_class!r}")
    if "frame_sets" not in frames.tables:
        raise TypeError(f"A check needs a frame set; {frames.id} wrote {frames.tables}")
    if start_from is not None and "instances" not in start_from.tables:
        raise TypeError(f"start_from must be a run with boxes; {start_from.id} wrote {start_from.tables}")
    if start_where is not None and (start_from is None or not isinstance(start_where, str) or not start_where.strip()):
        raise ValueError("start_where needs start_from, and is an SQL condition, e.g. \"class = 'forklift' AND h_px >= 32\"")
    if not isinstance(start_above, (int, float)) or isinstance(start_above, bool) or not 0 <= start_above < 1:
        raise ValueError(f"start_above must be in [0, 1), got {start_above!r}")
    if clip_seconds is not None and (not isinstance(clip_seconds, (int, float)) or isinstance(clip_seconds, bool)
                                     or not 0 < clip_seconds <= 30):
        raise ValueError(f"clip_seconds must be in (0, 30] or None, got {clip_seconds!r}")
    marks, lines = list(marks or []), list(lines or [])
    if not all(isinstance(b, dict) and {"media_id", "frame_idx", "x0", "y0", "x1", "y1", "reason"} <= b.keys() for b in marks):
        raise ValueError("marks must be boxes with media_id, frame_idx, x0, y0, x1, y1, reason")
    if not all(isinstance(i, dict) and {"media_id", "frame_idx", "points", "label"} <= i.keys() and len(i["points"]) >= 2
               for i in lines):
        raise ValueError("lines must be lines with media_id, frame_idx, label and 2+ points")
    folder = m.layout.checks / name
    if (folder / "task.json").exists():
        if not replace:
            raise FileExistsError(f"Check {name!r} exists; replace=True writes it again")
        if (folder / "answers.json").exists():
            raise FileExistsError(f"Check {name!r} holds answers, a person's work: file them, or move them away on purpose")

    order = [(mid, int(idx)) for mid, idx in m.sql(
        "SELECT media_id, frame_idx FROM frame_sets WHERE run_id = ? ORDER BY rank NULLS LAST, media_id, frame_idx",
        [frames.id]).fetchall()]
    rank = {key: k for k, key in enumerate(order)}
    facts = {(mid, idx): (path, pts, w, h) for mid, idx, path, pts, w, h in m.sql(
        """SELECT s.media_id, s.frame_idx, d.path, f.pts, d.width, d.height
           FROM frame_sets s JOIN media d USING (media_id) JOIN frames f USING (media_id, frame_idx)
           WHERE s.run_id = ?""", [frames.id]).fetchall()}
    items = [{"rank": k, "media_id": mid, "frame_idx": idx, "source": "/".join(Path(facts[(mid, idx)][0]).parts[-2:]),
              "seconds": round(facts[(mid, idx)][1], 2), "width": facts[(mid, idx)][2], "height": facts[(mid, idx)][3],
              "boxes": [], "marks": [], "lines": []}
             for k, (mid, idx) in enumerate(order)]

    def item(key: tuple[str, int], what: str) -> dict[str, Any]:
        if key not in rank:
            raise ValueError(f"{what} has a box or line on {key}, which isn't in {frames.id}")
        return items[rank[key]]

    if start_from is not None:
        answerable = set(classes) | ({crowd_class} if crowd_class else set())
        for key, cls, xywh in _boxes(m, start_from, frames, above=start_above, where=start_where):
            if not start_open and cls not in answerable:
                raise ValueError(f"{start_from.id} has class {cls!r}, which the check can't show as answered "
                                 f"(classes {sorted(answerable)}); start_open=True asks the person instead")
            item(key, "start_from")["boxes"].append({"class": OPEN if start_open else cls, "xywh": xywh})
    for b in marks:
        item((b["media_id"], int(b["frame_idx"])), "marks")["marks"].append(
            {"reason": str(b["reason"]), "xywh": [b["x0"], b["y0"], b["x1"] - b["x0"], b["y1"] - b["y0"]]})
    for line in lines:
        item((line["media_id"], int(line["frame_idx"])), "lines")["lines"].append(
            {"label": str(line["label"]), "points": [[float(x), float(y)] for x, y in line["points"]]})
    cached_frames(m, frames)  # the page finds them by (media_id, frame_idx) in the store's layout
    if clip_seconds is not None:
        cache_clips(m, order, clip_seconds)

    task = {"name": name, "frames": frames.id, "classes": classes, "crowd_class": crowd_class, "inside_crowd": INSIDE_CROWD,
            "start_from": start_from.id if start_from is not None else None,
            "start_above": start_above if start_from is not None else None, "start_where": start_where,
            "start_open": start_open if start_from is not None else None, "clip_seconds": clip_seconds, "items": items}
    folder.mkdir(parents=True, exist_ok=True)
    _write(folder / "task.json", task)
    opened = sum(b["class"] == OPEN for i in items for b in i["boxes"])
    print(f"Check {name!r}: {len(items)} frames, {opened} open boxes. Open it:  uv run python -m rin.check serve {name}")
    return folder


def load(m: Master, name: str) -> tuple[dict[str, Any], dict[str, Any]]:
    """A check's task and its answers so far: {rank (str): {boxes, saved_at, approved_at}}."""
    folder = m.layout.checks / name
    if not (folder / "task.json").exists():
        raise FileNotFoundError(f"No check {name!r} in {m.layout.checks}; write it with check.prepare")
    answers = folder / "answers.json"
    return json.loads((folder / "task.json").read_text()), (json.loads(answers.read_text()) if answers.exists() else {})


def serve(m: Master, name: str, *, port: int = 8765, host: str = "127.0.0.1") -> ThreadingHTTPServer:
    """The page for check `name`, until stopped. Returns the server unstarted: call `serve_forever()`
    (the command line does). Every answer is saved at once; an approval with an open box is refused."""
    task, _ = load(m, name)
    folder = m.layout.checks / name
    allowed = set(task["classes"]) | ({task["crowd_class"]} if task["crowd_class"] else set())
    saving = threading.Lock()  # the page's saves arrive on several threads: one load-change-write at a time
    recutting = threading.Lock()  # the store's DuckDB connection is not for two threads at once

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args: Any) -> None:  # quiet
            pass

        def _send(self, body: bytes, kind: str, code: int = 200, extra: dict[str, str] | None = None) -> None:
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            for k, v in (extra or {}).items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)

        def _file(self, path: Path) -> None:
            size = path.stat().st_size
            kind = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
            rng = re.fullmatch(r"bytes=(\d*)-(\d*)", self.headers.get("Range", "").strip())
            if rng and (rng.group(1) or rng.group(2)):  # a browser's video element asks for byte ranges
                if rng.group(1):
                    start = int(rng.group(1))
                    end = min(int(rng.group(2)), size - 1) if rng.group(2) else size - 1
                else:  # "bytes=-N": the last N bytes
                    start, end = max(size - int(rng.group(2)), 0), size - 1
                if start > end:
                    self._send(b"", kind, 416, {"Content-Range": f"bytes */{size}"})
                    return
                with path.open("rb") as f:
                    f.seek(start)
                    data = f.read(end - start + 1)
                self._send(data, kind, 206, {"Content-Range": f"bytes {start}-{end}/{size}", "Accept-Ranges": "bytes"})
            else:
                self._send(path.read_bytes(), kind, extra={"Accept-Ranges": "bytes"})

        def _cached(self, what: str, item: dict[str, Any]) -> Path:
            """The frame's JPEG or its clip, cut again if the cache lost it. The page asks for a frame's
            image, clip and byte ranges at once, and the store's one DuckDB connection mustn't be used
            by two threads together: the disk answers first, the store only on a miss, one at a time."""
            mid, idx = item["media_id"], int(item["frame_idx"])
            path = m.layout.frame_file(mid, idx) if what == "image" else m.layout.clip_file(mid, idx, task["clip_seconds"])
            if path.is_file() and path.stat().st_size > 0:
                return path
            with recutting:
                ((_, _, path),) = (cache_frames(m, [(mid, idx)]) if what == "image"
                                   else cache_clips(m, [(mid, idx)], task["clip_seconds"]))
            return path

        def do_GET(self) -> None:
            if self.path in ("/", "/index.html"):
                self._send(PAGE.read_bytes(), "text/html; charset=utf-8")
            elif self.path == "/data":
                _, answers = load(m, name)
                page = {k: v for k, v in task.items() if k != "items"}
                page["items"] = [{k: v for k, v in i.items() if k not in ("image", "clip")}  # (paths in older checks)
                                 | {"has_clip": task["clip_seconds"] is not None} for i in task["items"]]
                self._send(json.dumps({"task": page, "answers": answers}).encode(), "application/json")
            elif (hit := re.fullmatch(r"/(image|clip)/(\d+)", self.path)) and int(hit.group(2)) < len(task["items"]):
                if hit.group(1) == "clip" and task["clip_seconds"] is None:
                    self._send(b"this check has no clips", "text/plain", 404)
                else:
                    self._file(self._cached(hit.group(1), task["items"][int(hit.group(2))]))
            else:
                self._send(b"not found", "text/plain", 404)

        def do_POST(self) -> None:
            if self.path != "/save":
                self._send(b"not found", "text/plain", 404)
                return
            a = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            k = a.get("rank")
            if not isinstance(k, int) or not 0 <= k < len(task["items"]):
                self._send(b"refused: no such frame", "text/plain", 400)
                return
            boxes = a.get("boxes")
            bad = [b for b in boxes or [] if not isinstance(b, dict) or b.get("class") not in allowed | {OPEN}]
            if not isinstance(boxes, list) or bad:
                self._send(f"refused: boxes {bad} (classes are {sorted(allowed)} or {OPEN!r})".encode(), "text/plain", 400)
                return
            shapeless = [b for b in boxes if not _visible(b.get("xywh"))]
            if shapeless:
                self._send(f"refused: boxes {shapeless} have no area inside the frame".encode(), "text/plain", 400)
                return
            still_open = any(b["class"] == OPEN for b in boxes)
            if a.get("approve") and still_open:
                self._send(b"refused: open boxes left; answer each before approving", "text/plain", 400)
                return
            with saving:
                _, answers = load(m, name)
                now = datetime.now(timezone.utc).isoformat()
                # An open box back on an approved frame (an undo) opens the frame again.
                kept = None if still_open else answers.get(str(k), {}).get("approved_at")
                answers[str(k)] = {"boxes": [{"class": b["class"], "xywh": [float(v) for v in b["xywh"]]} for b in boxes],
                                   "saved_at": now, "approved_at": now if a.get("approve") else kept}
                _write(folder / "answers.json", answers)
            self._send(b"ok", "text/plain")

    return ThreadingHTTPServer((host, port), Handler)


def _write(path: Path, doc: dict[str, Any]) -> None:
    """Never half-written, even after a crash: a reader sees the old file or the new one."""
    write_durably(path, lambda p: p.write_text(json.dumps(doc, indent=1)))


def _visible(xywh: Any) -> bool:
    """Four finite numbers whose box, clipped to the frame, keeps some area (what human.annotate files)."""
    if not isinstance(xywh, list) or len(xywh) != 4 or not all(
            isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in xywh):
        return False
    x, y, w, h = xywh
    return min(x + w, 1.0) - max(x, 0.0) > 1e-6 and min(y + h, 1.0) - max(y, 0.0) > 1e-6


def _boxes(m: Master, run: Run, frames: Run, *, above: float, where: str | None) -> list[tuple[tuple[str, int], str, list[float]]]:
    """A run's boxes on a frame set's frames: those scoring at least `above` and those without a score,
    passing `where` (instances columns plus w_px, h_px) when given."""
    rows = m.sql(
        f"""SELECT media_id, frame_idx, class, x0, y0, x1, y1 FROM (
              SELECT i.*, (i.x1 - i.x0) * d.width AS w_px, (i.y1 - i.y0) * d.height AS h_px
              FROM instances i JOIN frame_sets s USING (media_id, frame_idx) JOIN media d USING (media_id)
              WHERE i.run_id = ? AND s.run_id = ? AND (i.score IS NULL OR i.score >= ?))
            WHERE ({where or "TRUE"})
            ORDER BY instance_idx""", [run.id, frames.id, above]).fetchall()
    return [((mid, int(idx)), cls, [x0, y0, x1 - x0, y1 - y0]) for mid, idx, cls, x0, y0, x1, y1 in rows]


def archive_answers(m: Master, name: str, into: Path) -> None:
    """Copy a check's answers (with their times: the pace) into a run's files, as the record of the check."""
    src = m.layout.checks / name / "answers.json"
    into.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, into / "check_answers.json")
    shutil.copyfile(m.layout.checks / name / "task.json", into / "check_task.json")
