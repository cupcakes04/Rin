"""M7 2c: a quick check page, one key per box and one per frame (the user, 2026-12-07: FiftyOne's
class picker cost three clicks per box). Open boxes start blank (D-55): no judge's answer is shown.

    uv run --project src/rin/viewer python dev/research/m7_test_set/quick.py export   # the open frames -> frames.json
    uv run python dev/research/m7_test_set/quick.py serve                             # http://localhost:8765
    uv run --project src/rin/viewer python dev/research/m7_test_set/quick.py apply    # answers -> m7_test_check, tagged done

Then settle.py and `check.py file`, as before. Every answer is saved at once, with the time, to
ANSWERS; the gaps between approvals are the pace. Serving reads only FRAMES and ANSWERS (no FiftyOne).
"""
import json
import mimetypes
import os
import re
import sys
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).parent
DIR = Path("workspace/research/m7_test_set/quick")
FRAMES, ANSWERS = DIR / "frames.json", DIR / "answers.json"
VIEW, FIELD = "m7_test_check", "checked"
CLASSES = {"person", "crowd", "unanswered"}
PORT = 8765


def export() -> None:
    import fiftyone as fo

    ds = fo.load_dataset(VIEW)
    frames = ds.select_group_slices("frame").sort_by("rin_rank")
    out = []
    for s in frames:
        open_ = any(d.label == "unanswered" for d in (s[FIELD].detections if s[FIELD] else []))
        if "done" in s.tags and not open_:
            continue
        clip = ds.get_group(s[ds.group_field].id)["clip"].filepath
        boxes = [{"class": d.label, "xywh": list(d.bounding_box)} for d in (s[FIELD].detections if s[FIELD] else [])]
        unknown = {b["class"] for b in boxes} - CLASSES
        if unknown:
            raise ValueError(f"rank {s['rin_rank']}: classes {unknown} the page doesn't know")
        paths = [p.points[0] for p in (s["lines_paths"].polylines if s["lines_paths"] else [])]
        out.append({"rank": s["rin_rank"], "media_id": s["rin_media_id"], "frame_idx": s["rin_frame_idx"],
                    "image": s.filepath, "clip": clip, "boxes": boxes, "paths": paths, "was_done": "done" in s.tags})
    DIR.mkdir(parents=True, exist_ok=True)
    if FRAMES.exists():
        raise FileExistsError(f"{FRAMES} exists: answers may refer to it. Move it away on purpose to export again")
    FRAMES.write_text(json.dumps(out))
    print(f"{len(out)} frames to check, ranks {out[0]['rank']}..{out[-1]['rank']} -> {FRAMES}")


def apply() -> None:
    import fiftyone as fo

    answers = json.loads(ANSWERS.read_text())
    approved = {int(r): a for r, a in answers.items() if a.get("approved_at")}
    ds = fo.load_dataset(VIEW).select_group_slices("frame")
    n = 0
    for s in ds.match(fo.ViewField("rin_rank").is_in(list(approved))).iter_samples(autosave=True):
        a = approved[s["rin_rank"]]
        if any(b["class"] not in ("person", "crowd") for b in a["boxes"]):
            raise ValueError(f"rank {s['rin_rank']} was approved with an open box: {a['boxes']}")
        s[FIELD] = fo.Detections(detections=[fo.Detection(label=b["class"], bounding_box=b["xywh"]) for b in a["boxes"]])
        s.tags = sorted(set(s.tags) | {"done", "quick_check"})
        n += 1
    print(f"{n} approved frames written to {VIEW}.{FIELD} and tagged done; ranks {sorted(approved)[:3]}..{sorted(approved)[-1]}")


class Handler(BaseHTTPRequestHandler):
    frames: list[dict] = []

    def log_message(self, *args) -> None:  # quiet
        pass

    def _send(self, body: bytes, kind: str, code: int = 200, extra: dict | None = None) -> None:
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def _file(self, path: str) -> None:
        data = Path(path).read_bytes()
        kind = mimetypes.guess_type(path)[0] or "application/octet-stream"
        rng = re.match(r"bytes=(\d*)-(\d*)", self.headers.get("Range", ""))
        if rng:  # a browser's video element asks for byte ranges
            start = int(rng.group(1) or 0)
            end = int(rng.group(2)) if rng.group(2) else len(data) - 1
            self._send(data[start:end + 1], kind, 206,
                       {"Content-Range": f"bytes {start}-{end}/{len(data)}", "Accept-Ranges": "bytes"})
        else:
            self._send(data, kind, extra={"Accept-Ranges": "bytes"})

    def do_GET(self) -> None:
        if self.path in ("/", "/index.html"):
            self._send((HERE / "quick.html").read_bytes(), "text/html; charset=utf-8")
        elif self.path == "/data":
            answers = json.loads(ANSWERS.read_text()) if ANSWERS.exists() else {}
            self._send(json.dumps({"frames": self.frames, "answers": answers}).encode(), "application/json")
        elif m := re.fullmatch(r"/(image|clip)/(\d+)", self.path):
            f = next((f for f in self.frames if f["rank"] == int(m.group(2))), None)
            if f is None:
                self._send(b"no such rank", "text/plain", 404)
            else:
                self._file(f[m.group(1)])
        else:
            self._send(b"not found", "text/plain", 404)

    def do_POST(self) -> None:
        if self.path != "/save":
            self._send(b"not found", "text/plain", 404)
            return
        a = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        rank = int(a["rank"])
        if rank not in {f["rank"] for f in self.frames}:
            self._send(b"no such rank", "text/plain", 400)
            return
        bad = [b for b in a["boxes"] if b["class"] not in CLASSES or len(b["xywh"]) != 4]
        if bad or (a.get("approve") and any(b["class"] == "unanswered" for b in a["boxes"])):
            self._send(f"refused: {bad or 'open boxes left'}".encode(), "text/plain", 400)
            return
        answers = json.loads(ANSWERS.read_text()) if ANSWERS.exists() else {}
        now = datetime.now(timezone.utc).isoformat()
        prev = answers.get(str(rank), {})
        answers[str(rank)] = {"boxes": a["boxes"], "saved_at": now,
                              "approved_at": now if a.get("approve") else prev.get("approved_at")}
        tmp = ANSWERS.with_suffix(".tmp")
        tmp.write_text(json.dumps(answers, indent=1))
        os.replace(tmp, ANSWERS)  # never half-written
        self._send(b"ok", "text/plain")


def serve() -> None:
    Handler.frames = json.loads(FRAMES.read_text())
    print(f"{len(Handler.frames)} frames; answers in {ANSWERS}; open http://localhost:{PORT}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()


if __name__ == "__main__":
    commands = {"export": export, "serve": serve, "apply": apply}
    if sys.argv[1:2] not in ([c] for c in commands) or len(sys.argv) != 2:
        raise SystemExit("usage: quick.py export | serve | apply")
    commands[sys.argv[1]]()
