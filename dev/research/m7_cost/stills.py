"""M7 step 3e: is a still appearance the chain drops a person? Crops for the person, and a page to answer.

    uv run python dev/research/m7_cost/stills.py crops   # draw 30 dropped still appearances -> workspace/research/m7_cost/stills/
    uv run python dev/research/m7_cost/stills.py serve   # http://localhost:8766: P person, X not a person, U can't tell

Still: the track's box centres never move farther apart than its median box height (table.py). The chain is
the one step 3's rule picks (CHAIN). Appearances by IoU linking (the finer one). Answers: stills/answers.json.
"""
import json
import random
import sys
from collections import defaultdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from cost import CANDIDATES, GATE, existing, m
from table import Reference, motion_cuts, runs

OUT = Path("workspace/research/m7_cost/stills")
CHAIN = (0.2, "motion_block >= q0.5")   # the rule's pick: rate, motion cut (dedupe 0.99 removes nothing on top)
N, SEED, LINK = 30, 0, "iou"
CROP_MIN, SCALE = 48, 3                 # px of context around a box at least; enlargement
PORT = 8766
FRAMES = Path("workspace/store/frames")  # the frame cache (SAM3 cached every reference frame)


def crops() -> None:
    r = runs()
    tracked = {name: m.run(existing("boxmot.track", [r["sam3"].id], **cfg)) for name, cfg in CANDIDATES.items()}
    ref = Reference(r, tracked)
    keep = ref.rate(CHAIN[0]) & motion_cuts(ref)[CHAIN[1]]
    per = defaultdict(list)
    for mid, fi, t, x0, y0, x1, y1, w, h, score in m.sql(
            """SELECT i.media_id, i.frame_idx, i.track_id, i.x0, i.y0, i.x1, i.y1, d.width, d.height, i.score
               FROM instances i JOIN media d USING (media_id)
               WHERE i.run_id = ? AND i.score >= ? AND i.track_id IS NOT NULL ORDER BY i.frame_idx""",
            [tracked[LINK].id, GATE]).fetchall():
        per[t].append((mid, fi, x0 * w, y0 * h, x1 * w, y1 * h, score))
    dropped = []
    for t, boxes in per.items():
        if len(boxes) < 2:
            continue
        c = np.array([((b[2] + b[4]) / 2, (b[3] + b[5]) / 2) for b in boxes])
        reach = float(np.max(np.linalg.norm(c[:, None] - c[None], axis=2)))
        if reach >= np.median([b[5] - b[3] for b in boxes]):
            continue  # moving
        if not any(keep[ref.key[(b[0], b[1])]] for b in boxes):
            dropped.append(t)
    rng = random.Random(SEED)
    picked = sorted(rng.sample(sorted(dropped), min(N, len(dropped))))
    OUT.mkdir(parents=True, exist_ok=True)
    info = []
    paths = dict(m.sql("SELECT media_id, path FROM media").fetchall())
    for n, t in enumerate(picked):
        boxes = per[t]
        three = [boxes[0], boxes[len(boxes) // 2], boxes[-1]]
        mid, fi = three[1][0], three[1][1]
        full = Image.open(FRAMES / mid / f"{fi}.jpg").convert("RGB")
        draw = ImageDraw.Draw(full)
        draw.rectangle(three[1][2:6], outline=(255, 60, 60), width=1)
        tiles = []
        for b in three:
            img = Image.open(FRAMES / b[0] / f"{b[1]}.jpg").convert("RGB")
            cx, cy = (b[2] + b[4]) / 2, (b[3] + b[5]) / 2
            half = max(CROP_MIN, (b[4] - b[2]) * 1.5, (b[5] - b[3]) * 1.5) / 2
            box = [int(cx - half), int(cy - half), int(cx + half), int(cy + half)]
            tile = img.crop(box).resize((int(2 * half) * SCALE, int(2 * half) * SCALE), Image.LANCZOS)
            ImageDraw.Draw(tile).rectangle([(b[2] - box[0]) * SCALE, (b[3] - box[1]) * SCALE,
                                            (b[4] - box[0]) * SCALE, (b[5] - box[1]) * SCALE], outline=(255, 60, 60))
            tiles.append(tile.resize((288, 288)))
        sheet = Image.new("RGB", (384 + 3 * 288 + 4 * 8, 304), (20, 20, 24))
        sheet.paste(full, (8, 8))
        for k, tile in enumerate(tiles):
            sheet.paste(tile, (384 + 16 + k * 296, 8))
        sheet.save(OUT / f"{n:02d}.png")
        seconds = len(boxes)
        info.append({"n": n, "track": t, "clip": paths[mid].split("Video Clips/")[-1], "frame_idx": fi, "boxes": len(boxes),
                     "seconds_seen": seconds, "max_score": max(b[6] for b in boxes),
                     "height_px": float(np.median([b[5] - b[3] for b in boxes]))})
    (OUT / "stills.json").write_text(json.dumps({"chain": CHAIN, "link": LINK, "dropped_still": len(dropped),
                                                 "picked": info}, indent=1))
    print(f"{len(dropped)} still appearances dropped by {CHAIN}; {len(picked)} drawn -> {OUT}", flush=True)


PAGE = """<!doctype html><html lang="en"><head><meta charset="utf-8"><title>Still appearances</title>
<style>body{margin:0;background:#111418;color:#e6e9ee;font:14px system-ui,sans-serif}
#top{padding:8px 16px;background:#1b2027}#top b{font-size:16px}img{display:block;margin:12px 16px;max-width:calc(100% - 32px)}
#help{padding:0 16px;color:#9aa4b2}kbd{background:#2a313b;border-radius:3px;padding:0 4px;color:#e6e9ee}
.p{color:#3ddc84}.x{color:#ff5c5c}.u{color:#ffd23f}</style></head><body>
<div id="top"><b id="t"></b> <span id="s"></span></div>
<img id="img" alt="the full frame with the box, and the box early, midway and late in its track">
<div id="help">Is the red box a person? <kbd>P</kbd> person · <kbd>X</kbd> not a person · <kbd>U</kbd> can't tell ·
<kbd>A</kbd>/<kbd>D</kbd> move. Left: the whole frame. Right: the box at the start, middle and end of its track, enlarged.</div>
<script>
let d, a = {}, i = 0;
const NAME = {person: '<span class="p">person</span>', not_person: '<span class="x">not a person</span>', unsure: '<span class="u">can\\'t tell</span>'};
async function load() { d = await (await fetch('/data')).json(); a = d.answers; i = Math.max(0, d.picked.findIndex(p => !a[p.n])); show(); }
function show() { const p = d.picked[i]; document.getElementById('img').src = '/img/' + p.n;
  document.getElementById('t').textContent = `${i + 1} of ${d.picked.length}`;
  document.getElementById('s').innerHTML = `${p.clip}, seen ${p.seconds_seen} s, ${p.height_px.toFixed(0)} px tall · ` +
    (a[p.n] ? 'answer: ' + NAME[a[p.n]] : 'no answer yet') + ` · answered ${Object.keys(a).length} of ${d.picked.length}`; }
async function answer(v) { const p = d.picked[i]; a[p.n] = v;
  await fetch('/save', {method: 'POST', body: JSON.stringify({n: p.n, answer: v})});
  if (i < d.picked.length - 1) i++; show(); }
addEventListener('keydown', e => { const k = e.key.toLowerCase();
  if (k === 'p') answer('person'); else if (k === 'x') answer('not_person'); else if (k === 'u') answer('unsure');
  else if (k === 'd' || k === 'arrowright') { if (i < d.picked.length - 1) i++; show(); }
  else if (k === 'a' || k === 'arrowleft') { if (i > 0) i--; show(); } });
load();
</script></body></html>"""


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args) -> None:
        pass

    def _send(self, body: bytes, kind: str, code: int = 200) -> None:
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        answers = OUT / "answers.json"
        if self.path == "/":
            self._send(PAGE.encode(), "text/html; charset=utf-8")
        elif self.path == "/data":
            d = json.loads((OUT / "stills.json").read_text())
            d["answers"] = json.loads(answers.read_text()) if answers.exists() else {}
            self._send(json.dumps(d).encode(), "application/json")
        elif self.path.startswith("/img/") and self.path[5:].isdigit():
            self._send((OUT / f"{int(self.path[5:]):02d}.png").read_bytes(), "image/png")
        else:
            self._send(b"not found", "text/plain", 404)

    def do_POST(self) -> None:
        a = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path != "/save" or a.get("answer") not in ("person", "not_person", "unsure"):
            self._send(b"refused", "text/plain", 400)
            return
        f = OUT / "answers.json"
        answers = json.loads(f.read_text()) if f.exists() else {}
        answers[str(int(a["n"]))] = a["answer"]
        tmp = f.with_suffix(".tmp")
        tmp.write_text(json.dumps(answers, indent=1))
        tmp.replace(f)
        self._send(b"ok", "text/plain")


if __name__ == "__main__":
    if sys.argv[1:] == ["crops"]:
        crops()
    elif sys.argv[1:] == ["serve"]:
        print(f"open http://localhost:{PORT}", flush=True)
        ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
    else:
        raise SystemExit("usage: stills.py crops | serve")
