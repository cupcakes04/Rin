"""M7 step 4d: are the students' boxes on idle clips false alarms? Crops for the person, and a page to answer.

    uv run python dev/research/m7_students/idle_check.py crops   # every box >= 0.5 of both 500-frame students -> sheets
    uv run python dev/research/m7_students/idle_check.py serve   # http://localhost:8767: P person, X not a person, U can't tell
    uv run python dev/research/m7_students/idle_check.py tally   # false alarms per idle hour, after the person's answers

Boxes come from idle.json (idle.py predict). The page is blind: the order is shuffled (seed 0) and it doesn't say
which student drew a box. Each sheet: the whole frame with the box, then the box's region 5 s before, at, and 5 s
after (the neighbouring 0.2 fps frames; a person moves, a ghost on a bollard stays). Answers: idle_check/answers.json.
"""
import json
import random
import sys
from http.server import ThreadingHTTPServer
from pathlib import Path

from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).parents[1] / "m7_cost"))
import stills  # noqa: E402  (step 3e's page: the same keys and answer file)
from curve import OUT as STUDENTS  # noqa: E402
from pool import m  # noqa: E402

OUT = STUDENTS / "idle_check"
GATE, SEED, PORT = 0.5, 0, 8767
CROP_MIN, STEP = 48, 125              # px of context at least; frames between 0.2 fps samples at 25 fps
FRAMES = Path("workspace/store/frames")


def crops() -> None:
    idle = json.loads((STUDENTS / "idle.json").read_text())
    rows = []
    for name in ("random_turns", "people_turns"):
        pid = idle["students"][name]["predict"]
        rows += [(name, *r) for r in m.sql("""SELECT i.media_id, i.frame_idx, i.score, i.x0, i.y0, i.x1, i.y1, d.width,
                                                     d.height, d.path
                                              FROM instances i JOIN media d USING (media_id)
                                              WHERE i.run_id = ? AND i.score >= ? ORDER BY 2, 3""", [pid, GATE]).fetchall()]
    random.Random(SEED).shuffle(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    info = []
    for n, (name, mid, fi, score, x0, y0, x1, y1, w, h, path) in enumerate(rows):
        b = (x0 * w, y0 * h, x1 * w, y1 * h)
        full = Image.open(FRAMES / mid / f"{fi}.jpg").convert("RGB")
        ImageDraw.Draw(full).rectangle(b, outline=(255, 60, 60), width=1)
        cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
        half = max(CROP_MIN, (b[2] - b[0]) * 1.5, (b[3] - b[1]) * 1.5) / 2
        region = [int(cx - half), int(cy - half), int(cx + half), int(cy + half)]
        tiles = []
        for f in (fi - STEP, fi, fi + STEP):
            src = FRAMES / mid / f"{f}.jpg"
            if not src.exists():  # the clip's first or last sample
                tiles.append(Image.new("RGB", (288, 288), (40, 40, 46)))
                continue
            tile = Image.open(src).convert("RGB").crop(region).resize((288, 288), Image.LANCZOS)
            s = 288 / (2 * half)
            if f == fi:
                ImageDraw.Draw(tile).rectangle([(b[0] - region[0]) * s, (b[1] - region[1]) * s,
                                                (b[2] - region[0]) * s, (b[3] - region[1]) * s], outline=(255, 60, 60))
            tiles.append(tile)
        sheet = Image.new("RGB", (384 + 3 * 288 + 4 * 8, 304), (20, 20, 24))
        sheet.paste(full, (8, 8))
        for k, tile in enumerate(tiles):
            sheet.paste(tile, (384 + 16 + k * 296, 8))
        sheet.save(OUT / f"{n:02d}.png")  # as stills.Handler serves it
        info.append({"n": n, "student": name, "media_id": mid, "frame_idx": fi, "score": round(score, 3),
                     "clip": path.split("Video Clips/")[-1], "height_px": round(b[3] - b[1], 1),
                     "seconds_seen": round(fi / 25), "box": [x0, y0, x1, y1]})
    (OUT / "stills.json").write_text(json.dumps({"gate": GATE, "picked": info}, indent=1))
    print(f"{len(info)} boxes on idle clips -> {OUT}", flush=True)


def tally() -> None:
    idle = json.loads((STUDENTS / "idle.json").read_text())
    picked = json.loads((OUT / "stills.json").read_text())["picked"]
    answers = json.loads((OUT / "answers.json").read_text())
    if len(answers) < len(picked):
        raise RuntimeError(f"{len(picked) - len(answers)} boxes have no answer yet")
    out = {"idle_hours": idle["idle_hours"]}
    for name in ("random_turns", "people_turns"):
        mine = [answers[str(p["n"])] for p in picked if p["student"] == name]
        counts = {a: mine.count(a) for a in ("person", "not_person", "unsure")}
        out[name] = {**counts, "false_alarms_per_idle_hour": round(counts["not_person"] / idle["idle_hours"], 2),
                     "with_unsure": round((counts["not_person"] + counts["unsure"]) / idle["idle_hours"], 2)}
    print("TALLY", json.dumps(out), flush=True)
    (STUDENTS / "idle_tally.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    if sys.argv[1:] == ["crops"]:
        crops()
    elif sys.argv[1:] == ["serve"]:
        stills.OUT = OUT
        stills.PAGE = stills.PAGE.replace("Still appearances", "Idle-clip boxes").replace(
            "the box at the start, middle and end of its track", "the box's region 5 s before, at, and 5 s after").replace(
            "seen ${p.seconds_seen} s", "${p.seconds_seen} s into the clip, score ${p.score}")
        print(f"open http://localhost:{PORT}", flush=True)
        ThreadingHTTPServer(("127.0.0.1", PORT), stills.Handler).serve_forever()
    elif sys.argv[1:] == ["tally"]:
        tally()
    else:
        raise SystemExit("usage: idle_check.py crops | serve | tally")
