"""M7 step 4d: are the students' boxes on idle clips false alarms? Crops for the person, and a page to answer.

    uv run python dev/research/m7_students/idle_check.py crops   # every box >= 0.5 of the six 500-frame students -> sheets
    uv run python dev/research/m7_students/idle_check.py serve   # http://localhost:8767: P person, X not a person, U can't tell
    uv run python dev/research/m7_students/idle_check.py tally   # false alarms per idle hour per student, after the answers

Boxes come from idle_camera.json (idle.py predict: both selections, 3 seeds, turns per camera). Boxes on the same
frame that overlap (IoU >= 0.5) are one region, judged once: the answer is about what is in the image, not about
which student drew it. A region that matches a box the person already judged in the first idle check (idle_check/,
the per-day students, 2026-12-07) takes that answer; only the rest gets a sheet. The page is blind: shuffled
(seed 0), and it doesn't say which student drew a box. Each sheet: the whole frame with the box, then the box's
region 5 s before, at, and 5 s after (the neighbouring 0.2 fps frames; a person moves, a ghost on a bollard stays).
Answers: idle_check_camera/answers.json.
"""
import json
import random
import statistics
import sys
from http.server import ThreadingHTTPServer
from pathlib import Path

from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).parents[1] / "m7_cost"))
import stills  # noqa: E402  (step 3e's page: the same keys and answer file)
from curve import OUT as STUDENTS  # noqa: E402
from pool import m  # noqa: E402

OUT = STUDENTS / "idle_check_camera"
FIRST = STUDENTS / "idle_check"       # the first idle check's sheets and answers, reused where a region matches
GATE, SAME, SEED, PORT = 0.5, 0.5, 0, 8767
CROP_MIN, STEP = 48, 125              # px of context at least; frames between 0.2 fps samples at 25 fps
FRAMES = Path("workspace/store/frames")
SELECTIONS = ("random_turns", "people_turns")


def iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def students() -> dict:
    idle = json.loads((STUDENTS / "idle_camera.json").read_text())
    picked = {k: v for k, v in idle["students"].items() if k.split(" seed ")[0] in SELECTIONS}
    if len(picked) != 6:
        raise RuntimeError(f"expected 2 selections x 3 seeds in idle_camera.json, found {sorted(picked)}")
    return idle, picked


def regions() -> list[dict]:
    """Every box >= GATE of the six students, grouped per frame into regions (highest score first)."""
    _, picked = students()
    boxes = []
    for name, s in picked.items():
        boxes += [(name, *r) for r in m.sql("""SELECT media_id, frame_idx, score, x0, y0, x1, y1 FROM instances
                                              WHERE run_id = ? AND score >= ?""", [s["predict"], GATE]).fetchall()]
    boxes.sort(key=lambda b: (b[1], b[2], -b[3]))
    out = []
    for name, mid, fi, score, *box in boxes:
        home = next((r for r in out if (r["media_id"], r["frame_idx"]) == (mid, fi) and iou(r["box"], box) >= SAME), None)
        if home is None:
            home = {"media_id": mid, "frame_idx": fi, "score": round(score, 3), "box": box, "students": []}
            out.append(home)
        home["students"].append(name)
    first = json.loads((FIRST / "stills.json").read_text())["picked"]
    first_answers = json.loads((FIRST / "answers.json").read_text())
    for r in out:
        match = next((p for p in first if (p["media_id"], p["frame_idx"]) == (r["media_id"], r["frame_idx"])
                      and iou(p["box"], r["box"]) >= SAME), None)
        r["first_check"] = None if match is None else first_answers[str(match["n"])]
    return out


def sheet(mid: str, fi: int, box: list, w: int, h: int) -> Image.Image:
    b = (box[0] * w, box[1] * h, box[2] * w, box[3] * h)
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
    out = Image.new("RGB", (w + 3 * 288 + 4 * 8, max(h, 288) + 16), (20, 20, 24))
    out.paste(full, (8, 8))
    for k, tile in enumerate(tiles):
        out.paste(tile, (w + 16 + k * 296, 8))
    return out


def crops() -> None:
    every = regions()
    todo = [r for r in every if r["first_check"] is None]
    random.Random(SEED).shuffle(todo)
    OUT.mkdir(parents=True, exist_ok=True)
    info = []
    for n, r in enumerate(todo):
        ((w, h, path),) = m.sql("SELECT width, height, path FROM media WHERE media_id = ?", [r["media_id"]]).fetchall()
        sheet(r["media_id"], r["frame_idx"], r["box"], w, h).save(OUT / f"{n:02d}.png")  # as stills.Handler serves it
        r["n"] = n
        info.append({"n": n, "media_id": r["media_id"], "frame_idx": r["frame_idx"], "score": r["score"],
                     "clip": path.split("Video Clips/")[-1], "height_px": round((r["box"][3] - r["box"][1]) * h, 1),
                     "seconds_seen": round(r["frame_idx"] / 25), "box": r["box"]})
    (OUT / "stills.json").write_text(json.dumps({"gate": GATE, "same": SAME, "picked": info}, indent=1))
    (OUT / "regions.json").write_text(json.dumps(every, indent=1))
    print(f"{sum(len(r['students']) for r in every)} boxes, {len(every)} regions, "
          f"{len(every) - len(todo)} answered in the first check, {len(todo)} to judge -> {OUT}", flush=True)


def tally() -> None:
    idle, picked = students()
    every = json.loads((OUT / "regions.json").read_text())
    answers = json.loads((OUT / "answers.json").read_text())
    missing = [r["n"] for r in every if r["first_check"] is None and str(r["n"]) not in answers]
    if missing:
        raise RuntimeError(f"{len(missing)} regions have no answer yet")
    hours = idle["idle_hours"]
    out = {"idle_hours": hours, "regions": len(every), "from_first_check": sum(r["first_check"] is not None for r in every)}
    for name in picked:
        mine = [r["first_check"] or answers[str(r["n"])] for r in every for s in r["students"] if s == name]
        counts = {a: mine.count(a) for a in ("person", "not_person", "unsure")}
        out[name] = {**counts, "false_alarms_per_idle_hour": round(counts["not_person"] / hours, 2),
                     "with_unsure": round((counts["not_person"] + counts["unsure"]) / hours, 2)}
    for sel in SELECTIONS:
        per = [out[f"{sel} seed {k}"]["false_alarms_per_idle_hour"] for k in range(3)]
        out[sel] = {"mean": round(statistics.mean(per), 2), "min": min(per), "max": max(per)}
    print("TALLY", json.dumps(out), flush=True)
    (STUDENTS / "idle_tally_camera.json").write_text(json.dumps(out, indent=1))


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
