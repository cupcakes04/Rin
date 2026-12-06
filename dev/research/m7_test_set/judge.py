"""M7 step 2c: an AI judge of the test frames, in its own record (D-55), and its score.

    uv run python dev/research/m7_test_set/judge.py inputs 0 38   # render what a judge sees, ranks 0-38
    (the judges, Claude subagents, write workspace/research/m7_test_set/judge/<name>_<first>-<last>.json)
    uv run python dev/research/m7_test_set/judge.py score <name> # against the person's checked run

What a judge sees per frame (workspace/research/m7_test_set/judge/r<rank>/):
- frame.png:     the frame enlarged 3x, a grid every 0.1 of the image (labels in [0, 1]);
- boxes.png:     the same with every candidate box numbered: S (SAM3 above 0.5, yellow), H (SAM3
                 0.3-0.5, red), T (a track says someone is there, orange), and track paths (thin cyan);
- motion.png:    what changed between 1 s before and 1 s after (brighter = moved), enlarged 3x, same grid;
- crops.png:     one row per candidate: its box at -2, -1, 0, +1, +2 s, enlarged;
- candidates.json: the candidates' ids, kinds, scores and boxes in [0, 1].
Not shown: the person's or another AI's answers.
"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageChops, ImageDraw

sys.path.insert(0, str(Path(__file__).parent))
from check import GATE, HINT_LOW, SAM3, VIEW, ordered, track_context  # noqa: E402

from rin import Master  # noqa: E402
from rin.servants.frame_cache import cache_frames  # noqa: E402

OUT = Path("workspace/research/m7_test_set/judge")
SCALE, CROP_H, OFFSETS = 3, 96, (-2, -1, 0, 1, 2)
COLOURS = {"S": (255, 220, 0), "H": (255, 60, 60), "T": (255, 150, 0)}
m = Master("workspace/store")


def grid(img: Image.Image) -> None:
    d = ImageDraw.Draw(img)
    for k in range(1, 10):
        x, y = img.width * k / 10, img.height * k / 10
        d.line([(x, 0), (x, img.height)], fill=(70, 70, 140), width=1)
        d.line([(0, y), (img.width, y)], fill=(70, 70, 140), width=1)
        d.text((x + 2, 2), f"{k / 10:.1f}", fill=(140, 140, 255))
        d.text((2, y + 2), f"{k / 10:.1f}", fill=(140, 140, 255))


def inputs(first: int, last: int) -> None:
    frames = ordered()
    lines, marks = track_context(frames)
    rows = m.sql("""SELECT s.rank, s.media_id, s.frame_idx, f.pts, d.width, d.height, d.path
                    FROM frame_sets s JOIN frames f USING (media_id, frame_idx) JOIN media d USING (media_id)
                    WHERE s.run_id = ? AND s.rank BETWEEN ? AND ? ORDER BY s.rank""", [frames.id, first, last]).fetchall()
    for rank, mid, fi, t, w, h, path in rows:
        sam = m.sql("SELECT score, x0, y0, x1, y1 FROM instances WHERE run_id = ? AND media_id = ? AND frame_idx = ? "
                    "AND score > ? ORDER BY score DESC", [SAM3, mid, fi, HINT_LOW]).fetchall()
        cands = []
        for kind, pick in (("S", lambda s: s > GATE), ("H", lambda s: s <= GATE)):
            for s, *b in sam:
                if pick(s):
                    cands.append({"id": f"{kind}{sum(c['kind'] == kind for c in cands) + 1}", "kind": kind,
                                  "score": round(s, 3), "box": [round(v, 4) for v in b]})
        for k in marks:
            if (k["media_id"], k["frame_idx"]) == (mid, fi):
                box = [k["x0"], k["y0"], k["x1"], k["y1"]]
                if any(np.abs(np.array(c["box"]) - box).max() < 1e-3 for c in cands):
                    continue  # the same box as a hint
                cands.append({"id": f"T{sum(c['kind'] == 'T' for c in cands) + 1}", "kind": "T",
                              "score": None, "note": k["reason"], "box": [round(v, 4) for v in box]})
        # The frames around it, by time.
        near = {}
        for o in OFFSETS:
            (r,) = m.sql("SELECT frame_idx FROM frames WHERE media_id = ? ORDER BY abs(pts - ?) LIMIT 1",
                         [mid, t + o]).fetchall()
            got = m.sql("SELECT pts FROM frames WHERE media_id = ? AND frame_idx = ?", [mid, r[0]]).fetchall()[0][0]
            if abs(got - (t + o)) < 0.1:
                near[o] = r[0]
        files = {fi_: p for _, fi_, p in cache_frames(m, [(mid, x) for x in near.values()])}
        img = {o: Image.open(files[x]).convert("RGB") for o, x in near.items()}
        d = OUT / f"r{rank}"
        d.mkdir(parents=True, exist_ok=True)

        big = img[0].resize((w * SCALE, h * SCALE), Image.LANCZOS)
        plain = big.copy()
        grid(plain)
        plain.save(d / "frame.png")
        ann = big.copy()
        a = ImageDraw.Draw(ann)
        for ln in lines:
            if (ln["media_id"], ln["frame_idx"]) == (mid, fi):
                a.line([(x * w * SCALE, y * h * SCALE) for x, y in ln["points"]], fill=(0, 200, 255), width=1)
        for c in cands:
            x0, y0, x1, y1 = (c["box"][0] * w * SCALE, c["box"][1] * h * SCALE, c["box"][2] * w * SCALE, c["box"][3] * h * SCALE)
            a.rectangle((x0, y0, x1, y1), outline=COLOURS[c["kind"]], width=2)
            a.text((x0, max(0, y0 - 11)), c["id"], fill=COLOURS[c["kind"]])
        grid(ann)
        ann.save(d / "boxes.png")
        lo, hi = (-1, 1) if -1 in near and 1 in near else (0, 2) if 2 in near else (-2, 0)
        diff = ImageChops.difference(img[lo].convert("L"), img[hi].convert("L"))
        diff = Image.fromarray(np.clip(np.asarray(diff, float) * 4, 0, 255).astype(np.uint8)).convert("RGB")
        diff = diff.resize((w * SCALE, h * SCALE), Image.NEAREST)
        grid(diff)
        diff.save(d / "motion.png")

        strips = []
        for c in cands:
            bx = [c["box"][0] * w, c["box"][1] * h, c["box"][2] * w, c["box"][3] * h]
            pad = max(bx[3] - bx[1], 16)
            region = (int(bx[0] - pad), int(bx[1] - pad / 2), int(bx[2] + pad), int(bx[3] + pad / 2))
            cells = []
            for o in OFFSETS:
                if o not in img:
                    continue
                crop = img[o].crop(region)
                k = CROP_H / crop.height
                crop = crop.resize((max(1, int(crop.width * k)), CROP_H), Image.LANCZOS)
                if o == 0:
                    ImageDraw.Draw(crop).rectangle(((bx[0] - region[0]) * k, (bx[1] - region[1]) * k,
                                                    (bx[2] - region[0]) * k, (bx[3] - region[1]) * k),
                                                   outline=COLOURS[c["kind"]])
                cells.append((o, crop))
            strips.append((c["id"], cells))
        if strips:
            cw = max(sum(cr.width + 4 for _, cr in cells) for _, cells in strips) + 60
            sheet = Image.new("RGB", (cw, len(strips) * (CROP_H + 18)), (25, 25, 25))
            sd = ImageDraw.Draw(sheet)
            for j, (cid, cells) in enumerate(strips):
                y = j * (CROP_H + 18)
                sd.text((4, y + CROP_H // 2), cid, fill=(255, 255, 255))
                x = 50
                for o, cr in cells:
                    sheet.paste(cr, (x, y))
                    sd.text((x + 2, y + CROP_H + 3), f"{o:+d} s", fill=(200, 200, 200))
                    x += cr.width + 4
            sheet.save(d / "crops.png")
        (d / "candidates.json").write_text(json.dumps({
            "rank": rank, "clip": "/".join(Path(path).parts[-2:]), "seconds": round(t, 2),
            "image_size_px": [w, h], "candidates": cands}, indent=1))
    print(f"judge inputs for ranks {first}-{last} -> {OUT}")


YES, NO = {"person", "wrong_box"}, {"not_person", "duplicate"}  # "crowd" and "unsure" abstain
SNAPSHOT = Path("workspace/research/m7_test_set/gemini_precheck_2026-12-06.json")


def _iou(a, b) -> float:
    w = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - w * h
    return w * h / union if union > 0 else 0.0


def _inside(a, b) -> float:
    w = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    return w * h / ((a[2] - a[0]) * (a[3] - a[1]))


def _answers(name: str) -> dict[int, dict]:
    """Per rank: {"yes": {candidate ids}, "no": {...}, "missed": [boxes]}, from a judge's files, or
    from the Gemini snapshot (a candidate it kept is a yes, a box it added that is no candidate a miss)."""
    out = {}
    if name == "gemini":
        snap = json.loads(SNAPSHOT.read_text())
        frames = ordered()
        rank = {(a, b): r for a, b, r in m.sql("SELECT media_id, frame_idx, rank FROM frame_sets WHERE run_id = ?",
                                               [frames.id]).fetchall()}
        for f in snap["frames"]:
            r = rank[(f["media_id"], f["frame_idx"])]
            cfile = OUT / f"r{r}" / "candidates.json"
            if not cfile.exists():
                continue
            cands = json.loads(cfile.read_text())["candidates"]
            kept = [[x, y, x + w, y + h] for b in f["boxes"] if b["class"] == "person" for x, y, w, h in [b["xywh"]]]
            yes = {c["id"] for c in cands if any(_iou(c["box"], k) >= 0.9 for k in kept)}
            out[r] = {"yes": yes, "no": {c["id"] for c in cands} - yes,
                      "missed": [k for k in kept if not any(_iou(c["box"], k) >= 0.9 for c in cands)]}
        return out
    for path in sorted(OUT.glob(f"{name}_*.json")):
        for f in json.loads(path.read_text())["frames"]:
            v = f["candidates"]
            out[f["rank"]] = {"yes": {c for c, a in v.items() if a["verdict"] in YES},
                              "no": {c for c, a in v.items() if a["verdict"] in NO},
                              "missed": [x["box"] for x in f["missed"] if x["kind"] == "person"]}
    return out


def score(name: str) -> None:
    """A judge's answers against the person's filed check (the latest human.annotate of the view).
    Truth per candidate: a person if it is the best candidate for one of the person's boxes (IoU >=
    0.5); ignored if at least half inside a crowd box; otherwise not a person (junk or a duplicate)."""
    ((checked,),) = m.sql("""SELECT run_id FROM runs WHERE step = 'human.annotate' AND config->>'view' = ?
                             ORDER BY run_id DESC LIMIT 1""", [VIEW]).fetchall()
    frames = ordered()
    rank = {(a, b): r for a, b, r in m.sql("SELECT media_id, frame_idx, rank FROM frame_sets WHERE run_id = ?",
                                           [frames.id]).fetchall()}
    truth: dict[int, dict[str, list]] = {}
    for mid, fi, cls, *box in m.sql("SELECT media_id, frame_idx, class, x0, y0, x1, y1 FROM instances WHERE run_id = ?",
                                    [checked]).fetchall():
        truth.setdefault(rank[(mid, fi)], {"person": [], "crowd": []})[cls].append(box)
    filed = {rank[k] for k in m.sql("SELECT media_id, frame_idx FROM frame_sets WHERE run_id = ?", [checked]).fetchall()}
    answers = _answers(name)
    tally: dict[str, dict[str, int]] = {}
    found = missed_total = false_adds = 0
    for r in sorted(filed & set(answers)):
        cands = json.loads((OUT / f"r{r}" / "candidates.json").read_text())["candidates"]
        t = truth.get(r, {"person": [], "crowd": []})
        real = set()
        for p in t["person"]:
            best = max(cands, key=lambda c: _iou(c["box"], p), default=None)
            if best is not None and _iou(best["box"], p) >= 0.5:
                real.add(best["id"])
        uncovered = [p for p in t["person"] if not any(_iou(c["box"], p) >= 0.5 for c in cands)]
        a = answers[r]
        for c in cands:
            if c["id"] not in real and any(_inside(c["box"], g) >= 0.5 for g in t["crowd"]):
                continue
            k = tally.setdefault(c["kind"], {"real_yes": 0, "real_no": 0, "real_abstain": 0,
                                             "junk_yes": 0, "junk_no": 0, "junk_abstain": 0})
            said = "yes" if c["id"] in a["yes"] else "no" if c["id"] in a["no"] else "abstain"
            k[f"{'real' if c['id'] in real else 'junk'}_{said}"] += 1
        missed_total += len(uncovered)
        hit = [u for u in uncovered if any(_iou(u, b) >= 0.3 for b in a["missed"])]
        found += len(hit)
        false_adds += sum(not any(_iou(b, p) >= 0.3 for p in t["person"]) and
                          not any(_inside(b, g) >= 0.5 for g in t["crowd"]) for b in a["missed"])
    print(f"{name} against {checked}, {len(filed & set(answers))} frames")
    for kind, k in sorted(tally.items()):
        print(f"  {kind}: real people {k['real_yes']} yes / {k['real_no']} no / {k['real_abstain']} unsure; "
              f"not people {k['junk_no']} no / {k['junk_yes']} yes / {k['junk_abstain']} unsure")
    print(f"  people no candidate covered: {missed_total}, found by the judge {found}; judge's added boxes "
          f"that are nobody: {false_adds}")


if __name__ == "__main__":
    if sys.argv[1] == "inputs":
        inputs(int(sys.argv[2]), int(sys.argv[3]))
    elif sys.argv[1] == "score":
        score(sys.argv[2])
    else:
        raise SystemExit(f"unknown command {sys.argv[1]!r}")
