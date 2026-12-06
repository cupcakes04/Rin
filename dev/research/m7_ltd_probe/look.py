"""M7 step 1, the look: where SAM3 and LTD's labels disagree, drawn for a person to judge.

Per month, the 3 frames with the most SAM3 person boxes (>= 0.5) that match no dataset box, and the
3 with the most dataset boxes SAM3 misses. Each frame is drawn twice its size: dataset boxes green,
SAM3 person orange, SAM3 car blue, SAM3 bicycle magenta (all at >= 0.5). Writes one sheet per month.

    uv run python dev/research/m7_ltd_probe/look.py
"""
from collections import defaultdict
from pathlib import Path

from PIL import Image, ImageDraw

from rin import Master

RUNS = {  # month -> (truth, sam3 person, sam3 car+bicycle), from probe.py's log
    "jan": ("20261205-161432-research.m7_ltd_truth-71a0", "20261205-161509-sam3.concept-1fea",
            "20261205-161545-sam3.concept-5ac5"),
    "apr": ("20261205-161434-research.m7_ltd_truth-2b19", "20261205-161636-sam3.concept-4dfb",
            "20261205-161709-sam3.concept-0c11"),
    "aug": ("20261205-161436-research.m7_ltd_truth-d45b", "20261205-161759-sam3.concept-a006",
            "20261205-161833-sam3.concept-2c8f"),
}
GATE, SCALE, PER_KIND = 0.5, 2, 3
COLOUR = {"truth": (0, 230, 0), "person": (255, 140, 0), "car": (60, 140, 255), "bicycle": (255, 0, 255)}
OUT = Path("workspace/m7_ltd_probe_look")

m = Master("workspace/store")


def boxes(run: str, gate: float | None) -> dict:
    out = defaultdict(list)
    q = "SELECT media_id, frame_idx, class, x0, y0, x1, y1 FROM instances WHERE run_id = ?"
    for mid, fi, c, *b in m.sql(q + (" AND score >= ?" if gate else ""), [run, gate] if gate else [run]).fetchall():
        out[(mid, fi)].append((c, b))
    return out


def iou(a: list, b: list) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def unmatched(ref: list, other: list) -> int:
    """How many boxes of `ref` have no box in `other` at IoU >= 0.5 (greedy, one-to-one)."""
    used, miss = set(), 0
    for _, r in ref:
        best = max(((iou(r, o), j) for j, (_, o) in enumerate(other) if j not in used), default=(0.0, None))
        if best[0] >= 0.5:
            used.add(best[1])
        else:
            miss += 1
    return miss


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    path_of = dict(m.sql("SELECT media_id, path FROM media WHERE path LIKE 'media/ltd/%'").fetchall())
    for month, (truth, person, look) in RUNS.items():
        g, s, k = boxes(truth, None), boxes(person, GATE), boxes(look, GATE)
        frames = m.sql("SELECT media_id, frame_idx FROM frame_sets WHERE run_id = ?", [truth]).fetchall()
        extra = sorted(frames, key=lambda f: -unmatched(s[f], g[f]))[:PER_KIND]
        missed = [f for f in sorted(frames, key=lambda f: -unmatched(g[f], s[f])) if f not in extra][:PER_KIND]
        tiles = []
        for f in extra + missed:
            img = Image.open(Path("workspace") / path_of[f[0]]).convert("RGB")
            img = img.resize((img.width * SCALE, img.height * SCALE), Image.NEAREST)
            d = ImageDraw.Draw(img)
            for kind, items in (("truth", g[f]), ("sam3", s[f] + k[f])):
                for c, (x0, y0, x1, y1) in items:
                    col = COLOUR["truth" if kind == "truth" else c]
                    d.rectangle([x0 * img.width, y0 * img.height, x1 * img.width, y1 * img.height],
                                outline=col, width=1 if kind == "truth" else 2)
            name = Path(path_of[f[0]]).stem
            d.rectangle([0, 0, img.width, 16], fill=(0, 0, 0))
            d.text((4, 2), f"{name}  sam3-only {unmatched(s[f], g[f])}  missed {unmatched(g[f], s[f])}",
                   fill=(255, 255, 255))
            tiles.append(img)
        w, h = tiles[0].size
        sheet = Image.new("RGB", (w * 3, h * 2), (0, 0, 0))
        for i, t in enumerate(tiles):
            sheet.paste(t, ((i % 3) * w, (i // 3) * h))
        sheet.save(OUT / f"{month}.jpg", quality=92)
        print("SHEET", OUT / f"{month}.jpg", flush=True)


if __name__ == "__main__":
    main()
