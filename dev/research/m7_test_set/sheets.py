"""M7 step 2c, the worked draft: what one check sheet per track looks like, and one overview per clip.

    uv run python dev/research/m7_test_set/sheets.py <clip-path-fragment> [n_tracks]

Writes PNGs to workspace/research/m7_test_set/sheets/. A prototype to judge the design and the
tracks, not the tool: no answers are recorded.

- Overview: the clip's middle frame, enlarged 3x, every track's path drawn in its own colour with
  its id, so a person split into two tracks shows as two ids on one path.
- Track sheet: top, the frame at the track's middle with the box and the path; below, up to 12
  crops spread over the track's life, each the box with context, enlarged to 120 px tall, captioned
  with the time in the clip and SAM3's score. Crops on a test frame get a yellow border.
"""
import colorsys
import sys
from pathlib import Path

from PIL import Image, ImageDraw

from rin import Master
from rin.servants.frame_cache import cache_frames

T = "20261206-090239-boxmot.track-b958"
F = "20261206-081926-research.m7_test_frames-6835"
OUT = Path("workspace/research/m7_test_set/sheets")
SCALE = 3
CROP_H = 120
N_CROPS = 12
m = Master("workspace/store")


def colour(k: int) -> tuple[int, int, int]:
    r, g, b = colorsys.hsv_to_rgb((k * 0.618) % 1, 0.9, 1)
    return int(r * 255), int(g * 255), int(b * 255)


def main(fragment: str, n_tracks: int) -> None:
    (media_id, path, w, h), = m.sql("SELECT media_id, path, width, height FROM media WHERE path LIKE ? AND split = 'test'",
                                     [f"%{fragment}%"]).fetchall()
    rows = m.sql("""SELECT i.frame_idx, f.pts, i.track_id, i.score, i.x0, i.y0, i.x1, i.y1
                    FROM instances i JOIN frames f USING (media_id, frame_idx)
                    WHERE i.run_id = ? AND i.media_id = ? AND i.track_id IS NOT NULL ORDER BY f.pts""",
                 [T, media_id]).fetchall()
    test = {fi for (fi,) in m.sql("SELECT frame_idx FROM frame_sets WHERE run_id = ? AND media_id = ?",
                                  [F, media_id]).fetchall()}
    t0 = m.sql("SELECT min(pts) FROM frames WHERE media_id = ?", [media_id]).fetchall()[0][0]
    tracks: dict[int, list] = {}
    for r in rows:
        tracks.setdefault(r[2], []).append(r)
    frames = sorted({r[0] for r in rows})
    paths = {fi: p for _, fi, p in cache_frames(m, [(media_id, fi) for fi in frames])}
    OUT.mkdir(parents=True, exist_ok=True)
    name = Path(path).parent.name + "_" + Path(path).stem

    # Overview.
    mid = frames[len(frames) // 2]
    img = Image.open(paths[mid]).convert("RGB").resize((w * SCALE, h * SCALE), Image.NEAREST)
    d = ImageDraw.Draw(img)
    for k, (tid, seq) in enumerate(sorted(tracks.items())):
        pts = [((r[4] + r[6]) / 2 * w * SCALE, r[7] * h * SCALE) for r in seq]  # feet: bottom centre
        if len(pts) > 1:
            d.line(pts, fill=colour(k), width=2)
        d.text((pts[0][0] + 3, pts[0][1] - 12), str(tid), fill=colour(k))
    img.save(OUT / f"{name}_overview.png")

    # Track sheets: the longest tracks with a box >= 0.5 on a test frame, and the most static one.
    on_test = [tid for tid, seq in tracks.items() if any(r[0] in test and r[3] >= 0.5 for r in seq)]
    longest = sorted(on_test, key=lambda t: -len(tracks[t]))[:n_tracks]
    for tid in longest:
        seq = tracks[tid]
        picks = [seq[round(j * (len(seq) - 1) / max(N_CROPS - 1, 1))] for j in range(min(N_CROPS, len(seq)))]
        crops = []
        for fi, pts, _, score, x0, y0, x1, y1 in picks:
            bw, bh = (x1 - x0) * w, (y1 - y0) * h
            pad = max(bh, 16)  # context: one box height on each side, at least 16 px
            box = (int(x0 * w - pad), int(y0 * h - pad / 2), int(x1 * w + pad), int(y1 * h + pad / 2))
            crop = Image.open(paths[fi]).convert("RGB").crop(box)
            k = CROP_H / crop.height
            crop = crop.resize((max(1, int(crop.width * k)), CROP_H), Image.NEAREST)
            cd = ImageDraw.Draw(crop)
            cd.rectangle(((x0 * w - box[0]) * k, (y0 * h - box[1]) * k, (x1 * w - box[0]) * k, (y1 * h - box[1]) * k),
                         outline=(0, 255, 0))
            if fi in test:
                cd.rectangle((0, 0, crop.width - 1, crop.height - 1), outline=(255, 220, 0), width=3)
            crops.append((crop, f"{pts - t0:.0f}s {score:.2f}"))
        mid_r = seq[len(seq) // 2]
        top = Image.open(paths[mid_r[0]]).convert("RGB").resize((w * 2, h * 2), Image.NEAREST)
        td = ImageDraw.Draw(top)
        td.line([((r[4] + r[6]) / 2 * w * 2, r[7] * h * 2) for r in seq], fill=(255, 80, 80), width=2)
        td.rectangle((mid_r[4] * w * 2, mid_r[5] * h * 2, mid_r[6] * w * 2, mid_r[7] * h * 2), outline=(0, 255, 0), width=2)
        width = max(top.width, sum(c.width + 4 for c, _ in crops))
        sheet = Image.new("RGB", (width, top.height + CROP_H + 20), (30, 30, 30))
        sheet.paste(top, (0, 0))
        x = 0
        sd = ImageDraw.Draw(sheet)
        for crop, caption in crops:
            sheet.paste(crop, (x, top.height))
            sd.text((x + 2, top.height + CROP_H + 4), caption, fill=(230, 230, 230))
            x += crop.width + 4
        sd.text((4, 4), f"track {tid}: {len(seq)} boxes over {seq[-1][1] - seq[0][1]:.0f} s", fill=(255, 255, 0))
        sheet.save(OUT / f"{name}_track{tid}.png")
    print("TRACKS", len(tracks), "ON TEST", len(on_test), "SHEETS", longest, "->", OUT)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 3)
