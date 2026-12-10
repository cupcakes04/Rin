"""M8 step 2d: clips to check the scoring by eye (CPU, core environment).

    uv run python dev/research/m8_sam3/render.py RUN_ID TARGET [TARGET ...]

One MP4 per target, every frame from the point to the stop at 15 fps (real speed, as score.py scores
it), into workspace/research/m8/clips/<run>_<target>.mp4. Drawn on each frame:
- green: the target's truth box (thin when JRDB marks it hidden);
- grey: every other truth person;
- magenta: the system's box (SAM3's), with its score: thick on a frame SAM3 was fed, thin when it is
  the last fed box, held;
- the top bar: target, seconds since the point, whether SAM3 looked or the box is held, the target's
  state and the frame's label from score.py.
"""

from __future__ import annotations

import sys
from collections import defaultdict
from fractions import Fraction
from pathlib import Path

import av
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

from rin import Master
from rin.media.reader import read_frames

sys.path.insert(0, str(Path(__file__).resolve().parent))
from score import OUT, TRUTH  # noqa: E402

COLOURS = {"on_target": (0, 200, 0), "other": (255, 40, 40), "lost": (255, 160, 0), "none": (150, 150, 150),
           "held": (0, 160, 255), "stray": (255, 0, 255)}


def render(m: Master, run_id: str, target: int) -> Path:
    run = m.run(run_id)
    n = run.config["every_nth"]
    (t,) = [x for x in run.config["targets"] if x["target"] == target]
    track = target // 10
    (path, w, h), = m.sql("SELECT path, width, height FROM media WHERE media_id = ?", [t["media_id"]]).fetchall()
    frames = list(range(t["point_frame"], t["stop_frame"] + 1))
    sys_box = {fi: (b, s) for fi, s, *b in m.sql(
        "SELECT frame_idx, score, x0, y0, x1, y1 FROM instances WHERE run_id = ? AND track_id = ?",
        [run_id, target]).fetchall()}
    people = defaultdict(list)
    for fi, tr, occ, *b in m.sql(
        """SELECT i.frame_idx, i.track_id, d.answer, i.x0, i.y0, i.x1, i.y1 FROM instances i
           LEFT JOIN decisions d ON d.run_id = i.run_id AND d.instance_idx = i.instance_idx AND d.question = 'occlusion'
           WHERE i.run_id = ? AND i.media_id = ? AND i.frame_idx BETWEEN ? AND ?""",
        [TRUTH, t["media_id"], frames[0], frames[-1]]).fetchall():
        people[fi].append((tr, occ, b))
    scored = pd.read_parquet(OUT / f"score_{run_id}.parquet")
    labels = {r.frame: (r.state, r.label) for r in scored[scored.target == target].itertuples()}

    out = OUT / "clips" / f"{run_id}_{target}.mp4"
    out.parent.mkdir(parents=True, exist_ok=True)
    with av.open(str(out), mode="w") as container:
        stream = container.add_stream("libx264", rate=Fraction(15))
        stream.width, stream.height, stream.pix_fmt = w, h + 24, "yuv420p"
        stream.options = {"crf": "20"}
        held = None
        for fi, rgb in read_frames(m.layout.media_file(path), frames):
            fed = (fi - t["point_frame"]) % n == 0
            if fed:
                held = sys_box.get(fi)
            im = Image.new("RGB", (w, h + 24))
            im.paste(Image.fromarray(rgb), (0, 24))
            d = ImageDraw.Draw(im)
            for tr, occ, (x0, y0, x1, y1) in people[fi]:
                box = (x0 * w, y0 * h + 24, x1 * w, y1 * h + 24)
                if tr == track:
                    d.rectangle(box, outline=(0, 220, 0), width=1 if occ == "fully_occluded" else 3)
                else:
                    d.rectangle(box, outline=(160, 160, 160), width=1)
            if held is not None:
                (x0, y0, x1, y1), s = held
                d.rectangle((x0 * w, y0 * h + 24, x1 * w, y1 * h + 24), outline=(255, 0, 255), width=3 if fed else 1)
                d.text((x0 * w + 2, y1 * h + 26 - 14), f"{s:.2f}", fill=(255, 0, 255))
            state, label = labels.get(fi, ("point", "point"))
            d.text((4, 5), f"target {target}  t={(fi - t['point_frame']) / 15:5.1f}s  {'SAM3 looked' if fed else 'box held   '}  "
                   f"target is {state}  ->  {label}",
                   fill=COLOURS.get(label, (255, 255, 255)))
            frame = av.VideoFrame.from_ndarray(np.asarray(im), format="rgb24")
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    return out


def main() -> None:
    m = Master(Path(__file__).resolve().parents[3] / "workspace" / "store")
    for target in sys.argv[2:]:
        print(render(m, sys.argv[1], int(target)))


if __name__ == "__main__":
    main()
