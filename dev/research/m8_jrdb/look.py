"""M8 step 1b: pictures to check JRDB's truth by eye. Runs in the yolo servant's environment (OpenCV):

    src/rin/servants/yolo/.venv/bin/python dev/research/m8_jrdb/look.py strips [N] [SEED]
    src/rin/servants/yolo/.venv/bin/python dev/research/m8_jrdb/look.py occlusion [N] [SEED]
    src/rin/servants/yolo/.venv/bin/python dev/research/m8_jrdb/look.py seams [N] [SEED]

strips:    N tracks drawn at random among the candidate targets (survey.py's rule), one crop per second
           of the track's life in one camera, side by side: does the id stay on one person?
occlusion: N frames with every box drawn, coloured by occlusion level (green fully visible, yellow
           mostly, orange severely, red fully hidden): are hidden people boxed around their whole
           body, or around what shows?
seams:     N people seen on the same frame by two neighbouring cameras: the two crops side by side,
           with the id: is it the same person?
Images go to workspace/research/m8/look/.
"""

from __future__ import annotations

import json
import random
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import survey  # noqa: E402

OUT = survey.OUT / "look"
COLOURS = {"Fully_visible": (0, 200, 0), "Mostly_visible": (0, 220, 220), "Severely_occluded": (0, 140, 255),
           "Fully_occluded": (0, 0, 255)}
NEIGHBOURS = ((8, 0), (0, 2), (2, 4), (4, 6), (6, 8))  # around the robot: 6 8 0 2 4


def _labels(seq: str, cam: int) -> dict[str, list[dict]]:
    return json.loads((survey.JRDB / "labels" / "labels_2d" / f"{seq}_image{cam}.json").read_text())["labels"]


def _image(seq: str, cam: int, k: int) -> np.ndarray:
    return cv2.imread(str(survey.JRDB / "images" / f"image_{cam}" / seq / f"{k:06d}.jpg"))


def _crop(im: np.ndarray, box: list[float], height: int = 160) -> np.ndarray:
    x, y, w, h = box
    pad = 0.15 * h
    x0, y0 = int(max(0, x - pad)), int(max(0, y - pad))
    x1, y1 = int(min(im.shape[1], x + w + pad)), int(min(im.shape[0], y + h + pad))
    c = im[y0:y1, x0:x1].copy()
    cv2.rectangle(c, (int(x - x0), int(y - y0)), (int(x + w - x0), int(y + h - y0)), (0, 255, 0), 1)
    return cv2.resize(c, (max(1, int(c.shape[1] * height / max(1, c.shape[0]))), height))


def strips(n: int, seed: int) -> None:
    rng = random.Random(seed)
    targets = []
    for seq in survey.sequences():
        for cam in survey.CAMERAS:
            seen = defaultdict(list)
            for key, boxes in _labels(seq, cam).items():
                for b in boxes:
                    if b["attributes"].get("occlusion") not in (None, "Fully_occluded") and b["box"][2] > 0:
                        seen[b["label_id"]].append((int(key[:6]), b))
            for lid, obs in seen.items():
                if len(obs) / survey.FPS >= survey.MIN_SEEN_S:
                    targets.append((seq, cam, lid, sorted(obs, key=lambda o: o[0])))
    OUT.mkdir(parents=True, exist_ok=True)
    for seq, cam, lid, obs in rng.sample(targets, n):
        picks = [o for o in obs if o[0] % int(survey.FPS) == 0][:24]
        crops = [_crop(_image(seq, cam, k), b["box"]) for k, b in picks]
        row = np.hstack(crops)
        label = f"{seq} cam{cam} {lid}: {len(obs) / survey.FPS:.0f} s seen, 1 crop/s"
        bar = np.zeros((22, row.shape[1], 3), np.uint8)
        cv2.putText(bar, label, (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        name = f"strip_{seq}_cam{cam}_{lid.replace(':', '')}.jpg"
        cv2.imwrite(str(OUT / name), np.vstack([bar, row]))
        print(name)


def occlusion(n: int, seed: int) -> None:
    rng = random.Random(seed)
    OUT.mkdir(parents=True, exist_ok=True)
    seqs = survey.sequences()
    for _ in range(n):
        seq, cam = rng.choice(seqs), rng.choice(survey.CAMERAS)
        labels = _labels(seq, cam)
        busy = [k for k, bs in labels.items()
                if sum(b["attributes"].get("occlusion") in ("Severely_occluded", "Fully_occluded") for b in bs) >= 2]
        if not busy:
            continue
        key = rng.choice(busy)
        im = _image(seq, cam, int(key[:6]))
        for b in labels[key]:
            x, y, w, h = (int(v) for v in b["box"])
            colour = COLOURS.get(b["attributes"].get("occlusion"), (255, 255, 255))
            cv2.rectangle(im, (x, y), (x + w, y + h), colour, 2)
            cv2.putText(im, b["label_id"].split(":")[1], (x + 2, y + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, colour, 1)
        name = f"occlusion_{seq}_cam{cam}_{key[:6]}.jpg"
        cv2.imwrite(str(OUT / name), im)
        print(name)


def seams(n: int, seed: int) -> None:
    rng = random.Random(seed)
    pairs = []
    for seq in survey.sequences():
        labels = {cam: _labels(seq, cam) for cam in survey.CAMERAS}
        for a, b in NEIGHBOURS:
            for key in labels[a]:
                ids_b = {x["label_id"]: x for x in labels[b][key]}
                for x in labels[a][key]:
                    y = ids_b.get(x["label_id"])
                    if y and x["box"][3] > 80 and y["box"][3] > 80 and x["box"][2] > 0 and y["box"][2] > 0:
                        pairs.append((seq, a, b, key, x, y))
    OUT.mkdir(parents=True, exist_ok=True)
    tiles = []
    for seq, a, b, key, x, y in rng.sample(pairs, n):
        k = int(key[:6])
        pair = np.hstack([_crop(_image(seq, a, k), x["box"]), _crop(_image(seq, b, k), y["box"])])
        bar = np.zeros((22, pair.shape[1], 3), np.uint8)
        cv2.putText(bar, f"cam{a}|cam{b} {x['label_id']}", (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
        tiles.append(np.vstack([bar, pair]))
    width = max(t.shape[1] for t in tiles)
    tiles = [np.hstack([t, np.zeros((t.shape[0], width - t.shape[1], 3), np.uint8)]) for t in tiles]
    cv2.imwrite(str(OUT / "seams.jpg"), np.vstack(tiles))
    print("seams.jpg", f"({len(pairs)} same-frame pairs at the seams)")


if __name__ == "__main__":
    what = sys.argv[1]
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 8
    seed = int(sys.argv[3]) if len(sys.argv) > 3 else 0
    {"strips": strips, "occlusion": occlusion, "seams": seams}[what](n, seed)
