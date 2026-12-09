"""M8 step 1c: what JRDB's truth holds per sequence, and how much the robot moves; the input to the split.

Reads JRDB's own files (not the store: the split is set per file at ingest, so it comes first).
Runs in the yolo servant's environment, which has OpenCV:

    src/rin/servants/yolo/.venv/bin/python dev/research/m8_jrdb/survey.py labels
    src/rin/servants/yolo/.venv/bin/python dev/research/m8_jrdb/survey.py motion [camera ...]
    src/rin/servants/yolo/.venv/bin/python dev/research/m8_jrdb/survey.py sheet

labels: per sequence and camera, from labels_2d: people per frame (not fully hidden), tracks, how
        long each is seen, how often one leaves a camera and comes back, occlusion shares, and the
        candidate targets (a track seen >= MIN_SEEN_S in one camera, with a fully visible,
        hand-drawn box >= MIN_POINT_PX tall to point at).
motion: how much the camera moves: median Farneback flow magnitude (px per frame, at half size)
        over frame pairs one second apart, per camera, so sequences sort into robot standing and
        driving. People move too; the median over pixels is mostly background.
sheet:  one frame per sequence (camera 0, the middle frame) on a contact sheet, to mark indoor or
        outdoor by eye.
Outputs go to workspace/research/m8/.
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
JRDB = ROOT / "workspace" / "media" / "jrdb" / "train_dataset_with_activity"
OUT = ROOT / "workspace" / "research" / "m8"
CAMERAS = (0, 2, 4, 6, 8)
FPS = 15.0  # JRDB's stated rate
MIN_SEEN_S = 3.0
MIN_POINT_PX = 60.0
GAP_S = 1.0  # unseen for longer than this, then seen again: a return


def sequences() -> list[str]:
    return sorted(p.name for p in (JRDB / "images" / "image_0").iterdir() if p.is_dir())


def labels() -> None:
    rows = []
    for seq in sequences():
        for cam in CAMERAS:
            per_frame = json.loads((JRDB / "labels" / "labels_2d" / f"{seq}_image{cam}.json").read_text())["labels"]
            n = len(per_frame)
            seen: dict[str, list[int]] = defaultdict(list)
            pointable: dict[str, bool] = defaultdict(bool)
            occ: dict[str, int] = defaultdict(int)
            visible_per_frame = []
            for key, boxes in per_frame.items():
                k = int(key[:6])
                v = 0
                for b in boxes:
                    a = b["attributes"]
                    level = a.get("occlusion", "none")
                    occ[level] += 1
                    if level in ("Fully_occluded", "none") or b["box"][2] <= 0:
                        continue
                    v += 1
                    seen[b["label_id"]].append(k)
                    if level == "Fully_visible" and not a.get("interpolated") and b["box"][3] >= MIN_POINT_PX:
                        pointable[b["label_id"]] = True
                visible_per_frame.append(v)
            seen_s = {i: len(f) / FPS for i, f in seen.items()}
            returns = sum(int((np.diff(sorted(f)) > GAP_S * FPS).sum()) for f in seen.values())
            targets = [i for i in seen if seen_s[i] >= MIN_SEEN_S and pointable[i]]
            total = sum(occ.values()) or 1
            rows.append({
                "sequence": seq, "camera": cam, "frames": n, "seconds": n / FPS,
                "people_per_frame": float(np.mean(visible_per_frame)), "tracks": len(seen),
                "median_seen_s": float(np.median(list(seen_s.values()))) if seen_s else 0.0,
                "returns": returns, "targets": len(targets),
                "fully_occluded_share": occ["Fully_occluded"] / total,
                "severely_occluded_share": occ["Severely_occluded"] / total,
            })
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "survey_labels.json").write_text(json.dumps(rows, indent=1))
    print(f"{len(rows)} sequence-cameras -> {OUT / 'survey_labels.json'}")


def motion(cameras: tuple[int, ...] = CAMERAS) -> None:
    import cv2

    rows = []
    step = int(FPS)  # one pair per second
    for seq in sequences():
        per_cam = {}
        for cam in cameras:
            folder = JRDB / "images" / f"image_{cam}" / seq
            n = len(list(folder.glob("*.jpg")))
            mags = []
            for k in range(0, n - 1, step):
                a, b = (cv2.resize(cv2.imread(str(folder / f"{i:06d}.jpg"), cv2.IMREAD_GRAYSCALE), (376, 240))
                        for i in (k, k + 1))
                flow = cv2.calcOpticalFlowFarneback(a, b, None, 0.5, 3, 15, 3, 5, 1.2, 0)
                mags.append(float(np.median(np.linalg.norm(flow, axis=2))))
            per_cam[cam] = {"median": float(np.median(mags)), "p90": float(np.percentile(mags, 90)),
                            "series": [round(x, 3) for x in mags]}
        rows.append({"sequence": seq, "cameras": per_cam})
        print(seq, {c: round(v["median"], 2) for c, v in per_cam.items()}, flush=True)
    (OUT / "survey_motion.json").write_text(json.dumps(rows))


def sheet() -> None:
    import cv2

    tiles = []
    for seq in sequences():
        folder = JRDB / "images" / "image_0" / seq
        n = len(list(folder.glob("*.jpg")))
        im = cv2.resize(cv2.imread(str(folder / f"{n // 2:06d}.jpg")), (376, 240))
        cv2.putText(im, seq[:34], (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3)
        cv2.putText(im, seq[:34], (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
        tiles.append(im)
    while len(tiles) % 4:
        tiles.append(np.zeros_like(tiles[0]))
    grid = np.vstack([np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)])
    OUT.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(OUT / "survey_sheet.jpg"), grid, [cv2.IMWRITE_JPEG_QUALITY, 85])
    print(OUT / "survey_sheet.jpg")


if __name__ == "__main__":
    if sys.argv[1] == "motion" and len(sys.argv) > 2:
        motion(tuple(int(c) for c in sys.argv[2:]))
    else:
        {"labels": labels, "motion": motion, "sheet": sheet}[sys.argv[1]]()
