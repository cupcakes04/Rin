"""M5 step 1: how often each class is visible in NVIDIA's Physical AI Smart Spaces, from its labels.

Usage: python3 -I dev/scripts/smartspaces_rates.py <smartspaces revision dir> [--min-height 32]

Reads every ground_truth.json under the dir (pulled by pull_smartspaces.sh). Its frames map to lists of
objects with "object type", "object id" and "2d bounding box visible": {camera: [x0, y0, x1, y1]} in
pixels (the dataset card writes the keys with underscores; the files use spaces). A box counts if it
is at least --min-height pixels tall, so slivers at the image edge don't count as "visible".

Prints, per scene and class: objects, the share of camera-frames holding at least one counted box,
and on how many of the scene's cameras the class appears at all. Then the same shares pooled over all
scenes. A camera-frame is one camera at one frame index.
Standard library only.
"""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

KEYS = ("object type", "object id", "2d bounding box visible")


def scene_rates(path: Path, min_h: int) -> tuple[int, int, dict, dict, dict]:
    gt = json.loads(path.read_text())
    cams: set[str] = set()
    hits: dict[str, set] = defaultdict(set)  # class -> {(camera, frame)}
    objs: dict[str, set] = defaultdict(set)
    cam_hits: dict[str, set] = defaultdict(set)  # class -> cameras
    for frame, objects in gt.items():
        f = int(frame)
        for o in objects:
            missing = [k for k in KEYS if k not in o]
            if missing:
                raise ValueError(f"{path}: frame {frame}: object without {missing}")
            t = o["object type"]
            objs[t].add(o["object id"])
            for cam, (x0, y0, x1, y1) in o["2d bounding box visible"].items():
                cams.add(cam)
                if y1 < y0 or x1 < x0:
                    raise ValueError(f"{path}: frame {frame}: box {x0, y0, x1, y1} on {cam} is inverted")
                if y1 - y0 + 1 >= min_h:  # inclusive pixel corners, as truth.smartspaces reads them
                    hits[t].add((cam, f))
                    cam_hits[t].add(cam)
    return len(gt), len(cams), hits, objs, cam_hits


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("--min-height", type=int, default=32)
    a = ap.parse_args()
    files = sorted(a.root.rglob("ground_truth.json"))
    if not files:
        sys.exit(f"no ground_truth.json under {a.root}")

    total_cf = 0
    pooled: dict[str, int] = defaultdict(int)
    scenes_with: dict[str, int] = defaultdict(int)
    print("scene\tframes\tcameras\tclass\tobjects\tshare_of_camera_frames\tcameras_with")
    for p in files:
        scene = f"{p.parent.parent.parent.name}/{p.parent.parent.name}/{p.parent.name}"
        n, n_cams, hits, objs, cam_hits = scene_rates(p, a.min_height)
        total_cf += n * n_cams
        for t in sorted(objs):
            share = len(hits[t]) / (n * n_cams)
            pooled[t] += len(hits[t])
            scenes_with[t] += bool(hits[t])
            print(f"{scene}\t{n}\t{n_cams}\t{t}\t{len(objs[t])}\t{share:.4f}\t{len(cam_hits[t])}")
        sys.stdout.flush()
    print(f"# pooled over {len(files)} scenes, {total_cf} camera-frames, boxes >= {a.min_height} px:")
    for t in sorted(pooled, key=lambda t: pooled[t]):
        print(f"# {t}\t{pooled[t] / total_cf:.4f}\tscenes_with={scenes_with[t]}")


if __name__ == "__main__":
    main()
