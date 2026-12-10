"""M8 step 2c: score a sam3.stream run (or any run holding one box per target per frame) against
JRDB's truth (CPU, core environment).

    uv run python dev/research/m8_sam3/score.py RUN_ID [RUN_ID ...]

Every frame after the point, up to the stop, is scored, as a live feed shows it: on a frame SAM3 was
fed, its box (or none); between fed frames, the box of the last frame fed, held (`fed` tells them
apart). The point frame is the first frame fed, so its box is held until the next look. The box is matched by IoU against the truth people on that frame who could be seen: fully
hidden people are left out (JRDB boxes them whole, so a hidden person behind the target would
otherwise beat the target), except the target itself. A person JRDB gives no track counts as
someone else. Labels, by the target's state on the frame:
- visible (fully or mostly visible), severe (severely occluded), unknown (no occlusion answer):
  on_target (the target is the best match, IoU >= MIN_IOU), other (another person is),
  lost (no box, or no person matched);
- hidden (fully occluded), or absent (not labelled on this frame: out of view): no box is right
  ("none"); a box on the target's spot is "held", on someone else "other", on nobody "stray".
JRDB boxes the whole person, hidden parts too, and SAM3 boxes what shows, so the best match decides,
not a fixed IoU with the target (m8_jrdb 1b).
Writes workspace/research/m8/score_<run>.parquet (one row per target and frame) and prints a summary.
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from rin import Master

sys.path.insert(0, str(Path(__file__).resolve().parent))

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "workspace" / "research" / "m8"
TRUTH = "20261209-150953-truth.jrdb-8b80"  # all five cameras
MIN_IOU = 0.3
FPS = 15.0
DRIVING_PX = 0.3  # m8_jrdb 1c
NO_TRACK = -1  # a truth person JRDB gives no track (tressider's doubled pedestrian:0): never the target
STATE = {"fully_visible": "visible", "mostly_visible": "visible", "severely_occluded": "severe",
         "fully_occluded": "hidden", None: "unknown"}
OUT_OF_VIEW = ("hidden", "absent")


def iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU of one box a (4,) with boxes b (n, 4)."""
    x0, y0 = np.maximum(a[0], b[:, 0]), np.maximum(a[1], b[:, 1])
    x1, y1 = np.minimum(a[2], b[:, 2]), np.minimum(a[3], b[:, 3])
    inter = np.clip(x1 - x0, 0, None) * np.clip(y1 - y0, 0, None)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]) - inter
    return inter / union


def driving_seconds() -> dict[str, np.ndarray]:
    """Per sequence, per second: is the robot driving (m8_jrdb 1c's rule)."""
    rows = json.loads((OUT / "survey_motion.json").read_text())
    return {r["sequence"]: np.minimum(*(np.array(r["cameras"][c]["series"]) for c in ("0", "2"))) > DRIVING_PX
            for r in rows}


def score(m: Master, run_id: str, truth_id: str = TRUTH) -> pd.DataFrame:
    run = m.run(run_id)
    n = run.config["every_nth"]
    targets = run.config["targets"]
    media = {mid: (site.removeprefix("jrdb/"), cam) for mid, site, cam in
             m.sql("SELECT media_id, site, camera FROM media").fetchall()}
    sys_boxes = {(mid, fi, t): np.array(b) for mid, fi, t, *b in m.sql(
        "SELECT media_id, frame_idx, track_id, x0, y0, x1, y1 FROM instances WHERE run_id = ?", [run_id]).fetchall()}
    wanted = sorted({t["media_id"] for t in targets})
    truth = defaultdict(list)  # (media, frame) -> [(track, state, box)]
    for mid, fi, track, occ, *box in m.sql(
        """SELECT i.media_id, i.frame_idx, i.track_id, d.answer, i.x0, i.y0, i.x1, i.y1
           FROM instances i LEFT JOIN decisions d ON d.run_id = i.run_id AND d.instance_idx = i.instance_idx
                AND d.question = 'occlusion'
           WHERE i.run_id = ? AND list_contains(?, i.media_id)""", [truth_id, wanted]).fetchall():
        truth[(mid, fi)].append((NO_TRACK if track is None else track, STATE[occ], np.array(box)))
    driving = driving_seconds()
    rows = []
    for t in targets:
        track = t["target"] // 10
        seq, cam = media[t["media_id"]]
        box = sys_boxes.get((t["media_id"], t["point_frame"], t["target"]))  # fed: the point frame (audit 2026-12-10 §2)
        for fi in range(t["point_frame"] + 1, t["stop_frame"] + 1):
            fed = (fi - t["point_frame"]) % n == 0
            if fed:
                box = sys_boxes.get((t["media_id"], fi, t["target"]))
            people = truth[(t["media_id"], fi)]
            mine = [p for p in people if p[0] == track]
            state = mine[0][1] if mine else "absent"
            seen = [p for p in people if p[0] == track or p[1] != "hidden"]
            match = None
            if box is not None and seen:
                ious = iou(box, np.stack([p[2] for p in seen]))
                k = int(ious.argmax())
                if ious[k] >= MIN_IOU:
                    match = seen[k][0]
            if state in OUT_OF_VIEW:
                label = ("none" if box is None else "held" if match == track else "other" if match is not None
                         else "stray")
            else:
                label = "lost" if match is None else "on_target" if match == track else "other"
            sec = int(fi / FPS)
            rows.append({"run": run_id, "target": t["target"], "sequence": seq, "camera": cam, "frame": fi,
                         "t": (fi - t["point_frame"]) / FPS, "fed": fed, "state": state, "label": label,
                         "driving": bool(driving[seq][min(sec, len(driving[seq]) - 1)]) if seq in driving else None})
    return pd.DataFrame(rows)


def first_other_s(g: pd.DataFrame) -> float | None:
    """The start of the first stretch of at least 1 s on another person, every frame counted."""
    start = None
    for t_s, o in zip(g.t, (g.label == "other").to_numpy()):
        if not o:
            start = None
            continue
        start = t_s if start is None else start
        if t_s - start >= 1.0:
            return start
    return None


def lost_and_back(vis: pd.DataFrame) -> tuple[bool, bool]:
    """On the target's visible frames: is it off target for at least 1 s at a stretch, and is it on
    target again after the first such stretch?"""
    start, lost = None, False
    for t_s, on in zip(vis.t, (vis.label == "on_target").to_numpy()):
        if on:
            if lost:
                return True, True
            start = None
            continue
        start = t_s if start is None else start
        lost = lost or t_s - start >= 1.0
    return lost, False


def summary(df: pd.DataFrame) -> pd.DataFrame:
    """Per target. `on_target` etc. on visible frames, every frame (boxes held between looks);
    `on_target_fed` on the visible frames fed; `other_out_of_view` on frames the target is hidden or absent."""
    per = []
    for target, g in df.groupby("target"):
        vis, out = g[g.state == "visible"], g[g.state.isin(OUT_OF_VIEW)]
        fed = vis[vis.fed]
        lost_1s, came_back = lost_and_back(vis)
        per.append({"target": target, "sequence": g.sequence.iloc[0], "camera": g.camera.iloc[0],
                    "seconds": g.t.max(), "visible_frames": len(vis), "out_of_view_frames": len(out),
                    "on_target": (vis.label == "on_target").mean() if len(vis) else np.nan,
                    "other": (vis.label == "other").mean() if len(vis) else np.nan,
                    "lost": (vis.label == "lost").mean() if len(vis) else np.nan,
                    "on_target_fed": (fed.label == "on_target").mean() if len(fed) else np.nan,
                    "other_out_of_view": (out.label == "other").mean() if len(out) else np.nan,
                    "first_other_s": first_other_s(g), "lost_1s": lost_1s, "came_back": came_back,
                    "driving_share": g.driving.mean()})
    return pd.DataFrame(per)


def main() -> None:
    m = Master(ROOT / "workspace" / "store")
    for run_id in sys.argv[1:]:
        df = score(m, run_id)
        df.to_parquet(OUT / f"score_{run_id}.parquet")
        s = summary(df)
        s.to_csv(OUT / f"score_{run_id}_targets.csv", index=False)
        n = m.run(run_id).config["every_nth"]
        print(f"\n== {run_id} (every {n}): {len(s)} targets, {len(df)} frames scored ({int(df.fed.sum())} fed)")
        print("frames by state and label (every frame):")
        print(pd.crosstab(df.state, df.label, margins=True).to_string())
        vis = df[df.state == "visible"]
        for name, g in [("all", vis), ("driving", vis[vis.driving == True]), ("standing", vis[vis.driving == False])]:  # noqa: E712
            if len(g):
                print(f"visible frames, {name}: {len(g)}; on target {np.mean(g.label == 'on_target'):.3f}, "
                      f"other {np.mean(g.label == 'other'):.3f}, lost {np.mean(g.label == 'lost'):.3f}")
        print(f"per target (mean of shares): on target {s.on_target.mean():.3f}, other {s.other.mean():.3f}, "
              f"other while out of view {s.other_out_of_view.mean():.3f}; {s.first_other_s.notna().sum()} of {len(s)} "
              f"spend >= 1 s on another person; {s.lost_1s.sum()} lose the target for >= 1 s while visible, "
              f"{s.came_back.sum()} of them come back")


if __name__ == "__main__":
    main()
