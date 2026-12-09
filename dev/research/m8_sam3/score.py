"""M8 step 2c: score a sam3.stream run (or any run holding one box per target per frame) against
JRDB's truth (CPU, core environment).

    uv run python dev/research/m8_sam3/score.py RUN_ID [RUN_ID ...]

Per target and fed frame after the point, the system's box (or none) is matched against every truth
person on that frame by IoU, and labelled by the target's state on that frame:
- visible (fully or mostly visible) and severely occluded:
  on_target (the target is the best match, IoU >= MIN_IOU), other (another person is),
  lost (no box, or no person matched);
- fully hidden, or not labelled on this frame (out of view): no box is right ("none"); a box on the
  target's spot is "held", on someone else "other", on nobody "stray".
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
    truth = defaultdict(list)  # (media, frame) -> [(track, occlusion, box)]
    for mid, fi, track, occ, *box in m.sql(
        """SELECT i.media_id, i.frame_idx, i.track_id, d.answer, i.x0, i.y0, i.x1, i.y1
           FROM instances i LEFT JOIN decisions d ON d.run_id = i.run_id AND d.instance_idx = i.instance_idx
                AND d.question = 'occlusion'
           WHERE i.run_id = ? AND list_contains(?, i.media_id)""", [truth_id, wanted]).fetchall():
        truth[(mid, fi)].append((track, occ, np.array(box)))
    driving = driving_seconds()
    rows = []
    for t in targets:
        track = t["target"] // 10
        seq, cam = media[t["media_id"]]
        for fi in range(t["point_frame"] + n, t["stop_frame"] + 1, n):
            people = truth[(t["media_id"], fi)]
            mine = [p for p in people if p[0] == track]
            state = "absent" if not mine else {"fully_visible": "visible", "mostly_visible": "visible",
                                                "severely_occluded": "severe", "fully_occluded": "hidden"}.get(mine[0][1], "unknown")
            box = sys_boxes.get((t["media_id"], fi, t["target"]))
            match, best = None, 0.0
            if box is not None and people:
                ious = iou(box, np.stack([p[2] for p in people]))
                k = int(ious.argmax())
                best = float(ious[k])
                if best >= MIN_IOU:
                    match = people[k][0]
            if state in ("visible", "severe", "unknown"):
                label = "lost" if match is None else "on_target" if match == track else "other"
            else:
                label = ("none" if box is None else "held" if match == track else "other" if match is not None
                         else "stray")
            sec = int(fi / FPS)
            rows.append({"run": run_id, "target": t["target"], "sequence": seq, "camera": cam, "frame": fi,
                         "t": (fi - t["point_frame"]) / FPS, "state": state, "label": label, "best_iou": best,
                         "driving": bool(driving[seq][min(sec, len(driving[seq]) - 1)]) if seq in driving else None})
    return pd.DataFrame(rows)


def summary(df: pd.DataFrame) -> pd.DataFrame:
    per = []
    for target, g in df.groupby("target"):
        vis = g[g.state == "visible"]
        other = (g.label == "other").to_numpy()
        # first second spent on another person: a run of `other` frames lasting >= 1 s
        first_other = None
        run_start = None
        for t_s, o in zip(g.t, other):
            if o and run_start is None:
                run_start = t_s
            if not o:
                run_start = None
            if run_start is not None and t_s - run_start >= 1.0:
                first_other = run_start
                break
        lost_then_back = bool(((vis.label != "on_target").cumsum() > 0).any() and
                              (vis.label.iloc[(vis.label != "on_target").to_numpy().argmax():] == "on_target").any())
        per.append({"target": target, "sequence": g.sequence.iloc[0], "camera": g.camera.iloc[0],
                    "seconds": g.t.max(), "visible_frames": len(vis),
                    "on_target": (vis.label == "on_target").mean() if len(vis) else np.nan,
                    "other": (vis.label == "other").mean() if len(vis) else np.nan,
                    "lost": (vis.label == "lost").mean() if len(vis) else np.nan,
                    "first_other_s": first_other, "came_back": lost_then_back,
                    "driving_share": g.driving.mean()})
    return pd.DataFrame(per)


def current_rule(m: Master, run_id: str) -> set[tuple[int, int]]:
    """(target, point frame) pairs the current target rule gives on the run's media: a run made under an
    older rule is scored only on the targets whose point is unchanged."""
    import targets as target_rule
    media = sorted({t["media_id"] for t in m.run(run_id).config["targets"]})
    return {(t["target"], t["point_frame"]) for t in target_rule.build(m, m.run(TRUTH), media)}


def main() -> None:
    m = Master(ROOT / "workspace" / "store")
    for run_id in sys.argv[1:]:
        df = score(m, run_id)
        rule = current_rule(m, run_id)
        points = {t["target"]: t["point_frame"] for t in m.run(run_id).config["targets"]}
        keep = {tg for tg, pf in points.items() if (tg, pf) in rule}
        if len(keep) < len(points):
            print(f"{run_id}: {len(points) - len(keep)} of {len(points)} targets left out (their point moved under "
                  f"the current rule)")
        df = df[df.target.isin(keep)]
        df.to_parquet(OUT / f"score_{run_id}.parquet")
        s = summary(df)
        s.to_csv(OUT / f"score_{run_id}_targets.csv", index=False)
        n = m.run(run_id).config["every_nth"]
        print(f"\n== {run_id} (every {n}): {len(s)} targets, {len(df)} frames scored")
        print("frames by state and label:")
        print(pd.crosstab(df.state, df.label, margins=True).to_string())
        vis = df[df.state == "visible"]
        for name, g in [("all", vis), ("driving", vis[vis.driving == True]), ("standing", vis[vis.driving == False])]:  # noqa: E712
            if len(g):
                print(f"visible frames, {name}: {len(g)}; on target {np.mean(g.label == 'on_target'):.3f}, "
                      f"other {np.mean(g.label == 'other'):.3f}, lost {np.mean(g.label == 'lost'):.3f}")
        print(f"per target (mean of shares): on target {s.on_target.mean():.3f}, other {s.other.mean():.3f}; "
              f"{s.first_other_s.notna().sum()} of {len(s)} spend >= 1 s on another person")


if __name__ == "__main__":
    main()
