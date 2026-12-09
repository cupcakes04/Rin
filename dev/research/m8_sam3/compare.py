"""M8 step 2d: the feed rate n against how well SAM3 holds the target, on the targets every run shares.

    uv run python dev/research/m8_sam3/compare.py RUN_ID [RUN_ID ...]

Scores each run (score.py), keeps the (target, point frame) pairs present in every run and allowed by
the current target rule, and prints one row per run: visible frames on target, on another person,
lost; the same split by robot driving or standing; targets spending >= 1 s on another person.
Intervals: 1,000 draws resampling targets (the pilot has two sequences, too few to resample).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from score import ROOT, current_rule, score, summary  # noqa: E402

from rin import Master  # noqa: E402


def main() -> None:
    m = Master(ROOT / "workspace" / "store")
    runs = sys.argv[1:]
    pairs = None
    for r in runs:
        mine = {(t["target"], t["point_frame"]) for t in m.run(r).config["targets"]} & current_rule(m, r)
        pairs = mine if pairs is None else pairs & mine
    keep = {tg for tg, _ in pairs}
    print(f"{len(keep)} targets in every run\n")
    print("| every n | memory | s/frame | visible frames | on target [95%] | other | lost | on target, driving / standing | >= 1 s on another |")
    print("|---|---|---|---|---|---|---|---|---|")
    rng = np.random.default_rng(0)
    for r in runs:
        run = m.run(r)
        df = score(m, r)
        df = df[df.target.isin(keep)]
        vis = df[df.state == "visible"]
        per = vis.groupby("target").label.agg(lambda x: (x == "on_target").sum()).reindex(sorted(keep), fill_value=0)
        tot = vis.groupby("target").size().reindex(sorted(keep), fill_value=0)
        draws = [per.values[i].sum() / tot.values[i].sum()
                 for i in (rng.integers(0, len(keep), len(keep)) for _ in range(1000))]
        lo, hi = np.percentile(draws, [2.5, 97.5])
        s = summary(df)
        spf = dict(m.sql("SELECT name, value FROM metrics WHERE run_id = ?", [r]).fetchall())["seconds_per_frame_median"]
        drv, std = vis[vis.driving == True], vis[vis.driving == False]  # noqa: E712
        # runs from before the engine had the setting ran Transformers' own tracker: "recent", stride 1
        memory = (f"{run.config['memory_frame_selection']}/{run.config['memory_stride_frames']}"
                  if "memory_frame_selection" in run.config else "recent/1 (Transformers', before the setting)")
        print(f"| {run.config['every_nth']} | {memory} | {spf:.3f} | {len(vis)} | {np.mean(vis.label == 'on_target'):.3f} "
              f"[{lo:.3f}, {hi:.3f}] | {np.mean(vis.label == 'other'):.3f} | {np.mean(vis.label == 'lost'):.3f} | "
              f"{np.mean(drv.label == 'on_target'):.3f} / {np.mean(std.label == 'on_target'):.3f} | "
              f"{s.first_other_s.notna().sum()} of {len(s)} |")


if __name__ == "__main__":
    main()
