"""M8 step 2e: settings side by side, on the targets every run shares (CPU, core environment).

    uv run python dev/research/m8_sam3/compare.py RUN_ID [RUN_ID ...]

A run is a sam3.stream run or an m8_handoff run (the edge pair, handed off and maybe re-anchored).

Scores each run (score.py: every frame, SAM3's box held between the frames it was fed) and keeps the
(target, point frame) pairs every run has. One row per run:
- on target, visible frames: per target (each pointed person counts once, the pick rule's number),
  per frame, and on the frames fed only;
- on another person while the target is out of view (hidden or absent), per target;
- targets spending >= 1 s on another person; targets losing theirs for >= 1 s while visible, and how
  many of those come back.
Intervals: 2,000 draws resampling whole sequences (the same draws for every run), so the second
table's differences against the first run are paired. A third table splits on target by camera (per
target) and by whether the robot drives (per visible frame: a target's seconds can be both).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from score import ROOT, score, summary  # noqa: E402

from rin import Master  # noqa: E402

DRAWS = 2000


CAMERAS = ("image_0", "image_2")


def label(m: Master, run_id: str) -> str:
    """What a row is: SAM3 at a feed rate and memory, or an edge pair and its re-anchoring."""
    run = m.run(run_id)
    if run.step == "sam3.stream":
        return (f"SAM3 every {run.config['every_nth']}, "
                f"{run.config['memory_frame_selection']}/{run.config['memory_stride_frames']}")
    if run.step == "research.m8_handoff":
        edge = m.run(run.inputs[0])
        detector = m.run([i for i in edge.inputs if m.run(i).step == "yolo.predict"][0]).info["model"]
        n = run.config["anchor_every"]
        tuned = ", ".join(f"{k} {v}" for k, v in edge.config["settings"].items() if k != "use_cmc")
        pair = f"{detector} + {edge.config['tracker']} ({tuned + ', ' if tuned else ''}memory {edge.config['memory_s']:.3g} s)"
        follow = run.config.get("follow")
        let_go = run.config.get("let_go_on")
        return (f"{pair}, " + (f"SAM3 every {n}" if n else "never re-anchored")
                + (f", let go on {let_go}" if let_go else "")
                + (f", following by {follow['by']}" if follow else "")
                + (f" (tau {follow['tau']})" if follow and "tau" in follow else ""))
    raise TypeError(f"{run_id} is a {run.step} run; compare takes sam3.stream and research.m8_handoff runs")


def seconds_per_frame(m: Master, run_id: str) -> str:
    found = dict(m.sql("SELECT name, value FROM metrics WHERE run_id = ?", [run_id]).fetchall())
    return f"{found['seconds_per_frame_median']:.3f}" if "seconds_per_frame_median" in found else "–"


def stats(df: pd.DataFrame, s: pd.DataFrame) -> dict[str, float]:
    vis = df[df.state == "visible"]
    out = {"per_target": s.on_target.mean(), "per_frame": np.mean(vis.label == "on_target"),
           "fed": np.mean(vis[vis.fed].label == "on_target"), "out_of_view_other": s.other_out_of_view.mean()}
    for cam in CAMERAS:
        out[cam] = s[s.camera == cam].on_target.mean()
    for name, flag in (("driving", True), ("standing", False)):
        g = vis[vis.driving == flag]  # noqa: E712
        out[name] = np.mean(g.label == "on_target") if len(g) else np.nan
    return out


def main() -> None:
    m = Master(ROOT / "workspace" / "store")
    runs = sys.argv[1:]
    pairs = None
    for r in runs:
        mine = {(t["target"], t["point_frame"]) for t in m.run(r).config["targets"]}
        pairs = mine if pairs is None else pairs & mine
    keep = {tg for tg, _ in pairs}
    scored = {}
    for r in runs:
        df = score(m, r)
        df = df[df.target.isin(keep)]
        scored[r] = (df, summary(df))
    seqs = sorted(scored[runs[0]][0].sequence.unique())
    print(f"{len(keep)} targets in every run, {len(seqs)} sequences\n")
    rng = np.random.default_rng(0)
    draws = [rng.choice(seqs, len(seqs)) for _ in range(DRAWS)]
    boot = {}
    for r in runs:
        df, s = scored[r]
        by_seq = {q: (df[df.sequence == q], s[s.sequence == q]) for q in seqs}
        boot[r] = pd.DataFrame([stats(pd.concat([by_seq[q][0] for q in d]), pd.concat([by_seq[q][1] for q in d]))
                                for d in draws])

    def ci(x: pd.Series) -> str:
        lo, hi = np.percentile(x.dropna(), [2.5, 97.5])
        return f"[{lo:.3f}, {hi:.3f}]"

    print("| setting | SAM3 s/frame | on target, per target [95%] | per frame | fed frames only | "
          "other while out of view [95%] | >= 1 s on another | lost >= 1 s, came back |")
    print("|---|---|---|---|---|---|---|---|")
    for r in runs:
        df, s = scored[r]
        st = stats(df, s)
        print(f"| {label(m, r)} | {seconds_per_frame(m, r)} "
              f"| {st['per_target']:.3f} {ci(boot[r].per_target)} | {st['per_frame']:.3f} | {st['fed']:.3f} "
              f"| {st['out_of_view_other']:.3f} {ci(boot[r].out_of_view_other)} | {s.first_other_s.notna().sum()} of {len(s)} "
              f"| {s.lost_1s.sum()}, {s.came_back.sum()} |")
    ref = runs[0]
    print(f"\nPaired differences against {ref} (each run minus it): the difference itself, and its 95% interval "
          "from the same sequence draws:\n")
    print("| setting | on target, per target | other while out of view |")
    print("|---|---|---|")
    st_ref = stats(*scored[ref])
    for r in runs[1:]:
        d, st = boot[r] - boot[ref], stats(*scored[r])
        print(f"| {label(m, r)} "
              f"| {st['per_target'] - st_ref['per_target']:+.3f} {ci(d.per_target)} "
              f"| {st['out_of_view_other'] - st_ref['out_of_view_other']:+.3f} {ci(d.out_of_view_other)} |")
    print("\nOn target by camera (per target) and by robot motion (per visible frame), [95%]:\n")
    print("| setting | " + " | ".join(f"{c} [95%]" for c in CAMERAS) + " | driving [95%] | standing [95%] |")
    print("|---|" + "---|" * (len(CAMERAS) + 2))
    for r in runs:
        st = stats(*scored[r])
        cells = [f"{st[k]:.3f} {ci(boot[r][k])}" for k in (*CAMERAS, "driving", "standing")]
        print(f"| {label(m, r)} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
