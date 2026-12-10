"""M8 step 1c: dev and test, by whole sequence, from survey.py's outputs (CPU, core environment).

    uv run python dev/research/m8_jrdb/split.py

A unit is a place: sequences filmed at the same place go to the same side (PLACES). Each unit's kind
comes from how much the robot drives (a second is driving when the flow on both cameras 0 and 2 is
above DRIVING_PX: only the robot's own motion moves every view at once; the threshold sits in the
valley of the two-humped distribution): driving (>= 60% of seconds), mixed (5-60%), standing (< 5%).
Within each kind, a third of the units (rounded) go to dev, drawn by SEED; the rest are test.
DROPPED sequences are then left out of both (split "dropped"): a place overlap noticed after the
draw and the ingest, where a redraw would move the pilot's sequences into test.
Writes workspace/research/m8/split.json and prints the table for the write-up.
"""

from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parents[3] / "workspace" / "research" / "m8"
SEED = 0
DRIVING_PX = 0.3
PLACES = {
    "packard": ["packard-poster-session-2019-03-20_0", "packard-poster-session-2019-03-20_1",
                "packard-poster-session-2019-03-20_2"],
    "tressider-03-16": ["tressider-2019-03-16_0", "tressider-2019-03-16_1"],
    "svl-meeting": ["svl-meeting-gates-2-2019-04-08_0", "svl-meeting-gates-2-2019-04-08_1"],
    "clark-center": ["clark-center-2019-02-28_0", "clark-center-2019-02-28_1"],
}
OUTDOOR = {"clark-center-2019-02-28_0", "clark-center-2019-02-28_1", "clark-center-intersection-2019-02-28_0",
           "gates-to-clark-2019-02-28_1", "hewlett-packard-intersection-2019-01-24_0", "huang-lane-2019-02-12_0",
           "memorial-court-2019-03-16_0", "meyer-green-2019-03-16_0", "tressider-2019-03-16_0", "tressider-2019-03-16_1"}
"""By eye on survey.py's contact sheet."""
DROPPED = {"clark-center-intersection-2019-02-28_0": "the same courtyard on the same day as clark-center (test); "
                                                     "audit 2026-12-09 §2.4"}


def main() -> None:
    motion = json.loads((OUT / "survey_motion.json").read_text())
    labels = json.loads((OUT / "survey_labels.json").read_text())
    driving = {}
    for r in motion:
        a, b = (np.array(r["cameras"][c]["series"]) for c in ("0", "2"))
        driving[r["sequence"]] = np.minimum(a, b) > DRIVING_PX
    unit_of = {s: place for place, seqs in PLACES.items() for s in seqs}
    units: dict[str, list[str]] = defaultdict(list)
    for s in sorted(driving):
        units[unit_of.get(s, s)].append(s)

    def kind(seqs: list[str]) -> str:
        share = float(np.concatenate([driving[s] for s in seqs]).mean())
        return "driving" if share >= 0.6 else "mixed" if share >= 0.05 else "standing"

    by_kind: dict[str, list[str]] = defaultdict(list)
    for u, seqs in sorted(units.items()):
        by_kind[kind(seqs)].append(u)
    rng = random.Random(SEED)
    dev_units = set()
    for k in sorted(by_kind):
        us = sorted(by_kind[k])
        dev_units |= set(rng.sample(us, round(len(us) / 3)))

    targets = defaultdict(lambda: [0, 0])  # sequence -> [all cameras, camera 0]
    seconds = {}
    for r in labels:
        targets[r["sequence"]][0] += r["targets"]
        if r["camera"] == 0:
            targets[r["sequence"]][1] += r["targets"]
            seconds[r["sequence"]] = r["seconds"]
    rows = []
    for u, seqs in sorted(units.items()):
        for s in seqs:
            split = "dropped" if s in DROPPED else "dev" if u in dev_units else "test"
            rows.append({"sequence": s, "place": u, "split": split,
                         "kind": kind(seqs), "driving_share": float(driving[s].mean()),
                         "outdoor": s in OUTDOOR, "seconds": seconds[s],
                         "targets": targets[s][0], "targets_cam0": targets[s][1]})
    (OUT / "split.json").write_text(json.dumps({"seed": SEED, "driving_px": DRIVING_PX, "sequences": rows}, indent=1))

    print("| Sequence | Split | Kind (unit) | Driving | Outdoor | Seconds | Targets (cam 0) |")
    print("|---|---|---|---|---|---|---|")
    for r in sorted(rows, key=lambda r: (r["split"], r["kind"], r["sequence"])):
        print(f"| {r['sequence']} | {r['split']} | {r['kind']} | {r['driving_share']:.0%} | "
              f"{'yes' if r['outdoor'] else 'no'} | {r['seconds']:.0f} | {r['targets']} ({r['targets_cam0']}) |")
    for sp in ("dev", "test", "dropped"):
        rs = [r for r in rows if r["split"] == sp]
        print(f"{sp}: {len(rs)} sequences, {sum(r['seconds'] for r in rs) / 60:.1f} min, "
              f"{sum(r['targets'] for r in rs)} targets ({sum(r['targets_cam0'] for r in rs)} on camera 0), "
              f"{sum(r['outdoor'] for r in rs)} outdoor, kinds {dict(sorted(__import__('collections').Counter(r['kind'] for r in rs).items()))}")


if __name__ == "__main__":
    main()
