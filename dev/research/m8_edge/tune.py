"""M8 step 3d: a small tuning grid for ByteTrack on dev (CPU, core environment).

    uv run python dev/research/m8_edge/tune.py         # the grid on dev
    uv run python dev/research/m8_edge/tune.py test    # dev's pick on test, scored once

Stock ByteTrack loses the pointed person while they are partly hidden: their boxes then score low
(median 0.30), and a lost track only comes back from a box scoring track_thresh (0.6) or more. So
two settings, a coarse grid, nothing else: track_thresh 0.6 (stock), 0.45, 0.3; memory 1 s (stock at
30 fps) and 3 s. yolo26s's dev boxes, camera-motion compensation on as in 3b. Each config is handed
off never re-anchored and re-anchored at SAM3 every 8th, 15th frame (0.5 s, 1 s; dev's SAM3 runs).
Prints RESULT lines (edge run, then the hand-off runs) for compare.py and ceiling.py.
`test`: PICKED (dev's answer by M8.md's rule) on test's yolo26s boxes, handed off never re-anchored
and at SAM3 every 3rd, 8th, 15th, 30th frame, as 3b/3c did for the stock pair.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from handoff import handoff  # noqa: E402
from run import ROOT, existing  # noqa: E402

from rin import Master  # noqa: E402
from rin.servants import boxmot  # noqa: E402

BOXES = "20261210-095528-yolo.predict-2110"  # yolo26s on dev, 3b
PICK = "20261209-211054-sam3.stream-83e9"    # dev's targets (SAM3 every 3rd frame, the step-2 pick)
LOOKS = {8: "20261209-232449-sam3.stream-ec8c", 15: "20261209-234017-sam3.stream-fc0a"}
GRID = [(thresh, memory) for thresh in (0.6, 0.45, 0.3) for memory in (1.0, 3.0)]
PICKED = (0.3, 1.0)  # dev's answer (M8.md, 3d)
TEST = {"boxes": "20261210-104019-yolo.predict-031f", "pick": "20261210-000103-sam3.stream-cc86",
        "looks": {3: "20261210-000103-sam3.stream-cc86", 8: "20261210-020401-sam3.stream-5618",
                  15: "20261210-025023-sam3.stream-e439", 30: "20261210-031524-sam3.stream-9d9c"}}


def main() -> None:
    m = Master(ROOT / "workspace" / "store")
    on_test = sys.argv[1:] == ["test"]
    if sys.argv[1:] not in ([], ["test"]):
        raise SystemExit(__doc__)
    boxes = m.run(TEST["boxes"] if on_test else BOXES)
    pick, looks = (TEST["pick"], TEST["looks"]) if on_test else (PICK, LOOKS)
    frames = boxes.inputs[0]
    for thresh, memory in [PICKED] if on_test else GRID:
        cfg = {"tracker": "bytetrack", "settings": {"use_cmc": True, "track_thresh": thresh}, "memory_s": memory}
        if thresh == 0.6:  # the stock threshold: 3b's run (settings without it) when the memory matches
            stock = {**cfg, "settings": {"use_cmc": True}}
            tracked = existing(m, "boxmot.track", [frames, boxes.id], stock)
        else:
            tracked = None
        if tracked is None:
            tracked = existing(m, "boxmot.track", [frames, boxes.id], cfg)
        if tracked is None:
            tracked = boxmot.track(m, boxes, **cfg)
        print(f"RESULT edge track_thresh {thresh}, memory {memory} s: {tracked.id}", flush=True)
        runs = [handoff(m, tracked, m.run(pick), anchor=False)]
        runs += [handoff(m, tracked, m.run(looks[n]), anchor=True) for n in looks]
        for r in runs:
            print(f"RESULT handoff track_thresh {thresh}, memory {memory} s, anchor {r.config['anchor_every']}: {r.id}",
                  flush=True)


if __name__ == "__main__":
    main()
