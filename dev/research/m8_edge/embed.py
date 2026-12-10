"""M8 step 3e: ReID fingerprints of the edge pair's tracked boxes (GPU, core environment).

    uv run python dev/research/m8_edge/embed.py EDGE_RUN

Every tracked box of EDGE_RUN (a boxmot.track run) gets BoxMOT's stock OSNet vector
(boxmot.embed_boxes), for the appearance follower in handoff.py. Reuses an existing run.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from rin import Master
from rin.servants import boxmot

ROOT = Path(__file__).resolve().parents[3]
REID = ROOT / "workspace" / "checkpoints" / "boxmot" / "osnet_x0_25_msmt17.pt"
WHERE = "track_id IS NOT NULL"

if len(sys.argv) != 2:
    raise SystemExit(__doc__)
m = Master(ROOT / "workspace" / "store")
edge = m.run(sys.argv[1])
run = None
for run_id, cfg in m.sql("SELECT run_id, config FROM runs WHERE step = 'boxmot.embed_boxes' AND list_contains(inputs, ?)",
                         [edge.id]).fetchall():
    if json.loads(cfg)["where"] == WHERE:
        run = m.run(run_id)
if run is None:
    run = boxmot.embed_boxes(m, edge, where=WHERE, reid_weights=REID, reid_device="cuda")
print(f"RESULT embed {edge.id}: {run.id}", flush=True)
