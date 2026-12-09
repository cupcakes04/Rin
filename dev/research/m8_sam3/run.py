"""M8 step 2: SAM3 holds pointed people (GPU runs). Core environment:

    uv run python dev/research/m8_sam3/run.py smoke           # 2 targets, 60 frames each: the chain works?
    uv run python dev/research/m8_sam3/run.py pilot N SELECTION STRIDE
        # 2d: the pilot's targets, every N-th frame, the tracker's memory "recent" or "present", stride

The pilot: dev's forbes-cafe and memorial-court, cameras 0 and 2, every target (targets.py's rule).
Run ids are printed and listed in the write-up.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import targets as target_rule  # noqa: E402

from rin import Master  # noqa: E402
from rin.servants import sam3  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
TRUTH = "20261209-150953-truth.jrdb-8b80"            # all five cameras
FRAMES = "20261209-144404-core.sample-0876"          # dev (val): every frame, cameras 0 and 2
MODEL_DIR = ROOT / "workspace" / "checkpoints" / "sam3" / "sam3-hf"
CHECKPOINT = ROOT / "workspace" / "checkpoints" / "sam3" / "sam3.pt"
PILOT = ("jrdb/forbes-cafe-2019-01-22_0", "jrdb/memorial-court-2019-03-16_0")


def pilot_targets(m: Master) -> list[dict]:
    media = [r for (r,) in m.sql("SELECT media_id FROM media WHERE list_contains(?, site) AND camera IN ('image_0', 'image_2')",
                                 [list(PILOT)]).fetchall()]
    return target_rule.build(m, m.run(TRUTH), media)


def main() -> None:
    m = Master(ROOT / "workspace" / "store")
    found = pilot_targets(m)
    if sys.argv[1] == "smoke":
        chosen = [t | {"stop_frame": min(t["stop_frame"], t["point_frame"] + 59)} for t in found[:2]]
        sam3.stream(m, m.run(FRAMES), chosen, model_dir=MODEL_DIR, image_checkpoint=CHECKPOINT, every_nth=1,
                    memory_frame_selection="present", memory_stride_frames=1)
    elif sys.argv[1] == "pilot":
        n, selection, stride = int(sys.argv[2]), sys.argv[3], int(sys.argv[4])
        for t in found:  # each target must keep a frame to track at this stride
            if t["stop_frame"] < t["point_frame"] + n:
                raise ValueError(f"target {t['target']} is too short for every {n}")
        print(f"RESULT targets {len(found)}", flush=True)
        run = sam3.stream(m, m.run(FRAMES), found, model_dir=MODEL_DIR, image_checkpoint=CHECKPOINT, every_nth=n,
                          memory_frame_selection=selection, memory_stride_frames=stride)
        print(f"RESULT pilot every {n}, memory {selection}/{stride}: {run.id}", flush=True)
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
