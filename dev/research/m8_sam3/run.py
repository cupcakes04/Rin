"""M8 step 2: SAM3 holds pointed people (GPU runs). Core environment:

    uv run python dev/research/m8_sam3/run.py SET N SELECTION STRIDE
        # every target of SET, every N-th frame, the tracker's memory "recent" or "present", stride

SET is `dev` (2e: dev's sequences in split.json, the dropped one left out), `pilot` (the targets of
dev's forbes-cafe and memorial-court, for every-frame runs) or `test` (2f: test's sequences, scored
once). Cameras 0 and 2, targets by targets.py's rule. Run ids are printed and listed in the write-up.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import targets as target_rule  # noqa: E402

from rin import Master  # noqa: E402
from rin.servants import sam3  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
TRUTH = "20261209-150953-truth.jrdb-8b80"  # all five cameras
FRAMES = {"val": "20261209-144404-core.sample-0876",   # dev: every frame, cameras 0 and 2
          "test": "20261209-144429-core.sample-1085"}  # test: every frame, cameras 0 and 2
SPLIT = ROOT / "workspace" / "research" / "m8" / "split.json"
MODEL_DIR = ROOT / "workspace" / "checkpoints" / "sam3" / "sam3-hf"
CHECKPOINT = ROOT / "workspace" / "checkpoints" / "sam3" / "sam3.pt"
PILOT = ("forbes-cafe-2019-01-22_0", "memorial-court-2019-03-16_0")
STORE_SPLIT = {"dev": "val", "pilot": "val", "test": "test"}


def targets_of(m: Master, which: str) -> list[dict]:
    rows = json.loads(SPLIT.read_text())["sequences"]
    seqs = list(PILOT) if which == "pilot" else [r["sequence"] for r in rows if r["split"] == which]
    media = m.sql("SELECT media_id, split FROM media WHERE list_contains(?, site) AND camera IN ('image_0', 'image_2')",
                  [[f"jrdb/{s}" for s in seqs]]).fetchall()
    wrong = [mid for mid, split in media if split != STORE_SPLIT[which]]
    if wrong or len(media) != 2 * len(seqs):
        raise RuntimeError(f"{which}: {len(media)} media for {len(seqs)} sequences, {len(wrong)} in the wrong split")
    return target_rule.build(m, m.run(TRUTH), [mid for mid, _ in media])


def main() -> None:
    if len(sys.argv) != 5 or sys.argv[1] not in STORE_SPLIT:
        raise SystemExit(__doc__)
    which, n, selection, stride = sys.argv[1], int(sys.argv[2]), sys.argv[3], int(sys.argv[4])
    m = Master(ROOT / "workspace" / "store")
    found = targets_of(m, which)
    for t in found:  # each target must keep a frame to track at this stride
        if t["stop_frame"] < t["point_frame"] + n:
            raise ValueError(f"target {t['target']} is too short for every {n}")
    print(f"TARGETS {which}: {len(found)}", flush=True)
    run = sam3.stream(m, m.run(FRAMES[STORE_SPLIT[which]]), found, model_dir=MODEL_DIR, image_checkpoint=CHECKPOINT,
                      every_nth=n, memory_frame_selection=selection, memory_stride_frames=stride, clean_masks=True)
    print(f"RESULT {which} every {n}, memory {selection}/{stride}: {run.id}", flush=True)


if __name__ == "__main__":
    main()
