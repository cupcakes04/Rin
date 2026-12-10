"""M8 step 3b: the edge pair's runs (GPU for the detector and BotSort's ReID; core environment).

    uv run python dev/research/m8_edge/run.py SET      # SET: dev or test

On SET's frame set (every frame, cameras 0 and 2; the same frames SAM3 was fed from): stock yolo26n
and yolo26s, person only, then each detector's boxes through ByteTrack and BotSort. Stock settings,
except what a moving camera and seconds need:
- detector: conf 0.1 (ByteTrack's low stage starts at min_conf 0.1; lower boxes are never used),
  imgsz 768 (the 752 px frames at full size, not shrunk to 640);
- ByteTrack: camera-motion compensation on (`use_cmc`; BotSort has it on by default);
- memory: BoxMOT's default steps at the 30 fps it was tuned on (MOT17): ByteTrack 30 -> 1.0 s,
  BotSort 40 -> 1.33 s;
- BotSort's ReID: BoxMOT's stock OSNet x0.25 on the GPU.
Existing runs with the same inputs and config are reused. Run ids are printed (RESULT lines).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from rin import Master, Run
from rin.servants import boxmot, yolo

ROOT = Path(__file__).resolve().parents[3]
FRAMES = {"dev": "20261209-144404-core.sample-0876", "test": "20261209-144429-core.sample-1085"}
CHECKPOINTS = ROOT / "workspace" / "checkpoints"
DETECTORS = ("yolo26n", "yolo26s")
DETECT = {"conf": 0.1, "imgsz": 768, "classes": ["person"]}
REID = CHECKPOINTS / "boxmot" / "osnet_x0_25_msmt17.pt"
TRACKERS = {
    "bytetrack": {"tracker": "bytetrack", "settings": {"use_cmc": True}, "memory_s": 1.0},
    "botsort": {"tracker": "botsort", "settings": {}, "memory_s": 40 / 30,
                "reid_weights": REID, "reid_device": "cuda"},
}


def existing(m: Master, step: str, inputs: list[str], config: dict) -> Run | None:
    for run_id, cfg in m.sql("SELECT run_id, config FROM runs WHERE step = ? AND inputs = ? ORDER BY run_id DESC",
                             [step, inputs]).fetchall():
        if all(json.loads(cfg).get(k) == v for k, v in config.items()):
            return m.run(run_id)
    return None


def main() -> None:
    if len(sys.argv) != 2 or sys.argv[1] not in FRAMES:
        raise SystemExit(__doc__)
    which = sys.argv[1]
    m = Master(ROOT / "workspace" / "store")
    frames = m.run(FRAMES[which])
    for det in DETECTORS:
        boxes = None  # a stock detector's predict run is told apart by its model name
        for run_id, cfg in m.sql("SELECT run_id, config FROM runs WHERE step = 'yolo.predict' AND inputs = ? "
                                 "ORDER BY run_id DESC", [[frames.id]]).fetchall():
            c = json.loads(cfg)
            if m.run(run_id).info["model"] == det and all(c.get(k) == v for k, v in DETECT.items()):
                boxes = m.run(run_id)
                break
        if boxes is None:
            boxes = yolo.predict(m, CHECKPOINTS / "yolo" / f"{det}.pt", frames, **DETECT)
        print(f"RESULT {which} {det}: {boxes.id}", flush=True)
        for name, cfg in TRACKERS.items():
            match = {"tracker": cfg["tracker"], "settings": cfg["settings"], "memory_s": cfg["memory_s"]}
            tracked = existing(m, "boxmot.track", [frames.id, boxes.id], match)
            if tracked is None:
                tracked = boxmot.track(m, boxes, **cfg)
            print(f"RESULT {which} {det} {name}: {tracked.id}", flush=True)


if __name__ == "__main__":
    main()
