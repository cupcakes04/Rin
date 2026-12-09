"""M8 step 1: JRDB's camera videos into the store, every frame sampled, and JRDB's truth on them (CPU).

    uv run python dev/research/m8_jrdb/store.py ingest 0 2      # the cameras given, both splits
    uv run python dev/research/m8_jrdb/store.py truth           # truth.jrdb on every JRDB frame set

ingest: per split (dev is ingested as `val`, the set settings are picked on, D-31; test as `test`), the
        cameras' MP4s made by dev/scripts/encode_jrdb.sh, `site=jrdb/<sequence>`, `camera=image_<n>`,
        then `core.sample` at 15 fps (every frame). Cameras can arrive in batches: each batch is its
        own ingest and sample.
truth:  `truth.jrdb` on the union of every sample run over JRDB media.
Run ids are printed; the write-up lists them.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from rin import Master, core, curate, truth

ROOT = Path(__file__).resolve().parents[3]
MP4 = ROOT / "workspace" / "media" / "jrdb" / "mp4"
SPLIT = ROOT / "workspace" / "research" / "m8" / "split.json"
STORE_SPLIT = {"dev": "val", "test": "test"}


def describe(path: Path) -> dict:
    return {"site": f"jrdb/{path.parent.name}", "camera": path.stem}


def ingest(m: Master, cameras: list[int]) -> None:
    rows = json.loads(SPLIT.read_text())["sequences"]
    for ours, store_split in STORE_SPLIT.items():
        files = [MP4 / r["sequence"] / f"image_{c}.mp4" for r in rows if r["split"] == ours for c in cameras]
        missing = [f for f in files if not f.exists()]
        if missing:
            raise FileNotFoundError(f"not encoded yet: {missing[:3]} (and {len(missing) - 3} more)" if len(missing) > 3
                                    else f"not encoded yet: {missing}")
        run = core.ingest(m, files, split=store_split, describe=describe)
        frames = core.sample(m, run, fps=15)
        print(f"{ours} ({store_split}), cameras {cameras}: ingest {run.id}, every frame {frames.id} ({len(frames)})")


def truth_runs(m: Master) -> None:
    samples = [r for (r,) in m.sql(
        """SELECT DISTINCT s.run_id FROM frame_sets s JOIN media d ON d.media_id = s.media_id
           JOIN runs r ON r.run_id = s.run_id
           WHERE d.path LIKE 'media/jrdb/%' AND r.step = 'core.sample' ORDER BY 1""").fetchall()]
    frames = m.run(samples[0]) if len(samples) == 1 else curate.union(m, [m.run(s) for s in samples])
    run = truth.jrdb(m, frames)
    print(f"samples {samples} -> frames {frames.id} ({len(frames)}) -> truth {run.id}")


if __name__ == "__main__":
    m = Master(ROOT / "workspace" / "store")
    if sys.argv[1] == "ingest":
        ingest(m, [int(c) for c in sys.argv[2:]])
    elif sys.argv[1] == "truth":
        truth_runs(m)
    else:
        raise SystemExit(__doc__)
