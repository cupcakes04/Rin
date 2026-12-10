"""M7 step 2b: the 24 test clips, SAM3 "person" on them at 5 fps, and ByteTrack tracks.

    uv run python dev/research/m7_test_set/tracks.py cpu     # draw the clips (test_clips.json), the frame sets
    uv run python dev/research/m7_test_set/tracks.py gpu     # SAM3 on the clips' 5 fps frames
    uv run python dev/research/m7_test_set/tracks.py track   # ByteTrack over SAM3's boxes, and counts

Clips: full-length test-split clips (at least 2,975 frames), one per month and part of day, drawn
by seed 0. Parts by the clip's start hour, as in the probe: day 09-17, night 21-06, twilight the rest.
"""
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

import pyarrow as pa

from rin import Master, core
from rin.servants import boxmot, sam3

HERE = Path(__file__).parent
SEED = 0
FULL = 2975          # frames: 59 LTD clips are cut short (2a)
FPS = 5              # the tracker's sampling rate
TEST_EVERY = 50      # every 50th frame at 5 fps: a test frame every 10 s, 12 per clip
SAM3 = "workspace/checkpoints/sam3/sam3.pt"
PERSON = {"person": "person"}
TRACKER = {"tracker": "bytetrack", "settings": {"min_conf": 0.1, "track_thresh": 0.5},  # m7_test_set README, 2b
           "memory_s": 6.0}  # 30 steps at 5 fps, BoxMOT's default when 2b ran

m = Master("workspace/store")


def existing(step: str, inputs: list[str], **config) -> str | None:
    """The latest run of `step` on exactly these inputs whose config holds these values."""
    for run_id, cfg in m.sql("SELECT run_id, config FROM runs WHERE step = ? AND inputs = ? ORDER BY run_id DESC",
                             [step, inputs]).fetchall():
        if all(json.loads(cfg).get(k) == v for k, v in config.items()):
            return run_id
    return None


def part(hour: int) -> str:
    return "day" if 9 <= hour < 17 else "night" if hour >= 21 or hour < 6 else "twilight"


def test_ingest() -> str:
    (rid,) = [r for (r,) in m.sql("SELECT run_id FROM runs WHERE step = 'core.ingest' AND config->>'split' = 'test' "
                                   "AND config->>'describe' = 'ltd_clip'").fetchall()]
    return rid


def draw() -> list[str]:
    rows = m.sql("SELECT media_id, path, started_at, n_frames FROM media WHERE split = 'test' AND site = "
                 "'ltd/aalborg-harbour' AND n_frames >= ? ORDER BY path", [FULL]).fetchall()
    cells = defaultdict(list)
    for media_id, path, started, _ in rows:
        cells[(started.strftime("%Y-%m"), part(started.hour))].append((media_id, path))
    rng = random.Random(SEED)
    picked = []
    for key in sorted(cells):
        media_id, path = rng.choice(cells[key])
        picked.append({"month": key[0], "part": key[1], "media_id": media_id, "path": path})
    if len(picked) != 24:
        raise ValueError(f"expected 8 months x 3 parts = 24 cells, got {len(picked)}: {sorted(cells)}")
    out = HERE / "test_clips.json"
    if out.exists() and json.loads(out.read_text()) != picked:
        raise ValueError(f"{out} exists and differs from this draw: delete it on purpose to redraw")
    out.write_text(json.dumps(picked, indent=1) + "\n")
    return [p["media_id"] for p in picked]


def subset(source, step: str, keep: list[tuple[str, int]], **config):
    rid = existing(step, [source.id], **config)
    if rid:
        return m.run(rid)
    with m.writer(step=step, config=config, inputs=[source.id]) as w:
        w.write("frame_sets", pa.table({"media_id": [k[0] for k in keep], "frame_idx": [k[1] for k in keep],
                                        "rank": pa.nulls(len(keep), pa.int64())}))
    return m.run(w.run_id)


def cpu() -> dict:
    media = draw()
    ing = m.run(test_ingest())
    sid = existing("core.sample", [ing.id], fps=FPS)
    every = m.run(sid) if sid else core.sample(m, ing, fps=FPS)
    rows = m.sql("""SELECT s.media_id, s.frame_idx FROM frame_sets s JOIN frames f USING (media_id, frame_idx)
                    WHERE s.run_id = ? AND list_contains(?, s.media_id) ORDER BY s.media_id, f.pts""",
                 [every.id, media]).fetchall()
    clips = subset(every, "research.m7_test_clips", rows, media=sorted(media))
    k = defaultdict(int)
    test = []
    for mid, fi in rows:
        if k[mid] % TEST_EVERY == 0:
            test.append((mid, fi))
        k[mid] += 1
    frames = subset(clips, "research.m7_test_frames", test, every=TEST_EVERY)
    print("CLIPS", clips.id, len(rows), "frames; TEST FRAMES", frames.id, len(test), flush=True)
    return {"clips": clips, "frames": frames}


def gpu(c: dict):
    rid = existing("sam3.concept", [c["clips"].id], prompts=PERSON)
    return m.run(rid) if rid else sam3.concept(m, c["clips"], prompts=PERSON, checkpoint=SAM3,
                                               score_floor=0.1, masks=False)


def track(c: dict) -> None:
    dets = gpu(c) if existing("sam3.concept", [c["clips"].id], prompts=PERSON) else None
    if dets is None:
        raise RuntimeError("run `gpu` first")
    rid = existing("boxmot.track", [dets.id], **TRACKER)
    tracked = m.run(rid) if rid else boxmot.track(m, dets, **TRACKER)
    print("SAM3", dets.id, "TRACKS", tracked.id, flush=True)
    # Per clip: tracks, boxes >= 0.5 in a track or not, and the same on the test frames.
    print(m.sql("""
        WITH i AS (SELECT * FROM instances WHERE run_id = ?),
             t AS (SELECT media_id, frame_idx FROM frame_sets WHERE run_id = ?)
        SELECT d.path[-28:] AS clip, count(DISTINCT i.track_id) AS tracks,
               count(*) FILTER (WHERE i.score >= 0.5) AS boxes_05,
               count(*) FILTER (WHERE i.score >= 0.5 AND i.track_id IS NULL) AS untracked_05,
               count(*) FILTER (WHERE i.score >= 0.5 AND t.media_id IS NOT NULL) AS test_boxes_05,
               count(*) FILTER (WHERE i.score >= 0.5 AND t.media_id IS NOT NULL AND i.track_id IS NULL) AS test_untracked_05
        FROM i JOIN media d USING (media_id) LEFT JOIN t USING (media_id, frame_idx)
        GROUP BY d.path ORDER BY d.path""", [tracked.id, c["frames"].id]).df().to_string(), flush=True)


if __name__ == "__main__":
    c = cpu()
    if sys.argv[1] == "gpu":
        print("RESULT sam3", gpu(c).id, flush=True)
    elif sys.argv[1] == "track":
        track(c)
