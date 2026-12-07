"""M7 step 3: D-46's cost table on the reference (reference.py).

    uv run python dev/research/m7_cost/cost.py motion      # motion and motion_block over 1 s on the reference (CPU)
    uv run python dev/research/m7_cost/cost.py calibrate   # ByteTrack at 1 fps against 2b's 5 fps tracks, test clips (CPU)

The plan and its pass rule: M7.md, step 3.
"""
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

import pyarrow as pa

from rin import Master, curate
from rin.servants import boxmot

HERE = Path(__file__).parent
GATE = 0.5                     # SAM3's training gate for people (D-39)
MOTION_GAP = 1.0               # seconds (3c)
TEST_CLIPS = "20261206-081926-research.m7_test_clips-8b18"   # 2b: the 24 test clips at 5 fps
TEST_SAM3 = "20261206-081935-sam3.concept-1022"
TEST_TRACKS = "20261206-090239-boxmot.track-b958"
TRACKER_1FPS = {"tracker": "bytetrack",
                "settings": {"min_conf": 0.1, "track_thresh": 0.5, "max_lost_frames": 6}}  # 6 s, as 2b's 30 at 5 fps

m = Master("workspace/store")


def existing(step: str, inputs: list[str], **config) -> str | None:
    for run_id, cfg in m.sql("SELECT run_id, config FROM runs WHERE step = ? AND inputs = ? ORDER BY run_id DESC",
                             [step, inputs]).fetchall():
        if all(json.loads(cfg).get(k) == v for k, v in config.items()):
            return run_id
    return None


def reference():
    (rid,) = [r for (r,) in m.sql("SELECT run_id FROM runs WHERE step = 'research.m7_reference'").fetchall()]
    return m.run(rid)


def motion():
    ref = reference()
    sid = existing("curate.score_frames", [ref.id], motion_gap=MOTION_GAP)
    run = m.run(sid) if sid else curate.score_frames(m, ref, ["motion", "motion_block"], motion_gap=MOTION_GAP)
    print("MOTION", run.id, flush=True)
    return run


def thin_to_1fps():
    """2b's SAM3 boxes on the test clips, on every 5th frame of the 5 fps set (the frames on screen at 0, 1, 2 s)."""
    clips = m.run(TEST_CLIPS)
    fid = existing("research.m7_test_clips_1fps", [clips.id])
    if fid:
        frames = m.run(fid)
    else:
        rows = m.sql("""SELECT s.media_id, s.frame_idx FROM frame_sets s JOIN frames f USING (media_id, frame_idx)
                        WHERE s.run_id = ? ORDER BY s.media_id, f.pts""", [clips.id]).fetchall()
        k, keep = defaultdict(int), []
        for mid, fi in rows:
            if k[mid] % 5 == 0:
                keep.append((mid, fi))
            k[mid] += 1
        with m.writer(step="research.m7_test_clips_1fps", config={"every": 5}, inputs=[clips.id]) as w:
            w.write("frame_sets", pa.table({"media_id": [a for a, _ in keep],
                                            "frame_idx": pa.array([b for _, b in keep], pa.int64()),
                                            "rank": pa.nulls(len(keep), pa.int64())}))
        frames = m.run(w.run_id)
    did = existing("research.m7_test_sam3_1fps", [frames.id])
    if did:
        return m.run(did)
    table = m.sql("""SELECT i.* EXCLUDE (run_id) FROM instances i
                     JOIN (SELECT media_id, frame_idx FROM frame_sets WHERE run_id = ?) s USING (media_id, frame_idx)
                     WHERE i.run_id = ? ORDER BY i.instance_idx""", [frames.id, TEST_SAM3]).arrow()
    if hasattr(table, "read_all"):
        table = table.read_all()
    with m.writer(step="research.m7_test_sam3_1fps", config={"from": TEST_SAM3}, inputs=[frames.id]) as w:
        w.write("instances", table)
    return m.run(w.run_id)


# Appearances are scored under both: IoU drops fast walkers (harsh on motion cuts), DIoU joins people
# (kind to every cut). Centroid linking needs the video frame passed to the tracker; not done (3e).
CANDIDATES = {
    "iou": TRACKER_1FPS,
    "diou": {"tracker": "bytetrack", "settings": {**TRACKER_1FPS["settings"], "asso_func": "diou"}},
}


def calibrate() -> None:
    results = {name: calibrate_one(cfg) for name, cfg in CANDIDATES.items()}
    (Path("workspace/research/m7_cost") / "calibrate.json").write_text(json.dumps(results, indent=1))


def calibrate_one(cfg: dict) -> dict:
    dets = thin_to_1fps()
    tid = existing("boxmot.track", [dets.id], **cfg)
    t1 = m.run(tid) if tid else boxmot.track(m, dets, **cfg)
    rows = m.sql("""SELECT a.instance_idx, a.track_id AS t1, b.track_id AS t5 FROM instances a
                    JOIN instances b ON b.run_id = ? AND b.instance_idx = a.instance_idx
                    WHERE a.run_id = ? AND a.score >= ?""", [TEST_TRACKS, t1.id, GATE]).fetchall()
    per5 = defaultdict(list)
    for _, a, b in rows:
        if b is not None:
            per5[b].append(a)
    seen = {t: v for t, v in per5.items() if len(v) >= 2}   # 5 fps tracks with 2+ boxes at the 1 fps instants
    fragments = [len({a for a in v if a is not None}) for v in seen.values()]
    untracked = [sum(a is None for a in v) / len(v) for v in seen.values()]
    whole = sum(f == 1 and u == 0 for f, u in zip(fragments, untracked))
    counted = sum(f >= 1 for f in fragments)
    # Merges: 1 fps tracks holding boxes of two or more 5 fps tracks (two people joined, or a 5 fps break).
    per1 = defaultdict(set)
    for _, a, b in rows:
        if a is not None and b is not None:
            per1[a].add(b)
    merged = sum(len(v) > 1 for v in per1.values())
    n1 = m.sql("""SELECT count(*) FROM (SELECT track_id FROM instances WHERE run_id = ? AND score >= ?
                  AND track_id IS NOT NULL GROUP BY track_id HAVING count(*) >= 2)""", [t1.id, GATE]).fetchall()[0][0]
    out = {"tracks_1fps": t1.id, "5fps_tracks_seen_at_1fps": len(seen), "1fps_tracks_2plus": n1,
           "fragments_median": statistics.median(fragments), "fragments_mean": statistics.mean(fragments),
           "whole": whole, "counted": counted, "untracked_share_mean": statistics.mean(untracked),
           "1fps_tracks_merging": merged, "1fps_tracks": len(per1)}
    print("CALIBRATE", cfg["settings"], out, flush=True)
    return out


if __name__ == "__main__":
    stage = sys.argv[1:]
    if stage == ["motion"]:
        motion()
    elif stage == ["calibrate"]:
        calibrate()
    else:
        raise SystemExit("usage: cost.py motion | calibrate")
