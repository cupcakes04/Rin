"""M7 step 4d: false alarms per idle hour (the user's yes, 2026-12-07).

    uv run python dev/research/m7_students/idle.py teacher   # SAM3 at 0.2 fps on every test-day clip (GPU, ~1 h)
    uv run python dev/research/m7_students/idle.py predict   # each method's 500-frame students (seeds 0-2) on the idle clips

Idle hours are the clips' own lengths (two are short), and idle clips of the 24 checked test clips are left out
(audit 2026-12-07 §2.4). Students are the per-camera curve's (`stream: camera`); the first run used seed 0 of the
per-day curve, 120 s per clip, and kept 6 test clips (idle.json; this run writes idle_camera.json).

Idle clip: SAM3 sees a person >= 0.5 on fewer than 2 of its 0.2 fps frames (step 3's rule). A student's boxes
>= 0.5 on idle clips, per idle hour (a clip is 2 minutes), are its false alarms, until the person looks: a real
person SAM3 missed is not one (the crops and the check page come with the report).
"""
import json
import sys

from pool import PERSON, existing, m, reuse
from rin import core
from rin.servants import sam3, yolo

FPS, GATE = 0.2, 0.5
TEST_FRAMES = "20261207-004943-human.annotate-3c62"  # the 312 checked test frames, on 24 clips
SAM3 = "workspace/checkpoints/sam3/sam3.pt"


def test_days():
    (rid,) = [r for (r,) in m.sql("SELECT run_id FROM runs WHERE step = 'core.ingest' AND config->>'split' = 'test' "
                                   "AND config->>'describe' = 'ltd_clip'").fetchall()]
    ing = m.run(rid)
    return reuse(existing("core.sample", [ing.id], fps=FPS), lambda: core.sample(m, ing, fps=FPS))


def teacher():
    frames = test_days()
    sid = existing("sam3.concept", [frames.id], prompts=PERSON)
    s = m.run(sid) if sid else sam3.concept(m, frames, prompts=PERSON, checkpoint=SAM3, score_floor=0.1, masks=False)
    print("RESULT sam3 test days", frames.id, s.id, flush=True)
    return frames, s


def idle_clips(frames, s) -> list[str]:
    rows = m.sql("""SELECT f.media_id, count(DISTINCT i.frame_idx) FILTER (WHERE i.score >= ?) AS people
                    FROM frame_sets f LEFT JOIN instances i ON i.run_id = ? AND i.media_id = f.media_id
                         AND i.frame_idx = f.frame_idx
                    WHERE f.run_id = ? GROUP BY 1""", [GATE, s.id, frames.id]).fetchall()
    test = {mid for (mid,) in m.sql("SELECT DISTINCT media_id FROM frame_sets WHERE run_id = ?", [TEST_FRAMES]).fetchall()}
    return sorted(mid for mid, people in rows if people < 2 and mid not in test)


def seconds(media: list[str]) -> float:
    """The clips' length: last frame's time plus one frame."""
    ((total,),) = m.sql("""SELECT sum(last + step) FROM (SELECT max(pts) AS last, max(pts) / (count(*) - 1) AS step
                           FROM frames WHERE list_contains(?, media_id) GROUP BY media_id)""", [media]).fetchall()
    return float(total)


def predict() -> None:
    from curve import IMGSZ_CURVE, OUT, selection, setup  # students come from curve.py
    frames, s = teacher()
    idle = idle_clips(frames, s)
    hours = seconds(idle) / 3600
    rid = existing("research.m7_idle_frames", [frames.id, s.id], without=TEST_FRAMES)
    if rid:
        idle_fs = m.run(rid)
    else:
        import pyarrow as pa
        rows = m.sql("SELECT media_id, frame_idx FROM frame_sets WHERE run_id = ? AND list_contains(?, media_id)",
                     [frames.id, idle]).fetchall()
        with m.writer(step="research.m7_idle_frames", config={"gate": GATE, "clips": len(idle), "without": TEST_FRAMES},
                      inputs=[frames.id, s.id]) as w:
            w.write("frame_sets", pa.table({"media_id": [a for a, _ in rows], "frame_idx": pa.array([b for _, b in rows], pa.int64()),
                                            "rank": pa.nulls(len(rows), pa.int64())}))
        idle_fs = m.run(w.run_id)
    out = {"idle_clips": len(idle), "idle_hours": round(hours, 3), "frames": idle_fs.id, "students": {}}
    for name in ("random_turns", "people_turns"):
        for seed in (0, 1, 2):
            (train,) = [r for (r,) in m.sql(
                "SELECT run_id FROM runs WHERE step = 'yolo.train' AND tags->>'selection' = ? AND tags->>'stream' = 'camera' "
                "AND (tags->>'imgsz')::INT = ? AND (tags->>'n')::INT = 500 AND (tags->>'seed')::INT = ?",
                [name, IMGSZ_CURVE, seed]).fetchall()]
            st = m.run(train)
            pid = existing("yolo.predict", [st.id, idle_fs.id], imgsz=IMGSZ_CURVE)
            preds = m.run(pid) if pid else yolo.predict(m, st, idle_fs, imgsz=IMGSZ_CURVE, classes=["person"])
            n = m.sql("SELECT count(*) FROM instances WHERE run_id = ? AND score >= ?", [preds.id, GATE]).fetchall()[0][0]
            out["students"][f"{name} seed {seed}"] = {"train": st.id, "predict": preds.id, "boxes": n,
                                                     "per_idle_hour": round(n / hours, 2)}
    stock = "workspace/checkpoints/yolo/yolo26s.pt"  # the baseline, at 640 (its better size on these frames, 2d)
    pid = existing("yolo.predict", [idle_fs.id], classes=["person"], imgsz=640)
    preds = m.run(pid) if pid else yolo.predict(m, stock, idle_fs, imgsz=640, classes=["person"])
    n = m.sql("SELECT count(*) FROM instances WHERE run_id = ? AND score >= ?", [preds.id, GATE]).fetchall()[0][0]
    out["students"]["stock@640"] = {"predict": preds.id, "boxes": n, "per_idle_hour": round(n / hours, 2)}
    print("IDLE", json.dumps(out), flush=True)
    (OUT / "idle_camera.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    if sys.argv[1:] == ["teacher"]:
        teacher()
    elif sys.argv[1:] == ["predict"]:
        predict()
    else:
        raise SystemExit("usage: idle.py teacher | predict")
