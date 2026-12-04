"""M6 step 5a: a person's check of 300 person crops from the pool, vest and hard hat (D-45, M6.md).

    uv run python dev/research/m6_ppe_teacher/crops.py view    # draw the boxes, build the viewer
    uv run --project src/rin/viewer fiftyone app launch m6_ppe_check   # the person sets each box's class
    uv run python dev/research/m6_ppe_teacher/crops.py file    # file the checked prefix, count per scene

`view`: from the dataset's person boxes on the pool candidates, at least 64 px tall: 30 per scene
(10 scenes), each a different person (camera and track id), up to 3 per frame, frames in a random
order; the frames ranked in turns over the scenes. Written as one run (step `research.m6_ppe_draw`:
the frames, ranked, and the boxes picked), which the view starts from, every box as `person`.
No SAM3 layer: the answers mustn't lean on a teacher.

The person sets each drawn box's class and tags the frame "done":
    person    neither a vest nor a hard hat
    vest      reflective stripes on the torso (vest or jacket), no hard hat
    hat       a hard hat, no vest
    vest_hat  both
    unsure    either one can't be told, or the box isn't a whole enough person
A cap is not a hard hat. A box that isn't a person (an arm, a hidden person) may be deleted.
Boxes the person adds are kept and counted, though they aren't part of the random draw.

`file`: the frames tagged "done" must be the first k of the ranking (the checked frames are then
themselves a random sample, D-28); boxes deleted, and boxes added (no drawn box within IoU 0.9),
are counted.
"""
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import pyarrow as pa

from rin import Master, human, viewer

CANDS = "20261128-160352-curate.dedupe-c39b"   # the pool's candidates (M5)
TRUTH = "20261202-014739-truth.smartspaces-0743"  # the dataset's boxes on them
PER_SCENE, PER_FRAME, MIN_H, SEED = 30, 3, 64, 0
VIEW, FIELD = "m6_ppe_check", "checked"
CLASSES = ("person", "vest", "hat", "vest_hat", "unsure")
SCENE = r"(MTMC_Tracking_\d+/\w+/Warehouse_\d+)"

m = Master("workspace/store")


def existing(step: str, inputs: list[str], **config) -> str | None:
    """The latest run of `step` on exactly these inputs whose config holds these values."""
    for run_id, cfg in m.sql("SELECT run_id, config FROM runs WHERE step = ? AND inputs = ? ORDER BY run_id DESC",
                             [step, inputs]).fetchall():
        if all(json.loads(cfg).get(k) == v for k, v in config.items()):
            return run_id
    return None


def draw():
    config = {"per_scene": PER_SCENE, "per_frame": PER_FRAME, "min_height": MIN_H, "seed": SEED, "class": "person"}
    run_id = existing("research.m6_ppe_draw", [CANDS, TRUTH], **config)
    if run_id:
        return m.run(run_id)
    boxes = m.sql(f"""SELECT regexp_extract(d.path, '{SCENE}', 1) AS scene, i.media_id, i.frame_idx, i.track_id,
                             i.instance_idx
                      FROM instances i JOIN media d USING (media_id)
                      WHERE i.run_id = ? AND i.class = 'person' AND (i.y1 - i.y0) * d.height >= ?
                      ORDER BY scene, i.media_id, i.frame_idx, i.instance_idx""", [TRUTH, MIN_H]).df()
    if boxes["scene"].eq("").any():
        raise ValueError("A pool video's path doesn't name its scene")
    rng = np.random.default_rng(SEED)
    picked, frames_by_scene = [], {}
    for scene, group in boxes.groupby("scene", sort=True):
        frames = list(group.groupby(["media_id", "frame_idx"]).groups.items())
        order = rng.permutation(len(frames))
        seen, chosen, n = set(), [], 0
        for k in order:
            (media_id, frame_idx), idx = frames[k]
            rows = group.loc[idx]
            rows = rows[[(media_id, t) not in seen for t in rows["track_id"]]]
            take = rows.iloc[rng.permutation(len(rows))[:min(PER_FRAME, PER_SCENE - n)]]
            if take.empty:
                continue
            seen.update((media_id, t) for t in take["track_id"])
            picked += take["instance_idx"].tolist()
            chosen.append((media_id, int(frame_idx)))
            n += len(take)
            if n == PER_SCENE:
                break
        if n < PER_SCENE:
            raise ValueError(f"{scene}: only {n} different people ≥ {MIN_H} px, {PER_SCENE} asked")
        frames_by_scene[scene] = chosen
    ranked = []  # in turns over the scenes
    for k in range(max(len(v) for v in frames_by_scene.values())):
        ranked += [v[k] for v in frames_by_scene.values() if k < len(v)]
    table = m.sql("SELECT * EXCLUDE (run_id) FROM instances WHERE run_id = ? AND list_contains(?, instance_idx)",
                  [TRUTH, picked]).to_arrow_table()
    with m.writer(step="research.m6_ppe_draw", inputs=[CANDS, TRUTH], config=config) as w:
        w.write("frame_sets", pa.table({"media_id": [f[0] for f in ranked],
                                        "frame_idx": pa.array([f[1] for f in ranked], pa.int64()),
                                        "rank": pa.array(range(len(ranked)), pa.int64())}))
        w.write("instances", table)
    run = m.run(w.run_id)
    print(f"DRAW {run.id}: {len(picked)} boxes on {len(ranked)} frames", flush=True)
    return run


def view() -> None:
    drawn = draw()
    viewer.show(m, drawn, name=VIEW, draw=FIELD, classes=CLASSES, start_from=drawn, start_above=0.0)


def iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def file() -> None:
    drawn = draw()
    with tempfile.TemporaryDirectory() as tmp:
        seen = viewer.drawn_boxes(VIEW, FIELD, Path(tmp))
    rank = {(a, b): r for a, b, r in m.sql("SELECT media_id, frame_idx, rank FROM frame_sets WHERE run_id = ?",
                                           [drawn.id]).fetchall()}
    done = sorted(rank[(f["media_id"], f["frame_idx"])] for f in seen["frames"] if "done" in f["tags"])
    if not done:
        raise ValueError(f"No frame of {VIEW} is tagged done")
    if done != list(range(len(done))):
        gaps = sorted(set(range(done[-1] + 1)) - set(done))
        raise ValueError(f"The {len(done)} done frames aren't the first {len(done)} of the ranking: "
                         f"ranks {gaps[:10]} are not done. Tag them, or untag the later ones")
    start = {}
    for media_id, frame_idx, x0, y0, x1, y1 in m.sql(
            "SELECT media_id, frame_idx, x0, y0, x1, y1 FROM instances WHERE run_id = ?", [drawn.id]).fetchall():
        start.setdefault((media_id, frame_idx), []).append((x0, y0, x1, y1))
    deleted = added = 0
    for f in seen["frames"]:
        if "done" not in f["tags"]:
            continue
        key = (f["media_id"], f["frame_idx"])
        boxes = [(x, y, x + w, y + h) for x, y, w, h in (b["xywh"] for b in f["boxes"])]
        new = [d for d in boxes if not any(iou(b, d) >= 0.9 for b in start[key])]
        added += len(new)
        deleted += len(start[key]) - (len(boxes) - len(new))
        bad = [b["class"] for b in f["boxes"] if b["class"] not in CLASSES]
        if bad:
            raise ValueError(f"Frame {key}: classes {bad} aren't in {CLASSES}")
    checked = human.annotate(m, drawn, view=VIEW, field=FIELD, who="nic", crowd_class=None)
    print(f"CHECKED {checked.id}: {len(done)} frames (ranks 0-{done[-1]}), {deleted} drawn boxes deleted (not a person), "
          f"{added} boxes the person drew (kept: real people, but not part of the random draw)")
    counts = m.sql(f"""SELECT regexp_extract(d.path, '{SCENE}', 1) AS scene, count(*) AS boxes,
                              count(*) FILTER (WHERE class IN ('vest', 'vest_hat')) AS vest,
                              count(*) FILTER (WHERE class IN ('hat', 'vest_hat')) AS hat,
                              count(*) FILTER (WHERE class = 'unsure') AS unsure
                       FROM instances i JOIN media d USING (media_id) WHERE i.run_id = ?
                       GROUP BY 1 ORDER BY 1""", [checked.id]).df()
    print(counts.to_string(index=False))
    print("ALL", counts[["boxes", "vest", "hat", "unsure"]].sum().to_dict())


if __name__ == "__main__":
    {"view": view, "file": file}[sys.argv[1]]()
