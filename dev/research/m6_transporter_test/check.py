"""M6 step 1: the Transporter test set, a person's check of random W015 frames (D-30, D-42, D-45).

    uv run python dev/research/m6_transporter_test/check.py view   # draw, dataset boxes, build the viewer
    uv run --project src/rin/viewer fiftyone app launch m6_transporter_check   # the person checks
    uv run python dev/research/m6_transporter_test/check.py file    # file the checked prefix, export COCO

`view`: 600 frames drawn at random, in a ranked order, from W015's 2 fps sample (M5's); the
dataset's boxes filed for them (`truth.smartspaces`); a view starting from its Transporter boxes
at least 32 px tall. Boxes at least half behind a nearer labelled object (from the 3D locations)
are marked and their frames tagged "maybe_hidden". No SAM3 layer: the boundary of `unsure`
mustn't lean on the teacher. Resumable: a step already run on the same inputs is reused.

`file`: the frames tagged "done" must be the first k of the ranking, so the checked frames are
themselves a random sample (D-28); anything else is refused before a run is written.
"""
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

from rin import Master, curate, export, human, truth, viewer

REV = "d38193be60906679124732a4be9a6516821e2bed"
SAMPLE = "20261128-113621-core.sample-fd8d"  # W015 (ingest 20261128-113252-core.ingest-0823) at 2 fps
N, SEED, MIN_H = 600, 0, 32
VIEW, FIELD, CLASSES = "m6_transporter_check", "checked", ("transporter", "unsure")

m = Master("workspace/store")


def existing(step: str, inputs: list[str], **config) -> str | None:
    """The latest run of `step` on exactly these inputs whose config holds these values."""
    for run_id, cfg in m.sql("SELECT run_id, config FROM runs WHERE step = ? AND inputs = ? ORDER BY run_id DESC",
                             [step, inputs]).fetchall():
        cfg = json.loads(cfg)
        if all(cfg.get(k) == v for k, v in config.items()):
            return run_id
    return None


def draw_and_truth():
    sample = m.run(SAMPLE)
    rid = existing("curate.random", [sample.id], n=N, seed=SEED)
    frames = m.run(rid) if rid else curate.random(m, sample, n=N, seed=SEED)
    tid = existing("truth.smartspaces", [frames.id], revision=REV)
    labels = m.run(tid) if tid else truth.smartspaces(m, frames, revision=REV)
    print("FRAMES", frames.id, "TRUTH", labels.id, flush=True)
    return frames, labels


def hidden_marks(frames) -> list[dict]:
    """Transporter boxes >= MIN_H px tall that are at least half behind a nearer labelled object."""
    rows = m.sql("""SELECT s.media_id, s.frame_idx, d.path, d.width, d.height FROM frame_sets s
                    JOIN media d USING (media_id) WHERE s.run_id = ?""", [frames.id]).df()
    labels, centres, marks = {}, {}, []
    for r in rows.itertuples():
        scene = Path(r.path).parent.parent
        if scene not in labels:
            labels[scene] = json.loads((Path("workspace") / scene / "ground_truth.json").read_text())
            cal = json.loads((Path("workspace") / scene / "calibration.json").read_text())
            centres[scene] = {s["id"]: -np.array(s["extrinsicMatrix"])[:, :3].T @ np.array(s["extrinsicMatrix"])[:, 3]
                              for s in cal["sensors"] if s.get("type") == "camera"}
        cam = Path(r.path).stem
        c = centres[scene][cam]
        objs = [(np.linalg.norm(np.array(o["3d location"]) - c), o["object type"],
                 np.array(o["2d bounding box visible"][cam], float) + [0, 0, 1, 1])  # inclusive pixel corners
                for o in labels[scene][str(r.frame_idx)] if cam in o["2d bounding box visible"]]
        for dist, kind, b in objs:
            if kind != "Transporter" or b[3] - b[1] < MIN_H:
                continue
            hidden = np.zeros((int(b[3] - b[1]), int(b[2] - b[0])), bool)
            for d2, _, b2 in objs:
                if d2 < dist:
                    x0, y0 = int(max(b2[0], b[0]) - b[0]), int(max(b2[1], b[1]) - b[1])
                    x1, y1 = int(min(b2[2], b[2]) - b[0]), int(min(b2[3], b[3]) - b[1])
                    if x1 > x0 and y1 > y0:
                        hidden[y0:y1, x0:x1] = True
            if hidden.mean() >= 0.5:
                marks.append({"media_id": r.media_id, "frame_idx": int(r.frame_idx),
                              "reason": f"{hidden.mean():.0%} behind nearer",
                              "x0": b[0] / r.width, "y0": b[1] / r.height, "x1": b[2] / r.width, "y1": b[3] / r.height})
    return marks


def view() -> None:
    frames, labels = draw_and_truth()
    marks = hidden_marks(frames)
    start = f"class = 'transporter' AND h_px >= {MIN_H}"
    n_start = m.sql(f"""SELECT count(*) FROM (SELECT i.class, (i.y1 - i.y0) * d.height AS h_px FROM instances i
                        JOIN media d USING (media_id) WHERE i.run_id = ?) WHERE {start}""", [labels.id]).fetchall()[0][0]
    print(f"{n_start} dataset Transporter boxes to start from; {len(marks)} marked as maybe hidden "
          f"on {len({(b['media_id'], b['frame_idx']) for b in marks})} frames", flush=True)
    viewer.show(m, frames, name=VIEW, draw=FIELD, classes=CLASSES, start_from=labels, start_above=0.0,
                start_where=start, marks={"maybe_hidden": marks}, tags={"maybe_hidden": marks})


def file() -> None:
    frames, labels = draw_and_truth()
    with tempfile.TemporaryDirectory() as tmp:
        drawn = viewer.drawn_boxes(VIEW, FIELD, Path(tmp))
    rank = {(a, b): r for a, b, r in m.sql("SELECT media_id, frame_idx, rank FROM frame_sets WHERE run_id = ?",
                                           [frames.id]).fetchall()}
    done = sorted(rank[(f["media_id"], f["frame_idx"])] for f in drawn["frames"] if "done" in f["tags"])
    if not done:
        raise ValueError(f"No frame of {VIEW} is tagged done")
    if done != list(range(len(done))):
        gaps = sorted(set(range(done[-1] + 1)) - set(done))
        raise ValueError(f"The {len(done)} done frames aren't the first {len(done)} of the ranking: "
                         f"ranks {gaps[:10]} are not done (of up to rank {done[-1]}). Tag them, or untag the later ones")
    checked = human.annotate(m, frames, view=VIEW, field=FIELD, who="nic", crowd_class="unsure")
    gt = export.coco(m, checked, classes=["transporter"], crowd={"unsure": "transporter"}, min_height_px=MIN_H)
    counts = m.sql("SELECT class, count(*) FROM instances WHERE run_id = ? GROUP BY 1 ORDER BY 1", [checked.id]).fetchall()
    empty = m.sql("""SELECT count(*) FROM frame_sets s WHERE run_id = ? AND NOT EXISTS (SELECT 1 FROM instances i
                     WHERE i.run_id = s.run_id AND i.media_id = s.media_id AND i.frame_idx = s.frame_idx)""",
                  [checked.id]).fetchall()[0][0]
    print(f"CHECKED {checked.id}: {len(done)} frames (ranks 0-{done[-1]}), boxes {counts}, {empty} frames with no box")
    print("EXPORT", gt.id)


if __name__ == "__main__":
    {"view": view, "file": file}[sys.argv[1]]()
