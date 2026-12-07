"""M7 step 4d: LTD's own labels as a second, optimistic test (2a). The labelled frames from May 2020 on
(700 files; LTD's training folders are nested subsets, so 658 unique frames on 607 clips), each mapped to its clip
and frame (`<day>_clip_<n>_<HHMM>_img_<k>` is frame 25·k, heavy_data.md), as a truth
run and a COCO export. Unchecked (D-42); their clips left pool and val, but other clips of the same days are in
the pool, so the score is optimistic. A frame whose copies carry different labels (20) is left out: which copy
is right can't be told.

    uv run python dev/research/m7_students/ltd_truth.py
"""
from collections import defaultdict
from pathlib import Path

import pyarrow as pa

from pool import existing, m
from rin import export
from rin.store.schema import TABLES

LABELLED = Path("workspace/media/ltd/archive/Data_Annotated_Subset_Object_Detectors")
CLIPS = "media/ltd/archive/LTD Dataset/LTD Dataset/Video Clips"
OVERSHOOT = 0.01  # as in the probe: a box may poke past the edge by a pixel; more is refused


def main() -> None:
    copies = defaultdict(list)
    for j in LABELLED.glob("*/*/*.jpg"):
        if "_clip_" in j.name:
            copies[j.name].append(j)
    conflicting = sorted(n for n, v in copies.items() if len({p.with_suffix(".txt").read_text().strip() for p in v}) > 1)
    jpgs = sorted(v[0] for n, v in copies.items() if n not in conflicting)
    media = {p: (mid, n) for mid, p, n in m.sql("SELECT media_id, path, n_frames FROM media WHERE path LIKE ?",
                                                [CLIPS + "/%"]).fetchall()}
    fs = {"media_id": [], "frame_idx": [], "rank": []}
    inst = {f.name: [] for f in TABLES["instances"]}
    clamped = 0
    for jpg in jpgs:
        day, rest = jpg.stem.split("_clip_")
        clip, k = rest.rsplit("_img_", 1)
        path = f"{CLIPS}/{day}/clip_{clip}.mp4"
        if path not in media:
            raise ValueError(f"{jpg.name}: no ingested clip {path}")
        media_id, n_frames = media[path]
        frame_idx = 25 * int(k)
        if frame_idx >= n_frames:
            raise ValueError(f"{jpg.name}: frame {frame_idx} past the clip's {n_frames} frames")
        if (media_id, frame_idx) in set(zip(fs["media_id"], fs["frame_idx"])):
            raise ValueError(f"{jpg.name}: frame labelled twice")
        fs["media_id"].append(media_id)
        fs["frame_idx"].append(frame_idx)
        fs["rank"].append(None)
        for line in jpg.with_suffix(".txt").read_text().split("\n"):
            if not line.strip():
                continue
            c, cx, cy, w, h = line.split()
            if c != "0":
                raise ValueError(f"{jpg.name}: class {c}, but LTD labels only pedestrians (0)")
            cx, cy, w, h = map(float, (cx, cy, w, h))
            box = [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2]
            if min(box) < -OVERSHOOT or max(box) > 1 + OVERSHOOT:
                raise ValueError(f"{jpg.name}: box {box} leaves the frame by more than {OVERSHOOT}")
            fixed = [min(max(v, 0.0), 1.0) for v in box]
            clamped += fixed != box
            row = {f.name: None for f in TABLES["instances"]}
            row.update(instance_idx=len(inst["instance_idx"]), media_id=media_id, frame_idx=frame_idx,
                       x0=fixed[0], y0=fixed[1], x1=fixed[2], y1=fixed[3], **{"class": "person"})
            for key, v in row.items():
                inst[key].append(v)
    rid = existing("research.m7_ltd_truth_clips", [], frames=len(jpgs))
    if rid is None:
        config = {"frames": len(jpgs), "clamped": clamped, "left_out_conflicting": conflicting}
        with m.writer(step="research.m7_ltd_truth_clips", inputs=[], config=config) as w:
            w.write("frame_sets", pa.table(fs, schema=TABLES["frame_sets"]))
            w.write("instances", pa.table(inst, schema=TABLES["instances"]))
        rid = w.run_id
    truth = m.run(rid)
    eid = existing("export.coco", [truth.id], classes=["person"])
    gt = m.run(eid) if eid else export.coco(m, truth, classes=["person"])
    split = m.sql("""SELECT d.split, count(*) FROM frame_sets s JOIN media d USING (media_id) WHERE s.run_id = ?
                     GROUP BY 1""", [truth.id]).fetchall()
    print("LTD TRUTH", truth.id, len(jpgs), "frames", len(inst["instance_idx"]), "boxes", clamped, "clamped; splits",
          split, "EXPORT", gt.id, flush=True)


if __name__ == "__main__":
    main()
