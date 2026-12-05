"""M6 step 4, two checks the outside audit asked for (2026-12-04 §1.2, §1.3), CPU only.

    uv run python dev/research/m6_curve/look_alikes.py forklifts   # students' boxes on W015's own forklifts
    uv run python dev/research/m6_curve/look_alikes.py same_spot   # human.suspects on SAM3's 1% Transporter frames

`forklifts`: W015, the test scene, holds two parked yellow forklifts, the same 3D model SAM3 boxed
as a Transporter on the pool's parked-forklift streams. Per student of 4b-4e at N = 100 and 150:
its boxes scoring >= 0.5 on the 600 checked W015 frames that overlap a dataset forklift at
IoU >= 0.3, per seed.

`same_spot`: on the full pool and on each seed's 1% pool, `human.suspects`' same-spot rule (M3) run
on the frames where SAM3 saw a Transporter, against SAM3's boxes there (gate 0.3); its flags counted
against the dataset (a box is real when it matches a dataset Transporter at IoU >= 0.5, as 4e's
review), with the streams where it flagged a real one. No person and no GPU.
"""
import json
import sys
from collections import defaultdict

from curve import CANDS, OUT, POSITIVE, SAM3, existing, m, real_box_sql, thinned
from rin import human

W015_DATASET = "20261201-191214-truth.smartspaces-2e26"  # the dataset's boxes on the 600 checked W015 frames
W015_DRAW = "20261201-191208-curate.random-6cae"


def _iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def forklifts() -> None:
    lifts = defaultdict(list)
    for mid, f, *box in m.sql("SELECT media_id, frame_idx, x0, y0, x1, y1 FROM instances WHERE run_id = ? "
                              "AND class = 'forklift'", [W015_DATASET]).fetchall():
        lifts[(mid, f)].append(box)
    keys = set(m.sql("SELECT media_id, frame_idx FROM frame_sets WHERE run_id = ?", [W015_DRAW]).fetchall())
    preds = {train: run for run, train in m.sql("SELECT run_id, inputs[1] FROM runs WHERE step = 'yolo.predict'").fetchall()}
    students = {}
    for line in (OUT / "results.jsonl").read_text().splitlines():
        r = json.loads(line)
        students[r["train"]] = r
    table = defaultdict(list)
    for train, r in students.items():
        if r["m6"] not in ("step4b", "step4c", "step4d", "step4e") or r["n"] not in (100, 150):
            continue
        if r["m6"] == "step4d" and r.get("rarity") != "1pct":
            continue
        boxes = m.sql("SELECT media_id, frame_idx, x0, y0, x1, y1 FROM instances WHERE run_id = ? AND score >= 0.5",
                      [preds[train]]).fetchall()
        n = sum((mid, f) in keys and any(_iou(box, b) >= 0.3 for b in lifts.get((mid, f), []))
                for mid, f, *box in boxes)
        table[(r["m6"], r["selection"], r["n"])].append((r["seed"], r["AP50"], n))
    print("| Step | Selection | N | AP50, seeds 0, 1, 2 | boxes on W015's forklifts, seeds 0, 1, 2 |")
    print("|---|---|---|---|---|")
    for (step, sel, n), rows in sorted(table.items()):
        rows.sort()
        print(f"| {step} | {sel} | {n} | {', '.join(f'{a:.3f}' for _, a, _ in rows)} | "
              f"{', '.join(str(k) for *_, k in rows)} |")


def same_spot() -> None:
    dataset = existing("truth.smartspaces", [CANDS.id])
    print("| Pool | SAM3 boxes | real | wrong | wrong flagged | real flagged | streams with a real one flagged |")
    print("|---|---|---|---|---|---|---|")
    for name, pool in [("full", CANDS)] + [(f"1%, seed {s}", thinned("1pct", s)) for s in (0, 1, 2)]:
        pos = m.run(existing("curate.with_labels", [pool.id, SAM3.id], where=POSITIVE))
        flags = human.suspects(m, pos, SAM3, above=0.2999)  # suspects keeps scores above `above`; the gate is >= 0.3
        same = {(f["media_id"], f["frame_idx"], round(f["x0"], 6), round(f["y0"], 6))
                for f in flags if f["reason"].startswith("same spot")}
        rows = m.sql(f"""SELECT i.media_id, i.frame_idx, i.x0, i.y0, {real_box_sql('i', dataset)} FROM instances i
                         JOIN (SELECT DISTINCT media_id, frame_idx FROM frame_sets WHERE run_id = ?) p USING (media_id, frame_idx)
                         WHERE i.run_id = ? AND ({POSITIVE})""", [pos.id, SAM3.id]).fetchall()
        flagged = [(r[0], r[1], round(r[2], 6), round(r[3], 6)) in same for r in rows]
        real = sum(r[4] for r in rows)
        streams = {r[0] for f, r in zip(flagged, rows) if f and r[4]}
        print(f"| {name} | {len(rows)} | {real} | {len(rows) - real} | {sum(f and not r[4] for f, r in zip(flagged, rows))} | "
              f"{sum(f and r[4] for f, r in zip(flagged, rows))} | {len(streams)} |")


if __name__ == "__main__":
    {"forklifts": forklifts, "same_spot": same_spot}[sys.argv[1]]()
