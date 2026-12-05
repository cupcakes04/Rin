"""M6 step 6a/6b: the hard-hat test set on W020, a person's check of SAM3's person boxes (D-45).

    uv run python dev/research/m6_hat_test/test.py view    # W020 frames, SAM3, the tiles
    uv run --project src/rin/viewer fiftyone app launch m6_hat_check   # the person tags tiles
    uv run python dev/research/m6_hat_test/test.py file    # the checked test, as a run and as COCO

`view`: the W020 frames of M5's test draw (176 frames, 16 cameras), as a frame set (step
`research.m6_hat_test_frames`); SAM3 "person" and "hard hat" on them; one tile per SAM3 person box
scoring at least 0.3 and at least 64 px tall, shuffled. Not shown: SAM3's hard-hat boxes, so the
answers can't lean on the teacher. Printed beside it: the dataset's person boxes >= 64 px with no
SAM3 person box (>= 0.3, IoU >= 0.5): people the test can't contain.

Tags per tile: `hat` (a hard hat, not a cap), `unsure` (can't tell), `wrong` (not a person, or a
second box on a person already boxed); no tag for a person without a hard hat. `unsure` and
`wrong` together count as `unsure`.

`file` writes run `human.m6_hat_test` (a person's work): the 176 frames, and on them every SAM3
person box >= 0.1 as `hardhat`, `person`, `unsure` or `ignore` (not shown to the person: under
64 px or scoring under 0.3); `wrong` boxes left out; no score. Then COCO truth for `hardhat`, with
`unsure` and `ignore` as ignore regions, from `research.m6_hat_truth`: the checked run without
the `ignore` boxes SAM3 scored under 0.3 (they would hide a student's false alarms).
`export`: that truth and COCO again, from the latest checked run (the per-worker recheck,
recheck.py, once filed).
`score` (6b, on the latest checked run): AP50 of stock's `person` boxes as `hardhat` (M5's stock run, every COCO class, kept
to the W020 frames and `person`: step `research.m6_hat_stock`), and of the teacher, 5b's rule
(m6_hat_curve's `hardhat_boxes`), plus the teacher's precision and recall at its gate 0.65.
Pass for the teacher: AP50 at least 0.6.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "m6_hat_curve"))
from tiles_fo import crop_tile, tiles  # noqa: E402

from rin import Master, evaluate, export  # noqa: E402
from rin.servants import sam3  # noqa: E402
from rin.servants.frame_cache import cached_frames  # noqa: E402

M5_DRAW = "20261128-113621-curate.random-0390"     # M5's 300 test frames, W015 and W020
M5_TRUTH = "20261128-113629-truth.smartspaces-fbeb"  # the dataset's boxes on them
M5_STOCK = "20261128-113642-yolo.predict-f757"     # stock yolo26s, every COCO class, on them
SAM3_CKPT = "workspace/checkpoints/sam3/sam3.pt"
PROMPTS = {"person": "person", "hard_hat": "hard hat"}
SCENE, GATE, MIN_H, SEED = "Warehouse_020", 0.3, 64, 0
NAME = "m6_hat_check"
OUT = Path("workspace/research/m6_hat_test/tiles")

m = Master("workspace/store")


def existing(step: str, inputs: list[str], **config):
    for run_id, cfg in m.sql("SELECT run_id, config FROM runs WHERE step = ? AND inputs = ? ORDER BY run_id DESC",
                             [step, inputs]).fetchall():
        if all(json.loads(cfg).get(k) == v for k, v in config.items()):
            return m.run(run_id)
    return None


def frames():
    run = existing("research.m6_hat_test_frames", [M5_DRAW], scene=SCENE)
    if run is not None:
        return run
    table = m.sql("""SELECT s.media_id, s.frame_idx, s.rank FROM frame_sets s JOIN media d USING (media_id)
                     WHERE s.run_id = ? AND d.path LIKE ? ORDER BY s.rank""", [M5_DRAW, f"%/{SCENE}/%"]).to_arrow_table()
    if table.num_rows == 0:
        raise ValueError(f"{M5_DRAW} holds no {SCENE} frame")
    with m.writer(step="research.m6_hat_test_frames", inputs=[M5_DRAW], config={"scene": SCENE}) as w:
        w.write("frame_sets", table)
    print(f"FRAMES {w.run_id}: {table.num_rows} {SCENE} frames", flush=True)
    return m.run(w.run_id)


def teacher(test):
    run = existing("sam3.concept", [test.id], prompts=PROMPTS)
    if run is None:
        run = sam3.concept(m, test, prompts=PROMPTS, checkpoint=SAM3_CKPT, score_floor=0.1, masks=False)
    return run


def shown(sam) -> list:
    """SAM3's person boxes the person checks: score >= GATE, height >= MIN_H, in a seeded random order."""
    rows = m.sql("""SELECT i.instance_idx, i.media_id, i.frame_idx, i.x0, i.y0, i.x1, i.y1 FROM instances i
                    JOIN media d USING (media_id)
                    WHERE i.run_id = ? AND i.class = 'person' AND i.score >= ? AND (i.y1 - i.y0) * d.height >= ?
                    ORDER BY i.instance_idx""", [sam.id, GATE, MIN_H]).fetchall()
    return [rows[k] for k in np.random.default_rng(SEED).permutation(len(rows))]


def view() -> None:
    test = frames()
    sam = teacher(test)
    paths = {(a, b): p for a, b, p in cached_frames(m, test)}
    OUT.mkdir(parents=True, exist_ok=True)
    items = []
    for k, (idx, media_id, frame_idx, x0, y0, x1, y1) in enumerate(shown(sam)):
        path = (OUT / f"tile_{k:04d}.jpg").resolve()
        crop_tile(paths[(media_id, frame_idx)], (x0, y0, x1, y1), path)
        items.append({"path": str(path), "instance_idx": int(idx)})
    tiles({"command": "load", "name": NAME, "tiles": items}, OUT)
    missed = m.sql("""SELECT count(*) FROM instances t JOIN media d USING (media_id)
                      JOIN (SELECT DISTINCT media_id, frame_idx FROM frame_sets WHERE run_id = ?) f USING (media_id, frame_idx)
                      WHERE t.run_id = ? AND t.class = 'person' AND (t.y1 - t.y0) * d.height >= ?
                        AND NOT EXISTS (SELECT 1 FROM instances s WHERE s.run_id = ? AND s.class = 'person' AND s.score >= ?
                          AND s.media_id = t.media_id AND s.frame_idx = t.frame_idx
                          AND greatest(0, least(s.x1, t.x1) - greatest(s.x0, t.x0)) * greatest(0, least(s.y1, t.y1) - greatest(s.y0, t.y0))
                              >= 0.5 / 1.5 * ((s.x1 - s.x0) * (s.y1 - s.y0) + (t.x1 - t.x0) * (t.y1 - t.y0)))""",
                   [test.id, M5_TRUTH, MIN_H, sam.id, GATE]).fetchall()[0][0]
    total = m.sql("""SELECT count(*) FROM instances t JOIN media d USING (media_id)
                     JOIN (SELECT DISTINCT media_id, frame_idx FROM frame_sets WHERE run_id = ?) f USING (media_id, frame_idx)
                     WHERE t.run_id = ? AND t.class = 'person' AND (t.y1 - t.y0) * d.height >= ?""",
                  [test.id, M5_TRUTH, MIN_H]).fetchall()[0][0]
    print(f"SAM3 {sam.id}: {len(items)} tiles; the dataset's person boxes >= {MIN_H} px with no SAM3 person box: "
          f"{missed} of {total} (the dataset's include people hidden all but entirely)")
    print(f"Open it:  uv run --project src/rin/viewer fiftyone app launch {NAME}")


def file() -> None:
    test = frames()
    sam = teacher(test)
    out = OUT / "answers.json"
    tiles({"command": "dump", "name": NAME, "out": str(out.resolve())}, OUT)
    answers = {a["instance_idx"]: set(a["tags"]) for a in json.loads(out.read_text())}
    expected = {r[0] for r in shown(sam)}
    if set(answers) != expected:
        raise ValueError(f"{NAME} doesn't hold the {len(expected)} tiles expected; rebuild it with `view`")
    unknown = set().union(*answers.values()) - {"hat", "unsure", "wrong"}
    if unknown:
        raise ValueError(f"Unknown tags {sorted(unknown)}: use hat, unsure, wrong")
    for t in answers.values():  # unsure and wrong together: unsure (an ignore region either way)
        if t == {"unsure", "wrong"}:
            t.discard("wrong")
    clash = [i for i, t in answers.items() if len(t) > 1]
    if clash:
        raise ValueError(f"{len(clash)} tiles hold more than one tag (e.g. instance {clash[0]}): one tag per tile")

    def cls(idx: int) -> str | None:
        if idx not in answers:
            return "ignore"
        tag = next(iter(answers[idx]), None)
        return {"hat": "hardhat", "unsure": "unsure", "wrong": None, None: "person"}[tag]

    table = m.sql("SELECT * EXCLUDE (run_id) FROM instances WHERE run_id = ? AND class = 'person' ORDER BY instance_idx",
                  [sam.id]).to_arrow_table()
    classes = [cls(i) for i in table.column("instance_idx").to_pylist()]
    keep = pa.array([c is not None for c in classes])
    table = table.set_column(table.schema.get_field_index("class"), "class", pa.array(classes)).filter(keep)
    table = table.set_column(table.schema.get_field_index("score"), "score", pa.nulls(table.num_rows, pa.float64()))
    fs = m.sql("SELECT media_id, frame_idx, rank FROM frame_sets WHERE run_id = ?", [test.id]).to_arrow_table()
    config = {"who": "nic", "gate": GATE, "min_height": MIN_H, "seed": SEED, "tiles": len(answers)}
    with m.writer(step="human.m6_hat_test", inputs=[test.id, sam.id], config=config) as w:
        w.write("frame_sets", fs)
        w.write("instances", table)
    checked = m.run(w.run_id)
    counts = dict(m.sql("SELECT class, count(*) FROM instances WHERE run_id = ? GROUP BY 1", [checked.id]).fetchall())
    print(f"CHECKED {checked.id}: {counts}; {sum(c is None for c in classes)} wrong boxes left out")
    scored = truth(checked, sam)
    gt = export.coco(m, scored, classes=["hardhat"], crowd={"unsure": "hardhat", "ignore": "hardhat"}, drop=["person"])
    print("EXPORT", gt.id)


def truth(checked, sam):
    """What the test scores against: the checked run without its `ignore` boxes that SAM3 scored under
    GATE (2,340 on W020, median score 0.14, mostly not people: as ignore regions they would hide a
    student's false alarms). The `ignore` boxes left are people under MIN_H px."""
    run = existing("research.m6_hat_truth", [checked.id, sam.id], gate=GATE)
    if run is not None:
        return run
    table = m.sql("""SELECT c.* EXCLUDE (run_id) FROM instances c JOIN instances s
                       ON s.run_id = ? AND s.instance_idx = c.instance_idx AND s.media_id = c.media_id AND s.frame_idx = c.frame_idx
                     WHERE c.run_id = ? AND (c.class <> 'ignore' OR s.score >= ?) ORDER BY c.instance_idx""",
                  [sam.id, checked.id, GATE]).to_arrow_table()
    fs = m.sql("SELECT media_id, frame_idx, rank FROM frame_sets WHERE run_id = ?", [checked.id]).to_arrow_table()
    with m.writer(step="research.m6_hat_truth", inputs=[checked.id, sam.id], config={"gate": GATE}) as w:
        w.write("frame_sets", fs)
        w.write("instances", table)
    print(f"TRUTH {w.run_id}: {table.num_rows} boxes", flush=True)
    return m.run(w.run_id)


def export_only() -> None:
    sam = teacher(frames())
    scored = truth(checked(), sam)
    gt = export.coco(m, scored, classes=["hardhat"], crowd={"unsure": "hardhat", "ignore": "hardhat"}, drop=["person"])
    print("EXPORT", gt.id)


def checked():
    """The checked test: the per-worker recheck (recheck.py) once filed, else the first check."""
    for step in ("human.m6_hat_recheck", "human.m6_hat_test"):
        rows = m.sql("SELECT run_id FROM runs WHERE step = ? ORDER BY run_id DESC LIMIT 1", [step]).fetchall()
        if rows:
            return m.run(rows[0][0])
    raise ValueError("No checked test yet: run `file`")


def stock(test):
    run = existing("research.m6_hat_stock", [M5_STOCK, test.id])
    if run is not None:
        return run
    table = m.sql("""SELECT i.* EXCLUDE (run_id) FROM instances i
                     JOIN (SELECT DISTINCT media_id, frame_idx FROM frame_sets WHERE run_id = ?) f USING (media_id, frame_idx)
                     WHERE i.run_id = ? AND i.class = 'person' ORDER BY i.instance_idx""", [test.id, M5_STOCK]).to_arrow_table()
    with m.writer(step="research.m6_hat_stock", inputs=[M5_STOCK, test.id], config={"class": "person"}) as w:
        w.write("instances", table)
    return m.run(w.run_id)


def at_gate(preds, scored, gate: float) -> tuple[float, float, int, int]:
    """Precision and recall of `preds` scoring >= gate against `scored`'s hardhat boxes at IoU >= 0.5,
    one prediction per truth box (greedy by score); predictions on an unsure or ignore box left out."""
    p = m.sql("SELECT media_id, frame_idx, score, x0, y0, x1, y1 FROM instances WHERE run_id = ? AND score >= ? "
              "ORDER BY score DESC", [preds.id, gate]).fetchall()
    truth_boxes = {}
    for mid, fi, cls, x0, y0, x1, y1 in m.sql("SELECT media_id, frame_idx, class, x0, y0, x1, y1 FROM instances "
                                              "WHERE run_id = ?", [scored.id]).fetchall():
        truth_boxes.setdefault((mid, fi), []).append([cls, (x0, y0, x1, y1), False])

    def iou(a, b):
        ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
        inter = ix * iy
        return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)

    tp = fp = 0
    for mid, fi, _, *box in p:  # as COCO: an unmatched hard hat first, then an ignore region, else a false positive
        near = [c for c in truth_boxes.get((mid, fi), []) if iou(c[1], box) >= 0.5]
        hats = [c for c in near if c[0] == "hardhat" and not c[2]]
        if hats:
            max(hats, key=lambda c: iou(c[1], box))[2] = True
            tp += 1
        elif any(c[0] in ("unsure", "ignore") for c in near):
            continue
        else:
            fp += 1  # nothing near, a person without a hard hat, or a hard hat already matched
    n = sum(c[0] == "hardhat" for v in truth_boxes.values() for c in v)
    return tp / max(tp + fp, 1), tp / n, tp + fp, n


def score() -> None:
    from curve import HAT_GATE, hardhat_boxes
    test = frames()
    sam = teacher(test)
    scored = truth(checked(), sam)
    gt = existing("export.coco", [scored.id])
    if gt is None:
        raise ValueError("No COCO export of the scoring truth: run `export`")
    teach = hardhat_boxes(sam)
    st = stock(test)
    for name, preds, rename in (("stock person", st, {"person": "hardhat"}), ("teacher", teach, None)):
        ev = existing("evaluate.coco", [preds.id, gt.id], rename=rename or {})  # stored as {} when none
        if ev is None:
            ev = evaluate.coco(m, preds, gt, rename=rename)
        ap = dict(m.sql("SELECT name, value FROM metrics WHERE run_id = ?", [ev.id]).fetchall())
        print(f"{name:13} AP50 {ap['mAP50']:.3f}, mAP50-95 {ap['mAP50-95']:.3f} ({ev.id})")
    prec, rec, k, n = at_gate(teach, scored, HAT_GATE)
    print(f"teacher at {HAT_GATE}: precision {prec:.2f}, recall {rec:.2f} ({k} boxes, {n} hard-hatted people)")
    prec, rec, k, n = at_gate(st, scored, 0.25)
    print(f"stock person at 0.25: precision {prec:.2f}, recall {rec:.2f} ({k} boxes)")


if __name__ == "__main__":
    {"view": view, "file": file, "export": export_only, "score": score}[sys.argv[1]]()
