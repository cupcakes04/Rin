"""M5 step 4: D-40's recipe (small sets repeated to fill an epoch) on random's first 25, 50, 100, 500 frames.

Random in turns over streams (curate.select, seed 0, ranked to 500), the first N frames with SAM3's
boxes at score >= 0.5 (D-39). Val is 500 of the val candidates at random (curate.random, seed 0;
select reads only pool frames): D-31's one fixed val for every run; 500, not 4,625, so the val pass
each epoch costs seconds, not a minute. Student: stock yolo26s; scored on the person-checked test truth.
PLAN: D-40's recipe, small sets repeated to 500 images per epoch (epoch_images); at 500 frames no
repeat is needed. The settings tried first and rejected are in the README.
Resumable: a run with the same step, inputs and config is reused.

    uv run python dev/research/m5_recipe/converge.py
"""
import csv
import json

from rin import Master, curate, evaluate, export
from rin.servants import yolo

m = Master("workspace/store")
CANDS = m.run("20261128-160352-curate.dedupe-c39b")
VAL_CANDS = m.run("20261128-161751-curate.dedupe-dafe")
SAM3 = m.run("20261128-161751-sam3.concept-119f")
TEST_FRAMES = m.run("20261128-113621-curate.random-0390")
TRUTH = m.run("20261128-131834-export.coco-b9ed")
YOLO = "workspace/checkpoints/yolo/yolo26s.pt"
GATE, DUP = "score >= 0.5", 0.7
# (N, epochs, accumulate, lr0, epoch_images)
PLAN = [(25, 50, 8, 0.002, 500), (50, 50, 8, 0.002, 500), (100, 50, 8, 0.002, 500), (500, 50, 8, 0.002, None)]


def existing(step: str, inputs: list[str], **config) -> str | None:
    """The latest run of `step` on exactly these inputs whose config holds these values."""
    for run_id, cfg in m.sql("SELECT run_id, config FROM runs WHERE step = ? AND inputs = ? ORDER BY run_id DESC",
                             [step, inputs]).fetchall():
        if all(json.loads(cfg).get(k) == v for k, v in config.items()):
            return run_id
    return None


def reuse(run_id, make):
    return m.run(run_id) if run_id else make()


def tagged(step: str, tags: dict) -> str | None:
    return next((r for r, t in m.sql("SELECT run_id, tags FROM runs WHERE step = ? ORDER BY run_id DESC", [step]).fetchall()
                 if json.loads(t or "{}") == tags), None)


picks = reuse(existing("curate.select", [CANDS.id], method="random", n_max=500, seed=0),
              lambda: curate.select(m, CANDS, None, method="random", n_max=500, seed=0))
val_picks = reuse(existing("curate.random", [VAL_CANDS.id], n=500, seed=0),
                  lambda: curate.random(m, VAL_CANDS, n=500, seed=0))
val = m.dataset(labels=[SAM3], frames=val_picks, gate=GATE, duplicate_iou=DUP)
print("SELECT", picks.id, "VAL", val_picks.id, f"val boxes {len(val.boxes)} on {len(val)} frames", flush=True)

exports = {}
for n, epochs, acc, lr0, k in PLAN:
    if n not in exports:
        etags = {"m5": "step4", "method": "random", "seed": 0, "n": n}
        ds = m.dataset(labels=[SAM3], frames=picks, top=n, gate=GATE, duplicate_iou=DUP)
        exports[n] = reuse(tagged("export.yolo", etags),
                           lambda: export.yolo(m, ds, classes=["forklift"], val=val, tags=etags))
        print("EXPORT", n, exports[n].id, f"train boxes {len(ds.boxes)} on {len(ds)} frames", flush=True)
    exp = exports[n]
    tags = {"m5": "step4", "method": "random", "seed": 0, "n": n, "epochs": epochs, "accumulate": acc, "lr0": lr0, "epoch_images": k}
    student = reuse(existing("yolo.train", [exp.id], epochs=epochs, imgsz=1280, batch=8, seed=0, accumulate=acc, lr0=lr0,
                             epoch_images=k),
                    lambda: yolo.train(m, exp, model=YOLO, epochs=epochs, imgsz=1280, batch=8, seed=0,
                                       accumulate=acc, lr0=lr0, epoch_images=k, tags=tags))
    preds = reuse(existing("yolo.predict", [student.id, TEST_FRAMES.id], imgsz=1280, max_det=100, conf=0.001),
                  lambda: yolo.predict(m, student, TEST_FRAMES, imgsz=1280, classes=["forklift"], tags=tags))
    ev = reuse(existing("evaluate.coco", [preds.id, TRUTH.id]), lambda: evaluate.coco(m, preds, TRUTH, tags=tags))
    train_metrics = dict(m.sql("SELECT name, value FROM metrics WHERE run_id = ?", [student.id]).fetchall())
    with open(m.layout.run_dir(student.id) / "files" / "results.csv") as f:
        rows = [{k.strip(): float(v) for k, v in r.items()} for r in csv.DictReader(f)]
    curve = [round(r["metrics/mAP50(B)"], 3) for r in rows]
    best = max(range(len(rows)), key=lambda i: 0.1 * rows[i]["metrics/mAP50(B)"] + 0.9 * rows[i]["metrics/mAP50-95(B)"])
    print("RESULT", {"n": n, "epochs": epochs, "accumulate": acc, "lr0": lr0, "epoch_images": k}, student.id, preds.id, ev.id,
          f"train {train_metrics['seconds'] / 60:.1f} min, best epoch {best + 1},",
          "val mAP50 every tenth of training", curve[len(curve) // 10 - 1::len(curve) // 10], flush=True)
    print("TEST", dict(m.sql("SELECT name, round(value, 4) FROM metrics WHERE run_id = ?", [ev.id]).fetchall()), flush=True)
