"""M7 step 4b-4c: round-1 students on LTD people. Each part resumes: a run with the same step, inputs and
config (or tags) is reused.

    uv run python dev/research/m7_students/curve.py imgsz   # 4b: random in turns, 500 frames, seeds 0-1, at 640 and 1280
    uv run python dev/research/m7_students/curve.py curve   # 4c: random in turns vs people in turns, 25-500, seeds 0-2

The turns are per camera (curate.select's `stream: camera`). The first 4b and 4c runs took turns per camera and
day (164 days of one camera); the audit's triage (2026-12-07 §2.3) re-ran 4c per camera. Their runs carry no
`stream` tag.

Every student: SAM3 "person" >= 0.5 on the pool (pool.py), unchecked, near-duplicates (IoU >= 0.7) reduced
(D-39); D-40's recipe apart from imgsz (4b); val from pool.py; scored on the 312 checked test frames.
"""
import json
import sys
import time
from pathlib import Path

from pool import POSITIVE, PERSON, chain, existing, m, reuse, val_picks
from rin import curate, evaluate, export
from rin.servants import yolo

TRUTH_RUN = "20261207-004943-human.annotate-3c62"    # the 312 checked test frames (its frame set)
TRUTH = "20261207-021039-export.coco-69be"           # as COCO
YOLO = "workspace/checkpoints/yolo/yolo26s.pt"
GATE, DUP, N_MAX = "score >= 0.5", 0.7, 500
RECIPE = dict(epochs=50, batch=8, epoch_images=500)  # D-40; imgsz per part
IMGSZ_CURVE = 640                                    # 4b: within the seed spread of 1280, so 640 (faster)
BUDGETS, SEEDS = (25, 50, 100, 250, 500), (0, 1, 2)
OUT = Path("workspace/research/m7_students")


def tagged(step: str, tags: dict) -> str | None:
    return next((r for r, t in m.sql("SELECT run_id, tags FROM runs WHERE step = ? ORDER BY run_id DESC", [step]).fetchall()
                 if json.loads(t or "{}") == tags), None)


def setup() -> dict:
    pool = chain("pool")
    cands = pool["cands"]
    sid = existing("sam3.concept", [cands.id], prompts=PERSON)
    if sid is None:
        raise RuntimeError("SAM3 hasn't labelled the pool yet: pool.py gpu")
    sam = m.run(sid)
    val_set = val_picks(chain("val")["cands"])
    val = m.dataset(labels=[m.run("20261207-021547-sam3.concept-c2e7")], frames=val_set, gate=GATE, duplicate_iou=DUP)
    return {"cands": cands, "sam3": sam, "val": val, "test": m.run(TRUTH_RUN), "truth": m.run(TRUTH)}


def selection(s: dict, name: str, seed: int):
    src = s["cands"]
    if name == "people_turns":
        src = reuse(existing("curate.with_labels", [src.id, s["sam3"].id], where=POSITIVE),
                    lambda: curate.with_labels(m, s["cands"], s["sam3"], where=POSITIVE))
    elif name != "random_turns":
        raise ValueError(name)
    return reuse(existing("curate.select", [src.id], method="random", n_max=N_MAX, seed=seed, scope="stream",
                          stream="camera"),
                 lambda: curate.select(m, src, None, method="random", n_max=N_MAX, seed=seed, scope="stream"))


def student(s: dict, name: str, n: int, seed: int, imgsz: int, part: str) -> dict:
    started = time.time()
    picks = selection(s, name, seed)
    ds = m.dataset(labels=[s["sam3"]], frames=picks, top=n, gate=GATE, duplicate_iou=DUP)
    export_tags = {"m7": "step4", "selection": name, "n": n, "seed": seed, "stream": "camera"}
    tags = {**export_tags, "imgsz": imgsz, "part": part}
    exp = reuse(tagged("export.yolo", export_tags), lambda: export.yolo(m, ds, classes=["person"], val=s["val"], tags=export_tags))
    st = reuse(existing("yolo.train", [exp.id], seed=seed, imgsz=imgsz, **RECIPE),
               lambda: yolo.train(m, exp, model=YOLO, seed=seed, imgsz=imgsz, tags=tags, **RECIPE))
    preds = reuse(existing("yolo.predict", [st.id, s["test"].id], imgsz=imgsz, max_det=100, conf=0.001),
                  lambda: yolo.predict(m, st, s["test"], imgsz=imgsz, classes=["person"], tags=tags))
    ev = reuse(existing("evaluate.coco", [preds.id, s["truth"].id]), lambda: evaluate.coco(m, preds, s["truth"], tags=tags))
    scores = dict(m.sql("SELECT name, value FROM metrics WHERE run_id = ?", [ev.id]).fetchall())
    out = {**tags, "frames": len(ds), "boxes": len(ds.boxes), "export": exp.id, "train": st.id, "predict": preds.id,
           "eval": ev.id, "AP50": round(scores["mAP50"], 4), "mAP": round(scores["mAP50-95"], 4),
           "fp_per_empty_frame": round(scores.get("fp_per_empty_frame", float("nan")), 3)}
    print("RESULT", json.dumps(out), f"[{(time.time() - started) / 60:.1f} min]", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "results.jsonl").open("a") as f:
        f.write(json.dumps(out) + "\n")
    return out


def imgsz() -> None:
    s = setup()
    for size in (640, 1280):
        for seed in (0, 1):
            student(s, "random_turns", 500, seed, size, "4b")


def curve() -> None:
    if IMGSZ_CURVE is None:
        raise RuntimeError("set IMGSZ_CURVE from 4b's result first")
    s = setup()
    for n in BUDGETS:
        for seed in SEEDS:
            for name in ("random_turns", "people_turns"):
                student(s, name, n, seed, IMGSZ_CURVE, "4c")


if __name__ == "__main__":
    stage = sys.argv[1:]
    if stage == ["imgsz"]:
        imgsz()
    elif stage == ["curve"]:
        curve()
    else:
        raise SystemExit("usage: curve.py imgsz | curve")
