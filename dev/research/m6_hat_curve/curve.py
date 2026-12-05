"""M6 step 6c/6d: the hard-hat teacher on the pool and val, then the curve (D-45).

    uv run python dev/research/m6_hat_curve/curve.py label   # 6c: SAM3 "person" and "hard hat" on val, then the pool
    uv run python dev/research/m6_hat_curve/curve.py curve   # 6d: random in turns 25-500, hat_turns 25-250, seeds 0-2

Every student: `hardhat` boxes from 5b's rule at gate 0.65 (HAT_GATE), D-40's recipe (warmup_bias_lr
0.1), M6's val with the same labels, scored on the checked W020 test (m6_hat_test).

`hardhat_boxes(sam)`: 5b's rule as a run (step `research.m6_hat_rule`): every SAM3 person box >= 0.3
with a SAM3 hard-hat box at least 70% inside it and centred in its top 30% becomes a `hardhat` box,
scored by the best such hard-hat box (>= 0.1, SAM3's floor). A hard-hat box counts for one person
only, the one whose head is nearest (audit 2026-12-04 §1.4). The teacher is this run at gate 0.65.

`label`: one SAM3 run per frame set, prompts as in the test (m6_hat_test): val first (500 frames),
then the pool's candidates. Prints a RESULT line per run with its time, for the progress page.
Resumable: a frame set already labelled with these prompts is reused.
"""
import json
import sys
import time
from pathlib import Path

from rin import Master, curate, evaluate, export
from rin.servants import sam3, yolo

POOL = "20261128-160352-curate.dedupe-c39b"   # the pool's candidates (M5)
VAL = "20261202-082032-curate.union-b5e8"     # M6's val, 500 frames
SAM3_CKPT = "workspace/checkpoints/sam3/sam3.pt"
YOLO = "workspace/checkpoints/yolo/yolo26s.pt"
TEST_FRAMES_STEP, TEST_TRUTH = "research.m6_hat_test_frames", "20261204-175937-export.coco-fc3d"
RECIPE = dict(epochs=50, imgsz=1280, batch=8, epoch_images=500)
DUP, N_MAX = 0.7, 500
BUDGETS = {"random_turns": (25, 50, 100, 250, 500), "hat_turns": (25, 50, 100, 250)}
OUT = Path("workspace/research/m6_hat_curve")
PROMPTS = {"person": "person", "hard_hat": "hard hat"}
PERSON_GATE, HAT_GATE, INSIDE, HAT_TOP = 0.3, 0.65, 0.7, 0.3   # 5b's rule (m6_ppe_teacher)
RULE = "nearest_head"  # a hat counts for one person (audit 2026-12-04 §1.4); tags the students trained on it

m = Master("workspace/store")


def existing(step: str, inputs: list[str], **config):
    for run_id, cfg in m.sql("SELECT run_id, config FROM runs WHERE step = ? AND inputs = ? ORDER BY run_id DESC",
                             [step, inputs]).fetchall():
        if all(json.loads(cfg).get(k) == v for k, v in config.items()):
            return m.run(run_id)
    return None


def labels(frames_id: str):
    run = existing("sam3.concept", [frames_id], prompts=PROMPTS)
    if run is None:
        run = sam3.concept(m, m.run(frames_id), prompts=PROMPTS, checkpoint=SAM3_CKPT, score_floor=0.1, masks=False)
    return run


def hardhat_boxes(sam):
    config = {"person_gate": PERSON_GATE, "inside": INSIDE, "hat_top": HAT_TOP, "assign": RULE}
    inputs = [sam.id, *sam.inputs]  # SAM3's frame set too: the frames the rule saw, empty ones included
    run = existing("research.m6_hat_rule", inputs, **config)
    if run is not None:
        return run
    # Each hard-hat box goes to one person: of the people it fits, the one whose head (top centre)
    # is nearest its centre, in person heights. Without it, a hat in a crowd labelled every
    # overlapping person (8.8% of hats at 0.65 on the pool, audit 2026-12-04 §1.4).
    table = m.sql("""
        WITH fits AS (
          SELECT p.instance_idx AS person, h.instance_idx AS hat, h.score,
                 sqrt(power(((h.x0 + h.x1) - (p.x0 + p.x1)) / 2 * d.width, 2)
                      + power(((h.y0 + h.y1) / 2 - p.y0) * d.height, 2)) / ((p.y1 - p.y0) * d.height) AS dist
          FROM instances p JOIN instances h
            ON h.run_id = p.run_id AND h.media_id = p.media_id AND h.frame_idx = p.frame_idx AND h.class = 'hard_hat'
          JOIN media d ON d.media_id = p.media_id
          WHERE p.run_id = ? AND p.class = 'person' AND p.score >= ?
            AND greatest(0, least(h.x1, p.x1) - greatest(h.x0, p.x0)) * greatest(0, least(h.y1, p.y1) - greatest(h.y0, p.y0))
                >= ? * (h.x1 - h.x0) * (h.y1 - h.y0)
            AND (h.y0 + h.y1) / 2 <= p.y0 + ? * (p.y1 - p.y0)
          QUALIFY row_number() OVER (PARTITION BY h.instance_idx ORDER BY dist, p.instance_idx) = 1),
        worn AS (SELECT person, max(score) AS score FROM fits GROUP BY person)
        SELECT p.* EXCLUDE (run_id, class, score), 'hardhat' AS class, worn.score
        FROM instances p JOIN worn ON p.instance_idx = worn.person
        WHERE p.run_id = ? ORDER BY p.instance_idx""", [sam.id, PERSON_GATE, INSIDE, HAT_TOP, sam.id]).to_arrow_table()
    cols = m.sql("SELECT * EXCLUDE (run_id) FROM instances LIMIT 0").to_arrow_table().schema.names
    table = table.select(cols)
    with m.writer(step="research.m6_hat_rule", inputs=inputs, config=config) as w:
        w.write("instances", table)
    print(f"RULE {w.run_id}: {table.num_rows} hardhat boxes", flush=True)
    return m.run(w.run_id)


def label() -> None:
    for name, frames_id in (("val", VAL), ("pool", POOL)):
        t0 = time.time()
        run = labels(frames_id)
        print("RESULT", json.dumps({"labels": name, "frames": frames_id, "run": run.id}),
              f"[{(time.time() - t0) / 60:.1f} min]", flush=True)


def tagged(step: str, tags: dict):
    rid = next((r for r, tg in m.sql("SELECT run_id, tags FROM runs WHERE step = ? ORDER BY run_id DESC", [step]).fetchall()
                if json.loads(tg or "{}") == tags), None)
    return m.run(rid) if rid else None


def gate() -> str:
    return f"score >= {HAT_GATE}"


def selection(name: str, seed: int, rule_pool):
    cands = m.run(POOL)
    if name == "random_turns":   # M5's and 4b's draw, reused
        src = cands
    elif name == "hat_turns":    # the pool frames where the teacher sees a hard-hatted person
        src = existing("curate.with_labels", [cands.id, rule_pool.id], where=gate())
        if src is None:
            src = curate.with_labels(m, cands, rule_pool, where=gate())
    else:
        raise ValueError(name)
    run = existing("curate.select", [src.id], method="random", n_max=N_MAX, seed=seed, scope="stream")
    if run is None:
        run = curate.select(m, src, None, method="random", n_max=N_MAX, seed=seed, scope="stream")
    return run


def student(picks, n: int, seed: int, rule_pool, val, test, truth, tags: dict) -> dict:
    started = time.time()
    ds = m.dataset(labels=[rule_pool], frames=picks, top=n, gate=gate(), duplicate_iou=DUP)
    export_tags = {"m6": "step6d", "rule": RULE, "selection": tags["selection"], "selection_seed": seed, "n": n}
    exp = tagged("export.yolo", export_tags)
    if exp is None:
        exp = export.yolo(m, ds, classes=["hardhat"], val=val, tags=export_tags)
    st = existing("yolo.train", [exp.id], seed=seed, warmup_bias_lr=0.1, **RECIPE)
    if st is None:
        st = yolo.train(m, exp, model=YOLO, seed=seed, warmup_bias_lr=0.1, tags=tags, **RECIPE)
    preds = existing("yolo.predict", [st.id, test.id], imgsz=RECIPE["imgsz"], max_det=100, conf=0.001)
    if preds is None:
        preds = yolo.predict(m, st, test, imgsz=RECIPE["imgsz"], classes=["hardhat"], tags=tags)
    ev = existing("evaluate.coco", [preds.id, truth.id])
    if ev is None:
        ev = evaluate.coco(m, preds, truth, tags=tags)
    scores = dict(m.sql("SELECT name, value FROM metrics WHERE run_id = ?", [ev.id]).fetchall())
    out = {**tags, "boxes": len(ds.boxes), "export": exp.id, "train": st.id, "eval": ev.id,
           "AP50": round(scores["mAP50"], 4), "mAP": round(scores["mAP50-95"], 4)}
    print("RESULT", json.dumps(out), f"[{(time.time() - started) / 60:.1f} min]", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "results.jsonl").open("a") as f:
        f.write(json.dumps(out) + "\n")
    return out


def curve() -> None:
    rule_pool, rule_val = hardhat_boxes(labels(POOL)), hardhat_boxes(labels(VAL))
    val = m.dataset(labels=[rule_val], frames=m.run(VAL), gate=gate(), duplicate_iou=DUP)
    test = m.run(m.sql("SELECT run_id FROM runs WHERE step = ? ORDER BY run_id DESC LIMIT 1",
                       [TEST_FRAMES_STEP]).fetchall()[0][0])
    truth = m.run(TEST_TRUTH)
    print(f"VAL {len(val.boxes)} hardhat boxes on {VAL}", flush=True)
    for name in ("hat_turns", "random_turns"):
        for seed in (0, 1, 2):
            picks = selection(name, seed, rule_pool)
            print("SELECTION", name, seed, picks.id, flush=True)
            for n in BUDGETS[name]:
                tags = {"m6": "step6d", "rule": RULE, "selection": name, "n": n, "seed": seed, "warmup_bias_lr": 0.1}
                student(picks, n, seed, rule_pool, val, test, truth, tags)


if __name__ == "__main__":
    {"label": label, "curve": curve}[sys.argv[1]]()
