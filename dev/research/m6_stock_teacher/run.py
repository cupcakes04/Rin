"""M6 step 2: is stock yolo26s blind to the Transporter, and can SAM3 teach it? Which prompt?

    uv run python dev/research/m6_stock_teacher/run.py cpu   # prompt-picking frames and their reference
    uv run python dev/research/m6_stock_teacher/run.py gpu   # stock, SAM3 per prompt, the winner on the test

The prompt is picked on pool frames, never on test frames: 300 pool candidates at random, scored
against the dataset's own Transporter boxes at least 32 px tall (unchecked, so hidden ones count
as misses for every prompt alike: good enough to rank prompts, not to score the teacher). The
prompt with the best AP50 there is then scored on the person-checked test (step 1), and its boxes
at score 0.5 or more on M5's 176 W020 test frames are counted: W020 holds no Transporter, so each
is a false alarm. Resumable: a step already run on the same inputs with the same config is reused.
"""
import json
import subprocess
import sys

from rin import Master, curate, evaluate, export, truth
from rin.servants import sam3, yolo

REV = "d38193be60906679124732a4be9a6516821e2bed"
POOL = "20261128-160352-curate.dedupe-c39b"           # M5's pool candidates
TEST_FRAMES = "20261201-191208-curate.random-6cae"     # step 1's 600 W015 frames
TEST_TRUTH = "20261201-204720-export.coco-ed09"        # the person's check, as COCO
M5_TEST_FRAMES = "20261128-113621-curate.random-0390"  # M5's 300 (124 W015, 176 W020)
YOLO = "workspace/checkpoints/yolo/yolo26s.pt"
SAM3 = "workspace/checkpoints/sam3/sam3.pt"
PROMPTS = ["transporter", "yellow robot", "mobile robot", "autonomous mobile robot", "AGV", "robot",
           # round 2, after round 1 showed "transporter" finding NovaCarters and "yellow robot" finding forklifts:
           # what it looks like, not what it is
           "flat yellow robot", "low yellow vehicle", "yellow cart", "automated guided vehicle", "robot vacuum",
           "yellow platform on wheels"]
GATE, MIN_H = 0.5, 32

m = Master("workspace/store")


def existing(step: str, inputs: list[str], **config) -> str | None:
    """The latest run of `step` on exactly these inputs whose config holds these values."""
    for run_id, cfg in m.sql("SELECT run_id, config FROM runs WHERE step = ? AND inputs = ? ORDER BY run_id DESC",
                             [step, inputs]).fetchall():
        cfg = json.loads(cfg)
        if all(cfg.get(k) == v for k, v in config.items()):
            return run_id
    return None


def reuse(run_id, make):
    return m.run(run_id) if run_id else make()


def cpu() -> dict:
    pool = m.run(POOL)
    frames = reuse(existing("curate.random", [pool.id], n=300, seed=0), lambda: curate.random(m, pool, n=300, seed=0))
    labels = reuse(existing("truth.smartspaces", [frames.id], revision=REV),
                   lambda: truth.smartspaces(m, frames, revision=REV))
    others = sorted(set(labels.instances().df()["class"]) - {"transporter"})
    gt = reuse(existing("export.coco", [labels.id], classes=["transporter"], min_height_px=MIN_H),
               lambda: export.coco(m, labels, classes=["transporter"], drop=others, min_height_px=MIN_H))
    n_pos = m.sql("""SELECT count(DISTINCT (media_id, frame_idx)), count(*) FROM instances i JOIN media d USING (media_id)
                     WHERE i.run_id = ? AND i.class = 'transporter' AND (i.y1 - i.y0) * d.height >= ?""",
                  [labels.id, MIN_H]).fetchall()[0]
    print(f"PICK FRAMES {frames.id} (300 pool candidates; {n_pos[0]} with a Transporter >= {MIN_H} px, {n_pos[1]} boxes)",
          f"REFERENCE {gt.id}", flush=True)
    return {"frames": frames, "gt": gt}


def gpu_free_gib() -> float:
    out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
                         check=True, capture_output=True, text=True).stdout.split(",")
    return (int(out[1]) - int(out[0])) / 1024


def ap50(ev) -> float:
    return dict(m.sql("SELECT name, value FROM metrics WHERE run_id = ?", [ev.id]).fetchall())["mAP50"]


def gpu(c: dict) -> None:
    if (free := gpu_free_gib()) < 7:
        raise RuntimeError(f"Only {free:.1f} GiB of GPU memory is free; SAM3 needs about 6. Free the GPU first")
    test, test_gt = m.run(TEST_FRAMES), m.run(TEST_TRUTH)

    stock = reuse(existing("yolo.predict", [test.id], classes=None, imgsz=1280),
                  lambda: yolo.predict(m, YOLO, test, imgsz=1280, tags={"m6": "step2", "what": "stock all classes"}))
    print("STOCK", stock.id, flush=True)

    scores = {}
    for text in PROMPTS:
        prompts = {"transporter": text}
        preds = reuse(existing("sam3.concept", [c["frames"].id], prompts=prompts),
                      lambda: sam3.concept(m, c["frames"], prompts=prompts, checkpoint=SAM3, score_floor=0.1, masks=False))
        n_boxes = m.sql("SELECT count(*) FROM instances WHERE run_id = ?", [preds.id]).fetchall()[0][0]
        if not n_boxes:  # no detection at all: nothing to score, AP is 0
            scores[text] = 0.0
        else:
            ev = reuse(existing("evaluate.coco", [preds.id, c["gt"].id]),
                       lambda: evaluate.coco(m, preds, c["gt"], tags={"m6": "step2", "what": f"pick: {text}"}))
            scores[text] = ap50(ev)
        print(f"PROMPT {text!r}: AP50 {scores[text]:.3f} on pool frames ({preds.id})", flush=True)

    best = max(scores, key=scores.get)
    prompts = {"transporter": best}
    teach = reuse(existing("sam3.concept", [test.id], prompts=prompts),
                  lambda: sam3.concept(m, test, prompts=prompts, checkpoint=SAM3, score_floor=0.1, masks=False))
    ev = reuse(existing("evaluate.coco", [teach.id, test_gt.id]),
               lambda: evaluate.coco(m, teach, test_gt, tags={"m6": "step2", "what": f"sam3 {best}"}))
    print(f"TEST: SAM3 {best!r} AP50 {ap50(ev):.3f} ({teach.id}, eval {ev.id})", flush=True)

    m5 = m.run(M5_TEST_FRAMES)
    neg = reuse(existing("sam3.concept", [m5.id], prompts=prompts),
                lambda: sam3.concept(m, m5, prompts=prompts, checkpoint=SAM3, score_floor=0.1, masks=False))
    fa = m.sql("""SELECT count(*), count(DISTINCT (i.media_id, i.frame_idx)) FROM instances i JOIN media d USING (media_id)
                  WHERE i.run_id = ? AND i.score >= ? AND d.site LIKE '%Warehouse_020'""", [neg.id, GATE]).fetchall()[0]
    print(f"W020 FALSE ALARMS at score >= {GATE}: {fa[0]} boxes on {fa[1]} of 176 frames ({neg.id})", flush=True)


if __name__ == "__main__":
    ctx = cpu()
    if sys.argv[1:] == ["gpu"]:
        gpu(ctx)
