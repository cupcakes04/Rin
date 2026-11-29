# M5 steps 4–5: students on forklifts

## Step 4: one recipe that trains every budget fully

**The question:** does D-40's recipe train every budget, 25 frames to 500, until it has learned what its frames can teach? Otherwise the curve's left end measures training length, not which frames ([M5 step 4](../../notes/milestones/M5.md)).

**Setup:** random in turns over streams, seed 0 (`20261129-123643-curate.select-4920`, ranked to 500); SAM3's boxes at score ≥ 0.5 (D-39). Val: 500 val candidates at random (`20261129-123658-curate.random-8877`, 337 boxes), 500 rather than all 4,625 so the val pass each epoch takes seconds. Scored on the person-checked truth (`20261128-131834-export.coco-b9ed`). Script: [converge.py](converge.py). One seed, so differences of a few points are noise.

**The recipe (D-40):** stock yolo26s, `imgsz` 1280, batch 8, 50 epochs, AdamW `lr0` 0.002, one optimizer step per 8 batches, and a set under 500 frames repeated until an epoch shows at least 500 images (`yolo.train(epoch_images=500)`; hard links, labels with them). Every budget trains the same ~390 steps with the same schedule and val passes; augmentation makes each repeat a different view.

| N | Forklift boxes in the frames | Repeats | Best epoch | **Test AP50** | Test mAP50-95 | FP per frame without a forklift | Train run |
|---|---|---|---|---|---|---|---|
| 0 (stock, truck as forklift) | | | | 0.362 | | | [m5_stock_teacher](../m5_stock_teacher/README.md) |
| 25 | 8 | 20 | 12 | **0.533** | 0.295 | 0.08 | `20261129-145241-yolo.train-8d92` |
| 50 | 19 | 10 | 25 | **0.643** | 0.352 | 0.00 | `20261129-150521-yolo.train-7064` |
| 100 | 35 | 5 | 32 | **0.783** | 0.518 | 0.00 | `20261129-151744-yolo.train-2ecb` |
| 500 | 173 | 1 | 46 | **0.832** | 0.474 | 0.00 | `20261129-130615-yolo.train-e69b` |
| SAM3 (the teacher) | | | | 0.891 | | | |

**Verdict: passes.** AP50 rises with the budget and every val peak comes by epoch 46 of 50. The curve has room: 0.36 to 0.83, against M4's 0.03. mAP50-95 is higher at 100 than at 500 (0.518 against 0.474), on one seed each; step 5's three seeds show whether it is noise. Each run takes about 12.5 min with scoring.

**Tried first, and why they lost** (same frames, test AP50): 50 epochs with no repeats gave 25 frames about 25 optimizer steps, 20 times fewer than 500 frames, and stopped while still learning (0.232; 100 frames 0.433). One optimizer step per batch wrecked both ends (25: 0.085; 500: 0.648; at `lr0` / √8, 25: 0.388, still climbing). More epochs helped but stayed short of equal steps (25 frames at 200 epochs: 0.432). The small budgets' val curves are noisy, so "val still rising at the end" doesn't reliably catch an under-trained run: equal steps does it by construction.
