# M5 step 4: one recipe that trains every budget fully

**The question:** does D-40's recipe train every budget, from 25 frames to 500, until it has learned what its frames can teach? If it doesn't, the low end of the curve measures training length, not which frames were chosen.

**Setup:**
- **Frames:** random in turns over streams, seed 0 (`20261129-123643-curate.select-4920`, ranked to 500).
- **Labels:** SAM3's boxes at score ≥ 0.5 (D-39).
- **Val:** 500 val candidates at random (`20261129-123658-curate.random-8877`, 337 boxes). 500 rather than all 4,625, so each epoch's val pass takes seconds.
- **Test:** scored on the person-checked truth (`20261128-131834-export.coco-b9ed`).
- **Script:** [converge.py](converge.py).
- **Seeds:** one, so differences of a few points are noise.

**The recipe (D-40):**
- Stock yolo26s, `imgsz` 1280, batch 8, 50 epochs, AdamW with `lr0` 0.002.
- One optimizer step per 8 batches.
- A set under 500 frames is repeated until each epoch shows exactly 500 images (`yolo.train(epoch_images=500)`): whole copies, then the remainder drawn by the seed. The budgets here divide 500, so only whole copies ran. The repeats are hard links, and their labels come with them.

Every budget gets the same number of optimizer steps (about 390), the same schedule and the same val passes. Augmentation makes each repeat a different view of the frame.

| N | Forklift boxes in the frames | Repeats | Best epoch | **Test AP50** | Test mAP50-95 | FP per frame without a forklift | Train run |
|---|---|---|---|---|---|---|---|
| 0 (stock, truck as forklift) | | | | 0.362 | | | [m5_stock_teacher](../m5_stock_teacher/README.md) |
| 25 | 8 | 20 | 12 | **0.533** | 0.295 | 0.08 | `20261129-145241-yolo.train-8d92` |
| 50 | 19 | 10 | 25 | **0.643** | 0.352 | 0.00 | `20261129-150521-yolo.train-7064` |
| 100 | 35 | 5 | 32 | **0.783** | 0.518 | 0.00 | `20261129-151744-yolo.train-2ecb` |
| 500 | 173 | 1 | 46 | **0.832** | 0.474 | 0.00 | `20261129-130615-yolo.train-e69b` |
| SAM3 (the teacher) | | | | 0.891 | | | |

**Verdict: passes.**
- **AP50 rises with the budget.** Every val peak comes by epoch 46 of 50.
- **The curve has room:** from 0.36 to 0.83, against M4's 0.03.
- **The mAP50-95 dip was noise.** At 100 frames it is higher than at 500 (0.518 against 0.474), but [step 5](../m5_curve/README.md)'s three seeds don't repeat it.
- **Cost:** each run takes about 12.5 minutes, scoring included.

**Tried first, and why they lost** (same frames, test AP50):
- **50 epochs with no repeats** gave 25 frames about 25 optimizer steps, 20 times fewer than 500 frames got. Training stopped while the model was still learning: 0.232 at 25 frames, 0.433 at 100.
- **One optimizer step per batch** hurt both ends: 0.085 at 25 frames, 0.648 at 500. With `lr0` divided by √8, 25 frames reached 0.388 and was still climbing.
- **More epochs** helped but fell short of equal steps: 25 frames at 200 epochs gave 0.432.

The small budgets' val curves are noisy, so "val still rising at the end" doesn't reliably catch an under-trained run. Giving every budget the same number of steps rules it out by construction.
