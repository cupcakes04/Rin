# M6 step 4: the curve on the Transporter

**Shared by every part** (each part's rule, set before training, is in its section): every student trains on SAM3 "yellow cart" labels at gate 0.3 (D-47) with D-40's recipe. It picks its best epoch on the new val: 500 frames, 363 SAM3 boxes, `20261202-082032-curate.union-b5e8`, built from 250 W016 frames where SAM3 sees a Transporter plus 250 at random from W006 and W016. It is scored on the checked 600 W015 frames (`20261201-204720-export.coco-ed09`). False alarms are boxes ≥ 0.5 per frame on M5's 176 W020 test frames, which hold no Transporter. One prediction run covers both sets (`20261202-082032-curate.union-1513`, 892 frames).

**What the pool holds** (measured 2026-12-02): SAM3 puts no Transporter box in the pallet-truck warehouse (2026 W000–W004, 58 cameras), so M5's false-positive cameras don't recur. Its false alarms are 4 streams of 2025 W001, W003 and W005 with no Transporter in the dataset: a parked yellow forklift cut off at the frame's edge, boxed on 24–230 frames each, 656 frames, 10% of SAM3's 6,583 Transporter frames (the "parked-forklift streams" below; about 3% of picks under turns, 4 of 124 streams). 1.4 SAM3 boxes per Transporter frame. Neither gate the M5 audit proposed (a count per stream, a box on a neighbouring frame) catches a parked object, so the labels stay as SAM3 gives them, the labels a real user gets; 4d measures what they cost, and the same-spot rule catches them ([4e](#4e-review-by-group-at-1)).

## 4a: the seed check

**The question:** how much of a student's score is the training seed's luck, and does Ultralytics' bias warm-up (`warmup_bias_lr` 0.1, against M4's 0) reduce it ([parked debt](../../notes/milestones/README.md#parked-debt), from audit 2026-11-30 §1.4)? **The rule, set before the run:** if 0.1 at least halves the sparse selection's spread over training seeds, and lowers neither selection's mean by more than 0.02, step 4 trains at 0.1.

**Setup:** two selections, each drawn once (seed 0) and held fixed, N = 100.
- **Sparse:** random in turns, M5's draw `20261129-163000-curate.select-5d89`; 8 of its 100 frames hold a SAM3 Transporter (11 boxes).
- **Dense:** SAM3's Transporter frames in turns, `20261202-082034-curate.select-3a72`; 125 boxes on 100 frames.

Each was trained with seeds 0, 1 and 2, at both settings: 12 students, about 12 min each.

| Selection (N = 100) | `warmup_bias_lr` | AP50, training seeds 0, 1, 2 | mean | spread | epoch-1 class loss | W020 false alarms per frame |
|---|---|---|---|---|---|---|
| random in turns (sparse) | 0 | 0.266, 0.102, 0.438 | 0.269 | 0.337 | 67, 263, 333 | 0.00, 0.00, 0.00 |
| random in turns (sparse) | 0.1 | 0.313, 0.354, 0.410 | **0.359** | **0.097** | 28, 118, 175 | 0.00, 0.00, 0.00 |
| Transporter frames in turns (dense) | 0 | 0.901, 0.912, 0.869 | 0.894 | 0.043 | 7, 27, 28 | 0.02, 0.01, 0.01 |
| Transporter frames in turns (dense) | 0.1 | 0.882, 0.923, 0.863 | 0.890 | 0.060 | 4, 12, 12 | 0.00, 0.11, 0.01 |

**Verdict: switch to 0.1** (2026-12-02, by the rule).
- On the sparse selection the spread falls from 0.337 to 0.097, less than a third. The mean rises by 0.09.
- On the dense selection the mean moves by −0.004.
- The first-epoch class loss is about halved, as the audit's explanation predicts: without warm-up, a new class head with a bad random start floods every anchor with background loss, and a batch with few boxes can't pull it back.

D-40 now states 0.1; `yolo.train`'s default follows. M5's comparisons stand: the seed shifted every method alike there.

**What it shows beyond the rule:**
- **Training luck was large exactly where the frames are sparse.** At 0, three seeds on the same 100 frames ranged over 0.34 AP50, the size of most of M5's differences between methods at 25 frames. Sparse methods' ranges in M5 were partly this.
- **SAM3's Transporter frames win by a mile at N = 100:** 0.89 against random's 0.36 at the better setting. A student trained on 100 of them scores well above SAM3 itself (0.645, [m6_stock_teacher](../m6_stock_teacher/README.md)). Every Transporter in the dataset is one 3D model, so once a student has seen it from enough sides it finds it more reliably than a teacher prompted with words. Real objects vary more.
- **Few false alarms on W020,** whose yellow forklifts and pallet trucks are the look-alikes: 0.00–0.11 per frame.
- **The ceiling is near.** At 0.89 with 100 frames, selections that differ only in which Transporter frames they choose (4c) have little room above 50 frames.

Runs: tagged `{"m6": "step4a", …}`; the numbers per student are in `workspace/research/m6_curve/results.jsonl`.

## 4b: the main curve

**The rule (D-17, as in M5):** `transporter_turns` at 250 frames or fewer beats random's 500, with the 95% interval over test cameras above zero. Each seed sets both the selection and the training; `warmup_bias_lr` 0.1. 30 students, about 6 h.

![AP50 against frames and against SAM3 boxes](curve.png)

| Selection | N | AP50, seeds 0, 1, 2 | mean | mAP50-95 mean | SAM3 boxes in the picks | W020 false alarms per frame |
|---|---|---|---|---|---|---|
| random in turns | 25 | 0.437, 0.117, 0.323 | 0.292 | 0.162 | 3, 1, 3 | 0.03, 0.00, 0.00 |
| random in turns | 50 | 0.261, 0.230, 0.487 | 0.326 | 0.131 | 3, 3, 7 | 0.00, 0.00, 0.00 |
| random in turns | 100 | 0.313, 0.334, 0.665 | 0.437 | 0.252 | 11, 8, 18 | 0.00, 0.00, 0.00 |
| random in turns | 250 | 0.625, 0.455, 0.730 | 0.604 | 0.331 | 31, 24, 39 | 0.00, 0.00, 0.00 |
| random in turns | 500 | 0.868, 0.705, 0.838 | 0.804 | 0.542 | 82, 65, 93 | 0.00, 0.00, 0.00 |
| SAM3's Transporter frames in turns | 25 | 0.797, 0.780, 0.782 | 0.786 | 0.627 | 38, 29, 31 | 0.00, 0.07, 0.04 |
| SAM3's Transporter frames in turns | 50 | 0.813, 0.822, 0.818 | 0.818 | 0.651 | 65, 62, 62 | 0.05, 0.10, 0.01 |
| SAM3's Transporter frames in turns | 100 | 0.882, 0.890, 0.853 | 0.875 | 0.725 | 125, 121, 125 | 0.00, 0.09, 0.00 |
| SAM3's Transporter frames in turns | 150 | 0.911, 0.854, 0.917 | 0.894 | 0.745 | 185, 179, 184 | 0.08, 0.01, 0.02 |
| SAM3's Transporter frames in turns | 250 | 0.935, 0.878, 0.906 | 0.906 | 0.764 | 297, 301, 298 | 0.01, 0.01, 0.01 |

AP50 differences, seed means, 2,000 resamples of the 13 W015 test cameras (3 of them without a Transporter; a draw of only those is drawn again):

| A | B | A − B | 95% interval | Resamples A > B |
|---|---|---|---|---|
| Transporter frames, 25 | random, 25 | +0.494 | [+0.431, +0.563] | 100% |
| Transporter frames, 50 | random, 50 | +0.492 | [+0.457, +0.529] | 100% |
| Transporter frames, 100 | random, 100 | +0.438 | [+0.377, +0.493] | 100% |
| Transporter frames, 250 | random, 250 | +0.303 | [+0.245, +0.366] | 100% |
| Transporter frames, 25 | random, 500 | −0.017 | [−0.056, +0.041] | 27% |
| Transporter frames, 50 | random, 500 | +0.014 | [−0.023, +0.062] | 77% |
| Transporter frames, 100 | random, 500 | +0.071 | [+0.027, +0.134] | 100% |
| Transporter frames, 250 | random, 500 | +0.103 | [+0.058, +0.160] | 100% |
| Transporter frames, 100 | SAM3 (teacher) | +0.230 | [+0.079, +0.368] | 100% |
| Transporter frames, 250 | SAM3 (teacher) | +0.262 | [+0.106, +0.394] | 100% |

**Verdict: passes** (2026-12-02). At 100 frames, SAM3's Transporter frames beat random's 500 by +0.071 AP50, interval [+0.027, +0.134]; at 250 by +0.103.

**What it shows:**
- **25 chosen frames match 500 random ones** (−0.017, interval across zero). On a concept stock can't detect, the teacher's own detections pick the frames worth checking, and a person checks 20 times fewer.
- **The win is in the frames, not the boxes, as in M5.** Against SAM3 boxes in the picks (right plot) the two curves nearly meet: random's 500 frames hold about 80 boxes and score 0.80; 50 Transporter frames hold about 63 and score 0.82. Selection wins by not spending the budget on empty frames.
- **Random stays at the mercy of luck while its picks are nearly empty:** at 25–100 frames it holds 1–18 boxes and its seeds span 0.26–0.35 AP50 even at `warmup_bias_lr` 0.1. Transporter frames span at most 0.06.
- **Students pass their teacher from 25 frames** (0.786 against SAM3's 0.645), and by +0.23 at 100 with the interval above zero. As 4a noted, this dataset's Transporter is one 3D model, which a student learns from few views; real objects vary more.
- **The parked-forklift errors cost a little, on the test scene's own forklifts** (see [the look-alikes on W015](#the-look-alikes-on-w015)): W020's forklifts look different and draw 0.10 false alarms per frame or fewer, but W015 holds two yellow forklifts of the very model SAM3 mistook, and students at 100 frames put 3–19 boxes on them.

## 4c: varied objects, per box

### Before training: what the box groups hold

Box vectors: `20261202-110524-dinov3.embed_boxes-2811`, 9,225 SAM3 boxes (≥ 0.3) on 6,623 frames, at 1792×1008, 30% context, 5.9 frames/s. k-means into 25 groups, as `curate.select` runs it (seed 0); `curve.py clusters` prints the full table.

- **The groups mostly don't follow cameras.**
  - 13 of 25 span 5–7 of the 7 scenes with a Transporter and 30–64 streams, none holding more than a fifth of a group. They differ by size (median height 54 to 261 px) and look.
  - 8 span the 2 scenes of the 2026 warehouse (W012, W013), whose Transporters work in a different setting.
  - 4 are one camera's view (largest stream 64–98% of the group): groups 3, 7, 11 and 19, 708 boxes in all.
- **SAM3's false alarms form 2 groups of their own.**
  - Group 4: 429 boxes, 398 of them on the parked-forklift streams, median 701 px tall: the cut-off forklift at the frame's edge.
  - Group 3: 248 boxes, 240 of them on those streams.
  - One box per group per round gives them about 2 of every 25 picks (8%), against about 3% under cameras in turns. The cost of leaving SAM3's errors in shows up here, as agreed; it is counted in the picks when 4c runs.

### The result

**The rule:** varied boxes beat `transporter_turns` at 2 or more budgets with the interval above zero; a tie leaves it an idea.

| Selection | N | AP50, seeds 0, 1, 2 | mean | mAP50-95 mean | SAM3 boxes in the picks | W020 false alarms per frame |
|---|---|---|---|---|---|---|
| varied boxes | 25 | 0.692, 0.637, 0.639 | 0.656 | 0.520 | 49, 54, 49 | 0.00, 0.07, 0.05 |
| varied boxes | 50 | 0.827, 0.821, 0.812 | 0.820 | 0.654 | 99, 111, 115 | 0.09, 0.11, 0.00 |
| varied boxes | 100 | 0.832, 0.844, 0.875 | 0.850 | 0.704 | 200, 228, 216 | 0.09, 0.08, 0.04 |
| varied boxes | 150 | 0.826, 0.770, 0.807 | 0.801 | 0.652 | 307, 325, 326 | 0.00, 0.06, 0.08 |

| A | B | A − B | 95% interval | Resamples A > B |
|---|---|---|---|---|
| varied boxes, 25 | Transporter frames in turns, 25 | −0.130 | [−0.176, −0.063] | 0% |
| varied boxes, 50 | Transporter frames in turns, 50 | +0.002 | [−0.032, +0.033] | 56% |
| varied boxes, 100 | Transporter frames in turns, 100 | −0.025 | [−0.062, +0.009] | 8% |
| varied boxes, 150 | Transporter frames in turns, 150 | −0.093 | [−0.167, −0.030] | 0% |

**Verdict: fails** (2026-12-02). Not a tie: varied boxes lose at 25 and 150 with the interval below zero, and tie at 50 and 100. They hold more boxes than turns at every budget (about 2.1 per frame against 1.25) and still score lower, also per box (the plot's right panel).

**What the picks hold** (`report.py`, seeds 0–2 together; a SAM3 box counts as right when a dataset Transporter box, any size, overlaps it at IoU ≥ 0.5):

| Selection | N | SAM3 boxes per frame | boxes matching a dataset Transporter | frames on the parked-forklift streams | frames from the 2026 warehouse (W012, W013) |
|---|---|---|---|---|---|
| Transporter frames in turns | 25 | 1.31 | 90% | 3% | 19% |
| Transporter frames in turns | 150 | 1.22 | 89% | 3% | 15% |
| varied boxes | 25 | 2.03 | 81% | 7% | 44% |
| varied boxes | 150 | 2.13 | 81% | 5% | 50% |

(50 and 100 lie between: 81% and 89% right, 47–48% and 14% from 2026.)

**Why it loses: two things measured, not separated.**
- **Half its frames come from the 2026 warehouse, against 15–19% under turns; the test is 2025's W015.** k-means gives the 2026 scenes 8 of 25 groups because they look different, and one box per group per round gives every group an equal share, however few boxes it holds. Variety of look is not coverage of where the student will run. Turns over cameras spread the budget by stream, and 2025 has most of the streams.
- **More wrong labels:** 19% of its SAM3 boxes match no dataset Transporter, against 11%; the error groups (3 and 4) take their equal share too.

Which of the two costs more isn't measured. **The wrong labels land on the test:** varied boxes put 36–43 boxes on W015's two yellow forklifts at 100 frames (turns: 3–19), and the dip from 100 to 150 follows them: seeds 1 and 2 drop 0.074 and 0.068 AP50 while their forklift boxes go from 37 to 60 and 36 to 86 ([the look-alikes on W015](#the-look-alikes-on-w015)).

**What it means:** an equal share per group is the wrong rule when groups differ in size, and for a teacher with clustered errors it hands those errors a guaranteed share. A variant worth trying, if varied objects come back: groups inside each stream, or shares in proportion to group size. Neither was run. The box vectors stay: they are what puts the errors into groups a person can reject at once ([review_by_exception](../../notes/ideas/review_by_exception.md)).

## 4d: the rarity arm

**Setup:** the pool thinned by removing whole Transporter appearances at random, so that 5% or 1% of its frames hold a dataset Transporter of at least 32 px (`curve.py thin`, step `research.m6_thin`; each seed thins its own pools, and a seed's 1% pool lies inside its 5% pool). The parked-forklift streams stay whole. On each pool: random in turns against SAM3's Transporter frames in turns, at 25, 50, 100 and 250 frames, seeds 0–2; 48 students.

| Pool | frames | with a Transporter ≥ 32 px | SAM3's Transporter frames | of them, holding a dataset Transporter |
|---|---|---|---|---|
| 5%, seeds 0, 1, 2 | 33,161–33,441 | 4.85–5.00% | 1,284–1,377 | 46–50% |
| 1%, seeds 0, 1, 2 | 31,467–31,598 | 0.71% (seed 0: one large appearance tipped it), 1.00%, 0.97% | 783–857 | 12–19% |

**The rule, set before training:** at each level, Transporter frames beat random at the same N at every budget, interval over test cameras above zero; and the gap at N = 100 grows from 4b's +0.438 (31%) to 5% to 1%.

![AP50 against frames at 31%, 5% and 1%](rarity.png)

| Selection | N | AP50, seeds 0, 1, 2 | mean | mAP50-95 mean | SAM3 boxes in the picks | W020 false alarms per frame |
|---|---|---|---|---|---|---|
| Transporter frames, 5% pool | 25 | 0.719, 0.771, 0.711 | 0.734 | 0.571 | 30, 27, 29 | 0.08, 0.12, 0.13 |
| Transporter frames, 5% pool | 50 | 0.733, 0.776, 0.822 | 0.777 | 0.603 | 56, 57, 59 | 0.22, 0.01, 0.11 |
| Transporter frames, 5% pool | 100 | 0.851, 0.834, 0.873 | 0.853 | 0.691 | 112, 112, 117 | 0.10, 0.02, 0.01 |
| Transporter frames, 5% pool | 250 | 0.845, 0.890, 0.841 | 0.859 | 0.707 | 296, 283, 302 | 0.01, 0.00, 0.01 |
| random, 5% pool | 25 | 0.000, 0.000, 0.000 | 0.000 | 0.000 | 0, 0, 0 | 0.00, 0.00, 0.00 |
| random, 5% pool | 50 | 0.000, 0.382, 0.335 | 0.239 | 0.097 | 0, 4, 3 | 0.00, 0.00, 0.00 |
| random, 5% pool | 100 | 0.000, 0.210, 0.349 | 0.186 | 0.050 | 0, 6, 3 | 0.00, 0.00, 0.00 |
| random, 5% pool | 250 | 0.000, 0.437, 0.094 | 0.177 | 0.062 | 2, 11, 4 | 0.00, 0.00, 0.00 |
| Transporter frames, 1% pool | 25 | 0.495, 0.335, 0.507 | 0.446 | 0.299 | 25, 27, 26 | 0.07, 0.04, 0.02 |
| Transporter frames, 1% pool | 50 | 0.543, 0.645, 0.523 | 0.570 | 0.412 | 53, 52, 51 | 0.18, 0.10, 0.00 |
| Transporter frames, 1% pool | 100 | 0.557, 0.768, 0.481 | 0.602 | 0.463 | 105, 107, 101 | 0.28, 0.07, 0.00 |
| Transporter frames, 1% pool | 250 | 0.669, 0.813, 0.711 | 0.731 | 0.598 | 256, 272, 255 | 0.02, 0.00, 0.02 |
| random, 1% pool | 25 | 0.001, 0.000, 0.000 | 0.000 | 0.000 | 1, 0, 1 | 0.00, 0.00, 0.00 |
| random, 1% pool | 50 | 0.000, 0.000, 0.000 | 0.000 | 0.000 | 1, 0, 1 | 0.00, 0.00, 0.00 |
| random, 1% pool | 100 | 0.000, 0.011, 0.000 | 0.004 | 0.001 | 2, 2, 1 | 0.00, 0.00, 0.00 |
| random, 1% pool | 250 | 0.000, 0.001, 0.016 | 0.006 | 0.001 | 3, 4, 3 | 0.00, 0.00, 0.00 |

| A | B | A − B | 95% interval |
|---|---|---|---|
| Transporter frames, 5%, 25 / 50 / 100 / 250 | random, 5%, same N | +0.734 / +0.538 / +0.666 / +0.682 | lowest bound +0.480 |
| Transporter frames, 1%, 25 / 50 / 100 / 250 | random, 1%, same N | +0.445 / +0.570 / +0.599 / +0.725 | lowest bound +0.360 |
| Transporter frames, 5%, 25 / 50 / 100 / 250 | the same at 31% (4b) | −0.053 / −0.041 / −0.022 / −0.048 | [−0.087, −0.020] / [−0.083, +0.000] / [−0.052, +0.005] / [−0.074, −0.015] |
| Transporter frames, 1%, 25 / 50 / 100 / 250 | the same at 31% (4b) | −0.341 / −0.247 / −0.273 / −0.176 | [−0.450, −0.182] / [−0.318, −0.145] / [−0.369, −0.130] / [−0.252, −0.093] |

**What the picks hold** (SAM3 boxes against the dataset's, as in 4c):

| Selection | N | SAM3 boxes per frame | boxes matching a dataset Transporter | frames on the parked-forklift streams |
|---|---|---|---|---|
| Transporter frames, 31% (4b) | 25–150 | 1.22–1.31 | 89–90% | 3% |
| Transporter frames, 5% pool | 25–250 | 1.14–1.17 | 65–71% | 11–15% |
| Transporter frames, 1% pool | 25–250 | 1.04 | 33–40% | 17–47% |

**Verdict: mixed** (2026-12-03, by the rule).
- **First half passes:** selection beats random at every budget at both levels, with every interval far above zero. Random's picks hold 0–11 Transporter boxes; at 1% its students score nothing at any budget up to 250.
- **Second half fails:** the gap at N = 100 grows from +0.438 (31%) to +0.666 (5%) but falls back to +0.599 (1%). Random has nowhere lower to go, so the gap follows selection's own drop.

**What it shows:**
- **At 5% selection barely notices the rarity:** −0.02 to −0.05 against 4b, though a third of its boxes are now wrong.
- **At 1% the teacher's errors take over.** Only 33–40% of the boxes it trains on are real Transporters; the rest are mostly SAM3's parked-forklift false alarms (up to 47% of the frames at 250), which stay as the real ones thin out. Selection then loses 0.18–0.34 AP50 against 4b, and the 3 seeds spread up to 0.29.
- **So for a rare concept the scarce thing moves from the frames to the teacher's precision.** Finding the frames worked at every level; checking what the teacher put on them is what a 1% concept needs. The 4c groups put exactly these errors into 2 groups ([review by group](../../notes/ideas/review_by_exception.md#check-by-group-not-by-box-the-user-2026-12-02-after-m6-step-4cs-groups)), which 4e measures.

## 4e: review by group at 1%

**Setup:** on each seed's 1% pool, SAM3's Transporter boxes (gate 0.3) are grouped by their DINOv3 box vectors (4c's, k-means into 25 groups). 5 boxes are shown from each group, 125 per pool. A group is rejected when most of its 5 shown boxes are wrong. The person is simulated by the dataset: a box is real when it matches a dataset Transporter at IoU ≥ 0.5. Frames left with no kept box drop out; then Transporter frames in turns, as in 4d, at 25, 50, 100 and 250, seeds 0–2 (`curve.py review_groups`, then `review`; step `research.m6_review_groups`).

**The rule, set before training:** at N = 100, win back at least half of 4d's −0.273 at 1% (so +0.137 or more against 4d's 1%), with the interval above zero.

**The review:**

| Seed | Groups rejected | Wrong boxes removed | Real boxes lost | Boxes kept, real | Frames left |
|---|---|---|---|---|---|
| 0 | 20 of 25 | 708 of 708 | 5 of 92 | 87, 100% | 86 |
| 1 | 13 of 25 | 700 of 710 | 3 of 182 | 189, 95% | 168 |
| 2 | 15 of 25 | 694 of 702 | 1 of 116 | 123, 93% | 122 |

So 125 boxes shown removed 99% of the wrong boxes and lost 1–5% of the real ones. Few frames are left, so N = 250 (and N = 100 for seed 0) trains on all of them: the 250 point, and seed 0's 100, are the same students as the largest budget below them that the frames allow.

| Selection | N | AP50, seeds 0, 1, 2 | mean | mAP50-95 mean | SAM3 boxes in the picks | W020 false alarms per frame |
|---|---|---|---|---|---|---|
| Transporter frames, 1% pool, reviewed | 25 | 0.574, 0.786, 0.621 | 0.660 | 0.469 | 26, 30, 25 | 0.24, 0.10, 0.08 |
| Transporter frames, 1% pool, reviewed | 50 | 0.652, 0.820, 0.798 | 0.757 | 0.563 | 51, 58, 51 | 0.15, 0.22, 0.02 |
| Transporter frames, 1% pool, reviewed | 100 | 0.613, 0.882, 0.880 | 0.792 | 0.631 | 87, 113, 101 | 0.11, 0.00, 0.06 |
| Transporter frames, 1% pool, reviewed | 250 (86, 168, 122 frames) | 0.613, 0.881, 0.872 | 0.789 | 0.635 | 87, 189, 123 | 0.11, 0.06, 0.02 |

| A | B | A − B | 95% interval |
|---|---|---|---|
| reviewed, 1%, 25 / 50 / 100 / 250 | not reviewed, 1% (4d), same N | +0.215 / +0.187 / **+0.190** / +0.058 | [+0.051, +0.313] / [+0.054, +0.278] / **[+0.023, +0.303]** / [−0.041, +0.138] |
| reviewed, 1%, 25 / 50 / 100 / 250 | full pool, 31% (4b), same N | −0.126 / −0.061 / −0.083 / −0.117 | [−0.206, −0.062] / [−0.099, −0.028] / [−0.124, −0.051] / [−0.160, −0.077] |

**Verdict: passes** (2026-12-03, by the rule). At N = 100 the review wins back +0.190 of the −0.273, interval [+0.023, +0.303]. It also wins at 25 and 50; at 250 it ties, since it trains on 86–168 frames against 4d's 250.

**What it shows:**
- **The teacher's errors were the 1% problem, and a group review fixes them cheaply.** 125 boxes looked at per pool removed about 700 wrong ones.
- **Seeds 1 and 2 recover fully:** 0.882 and 0.880 at N = 100, against 4b's 0.875 on the full pool. The remaining −0.083 is seed 0, whose pool is left with 92 real boxes in all (86 frames after the review). With the labels clean, what limits it is how few real appearances the pool holds, not selection.
- **A free rule does nearly as much here** (audit 2026-12-04 §1.3; `look_alikes.py same_spot`). Every wrong box is a parked forklift: same camera, same spot. `human.suspects`' same-spot rule (M3, built for bags on bleachers), run on the frames where SAM3 saw a Transporter, flags 661–662 of the 702–710 wrong boxes (93%) and no real one, with no person and no GPU; the review by group showed 125 boxes per pool, removed 99% and lost 1–5 real ones. Students on the rule's labels weren't trained; the labels differ by about 45 wrong boxes per pool. **On the full pool it isn't free of loss** (the audit's follow-up, 2026-12-05): it flags 955 of 1,499 wrong boxes (64%) and 74 of 7,726 real ones (1%), on 6 streams where a real Transporter paused (3–25 flagged boxes each). So it marks suspects for a person to glance at, one thumbnail per spot, rather than boxes to drop.
- **So what 4e shows is that removing the teacher's errors fixes 1%, not that grouping is needed.** Grouping earns its cost for errors that move (a look-alike driving around), which a same-spot rule can't catch; none was tested.
- **Two limits:**
  - the person is simulated by the dataset's boxes, so a real person's time and mistakes are not measured, only the 125 boxes shown;
  - the errors here are one look-alike (the parked forklift), which groups well and stands still. Whether a teacher's mistakes still form their own groups on real footage is the open question in [review by group](../../notes/ideas/review_by_exception.md#check-by-group-not-by-box-the-user-2026-12-02-after-m6-step-4cs-groups).

## The look-alikes on W015

Measured 2026-12-04 after the outside audit (§1.2; `look_alikes.py forklifts`). W015, the test scene, holds two parked yellow forklifts, the same 3D model SAM3 boxed as a Transporter on the pool's parked-forklift streams; W020, where false alarms were counted so far, holds dark and orange ones. A student's boxes scoring ≥ 0.5 on the 600 checked W015 frames that overlap a dataset forklift at IoU ≥ 0.3:

| Step | Selection | N | AP50, seeds 0, 1, 2 | boxes on W015's forklifts, seeds 0, 1, 2 |
|---|---|---|---|---|
| 4b | Transporter frames in turns | 100 | 0.882, 0.890, 0.853 | 19, 15, 3 |
| 4b | Transporter frames in turns | 150 | 0.911, 0.854, 0.917 | 0, 29, 0 |
| 4c | varied boxes | 100 | 0.832, 0.844, 0.875 | 43, 37, 36 |
| 4c | varied boxes | 150 | 0.826, 0.770, 0.807 | 16, 60, 86 |
| 4d | Transporter frames in turns, 1% pool | 100 | 0.557, 0.768, 0.481 | 97, 126, 208 |
| 4e | reviewed, 1% pool (seeds 1, 2) | 100 | 0.882, 0.880 | 0, 0 |

- **What students learn from the teacher's errors shows up as false alarms on that same look-alike in the test scene.** It explains 4b's one low seed at 150 (29 boxes), 4c's dip at 150, and 4d's collapse at 1%, where students put 97–208 boxes on the two forklifts; 4e's review removes them all.
- **The verdicts don't change** (4b passes, 4c fails, 4d mixed, 4e passes); the reasons above are corrected.
- **Lesson:** false alarms are counted on the test scene's own look-alikes, by class, not only on a scene without the concept.

## Files

- [look_alikes.py](look_alikes.py): the two checks after the audit, `forklifts` and `same_spot` (CPU).
- [curve.py](curve.py): `seeds` (4a), `curve` (4b), `boxes`, `clusters` and `variety` (4c), `thin` and `rarity` (4d), `review_groups` and `review` (4e), `report` (4a's table). Resumable: finished runs are reused.
- [report.py](report.py): 4b to 4e's tables, the camera bootstrap, what the picks hold, [curve.png](curve.png) and [rarity.png](rarity.png) (`uv run --with matplotlib`).
