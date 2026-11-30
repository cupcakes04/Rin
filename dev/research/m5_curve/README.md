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

## Step 5: the curves

**The question (D-17):** does any selection method reach random's test AP50 with half the frames or fewer? Forklifts, synthetic footage ([M5 step 5](../../notes/milestones/M5.md)).

**Setup:** each method ranks the pool's candidates; budget N is the first N; seeds 0, 1, 2 set both the selection and the training; every student on D-40's recipe; scored on the person-checked test. Five methods as planned (75 students), then four added after their results, at 25–250 frames since the curve was flat above (48 students): 123 students, about 25.7 GPU hours. Scripts: [curve.py](curve.py) trains and scores; [report.py](report.py) reads the store back, prints the tables below and draws both plots. The range is min–max over the three seeds. Top motion's ranking has no seed, so its range is training noise alone: about ±0.05.

### The five planned methods

![Test AP50 against training frames and against forklift boxes](curve.png)

**Test AP50, mean [min–max] over three seeds** (main baseline: random over raw frames, what you get without Rin):

| Method | N = 25 | 50 | 100 | 250 | 500 |
|---|---|---|---|---|---|
| random over raw frames | 0.478 [0.47–0.49] | 0.568 [0.54–0.59] | 0.663 [0.58–0.75] | 0.757 [0.70–0.82] | **0.805** [0.76–0.87] |
| random in turns | 0.536 [0.28–0.69] | 0.608 [0.40–0.73] | 0.699 [0.66–0.78] | **0.803** [0.77–0.86] | 0.805 [0.76–0.84] |
| kcenter | 0.427 [0.34–0.59] | 0.489 [0.40–0.65] | 0.660 [0.46–0.81] | 0.658 [0.55–0.76] | 0.651 [0.55–0.74] |
| kmeans_stratified | 0.473 [0.46–0.48] | 0.534 [0.50–0.56] | 0.597 [0.48–0.67] | 0.764 [0.71–0.85] | 0.808 [0.76–0.84] |
| top motion | 0.391 [0.35–0.44] | 0.370 [0.35–0.40] | 0.393 [0.38–0.40] | 0.431 [0.38–0.47] | 0.476 [0.45–0.50] |

Stock yolo26s scores 0.362 and SAM3 0.891.

**Forklift boxes the students trained on** (mean over seeds; SAM3 ≥ 0.5, overlapping boxes merged):

| Method | 25 | 50 | 100 | 250 | 500 |
|---|---|---|---|---|---|
| random over raw frames | 10 | 18 | 34 | 77 | 161 |
| random in turns | 11 | 16 | 33 | 88 | 170 |
| kcenter | 4 | 12 | 25 | 57 | 126 |
| kmeans_stratified | 8 | 16 | 32 | 94 | 190 |
| top motion | 8 | 16 | 34 | 77 | 145 |

**What each ranking's first 500 frames hold** (seed 0; the pool has 212 streams in 10 scenes; boxes before merging):

| Method | Streams | Scenes | Most frames from one stream | Frames with a forklift | Forklift boxes | Mean SAM3 score |
|---|---|---|---|---|---|---|
| random over raw frames | 199 | 10 | 7 | 133 | 187 | 0.764 |
| random in turns | 212 | 10 | 3 | 133 | 176 | 0.769 |
| kcenter | 174 | 10 | 24 | 107 | 138 | 0.769 |
| kmeans_stratified | 183 | 10 | 20 | 125 | 174 | 0.789 |
| top motion | 54 | 6 | 58 | 116 | 146 | 0.767 |

<details><summary>Every metric <code>evaluate.coco</code> stores, mean over seeds</summary>

| Method | N | boxes | mAP50-95 | mAP50 | mAP75 | mAP_medium | mAP_large | AR1 | AR10 | AR100 | AR_medium | AR_large | fp_per_empty_frame |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| random over raw frames | 25 | 10 | 0.277 | 0.478 | 0.285 | 0.012 | 0.394 | 0.238 | 0.366 | 0.382 | 0.061 | 0.526 | 0.031 |
| random over raw frames | 50 | 18 | 0.355 | 0.568 | 0.375 | 0.069 | 0.475 | 0.291 | 0.428 | 0.428 | 0.156 | 0.549 | 0.000 |
| random over raw frames | 100 | 34 | 0.369 | 0.663 | 0.360 | 0.144 | 0.465 | 0.313 | 0.452 | 0.452 | 0.258 | 0.540 | 0.007 |
| random over raw frames | 250 | 77 | 0.463 | 0.757 | 0.467 | 0.212 | 0.568 | 0.354 | 0.549 | 0.549 | 0.349 | 0.639 | 0.000 |
| random over raw frames | 500 | 161 | 0.466 | 0.805 | 0.462 | 0.316 | 0.533 | 0.347 | 0.575 | 0.578 | 0.426 | 0.646 | 0.000 |
| random in turns | 25 | 11 | 0.315 | 0.536 | 0.327 | 0.284 | 0.351 | 0.275 | 0.433 | 0.441 | 0.393 | 0.462 | 0.007 |
| random in turns | 50 | 16 | 0.352 | 0.608 | 0.370 | 0.330 | 0.373 | 0.280 | 0.442 | 0.444 | 0.365 | 0.479 | 0.003 |
| random in turns | 100 | 33 | 0.379 | 0.699 | 0.373 | 0.238 | 0.444 | 0.319 | 0.488 | 0.488 | 0.337 | 0.556 | 0.003 |
| random in turns | 250 | 88 | 0.455 | 0.803 | 0.456 | 0.336 | 0.507 | 0.353 | 0.560 | 0.561 | 0.462 | 0.605 | 0.003 |
| random in turns | 500 | 170 | 0.445 | 0.805 | 0.418 | 0.335 | 0.502 | 0.347 | 0.555 | 0.563 | 0.466 | 0.606 | 0.000 |
| kcenter | 25 | 4 | 0.172 | 0.427 | 0.101 | 0.038 | 0.231 | 0.177 | 0.253 | 0.257 | 0.092 | 0.332 | 0.000 |
| kcenter | 50 | 12 | 0.213 | 0.489 | 0.101 | 0.091 | 0.277 | 0.212 | 0.354 | 0.395 | 0.254 | 0.458 | 0.021 |
| kcenter | 100 | 25 | 0.322 | 0.660 | 0.290 | 0.218 | 0.379 | 0.267 | 0.473 | 0.474 | 0.362 | 0.525 | 0.003 |
| kcenter | 250 | 57 | 0.274 | 0.658 | 0.169 | 0.166 | 0.338 | 0.222 | 0.421 | 0.449 | 0.365 | 0.487 | 0.000 |
| kcenter | 500 | 126 | 0.325 | 0.651 | 0.282 | 0.188 | 0.406 | 0.273 | 0.463 | 0.474 | 0.283 | 0.560 | 0.000 |
| kmeans_stratified | 25 | 8 | 0.227 | 0.473 | 0.187 | 0.033 | 0.316 | 0.219 | 0.320 | 0.324 | 0.072 | 0.437 | 0.003 |
| kmeans_stratified | 50 | 16 | 0.291 | 0.534 | 0.282 | 0.029 | 0.410 | 0.278 | 0.372 | 0.372 | 0.032 | 0.524 | 0.010 |
| kmeans_stratified | 100 | 32 | 0.324 | 0.597 | 0.337 | 0.084 | 0.433 | 0.276 | 0.412 | 0.414 | 0.151 | 0.532 | 0.003 |
| kmeans_stratified | 250 | 94 | 0.443 | 0.764 | 0.446 | 0.332 | 0.497 | 0.348 | 0.555 | 0.555 | 0.478 | 0.590 | 0.003 |
| kmeans_stratified | 500 | 190 | 0.477 | 0.808 | 0.472 | 0.367 | 0.532 | 0.379 | 0.574 | 0.575 | 0.459 | 0.626 | 0.003 |
| top motion | 25 | 8 | 0.228 | 0.391 | 0.249 | 0.034 | 0.324 | 0.176 | 0.312 | 0.349 | 0.141 | 0.442 | 0.010 |
| top motion | 50 | 16 | 0.215 | 0.370 | 0.218 | 0.002 | 0.309 | 0.176 | 0.298 | 0.314 | 0.014 | 0.448 | 0.000 |
| top motion | 100 | 34 | 0.240 | 0.393 | 0.276 | 0.002 | 0.345 | 0.197 | 0.287 | 0.287 | 0.010 | 0.411 | 0.069 |
| top motion | 250 | 77 | 0.261 | 0.431 | 0.284 | 0.001 | 0.375 | 0.216 | 0.348 | 0.374 | 0.045 | 0.521 | 0.000 |
| top motion | 500 | 145 | 0.290 | 0.476 | 0.325 | 0.001 | 0.417 | 0.220 | 0.367 | 0.372 | 0.011 | 0.534 | 0.000 |

</details>

**What it shows:**
- **Whole-frame DINOv3 selection doesn't help.**
  - **kcenter** stalls at 0.65 from 100 frames on and is the worst of the embedding methods. It picks the frames most unlike the rest, and those hold fewer forklifts: 107 of 500 frames, against 133 for random. Its boxes also teach less, box for box: 126 boxes give 0.651, while random over raw frames gets 0.757 from 77. Its mAP75 is low (0.10–0.29), so its students place boxes loosely. SAM3's mean score on its boxes is the same as random's (0.769), so the score alone doesn't show worse labels. That leaves the spot-check below.
  - **kmeans_stratified** stays below random in turns up to 250 frames and ties it at 500 (0.808 against 0.805), with more boxes (190 against 170).
- **Top motion fails.** Movement piles its picks into a few busy streams: 54 streams in 6 of 10 scenes, and one stream gives 58 of its 500 frames. Its students never learn medium-sized forklifts (AR_medium ≤ 0.05; random in turns 0.34–0.47). At 50–100 frames they score about what stock yolo26s does.
- **Rin's cheap part helps a little.** Random in turns (dedupe, then cameras in turns) scores 0.803 at 250 frames. Random over raw frames needs 500 to reach the same (0.805). Box for box it's also slightly ahead. Still, the seed ranges overlap at every budget (at 250: 0.77–0.86 against 0.70–0.82).
- **The curve flattens near 0.81, under SAM3's 0.891.** Random in turns gains nothing from 250 to 500 frames, and the other non-motion methods arrive at the same 0.805–0.808. Above about 250 frames the budget barely matters. So "half the frames" measured against 500 partly measures this plateau. The room for selection to show is 25–100 frames, where one method's seeds already spread by up to 0.4.
- **Step 4's numbers replicate.** Its random at 500 (0.832, cameras in name order) lies inside this run's range (0.76–0.84). Its mAP50-95 dip at 100 frames doesn't recur: random in turns goes 0.379 at 100 to 0.445 at 500, so that was noise.
- **No method boxes ghosts.** False positives per empty frame are about 0 everywhere; the highest is 0.21, top motion with seed 1 at 100 frames.

**So far:** neither kcenter nor kmeans_stratified reaches random's score with half the frames, and kcenter ends lower. What passes is weak and comes from the chain, not from embeddings: dedupe plus cameras in turns matches raw random's 500-frame score at 250 frames, on means, inside the seed spread.

**The person's spot-check (the user, 2026-11-30;** viewer `m5_spot_check`, [spot_check_view.py](spot_check_view.py)): 20 frames from the first 500 of each seed-0 ranking. The groups look alike, and SAM3's boxes are no worse on kcenter's frames, so wrong teacher labels don't explain its loss. What stands out is how few frames hold a forklift: 4 of 20 for random in turns, 4 for kcenter, 3 for kmeans_stratified, 7 for top motion. The user's reading: empty frames are the majority, so a method that chases variety spends its budget on empty variety. That is what `forklift_turns` (frames where SAM3 saw a forklift) tests next.

### The four added methods

- **forklift frames, in turns** (`forklift_turns`): random in turns over only the candidates where SAM3 has a forklift box ≥ 0.5 (12,909 of 51,119; `curate.with_labels`). The first method that reads the teacher's labels (D-44).
- **forklift frames + 20% empty** (`forklift_mix`): the same, with candidates whose best forklift box is below 0.3, ranked in turns, 80/20 in every budget (`curate.mix`), so students see empty frames.
- **kcenter and kmeans_stratified on centred vectors:** the to-fix row of [M5](../../notes/milestones/M5.md#to-fix). Each stream's mean vector removed (`curate.center`, `20261130-091723-curate.center-db3f`), so distance over 212 cameras measures what changed in front of the background, not which camera.

![Test AP50 of the added methods against random in turns](curve_after.png)

| Method | N = 25 | 50 | 100 | 250 |
|---|---|---|---|---|
| random in turns (above) | 0.536 [0.28–0.69] | 0.608 [0.40–0.73] | 0.699 [0.66–0.78] | 0.803 [0.77–0.86] |
| forklift frames, in turns | **0.784** [0.77–0.80] | 0.820 [0.80–0.85] | **0.858** [0.82–0.89] | **0.905** [0.89–0.93] |
| forklift frames + 20% empty | 0.737 [0.68–0.81] | **0.832** [0.81–0.85] | 0.823 [0.81–0.83] | 0.873 [0.87–0.88] |
| kcenter, centred vectors | 0.231 [0.18–0.32] | 0.301 [0.12–0.48] | 0.275 [0.17–0.46] | 0.336 [0.20–0.56] |
| kmeans_stratified, centred vectors | 0.493 [0.45–0.57] | 0.587 [0.50–0.65] | 0.655 [0.51–0.75] | 0.765 [0.66–0.87] |

| Method | Boxes trained on, 25 / 50 / 100 / 250 | First 250 frames (seed 0): streams · frames with a forklift · boxes | fp per empty frame |
|---|---|---|---|
| forklift frames, in turns | 36 / 67 / 127 / 320 | 105 · 250 · 307 | 0.007–0.034 |
| forklift frames + 20% empty | 28 / 55 / 102 / 254 | 132 · 200 · 247 | 0.014–0.048 |
| kcenter, centred vectors | 5 / 11 / 23 / 52 | 96 · 40 · 53 | 0 |
| kmeans_stratified, centred vectors | 9 / 18 / 36 / 83 | 134 · 58 · 74 | 0–0.003 |

Every metric for these is printed by [report.py](report.py) beside the others.

**What it shows:**
- **Frames SAM3 saw a forklift on win by a wide margin, per frame.** 50 of them (0.820) beat random's best at 500 (0.805), a tenth of the frames, and the seed ranges at 25–100 frames sit above random's at the same budget. At 250 frames all three seeds reach or pass SAM3 itself (0.89–0.93 against 0.891): the student matches its teacher.
- **Per box, the win mostly disappears.** On the right-hand plot, forklift frames and random in turns lie close to one line: 0.820 from 67 boxes against random's 0.803 from 88. The gain comes from each frame carrying a forklift (about 1.3 boxes per frame against 0.35), not from better boxes. It counts when a person's check costs per frame; it counts little if it costs per box.
- **Empty frames in the mix didn't help.** 20% empty frames score at or below the pure version at every budget but 50, and the test's empty frames show no fewer ghosts (both about 1–5 boxes over the test's 97 empty frames, too few to tell apart).
- **Centring made kcenter worse.** Its 250 frames hold 40 with a forklift; per box it is also the weakest (0.336 from 52 boxes; random reaches 0.54 from 11) and its boxes sit loosely (mAP75 0.02–0.10). The frames most unlike their own stream's usual look are rare moments, and they teach forklifts badly.
- **Centred kmeans_stratified tracks random in turns, slightly below,** with fewer forklift frames (58 of 250) and a wide seed spread.

### Verdict

**D-17 (synthetic footage, forklifts, a per-frame budget): passes, by selecting from the teacher's labels, not by embeddings** (agreed by the user, 2026-11-30).
- **Selection from SAM3's labels** (`forklift_turns`) reaches random's best score with a tenth of the frames, and at 250 frames matches SAM3. This is the after-the-teacher selection of D-44: it needs SAM3 on every candidate first (about 3 h here), and its edge is per checked frame, not per box.
- **Selection from DINOv3 whole-frame vectors fails,** raw or centred: none of the four reaches random's score with half the frames, and kcenter ends lower both ways. Over 212 fixed cameras with about three empty frames in four, variety of the frame is mostly variety of empty frames.
- **Rin's cheap chain** (dedupe, cameras in turns) helps a little, inside the seed spread.
- **Empty frames on purpose** (20%) gave nothing here; on mostly idle real footage it may matter more (the loop milestone, D-46).

What this leaves for later: whether the same holds for a rarer concept (the pallet jack, M6), and whether the cost before the teacher can be cut (M6's shortlist, M7 on real footage, D-46). D-17's second line, EmbeddingGemma 2 when DINOv3 doesn't beat random, becomes M6's text shortlist: before the teacher, not instead of it.
