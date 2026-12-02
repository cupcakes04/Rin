# M5 steps 5–6: the curves, on forklifts

**The question (D-17):** does any selection method reach random's test AP50 with half the frames or fewer? Forklifts, on synthetic footage ([m5_datasets](../m5_datasets/README.md)). Planned with the user on 2026-11-29; the four added methods got their yes on 2026-11-30. Training uses one recipe for every budget ([m5_recipe](../m5_recipe/README.md), D-40).

**Setup:**
- **Budgets:** each method ranks the pool's candidates, and budget N takes the first N.
- **Seeds:** 0, 1 and 2. Each seed sets both the selection and the training.
- **Scoring:** on the person-checked test: 300 frames from 29 cameras in two warehouses, W015 and W020 ([m5_pool](../m5_pool/README.md)).
- **Students:** 135, about 28 GPU hours.
  - Step 5 ran the five planned methods first (75 students).
  - Four more were added after seeing those results (48 students). They ran at 25–250 frames only, because the curve was flat above that.
  - Step 6 added one baseline from the audit (12 students).
- **Scripts:**
  - [curve.py](curve.py) trains and scores; its runs carry the tag `"m5": "step5"`.
  - [report.py](report.py) reads the store back. It prints every table and metric, draws both plots, and runs the bootstrap over test cameras.
- **Labels:** SAM3's boxes at score ≥ 0.5 (D-39). The user asked about training at several gates (2026-11-28); picking a gate by test score would tune on the test set, so it stays one gate.
- **Ranges:** min–max over the three seeds. Top motion's ranking has no seed, so its range is training noise alone (about ±0.05).

**The methods:**
- **random over raw frames:** what you get without Rin.
- **random in turns:** after dedupe, cameras take turns.
- **kcenter** and **kmeans_stratified:** on whole-frame DINOv3 vectors.
- **top motion:** the frames with the most movement.
- **The same two DINOv3 methods on centred vectors:** each stream's mean vector removed (`20261130-091723-curate.center-db3f`).
- **forklift frames, in turns** (`forklift_turns`): random in turns over only the candidates where SAM3 has a forklift box ≥ 0.5. That is 12,909 of 51,119 candidates (`curate.with_labels`). It is the first method that reads the teacher's labels (D-44).
- **forklift frames, no turns** (`forklift_pool`, step 6): the same candidates at random over the whole pool. It separates skipping empty frames from rebalancing cameras.
- **forklift frames + 20% empty** (`forklift_mix`): `forklift_turns` with one frame in five taken from candidates whose best forklift box is below 0.3 (`curate.mix`).

## Results

![Test AP50 of the five planned methods](curve.png)
![Test AP50 of the added methods against random in turns](curve_after.png)

**Test AP50, mean [min–max] over three seeds.** Stock yolo26s scores 0.362; SAM3 scores 0.891.

| Method | N = 25 | 50 | 100 | 250 | 500 |
|---|---|---|---|---|---|
| random over raw frames | 0.478 [0.47–0.49] | 0.568 [0.54–0.59] | 0.663 [0.58–0.75] | 0.757 [0.70–0.82] | **0.805** [0.76–0.87] |
| random in turns | 0.536 [0.28–0.69] | 0.608 [0.40–0.73] | 0.699 [0.66–0.78] | 0.803 [0.77–0.86] | **0.805** [0.76–0.84] |
| kcenter | 0.427 [0.34–0.59] | 0.489 [0.40–0.65] | 0.660 [0.46–0.81] | 0.658 [0.55–0.76] | 0.651 [0.55–0.74] |
| kmeans_stratified | 0.473 [0.46–0.48] | 0.534 [0.50–0.56] | 0.597 [0.48–0.67] | 0.764 [0.71–0.85] | 0.808 [0.76–0.84] |
| top motion | 0.391 [0.35–0.44] | 0.370 [0.35–0.40] | 0.393 [0.38–0.40] | 0.431 [0.38–0.47] | 0.476 [0.45–0.50] |
| kcenter, centred | 0.231 [0.18–0.32] | 0.301 [0.12–0.48] | 0.275 [0.17–0.46] | 0.336 [0.20–0.56] | |
| kmeans_stratified, centred | 0.493 [0.45–0.57] | 0.587 [0.50–0.65] | 0.655 [0.51–0.75] | 0.765 [0.66–0.87] | |
| **forklift frames, in turns** | **0.784** [0.77–0.80] | 0.820 [0.80–0.85] | **0.858** [0.82–0.89] | **0.905** [0.89–0.93] | |
| forklift frames, no turns | 0.692 [0.62–0.77] | 0.757 [0.63–0.82] | 0.824 [0.79–0.87] | 0.853 [0.76–0.92] | |
| forklift frames + 20% empty | 0.737 [0.68–0.81] | **0.832** [0.81–0.85] | 0.823 [0.81–0.83] | 0.873 [0.87–0.88] | |

**Per test scene** (AP50, mean over seeds). Stock already finds W015's forklifts; nearly all of the room is in W020.

**Parked forklifts** (found 2026-12-01 from the scenes' 3D locations): W015's two forklifts never move and stand at the same spots as the two in pool scenes 2025 W001 and W005, so W015's near-1.0 scores can come from learning those two objects' looks; read its column as a check that nothing broke, not as evidence. In W020, 3 of the 9 are parked, at the same spots as in pool scenes 2026 W000–W004, and they hold 91 of its 185 checked boxes (88 on moving ones, 6 unmatched). **The verdict holds on moving forklifts alone** ([parked.py](parked.py): parked boxes as ignore regions, W020 only, mean over seeds with the range):

| Method | N | W020, all forklifts | W020, moving only |
|---|---|---|---|
| stock yolo26s | | 0.049 | 0.001 |
| SAM3 | | 0.825 | 0.658 |
| random over raw frames | 500 | 0.677 [0.55–0.85] | 0.569 [0.38–0.74] |
| random in turns | 500 | 0.696 [0.61–0.76] | 0.622 [0.59–0.67] |
| forklift frames, in turns | 25 | 0.645 [0.61–0.70] | 0.565 [0.49–0.65] |
| forklift frames, in turns | 250 | **0.845** [0.82–0.88] | **0.731** [0.69–0.78] |

Every score drops (the parked forklifts were the easy half, for the teacher too), but forklift frames in turns at 250 still beat random at 500, with no overlap between their seeds; the lead shrinks from 0.15 to 0.11.

| Method | N | W015 (124 frames) | W020 (176 frames) |
|---|---|---|---|
| stock yolo26s | | 0.857 | 0.049 |
| SAM3 | | 0.994 | 0.825 |
| random over raw frames | 25 / 500 | 0.940 / 0.987 | 0.183 / 0.677 |
| random in turns | 25 / 500 | 0.756 / 0.979 | 0.427 / 0.696 |
| kcenter | 500 | 0.935 | 0.492 |
| top motion | 500 | 0.993 | 0.099 |
| forklift frames, in turns | 25 / 250 | 0.975 / 0.990 | 0.645 / **0.845** |
| forklift frames, no turns | 25 / 250 | 0.997 / 1.000 | 0.484 / 0.751 |
| forklift frames + 20% empty | 250 | 0.991 | 0.778 |

**A minus B, with the spread over test cameras.** The bootstrap resamples the 29 test cameras 2,000 times. Each method's AP50 is its seed mean. The interval is the middle 95% of the resampled differences.

| A | B | A − B | 95% interval | A ahead in |
|---|---|---|---|---|
| forklift frames, in turns, 25 | random in turns, 25 | +0.248 | [+0.163, +0.330] | 100% |
| forklift frames, in turns, 250 | random in turns, 250 | +0.102 | [+0.048, +0.155] | 100% |
| forklift frames, in turns, 50 | random in turns, 500 | +0.015 | [−0.046, +0.077] | 69% |
| forklift frames, in turns, 100 | random in turns, 500 | +0.053 | [+0.012, +0.098] | 99% |
| forklift frames, in turns, 250 | random in turns, 500 | +0.100 | [+0.039, +0.163] | 100% |
| forklift frames, in turns, 250 | random over raw frames, 500 | +0.100 | [+0.045, +0.155] | 100% |
| forklift frames, in turns, 250 | SAM3 | +0.014 | [−0.028, +0.060] | 75% |
| forklift frames, no turns, 25 | forklift frames, in turns, 25 | −0.091 | [−0.176, −0.010] | 1% |
| forklift frames, no turns, 100 | forklift frames, in turns, 100 | −0.034 | [−0.062, −0.005] | 1% |
| forklift frames, no turns, 250 | forklift frames, in turns, 250 | −0.052 | [−0.106, +0.005] | 4% |
| forklift frames + 20% empty, 250 | forklift frames, in turns, 250 | −0.032 | [−0.069, +0.000] | 3% |
| random in turns, 250 | random over raw frames, 500 | −0.002 | [−0.035, +0.031] | 41% |

`forklift_turns` beats random in turns at every budget (at 50 and 100: +0.21 and +0.16, intervals above zero).

## What it shows

- **Frames SAM3 saw a forklift on win.** At the same budget, `forklift_turns` beats random by 0.10–0.25, and every interval sits above zero.
  - 100 of its frames beat random's 500, and so do 250.
  - 50 of its frames tie random's 500: +0.015, and the interval spans zero. So the win holds at a fifth of the frames, but not at a tenth.
  - At 250 frames it ties SAM3 itself (+0.014 [−0.03, +0.06]). On W020 it passes the teacher (0.845 against 0.825).
- **The win is per frame, not per box or per person-hour.**
  - Each of these frames carries a forklift: about 1.3 boxes per frame, against about 0.35 for random.
  - On the right-hand plots (AP50 against boxes), forklift frames lie close to random's line.
  - A person checking a frame with boxes takes longer than one confirming an empty frame, so "a fifth of the frames" overstates the saving in a person's time.
  - It also needs SAM3 run on every candidate first (about 3 h here).
- **Skipping empty frames carries most of the win; turns add the rest.**
  - Taking the same forklift frames at random over the pool (no turns) loses to turns at every budget, by 0.03–0.09. The loss is all in W020 (0.751 against 0.845 at 250).
  - The pool holds about six times more of W015's warehouse than W020's. Without turns, the picks follow that share: 62 streams in 7 of 10 scenes, against 105 streams in all 10 with turns.
  - Even without turns, 250 forklift frames beat random's 500: +0.048 [+0.007, +0.104].
  - In step 5, turns gave SAM3's false-positive cameras, in forklift-free scenes, about a fifth of the picks (1% of the frames). The rebalancing outweighed that cost here.
- **Whole-frame DINOv3 selection fails, raw or centred.**
  - None of the four methods reaches random's score with half the frames.
  - kcenter stalls near 0.65 and loses on both scenes (W020 0.49 at 500 frames).
  - Centring makes kcenter worse (0.34 at 250 frames; 40 of its 250 frames hold a forklift).
  - kmeans_stratified ties random only at 500 frames.
  - The person's spot-check (the user, 2026-11-30; [spot_check_view.py](spot_check_view.py)) found SAM3's boxes no worse on kcenter's frames. What it found is that about three frames in four hold no forklift. Over 212 fixed cameras, the variety of a frame is mostly the variety of empty frames.
  - Part of kcenter's collapse may be the training seed rather than the frames: seed 0 averages 0.04 AP50 above seeds 1 and 2 (audit §1.4, parked until M6).
- **Top motion fails because it barely samples W020.** Its picks come from 54 streams in 6 scenes. It scores 0.99 on W015 but 0.03–0.10 on W020, below SAM3 there by 0.7.
- **Rin's cheap chain (dedupe, then cameras in turns) shows no gain overall.**
  - At 250 frames against raw random at 500, the difference is −0.002 [−0.035, +0.031].
  - Per scene, turns move the score between the two warehouses. At 25 frames, W020 rises from 0.18 to 0.43 and W015 falls from 0.94 to 0.76.
- **Empty frames on purpose gave nothing, but the test wasn't clean.**
  - The 20% mix scores 0.03 below pure forklift frames at 250 [−0.069, 0.000].
  - Its "empty" frames are those whose best SAM3 box is below 0.3, and some of them hold forklifts SAM3 missed. So it partly taught the student to ignore hard forklifts: W020 falls from 0.845 to 0.778.
- **The curve flattens near 0.81 for every method that ignores the labels.** Random in turns gains nothing from 250 to 500 frames. Selection shows at 25–100 frames, where random's own seeds spread by up to 0.4.
- **No method boxes ghosts:** at most 0.07 false positives per empty test frame on a method's seed mean, and 0.21 on one top-motion student. That measure counts only the 97 frames with nothing in them, so it misses a student that boxes pallet trucks next to a real forklift.

## Verdict

**D-17 (synthetic footage, forklifts, a per-frame budget): passes, by selecting from the teacher's labels, not by embeddings.** The user agreed it on 2026-11-30, and it was restated on the camera intervals in step 6.
- **Selection from SAM3's labels** (`forklift_turns`) beats random's 500-frame score with a fifth of the frames: +0.05 at 100 frames and +0.10 at 250, with both intervals above zero. At 250 frames it ties SAM3.
  - This is D-44's after-the-teacher selection: SAM3 must run on every candidate first.
  - The saving counts checked frames, not a person's time.
- **Cameras in turns earn their place on top of it:** without turns, the score drops by 0.03–0.09, all of it in the under-represented warehouse.
- **Selection from DINOv3 whole-frame vectors fails, raw or centred.**
- **The cheap chain** (dedupe, cameras in turns, before the teacher) gives no measured gain overall. It shifts the score from the common warehouse to the rare one.
- **Empty frames on purpose:** no answer yet, because the "empty" frames weren't all empty. It returns on real idle footage (D-46).

What this leaves for later:
- **A rarer concept:** does the same hold for the pallet jack (M6)? There, the false-positive cameras will matter more.
- **The cost before the teacher:** can it be cut? That is M6's text shortlist and M7 on real footage (D-46).
- **EmbeddingGemma 2:** D-17's second line, for when DINOv3 doesn't beat random, becomes M6's text shortlist. It works before the teacher, not instead of it.
