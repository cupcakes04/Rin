# M7 step 3: what idle clips cost (D-46)

**The question:** on real, mostly idle footage, how many frames can be dropped before the teacher, and how many people's appearances does each cut lose? **Pass, set before looking:** one chain picked, the one that spares the most frames while keeping at least 95% of moving appearances under both linkings, with what it costs on still ones stated. **Fail:** no cut beats the sampling rate alone.

```mermaid
flowchart LR
    R["8 pool days at 1 fps<br/>402 clips, 48,424 frames"] --> SAM["SAM3 person"] --> TR["ByteTrack at 1 fps,<br/>IoU and DIoU"]
    R --> MO["motion, motion_block<br/>over 1 s"] & DI["DINOv3 CLS"]
    MO & DI --> CUT["cuts alone<br/>and chained"]
    TR & CUT --> TAB["the table"]
```

Scripts: [reference.py](reference.py) (the days and the GPU runs), [cost.py](cost.py) (motion, the tracker check), [table.py](table.py) (the cuts and their scores).

## The reference

- **Days** ([days.json](days.json), seed 0, one pool day per month among days with at least 46 pool clips): 2020-05-23, 06-28, 07-10, 08-11; 2021-01-22, 02-24, 03-29, 04-14. That's 402 clips, 13.4 h of footage.
- **Runs:**
  - 1 fps over the whole pool: `20261206-232907-core.sample-f49a`;
  - the 8 days: `20261206-232911-research.m7_reference-a4d6` (48,424 frames);
  - SAM3 "person" (floor 0.1, no masks) and DINOv3 CLS at 512×384 (LTD's 4:3, a multiple of the 16 px patch), both on the reference.
- **Motion over 1 s** (3c), `20261206-233918-curate.score_frames-1c71`: 2.5 min on the CPU.

| Part of day | Frames | `motion` median / p90 / p99 | `motion_block` p10 / median / p90 / p99 |
|---|---|---|---|
| day | 16,476 | 0.0073 / 0.0140 / 0.0243 | 0.042 / 0.116 / 0.278 / 0.468 |
| twilight | 14,403 | 0.0077 / 0.0149 / 0.0254 | 0.033 / 0.129 / 0.310 / 0.491 |
| night | 17,545 | 0.0048 / 0.0102 / 0.0177 | 0.008 / 0.038 / 0.211 / 0.393 |

`motion_block` is high even on the median daytime frame. A likely cause, not yet confirmed, is the harbour water, which shimmers everywhere in thermal. Night is quieter on both scores.

## Tracks at 1 fps

[cost.py](cost.py) `calibrate`: 2b's SAM3 boxes on the 24 test clips, thinned to 1 fps (`research.m7_test_sam3_1fps`) and tracked again (`max_lost_frames` 6, 2b's 6 s). Compared box by box with 2b's 5 fps tracks (`boxmot.track-b958`), on boxes ≥ 0.5. The 427 tracks are 2b's tracks with at least 2 such boxes at the 1 fps instants.

| Linking at 1 fps | 2b tracks in any 1 fps track | Whole (one track, no box lost) | Boxes left in no track (mean per track) | 1 fps tracks joining 2+ of 2b's |
|---|---|---|---|---|
| IoU (`boxmot.track-e460`) | 348 of 427 (81%) | 75 | 36% | 118 of 384 |
| DIoU (`boxmot.track-b8d2`) | 419 of 427 (98%) | 164 | 11% | 148 of 204 |

- **IoU loses walkers.** A walker 1 s later often no longer overlaps their last box, so ByteTrack never confirms them. Those are the people a motion cut keeps, so IoU appearances are harsh on motion.
- **DIoU keeps nearly everyone but joins people.** It also joins pieces of tracks that 2b had broken, so not every join is an error. One kept frame then counts as keeping several people, which is kind to every cut.
- **So every cut is scored under both,** and a chain passes only if it keeps 95% of moving appearances under both.
- **Not tried:** centroid linking (`asso_func: centroid`). BoxMOT's ByteTrack wants the video frame for it, and the servant passes none.

## The table

**Runs:**
- SAM3 on the reference: `20261206-232929-sam3.concept-ee88` (2 h 20 min, 0.17 s per frame);
- DINOv3: `20261207-015949-dinov3.embed-0949` (about 10 min at 512×384);
- tracks: IoU `20261207-021554-boxmot.track-8013` (7,742 appearances, 3,371 moving) and DIoU `20261207-021653-boxmot.track-8671` (4,337, 3,728 moving).
- **What counts as moving:** the track's box centres get at least its median box height apart.
- **Every cut** is in `workspace/research/m7_cost/grid.csv` (rate × motion, 148 rows) and `dedupe.json` (dedupe on top).

**How idle LTD is:** SAM3 sees a person on 83% of daytime frames, 74% at twilight and 35% at night. Only 51 of the 402 clips are idle (fewer than 2 frames with a person), and 48 of those are at night. SAM3's static false alarms (the mast edge, the bollard, 2c) inflate this a little. So this harbour is busy, not mostly idle.

![frames spared against moving appearances kept, every cut; points under 80% are cut off](frontier.png)

[plot.py](plot.py). Each point is one cut; the y value is the worse of the two linkings.

| Cut (before the teacher) | Spared | GPU min per footage hour | Moving kept, IoU / DIoU | Still kept, IoU / DIoU | Person frames kept | Empty frames kept | Idle clips dropped |
|---|---|---|---|---|---|---|---|
| 1 fps, nothing (the reference) | 0% | 10.2 | 100 / 100% | 100 / 100% | 100% | 100% | 0% |
| 0.5 fps alone | 49.6% | 5.2 | 99.9 / 99.8% | 97.8 / 98.0% | 50.6% | 50.0% | 0% |
| 0.2 fps alone | 79.3% | 2.1 | 99.3 / 98.4% | 79.7 / 85.9% | 20.6% | 20.8% | 0% |
| 0.1 fps alone | 89.3% | 1.1 | 95.6 / **94.8%** | 62.0 / 72.6% | 10.8% | 10.6% | 0% |
| 1 fps, dedupe 0.98 alone | 60.6% | 4.0 | 99.5 / 99.3% | 90.4 / 89.0% | 46.1% | 28.0% | 3.9% |
| 0.2 fps + dedupe 0.98 | 84.6% | 1.6 | 97.7 / 97.4% | 74.6 / 79.0% | 17.2% | 12.2% | 2.0% |
| 1 fps + `motion_block` ≥ median | 50.0% | 5.1 | 98.6 / 98.6% | 92.2 / 89.7% | 73.9% | 9.1% | 92.2% |
| 0.2 fps + `motion_block` ≥ 40th percentile | 87.7% | 1.3 | 98.2 / 97.3% | 74.8 / 79.0% | 17.6% | 3.4% | 88.2% |
| **0.2 fps + `motion_block` ≥ median (picked)** | **89.7%** | **1.1** | **95.5 / 95.2%** | 68.2 / 72.9% | 15.2% | 1.9% | 94.1% |
| the same + dedupe 0.98 | 90.9% | 0.9 | 94.3 / 94.4% | 65.4 / 70.1% | 13.5% | 1.5% | 94.1% |

The motion thresholds as numbers (`motion_block`, motion over 1 s, scored at 320 px wide): 30th percentile 0.049, 40th 0.071, median 0.094.

**What it shows:**
- **The rule's pick is 0.2 fps + `motion_block` ≥ 0.094.** It spares 89.7% of frames and keeps 95.2% of moving appearances under the stricter linking. That margin is thin, and the threshold was chosen on the same 8 days it is scored on. Dedupe at 0.99 on top removes nothing.
- **Against the sampling rate alone, motion's gain is modest in frames and large in what it keeps.**
  - At the same share spared, 0.1 fps alone just misses the bar (94.8%).
  - The picked chain sends the teacher 40% more frames with a person (15.2% against 10.8% kept) and a fifth as many empty frames (1.9% against 10.6%). It drops 94% of idle clips whole; a rate alone drops none.
  - Holding both at 98% or more of moving appearances kept, the best motion cut (0.2 fps + `motion_block` ≥ 30th percentile) spares 85.6%, where 0.2 fps alone spares 79.3%. That's 30% fewer frames for the teacher.
- **`motion_block` beats the whole-frame mean** at equal cost (on idle clips dropped: 88–94% against 39%), despite the water. It is quiet on empty frames at night (0.9–1.8% kept) and least so by day (3.9–6.9%).
- **Motion per clip (v1's window gate) sits between the rate alone and motion per frame.** Its best cut at the bar spares 83.5%, against 89.7% per frame. A clip whose peak motion is low can still hold people, and a busy clip keeps all its empty frames.
- **Dedupe works at 1 fps** (0.98 alone spares 61% and keeps 99%), but on top of a low rate it adds little: frames 5 s apart rarely look alike.
- **Still appearances are what any cut pays.**
  - The picked chain keeps 68–73% of them, against 80–86% at 0.2 fps alone. It drops 1,392 of 4,371 (IoU).
  - Most dropped ones are short: of 30 drawn at random, 23 were seen for 2–4 s, which a frame every 5 s misses anyway.
  - They include real people: a walker on a short track and a person standing in a far group, among the first sheets. The person's look at the 30 ([stills.py](stills.py)) says how many.
- **Not measured here:** what the dropped empty frames cost a student. D-41 keeps quiet frames in the pool, because students without them box ghosts. A motion cut before the teacher removes most of them, so step 4 has to add quiet frames back (for example, a rate-only sample of the dropped frames).

## The person's look at dropped still appearances

[stills.py](stills.py): 30 still appearances drawn at random (seed 0, IoU linking) from the 1,392 that the rule's pick (the median cut) drops. Each was shown as the whole frame with its box, plus the box at the start, middle and end of its track. Answers: `workspace/research/m7_cost/stills/answers.json`.

| Answer | Count | Median height | Median time seen |
|---|---|---|---|
| person | 14 | 27 px | 2.5 s |
| can't tell | 15 | 15 px | 3 s |
| not a person | 1 | 11 px | 2 s |

- **What the cut drops is people, not SAM3's false alarms.** 14 of the 15 decided answers are people.
- **They are small and brief.** The ones the person couldn't call are tiny (a median of 15 px tall). Most were on screen 2–4 s, which a frame every 5 s misses with or without a motion cut.

## Verdict (the user, 2026-12-07)

**Passes, with the safer cut: 0.2 fps + `motion_block` ≥ 0.071 (the 40th percentile), with no dedupe.**
- **What it does:** it spares 87.7% of the 1 fps frames and keeps 98.2 / 97.3% of moving appearances (IoU / DIoU). Most of that is the rate: 0.2 fps alone spares 79.3%, at no cost. **The motion cut itself spares 41% of the 0.2 fps frames** (on step 4's pool, with a quiet frame per clip added back, 37%: 112,399 for the teacher instead of 178,745), for decoding a second frame 1 s before each sample on the CPU (audit 2026-12-07 §2.6).
- **What it costs:** 74.8 / 79.0% of still ones are kept, against 79.7 / 85.9% at 0.2 fps alone. Per the look above, those still ones are mostly real people.
- **Why not the rule's pick:** the median cut passed by 0.2 points, with a threshold chosen on the same frames it was scored on.
- **For step 4's pool:** about 100,000 frames for the teacher outside the reference days (4.7 GPU h).
