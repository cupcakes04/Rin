# M7 step 4: round-1 students on LTD people

**The question:** on real thermal footage, does a student trained on the teacher's unchecked labels beat stock? Does picking frames where the teacher saw people beat random (D-49)? And how many false alarms does a student raise on idle footage? **Pass, set before looking:** a student at 500 frames or fewer beats stock on the checked test with its paired interval above 0, and false alarms per idle hour are measured and judged; whether people first beats random is reported either way. **Fail:** no student beats stock (then checking the teacher's labels, D-55, moves ahead of selection).

```mermaid
flowchart LR
    P["164 pool days<br/>at 0.2 fps"] --> M["motion_block ≥ 0.071<br/>over 1 s (step 3)"] --> Q["+ 1 quiet frame<br/>per clip"] --> SAM["SAM3 person<br/>112,399 frames"]
    SAM --> SEL["random<br/>vs people first"] --> STU["30 students:<br/>25–500 frames, 3 seeds"]
    STU --> T1["checked test<br/>312 frames, scored 4 ways"] & T2["LTD's labels<br/>638 frames"] & T3["idle clips:<br/>a person judges"]
```

Scripts:
- [pool.py](pool.py): the chain, the quiet frames back, val, SAM3 on the pool;
- [curve.py](curve.py): 4b and 4c;
- [ltd_truth.py](ltd_truth.py): LTD's labels as a truth run;
- [idle.py](idle.py): idle clips and the students on them;
- [idle_check.py](idle_check.py): the person's page;
- [matched.py](matched.py): idle boxes at matched recall;
- [report.py](report.py): scores and intervals;
- [strict.py](strict.py): crowds scored strict;
- [plot.py](plot.py): the curve plot.

Raw outputs are in `workspace/research/m7_students/`.

**The numbers here are the second run (2026-12-08).** The first took turns per camera *and day*, which on one camera meant 164 streams of a day each and helped people first; `curate.select` now takes turns per camera (audit 2026-12-07 §2.3). LTD has one camera, so each method is now a plain draw: **random**, and **people first** (random among frames where SAM3 sees a person ≥ 0.5). The test days are other days of the same camera and scene, never seen in training or val ([m7_test_set 2a](../m7_test_set/README.md#2a--the-split-and-the-ingest)): the test measures new days on this camera, not a new camera.

## The pool and val (4a)

- **Pool:**
  - 178,745 frames at 0.2 fps;
  - the motion cut keeps 106,597;
  - 5,802 quiet frames are added back (one per clip, drawn at random from what the cut dropped);
  - in all, 112,399 candidates (`20261207-085327-curate.union-5520`), 37% fewer than 0.2 fps alone.
- **SAM3 on the pool** ("person", floor 0.1, no masks): `20261207-085652-sam3.concept-790a`, 6 h 6 min (0.20 s per frame). SAM3 sees a person ≥ 0.5 on **83%** of the candidates. Random picks are therefore mostly people already, and people first differs from random only by the remaining 17%, most of them quiet frames.
- **Val:** 500 frames from the val days' chain (`20261207-085525-curate.union-76d8`), 250 with a person and 250 without, labelled by the 1 fps SAM3 run `sam3.concept-c2e7`.

## Image size (4b)

Random, 500 frames, D-40's recipe, at 640 and 1280:

| `imgsz` | Test AP50, seed 0 / 1 | Test mAP50-95, seed 0 / 1 | Val mAP50-95 (SAM3's labels) | Minutes per student |
|---|---|---|---|---|
| **640** | 0.899 / 0.919 | 0.698 / 0.707 | 0.675 / 0.677 | 7.5 |
| 1280 | 0.883 / 0.908 | 0.705 / 0.722 | 0.700 / 0.710 | 12.8 |

**640 was picked, on the test set.** That was a slip: a choice like this belongs on val (D-31; audit §2.5), and val prefers 1280 on mAP50-95 by 0.03. On AP50, the curve's measure, 640 led by less than the seed spread. Recorded, not re-run: 640 stays for the curve, and the next camera picks `imgsz` on val.

## The curve (4c, 4d on the checked test)

![AP50 against training frames, both methods, with stock and SAM3, on both truths](curve.png)

Each point is the mean of 3 seeds. The bands are 95% intervals: each of 1,000 draws resamples the 24 test clips (the same draw for every model, so differences are paired) and each method's 3 seeds, with replacement, so seed luck is in them (audit §2.2).

**Two truths** (the crowd edge, [m7_test_set 2e](../m7_test_set/README.md#2e--the-recheck-the-same-30-frames-checked-again-m7-close-2026-12-08)):
- **As filed:** crowd boxes are ignore regions (D-34).
- **Under 16 px ignored:** people shorter than 16 px are ignore regions too, so 152 of the 737 people stop counting. The floor comes from the recheck: every person both checks kept is at least 17.5 px tall, and 27 of the 35 they disagreed on are under 16 px. This score leaves out the far band two checks of the same frames don't agree on.

| Frames | random | people first | people − random (share of draws > 0) | Each − stock |
|---|---|---|---|---|
| **As filed** (stock 0.608 [0.513, 0.673]) | | | | |
| 25 | 0.813 [0.762, 0.860] | 0.832 [0.753, 0.883] | +0.018 [−0.045, +0.071] (78%) | +0.15 to +0.31 |
| 50 | 0.829 [0.778, 0.868] | 0.849 [0.796, 0.885] | +0.020 [−0.015, +0.052] (91%) | +0.17 to +0.32 |
| 100 | 0.857 [0.823, 0.888] | 0.884 [0.840, 0.915] | +0.027 [−0.005, +0.060] (96%) | +0.18 to +0.35 |
| 250 | 0.907 [0.877, 0.930] | 0.890 [0.847, 0.919] | −0.017 [−0.043, +0.005] (6%) | +0.22 to +0.38 |
| 500 | 0.910 [0.881, 0.932] | 0.913 [0.885, 0.935] | +0.003 [−0.011, +0.018] (70%) | +0.24 to +0.39 |
| **Under 16 px ignored** (stock 0.648 [0.544, 0.728]) | | | | |
| 25 | 0.863 [0.807, 0.909] | 0.861 [0.775, 0.919] | −0.002 [−0.063, +0.045] (48%) | +0.13 to +0.31 |
| 50 | 0.881 [0.837, 0.919] | 0.881 [0.824, 0.925] | +0.000 [−0.038, +0.031] (55%) | +0.16 to +0.33 |
| 100 | 0.892 [0.854, 0.923] | 0.913 [0.873, 0.940] | +0.020 [−0.008, +0.046] (94%) | +0.17 to +0.36 |
| 250 | 0.925 [0.896, 0.950] | 0.914 [0.871, 0.946] | −0.011 [−0.035, +0.010] (15%) | +0.20 to +0.38 |
| 500 | 0.924 [0.897, 0.950] | 0.929 [0.901, 0.952] | +0.005 [−0.010, +0.019] (81%) | +0.20 to +0.37 |

The last column is the range of the paired intervals' ends across both methods; every one is above 0 on all 1,000 draws.

Seeds (AP50, as filed): random 0.79–0.84 at 25, 0.906–0.912 at 500; people first 0.79–0.86 at 25, 0.906–0.916 at 500.

**Against SAM3, at the same floor.** SAM3's boxes were stored from 0.1; YOLO keeps boxes down to 0.001, and that tail adds AP SAM3 could not earn (audit §2.1). With every model's boxes cut at 0.1:

| Model | AP50, all boxes | AP50, boxes ≥ 0.1 | Under 16 px ignored, ≥ 0.1 | mAP50-95, all boxes |
|---|---|---|---|---|
| stock@640 | 0.608 | **0.453** | 0.530 | 0.450 |
| random 500 | 0.910 | 0.839 | 0.885 | 0.699 |
| people first 500 | 0.913 | 0.870 | 0.908 | 0.709 |
| SAM3 | 0.906 | 0.906 | 0.908 | 0.894 |

- **At the same floor the 500-frame students are 0.04–0.07 below SAM3 as filed**, and level with it under 16 px ignored. "Level with SAM3" held only with YOLO's low-score tail counted.
- **SAM3's mAP50-95 is an upper bound:** 594 of the 737 checked boxes are SAM3's own boxes, kept as drawn, so its edges match at every IoU.
- **Stock leans hardest on the tail**, and loses 0.16 at 0.1; the gap to the students widens.

**Per part of day and season** (as filed, mean of 3 seeds; 8 or 12 clips per group, too few for intervals to mean much):

| Group | Clips | stock | SAM3 | random 25 | people first 25 | random 500 | people first 500 |
|---|---|---|---|---|---|---|---|
| day | 8 | 0.646 | 0.903 | 0.831 | 0.840 | 0.913 | 0.918 |
| twilight | 8 | 0.624 | 0.931 | 0.809 | 0.825 | 0.906 | 0.916 |
| night | 8 | **0.358** | 0.814 | 0.750 | 0.874 | 0.925 | 0.915 |
| summer 2020 | 12 | 0.576 | 0.912 | 0.788 | 0.766 | 0.890 | 0.894 |
| winter 2021 | 12 | 0.647 | 0.904 | 0.837 | 0.885 | 0.927 | 0.932 |

At night the students beat their teacher, even with boxes cut at 0.1 (0.87 / 0.91 at 500 against SAM3's 0.81): SAM3 raises static false alarms at night (the mast, the bollards), and a student of one camera learns not to.

**LTD's own labels** (638 frames, unchecked; other clips of the same days are in the pool, so this is optimistic; `ltd.json`). Stock 0.647; random 0.733 at 25 frames, 0.775 at 100 and 0.822 at 500; people first 0.739, 0.789 and 0.824. The same order as on the checked test: every student above stock, the two methods within 0.015 of each other.

**Crowds scored strict** ([strict.py](strict.py)): crowd boxes removed, so a box inside one is a false alarm and the people in it don't count. Unfair the other way, since crowds hold real people; the truth lies between.

| Model (mean of 3 seeds) | As filed | Strict | Boxes ≥ 0.5 inside a crowd |
|---|---|---|---|
| stock@640 | 0.608 | 0.584 | 0% |
| SAM3 | 0.906 | 0.877 | 15% |
| random 25 / 500 | 0.813 / 0.910 | 0.770 / 0.875 | 18% / 10% |
| people first 25 / 500 | 0.832 / 0.913 | 0.784 / 0.875 | 20% / 14% |

The students lose 0.04–0.05, stock 0.02: they box blobs the way SAM3 does. The ranking holds.

## False alarms on idle clips (4d)

- **Idle clips:** SAM3 at 0.2 fps on every test-day clip (807 clips, 20,106 frames, `sam3.concept-5710`, 1 h 4 min). An idle clip is one with fewer than 2 frames with a person ≥ 0.5, and the 24 clips the test frames come from are left out (audit §2.4): 143 clips, 4.735 h by their own lengths.
- **What ran on them:** both methods' 500-frame students, all 3 seeds, plus stock.
- **The person's check** ([idle_check.py](idle_check.py)): every box ≥ 0.5, blind to the student and shuffled; each sheet shows the box's region 5 s before, at, and 5 s after. The six students' 570 boxes are 310 regions (boxes on the same frame at IoU ≥ 0.5 judged once); 90 matched a box judged in the first run's check and kept that answer, 220 were judged new. Answers: `idle_check_camera/answers.json`; tally `idle_tally_camera.json`.

| 500-frame student | Boxes ≥ 0.5 | person | not a person | can't tell | **False alarms per idle hour** (with can't tell) |
|---|---|---|---|---|---|
| random, seed 0 / 1 / 2 | 33 / 37 / 34 | 21 / 20 / 18 | 2 / 6 / 4 | 10 / 11 / 12 | **0.42 / 1.27 / 0.84** (2.5–3.6) |
| people first, seed 0 / 1 / 2 | 229 / 94 / 143 | 29 / 27 / 32 | 94 / 9 / 34 | 106 / 58 / 77 | **19.9 / 1.9 / 7.2** (14–42) |

- **Random's boxes on "idle" clips are mostly real people SAM3 missed:** 0.84 false alarms per idle hour on average.
- **People first raises ghosts**, 9.6 per idle hour on average, about 11 times random's: it never trains on a frame without a person, so it never learns that an empty scene has nothing to box (D-41, M4, now on real footage). The seeds spread widely, from 1.9 to 19.9, so one student can be nearly as quiet as random; on average it isn't.
- **Stock raised no box ≥ 0.5, but that's the cut, not stock.** At 0.5 stock finds 24% of the checked test's people, the students 68–78%. With each model's cut set to find the same share ([matched.py](matched.py); raw boxes, not judged; mean of 3 seeds):

| Recall on the checked test | random | people first | stock@640 |
|---|---|---|---|
| 50% | 2.7 boxes per idle hour | 5.2 | 172 |
| 70% | 6.7 | 15.4 | 2,438 |
| 80% | 17.4 | 45.0 | 6,711 |

## Verdict

**Passes.** Every student, from 25 frames up, beats stock on the checked test under both truths, with every paired interval above 0, seed luck included. False alarms per idle hour are measured and judged.

- **The teacher's unchecked labels are enough on thermal.** 25 frames lift stock's 0.61 to 0.81–0.83 AP50, and 500 reach 0.91. At the same box floor as SAM3, the 500-frame students sit 0.04–0.07 below their teacher, and level with it once the far band is left out. At night, the scenario's real gap, stock's 0.36 becomes 0.92, above SAM3's 0.81.
- **People first has no measured edge over random.** With seed luck in the intervals, every difference includes 0. As filed it leads by about +0.02 up to 100 frames (78–96% of draws), and random leads at 250. With the far band left out, the early lead is gone (25 and 50 frames are level). What people first gained in the first run came from turns per day and from far, ambiguous people.
- **On idle footage, people first pays:** 9.6 judged false alarms per idle hour against random's 0.8. **Random is the better student for this camera at 500 frames**, the only budget the idle check ran; below it AP is level or near it, and the ghosts are likely the same, untested.
- **For round 2 (M8):** the selection that matters on this camera is not "people first" but what the student never sees: quiet frames, and the far band. Untested.
- **How solid:** one camera, one concept, new days of a scene the students trained on. Three seeds per point; the night and season rows rest on 8–12 clips. The idle check rests on one person's answers, many of them "can't tell". `imgsz` was picked on the test set (4b).
