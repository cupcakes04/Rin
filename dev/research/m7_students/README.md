# M7 step 4: round-1 students on LTD people

**The question:** on real thermal footage, does a student trained on the teacher's unchecked labels beat stock? Does picking frames where the teacher saw people still beat random (D-49)? And how many false alarms does a student raise on idle footage? The plan and its pass rule: [M7.md, step 4](../../notes/milestones/M7.md#step-4-pool-val-and-round-1-students).

```mermaid
flowchart LR
    P["164 pool days<br/>at 0.2 fps"] --> M["motion_block ≥ 0.071<br/>over 1 s (step 3)"] --> Q["+ 1 quiet frame<br/>per clip"] --> SAM["SAM3 person<br/>112,399 frames"]
    SAM --> SEL["random in turns<br/>vs people in turns"] --> STU["30 students:<br/>25–500 frames, 3 seeds"]
    STU --> T1["checked test<br/>312 frames"] & T2["LTD's labels<br/>638 frames"] & T3["idle clips:<br/>a person judges"]
```

Scripts:
- [pool.py](pool.py): the chain, the quiet frames back, val, SAM3 on the pool;
- [curve.py](curve.py): 4b and 4c;
- [ltd_truth.py](ltd_truth.py): LTD's labels as a truth run;
- [idle.py](idle.py): idle clips and the students on them;
- [idle_check.py](idle_check.py): the person's page;
- [matched.py](matched.py): idle boxes at matched recall;
- [report.py](report.py): scores and intervals;
- [plot.py](plot.py): the curve plot.

Raw outputs are in `workspace/research/m7_students/`.

## The pool and val (4a)

- **Pool:**
  - 178,745 frames at 0.2 fps;
  - the motion cut keeps 106,597;
  - 5,802 quiet frames are added back (one per clip, drawn at random from what the cut dropped);
  - in all, 112,399 candidates (`20261207-085327-curate.union-5520`).
- **SAM3 on the pool** ("person", floor 0.1, no masks): `20261207-085652-sam3.concept-790a`, 6 h 6 min (0.20 s per frame). SAM3 sees a person ≥ 0.5 on **83%** of the candidates. Random picks are therefore mostly people already, and "people in turns" differs from random only by the remaining 17%, most of them quiet frames.
- **Val:** 500 frames from the val days' chain (`20261207-085525-curate.union-76d8`), 250 with a person and 250 without, labelled by the 1 fps SAM3 run `sam3.concept-c2e7`.

## Image size (4b)

Random in turns, 500 frames, D-40's recipe. Scored on the 312 checked frames.

| `imgsz` | AP50, seed 0 / 1 | mAP50-95, seed 0 / 1 | Minutes per student |
|---|---|---|---|
| **640** | 0.899 / 0.919 | 0.698 / 0.707 | 7.5 |
| 1280 | 0.883 / 0.908 | 0.705 / 0.722 | 12.8 |

AP50 leans to 640 and mAP to 1280, each by less than the gap between seeds. **The rule picks 640** (it's faster); the curve reuses these two 640 students.

## The curve (4c, 4d on the checked test)

![AP50 against training frames, both methods, with stock and SAM3](curve.png)

Each point is the mean of 3 seeds; the small dots are the seeds. The bands are 95% intervals from resampling the 24 test clips (1,000 resamples, the same draws for every model). They show the clips' spread of the seed mean; seed luck is averaged over 3, not resampled. Crowd boxes are ignore regions.

| Frames | random in turns | people in turns | people − random | Each − stock (stock 0.608 [0.513, 0.673]) |
|---|---|---|---|---|
| 25 | 0.787 [0.734, 0.830] | 0.821 [0.781, 0.850] | **+0.034** [+0.005, +0.062] | +0.12 to +0.28 |
| 50 | 0.810 [0.757, 0.847] | 0.856 [0.814, 0.887] | **+0.046** [+0.027, +0.067] | +0.15 to +0.33 |
| 100 | 0.845 [0.799, 0.876] | 0.873 [0.833, 0.907] | **+0.028** [+0.009, +0.051] | +0.18 to +0.34 |
| 250 | 0.887 [0.851, 0.914] | 0.899 [0.871, 0.923] | +0.012 [−0.002, +0.031] | +0.22 to +0.38 |
| 500 | 0.916 [0.886, 0.939] | 0.917 [0.892, 0.937] | +0.000 [−0.011, +0.015] | +0.25 to +0.40 |

The last column is the range of the paired intervals' ends across both methods; every one is above 0 on all 1,000 resamples.

**Per part of day and season** (mean of 3 seeds; per-group intervals were not computed, because 8 clips per group is too few for them to mean much):

| Group | Clips | stock | random 25 | people 25 | random 500 | people 500 |
|---|---|---|---|---|---|---|
| day | 8 | 0.646 | 0.785 | 0.830 | 0.915 | 0.912 |
| twilight | 8 | 0.624 | 0.788 | 0.813 | 0.918 | 0.926 |
| night | 8 | **0.358** | 0.820 | 0.808 | 0.926 | 0.926 |
| summer 2020 | 12 | 0.576 | 0.749 | 0.788 | 0.894 | 0.895 |
| winter 2021 | 12 | 0.647 | 0.817 | 0.846 | 0.939 | 0.937 |

**LTD's own labels** (638 frames, unchecked; other clips of the same days are in the pool, so this is optimistic; `ltd.json`): stock 0.647; random in turns 0.711 at 25 frames and 0.823 at 500; people in turns 0.732 and 0.826. It is the same order as on the checked test, with smaller gaps.

**How forgiving the crowd rule is** ([strict.py](strict.py)). Crowd boxes (284 on 182 of the 312 frames) are ignore regions: a box inside one costs nothing, and the person checking used them for blobs too ambiguous to call. Scored strict instead (crowds removed, so a box inside one is a false alarm), every model loses 0.02–0.04 AP50:

| Model (mean of 3 seeds) | As filed | Strict | Boxes ≥ 0.5 inside a crowd |
|---|---|---|---|
| stock@640 | 0.608 | 0.584 | 0% |
| SAM3 | 0.906 | 0.877 | 15% |
| random in turns 25 / 500 | 0.787 / 0.916 | 0.756 / 0.880 | 14% / 11% |
| people in turns 25 / 500 | 0.821 / 0.916 | 0.784 / 0.882 | 16% / 14% |

The rule flatters the students slightly more than stock (by about 0.01), because they box blobs the way SAM3 does. The ranking and the gaps to stock hold either way. The absolute scores mean "people a person can tell apart"; tiny, ambiguous people are not in them.

## False alarms on idle clips (4d)

- **Idle clips:** SAM3 at 0.2 fps on every test-day clip (807 clips, 20,106 frames, `sam3.concept-5710`, 1 h 4 min). An idle clip is one with fewer than 2 frames with a person ≥ 0.5; that gives 149 clips, 4.97 h.
- **What ran on them:** each method's 500-frame student (seed 0), plus stock.
- **The person's check:** every box ≥ 0.5 was judged in [idle_check.py](idle_check.py), blind to the student and in shuffled order. Each sheet showed the box's region 5 s before, at, and 5 s after, so movement shows. Answers: `idle_check/answers.json`.

| 500-frame student | Boxes ≥ 0.5 | person | not a person | can't tell | **False alarms per idle hour** (with can't tell) |
|---|---|---|---|---|---|
| random in turns | 26 | 18 | 0 | 8 | **0** (1.6) |
| people in turns | 136 | 31 | 43 | 62 | **8.7** (21.1) |

- **Random's boxes on "idle" clips are mostly real people SAM3 missed.** It raised no box the person called a false alarm.
- **People in turns raises ghosts.** It never trains on a frame without a person, so it never learns that an empty scene has nothing to box: D-41's lesson (M4), now on real footage. The quiet frames added back before the teacher only help a method that can draw them.
- **Stock raised no box ≥ 0.5, but that's the cut, not stock.** At 0.5 stock finds only 24% of the checked test's people; the students find 70% and 75%. With each model's cut set to find the same share of people ([matched.py](matched.py), raw boxes, not judged):

| Recall on the checked test | random in turns | people in turns | stock@640 |
|---|---|---|---|
| 50% | 2.0 boxes per idle hour | 4.4 | 169 |
| 70% | 5.2 | 17.7 | 2,429 |
| 80% | 15.3 | 52.5 | 6,631 |

## Verdict

**Passes.** Every student, from 25 frames up, beats stock on the checked test, with every paired interval above 0. False alarms per idle hour are measured and judged.

- **The teacher's unchecked labels are enough on thermal.** 25 frames lift stock's 0.61 to 0.79–0.82 AP50, and 500 reach 0.92, level with SAM3's own score (0.906, itself an upper bound, since the check started from SAM3's boxes). At night, the scenario's real gap, stock's 0.36 becomes 0.93.
- **People in turns wins at small budgets and ties at 500.** The gap is +0.03 to +0.05 AP50 from 25 to 100 frames, with intervals above 0, and gone by 250. It is smaller than on M5–M6's sparse synthetic concepts, because 83% of this pool already has a person.
- **On idle footage, people in turns pays for it:** 8.7 judged false alarms per idle hour against random's 0. So at 500 frames, random in turns is the better student for this camera.
- **For round 2 (M8):** give people in turns its quiet frames after the selection too. For example, mix in a share of frames where the teacher saw nothing, so the small-budget gain stays without the ghosts. This is untested.
- **How solid:** one camera, one concept. The test set's crowd rule is forgiving: strict scoring takes 0.02–0.04 off every model, but the conclusions hold. The idle check rests on seed 0 only, and on one person's answers, 62 of them "can't tell".
