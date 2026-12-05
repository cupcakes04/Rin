# M6 step 6c/6d: the hard-hat curve

**The question:** do students trained on the teacher's `hardhat` boxes close stock's gap, and does selecting frames from the teacher's labels beat random (D-17)? **Pass (D-17, as in M5), set before training:** the selection at 250 frames or fewer beats random's 500, with the 95% interval over test cameras above zero. The class is a person's whole box, only for a person wearing a hard hat (D-45). The test is the checked W020 test after the per-worker recheck, 255 hard-hatted people on 176 frames ([m6_hat_test](../m6_hat_test/README.md)).

**The teacher:** SAM3 "person" ≥ 0.3 with "hard hat" ≥ 0.65 and 5b's rule ([m6_ppe_teacher](../m6_ppe_teacher/README.md#5b-the-teachers-on-the-corrected-answers)): the hat at least 70% inside the person box, centred in its top 30%. Each hat then goes to one person only, the one whose head (the top-centre of the box) is nearest, in person heights (`RULE = "nearest_head"` in [curve.py](curve.py)). Without that last step, a hat in a crowd made every overlapping person a `hardhat` (the outside audit, 2026-12-04 §1.4).

## 6c: the labels

SAM3 "person" and "hard hat" ran on M6's val (500 frames, 3.2 min) and on the pool's candidates (51,119 frames, 504 min, 0.59 s per frame; `20261204-013615-sam3.concept-1edc`). The rule turned them into `hardhat` boxes (step `research.m6_hat_rule`, pool `…-c927`, val `…-5efe`).

| At gate 0.65 | `hardhat` boxes | Frames with one |
|---|---|---|
| Val | 645 | 268 of 500 |
| Pool | 276,550 | 42,202 of 51,119 (83%) |

Giving each hat to one person removed 10.9% of the pool's boxes and none of its frames.

The concept isn't rare in this pool. It is on 95–97% of the 2025 scenes' frames (16–20 people per frame, about 7 with a hard hat) and on 20–64% of the 2026 ones (6–8 people per frame).

## 6d: the curve

**Setup:** as 4b ([m6_curve](../m6_curve/README.md#4b-the-main-curve)). Two arms:
- `hat_turns`: frames where the teacher sees a `hardhat` at 0.65, cameras in turns, at 25 to 250 frames.
- `random_turns`: M5's random draw in turns, at 25 to 500 frames.

Seeds 0–2, 27 students, D-40's recipe, all trained on the teacher's boxes at 0.65.

| Selection | N | AP50, seeds 0, 1, 2 | mean | mAP50-95 mean | teacher boxes in the picks |
|---|---|---|---|---|---|
| random in turns | 25 | 0.772, 0.754, 0.796 | 0.774 | 0.602 | 100, 96, 78 |
| random in turns | 50 | 0.807, 0.782, 0.818 | 0.802 | 0.669 | 182, 219, 177 |
| random in turns | 100 | 0.856, 0.838, 0.885 | 0.860 | 0.726 | 400, 408, 423 |
| random in turns | 250 | 0.851, 0.901, 0.903 | 0.885 | 0.761 | 1116, 1198, 1065 |
| random in turns | 500 | 0.916, 0.918, 0.924 | 0.920 | 0.795 | 2240, 2287, 2230 |
| hard-hat frames in turns | 25 | 0.764, 0.777, 0.815 | 0.785 | 0.634 | 123, 110, 129 |
| hard-hat frames in turns | 50 | 0.877, 0.860, 0.852 | 0.863 | 0.709 | 260, 213, 266 |
| hard-hat frames in turns | 100 | 0.878, 0.918, 0.875 | 0.890 | 0.768 | 505, 444, 480 |
| hard-hat frames in turns | 250 | 0.937, 0.934, 0.946 | 0.939 | 0.802 | 1271, 1250, 1320 |
| Stock yolo26s, `person` as `hardhat` (6b) | | | 0.464 | 0.400 | |
| Teacher, SAM3 + rule (6b, an upper bound) | | | 0.942 | 0.940 | |

![The curve](curve.png)

**A minus B** (test AP50, seed means; 2,000 resamples of the 16 test cameras):

| A | B | A − B | 95% interval | Share A > B |
|---|---|---|---|---|
| hard-hat frames, 25 | random, 25 | +0.011 | [−0.025, +0.047] | 75% |
| hard-hat frames, 50 | random, 50 | +0.061 | [+0.032, +0.084] | 100% |
| hard-hat frames, 100 | random, 100 | +0.030 | [+0.006, +0.057] | 99% |
| hard-hat frames, 250 | random, 250 | +0.054 | [+0.033, +0.070] | 100% |
| hard-hat frames, 25 | random, 500 | −0.134 | [−0.176, −0.086] | 0% |
| hard-hat frames, 50 | random, 500 | −0.056 | [−0.093, −0.022] | 0% |
| hard-hat frames, 100 | random, 500 | −0.029 | [−0.053, −0.003] | 2% |
| **hard-hat frames, 250** | **random, 500** | **+0.019** | **[+0.004, +0.037]** | 100% |
| random, 25 | stock | +0.310 | [+0.217, +0.387] | 100% |
| random, 100 | stock | +0.396 | [+0.292, +0.481] | 100% |
| random, 500 | stock | +0.456 | [+0.350, +0.534] | 100% |
| hard-hat frames, 250 | stock | +0.475 | [+0.363, +0.559] | 100% |
| random, 500 | teacher | −0.022 | [−0.055, +0.009] | 8% |

**What the picks hold** (seeds 0–2 summed):

| Selection | N | teacher boxes per frame | frames without one | frames from 2026 scenes |
|---|---|---|---|---|
| random | 25 / 100 / 500 | 3.7 / 4.1 / 4.5 | 23% / 21% / 21% | 44% / 37% / 36% |
| hard-hat frames | 25 / 100 / 250 | 4.8 / 4.8 / 5.1 | 0% | 39% / 38% / 35% |

### The verdict (2026-12-05)

**Selection passes D-17, narrowly:** at 250 frames it beats random's 500 by +0.019 AP50 (interval [+0.004, +0.037]).

**Distillation passes by a wide margin.** Every student beats stock by +0.31 to +0.48 AP50, all intervals above zero. 25 random frames already lift stock's 0.464 to 0.774. At 500 frames, random's students come within 0.022 of the teacher's upper bound (interval across zero).

### What the rule fix changed

The first run of 6d (the rule without nearest-head) tied D-17. Scored on the same rechecked test, the hard-hat frames at 250 gave 0.910, 0.931, 0.917 (mean 0.919) and random's 500 gave 0.902, 0.917, 0.937 (0.919). With the fixed rule:

- **Every seed of the hard-hat frames at 250 rose by about +0.02**, to a mean of 0.939. Random's 500 stayed put (0.920).
- **Both arms lost the same share of boxes** (about 9% at those budgets), so it isn't that one arm had more wrong boxes removed.
- **Most budgets of 250 or fewer gained** (random 100: 0.822 → 0.860; random 250: 0.869 → 0.885). A reading, not measured: at 500 frames there are enough boxes to outweigh the wrong ones, but with fewer frames each wrong box counts for more.

So D-17 passes because of the cleaner labels. Its margin is about the size of the change that produced it. The camera bootstrap covers which test cameras are drawn, not training noise. Three seeds per arm all moving the same way is the only check on that.

### What it shows

- **At equal frames, selection wins:** +0.03 to +0.06 at 50 frames and above, each interval above zero. At 25 the interval crosses zero. 100 hard-hat frames (0.890) beat 250 random ones (0.885). The source is the one M5 and 4b found: no picked frame is empty. Random's picks have no hard hat on about 21% of frames, and hold about 20% fewer teacher boxes per frame.
- **How 250 frames beat 500: in the test's own domain, random's extra frames teach misses** (the audit's follow-up, 2026-12-05). The test is W020, a 2026 scene. In the 2026 scenes the hard hat is far rarer than the pool's 83%, and the two arms put about the same number of 2026 frames with a teacher's hard hat into training: 87–90 for the hard-hat frames at 250, 85–88 for random's 500. Random's 500 add 92–97 more 2026 frames without one. On 38–40 of those (about 40%), the teacher saw a hard hat but scored it under 0.65. The teacher's recall on the test is only 0.72, so many of those frames hold a hard-hatted person, and the student is told that person is not a `hardhat`. Selecting the teacher's positive frames skips them. It costs no negatives, since every positive frame also holds people without one.
- **The edge is small because the concept is common.** 83% of the pool's frames hold a hard-hatted person, so random wastes only about a fifth of its budget. The Transporter is on about 29% of the dataset's camera-frames (D-45), so most random frames were empty, and there 100 selected frames beat 500 random ones (+0.071).
- **The test has little headroom.** Random's 500 sits 0.022 under the teacher's upper bound.
- **A modifier concept is easy to learn from the teacher.** 25 frames close most of the gap. Every person without a hard hat is a free negative, and the 2025 frames hold many hard-hatted people each, so the student sees about 100 positives even at 25 frames.

### Limits

- **The test's boxes are SAM3's person boxes**, so students are scored on SAM3's box placement as well as their hard-hat judgement. People SAM3 missed aren't in the test (6a).
- **One test scene** (W020), with 16 cameras, all from 2026.
- **The labels are the teacher's, uncorrected:** recall 0.72 at 0.65 on the rechecked test (6b). No person checked the training boxes.

## Files

- [curve.py](curve.py): `label` (6c), `curve` (6d: 27 students; resumable, reuses trains and predictions and only re-scores when `TEST_TRUTH` changes). `hardhat_boxes` turns SAM3's runs into the rule's `hardhat` boxes. Results are appended to `workspace/research/m6_hat_curve/results.jsonl`.
- [report.py](report.py): the tables above (the current `RULE` only, the latest line per student), the camera bootstrap, [curve.png](curve.png), and what the picks hold.
