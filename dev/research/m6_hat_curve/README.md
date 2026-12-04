# M6 step 6c/6d: the hard-hat curve

**The question:** do students trained on the teacher's `hardhat` boxes close stock's gap, and does selecting frames from the teacher's labels beat random (D-17)? The plan and pass rule: [M6.md](../../notes/milestones/M6.md), step 6. The class is a person's whole box, only for a person wearing a hard hat (D-45). The teacher is SAM3 "person" ≥ 0.3 with "hard hat" ≥ 0.65 and 5b's rule ([m6_ppe_teacher](../m6_ppe_teacher/README.md#5b-the-teachers-on-the-corrected-answers)). The test is the checked W020 test, 221 hard-hatted people on 176 frames ([m6_hat_test](../m6_hat_test/README.md)).

## 6c: the labels

SAM3 "person" and "hard hat" ran on M6's val (500 frames, 3.2 min) and on the pool's candidates (51,119 frames, 504 min, 0.59 s per frame; `20261204-013615-sam3.concept-1edc`). The rule then turned them into `hardhat` boxes (step `research.m6_hat_rule`, pool `…-85b0`, val `…-63b7`).

| At gate 0.65 | `hardhat` boxes | Frames with one |
|---|---|---|
| Val | 671 | 268 of 500 |
| Pool | 310,210 | 42,202 of 51,119 (83%) |

The concept isn't rare in this pool. It is on 95–97% of the 2025 scenes' frames (16–20 people per frame, about 7 with a hard hat) and on 20–64% of the 2026 ones (6–8 people per frame).

## 6d: the curve

**Setup:** as 4b ([m6_curve](../m6_curve/README.md#4b-the-main-curve)). Two arms:
- `hat_turns`: frames where the teacher sees a `hardhat` at 0.65, cameras in turns, at 25 to 250 frames.
- `random_turns`: M5's random draw in turns, at 25 to 500 frames.

Seeds 0–2, 27 students, D-40's recipe, all trained on the teacher's boxes at 0.65.

| Selection | N | AP50, seeds 0, 1, 2 | mean | mAP50-95 mean | teacher boxes in the picks |
|---|---|---|---|---|---|
| random in turns | 25 | 0.860, 0.791, 0.760 | 0.804 | 0.649 | 105, 102, 89 |
| random in turns | 50 | 0.876, 0.850, 0.891 | 0.872 | 0.738 | 190, 245, 191 |
| random in turns | 100 | 0.894, 0.838, 0.923 | 0.885 | 0.772 | 431, 457, 454 |
| random in turns | 250 | 0.888, 0.921, 0.918 | 0.909 | 0.799 | 1208, 1333, 1175 |
| random in turns | 500 | 0.938, 0.926, 0.944 | 0.936 | 0.830 | 2465, 2526, 2454 |
| hard-hat frames in turns | 25 | 0.855, 0.859, 0.818 | 0.844 | 0.677 | 131, 117, 139 |
| hard-hat frames in turns | 50 | 0.864, 0.906, 0.911 | 0.894 | 0.755 | 283, 228, 287 |
| hard-hat frames in turns | 100 | 0.905, 0.915, 0.941 | 0.921 | 0.785 | 550, 484, 511 |
| hard-hat frames in turns | 250 | 0.924, 0.945, 0.925 | 0.931 | 0.812 | 1398, 1374, 1446 |
| Stock yolo26s, `person` as `hardhat` (6b) | | | 0.431 | 0.377 | |
| Teacher, SAM3 + rule (6b, an upper bound) | | | 0.947 | 0.947 | |

![The curve](curve.png)

**A minus B** (test AP50, seed means; 2,000 resamples of the 16 test cameras):

| A | B | A − B | 95% interval | Share A > B |
|---|---|---|---|---|
| hard-hat frames, 25 | random, 25 | +0.040 | [+0.010, +0.064] | 99% |
| hard-hat frames, 50 | random, 50 | +0.021 | [−0.003, +0.040] | 95% |
| hard-hat frames, 100 | random, 100 | +0.036 | [+0.010, +0.063] | 100% |
| hard-hat frames, 250 | random, 250 | +0.022 | [+0.004, +0.045] | 99% |
| hard-hat frames, 25 | random, 500 | −0.092 | [−0.144, −0.054] | 0% |
| hard-hat frames, 50 | random, 500 | −0.042 | [−0.087, −0.013] | 0% |
| hard-hat frames, 100 | random, 500 | −0.015 | [−0.042, +0.009] | 12% |
| **hard-hat frames, 250** | **random, 500** | **−0.005** | **[−0.018, +0.012]** | 30% |
| random, 25 | stock | +0.373 | [+0.274, +0.433] | 100% |
| random, 500 | stock | +0.505 | [+0.381, +0.579] | 100% |
| hard-hat frames, 250 | stock | +0.500 | [+0.375, +0.573] | 100% |
| random, 500 | teacher | −0.011 | [−0.049, +0.018] | 22% |

**What the picks hold** (seeds 0–2 summed):

| Selection | N | teacher boxes per frame | frames without one | frames from 2026 scenes |
|---|---|---|---|---|
| random | 25 / 100 / 500 | 4.0 / 4.5 / 5.0 | 23% / 21% / 21% | 44% / 37% / 36% |
| hard-hat frames | 25 / 100 / 250 | 5.2 / 5.2 / 5.7 | 0% | 39% / 38% / 35% |

### The verdict (2026-12-04)

**Selection fails D-17:** at 250 frames it ties random's 500 (−0.005, interval [−0.018, +0.012]). It doesn't beat it.

**Distillation passes by a wide margin.** Every student beats stock by +0.37 to +0.51 AP50, all intervals above zero. 25 random frames already lift stock's 0.431 to 0.804. At 500 frames, random's students reach the teacher's upper bound (−0.011, interval across zero).

### What it shows

- **At equal frames, selection still wins a little:** +0.02 to +0.04, with 3 of 4 intervals above zero. It is worth about twice the frames at small budgets. 50 hard-hat frames (0.894) score about what 100 random frames do (0.885), and 100 hard-hat frames (0.921) beat 250 random frames (0.909). The source is the one M5 and 4b found: no picked frame is empty. Random's picks have no hard hat on 21% of frames, and its picks hold about 20% fewer teacher boxes.
- **The edge is small because the concept is common.** 83% of the pool's frames hold a hard-hatted person, so random wastes only about a fifth of its budget. The Transporter is on about 29% of the dataset's camera-frames (D-45), so most random frames were empty, and there 100 selected frames beat 500 random ones (+0.071).
- **The test has little headroom.** Random's 500 sits 0.011 under the teacher's upper bound. A selection at 250 could beat it by at most about that much, so D-17's comparison could hardly have passed here. The equal-frame comparisons are the readable ones.
- **A modifier concept is easy to learn from the teacher.** 25 frames close most of the gap. Every person without a hard hat is a free negative, and the 2025 frames hold many hard-hatted people each, so the student sees about 100 positives even at 25 frames.

### Limits

- **The test's boxes are SAM3's person boxes**, so students are scored on SAM3's box placement as well as their hard-hat judgement. People SAM3 missed aren't in the test (6a).
- **One test scene** (W020), with 16 cameras, all from 2026.
- **The labels are the teacher's, uncorrected:** recall 0.82 at 0.65 on the test (6b). No person checked the training boxes.

## Files

- [curve.py](curve.py): `label` (6c), `curve` (6d: 27 students; resumable). `hardhat_boxes` turns SAM3's runs into the rule's `hardhat` boxes. Results are appended to `workspace/research/m6_hat_curve/results.jsonl`.
- [report.py](report.py): the tables above, the camera bootstrap, [curve.png](curve.png), and what the picks hold.
