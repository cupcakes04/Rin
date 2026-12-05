# M6 step 5: a teacher for vests and hard hats

**The question:** which teacher can tell, per person box, whether the person wears a vest (reflective stripes on the torso, vest or jacket) or a hard hat, well enough to label the pool? The candidates: SAM3 with a rule, a concept head on DINOv3 box vectors, a VLM only if both fail. **Pass, set before looking:** on 5a's crops, precision and recall of "yes" both at least 0.85 (`unsure` left out); of those passing, the cheapest over the pool's ~800,000 person boxes labels it. One concept goes on to the test set and the curve: the vest, unless only the hard hat has a passing teacher. What the student learns (the person's box, classed "person in a vest"): D-45.

**What the footage shows** (one frame each from six scenes, 2026-12-03): about half the workers wear a vest and about half a hard hat, many neither. The vests are pastel (lavender, light blue, pale yellow, white) with reflective stripes, not fluorescent. Look-alikes: reddish hair and earmuffs for hard hats, which are small (10–20 px far away); white jackets with stripes; humanoid robots in 2026 for "person". 2025 W015 holds 40–50 people per frame, 2026 W020 a few. The pool's dataset boxes: about 800,000 person boxes ≥ 64 px tall on 51,119 frames, 15–20 per frame in the 2025 scenes, about 7,100 distinct people counted once per camera.

## 5a: the checked crops

**Setup:** 300 of the dataset's person boxes at least 64 px tall, from the pool's candidates (val stays untouched): 30 per scene in the 10 pool scenes, each a different person (camera and track id), up to 3 per frame, on 115 frames ranked in turns over the scenes (`20261203-140725-research.m6_ppe_draw-1764`). Median box height 91 px (2026 W004) to 264 px (2025 W003). The person sets each box's class: `person` (neither), `vest`, `hat`, `vest_hat` or `unsure`. No SAM3 layer is shown.

**The check** (`20261204-005416-human.annotate-5de3`, 2026-12-04, all 115 frames). The person deleted 2 boxes that weren't a person, in the first frames, and after that set such boxes to `unsure`. So `unsure` also holds wrong boxes: the dataset's person boxes include people hidden all but entirely, and lone arms. The person added 2 boxes, which are kept and counted. A cap is not a hard hat.

| Of 300 boxes | Count | Share of the 260 clear ones |
|---|---|---|
| vest (with or without a hard hat) | 107 | 41% |
| hard hat (with or without a vest) | 81 | 31% |
| unsure | 40 | |

Per scene the vest share is 23–50% and the hard-hat share 10–43% (`crops.py file` prints the table). So stock's "person" box would be right for a vested person less than half the time: the gap exists.

## 5b: the teachers, first pass

SAM3 on the 115 frames with 10 prompts, a person and 5 vest and 4 hard-hat wordings (`20261204-005535-sam3.concept-fe49`, 1.65 s per frame). DINOv3 vectors pooled in each checked box (`20261204-005853-dinov3.embed_boxes-163e`). Scored leave-one-scene-out on the 260 clear people (`teachers.py score`). SAM3 "person" at 0.3 finds 98% of them (IoU ≥ 0.5).

| Concept | Teacher | Precision | Recall | Rule (both ≥ 0.85) |
|---|---|---|---|---|
| vest | T1 SAM3 "safety vest" + rule (picked in 8 of 10 folds, at 0.25–0.3) | 0.70 | 0.70 | fails |
| vest | T3 concept head | 0.66 | 0.69 | fails |
| hard hat | T1 SAM3 "hard hat" + rule (all folds, at 0.6–0.65) | 0.84 | 0.84 | fails, narrowly |
| hard hat | T3 concept head | 0.46 | 0.38 | fails |

**Not a verdict yet: the check's answers aren't clean.** On contact sheets of T1's vest errors:
- **Real teacher errors:**
  - a neighbour's vest inside the person's box in crowds;
  - small boxes on heads (earmuffs, hats) taken as vests: unlike the hard-hat rule, the vest rule doesn't require the torso;
  - misses on small or side-on people and white-on-white vests.
- **Check mistakes:** about 8 of 24 "false alarms" look like clear striped vests marked `person` or `hat`. 90 of 111 frames hold 2–3 checked boxes, often overlapping, where a class can land on the neighbouring box.

In all, SAM3 and the check disagree on 72 of the 260 people (53 on vests, 25 on hard hats).

## 5a again: the blind re-check

**Setup** (`recheck.py`): the 72 disagreements and 72 people drawn at random from the agreements, shuffled. One person per tile, cropped with margin, small people enlarged, only their box drawn, no SAM3 box. Tags `vest`, `hat`, `unsure`, none for neither. The answers replace the first check's for those 144 people (`20261204-012123-human.m6_ppe_recheck-0c34`, a person's work).

| Shown | Changed | How |
|---|---|---|
| 72 disagreements | 22 (31%) | person → vest or vest_hat 7, vest → person 4, hat → vest_hat 3, to unsure 5, other 3 |
| 72 agreements | 10 (14%) | to unsure 4; on the vest 5; on the hard hat 1 |

**What it shows:** the first check had real mistakes where the teacher disagreed, but even easy-looking people change on a second look: 7% on the vest, 1% on the hard hat. The vest is ambiguous at these sizes (stripes on a white jacket, a side view); the hard hat is not.

**A bias to keep in mind:** the re-check went to T1's disagreements, so the corrections can only help T1. The 72 agreements put a size on what stays uncorrected: about 1% of hard-hat answers and 7% of vest answers.

## 5b: the teachers on the corrected answers

251 clear people (9 more became `unsure`), leave-one-scene-out as before. The vest rule now also requires the vest box's centre between 15% and 65% of the person box's height (the torso band), added after the first pass; T1 is also shown without it.

| Concept | Teacher | Precision | Recall | Rule (both ≥ 0.85) |
|---|---|---|---|---|
| hard hat | **T1 SAM3 "hard hat" ≥ 0.65 + rule** (the same pick in all 10 folds) | **0.88** | **0.88** | **passes** |
| hard hat | T3 concept head | 0.51 | 0.40 | fails |
| vest | T1 SAM3 + rule, torso band | 0.77 | 0.71 | fails |
| vest | T1 SAM3 + rule, no band | 0.79 | 0.75 | fails |
| vest | T3 concept head | 0.65 | 0.71 | fails |

**Verdict (2026-12-04, by the rule):** for the hard hat, T1 passes: SAM3 "hard hat" at 0.65, the hat box at least 70% inside the person's box with its centre in the top 30%. For the vest, no cheap teacher passes. The torso band didn't help (0.77/0.71 against 0.79/0.75), so it isn't carried forward.

**Why the vest fails:**
- SAM3 misses most vests in the 2026 pallet-truck warehouse (recall 0.09–0.18 in W000 and W002, where people are smaller: median box 124–137 px);
- elsewhere it reaches 0.7–1.0;
- the concept head, one vector per person box, doesn't separate either concept well: the gear is a small part of the box.

By the rule above, "the vest, unless only the hard hat has a passing teacher": only the hard hat has one.

## Files

- [crops.py](crops.py): `view` (draw, build the viewer), `file` (file the checked prefix, count per scene).
- [recheck.py](recheck.py) (the grid: [tiles_fo.py](../../scripts/tiles_fo.py)): the blind re-check's tiles (`view`) and answers (`file`).
- [teachers.py](teachers.py): `gpu` (SAM3 prompts, box vectors), `score` (T1 and T3, leave-one-scene-out; `uv run --with scikit-learn`).
