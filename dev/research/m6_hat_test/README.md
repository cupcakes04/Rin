# M6 step 6a/6b: the hard-hat test set, stock and the teacher

**The question:** is stock yolo26s's `person` box a poor `hardhat` detector (the gap), and does the teacher pass, AP50 at least 0.6 on a person-checked test? The plan and rules: [M6.md](../../notes/milestones/M6.md), step 6. The class: a person's box, for a person wearing a hard hat (D-45). The teacher: SAM3 "person" ≥ 0.3 with "hard hat" ≥ 0.65, the hat box at least 70% inside the person's box with its centre in the top 30% ([m6_ppe_teacher](../m6_ppe_teacher/README.md#5b-the-teachers-on-the-corrected-answers)).

## 6a: the test set

**Setup:** the W020 frames of M5's test draw (176 frames, 16 cameras; frame set `research.m6_hat_test_frames`). SAM3 "person" and "hard hat" on them (`20261204-013108-sam3.concept-11a5`, 0.44 s per frame). One tile per SAM3 person box at least 0.3 and 64 px tall: 616 tiles, shuffled, SAM3's hard-hat boxes not shown. The person tags `hat`, `unsure` or `wrong`; no tag means no hard hat. SAM3's boxes, not the dataset's (the user, 2026-12-04). 69 of the dataset's 680 person boxes ≥ 64 px have no SAM3 person box; many are people hidden all but entirely, which the dataset boxes anyway.

**The check** (`20261204-020340-human.m6_hat_test-0de3`, a person's work, about 30 minutes): 221 `hardhat`, 315 without, 29 `unsure` (3 tagged both `unsure` and `wrong` count as `unsure`), 51 `wrong` left out. The run also files SAM3's unshown person boxes as `ignore`. 2,340 of them score 0.1–0.3 (median 0.14), mostly not people; as ignore regions they would hide a student's false alarms. So the scoring truth (`20261204-020416-research.m6_hat_truth-40d6`) keeps only the ignore boxes scoring 0.3 or more: 463 people under 64 px. COCO: `20261204-020417-export.coco-3dc3`, 221 boxes, 492 ignore regions.

## 6b: stock and the teacher

| On the checked W020 test | AP50 | mAP50-95 | At a gate |
|---|---|---|---|
| Stock yolo26s, `person` as `hardhat` (`…-089f`) | 0.431 | 0.377 | 0.25: precision 0.40, recall 0.93 |
| Teacher, SAM3 + 5b's rule (`…-ff06`) | 0.947 | 0.947 | 0.65: precision 0.97, recall 0.82 |

**Verdict (2026-12-04): the teacher passes** (AP50 at least 0.6), and stock has the gap: its person boxes are right about as often as people wear a hard hat (41%).

**The teacher's score is an upper bound, not a bar for students.** The test's boxes are SAM3's own person boxes, so the teacher's boxes match them exactly (mAP50-95 equals AP50). People SAM3 missed aren't in the test. So the test measures only the teacher's hard-hat judgement. Its recall of 0.82 at the gate is the part a student inherits. Students are read against stock and against random selection (6d), not against the teacher. In Part A they were also read against the teacher, but there the truth wasn't built from SAM3's boxes.

## Files

- [test.py](test.py): `view` (frames, SAM3, the tiles), `file` (the checked test as run `human.m6_hat_test`, the scoring truth, COCO), `export`, `score` (6b). Tiles: [tiles_fo.py](../../scripts/tiles_fo.py).
