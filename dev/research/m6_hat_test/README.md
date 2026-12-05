# M6 step 6a/6b: the hard-hat test set, stock and the teacher

**The question:** is stock yolo26s's `person` box a poor `hardhat` detector (the gap), and does the teacher pass, AP50 at least 0.6 on a person-checked test? The class: a person's box, for a person wearing a hard hat (D-45). The teacher: SAM3 "person" ≥ 0.3 with "hard hat" ≥ 0.65, the hat box at least 70% inside the person's box with its centre in the top 30% ([m6_ppe_teacher](../m6_ppe_teacher/README.md#5b-the-teachers-on-the-corrected-answers)).

## 6a: the test set

**Setup:** the W020 frames of M5's test draw (176 frames, 16 cameras; frame set `research.m6_hat_test_frames`). SAM3 "person" and "hard hat" on them (`20261204-013108-sam3.concept-11a5`, 0.44 s per frame). One tile per SAM3 person box at least 0.3 and 64 px tall: 616 tiles, shuffled, SAM3's hard-hat boxes not shown. The person tags `hat`, `unsure` or `wrong`; no tag means no hard hat. SAM3's boxes, not the dataset's (the user, 2026-12-04). 69 of the dataset's 680 person boxes ≥ 64 px have no SAM3 person box; many are people hidden all but entirely, which the dataset boxes anyway.

**The first check** (`20261204-020340-human.m6_hat_test-0de3`, a person's work, about 30 minutes): one tag per tile, no tag meaning no hard hat. 221 `hardhat`, 315 without, 29 `unsure` (3 tagged both `unsure` and `wrong` count as `unsure`), 51 `wrong` left out. The run also files SAM3's unshown person boxes as `ignore`. 2,340 of them score 0.1–0.3 (median 0.14), mostly not people; as ignore regions they would hide a student's false alarms. So the scoring truth keeps only the ignore boxes scoring 0.3 or more: people under 64 px.

**It had misses** (the outside audit, 2026-12-04 §1.1): matched to the dataset's worker ids, 16 of W020's 56 workers were tagged both ways, though its synthetic workers never take a hard hat off. With no tag meaning "no", a missed tile looked like an answer.

**The recheck, one answer per worker** (`recheck.py`; `20261204-175935-human.m6_hat_recheck-f09a`, a person's work, about 10 minutes): one sheet per worker holding all their tiles, every sheet tagged `hat`, `no_hat` or `unsure` (none was unsure). 34 boxes went from no hard hat to `hardhat`, none the other way; 3 second boxes on one worker's frame became `unsure`. So the first check's errors were all missed hard hats, 13% of them. **The test:** 255 `hardhat`, 278 without, 32 `unsure`; scoring truth `20261204-175936-research.m6_hat_truth-bcab`, COCO `20261204-175937-export.coco-fc3d` (255 boxes, 495 ignore regions). Checking by track: [review_by_exception](../../notes/ideas/review_by_exception.md#check-by-track-not-by-frame-the-user-2026-12-04-after-the-hard-hat-recheck).

## 6b: stock and the teacher

| On the checked W020 test | AP50 | mAP50-95 | At a gate |
|---|---|---|---|
| Stock yolo26s, `person` as `hardhat` (`…-e345`) | 0.464 | 0.400 | 0.25: precision 0.46, recall 0.91 |
| Teacher, SAM3 + 5b's rule, one hat per person (`…-d924`) | 0.942 | 0.940 | 0.65: precision 0.99, recall 0.72 |

**Verdict (2026-12-04): the teacher passes** (AP50 at least 0.6), and stock has the gap: its person boxes are right about as often as people wear a hard hat. The hard hats the first check missed were mostly ones the teacher misses too: on the first check it scored 0.947, precision 0.97, recall 0.82. The rule gives each SAM3 hard-hat box to one person, the nearest head ([m6_hat_curve](../m6_hat_curve/curve.py); the audit's §1.4).

**The teacher's score is an upper bound, not a bar for students.** The test's boxes are SAM3's own person boxes, so the teacher's boxes match them exactly (mAP50-95 equals AP50). People SAM3 missed aren't in the test. So the test measures only the teacher's hard-hat judgement. Its recall of 0.72 at the gate is the part a student inherits. Students are read against stock and against random selection (6d), not against the teacher. In Part A they were also read against the teacher, but there the truth wasn't built from SAM3's boxes.

## Files

- [test.py](test.py): `view` (frames, SAM3, the tiles), `file` (the first check as run `human.m6_hat_test`, the scoring truth, COCO), `export`, `score` (6b, on the latest checked run).
- [recheck.py](recheck.py): `view` (one sheet per worker), `file` (the recheck as run `human.m6_hat_recheck`, the scoring truth, COCO). Tiles: [tiles_fo.py](../../scripts/tiles_fo.py).
