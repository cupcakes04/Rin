# M6 step 2: stock and teacher on the Transporter

**The question:** is stock yolo26s blind to the Transporter, and can SAM3 teach it, with which prompt? The pass rule, set before looking, is M5's: SAM3's AP50 at least 0.6 on the person-checked test.

**Verdict: passes, narrowly, with a low-confidence teacher.**
- **Stock is blind:** it has no Transporter class and none of its classes stands in.
- **SAM3 passes:** prompted "yellow cart", it scores AP50 **0.645** on the checked test (`20261201-211331-sam3.concept-471b`, eval `20261201-211527-evaluate.coco-64fb`). It puts no box at score 0.2 or more on M5's 176 W020 frames, which hold yellow forklifts and pallet trucks.
- **But it is never confident:** no box scores above 0.64. M5's gate of 0.5 (D-39) would keep 13% of Transporters. On pool frames and test alike, precision jumps between 0.25 and 0.3, so this concept's gate is about 0.3: at 0.3, 84% of SAM3's boxes are right and they find 41% of Transporters.

Script: [run.py](run.py) (`cpu`, then `gpu`).

## Picking the prompt, on pool frames only

300 pool candidates drawn at random (`20261201-205106-curate.random-cb0f`), 87 of them with a Transporter at least 32 px tall (153 boxes). The reference is the dataset's own boxes, unchecked (`20261201-205151-export.coco-998b`). They include hidden robots, so recall reads low for every prompt alike: fine for ranking prompts, not for scoring the teacher.

| Prompt | AP50 on pool frames |
|---|---|
| **yellow cart** | **0.691** |
| yellow platform on wheels | 0.679 |
| flat yellow robot | 0.533 |
| yellow robot, low yellow vehicle | 0.336 |
| transporter | 0.093 |
| mobile robot | 0.081 |
| robot | 0.066 |
| autonomous mobile robot | 0.015 |
| AGV, automated guided vehicle, robot vacuum | 0 |

Round 1 (the first six) showed why names fail. "transporter" and "mobile robot" find the *other* robot, the white NovaCarter, and the humanoids; "yellow robot" finds yellow forklifts as often as Transporters. Round 2 described its look, and describing beat naming.

## On the checked test (W015, 600 frames, 128 Transporters, 8 `unsure`)

| | AP50 | mAP50-95 | mAP75 | AR100 |
|---|---|---|---|---|
| SAM3, "yellow cart" | **0.645** | 0.562 | 0.612 | 0.81 |
| (M5: SAM3, "forklift", on forklifts) | 0.891 | 0.546 | 0.532 | 0.69 |

Its boxes are as tight as M5's forklift boxes (mAP50-95 0.562 against 0.546); what's weaker is its confidence. A box is right when it matches a checked Transporter at IoU ≥ 0.5; a box on an `unsure` one counts neither way.

| Score at least | Precision, test | Recall, test | False alarms on W020 (176 frames) | Precision, pool frames | Recall, pool frames (hidden included) |
|---|---|---|---|---|---|
| 0.15 | 0.35 | 0.74 | 5 | 0.64 | 0.69 |
| 0.2 | 0.54 | 0.69 | 0 | 0.79 | 0.51 |
| 0.25 | 0.66 | 0.51 | 0 | 0.86 | 0.43 |
| **0.3** | **0.84** | **0.41** | 0 | **0.92** | 0.31 |
| 0.4 | 0.97 | 0.26 | 0 | 0.93 | 0.18 |
| 0.5 | 1.00 | 0.13 | 0 | 0.88 | 0.05 |

At 0.3, recall by height: 8 of 54 at 32–64 px, 25 of 46 at 64–128 px, 19 of 28 above. On pool frames, SAM3's wrong boxes fall on yellow forklifts or on nothing labelled.

**Stock yolo26s** (every COCO class, `20261201-205903-yolo.predict-2fd2`): of the 128 checked Transporters, it puts no box (score ≥ 0.25, IoU ≥ 0.5) on 94, and calls the rest `suitcase` (17), `skateboard` (15), `book` (1) or `person` (1).

**Cost:** SAM3 took about 0.2 s per frame without masks, peak 5.6 GiB.

## What this means

- **The teacher's labels will be fewer and noisier than M5's.** At 0.3 it finds two Transporters in five, against three forklifts in four at M5's 0.5. Students inherit that: the curve's ceiling is lower, but every method gets the same labels, so the comparison between methods stays fair.
- **The gate is per concept.** D-39's 0.5 was the knee for people and forklifts. For this prompt the knee is about 0.3, found on pool frames and confirmed on the test.
- **A concept a teacher can't name has to be described.** That is a finding for Rin's use, not only for this robot: a site's new concept may be something with no common name.
