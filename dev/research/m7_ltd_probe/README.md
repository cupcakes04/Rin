# M7 step 1: the LTD probe

**The question:** does SAM3 see people in LTD's thermal footage at all, and how does stock yolo26s do (D-52)? It is asked before the 19.2 GB download. **Pass:** SAM3 finds most of the people a label marks, clearly more than stock does, across months and day and night. **Fail:** SAM3 is no better than stock, or blind at night or in summer. That would itself be a finding: a domain where the teacher fails.

**Verdict: passes** (2026-12-05, the agent's numbers and look; the user's look agrees: "it works, pass", noting that not every labelled person has a SAM3 box, which are SAM3's misses below). SAM3 sees people in thermal. It is ahead of stock in every month, and stock's gap is real. LTD stays M7's footage.

## Setup

- **Frames:** LTD's annotated test frames, the only part fetchable without a Kaggle token: 100 each from January 2021, April 2021 and August 2020. Each is 384×288, 8-bit thermal, one per clip, from clips around the clock. The list is [files_testing.txt](files_testing.txt).
- **Truth:** the dataset's pedestrian boxes (labelImg, YOLO format), filed unchecked as `research.m7_ltd_truth`, per D-42. Unchecked means a box SAM3 draws on a person the labels skipped counts against it, so precision here is a lower bound. People are tiny: median 20 px tall (p10 12 px, p90 44 px).

  | Month | Frames | People | Empty frames |
  |---|---|---|---|
  | January | 100 | 306 | 40 |
  | April | 100 | 283 | 45 |
  | August | 100 | 490 | 18 |
- **Models:** stock yolo26s, person only, at `imgsz` 640 and 1280; SAM3 prompted "person" (floor 0.1, no masks). Also SAM3 "car" and "bicycle", only for the look, since LTD labels pedestrians only.
- **Script:** [probe.py](probe.py) (`download`, `cpu`, `gpu`); the look: [look.py](look.py). GPU time: under 5 minutes in all.

## Results

**COCO scores against LTD's labels** (AP_s: people under 32×32 px, most of them):

| Model | Month | AP50 | mAP50-95 | AP_s | AR100 | Boxes ≥ 0.5 per empty frame |
|---|---|---|---|---|---|---|
| SAM3 "person" | Jan | **0.841** | 0.489 | 0.465 | 0.578 | 0.20 |
| | Apr | **0.768** | 0.389 | 0.360 | 0.490 | 0.00 |
| | Aug | **0.703** | 0.358 | 0.340 | 0.486 | 0.11 |
| stock @ 640 | Jan | 0.681 | 0.392 | 0.363 | 0.509 | 0.00 |
| | Apr | 0.529 | 0.261 | 0.231 | 0.377 | 0.00 |
| | Aug | 0.475 | 0.232 | 0.222 | 0.359 | 0.00 |
| stock @ 1280 | Jan | 0.508 | 0.273 | 0.250 | 0.443 | 0.00 |
| | Apr | 0.342 | 0.174 | 0.151 | 0.304 | 0.00 |
| | Aug | 0.352 | 0.176 | 0.163 | 0.312 | 0.00 |

**By time of day** (matched at IoU 0.5; SAM3 at ≥ 0.5, stock at 640 and ≥ 0.25; the hour is the clip's start):

| Month | Part | Frames | People | SAM3 recall · precision | Stock recall · precision |
|---|---|---|---|---|---|
| Jan | day 09–17 | 30 | 240 | 0.87 · 0.70 | 0.48 · 0.95 |
| Jan | dawn, dusk | 16 | 38 | 0.87 · 0.73 | 0.42 · 1.00 |
| Jan | night 21–06 | 54 | 28 | 0.39 · 0.55 | 0.29 · 0.89 |
| Apr | day | 26 | 210 | 0.62 · 0.84 | 0.20 · 0.93 |
| Apr | dawn, dusk | 11 | 35 | 0.86 · 0.79 | 0.43 · 1.00 |
| Apr | night | 63 | 38 | 0.82 · 0.65 | 0.39 · 1.00 |
| Aug | day | 29 | 171 | 0.65 · 0.77 | 0.27 · 0.78 |
| Aug | dawn, dusk | 28 | 182 | 0.54 · 0.89 | 0.26 · 0.94 |
| Aug | night | 43 | 137 | 0.52 · 0.75 | 0.24 · 0.89 |

SAM3's boxes ≥ 0.5 for the look: car 26, 27 and 120 (January, April, August), bicycle 3, 3 and 4.

**The look** (the agent, 2026-12-05). The sheets are `workspace/m7_ltd_probe_look/{jan,apr,aug}.jpg`: per month, the 3 frames where SAM3 draws the most boxes the labels lack, and the 3 where it misses the most labelled people.
- **Most of SAM3's "extra" boxes are people the labels skipped:** distant groups at the far end of the quay, and two people close to the camera on an August night. So its precision above is a lower bound.
- **SAM3's real misses are the tiniest people,** about 10 px tall and far away. They are worst in summer and in fog (a January night at 23:55: three labelled people, nothing from SAM3), where a body is barely warmer than the ground.
- **A few doubtful SAM3 boxes:** two thin shapes beside the mast on a January afternoon that may be the mast's shadow or reflection.
- **Cars:** SAM3 boxes parked and moving cars well; on a crowded August night it sometimes puts two boxes on one car.

## What it shows

- **The teacher works in thermal, so the domain gives the student a gap.** SAM3 leads stock by +0.16 to +0.24 AP50 in every month. Stock is precise but finds 20–48% of people. That makes "a COCO class in a domain stock wasn't trained on" (D-17) a real concept for the curve, like the forklift but on real footage.
- **The drift is visible on one camera.** Both models fall from January to August, because summer narrows the gap between body and background temperature. A pool, val and test split by days must therefore span the seasons, or the test measures a season.
- **Upscaling hurts stock:** 1280 scores below 640 at every month on 384-wide frames. Students at D-40's 1280 may need their own check on these small frames.
- **Limits:**
  - the truth is unchecked, so precision is a lower bound and recall depends on what the labellers saw;
  - one frame per clip, 100 per month;
  - SAM3's car and bicycle boxes are only looked at, not scored.

## Next

The full footage was downloaded on 2026-12-06 ([heavy_data](../../notes/heavy_data.md#ltd-thermal-m7)); M7 continues in [milestones/M7.md](../../notes/milestones/M7.md).
