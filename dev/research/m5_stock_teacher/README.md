# M5 step 2: stock and teacher on forklifts

**The question:** is stock yolo26s really weak on forklifts (the gap D-17 needs), and is SAM3 good enough to teach them? The pass rule, set before looking: stock's forklift AP50 at most 0.3, SAM3's at least 0.6.

**Verdict, on the person-checked truth:** SAM3 passes easily (AP50 0.891; at score 0.5 its boxes are 96% right and find 73% of forklifts). Stock scores AP50 0.362, **above the 0.3 set before looking**, so the gap rule fails as written. Stock still finds only 17% of forklifts at score 0.25, all of them large (it calls them "truck"); its AP comes from ranking those few confident boxes first. The room between stock and teacher is 0.33 mAP50-95 (0.221 to 0.546), against the 0.03 students gained on people in M4. M5 went on anyway: the room is ten times M4's, and stock's recall is under a fifth (the agent's recommendation, noted by the user 2026-11-28).

## The frames and the truth

- **Footage:** the two larger test scenes (D-43), 2025 Warehouse_015 (13 cameras) and 2026 Warehouse_020 (16 cameras), ingested as `test` (`20261128-113252-core.ingest-0823`, `20261128-113420-core.ingest-274f`). All 29 MP4s passed ingest's frame-count check.
- **300 frames** drawn at random from them at 2 fps (D-30; `20261128-113621-curate.random-0390`): 124 from W015, 176 from W020.
- **The dataset's own boxes** (`20261128-113629-truth.smartspaces-fbeb`) failed the user's look at 20 frames: they are aligned in time and place where a forklift is visible (SAM3's confident boxes match them best at frame offset 0, mean IoU 0.83–0.85), but forklifts hidden behind other objects are boxed at full size. 9% of forklift boxes are at least half behind a nearer labelled object; shelving isn't labelled, so the rest can't be measured from the labels. So the truth is a person's check of all 300 frames (D-42), starting from the dataset's forklift boxes at least 32 px tall ([test_check_view.py](test_check_view.py)).
- **The checked truth** (`20261128-131825-human.annotate-2fc8`, nic): 294 `forklift` boxes around the visible part, 88 `unsure` (only context says forklift, or a 50/50 call), 97 frames with no box. Exported (`20261128-131834-export.coco-b9ed`) with `unsure` and boxes under 32 px as ignore regions. Of about 438 dataset boxes the check started from, about a third were deleted or demoted.
- **The labelling rules** (written before the check; `unsure` added on the user's question, 2026-11-28):
  - `forklift` when a person can tell it is one from its own pixels, boxed around the visible part;
  - `unsure` when only context says forklift, or for a 50/50 call. As applied: "without knowing what to look for, could I tell it's a forklift?" If not, `unsure`;
  - no box when nothing of it is visible;
  - anything under about 32 px tall is ignored.

Scripts: [run.py](run.py) (`cpu`, then `gpu`), [what_stock_calls_forklifts.py](what_stock_calls_forklifts.py).

## Results on the checked truth

| | AP50 | mAP50-95 | mAP75 | AP medium | AP large | AR100 |
|---|---|---|---|---|---|---|
| Stock yolo26s at 1280, its `truck` boxes scored as forklift (`20261128-114008-yolo.predict-bc3a`, eval `20261128-131834-evaluate.coco-7145`) | **0.362** | 0.221 | 0.226 | 0.11 | 0.30 | 0.37 |
| SAM3, prompt "forklift" (`20261128-114018-sam3.concept-ca31`, eval `20261128-131834-evaluate.coco-48e5`) | **0.891** | 0.546 | 0.532 | 0.49 | 0.59 | 0.69 |

Neither puts a box scoring at least 0.5 on a frame without forklifts. On the dataset's unchecked boxes the same predictions scored 0.247 and 0.648: most of SAM3's "misses" there were forklifts no one can see.

**Precision and recall** (a box is right when it matches a checked forklift at IoU ≥ 0.5, one box per forklift; recall of the 294 forklifts at least 32 px tall, by height: 4 at 32–64 px, 89 at 64–128 px, 201 above):

| | Score at least | Precision | Recall | 64–128 px | above 128 px |
|---|---|---|---|---|---|
| SAM3 | 0.3 | 0.79 | 0.85 | 65 of 89 | 183 of 201 |
| SAM3 | 0.5 | 0.96 | 0.73 | 54 of 89 | 161 of 201 |
| SAM3 | 0.7 | 0.99 | 0.52 | 28 of 89 | 125 of 201 |
| Stock `truck` | 0.25 | 0.94 | 0.17 | 0 of 89 | 49 of 201 |
| Stock `truck` | 0.5 | 1.00 | 0.07 | 0 of 89 | 22 of 201 |

**What stock calls a forklift** (every COCO class, `20261128-113642-yolo.predict-f757`), measured against the dataset's boxes before the check: its best overlapping box is nothing for 87%, `truck` for 10%, `car` for 3%.

**Cost:** SAM3 took 0.23 s per frame without masks (69 s for 300), peak 5.6 GiB.

## What this means

- **The teacher is good, and its gate is a dial:** at 0.5 it is nearly always right and finds three forklifts in four; at 0.3 it finds 85% at precision 0.79. Its misses are the medium-sized, far forklifts. Students inherit that boundary; what lies beyond it is where a person's labels would add something (round 2, M6).
- **Stock is weak on forklifts but not blind:** a big, clear forklift often gets a confident "truck" box. Its AP50 sits just above the threshold because AP rewards a few confident right boxes; its recall at any usable score is under a fifth.
- **The dataset's own boxes are not training labels as they stand:** they would teach a student to box hidden forklifts. So M5 has no arm trained on them (the user, 2026-11-29).
