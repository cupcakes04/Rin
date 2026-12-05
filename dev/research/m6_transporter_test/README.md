# M6 step 1: the Transporter test set

**The question:** a person-checked test set for the Transporter (D-45), the low yellow robot that lifts carts, on the forklift test scene 2025 W015 (D-43). **Pass:** at least 300 frames checked in rank order (400 if the check runs fast), the boxes counted, with how many of the dataset's were deleted or demoted. **Fail:** the dataset's boxes are wrong in a way the check can't fix frame by frame.

**Verdict: passes** (2026-12-01). The person checked all 600 frames. The checked truth is `20261201-204720-human.annotate-116a` (nic), as COCO `20261201-204720-export.coco-ed09`, with `unsure` as ignore regions. It holds **128 `transporter` boxes and 8 `unsure`, and 464 frames with neither**. Of the dataset's 142 boxes the check started from, 128 were kept as they were, 8 set to `unsure` and 6 deleted. None was resized and none added. The `maybe_hidden` marks were a hint, not verified themselves: the person judged the boxes, not the marks. Compared afterwards, 12 of the 14 changed boxes were on frames the hint flagged, and 42 of the 54 flagged boxes were kept, so the hint marks where to look, not what to change. So the dataset's Transporter boxes are nearly right as they stand, unlike its forklift boxes in M5, a third of which changed. A low robot hidden behind a person or a pallet is mostly hidden whole. Backed up with `dev/scripts/backup_human_runs.sh`.

## The frames and the start

- **Footage:** W015's 13 cameras at 2 fps (M5's sample `20261128-113621-core.sample-fd8d`). One Transporter moves through the scene, in 25% of camera-frames at ≥ 32 px. It doesn't replay any pool route (within 1 m of a pool Transporter at the same moment 0–14% of the time), and no test camera is a pool camera.
- **The draw:** 600 frames at random, ranked in draw order (`20261201-191208-curate.random-6cae`, seed 0). The check goes in rank order and may stop part-way: the first k frames are a random sample of k (D-28). The filing refuses a checked set that isn't the first k.
- **The start (D-42):** the dataset's Transporter boxes at least 32 px tall (`20261201-191214-truth.smartspaces-2e26`): 142 in the 600 frames, one per frame where present; 73 in the first 300, 91 in the first 400. Median 68 px tall, 78 at least 64 px.
- **Marks:** 54 boxes at least half behind a nearer labelled object (from the 3D locations), their frames tagged `maybe_hidden`. Shelving isn't labelled, so a box hidden behind it isn't marked. No SAM3 layer: the `unsure` boundary mustn't lean on the teacher.
- **Negatives elsewhere:** M5's 176 W020 frames, unchecked for this: W020's labels hold no Transporter, so any box there is a false alarm (D-45).

## The labelling rules

As for forklifts ([m5_stock_teacher](../m5_stock_teacher/README.md#the-frames-and-the-truth)):
- `transporter` when a person can tell it is one from its own pixels, boxed around the visible part;
- `unsure` when only context says Transporter, or for a 50/50 call ("without knowing what to look for, could I tell?");
- no box when nothing of it is visible;
- anything under about 32 px tall is ignored (scored as an ignore region).

## How to check

1. In a terminal: `uv run --project src/rin/viewer fiftyone app launch m6_transporter_check`. Frames are in rank order; keep that sort.
2. On each frame, field `checked` starts with the dataset's Transporter boxes. Apply the rules above: delete a box with nothing visible, shrink it to the visible part, set it to `unsure`, or add one the dataset missed. `marks_maybe_hidden` (with the frame tag `maybe_hidden`) points at boxes the 3D labels say are at least half behind something nearer.
3. Tag every finished frame `done`, including frames with no box. Done frames must be the first k in order with no gaps: `check.py file` refuses gaps, and names the missing ranks.
4. Stop after at least 300 frames, or 400 if it goes fast. **Pass:** the agent's `file` run reports the frames, boxes per class and empty frames. **Fail:** the boxes are off in time or place in a way you can't fix frame by frame: stop and say so.

Script: [check.py](check.py) (`view`, then the person's check, then `file`).
