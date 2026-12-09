# M8 step 2: SAM3 holds a pointed person

**The question:** once a person is pointed at, how long does SAM3 stay on them on a robot's cameras, how often does it move to someone else, and what does a live feed (frames dropped) cost? ([M8.md, step 2](../../notes/milestones/M8.md#step-2-sam3-holds-a-pointed-person)). The footage and truth: [m8_jrdb](../m8_jrdb/README.md).

```mermaid
flowchart LR
    T["a target: a truth track,<br/>its point frame and box"] --> I["ImageSession:<br/>box → mask"]
    I --> S["StreamingTrackSession:<br/>every n-th frame from the point"]
    S --> R["sam3.stream run"]
    R --> SC["score.py: on target ·<br/>other person · lost"]
```

Scripts:
- [targets.py](targets.py): the target rule;
- [run.py](run.py): the GPU runs;
- [score.py](score.py): scoring against the truth;
- [compare.py](compare.py): feed rates side by side;
- [render.py](render.py): clips for checking by eye.

Raw outputs are in `workspace/research/m8/`: score tables, and clips in `clips/`.

## The servant

`sam3.stream` ([docs/core.md](../../../docs/core.md)), on `sam3_engine`'s `StreamingTrackSession` (Transformers' port of SAM 3, facebook/sam3 at `3c879f39`, already in the Hugging Face cache). It measures, at 752×480 holding one person, with nothing else on the GPU:
- **0.135–0.141 s per frame** (median over each run), about 7 frames a second;
- **5.5 GiB** peak, both models loaded (the image model for the point, the streaming model for tracking);
- about 90 s to load the models per job.

So on this GPU a live 15 fps feed can be processed every 3rd frame at best: one frame takes 2.1 frame intervals, so the next frame ready is about 3 frames on. Feeding less often than that is a choice.

## The target rule, fixed in the pilot

A target is a truth track in one camera:
- **The point frame** is its first box that is hand-drawn, fully visible, at least 60 px tall, and at least 2 px from the left and right edges.
- It is followed to its last labelled frame in that camera, and it must be visible on at least 3 s of frames after the point.

**The edge clause came from the pilot.** JRDB marks a person cut off at the seam between two cameras as "fully visible". 17 of the pilot's first 47 targets were pointed at such boxes, some of them 8–14 px wide (target 61752: SAM3 sat on the sliver, and the IoU against JRDB's box stayed under 0.3, so every frame read "lost"). With the clause, those targets point later, at the first clean box, or drop out: the pilot has 36 targets. Runs made before the clause are scored only on the 30 targets whose point didn't move.

## The pilot: the feed rate

Dev's forbes-cafe (indoor, robot mixed) and memorial-court (outdoor, driving), cameras 0 and 2. On the 30 targets every run shares, visible frames only (the target fully or mostly visible). The 95% intervals resample targets: with two sequences there are too few to resample sequences, so these are narrower than the full run's will be.

| Fed every n frames | s/frame | Visible frames | On target [95%] | Other person | Lost | On target, driving / standing | ≥ 1 s on another person |
|---|---|---|---|---|---|---|---|
| 1 | 0.135 | 6,861 | 0.728 [0.592, 0.887] | 0.061 | 0.211 | 0.712 / 0.777 | 8 of 30 |
| 2 | 0.136 | 3,425 | 0.847 [0.736, 0.952] | 0.027 | 0.126 | 0.846 / 0.848 | 5 of 30 |
| 3 | 0.141 | 2,278 | 0.873 [0.745, 0.959] | 0.020 | 0.108 | 0.878 / 0.855 | 4 of 30 |
| **5** | 0.137 | 1,361 | **0.924 [0.835, 0.980]** | 0.015 | 0.062 | 0.930 / 0.905 | 4 of 30 |
| 8 | 0.135 | 842 | 0.900 [0.801, 0.983] | 0.026 | 0.074 | 0.897 / 0.912 | 3 of 30 |

Runs:
- every 1: `20261209-150751-sam3.stream-fde2`;
- every 2: `20261209-153931-sam3.stream-533a`;
- every 3: `20261209-145558-sam3.stream-0269`;
- every 5: `20261209-155406-sam3.stream-efc8`;
- every 8: `20261209-155920-sam3.stream-9940`;
- the smoke test: `20261209-145340-sam3.stream-751b`.

**Feeding every frame is the worst, not the best case.** The tracker remembers the pointed frame plus the last 6 frames fed (`num_maskmem = 7`; Transformers' port has no memory stride: "we only support stride = 1", `modeling_sam3_tracker_video.py:2297`). Fed every frame at 15 fps, that is 0.4 s of memory, so a person hidden for about a second leaves only "absent" memories behind, and SAM3 doesn't find them again.
- **The diagnostic:** target 60320, rerun at every frame, recording the session's state each frame. The object stays in `tracked_obj_ids` throughout, but its mask is empty from frame 66 to the end (frame 248), while the person is back in view. So it is not eviction, it is memory.
- **What the sweep shows:** fed every 5th frame (about 2 s of memory), SAM3 holds the target best. At every 8th frame, people move further between frames and it starts to slip. Of the first 47 targets, 7 scored more than 0.1 lower on target at every frame than at every 3rd, and none scored more than 0.1 higher.
- **What a fix looks like:** a memory stride in the engine, which outputs every frame but remembers every k-th. It is requested from the user (state.md, "Waiting on the user"); Rin doesn't patch the engine meanwhile.

**Driving barely matters here:** on target is within 0.03 between seconds the robot drives and seconds it stands, at every n except 1. Occlusion and memory, not camera motion, decide the losses.

## The pilot, again: the engine's memory setting

`sam3_engine` `28a9208` made which past frames the tracker remembers a setting: `memory_frame_selection` is `"recent"` (the last frames fed, Transformers' tracker) or `"present"` (the latest frames where the target was seen, Meta SAM 3's default), and `memory_stride_frames` remembers every r-th frame fed. Rerun on the current rule's 36 dev targets (the earlier `recent`/1 runs at 5 and 8 already had them). The intervals resample targets.

| Fed every n | Memory | s/frame | Visible frames | On target [95%] | Other person | Lost | On target, driving / standing | ≥ 1 s on another |
|---|---|---|---|---|---|---|---|---|
| 1 | recent/1 | 0.135 | 7,530 | 0.750 [0.609, 0.890] | 0.057 | 0.193 | 0.720 / 0.823 | 9 of 36 |
| 1 | present/1 | 0.136 | 7,530 | 0.824 [0.698, 0.940] | 0.036 | 0.140 | 0.811 / 0.856 | 6 of 36 |
| 1 | present/3 | 0.136 | 7,530 | 0.868 [0.782, 0.943] | 0.045 | 0.088 | 0.868 / 0.867 | 4 of 36 |
| 3 | recent/1 | 0.135 | 2,499 | 0.882 [0.776, 0.959] | 0.018 | 0.100 | 0.881 / 0.882 | 4 of 36 |
| 3 | present/1 | 0.136 | 2,499 | 0.897 [0.813, 0.967] | 0.025 | 0.078 | 0.897 / 0.899 | 2 of 36 |
| **5** | **recent/1** | 0.137 | 1,492 | **0.924 [0.850, 0.977]** | 0.013 | 0.062 | 0.929 / 0.911 | 4 of 36 |
| 5 | present/1 | 0.136 | 1,492 | 0.818 [0.666, 0.943] | 0.035 | 0.147 | 0.791 / 0.883 | 3 of 36 |
| 8 | recent/1 | 0.135 | 923 | 0.904 [0.817, 0.975] | 0.024 | 0.073 | 0.899 / 0.914 | 3 of 36 |

Runs, as n / memory:
- 1 / recent/1: `20261209-173308-sam3.stream-7be3`;
- 1 / present/1: `20261209-163344-sam3.stream-ec31`;
- 1 / present/3: `20261209-171004-sam3.stream-36ee`;
- 3 / recent/1: `20261209-175604-sam3.stream-04d4`;
- 3 / present/1: `20261209-165711-sam3.stream-7bca`;
- 5 / recent/1: `20261209-155406-sam3.stream-efc8`;
- 5 / present/1: `20261209-170509-sam3.stream-3166`;
- 8 / recent/1: `20261209-155920-sam3.stream-9940`.

Time per frame is the same under every setting.

**What it says:**
- **Fed every frame, "present" fixes most of the memory loss:** on target 0.750 → 0.824, and 0.868 with stride 3. Unlike in the engine's own tests, the stride added to "present" here.
- **At the live rates (every 3rd frame or sparser), the setting matters less than the intervals can resolve.** The top four (0.882–0.924) overlap.
- **"present" has a failure of its own:** it remembers frames where the tracker was confident, even when it was confident about the wrong person. Target 160500 is mostly hidden behind another person for its first 7 s, and every setting slips onto that person. When the target reappears at about 8 s, the others come back to it; "present" at every 5th frame keeps the wrong memories and never does (on target 0.000 against 0.930 under "recent"). Fed sparsely, a wrong memory stays among the latest "present" ones for longer. Five targets drop by more than 0.1 from "recent" to "present" at every 5th frame; none gain that much.

**The setting for 2e**, by the rule set before looking (the highest on-target share on dev, at a feed this GPU keeps up with: every 3rd frame or sparser): **every 5th frame, memory `recent`/1**. The margin over the next ones is inside the intervals, so the choice is recorded as weak. 2e also runs every frame with `present`/3, the best every-frame setting, on a sample of 100 targets, for a faster GPU.

## Checking the scoring by eye

Clips in `workspace/research/m8/clips/`, rendered by [render.py](render.py). **The user's check (2026-12-09): pass, all three clips match the labels:**
- 160490 at every 3rd frame: held through occlusions.
- The same person at every frame: tracked well until someone walked past them, then lost for good. The bar says so.
- 61740 at every 3rd frame: on another person from 12.6 s. The user notes the person there is hard to tell apart even for a human.

## Next: the full run (2e), after the outside audit

Test's 609 targets on cameras 0 and 2 (429 on camera 0, the forward one), 166,058 frames from point to stop:
- **every 5th frame, `recent`/1** (the setting above): about 1.3 h;
- **every frame, `present`/3, on 100 targets drawn at random**: about 1 h.

Both estimates are from 0.137 s per frame. The 10% "other person" fail rule (M8.md) is read on the first.
