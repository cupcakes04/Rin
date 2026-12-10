# M8 step 2: SAM3 holds a pointed person

**The question:** once a person is pointed at, how long does SAM3 stay on them on a robot's cameras, how often does it move to someone else, and what does a live feed (frames dropped) cost? ([M8.md, step 2](../../notes/milestones/M8.md#step-2-sam3-holds-a-pointed-person)). The footage and truth: [m8_jrdb](../m8_jrdb/README.md).

```mermaid
flowchart LR
    T["a target: a truth track,<br/>its point frame and box"] --> I["ImageSession:<br/>box → mask"]
    I --> S["StreamingTrackSession:<br/>every n-th frame from the point"]
    S --> R["sam3.stream run"]
    R --> SC["score.py: every frame,<br/>SAM3's box held between looks"]
    SC --> C["compare.py: per target,<br/>intervals over sequences"]
```

Scripts:
- [targets.py](targets.py): the target rule;
- [run.py](run.py): the GPU runs (`dev`, `pilot`, `test`);
- [score.py](score.py): scoring against the truth;
- [compare.py](compare.py): settings side by side, paired intervals;
- [render.py](render.py): clips for checking by eye.

Raw outputs are in `workspace/research/m8/`: score tables, `compare_dev.md` (compare.py's full output for the dev run), clips in `clips/`.

## The servant

`sam3.stream` ([docs/core.md](../../../docs/core.md)) on `sam3_engine` `746ffc6`'s `StreamingTrackSession` with `clean_masks` (Transformers' port of SAM 3, facebook/sam3 at `3c879f39`). At 752×480, holding one person, nothing else on the GPU:
- **0.133–0.137 s per frame** (median per run), about 7 frames a second;
- **3.9 GiB** peak while the image model turns the points into masks, **2.1 GiB** while tracking (the image model is unloaded first).

So on this GPU a live 15 fps feed can be processed every 3rd frame at best: one frame takes 2 frame intervals, so the next frame ready is about 3 frames on. Feeding less often than that is a choice.

## The target rule

A target is a truth track in one camera:
- **The point frame** is its first box that is hand-drawn, fully visible, not truncated, at least 60 px tall, and at least 2 px from every edge of the frame.
- It is followed to its last labelled frame in that camera, and it must be fully or mostly visible on at least 3 s of frames after the point.

Dev has 172 targets on cameras 0 and 2 (145 on camera 0, 27 on camera 2; **stlc-111 holds 91 of them**), test 532. The edge clause came from the pilot: JRDB marks a person cut off at the seam between two cameras as "fully visible", and SAM3, pointed at an 8–14 px sliver, sits on the sliver while JRDB's box is the whole person.

## The dev run (2e)

Every dev target, 9 sequences. Scored on every frame from the point on, as a live feed shows it: SAM3's box on a frame it was fed (the point frame first), the last fed box held in between. "On target" is on visible frames (fully or mostly visible); "per target" counts each pointed person once (the pick rule's number). The intervals resample whole sequences, 2,000 draws, the same draws for every run. Full output: `workspace/research/m8/compare_dev.md`.

> **Rescored 2026-12-10** after the outside audit ([2026-12-10, finding 2](../../audits/2026-12-10.md)): score.py had held nothing until SAM3's second look, so the first n − 1 frames of every target read "lost". Every number below is the fixed one; the pick did not change.

| Fed every n | Memory | s/frame | On target, per target [95%] | per frame | fed frames only | Other person while out of view [95%] | ≥ 1 s on another | Lost ≥ 1 s, came back |
|---|---|---|---|---|---|---|---|---|
| **3** | **present/1** | 0.136 | **0.909 [0.834, 0.940]** | 0.935 | 0.949 | **0.033 [0.021, 0.068]** | 9 of 172 | 22, 6 |
| 3 | recent/1 | 0.136 | 0.908 [0.849, 0.932] | 0.929 | 0.942 | 0.061 [0.044, 0.108] | 18 of 172 | 25, 8 |
| 5 | recent/1 | 0.136 | 0.875 [0.813, 0.900] | 0.905 | 0.947 | 0.062 [0.045, 0.117] | 12 of 172 | 30, 18 |
| 5 | present/1 | 0.136 | 0.859 [0.765, 0.898] | 0.894 | 0.930 | 0.054 [0.036, 0.111] | 6 of 172 | 35, 17 |
| 8 | present/1 | 0.137 | 0.774 [0.697, 0.817] | 0.832 | 0.922 | 0.043 [0.016, 0.082] | 6 of 172 | 46, 30 |
| 15 | present/1 | 0.135 | 0.587 [0.523, 0.664] | 0.698 | 0.888 | 0.106 [0.040, 0.141] | 16 of 172 | 80, 59 |
| 30 | present/1 | 0.133 | 0.366 [0.326, 0.476] | 0.537 | 0.769 | 0.197 [0.110, 0.226] | 79 of 172 | 166, 137 |

Paired against the pick (each minus it; the difference, then its interval), on target per target / other while out of view: every 3rd `recent`/1 −0.001 [−0.020, 0.040] / +0.028 [0.013, 0.058]; every 5th `recent`/1 −0.034 [−0.059, −0.017] / +0.029 [0.019, 0.060]; every 5th `present`/1 −0.050 [−0.090, −0.034] / +0.021 [0.006, 0.055].

On target by camera (per target) and by robot motion (per visible frame):

| Fed every n | Memory | Camera 0 [95%] | Camera 2 [95%] | Driving [95%] | Standing [95%] |
|---|---|---|---|---|---|
| **3** | **present/1** | 0.905 [0.811, 0.935] | 0.933 [0.849, 0.976] | 0.846 [0.773, 0.901] | 0.953 [0.839, 0.967] |
| 3 | recent/1 | 0.904 [0.815, 0.935] | 0.929 [0.884, 0.965] | 0.850 [0.700, 0.949] | 0.945 [0.863, 0.959] |
| 5 | recent/1 | 0.873 [0.790, 0.901] | 0.887 [0.848, 0.922] | 0.820 [0.789, 0.850] | 0.922 [0.836, 0.933] |
| 5 | present/1 | 0.850 [0.740, 0.890] | 0.903 [0.806, 0.962] | 0.708 [0.680, 0.793] | 0.932 [0.802, 0.946] |
| 8 | present/1 | 0.760 [0.674, 0.795] | 0.852 [0.737, 0.925] | 0.633 [0.591, 0.698] | 0.872 [0.764, 0.900] |
| 15 | present/1 | 0.557 [0.508, 0.618] | 0.744 [0.565, 0.863] | 0.554 [0.448, 0.603] | 0.727 [0.643, 0.815] |
| 30 | present/1 | 0.327 [0.294, 0.450] | 0.578 [0.373, 0.738] | 0.369 [0.276, 0.444] | 0.571 [0.484, 0.647] |

**Every frame** (a faster GPU's case), on the pilot sequences' 34 targets (forbes-cafe, memorial-court), against the pick on the same targets (`compare_pilot_every_frame.md`). Two sequences, so the intervals are thin.

| Fed every n | Memory | On target, per target [95%] | fed frames only | Other person while out of view [95%] | Against the pick: on target / other out of view |
|---|---|---|---|---|---|
| 3 | present/1 (the pick) | 0.869 [0.806, 0.931] | 0.897 | 0.047 [0.021, 0.097] | |
| 1 | recent/5 | 0.867 [0.747, 0.987] | 0.853 | 0.145 [0.108, 0.217] | −0.002 [−0.059, 0.055] / +0.098 [0.087, 0.120] |
| 1 | present/3 | 0.886 [0.807, 0.966] | 0.873 | 0.107 [0.019, 0.284] | +0.018 [0.001, 0.034] / +0.060 [−0.003, 0.186] |

Runs, as n / memory:
- 3 / present/1: `20261209-211054-sam3.stream-83e9` (**the pick**);
- 3 / recent/1: `20261209-203042-sam3.stream-21bb`;
- 5 / recent/1: `20261209-215026-sam3.stream-7ac6`;
- 5 / present/1: `20261209-221427-sam3.stream-4f01`;
- 8 / present/1: `20261209-232449-sam3.stream-ec8c`;
- 15 / present/1: `20261209-234017-sam3.stream-fc0a`;
- 30 / present/1: `20261209-234843-sam3.stream-ff0a`;
- every frame, pilot targets: recent/5 `20261209-223824-sam3.stream-8c62`, present/3 `20261209-230047-sam3.stream-3f7a`.

### What it says

- **The pick, by the rule set before looking: every 3rd frame, `present`/1.** All four live settings are within 0.05 of the lowest out-of-view share. On target per target it ties `recent`/1, and it follows a bystander half as often while the target is out of view. **Not a fail:** it is on another person on 1.9% of visible frames (the fail line is 10%), so SAM3 is a usable reference for step 3.
- **Between looks, the held box goes stale; at the looks, SAM3 is mostly right.** On the frames SAM3 is fed, on target stays 0.92–0.95 from every 3rd to every 8th frame, 0.89 at every 15th (one look a second) and 0.77 at every 30th. Counted on every frame, it falls to 0.77, 0.59 and 0.37, because people move while the box is held. For step 3 the fed-frame column is the one that matters: the edge tracker fills the frames between, and SAM3's box only has to be right when it looks.
- **Sparse looks also slip onto others while the target is out of view:** 0.11 at every 15th, 0.20 at every 30th, against 0.03 at the pick.
- **Driving costs about 0.11 at the pick** (0.846 against 0.953), more at sparser rates. Driving and sequence are tangled: stlc-111 (91 targets, indoors) never drives, and memorial-court and meyer-green almost always do. So this is "the driving sequences are harder", not a clean motion effect.
- **Camera 2 holds slightly better than camera 0** at every rate, but its 27 targets come from few sequences and every interval overlaps.
- **Every frame is no longer the worst case** (the pilot's lesson, below): with the engine's memory setting, `present`/3 at every frame is +0.018 on target over the pick, but follows someone else more while the target is out of view. On this GPU it can't run live anyway.

## What the pilot taught

The pilot (dev's forbes-cafe and memorial-court, before the audit) is replaced by the run above; its runs are deleted. What it found is kept here:
- **The tracker's memory decides whether a hidden person is found again.** It always remembers the pointed frame plus 6 more slots. Transformers' tracker fills those with the last 6 frames fed: fed every frame, that is 0.4 s, and a person hidden for about a second leaves only "absent" memories (target 60320 stayed tracked with an empty mask from frame 66 to its end at 248, while back in view). The user's engine gained `memory_frame_selection` and `memory_stride_frames` in response (`28a9208`).
- **`present` can keep memories of the wrong person:** it remembers frames where the tracker was confident, even about someone else. Target 160500 starts mostly hidden behind another person; at every 5th frame, `present` kept that person's memories and never came back. The engine documents this; the cure is an outside re-anchor (step 3).
- **The masks skipped SAM3's speck clean-up**, so about 7% of boxes stretched over a stray speck (the audit, 2026-12-09). The engine added `clean_masks` (`746ffc6`, output only). On the pilot's 34 targets at every 5th frame it left tracking identical (the same 1,601 frames with a mask), cut split masks from 6.4% to 4.8% and changed 7.4% of boxes.
- **The edge clause** in the target rule (above).

## Checking the scoring by eye

Clips in `workspace/research/m8/clips/`, rendered by [render.py](render.py): every frame at real speed, SAM3's box thick on a frame it looked at and thin while held. **The user's check (2026-12-09, on the dev run): pass, all three match the labels:**
- 160490 at every 3rd frame (the pick): slips onto a bystander (truth track 16030) when that person crosses in front at about 44 s, and comes back at about 55 s **while 16030 is still in view**: the pointed frame's memory, always kept, pulls it back once the target shows clearly. A mechanism, not a guarantee: 7 of the 23 targets lost ≥ 1 s at the pick come back.
- The same person at every frame (`present`/3): the same slip and return, plus a short stretch on someone else at 19 s while the target is badly blocked.
- 61740 at every 3rd frame: "lost" while badly blocked (about 9–14 s), then found again for the rest of the clip.

## The test run (2f), scored once

Test's 532 targets (17 sequences; 380 on camera 0, 152 on camera 2; the largest sequence, cubberly-auditorium, holds 88), at the pick and the three re-anchor rates, `present`/1. Scored by the same scripts, after the pick was fixed on dev; rescored once more after the audit's scoring fix (above), which changes no choice. Full output: `workspace/research/m8/compare_test.md`.

| Fed every n | s/frame | On target, per target [95%] | per frame | fed frames only | Other person while out of view [95%] | ≥ 1 s on another | Lost ≥ 1 s, came back |
|---|---|---|---|---|---|---|---|
| **3 (the pick)** | 0.136 | **0.897 [0.850, 0.933]** | 0.896 | 0.911 | **0.018 [0.009, 0.024]** | 22 of 532 | 84, 27 |
| 8 | 0.135 | 0.765 [0.696, 0.814] | 0.829 | 0.912 | 0.033 [0.022, 0.042] | 30 of 532 | 134, 76 |
| 15 | 0.135 | 0.598 [0.526, 0.667] | 0.732 | 0.905 | 0.078 [0.053, 0.103] | 41 of 532 | 200, 136 |
| 30 | 0.133 | 0.415 [0.332, 0.510] | 0.608 | 0.844 | 0.161 [0.103, 0.221] | 234 of 532 | 496, 411 |

| Fed every n | Camera 0 [95%] | Camera 2 [95%] | Driving [95%] | Standing [95%] |
|---|---|---|---|---|
| **3** | 0.901 [0.847, 0.943] | 0.887 [0.828, 0.933] | 0.829 [0.756, 0.900] | 0.914 [0.866, 0.948] |
| 8 | 0.765 [0.700, 0.810] | 0.763 [0.682, 0.841] | 0.652 [0.590, 0.718] | 0.876 [0.820, 0.911] |
| 15 | 0.584 [0.521, 0.647] | 0.633 [0.534, 0.741] | 0.469 [0.417, 0.535] | 0.802 [0.704, 0.862] |
| 30 | 0.387 [0.310, 0.479] | 0.486 [0.376, 0.621] | 0.300 [0.256, 0.356] | 0.689 [0.535, 0.787] |

Runs: every 3rd `20261210-000103-sam3.stream-cc86`, 8th `20261210-020401-sam3.stream-5618`, 15th `20261210-025023-sam3.stream-e439`, 30th `20261210-031524-sam3.stream-9d9c`.

**Verdict:**
- **The pick holds on test:** 0.897 on target per target against dev's 0.909, intervals overlapping; on a bystander while the target is out of view 0.018 (dev 0.033). **Not a fail:** on another person on 2.7% of visible frames (the line is 10%). SAM3 is step 3's reference.
- **SAM3's looks stay right when they are sparse:** on the frames it is fed, 0.91 from every 3rd to every 15th frame, 0.84 at every 30th. Counted on every frame with the box held, 0.77, 0.60, 0.42: the gap is the stale held box, which in step 3 the edge tracker replaces.
- **Driving costs about 0.09 at the pick** (0.829 against 0.914) and much more when looks are sparse (0.47 against 0.80 at every 15th). Test spreads driving over many sequences, so this is less tangled with one place than on dev: a moving camera makes the held box go stale faster.
- **The cameras don't differ** at the pick (0.901, 0.887).
