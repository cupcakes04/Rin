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

Every dev target, 9 sequences. Scored on every frame from the point on, as a live feed shows it: SAM3's box on a frame it was fed, the last fed box held in between. "On target" is on visible frames (fully or mostly visible); "per target" counts each pointed person once (the pick rule's number). The intervals resample whole sequences, 2,000 draws, the same draws for every run.

| Fed every n | Memory | s/frame | On target, per target [95%] | per frame | fed frames only | Other person while out of view [95%] | ≥ 1 s on another | Lost ≥ 1 s, came back |
|---|---|---|---|---|---|---|---|---|
| **3** | **present/1** | 0.136 | **0.893 [0.816, 0.923]** | 0.927 | 0.949 | **0.033 [0.021, 0.068]** | 9 of 172 | 23, 7 |
| 3 | recent/1 | 0.136 | 0.892 [0.832, 0.914] | 0.920 | 0.942 | 0.061 [0.044, 0.108] | 18 of 172 | 26, 9 |
| 5 | recent/1 | 0.136 | 0.845 [0.781, 0.869] | 0.889 | 0.947 | 0.062 [0.045, 0.117] | 12 of 172 | 30, 18 |
| 5 | present/1 | 0.136 | 0.829 [0.733, 0.868] | 0.878 | 0.930 | 0.054 [0.036, 0.111] | 6 of 172 | 35, 17 |
| 8 | present/1 | 0.137 | 0.728 [0.649, 0.770] | 0.807 | 0.922 | 0.043 [0.016, 0.082] | 6 of 172 | 47, 31 |
| 15 | present/1 | 0.135 | 0.522 [0.452, 0.585] | 0.663 | 0.888 | 0.106 [0.040, 0.141] | 16 of 172 | 83, 62 |
| 30 | present/1 | 0.133 | 0.287 [0.250, 0.367] | 0.492 | 0.769 | 0.197 [0.110, 0.226] | 71 of 172 | 172, 150 |

Paired against the pick (each minus it), on target per target / other while out of view: every 3rd `recent`/1 +0.001 [−0.020, 0.040] / +0.029 [0.013, 0.058]; every 5th `recent`/1 −0.049 [−0.071, −0.030] / +0.033 [0.019, 0.060]; every 5th `present`/1 −0.067 [−0.103, −0.048] / +0.024 [0.006, 0.055].

On target by camera (per target) and by robot motion (per visible frame):

| Fed every n | Memory | Camera 0 [95%] | Camera 2 [95%] | Driving [95%] | Standing [95%] |
|---|---|---|---|---|---|
| **3** | **present/1** | 0.888 [0.794, 0.918] | 0.917 [0.828, 0.963] | 0.836 [0.757, 0.890] | 0.945 [0.826, 0.959] |
| 3 | recent/1 | 0.888 [0.800, 0.917] | 0.913 [0.866, 0.953] | 0.840 [0.692, 0.923] | 0.936 [0.851, 0.951] |
| 5 | recent/1 | 0.843 [0.760, 0.870] | 0.857 [0.811, 0.898] | 0.805 [0.775, 0.824] | 0.906 [0.813, 0.917] |
| 5 | present/1 | 0.820 [0.711, 0.858] | 0.873 [0.768, 0.937] | 0.693 [0.665, 0.764] | 0.915 [0.779, 0.930] |
| 8 | present/1 | 0.714 [0.633, 0.749] | 0.802 [0.674, 0.880] | 0.611 [0.573, 0.667] | 0.847 [0.729, 0.866] |
| 15 | present/1 | 0.497 [0.446, 0.554] | 0.656 [0.463, 0.792] | 0.523 [0.390, 0.573] | 0.691 [0.587, 0.756] |
| 30 | present/1 | 0.255 [0.225, 0.369] | 0.459 [0.255, 0.657] | 0.328 [0.196, 0.402] | 0.525 [0.409, 0.561] |

**Every frame** (a faster GPU's case), on the pilot sequences' 34 targets (forbes-cafe, memorial-court), against the pick on the same targets. Two sequences, so the intervals are thin.

| Fed every n | Memory | On target, per target [95%] | fed frames only | Other person while out of view [95%] | Paired against the pick: on target / other out of view |
|---|---|---|---|---|---|
| 3 | present/1 (the pick) | 0.853 [0.792, 0.914] | 0.897 | 0.047 [0.021, 0.097] | |
| 1 | recent/5 | 0.867 [0.747, 0.987] | 0.853 | 0.145 [0.108, 0.217] | +0.015 [−0.045, 0.073] / +0.101 [0.087, 0.120] |
| 1 | present/3 | 0.886 [0.807, 0.966] | 0.873 | 0.107 [0.019, 0.284] | +0.033 [0.015, 0.052] / +0.077 [−0.003, 0.186] |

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
- **Between looks, the held box goes stale; at the looks, SAM3 is mostly right.** On the frames SAM3 is fed, on target stays 0.92–0.95 from every 3rd to every 8th frame, 0.89 at every 15th (one look a second) and 0.77 at every 30th. Counted on every frame, it falls to 0.73, 0.52 and 0.29, because people move while the box is held. For step 3 the fed-frame column is the one that matters: the edge tracker fills the frames between, and SAM3's box only has to be right when it looks. "Lost ≥ 1 s" at every 30th is all 172 targets for the same reason: a box held for 2 s.
- **Sparse looks also slip onto others while the target is out of view:** 0.11 at every 15th, 0.20 at every 30th, against 0.03 at the pick.
- **Driving costs about 0.11 at the pick** (0.836 against 0.945), more at sparser rates. Driving and sequence are tangled: stlc-111 (91 targets, indoors) never drives, and memorial-court and meyer-green almost always do. So this is "the driving sequences are harder", not a clean motion effect.
- **Camera 2 holds slightly better than camera 0** at every rate, but its 27 targets come from few sequences and every interval overlaps.
- **Every frame is no longer the worst case** (the pilot's lesson, below): with the engine's memory setting, `present`/3 at every frame is +0.033 on target over the pick, but follows someone else more while the target is out of view. On this GPU it can't run live anyway.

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

Test's 532 targets (17 sequences; 380 on camera 0, 152 on camera 2; the largest sequence, cubberly-auditorium, holds 88), at the pick and the three re-anchor rates, `present`/1. Scored once, by the same scripts, after the pick was fixed on dev. Full output: `workspace/research/m8/compare_test.md`.

| Fed every n | s/frame | On target, per target [95%] | per frame | fed frames only | Other person while out of view [95%] | ≥ 1 s on another | Lost ≥ 1 s, came back |
|---|---|---|---|---|---|---|---|
| **3 (the pick)** | 0.136 | **0.879 [0.832, 0.914]** | 0.887 | 0.911 | **0.018 [0.009, 0.024]** | 22 of 532 | 84, 27 |
| 8 | 0.135 | 0.715 [0.653, 0.764] | 0.803 | 0.912 | 0.033 [0.022, 0.042] | 30 of 532 | 134, 76 |
| 15 | 0.135 | 0.530 [0.462, 0.599] | 0.694 | 0.905 | 0.077 [0.051, 0.102] | 37 of 532 | 203, 142 |
| 30 | 0.133 | 0.327 [0.249, 0.417] | 0.553 | 0.844 | 0.144 [0.087, 0.206] | 191 of 532 | 532, 472 |

| Fed every n | Camera 0 [95%] | Camera 2 [95%] | Driving [95%] | Standing [95%] |
|---|---|---|---|---|
| **3** | 0.883 [0.830, 0.922] | 0.872 [0.814, 0.917] | 0.816 [0.743, 0.886] | 0.906 [0.857, 0.941] |
| 8 | 0.712 [0.651, 0.756] | 0.725 [0.647, 0.802] | 0.621 [0.561, 0.680] | 0.851 [0.788, 0.891] |
| 15 | 0.510 [0.449, 0.574] | 0.579 [0.485, 0.682] | 0.426 [0.379, 0.480] | 0.765 [0.659, 0.831] |
| 30 | 0.292 [0.221, 0.379] | 0.415 [0.317, 0.538] | 0.246 [0.209, 0.291] | 0.634 [0.474, 0.736] |

Runs: every 3rd `20261210-000103-sam3.stream-cc86`, 8th `20261210-020401-sam3.stream-5618`, 15th `20261210-025023-sam3.stream-e439`, 30th `20261210-031524-sam3.stream-9d9c`.

**Verdict:**
- **The pick holds on test:** 0.879 on target per target against dev's 0.893, intervals overlapping; on a bystander while the target is out of view 0.018 (dev 0.033). **Not a fail:** on another person on 2.7% of visible frames (the line is 10%). SAM3 is step 3's reference.
- **SAM3's looks stay right when they are sparse:** on the frames it is fed, 0.91 from every 3rd to every 15th frame, 0.84 at every 30th. Counted on every frame with the box held, 0.72, 0.53, 0.33: the gap is the stale held box, which in step 3 the edge tracker replaces.
- **Driving costs about 0.09 at the pick** (0.816 against 0.906) and much more when looks are sparse (0.43 against 0.77 at every 15th). Test spreads driving over many sequences, so this is less tangled with one place than on dev: a moving camera makes the held box go stale faster.
- **The cameras don't differ** at the pick (0.883, 0.872).
- The weakest sequence is clark-center-2019-02-28_1 (49 targets, 0.712 on target, driving 89% of the time).
