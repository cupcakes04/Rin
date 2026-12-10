# M8 step 3: the edge pair takes over

**The question:** once a person is pointed at, can a cheap detector with a tracker hold them, with SAM3 looking only now and then to put the id back on the right person? How few SAM3 looks are enough? ([M8.md, step 3](../../notes/milestones/M8.md#step-3-the-edge-pair-takes-over)). SAM3 alone, the reference: [m8_sam3](../m8_sam3/README.md).

```mermaid
flowchart LR
    P["pointed box<br/>(one frame)"] --> H["hand-off: the edge track<br/>that overlaps it (wait ≤ 1 s<br/>for the track to be confirmed)"]
    D["yolo26s, every frame"] --> T["ByteTrack"] --> H
    H --> F["every frame: the id's<br/>track box, or none"]
    S["SAM3, every n-th frame<br/>(its own session)"] -->|"a box: the edge track<br/>matching it takes the id"| F
    S -->|"no box: the id lets go<br/>until a look puts it back"| F
    F --> SC["score.py, as SAM3 alone"]
```

Scripts:
- [run.py](run.py): the detectors and trackers (GPU);
- [handoff.py](handoff.py): the hand-off, re-anchoring, letting go and the followers, on stored runs (CPU);
- [tune.py](tune.py): ByteTrack's grid on dev, and dev's pick on test;
- [ceiling.py](ceiling.py): how often the target has a box at all, and a tracked one;
- [embed.py](embed.py), [separation.py](separation.py): ReID fingerprints of the tracked boxes, and how well they tell people apart;
- scoring: [m8_sam3/score.py](../m8_sam3/score.py) and [compare.py](../m8_sam3/compare.py), the same rules as SAM3 alone.

Raw outputs: `workspace/research/m8/compare_*.md` (compare.py's full tables), logs in `workspace/research/m8/logs/`, every run id in `workspace/research/m8/runs.json`.

> **Revised 2026-12-10 after the outside audit** ([2026-12-10](../../audits/2026-12-10.md)): the hand-off now lets go when SAM3 looks and has no box (it used to keep the id on whatever track it had, often a bystander); SAM3's reference rose with score.py's fix; the followers were rerun with their bugs fixed; the pass line reads as agreed (once a second or less). The tables below are the revised ones.

## The setup

- **Detectors:** stock yolo26n and yolo26s, person only, conf 0.1, at 768 (the 752 px frames at full size).
- **Trackers:** `boxmot.track`. ByteTrack with camera-motion compensation, and BotSort (appearance, ReID on the GPU); memory at BoxMOT's default steps at the 30 fps it was tuned on (1.0 s, 1.33 s).
- **The hand-off:** the edge track whose box best overlaps the pointed box (IoU ≥ 0.3). A new track gets its id on its second hit, and points are often a person's first clean frame, so the hand-off waits up to 1 s for the track; frames before it are lost.
- **Re-anchoring:** at each SAM3 look (the step-2 sessions fed every 3rd, 8th, 15th, 30th frame), the edge track matching SAM3's box (IoU ≥ 0.3) takes the id.
- **Letting go:** at a look where SAM3 has no box, the id lets go and shows nothing until a look puts it back.
- **Scored** on every frame by score.py, as SAM3 alone was: per target on visible frames, and on another person while the target is out of view.

## Dev: the pair, the limit, the tuning

On target per target, dev's 172 targets, before letting go (it came after; the pair and the tuning were picked without it). SAM3 alone at the live rate: 0.909.

| pair (stock) | never | SAM3 every 3rd | 8th (0.5 s) | 15th (1 s) | 30th (2 s) |
|---|---|---|---|---|---|
| yolo26n + ByteTrack | 0.486 | 0.721 | 0.700 | 0.673 | 0.594 |
| yolo26n + BotSort | 0.468 | 0.651 | 0.637 | 0.613 | 0.557 |
| **yolo26s + ByteTrack** | 0.569 | **0.800** | **0.774** | **0.744** | 0.668 |
| yolo26s + BotSort | 0.552 | 0.762 | 0.738 | 0.715 | 0.645 |

**The pick: yolo26s + ByteTrack**, the highest at every look rate.

**The limit is the tracker, not the detector** ([ceiling.py](ceiling.py)): yolo26s has a box on the target on 0.951 of its visible frames, but only 0.838 are in a ByteTrack track (0.796 in BotSort's, whose stock thresholds are stricter), so no re-anchoring can pass 0.838. 95% of the target's untracked boxes come after it already had a track, and score low (median 0.30, tracked boxes 0.83): a partly hidden person loses their track, and stock ByteTrack only starts one from a box scoring 0.6 (`track_thresh`). 59% of targets pass through more than one edge id.

**Tuning** (the user's call; [tune.py](tune.py)), at SAM3 every 15th frame, picked by the rule set before looking (highest on target among settings within 0.05 of the lowest out-of-view share):

| `track_thresh` | memory | on target | other, out of view | tracked share of the target |
|---|---|---|---|---|
| 0.6 (stock) | 1 s | 0.744 | 0.128 | 0.838 |
| 0.6 | 3 s | 0.749 | 0.131 | 0.843 |
| 0.45 | 1 s | 0.784 | 0.118 | 0.885 |
| 0.45 | 3 s | 0.789 | 0.126 | 0.887 |
| **0.3** | **1 s** | **0.805** | **0.108** | **0.915** |
| 0.3 | 3 s | 0.804 | 0.106 | 0.916 |

A lower threshold lets the lost person back into a track; a longer memory adds nothing (they come back under a new id anyway). 0.3 is the grid's edge.

## Letting go when SAM3 says "not there"

Before the audit, a SAM3 look without a box changed nothing: the id stayed on its edge track, which often slides onto a bystander when the target hides. SAM3 alone almost never follows a bystander (0.018–0.033 of out-of-view frames), because it has an object-present score; that signal was being thrown away. Two ways to use it, dev at SAM3 every 15th frame (`compare_letgo_dev_1s.md`):

| yolo26s + ByteTrack | on target | other, out of view |
|---|---|---|
| tuned, the id stays (before) | 0.805 | 0.108 |
| tuned, **let go when SAM3 has no box** | **0.801** | **0.087** |
| tuned, also let go when no edge track matches SAM3's box | 0.789 | 0.065 |
| stock, the id stays | 0.744 | 0.128 |
| stock, let go when SAM3 has no box | 0.742 | 0.098 |
| stock, also when no match | 0.726 | 0.058 |

Dev's rule picks **letting go when SAM3 has no box** for both (within 0.05 of the lower out-of-view share, and higher on target). The auditor had computed both variants on test before this choice; the choice follows dev's rule, and test was seen.

### Followers borrowed from SAM3: neither helps

SAM3 never lets go of its target: it keeps the pointed frame and matches every frame against it. Two edge versions, run on dev **after the first test scores had been read**, never carried to test. Rerun after the audit with three bugs fixed (the gate mixed width and height fractions; tracks let go became eligible again at once; the appearance follower could take any existing track), on top of letting go (`compare_follow_fixed_dev.md`):
- **By position:** when the id's track has no box, for up to 1 s, the id moves to a *new* track near the last box (centre within half its height, height within ×1.5). Within 0.004 of no follower on everything.
- **By appearance:** the reference is the ReID fingerprint (BoxMOT's stock OSNet x0.25, [embed.py](embed.py)) of the box at the hand-off, kept for good. A veto lets go of the id's track when it stops looking like the reference; a follower moves the id to the most similar new track nearby. At SAM3 every 8th / 15th frame, against 0.836 / 0.801 on target and 0.067 / 0.087 out of view without it: τ 0.4 gives 0.837 / 0.800 and 0.112 / 0.145; τ 0.55 gives 0.738 / 0.701 and 0.048 / 0.058; τ 0.7 gives 0.455 / 0.403 and 0.009 / 0.007.

**Why** ([separation.py](separation.py)): the fingerprint separates people only partly. Against the pointed box, the target's own later boxes score a median 0.70 (a quarter under 0.61), other people's 0.50 (a tenth over 0.61); AUC 0.890. A threshold that rejects bystanders also rejects the target on many frames, so the veto fires on the target itself.

## Test

Test's 532 targets, 17 sequences, yolo26s + ByteTrack letting go when SAM3 has no box; against SAM3 alone at the live rate (0.897 on target, 0.018 on another person while the target is out of view), paired over sequences (`compare_letgo_test_*.md`):

| | SAM3 every 3rd | 8th (0.5 s) | 15th (1 s) | 30th (2 s) |
|---|---|---|---|---|
| stock: on target | 0.839 | 0.819 | 0.789 | 0.728 |
| stock: vs SAM3 alone | −0.058 [−0.082, −0.040] | −0.078 [−0.100, −0.054] | −0.108 [−0.130, −0.084] | −0.169 |
| stock: other, out of view | 0.036 | 0.052 | 0.068 | 0.134 |
| tuned (0.3, 1 s): on target | 0.870 | 0.849 | 0.817 | 0.751 |
| tuned: vs SAM3 alone | −0.027 [−0.045, −0.014] | −0.048 [−0.068, −0.026] | −0.080 [−0.101, −0.055] | −0.146 |
| tuned: other, out of view | 0.031 | 0.047 | 0.061 | 0.121 |

Before letting go (the first test scoring), the same pairs sat on a bystander while the target was hidden 0.086–0.105 of those frames at every 3rd to every 15th frame; letting go cuts it to 0.031–0.068: by about two thirds at every 3rd frame, about half at every 8th, about 30% at every 15th, for 0.003–0.011 on target.

Runs (test): detections `20261210-104019-yolo.predict-031f`; stock ByteTrack `20261210-104412-boxmot.track-c8a6`, tuned `20261210-110814-boxmot.track-e17a`; hand-offs in `workspace/research/m8/logs/letgo_test.log` (and, before letting go, `edge_test.log`, `tune_test.log`).

## Verdict

**Between pass and fail** (the thresholds agreed before scoring: at SAM3 once a second or less, within 0.05 on target and on bystanders while the target is hidden; a fail if not within 0.10 even at 0.5 s):
- **Not a pass:** at 1 s, on target is −0.080 tuned, −0.108 stock. The bystander half holds at 1 s (+0.043 tuned, +0.050 stock).
- **Not a fail:** at 0.5 s, −0.048 tuned, −0.078 stock.
- **What the edge pair buys:** at one SAM3 look a second (60 a minute, against 300), 0.817 on target tuned, where SAM3 alone holding its box between looks gets 0.598; at SAM3 every 8th frame, 0.849, within 0.05 of SAM3 at the live rate, with 38% of its looks.
- **What is left is holding the id between looks:** the target drops out of its edge track (a new id after an occlusion) and stays lost until SAM3's next look. Neither follower recovers it.
