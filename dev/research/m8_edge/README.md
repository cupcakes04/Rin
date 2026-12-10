# M8 step 3: the edge pair takes over

**The question:** once a person is pointed at, can a cheap detector with a tracker hold them, with SAM3 looking only now and then to put the id back on the right person? How few SAM3 looks are enough? ([M8.md, step 3](../../notes/milestones/M8.md#step-3-the-edge-pair-takes-over)). SAM3 alone, the reference: [m8_sam3](../m8_sam3/README.md).

```mermaid
flowchart LR
    P["pointed box<br/>(one frame)"] --> H["hand-off: the edge track<br/>that overlaps it (wait ≤ 1 s<br/>for the track to be confirmed)"]
    D["yolo26s, every frame"] --> T["ByteTrack"] --> H
    H --> F["every frame: the id's<br/>track box, or none"]
    S["SAM3, every n-th frame<br/>(its own session)"] -->|"each look: the edge track<br/>matching SAM3's box takes the id"| F
    F --> SC["score.py, as SAM3 alone"]
```

Scripts:
- [run.py](run.py): the detectors and trackers (GPU);
- [handoff.py](handoff.py): the hand-off, re-anchoring and the followers, on stored runs (CPU);
- [tune.py](tune.py): ByteTrack's grid on dev, and dev's pick on test;
- [ceiling.py](ceiling.py): how often the target has a box at all, and a tracked one;
- [embed.py](embed.py), [separation.py](separation.py): ReID fingerprints of the tracked boxes, and how well they tell people apart;
- scoring: [m8_sam3/score.py](../m8_sam3/score.py) and [compare.py](../m8_sam3/compare.py), unchanged rules.

Raw outputs: `workspace/research/m8/compare_*.md` (compare.py's full tables), logs in `workspace/research/m8/logs/`.

## The setup

- **Detectors:** stock yolo26n and yolo26s, person only, conf 0.1, at 768 (the 752 px frames at full size).
- **Trackers:** `boxmot.track` (its fixes: M8.md, 3a). ByteTrack with camera-motion compensation, and BotSort (appearance, ReID on the GPU); memory at BoxMOT's default steps at the 30 fps it was tuned on (1.0 s, 1.33 s).
- **The hand-off:** the edge track whose box best overlaps the pointed box (IoU ≥ 0.3). A new track gets its id on its second hit, and points are often a person's first clean frame, so the hand-off waits up to 1 s for the track (set on dev before any score was read); frames before it are lost.
- **Re-anchoring:** at each SAM3 look (the step-2 sessions fed every 3rd, 8th, 15th, 30th frame), the edge track matching SAM3's box (IoU ≥ 0.3) takes the id; with no SAM3 box or no match, the id stays.
- **Scored** on every frame by score.py, as SAM3 alone was: per target on visible frames, and on another person while the target is out of view.

## Dev: the pair, the limit, the tuning

On target per target, dev's 172 targets, SAM3 alone at the live rate 0.893:

| pair (stock) | never | SAM3 every 3rd | 8th (0.5 s) | 15th (1 s) | 30th (2 s) |
|---|---|---|---|---|---|
| yolo26n + ByteTrack | 0.486 | 0.721 | 0.700 | 0.673 | 0.594 |
| yolo26n + BotSort | 0.468 | 0.651 | 0.637 | 0.613 | 0.557 |
| **yolo26s + ByteTrack** | 0.569 | **0.800** | **0.774** | **0.744** | 0.668 |
| yolo26s + BotSort | 0.552 | 0.762 | 0.738 | 0.715 | 0.645 |

**The pick: yolo26s + ByteTrack**, the highest at every look rate. BotSort's appearance lands on bystanders a little less but holds the target less.

**The limit is the tracker, not the detector** ([ceiling.py](ceiling.py)): yolo26s has a box on the target on 0.951 of its visible frames, but only 0.838 are in a ByteTrack track, so no re-anchoring can pass 0.838. 95% of the target's untracked boxes come after it already had a track, and score low (median 0.30, tracked boxes 0.83): a partly hidden person loses their track and stock ByteTrack only starts one from a box scoring 0.6 (`track_thresh`). 59% of targets pass through more than one edge id.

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

### Followers borrowed from SAM3: neither helps

SAM3 never lets go of its target: it keeps the pointed frame and matches every frame against it. Two edge versions, each with its rule fixed before its run, at the tuned tracker:
- **By position:** when the id's track has no box, for up to 1 s, the id moves to a *new* track near the last box (centre within half its height, height within ×1.5). +0.002 to +0.019 on target, but +0.025 to +0.038 on bystanders while the target is out of view: a new track where the target vanished is often a bystander.
- **By appearance:** the reference is the ReID fingerprint (BoxMOT's stock OSNet x0.25, [embed.py](embed.py)) of the box at the hand-off, kept for good. A veto lets go of the id's track when it stops looking like the reference; a follower moves the id to the most similar track nearby. τ 0.4 or 0.55: on another person while the target is out of view 0.47–0.78 (against 0.11); τ 0.7: the veto lets go of the target itself (on target 0.42–0.46).

**Why** ([separation.py](separation.py)): the fingerprint separates people only partly. Against the pointed box, the target's own later boxes score a median 0.70 (a quarter under 0.61), other people's 0.50 (a tenth over 0.61); AUC 0.890. With about ten people in a frame, someone else almost always looks alike enough. And the edge has no way to tell "the target is hidden" from "the target is somewhere else", so while the target is out of view, the best candidate is a bystander. SAM3 has its own object-present score; the edge pair doesn't.

## Test, scored once

Test's 532 targets, 17 sequences; against SAM3 alone at the live rate (0.879 on target, 0.018 on another person while the target is out of view), paired over sequences:

| yolo26s + ByteTrack | never | SAM3 every 3rd | 8th (0.5 s) | 15th (1 s) | 30th (2 s) |
|---|---|---|---|---|---|
| stock: on target | 0.596 | 0.843 | 0.826 | 0.800 | 0.743 |
| stock: vs SAM3 alone | −0.282 | −0.037 [−0.061, −0.017] | −0.053 [−0.076, −0.030] | −0.078 [−0.100, −0.058] | −0.134 |
| stock: other, out of view | 0.072 | 0.105 | 0.100 | 0.097 | 0.160 |
| tuned (0.3, 1 s): on target | 0.606 | 0.873 | 0.853 | 0.826 | 0.766 |
| tuned: vs SAM3 alone | −0.272 | −0.006 [−0.024, 0.008] | −0.025 [−0.046, −0.005] | −0.053 [−0.075, −0.029] | −0.111 |
| tuned: other, out of view | 0.054 | 0.090 | 0.086 | 0.087 | 0.139 |

Per camera and by robot motion: [compare_handoff_test_*.md](../../../workspace/research/m8/); driving costs the re-anchored edge pair less than it costs SAM3 alone (tuned at 1 s: 0.814 driving against 0.839 standing; SAM3 alone at the live rate: 0.816 against 0.906).

Runs (test): detections `20261210-104019-yolo.predict-031f`; stock ByteTrack `20261210-104412-boxmot.track-c8a6`, tuned `20261210-110814-boxmot.track-e17a`; hand-offs in `workspace/research/m8/logs/edge_test.log` and `tune_test.log`. Dev's runs: `handoff_dev.log`, `tune_dev.log`, `follow_dev.log`, `appearance_dev.log` there.

## Verdict

**Between pass and fail** (the thresholds agreed before scoring, M8.md):
- **Not a fail:** at 0.5 s and 1 s, stock and tuned are within 0.10 of SAM3 alone on target.
- **Not a pass:** tuned at 0.5 s is within 0.05 on target (−0.025), but every edge setting follows another person while the target is out of view 0.07–0.09 more often than SAM3 alone (the line is 0.05). When the target hides, the edge track slides onto whoever is next to them; SAM3 alone almost never does (0.018).
- **What the edge pair buys:** at one SAM3 look a second, 0.826 on target (tuned), where SAM3 alone with its box held between looks gets 0.530. It cuts SAM3 from 300 looks a minute to 60 for −0.05 on target, at the price of more time on bystanders while the target is hidden.
- **What would close the gap** is knowing when the target is *not* there. The edge pair has no such signal. A stronger ReID model, or a rule that holds the id still while the target is hidden, are the next things to try; neither is measured here.
