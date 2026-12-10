# Tracker tuning for edge

> Status: **raw.** After the holy grail.

## Idea

```mermaid
flowchart LR
    CL["Clips"] --> SAM["SAM3 video tracks"] --> CHK["Person checks<br/>a few clips"] --> GT["Pseudo ground truth<br/>(MOT format)"]
    CL --> STU["Student detector<br/>boxes per frame"] --> BM["BoxMOT"]
    GT --> OPT["Tune parameters<br/>for HOTA"]
    BM --> OPT
    OPT --> CFG["One tracker config<br/>per deployment"] --> EDGE["Edge device loads it"]
```

Tuning belongs to **deployment**: one config for one camera, frame rate and kind of crowd. M8 first ran the trackers stock (the user, 2026-12-10), then, when step 3 showed the stock `track_thresh` was what dropped the pointed person, one coarse grid on JRDB's dev split (the user's call): `track_thresh` 0.3 instead of 0.6 kept the target in a track on 0.915 of its visible frames instead of 0.838 and carried to test (+0.03 on target, [m8_edge](../../research/m8_edge/README.md)). That is a first tuning, not the deployment one. **When the full tuning is worth doing:** the FYP robot has footage of its own (D-60), the deployment a config is for; or a hand-off run needs the id held between SAM3's looks (M8's open gap).

## Known traps (from v1)

- SAM3 video tracking has object limits (multiplex: 16 by default) that a 30-person CCTV scene exceeds: see [models, known gotchas](../models/README.md#known-gotchas). Measure VRAM per tracked object before relying on SAM3 tracks as ground truth.

- In v1, all 50 tuning trials scored 0.0. BotSort with camera-motion compensation needs the frame passed in, the call didn't pass it, and a bare `except` swallowed the error (v1 CR-29). Rule: fail loudly.
- The "hota" metric silently fell back to MOTA. Rule: compute HOTA with a known implementation (TrackEval, or BoxMOT's own evaluation), or refuse.
- Every BoxMOT tuning backend imports Ray Tune, and Ray broke on WSL2. Options: fix Ray on WSL2 (often local mode or the shared-memory settings), or drive Optuna ourselves against BoxMOT's evaluator.

## ReID

A variable to tune, not a design decision. Motion-only trackers (ByteTrack, OC-SORT) often suffice for one camera with short occlusions. ReID matters for long occlusions and people re-entering the view.
