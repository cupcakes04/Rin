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

Tuning belongs to **deployment**: one config for one camera, frame rate and kind of crowd. M8 runs the trackers stock on purpose (the user, 2026-12-10: not now), so its hand-off result is a baseline that tuning can only improve, and nothing is fitted to JRDB that a robot would not see. **When it is worth doing:** M8's step 3 lands between pass and fail (tuning is then the first lever, on JRDB's dev split, which now has real truth tracks, scored on test once); or the FYP robot has footage of its own (D-60), the deployment the config is for. Labelling uses BoxMOT untuned, as context: M7's check linked SAM3's per-frame boxes with ByteTrack to show a person their clip ([m7_test_set 2b](../../research/m7_test_set/README.md)), since `sam3.concept` labels frames one at a time (SAM3's streaming tracker, `sam3.stream`, came in M8).

## Known traps (from v1)

- SAM3 video tracking has object limits (multiplex: 16 by default) that a 30-person CCTV scene exceeds: see [models, known gotchas](../models/README.md#known-gotchas). Measure VRAM per tracked object before relying on SAM3 tracks as ground truth.

- In v1, all 50 tuning trials scored 0.0. BotSort with camera-motion compensation needs the frame passed in, the call didn't pass it, and a bare `except` swallowed the error (v1 CR-29). Rule: fail loudly.
- The "hota" metric silently fell back to MOTA. Rule: compute HOTA with a known implementation (TrackEval, or BoxMOT's own evaluation), or refuse.
- Every BoxMOT tuning backend imports Ray Tune, and Ray broke on WSL2. Options: fix Ray on WSL2 (often local mode or the shared-memory settings), or drive Optuna ourselves against BoxMOT's evaluator.

## ReID

A variable to tune, not a design decision. Motion-only trackers (ByteTrack, OC-SORT) often suffice for one camera with short occlusions. ReID matters for long occlusions and people re-entering the view.
