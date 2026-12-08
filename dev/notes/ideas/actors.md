# Actors: people first, without hard-coding people

> Status: **raw.**

- About 99% of actors are people, but the data model doesn't assume it: a track can belong to any class, at no cost.
- Person-only models (Sapiens2: 308 keypoints, body-part segmentation, actor features) run on person crops. They are top-down by design, so they take boxes from SAM3 or a detector as input.
- Actor features: Sapiens2 per person crop (identity, body), DINOv3 pooled per box (appearance and context). Which one serves re-identification and action heads better is an experiment, not a decision.
- Non-human actors (forklifts, robots, animals) get generic tracks and DINOv3 features. A specialist only if a real use case needs one.

## Relations: geometric for free, semantic by a VLM (2026-12-07)
- **Geometric** relations in the image (left of, overlapping, inside the frame region of) follow from two boxes or masks in a few lines of code, exactly. Relations in the world (on, in front of, how far) don't: one 2D camera can't tell standing in front of a chair from sitting on it, or near from far, without depth or a ground-plane calibration (audit 2026-12-07 §3.5).
- **Semantic** relations (holding, riding, wearing, using) need the scene understood. Small models that output relations mostly learn priors ("person wearing shirt"); Mirage's demo gave "on" almost everywhere ([processed_2026-12-07](../brainstorms/processed_2026-12-07.md#mirage-as-looked-at)).
- **So:** compute the image ones from Rin's boxes; ask a VLM the semantic one a scenario needs, as a decision with a fixed answer list (D-58), and distil only that one (S4). A decision about a pair (actor and object) needs a pair proposal and a crop holding both, which D-58's one-box decisions don't define yet.
