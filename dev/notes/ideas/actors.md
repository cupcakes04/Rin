# Actors: people first, without hard-coding people

> Status: **raw.**

- About 99% of actors are people, but the data model doesn't assume it: a track can belong to any class, at no cost.
- Person-only models (Sapiens2: 308 keypoints, body-part segmentation, actor features) run on person crops. They are top-down by design, so they take boxes from SAM3 or a detector as input.
- Actor features: Sapiens2 per person crop (identity, body), DINOv3 pooled per box (appearance and context). Which one serves re-identification and action heads better is an experiment, not a decision.
- Non-human actors (forklifts, robots, animals) get generic tracks and DINOv3 features. A specialist only if a real use case needs one.

## Relations: geometric for free, semantic by a VLM (2026-12-07)
- **Geometric** relations (left of, on, inside, distance) follow from two boxes or masks in a few lines of code, exactly. No model learns them.
- **Semantic** relations (holding, riding, wearing, using) need the scene understood. Small models that output relations mostly learn priors ("person wearing shirt"); Mirage's demo gave "on" almost everywhere ([processed_2026-12-07](../brainstorms/processed_2026-12-07.md#mirage-as-looked-at)).
- **So:** compute the geometric ones from Rin's boxes; ask a VLM the semantic one a scenario needs, as a decision with a fixed answer list (D-58), and distil only that one (S4).
