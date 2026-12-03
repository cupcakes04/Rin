# M6 step 5: a teacher for vests and hard hats

**The question:** which teacher can tell, per person box, whether the person wears a vest (reflective stripes on the torso, vest or jacket) or a hard hat, well enough to label the pool? The plan, the candidates (SAM3 with a rule, a concept head on DINOv3 box vectors, a VLM only if both fail) and the pass rule: [M6.md](../../notes/milestones/M6.md), step 5. What the student learns (the person's box, classed "person in a vest") and why one concept goes on: D-45.

## 5a: the checked crops

**Setup:** 300 of the dataset's person boxes at least 64 px tall, from the pool's candidates (val stays untouched): 30 per scene in the 10 pool scenes, each a different person (camera and track id), up to 3 per frame, on 115 frames ranked in turns over the scenes (`20261203-140725-research.m6_ppe_draw-1764`). Median box height 91 px (2026 W004) to 264 px (2025 W003). The person sets each box's class: `person` (neither), `vest`, `hat`, `vest_hat` or `unsure`. No SAM3 layer is shown.

**Status:** waiting on the person's check.

## Files

- [crops.py](crops.py): `view` (draw, build the viewer), `file` (file the checked prefix, count per scene).
