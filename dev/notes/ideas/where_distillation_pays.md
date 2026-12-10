# Where distillation pays: the student's gap, not the scene

**Status:** adopted (D-17, the user's yes 2026-11-27; widened to modifiers, gap over rarity, 2026-11-28). M5 proved it on forklifts ([m5_curve](../../research/m5_curve/README.md#verdict)); M6 carried it to new concepts: selection passes on the Transporter ([m6_curve](../../research/m6_curve/README.md#4b-the-main-curve)) and, narrowly, on the hard hat, a modifier on 83% of frames ([m6_hat_curve](../../research/m6_hat_curve/README.md#the-verdict-2026-12-05)). Rarity first, crowds after as their own step ([crowd_labelling](crowd_labelling.md)): one loop, two parts of it.

**The doubt.** Stock yolo26s already detects people in the gym well: 0.629 mAP50-95 and the best mAP50 of any model on the checked test set, while students trained on SAM3's labels gain at most 0.03 ([m4_first_curve](../../research/m4_first_curve/README.md)). Person is COCO's home turf. Tuning on a teacher should pay where the stock student is weak: a specific domain (one particular camera, an odd viewpoint), or a concept COCO doesn't have, which SAM3 can label from a text prompt. So maybe Rin's point isn't to make existing tasks better, but to bring odd, domain-specific tasks up to par.

**A small generalist is not the bar** (2026-12-07): Mirage (51M parameters, open-vocabulary boxes, masks, relations, decisions on a phone) was looked at and is neither a student nor a baseline; stock yolo26s is the fairer bar. Why: [processed_2026-12-07](../brainstorms/processed_2026-12-07.md#mirage-as-looked-at).

**Two directions the user sees:**
- **Counting:** common things in volume (people per frame). Stock models already do it; selection can only refine.
- **Rarity:** finding the rare thing in hours of footage. Random rarely hits it; selection by embedding should, and a student that starts from zero on a new concept leaves the whole range for the curve to climb.

```mermaid
flowchart LR
    G{"Stock student's gap<br/>on the task"} -->|small: person in a gym| F["Flat curve: D-17 unreadable<br/>(M4: +0.03 at best)"]
    G -->|large: new concept, rare event,<br/>odd domain| S["Steep curve: room for<br/>selection to show a difference"]
```

**The user's further points:** relabelling a test set as in M3 is fine; crowds were the real labelling pain, a separate problem ([crowd_labelling](crowd_labelling.md)); rarity on a weak domain maybe should have come first.

**Agent's view.**
- **Rarity is the holy grail's own question** (which frames to label); crowds are about what one frame costs to label. Rarity tests selection where it should matter most: random misses rare events, and a concept absent from COCO starts near zero, so the curve has its whole range. A rare concept is also cheap to check: a few boxes per frame, not 60.
- **M1–M4 aren't wasted:** the store, the chains, SAM3, checked test sets, export, training and scoring all carry over. The lesson is narrower: **measure the stock student on the task before building a test set.** If it is already good, there is nothing for selection to prove.
- **The gym closes as a finding:** on a task COCO already does, distillation from SAM3 gains at most 0.03 mAP50-95 and selection can't be read.

## What counts as a concept (2026-11-28)

**The gap is required, rarity is a bonus** (the user, 2026-11-28). M4 failed because stock was already good, so a concept stock can't detect fixes it on its own. Rarity makes random worse, so selection's win would be larger and clearer, but a common concept still tests selection through redundancy and coverage, readable once the curve is steep. Measured in M6 step 4d: at 1% random scored nothing up to 250 frames, but the teacher's precision fell with the concept's frequency (its errors don't thin out), so for a rare concept the person's check of the teacher's picks matters more than which frames ([m6_curve](../../research/m6_curve/README.md#4d-the-rarity-arm)).

The student detects in one frame, so the concept must be visible in one frame. It comes in two kinds; examples such as a vest are not the target:

```mermaid
flowchart LR
    C{"What makes it rare?"} -->|"the object itself"| A["An object COCO lacks<br/>stock finds none (recall near 0)"]
    C -->|"a modifier on a COCO class"| B["A person with rare gear or clothing:<br/>hi-vis vest, hard hat<br/>stock fires on every person (precision near 0)"]
```

- **Physical modifiers (the user's idea):** every ordinary person becomes a hard negative, so negatives come free and the positives stay the scarce thing selection must find. A physical modifier shows in every frame the person is in, so there is no "is it happening right now" question. Measured on the hard hat in M6 step 6 ([m6_hat_curve](../../research/m6_hat_curve/README.md#6d-the-curve)): distillation pays at once (25 random frames lift stock's 0.43 to 0.80 AP50). But hard hats were on 83% of the pool's frames, so positives weren't scarce, and selection only ties random's 500 at 250. A modifier tests selection only where the gear is rare.
- **Activities are not modifiers** (the user, 2026-11-28). Holding a box or being on the phone is a state that comes and goes, and judging it is a VLM's strength. Activities are D-05's, after the holy grail.
- **An object must come and go:** on a fixed camera a door or a bin sits in every frame and is never rare in time; a cart or a forklift passing through is.
- **The teacher follows the kind.** SAM3 labels objects from a text prompt. A modifier needs SAM3 to find the person and something to judge the modifier: a second SAM3 prompt plus a rule (a vest box inside a person box), or a VLM on a padded crop (the user's hunch). Which one is measured on the chosen concept, not built up front.

**Cost.** A new pool and test footage; a person checks a new test set. Risks: the teacher may be weak on the concept, measured before anything is built on it. A small concept barely moves a whole-frame DINOv3 vector, so whole-frame selection may miss it where crop features or text search wouldn't ([holy_grail §4](holy_grail.md#4-the-main-risk-fixed-cameras)); the curve shows whether it does.

## Gap and quantity together (the user, 2026-12-02)

**The idea.** M4's people were many per frame but stock already knew them; M5's forklifts and M6's Transporter are new but about one per frame. A concept that is both new and dense (many per frame, e.g. parts on a conveyor in manufacturing, items on trays in healthcare) would test something neither did.

**What it would test that M5 and M6 don't (agent's view):**
- **A per-box budget, not per frame.** M5's win was per frame: frames SAM3 saw a forklift on carry more boxes, and per box they were close to random. When every frame holds many objects, "frames with the object" stops being an edge, so a selection has to win by *which* objects. That is the question of per-box vectors (M6's 4c, [m6_curve](../../research/m6_curve/README.md#4c-varied-objects-per-box): they lost on the Transporter, a sparse object), so dense data is where they should pay most.
- **Counting as a score**, beside AP: the count error per frame.
- **The labelling cost comes back:** 50 boxes per frame to check is M3's crowd pain ([crowd_labelling](crowd_labelling.md)), so the person's time, not the frame count, is the budget, and review by exception ([review_by_exception](review_by_exception.md)) becomes part of the test.
- **The teacher's risk:** SAM3 on many small, touching, look-alike objects may merge or miss them; measured on a few frames before anything is built.

**Data:** none chosen. It needs fixed-camera video with an open licence, a concept COCO lacks, many per frame, and objects that come and go (parts on a conveyor do; stock on a shelf doesn't). A desk search, as for M5 ([m5_datasets](../../research/m5_datasets/README.md)).

**Not now:** M6 changes the concept, M7 the footage; one change at a time. 4c's verdict (the old trigger): varied objects lost on the Transporter, mostly because equal shares per group moved the budget to another scene and onto SAM3's errors ([m6_curve](../../research/m6_curve/README.md#the-result)), not because one object per frame left nothing to choose. Dense data doesn't fix that rule. **Trigger:** a per-box selection that at least ties turns on the Transporter (groups inside streams, or shares by group size), or a user need for counting.

**Agreed (the user's yes, 2026-12-03):** the user asked whether to flag this for M7 and find the data. Not inside M7: D-46 makes M7 a no-student cost table on long idle footage, and a dense new concept would add a second change plus students. Instead, the desk search for dense data runs during M7, as M7's footage search ran during M6, and the dense concept became a candidate for the milestone after M7; M8 went to S2 (D-62), so it is now a candidate for M9 (D-63), chosen when M8 closes. The question it answers changes: not per-box variety (4c showed that needs a fair share rule first), but whether selection still wins when every frame is crowded, with a count error beside AP.

**Next concepts on Smart Spaces, after M5** (the user, 2026-11-29): a milestone of their own, run as M6 (D-45).
