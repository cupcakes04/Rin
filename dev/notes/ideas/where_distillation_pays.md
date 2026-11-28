# Where distillation pays: the student's gap, not the scene

**Status:** adopted (D-17, the user's yes 2026-11-27; widened to modifiers 2026-11-28). M5 runs it: [M5.md](../milestones/M5.md). Rarity first, crowds after as their own step ([crowd_labelling](crowd_labelling.md)): one loop, two parts of it.

**The doubt.** Stock yolo26s already detects people in the gym well: 0.629 mAP50-95 and the best mAP50 of any model on the checked test set, while students trained on SAM3's labels gain at most 0.03 ([m4_first_curve](../../research/m4_first_curve/README.md)). Person is COCO's home turf. Tuning on a teacher should pay where the stock student is weak: a specific domain (one particular camera, an odd viewpoint), or a concept COCO doesn't have, which SAM3 can label from a text prompt. So maybe Rin's point isn't to make existing tasks better, but to bring odd, domain-specific tasks up to par.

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

## What counts as a rare concept (2026-11-28)

The student detects in one frame, so the concept must be visible in one frame. It comes in two kinds; examples such as a vest are not the target:

```mermaid
flowchart LR
    C{"What makes it rare?"} -->|"the object itself"| A["An object COCO lacks<br/>stock finds none (recall near 0)"]
    C -->|"a modifier on a COCO class"| B["A person with something rare:<br/>hi-vis vest, holding a box, on the phone<br/>stock fires on every person (precision near 0)"]
```

- **Modifiers (the user's idea):** every ordinary person becomes a hard negative, so negatives come free and the positives stay the scarce thing selection must find. "Action-like" concepts count only through the state one frame shows (holding a box). Actions that need time (picking up, carrying from A to B) are D-05's, after the holy grail.
- **The teacher follows the kind.** SAM3 labels objects from a text prompt. A modifier needs SAM3 to find the person and something to judge the modifier: a second SAM3 prompt plus a rule (a vest box inside a person box), or a VLM on a padded crop (the user's hunch). Which one is measured on the chosen concept, not built up front.

**Cost.** A new pool and test footage; a person checks a new test set. Risks: the teacher may be weak on the concept, measured before anything is built on it. A small concept barely moves a whole-frame DINOv3 vector, so whole-frame selection may miss it where crop features or text search wouldn't ([holy_grail §4](holy_grail.md#4-the-main-risk-fixed-cameras)); the curve shows whether it does.
