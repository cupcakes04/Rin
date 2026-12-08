# What frame embeddings are for

> Status: **raw.** From M5 step 5 (whole-frame selection failed D-17) and the user's question (2026-11-30): what is FiftyOne's embeddings panel for, if not this?

An embedding turns a frame (or a box) into a list of numbers. Frames that look alike get nearby lists. Everything below rests on that one property; what differs is *what* "look alike" covers.

```mermaid
flowchart LR
    E["DINOv3 vectors"] --> D["Dedupe<br/>(drop near-copies)"]
    E --> X["Explore<br/>(2-D map a person reads)"]
    E --> S["Search<br/>(more like this)"]
    E --> C["Coverage check<br/>(what train lacks vs test)"]
    E --> P["Pick frames<br/>(kcenter, kmeans)"]
    D:::works
    P:::fails
    classDef works fill:#bbf7d0,color:#000
    classDef fails fill:#fecaca,color:#000
```

| Use | What it needs from "alike" | In Rin |
|---|---|---|
| **Dedupe** | the same moment, give or take a little | in use: SAM3 labels 20% fewer frames. It doesn't measurably help the student: random in turns (after dedupe) at 250 frames against raw random at 500 is −0.002 AP50 [−0.035, +0.031] over test cameras ([m5_curve](../../research/m5_curve/README.md#what-it-shows)) |
| **Explore** | anything; a person decides what the clusters mean | FiftyOne's embeddings panel: squashes the vectors to a 2-D map (UMAP), colours the dots by a field, and a lasso selects the frames behind a cluster. Its job is a person's eyes: spot clusters (cameras, scenes, lighting), outliers, label mistakes, gaps. Not built in Rin (FiftyOne left, D-16) |
| **Search** | one object or scene, from an example or a text | [search.md](search.md) |
| **Coverage** | the test frames' look | which test frames have no training frame near them: a hint of where a student will fail. Not built |
| **Pick frames** | the concept's variety | **failed in M5** on whole-frame vectors over 212 fixed cameras, raw and centred |

**Why picking failed:** on a fixed camera the background fills almost the whole frame, so a raw whole-frame vector mostly says *which camera* (M2: two frames of one camera sit at cosine 0.95, [holy grail §4](holy_grail.md#4-the-main-risk-fixed-cameras)). Over the whole pool, kcenter's "most different frame" was the most unusual *view*, and unusual views held fewer forklifts (107 of 500 frames against random's 133). The variety that matters to a forklift student lives in the foreground.

**What would make picking work, cheapest first:**
1. **Remove each camera's mean** (`curate.center`): what is left is what changed in front of the background. **Tried in M5: no help.** kcenter got worse (its farthest frames are rare moments with few forklifts), kmeans_stratified tracked random.
2. **Embed the object, not the frame:** DINOv3 pooled inside each SAM3 box (`box_pooled`, `dinov3.embed_boxes`). Variety of objects (pose, size, occlusion, lighting) instead of variety of frames; uses the teacher's labels, so it fits when the budget is the person's check, not SAM3's time (see below). **Tried in M6 step 4c: lost** to SAM3's frames in turns (−0.13 AP50 at 25 frames, −0.09 at 150, ties at 50 and 100; [m6_curve](../../research/m6_curve/README.md#the-result)). One box per k-means group per round gave the 2026 warehouse, which looks different, half the frames against 15% under turns, and gave SAM3's clustered errors a guaranteed share. Untried variants: groups inside each stream, or shares in proportion to group size. The groups themselves proved useful for checking ([review_by_exception](review_by_exception.md)).
3. **The student's own uncertainty** (round 2 of the loop): needs no embedding at all.

**Whose budget:** Holy grail §4 once ruled out SAM3 for selection as circular, since SAM3 was the cost being budgeted. In M5 SAM3 labelled all 51,119 candidates in about 3 h, so its time is not the scarce part; a person's check is. A selection that reads SAM3's labels is then fair, and it gave M5's first clear win (`forklift_turns`, [m5_curve](../../research/m5_curve/README.md)); D-44 makes it the rule.

**Find the concept without SAM3 on every frame (the user, 2026-11-30):** embed every frame once with EmbeddingGemma 2, query by text ("a forklift"), and run SAM3 only on the frames that rank high. Each new concept (vests, the Transporter) then costs a text query plus SAM3 on a shortlist, not SAM3 over the whole pool (about 3 h per concept here). The risk is the same as above: a whole-frame vector of a busy warehouse may barely notice a small object, and every warehouse frame sits near the word "forklift". **Measured in M6 step 3, on the Transporter: fails** ([m6_shortlist](../../research/m6_shortlist/README.md)). The risk came true: text, a label gap and example crops kept 36–51% of SAM3's Transporter frames in val's top 25% (random 28%). More tokens or 2×2 tiles helped the crops only (0.47 to 0.61 at 25%, on 5,000 pool frames), and a classifier on 300 labelled frames did best (0.64 on val, DINOv3 as good as Gemma). Gemma over the pool costs a third of SAM3's time, so a shortlist has little to save here anyway.

**A concept head on detection vectors (the user, 2026-12-01):** for a concept a teacher can't name, a broad prompt gives high recall ("cart", "person"), a person clicks yes or no on its boxes, and a small classifier on each box's vector keeps the concept for reuse. The user's version reads SAM3's per-detection query embeddings (256 numbers each), which needs a feature request on `sam3_engine` and ties the head to one fixed broad prompt. Per-box DINOv3 vectors (M6 step 4) give the same without either. **Tried in M6 step 5, and it lost:** a head on per-box DINOv3 vectors scored 0.51 / 0.40 on hard hats and 0.65 / 0.71 on vests, against SAM3 with a rule ([m6_ppe_teacher](../../research/m6_ppe_teacher/README.md)): pooling a coarse patch grid over a small box washes out a helmet or a strap. So D-58's student is a classifier on the enlarged box crop first. SAM3's query embeddings stay untried.

**Dedupe stays at 0.99:** it defines a copy (M2: at 0.99 the dropped frames are near-copies, at 0.98 people had moved, [m2](../../research/m2_filters_dedupe/README.md)), not a target size. Busy scenes keep 93–99% because dozens of workers move every second. Cutting harder would drop frames that really differ, which is selection's job. Thresholds relative to each stream are [holy grail §6](holy_grail.md#6-known-risks)'s idea. Dedupe doesn't lose rare objects for their own sake: [m5_pool](../../research/m5_pool/README.md#why-dedupe-keeps-so-much).

