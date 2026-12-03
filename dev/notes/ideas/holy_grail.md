# Holy grail: choosing what to label from raw video, and proving it helped

> Status: **adopted as the first goal** (D-04, D-17). This file holds the idea; the plan is in [../milestones/README.md](../milestones/README.md).

## Where it stands (after M5's curve, 2026-11-30)

The loop splits into three questions (D-44); M5 answered the first:

```mermaid
flowchart LR
    Q1["Before the teacher:<br/>what does SAM3 label?<br/>(SAM3's cost)"] --> T["SAM3<br/>labels"] --> Q2["After the teacher:<br/>which labelled frames does a<br/>person check, the student train on?"] --> Q3["Can the student<br/>learn from SAM3?"]
    style Q3 fill:#bbf7d0,color:#000
    style Q2 fill:#fde68a,color:#000
    style Q1 fill:#fde68a,color:#000
```

| Question | Status | Where |
|---|---|---|
| Can a student learn a concept COCO lacks from SAM3 alone? | **Yes** on forklifts (synthetic): stock 0.36 AP50, SAM3 0.89; students 0.81 from random frames, 0.905 from 250 frames SAM3 saw a forklift on | [m5_curve](../../research/m5_curve/README.md) |
| After the teacher: which frames? | Frames SAM3 saw a forklift on, cameras in turns: beat random's 500-frame score with a fifth of the frames (per frame; per box close to random). M6 repeated it on the Transporter: 100 such frames beat 500 random. Whole-frame DINOv3 selection failed, raw and centred; per-box groups in equal shares lost to turns (M6). On a pool thinned to 1% Transporter frames, the teacher's errors dominated the picks; a person rejecting its boxes by group (125 shown per pool) won most of the loss back (M6) | [m5_curve](../../research/m5_curve/README.md#verdict), [m6_curve](../../research/m6_curve/README.md) |
| Before the teacher: how to cut SAM3's cost? | Dedupe keeps 80% (it removes copies, not a budget). A shortlist from frame vectors failed: the best kept 64% of SAM3's frames in the top 25% (M6) | [embedding_uses](embedding_uses.md), [m6_shortlist](../../research/m6_shortlist/README.md) |

## 1. The problem

Computer vision has no closed loop on real data. Raw footage is endless and mostly redundant, so labelling all of it is impossible, and choosing frames at random spends most of the budget on near-identical scenes. Nobody can tell from the data alone whether a training set is *good*. The holy grail is to automate the choice, and to measure the result instead of trusting it.

## 2. The loop

Two selections, with different jobs (D-44): **before the teacher** decides what SAM3 labels, and its job is SAM3's cost; **after the teacher** decides which labelled frames a person checks and the student trains on, and its job is the student's score per checked frame. SAM3 labels every candidate that reaches it (D-37), so a new selection method needs no new SAM3 run.

```mermaid
flowchart TB
    RAW["Raw video"] --> DEC["0 · Decode<br/>sample 1–2 fps"]
    DEC --> FIL["1 · Cheap filters (no model)<br/>static · blur · exposure"]
    FIL --> EMB["2 · Embed<br/>DINOv3"]
    EMB --> DED["3 · De-duplicate<br/>cosine 0.99"]
    subgraph BEFORE["Before the teacher: SAM3's cost"]
        DED --> SHO["4 · Shortlist<br/>text query (failed in M6)"]
    end
    SHO --> LAB["5 · Label every candidate<br/>SAM3 concept prompt, gate 0.5 (D-37, D-39)"]
    subgraph AFTER["After the teacher: the person's and the student's budget"]
        LAB --> SEL["6 · Select N frames<br/>methods in §3"]
        SEL --> CHK["7 · Check<br/>person judges (D-02)"]
    end
    CHK --> TRN["8 · Train student<br/>YOLO (fallback RF-DETR)"]
    TRN --> EVA["9 · Evaluate<br/>fixed, checked test set"]
    EVA --> MIN["10 · Mine<br/>student unsure / disagrees with SAM3"]
    MIN -->|"next round"| SEL
```

| Step | What | Notes |
|---|---|---|
| 1 Cheap filters | Frame difference or optical flow below a noise floor; variance of the Laplacian (blur); histogram clipped at either end (exposure) | From v1's sampling notes ([stream](../../rin_v1/docs/notes/prefilter_sampling/fiter_raw_stream_tier123.md), [static images](../../rin_v1/docs/notes/prefilter_sampling/static_images_sampling.md)); the stream note scores motion on a 320×180 copy to keep it cheap. CPU only. On MEVA's busy gym hour it removes little: motion ≥ 0.002 (below that the gym is empty) keeps 98%, and no frame is blurred or badly exposed (M2). M5 used no filter (D-41) |
| 2 Embed | DINOv3 CLS per kept frame | Whole-frame vectors on a fixed camera mostly say which camera (§4) |
| 3 De-duplicate | Drop frames too similar to one already kept | Removes copies, not a budget: kept 80% of M5's pool ([embedding_uses](embedding_uses.md)) |
| 4 Shortlist | Rank candidates by a text query, label only the top | Tried with EmbeddingGemma 2 in M6 step 3 and failed ([m6_shortlist](../../research/m6_shortlist/README.md)): a frame's vector dilutes a small object. Every candidate goes to SAM3 |
| 5 Label | SAM3 concept prompt (the task's class) gives boxes and masks, on every candidate | Training keeps boxes ≥ 0.5 (D-39). M5: 51,119 frames in about 3 h |
| 6 Select | Spend budget N on the labelled candidates | Methods in §3; reading SAM3's labels is allowed here (D-44) |
| 7 Check | A person accepts or rejects frames and records | The test set is checked in full; training frames so far go unchecked |
| 8 Train | YOLO on the exported set (native format, D-12) | RF-DETR if YOLO hits a dead end |
| 9 Evaluate | AP on the fixed test set | §5 |
| 10 Mine | Frames where the student is unsure or disagrees with SAM3 feed the next round | Makes it a loop, not a one-off (the loop milestone) |

## 3. Selection methods to compare

```mermaid
flowchart LR
    P["Labelled candidates<br/>(after step 5)"] --> R["Random in time<br/>baseline"]
    P --> F["Farthest-point (coreset)<br/>max coverage, loves outliers"]
    P --> K["Cluster-stratified<br/>k-means, equal picks per cluster"]
    P --> T["From the teacher's labels<br/>frames SAM3 saw the concept on"]
    P --> U["Uncertainty<br/>round 2+, needs a student"]
```

- **Random in time:** the baseline.
- **Farthest-point:** repeatedly pick the frame farthest from everything already picked. It maximises coverage but loves outliers: a glitch or a blurred frame is "far" from everything, which is why the step 1 filters come first. v1's notes start it from a "high-energy" frame (not defined there; most motion is one reading) rather than a random one. A fixed start makes all seeds pick the same list, so the seed would then only vary the student's training.
- **Cluster-stratified:** k-means, then an equal number of frames from each cluster, sampled *within* the clusters, because picking only centroids favours the most generic frames.
- **From the teacher's labels:** only frames where SAM3 saw the concept, in turns over cameras, optionally with a share of empty frames. M5's first clear win (`forklift_turns`, [m5_curve](../../research/m5_curve/README.md)).
- **Uncertainty:** frames the current student scores at middling confidence, or where it disagrees with SAM3.

The user's instinct for a "good standard deviation" is what coverage measures; the experiment turns it into a number.

## 4. The main risk: fixed cameras

On a fixed CCTV camera the background never changes, so whole-frame embeddings of two different moments can be almost identical. The variety lives in the **foreground**: who is where, doing what. If whole-frame selection does no better than random, try foreground-aware features:

```mermaid
flowchart LR
    F["Frame"] --> A["Cheap detector → person crops<br/>→ DINOv3 per padded crop<br/>→ pool per frame"]
    F --> B["Patch tokens − per-camera background<br/>(median tokens over time)<br/>→ pool changed patches"]
    A --> E["Foreground embedding"]
    B --> E
```

Measured in M2 ([research](../../research/m2_filters_dedupe/README.md)): two random frames of one camera have a median whole-frame cosine of 0.95, so the background does dominate. One person crossing an empty gym moves the vector by 0.006.

Actor features, in order to try: (1) remove each camera's mean vector; (2) patch tokens minus the camera's mean patch grid, pooled where they differ (no detector, no class). v1 pooled DINOv3 patch tokens inside a box with RoIAlign; read it for the grid arithmetic (`dev/rin_v1/src/rin/data/transform/pooler.py:168-182`). SAM3 is circular for selection only before the teacher, where its time is the budget; after it, its labels are fair to read (D-44). Ruled out: Sapiens2 (built for pose, heavy). Stock YOLO boxes are possible but messy, and miss the small, occluded people most worth labelling.

This is the most likely place the idea fails at first, and the most interesting one to get right. A first negative result means "try §4", not "the idea failed".

## 5. The proof

**Experiment:** for label budgets N (e.g. 100, 250, 500, 1000 frames), train the same YOLO student with each selection method, over 3 seeds, and plot test mAP against N.

**Success (D-17):** curated selection reaches random's mAP with half the labels or fewer.

**The first task, person in the gym (M1–M4), closed as a finding:** stock yolo26s scores 0.629 on the checked test set and students trained on SAM3's labels reach at most 0.661, mostly on small people ([m4_first_curve](../../research/m4_first_curve/README.md)). With so little room, no selection method can show a difference. Distillation pays where the stock student is weak, so the proof moved to a concept COCO lacks (D-17, [where_distillation_pays](where_distillation_pays.md)): forklifts in Smart Spaces' synthetic warehouses in M5 (footage, pool, val and test: [m5_pool](../../research/m5_pool/README.md), results: [m5_curve](../../research/m5_curve/README.md)). The gym's setup below is what M1–M4 used.

| Fixed part | Value |
|---|---|
| Class | M5: forklift; M1–M4: person |
| Student | yolo26s from the stock checkpoint, `imgsz` 1280, batch 8, 50 epochs, small sets repeated to 500 images per epoch, for every method, seed and budget (D-40; fallback RF-DETR) |
| Pool (M1–M4) | MEVA school site, cameras G299 and G330, 2018-03-07: a busy hour and a quiet half-hour (D-41, [../heavy_data.md](../heavy_data.md)) |
| Test set (M1–M4) | Same cameras, **other days**: 300 random frames from five days (D-32), SAM3's labels checked by a person, crowds as ignore regions (D-34); run `20261127-094340-human.annotate-64f9`. Selection never touches it (D-13) |
| Val set (M1–M4) | The pool day's 11:30–11:40 and 17:00–17:10, both cameras (321 candidates), SAM3 labels unchecked; only picks each student's checkpoint (D-31) |

## 6. Known risks

- **Pseudo-label noise.** SAM3 misses objects, and a missed person in a training frame teaches the student "background". Remedy: reject whole frames or spans (judgments). A signal for where to look that needs no person (the user's idea, from v1's [sampling note](../../rin_v1/docs/notes/prefilter_sampling/static_images_sampling.md), Stage 3): propagate SAM3's masks from frame t to t+1 and compare them with a fresh segmentation of t+1; a sharp IoU drop on a still camera flags an unstable label. Costs a second SAM3 pass per checked frame.
- **Small people.** MEVA cameras are wide and far away, so SAM3 may miss distant people unless frames are tiled. Measure on the test set before blaming selection.
- **Leakage.** Never split by frame (D-13).
- **Thresholds don't travel.** M2's numbers (motion ≥ 0.002, cosine 0.99) fit this gym, this model and this input size; another camera or model shifts them. What transfers is a rule set *relative to each stream*: a cut-off taken from the stream's own distribution (e.g. drop frames closer than a typical 0.5 s neighbour), vectors with the camera's mean removed, or a budget instead of a threshold. The fully general signal comes in round 2: the student's own uncertainty is defined by the model being trained, not by the footage. A VLM fits semantic filters ("frames with someone carrying a box", [search.md](search.md)), not near-duplicate removal.
- **Synthetic footage is busy all the time.** Smart Spaces' clips are 5 minutes of constant activity (dedupe keeps 93–99% of the busy scenes), unlike real CCTV, which is mostly idle. So M5 and M6 can't measure the biggest before-the-teacher saving on real footage: a motion filter and dedupe dropping idle hours before SAM3 sees them. Motion belongs there, as a filter; as a ranker after the teacher it failed in M5, because it ranks by whatever moves most (walking workers), not by the concept. Measuring it needs long real footage with idle stretches: [M7](../milestones/README.md) (D-46).
- **Cost.** SAM3 time per frame sets what a new concept costs: about 3 h for M5's 51,119 candidates. The shortlist (step 4) tried to cut it and failed (M6).

## 7. Later

- Text search beyond a shortlist ("people carrying boxes"): [search.md](search.md).
- **Crowds, after the rarity proof:** the "checked by a person" step is what crowds make expensive; a labelling-cost problem, not a selection one ([crowd_labelling.md](crowd_labelling.md)).
- The trained student becomes the cheap screener in step 1, which closes the loop in deployment.
