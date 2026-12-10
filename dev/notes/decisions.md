# Decisions

> Current truth only: rewrite an entry when it changes, delete it when it no longer holds. IDs stay stable because code and write-ups cite them, so they are grouped by topic, not numbered in order; gaps are fine.
> **Agreed** = the user said yes. **Proposed** = the agent recommends it and is waiting for a yes or no. **Open** = needs the user's call.
> A decision holds the rule and its reason. The numbers behind it live in the write-ups ([research findings](../research/README.md)), linked once.

```mermaid
flowchart LR
    A["Aim and order<br/>D-04 D-49 D-50 D-51 D-54 D-59 D-60 D-05 D-06"] --> S["Shape of the code<br/>D-01 D-02 D-03 D-07 D-15 D-18 D-22 D-23 D-56"]
    S --> DM["Data and store<br/>D-08 … D-14 D-24 … D-26 D-29 D-58"]
    DM --> T["Truth: test sets<br/>D-13 D-27 D-30 D-32 … D-34 D-42 D-55"]
    T --> L["The loop's method<br/>D-17 D-28 D-31 D-36 … D-41 D-44 D-47"]
    L --> M["Milestone scope<br/>D-46 D-52 D-53 D-57 D-62 D-63"]
    P["Process<br/>D-19 D-20 D-21 D-35 D-61"]
```

## Agreed

### Aim and order

**D-04 · The holy grail is the first goal.** Raw video in → frames worth labelling → labelled by teachers, checked by a person → small students, with numbers proving the selection helped. Everything else comes after it ([direction §4](direction.md#4-scope-and-order)).

**D-49 · The hard part is the teacher's errors and the cost of removing them, not clever selection.** After M6: every ranking from embeddings (kcenter, k-means, per-box variety, the text shortlist) lost to random or tied with it. The one win, repeated on three synthetic concepts, is simple: frames where the teacher saw the concept, with cameras taking turns; on M7's real busy camera it showed no edge over random and raised more false alarms on idle footage ([m7_students](../research/m7_students/README.md#verdict)), so the holy grail is still unproven on real footage (D-63). What moved results was label quality: at 1% rarity the teacher's errors dominated, and review by group won the loss back; the hard hat passed only once each hat went to one person. So selection stays simple unless a result says otherwise, and new work aims at turning the teacher's output into labels a person can trust for the least effort. **Tracks enter here, and a VLM as a judge of the teacher's boxes.** For a modifier (a hat on a person), the track is the unit a person checks ([review_by_exception](ideas/review_by_exception.md#check-by-track-not-by-frame-the-user-2026-12-04-after-the-hard-hat-recheck)). For presence it is context beside a per-frame check, since a box can go wrong part-way along a track and distant people can't be told apart ([measured in M7 2b](ideas/review_by_exception.md#measured-for-presence-m7-2b); the user, 2026-12-06). *Why:* M1–M6 went deep down one column (select → label → train) on synthetic data; this is what that column taught. The user's yes, 2026-12-05.

**D-50 · The capability map is a tree whose leaves carry their status, and scenarios pull which leaves get work.** The branches are what a user wants out of video, the record types of the [data model](data_model.md): spatial, identity over time, actions, scenes, plus the loop itself. Each leaf says measured (real or synthetic), thin, or unknown, and links its evidence. **A leaf exists only when a scenario, a measurement or an idea file names it**; no leaf is filled because it is empty. It lives in the [research findings](../research/README.md). *Why:* the user's "periodic table" intuition. The real periodic table could predict its gaps because an underlying law said what belonged in them, and Rin has no such law, so a free tree would grow without end. Its branches come from the data model, so they aren't invented. The user preferred a tree (a mind map) over a table, 2026-12-05.

**D-51 · A servant is built when a milestone's job pulls it, not ahead.** The VLM servant waits for its first job (judging the teacher's boxes, the vest, or action windows). Each job wants its own prompt and check, and the scenario decides which comes first. The vest's 251 checked crops are its first measurement, ready. The user's yes, 2026-12-05.

**D-54 · Stopping rule: no more single-round selection ablations on synthetic data unless a scenario needs that leaf.** *Why:* M5–M6 spent about 55 GPU hours on 270+ students on one synthetic dataset, and the answer stopped changing (D-49). *Cost:* the thinned hard-hat run and a dense synthetic concept are not run. The user's yes, 2026-12-05.

**D-05 · Actions are window classification.** We accept that action timing is only as precise as the window stride, and do not attempt VLM temporal localisation ([vlm_window_actions](ideas/vlm_window_actions.md)).

**D-06 · Mask2Former is parked.** Stuff classes (sky, road) come from YOLO semantic segmentation. Revisit for an in-house DINOv3-backbone model.

**D-59 · A general spatial tool is not a separate build: Rin's on-the-spot mode is the teacher stack run live (SAM3 for exact boxes and masks, a VLM for what things are and semantic questions), and everything it sees is stored for the loop.** It is S2's first half. Day one runs on the general stack; each use becomes candidates, and the distilled specialist takes over the common cases while unsure ones go back to the stack.
*Why:* a small model that does every spatial task in one pass trades each task for integration (Mirage, [processed_2026-12-07](brainstorms/processed_2026-12-07.md#mirage-as-looked-at)); the stack that does them well already exists as Rin's teachers. Storing everything links the two modes, prepared and on the spot. *Cost:* seconds per frame (unmeasured), a GPU or an API (footage leaves the machine, cost per frame, needs a network); collection without a check teaches the teacher's errors (D-49), and a model collects only what it detects, so frames where nothing was found are sampled on purpose (D-41). The user's yes, 2026-12-07.

**D-60 · The robotics boundary: Rin owns perception and the loop; a robot project owns motion, the map and simulation. Rin never drives a robot.** Rin hands over timestamped 2D per camera ([direction §4](direction.md#4-scope-and-order)), and later requests ("unsure here"), which the robot project may act on ([active_collection](ideas/active_collection.md)). **The first consumer is the user's FYP** (EEEE4077: a diff-drive robot, 2D LiDAR and camera, Nav2 MPPI, Gazebo Harmonic, ROS 2 Jazzy; path in direction §4): Rin's boxes and ids fill its camera-detector slot, which the FYP assumes solved. **Until its thesis is in (31 Mar 2027), they are linked by interface only:** no shared code, and no Rin work on the FYP's critical path.
*Why:* the FYP has fixed dates and puts detector training out of its scope; a narrow interface lets either side be swapped for ground truth or a mock, as the FYP's design already does. *Cost:* active collection waits until after the thesis. The user's yes, 2026-12-07.

### Shape of the code

**D-01 · Standardise the data, not the models.** The core is the data model, the store and provenance. Servants are thin, separate adapters with no shared base class and no common request type; a model's special abilities stay in its own servant's arguments. *Why:* v1's three-pillar contracts were about 60% of the SDK and the source of most bugs ([rin_v1.md](rin_v1.md)).

**D-02 · Runs are immutable; judgments are separate; "what is true now" is a query.** Every servant call writes a new run (records plus model, checkpoint, config, inputs); nothing is edited in place. Accept and reject go into a judgments table, per record, frame or time span. The training dataset is a query over runs and judgments. *Why:* removes v1's branches, commit, fork and id remapping (v1 CR-12, CR-32, Studio A1–A5, A8); provenance comes free.

```mermaid
flowchart LR
    R1["Run 1 · SAM3<br/>(immutable)"] --> Q{{"query"}}
    R2["Run 2 · SAM3, new prompt<br/>(immutable)"] --> Q
    J["Judgments<br/>accept / reject<br/>record · frame · span"] --> Q
    Q --> DS["Dataset now"]
```

**D-03 · Naming: Master and Servants**, as defined in [direction §3](direction.md#3-naming-master-and-servants).

**D-07 · Servants run as batch jobs, not daemons.** A job runs in its model's environment, reads a spec and cached frames from disk, writes raw outputs (arrays, plain files) into the run's temporary folder and exits, freeing the VRAM. The caller in the core environment builds the tables, checks them against the schema and files the run (D-23). The job never imports Rin, so model environments don't inherit the core's package versions. A long-lived process only for an interactive need (SAM3 clicks, VLM chat), when that need arrives. *Why:* v1's stale SAM3 prompts (CR-25) and VRAM-governor races came from long-lived services.

**D-15 · The toolkit is a Python library first**, driven from notebooks and a small command line. No HTTP API or web app of our own until a concrete need forces one (the viewer can't do something review needs, or another machine must call Rin).

**D-16 · A person checks in Rin's own check pages, not FiftyOne.** A check page is a small local web page made for one check: it shows exactly what that check needs (for M7, the frame, its ±2 s clip and the boxes to answer) and is driven by the keyboard and mouse, one key or click per box and one per frame. It reads what Rin gives it, and its answers come back as a run (`human.annotate`'s role); it is never the data model. Boxes first: clicks turned into masks by SAM3 come with S3's masks step, not before ([review_by_exception](ideas/review_by_exception.md#masks-and-panoptic-where-the-person-stays-the-user-2026-12-06)). *Why:* FiftyOne's class picker costs three clicks per box and has no class keys. With a judge routing a median of 3 open boxes per frame, the clicks dominated the check. The first page, M7's [quick check](../research/m7_test_set/quick.py), was "way way much better" at once; it is now Rin's `rin.check` ([docs/core.md](../../docs/core.md)), for any check of boxes on frames. Cheap checking also flips the order of planning: a test set is designed from the question, and the page is made to fit it, never shrunk to what a tool makes affordable to check (the cost of checking in FiftyOne had shaped M3–M6's test sets; [research findings](../research/README.md#the-loop-checking-turning-the-teachers-output-into-trusted-labels); the user, 2026-12-08). *Cost:* another kind of check (crops, tubelets) needs its own page, a few hundred lines; FiftyOne's browsing, filtering, grouping and embeddings panel are gone; research scripts from M3–M7 that built FiftyOne views no longer run (their runs stay traceable by id). The user's call, 2026-12-07.

**D-18 · Everything is written fresh; v1 is read, never copied.** v1 is a source of facts: gotchas, working settings, label lists, test cases ([rin_v1](rin_v1.md#worth-reading-v1-code-with-facts-in-it)). The user's engines (`sam3_engine`, `gemma_emb_engine`) are the clean API. *Why:* the user puts modular organisation first; copied code brings v1's shape with it.

**D-22 · Everything that produces data is a run, and every step has one shape:** `module.verb(m, inputs, **own_args) -> Run`, including ingest, sampling, filters, selection, set operations, exports, training, evaluation and a person's boxes. The Master only holds the store, judgments and queries. A servant is a caller in the core environment (real signature, checks arguments, no model imports) plus a job in the model's environment. *Why:* one provenance mechanism, and a typo fails before the GPU starts.

**D-23 · One folder per run, written once; no counters.** A job writes into a temporary folder and renames it into `store/runs/` as its last act, so a crashed job leaves nothing. Tables are DuckDB views over the runs' Parquet files; no file is rewritten. `run_id` is time + step + 4 random characters; records are keyed `(run_id, index)`. Judgments go in one new file per judging session. *Why:* v1's counters, remapping and whole-catalog rewrites (CR-12, 2.35 s per commit) can't happen.

**D-56 · `src/rin` is the research workbench, not the product. The user owns the workflows and the capabilities; the agent owns the API and the data model.**
- **What `src/rin` is:** the store, runs, servants, curation, viewer and labelling exist to run and measure experiments. Code moves into it from `dev/research/` when a second experiment needs it, and [docs/core.md](../../docs/core.md) describes it.
- **The product** (a general vision toolkit) is a separate, later build, written fresh from the findings as Rin was from v1 (D-18). Names may change then.
- **What the user owns:** direction, the scenarios, the workflows (how a person works with Rin, e.g. D-55's check) and the capability map (D-50).
- **What the agent owns:** the API and the data model, as execution bound by the decisions.

*Why:* a boundary drawn before the capabilities are known would sit in the wrong place. Owning an API the user doesn't write costs approvals and teaches little, while the workflows and capabilities are what the user must know (the user, 2026-12-06). This replaces M0's usage draft (deleted) and the user's ownership of the API and data model.

### Data and store

**D-08 · Records are Parquet, queried with DuckDB; features go in plain array files.** *Why:* v1's JSON catalog took 2.35 s per commit at 250k records; SQL replaces its five hand-written indexes.

**D-09 · The frame index is the join key; pts is stored beside it**, decoded from the container's real per-frame timestamps. *Why:* v1 matched float timestamps within a tolerance and silently lost frames (CR-30).

**D-10 · Geometry is normalised to [0, 1] in the store.** Pixels only at the edges (servant input and output, exporters, viewers). Media records carry width and height.

**D-11 · Keypoints are matched by name, never by position.** Goliath is not ordered like COCO (its wrists are points 62 and 41).

**D-12 · Exporters write each training framework's own format** (YOLO, COCO, RF-DETR, MOT). No generic dataloader.

**D-14 · Feature storage is selective.** Store CLS vectors and per-box pooled vectors; compute patch grids on demand, or cache them only for selected frames. *Why:* patch grids take megabytes per frame.

**D-24 · An image is a media with one frame.** One media table, one frames table, one instances table.

**D-25 · Classes are plain strings; boxes are four [0, 1] columns** `x0, y0, x1, y1`; masks COCO RLE; keypoints a list of `{name, x, y, score}`. No category table: a servant maps its prompts to class names in its own arguments.

**D-26 · Measure once, decide cheaply.** Expensive steps store everything above a low floor (SAM3's `score_floor`, every filter score). Thresholds and gates are applied later, in a cheap step or the dataset query, and saved in that run's config. *Why:* changing a gate never re-runs the teacher or re-decodes video.

**D-29 · Frame images are decoded once into a cache** (`store/frames/<media_id>/<frame_idx>.jpg`), the first time a servant needs them; safe to delete. *Cost:* JPEG is a second lossy compression, identical for every model.

**D-58 · A decision is a question with a fixed answer list about an instance, a frame or a span, with a probability per answer, and it follows the loop like a box.** E.g. "hard hat: yes / no / can't tell", "door: open / closed".
- **Teacher:** a VLM restricted to the options; the probabilities come from its scores over the options.
- **Check:** a person checks the unsure ones first ([review_by_exception](ideas/review_by_exception.md)); the checked crops calibrate the teacher, since a VLM's "80% yes" is not 80% right.
- **Student:** the cheapest one that passes on a checked set: first a small classifier on the detector's box, cut out and enlarged (v1's Pattern A, [class_labels_multi_labels](../rin_v1/docs/notes/schemas/class_labels_multi_labels.md)), so a deployment is a detector plus a tiny classifier per decision; a class in the detector when the answers are few (M6's "person with hard hat"); a head on stored per-box embeddings (D-14) only where one is measured to work. Not the embedding head by default: M6's failed (0.51 / 0.40 on hard hats, [m6_ppe_teacher](../research/m6_ppe_teacher/README.md)), since a small box covers a few DINOv3 patches and a helmet washes out, and it would put ViT-L on the edge device (audit 2026-12-07 §3.3, the user's yes 2026-12-08).
- **Data model:** a record type ([data_model](data_model.md#the-record-types-the-capability-maps-branches)), given a table when a scenario pulls it (D-50, D-51).

*Why:* M6's hard hat was already one, done by hand (as a detector class). Mirage showed the shape (a schema of options, answered with probabilities) inside a generalist; Rin's version is one question distilled on the user's footage. *Cost:* nothing until a scenario pulls it; then the VLM servant (D-51). The user's yes, 2026-12-07.

### Truth: test sets

**D-13 · Splits are made by recording, never by frame**, and a person checks the test set. *Why:* frames of one video are near-duplicates, so splitting by frame leaks; a test set labelled by SAM3 alone measures agreement with SAM3.

**D-27 · A complete frame, and what a judgment would mean.** A frame is complete when every object of the class on it has a correct box; a test set needs complete frames, because a missed object isn't a box anyone can reject. For the test set, completeness is a person's `done` tag (D-33). Judgments (accept or reject without replacing the run; the latest wins) are the design for when a step needs them ([data_model](data_model.md#judgments-designed-not-built)); none does yet.

**D-30 · The test set is a random sample of test footage, never curated, and a person checks every frame.** Empty frames stay in. *Why:* a curated test set rewards the method that curated it; empty frames are where false alarms show.

**D-32 · The test set comes from footage the pool never saw, spread over several recordings so it isn't one event.** *Why:* MEVA's first test window was one event (a seated assembly), unlike the pool ([m3_sam3_test_day](../research/m3_sam3_test_day/README.md)). As applied: MEVA's five windows ([heavy_data](heavy_data.md)), Smart Spaces' scenes ([m5_datasets](../research/m5_datasets/README.md#splitting-it-scenes-and-warehouses)). On real footage the parked rule for test draws applies ([parked debt](milestones/README.md#parked-debt)).

**D-33 · The checked test labels are one `human.annotate` run, started from a model's or a dataset's boxes, with suspect frames flagged.** The check (`rin.check`) starts from boxes above a gate and marks boxes where code finds a suspect (`human.suspects`: the same spot on many frames, a near-duplicate). The person checks marked frames first, then every frame, answers, fixes, deletes and draws, and approves each. **A frame is complete when it is in that run's frame set.** *Why:* one run holds the truth. Without flags, the first check kept 99.4% of SAM3's boxes, including bags boxed as people; with them, the errors were caught ([m3_checked_test_set](../research/m3_checked_test_set/README.md)). **Lesson from M6** (audit 2026-12-04 §1.1): a check where an untagged item means "no" leaves misses that look like answers; a test check asks for an explicit answer per item, or is rechecked per object (per worker, per track).

**D-34 · Ambiguous crowds are ignore regions in the test set, decided before any result.** Where a person can't tell people apart, they draw one `crowd` box instead of guessing; a `person` box drawn inside it is kept, as someone the person could tell apart. Scoring treats the crowd box as COCO's `iscrowd`: a detection matching a person box counts, and the crowd box only absorbs detections that match nobody. The same holds for `unsure`. *Why:* scoring against guesses adds noise that can swamp the difference between methods. Keeping the people inside (the user, 2026-12-06; until then filing removed them): in M7's test frames, a crowd box over the far band covered 16 of Gemini's person boxes, 6 of them on tracks lasting 18–82 s, and removing them would leave the farthest people, the hardest ones, never measured ([the finding](../research/m7_test_set/README.md#2c--the-check)). Scoring uses pycocotools, since Ultralytics' validation ignores `iscrowd`.

**D-42 · A dataset's own labels enter the store as a run, and are where a person's check starts, not the truth.** *Why:* Smart Spaces boxes objects hidden behind other objects ([m5_stock_teacher](../research/m5_stock_teacher/README.md)).

**D-55 · A test set's check may use an AI judge, but the AI routes attention and never answers in the view; a person decides every frame.**
- **The AI's answers go to a file, never into the view.** It judges each candidate in a file of its own, and that file is its record.
- **How the view starts:** from SAM3's boxes above the gate (D-33).
- **What the judge confirms:** the box stays `person`.
- **What comes to the person blind:** any box the judge doubts (says no or unsure), any hint it says yes to, and any person it says SAM3 missed shows as `unanswered`. There is no default and the judge is hidden. Frames with one are tagged `check`.
- **Filing:** only the person's `done` files a frame, and the run records the judge in `assisted_by`.
- **The judge is Sonnet,** run as subagents (the user, 2026-12-06).

*Why:* in the first trial, Gemini's answers were applied into the view. The person kept all of them, and seen blind reversed 25 of the 35 boxes where Sonnet disagreed. Neither judge's confident answers are a filter: where they disagreed, Gemini was right 10 times and wrong 5, Sonnet 5 and 8. But Sonnet's doubt is a signal: 17 of its 19 unsure boxes were crowds that Gemini had boxed one by one ([the blind look](../research/m7_test_set/README.md#2c--the-check)). The boxes both judges agreed on held 9 times out of 10.

*Cost:* a box the judge confirms still starts as `person`, the same anchoring as D-33. It is not measured as small: the blind look spot-checked 5 such boxes (all held; audit 2026-12-07 §2.6), and the recheck showed the starting state decides the crowd edge (11 confirmed boxes inside crowds stayed `person`, and went into the crowd when started open; [2e](../research/m7_test_set/README.md#2e--the-recheck-the-same-30-frames-checked-again-m7-close-2026-12-08)). A person no model proposed is found only if the person looks for one (the clip).

### The loop's method

**D-17 · The holy grail's test: a concept with a gap, and a pass rule.** The concept is one stock yolo26s can't detect, so the curve has room to climb: an object COCO lacks, a modifier on a COCO class, or a COCO class in a domain stock wasn't trained on (such as thermal). Rarity strengthens the test but isn't required (the user, 2026-11-28). The concept is visible in one frame ([where_distillation_pays](ideas/where_distillation_pays.md)). **Pass:** curated selection reaches random's test AP with half the labels or fewer. The student is YOLO, with RF-DETR as the fallback. *Why:* person in the MEVA gym, where stock already scores 0.629 and students gain at most 0.03, couldn't show any difference ([m4_first_curve](../research/m4_first_curve/README.md)). Results per concept: [research findings](../research/README.md).

**D-28 · Selections are ranked; budgets are prefixes.** Each selection writes up to `n_max` frames in order; budget N takes the first N. *Why:* nested budgets give smoother curves, and one list per method and seed serves every budget.

**D-31 · Students pick their checkpoint on a fixed val split: whole recordings from the pool's own site that neither pool nor test uses, empty footage included.** Ingested as `split="val"` so selection never sees them; labelled by the teacher, unchecked, built by the pool's chain; val picks `best.pt` and never scores anything. Every method, seed and budget uses the same val. *Why:* the test set would leak; carving val from the N frames splits by frame and shrinks budgets; val clips seconds from pool clips flatter memorising checkpoints; without empty footage `best.pt` pays nothing for boxes on empty frames (audit 2026-11-27 §1.3). As applied: [m4_selection](../research/m4_selection/README.md), [m5_pool](../research/m5_pool/README.md#runs).

**D-36 · `sam3.concept` stores SAM3's detector box, not the box around the mask** (masks are still stored). *Why:* a two-piece mask spans two people and the floor between them, at scores up to 0.94; the detector box sits on one ([models/README.md](models/README.md)).

**D-37 · The teacher labels every pool and val candidate once, not only what a selection picked.** Training datasets are subsets taken by query. *Why:* a selection method can change without re-running SAM3, and round 2's mining needs the teacher's labels on frames nobody picked.

**D-38 · Selection works per camera, with the cameras taking turns.** Each method ranks one camera's candidates; the lists are merged in turns, in an order shuffled by the seed. Random works the same way, so methods differ only in the order within a camera. Vector methods use Euclidean distance on raw CLS vectors (unchanged by subtracting the camera's mean). When the pool has more cameras than the budget, the vector methods rank the whole pool (`scope="pool"`); random in turns stays per camera. *Why:* two cameras' vectors sit far apart, so a joint selection would share the budget by how spread out each camera happens to be; unstratified random drew 17 to 8 frames across two cameras at 25 (audit 2026-11-27 §1.5). Turns are also half of the one selection that wins (D-49).

**D-39 · Training labels are the teacher's boxes at or above the concept's gate, unchecked, no size gate, same-spot boxes kept, near-duplicates (IoU ≥ 0.7) reduced to the higher score.** The gate for people and forklifts is 0.5 (D-47 for others). *Why:* 0.5 is the knee on MEVA's checked test; a size gate would drop the 10% of people 20–40 px tall; in a busy hour same-spot boxes are seated people ([m4_training_labels](../research/m4_training_labels/README.md)). *Cost:* the teacher's errors stay in training; at rarity they dominate (D-49).

**D-40 · The student recipe, the same for every method, seed and budget:** yolo26s from the stock COCO checkpoint, `imgsz` 1280, batch 8, 50 epochs, no early stop, best epoch on val (D-31). A set under 500 frames is repeated until an epoch shows exactly 500 images (`epoch_images=500`), so every budget trains the same ~390 optimizer steps. The optimizer is stated, never `auto`: AdamW, `lr0` 0.002, momentum 0.9, `warmup_bias_lr` 0.1. *Why:* one fixed recipe, so the curve compares frames, not training; repeats because small budgets otherwise stopped while still learning ([m5_recipe](../research/m5_recipe/README.md)); gentle because more steps made M4's students worse; the bias warm-up because without it a sparse set's score depended on the training seed's luck (0.10–0.44 AP50 for the same frames, [m6_curve 4a](../research/m6_curve/README.md#4a-the-seed-check)). *Cost:* verdicts hold for this student (larger models parked); each run about 12 min.

**D-41 · The pool holds quiet footage, and nothing drops quiet frames after the teacher.** The chain is sample, DINOv3, dedupe 0.99 (a quiet stretch shrinks to a few frames). The same chain builds val. *Why:* without empty frames in training, M4's students boxed ghosts on empty test frames; real CCTV is mostly empty. As applied: [m4_selection](../research/m4_selection/README.md), [m5_pool](../research/m5_pool/README.md). What filters idle hours *before* the teacher is D-46's question.

**D-44 · The loop has two selections: before the teacher and after it.** *Before* decides what the teacher sees, and its job is the teacher's cost. *After* decides which labelled frames a person checks and the student trains on, and its job is the student's score per checked frame; reading the teacher's labels is allowed there. The holy grail's question is mostly the second. *Why:* SAM3 labelled M5's 51,119 candidates in about 3 h, so its time isn't the scarce part; a person's check is ([m5_curve](../research/m5_curve/README.md)).

**D-47 · The training gate is set per concept, at the knee of precision on pool frames, and checked on the test.** 0.5 for people and forklifts (D-39); 0.3 for the Transporter (SAM3 is never confident about it, [m6_stock_teacher](../research/m6_stock_teacher/README.md)); the hard hat's rule is in [m6_ppe_teacher](../research/m6_ppe_teacher/README.md). *Why:* every selection method gets the same labels, so the gate moves the curve's level, not the comparison. *Cost:* about 300 pool frames per concept looked at.

### Milestone scope

**D-46 · Before the teacher, on real footage: what idle hours cost.** The teacher labels the footage once at the highest sampling rate (the reference). Each step before it (the sampling rate, read off the reference; the motion filter; dedupe; alone and chained; fixed thresholds against thresholds from each stream's own distribution) is scored by two numbers: the share of frames the teacher is spared, and the share of the concept's appearances that keep at least one frame. An appearance must last 2 or more sampled frames, so the teacher's flickers don't count (audit 2026-11-30 §4.3). Motion is measured per block or at a high percentile beside the mean (§3.4). Also measured: how often motion fires on frames the teacher calls empty (light, weather, noise). The text shortlist is not a step: it failed for a reason footage doesn't change ([m6_shortlist](../research/m6_shortlist/README.md)). **Result:** a cost table per hour of footage. *Why:* synthetic footage is busy all the time, so the biggest saving real CCTV offers, idle hours dropped before the teacher, was never measurable. *Cost:* the teacher over the reference once; hours of footage fire four parked-debt rows (ingest decodes to count, no seeking, frame cache size, motion not scaled by time), fixed when hit. In M7 it is one step of the scenario (D-53).

**D-52 · M7's footage is LTD, Aalborg's long-term thermal harbour camera (CC BY 4.0), probed before it is downloaded.** First a handful of clips across day, night and weather, to measure whether SAM3 sees people and vehicles in thermal at all, and how stock yolo26s does; only then the rest. If SAM3 can't see in thermal, that is itself a finding (a domain where the teacher fails), and the footage falls back to Ocean Networks Canada or MEVA. *Why:* the [desk search](../research/m7_datasets/README.md): the only candidate meeting all five needs (real, long, open, a likely gap, idle stretches); no open real industrial footage exists. The user's yes, 2026-12-05, with the probe first.

**D-53 · M7 runs one real scenario end to end on LTD, and M8 closes the loop on the same footage.** M7:
1. the probe (D-52);
2. pool, val and test split by days, with a test set checked per frame, tracks as context (D-49);
3. D-46's cost table, as one step;
4. a round-1 student, scored on AP and on false alarms per idle hour, picking its checkpoint on a val built from the concept's own frames (M6's hard hat reused the Transporter's val, which was 93% one warehouse's Transporter frames; audit 2026-12-04 §1.4).

*Why:* only people on MEVA had ever been trained from real footage. D-46 alone pays the download and SAM3 on real footage and then trains nothing (the auditor's §4.3). *Cost:* M7 grows from a cost table into a full curve, plus a person's checked test set; the M5–M6 code mostly carries over. The user's yes, 2026-12-05 (D-46 alone, without students, was the other option). M8 was round 2 on the same footage until D-57.

**D-57 · Every milestone names the scenario it moves, and M8 is chosen from the scenario list.**
- **The list:** the scenarios in [direction](direction.md#what-the-product-should-do-the-scenarios) are the product, as the user owns it (D-56). Each milestone file names its scenario, and each milestone close records where every scenario stands.
- **M8:** picked once the user has settled the list. S2 (point and track live, handing off to the edge) is favoured, because it reuses all of M7 and moves identity over time, which has nothing measured.
- **Round 2 of the loop** (D-53's old M8) is M9 (D-63).

*Why:* the user's recurring worry that Rin deepens one pillar while the product is general. A list checked at every milestone makes drift visible on paper instead of a feeling. Distillation stays central: S2's hand-off and S6's tracker are distillation's next uses (the user, 2026-12-06).

**D-62 · M8 is S2's hand-off on a known class (person), offline, on JRDB's train split.** JRDB is a robot's own cameras (Stanford's JackRabbot) moving among people indoors and outdoors, 27 sequences, with every person's 2D track labelled, so identity is scored against existing truth instead of a person's check. The user holds Monash's permission to use it (emails, 2026-12-09); the copy is theirs ([heavy_data](heavy_data.md#jrdb-m8)). *Why:* no robot yet, and waiting for the FYP's (after 31 Mar 2027) stalls S2 by months; LTD's people are too small to check identity on ([m7_test_set 2b](../research/m7_test_set/README.md#2b--tracks-to-check)); MEVA's cameras don't move. *Cost:* not the user's own footage: their phone clips at robot height, or the robot's camera once built, re-run the measurement later. The user's choice, 2026-12-09.

**D-63 · M8 is a side milestone; M9 returns to the loop on real footage.** M8 moves S2's hand-off (the perception slot the FYP robot needs, D-60), not the holy grail: the 2026-12-07 audit's feasibility cuts took live use, storing for the loop, the VLM and distillation out of it. So M8 ends at step 3 (the hand-off answer); its export step is [parked](milestones/README.md#parked-debt) until the FYP's board exists. **M9 is the loop:** D-17's pass on real footage, which no milestone has shown yet (M7: no edge over random on a busy camera), and a first Round 2 (mining where the students disagree with the teacher), which has never run. *Why:* the holy grail comes first (D-04); M8 was picked before its cuts removed the reason for picking it, and the gap was noticed only at the 2026-12-09 audit. *Cost:* S2's export and device speed wait for the board. The user's call, 2026-12-09.

**Closed scope** (kept so citations resolve; the content lives in the write-ups):
- **D-43:** M5's test scenes, 2025 Warehouse_015 and 2026 Warehouse_020 (W022 unused). See [m5_datasets](../research/m5_datasets/README.md#splitting-it-scenes-and-warehouses).
- **D-45:** M6's scope: the Transporter, then the hard hat (vest parked), same pool, val and recipe as M5. See M6's write-ups in the [research findings](../research/README.md).
- **D-48:** dropped the Gemma shortlist from M7, now folded into D-46.

### Process

**D-19 · Milestones are planned one ahead.** Only the next milestone gets a detailed file. *Why:* v1's plans ballooned before the first loop ran.

**D-20 · `uv` manages every environment**, one venv for the core and one per servant; system FFmpeg replaces what conda provided.

**D-21 · One gitignored `workspace/` holds everything heavy and local** (`media/`, `checkpoints/`, `store/`); the root layout is in [CLAUDE.md](../../CLAUDE.md#where-things-live).

**D-35 · An audit's deferred findings live in parked debt, not in the report.** At triage, each finding kept for later becomes one parked-debt row (what, trigger, link). *Why:* milestone starts read parked debt only, never old reports.

**D-61 · Checking the agent's work: audits for intent, the hard rules held by the agent, no per-turn verifier.**
- **Hard rules** (git writes, `vendors/`, `dev/rin_v1/`, deleting a person's work in `workspace/store` without the user's yes) are the agent's to keep ([CLAUDE.md, Rules](../../CLAUDE.md#rules)); no code guard enforces them. A guard (a PreToolUse hook plus an end-of-turn snapshot check) ran for a day and was removed on the user's call: in that time it refused one deletion of a practice check and one edit whose text only mentioned `rm`, and flagged the user's own commits twice, but caught no slip by the agent.
- **Intent** is checked by the outside audit, now also inside the milestone: the agent marks the step where a wrong assumption costs most, and stops there for the user to run it ([CLAUDE.md, Audits](../../CLAUDE.md#how-we-iterate)).
- **After compaction,** a hook re-injects the current intent (state.md's Next and Waiting, the running milestone's head), since a summarised session loses nuance first.

*Why:* a fresh-context LLM checking each turn's claims costs tokens on every check, shares the agent's blind spots, and checks claims, not intent; drift here got expensive over days (M3 and M4 reopened after their audits; M7's 6 h curve planned before steps 2–3 measured anything), not within a turn. *Cost:* a slip on a hard rule is caught only by the user (`git status`, and `dev/scripts/backup_human_runs.sh` for a person's work). The user's calls, 2026-12-07.

## Proposed

None right now.

## Open

None right now.
