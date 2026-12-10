# Research: what Rin knows

Two layers:
- **This page, the findings:** what is known, organised by what a user wants out of video, not by when it was measured. Each finding gives its claim, how solid it is, and the write-ups that prove it.
- **The write-ups** (one folder each, [listed below](#write-ups)): the lab notebook. Each holds the question, the setup as run ids from `workspace/store/`, small result tables and plots, and the verdict. Write-ups are frozen once their milestone closes, so every number stays traceable. A new result gets a new write-up and updates this page.

## The map

The tree is the capability map (D-50). Branches are the data model's record types; a leaf exists only when a scenario, a measurement or an idea names it. **Status:** ✅ solid · 🟡 thin (one concept, small margin, or one dataset) · ❌ measured and failed · ❔ unknown. *(syn)* means measured only on synthetic footage.

```mermaid
mindmap
  root((Rin: raw video to small models))
    Spatial, one frame
      New object ✅ syn
      Modifier on a person
        Hard hat 🟡 syn
        Vest ❌ teacher, waits on a VLM
      Rare at 1% 🟡 syn
      COCO class, stock already good ✅ real, no gain
      COCO class, odd domain: thermal 🟡 real, one camera
      Dense and counting ❔
      Augmented or refined concept ❔ the user's, 2026-12-05
      Precise masks ❔
    Identity over time
      Tracks as checking context, not unit 🟡 real, one camera
      Tracker tuned for edge 🟡 real, one grid on JRDB
      SAM3 holds a pointed person 🟡 real, JRDB
      Hand-off of a pointed person to the edge 🟡 real, JRDB: between pass and fail
        Holding the id between SAM3's looks ❔ open
    Actions
      VLM window labels ❔ idea
      Cheapest action student ❔ idea
    Scenes and search
      Frame text search ❌ for small objects
      Scene-level concepts ❔
    The loop
      Before the teacher
        Dedupe ✅
        Shortlist from frame vectors ❌
        Idle footage dropped 🟡 real, one camera
      After the teacher
        Teacher saw it, cameras in turns ✅ syn
        Teacher saw it, busy real camera ❌ one camera: no edge, more false alarms
        Selection from the action side ❔ the user's, 2026-12-05
        Embedding rankers ❌
      Check
        SAM3 first, a person corrects ✅ real
        Review by group 🟡 syn
        AI routes, a person decides 🟡 real, one test set
      Round 2, mining disagreements ❔ never run, M9
      Real footage end to end 🟡 LTD thermal, one camera
```

## Findings by branch

### Spatial: does a student learn a concept from the teacher alone?

| Finding | Status | Evidence |
|---|---|---|
| **On a class stock already detects well, distillation gains nothing worth measuring.** Person in the MEVA gym: stock 0.629 mAP50-95; students on SAM3's labels reach at most 0.661, mostly on small people, and add boxes on empty frames | ✅ real | [m4_first_curve](m4_first_curve/README.md) |
| **A concept COCO lacks is learned from the teacher's unchecked labels.** Forklift: stock 0.36 AP50, SAM3 0.89, students 0.81 from 500 random frames, 0.905 from 250 selected. Transporter: stock blind, students pass with a low-confidence teacher (gate 0.3) | ✅ syn | [m5_stock_teacher](m5_stock_teacher/README.md), [m5_curve](m5_curve/README.md), [m6_stock_teacher](m6_stock_teacher/README.md), [m6_curve](m6_curve/README.md) |
| **A modifier is learned easily.** Hard hat: 25 random frames lift stock's 0.46 to 0.77 AP50; every other person is a free negative | ✅ syn | [m6_hat_curve](m6_hat_curve/README.md) |
| **A modifier's teacher depends on the modifier.** Hard hat: SAM3 "hard hat" + a placement rule passes (0.88/0.88). Vest: SAM3 + rule 0.79/0.75 and a concept head fail; a VLM is untried | 🟡 syn | [m6_ppe_teacher](m6_ppe_teacher/README.md) |
| **In thermal, the teacher sees people and stock doesn't**: on LTD's own (unchecked) labels SAM3 scores 0.70–0.84 AP50, stock 0.48–0.68, in every month; both fall from January to August (drift); SAM3's misses are the tiniest, most distant people in summer and fog | 🟡 real, a 300-frame probe | [m7_ltd_probe](m7_ltd_probe/README.md) |
| **On thermal, students on the teacher's unchecked labels beat stock from 25 frames.** LTD people, 312 checked frames: stock 0.608 AP50 (0.36 at night); students 0.81–0.83 at 25 frames, 0.91 at 500 (0.92 at night, above SAM3's 0.81); every paired interval above 0, seed luck included, under both crowd-edge truths. At SAM3's own box floor (0.1) the 500-frame students are 0.04–0.07 below their teacher | 🟡 real, one camera, new days of a seen scene | [m7_students](m7_students/README.md) |
| **At 1% rarity the teacher's errors dominate the picks**: its false alarms don't thin out with the concept | 🟡 syn, one concept, rarity made by thinning | [m6_curve 4d](m6_curve/README.md#4d-the-rarity-arm) |

### The loop: before the teacher (the teacher's cost)

| Finding | Status | Evidence |
|---|---|---|
| **Cheap filters remove almost nothing on busy footage**: no blurred or badly exposed frames; motion ≥ 0.002 keeps 98% of a busy hour | ✅ real (MEVA) | [m2_filters_dedupe](m2_filters_dedupe/README.md) |
| **Whole-frame vectors on a fixed camera mostly encode the camera**: two random frames of one camera sit at cosine 0.95 | ✅ real | [m2_filters_dedupe](m2_filters_dedupe/README.md) |
| **Dedupe at 0.99 removes copies, not a budget**: keeps 80% of M5's pool, 93–99% of busy synthetic scenes, 28–40% of quiet ones | ✅ | [m2_filters_dedupe](m2_filters_dedupe/README.md), [m5_pool](m5_pool/README.md) |
| **A shortlist from frame vectors fails**: the best kept 64% of SAM3's Transporter frames in val's top 25%, not the 90% needed; a frame's mean vector dilutes a small object | ❌ syn | [m6_shortlist](m6_shortlist/README.md) |
| **On real footage, a motion cut before the teacher moves its budget onto people.** On 8 LTD days at 1 fps, 0.2 fps plus block motion over 1 s (≥ 0.071) spares 87.7% of frames and keeps 97% of moving appearances; 79.3 points of that are the rate alone, and the motion cut spares 41% of what 0.2 fps keeps (37% on step 4's pool, quiet frames added back). At 98% kept it sends the teacher 30% fewer frames than the rate alone. At the same cost as the rate alone, it keeps 40% more frames with a person and a fifth as many empty ones, and it drops most idle clips whole. Dedupe adds little below 1 fps. It pays on still and brief appearances, which a person's look says are mostly real, small people, and it drops the quiet frames D-41 wants in the pool | 🟡 real, one camera, threshold picked on the frames it was scored on | [m7_cost](m7_cost/README.md) |

### The loop: after the teacher (which frames a person checks and a student trains on)

| Finding | Status | Evidence |
|---|---|---|
| **Frames where the teacher saw the concept, cameras in turns, beat random.** Forklift: 100 such frames beat random's 500. Transporter: 100 beat 500. Hard hat: 250 beat 500 by +0.019 [+0.004, +0.037]. Skipping empty frames carries most of it; turns add the rest | ✅ syn, three concepts | [m5_curve](m5_curve/README.md#what-it-shows), [m6_curve](m6_curve/README.md), [m6_hat_curve](m6_hat_curve/README.md) |
| **On a busy real camera, picking teacher-seen frames gains nothing measurable, and costs false alarms on idle footage.** LTD people (83% of the pool has a person): about +0.02 AP50 up to 100 frames with every interval (clips and seeds resampled) including 0, gone once people under 16 px are left out, random ahead at 250; at 500 frames, 9.6 judged false alarms per idle hour against random's 0.8 (seeds 1.9–19.9), since it never trains on an empty frame (D-41). A first run's larger gain came from turns per day (audit 2026-12-07 §2.3) | 🟡 real, one camera; idle check 3 seeds, one person | [m7_students](m7_students/README.md#false-alarms-on-idle-clips-4d) |
| **The win is per frame, not per box**: per box the picks lie close to random, so in a person's checking time the saving is smaller than "a fifth of the frames" | ✅ syn | [m5_curve](m5_curve/README.md#what-it-shows) |
| **Rankers on embeddings lose or tie**: kcenter, k-means, centred vectors (M5), per-box variety in equal shares (M6) | ❌ syn | [m5_curve](m5_curve/README.md), [m6_curve 4c](m6_curve/README.md#4c-varied-objects-per-box) |
| **Motion as a ranker after the teacher fails**: it ranks whatever moves most, not the concept | ❌ syn | [m5_curve](m5_curve/README.md) |
| **On a two-scene pool, kcenter and k-means reach the small scene above random's rate** (selection properties, before any curve) | ✅ real | [m4_selection](m4_selection/README.md) |

### The loop: checking (turning the teacher's output into trusted labels)

| Finding | Status | Evidence |
|---|---|---|
| **SAM3 first, a person correcting, beats either alone.** SAM3 at 0.5 finds 94% of the people a person boxes blind; the blind person misses about a tenth. Checking means deleting about 1 box in 10–20 | ✅ real | [m3_pilot](m3_pilot/README.md) |
| **SAM3's errors on real footage are objects, not people**: bags and coats on the bleachers, on the same spot all window; flags for suspects make a person catch them | ✅ real | [m3_checked_test_set](m3_checked_test_set/README.md) |
| **The training gate is set per concept at the precision knee**: 0.5 for people and forklifts, 0.3 for the Transporter | ✅ | [m4_training_labels](m4_training_labels/README.md), [m6_stock_teacher](m6_stock_teacher/README.md) |
| **Rejecting the teacher's boxes by group fixes rarity**: 125 boxes shown removed 99% of SAM3's errors at 1% and won back most of the loss; the free same-spot rule does much of it too | 🟡 syn; never compared with cheaper baselines (audit 2026-12-04 §1.3) | [m6_curve 4e](m6_curve/README.md) |
| **When checking is cheap, a test set can be made for the question instead of shrunk to what is affordable to check** (the user, 2026-12-08). M7's 312 frames were checked in a page made for that check, with Sonnet's "unsure" pointing the person at doubtful boxes, a blind look at the disputes, and a crowd box for what can't be told apart, and the person trusts the result. Before it, the cost of checking in FiftyOne shaped the test sets: the first check kept 99.4% of SAM3's boxes (D-33), M6's "no tag means no" left 16 of 56 workers tagged both ways ([m6_hat_test](m6_hat_test/README.md)). So the M3–M6 test sets are weaker: wide margins (students against stock) survive that, small ones (+0.02 to +0.05) may not. Starting from the teacher's boxes is kept: it helps the person more than it sways them (the user, 2026-12-08). Drawing blind is no gold standard to measure a lean against, since a blind person misses about a tenth ([m3_pilot](m3_pilot/README.md)), and crowds drawn from scratch are slow; a lean was spot-checked on 5 blind controls only. What remains is box edges: 594 of M7's 737 people are SAM3's boxes kept as they were, so SAM3's mAP50-95 on that test is an upper bound. **Checking the same 30 frames again agrees on clear people (6 differ against 67 agreed) but not on the crowd edge:** 31 people kept inside crowds the first time went into the crowd the second, which lifts every model's AP50 by 0.05–0.13 there, while the comparisons hold ([2e](m7_test_set/README.md#2e--the-recheck-the-same-30-frames-checked-again-m7-close-2026-12-08)) | 🟡 one test set, 30 frames rechecked | [m7_test_set](m7_test_set/README.md), [parked debt](../notes/milestones/README.md#parked-debt) |
| **For presence, a track is the check's context, not its unit**: on M7's test frames one answer per track would take about half the answers per box, and a track's box can drift onto a second person mid-track, which one yes/no misses. One answer per track pays for a modifier (M6's hard hat: 56 sheets for 616 tiles) | 🟡 real, one camera | [m7_test_set 2b](m7_test_set/README.md#2b--tracks-to-check) |
| **SAM3 holds a pointed person on a moving robot's cameras, at a look every 3rd frame, and its looks stay right when sparse.** JRDB test, 532 targets: on target 0.897 per target (picked on dev), on another person 2.7% of visible frames, on a bystander 1.8% of the frames the target is out of view. On the frames it looks at, 0.91 from every 3rd to every 15th frame; what decays between looks is the held box. It sometimes finds the target again on its own (the pointed frame stays in its memory): 27 of 84 lost ≥ 1 s come back | 🟡 real, one dataset (JRDB), one GPU | [m8_sam3](m8_sam3/README.md) |
| **A cheap edge pair re-anchored by SAM3 holds the person at a fraction of SAM3's looks, but not yet at one look a second.** yolo26s + ByteTrack (`track_thresh` tuned to 0.3 on dev), letting go whenever SAM3 looks and sees no one: at SAM3 every 0.5 s, −0.048 on target against SAM3 alone at the live rate with 38% of its looks; at 1 s, −0.080 (0.817, where SAM3's held box gets 0.598); on a bystander while the target is hidden +0.043 at 1 s. The limit was the tracker (the stock threshold drops partly hidden people), not the detector (0.95 of visible frames boxed); what is left is the id lost between looks. Followers by position or OSNet appearance don't recover it (the fingerprint separates people only partly, AUC 0.89) | 🟡 real, JRDB, between the agreed pass and fail | [m8_edge](m8_edge/README.md) |
| **An AI judge routes a person's attention; its answers are not a filter** (D-55): on M7's disputed boxes, confident answers were right 10 / wrong 5 (Gemini) and 5 / 8 (Sonnet); Sonnet's "unsure" marked crowds 17 times in 19; answers applied into the view were kept by the person, who reversed 25 of 35 seen blind | 🟡 real, 45 boxes | [m7_test_set 2c](m7_test_set/README.md#2c--the-check) |
| **A check where "no tag" means "no" leaves misses that look like answers**: 16 of 56 workers were tagged both ways; a per-worker recheck fixed it, and the hard hat's verdict moved with it | ✅ | [m6_hat_test](m6_hat_test/README.md) |

### The student's recipe

| Finding | Status | Evidence |
|---|---|---|
| **Small budgets need repeats to train fully** (25 frames 0.23 → 0.53 AP50) | ✅ syn | [m5_recipe](m5_recipe/README.md) |
| **More optimizer steps made person students worse** | ✅ real | [m4_first_curve](m4_first_curve/README.md) |
| **Without the bias warm-up, a sparse set's score is the training seed's luck** (0.10–0.44 AP50 on the same frames) | ✅ syn | [m6_curve 4a](m6_curve/README.md#4a-the-seed-check) |
| **Holds for one student, yolo26s** (larger sizes and RF-DETR parked) | — | [parked debt](../notes/milestones/README.md#parked-debt) |

### Footage

| Finding | Status | Evidence |
|---|---|---|
| **Public datasets ship frames someone already selected**; no open, real, long footage exists for industrial scenes; real long footage is published in nature, farming and thermal imaging | ✅ two searches | [m5_datasets](m5_datasets/README.md), [m7_datasets](m7_datasets/README.md) |
| **MEVA holds rare states only as activities** (rates measured), useful for actions later | ✅ real | [m5_candidates](m5_candidates/README.md) |

## Write-ups

The lab notebook, by milestone.

| Write-up | Question |
|---|---|
| [m2_filters_dedupe](m2_filters_dedupe/README.md) | What do cheap filters and DINOv3 de-duplication leave of the pool? |
| [m3_sam3_test_day](m3_sam3_test_day/README.md) | What does SAM3 find on the test footage, and what does it cost? |
| [m3_pilot](m3_pilot/README.md) | How good is SAM3 against a person's own blind boxes? |
| [m3_checked_test_set](m3_checked_test_set/README.md) | What did a person change to make the test set true, and how reliable is it? |
| [m4_training_labels](m4_training_labels/README.md) | Which of SAM3's boxes should train the student? |
| [m4_selection](m4_selection/README.md) | What do the three selection methods pick from the pool? |
| [m4_first_curve](m4_first_curve/README.md) | Does a student learn from SAM3's unchecked labels, and does it improve with more frames? |
| [m5_candidates](m5_candidates/README.md) | Does MEVA hold a rare concept for M5, found from footage facts only? |
| [m5_datasets](m5_datasets/README.md) | Which public dataset has long fixed-camera video with a concept stock YOLO lacks? |
| [m5_stock_teacher](m5_stock_teacher/README.md) | Is stock yolo26s weak on forklifts, and is SAM3 good enough to teach them? |
| [m5_pool](m5_pool/README.md) | Do sample, DINOv3, dedupe and SAM3 give a usable pool and val on Smart Spaces? |
| [m5_recipe](m5_recipe/README.md) | Does the student recipe train every budget fully, from 25 frames to 500? |
| [m5_curve](m5_curve/README.md) | Does selecting frames beat random on forklifts, per checked frame (D-17)? |
| [m6_transporter_test](m6_transporter_test/README.md) | A person-checked test set for the Transporter on W015 |
| [m6_stock_teacher](m6_stock_teacher/README.md) | Is stock blind to the Transporter, and can SAM3 teach it, with which prompt? |
| [m6_shortlist](m6_shortlist/README.md) | Can a ranking from frame vectors spare SAM3 most of the pool before it runs? |
| [m6_curve](m6_curve/README.md) | On the Transporter: training luck, selection from SAM3's labels, varied objects, rarity, review by group |
| [m6_ppe_teacher](m6_ppe_teacher/README.md) | Which teacher tells per person box whether they wear a vest or a hard hat? |
| [m6_hat_test](m6_hat_test/README.md) | The hard-hat test on W020: stock's gap and the teacher |
| [m6_hat_curve](m6_hat_curve/README.md) | The hard-hat curve: distillation and selection on a modifier |
| [m7_ltd_probe](m7_ltd_probe/README.md) | Does SAM3 see people in LTD's thermal footage, and how does stock do? |
| [m7_datasets](m7_datasets/README.md) | Which public footage is real, long, fixed-camera and open, for a scenario Rin can run end to end? |
| [m7_test_set](m7_test_set/README.md) | Can a person check a real-footage test set at a known cost, and how do SAM3 and stock score on it? |
| [m7_cost](m7_cost/README.md) | On real footage, how many frames can be dropped before the teacher, and what does each cut lose? |
| [m7_students](m7_students/README.md) | On thermal people, do students on the teacher's unchecked labels beat stock, does picking frames beat random, and what false alarms do they raise on idle footage? |
