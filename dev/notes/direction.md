# Rin direction

> Living document. Changes only after the user agrees. Rewrite in place.

## 1. Intent

**Raw video in → curated, labelled, checked 2D data out → small models that run on cheap hardware.**

```mermaid
flowchart LR
    RAW["Raw video<br/>(hours, mostly redundant)"] --> SEL["Select<br/>what's worth labelling"]
    SEL --> LAB["Label<br/>teacher models"]
    LAB --> CHK["Check<br/>a person judges"]
    CHK --> TRN["Train<br/>student models"]
    TRN --> EVA["Evaluate<br/>fixed test set"]
    EVA -->|"where is the student weak?"| SEL
    TRN --> EDGE["Deploy<br/>edge / GPU"]
```

The unsolved part is the loop as a whole: choosing *which* frames of an endless stream to label, getting labels a person can trust from them, and proving the choice helped. That is the **holy grail** and the first goal ([ideas/holy_grail.md](ideas/holy_grail.md)). M1–M6 showed where its weight sits (D-49): the selection that wins is simple, and the hard part is **Label → Check**, turning the teacher's errors into trusted labels for the least human effort.

Rin is a **proof of concept that must still be built properly**: one user, one machine, one 16 GB GPU. It grows into a toolkit later: `src/rin` is the research workbench, and the product is a separate build written fresh from what the research finds (D-56). Quality comes from a sound data model, not from infrastructure.

### What the product should do: the scenarios

> **The user's list** (adopted 2026-12-09 from the agent's draft of 2026-12-06; D-56): the user edits it. Every milestone names the scenario it moves (D-57), and at each milestone close [state.md](state.md) says where each one stands. The scenarios pull the leaves of the capability map (D-50).

```mermaid
flowchart LR
    S1["S1 · Distil a detector<br/>for my concept"] --> S6["S6 · Track it on the edge<br/>(tuned tracker)"]
    S1 --> S2["S2 · Point and track live,<br/>hand-off to the edge"]
    S6 --> S2
    S3["S3 · Check fast:<br/>an AI routes, a person decides"] --> S1
    S3 --> S4["S4 · What is this<br/>person doing?"]
    S7["S7 · People in detail:<br/>pose, body parts"] --> S4
    S1 --> S4
    S5["S5 · Find moments<br/>by asking"]
    style S1 fill:#fde68a,color:#000
    style S3 fill:#fde68a,color:#000
```

| | Scenario | Ideas | v1 had | Where it stands |
|---|---|---|---|---|
| S1 | **Distil a small detector for my concept from my own footage, and prove it helped.** Deeper: larger students and RF-DETR, round 2 of the loop. The same loop distils a **decision** (a fixed-answer question about a box) into the cheapest student that passes, a crop classifier first (D-58) | [holy_grail](ideas/holy_grail.md), [where_distillation_pays](ideas/where_distillation_pays.md), [embedding_uses](ideas/embedding_uses.md) | YOLO and RF-DETR students, exporters | Measured on synthetic (M5–M6) and on one real camera, new days (M7). Round 2, and larger students and RF-DETR, are [parked](milestones/README.md#parked-debt) |
| S2 | **Point at someone or something on a live feed, and keep it tracked on an edge device,** even with a moving camera (robotics). SAM3 tracks from the frames on the spot, a VLM judges at once, then the edge detector and tracker take over the id. This is Rin's **on-the-spot mode**: the teacher stack live, with everything it sees stored for the loop (D-59); with a robot body it can go and look (D-60) | [concept_naming](ideas/concept_naming.md), [active_collection](ideas/active_collection.md) | SAM3 video, BoxMOT | Batch pieces exist (SAM3 on frames, BoxMOT offline, students, D-55's routing by Sonnet subagents). Live input exists in `sam3_engine` since `336ea47`: streaming sessions, frames fed as they arrive, on Transformers' SAM 3 port ([its docs](../../vendors/sam3_engine/docs/api/streaming-session.md); SAM 3 only, no 3.1). Missing (audit 2026-12-07 §3.1): a SAM3 video servant; live workers (servants are batch processes, D-07); frames for BoxMOT's camera-motion compensation; a VLM servant (D-51; an 8B VLM doesn't fit beside SAM3 in 16 GB); export to the edge. BoxMOT and Ultralytics are AGPL-3.0 ([parked](milestones/README.md#parked-debt)). Two flows to keep apart: hand-off on a class the edge already knows (testable offline on recorded clips first), and pointing at a new concept (no student to hand off to until one is trained) |
| S3 | **Check or label fast: an AI routes, a person decides.** Boxes first, then masks and panoptic by clicks turned into masks by SAM3: a person clicks first, a VLM as click judge only once measured ([review_by_exception](ideas/review_by_exception.md#masks-and-panoptic-where-the-person-stays-the-user-2026-12-06)); decisions checked the same way, the unsure ones first (D-58) | [review_by_exception](ideas/review_by_exception.md), [crowd_labelling](ideas/crowd_labelling.md) | Staging and review, Mask2Former panoptic, SAM3 clicks | Boxes done in M7 (D-55). Masks not started |
| S4 | **What is this person doing?** A VLM labels windows with the actors marked by light boxes (actors from SAM3 or the edge detector), distilled into a small head, possibly temporal; actions feeding back to spatial is to explore | [vlm_window_actions](ideas/vlm_window_actions.md), [actors](ideas/actors.md) | Qwen3-VL, TriDet action detection, a temporal head | Not started |
| S5 | **Find moments in hours of footage by asking, or by example,** at scene level (frames and clips), since object-level vectors lost in M6 ([search](ideas/search.md)) | [search](ideas/search.md), [embedding_uses](ideas/embedding_uses.md) | DINOv3 and Gemma features, pooling per box | Text search failed as a selection step (M6). Search itself is unmeasured |
| S6 | **Track my detector's objects on the edge:** BoxMOT tuned against checked SAM3 tracks, one config per deployment | [tracker_tuning](ideas/tracker_tuning.md) | BoxMOT, Optuna tracker tuning, MOT export | ByteTrack runs untuned in M7 (as context for checking). Tuning not started |
| S7 | **People in detail:** keypoints and body parts per person, as features for identity and actions | [actors](ideas/actors.md) | Sapiens (pose, body parts, features) | Not started |

Robotics takes S2's and S6's outputs as timestamped 2D per camera ([§4](#4-scope-and-order)).

## 2. The core principle

**Standardise the data, not the models.**

The models differ in every way: inputs, prompts, outputs, environments, checkpoints, memory limits. Forcing them behind one interface made v1 bloated and buggy ([rin_v1.md](rin_v1.md)). The data does not vary: media, frames, boxes, masks, keypoints, tracks, action spans, embeddings, and where each came from.

```mermaid
flowchart TB
    subgraph CORE["Core: small, owned by the agent (D-56)"]
      DM["Data model<br/>media · frames · instances · tracks · actions · embeddings"]
      ST[("Store<br/>runs + judgments")]
      PV["Provenance<br/>which model, checkpoint, config, input"]
    end
    S1["SAM3 servant"] --> ST
    S2["DINOv3 servant"] --> ST
    S3["YOLO servant"] --> ST
    S4["… one per model,<br/>no shared base class"] --> ST
    V1[["vendor API"]] -.-> S1
    V2[["vendor API"]] -.-> S2
    V3[["vendor API"]] -.-> S3
```

## 3. Naming: Master and Servants

| Name | What it is |
|---|---|
| **Master** | Owns the store. Holds media, runs and judgments, answers "what is true now" as a query, and sends work to servants. The object the user holds in a notebook |
| **Servant** | One per model (e.g. the SAM3 servant). Runs its model as a batch job in that model's own environment, and returns a **run** |
| **Run** | One servant call: its records, plus the model, checkpoint, config and inputs used. Never edited after it is written |
| **Judgment** | A person's (or a rule's) accept or reject on a record, a frame or a time span. Stored apart from runs |

```mermaid
sequenceDiagram
    participant U as User (notebook)
    participant M as Master
    participant S as Servant (own env, batch job)
    participant D as Store (disk)
    U->>M: serve SAM3 on these frames, prompt "person"
    M->>S: start job (inputs + config)
    S->>D: write run (records + provenance)
    S-->>M: job finished, run id
    U->>M: judge: reject frame 812 (missed people)
    M->>D: write judgment
    U->>M: dataset = accepted records of run X
    M->>D: query runs × judgments
    M-->>U: training set
```

The names come from v1; the meaning is new. In v1 the Master was a mutable catalog with branches, and the Servant pushed requests to long-running HTTP services (D-02, D-07).

## 4. Scope and order

**In:** everything 2D in video and images. **Out:** 3D, depth, sensor fusion; a later project can consume Rin's outputs as long as each record carries its camera and time.

**The robotics boundary (D-60):** Rin owns perception and the loop; a robot project owns motion, the map and simulation, and Rin never drives. The first consumer is the user's FYP (a diff-drive robot with a 2D LiDAR and a camera, Nav2 MPPI, Gazebo; `D:\gdrive\study_notes\degree\y4\modules\EEEE4077_mechatronics_proj`): Rin's boxes and ids fill its camera-detector slot. Linked by interface only until its thesis is in (31 Mar 2027).

```mermaid
flowchart LR
    G["1 · Holy grail, single round<br/>spatial, synthetic (M5–M6)<br/>done"] --> RL["2 · The loop on real footage<br/>one scenario end to end,<br/>then round 2"]
    RL --> MAP{"Capability map (D-50):<br/>the scenario pulls<br/>the next leaf"}
    MAP --> T["Tracks<br/>context for checking (D-49),<br/>S2's hand-off (M8)"]
    MAP --> V["VLM<br/>judge · modifiers · actions"]
    MAP --> D["Dense · masks · …"]
    T & V & D --> AN["Analysis + search"]
    AN --> R["Robotics hand-off<br/>timestamped 2D per camera"]
    style G fill:#bbf7d0,color:#000
    style RL fill:#fde68a,color:#000
```

After the single-round spatial work, the order is no longer a fixed list. One concrete scenario on real footage pulls which leaves of the [capability map](../research/README.md#the-map) get work next (D-50), and a servant is built when a job pulls it (D-51). Tracks and a VLM come in early, because they serve checking (D-49), not as separate columns after the holy grail.

Ideas for each: [vlm_window_actions](ideas/vlm_window_actions.md) · [tracker_tuning](ideas/tracker_tuning.md) · [search](ideas/search.md) · [actors](ideas/actors.md).

## 5. Model roles

```mermaid
flowchart LR
    subgraph Teachers
      SAM3["SAM3 / 3.1<br/>boxes · masks · tracks · concepts"]
      SAP["Sapiens2<br/>pose · body parts (person crops)"]
      VLM["Qwen3-VL · Gemma 4<br/>judging boxes · decisions · actions"]
    end
    subgraph Features
      DINO["DINOv3<br/>patch + CLS"]
      EMB["EmbeddingGemma 2<br/>text ↔ image/video"]
    end
    subgraph Students
      YOLO["YOLO<br/>edge · first choice"]
      RFD["RF-DETR<br/>GPU tier · fallback"]
      HEAD["Decision and action students<br/>crop classifier first (D-58)"]
    end
    TRK["BoxMOT<br/>tracking (AGPL-3.0)"]
    DINO -->|curation| SAM3
    EMB -->|text mining| SAM3
    SAM3 --> YOLO & RFD
    SAP --> YOLO
    VLM --> HEAD
    YOLO --> TRK
```

Mask2Former is parked (D-06). Details per model: [models/README.md](models/README.md).

## 6. Roles

| Level | Who | Owns |
|---|---|---|
| Executive | User | Intent, direction, what counts as success |
| Manager | User | The scenarios, the workflows (how a person works with Rin) and the capability map (D-56) |
| Execution | Agent | The research workbench in `src/rin` (its API and data model), servants, store, jobs, environments, milestones, tests. Large decisions go to the user with a recommendation |

## 7. How we work

See [CLAUDE.md, "How we iterate"](../../CLAUDE.md#how-we-iterate): the user brainstorms, the agent ingests, the user answers decisions, then milestones run, with `state.md` as the handoff between sessions.
