# Data model: the idea

> The idea behind the store, and the record types the [capability map](../research/README.md#the-map) branches on (D-50). The agent owns the data model (D-56); its design calls are D-22 … D-30 in [decisions.md](decisions.md). Columns live in code, [src/rin/store/schema.py](../../src/rin/store/schema.py); the store on disk and the calls are in [docs/core.md](../../docs/core.md).

## Runs, judgments, and what is true now

Every step that produces data is a **run**: ingesting files, sampling frames, filtering, embedding, selecting, labelling, exporting, training, evaluating, and even a person drawing boxes. A run writes its records once, into its own folder, and never changes them. A person's opinion of those records is a **judgment**, kept on its own. "What is true now" is a query over runs and judgments (D-02).

```mermaid
flowchart LR
    subgraph RUNS["Runs (write once)"]
      I["ingest<br/>media · frames"]
      S["sample · filter · select<br/>frame sets · frame scores"]
      E["embed<br/>embeddings"]
      L["teachers · students · a person<br/>instances"]
      X["export · train · evaluate<br/>files · metrics"]
    end
    J["Judgments<br/>(append only; not built)"]
    Q{{"query<br/>(DuckDB)"}}
    RUNS --> Q
    J --> Q
    Q --> NOW["what is true now<br/>e.g. the training set"]
```

- **The join key is a frame,** `(media_id, frame_idx)` (D-09). Time (`pts`) is stored, never joined on.
- **Every frame list a model sees is a frame set with an id**, so "which frames did SAM3 see?" always has an answer.
- **Geometry is [0, 1]** (D-10): boxes as four columns, masks as COCO RLE, keypoints matched by name (D-11, D-25).
- **Classes are plain strings** (D-25), and an image is a one-frame media (D-24).
- **The store holds a person's work,** which nothing rebuilds: back it up.

## The record types: the capability map's branches

| Record type | What a user gets out of video | Where it lives today | Status |
|---|---|---|---|
| **Spatial** | what is where on a frame: boxes, masks, keypoints | `instances` | Built and used (M1–M7) |
| **Identity over time** | the same object across frames | `track_id` on `instances` | Written by `boxmot.track` (M7; context for checking), `truth.jrdb` (JRDB's tracks, M8's truth) and `sam3.stream` (the pointed target, M8) |
| **Actions** | what someone does over a span of time | a `span` judgment target (design) | Not built |
| **Decisions** | a question with a fixed answer list about an instance, frame or span ("hard hat: yes / no / can't tell"), with a probability per answer (D-58) | `decisions`: one row per answer given (`question`, `answer`, `p`) on a box of the run (`instance_idx`) or a whole frame (null); a person or a dataset answers with p = 1 | First written by `truth.jrdb` (M8): each box's occlusion and flags. Spans wait for actions (S4) |
| **Scenes** | what a whole frame or clip is | `frame_scores`, whole-frame `embeddings` | Cheap scores and embeddings only |
| **The loop itself** | which frames to label, and proof the choice helped | `frame_sets` with `rank`, `metrics` | Built (M4–M6) |

A new record type gets a table, or a column, when a scenario pulls it (D-50, D-51), not before.

## Judgments: designed, not built

The checked test sets need no judgments table: a person's check is one `human.annotate` run, started from a teacher's boxes, and a frame is complete when it is in that run's frame set (D-33). Judgments are for when a step must judge a run *without replacing it*, e.g. accepting or rejecting a teacher's boxes on training frames.
- **Frame, accept:** *every* object of the class on the frame is labelled, and the labels are right. This is the claim a test set needs, because a person the model missed is not a box anyone can reject (D-27).
- **Frame, reject:** don't use this run's labels on this frame.
- **Instance, accept or reject:** keep or drop one box.
- **Span:** the target for actions later.
- **Latest wins;** nothing is deleted.

## What v1 had that this drops

| v1 | Here | Why |
|---|---|---|
| Category table, supercategories, alignment dicts | `class` is plain text; the servant maps its prompts to it | One string column; nothing to keep in sync (D-25) |
| Image records and video records; image annotations and frame detections | One media table; an image is a one-frame media; one instances table | Half the record types, same information (D-24) |
| Tracks as nested lists of observations | `track_id` on instances | Flat rows query well; nested lists caused shared-object bugs (v1 CR-32) |
| Branches, commits, staging, id counters | Immutable runs plus judgments | D-02 |
| Float timestamps as join keys | `frame_idx` joins, `pts` is stored | D-09 |
