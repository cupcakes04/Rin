# Milestones

> Planned **one ahead** (D-19). The running milestone gets one file, `M<n>.md`: scope, open points, measurements, and its debt to fix. When its steps are done and the outside audit is triaged ([CLAUDE.md](../../../CLAUDE.md#how-we-iterate)), what lasts is folded out of it (into `dev/notes/`, or `docs/` for user-facing docs), parked debt moves into the table below, and the file is deleted. Then [superseded_runs.py](../../scripts/superseded_runs.py) lists the runs nothing cites any more; they are deleted only on the user's yes. The rest stay one line each and are reshaped by what we learn.

**Steps inside a milestone.** A milestone file splits its work into numbered steps, each ending with something the user can check (what pass and fail look like). Only the current step is planned in detail; later steps stay a line or two and are detailed when reached, since each step's result reshapes the next. Work that shares code or data, or that would be checked together anyway, stays one step: splitting is for clear checkpoints, not for its own sake.

**At each milestone start,** read the parked-debt triggers below. Audit findings kept for later are rows there too (D-35), so the reports in [dev/audits/](../../audits/) need not be reopened.

```mermaid
flowchart LR
    M3["M3<br/>teacher + checked test set"] --> M4["M4<br/>selection + student"] --> M5["M5<br/>the proof"] --> M6["M6<br/>new concepts"] --> M7["M7<br/>before the teacher,<br/>real footage"] --> M8["M8<br/>the loop"]
    style M5 fill:#fde68a,color:#000
```

| ID | Milestone | Done when | Status |
|---|---|---|---|
| M3 | Teacher + checked test set | The store is safe for human work; SAM3 labels the test footage; the user checks every frame and the result is stored; SAM3's cost and misses are measured | closed 2026-11-26: test set `20261127-094340-human.annotate-64f9` ([research](../../research/m3_checked_test_set/README.md)) |
| M4 | Selection + student | Three ranked selection methods; SAM3 on every candidate; YOLO export and training; COCO scoring of the test set; one student per budget with a test mAP | closed 2026-11-27 after the audit's fixes (step 6): [m4_selection](../../research/m4_selection/README.md), [m4_training_labels](../../research/m4_training_labels/README.md), [m4_first_curve](../../research/m4_first_curve/README.md) |
| M5 | The proof, on forklifts | Stock's gap and the teacher measured on forklifts (Smart Spaces, synthetic); pool, val, test split by scene; AP against label budget per method, 3 seeds; an honest verdict (D-17) | running: [M5.md](M5.md), step 5: the curves |
| M6 | New concepts on Smart Spaces | The pallet jack, then hi-vis vests and hard hats: checked test set, stock and teacher, a text shortlist measured, the curve (D-45) | draft: [M6.md](M6.md) |
| M7 | Before the teacher, on real footage | A cost table per hour of real idle footage: frames that reach SAM3 and the concept's appearances kept, for the sampling rate, motion filter, dedupe and M6's shortlist, alone and chained; no students (D-46). Footage from a desk search during M6 | — |
| M8 | The loop | Uncertainty mining for round 2 | — |

What is built so far is described in [docs/](../../../docs/core.md). The API every milestone builds towards is [usage.md](../usage.md), on the data model in [data_model.md](../data_model.md). Both stay in `dev/notes/` as the design target, because they describe parts not built yet. Root `docs/` only describes what exists: each milestone adds what it built there (install, the calls and tables that now work).

## Parked debt

Shortcuts that are fine to leave until their trigger happens. Each milestone start reads this table; a trigger that has fired turns its row into work for that milestone. Debt that the work will hit anyway is not parked: it goes in the milestone file as "to fix" and is fixed before the milestone closes.

| Shortcut | Trigger: do it when | Cost of doing it |
|---|---|---|
| Every run records Rin's git commit, so Rin must run from a git checkout | Rin is installed as a package somewhere | A version string as the commit's stand-in |
| Ingest decodes every frame to count it (about 4.3 s per 5-minute 1080p clip) | Ingest of a new dataset takes long enough to hurt | Reading packets is faster but can miscount; needs a check against decoding |
| Progress is plain `print` lines | Rin runs as a background job, not in a notebook | Switch to `logging` |
| Two `ingest` calls at once can both pass the "already ingested" check | Two processes write the store at the same time | A lock file around ingest |
| A truncated MKV isn't caught (MKV states no frame count) | MKV footage arrives | Compare against the container's duration instead |
| The frame cache stores full-resolution JPEGs at quality 95: about 0.78 MB per 1080p frame (11 GB for the 2 fps pool) | Disk runs short, or footage grows to many hours | Lower quality, or cache at the largest size a servant reads |
| `curate.score_frames`' motion is the change between consecutive sampled frames, not scaled by the time between them | Footage with variable frame rate is filtered, or two sampling rates are compared on one motion threshold | Divide by the time gap; re-pick the threshold |
| The frame reader decodes from the start of the file, no seeking | Hour-long recordings arrive | Seek to the nearest keyframe before the first wanted frame |
| FiftyOne's `mongod` is copied into `src/rin/viewer/.venv` by `dev/scripts/fiftyone_mongod.sh` (MongoDB 8.0.17, Ubuntu 24.04 build): `fiftyone-db` 1.4.1 knows no Ubuntu past 24.x and installs without it | `fiftyone-db` ships a Linux wheel or knows Ubuntu 26.04; or the binary stops starting after a system upgrade | Drop the script; `uv sync` alone sets up the viewer |
| `human.annotate` stores no masks, even for boxes kept from SAM3 ([audit §1.4](../../audits/2026-11-26-m3.md#14-humanannotate-discards-all-mask_rles-medium)) | A segmentation student is scored on the test set | Carry SAM3's mask over for boxes kept unchanged (exact match) |
| The write-time check covers boxes only, not polygons or keypoints ([audit §4.4](../../audits/2026-11-26-m3.md#4-lessons-from-rin_v1-worth-carrying-into-m4m5)) | Sapiens2 or another servant writes keypoints | Extend `conform()` with v1's checks (`rin_v1/src/rin/data/core/recorder.py:76-88`) |
| A student may learn better with crowds as ignore regions in training too (the user's doubt, 2026-11-26); YOLO has no ignore regions, and SAM3 marks no crowds | M5 shows the students' errors gather in crowded frames | Find crowds in training frames (no teacher marks them) and grey them out of the image, or drop those frames |
| The verdict holds for one student, yolo26s (D-40); the user would like larger YOLO sizes (their GPU fits up to x) and RF-DETR tried too (2026-11-27) | M5's verdict exists (or YOLO hits a dead end, D-17) | Repeat the curve for one larger YOLO and RF-DETR (a `rfdetr.train` servant; RF-DETR wants `train/ valid/ test/` with `_annotations.coco.json`, [lessons](../lessons/rin_v1.md)). Read the user's own RF-DETR engine first: `~/projects/vision_pipeline/src/avp/ai/engines/rfdetr.py` |
| `yolo.train` changes into the checkpoint's folder so Ultralytics finds `yolo26n.pt`; from another run's `best.pt` it would download into that finished run ([audit 2026-11-27 §2.4](../../audits/2026-11-27.md#24-yolotrains-oschdirpathspecmodelparent-will-write-yolo26npt-into-an-immutable-run-folder-if-fine-tuning-from-a-student-medium)) | A student is trained from another `yolo.train` run (the loop milestone) | Run in the job's temporary folder with a link to `yolo26n.pt` |
| `export.yolo` writes train and val into one frame set and one instances table, with no split column ([audit 2026-11-27 §2.6](../../audits/2026-11-27.md#26-exportyolo-mixes-train-and-val-into-one-frame_sets-and-one-instances-table-lowmedium)) | Something reads an export's frames or boxes by split | A split column, or two frame sets |
