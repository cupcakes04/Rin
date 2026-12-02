# State: where we are now

> The handoff between sessions. The agent rewrites this file at the end of every session ([CLAUDE.md, "How we iterate"](../../CLAUDE.md#how-we-iterate)). Current truth only.

**Updated:** 2026-12-02 (M6 step 3 done)

## Phase

```mermaid
flowchart LR
    E["M1 core + ingest<br/>✅ closed"] --> F["M2 filters + embeddings<br/>✅ closed"] --> G["M3 teacher + checked test set<br/>✅ closed"] --> H["M4 selection + student<br/>✅ closed"] --> I["M5 the proof, forklifts<br/>✅ closed"] --> J["M6 new concepts<br/>▶ running"]
    style J fill:#fde68a,color:#000
```

## Done
- **Direction and decisions:** D-01 … D-47 agreed, D-48 Proposed, nothing Open ([decisions.md](decisions.md)). Design target: [usage.md](usage.md) on [data_model.md](data_model.md).
- **M1 to M4 closed.** What exists and its rules: [docs/core.md](../../docs/core.md); setup: [docs/install.md](../../docs/install.md). 220 CPU tests.
- **The test set** (M3): run `20261127-094340-human.annotate-64f9`, 300 checked frames from five days; as COCO truth: `20261127-152506-export.coco-8bc8`.
- **M4 (closed 2026-11-27, after the audit's fixes in step 6):**
  - [m4_selection](../research/m4_selection/README.md): the pool is the busy 09:55–10:55 plus a quiet 17:10–17:40 (D-41), no motion filter: 4,683 candidates, 230 quiet, 3 empty; val 321 (D-31). With two kinds of scene, kcenter and kmeans_stratified pick quiet, sparse frames above random's rate.
  - [m4_training_labels](../research/m4_training_labels/README.md): SAM3 on every candidate (two runs; `curate.difference` labels only new ones); D-39's gate.
  - [m4_first_curve](../research/m4_first_curve/README.md): corrected stock yolo26s scores 0.629; students gain at most 0.03 (0.661 at 1,000 frames), mostly on small people, and add boxes on empty frames. More optimizer steps made students worse at every budget, so D-40 keeps M4's setting, now stated.
- **The audit of M4** ([report](../audits/2026-11-27.md), triage at its end): code fixes in (class filtering before `max_det`, split guards, stated optimizer, per-camera random, and more); its starvation worry was measured and rejected.
- **New rule:** the outside audit runs before a milestone closes ([CLAUDE.md](../../CLAUDE.md), "Audits").
- **`m.delete(run)`** exists (refuses a run others depend on, and a person's work); superseded M4 runs deleted with the user's yes.
- **M5 (closed 2026-12-01, after the audit's fixes in step 6):** forklifts on Smart Spaces (synthetic).
  - [m5_stock_teacher](../research/m5_stock_teacher/README.md): the person-checked test set (W015, W020); SAM3 0.891 AP50, stock 0.362 (W015 0.857, W020 0.049).
  - [m5_pool](../research/m5_pool/README.md): pool and val by scene, 51,119 and 4,625 candidates, SAM3 on all. [m5_recipe](../research/m5_recipe/README.md): `epoch_images=500` so small budgets train fully (D-40).
  - [m5_curve](../research/m5_curve/README.md#verdict): **D-17 passes** by selecting from SAM3's labels: frames where it saw a forklift, cameras in turns, beat random's 500-frame score with a fifth of the frames. Whole-frame DINOv3 selection fails; the cheap chain shows no gain.
  - The audit ([2026-11-30](../audits/2026-11-30.md), triage at its end): code fixes in, its M6 points in [M6.md](milestones/M6.md), three rows parked.

## Next
1. **M6 step 4** ([M6.md](milestones/M6.md)), the curve with per-box vectors and the rarity arm: plan it in detail with the user before coding (the seed row and SAM3's false-positive cameras come first). SAM3 "yellow cart" already covers pool and val (`20261201-230727-sam3.concept-1bab`, `20261202-013228-sam3.concept-7c73`), so step 4 costs training runs and DINOv3 box vectors only.
   Done in M6 so far: the checked Transporter test (600 W015 frames, 128 boxes, [m6_transporter_test](../research/m6_transporter_test/README.md)); stock blind, SAM3 "yellow cart" AP50 0.645, gate 0.3 (D-47, [m6_stock_teacher](../research/m6_stock_teacher/README.md)); **step 3's shortlist fails** ([m6_shortlist](../research/m6_shortlist/README.md)): the best ranking from frame vectors, a DINOv3 classifier on 300 labelled frames, keeps 64% of SAM3's Transporter frames in val's top 25%, against the 90% asked; text and crop queries on Gemma vectors keep 36–51% (random 28%). The before-the-teacher selection stays dedupe (D-44).
2. M6 started 2026-12-01. Part A's concept is now the **Transporter**, not the pallet jack: every pallet truck is a parked prop (D-45). Per-box vectors are in Part A. Part A stays before Part B: it is M5 with only the concept changed, so Part B's new teacher can be read against it. M5's verdict holds on W020's moving forklifts alone ([m5_curve](../research/m5_curve/README.md)).
3. Then M7, before the teacher on real idle footage (D-46; its dataset search can run during M6), and the loop in M8.

## Waiting on the user
- **D-48 (Proposed):** take the Gemma shortlist out of M7, after step 3's failure ([decisions](decisions.md#proposed)).
- **Commit:** M6's start (D-45 rewritten, M6.md, m5_curve's parked-forklift check (`parked.py` and its table), the research index, `dev/research/m6_transporter_test/`, `dev/research/m6_stock_teacher/`, the `gemma` servant with its tests and docs, the `image` embedding kind, `dev/research/m6_shortlist/` with its verdict, D-44 and D-45 updated, D-48 proposed).

## Vendor feature requests (to the user)
None open.

## Repo facts a new session needs
- Gitignored: `dev/rin_v1/`, `workspace/`, `.venv/`.
- M5 runs (Smart Spaces, D-43 test scenes W015 and W020): ingests `20261128-113252-core.ingest-0823`, `20261128-113420-core.ingest-274f`; 300 random frames `20261128-113621-curate.random-0390`; dataset boxes `20261128-113629-truth.smartspaces-fbeb`; **checked test truth `20261128-131825-human.annotate-2fc8`** (a person's work: back it up). M6's Transporter test (W015): draw `20261201-191208-curate.random-6cae`, dataset boxes `20261201-191214-truth.smartspaces-2e26`, **checked truth `20261201-204720-human.annotate-116a`** (a person's work), as COCO `20261201-204720-export.coco-ed09`, as COCO `20261128-131834-export.coco-b9ed`. Pool candidates `20261128-160352-curate.dedupe-c39b` (embeddings `20261128-145143-dinov3.embed-43da`), val candidates `20261128-161751-curate.dedupe-dafe`, SAM3 on both `20261128-161751-sam3.concept-119f`.
- To re-download Smart Spaces: `bash dev/scripts/pull_smartspaces.sh`; MEVA (M1–M4): `bash dev/scripts/pull_meva.sh`. Both skip files already on disk.
- If `nvidia-smi` shows GPU memory in use that no process holds (WSL hides the process list), it is memory a crashed WSL GPU job leaked: `wsl --shutdown` in PowerShell frees it (2026-12-01: 13.4 GB).
- Core environment: `uv sync`; tests: `uv run pytest`. Job environments: `uv sync --locked --project src/rin/servants/<dinov3|sam3|yolo>`. DINOv3's model commit: `ea8dc2863c51be0a264bab82070e3e8836b02d51`.
- M4's runs (the MEVA gym) are listed in [m4_selection](../research/m4_selection/README.md).
- `workspace/store` holds a person's work (the test set, the pilot): never delete it to start over; back it up with `dev/scripts/backup_human_runs.sh`. Only its frame cache, `store/frames/`, is safe to delete.
