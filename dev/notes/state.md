# State: where we are now

> The handoff between sessions. The agent rewrites this file at the end of every session ([CLAUDE.md, "How we iterate"](../../CLAUDE.md#how-we-iterate)). Current truth only.

**Updated:** 2026-12-01

## Phase

```mermaid
flowchart LR
    E["M1 core + ingest<br/>✅ closed"] --> F["M2 filters + embeddings<br/>✅ closed"] --> G["M3 teacher + checked test set<br/>✅ closed"] --> H["M4 selection + student<br/>✅ closed"] --> I["M5 the proof, forklifts<br/>✅ closed"] --> J["M6 new concepts<br/>▶ next"]
    style J fill:#fde68a,color:#000
```

## Done
- **Direction and decisions:** D-01 … D-46 agreed, nothing Proposed or Open ([decisions.md](decisions.md)). Design target: [usage.md](usage.md) on [data_model.md](data_model.md).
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
1. **Start M6** ([M6.md](milestones/M6.md)): read the parked-debt triggers first ([milestones](milestones/README.md#parked-debt): the seed row fires when M6's curve is planned), the v1 parts M6 touches (box vectors, RoI pooling), then confirm step 1 (the pallet-jack test set) with the user.
2. Then M7, before the teacher on real idle footage (D-46; its dataset search can run during M6), and the loop in M8.

## Waiting on the user
- **Commit:** M5's close (its 3 superseded runs deleted with the user's yes, 2026-12-01): every file `git status` lists, including the new `dev/research/m5_recipe/` and the deleted `M5.md`.

## Vendor feature requests (to the user)
None open.

## Repo facts a new session needs
- Gitignored: `dev/rin_v1/`, `workspace/`, `.venv/`.
- M5 runs (Smart Spaces, D-43 test scenes W015 and W020): ingests `20261128-113252-core.ingest-0823`, `20261128-113420-core.ingest-274f`; 300 random frames `20261128-113621-curate.random-0390`; dataset boxes `20261128-113629-truth.smartspaces-fbeb`; **checked test truth `20261128-131825-human.annotate-2fc8`** (a person's work: back it up), as COCO `20261128-131834-export.coco-b9ed`. Pool candidates `20261128-160352-curate.dedupe-c39b` (embeddings `20261128-145143-dinov3.embed-43da`), val candidates `20261128-161751-curate.dedupe-dafe`, SAM3 on both `20261128-161751-sam3.concept-119f`.
- To re-download Smart Spaces: `bash dev/scripts/pull_smartspaces.sh`; MEVA (M1–M4): `bash dev/scripts/pull_meva.sh`. Both skip files already on disk.
- Core environment: `uv sync`; tests: `uv run pytest`. Job environments: `uv sync --locked --project src/rin/servants/<dinov3|sam3|yolo>`. DINOv3's model commit: `ea8dc2863c51be0a264bab82070e3e8836b02d51`.
- M4's runs (the MEVA gym) are listed in [m4_selection](../research/m4_selection/README.md).
- `workspace/store` holds a person's work (the test set, the pilot): never delete it to start over; back it up with `dev/scripts/backup_human_runs.sh`. Only its frame cache, `store/frames/`, is safe to delete.
