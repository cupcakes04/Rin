# State: where we are now

> The handoff between sessions. The agent rewrites this file at the end of every session ([CLAUDE.md, "How we iterate"](../../CLAUDE.md#how-we-iterate)). Current truth only.

**Updated:** 2026-11-28

## Phase

```mermaid
flowchart LR
    E["M1 core + ingest<br/>✅ closed"] --> F["M2 filters + embeddings<br/>✅ closed"] --> G["M3 teacher + checked test set<br/>✅ closed"] --> H["M4 selection + student<br/>✅ closed"] --> I["M5 the proof, forklifts<br/>▶ step 2: stock + teacher"]
    style I fill:#fde68a,color:#000
```

## Done
- **Direction and decisions:** D-01 … D-41 agreed ([decisions.md](decisions.md)); nothing Proposed or Open. Design target: [usage.md](usage.md) on [data_model.md](data_model.md).
- **M1 to M4 closed.** What exists and its rules: [docs/core.md](../../docs/core.md); setup: [docs/install.md](../../docs/install.md). 190 CPU tests.
- **The test set** (M3): run `20261127-094340-human.annotate-64f9`, 300 checked frames from five days; as COCO truth: `20261127-152506-export.coco-8bc8`.
- **M4 (closed 2026-11-27, after the audit's fixes in step 6):**
  - [m4_selection](../research/m4_selection/README.md): the pool is the busy 09:55–10:55 plus a quiet 17:10–17:40 (D-41), no motion filter: 4,683 candidates, 230 quiet, 3 empty; val 321 (D-31). With two kinds of scene, kcenter and kmeans_stratified pick quiet, sparse frames above random's rate.
  - [m4_training_labels](../research/m4_training_labels/README.md): SAM3 on every candidate (two runs; `curate.difference` labels only new ones); D-39's gate.
  - [m4_first_curve](../research/m4_first_curve/README.md): corrected stock yolo26s scores 0.629; students gain at most 0.03 (0.661 at 1,000 frames), mostly on small people, and add boxes on empty frames. More optimizer steps made students worse at every budget, so D-40 keeps M4's setting, now stated.
- **The audit of M4** ([report](../audits/2026-11-27.md), triage at its end): code fixes in (class filtering before `max_det`, split guards, stated optimizer, per-camera random, and more); its starvation worry was measured and rejected.
- **New rule:** the outside audit runs before a milestone closes ([CLAUDE.md](../../CLAUDE.md), "Audits").
- **`m.delete(run)`** exists (refuses a run others depend on, and a person's work); superseded M4 runs deleted with the user's yes.

## Next
1. **M5 step 2, stock and teacher against the labels** ([M5.md](milestones/M5.md)): forklift in NVIDIA's Smart Spaces (synthetic; the user's pick, D-17 rewritten: the gap is required, rarity a bonus). First the MP4 `probe` fix, then two scenes' videos, `truth.import` (D-42, if agreed), stock yolo26s and SAM3 scored against the dataset's labels, and your look at 20 frames.
2. **After M5:** crowds, as the "checked by a person" part of the same loop ([crowd_labelling](ideas/crowd_labelling.md)). Not planned yet (D-19).

## Waiting on the user
- **D-42 (Proposed):** the dataset's labels enter the store as a run (`truth.import`), and the test truth is those labels spot-checked by a person instead of every frame checked.
- **Commit:** the M5 replan (`decisions.md` D-17 and D-42, `M5.md`, milestones index, `where_distillation_pays`, ideas index, `heavy_data.md`, `m5_datasets`, the new `pull_smartspaces.sh` and `smartspaces_rates.py`, this file), plus the earlier uncommitted notes.

## Vendor feature requests (to the user)
None open.

## Repo facts a new session needs
- Gitignored: `dev/rin_v1/`, `workspace/`, `.venv/`.
- To re-download MEVA (pool, val, test): `bash dev/scripts/pull_meva.sh` (skips files already on disk).
- Core environment: `uv sync`; tests: `uv run pytest`. Job environments: `uv sync --locked --project src/rin/servants/<dinov3|sam3|yolo>`. DINOv3's model commit: `ea8dc2863c51be0a264bab82070e3e8836b02d51`.
- Key runs (the gym, after M4 step 6c): pool candidates `20261127-210554-curate.dedupe-6a1d`, their embeddings `20261127-205124-dinov3.embed-a983`, val candidates `20261127-210936-curate.dedupe-7cf2`, SAM3 labels `20261127-111139-sam3.concept-5477` plus `20261127-210937-sam3.concept-83bc` (pass both to `m.dataset`); the nine selections are listed in [m4_selection](../research/m4_selection/README.md).
- `workspace/store` holds a person's work (the test set, the pilot): never delete it to start over; back it up with `dev/scripts/backup_human_runs.sh`. Only its frame cache, `store/frames/`, is safe to delete.
