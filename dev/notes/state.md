# State: where we are now

> The handoff between sessions. The agent rewrites this file at the end of every session ([CLAUDE.md, "How we iterate"](../../CLAUDE.md#how-we-iterate)). Current truth only.

**Updated:** 2026-11-29

## Phase

```mermaid
flowchart LR
    E["M1 core + ingest<br/>✅ closed"] --> F["M2 filters + embeddings<br/>✅ closed"] --> G["M3 teacher + checked test set<br/>✅ closed"] --> H["M4 selection + student<br/>✅ closed"] --> I["M5 the proof, forklifts<br/>▶ step 5: plan the curve"]
    style I fill:#fde68a,color:#000
```

## Done
- **Direction and decisions:** D-01 … D-41 agreed ([decisions.md](decisions.md)); nothing Proposed or Open. Design target: [usage.md](usage.md) on [data_model.md](data_model.md).
- **M1 to M4 closed.** What exists and its rules: [docs/core.md](../../docs/core.md); setup: [docs/install.md](../../docs/install.md). 207 CPU tests.
- **The test set** (M3): run `20261127-094340-human.annotate-64f9`, 300 checked frames from five days; as COCO truth: `20261127-152506-export.coco-8bc8`.
- **M4 (closed 2026-11-27, after the audit's fixes in step 6):**
  - [m4_selection](../research/m4_selection/README.md): the pool is the busy 09:55–10:55 plus a quiet 17:10–17:40 (D-41), no motion filter: 4,683 candidates, 230 quiet, 3 empty; val 321 (D-31). With two kinds of scene, kcenter and kmeans_stratified pick quiet, sparse frames above random's rate.
  - [m4_training_labels](../research/m4_training_labels/README.md): SAM3 on every candidate (two runs; `curate.difference` labels only new ones); D-39's gate.
  - [m4_first_curve](../research/m4_first_curve/README.md): corrected stock yolo26s scores 0.629; students gain at most 0.03 (0.661 at 1,000 frames), mostly on small people, and add boxes on empty frames. More optimizer steps made students worse at every budget, so D-40 keeps M4's setting, now stated.
- **The audit of M4** ([report](../audits/2026-11-27.md), triage at its end): code fixes in (class filtering before `max_det`, split guards, stated optimizer, per-camera random, and more); its starvation worry was measured and rejected.
- **New rule:** the outside audit runs before a milestone closes ([CLAUDE.md](../../CLAUDE.md), "Audits").
- **`m.delete(run)`** exists (refuses a run others depend on, and a person's work); superseded M4 runs deleted with the user's yes.

## Next
1. **M5 step 3, pool and val** ([M5.md](milestones/M5.md)): ran ([m5_pool](../research/m5_pool/README.md)): 51,119 pool and 4,625 val candidates, SAM3 on all; the user's look passed. Step 4 ([m5_curve](../research/m5_curve/README.md)): passed after a fix now in D-40 (small sets repeated to 500 images per epoch, `yolo.train(epoch_images=)`): random scores 0.533, 0.643, 0.783, 0.832 AP50 at 25, 50, 100, 500 frames (stock 0.362, SAM3 0.891). Step 5's plan agreed, 19 GPU hours approved ([M5 step 5](milestones/M5.md)); waits on the user's go. Step 2 on the person-checked truth ([m5_stock_teacher](../research/m5_stock_teacher/README.md)): SAM3 AP50 0.891 (passes); stock 0.362, above the 0.3 rule, though it finds 17% of forklifts.
2. **After M5** (not planned yet, D-19; the user picks the order): crowds, the "checked by a person" part of the loop ([crowd_labelling](ideas/crowd_labelling.md)); new concepts on Smart Spaces, hi-vis vests and hard hats, and the pallet jack ([where_distillation_pays](ideas/where_distillation_pays.md)).

## Waiting on the user
- **Go for step 5** (agreed and approved; the agent starts only on the user's word). Before the GPU run: write uniform-in-time and top-motion, SAM3 on random-over-raw's frames outside the candidates.
- **Delete step 4's rejected runs?** Seven trainings of 2026-11-29 and their predictions and scores (`73f8`, `6043`, `4d39`, `dfd4`, `77e4`, `2507`, `8bbd`); their numbers stay in [m5_curve](../research/m5_curve/README.md).
- **Commit:** steps 3 and 4: `src/rin/servants/yolo/__init__.py` and `dev/tests/test_yolo.py` (`epoch_images`), `docs/core.md`, `decisions.md` (D-40), `usage.md`, `ideas/holy_grail.md`, `M5.md`, this file, `heavy_data.md`, `dev/research/m5_pool/`, `dev/research/m5_curve/`, `m5_stock_teacher/README.md` (oracle arm removed).

## Vendor feature requests (to the user)
None open.

## Repo facts a new session needs
- Gitignored: `dev/rin_v1/`, `workspace/`, `.venv/`.
- M5 runs (Smart Spaces, D-43 test scenes W015 and W020): ingests `20261128-113252-core.ingest-0823`, `20261128-113420-core.ingest-274f`; 300 random frames `20261128-113621-curate.random-0390`; dataset boxes `20261128-113629-truth.smartspaces-fbeb`; **checked test truth `20261128-131825-human.annotate-2fc8`** (a person's work: back it up), as COCO `20261128-131834-export.coco-b9ed`. Pool candidates `20261128-160352-curate.dedupe-c39b` (embeddings `20261128-145143-dinov3.embed-43da`), val candidates `20261128-161751-curate.dedupe-dafe`, SAM3 on both `20261128-161751-sam3.concept-119f`.
- To re-download MEVA (pool, val, test): `bash dev/scripts/pull_meva.sh` (skips files already on disk).
- Core environment: `uv sync`; tests: `uv run pytest`. Job environments: `uv sync --locked --project src/rin/servants/<dinov3|sam3|yolo>`. DINOv3's model commit: `ea8dc2863c51be0a264bab82070e3e8836b02d51`.
- Key runs (the gym, after M4 step 6c): pool candidates `20261127-210554-curate.dedupe-6a1d`, their embeddings `20261127-205124-dinov3.embed-a983`, val candidates `20261127-210936-curate.dedupe-7cf2`, SAM3 labels `20261127-111139-sam3.concept-5477` plus `20261127-210937-sam3.concept-83bc` (pass both to `m.dataset`); the nine selections are listed in [m4_selection](../research/m4_selection/README.md).
- `workspace/store` holds a person's work (the test set, the pilot): never delete it to start over; back it up with `dev/scripts/backup_human_runs.sh`. Only its frame cache, `store/frames/`, is safe to delete.
