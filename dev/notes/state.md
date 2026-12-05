# State: where we are now

> The handoff between sessions. The agent rewrites this file at the end of every session ([CLAUDE.md, "How we iterate"](../../CLAUDE.md#how-we-iterate)). Current truth only.

**Updated:** 2026-12-05 (M6 closed; the direction talk next)

## Phase

```mermaid
flowchart LR
    E["M1 core + ingest<br/>✅ closed"] --> F["M2 filters + embeddings<br/>✅ closed"] --> G["M3 teacher + checked test set<br/>✅ closed"] --> H["M4 selection + student<br/>✅ closed"] --> I["M5 the proof, forklifts<br/>✅ closed"] --> J["M6 new concepts<br/>✅ closed"] --> K["Direction talk,<br/>then M7's plan"]
    style K fill:#fde68a,color:#000
```

## Done
- **Direction and decisions:** D-01 … D-48 agreed, nothing Proposed or Open ([decisions.md](decisions.md)). Design target: [usage.md](usage.md) on [data_model.md](data_model.md).
- **M1 to M4 closed.** What exists and its rules: [docs/core.md](../../docs/core.md); setup: [docs/install.md](../../docs/install.md). 239 CPU tests.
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
- **M6 (closed 2026-12-05, after the audit's fixes):** new concepts on Smart Spaces; the summary is its row in [milestones](milestones/README.md).
  - The Transporter ([m6_curve](../research/m6_curve/README.md)): selecting from SAM3's labels passes D-17; per-box variety fails; at 1% rarity the teacher's errors dominate, and removing them (review by group, or the free same-spot rule) wins it back. The shortlist before SAM3 fails ([m6_shortlist](../research/m6_shortlist/README.md)).
  - The hard hat: the teacher passes, the vest's is parked ([m6_ppe_teacher](../research/m6_ppe_teacher/README.md)); test rechecked per worker ([m6_hat_test](../research/m6_hat_test/README.md)); students close stock's gap, and selection passes D-17 narrowly (+0.019, [+0.004, +0.037]) once each hat went to one person ([m6_hat_curve](../research/m6_hat_curve/README.md)).
  - The audit ([2026-12-04](../audits/2026-12-04.md), triage at its end): every accepted fix done; `superseded_runs.py` deleted 5 runs with the user's yes.

## Next
1. **The direction talk before M7** (below), in a new session (the user's call, 2026-12-04). Then M7's plan, one milestone ahead.

## Waiting on the user
- **Before M7 starts: the direction talk** (the inbox holds the user's text, 2026-12-04; the audit's §3.1 and §4 feed it). The agent's view, given in chat:
  - M1–M6 went deep down one column (spatial: select → label → train), not off the intent; direction.md §4 put that column first. What's missing is a stopping rule for it, and a practical target to choose the next work.
  - Proposed: a capability map. Rows are what a user wants out (new object, modifier, dense/counting, precise masks, identity/tracks, actions, scenes). Columns are the loop's stages. Each cell is marked measured, assumed or unknown, with a link. Beside it, a tool-fit table: each model, where it was native, where it was forced and failed.
  - One or two concrete scenarios pull which cells to fill, so no cell is filled just because it is empty. M7's footage is then chosen to serve a scenario.
  - The audit adds: the second round (mining a student's disagreements) has never run; all of M5–M6 is synthetic; M7 as D-46 scopes it trains no student; v1's "stock person box + attribute classifier on the crop" is an alternative to D-45's one detector for modifiers.
  - Two cautions from the auditor's follow-up (2026-12-05): keep D-46 (M7 as a cost table without students) on the table as one option, so the chosen scenario sets M7's scope rather than D-46 by inertia; and give each new concept a val built from its own frames (M6's hard hat reused the Transporter's val, 93% W016 Transporter frames).
  - The user's idea from the hard-hat recheck: check by track, not by frame ([review_by_exception](ideas/review_by_exception.md#check-by-track-not-by-frame-the-user-2026-12-04-after-the-hard-hat-recheck)); it belongs to the map's identity/tracks row.
- **Commit:** M6's close and the audit's fixes:
  - `src/rin`: select, dataset, evaluate/coco, master, store/views, store/writer, dinov3; their tests;
  - `dev/scripts/superseded_runs.py`, `progress.py`; `.gitignore`; `dev/audits/2026-12-04.md`;
  - research: `m6_curve` (README, `curve.py`, `look_alikes.py`), `m6_hat_test` (README, `recheck.py`, `test.py`), `m6_hat_curve` (README, `curve.py`, `report.py`, `curve.png`), `m6_ppe_teacher`, `m6_shortlist`, `m6_transporter_test`, `research/README.md`;
  - notes: `M6.md` deleted, `milestones/README.md`, `decisions.md`, `state.md`, review_by_exception, concept_naming, where_distillation_pays, usage.md, models/README.md; `docs/core.md`, `docs/install.md`.

## Vendor feature requests (to the user)
None open.

## Repo facts a new session needs
- Gitignored: `dev/rin_v1/`, `workspace/`, `.venv/`.
- M5 runs (Smart Spaces, D-43 test scenes W015 and W020): ingests `20261128-113252-core.ingest-0823`, `20261128-113420-core.ingest-274f`; 300 random frames `20261128-113621-curate.random-0390`; dataset boxes `20261128-113629-truth.smartspaces-fbeb`; **checked test truth `20261128-131825-human.annotate-2fc8`** (a person's work: back it up), as COCO `20261128-131834-export.coco-b9ed`. Pool candidates `20261128-160352-curate.dedupe-c39b` (embeddings `20261128-145143-dinov3.embed-43da`), val candidates `20261128-161751-curate.dedupe-dafe`, SAM3 on both `20261128-161751-sam3.concept-119f`.
- M6's test sets (each a person's work): the Transporter on W015, **checked truth `20261201-204720-human.annotate-116a`**, as COCO `20261201-204720-export.coco-ed09`; the hard hat on W020, **the recheck `human.m6_hat_recheck` `20261204-175935-human.m6_hat_recheck-f09a` over the first check `20261204-020340-human.m6_hat_test-0de3`**, as COCO `20261204-175937-export.coco-fc3d`; 5a's 300 checked person crops `20261204-005416-human.annotate-5de3`, kept for a vest VLM.
- To re-download Smart Spaces: `bash dev/scripts/pull_smartspaces.sh`; MEVA (M1–M4): `bash dev/scripts/pull_meva.sh`. Both skip files already on disk.
- If `nvidia-smi` shows GPU memory in use that no process holds (WSL hides the process list), it is memory a crashed WSL GPU job leaked: `wsl --shutdown` in PowerShell frees it (2026-12-01: 13.4 GB).
- Core environment: `uv sync`; tests: `uv run pytest`. Job environments: `uv sync --locked --project src/rin/servants/<dinov3|gemma|sam3|yolo>`. DINOv3's model commit: `ea8dc2863c51be0a264bab82070e3e8836b02d51`.
- M4's runs (the MEVA gym) are listed in [m4_selection](../research/m4_selection/README.md).
- `workspace/store` holds a person's work (the test sets, the pilot, the crops): never delete it to start over; back it up with `dev/scripts/backup_human_runs.sh`. Only its frame cache, `store/frames/`, is safe to delete.
