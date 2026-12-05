# State: where we are now

> The handoff between sessions. The agent rewrites this file at the end of every session ([CLAUDE.md, "How we iterate"](../../CLAUDE.md#how-we-iterate)). Current truth only.

**Updated:** 2026-12-05 (the direction talk done, research and decisions consolidated; M7's plan next)

## Phase

```mermaid
flowchart LR
    E["M1–M4<br/>core, test set,<br/>first curve ✅"] --> I["M5–M6<br/>new concepts,<br/>synthetic ✅"] --> D["Direction talk +<br/>consolidation ✅"] --> K["M7<br/>real footage:<br/>LTD thermal"] --> L["M8<br/>the loop"]
    style K fill:#fde68a,color:#000
```

## Done
- **M1–M6 closed**, each after its outside audit's triage. What exists and its rules: [docs/core.md](../../docs/core.md); setup: [docs/install.md](../../docs/install.md). 239 CPU tests. What was learned: the [research findings](../research/README.md), a tree of what is known with each finding graded (D-50).
- **The direction talk (2026-12-05):** the hard part is the teacher's errors and checking, not selection (D-49); the capability map is a tree pulled by scenarios (D-50); servants, the VLM included, are built when a job pulls them (D-51); M7's footage is LTD thermal, probed first (D-52), M7 runs it end to end and M8 closes the loop on it (D-53), no more synthetic ablations unless a scenario needs them (D-54), after a [desk search](../research/m7_datasets/README.md). The inbox is ingested ([processed_2026-12-05](brainstorms/processed_2026-12-05.md)).
- **Consolidation:** [research/README.md](../research/README.md) holds the findings by question on top of the frozen write-ups; [decisions.md](decisions.md) is grouped by topic, closed-scope entries (D-43, D-45, D-48) reduced to pointers; holy_grail's status table moved into the findings; the triggered parked-debt row on real-footage motion folded into D-46.

## Next
1. **M7's plan** (`milestones/M7.md`, D-53), at a milestone start: read the parked-debt triggers (hour-long footage fires seeking, ingest counting, frame cache size, motion scaling) and the v1 parts M7 touches. Step 1 is the LTD probe (D-52): a handful of clips across day, night and weather; does SAM3 see people and vehicles in thermal, and how does stock do? First check how a few clips can be fetched without the whole set (Kaggle needs the user's API token).

## Waiting on the user
- **Commit:** M6's close, the audit's fixes, and this session:
  - `src/rin`: select, dataset, evaluate/coco, master, store/views, store/writer, dinov3; their tests;
  - `dev/scripts/superseded_runs.py`, `progress.py`; `.gitignore`; `dev/audits/2026-12-04.md`;
  - research: `README.md` (now the findings), `m7_datasets/` (new), `m6_curve` (README, `curve.py`, `look_alikes.py`), `m6_hat_test` (README, `recheck.py`, `test.py`), `m6_hat_curve` (README, `curve.py`, `report.py`, `curve.png`), `m6_ppe_teacher`, `m6_shortlist`, `m6_transporter_test`, `m6_hat_test`, `m5_curve`;
  - notes: `decisions.md`, `direction.md`, `state.md`, `README.md`, `M6.md` deleted, `milestones/README.md`, ideas (holy_grail, review_by_exception, concept_naming, where_distillation_pays), `usage.md`, `models/README.md`, brainstorms (inbox emptied, `raw_` and `processed_2026-12-05.md`, README); `docs/core.md`, `docs/install.md`.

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
