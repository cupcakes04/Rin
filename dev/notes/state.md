# State: where we are now

> The handoff between sessions. The agent rewrites this file at the end of every session ([CLAUDE.md, "How we iterate"](../../CLAUDE.md#how-we-iterate)). Current truth only.

**Updated:** 2026-12-08 (M7 closed after its audit's fixes; M8 is chosen next session)

## Phase

```mermaid
flowchart LR
    E["M1–M4<br/>core, test set,<br/>first curve ✅"] --> I["M5–M6<br/>new concepts,<br/>synthetic ✅"] --> D["Direction talk +<br/>consolidation ✅"] --> K["M7<br/>real footage:<br/>LTD thermal ✅"] --> L["M8<br/>chosen by scenario"]
    style L fill:#fde68a,color:#000
```

## Done
- **M1–M7 closed**, each after its outside audit's triage. What exists and its rules: [docs/core.md](../../docs/core.md); setup: [docs/install.md](../../docs/install.md). 275 CPU tests. What was learned: the [research findings](../research/README.md), a tree of what is known with each finding graded (D-50); each milestone's write-ups are listed in [milestones/README.md](milestones/README.md).
- **M7 (closed 2026-12-08), LTD thermal people, one camera:**
  - **The test set:** 312 frames checked by the user in Rin's own check page (D-16, FiftyOne gone), an AI routing their attention (D-55); a 30-frame recheck agreed on clear people, not on the far crowd edge ([m7_test_set](../research/m7_test_set/README.md)).
  - **Before the teacher:** 0.2 fps plus a block-motion cut; the cut spares 41% of what the rate keeps, at 97% of moving appearances kept ([m7_cost](../research/m7_cost/README.md)).
  - **Students** ([m7_students](../research/m7_students/README.md#verdict)): every student on SAM3's unchecked labels beats stock from 25 frames (0.81–0.83 AP50 at 25, 0.91 at 500, against 0.608; at night 0.92 against 0.36); at SAM3's box floor, 0.04–0.07 below SAM3. People first has no measured edge over random, and raises 9.6 judged false alarms per idle hour against random's 0.8 (D-41).
  - **The audit** ([2026-12-07](../audits/2026-12-07.md#triage-2026-12-08-the-agent-decisions-the-users-in-chat)): every accepted finding fixed (the check page, `boxmot.track`, `motion_block`, backups and run pins, `select` per camera with step 4 re-run, the write-up's floors, intervals and crowd edge, the notes); kept ones are parked rows. The auditor's [follow-up check](../audits/2026-12-07.md#follow-up-check-2026-12-08-the-same-auditor-pasted-in-chat) of the fixes found two more bugs (the hook test, a lost edit in the check page), both fixed.
- **No code guard (D-61):** the hard rules are the agent's to keep; only the compaction hook stays (`dev/scripts/agent_hooks.py`). From M8, the plan marks the in-milestone audit step.

## Next
1. **Choose M8, first thing next session.** Settle the scenario list with the user ([direction](direction.md#what-the-product-should-do-the-scenarios), S1–S7; the user owns it, D-56), then pick M8 from it (D-57) and plan it, the in-milestone audit step marked (D-61). Read the parked-debt triggers first ([milestones/README.md](milestones/README.md#parked-debt)). The candidates:
   - **S2, point and track live, hand-off to the edge** (Rin's on-the-spot mode, D-59; leaning after the [2026-12-07 brainstorm](brainstorms/processed_2026-12-07.md)). Its row in direction.md lists what is missing; the cheapest start is the hand-off on a known class, offline on recorded clips. `sam3_engine`'s streaming sessions shipped (`336ea47`, submodule updated 2026-12-08); to use them, the SAM3 environment needs the engine's `streaming` extra (pins `transformers==5.26.0`) and SAM 3's Hugging Face files from facebook/sam3 in a directory of their own (not downloaded yet: only `sam3.pt`, `sam3.1_multiplex.pt` and the BPE vocab are in `workspace/checkpoints/sam3/`).
   - **The judge ladder for training labels** (S3 with S1, [review_by_exception](ideas/review_by_exception.md#the-training-pool-a-judge-ladder-taught-by-the-checked-set-the-user-2026-12-07)): needs a calibration set off the test days, and LTD leaves it little headroom (0.91 AP50 from raw labels), so it would want a concept where raw labels hurt.

## Waiting on the user
- **Commit:** since `ff6a0e2`: M7's audit and triage (`dev/audits/2026-12-07.md` new); the code fixes (`src/rin/check/`, `src/rin/curate/` scores, select and streams, `src/rin/export/coco.py`, `src/rin/human/suspects.py`, `src/rin/servants/` boxmot, dinov3 and `frame_cache.py`, `src/rin/store/writer.py`) and their tests (`dev/tests/`: agent_hooks, boxmot, check, coco, curate, dinov3, select); `dev/scripts/backup_human_runs.sh`, `dev/scripts/superseded_runs.py`; step 4 re-run and write-up (`dev/research/m7_students/`: README, `curve.png`, the scripts); the recheck (`dev/research/m7_test_set/recheck.py` new) and the test-set, cost and probe write-ups, with small docstring fixes in `m7_test_set/` and `m7_cost/` scripts; `dev/research/README.md`; docs (`docs/core.md`, `docs/install.md`); notes (decisions D-16, D-55, D-58; direction; the ideas; models; rin_v1; `brainstorms/processed_2026-12-06.md`; milestones README; state); **`dev/notes/milestones/M7.md` deleted** (folded into the write-ups at the close); the `vendors/sam3_engine` submodule at `336ea47` (was `bb14ef1`), with `src/rin/servants/sam3/uv.lock` relocked (engine metadata only, no package moved).
- **The scenario list and M8** (above).

## Repo facts a new session needs
- Gitignored: `dev/rin_v1/`, `workspace/`, `.venv/`.
- M5 runs (Smart Spaces, D-43 test scenes W015 and W020): ingests `20261128-113252-core.ingest-0823`, `20261128-113420-core.ingest-274f`; 300 random frames `20261128-113621-curate.random-0390`; dataset boxes `20261128-113629-truth.smartspaces-fbeb`; **checked test truth `20261128-131825-human.annotate-2fc8`** (a person's work: back it up), as COCO `20261128-131834-export.coco-b9ed`. Pool candidates `20261128-160352-curate.dedupe-c39b` (embeddings `20261128-145143-dinov3.embed-43da`), val candidates `20261128-161751-curate.dedupe-dafe`, SAM3 on both `20261128-161751-sam3.concept-119f`.
- M6's test sets (each a person's work): the Transporter on W015, **checked truth `20261201-204720-human.annotate-116a`**, as COCO `20261201-204720-export.coco-ed09`; the hard hat on W020, **the recheck `human.m6_hat_recheck` `20261204-175935-human.m6_hat_recheck-f09a` over the first check `20261204-020340-human.m6_hat_test-0de3`**, as COCO `20261204-175937-export.coco-fc3d`; 5a's 300 checked person crops `20261204-005416-human.annotate-5de3`, kept for a vest VLM.
- M7's test set (a person's work): **checked truth `20261207-004943-human.annotate-3c62`**, all 312 frames, as COCO `20261207-021039-export.coco-69be` (and with people under 16 px ignored, made by `m7_students/report.py`); the recheck of 30 frames `20261208-004530-human.annotate-3c16`. Also the blind look, `20261206-154039-research.m7_dispute-e76c`. Answer files of the research pages (quick page, disputes, idle checks, stills) are under `workspace/research/`, and the backup script takes them.
- M4's runs (the MEVA gym) are listed in [m4_selection](../research/m4_selection/README.md).
- To re-download Smart Spaces: `bash dev/scripts/pull_smartspaces.sh`; MEVA (M1–M4): `bash dev/scripts/pull_meva.sh`. Both skip files already on disk.
- If `nvidia-smi` shows GPU memory in use that no process holds (WSL hides the process list), it is memory a crashed WSL GPU job leaked: `wsl --shutdown` in PowerShell frees it (2026-12-01: 13.4 GB).
- Core environment: `uv sync`; tests: `uv run pytest`. Job environments: `uv sync --locked --project src/rin/servants/<boxmot|dinov3|gemma|sam3|yolo>`. DINOv3's model commit: `ea8dc2863c51be0a264bab82070e3e8836b02d51`.
- `workspace/store` holds a person's work (the test sets, the pilot, the crops) and `workspace/store/checks/` a check's answers until filed: never delete them to start over, and delete a person's work only on the user's yes; back it all up with `dev/scripts/backup_human_runs.sh`. Only the caches, `store/frames/` and `store/clips/`, are safe to delete.
