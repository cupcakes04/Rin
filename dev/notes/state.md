# State: where we are now

> The handoff between sessions. The agent rewrites this file at the end of every session ([CLAUDE.md, "How we iterate"](../../CLAUDE.md#how-we-iterate)). Current truth only.

**Updated:** 2026-12-09 (M8 steps 1 and 2a–2d done, the pilot rerun with the engine's memory setting; stopped for the step-2 audit)

## Phase

```mermaid
flowchart LR
    E["M1–M4<br/>core, test set,<br/>first curve ✅"] --> I["M5–M6<br/>new concepts,<br/>synthetic ✅"] --> D["Direction talk +<br/>consolidation ✅"] --> K["M7<br/>real footage:<br/>LTD thermal ✅"] --> L["M8<br/>S2 hand-off<br/>on JRDB"]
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
1. **M8 is stopped at the step-2 audit (D-61).** Steps 1 and 2a–2d are done, including the dev pilot rerun with the engine's memory setting ([m8_jrdb](../research/m8_jrdb/README.md), [m8_sam3](../research/m8_sam3/README.md)). The user runs the outside audit ([dev/audit.md](../audit.md)); the agent triages it, then runs 2e (every 5th frame with `recent`/1 on test's 609 targets, plus every frame with `present`/3 on 100, about 2.3 GPU hours).
2. Then step 3, the edge pair ([M8.md](milestones/M8.md#step-3-the-edge-pair-takes-over)).

## Waiting on the user
- **The audit's triage (2026-12-09), the user's calls in chat:** the report is in ([2026-12-09](../audits/2026-12-09.md)); the agent verified it and proposed a triage in chat. The Triage section is appended once the user decides. 2e is held.
- **Feature request, `sam3_engine` (holds step 2e):** `StreamingTrackSession` masks skip the hole filling and sprinkle removal that `Sam3VideoModel` applies (`cv_utils_kernel`, `fill_hole_area=16`): `_run_tracker` takes `post_process_masks` output as is, so `mask_box_xyxy_px` stretches over stray specks. Measured by the audit on the pilot runs: about 7% of boxes from split masks, up to 600×457 px on a 752×480 frame; 16–19% carry specks under 16 px. Wanted: the same clean-up on tracker masks before the box is taken (removing small pieces, not keeping only the largest piece, which cuts a person split by a pole). The call Rin would make stays `session.process_frame(frame=...)` → `result.object(id).mask` / `.mask_box_xyxy_px`, cleaned (a setting on `open_streaming_track_session` is fine).
- **Commit:** this session's work (below), plus the code: `src/rin/truth/jrdb.py` (new), the `decisions` table (`src/rin/store/schema.py`, `src/rin/run.py`), `src/rin/servants/sam3/` (`stream.py`, `stream_job.py` new; `__init__.py`, `pyproject.toml` with the `streaming` extra, `uv.lock`), `src/rin/servants/launch.py` (a job script name); the `vendors/sam3_engine` submodule at `28a9208` (was `336ea47`); tests `dev/tests/test_truth_jrdb.py`, `dev/tests/test_sam3_stream.py`; `dev/scripts/encode_jrdb.sh`; `dev/research/m8_jrdb/`, `dev/research/m8_sam3/` (new); `docs/core.md`, `dev/notes/data_model.md`. Notes: the scenario list adopted as the user's, their S3–S5 edits folded into direction, [review_by_exception](ideas/review_by_exception.md) and [vlm_window_actions](ideas/vlm_window_actions.md); D-62; [M8.md](milestones/M8.md) new; milestones README; heavy_data (JRDB); state.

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
