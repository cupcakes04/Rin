# State: where we are now

> The handoff between sessions. The agent rewrites this file at the end of every session ([CLAUDE.md, "How we iterate"](../../CLAUDE.md#how-we-iterate)). Current truth only.

**Updated:** 2026-12-10 (M8 step 2 done; step 3's runs done, between pass and fail)

## Phase

```mermaid
flowchart LR
    E["M1–M4<br/>core, test set,<br/>first curve ✅"] --> I["M5–M6<br/>new concepts,<br/>synthetic ✅"] --> D["Direction talk +<br/>consolidation ✅"] --> K["M7<br/>real footage:<br/>LTD thermal ✅"] -.->|side milestone| L["M8<br/>S2 hand-off<br/>on JRDB"]
    L -.-> N["M9<br/>the loop on<br/>real footage"]
    K --> N
    style L fill:#fde68a,color:#000
```

## Done
- **M1–M7 closed**, each after its outside audit's triage. What exists and its rules: [docs/core.md](../../docs/core.md); setup: [docs/install.md](../../docs/install.md). 298 CPU tests. What was learned: the [research findings](../research/README.md), a tree of what is known with each finding graded (D-50); each milestone's write-ups are listed in [milestones/README.md](milestones/README.md).
- **M7 (closed 2026-12-08), LTD thermal people, one camera:**
  - **The test set:** 312 frames checked by the user in Rin's own check page (D-16, FiftyOne gone), an AI routing their attention (D-55); a 30-frame recheck agreed on clear people, not on the far crowd edge ([m7_test_set](../research/m7_test_set/README.md)).
  - **Before the teacher:** 0.2 fps plus a block-motion cut; the cut spares 41% of what the rate keeps, at 97% of moving appearances kept ([m7_cost](../research/m7_cost/README.md)).
  - **Students** ([m7_students](../research/m7_students/README.md#verdict)): every student on SAM3's unchecked labels beats stock from 25 frames (0.81–0.83 AP50 at 25, 0.91 at 500, against 0.608; at night 0.92 against 0.36); at SAM3's box floor, 0.04–0.07 below SAM3. People first has no measured edge over random, and raises 9.6 judged false alarms per idle hour against random's 0.8 (D-41).
  - **The audit** ([2026-12-07](../audits/2026-12-07.md#triage-2026-12-08-the-agent-decisions-the-users-in-chat)): every accepted finding fixed (the check page, `boxmot.track`, `motion_block`, backups and run pins, `select` per camera with step 4 re-run, the write-up's floors, intervals and crowd edge, the notes); kept ones are parked rows. The auditor's [follow-up check](../audits/2026-12-07.md#follow-up-check-2026-12-08-the-same-auditor-pasted-in-chat) of the fixes found two more bugs (the hook test, a lost edit in the check page), both fixed.
- **M8, the audit before 2e ([2026-12-09](../audits/2026-12-09.md#triage-2026-12-09-the-agent-decisions-the-users-in-chat)), triaged with the user:**
  - **D-63:** M8 is a side milestone (S2's hand-off, not the loop); **M9 is the loop on real footage** (D-17's pass, a first Round 2). M8 ends at step 3; step 4 (export) is parked until the FYP's board.
  - **Step 3 reframed:** re-anchoring every k s = one SAM3 session fed every 15·k-th frame (SAM3 never fully stops; the cost axis is SAM3 looks per minute); re-anchoring "when lost" from cold is parked; stock tracker settings.
  - **Fixed (CPU):** `sam3.stream` records the engine's commit and `sam3.pt`, refuses a non-cache `model.safetensors` and boxes outside the frame, seeds every target before tracking and unloads the image model; `score.py` scores every frame with SAM3's box held between looks, leaves hidden people out of the match, counts a trackless person as someone else, reports out-of-view frames and "lost ≥ 1 s, came back"; `compare.py` gives per-target numbers and paired intervals over sequences; `targets.py` counts visible seconds only and skips truncated or edge-touching points (dev 172 targets, test 532); `split.py` drops clark-center-intersection (a redraw would have moved the pilot into test); `run.py` takes `dev`, `pilot`, `test`. Notes fixed per §5; the lost brainstorm points are leaves of the map.
- **No code guard (D-61):** the hard rules are the agent's to keep; only the compaction hook stays (`dev/scripts/agent_hooks.py`). From M8, the plan marks the in-milestone audit step.

## Next
1. **M8 step 2 is done (2026-12-10), pass.** Dev picked every 3rd frame, `present`/1; test scored once: 0.879 on target per target, 2.7% of visible frames on another person, SAM3's looks 0.91 on target up to one a second. Everything in [m8_sam3](../research/m8_sam3/README.md); the summary in [M8.md](milestones/M8.md#step-2-sam3-holds-a-pointed-person). The pilot's runs are purged (the user's yes).
2. **Step 3's runs are done (2026-12-10): between pass and fail** ([m8_edge](../research/m8_edge/README.md), [M8.md](milestones/M8.md#step-3-the-edge-pair-takes-over)). yolo26s + ByteTrack, tuned (`track_thresh` 0.3), re-anchored by SAM3 every 0.5 s: −0.025 on target against SAM3 alone on test, but +0.07–0.09 on bystanders while the target is hidden (the line was 0.05). Followers by position and by appearance (OSNet) don't help on dev. **Next:** the user reads the verdict; then M8's close (its outside audit, the user's call) or one more try at "the target is hidden" (a stronger ReID, or holding the id still), the user's call. M9 is planned at M8's close.

## Waiting on the user
- **Commit:** this session's work: `src/rin/servants/boxmot/` (`__init__.py`, `job.py`) and `dev/tests/test_boxmot.py`; `dev/research/m8_edge/` (README, `run.py`, `handoff.py`, `ceiling.py`, `tune.py`, `embed.py`, `separation.py`), `src/rin/servants/boxmot/embed.py` and `embed_job.py`, `src/rin/store/schema.py` (embedding kind `reid`), `dev/research/m8_sam3/compare.py` (labels for hand-off runs); the M7 scripts `m7_test_set/tracks.py` and `m7_cost/cost.py` (`memory_s`); the `vendors/sam3_engine` submodule at `746ffc6` (was `28a9208`); the audit's triage (`dev/audits/2026-12-09.md`); `src/rin/servants/sam3/stream.py`, `stream_job.py` and `dev/tests/test_sam3_stream.py`; `dev/research/m8_sam3/` (`score.py`, `compare.py`, `targets.py`, `run.py`, `render.py`, README) and `m8_jrdb/` (`split.py`, README); `docs/core.md`, `docs/install.md`; notes (decisions with D-63, direction, data_model, models README and vlm, milestones README and M8.md, five idea files, brainstorms README and processed_2026-12-07, research README's map, state). The new split also rewrote `workspace/research/m8/split.json` (gitignored).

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
