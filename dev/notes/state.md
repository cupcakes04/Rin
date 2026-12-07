# State: where we are now

> The handoff between sessions. The agent rewrites this file at the end of every session ([CLAUDE.md, "How we iterate"](../../CLAUDE.md#how-we-iterate)). Current truth only.

**Updated:** 2026-12-07 (M7 step 4 passed; the check page is Rin's own and FiftyOne is gone; only the audit remains before the close)

## Phase

```mermaid
flowchart LR
    E["M1–M4<br/>core, test set,<br/>first curve ✅"] --> I["M5–M6<br/>new concepts,<br/>synthetic ✅"] --> D["Direction talk +<br/>consolidation ✅"] --> K["M7<br/>real footage:<br/>LTD thermal"] --> L["M8<br/>the loop"]
    style K fill:#fde68a,color:#000
```

## Done
- **M1–M6 closed**, each after its outside audit's triage. What exists and its rules: [docs/core.md](../../docs/core.md); setup: [docs/install.md](../../docs/install.md). 311 CPU tests. What was learned: the [research findings](../research/README.md), a tree of what is known with each finding graded (D-50).
- **The direction talk (2026-12-05):** the hard part is the teacher's errors and checking, not selection (D-49); the capability map is a tree pulled by scenarios (D-50); servants, the VLM included, are built when a job pulls them (D-51); M7's footage is LTD thermal, probed first (D-52), M7 runs it end to end and M8 closes the loop on it (D-53), no more synthetic ablations unless a scenario needs them (D-54), after a [desk search](../research/m7_datasets/README.md). The inbox is ingested ([processed_2026-12-05](brainstorms/processed_2026-12-05.md)).
- **M7 step 1, the LTD probe** ([m7_ltd_probe](../research/m7_ltd_probe/README.md)): on 300 annotated thermal frames SAM3 scores 0.70–0.84 AP50 against LTD's labels, stock 0.48–0.68; passes, LTD stays.
- **LTD on disk (2026-12-06):** unzipped into `workspace/media/ltd/archive/`, every file matches the zip's CRC, zip deleted. It is 2-minute clips every 28 minutes, not continuous footage, so the seeking and frame-cache rows don't fire ([heavy_data](heavy_data.md#ltd-thermal-m7)).
- **M7 planned:** [milestones/M7.md](milestones/M7.md), step 2 in detail.
- **Consolidation:** [research/README.md](../research/README.md) holds the findings by question on top of the frozen write-ups; [decisions.md](decisions.md) is grouped by topic, closed-scope entries (D-43, D-45, D-48) reduced to pointers; holy_grail's status table moved into the findings; the triggered parked-debt row on real-footage motion folded into D-46.

## Next
1. **M7 steps 1–4 are done** ([M7.md](milestones/M7.md)):
   - **Step 2, the test set:** 312 frames checked by the user (`human.annotate-3c62`, 737 people, 284 crowds), backed up.
   - **Step 3, the cut before the teacher:** 0.2 fps + `motion_block` ≥ 0.071, the user's verdict ([m7_cost](../research/m7_cost/README.md#verdict-the-user-2026-12-07)).
   - **Step 4 passes** ([m7_students](../research/m7_students/README.md#verdict)):
     - every student beats stock, from 25 frames up: 0.79–0.82 AP50 at 25, 0.92 at 500, against 0.608; at night 0.93 against 0.36;
     - people in turns is ahead +0.03 to +0.05 up to 100 frames, level from 250;
     - on idle clips it raises 8.7 judged false alarms per idle hour against random's 0 (D-41), so at 500 frames random in turns is the better student for this camera.
2. **The check page is Rin's own (D-16), and FiftyOne is gone** (2026-12-07): `rin.check` (`check.prepare`, `check.serve`, `python -m rin.check serve NAME`) with `human.annotate(m, frames, check=..., who=...)`; [docs/core.md](../../docs/core.md). 26 tests in `dev/tests/test_check.py`; 311 in all pass. Removed: `src/rin/viewer`, `test_viewer.py`, `fiftyone_mongod.sh`, `tiles_fo.py`, install.md's FiftyOne section. Research scripts from M3–M7 that built FiftyOne views no longer run (D-16's cost). A demo check on the 312 test frames is `demo_m7` (SAM3's boxes, open, ±2 s clips). M7 has no debt left to fix.
3. **Then M7's outside audit** ([dev/audit.md](../audit.md), the user runs it), the triage, and the close. Then M8, chosen from the scenarios (below).
4. **The agent-work guard (D-61)** is live: `dev/scripts/agent_hooks.py` in `.claude/settings.json`, 56 tests. From M8, the plan marks the in-milestone audit step.

## Waiting on the user
- **M8 now leans S2** after the 2026-12-07 brainstorm ([processed](brainstorms/processed_2026-12-07.md)): S2 is Rin's on-the-spot mode (D-59), so it exercises live use, storing for the loop and the hand-off together. Decisions (D-58) and the robotics boundary with the FYP (D-60) were agreed the same day; active collection waits for the FYP's thesis ([active_collection](ideas/active_collection.md)).
- **Settle the scenario list** ([direction](direction.md#what-the-product-should-do-the-scenarios), S1–S7, drafted from the ideas and v1's ambition). The user owns it (D-56). Then M8 is chosen from it (D-57). Two candidates: S2 (point and track live, handing off to the edge), and the judge ladder for training labels, S3 with S1 on LTD (Sonnet, then a local Qwen3-VL or Gemma 4 judging box tubelets, scored first on the 312 checked frames; [review_by_exception](ideas/review_by_exception.md#the-training-pool-a-judge-ladder-taught-by-the-checked-set-the-user-2026-12-07)).
- **Delete `~/.fiftyone`** when you like (309 MB): FiftyOne's database of the old views. Every check in it is filed as a run; nothing in Rin reads it now. Your call, since it held your work before filing.
- **Try the check page once** (`demo_m7`, steps in chat), so the generalised page is confirmed on real frames before the next check needs it.
- **Commit:** since `cbda2f8`: step 4's write-up (`dev/research/m7_students/`: README, `curve.png`, `idle_check.py`, `matched.py`, `plot.py`, `report.py`, `strict.py`; `dev/research/README.md`); the check page (`src/rin/check/` new, `src/rin/human/annotate.py`, `src/rin/__init__.py`, `src/rin/store/layout.py`, `dev/tests/test_check.py` new, `dev/tests/test_curate.py`; deleted `src/rin/viewer/`, `dev/tests/test_viewer.py`, `dev/scripts/fiftyone_mongod.sh`, `dev/scripts/tiles_fo.py`); docs (`docs/core.md`, `docs/install.md`); notes (`decisions.md` D-16 and D-33, `milestones/M7.md`, `milestones/README.md`, `ideas/embedding_uses.md`, `state.md`).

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
- M7's test set (a person's work): **checked truth `20261207-004943-human.annotate-3c62`**, all 312 frames (it supersedes the 0–150 filing `c27b` and the 0–38 ones). Also the blind look, `20261206-154039-research.m7_dispute-e76c` (answers in `workspace/research/m7_test_set/dispute_answers.json`). The quick page's answers are in `workspace/research/m7_test_set/quick/`, and Sonnet's answers and the snapshots are in `workspace/research/m7_test_set/`. FiftyOne's own database (`~/.fiftyone`, 309 MB, the view `m7_test_check` among others) is no longer read by anything; everything in it that mattered is filed.
- `workspace/store` holds a person's work (the test sets, the pilot, the crops): never delete it to start over; back it up with `dev/scripts/backup_human_runs.sh`. Only its caches, `store/frames/` and `store/clips/`, are safe to delete.
