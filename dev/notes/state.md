# State: where we are now

> The handoff between sessions. The agent rewrites this file at the end of every session ([CLAUDE.md, "How we iterate"](../../CLAUDE.md#how-we-iterate)). Current truth only.

**Updated:** 2026-12-07 (a chat brainstorm ingested: decisions, on-the-spot mode, the robotics boundary; step 4's GPU queue untouched)

## Phase

```mermaid
flowchart LR
    E["M1–M4<br/>core, test set,<br/>first curve ✅"] --> I["M5–M6<br/>new concepts,<br/>synthetic ✅"] --> D["Direction talk +<br/>consolidation ✅"] --> K["M7<br/>real footage:<br/>LTD thermal"] --> L["M8<br/>the loop"]
    style K fill:#fde68a,color:#000
```

## Done
- **M1–M6 closed**, each after its outside audit's triage. What exists and its rules: [docs/core.md](../../docs/core.md); setup: [docs/install.md](../../docs/install.md). 251 CPU tests. What was learned: the [research findings](../research/README.md), a tree of what is known with each finding graded (D-50).
- **The direction talk (2026-12-05):** the hard part is the teacher's errors and checking, not selection (D-49); the capability map is a tree pulled by scenarios (D-50); servants, the VLM included, are built when a job pulls them (D-51); M7's footage is LTD thermal, probed first (D-52), M7 runs it end to end and M8 closes the loop on it (D-53), no more synthetic ablations unless a scenario needs them (D-54), after a [desk search](../research/m7_datasets/README.md). The inbox is ingested ([processed_2026-12-05](brainstorms/processed_2026-12-05.md)).
- **M7 step 1, the LTD probe** ([m7_ltd_probe](../research/m7_ltd_probe/README.md)): on 300 annotated thermal frames SAM3 scores 0.70–0.84 AP50 against LTD's labels, stock 0.48–0.68; passes, LTD stays.
- **LTD on disk (2026-12-06):** unzipped into `workspace/media/ltd/archive/`, every file matches the zip's CRC, zip deleted. It is 2-minute clips every 28 minutes, not continuous footage, so the seeking and frame-cache rows don't fire ([heavy_data](heavy_data.md#ltd-thermal-m7)).
- **M7 planned:** [milestones/M7.md](milestones/M7.md), step 2 in detail.
- **Consolidation:** [research/README.md](../research/README.md) holds the findings by question on top of the frozen write-ups; [decisions.md](decisions.md) is grouped by topic, closed-scope entries (D-43, D-45, D-48) reduced to pointers; holy_grail's status table moved into the findings; the triggered parked-debt row on real-footage motion folded into D-46.

## Next
1. **The test set is checked and filed:** all 312 frames, `20261207-004943-human.annotate-3c62` (737 people, 284 crowd regions), backed up. Ranks 177–311 were checked in the quick page in about 16 min (D-16 now: custom check pages, not FiftyOne). Scores on it are in [m7_test_set, 2d](../research/m7_test_set/README.md#2d--sam3-and-stock-on-the-checked-frames-m7-step-3a).
2. **Step 3 is done** ([m7_cost](../research/m7_cost/README.md#the-table)):
   - **The rescore on all 24 clips:** SAM3 0.906 AP50 (an upper bound), stock 0.608 [0.513, 0.673], 0.358 at night.
   - **The cost table:** the rule picks 0.2 fps + `motion_block` ≥ 0.094 (89.7% spared, 95.2% of moving appearances kept, a thin margin). Against the rate alone at the same cost it keeps 40% more frames with a person and drops 94% of idle clips; it pays on still and brief appearances.
   - **The verdict (the user, 2026-12-07): passes, with the safer cut**, 0.2 fps + `motion_block` ≥ 0.071 (87.7% spared, 97.3% kept). Of the 30 dropped still appearances the user judged, 14 are people, 15 can't tell and 1 is not.
3. **Overnight 2026-12-07 (the user's call):** step 3 is done (above); SAM3 at 1 fps on the 8 val days is done: frames `20261207-021546-core.sample-de5f` (46,211 frames, 384 clips), SAM3 `20261207-021547-sam3.concept-c2e7` (2 h 10 min).
4. **Step 4 is running** ([M7.md, step 4](milestones/M7.md#step-4-pool-val-and-round-1-students); the user's yes on all three calls, 2026-12-07). Scripts are in `dev/research/m7_students/`:
   - `pool.py`: the chain on the pool and val days, plus quiet frames back, then SAM3 on the pool.
     - **Pool:** 178,745 frames at 0.2 fps; the cut keeps 106,597, plus 5,802 quiet frames, giving 112,399 candidates (`20261207-085327-curate.union-5520`).
     - **Val:** 6,083 candidates; the 500 picked are `20261207-085525-curate.union-76d8`.
   - **Done on the GPU:** SAM3 on the pool (`sam3.concept-790a`), SAM3 on the test days for idle clips (`sam3.concept-5710`), and 4b: **640**, by the rule (AP50 0.899 / 0.919 at 640 against 0.883 / 0.908 at 1280; [M7.md, 4b](milestones/M7.md#step-4-pool-val-and-round-1-students)).
   - **Running: 4c, the curve** (28 new students, about 3.5 h; log `workspace/research/m7_students/curve.log`, progress `curve_progress.md` beside it). Rerunning `curve.py curve` resumes. After it: `idle.py predict`, then 4d.
   - `ltd_truth.py`: LTD's labels as a second test, done (638 frames). LTD ships 700 label files but only 658 unique frames on 607 clips; the notes are corrected.
   - **4d after the curve:** `report.py ltd` (GPU, minutes), `report.py test` (CPU: points per group, intervals for each method and budget against stock and against each other), `idle.py predict`. Still to write: the check page for the students' boxes on idle clips (the user judges them). `idle.py` finds the 500-frame students by `imgsz`, since random's at 640 is 4b's, reused.
5. **Checking the agent's work (D-61) is built** (2026-12-07): `dev/scripts/agent_hooks.py` in `.claude/settings.json`, 56 tests in `dev/tests/test_agent_hooks.py`. Each check takes under 0.1 s and costs no tokens; after compaction it re-injects about 7,000 characters (state.md's Next and Waiting, the running milestone's head). Snapshots go to `workspace/.agent_hooks/`. M7 has no in-milestone audit mark: step 4 is already running, so M7's closing audit covers it. From M8, the plan marks the step.

## Waiting on the user
- **M8 now leans S2** after the 2026-12-07 brainstorm ([processed](brainstorms/processed_2026-12-07.md)): S2 is Rin's on-the-spot mode (D-59), so it exercises live use, storing for the loop and the hand-off together. Decisions (D-58) and the robotics boundary with the FYP (D-60) were agreed the same day; active collection waits for the FYP's thesis ([active_collection](ideas/active_collection.md)).
- **Settle the scenario list** ([direction](direction.md#what-the-product-should-do-the-scenarios), S1–S7, drafted from the ideas and v1's ambition). The user owns it (D-56). Then M8 is chosen from it (D-57). Two candidates: S2 (point and track live, handing off to the edge), and the judge ladder for training labels, S3 with S1 on LTD (Sonnet, then a local Qwen3-VL or Gemma 4 judging box tubelets, scored first on the 312 checked frames; [review_by_exception](ideas/review_by_exception.md#the-training-pool-a-judge-ladder-taught-by-the-checked-set-the-user-2026-12-07)).
- **Commit:** this session (step 3a–3c): `dev/research/m7_cost/` (new), `dev/research/m7_test_set/score.py`, `check.py`, `quick.py`, `quick.html` and its README, `dev/notes/decisions.md` (D-16), `src/rin/curate/scores.py`, `dev/tests/conftest.py`, `dev/tests/test_curate.py`, `docs/core.md`, `dev/research/README.md`, `dev/notes/milestones/M7.md`, `dev/notes/milestones/README.md`, `dev/notes/state.md`. `dev/research/m7_cost/` holds the step-3 scripts, `frontier.png` and `days.json`. The 2026-12-07 brainstorm: `dev/notes/brainstorms/` (`raw_` and `processed_2026-12-07.md`, README), `dev/notes/ideas/active_collection.md` (new), `ideas/README.md`, `ideas/actors.md`, `ideas/where_distillation_pays.md`, `decisions.md` (D-58 to D-61), `CLAUDE.md` (the in-milestone audit, the code-guard rule), the guard: `.claude/settings.json`, `dev/scripts/agent_hooks.py`, `dev/tests/test_agent_hooks.py` (all new), `data_model.md`, `direction.md`, `milestones/README.md`.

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
- M7's test set (a person's work): **checked truth `20261207-004943-human.annotate-3c62`**, all 312 frames (it supersedes the 0–150 filing `c27b` and the 0–38 ones). Also the blind look, `20261206-154039-research.m7_dispute-e76c` (answers in `workspace/research/m7_test_set/dispute_answers.json`). The quick page's answers are in `workspace/research/m7_test_set/quick/`, and Sonnet's answers and the snapshots are in `workspace/research/m7_test_set/`. The view `m7_test_check` can go once FiftyOne is removed (M7 debt).
- `workspace/store` holds a person's work (the test sets, the pilot, the crops): never delete it to start over; back it up with `dev/scripts/backup_human_runs.sh`. Only its caches, `store/frames/` and `store/clips/`, are safe to delete.
