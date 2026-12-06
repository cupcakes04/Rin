# State: where we are now

> The handoff between sessions. The agent rewrites this file at the end of every session ([CLAUDE.md, "How we iterate"](../../CLAUDE.md#how-we-iterate)). Current truth only.

**Updated:** 2026-12-06 (M7 step 2c: the test set checked with SAM3 as teacher, Sonnet as a router and the person deciding (D-55); ranks 0–150 checked by the person and filed)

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
1. **Steps 2a and 2b are done:** the split and ingest, and the `boxmot.track` servant with tracks on the 24 test clips ([m7_test_set](../research/m7_test_set/README.md)).
2. **Step 2c, the check:**
   - **Ranks 0–38:** Gemini pre-checked them and the person reviewed. A blind look at 35 boxes where Sonnet disagreed reversed 25, so these ranks were refiled with the blind answers as `20261206-161654-human.annotate-8a62`. That led to D-55 as agreed (the judge routes and never answers in the view), D-34 changed (person boxes inside a crowd are kept), and the rule that a box is about its own frame (M7.md).
   - **Ranks 39–311:** 30 Sonnet subagents judged them and [route.py](../research/m7_test_set/route.py) routed them: 964 `unanswered` boxes on 213 frames.
   - **Where the person stands:** checked through rank 150, settling groups of routed boxes with one crowd box ([settle.py](../research/m7_test_set/settle.py) removes those at filing).
   - **Done tags:** at the user's request the agent tagged ranks 39–150 `done`, and later 76, 83 and 146 once fixed; 116 still holds 13 `unanswered` boxes.
   - Write-up: [m7_test_set, 2c](../research/m7_test_set/README.md#2c--the-check).
3. **Ranks 0–150 are filed:** `20261206-180222-human.annotate-c27b` (447 person and 136 crowd boxes on 151 frames), backed up. Next, the agent measures whether 151 frames are enough: resample the frames to get the spread of SAM3's AP against this truth, then compare it with the gaps M7 needs to tell apart. If it's too wide, the person continues from rank 151, already routed in `m7_test_check`.
4. **Then M7 step 3** ([M7.md](milestones/M7.md)), next session.

## Waiting on the user
- **Settle the scenario list** ([direction](direction.md#what-the-product-should-do-the-scenarios), S1–S7, drafted from the ideas and v1's ambition). The user owns it (D-56). Then M8 is chosen from it (D-57), with S2 favoured: point and track live, handing off to the edge.
- **Nothing to label.** The stopping point (rank 150) is confirmed or reopened by the spread measured in Next 3.
- **The stopping point:** the agent recommends rank 150 (151 frames), subject to the spread measured in Next 3. The user's view on night: in thermal, people are the bright shapes, so 3 night clips of 12 matter less than they look.
- **Commit:** the probe and this session:
  - `dev/research/m7_ltd_probe/` and `dev/research/m7_test_set/` (new);
  - `dev/scripts/progress.py`;
  - `src/rin/servants/boxmot/` and `src/rin/servants/__init__.py`;
  - `src/rin/servants/frame_cache.py`, `src/rin/store/layout.py`, `src/rin/viewer/` and `src/rin/human/annotate.py`;
  - `dev/tests/test_boxmot.py` and `dev/tests/test_viewer.py`;
  - `docs/core.md`;
  - `dev/notes/decisions.md`, `dev/notes/brainstorms/`, `dev/notes/models/README.md`, `dev/notes/ideas/review_by_exception.md`, `dev/notes/milestones/M7.md` (new), `dev/notes/milestones/README.md`, `dev/notes/heavy_data.md` and `dev/notes/state.md`;
  - `dev/research/README.md` and `dev/research/m7_datasets/README.md`.
  - the restructure (D-56):
    - `CLAUDE.md` and `src/rin/store/schema.py`;
    - `dev/notes/lessons/rin_v1.md` moved to `dev/notes/rin_v1.md`;
    - `dev/notes/usage.md` deleted;
    - `dev/notes/data_model.md` shrunk;
    - `dev/notes/direction.md`, with the scenarios;
    - `dev/notes/ideas/` (concept_naming, vlm_window_actions, review_by_exception).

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
- M7's test set (a person's work): **checked truth `20261206-180222-human.annotate-c27b`** (ranks 0–150; it supersedes the 0–38 filings), and the blind look `20261206-154039-research.m7_dispute-e76c` (answers in `workspace/research/m7_test_set/dispute_answers.json`). Keep the view `m7_test_check`: ranks 151–311 are routed in it. Sonnet's answers and the snapshots are in `workspace/research/m7_test_set/`.
- `workspace/store` holds a person's work (the test sets, the pilot, the crops): never delete it to start over; back it up with `dev/scripts/backup_human_runs.sh`. Only its caches, `store/frames/` and `store/clips/`, are safe to delete.
