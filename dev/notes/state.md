# State: where we are now

> The handoff between sessions. The agent rewrites this file at the end of every session ([CLAUDE.md, "How we iterate"](../../CLAUDE.md#how-we-iterate)). Current truth only.

**Updated:** 2026-12-10 (M8 closed after its outside audit and fixes; M9 to plan with the user)

## Phase

```mermaid
flowchart LR
    E["M1–M4<br/>core, test set,<br/>first curve ✅"] --> I["M5–M6<br/>new concepts,<br/>synthetic ✅"] --> D["Direction talk +<br/>consolidation ✅"] --> K["M7<br/>real footage:<br/>LTD thermal ✅"] -.->|side milestone| L["M8<br/>S2 hand-off<br/>on JRDB ✅"]
    L -.-> N["M9<br/>the loop on<br/>real footage"]
    K --> N
    style N fill:#fde68a,color:#000
```

## Done
- **M1–M8 closed**, each after its outside audit's triage. What exists and its rules: [docs/core.md](../../docs/core.md); setup: [docs/install.md](../../docs/install.md). 312 CPU tests. What was learned: the [research findings](../research/README.md), a tree of what is known with each finding graded (D-50); each milestone's write-ups are listed in [milestones/README.md](milestones/README.md).
- **M7 (closed 2026-12-08), LTD thermal people, one camera:** students on SAM3's unchecked labels beat stock from 25 frames (0.81–0.83 AP50 at 25, 0.91 at 500, against 0.608); people-first selection has no measured edge over random and raises false alarms on idle footage ([m7_students](../research/m7_students/README.md#verdict)); a motion cut before the teacher ([m7_cost](../research/m7_cost/README.md)); the test set checked in Rin's own page ([m7_test_set](../research/m7_test_set/README.md)).
- **M8 (closed 2026-12-10), a side milestone (D-63): S2's hand-off of a pointed person on JRDB** ([M8.md](milestones/M8.md)):
  - **SAM3 holds the person** at a look every 3rd frame (picked on dev): test 0.897 on target, 1.8% of out-of-view frames on a bystander; its looks stay right up to one a second (0.91) ([m8_sam3](../research/m8_sam3/README.md)).
  - **The edge pair** (yolo26s + ByteTrack, `track_thresh` tuned to 0.3 on dev; letting go whenever SAM3 looks and sees no one) is **between pass and fail**: −0.048 on target at SAM3 every 0.5 s, −0.080 at 1 s; the bystander slide is fixed; what's left is the id lost between looks, parked ([m8_edge](../research/m8_edge/README.md)).
  - New in Rin: `sam3.stream`, `boxmot.track` with memory in seconds, frames and BotSort with local ReID, `boxmot.embed_boxes`.
  - **The close audit** ([2026-12-10](../audits/2026-12-10.md#triage-2026-12-10-the-agent-decisions-the-users-in-chat)): all accepted and fixed (scoring's first held box, letting go at SAM3's no-box looks, the pass rule's inequality, paired point estimates, follower bugs, run pins, honest chronology); no GPU work redone.
- **No code guard (D-61):** the hard rules are the agent's to keep; only the compaction hook stays (`dev/scripts/agent_hooks.py`). Each plan marks the in-milestone audit step, for expensive steps only (the user, 2026-12-10).

## Next
1. **Plan M9 with the user** (D-63): the loop on real footage, D-17's pass and a first Round 2 (mining where students disagree with the teacher). Footage and concept are the user's call; start by checking the parked-debt triggers and reading the v1 parts M9 touches.

## Waiting on the user
- **Commit:** the M8 close: the audit report and its triage (`dev/audits/2026-12-10.md`); `dev/research/m8_sam3/` (`score.py`, `compare.py`, README), `dev/research/m8_edge/` (`handoff.py`, README); `src/rin/servants/boxmot/` (`__init__.py`, `embed.py`) and `dev/tests/test_boxmot.py`; `docs/core.md`; notes (M8.md, milestones README, research README, `ideas/tracker_tuning.md`, state). M8's run list `workspace/research/m8/runs.json` is gitignored (the store's pin).
- **M9's footage and concept.**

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
