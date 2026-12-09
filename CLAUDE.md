# Rin: working guide

Loaded automatically every session. Everything needed to continue lives on disk: no session depends on an earlier chat.

## The project in one line
Raw video in → the frames worth labelling, labelled by teacher models and checked by a person → small student models, with numbers proving the selection helped. That loop is the **holy grail** ([dev/notes/ideas/holy_grail.md](dev/notes/ideas/holy_grail.md)); everything else comes after it.

## How we iterate

This is the only place the working loop is described; other docs link here.

```mermaid
flowchart LR
    B["User writes freely<br/>dev/notes/brainstorms/brainstorm.md"] --> I["Agent ingests: judges honestly,<br/>discusses in chat, files points into<br/>ideas/ · decisions.md · direction.md"]
    I --> A["User reads decisions,<br/>answers Proposed / Open,<br/>checks direction"]
    A --> M["Next milestone<br/>(planned one ahead)"]
    M --> X["Agent builds and runs<br/>(CPU and GPU) · user checks"]
    X --> S["dev/notes/state.md<br/>handoff"]
    S --> B
```

**Session start:**
1. Read this file, then [dev/notes/state.md](dev/notes/state.md), then run `git status`.
2. If `dev/notes/brainstorms/brainstorm.md` has text, ingest it first:
   - discuss it;
   - file each point under `dev/notes/`;
   - add a dated `processed_*.md` (where each point went) and a `raw_*.md` (the user's text) to `dev/notes/brainstorms/`;
   - empty the inbox.
3. If a report in `dev/audits/` has no "Triage" section yet, triage it (see "Audits").
4. Confirm the next step with the user before coding.

**Session end:**
1. Rewrite `dev/notes/state.md`: done, next, waiting on the user.
2. Update the decisions, ideas and milestone file the work touched.
3. Compact: delete what no longer holds.

**Audits:** when a milestone's steps are done, and before it closes, the user may give [dev/audit.md](dev/audit.md) to an outside agent, on purpose another model (its blind spots differ from Claude's), in a fresh session. It reads widely and writes one report to `dev/audits/<date>.md`. Not to the inbox: the inbox is the user's voice, a report is another model's view. Breadth is the auditor's job, precision the engineering session's:
- **The prompt never says what to look for**, only how to write a finding down (file and line). Steering the auditor makes it look where the agent would, which defeats using another model.
- **The report is a perspective, not a to-do list.** At triage the agent verifies against the code only the findings that would change the next milestone or an agreed decision, and gives the user a short triage in chat. The user decides what becomes work; that work goes where any work goes (milestone file, decisions).
- **The record** is a short "Triage" section the agent appends to the report: each finding accepted, kept for later, or rejected, one line each with a reason.
- **Only the obligations move into the notes** (D-35). Accepted findings become work like any other (milestone file, decisions). Each kept finding becomes one row in [parked debt](dev/notes/milestones/README.md#parked-debt): what to do, its trigger, a link to the report section. The finding's detail stays in the report, so a report is read once, at triage, and never again by habit.
- **The milestone closes after the triage**, not before: accepted fixes land in its own file, so the next milestone starts from numbers that hold. M3 and M4 were both closed first and had to be reopened.
- **An audit inside the milestone, triggered by the agent** (D-61). When planning a milestone, the agent marks the step where a wrong assumption would cost the most (usually the most expensive run) with `**Audit before this step.**`. On reaching it, the agent stops before running anything and asks the user to run the outside audit; the step waits for the triage. The audit at the milestone's close still happens as above.
- The agent never runs an audit itself.

**Inbox vs chat:** the inbox is for big things: new intent, new ideas, changes of direction. Day-to-day milestone work (questions, feedback, small calls) happens in chat as usual, and follows the same loop on a smaller scale.

**Chat is not storage:** conclusions go to disk in the same session, into the milestone file, `decisions.md` or `state.md`. **Over-documenting is also a failure:** one fact lives in one place, and every other doc links to it.

## Where things live

```mermaid
flowchart TB
    R["Rin/"] --> DEV["dev/<br/>everything about building Rin"]
    R --> SRC["src/ · pyproject.toml<br/>the code (from M1)"]
    R --> DOCS["docs/<br/>the repo's real docs (from M1)"]
    R --> V["vendors/"]
    R --> W["workspace/<br/>(gitignored)"]
    DEV --> N["notes/"] & RS["research/"] & AU["audits/"] & SC["scripts/"] & T["tests/"] & V1["rin_v1/ (gitignored)"]
```

| Path | What |
|---|---|
| [dev/notes/README.md](dev/notes/README.md) | Map of the working notes and reading order |
| [dev/notes/state.md](dev/notes/state.md) | **Handoff:** where we are, what's next, what waits on the user |
| [dev/notes/brainstorms/brainstorm.md](dev/notes/brainstorms/brainstorm.md) | **The user's inbox** |
| `dev/notes/` (rest) | direction, decisions, ideas, milestones (`README.md` index with parked debt, one file per running milestone), models, data, rin_v1: see [dev/notes/README.md](dev/notes/README.md) |
| `dev/research/` | Experiment write-ups: the question, the run ids, small result tables and plots, the verdict. Raw runs stay in `workspace/store/` |
| `dev/scripts/` | Small runnable helpers (e.g. `pull_meva.sh`) |
| [dev/audit.md](dev/audit.md) | The short prompt for an outside audit (see "Audits" above) |
| `dev/audits/` | Outside audit reports, one per audit, each ending with the agent's triage |
| `dev/tests/` | Tests (from M1) |
| `dev/rin_v1/` | Old repo, read-only reference, gitignored (see "Using rin_v1") |
| `docs/` | The repo's real documentation for someone using Rin: installation, usage. Starts in M1, when there is something to install |
| `src/` | The code (from M1) |
| `vendors/` | Git submodules: the user's engines plus upstream repos (see "Vendors") |
| `workspace/` | Everything heavy and local, gitignored: `media/`, `checkpoints/`, and from M1 `store/` ([dev/notes/heavy_data.md](dev/notes/heavy_data.md)) |

The root stays at `CLAUDE.md`, `dev/`, `docs/`, `src/`, `vendors/`, `workspace/`, plus `pyproject.toml` and `uv.lock` (the core environment, [docs/install.md](docs/install.md)). Anything else goes inside one of them.

## Roles
- **User (executive + manager):** writes intent and feedback into the inbox, answers decisions, owns direction, the scenarios, the workflows (how a person works with Rin) and the capability map (D-56). An electrical engineer, not a software engineer, who wants to learn: explain software choices in plain terms (what it does, why, what breaks without it), and teach the workflows and capabilities through worked drafts.
- **Agent (execution):** turns brainstorms into ideas and decisions; owns the research workbench in `src/rin` (its API and data model, D-56), servants, the store, jobs and environments; plans milestones. Brings large decisions to the user with one recommendation, not a survey.

## Vendors
- **The user's own engines** (`sam3_engine`, `gemma_emb_engine`): the user maintains them. When a servant needs something they lack, the agent asks for a **feature request in chat**: what, why, and the call the agent wants to make. The request goes in `dev/notes/state.md` under "Waiting on the user" until it ships. Meanwhile the agent does not patch around it, **and holds the runs whose answer depends on it** (no sweeps exploring a workaround): it asks as soon as the gap is found, and resumes when the engine ships (the user, 2026-12-09).
- **Upstream repos** (`boxmot`): never modify. Work around them in the servant, and record the workaround in [dev/notes/models/README.md](dev/notes/models/README.md).

## Using rin_v1
`dev/rin_v1/` is a source of **facts**, not code to port (D-18).
- **When:** at the start of each milestone, read the parts of v1 that the milestone touches: the "Worth reading" table in [dev/notes/rin_v1.md](dev/notes/rin_v1.md), plus the matching `dev/rin_v1/docs/notes/` and v1 source.
- **What to take:** gotchas, working settings, label lists and test cases go to [dev/notes/models/](dev/notes/models/README.md) or the milestone file. Code is written fresh, organised modularly (D-18); nothing is copied.
- **Never:** import from `rin_v1`, or copy its structure (pillars, contracts, Master/Recorder/Servant classes, staging).
- **Attitude:** respect v1 as a predecessor as it already paid for its lessons,. Within the parts the milestone touches, don't skip v1 to stay "unbiased", missing a lesson v1 already learned costs more than reading too much. The bias to avoid is in decisions: take v1's *reasons* (the bug or constraint behind a choice), then decide fresh.


## Rules
- **No sycophancy, no pedantry.** Give the honest view, including "this won't work".
- **Ask, don't guess.** If a request is ambiguous, ask one short question with a recommended answer.
- **Diagrams.** Rin is a flow-based design: use mermaid diagrams in docs wherever a flow, a loop or a structure is involved.
- **Flag debt.** Name every shortcut and its later cost. Two kinds:
  - **To fix:** a real flaw the work will hit. Goes in the running milestone file and is fixed before the milestone closes.
  - **Parked:** fine to leave until something specific happens. Goes in [dev/notes/milestones/README.md](dev/notes/milestones/README.md#parked-debt) with its **trigger** (the event that makes it worth doing); each milestone start checks the triggers.
- **Fail loudly.** No bare `except`, no silent fallbacks, no defaults that hide a missing input.
- **No unmeasured claims.** No speed or accuracy numbers in docs unless measured here.
- **Current truth only.** Rewrite docs in place. No changelogs, "superseded by" notes or ticked-off lists. Git keeps history.
- **No bloat.** No copied model cards (link them, record only what they leave out), no empty placeholder files, no plans more than one milestone ahead.
- **Relative links** in docs.
- **The user runs git** (add, commit, push). The agent may read with status/diff/log.
- **The agent may run GPU work** (the user's call, 2026-11-25). Check the GPU is free first (`nvidia-smi`), run one GPU job at a time, and report what ran and what it measured. What needs the user's eyes (judging frames, a viewer) is handed over as numbered steps, each saying what pass and fail look like.
- **Long jobs get a progress page** (the user, 2026-12-03). Any job expected to run longer than about 15 minutes (GPU training, labelling a pool) writes its log to `workspace/`, and the agent starts `dev/scripts/progress.py LOG TOTAL OUT PID` beside it (one background command: `JOB > LOG 2>&1 & pid=$!; python3 dev/scripts/progress.py LOG TOTAL OUT $pid; wait $pid`), which refreshes a markdown page every minute: units done, the expected finish, the current epoch, any error. The agent's message that starts the job gives the page as a clickable link, so the user can check progress without asking. Short CPU work needs none.
- **Hard rules, held by the agent** (D-61): the user runs git, `vendors/` and `dev/rin_v1/` are read-only, a person's work in `workspace/store` (their answers, checks and `human.*` runs) is deleted only on the user's yes, since nothing rebuilds it (`store/frames/` and `store/clips/` are caches, free to delete). No code guard enforces them (the user's call, 2026-12-07). After compaction, a hook re-injects the current intent: [dev/scripts/agent_hooks.py](dev/scripts/agent_hooks.py), wired in `.claude/settings.json`.
- **Hardware:** one RTX 4070 Ti SUPER (16 GB), WSL2.
