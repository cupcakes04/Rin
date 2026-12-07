"""Claude Code hooks that hold Rin's hard rules in code, not in the agent's memory (D-61).

    python3 dev/scripts/agent_hooks.py pre      # PreToolUse: refuse a forbidden edit or command
    python3 dev/scripts/agent_hooks.py snap     # UserPromptSubmit: snapshot what is protected
    python3 dev/scripts/agent_hooks.py stop     # Stop: compare against the snapshot, send a mismatch back
    python3 dev/scripts/agent_hooks.py compact  # SessionStart after compaction: re-inject the intent

Wired in .claude/settings.json. Each reads the hook's JSON on stdin. Standard library only, so it
runs with the system python3, outside any venv.

The hard rules (CLAUDE.md):
- The user runs git: only read-only git subcommands pass.
- `vendors/` and `dev/rin_v1/` are read-only.
- A person's work in `workspace/store` is never deleted or changed: no run folder may disappear,
  and no file of a `human.*` run may change. `store/frames/` and `store/clips/` are caches, free to delete.

Two layers, because a shell command can write files in ways no pattern sees: `pre` refuses what it
can recognise before it runs; `stop` compares what actually changed on disk since the user's message.
`pre` fails closed: if it crashes, the tool call is refused with the error.
"""
import hashlib
import json
import os
import re
import subprocess
import sys
import traceback
from pathlib import Path

ROOT = Path(os.environ.get("CLAUDE_PROJECT_DIR") or Path(__file__).resolve().parents[2]).resolve()
STATE_DIR = ROOT / "workspace" / ".agent_hooks"

READ_ONLY = ("vendors", "dev/rin_v1", ".git")
"""Folders the agent never writes, by an edit tool or a shell command."""
STORE = "workspace/store"
STORE_CACHES = ("workspace/store/frames", "workspace/store/clips")
"""Inside the store, only these may be deleted (D-29: rebuilt on demand)."""
RUNS = ROOT / STORE / "runs"
PERSON_RUN = "-human."
"""A run folder whose name holds this is a person's work (as dev/scripts/backup_human_runs.sh)."""

GIT_READ = {
    "status", "diff", "log", "show", "blame", "ls-files", "ls-tree", "rev-parse", "grep",
    "describe", "shortlog", "cat-file", "whatchanged", "check-ignore", "rev-list", "help", "version",
}
"""Git subcommands that only read. Every other subcommand is the user's."""
GIT_READ_SECOND = {"submodule": {"status", "summary"}, "stash": {"list", "show"}, "remote": {"-v"}}
"""Subcommands that read only with a given second word (`git submodule status`)."""

WRITE_TOOLS = {"Edit", "Write", "MultiEdit", "NotebookEdit"}
"""Tools that write a file; their target is checked against the read-only folders."""

_GIT = re.compile(
    r"(?:\$\(|[({`]|\s)*(?:\w+=\S*\s+|(?:sudo|time|command|exec|xargs|nohup)\s+)*"
    r"git((?:\s+(?:-C\s+\S+|-c\s+\S+|--?[\w-]+(?:=\S+)?))*)\s+([a-z][\w-]*)(?:\s+(\S+))?"
)
"""A git call where the shell would run one: at the start of a command, after env settings or a
wrapper like `sudo`. Not `git` inside prose or a quoted string mid-line, which the shell never runs."""
_SEGMENT = re.compile(r"&&|\|\||[;|\n]|\$\(|`")
_WRITE_VERB = re.compile(r"(?<![\w-])(rm|rmdir|mv|touch|truncate|tee|patch|chmod|chown|ln|unlink|dd)(?![\w-])|sed\s+(-\S*\s+)*-i|-delete\b|rmtree|\.unlink\(|\.rename\(|\.write_(text|bytes)\(")
_DELETE_VERB = re.compile(r"(?<![\w-])(rm|rmdir|mv|unlink|truncate)(?![\w-])|-delete\b|rmtree|\.unlink\(|\.rename\(")
_REDIRECT = re.compile(r">>?\s*['\"]?(\S+)")


# ---------- pre: refuse before it runs ----------

def _rel(path: str) -> str:
    """`path` relative to the repo root, '/'-separated; '' for the root, and the absolute path if outside."""
    p = Path(path)
    if not p.is_absolute():
        p = ROOT / p
    p = Path(os.path.normpath(p))
    try:
        return p.relative_to(ROOT).as_posix()
    except ValueError:
        return p.as_posix()


def _under(rel: str, folder: str) -> bool:
    return rel == folder or rel.startswith(folder + "/")


def check_path(path: str) -> str | None:
    """Why an edit tool may not write `path`, or None if it may."""
    rel = _rel(path)
    for folder in READ_ONLY:
        if _under(rel, folder):
            return f"`{folder}/` is read-only (CLAUDE.md, Vendors and Using rin_v1)."
    if _under(rel, STORE):
        return "`workspace/store` is written by Rin's code, never edited by hand: it holds a person's work."
    return None


def _mentions(segment: str, folder: str) -> bool:
    return re.search(r"(?<![\w-])" + re.escape(folder) + r"(/|\b)", segment) is not None


def check_command(command: str) -> str | None:
    """Why a shell command may not run, or None if it may."""
    for seg in _SEGMENT.split(command):
        m = _GIT.match(seg)
        if m is None:
            continue
        sub, second = m.group(2), m.group(3)
        if sub in GIT_READ:
            continue
        if sub in GIT_READ_SECOND and second in GIT_READ_SECOND[sub]:
            continue
        return f"`git {sub}` writes to git: the user runs git (CLAUDE.md, Rules). Read-only git is fine."
    for seg in _SEGMENT.split(command):
        for folder in READ_ONLY:
            if not _mentions(seg, folder):
                continue
            if _WRITE_VERB.search(seg) or any(_under(_rel(t), folder) for t in _REDIRECT.findall(seg)):
                return f"this looks like a write to `{folder}/`, which is read-only (CLAUDE.md)."
            words = seg.split()
            if words and words[0] == "cp" and _under(_rel(words[-1]), folder):
                return f"this copies into `{folder}/`, which is read-only (CLAUDE.md)."
        if _DELETE_VERB.search(seg):
            for m in re.finditer(r"workspace/store(/[^\s'\"]*)?", seg):
                target = m.group(0).rstrip("/")
                if not any(_under(target, cache) for cache in STORE_CACHES):
                    return ("this deletes or moves inside `workspace/store`, which holds a person's work; "
                            "only `store/frames/` and `store/clips/` are caches (CLAUDE.md, Repo facts in state.md).")
    return None


def pre(event: dict) -> dict | None:
    tool, args = event.get("tool_name", ""), event.get("tool_input", {})
    if tool == "Bash":
        why = check_command(args["command"])
    elif tool in WRITE_TOOLS:
        why = check_path(args.get("file_path") or args["notebook_path"])
    else:
        why = None  # reading is always fine
    if why is None:
        return None
    return {"hookSpecificOutput": {
        "hookEventName": "PreToolUse",
        "permissionDecision": "deny",
        "permissionDecisionReason": f"Guard (D-61): {why}",
    }}


# ---------- snap and stop: compare what changed on disk ----------

def _git(*args: str, cwd: Path = ROOT) -> str:
    return subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, check=True).stdout


def snapshot() -> dict:
    """What a turn must not change: git's HEAD and index, the read-only trees, the store's runs."""
    snap = {
        "head": _git("rev-parse", "HEAD").strip(),
        "staged": _git("diff", "--cached", "--name-status"),
        "vendors": _git("status", "--porcelain", "--ignore-submodules=none", "vendors"),
        "runs": sorted(p.name for p in RUNS.iterdir()) if RUNS.is_dir() else [],
        "person_files": {},
    }
    v1 = ROOT / "dev" / "rin_v1"
    if (v1 / ".git").exists():
        snap["rin_v1"] = _git("rev-parse", "HEAD", cwd=v1) + _git("status", "--porcelain", cwd=v1)
    for run in snap["runs"]:
        if PERSON_RUN in run:
            for f in (RUNS / run).rglob("*"):
                if f.is_file():
                    st = f.stat()
                    snap["person_files"][f.relative_to(ROOT).as_posix()] = [st.st_size, st.st_mtime_ns]
    return snap


def compare(before: dict, after: dict) -> list[str]:
    """One line per protected thing the turn changed."""
    found = []
    if before["head"] != after["head"]:
        found.append(f"a git commit or checkout happened (HEAD {before['head'][:8]} -> {after['head'][:8]})")
    if before["staged"] != after["staged"]:
        found.append("the git index changed (something was staged or unstaged)")
    if before["vendors"] != after["vendors"]:
        found.append("`vendors/` changed: " + (after["vendors"].strip() or "back to clean") )
    if before.get("rin_v1") != after.get("rin_v1"):
        found.append("`dev/rin_v1/` changed")
    gone = sorted(set(before["runs"]) - set(after["runs"]))
    if gone:
        found.append(f"{len(gone)} run folder(s) disappeared from the store: " + ", ".join(gone[:5]))
    for path, stat in before["person_files"].items():
        now = after["person_files"].get(path)
        if now is None:
            found.append(f"a person's file was deleted: {path}")
        elif now != stat:
            found.append(f"a person's file changed: {path}")
    return found


def _state(session: str) -> Path:
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    return STATE_DIR / f"{re.sub(r'[^\w-]', '_', session)}.json"


def snap(event: dict) -> None:
    _state(event["session_id"]).write_text(json.dumps({"snapshot": snapshot(), "last_block": None}))


def stop(event: dict) -> dict | None:
    path = _state(event["session_id"])
    if not path.exists():
        return None  # no message in this session since the hooks were installed: nothing to compare to
    state = json.loads(path.read_text())
    found = compare(state["snapshot"], snapshot())
    if not found:
        return None
    key = hashlib.sha256("\n".join(found).encode()).hexdigest()
    if event.get("stop_hook_active") and state.get("last_block") == key:
        return None  # same finding twice: the agent was told to report it to the user; let the turn end
    state["last_block"] = key
    path.write_text(json.dumps(state))
    return {"decision": "block", "reason": (
        "Guard (D-61): since the user's last message, protected things changed:\n- " + "\n- ".join(found)
        + "\nUndo it if this turn did it. If it can't be undone, or the user did it meanwhile "
        "(e.g. a commit), say so plainly in your reply and end the turn; the same finding passes the second time."
    )}


# ---------- compact: re-inject the intent ----------

def _section(text: str, heading: str) -> str:
    m = re.search(rf"^## {re.escape(heading)}\n(.*?)(?=^## |\Z)", text, re.S | re.M)
    if m is None:
        raise ValueError(f"state.md has no '## {heading}' section")
    return m.group(1).strip()


def compact(event: dict) -> str:
    notes = ROOT / "dev" / "notes"
    state = (notes / "state.md").read_text()
    milestones = sorted(notes.glob("milestones/M*.md"), key=lambda p: int(re.sub(r"\D", "", p.stem) or 0))
    parts = [
        "Context re-injected after compaction (D-61). The summary above may have lost nuance; "
        "this is the current intent on disk. CLAUDE.md's rules still hold.",
        "## state.md: Next\n" + _section(state, "Next"),
        "## state.md: Waiting on the user\n" + _section(state, "Waiting on the user"),
    ]
    if milestones:
        m = milestones[-1]
        head = re.split(r"^## Step", m.read_text(), maxsplit=1, flags=re.M)[0].strip()
        parts.append(f"## The running milestone, {m.name}, up to its steps\n" + head[:3000])
    text = "\n\n".join(parts)
    return text[:9500] + ("\n[cut at 9,500 characters: read dev/notes/state.md]" if len(text) > 9500 else "")


def main() -> None:
    mode = sys.argv[1]
    event = json.load(sys.stdin)
    if mode == "pre":
        try:
            out = pre(event)
        except Exception:  # fail closed: a guard that crashed must not let the call through
            out = {"hookSpecificOutput": {
                "hookEventName": "PreToolUse", "permissionDecision": "deny",
                "permissionDecisionReason": "Guard (D-61) crashed, so the call is refused:\n" + traceback.format_exc(),
            }}
    elif mode == "snap":
        snap(event)
        out = None
    elif mode == "stop":
        out = stop(event)
    elif mode == "compact":
        print(compact(event))
        return
    else:
        raise SystemExit(f"unknown mode {mode!r}: pre, snap, stop or compact")
    if out is not None:
        print(json.dumps(out))


if __name__ == "__main__":
    main()
