"""A Claude Code hook: after a session is compacted, re-inject the current intent from disk (D-61).

    python3 dev/scripts/agent_hooks.py compact   # SessionStart after compaction

Wired in .claude/settings.json. Standard library only, so it runs with the system python3, outside any
venv. It prints state.md's Next and Waiting on the user, and the running milestone's head, since a
summarised session loses nuance first.
"""
import os
import re
import sys
from pathlib import Path

ROOT = Path(os.environ.get("CLAUDE_PROJECT_DIR") or Path(__file__).resolve().parents[2]).resolve()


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
    if sys.argv[1:] != ["compact"]:
        raise SystemExit("usage: agent_hooks.py compact")
    print(compact({}))


if __name__ == "__main__":
    main()
