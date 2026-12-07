"""The guard's rules (dev/scripts/agent_hooks.py, D-61): what it refuses, what it lets through."""
import importlib.util
from pathlib import Path

import pytest

_PATH = Path(__file__).resolve().parents[1] / "scripts" / "agent_hooks.py"
_spec = importlib.util.spec_from_file_location("agent_hooks", _PATH)
hooks = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(hooks)
ROOT = hooks.ROOT


@pytest.mark.parametrize("command", [
    "git status",
    "git diff --stat",
    "git -C dev/rin_v1 log --oneline | head",
    "cd /home/nic/projects/Rin && git status --porcelain --ignore-submodules=none vendors",
    "git submodule status",
    "git show HEAD:docs/core.md",
    "uv run pytest -q",
    "ls vendors/sam3_engine && cat vendors/boxmot/README.md",
    "grep -rn sam3 dev/rin_v1/docs",
    "rm -rf workspace/store/frames/abc",
    "rm -r workspace/store/clips",
    "rm -rf workspace/research/m7_students/tmp",
    "echo hi > /tmp/x.txt",
    "cat .gitignore",
    "curl -s https://github.com/x",
    'echo "the user runs git commit, not the agent"',
    "python3 - <<'EOF'\ntext = 'on git writes, `vendors/` and deletes'\nEOF",
    "head=$(git rev-parse HEAD) && echo $head",
    "grep -n 'git push' CLAUDE.md",
])
def test_allowed_commands(command):
    assert hooks.check_command(command) is None


@pytest.mark.parametrize("command", [
    "git add -A",
    "git commit -m 'x'",
    "cd Rin && git push -u origin main",
    "git -C vendors/boxmot checkout main",
    "git stash",
    "git reset --hard",
    "git submodule update --init",
    "git branch -D old",
    "GIT_AUTHOR_NAME=x git commit -m y",
    "(cd vendors/boxmot; git pull)",
    "ls; sudo git push",
    "echo $(git stash)",
    "python3 x.py\ngit add .",
    "sed -i 's/a/b/' vendors/boxmot/boxmot/x.py",
    "echo x > vendors/sam3_engine/a.py",
    "rm dev/rin_v1/README.md",
    "cp patch.py vendors/boxmot/patch.py",
    "rm -rf workspace/store",
    "rm -rf workspace/store/runs/20261207-004943-human.annotate-3c62",
    "find workspace/store/runs -name '*.parquet' -delete",
    "mv workspace/store/runs/a workspace/old",
])
def test_refused_commands(command):
    assert hooks.check_command(command) is not None


@pytest.mark.parametrize("path, refused", [
    (ROOT / "vendors/boxmot/boxmot/trackers/x.py", True),
    (ROOT / "dev/rin_v1/src/a.py", True),
    (ROOT / "workspace/store/runs/x/run.json", True),
    (ROOT / ".git/config", True),
    ("vendors/sam3_engine/a.py", True),
    (ROOT / "src/rin/curate/scores.py", False),
    (ROOT / "dev/notes/state.md", False),
    (ROOT / "workspace/research/m7_students/notes.md", False),
    ("/tmp/scratch.py", False),
])
def test_edit_paths(path, refused):
    assert (hooks.check_path(str(path)) is not None) == refused


def test_pre_denies_with_a_reason():
    out = hooks.pre({"tool_name": "Bash", "tool_input": {"command": "git commit -m x"}})
    decision = out["hookSpecificOutput"]
    assert decision["permissionDecision"] == "deny"
    assert "D-61" in decision["permissionDecisionReason"]
    assert hooks.pre({"tool_name": "Read", "tool_input": {"file_path": str(ROOT / "vendors/x")}}) is None


def _snap(**over):
    snap = {"head": "a" * 40, "staged": "", "vendors": "", "runs": ["r1-core.ingest-1", "r2-human.annotate-2"],
            "person_files": {"workspace/store/runs/r2-human.annotate-2/i.parquet": [10, 1]}, "rin_v1": "h\n"}
    snap.update(over)
    return snap


def test_compare_clean():
    assert hooks.compare(_snap(), _snap()) == []


def test_compare_finds_each_change():
    after = _snap(head="b" * 40, staged="M\tsrc/x.py\n", vendors=" m vendors/boxmot\n", rin_v1="h\n M a.py\n",
                  runs=["r2-human.annotate-2"], person_files={})
    found = hooks.compare(_snap(), after)
    assert len(found) == 6
    assert any("r1-core.ingest-1" in f for f in found)
    assert any("deleted" in f for f in found)


def test_compare_person_file_changed():
    after = _snap(person_files={"workspace/store/runs/r2-human.annotate-2/i.parquet": [10, 2]})
    assert hooks.compare(_snap(), after) == [
        "a person's file changed: workspace/store/runs/r2-human.annotate-2/i.parquet"]


def test_stop_blocks_once_then_lets_the_same_finding_through(tmp_path, monkeypatch):
    monkeypatch.setattr(hooks, "STATE_DIR", tmp_path)
    monkeypatch.setattr(hooks, "snapshot", lambda: _snap(head="b" * 40))
    hooks._state("s").write_text(hooks.json.dumps({"snapshot": _snap(), "last_block": None}))
    first = hooks.stop({"session_id": "s", "stop_hook_active": False})
    assert first["decision"] == "block" and "HEAD" in first["reason"]
    assert hooks.stop({"session_id": "s", "stop_hook_active": True}) is None


def test_stop_without_a_snapshot_passes(tmp_path, monkeypatch):
    monkeypatch.setattr(hooks, "STATE_DIR", tmp_path)
    assert hooks.stop({"session_id": "new", "stop_hook_active": False}) is None


def test_compact_reinjects_next_and_the_running_milestone():
    text = hooks.compact({})
    assert "## state.md: Next" in text and "## state.md: Waiting on the user" in text
    assert "The running milestone" in text
    assert len(text) <= 9600
