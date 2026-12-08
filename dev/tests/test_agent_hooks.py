"""The compaction hook (dev/scripts/agent_hooks.py, D-61): what it re-injects."""
import importlib.util
from pathlib import Path

import pytest

_PATH = Path(__file__).resolve().parents[1] / "scripts" / "agent_hooks.py"
_spec = importlib.util.spec_from_file_location("agent_hooks", _PATH)
hooks = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(hooks)

_STATE = "# State\n\n## Done\n- M1\n\n## Next\n1. Choose M9.\n\n## Waiting on the user\n- Commit.\n"


@pytest.fixture
def root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    (tmp_path / "dev" / "notes" / "milestones").mkdir(parents=True)
    (tmp_path / "dev" / "notes" / "state.md").write_text(_STATE)
    monkeypatch.setattr(hooks, "ROOT", tmp_path)
    return tmp_path


def test_compact_reinjects_next_and_the_newest_running_milestone(root: Path) -> None:
    ms = root / "dev" / "notes" / "milestones"
    ms.joinpath("M9.md").write_text("# M9\nold head\n## Step 1\nsteps")
    ms.joinpath("M10.md").write_text("# M10\nthe goal\n## Step 1\nnot re-injected")
    text = hooks.compact({})
    assert "## state.md: Next\n1. Choose M9." in text and "## state.md: Waiting on the user\n- Commit." in text
    assert "The running milestone, M10.md" in text and "the goal" in text
    assert "not re-injected" not in text and "old head" not in text


def test_compact_between_milestones_has_no_milestone_section(root: Path) -> None:
    text = hooks.compact({})
    assert "## state.md: Next" in text and "The running milestone" not in text


def test_compact_on_the_live_repo_stays_short() -> None:
    text = hooks.compact({})
    assert "## state.md: Next" in text and "## state.md: Waiting on the user" in text
    assert len(text) <= 9600


def test_compact_fails_loudly_without_a_next_section(root: Path) -> None:
    (root / "dev" / "notes" / "state.md").write_text("# State\n## Waiting on the user\n- x\n")
    with pytest.raises(ValueError, match="Next"):
        hooks.compact({})
