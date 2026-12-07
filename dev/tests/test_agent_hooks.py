"""The compaction hook (dev/scripts/agent_hooks.py, D-61): what it re-injects."""
import importlib.util
from pathlib import Path

_PATH = Path(__file__).resolve().parents[1] / "scripts" / "agent_hooks.py"
_spec = importlib.util.spec_from_file_location("agent_hooks", _PATH)
hooks = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(hooks)


def test_compact_reinjects_next_and_the_running_milestone():
    text = hooks.compact({})
    assert "## state.md: Next" in text and "## state.md: Waiting on the user" in text
    assert "The running milestone" in text
    assert len(text) <= 9600
