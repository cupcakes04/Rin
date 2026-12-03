"""Turn a long job's log into a short progress page the user can open, refreshed every minute.

    uv run python dev/scripts/progress.py LOG TOTAL OUT [PID]

LOG:   the job's log (stdout and stderr).
TOTAL: how many units the job finishes in all (students, videos, ...): lines starting with RESULT.
OUT:   the markdown page to write, e.g. workspace/research/m6_curve/progress.md.
PID:   the job's process id; the page is refreshed until it exits, then written one last time.
       Without it, the page is written once.

The page: units done of TOTAL, the average minutes per unit and the expected finish, the latest
progress-bar line (a training epoch), any Traceback, and every SELECTION / RESULT line so far.
"""
import os
import re
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")


def alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def write(log: Path, total: int, out: Path, running: bool) -> None:
    text = ANSI.sub("", log.read_text(errors="replace"))
    lines = [part.strip() for line in text.split("\n") for part in line.split("\r") if part.strip()]
    results = [ln for ln in lines if ln.startswith("RESULT")]
    marks = [ln for ln in lines if ln.startswith(("RESULT", "SELECTION", "THIN", "VAL"))]
    minutes = [float(x) for x in re.findall(r"\[(\d+(?:\.\d+)?) min\]", "\n".join(results))]
    bar = next((ln for ln in reversed(lines) if "it/s" in ln or "%" in ln), "")
    failed = "Traceback" in text
    state = "failed (see the Traceback below)" if failed else "running" if running else "finished"
    head = [f"# Progress: {log.name}", "",
            f"- **{len(results)} of {total} done**, {state}; page refreshed {datetime.now():%Y-%m-%d %H:%M}",
            f"- log: `{log}`"]
    if minutes and running:
        avg = sum(minutes) / len(minutes)
        left = max(total - len(results), 0) * avg
        head.append(f"- about {avg:.1f} min each; {left / 60:.1f} h left, done near {datetime.now() + timedelta(minutes=left):%H:%M}")
    if bar and running:
        head += ["", "Now:", "", "```", bar[-200:], "```"]
    if failed:
        head += ["", "```", text[text.rindex("Traceback"):][-3000:], "```"]
    head += ["", "## So far", "", "```", *marks, "```", ""]
    tmp = out.with_suffix(".tmp")
    tmp.write_text("\n".join(head))
    tmp.replace(out)  # the page is never seen half-written


def main() -> None:
    if len(sys.argv) not in (4, 5):
        sys.exit(__doc__)
    log, total, out = Path(sys.argv[1]), int(sys.argv[2]), Path(sys.argv[3])
    pid = int(sys.argv[4]) if len(sys.argv) == 5 else None
    out.parent.mkdir(parents=True, exist_ok=True)
    while pid is not None and alive(pid):
        write(log, total, out, running=True)
        time.sleep(60)
    write(log, total, out, running=False)


if __name__ == "__main__":
    main()
