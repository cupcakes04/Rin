"""Turn a long job's log into a short progress page the user can open, refreshed every minute.

    uv run python dev/scripts/progress.py LOG TOTAL OUT [PID]

LOG:   the job's log (stdout and stderr).
TOTAL: how many units the job finishes in all (students, videos, ...): lines starting with RESULT.
OUT:   the markdown page to write, e.g. workspace/research/m6_curve/progress.md.
PID:   the job's process id; the page is refreshed until it exits, then written one last time.
       Without it, the page is written once.

The page: units done of TOTAL, the average minutes per unit and the expected finish, the latest
progress-bar line (a training epoch), the Traceback if the job stopped on one, and every SELECTION /
RESULT line so far.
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
    if not log.exists():  # the shell may not have created it yet
        text = ""
    else:
        text = ANSI.sub("", log.read_text(errors="replace"))
    lines = [part.strip() for line in text.split("\n") for part in line.split("\r") if part.strip()]
    results = [ln for ln in lines if ln.startswith("RESULT")]
    marks = [ln for ln in lines if ln.startswith(("RESULT", "SELECTION", "THIN", "VAL"))]
    minutes = [float(x) for x in re.findall(r"\[(\d+(?:\.\d+)?) min\]", "\n".join(results))]
    bar = next((ln for ln in reversed(lines)
                if any(s in ln for s in ("it/s", "%", "images/s", "frames/s")) or re.match(r"\[\d+/\d+\] ", ln)), "")
    # Failed: a Traceback after the last finished unit, once the job has stopped (a log a resumed run
    # appends to may hold an old one).
    failed = not running and "Traceback" in text and text.rindex("Traceback") > max(text.rfind("RESULT"), -1)
    state = "failed (see the Traceback below)" if failed else "running" if running else "finished"
    head = [f"# Progress: {log.name}", "",
            f"- **{len(results)} of {total} done**, {state}; page refreshed {datetime.now():%Y-%m-%d %H:%M}",
            f"- log: `{log}`"]
    counter = re.search(r"(\d+)/(\d+) images, ([\d.]+) images/s", bar) if running else None
    if counter and float(counter.group(3)) > 0:  # a servant's own counter beats the average over units
        done_i, total_i, rate = int(counter.group(1)), int(counter.group(2)), float(counter.group(3))
        left = (total_i - done_i) / rate / 60
        head.append(f"- this run: {done_i:,} of {total_i:,} images at {rate} images/s; {left / 60:.1f} h left, "
                    f"done near {datetime.now() + timedelta(minutes=left):%H:%M}")
    elif minutes and running:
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
