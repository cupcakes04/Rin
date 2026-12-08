"""The store's superseded runs, for a milestone's close: lists them; deletes them only with --delete.

    uv run python dev/scripts/superseded_runs.py            # list
    uv run python dev/scripts/superseded_runs.py --delete   # after the user's yes

A run is kept when the current notes, write-ups, scripts or docs cite it (full id, or a 4-character
suffix no other run shares), when a research result file (workspace/research/**/*.json, the numbers
write-ups quote) or a check's task.json (workspace/store/checks/, filed or not) names its full id, when it carries a milestone tag (a key `m1`, `m2`, ...: research
scripts tag the runs they find by tag, e.g. {"m6": "step4b"}), when it is a person's work or an
ingest, when a kept run depends on it, or when it is a prediction or score of a kept model (the
numbers write-ups report). Audit reports don't count: they are read once, at triage. Everything
else is listed, and deleted children before parents.

A milestone tag pins a run without any list to keep up to date (a hand-kept list missed M6's 138
students, audit 2026-12-04 §2.1). To let a tagged run go, delete it by hand with `m.delete`.
"""
import json
import re
import sys
from pathlib import Path
from rin import Master

MILESTONE_TAG = re.compile(r"^m\d+$")

m = Master("workspace/store")
rows = m.sql("SELECT run_id, step, inputs, tags FROM runs").fetchall()
runs = {r: (step, inputs or []) for r, step, inputs, _ in rows}
text = ""
for root in ("dev/notes", "dev/research", "dev/scripts", "docs"):
    for p in Path(root).rglob("*"):
        if p.suffix in (".md", ".py", ".sh"):
            text += p.read_text()
text += Path("CLAUDE.md").read_text()
tokens = set(re.findall(r"\b[0-9a-f]{4}\b", text))
pinned = {r for r in runs if r in text or (r[-4:] in tokens and len([x for x in runs if x[-4:] == r[-4:]]) == 1)}
# Full ids only here: result files are long, and a 4-character match in them would pin by accident.
# Audit 2026-12-07 §1.6: 28 runs M7's write-ups rest on were cited only in these files.
results = " ".join(p.read_text() for p in [*Path("workspace/research").rglob("*.json"),
                                            *Path("workspace/store/checks").glob("*/task.json")])
pinned |= {r for r in runs if r in results}
pinned |= {r for r, _, _, tags in rows if any(MILESTONE_TAG.match(k) for k in json.loads(tags or "{}"))}
pinned |= {r for r, (step, _) in runs.items() if step.startswith("human.") or step == "core.ingest"}
keep, todo = set(), list(pinned)
while todo:
    r = todo.pop()
    if r in keep or r not in runs:
        continue
    keep.add(r)
    todo.extend(runs[r][1])
# A kept model's predictions and their scores hold the numbers the write-ups report: keep them too.
grew = True
while grew:
    extra = {r for r, (step, inputs) in runs.items() if r not in keep and step in ("yolo.predict", "evaluate.coco")
             and inputs and inputs[0] in keep and runs[inputs[0]][0] in ("yolo.train", "yolo.predict")}
    grew = bool(extra)
    todo = list(extra)
    while todo:
        r = todo.pop()
        if r not in keep:
            keep.add(r)
            todo.extend(runs[r][1])
gone_set = set(runs) - keep
# Children before parents (run ids alone can't order runs started in the same second).
gone = []
while gone_set:
    leaves = sorted(r for r in gone_set if not any(r in runs[c][1] for c in gone_set))
    gone += leaves
    gone_set -= set(leaves)  # newest first: children before parents
by_step = {}
for r in gone:
    by_step.setdefault(runs[r][0], []).append(r)
print(f"{len(runs)} runs, keep {len(keep)}, delete {len(gone)}")
for step, ids in sorted(by_step.items()):
    print(f"  {step:20s} {len(ids):3d}  {', '.join(i[-4:] for i in sorted(ids))}")
# A file is freed only when every hard link to it goes: export.yolo's images are links into the
# frame cache, which stays.
links, sizes = {}, {}
for r in gone:
    for f in m.layout.run_dir(r).rglob("*"):
        if f.is_file():
            st = f.stat()
            key = (st.st_dev, st.st_ino)
            links[key] = links.get(key, 0) + 1
            sizes[key] = (st.st_size, st.st_nlink)
size = sum(n for key, (n, nlink) in sizes.items() if links[key] == nlink)
print(f"frees {size / 2**30:.1f} GiB")
if "--delete" in sys.argv:
    for r in gone:
        m.delete(m.run(r))
    print("deleted", len(gone))
