"""M6 step 5a, second look: a blind re-check of the people where SAM3 and the first check disagree.

    uv run python dev/research/m6_ppe_teacher/recheck.py view    # crops, then the FiftyOne grid
    uv run --project src/rin/viewer fiftyone app launch m6_ppe_recheck   # the person tags tiles
    uv run python dev/research/m6_ppe_teacher/recheck.py file    # file the answers as a run

Why (README, "5b: the teachers, first pass"): 90 of 111 frames held 2-3 overlapping checked boxes,
so a class could land on the neighbouring box, and some of SAM3's "false alarms" look like clear vests.

Which people: every clear person (not `unsure`) where T1's first-pass rule (SAM3 "safety vest"
>= 0.3, "hard hat" >= 0.65, each box at least 70% inside the person's box, a hard hat in its top
30%) disagrees with the first check on the vest or the hard hat, plus as many drawn at random from
the people where both agree, all shuffled. The person doesn't know which is which, and no SAM3 box
is shown: one person per tile, cropped with margin, only their box drawn.

Tags per tile: `vest` (reflective stripes on the torso, vest or jacket), `hat` (a hard hat, not a
cap), both for both, `unsure` if either can't be told or the box isn't a person; no tag for neither.
Every tile counts as answered, so untagged means neither.

`file` writes run `human.m6_ppe_recheck` (`human.`: a person's work, so it is backed up and never deleted) (inputs: the first check and the SAM3 run): an
`instances` table of the re-checked boxes, copied from the first check with the new class. The
re-check's answer replaces the first one for those people.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import teachers as T  # noqa: E402
from tiles_fo import crop_tile, tiles  # noqa: E402

from rin.servants.frame_cache import cached_frames  # noqa: E402

NAME, SEED = "m6_ppe_recheck", 0
OUT = Path("workspace/research/m6_ppe_teacher/recheck")
m = T.m


def fiftyone(spec: dict) -> None:
    tiles(spec, OUT)


def picks():
    checked, sam = m.run(T.CHECKED), None
    sam = T.sam3_run(checked)
    rows = T.people(checked)
    t1, _ = T.t1_scores(rows, sam)
    dis = ((t1["v_safety_vest"] >= 0.3) != rows["vest"].to_numpy()) | ((t1["h_hard_hat"] >= 0.65) != rows["hat"].to_numpy())
    rng = np.random.default_rng(SEED)
    agree = np.flatnonzero(~dis)
    chosen = np.concatenate([np.flatnonzero(dis), rng.choice(agree, size=int(dis.sum()), replace=False)])
    order = chosen[rng.permutation(len(chosen))]
    return checked, sam, rows, order, dis


def view() -> None:
    checked, sam, rows, order, dis = picks()
    paths = {(a, b): p for a, b, p in cached_frames(m, checked)}
    OUT.mkdir(parents=True, exist_ok=True)
    shown = []
    for k, i in enumerate(order):
        p = rows.iloc[i]
        path = (OUT / f"tile_{k:03d}.jpg").resolve()
        crop_tile(paths[(p.media_id, p.frame_idx)], (p.x0, p.y0, p.x1, p.y1), path)
        shown.append({"path": str(path), "instance_idx": int(p.instance_idx)})
    fiftyone({"command": "load", "name": NAME, "tiles": shown})
    print(f"{len(shown)} tiles ({int(dis.sum())} disagreements, as many agreements, shuffled)")
    print(f"Open it:  uv run --project src/rin/viewer fiftyone app launch {NAME}")


def file() -> None:
    checked, sam, rows, order, dis = picks()
    out = OUT / "answers.json"
    fiftyone({"command": "dump", "name": NAME, "out": str(out.resolve())})
    answers = json.loads(out.read_text())
    expected = sorted(int(rows.iloc[i].instance_idx) for i in order)
    if sorted(a["instance_idx"] for a in answers) != expected:
        raise ValueError(f"{NAME} doesn't hold the {len(expected)} tiles this draw expects; rebuild it with `view`")
    unknown = {t for a in answers for t in a["tags"]} - {"vest", "hat", "unsure"}
    if unknown:
        raise ValueError(f"Unknown tags {sorted(unknown)}: use vest, hat, unsure")

    def cls(tags):
        if "unsure" in tags:
            return "unsure"
        return {(True, True): "vest_hat", (True, False): "vest", (False, True): "hat"}.get(
            ("vest" in tags, "hat" in tags), "person")

    new = {a["instance_idx"]: cls(a["tags"]) for a in answers}
    old = dict(zip(rows["instance_idx"], rows["class"]))
    disagreed = {int(rows.iloc[i].instance_idx) for i in np.flatnonzero(dis)}
    table = m.sql("SELECT * EXCLUDE (run_id) FROM instances WHERE run_id = ? AND list_contains(?, instance_idx) "
                  "ORDER BY instance_idx", [checked.id, list(new)]).to_arrow_table()
    table = table.set_column(table.schema.get_field_index("class"), "class",
                             pa.array([new[i] for i in table.column("instance_idx").to_pylist()]))
    config = {"seed": SEED, "tiles": len(new), "who": "nic"}
    with m.writer(step="human.m6_ppe_recheck", inputs=[checked.id, sam.id], config=config) as w:
        w.write("instances", table)
    print(f"RECHECK {w.run_id}: {len(new)} people")
    for name, group in (("disagreements", disagreed), ("agreements", set(new) - disagreed)):
        changed = [i for i in group if new[i] != old[i]]
        moves = {}
        for i in changed:
            moves[f"{old[i]} -> {new[i]}"] = moves.get(f"{old[i]} -> {new[i]}", 0) + 1
        print(f"  {name}: {len(changed)} of {len(group)} changed; {dict(sorted(moves.items()))}")


if __name__ == "__main__":
    {"view": view, "file": file}[sys.argv[1]]()
