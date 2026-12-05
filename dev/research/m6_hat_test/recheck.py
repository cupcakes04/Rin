"""M6 step 6a, the recheck (audit 2026-12-04 §1.1): one answer per worker, not per tile.

    uv run python dev/research/m6_hat_test/recheck.py view   # one sheet per worker, into FiftyOne
    uv run --project src/rin/viewer fiftyone app launch m6_hat_recheck   # the person tags sheets
    uv run python dev/research/m6_hat_test/recheck.py file   # the corrected test, its truth and COCO

Why: the first check tagged 616 lone tiles, with no tag meaning "no hard hat", so a missed tile
looked like an answer. Matched to the dataset's worker ids, 16 of 56 W020 workers came out tagged
both ways (26 minority boxes against 221 `hardhat`); W020's synthetic workers never take a hard
hat off.

`view`: the first check's `hardhat` and `person` boxes, each matched to the dataset's person box
of highest IoU (>= 0.5) on its frame, grouped by the dataset's track id: one sheet per worker
holding all their tiles (the first check's tiles, without its answers), workers shuffled.
Tags per sheet, one each, every sheet tagged (an untagged sheet is refused, not read as "no"):
`hat`, `no_hat`, `unsure` (the hard hat can't be told on any tile).

`file` writes run `human.m6_hat_recheck` (a person's work): the first check with every matched
box of a worker set to `hardhat`, `person` or `unsure` by the sheet's tag. Two boxes of one worker
on one frame (SAM3 boxed the same person twice): the one closer to the dataset's box keeps the
class, the other becomes `unsure` (an ignore region, so neither a miss nor a false alarm). Boxes
matching no worker keep the first check's class. Then the scoring truth and COCO, as test.py's.
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow as pa

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from tiles_fo import tiles  # noqa: E402
from test import GATE, M5_TRUTH, OUT as TILES, frames, m, teacher, truth  # noqa: E402

from rin import export  # noqa: E402

FIRST = "20261204-020340-human.m6_hat_test-0de3"   # the first check (a person's work)
NAME = "m6_hat_recheck"
OUT = Path("workspace/research/m6_hat_test/sheets")
TAGS = {"hat": "hardhat", "no_hat": "person", "unsure": "unsure"}
SEED, ROW, TILE_H = 0, 6, 360


def workers() -> dict[int, list[tuple[int, str, int, float]]]:
    """track id -> [(instance_idx, media_id, frame_idx, IoU with the dataset's box)] for the first check's
    hardhat and person boxes."""
    rows = m.sql("""
        SELECT a.instance_idx, a.media_id, a.frame_idx, b.track_id,
               greatest(0, least(a.x1, b.x1) - greatest(a.x0, b.x0)) * greatest(0, least(a.y1, b.y1) - greatest(a.y0, b.y0)) AS i,
               (a.x1 - a.x0) * (a.y1 - a.y0) + (b.x1 - b.x0) * (b.y1 - b.y0) AS s
        FROM instances a JOIN instances b ON b.run_id = ? AND b.class = 'person'
          AND a.media_id = b.media_id AND a.frame_idx = b.frame_idx
        WHERE a.run_id = ? AND a.class IN ('hardhat', 'person')""", [M5_TRUTH, FIRST]).fetchall()
    best: dict[int, tuple] = {}
    for idx, media_id, frame_idx, track, inter, total in rows:
        iou = inter / (total - inter)
        if iou >= 0.5 and (idx not in best or iou > best[idx][3]):
            best[idx] = (track, media_id, frame_idx, iou)
    if any(v[0] is None for v in best.values()):
        raise ValueError(f"{M5_TRUTH} has person boxes without a track id")
    out: dict[int, list] = defaultdict(list)
    for idx, (track, media_id, frame_idx, iou) in sorted(best.items()):
        out[int(track)].append((idx, media_id, frame_idx, iou))
    return dict(out)


def tile_paths() -> dict[int, Path]:
    """instance_idx -> its tile from the first check (answers.json lists the tiles in tile order)."""
    answers = json.loads((TILES / "answers.json").read_text())
    return {a["instance_idx"]: TILES / f"tile_{k:04d}.jpg" for k, a in enumerate(answers)}


def sheet(paths: list[Path], out: Path) -> None:
    from PIL import Image
    ims = []
    for p in paths:
        im = Image.open(p)
        ims.append(im.resize((round(im.width * TILE_H / im.height), TILE_H)))
    rows = [ims[i:i + ROW] for i in range(0, len(ims), ROW)]
    width = max(sum(im.width for im in r) + 8 * (len(r) - 1) for r in rows)
    canvas = Image.new("RGB", (width, len(rows) * (TILE_H + 8) - 8), "white")
    for r, row in enumerate(rows):
        x = 0
        for im in row:
            canvas.paste(im, (x, r * (TILE_H + 8)))
            x += im.width + 8
    canvas.save(out, quality=92)


def view() -> None:
    found, paths = workers(), tile_paths()
    missing = [idx for boxes in found.values() for idx, *_ in boxes if idx not in paths]
    if missing:
        raise ValueError(f"{len(missing)} checked boxes have no tile, e.g. instance {missing[0]}")
    OUT.mkdir(parents=True, exist_ok=True)
    items = []
    order = sorted(found)
    for k in np.random.default_rng(SEED).permutation(len(order)):
        track = order[k]
        path = (OUT / f"worker_{len(items):02d}.jpg").resolve()
        sheet([paths[idx] for idx, *_ in found[track]], path)
        items.append({"path": str(path), "instance_idx": track})  # the sheet's id is the worker's track id
    tiles({"command": "load", "name": NAME, "tiles": items}, OUT)
    print(f"{len(items)} worker sheets ({sum(len(v) for v in found.values())} tiles). "
          f"Open it:  uv run --project src/rin/viewer fiftyone app launch {NAME}")


def file() -> None:
    sam = teacher(frames())
    out = OUT / "answers.json"
    tiles({"command": "dump", "name": NAME, "out": str(out.resolve())}, OUT)
    answers = {a["instance_idx"]: a["tags"] for a in json.loads(out.read_text())}
    found = workers()
    if set(answers) != set(found):
        raise ValueError(f"{NAME} doesn't hold the {len(found)} workers expected; rebuild it with `view`")
    bad = {t: tags for t, tags in answers.items() if len(tags) != 1 or tags[0] not in TAGS}
    if bad:
        raise ValueError(f"{len(bad)} sheets lack exactly one of {sorted(TAGS)}, e.g. worker {next(iter(bad))}: "
                         f"{next(iter(bad.values()))}")
    new: dict[int, str] = {}
    for track, boxes in found.items():
        cls = TAGS[answers[track][0]]
        by_frame = defaultdict(list)
        for idx, media_id, frame_idx, iou in boxes:
            by_frame[(media_id, frame_idx)].append((iou, idx))
        for group in by_frame.values():
            group.sort(reverse=True)
            new[group[0][1]] = cls
            for _, idx in group[1:]:
                new[idx] = "unsure"
    table = m.sql("SELECT * EXCLUDE (run_id) FROM instances WHERE run_id = ? ORDER BY instance_idx", [FIRST]).to_arrow_table()
    old = table.column("class").to_pylist()
    classes = [new.get(i, c) for i, c in zip(table.column("instance_idx").to_pylist(), old)]
    changed = defaultdict(int)
    for a, b in zip(old, classes):
        if a != b:
            changed[f"{a} -> {b}"] += 1
    table = table.set_column(table.schema.get_field_index("class"), "class", pa.array(classes))
    fs = m.sql("SELECT media_id, frame_idx, rank FROM frame_sets WHERE run_id = ?", [FIRST]).to_arrow_table()
    config = {"workers": len(found), "tags": {t: sum(a[0] == t for a in answers.values()) for t in TAGS}}
    with m.writer(step="human.m6_hat_recheck", inputs=[FIRST, M5_TRUTH], config=config, who="nic") as w:
        w.write("frame_sets", fs)
        w.write("instances", table)
    checked = m.run(w.run_id)
    counts = dict(m.sql("SELECT class, count(*) FROM instances WHERE run_id = ? GROUP BY 1", [checked.id]).fetchall())
    print(f"RECHECKED {checked.id}: {counts}; changed {dict(changed)}")
    scored = truth(checked, sam)
    gt = export.coco(m, scored, classes=["hardhat"], crowd={"unsure": "hardhat", "ignore": "hardhat"}, drop=["person"])
    print("EXPORT", gt.id, f"(GATE {GATE})")


if __name__ == "__main__":
    {"view": view, "file": file}[sys.argv[1]]()
