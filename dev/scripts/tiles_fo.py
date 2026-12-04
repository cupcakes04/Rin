"""A grid of image tiles a person tags in FiftyOne (one object per tile); for research checks.

Runs in the viewer's environment and imports nothing from Rin; call it through `tiles()` below
from the core environment, e.g. dev/research/m6_ppe_teacher/recheck.py:

    from tiles_fo import tiles   # with dev/scripts on sys.path
    tiles({"command": "load", "name": ..., "tiles": [{"path": ..., "instance_idx": ...}, ...]}, workdir)
    tiles({"command": "dump", "name": ..., "out": ".../answers.json"}, workdir)

"load": a dataset of tiles, in the given order; refused if it exists (it may hold answers).
"dump": each tile's tags, as [{"instance_idx", "tags"}].
"""
import json
import sys
from pathlib import Path



def crop_tile(frame: Path, box: tuple[float, float, float, float], out: Path) -> None:
    """One tile: the frame cropped around `box` (x0, y0, x1, y1 in [0, 1]) with margin, only that box
    drawn, small objects enlarged to 480 px high so details can be judged. Core environment (PIL)."""
    from PIL import Image, ImageDraw
    im = Image.open(frame).convert("RGB")
    x0, y0, x1, y1 = box[0] * im.width, box[1] * im.height, box[2] * im.width, box[3] * im.height
    w, h = x1 - x0, y1 - y0
    area = (max(0, x0 - 0.4 * w), max(0, y0 - 0.15 * h), min(im.width, x1 + 0.4 * w), min(im.height, y1 + 0.08 * h))
    ImageDraw.Draw(im).rectangle([x0, y0, x1, y1], outline=(0, 255, 0), width=max(2, round(h / 120)))
    tile = im.crop(area)
    if tile.height < 480:
        tile = tile.resize((round(tile.width * 480 / tile.height), 480), Image.LANCZOS)
    tile.save(out, quality=92)


def tiles(spec: dict, workdir: Path) -> None:
    """Run this file in the viewer's environment on `spec` (from the core environment)."""
    import os
    import subprocess
    workdir.mkdir(parents=True, exist_ok=True)
    spec_file = workdir / "spec.json"
    spec_file.write_text(json.dumps(spec))
    env = {k: v for k, v in os.environ.items() if k != "VIRTUAL_ENV"}
    viewer = Path(__file__).resolve().parents[2] / "src" / "rin" / "viewer"
    subprocess.run(["uv", "run", "--locked", "--project", str(viewer), "python", __file__, str(spec_file)],
                   env=env, check=True)


def load(spec: dict) -> None:
    import fiftyone as fo
    if fo.dataset_exists(spec["name"]):
        raise SystemExit(f"A FiftyOne dataset {spec['name']!r} exists and may hold answers; delete it by hand to rebuild")
    ds = fo.Dataset(spec["name"], persistent=True)
    ds.add_samples([fo.Sample(filepath=t["path"], rin_instance_idx=t["instance_idx"]) for t in spec["tiles"]])
    print(f"FiftyOne dataset {spec['name']!r}: {len(ds)} tiles")


def dump(spec: dict) -> None:
    import fiftyone as fo
    ds = fo.load_dataset(spec["name"])
    answers = [{"instance_idx": s["rin_instance_idx"], "tags": list(s.tags)} for s in ds.select_fields("rin_instance_idx")]
    Path(spec["out"]).write_text(json.dumps(answers))
    print(f"{len(answers)} tiles read, {sum(bool(a['tags']) for a in answers)} tagged")


if __name__ == "__main__":
    spec = json.loads(Path(sys.argv[1]).read_text())
    {"load": load, "dump": dump}[spec["command"]](spec)
