"""M7 step 2a: split LTD by whole days, then ingest every clip with its split.

Days are drawn at random within each month by a fixed seed: 2 test days, 1 val day, the rest pool
(September's single day goes to the pool). Clips holding one of LTD's 700 labelled frames
(May 2020 on) are taken out of pool and val as split "ltd_labelled", so LTD's labels give a
second score on frames no student trained on. A labelled clip on a test day stays "test".

    uv run python dev/research/m7_test_set/split.py split    # writes split.json (no store change)
    uv run python dev/research/m7_test_set/split.py time     # times probe() on 50 clips (no store change)
    uv run python dev/research/m7_test_set/split.py ingest   # one core.ingest run per split
"""
import csv
import json
import random
import sys
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path

from rin import Master, core
from rin.media import probe

HERE = Path(__file__).parent
ROOT = Path("workspace/media/ltd/archive")
CLIPS = ROOT / "LTD Dataset/LTD Dataset/Video Clips"
METADATA = ROOT / "LTD Dataset/LTD Dataset/metadata.csv"
LABELLED = ROOT / "Data_Annotated_Subset_Object_Detectors"
SEED = 0
PER_MONTH = {"test": 2, "val": 1}
MIN_DAYS = 4  # a month with fewer days gives none to test or val (only September 2020: 1 day)


def started_at(path: Path) -> datetime:
    """Video Clips/20200514/clip_0_1331.mp4 -> 2020-05-14 13:31 (local time, as in metadata.csv)."""
    return datetime.strptime(path.parent.name + path.stem.rsplit("_", 1)[1], "%Y%m%d%H%M")


def ltd_clip(path: Path) -> dict:
    return {"site": "ltd/aalborg-harbour", "camera": "thermal", "started_at": started_at(path)}


def all_clips() -> list[Path]:
    """Every clip, checked one to one against metadata.csv (same set of clips, same start times)."""
    clips = sorted(CLIPS.glob("*/*.mp4"))
    meta = {}
    with METADATA.open() as f:
        for row in csv.DictReader(f):
            meta[(row["Folder name"], row["Clip Name"])] = datetime.strptime(row["DateTime"], "%d/%m/%Y %H:%M")
    on_disk = {(p.parent.name, p.stem): p for p in clips}
    if set(on_disk) != set(meta):
        raise ValueError(f"clips and metadata.csv differ: {len(set(on_disk) - set(meta))} clips without metadata, "
                         f"{len(set(meta) - set(on_disk))} metadata rows without a clip")
    wrong = [k for k, p in on_disk.items() if started_at(p) != meta[k]]
    if wrong:
        raise ValueError(f"start time in the name differs from metadata.csv for {wrong[:5]}")
    return clips


def labelled_clips() -> set[str]:
    """'20210401/clip_31_1333' for each labelled frame with a clip (names without '_clip_' are Feb-Mar
    2020, before the videos start)."""
    out = set()
    for jpg in LABELLED.glob("*/*/*.jpg"):
        if "_clip_" in jpg.name:
            day, rest = jpg.stem.split("_clip_")
            out.add(f"{day}/clip_{rest.rsplit('_img_', 1)[0]}")
    return out


def make_split() -> dict:
    clips = all_clips()
    days = sorted({p.parent.name for p in clips})
    by_month = defaultdict(list)
    for d in days:
        by_month[d[:6]].append(d)
    rng = random.Random(SEED)
    day_split = {}
    for month in sorted(by_month):
        ds = list(by_month[month])
        if len(ds) >= MIN_DAYS:
            picked = rng.sample(ds, PER_MONTH["test"] + PER_MONTH["val"])
            for d in picked[:PER_MONTH["test"]]:
                day_split[d] = "test"
            for d in picked[PER_MONTH["test"]:]:
                day_split[d] = "val"
        for d in ds:
            day_split.setdefault(d, "pool")
    labelled = labelled_clips()
    known = {f"{p.parent.name}/{p.stem}" for p in clips}
    if labelled - known:
        raise ValueError(f"labelled frames whose clip is missing: {sorted(labelled - known)[:5]}")
    clip_split = {}
    for p in clips:
        key = f"{p.parent.name}/{p.stem}"
        s = day_split[p.parent.name]
        clip_split[key] = "ltd_labelled" if key in labelled and s != "test" else s
    return {"seed": SEED, "per_month": PER_MONTH, "min_days": MIN_DAYS,
            "days": {s: sorted(d for d, x in day_split.items() if x == s) for s in ("test", "val", "pool")},
            "clips": clip_split}


def summary(split: dict) -> None:
    counts = defaultdict(int)
    for s in split["clips"].values():
        counts[s] += 1
    print("DAYS", {s: len(d) for s, d in split["days"].items()})
    print("CLIPS", dict(counts), "total", sum(counts.values()))
    for s in ("test", "val"):
        print(s.upper(), " ".join(split["days"][s]))


def cmd_split() -> None:
    split = make_split()
    out = HERE / "split.json"
    if out.exists() and json.loads(out.read_text()) != split:
        raise ValueError(f"{out} exists and differs from this draw: delete it on purpose to redraw")
    out.write_text(json.dumps(split, indent=1, sort_keys=True) + "\n")
    summary(split)


def cmd_time() -> None:
    clips = all_clips()[::179][:50]
    t = time.perf_counter()
    frames = sum(len(probe(p).pts) for p in clips)
    dt = time.perf_counter() - t
    print(f"TIME probe on {len(clips)} clips: {dt:.1f} s, {dt / len(clips):.3f} s per clip, {frames} frames; "
          f"all {len(all_clips())} clips: about {dt / len(clips) * len(all_clips()) / 60:.0f} min")


def cmd_ingest() -> None:
    split = json.loads((HERE / "split.json").read_text())
    if split != make_split():
        raise ValueError("split.json differs from a fresh draw: the footage or the code changed")
    m = Master("workspace/store")
    by_split = defaultdict(list)
    for key, s in split["clips"].items():
        by_split[s].append(CLIPS / f"{key}.mp4")
    for s in ("test", "val", "ltd_labelled", "pool"):
        paths = sorted(by_split[s])
        rels = [m.layout.relative_media_path(p) for p in paths]
        have = m.sql("SELECT count(*) FROM media WHERE list_contains(?, path)", [rels]).fetchall()[0][0]
        if have == len(paths):
            print("SKIP", s, "already ingested", flush=True)
            continue
        if have:
            raise ValueError(f"{s}: {have} of {len(paths)} clips already ingested; a split goes in as one run")
        t = time.perf_counter()
        run = core.ingest(m, paths, split=s, describe=ltd_clip)
        print(f"RESULT ingest {s} {run.id}: {len(paths)} clips [{(time.perf_counter() - t) / 60:.1f} min]", flush=True)


if __name__ == "__main__":
    {"split": cmd_split, "time": cmd_time, "ingest": cmd_ingest}[sys.argv[1]]()
