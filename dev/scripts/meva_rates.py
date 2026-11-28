"""M5 step 1a: how often each MEVA activity is going on, per camera, from Kitware's annotations.

Usage: python3 -I dev/scripts/meva_rates.py <annotations dir> <bucket listing> [--camera site.GNNN]
       [--group phone=person_texts_on_phone,person_talks_on_phone ...]

--group counts several activities as one state (the union of their spans, so overlaps count once).

Reads every *.activities.yml under the annotations dir (pulled by pull_meva.sh). Each line is one
activity, written as a Python literal: {'act': {'act2': {name: 1.0}, 'timespan': [{'tsr0': [f0, f1]}], ...}}.
For each camera and activity it reports the share of annotated time when at least one instance is
going on (the union of its spans), which estimates the share of sampled frames, plus instances, days
and annotated minutes. Clip length is the larger of its name's (end minus start) and its last
annotated frame: names are off by a second or two. Frames are counted at 30 fps (MEVA's rate, measured in M1); a span reaching
more than 5 s past the name's end raises, since that would mean the fps is wrong.

The bucket listing (one S3 key per line) says which annotated clips are downloadable.
Two styles occur: Python literals ({'act': ...}) and YAML flow with bare words
({ act: { act2: {person_texts_on_phone: 1.0}, src_status: janitor, ... } }). Bare words outside quotes
are quoted, then both parse with ast.literal_eval, which evaluates no code. The activity "empty_37"
spans a whole clip that holds none of the 37; it is skipped and counted.
Standard library only.
"""

import argparse
import ast
import re
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

FPS = 30
QUOTED_OR_WORD = re.compile(r"""("[^"]*"|'[^']*')|\b([A-Za-z_][A-Za-z0-9_]*)\b""")
NAME = re.compile(r"^(\d{4}-\d{2}-\d{2})\.(\d{2}-\d{2}-\d{2})\.(\d{2}-\d{2}-\d{2})\.([a-z]+)\.(G\d+)$")


ACTIVITIES = set("""hand_interacts_with_person person_abandons_package person_carries_heavy_object
person_closes_facility_door person_closes_trunk person_closes_vehicle_door person_embraces_person
person_enters_scene_through_structure person_enters_vehicle person_exits_scene_through_structure
person_exits_vehicle person_interacts_with_laptop person_loads_vehicle person_opens_facility_door
person_opens_trunk person_opens_vehicle_door person_picks_up_object person_purchases
person_puts_down_object person_reads_document person_rides_bicycle person_sits_down person_stands_up
person_steals_object person_talks_on_phone person_talks_to_person person_texts_on_phone
person_transfers_object person_unloads_vehicle vehicle_drops_off_person vehicle_makes_u_turn
vehicle_picks_up_person vehicle_reverses vehicle_starts vehicle_stops vehicle_turns_left
vehicle_turns_right""".split())  # documents/activity-names.txt in meva-data-repo


def clip_of(path: Path) -> str:
    return path.name.removesuffix(".activities.yml")


def frames_of(clip: str) -> tuple[str, str, int]:
    m = NAME.match(clip)
    if not m:
        raise ValueError(f"clip name not understood: {clip}")
    day, t0, t1, site, cam = m.groups()
    secs = (datetime.strptime(t1, "%H-%M-%S") - datetime.strptime(t0, "%H-%M-%S")).total_seconds()
    if not 0 < secs <= 3600:
        raise ValueError(f"clip length {secs} s not understood: {clip}")
    return f"{site}.{cam}", day, round(secs * FPS)


def spans_of(path: Path, n_frames: int) -> dict[str, list[tuple[int, int]]]:
    out: dict[str, list[tuple[int, int]]] = defaultdict(list)
    for i, line in enumerate(path.read_text().splitlines(), 1):
        line = line.strip()
        if not line:
            continue
        if not line.startswith("- "):
            raise ValueError(f"{path}:{i}: expected '- {{...}}', got {line[:60]!r}")
        rec = parse(line[2:])
        if "act" not in rec:
            continue  # meta lines
        act = rec["act"]
        (name,) = act["act2"].keys()
        if name not in ACTIVITIES | {"empty_37"}:
            raise ValueError(f"{path}:{i}: unknown activity {name!r}")
        if name == "empty_37":
            out[name].append((0, 0))
            continue
        for ts in act["timespan"]:
            f0, f1 = ts["tsr0"]
            if not 0 <= f0 <= f1:
                raise ValueError(f"{path}:{i}: bad span {f0}-{f1}")
            if f1 > n_frames + 5 * FPS:
                raise ValueError(f"{path}:{i}: span ends at {f1}, the name gives {n_frames} frames at {FPS} fps")
            out[name].append((f0, f1))
    return out


def parse(text: str) -> dict:
    def quote(m: re.Match) -> str:
        return m.group(1) or repr(m.group(2))
    return ast.literal_eval(QUOTED_OR_WORD.sub(quote, text))


def covered(spans: list[tuple[int, int]]) -> int:
    total, end = 0, -1
    for f0, f1 in sorted(spans):
        if f1 <= end:
            continue
        total += f1 - max(f0, end + 1) + 1
        end = f1
    return total


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("annotations", type=Path)
    ap.add_argument("bucket_listing", type=Path)
    ap.add_argument("--camera", help="only this camera, e.g. school.G299")
    ap.add_argument("--min-share", type=float, default=0.0)
    ap.add_argument("--group", action="append", default=[], help="name=activity,activity")
    a = ap.parse_args()
    groups: dict[str, list[str]] = {}
    for g in a.group:
        name, _, acts = g.partition("=")
        if not name or not acts:
            sys.exit(f"--group wants name=activity,activity, got {g!r}")
        groups[name] = acts.split(",")

    files = sorted(a.annotations.rglob("*.activities.yml"))
    if not files:
        sys.exit(f"no *.activities.yml under {a.annotations}")
    public = {Path(k).name.removesuffix(".r13.avi") for k in a.bucket_listing.read_text().split()}

    cam_frames: dict[str, int] = defaultdict(int)
    cam_days: dict[str, set] = defaultdict(set)
    cam_clips: dict[str, int] = defaultdict(int)
    cam_public: dict[str, int] = defaultdict(int)
    empty: dict[str, int] = defaultdict(int)
    cov: dict[tuple[str, str], int] = defaultdict(int)
    inst: dict[tuple[str, str], int] = defaultdict(int)
    days: dict[tuple[str, str], set] = defaultdict(set)
    for f in files:
        clip = clip_of(f)
        cam, day, n = frames_of(clip)
        spans = spans_of(f, n)
        n = max([n] + [f1 + 1 for v in spans.values() for _, f1 in v])
        cam_frames[cam] += n
        cam_days[cam].add(day)
        cam_clips[cam] += 1
        cam_public[cam] += clip in public
        for name, acts in groups.items():
            unknown = [x for x in acts if x not in ACTIVITIES]
            if unknown:
                sys.exit(f"--group {name}: unknown activities {unknown}")
            spans[name] = [x for act in acts for x in spans.get(act, [])]
        for name, sp in spans.items():
            if not sp:
                continue
            if name == "empty_37":
                empty[cam] += 1
                continue
            cov[cam, name] += covered(sp)
            inst[cam, name] += len(sp)
            days[cam, name].add(day)

    print(f"# {len(files)} annotated clips, {sum(cam_public.values())} in the public bucket listing,"
          f" {sum(empty.values())} marked empty_37")
    print("camera\tactivity\tshare_of_time\tinstances\tdays_with\tdays_annotated\tclips\tpublic_clips\tminutes")
    for (cam, name), c in sorted(cov.items(), key=lambda kv: (kv[0][0], -kv[1])):
        if a.camera and cam != a.camera:
            continue
        share = c / cam_frames[cam]
        if share < a.min_share:
            continue
        print(f"{cam}\t{name}\t{share:.4f}\t{inst[cam, name]}\t{len(days[cam, name])}\t{len(cam_days[cam])}"
              f"\t{cam_clips[cam]}\t{cam_public[cam]}\t{cam_frames[cam] / FPS / 60:.0f}")


if __name__ == "__main__":
    main()
