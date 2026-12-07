"""M7 step 3d-3e: the cost table. Needs reference.py's SAM3 and DINOv3 runs and cost.py's motion run.

    uv run python dev/research/m7_cost/table.py tracks   # ByteTrack (IoU and DIoU) over the reference's SAM3 boxes
    uv run python dev/research/m7_cost/table.py grid     # every cut without dedupe, in memory -> workspace/research/m7_cost/grid.csv
    uv run python dev/research/m7_cost/table.py dedupe   # dedupe alone and on the best rate x motion cuts (Rin runs)

A cut is a mask over the reference's frames. Each is scored on frames spared and on appearances kept
(a track with 2+ boxes >= GATE; kept if one of those boxes' frames is kept), under both linkings (calibrate).
"""
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow as pa

from cost import CANDIDATES, GATE, MOTION_GAP, existing, m, reference
from rin import curate
from rin.servants import boxmot

OUT = Path("workspace/research/m7_cost")
METADATA = Path("workspace/media/ltd/archive/LTD Dataset/LTD Dataset/metadata.csv")
SECONDS_PER_FRAME = 0.17       # SAM3, measured in 2b
RATES = [1, 0.5, 0.2, 0.1]
QUANTILES = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
FLOOR_K = [0.5, 1, 2, 3, 5]
DEDUPE = [0.99, 0.98]
BAR = 0.95                     # moving appearances kept, under both linkings (the user, 2026-12-06)
PERSON = {"person": "person"}


def part(hour: int) -> str:
    return "day" if 9 <= hour < 17 else "night" if hour >= 21 or hour < 6 else "twilight"


def runs() -> dict:
    ref = reference()
    sam = existing("sam3.concept", [ref.id], prompts=PERSON)
    emb = existing("dinov3.embed", [ref.id])
    mot = existing("curate.score_frames", [ref.id], motion_gap=MOTION_GAP)
    if not (sam and mot):
        raise RuntimeError(f"needs SAM3 ({sam}) and motion ({mot}) on {ref.id}: run reference.py gpu and cost.py motion")
    return {"ref": ref, "sam3": m.run(sam), "emb": m.run(emb) if emb else None, "motion": m.run(mot)}


def tracks(r: dict) -> dict:
    out = {}
    for name, cfg in CANDIDATES.items():
        tid = existing("boxmot.track", [r["sam3"].id], **cfg)
        out[name] = m.run(tid) if tid else boxmot.track(m, r["sam3"], **cfg)
        print("TRACKS", name, out[name].id, flush=True)
    return out


class Reference:
    """The reference's frames as arrays, with what each cut and each score needs."""

    def __init__(self, r: dict, tracked: dict):
        rows = m.sql("""SELECT s.media_id, s.frame_idx, d.path, d.started_at FROM frame_sets s
                        JOIN media d USING (media_id) JOIN frames f USING (media_id, frame_idx)
                        WHERE s.run_id = ? ORDER BY s.media_id, f.pts""", [r["ref"].id]).fetchall()
        self.key = {(mid, fi): n for n, (mid, fi, _, _) in enumerate(rows)}
        self.n = len(rows)
        clip_ids = sorted({mid for mid, *_ in rows})
        cnum = {mid: c for c, mid in enumerate(clip_ids)}
        self.clip = np.array([cnum[mid] for mid, *_ in rows])
        self.k = np.zeros(self.n, int)  # the frame's place in its clip, in seconds at 1 fps
        seen = defaultdict(int)
        for n, (mid, *_) in enumerate(rows):
            self.k[n] = seen[mid]
            seen[mid] += 1
        self.day = np.array([t.strftime("%Y%m%d") for *_, t in rows])
        self.part = np.array([part(t.hour) for *_, t in rows])
        weather = {}
        with METADATA.open() as f:
            for row in csv.DictReader(f):
                weather[(row["Folder name"], row["Clip Name"])] = (float(row["Precipitation latest 10 min"]),
                                                                    float(row["Temperature"]))
        w = [weather[(Path(p).parent.name, Path(p).stem)] for _, _, p, _ in rows]
        self.rain = np.array([x[0] > 0 for x in w])
        self.temp = np.array([x[1] for x in w])
        self.hours = len(clip_ids) * 2 / 60

        scores = defaultdict(dict)
        for mid, fi, name, v in m.sql("SELECT media_id, frame_idx, name, value FROM frame_scores WHERE run_id = ?",
                                      [r["motion"].id]).fetchall():
            scores[name][self.key[(mid, fi)]] = v
        self.motion = {name: np.array([d[i] for i in range(self.n)]) for name, d in scores.items()}

        self.person = np.zeros(self.n, bool)
        for mid, fi in m.sql("SELECT DISTINCT media_id, frame_idx FROM instances WHERE run_id = ? AND score >= ?",
                             [r["sam3"].id, GATE]).fetchall():
            self.person[self.key[(mid, fi)]] = True
        clip_people = np.bincount(self.clip, weights=self.person, minlength=len(clip_ids))
        self.idle_clip = clip_people < 2   # fewer than 2 frames with a person: no appearance can live here

        # Appearances per linking: frame indices of the track's boxes >= GATE, and whether it moved.
        self.appear = {}
        for name, run in tracked.items():
            per = defaultdict(list)
            for mid, fi, t, x0, y0, x1, y1, w_, h_ in m.sql(
                    """SELECT i.media_id, i.frame_idx, i.track_id, i.x0, i.y0, i.x1, i.y1, d.width, d.height
                       FROM instances i JOIN media d USING (media_id)
                       WHERE i.run_id = ? AND i.score >= ? AND i.track_id IS NOT NULL""", [run.id, GATE]).fetchall():
                per[t].append((self.key[(mid, fi)], (x0 + x1) / 2 * w_, (y0 + y1) / 2 * h_, (y1 - y0) * h_))
            apps = []
            for boxes in per.values():
                if len(boxes) < 2:
                    continue
                c = np.array([(b[1], b[2]) for b in boxes])
                reach = float(np.max(np.linalg.norm(c[:, None] - c[None], axis=2)))
                apps.append((np.array(sorted({b[0] for b in boxes})), reach >= np.median([b[3] for b in boxes])))
            self.appear[name] = apps
            print("APPEARANCES", name, len(apps), "moving", sum(a[1] for a in apps), flush=True)

    def score(self, keep: np.ndarray) -> dict:
        row = {"frames": int(keep.sum()), "spared": 1 - keep.mean(),
               "gpu_min_per_hour": keep.sum() * SECONDS_PER_FRAME / 60 / self.hours,
               "person_frames_kept": keep[self.person].mean()}
        for name, apps in self.appear.items():
            kept = np.array([keep[f].any() for f, _ in apps])
            moving = np.array([mv for _, mv in apps])
            row[f"{name}_all"] = kept.mean()
            row[f"{name}_moving"] = kept[moving].mean()
            row[f"{name}_still"] = kept[~moving].mean()
        kept_clip = np.bincount(self.clip, weights=keep, minlength=self.idle_clip.size) > 0
        row["idle_clips_dropped"] = 1 - kept_clip[self.idle_clip].mean()
        empty = ~self.person
        row["empty_kept"] = keep[empty].mean()
        for p in ("day", "twilight", "night"):
            row[f"empty_kept_{p}"] = keep[empty & (self.part == p)].mean()
        row["empty_kept_rain"] = keep[empty & self.rain].mean() if (empty & self.rain).any() else float("nan")
        row["empty_kept_dry"] = keep[empty & ~self.rain].mean()
        return row

    def passes(self, row: dict) -> bool:
        return all(row[f"{name}_moving"] >= BAR for name in self.appear)

    # --- the cuts -------------------------------------------------------------------------------
    def rate(self, r: float) -> np.ndarray:
        return self.k % round(1 / r) == 0

    def fixed(self, score: str, q: float) -> np.ndarray:
        return self.motion[score] >= np.quantile(self.motion[score], q)

    def day_floor(self, score: str, k: float) -> np.ndarray:
        v, keep = self.motion[score], np.zeros(self.n, bool)
        for d in np.unique(self.day):
            on = self.day == d
            med = np.median(v[on])
            keep[on] = v[on] >= med + k * np.median(np.abs(v[on] - med))
        return keep

    def per_clip(self, frame_mask: np.ndarray) -> np.ndarray:
        """Whole clips kept if any frame passes `frame_mask` (v1's window gate)."""
        return np.isin(self.clip, np.unique(self.clip[frame_mask]))


def motion_cuts(ref: Reference) -> dict[str, np.ndarray]:
    cuts = {"none": np.ones(ref.n, bool)}
    for s in ("motion", "motion_block"):
        for q in QUANTILES:
            cuts[f"{s} >= q{q:.1f}"] = ref.fixed(s, q)
        for k in FLOOR_K:
            cuts[f"{s} day floor k={k}"] = ref.day_floor(s, k)
    # Per clip: the clip's own peak of motion_block against a threshold over all clips' peaks.
    peaks = np.array([ref.motion["motion_block"][ref.clip == c].max() for c in range(ref.clip.max() + 1)])
    for q in QUANTILES:
        cuts[f"clip peak motion_block >= q{q:.1f}"] = ref.per_clip(ref.motion["motion_block"] >= np.quantile(peaks, q))
    for k in FLOOR_K:
        cuts[f"clip motion_block day floor k={k}"] = ref.per_clip(ref.day_floor("motion_block", k))
    return cuts


def grid(ref: Reference) -> list[dict]:
    rows = []
    cuts = motion_cuts(ref)
    for r in RATES:
        rate = ref.rate(r)
        for name, mask in cuts.items():
            rows.append({"rate": r, "motion": name, "dedupe": "none", **ref.score(rate & mask)})
    with (OUT / "grid.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return rows


def best(rows: list[dict], ref: Reference, n: int = 5) -> list[dict]:
    ok = sorted((r for r in rows if ref.passes(r)), key=lambda r: -r["spared"])
    return ok[:n]


def frame_set(ref: Reference, r: dict, mask: np.ndarray, label: str):
    keys = [k for k, n in ref.key.items() if mask[n]]
    rid = existing("research.m7_cut", [r["ref"].id], label=label)
    if rid:
        return m.run(rid)
    with m.writer(step="research.m7_cut", config={"label": label}, inputs=[r["ref"].id]) as w:
        w.write("frame_sets", pa.table({"media_id": [a for a, _ in keys], "frame_idx": pa.array([b for _, b in keys], pa.int64()),
                                        "rank": pa.nulls(len(keys), pa.int64())}))
    return m.run(w.run_id)


def dedupe_rows(ref: Reference, r: dict, rows: list[dict]) -> list[dict]:
    if r["emb"] is None:
        raise RuntimeError("DINOv3 hasn't run on the reference yet")
    cuts = motion_cuts(ref)
    chains = ([{"rate": r, "motion": "none"} for r in RATES]  # dedupe on a rate alone: the fair comparison
              + [{"rate": b["rate"], "motion": b["motion"]} for b in best(rows, ref)])
    out = []
    for ch in chains:
        mask = ref.rate(ch["rate"]) & cuts[ch["motion"]]
        fs = frame_set(ref, r, mask, f"rate {ch['rate']} | {ch['motion']}")
        for c in DEDUPE:
            did = existing("curate.dedupe", [fs.id, r["emb"].id], cosine_max=c)
            dd = m.run(did) if did else curate.dedupe(m, fs, r["emb"], cosine_max=c)
            kept = np.zeros(ref.n, bool)
            for mid, fi in m.sql("SELECT media_id, frame_idx FROM frame_sets WHERE run_id = ?", [dd.id]).fetchall():
                kept[ref.key[(mid, fi)]] = True
            out.append({**ch, "dedupe": c, "run": dd.id, **ref.score(kept)})
            print("DEDUPE", out[-1]["rate"], out[-1]["motion"], c, f"spared {out[-1]['spared']:.3f}",
                  {k: round(v, 3) for k, v in out[-1].items() if k.endswith("_moving")}, flush=True)
    (OUT / "dedupe.json").write_text(json.dumps(out, indent=1, default=float))
    return out


if __name__ == "__main__":
    stage = sys.argv[1:]
    r = runs()
    t = tracks(r)
    if stage == ["tracks"]:
        sys.exit(0)
    ref = Reference(r, t)
    if stage == ["grid"]:
        rows = grid(ref)
        for b in best(rows, ref, 10):
            print("BEST", b["rate"], b["motion"], f"spared {b['spared']:.3f}",
                  {k: round(v, 3) for k, v in b.items() if k.endswith(("_moving", "_all"))}, flush=True)
    elif stage == ["dedupe"]:
        dedupe_rows(ref, r, grid(ref))
    else:
        raise SystemExit("usage: table.py tracks | grid | dedupe")
