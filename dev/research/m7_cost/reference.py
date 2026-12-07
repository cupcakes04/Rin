"""M7 step 3b: the reference. 8 pool days (one per month) at 1 fps, SAM3 "person" and DINOv3 on it.

    uv run python dev/research/m7_cost/reference.py cpu   # draw the days (days.json), sample, the frame set
    uv run python dev/research/m7_cost/reference.py gpu   # cpu, then SAM3 and DINOv3 (about 2.6 h)
    uv run python dev/research/m7_cost/reference.py val   # SAM3 at 1 fps on the 8 val days, for step 4 (about 2.5 h)

Val (the user, 2026-12-07): step 4's val needs the teacher's labels whatever chain step 3 picks, since every
cut is a subset of the 1 fps frames; so the val days are labelled at 1 fps ahead, overnight.

Days: per month of the 8 main months (September 2020's one day skipped), one pool day drawn by seed 0
among days with at least 46 pool clips (most lost 3-5 clips to `ltd_labelled`, 2a; those holes stay).
"""
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import pyarrow as pa

from rin import Master, core
from rin.servants import dinov3, sam3

HERE = Path(__file__).parent
SPLIT = HERE.parent / "m7_test_set" / "split.json"
SEED = 0
MIN_CLIPS = 46
FPS = 1
SAM3 = "workspace/checkpoints/sam3/sam3.pt"
PERSON = {"person": "person"}
DINO = "facebook/dinov3-vitl16-pretrain-lvd1689m"
DINO_REV = "ea8dc2863c51be0a264bab82070e3e8836b02d51"
DINO_SIZE = (512, 384)  # LTD's 384x288 kept at 4:3, a multiple of DINOv3's 16 px patch

m = Master("workspace/store")


def existing(step: str, inputs: list[str], **config) -> str | None:
    for run_id, cfg in m.sql("SELECT run_id, config FROM runs WHERE step = ? AND inputs = ? ORDER BY run_id DESC",
                             [step, inputs]).fetchall():
        if all(json.loads(cfg).get(k) == v for k, v in config.items()):
            return run_id
    return None


def draw() -> list[str]:
    split = json.loads(SPLIT.read_text())
    pool_days = set(split["days"]["pool"])
    clips = Counter(k.split("/")[0] for k, s in split["clips"].items() if s == "pool")
    by_month = defaultdict(list)
    for day in sorted(pool_days):
        if clips[day] >= MIN_CLIPS:
            by_month[day[:6]].append(day)
    rng = random.Random(SEED)
    months = [mo for mo in sorted(by_month) if mo != "202009"]
    if len(months) != 8:
        raise ValueError(f"expected 8 months with a full pool day, got {months}")
    days = [rng.choice(by_month[mo]) for mo in months]
    out = HERE / "days.json"
    if out.exists() and json.loads(out.read_text()) != days:
        raise ValueError(f"{out} exists and differs from this draw: delete it on purpose to redraw")
    out.write_text(json.dumps(days, indent=1) + "\n")
    return days


def cpu():
    days = draw()
    (ing,) = [r for (r,) in m.sql("SELECT run_id FROM runs WHERE step = 'core.ingest' AND config->>'split' = 'pool' "
                                   "AND config->>'describe' = 'ltd_clip'").fetchall()]
    ing = m.run(ing)
    sid = existing("core.sample", [ing.id], fps=FPS)
    every = m.run(sid) if sid else core.sample(m, ing, fps=FPS)
    rid = existing("research.m7_reference", [every.id], days=days)
    if rid:
        ref = m.run(rid)
    else:
        rows = m.sql("""SELECT s.media_id, s.frame_idx FROM frame_sets s JOIN media d USING (media_id)
                        WHERE s.run_id = ? AND list_contains(?, strftime(d.started_at, '%Y%m%d'))
                        ORDER BY s.media_id, s.frame_idx""", [every.id, days]).fetchall()
        with m.writer(step="research.m7_reference", config={"days": days}, inputs=[every.id]) as w:
            w.write("frame_sets", pa.table({"media_id": [r[0] for r in rows],
                                            "frame_idx": pa.array([r[1] for r in rows], pa.int64()),
                                            "rank": pa.nulls(len(rows), pa.int64())}))
        ref = m.run(w.run_id)
    n = m.sql("SELECT count(*), count(DISTINCT media_id) FROM frame_sets WHERE run_id = ?", [ref.id]).fetchall()[0]
    print("DAYS", days, "SAMPLE", every.id, "REFERENCE", ref.id, f"{n[0]} frames, {n[1]} clips", flush=True)
    return ref


def gpu(ref) -> None:
    sid = existing("sam3.concept", [ref.id], prompts=PERSON)
    s = m.run(sid) if sid else sam3.concept(m, ref, prompts=PERSON, checkpoint=SAM3, score_floor=0.1, masks=False)
    print("RESULT sam3", s.id, flush=True)
    eid = existing("dinov3.embed", [ref.id])
    e = m.run(eid) if eid else dinov3.embed(m, ref, model=DINO, revision=DINO_REV, size=DINO_SIZE)
    print("RESULT dinov3", e.id, flush=True)


def val() -> None:
    (ing,) = [r for (r,) in m.sql("SELECT run_id FROM runs WHERE step = 'core.ingest' AND config->>'split' = 'val' "
                                   "AND config->>'describe' = 'ltd_clip'").fetchall()]
    ing = m.run(ing)
    fid = existing("core.sample", [ing.id], fps=FPS)
    frames = m.run(fid) if fid else core.sample(m, ing, fps=FPS)
    n = m.sql("SELECT count(*), count(DISTINCT media_id) FROM frame_sets WHERE run_id = ?", [frames.id]).fetchall()[0]
    print("VAL SAMPLE", frames.id, f"{n[0]} frames, {n[1]} clips", flush=True)
    sid = existing("sam3.concept", [frames.id], prompts=PERSON)
    s = m.run(sid) if sid else sam3.concept(m, frames, prompts=PERSON, checkpoint=SAM3, score_floor=0.1, masks=False)
    print("RESULT sam3 val", s.id, flush=True)


if __name__ == "__main__":
    if sys.argv[1:] == ["cpu"]:
        cpu()
    elif sys.argv[1:] == ["gpu"]:
        gpu(cpu())
    elif sys.argv[1:] == ["val"]:
        val()
    else:
        raise SystemExit("usage: reference.py cpu | gpu | val")
