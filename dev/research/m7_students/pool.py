"""M7 step 4a: the pool and val through step 3's chain, quiet frames back, SAM3 on the pool.

    uv run python dev/research/m7_students/pool.py cpu   # chain on pool and val days, quiet frames, val picks (CPU, ~40 min)
    uv run python dev/research/m7_students/pool.py gpu   # cpu, then SAM3 "person" on the pool candidates (~5 h)

The chain (step 3, the user's verdict 2026-12-07): 0.2 fps, then motion_block >= 0.071 over 1 s. Quiet frames
back (D-41, the user's yes): per clip, one frame drawn at random (seed 0) from its 0.2 fps frames the cut dropped.
Val: the same on the val days, labelled by the 1 fps SAM3 run (every 0.2 fps frame is one of its frames); then
250 frames where SAM3 sees a person >= 0.5 and 250 drawn from the rest (seed 0), as in M6.
"""
import json
import random
import sys
from collections import defaultdict

import pyarrow as pa

from rin import Master, core, curate
from rin.servants import sam3

FPS, MOTION_GAP, WHERE = 0.2, 1.0, "motion_block >= 0.071"
SEED, VAL_EACH = 0, 250
PERSON = {"person": "person"}
POSITIVE = "class = 'person' AND score >= 0.5"
SAM3 = "workspace/checkpoints/sam3/sam3.pt"
VAL_1FPS = "20261207-021546-core.sample-de5f"     # the val days at 1 fps
VAL_SAM3 = "20261207-021547-sam3.concept-c2e7"    # SAM3 on them (step 3, overnight)

m = Master("workspace/store")


def existing(step: str, inputs: list[str], **config) -> str | None:
    for run_id, cfg in m.sql("SELECT run_id, config FROM runs WHERE step = ? AND inputs = ? ORDER BY run_id DESC",
                             [step, inputs]).fetchall():
        if all(json.loads(cfg).get(k) == v for k, v in config.items()):
            return run_id
    return None


def reuse(run_id, make):
    return m.run(run_id) if run_id else make()


def ingest(split: str):
    (rid,) = [r for (r,) in m.sql("SELECT run_id FROM runs WHERE step = 'core.ingest' AND config->>'split' = ? "
                                   "AND config->>'describe' = 'ltd_clip'", [split]).fetchall()]
    return m.run(rid)


def quiet_back(sampled, kept, split: str):
    """One frame per clip, drawn at random from the clip's sampled frames that the cut dropped."""
    rid = existing("research.m7_quiet_back", [sampled.id, kept.id], seed=SEED)
    if rid:
        return m.run(rid)
    rows = m.sql("""SELECT s.media_id, s.frame_idx FROM frame_sets s
                    WHERE s.run_id = ? AND (s.media_id, s.frame_idx) NOT IN
                          (SELECT (media_id, frame_idx) FROM frame_sets WHERE run_id = ?)
                    ORDER BY s.media_id, s.frame_idx""", [sampled.id, kept.id]).fetchall()
    per = defaultdict(list)
    for mid, fi in rows:
        per[mid].append(fi)
    rng = random.Random(SEED)
    picked = [(mid, rng.choice(per[mid])) for mid in sorted(per)]
    with m.writer(step="research.m7_quiet_back", config={"seed": SEED, "split": split},
                  inputs=[sampled.id, kept.id]) as w:
        w.write("frame_sets", pa.table({"media_id": [a for a, _ in picked],
                                        "frame_idx": pa.array([b for _, b in picked], pa.int64()),
                                        "rank": pa.nulls(len(picked), pa.int64())}))
    return m.run(w.run_id)


def chain(split: str) -> dict:
    ing = ingest(split)
    sampled = reuse(existing("core.sample", [ing.id], fps=FPS), lambda: core.sample(m, ing, fps=FPS))
    scores = reuse(existing("curate.score_frames", [sampled.id], motion_gap=MOTION_GAP),
                   lambda: curate.score_frames(m, sampled, ["motion_block"], motion_gap=MOTION_GAP))
    kept = reuse(existing("curate.keep", [scores.id], where=WHERE), lambda: curate.keep(m, scores, where=WHERE))
    quiet = quiet_back(sampled, kept, split)
    cands = reuse(existing("curate.union", [kept.id, quiet.id]), lambda: curate.union(m, [kept, quiet]))
    n = {name: m.sql("SELECT count(*) FROM frame_sets WHERE run_id = ?", [r.id]).fetchall()[0][0]
         for name, r in (("sampled", sampled), ("kept", kept), ("quiet", quiet), ("candidates", cands))}
    print("CHAIN", split, {k: (r.id) for k, r in (("sampled", sampled), ("kept", kept), ("quiet", quiet),
                                                    ("candidates", cands))}, n, flush=True)
    return {"sampled": sampled, "kept": kept, "quiet": quiet, "cands": cands}


def val_picks(cands):
    outside = m.sql("""SELECT count(*) FROM frame_sets WHERE run_id = ? AND (media_id, frame_idx) NOT IN
                       (SELECT (media_id, frame_idx) FROM frame_sets WHERE run_id = ?)""", [cands.id, VAL_1FPS]).fetchall()[0][0]
    if outside:
        raise ValueError(f"{outside} val candidates are not among the 1 fps frames SAM3 labelled ({VAL_1FPS})")
    labels = m.run(VAL_SAM3)
    pos = reuse(existing("curate.with_labels", [cands.id, labels.id], where=POSITIVE),
                lambda: curate.with_labels(m, cands, labels, where=POSITIVE))
    rest = reuse(existing("curate.difference", [cands.id, pos.id]), lambda: curate.difference(m, cands, [pos]))
    a = reuse(existing("curate.random", [pos.id], n=VAL_EACH, seed=SEED), lambda: curate.random(m, pos, n=VAL_EACH, seed=SEED))
    b = reuse(existing("curate.random", [rest.id], n=VAL_EACH, seed=SEED), lambda: curate.random(m, rest, n=VAL_EACH, seed=SEED))
    val = reuse(existing("curate.union", [a.id, b.id]), lambda: curate.union(m, [a, b]))
    print("VAL", val.id, "with a person", pos.id, "rest", rest.id, flush=True)
    return val


def cpu() -> dict:
    pool = chain("pool")
    val = chain("val")
    return {"pool": pool, "val": val_picks(val["cands"])}


def gpu(c: dict) -> None:
    cands = c["pool"]["cands"]
    sid = existing("sam3.concept", [cands.id], prompts=PERSON)
    s = m.run(sid) if sid else sam3.concept(m, cands, prompts=PERSON, checkpoint=SAM3, score_floor=0.1, masks=False)
    print("RESULT sam3 pool", s.id, flush=True)


if __name__ == "__main__":
    if sys.argv[1:] == ["cpu"]:
        cpu()
    elif sys.argv[1:] == ["gpu"]:
        gpu(cpu())
    else:
        raise SystemExit("usage: pool.py cpu | gpu")
