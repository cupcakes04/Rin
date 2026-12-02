"""M6 step 3: can a query over EmbeddingGemma 2 image vectors spare SAM3 most of the pool? (D-44)

    uv run python dev/research/m6_shortlist/run.py sam3       # GPU: the reference, SAM3 "yellow cart" on pool and val
    uv run python dev/research/m6_shortlist/run.py prepare    # CPU: dataset boxes, the 5,000 subsample, the query spec
    uv run python dev/research/m6_shortlist/run.py embed      # GPU: Gemma on pool and val (280), subsample (1120)
    uv run python dev/research/m6_shortlist/run.py queries    # GPU: queries_job.py in the Gemma environment
    uv run --with scikit-learn python dev/research/m6_shortlist/run.py measure   # CPU: every ranking, scored

A frame is a Transporter frame when SAM3 has a box there scoring 0.3 or more (D-47); beside it,
when the dataset has a Transporter box at least 32 px tall. Every method ranks the pool; its score
is the share of those frames in its top K. The 300 prompt-picking frames (step 2) are the seed
some methods learn from or crop examples from, so they're left out of every score. The best
method is then confirmed on val, which takes no part in choosing it. Each step is resumable: a
run already made on the same inputs with the same config is reused. The query spec, the query
vectors and the tables go to workspace/research/m6_shortlist/ (derived, gitignored).
"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from rin import Master, curate, truth
from rin.servants import gemma, sam3
from rin.servants.frame_cache import cached_frames

POOL = "20261128-160352-curate.dedupe-c39b"   # M5's 51,119 pool candidates
VAL = "20261128-161751-curate.dedupe-dafe"    # M5's 4,625 val candidates
SEED = "20261201-205106-curate.random-cb0f"   # step 2's 300 prompt-picking pool frames
SAM3 = "workspace/checkpoints/sam3/sam3.pt"
PROMPTS = {"transporter": "yellow cart"}      # picked on pool frames (m6_stock_teacher)
SMARTSPACES = "d38193be60906679124732a4be9a6516821e2bed"
GEMMA = "f9972ac22e696a105c482202646979e33e4b5a1e"
GATE, MIN_H = 0.3, 32                         # D-47; the dataset boxes' size floor
OUT = Path("workspace/research/m6_shortlist")
SEARCH = ["yellow cart", "a flat yellow robot carrying a cart in a warehouse"]
LABELS = ["a flat yellow robot carrying a cart in a warehouse",  # the concept, then the negatives
          "an empty warehouse aisle", "a forklift", "people walking in a warehouse"]
N_CROPS, CONTEXT = 10, 0.3                    # example crops, and the context added around each box
FRACTIONS = (0.05, 0.10, 0.15, 0.20, 0.25, 0.50)

m = Master("workspace/store")


def existing(step: str, inputs: list[str], **config) -> str | None:
    """The latest run of `step` on exactly these inputs whose config holds these values."""
    for run_id, cfg in m.sql("SELECT run_id, config FROM runs WHERE step = ? AND inputs = ? ORDER BY run_id DESC",
                             [step, inputs]).fetchall():
        cfg = json.loads(cfg)
        if all(cfg.get(k) == v for k, v in config.items()):
            return run_id
    return None


def reuse(run_id, make):
    return m.run(run_id) if run_id else make()


def sam3_runs() -> dict:
    out = {}
    for name, frames_id in (("pool", POOL), ("val", VAL)):
        frames = m.run(frames_id)
        out[name] = reuse(existing("sam3.concept", [frames.id], prompts=PROMPTS),
                          lambda: sam3.concept(m, frames, prompts=PROMPTS, checkpoint=SAM3, score_floor=0.1, masks=False))
        print("SAM3", name, out[name].id, flush=True)
    return out


def subsample():
    pool = m.run(POOL)  # seed 1: seed 0 would start with the same frames as the 300 seed frames
    return reuse(existing("curate.random", [pool.id], n=5000, seed=1), lambda: curate.random(m, pool, n=5000, seed=1))


def dataset_runs() -> dict:
    out = {}
    for name, frames_id in (("pool", POOL), ("val", VAL), ("seed", SEED)):
        frames = m.run(frames_id)
        out[name] = reuse(existing("truth.smartspaces", [frames.id], revision=SMARTSPACES),
                          lambda: truth.smartspaces(m, frames, revision=SMARTSPACES))
    return out


def prepare() -> None:
    truths, sub = dataset_runs(), subsample()
    rows = m.sql("""SELECT i.media_id, i.frame_idx, i.x0, i.y0, i.x1, i.y1, d.width, d.height, d.site, d.camera
                    FROM instances i JOIN media d USING (media_id)
                    WHERE i.run_id = ? AND i.class = 'transporter' AND (i.y1 - i.y0) * d.height >= 64""",
                 [truths["seed"].id]).fetchall()
    rng = np.random.default_rng(0)
    picked, streams = [], set()
    for k in rng.permutation(len(rows)):  # one crop per stream (camera of a scene), at random
        mid, idx, x0, y0, x1, y1, w, h, site, cam = rows[k]
        if (site, cam) not in streams and len(picked) < N_CROPS:
            streams.add((site, cam))
            picked.append((mid, idx, x0, y0, x1, y1, w, h))
    if len(picked) < N_CROPS:
        raise RuntimeError(f"Only {len(picked)} streams of the seed frames show a Transporter >= 64 px")
    seed_paths = {(a, b): p for a, b, p in cached_frames(m, m.run(SEED))}
    crops = []
    for mid, idx, x0, y0, x1, y1, w, h in picked:
        px, py = (x1 - x0) * CONTEXT, (y1 - y0) * CONTEXT
        crops.append({"path": str(seed_paths[(mid, idx)].resolve()),
                      "box": [max(0, (x0 - px) * w), max(0, (y0 - py) * h), min(w, (x1 + px) * w), min(h, (y1 + py) * h)]})
    OUT.mkdir(parents=True, exist_ok=True)
    spec = {"revision": GEMMA, "search": SEARCH, "labels": LABELS, "crops": crops, "mixed_text": SEARCH[0],
            "tile_frames": [str(p.resolve()) for _, _, p in cached_frames(m, sub)],
            "tile_keys": [[a, b] for a, b, _ in cached_frames(m, sub)]}
    (OUT / "spec.json").write_text(json.dumps(spec))
    print("DATASET", {k: v.id for k, v in truths.items()}, "SUBSAMPLE", sub.id, "CROPS", len(crops), flush=True)


def gemma_runs() -> dict:
    out = {}
    for name, frames, tokens in (("pool", m.run(POOL), 280), ("val", m.run(VAL), 280), ("sub_1120", subsample(), 1120)):
        out[name] = reuse(existing("gemma.embed", [frames.id], image_tokens=tokens),
                          lambda: gemma.embed(m, frames, revision=GEMMA, image_tokens=tokens))
        print("GEMMA", name, out[name].id, flush=True)
    return out


def queries() -> None:
    if (OUT / "queries.npz").exists():
        print("queries.npz exists; delete it to embed the queries again")
        return
    subprocess.run(["uv", "run", "--locked", "--project", "src/rin/servants/gemma", "python",
                    str(Path(__file__).with_name("queries_job.py")), str(OUT / "spec.json")], check=True)


# ---------------------------------------------------------------- measure


def vectors(run_id: str, kind: str) -> tuple[list[tuple[str, int]], np.ndarray]:
    rows = m.sql("SELECT row, media_id, frame_idx FROM embeddings WHERE run_id = ? AND kind = ? ORDER BY row",
                 [run_id, kind]).fetchall()
    array = np.load(m.layout.run_dir(run_id) / "embeddings.npy", mmap_mode="r")
    return [(a, b) for _, a, b in rows], np.asarray(array[[r for r, _, _ in rows]], dtype=np.float32)


def positives(sam3_run: str, truth_run: str) -> tuple[set, set]:
    by_sam3 = set(m.sql("SELECT DISTINCT media_id, frame_idx FROM instances WHERE run_id = ? AND score >= ?",
                        [sam3_run, GATE]).fetchall())
    by_data = set(m.sql("""SELECT DISTINCT i.media_id, i.frame_idx FROM instances i JOIN media d USING (media_id)
                           WHERE i.run_id = ? AND i.class = 'transporter' AND (i.y1 - i.y0) * d.height >= ?""",
                        [truth_run, MIN_H]).fetchall())
    return by_sam3, by_data


def recall_at(scores: np.ndarray, keys: list, pos: set) -> dict:
    order = np.argsort(-scores, kind="stable")
    hit = np.array([keys[i] in pos for i in order])
    out = {f: hit[: int(round(f * len(keys)))].sum() / hit.sum() for f in FRACTIONS}
    out["k90"] = (np.searchsorted(np.cumsum(hit), 0.9 * hit.sum()) + 1) / len(keys)  # share needed for 90%
    return out


def table(title: str, results: dict) -> None:
    print(f"\n{title}\n\n| Method | " + " | ".join(f"top {f:.0%}" for f in FRACTIONS) + " | share for 90% |")
    print("|---|" + "---|" * (len(FRACTIONS) + 1))
    for name, r in results.items():
        print(f"| {name} | " + " | ".join(f"{r[f]:.2f}" for f in FRACTIONS) + f" | {r['k90']:.0%} |")


def measure() -> None:
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    s3, truths, gem, sub = sam3_runs(), dataset_runs(), gemma_runs(), subsample()
    q = np.load(OUT / "queries.npz")
    spec = json.loads((OUT / "spec.json").read_text())
    seed = set(m.sql("SELECT media_id, frame_idx FROM frame_sets WHERE run_id = ?", [SEED]).fetchall())
    dino = {name: next(i for i in m.run(fid).inputs if m.run(i).step == "dinov3.embed") for name, fid in (("pool", POOL), ("val", VAL))}

    def scorers(keys: list, x: np.ndarray, d: np.ndarray, probes: dict) -> dict:
        """Every method's score for each frame, from its Gemma vectors x and DINOv3 vectors d."""
        gap = x @ q["labels"].T
        return {
            'text "yellow cart"': x @ q["search"][0],
            "text, a sentence": x @ q["search"][1],
            "label gap": gap[:, 0] - gap[:, 1:].max(axis=1),
            "10 example crops": x @ q["crops"].mean(axis=0),
            '10 crops + "yellow cart"': x @ q["mixed"].mean(axis=0),
            "classifier on Gemma (300 seed frames)": probes["gemma"].decision_function(x),
            "classifier on DINOv3 (300 seed frames)": probes["dino"].decision_function(d),
            "random": np.random.default_rng(0).random(len(keys)),
        }

    def load(name: str):
        keys, x = vectors(gem[name].id, "image")
        dkeys, d = vectors(dino[name], "cls")
        index = {k: i for i, k in enumerate(dkeys)}
        return keys, x, d[[index[k] for k in keys]]

    keys, x, d = load("pool")
    pos_s, pos_d = positives(s3["pool"].id, truths["pool"].id)
    is_seed = np.array([k in seed for k in keys])
    y = np.array([k in pos_s for k in keys])
    def probe():  # each feature standardised first: DINOv3's vectors aren't unit length, Gemma's are
        return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=5000, class_weight="balanced"))

    probes = {"gemma": probe().fit(x[is_seed], y[is_seed]), "dino": probe().fit(d[is_seed], y[is_seed])}
    ev = ~is_seed
    ekeys = [k for k, e in zip(keys, ev) if e]
    pool_scores = {n: s[ev] for n, s in scorers(keys, x, d, probes).items()}
    print(f"POOL: {len(ekeys)} frames scored (seed left out); SAM3 Transporter frames {len(pos_s - seed)}, "
          f"dataset's {len(pos_d - seed)}; seed: {y[is_seed].sum()} of {is_seed.sum()} positive")
    table("Pool, against SAM3's Transporter frames (score >= 0.3)", {n: recall_at(s, ekeys, pos_s) for n, s in pool_scores.items()})
    table("Pool, against the dataset's Transporter frames (>= 32 px)", {n: recall_at(s, ekeys, pos_d) for n, s in pool_scores.items()})

    # The subsample: whole frame at 280 (the pool vectors), at 1120, and the best of 2 x 2 tiles at 280.
    sub_keys = [tuple(k) for k in spec["tile_keys"]]
    keep = [i for i, k in enumerate(sub_keys) if k not in seed]
    skeys = [sub_keys[i] for i in keep]
    at = {k: i for i, k in enumerate(keys)}
    x280 = x[[at[k] for k in skeys]]
    k1120, x1120 = vectors(gem["sub_1120"].id, "image")
    at1120 = {k: i for i, k in enumerate(k1120)}
    x1120 = x1120[[at1120[k] for k in skeys]]
    t = q["tiles"][keep]
    gap_t = t @ q["labels"].T
    sub = {
        'whole frame 280, text "yellow cart"': x280 @ q["search"][0],
        'whole frame 1120, text "yellow cart"': x1120 @ q["search"][0],
        'best 2x2 tile 280, text "yellow cart"': (t @ q["search"][0]).max(axis=1),
        "whole frame 280, label gap": (lambda g: g[:, 0] - g[:, 1:].max(axis=1))(x280 @ q["labels"].T),
        "whole frame 1120, label gap": (lambda g: g[:, 0] - g[:, 1:].max(axis=1))(x1120 @ q["labels"].T),
        "best 2x2 tile 280, label gap": (gap_t[:, :, 0] - gap_t[:, :, 1:].max(axis=2)).max(axis=1),
        "whole frame 280, 10 crops": x280 @ q["crops"].mean(axis=0),
        "whole frame 1120, 10 crops": x1120 @ q["crops"].mean(axis=0),
        "best 2x2 tile 280, 10 crops": (t @ q["crops"].mean(axis=0)).max(axis=1),
    }
    print(f"\nSUBSAMPLE: {len(skeys)} frames, SAM3 Transporter frames {sum(k in pos_s for k in skeys)}")
    table("Subsample, against SAM3's Transporter frames", {n: recall_at(s, skeys, pos_s) for n, s in sub.items()})

    # Val: every pool method again, nothing fitted or chosen on val.
    vkeys, vx, vd = load("val")
    vpos_s, vpos_d = positives(s3["val"].id, truths["val"].id)
    print(f"\nVAL: {len(vkeys)} frames, SAM3 Transporter frames {len(vpos_s)}, dataset's {len(vpos_d)}")
    table("Val, against SAM3's Transporter frames (score >= 0.3)",
          {n: recall_at(s, vkeys, vpos_s) for n, s in scorers(vkeys, vx, vd, probes).items()})


if __name__ == "__main__":
    {"sam3": sam3_runs, "prepare": prepare, "embed": gemma_runs, "queries": queries, "measure": measure}[sys.argv[1]]()
