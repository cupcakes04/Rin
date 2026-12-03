"""M6 step 4: the curve on the Transporter (M6.md). One subcommand per part, each resumable:
a run with the same step, inputs and config (or tags) is reused.

    uv run python dev/research/m6_curve/curve.py seeds    # 4a: training seeds x warmup_bias_lr, selections fixed
    uv run python dev/research/m6_curve/curve.py curve    # 4b: random in turns 25-500, transporter_turns 25-250
    uv run python dev/research/m6_curve/curve.py variety  # 4c: box_variety 25-150 (needs `boxes` first)
    uv run python dev/research/m6_curve/curve.py boxes    # 4c: DINOv3 box vectors on SAM3's Transporter frames (GPU)
    uv run python dev/research/m6_curve/curve.py clusters # 4c: what the box groups hold, before any training (CPU)
    uv run python dev/research/m6_curve/curve.py thin     # 4d: the thinned pools and SAM3's precision on them (CPU)
    uv run python dev/research/m6_curve/curve.py rarity   # 4d: random in turns against transporter_turns, 5% and 1%
    uv run python dev/research/m6_curve/curve.py review_groups  # 4e: the simulated review by group at 1% (CPU)
    uv run python dev/research/m6_curve/curve.py review   # 4e: Transporter frames in turns on the reviewed labels
    uv run python dev/research/m6_curve/curve.py report   # CPU: 4a's table (report.py: 4b-4e)

Every student: SAM3 "yellow cart" labels at gate 0.3 (D-47), D-40's recipe, the new val (250 W016
frames where SAM3 sees a Transporter, 250 at random from the rest), scored on the checked 600
W015 frames; false alarms counted on M5's 176 W020 test frames (no Transporter there).
"""
import json
import sys
import time
from collections import defaultdict

import numpy as np
from pathlib import Path

from rin import Master, curate, evaluate, export
from rin.servants import dinov3, yolo

m = Master("workspace/store")
CANDS = m.run("20261128-160352-curate.dedupe-c39b")        # M5's 51,119 pool candidates
VAL_CANDS = m.run("20261128-161751-curate.dedupe-dafe")    # M5's 4,625 val candidates
SAM3 = m.run("20261201-230727-sam3.concept-1bab")          # "yellow cart" on the pool
SAM3_VAL = m.run("20261202-013228-sam3.concept-7c73")      # and on val
TEST_DRAW = m.run("20261201-191208-curate.random-6cae")    # the 600 checked W015 frames
M5_TEST = m.run("20261128-113621-curate.random-0390")      # M5's test frames: W015 124, W020 176
TRUTH = m.run("20261201-204720-export.coco-ed09")          # the checked Transporter truth
YOLO = "workspace/checkpoints/yolo/yolo26s.pt"
GATE, DUP, N_MAX = "score >= 0.3", 0.7, 500
POSITIVE = "class = 'transporter' AND score >= 0.3"
RECIPE = dict(epochs=50, imgsz=1280, batch=8, epoch_images=500)
DINO = ("facebook/dinov3-vitl16-pretrain-lvd1689m", "ea8dc2863c51be0a264bab82070e3e8836b02d51")
CLUSTERS = 25                                                # box groups in 4c: the smallest budget
FP_SCORE = 0.5                                               # evaluate.coco's empty-frame threshold
OUT = Path("workspace/research/m6_curve")                   # results.jsonl, logs (derived, gitignored)


def existing(step: str, inputs: list[str], **config) -> str | None:
    """The latest run of `step` on exactly these inputs whose config holds these values."""
    for run_id, cfg in m.sql("SELECT run_id, config FROM runs WHERE step = ? AND inputs = ? ORDER BY run_id DESC",
                             [step, inputs]).fetchall():
        if all(json.loads(cfg).get(k) == v for k, v in config.items()):
            return run_id
    return None


def reuse(run_id, make):
    return m.run(run_id) if run_id else make()


def tagged(step: str, tags: dict) -> str | None:
    return next((r for r, t in m.sql("SELECT run_id, tags FROM runs WHERE step = ? ORDER BY run_id DESC", [step]).fetchall()
                 if json.loads(t or "{}") == tags), None)


def val_picks():
    """250 val frames where SAM3 sees a Transporter (all in W016) and 250 at random from the rest."""
    pos = reuse(existing("curate.with_labels", [VAL_CANDS.id, SAM3_VAL.id], where=POSITIVE),
                lambda: curate.with_labels(m, VAL_CANDS, SAM3_VAL, where=POSITIVE))
    rest = reuse(existing("curate.difference", [VAL_CANDS.id, pos.id]), lambda: curate.difference(m, VAL_CANDS, [pos]))
    a = reuse(existing("curate.random", [pos.id], n=250, seed=0), lambda: curate.random(m, pos, n=250, seed=0))
    b = reuse(existing("curate.random", [rest.id], n=250, seed=0), lambda: curate.random(m, rest, n=250, seed=0))
    return reuse(existing("curate.union", [a.id, b.id]), lambda: curate.union(m, [a, b]))


def test_frames():
    """The checked W015 draw plus M5's test frames: one prediction run scores both."""
    return reuse(existing("curate.union", [TEST_DRAW.id, M5_TEST.id]), lambda: curate.union(m, [TEST_DRAW, M5_TEST]))


def selection(name: str, seed: int):
    if name == "random_turns":   # M5's draw, reused
        return reuse(existing("curate.select", [CANDS.id], method="random", n_max=N_MAX, seed=seed, scope="stream"),
                     lambda: curate.select(m, CANDS, None, method="random", n_max=N_MAX, seed=seed, scope="stream"))
    if name == "transporter_turns":
        pos = held()
        return reuse(existing("curate.select", [pos.id], method="random", n_max=N_MAX, seed=seed, scope="stream"),
                     lambda: curate.select(m, pos, None, method="random", n_max=N_MAX, seed=seed, scope="stream"))
    if name == "box_variety":  # one box per k-means group of DINOv3 box vectors, in rounds (4c)
        frames, emb = held(), box_vectors()
        kw = dict(method="kmeans_stratified", n_max=N_MAX, seed=seed, clusters=CLUSTERS, kind="box_pooled", scope="pool")
        return reuse(existing("curate.select", [frames.id, emb.id], **kw), lambda: curate.select(m, frames, emb, **kw))
    raise ValueError(name)


def student(picks, n: int, *, train_seed: int, warmup_bias_lr: float, val_set, frames, tags: dict, export_tags: dict,
            labels=None) -> dict:
    """Export the first n picks with `labels` (SAM3's by default), train, predict on the test frames, score."""
    started = time.time()
    ds = m.dataset(labels=[labels if labels is not None else SAM3], frames=picks, top=n, gate=GATE, duplicate_iou=DUP)
    exp = reuse(tagged("export.yolo", export_tags),
                lambda: export.yolo(m, ds, classes=["transporter"], val=val_set, tags=export_tags))
    st = reuse(existing("yolo.train", [exp.id], seed=train_seed, warmup_bias_lr=warmup_bias_lr, **RECIPE),
               lambda: yolo.train(m, exp, model=YOLO, seed=train_seed, warmup_bias_lr=warmup_bias_lr, tags=tags, **RECIPE))
    preds = reuse(existing("yolo.predict", [st.id, frames.id], imgsz=RECIPE["imgsz"], max_det=100, conf=0.001),
                  lambda: yolo.predict(m, st, frames, imgsz=RECIPE["imgsz"], classes=["transporter"], tags=tags))
    on_truth = m.sql("""SELECT count(*) FROM instances i JOIN media d USING (media_id)
                        WHERE i.run_id = ? AND d.site LIKE '%Warehouse_015'""", [preds.id]).fetchall()[0][0]
    if on_truth:
        ev = reuse(existing("evaluate.coco", [preds.id, TRUTH.id]), lambda: evaluate.coco(m, preds, TRUTH, tags=tags))
        scores = dict(m.sql("SELECT name, value FROM metrics WHERE run_id = ?", [ev.id]).fetchall())
    else:  # no box at all on the test: evaluate.coco refuses, the score is 0
        ev, scores = None, {"mAP50": 0.0, "mAP50-95": 0.0}
    w020 = m.sql("""SELECT count(*) FROM frame_sets s JOIN media d USING (media_id)
                    WHERE s.run_id = ? AND d.site LIKE '%Warehouse_020'""", [M5_TEST.id]).fetchall()[0][0]
    fp = m.sql("""SELECT count(*) FROM instances i JOIN media d USING (media_id)
                  WHERE i.run_id = ? AND d.site LIKE '%Warehouse_020' AND i.score >= ?""", [preds.id, FP_SCORE]).fetchall()[0][0]
    results = (m.layout.run_dir(st.id) / "files" / "results.csv").read_text().splitlines()
    header = [h.strip() for h in results[0].split(",")]
    ep1_cls = float(results[1].split(",")[header.index("train/cls_loss")])
    out = {**tags, "boxes": len(ds.boxes), "export": exp.id, "train": st.id, "eval": ev.id if ev is not None else None,
           "AP50": round(scores["mAP50"], 4), "mAP": round(scores["mAP50-95"], 4),
           "fp_W020": round(fp / w020, 3), "ep1_cls": round(ep1_cls, 2)}
    print("RESULT", json.dumps(out), f"[{(time.time() - started) / 60:.1f} min]", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "results.jsonl").open("a") as f:
        f.write(json.dumps(out) + "\n")
    return out


def seeds() -> None:
    """4a: one selection held fixed (seed 0), N = 100, training seeds 0-2 at warmup_bias_lr 0 and 0.1."""
    val_set, frames = val_picks(), test_frames()
    val = m.dataset(labels=[SAM3_VAL], frames=val_set, gate=GATE, duplicate_iou=DUP)
    print("VAL", val_set.id, len(val_set), "frames", len(val.boxes), "boxes; TEST", frames.id, len(frames), flush=True)
    for name in ("random_turns", "transporter_turns"):
        picks = selection(name, 0)
        for wbl in (0.0, 0.1):
            for train_seed in (0, 1, 2):
                tags = {"m6": "step4a", "selection": name, "n": 100, "seed": train_seed, "warmup_bias_lr": wbl}
                student(picks, 100, train_seed=train_seed, warmup_bias_lr=wbl, val_set=val, frames=frames, tags=tags,
                        export_tags={"m6": "step4", "selection": name, "selection_seed": 0, "n": 100})


def held():
    """The pool candidates where SAM3 sees a Transporter (score >= 0.3)."""
    return reuse(existing("curate.with_labels", [CANDS.id, SAM3.id], where=POSITIVE),
                 lambda: curate.with_labels(m, CANDS, SAM3, where=POSITIVE))


def box_vectors():
    frames = held()
    return reuse(existing("dinov3.embed_boxes", [frames.id, SAM3.id], where=POSITIVE, size=[1792, 1008], margin=0.3),
                 lambda: dinov3.embed_boxes(m, frames, SAM3, where=POSITIVE, model=DINO[0], revision=DINO[1]))


def boxes() -> None:
    emb = box_vectors()
    print("BOXES", emb.id, m.sql("SELECT count(*) FROM embeddings WHERE run_id = ?", [emb.id]).fetchall()[0][0], flush=True)


def clusters() -> None:
    """k-means on the box vectors as curate.select runs it (seed 0, scope pool), then per group: its boxes,
    scenes, streams, its largest stream's share, the median box height, and boxes on the 4 streams with no
    Transporter in the dataset (SAM3's parked-forklift false alarms)."""
    from rin.curate.select import _kmeans
    from rin.curate.streams import stream_sql
    emb = box_vectors()
    rows = m.sql(f"""SELECT e.row, e.media_id, e.frame_idx, d.site, {stream_sql()} AS stream, (i.y1 - i.y0) * d.height AS h
                     FROM embeddings e JOIN media d USING (media_id)
                     JOIN instances i ON i.run_id = ? AND i.instance_idx = e.instance_idx
                     WHERE e.run_id = ? ORDER BY e.media_id, e.frame_idx, e.instance_idx""", [SAM3.id, emb.id]).fetchall()
    truth = m.run(existing("truth.smartspaces", [CANDS.id]))
    real = {s for (s,) in m.sql(f"""SELECT DISTINCT {stream_sql()} FROM instances i JOIN media d USING (media_id)
                                    WHERE i.run_id = ? AND i.class = 'transporter'""", [truth.id]).fetchall()}
    x = emb.vectors()[[r[0] for r in rows]].astype(np.float64)
    rng = np.random.default_rng(0)
    rng.permutation(1)  # curate.select shuffles its one "pool" stream first
    labels = _kmeans(x, CLUSTERS, rng)
    print(f"{len(rows)} boxes on {len({r[1:3] for r in rows})} frames, {len({r[4] for r in rows})} streams; {CLUSTERS} groups")
    print("| Group | boxes | scenes | streams | largest stream's share | median height px | false-alarm streams' boxes |")
    print("|---|---|---|---|---|---|---|")
    for c in np.argsort(-np.bincount(labels, minlength=CLUSTERS)):
        g = [rows[i] for i in np.flatnonzero(labels == c)]
        streams = defaultdict(int)
        for r in g:
            streams[r[4]] += 1
        print(f"| {c} | {len(g)} | {len({r[3] for r in g})} | {len(streams)} | {max(streams.values()) / len(g):.0%} | "
              f"{np.median([r[5] for r in g]):.0f} | {sum(r[4] not in real for r in g)} |")


BUDGETS = {"random_turns": (25, 50, 100, 250, 500), "transporter_turns": (25, 50, 100, 150, 250),
           "box_variety": (25, 50, 100, 150)}


def train_curve(names: tuple[str, ...], step: str) -> None:
    """Each seed sets the selection and the training (as in M5), at D-40's warmup_bias_lr 0.1. Exports
    are shared with 4a's (same tags), so 4a's seed-0 students at N = 100 are reused."""
    val_set, frames = val_picks(), test_frames()
    val = m.dataset(labels=[SAM3_VAL], frames=val_set, gate=GATE, duplicate_iou=DUP)
    for name in names:
        for seed in (0, 1, 2):
            picks = selection(name, seed)
            print("SELECTION", name, seed, picks.id, flush=True)
            for n in BUDGETS[name]:
                tags = {"m6": step, "selection": name, "n": n, "seed": seed, "warmup_bias_lr": 0.1}
                student(picks, n, train_seed=seed, warmup_bias_lr=0.1, val_set=val, frames=frames, tags=tags,
                        export_tags={"m6": "step4", "selection": name, "selection_seed": seed, "n": n})


def report() -> None:
    """4a's table, from results.jsonl (one line per finished student; the latest per training run wins)."""
    latest = {}
    for line in (OUT / "results.jsonl").read_text().splitlines():
        r = json.loads(line)
        latest[(r["train"], r["m6"])] = r  # 4b reuses 4a's seed-0 students under its own tags
    by = defaultdict(list)
    for r in latest.values():
        if r.get("m6") == "step4a":
            by[(r["selection"], r["warmup_bias_lr"])].append(r)
    print("| Selection (N = 100) | warmup_bias_lr | AP50, training seeds 0, 1, 2 | mean | spread | epoch-1 cls loss | W020 false alarms per frame |")
    print("|---|---|---|---|---|---|---|")
    for (sel, wbl), rs in sorted(by.items()):
        rs = sorted(rs, key=lambda r: r["seed"])
        aps = [r["AP50"] for r in rs]
        print(f"| {sel} | {wbl} | {', '.join(f'{a:.3f}' for a in aps)} | {np.mean(aps):.3f} | {max(aps) - min(aps):.3f} | "
              f"{', '.join(f'{r['ep1_cls']:.0f}' for r in rs)} | {', '.join(f'{r['fp_W020']:.2f}' for r in rs)} |")

# ---- 4d: the rarity arm ----
RARITY = {"5pct": 0.05, "1pct": 0.01}  # share of pool frames with a dataset Transporter >= MIN_HEIGHT px
MIN_HEIGHT = 32                         # as the checked test (D-42)
RARITY_BUDGETS = (25, 50, 100, 250)


def thinned(level: str, seed: int):
    """The pool with whole Transporter appearances removed at random until at most RARITY[level] of its frames
    hold a dataset Transporter >= MIN_HEIGHT px. An appearance: a run of consecutive candidates in one stream
    where the dataset has a Transporter (any size), so no half-appearance stays. One random order per seed, so
    a seed's 1% pool lies inside its 5% pool. Streams without a dataset Transporter (the parked forklifts) stay whole."""
    target = RARITY[level]
    dataset = existing("truth.smartspaces", [CANDS.id])
    config = {"target": target, "seed": seed, "min_height": MIN_HEIGHT}
    run_id = existing("research.m6_thin", [CANDS.id, dataset], **config)
    if run_id:
        return m.run(run_id)
    from rin.curate.streams import stream_sql
    import pyarrow as pa
    rows = m.sql(f"""
        WITH c AS (SELECT DISTINCT media_id, frame_idx FROM frame_sets WHERE run_id = ?),
             t AS (SELECT i.media_id, i.frame_idx, max((i.y1 - i.y0) * d.height) AS h
                   FROM instances i JOIN media d USING (media_id)
                   WHERE i.run_id = ? AND i.class = 'transporter' GROUP BY 1, 2)
        SELECT {stream_sql()} AS stream, c.media_id, c.frame_idx, t.h
        FROM c JOIN media d USING (media_id) LEFT JOIN t USING (media_id, frame_idx)
        ORDER BY stream, c.media_id, c.frame_idx""", [CANDS.id, dataset]).fetchall()
    apps, prev = [], None
    for r in rows:
        if r[3] is not None:
            if prev is not None and prev[0] == r[0] and prev[3] is not None:
                apps[-1].append(r)
            else:
                apps.append([r])
        prev = r
    n, big = len(rows), sum(r[3] is not None and r[3] >= MIN_HEIGHT for r in rows)
    removed = set()
    for i in np.random.default_rng(seed).permutation(len(apps)):
        if big / n <= target:
            break
        removed.update((r[1], r[2]) for r in apps[i])
        n -= len(apps[i])
        big -= sum(r[3] >= MIN_HEIGHT for r in apps[i])
    kept = [(r[1], r[2]) for r in rows if (r[1], r[2]) not in removed]
    with m.writer(step="research.m6_thin", inputs=[CANDS.id, dataset], config=config) as w:
        w.write("frame_sets", pa.table({"media_id": [k[0] for k in kept],
                                        "frame_idx": pa.array([k[1] for k in kept], pa.int64()),
                                        "rank": pa.nulls(len(kept), pa.int64())}))
    print("THIN", level, seed, w.run_id, f"{len(kept)} frames, {big} with a Transporter >= {MIN_HEIGHT} px ({big / n:.2%})",
          flush=True)
    return m.run(w.run_id)


def rare_selection(pool, name: str, seed: int):
    if name == "random_turns":
        src = pool
    elif name == "transporter_turns":
        src = reuse(existing("curate.with_labels", [pool.id, SAM3.id], where=POSITIVE),
                    lambda: curate.with_labels(m, pool, SAM3, where=POSITIVE))
    else:
        raise ValueError(name)
    return reuse(existing("curate.select", [src.id], method="random", n_max=N_MAX, seed=seed, scope="stream"),
                 lambda: curate.select(m, src, None, method="random", n_max=N_MAX, seed=seed, scope="stream"))


def rarity() -> None:
    """4d: on each thinned pool (its own thinning per seed), random in turns against SAM3's Transporter frames in turns."""
    val_set, frames = val_picks(), test_frames()
    val = m.dataset(labels=[SAM3_VAL], frames=val_set, gate=GATE, duplicate_iou=DUP)
    for level in RARITY:
        for seed in (0, 1, 2):
            pool = thinned(level, seed)
            for name in ("transporter_turns", "random_turns"):
                picks = rare_selection(pool, name, seed)
                print("SELECTION", level, name, seed, picks.id, flush=True)
                for n in RARITY_BUDGETS:
                    tags = {"m6": "step4d", "rarity": level, "selection": name, "n": n, "seed": seed, "warmup_bias_lr": 0.1}
                    student(picks, n, train_seed=seed, warmup_bias_lr=0.1, val_set=val, frames=frames, tags=tags,
                            export_tags={"m6": "step4d", "rarity": level, "selection": name, "selection_seed": seed, "n": n})


def thin_only() -> None:
    """4d's pools and SAM3's frame precision on them (CPU): the share of SAM3's Transporter frames that hold a
    dataset Transporter of any size."""
    dataset = existing("truth.smartspaces", [CANDS.id])
    for level in RARITY:
        for seed in (0, 1, 2):
            pool = thinned(level, seed)
            pos = reuse(existing("curate.with_labels", [pool.id, SAM3.id], where=POSITIVE),
                        lambda: curate.with_labels(m, pool, SAM3, where=POSITIVE))
            n_pos, right = m.sql("""
                SELECT count(*), count(*) FILTER (WHERE EXISTS (SELECT 1 FROM instances t WHERE t.run_id = ?
                       AND t.class = 'transporter' AND t.media_id = p.media_id AND t.frame_idx = p.frame_idx))
                FROM (SELECT DISTINCT media_id, frame_idx FROM frame_sets WHERE run_id = ?) p""",
                [dataset, pos.id]).fetchall()[0]
            print(f"POOL {level} seed {seed}: {pool.id}, {len(pool)} frames; SAM3 Transporter frames {n_pos}, "
                  f"{right / n_pos:.0%} hold a dataset Transporter", flush=True)



# ---- 4e: review by group at 1% ----
PER_GROUP = 5  # boxes shown per group


def real_box_sql(box: str, dataset: str) -> str:
    """SQL: does a dataset Transporter box (any size) overlap `box` (an instances alias) at IoU >= 0.5?"""
    ix = f"(least({box}.x1, t.x1) - greatest({box}.x0, t.x0))"
    iy = f"(least({box}.y1, t.y1) - greatest({box}.y0, t.y0))"
    return f"""EXISTS (SELECT 1 FROM instances t WHERE t.run_id = '{dataset}' AND t.class = 'transporter'
               AND t.media_id = {box}.media_id AND t.frame_idx = {box}.frame_idx AND {ix} > 0 AND {iy} > 0
               AND {ix} * {iy} / (({box}.x1 - {box}.x0) * ({box}.y1 - {box}.y0) + (t.x1 - t.x0) * (t.y1 - t.y0) - {ix} * {iy}) >= 0.5)"""


def reviewed(level: str, seed: int):
    """SAM3's Transporter boxes on a thinned pool, after a simulated review by group: the boxes k-means'd into
    CLUSTERS groups on 4c's DINOv3 box vectors, PER_GROUP drawn from each, and a group rejected when most of
    those match no dataset Transporter (IoU >= 0.5, any size): the dataset stands in for a careful person.
    A labels run holding the boxes of the groups kept."""
    from rin.curate.select import _kmeans
    import pyarrow as pa
    pool = thinned(level, seed)
    pos = reuse(existing("curate.with_labels", [pool.id, SAM3.id], where=POSITIVE),
                lambda: curate.with_labels(m, pool, SAM3, where=POSITIVE))
    emb, dataset = box_vectors(), existing("truth.smartspaces", [CANDS.id])
    config = {"clusters": CLUSTERS, "per_group": PER_GROUP, "seed": seed, "where": POSITIVE}
    run_id = existing("research.m6_review_groups", [pos.id, SAM3.id, emb.id, dataset], **config)
    if run_id:
        return m.run(run_id)
    rows = m.sql(f"""
        SELECT e.row, i.instance_idx, {real_box_sql("i", dataset)} AS real
        FROM instances i
        JOIN (SELECT DISTINCT media_id, frame_idx FROM frame_sets WHERE run_id = ?) p USING (media_id, frame_idx)
        LEFT JOIN (SELECT * FROM embeddings WHERE run_id = ?) e USING (media_id, frame_idx, instance_idx)
        WHERE i.run_id = ? AND ({POSITIVE})
        ORDER BY i.media_id, i.frame_idx, i.instance_idx""", [pos.id, emb.id, SAM3.id]).fetchall()
    if any(r[0] is None for r in rows):
        raise RuntimeError(f"{emb.id} lacks a vector for {sum(r[0] is None for r in rows)} of the pool's SAM3 boxes")
    rng = np.random.default_rng(seed)
    groups = _kmeans(emb.vectors()[[r[0] for r in rows]].astype(np.float64), CLUSTERS, rng)
    rejected = set()
    for c in range(CLUSTERS):
        members = np.flatnonzero(groups == c)
        if not len(members):
            continue
        shown = rng.choice(members, min(PER_GROUP, len(members)), replace=False)
        if 2 * sum(not rows[i][2] for i in shown) > len(shown):
            rejected.add(c)
    keep = [rows[i][1] for i in range(len(rows)) if groups[i] not in rejected]
    table = m.sql("SELECT * EXCLUDE (run_id) FROM instances WHERE run_id = ? AND list_contains(?, instance_idx)",
                  [SAM3.id, keep]).to_arrow_table()
    with m.writer(step="research.m6_review_groups", inputs=[pos.id, SAM3.id, emb.id, dataset], config=config) as w:
        w.write("instances", table)
    wrong = sum(not r[2] for r in rows)
    out_wrong = sum(not rows[i][2] for i in range(len(rows)) if groups[i] in rejected)
    out_real = sum(rows[i][2] for i in range(len(rows)) if groups[i] in rejected)
    print(f"REVIEW {level} seed {seed} {w.run_id}: {len(rejected)} of {CLUSTERS} groups rejected; "
          f"{out_wrong} of {wrong} wrong boxes removed, {out_real} of {len(rows) - wrong} real boxes lost; "
          f"{len(table)} boxes kept", flush=True)
    return m.run(w.run_id)


def review() -> None:
    """4e: on each 1% pool, Transporter frames in turns from the reviewed labels, trained on them."""
    val_set, frames = val_picks(), test_frames()
    val = m.dataset(labels=[SAM3_VAL], frames=val_set, gate=GATE, duplicate_iou=DUP)
    for seed in (0, 1, 2):
        pool, labels = thinned("1pct", seed), reviewed("1pct", seed)
        held_ = reuse(existing("curate.with_labels", [pool.id, labels.id], where=POSITIVE),
                      lambda: curate.with_labels(m, pool, labels, where=POSITIVE))
        avail = min(N_MAX, len(held_))  # the review leaves 86-168 frames: a budget above that trains on all of them
        picks = reuse(existing("curate.select", [held_.id], method="random", n_max=avail, seed=seed, scope="stream"),
                      lambda: curate.select(m, held_, None, method="random", n_max=avail, seed=seed, scope="stream"))
        print("SELECTION 1pct reviewed", seed, picks.id, avail, "frames", flush=True)
        for n in RARITY_BUDGETS:
            k = min(n, avail)  # the same k reuses the same export, training and score
            tags = {"m6": "step4e", "rarity": "1pct", "selection": "reviewed_turns", "n": n, "frames": k, "seed": seed,
                    "warmup_bias_lr": 0.1}
            student(picks, k, train_seed=seed, warmup_bias_lr=0.1, val_set=val, frames=frames, tags=tags, labels=labels,
                    export_tags={"m6": "step4e", "rarity": "1pct", "selection": "reviewed_turns", "selection_seed": seed, "n": k})


def review_only() -> None:
    for seed in (0, 1, 2):
        reviewed("1pct", seed)


if __name__ == "__main__":
    {"seeds": seeds, "curve": lambda: train_curve(("transporter_turns", "random_turns"), "step4b"),
     "variety": lambda: train_curve(("box_variety",), "step4c"),
     "boxes": boxes, "clusters": clusters, "report": report,
     "thin": thin_only, "rarity": rarity, "review_groups": review_only, "review": review}[sys.argv[1]]()
