"""M6 step 5b: teachers for vest and hard hat, scored per person box against the person's check (5a).

    uv run python dev/research/m6_ppe_teacher/teachers.py gpu                        # SAM3 prompts, DINOv3 box vectors
    uv run --with scikit-learn python dev/research/m6_ppe_teacher/teachers.py score  # both teachers, per concept

Each checked box that isn't `unsure` is one person; its truth is vest yes/no and hard hat yes/no.
The truth is the first check, with the blind re-check's answer (RECHECK) replacing it for the 144
people it showed. The judgement is scored on the checked boxes themselves, so a teacher's own person boxes don't
enter here (SAM3 "person"'s recall on these people is reported beside it).

T1 · SAM3 with a rule: SAM3 on the 115 frames with several vest and hard-hat prompts. A person
wears it when a box of that prompt, scoring at least s, lies at least 70% inside the person's
box, its centre within the box's top 30% for a hard hat, and between 15% and 65% of the box's
height for a vest (the torso band, added after the first pass took boxes on heads for vests).
T3 · Concept head: DINOv3 vectors pooled in each checked box (`dinov3.embed_boxes`, 30% margin), a
logistic regression on the person's answers.

Scoring is leave-one-scene-out: for each of the 10 scenes, T1's prompt and s are picked (the
highest of precision and recall's minimum) and T3 is trained on the other 9 scenes, then applied to
that scene. Precision and recall of "yes" are summed over the 10 held-out scenes.
Pass (M6.md step 5, set before looking): both at least 0.85.
"""
import sys

import numpy as np

from rin import Master
from rin.servants import dinov3, sam3

CHECKED = "20261204-005416-human.annotate-5de3"
RECHECK = "20261204-012123-human.m6_ppe_recheck-0c34"  # replaces CHECKED's answer for 144 people (recheck.py)
SAM3_CKPT = "workspace/checkpoints/sam3/sam3.pt"
DINO = ("facebook/dinov3-vitl16-pretrain-lvd1689m", "ea8dc2863c51be0a264bab82070e3e8836b02d51")
PROMPTS = {
    "person": "person",
    "v_safety_vest": "safety vest", "v_reflective_vest": "reflective vest", "v_hi_vis_vest": "high visibility vest",
    "v_vest": "vest", "v_reflective_stripes": "reflective stripes",
    "h_hard_hat": "hard hat", "h_helmet": "helmet", "h_safety_helmet": "safety helmet",
    "h_construction_helmet": "construction helmet",
}
INSIDE, HAT_TOP = 0.7, 0.3
VEST_BAND = (0.15, 0.65)  # added after the first pass's errors (head boxes taken as vests): see the README
SCENE = r"(MTMC_Tracking_\d+/\w+/Warehouse_\d+)"

m = Master("workspace/store")


def existing(step: str, inputs: list[str], **config):
    import json
    for run_id, cfg in m.sql("SELECT run_id, config FROM runs WHERE step = ? AND inputs = ? ORDER BY run_id DESC",
                             [step, inputs]).fetchall():
        if all(json.loads(cfg).get(k) == v for k, v in config.items()):
            return m.run(run_id)
    return None


def sam3_run(checked):
    run = existing("sam3.concept", [checked.id], prompts=PROMPTS)  # a Run has no truth value: compare to None
    if run is None:
        run = sam3.concept(m, checked, prompts=PROMPTS, checkpoint=SAM3_CKPT, score_floor=0.1, masks=False)
    return run


def emb_run(checked):
    where = "class <> 'unsure'"
    run = existing("dinov3.embed_boxes", [checked.id, checked.id], where=where)
    if run is None:
        run = dinov3.embed_boxes(m, checked, checked, where=where, model=DINO[0], revision=DINO[1])
    return run


def gpu() -> None:
    checked = m.run(CHECKED)
    print("SAM3", sam3_run(checked).id, flush=True)
    print("EMB", emb_run(checked).id, flush=True)


def people(checked):
    rows = m.sql(f"""SELECT i.instance_idx, i.media_id, i.frame_idx, i.class, i.x0, i.y0, i.x1, i.y1,
                            regexp_extract(d.path, '{SCENE}', 1) AS scene
                     FROM instances i JOIN media d USING (media_id)
                     WHERE i.run_id = ? AND i.class <> 'unsure' ORDER BY i.instance_idx""", [checked.id]).df()
    if RECHECK is not None:
        again = dict(m.sql("SELECT instance_idx, class FROM instances WHERE run_id = ?", [RECHECK]).fetchall())
        all_rows = m.sql("SELECT instance_idx, class FROM instances WHERE run_id = ?", [checked.id]).fetchall()
        final = {i: again.get(i, c) for i, c in all_rows}
        rows["class"] = rows["instance_idx"].map(final)
        rows = rows[rows["class"] != "unsure"].reset_index(drop=True)
    rows["vest"] = rows["class"].isin(["vest", "vest_hat"])
    rows["hat"] = rows["class"].isin(["hat", "vest_hat"])
    return rows


def t1_scores(rows, sam, band=VEST_BAND):
    """For each prompt class: per person, the best score of a box of it that the rule accepts (0 if none)."""
    boxes = m.sql("SELECT media_id, frame_idx, class, score, x0, y0, x1, y1 FROM instances WHERE run_id = ?",
                  [sam.id]).df()
    by_frame = {k: g for k, g in boxes.groupby(["media_id", "frame_idx"])}
    out = {c: np.zeros(len(rows)) for c in PROMPTS if c != "person"}
    person_hit = np.zeros(len(rows), bool)
    for r, p in enumerate(rows.itertuples()):
        g = by_frame.get((p.media_id, p.frame_idx))
        if g is None:
            continue
        ix = (np.minimum(g.x1, p.x1) - np.maximum(g.x0, p.x0)).clip(lower=0)
        iy = (np.minimum(g.y1, p.y1) - np.maximum(g.y0, p.y0)).clip(lower=0)
        inter = ix * iy
        area = (g.x1 - g.x0) * (g.y1 - g.y0)
        parea = (p.x1 - p.x0) * (p.y1 - p.y0)
        iou = inter / (area + parea - inter)
        person_hit[r] = bool(((g["class"] == "person") & (g.score >= 0.3) & (iou >= 0.5)).any())
        inside = inter / area >= INSIDE
        cy = ((g.y0 + g.y1) / 2 - p.y0) / (p.y1 - p.y0)  # the box centre's height in the person's box, 0 = top
        top = cy <= HAT_TOP
        torso = (cy >= band[0]) & (cy <= band[1]) if band is not None else True
        for c in out:
            ok = (g["class"] == c) & inside & (top if c.startswith("h_") else torso)
            if ok.any():
                out[c][r] = g.score[ok].max()
    return out, person_hit


def pr(truth, pred) -> tuple[float, float]:
    tp = int((truth & pred).sum())
    return tp / max(int(pred.sum()), 1), tp / max(int(truth.sum()), 1)


def score() -> None:
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    checked = m.run(CHECKED)
    sam, emb = sam3_run(checked), emb_run(checked)
    rows = people(checked)
    scenes = rows["scene"].to_numpy()
    t1, person_hit = t1_scores(rows, sam)
    t1_noband, _ = t1_scores(rows, sam, band=None)
    erow = dict(m.sql("SELECT instance_idx, row FROM embeddings WHERE run_id = ?", [emb.id]).fetchall())
    missing = [i for i in rows["instance_idx"] if i not in erow]
    if missing:
        raise RuntimeError(f"{emb.id} lacks vectors for {len(missing)} checked boxes")
    X = np.asarray(emb.vectors()[[erow[i] for i in rows["instance_idx"]]], np.float64)
    print(f"{len(rows)} people (unsure left out); SAM3 'person' >= 0.3 finds {person_hit.mean():.0%} of them (IoU >= 0.5)")
    print(f"SAM3 run {sam.id}, box vectors {emb.id}\n")
    grid = np.round(np.arange(0.1, 0.951, 0.05), 2)
    for concept, prefix in (("vest", "v_"), ("hat", "h_")):
        truth = rows[concept].to_numpy()
        print(f"## {concept}: {truth.sum()} yes of {len(truth)}")
        # T1 per prompt on all scenes (for reading only), then held out
        for c in [c for c in t1 if c.startswith(prefix)]:
            best = max(((min(pr(truth, t1[c] >= s)), s) for s in grid))
            p, r = pr(truth, t1[c] >= best[1])
            print(f"  T1 {PROMPTS[c]!r:24} best on all at s={best[1]}: precision {p:.2f} recall {r:.2f}")
        pred1, pred3, picks = np.zeros(len(rows), bool), np.zeros(len(rows), bool), []
        for sc in np.unique(scenes):
            tr, te = scenes != sc, scenes == sc
            (_, c, s) = max((min(pr(truth[tr], t1[c][tr] >= s)), c, s) for c in t1 if c.startswith(prefix) for s in grid)
            pred1[te] = t1[c][te] >= s
            picks.append(f"{PROMPTS[c]}@{s}")
            scaler = StandardScaler().fit(X[tr])
            clf = LogisticRegression(C=0.1, max_iter=5000).fit(scaler.transform(X[tr]), truth[tr])
            pred3[te] = clf.predict(scaler.transform(X[te])).astype(bool)
        pred0 = np.zeros(len(rows), bool)  # T1 vest as in the first pass, without the torso band
        for sc in np.unique(scenes):
            tr, te = scenes != sc, scenes == sc
            (_, c, s) = max((min(pr(truth[tr], t1_noband[c][tr] >= s)), c, s) for c in t1 if c.startswith(prefix) for s in grid)
            pred0[te] = t1_noband[c][te] >= s
        runs = [("T1 SAM3 + rule", pred1), ("T3 concept head", pred3)]
        if prefix == "v_":
            runs.insert(1, ("T1 without band", pred0))
        for name, pred in runs:
            p, r = pr(truth, pred)
            verdict = "passes" if min(p, r) >= 0.85 else "fails"
            print(f"  {name:16} held out: precision {p:.2f}, recall {r:.2f} -> {verdict}")
            per = []
            for sc in np.unique(scenes):
                k = scenes == sc
                per.append(f"{sc.split('/')[0][-4:]} {sc[-3:]}: {pr(truth[k], pred[k])[0]:.2f}/{pr(truth[k], pred[k])[1]:.2f}")
            print("    per scene (precision/recall):", "; ".join(per))
        print(f"  T1's picks per held-out scene: {', '.join(picks)}\n")


if __name__ == "__main__":
    {"gpu": gpu, "score": score}[sys.argv[1]]()
