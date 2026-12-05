# Usage draft: the holy grail loop as a notebook

> **Agreed with the user in M0 (2026-11-24).** This is the notebook the holy grail loop *should* read like once the milestones up to the loop are built; the code gets written to match it, not the other way round. Each milestone turns its part into a real notebook and updates this file where reality differed; changes to the API need the user's OK (D-15, [direction §6](direction.md#6-roles)). The tables it implies are in [data_model.md](data_model.md); its design calls are D-22 … D-30 in [decisions.md](decisions.md).

**How to read it.** Each cell is followed by three lines: what it does, why it is there, and what breaks without it. Numbers marked `# placeholder` are not measured yet; the milestone in the comment measures them. Parts A to C are what M1–M5 built. Part D is a sketch the loop milestone will reshape.

```mermaid
flowchart LR
    subgraph A["A · Pool"]
      A1[ingest] --> A2[sample] --> A3[cheap filters] --> A4[embed] --> A5[dedupe]
    end
    subgraph B["B · Test set"]
      B1[sample test day] --> B2[SAM3] --> B3[person checks] --> B4[test export]
    end
    subgraph C["C · Experiment"]
      C1[SAM3 once on every candidate] --> C2[select ×3 seeds] --> C3[train + evaluate per budget] --> C4[results]
    end
    subgraph D["D · Round 2 (sketch)"]
      D1[student predicts] --> D2[mine] --> D3[label + retrain]
    end
    A5 --> C1
    B4 --> C3
    C3 --> D1
```

## The one pattern

Every step has the same shape (D-22):

```python
result = module.verb(m, inputs, **that_step's_own_arguments)   # -> a Run
```

- `m` is the **Master**: the store on disk. It finds runs and answers queries. It does no model work.
- `inputs` are earlier runs (a frame set, an embedding run, a labels run).
- The arguments belong to that step alone. `sam3.concept` has `prompts`; `yolo.train` has `epochs`. No shared request type (D-01).
- The result is a **Run**: a small handle (`run.id`, `run.config`, `run.instances()`, …). The data stays on disk.

**Servants** (`sam3`, `dinov3`, `yolo`) need their models' environments, which the notebook doesn't have. So each servant has two halves:

```mermaid
sequenceDiagram
    participant NB as Notebook (core env)
    participant C as sam3.concept (caller, core env)
    participant J as SAM3 job (SAM3 env)
    participant D as workspace/store
    NB->>C: sam3.concept(m, frames, prompts=...)
    C->>C: check every argument, fail loudly
    C->>D: write frame images not yet cached
    C->>D: open the run's tmp folder, write the job spec into it
    C->>J: uv run in the SAM3 env (blocks)
    J->>D: read spec + frames, run sam3_engine, write raw outputs into the tmp folder
    J-->>C: exit code 0
    C->>D: build tables, check them, rename into runs/ = done
    C-->>NB: Run
```

The caller has the real signature (so your editor autocompletes it and a typo fails before the GPU starts) but imports no model code. The job imports the vendor API and nothing from Rin (D-07). Rule steps (`core`, `curate`, `export`) run in the core environment directly.

---

## Part A · The pool

### A0 · Open the store

```python
from datetime import datetime
from rin import Master
from rin import core, curate, export, human, viewer
from rin.servants import dinov3, sam3, yolo

m = Master("workspace/store")        # creates the folder if new; never deletes anything
```

- **What:** a handle on `workspace/store/` ([data_model §4](data_model.md#4-on-disk)).
- **Why:** one object that knows where everything is, so no cell passes paths around.
- **Without it:** each step would find files on its own, and two steps could disagree about where the truth is (v1 had a catalog, staging and branches all holding parts of it).

### A1 · Ingest the pool and the test day

```python
# MEVA filenames carry camera and start time; core doesn't know that, so we tell it here.
# '2018-03-07.09-55-00.10-00-00.school.G299.r13.avi' -> {"site": "school", "camera": "G299", "started_at": ...}
def meva_name(path):
    day, start, _end, site, camera, _rest = path.name.split(".", 5)
    return {"site": site, "camera": camera,
            "started_at": datetime.strptime(f"{day} {start}", "%Y-%m-%d %H-%M-%S")}

pool = core.ingest(m, "workspace/media/meva/pool", split="pool", describe=meva_name)
test = core.ingest(m, "workspace/media/meva/test", split="test", describe=meva_name)

pool.media()          # 24 rows: one per 5-minute clip
pool.frames()         # about 216k rows: (media_id, frame_idx, pts)
```

- **What:** one row per file in `media`, one row per decoded frame in `frames`, with the container's own timestamps. Ingest only records what the file itself says (size, frames, pts). `describe` is optional: a small function *you* write that reads extra facts (site, camera, wall-clock start) from wherever your dataset keeps them, here the MEVA filename.
- **Why:** everything later joins on `(media_id, frame_idx)` (D-09). The split is set per file, so the test day can never leak into the pool (D-13). Camera and start time aren't needed to join anything; they let you group results by camera and put a real clock time on every frame. Core stays free of any dataset's naming rules: a new dataset means a new 4-line function in the notebook, not a change to Rin.
- **Without it:** v1 matched frames by float time and silently lost every frame of clips that didn't start at 0.0 (CR-30). Without `describe`, nothing breaks: camera and start time are just empty. Rin never guesses them from a filename on its own, because a guess that half-matches another dataset's names would put wrong cameras in the store without any error.

### A2 · Sample frames

```python
frames = core.sample(m, pool, fps=2)          # 2 fps keeps 28-39% more after dedupe than 1 fps (M2)
len(frames)                                   # 14,424: 24 clips × 601 (t = 0, 0.5, ..., 300 s of a 300.2 s clip)
```

- **What:** a frame set: the frame on screen every 0.5 s by timestamp. On MEVA's steady 30 fps that is every 15th frame; on variable-rate footage it is still the right frame.
- **Why:** consecutive frames at 30 fps are near-identical; nothing downstream needs all of them.
- **Without it:** every later step pays 15 times more for almost no new information.

### A3 · Cheap filters: score once, decide cheaply

```python
scores = curate.score_frames(m, frames, ["motion", "blur", "dark", "bright"])   # CPU, 320-wide copy
scores.frame_scores().df().groupby("name")["value"].describe()                  # look before choosing

kept = curate.keep(m, scores, where="blur >= ...")                              # only if the footage has glitches
```

- **What:** `score_frames` measures each frame (frame difference, variance of the Laplacian, clipped histogram ends; definitions in `curate.SCORES`) and stores the numbers. `keep` applies thresholds to the stored numbers and writes the survivors as a new frame set.
- **Why:** scoring decodes video and is slow; choosing a threshold is a query and takes no time. Splitting them means you can try five thresholds without decoding again (D-26). The `where` text is saved in the run, so the threshold is never lost.
- **Not motion, in the holy grail's chain (D-41):** a motion threshold drops quiet frames, and M4's students, whose pool held no quiet room, boxed ghosts on empty test frames; dedupe (A5) thins quiet stretches instead. The holy grail's chain on MEVA uses no filter here: it goes from A2 straight to A4.
- **Without glitch filters where footage has them:** farthest-point selection picks blurred glitches because they look "far" from everything ([holy_grail §3](ideas/holy_grail.md#3-selection-methods-to-compare)).

### A4 · Embed

```python
emb = dinov3.embed(
    m, frames,
    model="facebook/dinov3-vitl16-pretrain-lvd1689m",
    revision="ea8dc2863c51be0a264bab82070e3e8836b02d51",    # the cached commit; loaded offline
    size=(896, 512),              # (width, height), multiples of 16; keeps 16:9 (M2)
    what=["cls"],                 # D-14: no patch grids by default
    batch_size=32,
)
emb.vectors().shape               # (len(frames), 1024)
```

- **What:** a batch job in the DINOv3 environment: one vector per frame, saved as an array file plus an index table. The frames are resized to 896×512, not the preprocessor's default 224×224 square, so people stay about three patches tall ([models](models/README.md#known-gotchas)).
- **Why:** selection needs a sense of "how different are these two frames"; distance between embeddings is that sense.
- **Without it:** the only selection left is random. Note the risk: on a fixed camera whole-frame vectors may barely differ ([holy_grail §4](ideas/holy_grail.md#4-the-main-risk-fixed-cameras)). Then `what=["box_pooled"]` with person boxes is the next try, and the rest of the notebook doesn't change.
- **Why DINOv3 and not EmbeddingGemma 2:** they measure different kinds of "different". DINOv3 learned from images alone, so its distance tracks what the picture looks like: where people stand, how big, how lit, how occluded. That is what a person detector has to learn. EmbeddingGemma learned to match images to text, so its distance tracks what you would *say* about a frame. "A schoolyard with people" describes most of the pool, so many frames a detector would find different could come out close together. That is a reasoned guess, not a measurement. Gemma's real strength is text search ("people carrying boxes", [search.md](ideas/search.md)), which comes after the holy grail.
- **Both is cheap to test:** an embedding is just another run, so `gemma.embed(m, frames, task="clustering")` would slot into A5 and C1 unchanged. Recommendation: DINOv3 alone for the first curve; add a Gemma line only if DINOv3 whole-frame doesn't beat random, alongside the foreground features above.

### A5 · De-duplicate

```python
cands = curate.dedupe(m, frames, emb, cosine_max=0.99)
len(cands)                                              # 4,453
```

- **What:** walks each camera's frames in time order and drops a frame too similar to the last kept one. On MEVA, 0.99 drops near-copies; 0.98 already drops frames where people moved, because the gym dominates whole-frame vectors ([research](../research/m2_filters_dedupe/README.md)).
- **Why:** removes the remaining near-copies (a person standing still for a minute), so selection spends its budget on different moments.
- **Without it:** coverage methods still work, but random selection gets weaker for an uninteresting reason, and the comparison gets noisier.

---

## Part B · The test set (before any experiment)

The test set is what every student is scored on, so it must be **right**, not just labelled. It is chosen at random (never by a method under test), labelled by SAM3, then checked frame by frame by a person (D-30).

### B1 · Sample the test day

```python
test_frames = curate.random(m, core.sample(m, test, fps=2), n=300, seed=0)   # placeholder: M3 picks n
```

- **What:** 300 random frames from the other day, including empty ones.
- **Why:** random means the test set looks like real footage. Empty frames are kept on purpose: they are where false positives show up.
- **Without it:** a curated test set would reward the curation method that picked it.

### B2 · Label with SAM3

```python
test_labels = sam3.concept(
    m, test_frames,
    prompts={"person": "person"},            # class -> one prompt text (two texts would find each person twice)
    checkpoint="workspace/checkpoints/sam3/sam3.pt",
    score_floor=0.1,                         # keep nearly everything; gates come later (D-26)
    masks=True,
)
test_labels.instances().head()
```

- **What:** a batch job in the SAM3 environment. Each frame goes through `sam3_engine`'s `ImageSession.detect` (frames are 0.5 s apart, so each is labelled on its own, not tracked). Boxes are stored in [0, 1], masks as RLE.
- **Why:** a low `score_floor` stores almost everything SAM3 says; the real score gate is chosen later, in the dataset query, without running SAM3 again.
- **Without it:** a person would draw every box from scratch.

### B3 · A person checks it

```python
viewer.show(m, test_frames, name="check", draw="checked", classes=("person", "crowd"),
            start_from=test_labels, start_above=0.5,             # SAM3's boxes above 0.5, to edit (D-33)
            labels=[test_labels], label_scores=(0.3, 0.5),       # its 0.3-0.5 boxes, as read-only hints
            tags={"flagged": human.suspects(m, test_frames, test_labels, above=0.5)})
# In FiftyOne (uv run --project src/rin/viewer fiftyone app launch check): flagged frames first;
# delete wrong boxes, fix loose ones, draw missing people, a "crowd" box over people you can't
# tell apart; tag each finished frame "done". Save as often as you like:
checked = human.annotate(m, test_frames, view="check", field="checked", who="nic")
```

- **What:** the checked labels are one run of their own, with the person in `who` and SAM3's run among its `inputs`; SAM3's run is never edited (D-02). A frame is complete when it is in `checked`'s frame set: every person on it has a box, and an empty finished frame means nobody is there (D-27, D-33). The gate and hint band come from the blind pilot ([m3_pilot](../research/m3_pilot/README.md)): at 0.5 SAM3 found 94% of the people and 90–95% of its boxes were right; most of its misses are boxes scored 0.3–0.5. The flags point at SAM3's typical error, objects on the same spot of a fixed camera (bags, coats), which a quick check passes ([m3_checked_test_set](../research/m3_checked_test_set/README.md)).
- **The labelling rule** (from the pilot): box every person you can see, around the visible part; when unsure, box it if more likely yes; delete group boxes and box the people under them. Where people can't be told apart, one `crowd` box over the cluster: the boxes inside it are dropped and scoring ignores the region (D-34).
- **Why:** a test set labelled by SAM3 alone measures agreement with SAM3, not accuracy (D-13); a person boxing blind missed about a tenth of the people. Starting from SAM3 and correcting catches both, and turns the person's work into deleting and adding, not drawing everything.
- **Without it:** a missed person counts as background, so a student that finds that person is marked wrong.

### B4 · Freeze the test set

```python
test_exp = export.coco(m, checked, classes=["person"], crowd={"crowd": "person"})   # crowd -> iscrowd=1 (D-34)
```

- **What:** the export writes the checked run as COCO ground truth (D-12), as a run of its own, which freezes exactly which frames and boxes the test set holds. COCO, not YOLO, because scoring must ignore crowd regions and Ultralytics' validation can't (D-34; the details are parked debt for M5).
- **Why:** one fixed thing every experiment is scored on.
- **Without it:** students trained on Monday and Friday could be scored on different test sets without anyone noticing.

---

## Part C · The experiment

As M5 ran it on forklifts ([m5_curve](../research/m5_curve/README.md), script [curve.py](../research/m5_curve/curve.py)). Its verdict reordered the part: the selection that passed D-17 reads the teacher's labels, so SAM3 comes first.

### C1 · Label every candidate once

```python
pool_labels = sam3.concept(m, cands, prompts={"forklift": "forklift"},
                           checkpoint="workspace/checkpoints/sam3/sam3.pt", score_floor=0.1, masks=False)
```

- **What:** one SAM3 job over every candidate frame, picked or not (D-37); val's candidates get the same (D-31). M5: 51,119 candidates in 2 h 50 min.
- **Why:** each dataset later takes its own subset by query, so a frame picked by three methods is labelled once, a new selection method needs no new SAM3 run, and the selection that won in M5 reads these labels (C2).
- **Without it:** SAM3, the most expensive step, would run again each time the selections change, and there would be nothing to select from after the teacher.
- **Not checked by a person:** training labels stay pseudo-labels; that is the point of a teacher. Spot checks are possible with the same `viewer.show`.

### C2 · Select: ranked, three seeds

```python
seeds, budgets = [0, 1, 2], [25, 50, 100, 250]              # M5: flat above 250

# after the teacher (D-44): only the frames where SAM3 saw the concept
held = curate.with_labels(m, cands, pool_labels, where="class = 'forklift' AND score >= 0.5")
sel  = {s: curate.select(m, held, None, method="random", n_max=max(budgets), seed=s, scope="stream")
        for s in seeds}

# before the teacher, for comparison: random in turns, or vectors over the whole pool
base = {s: curate.select(m, cands, None, method="random", n_max=max(budgets), seed=s, scope="stream")
        for s in seeds}
```

- **What:** each call writes a **ranked** list; budget N is its first N (D-28). `scope="stream"` takes the cameras in turns, in an order shuffled by the seed; `scope="pool"` ranks every frame as one, which `kcenter` and `kmeans_stratified` need when there are more cameras than the budget (D-38).
- **Why:** ranked lists make the budgets nested (the 50-frame set holds the 25-frame set), so the curve is smoother and SAM3's work is shared. Reading SAM3's labels skips the empty frames: in M5, three in four candidates held no forklift, and every method that ignored the labels spent most of its budget on them.
- **Without it:** each budget would be a separate selection, and the curve would jump between unrelated sets of frames.
- **Turns:** in M5, the same forklift frames without turns (`scope="pool"`) scored 0.03–0.09 lower at every budget, all of it in the warehouse the pool holds least of. Turns give each camera its share, whatever its count of frames.
- **Watch:** turns give every stream with a positive frame an equal share, including cameras where SAM3's only boxes are false positives (M5: 1% of the frames took a fifth of the picks). M6 left streams ungated; on a fixed camera, `human.suspects`' same-spot rule on the teacher's positive frames caught 93% of such false positives at 1% rarity, but on the full pool it also flagged 1% of the real boxes, where a real object paused: its flags go to a person, one thumbnail per spot, not straight to a drop ([m6_curve](../research/m6_curve/README.md#4e-review-by-group-at-1)).

### C3 · Train and evaluate every point on the curve

```python
val_ds = m.dataset(labels=[pool_labels_val], frames=val_picks, gate="score >= 0.5", duplicate_iou=0.7)
for s, picks in sel.items():
    for n in budgets:
        tags = {"method": "concept_turns", "seed": s, "n": n}
        ds   = m.dataset(labels=[pool_labels], frames=picks, top=n,
                         gate="score >= 0.5", duplicate_iou=0.7)   # D-39: no size gate; near-duplicates keep the higher score
        exp     = export.yolo(m, ds, classes=["forklift"], val=val_ds, tags=tags)
        student = yolo.train(m, exp, model="workspace/checkpoints/yolo/yolo26s.pt",
                             epochs=50, imgsz=1280, batch=8, seed=s, epoch_images=500, tags=tags)  # D-40
        preds   = yolo.predict(m, student, test_frames, imgsz=1280, classes=["forklift"], tags=tags)
        evaluate.coco(m, preds, test_exp, tags=tags)         # COCO scoring, ignore regions skipped (D-34)
```

- **What:** one student per method, seed and budget, each export, training and score a run with tags. `epoch_images=500` repeats a small set so every budget trains the same steps.
- **Why:** one fixed student recipe (D-40) and one fixed test set, so the only thing that changes is which frames went in.
- **Without it:** no proof, only a feeling that curation helped.
- **Cost:** about 12.5 min per student on the RTX 4070 Ti SUPER (M5: 135 students).

### C4 · The result is a query

```python
res = m.sql("""
    SELECT r.tags->>'method' AS method, (r.tags->>'n')::INT AS n,
           avg(x.value) AS ap50, min(x.value) AS lo, max(x.value) AS hi
    FROM metrics x JOIN runs r USING (run_id)
    WHERE r.step = 'evaluate.coco' AND x.name = 'mAP50'
    GROUP BY method, n ORDER BY method, n
""")
```

- **What:** test AP50 against label budget, one line per method, the seed range beside it. M5's [report.py](../research/m5_curve/report.py) adds AP per test scene and a bootstrap over test cameras for each comparison the verdict rests on.
- **Why:** every number has its provenance in `runs`, so the plot is a query, not a spreadsheet kept by hand. Seeds alone understate the noise: a few cameras hold most of the test's objects, so a comparison needs its interval over cameras.
- **The verdict (D-17):** curated selection wins if it reaches random's AP with half the labels or fewer, with the comparison's camera interval above zero.

---

## Part D · Round 2 (sketch: the loop milestone reshapes this)

```python
best       = m.best_run(step="yolo.train", where="tags->>'method' = 'concept_turns' AND tags->>'n' = '250'")
picked     = m.dataset(labels=[pool_labels], frames=sel[0], top=250, ...).frames
unpicked   = curate.difference(m, cands, [picked])
preds      = yolo.predict(m, best, unpicked, conf_floor=0.05)
hard       = curate.mine(m, preds, method="uncertain", band=(0.3, 0.6), n_max=250)        # placeholders: the loop milestone
# also possible: frames where preds and pool_labels disagree (SAM3 already labelled them, D-37)
ds2        = m.dataset(labels=[pool_labels], frames=curate.union(m, [picked, hard]), ...)
```

- **What:** the student predicts on frames its training set didn't hold; frames where it is unsure join the training set, with the SAM3 labels already stored for them (D-37), and it retrains.
- **Why:** this closes the loop: the student itself says where it is weak.
- **Without it:** selection is one-off coverage and never learns from the student's mistakes.

---

## What the draft leaves out on purpose

Actions, tracking and search aren't drafted (one milestone ahead, D-19). The data model only makes sure they won't need a rewrite: `track_id` on instances, `span` judgments, per-box embeddings.

## Debt this draft takes on

| Shortcut | Later cost |
|---|---|
| A servant call blocks the notebook until the job ends (SAM3 on thousands of frames could take hours) | If jobs must queue or run overnight unattended, the caller needs a submit-and-wait mode; the job half doesn't change |
| Frame images are cached as JPEG, a second lossy compression after H.264 | Every model sees the same pixels, so comparisons stay fair; a pixel-exact need would mean PNG (much larger) |
| `m.dataset` arguments (`gate`, `top`) are a guess at what queries are common | Expect them to change in M4; `m.sql` stays as the escape hatch |
| Every frame set, even a union, is a run on disk | Many tiny folders over time; harmless at this scale |
