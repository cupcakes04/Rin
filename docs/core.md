# The core: store, steps, servants

What works today in `src/rin`, the research workbench (D-56): code reaches this page when it moves out of `dev/research/` into `src/`. Setup is in [install.md](install.md); the idea behind the store is in [dev/notes/data_model.md](../dev/notes/data_model.md).

## The one pattern

Every step that produces data has the same shape, and returns a `Run`:

```python
result = module.verb(m, inputs, **that_step's_own_arguments)
```

`m` is the `Master`, a handle on the store. `inputs` are earlier runs. The data stays on disk; a `Run` only knows its id.

## Calls

| Call | What it does | Tables it writes |
|---|---|---|
| `Master(root)` | Opens the store at `root` (e.g. `workspace/store`), creating it if new. Warns if `tmp/` holds unfinished runs | |
| `m.sql(query, params=None)` | SQL over every table. Returns a DuckDB relation: print it, `.df()` for pandas, `.fetchall()` for tuples | |
| `m.runs()` | Every run, oldest first | |
| `m.delete(run)` | Removes a run for good. Refused while another run takes it as input (delete that one first) and for a person's work (`human.*`). For superseded runs, never to start over | |
| `m.run(run_id)` | The `Run` with that id | |
| `core.ingest(m, file_folder_or_list, split=..., describe=None)` | Adds a file, a list of files, or every video and image directly inside a folder. `split` is set per file (`"pool"`, `"test"`, ...). `describe` is your function `path -> {"site", "camera", "started_at"}` for facts the file doesn't hold | `media`, `frames` |
| `core.sample(m, ingest_run, fps=...)` | The frame on screen at 0, 1/fps, 2/fps, ... seconds of each media, by real timestamps | `frame_sets` |
| `curate.score_frames(m, frames, names, motion_gap=None)` | Measures each frame of a frame set on a 320-wide copy (CPU). Names and meanings: `curate.SCORES` (`motion`, `motion_block`, `blur`, `dark`, `bright`). The motion scores need `motion_gap`: each frame is compared with the frame on screen that many seconds earlier, decoded if not in the set, so a threshold means the same at every sampling rate | `frame_scores` |
| `curate.keep(m, scores, where=...)` | The frames whose stored scores pass an SQL condition, e.g. `"motion >= 0.002"`. Nothing is decoded; trying another threshold is another cheap run | `frame_sets` |
| `dinov3.embed(m, frames, model=..., revision=..., size=(896, 512), what=("cls",), batch_size=32)` | One DINOv3 vector per frame and kind (`cls`, `mean_patch`), computed by a GPU job in its own environment. `revision` is the model's 40-character commit, already in the Hugging Face cache (the folder name under `snapshots/`); the job loads offline at that commit, so a run never quietly uses a newer model. `size` is (width, height), multiples of 16 | `embeddings` + `embeddings.npy` |
| `dinov3.embed_boxes(m, frames, labels, where=..., model=..., revision=..., size=(1792, 1008), margin=0.3, batch_size=8)` | One DINOv3 vector per box of `labels` passing `where` (an SQL condition, e.g. `"score >= 0.3"`) on the frames of `frames`, kind `box_pooled`, `instance_idx` the box's in `labels`. RoIAlign on the patch grid (v1's pooler): the box widened by `margin` on each side, 7 × 7 bin centres sampled bilinearly and averaged. Twice `dinov3.embed`'s default size, so a small object spans more patches | `embeddings` |
| `gemma.embed(m, frames, revision=..., image_tokens=280, batch_size=8)` | One EmbeddingGemma 2 vector per frame (kind `image`), by a GPU job on the user's engine in its own environment. A frame is an image-only item, which the model reads without a task prefix, so the vector is the same whichever task a text query later uses. `image_tokens` is one of 70, 140, 280, 560, 1120: more tokens, more detail, slower (280 embeds about 16 frames/s, 1120 about 4, on an RTX 4070 Ti SUPER). Records `embeddinggemma_engine`'s commit | `embeddings` + `embeddings.npy` |
| `sam3.concept(m, frames, prompts={"person": "person"}, checkpoint=..., score_floor=0.1, masks=True, box="detector", images_per_session=8)` | Every instance of each class on each frame, from a text prompt (one per class), by a GPU job in SAM3's environment. Boxes in [0, 1], masks as COCO RLE counts at the media's full size. `box="detector"` stores SAM3's own box (D-36); `box="mask"` the box around the mask, which spans both pieces when a mask is split. Records the checkpoint's SHA-256 and `sam3_engine`'s commit | `instances` |
| `sam3.stream(m, frames, targets, model_dir=..., image_checkpoint=..., memory_frame_selection=..., memory_stride_frames=..., clean_masks=..., every_nth=1, masks=True)` | S2's point and hold, offline: each target (a dict: `target` id, `class`, `media_id`, `point_frame`, `stop_frame`, `box` in [0, 1] on the point frame, what a person points with) gets its own `StreamingTrackSession` on `sam3_engine` (Transformers' port of SAM 3): `ImageSession` turns the box into a mask, then the frames after it are fed in order, every `every_nth` (frames a live feed would drop are skipped). `model_dir` is SAM 3 in Hugging Face format inside the workspace with a `REVISION` file (`workspace/checkpoints/sam3/sam3-hf/`, linked from the Hugging Face cache); `image_checkpoint` is `sam3.pt`. **Which past frames the tracker remembers** (the pointed frame plus 6 slots) is the engine's choice, required here as in the engine: `memory_frame_selection="recent"` (the last frames fed, Transformers' tracker: fed every frame at 15 fps, a person hidden for about a second is often not found again, M8) or `"present"` (the latest frames where the target was seen, Meta SAM 3's default), and `memory_stride_frames` (remember every r-th frame fed). **`clean_masks=True`** applies SAM 3's own mask clean-up (holes filled, stray specks removed; the engine's setting, output only): without it a speck far from the person stretches the box. All three are in config. Every target's point becomes a mask before any tracking (an empty one stops the job at once), then the image model is unloaded. Boxes are around SAM3's mask, `track_id` = the target; a fed frame without a box is a loss; a box outside the frame is refused. Records the facebook/sam3 commit, the streaming weights' and `sam3.pt`'s SHA-256, `sam3.pt`'s path (config) and `sam3_engine`'s commit | `frame_sets` (frames fed), `instances`, `metrics` (seconds per frame, peak VRAM over the job and while tracking, frames without a mask) |
| `boxmot.track(m, detections, tracker=, settings={...}, memory_s=, reid_weights=None, reid_device=None)` | The same boxes as a detection run of one class, each with its `track_id` (unique in the run), linked by a BoxMOT tracker in a job in its own environment. `tracker`: `"bytetrack"` (motion only) or `"botsort"` (motion plus appearance, and camera-motion compensation by default). `settings` are the tracker's own (BoxMOT's names, e.g. ByteTrack's `track_thresh`, `min_conf`, `use_cmc`); unset ones take BoxMOT's defaults at the vendored commit, which the run records. **`memory_s`**, required: how long a lost track is kept, in seconds; BoxMOT counts it in steps (`max_lost_frames`, refused in `settings`), so per media it becomes `memory_s` over that media's median frame step. A tracker that looks at images (camera-motion compensation, `use_cmc`, on by default in botsort; or ReID) gets the cached frames as BGR `uint8`. A tracker using appearance needs `reid_weights`, a local file (BoxMOT's download is off; the run records the path and its SHA-256), and `reid_device` (`"cpu"` or `"cuda"`); they are refused for a tracker without one. The detections' frame set must be a steady sample (a gap over 3× the usual step is refused). A box in no track keeps a null `track_id`: a new track's first box (confirmed on its second hit, except on a media's first frame) and low-score boxes the tracker didn't need | `instances` |
| `boxmot.embed_boxes(m, labels, where=..., reid_weights=..., reid_device=...)` | One ReID vector per box of `labels` passing `where` (an SQL condition, e.g. `"track_id IS NOT NULL"`) on the frames of `labels`' frame set, kind `reid`, `instance_idx` the box's in `labels`, L2-normalised (a dot product is the cosine similarity). A ReID model places two crops of the same person close and two people apart: a fingerprint of how a person looks. BoxMOT's ReID runtime in its environment, frames as BGR `uint8`; `reid_weights` a local file (the run records its path and SHA-256), `reid_device` `"cpu"` or `"cuda"` | `embeddings` + `embeddings.npy` |
| `check.prepare(m, frames, name=..., classes=("person",), crowd_class="crowd", start_from=None, start_above=0.5, start_where=None, start_open=True, marks=None, lines=None, clip_seconds=None, replace=False)` | Writes a check (D-16) for a frame set, in `rank` order, into `store/checks/<name>/task.json`: what Rin's check page shows. Frames start empty, or with `start_from`'s boxes above `start_above` (and any without a score; D-33), only those passing `start_where` when given (SQL on the instances columns plus `w_px`, `h_px`, e.g. `"class = 'forklift' AND h_px >= 32"`). With `start_open` they start open, so the person answers each (D-55); otherwise as their own class. `classes` are what a box can be, in key order; `crowd_class` is the ignore class (D-34; `"unsure"` for M5's forklifts, `None` for none). `marks` are boxes worth a second look that aren't a run (e.g. `human.suspects`), drawn thin with their reason; `lines` are open lines such as where tracks went (`{media_id, frame_idx, points, label}`, same label same colour); `clip_seconds=s` cuts a clip from s before each frame to s after, shown beside it. A check holding answers is never written again. Writes no run | |
| `check.serve(m, name, port=8765)` | The check page, from a terminal: `uv run python -m rin.check serve NAME`, then `http://localhost:8765`. One key or click per box and one per frame: right-click cycles a box's class, left-click selects it to move or resize, a drag on empty space draws a missed one, Space approves the frame (refused while a box is open), D moves on and approves a frame with no open box. An open box at least half inside an ignore box is answered by it. Every answer is saved at once, with its time, into `answers.json` beside the task: a person's work until filed | |
| `human.annotate(m, frames, check=..., who=..., assisted_by=None)` | Files the frames of a check that the person approved (every object on them has a box) with their boxes; frames not approved yet are left out, so a check can be filed part-way. The run's inputs name the frame set and the run the check started from; its files keep the check's task and answers with their times (the pace). A box of the ignore class keeps the boxes drawn inside it: they are people the person could tell apart (D-34). A box past the image edge is clipped to it. `assisted_by` names who pre-checked the frames before the person reviewed every one (D-55), e.g. an AI. No score; the person in `who` | `frame_sets` (the approved frames), `instances` |
| `human.suspects(m, frames, boxes, masks=None)` | Boxes worth a second look while checking (D-33): the same spot on at least half of a camera's frames that day, or all its frames when the footage has no start time (bags, coats, chairs, people sitting still), near-duplicates on one frame, and, with `masks` (a SAM3 run), a box around a split mask, with SAM3's detector box as `suggested` when that run stored it. Returns a list of flags; writes no run | |
| `curate.center(m, emb)` | A new embedding run: each vector minus its stream's mean vector (same kind), so the shared background drops out. Refuses a stream with a single frame (its centred vector would be zero) | `embeddings` + `embeddings.npy` |
| `curate.random(m, frames, n=..., seed=...)` | `n` frames drawn at random, `rank` = draw order (the first k are a random k). Same seed, same frames in any store with the same files | `frame_sets` |
| `curate.union(m, [frame_set, ...])` | Every frame of the given frame sets, once, unranked | `frame_sets` |
| `curate.difference(m, frames, [frame_set, ...])` | The frames of `frames` that none of the others holds, unranked: e.g. the candidates a teacher hasn't labelled yet after the pool is rebuilt | `frame_sets` |
| `curate.dedupe(m, frames, emb, cosine_max=..., kind="cls")` | Walks each stream's frames in time order and drops a frame whose vector is more similar than `cosine_max` to the last kept one. Refuses all-zero vectors | `frame_sets` |
| `curate.select(m, frames, emb, method=..., n_max=..., seed=..., clusters=None, kind="cls", scope="stream")` | Up to `n_max` frames, ranked (`rank` 0, 1, …), so budget N is the first N (D-28). `method` is one of `curate.METHODS`: `random` (a random order; `emb` must be `None`), `kcenter` (farthest-point, first frame drawn by `seed`), `kmeans_stratified` (`clusters` groups, one frame per cluster per round); `kcenter` and `kmeans_stratified` on Euclidean distance between raw vectors. `scope="stream"`: each stream ranked alone, the streams taking turns in an order shuffled by `seed`, so every budget is even across cameras; `scope="pool"`: all frames ranked as one, for pools with more cameras than the budget (D-38). With per-box vectors (`kind="box_pooled"`, from `dinov3.embed_boxes`) the method ranks the boxes, and a frame enters the ranking at its first picked box; every frame needs a box vector. Refuses frames that aren't `pool` | `frame_sets` |
| `curate.top(m, frames, scores, name=..., n_max=...)` | The `n_max` frames with the highest stored score `name` (a `score_frames` run), ranked highest first, over the whole frame set; refuses a frame without the score, and frames that aren't `pool` | `frame_sets` |
| `curate.with_labels(m, frames, labels, where=...)` | The frames of `frames` on which `labels` (one run, or several that split the frames between them, as `m.dataset` takes them) has a box passing `where`, an SQL condition over the instances columns (e.g. `"class = 'forklift' AND score >= 0.5"`), unranked; refuses a frame no labels run looked at, or two did | `frame_sets` |
| `curate.mix(m, ranked, shares=[...])` | One ranking from several ranked frame sets (no frame in two), so every budget's first N frames hold about `shares` of each (e.g. `[0.8, 0.2]`: forklift frames and empty ones); stops when the set needed next runs out. Refuses an empty set and frames that aren't `pool` | `frame_sets` |
| `m.dataset(labels=[...], frames=..., top=None, gate=..., duplicate_iou=None)` | A training set as a query; writes nothing. The first `top` frames of a ranked frame set (all when `None`), and the `labels` runs' boxes on them that pass `gate`, SQL on the instances columns plus `w`, `h`, `area` (e.g. `"score >= 0.5"`). With `duplicate_iou`, of two boxes on a frame overlapping that much, the lower-scored is dropped. Refuses a frame no label run was given, or two were (it would export as empty, or with both runs' boxes) | |
| `export.yolo(m, ds, classes=[...], val=val_ds, tags=None)` | Freezes a train and a val dataset in Ultralytics' format under the run's `files/`: `images/{train,val}/` hard links to the frame cache, `labels/{train,val}/` one `.txt` per frame (empty for a frame with nobody), `data.yaml` without a `path` key (the export can move). Refuses a box of a class not in `classes`, train frames that aren't `pool` and val frames that aren't `val` (D-13, D-31) | `frame_sets`, `instances` (the boxes exported), `artifacts` |
| `yolo.train(m, export, model=..., epochs=..., imgsz=..., batch=..., seed=..., workers=8, optimizer="AdamW", lr0=0.002, momentum=0.9, warmup_bias_lr=0.1, accumulate=8, epoch_images=None, tags=None)` | Trains a stock checkpoint file on the export, by a GPU job in its own environment; all epochs (no early stop), `best.pt` picked by the val score. The optimizer is always stated, never Ultralytics' `auto` (D-40); `accumulate` batches make one optimizer step. With `epoch_images`, a smaller training set is repeated until an epoch shows exactly that many images (whole copies, then the remainder drawn by `seed`), so every budget trains the same steps (`repeats` and `extra` are in config). Trains on a hard-linked copy, since Ultralytics writes a labels cache beside the labels. Weights, `results.csv` and `args.yaml` under `files/`. Val metrics are against SAM3's unchecked val labels: they pick the checkpoint, they don't score the student (D-31) | `metrics` (val scores, time, peak VRAM), `artifacts` |
| `yolo.predict(m, model, frames, conf=0.001, max_det=100, imgsz=..., batch=16, classes=None, tags=None)` | The detector's boxes on a frame set, by a GPU job (the training environment). `model` is a `yolo.train` run (its `best.pt`) or a checkpoint file; `classes` keeps only those class names (e.g. `["person"]` from a stock COCO model), dropped inside Ultralytics before `max_det`, so other classes take no slots; an unknown name fails. Box edges within 1e-6 outside [0, 1] are clamped, farther fails; a box Ultralytics clipped to no width or height is dropped and counted (`boxes_dropped_no_area`). Confidence 0.001 and 100 boxes per frame suit COCO scoring | `instances`, `metrics` (boxes dropped) |
| `truth.smartspaces(m, frames, revision=...)` | NVIDIA Physical AI Smart Spaces' own boxes for every frame of a frame set on its ingested videos (D-42): one box per object per camera, the dataset's object id as `track_id`, no score. `revision` is the dataset's 40-character commit, and each video must sit at `workspace/media/smartspaces/<revision>/<year>/<split>/<scene>/videos/<camera>.mp4` (as `dev/scripts/pull_smartspaces.sh` lays them out). Classes: `truth.CLASSES`. Pixel corners are inclusive, so a 1-pixel box keeps its width. Refuses a label file whose frame count differs from the video's or whose frame keys aren't 0 to n − 1, an unknown object type, a box outside the frame | `frame_sets`, `instances` |
| `truth.jrdb(m, frames)` | JRDB's own person boxes for every frame of a frame set on its ingested camera videos (D-62), each video at `workspace/media/jrdb/mp4/<sequence>/image_<n>.mp4` (as `dev/scripts/encode_jrdb.sh` makes them) with its labels under `workspace/media/jrdb/train_dataset_with_activity/labels/labels_2d/`. Class `person`, no score. `track_id` is one person across a sequence's five cameras, unique in the run (`truth.jrdb.TRACK_STRIDE`); null for an id JRDB gives to two boxes on one frame. Boxes cover the whole person, hidden parts included, so each carries decisions: `occlusion` (`fully_visible`, `mostly_visible`, `severely_occluded`, `fully_occluded`) and `truncated`, `no_eval`, `interpolated` (yes / no). JRDB's `file_id` is ignored (2 frames off everywhere; the key is the frame). Drops boxes with no width, clips boxes up to 40 px past the edge, and counts both in `metrics`. Refuses labels whose frame count differs from the video's, an unknown id or occlusion level, a box further out | `frame_sets`, `instances`, `decisions`, `metrics` |
| `export.coco(m, truth, classes=[...], crowd=None, drop=None, min_height_px=None, tags=None)` | A checked run (frame set + boxes, e.g. `human.annotate`, `truth.smartspaces`) as COCO ground truth in `files/annotations.json`: every frame, empty ones too; boxes in pixels; `crowd={"crowd": "person"}` writes a crowd box as `person` with `iscrowd = 1` (D-34). `drop` leaves out named classes (each must occur); `min_height_px` writes boxes shorter than that as ignore regions (`iscrowd = 1`) of their own class | `artifacts` |
| `evaluate.coco(m, predictions, truth, rename=None, tags=None)` | pycocotools' box evaluation of a predictions run against an `export.coco` run; a detection inside a crowd region is neither rewarded nor punished. `rename` maps a model's class names onto the truth's (e.g. `{"truck": "forklift"}` for stock COCO weights); otherwise a class the truth doesn't know is refused. Refuses predictions not made on every truth frame, and truth with no box outside an ignore region | `metrics`: `mAP50-95`, `mAP50`, `mAP75`, `mAP_small` / `_medium` / `_large`, `AR1`, `AR10`, `AR100`, AR by size, `fp_per_empty_frame` (boxes ≥ 0.5 on frames with nobody) |

A `Run` has `.id`, `.step`, `.config`, `.inputs`, `.tags`, its tables as `.media()`, `.frames()`, `.frame_set()`, `.frame_scores()`, `.embeddings()`, `.instances()`, `.decisions()`, any table by name with `.table("metrics")`, its vectors as `.vectors()` (row r belongs to the `embeddings` row whose `row` is r), and `len(run)` for a frame set.

```python
pool = core.ingest(m, "workspace/media/meva/pool", split="pool", describe=meva_name)
frames = core.sample(m, pool, fps=2)
emb    = dinov3.embed(m, frames, model="facebook/dinov3-vitl16-pretrain-lvd1689m",
                      revision="ea8dc2863c51be0a264bab82070e3e8836b02d51")   # GPU
cands  = curate.dedupe(m, frames, emb, cosine_max=0.99)    # no motion filter: it drops quiet frames (D-41)
```

Imports: `from rin import Master, check, core, curate, evaluate, export, human, truth` and `from rin.servants import boxmot, dinov3, gemma, sam3, yolo`.

## Rules worth knowing

- **A stream is one camera on one day in one split** (site included): `curate.center` and `curate.dedupe` never mix a camera's val clips into its pool, or one day into the next. Media without a camera are each their own stream; `dedupe` also needs the start time to walk clips in order, and otherwise walks each media alone.
- **`frame_idx` is the i-th frame the decoder returns.** Every table joins on `(media_id, frame_idx)`, never on time.
- **`pts` is seconds since frame 0**, read from every decoded frame. AVI with B-frames (MEVA's) attaches timestamps in storage order, so for AVI Rin sorts them into display order. Every other container stamps frames in display order, so its timestamps are never sorted: one that goes backwards (a reset or a splice) is refused. Two frames with the same timestamp are refused.
- **Time to frame:** time t is the latest frame that started at or before t, with 0.5 ms tolerance for rounding in the container.
- **`media_id` comes from the file's content** (`m` + 16 hex characters of its SHA-256), so the same file gets the same id in any store.
- **Ingest refuses:** a file already ingested, by path or by content (a copy under another name); a file outside `workspace/` (paths are stored relative to it, so store and media move together); a file whose header frame count differs from the decoded count (cut short or corrupt; AVI and MP4 only, MKV states no count); a `describe` result with unknown keys, wrong types, or a `started_at` with a timezone. All files are checked before any is decoded.
- **Frames are decoded in one place.** `rin.media.read_frames` decodes front to back with the same decoding `probe` counts with, so frame k is always the same picture (checked on a MEVA clip: frame 4,500 is pixel-identical to ffmpeg's frame 4,500). It never seeks (seeking lands on a keyframe and counts from there, which B-frame AVIs get wrong).
- **Servants read the frame cache, never video.** Before a servant's job starts, the frames it needs are decoded once into `store/frames/<media_id>/<frame_idx>.jpg` (JPEG quality 95). Every model sees the same pixels. Derived data: safe to delete. A check's clips (`clip_seconds`) are cut the same way, by the same decoder, into `store/clips/`: for a person's eyes only, also safe to delete.
- **Boxes are checked when written:** inside [0, 1] with positive width and height, or the run is refused. The store clamps nothing, so a pixel-conversion bug fails loudly; only `yolo.predict` moves edges within 1e-6 of [0, 1] onto it (float32 rounding) before writing.
- **A servant is two halves** in one folder, e.g. `src/rin/servants/dinov3/`: the caller (`__init__.py`, core environment: checks arguments, caches frames, files the run) and the job (`job.py`, its own environment from the `pyproject.toml` beside it: imports nothing from Rin, writes raw arrays). If the job fails, no run is filed. The run records the job's model revision (`checkpoint`) and library versions (`code`).
- **A run is all or nothing.** It is written into `tmp/`, checked against the table's columns, pushed to disk (`fsync`), then moved into `runs/` in one step. A run that fails, or a hard crash, leaves nothing in `runs/`. Cached frames are written the same way.
- **A run records what made it:** Rin's git commit, and if `src/` had uncommitted changes, those changes as `src.diff` in the run folder. `started_at` to `finished_at` covers the step's work, frame caching included.

## The store on disk

```
workspace/store/
  runs/
    20261124-093000-core.ingest-p2x1/
      run.json                 # step, config, inputs, tags, who, code version, times
      src.diff                 # only if src/ had uncommitted changes: those changes
      media.parquet  frames.parquet
    20261124-093210-core.sample-a7c0/
      run.json  frame_sets.parquet
    20261125-204712-dinov3.embed-1c3e/
      run.json  embeddings.parquet  embeddings.npy   # vectors: float16, rows × dim
  tmp/                         # runs being written
  frames/<media_id>/<frame_idx>.jpg                  # the frame cache
  clips/<media_id>/<frame_idx>_pm<s>s.mp4            # a check's clips around a frame
  checks/<name>/task.json  answers.json             # checks in progress: answers are a person's work until filed
```

Each table (`media`, `frames`, `frame_sets`, `frame_scores`, `embeddings`, `instances`, `decisions`, `artifacts`, `metrics`, `runs`) is a DuckDB view over that table's files in every run folder, matched by column name (a column added later reads as null in older runs). Columns: [src/rin/store/schema.py](../src/rin/store/schema.py).

**Don't delete the store to start over.** It holds a person's checks and answers, which nothing rebuilds; back it up. Only `frames/` and `clips/` (the caches) are safe to delete.

## The code

One module, one job. Arrows show who uses whom; nothing points back up.

```mermaid
flowchart TB
    subgraph steps["rin.core · rin.curate: steps the notebook calls"]
      ING["core/ingest.py<br/>files → media + frames"]
      SAM["core/sample.py<br/>media → frame set"]
      EXP["export/yolo.py · coco.py<br/>dataset → YOLO files · truth → COCO"]
      EVA["evaluate/coco.py<br/>predictions vs truth → metrics"]
      TRU["truth/smartspaces.py<br/>a dataset's own labels → run"]
      CUR["curate/scores.py · dedupe.py · center.py ·<br/>random_frames.py · union.py · difference.py ·<br/>select.py · top.py · with_labels.py · mix.py ·<br/>streams.py (one camera, day, split)"]
    end
    subgraph servants["rin.servants: model steps"]
      DIN["boxmot/ · dinov3/ · gemma/ · sam3/ · yolo/<br/>__init__.py caller · job.py job (own env)"]
      FC["frame_cache.py<br/>frames → JPEGs, shared"]
      CHK["checksum.py<br/>checkpoint SHA-256, shared"]
      LAU["launch.py<br/>start a job in its env, shared"]
    end
    subgraph people["rin.check · rin.human: a person's eyes and hands"]
      VW["check/__init__.py · page.html<br/>a check's task, the page, its answers"]
      HU["human/annotate.py · suspects.py<br/>approved answers → run · boxes to look at again"]
    end
    subgraph handles["handles"]
      MAS["master.py · Master<br/>the store: sql(), run(), runs(), delete()"]
      RUN["run.py · Run<br/>what every step returns"]
      DS["dataset.py · Dataset<br/>m.dataset(): frames + gated boxes"]
    end
    subgraph store["rin.store: the disk, and nothing else"]
      LAY["layout.py<br/>where folders are"]
      SCH["schema.py<br/>the tables' columns"]
      WRI["writer.py<br/>temp folder → check → rename"]
      VIE["views.py<br/>DuckDB views over all runs"]
    end
    subgraph media["rin.media: reading video, and nothing else"]
      PRO["probe.py<br/>size + every frame's timestamp"]
      TIM["timing.py<br/>time → frame on screen"]
      REA["reader.py<br/>chosen frames → pixels"]
    end
    ING --> PRO & WRI & MAS
    SAM --> TIM & WRI & MAS
    CUR --> REA & WRI & MAS
    DIN --> FC & LAU & CHK & WRI & MAS
    EXP --> FC & WRI & MAS & DS
    EVA --> WRI & MAS
    TRU --> WRI & MAS
    VW --> FC & MAS
    HU --> VW & WRI & MAS
    FC --> REA & MAS
    MAS --> VIE & LAY
    MAS --> RUN & DS
    WRI --> SCH & LAY
    VIE --> SCH & LAY
```

| Module | Knows about | Knows nothing about |
|---|---|---|
| `rin.media` | video files, timestamps | the store, runs |
| `rin.store` | folders, Parquet, the tables' columns | video, models, steps |
| `rin.master`, `rin.run` | how to find and query runs | how any step works |
| `rin.core`, `rin.curate`, `rin.export`, `rin.evaluate`, `rin.truth` | its own step's logic (`rin.truth`: one dataset's label format) | other steps, models |
| `rin.servants.<model>` | one model: caller and job | other servants |
| `rin.check`, `rin.human` | what a person sees and answers in the check page; turning approved answers into a run | models |
| `rin.servants.frame_cache`, `rin.servants.launch` | which frames are cached; how a job is started in its environment | any model's inputs or outputs |

Tests: `uv run pytest` (CPU only: they generate their own tiny videos and fake the servants' jobs). A test checks that importing Rin loads no model framework.
