# Heavy data

Everything heavy and local lives in `workspace/` (gitignored, D-21).

```mermaid
flowchart TB
    W["workspace/ (gitignored)"] --> MED["media/"]
    W --> CK["checkpoints/"]
    W -.-> ST["store/ (from M1: runs, judgments, features)"]
    W --> BK["backups/ (human runs, dev/scripts/backup_human_runs.sh)"]
    MED --> MEVA["meva/pool · meva/val · meva/test · meva/annotations"]
    MED --> SS["smartspaces/&lt;revision&gt;/ (M5)"]
    MED --> LTD["ltd/archive (M7)"]
    MED --> SMP["samples/ (quick-check images and videos)"]
    CK --> C1["sam3/ · yolo/"]
```

## MEVA slice (holy grail pool and test)

To re-download: `bash dev/scripts/pull_meva.sh` (needs only curl; skips files already on disk).

| Set | Path | Content |
|---|---|---|
| Pool | `workspace/media/meva/pool/` | School site, cameras G299 and G330, 2018-03-07 09:55–10:55 (busy) and 17:10–17:40 (quiet, D-41): 36 clips of 5 min |
| Val | `workspace/media/meva/val/` | Same cameras, the pool day, 11:30–11:40 and 17:00–17:10 (D-31): 8 clips of 5 min |
| Test | `workspace/media/meva/test/` | Same cameras, five other days (D-32), 15 min per camera each: 2018-03-09 10:10, 03-11 11:15, 03-12 10:00, 03-13 15:55, 03-15 14:55. 30 clips |

- **Format:** H.264 in `.avi` with B-frames, 1920×1080. Measured at ingest (M1): 30 clips, 270,243 frames; every gap between frames is exactly 1/30 s; each clip's frame count matches ffprobe and the AVI header. The pool sampled at 2 fps is 14,424 frames.
- **Why this slice:** one site and two fixed cameras over a continuous hour is what raw CCTV looks like. The test footage comes from other days, so it shares no near-duplicate frames with the pool (D-13), and from five of them, so no single event dominates it (D-32).
- **Other hours on the bucket** for G299 and G330 (checked 2026-11-26, clips per hour folder, both cameras): 03-05 at 10 and 11 h; 03-07 at 09, 11 (val, D-31) and 17 h (16:55–17:40; an empty gym, a few people crossing; pool and val since 6c); 03-11 at 11, 14 and 16 h; 03-12 at 10 h; 03-13 at 16 and 17 h; 03-15 at 15 h. 03-09 has only hour 10.
- **Source:** the public S3 bucket `mevadata-public-01` ([AWS Open Data](https://registry.opendata.aws/mevadata/)), folder `drops-123-r13/`. Paper: [arXiv 2012.00914](https://arxiv.org/abs/2012.00914).
- **Annotations:** Kitware's activity spans (37 types) and object types for 769 clips on 24 cameras, from [meva-data-repo](https://gitlab.kitware.com/meva/meva-data-repo) at a pinned commit, in `workspace/media/meva/annotations/<commit>/` (14 MB; `pull_meva.sh` keeps `*.activities.yml` and `*.types.yml`, not the boxes). `workspace/media/meva/bucket_drops-123-r13.txt` lists the bucket's 3,956 clips. Read by [meva_rates.py](../scripts/meva_rates.py) (M5 step 1a).
- **Licence:** CC BY 4.0. Attribution required: *"Multiview Extended Video with Activities" (MEVA) dataset by Kitware Inc. and the Intelligence Advanced Research Projects Activity (IARPA)*, licensed under CC BY 4.0.

## Smart Spaces (M5)

To re-download the labels: `bash dev/scripts/pull_smartspaces.sh` (needs only curl; skips files already on disk).

- **What:** NVIDIA's [Physical AI Smart Spaces](https://huggingface.co/datasets/nvidia/PhysicalAI-SmartSpaces), synthetic warehouses rendered with Omniverse, pinned to revision `d38193be60906679124732a4be9a6516821e2bed`, in `workspace/media/smartspaces/<revision>/MTMC_Tracking_<year>/<split>/<scene>/`.
- **On disk now:** `ground_truth.json`, `calibration.json` and `map.png` for the 37 scenes with labels, 7.5 GB; videos of the test scenes 2025 Warehouse_015 and 2026 Warehouse_020 (D-43), 5.5 GB, and of M5's 10 pool and 2 val scenes, 38 GB (list in [m5_pool](../research/m5_pool/README.md#runs)). Other scenes' videos are pulled when a step needs them (`pull_smartspaces.sh <scene>`, about 3–5 GB each); depth maps never (terabytes).
- **Format:** MP4 (H.264), 1080p, 30 fps, 5 minutes per camera. Labels per frame: objects with class, id, 3D box, and a 2D box per camera that sees it (`[x0, y0, x1, y1]` in pixels); the files write the keys with spaces.
- **Licence:** CC BY 4.0. Cite the papers listed on the dataset card.

## LTD thermal (M7)

Downloaded in the browser from [Kaggle](https://www.kaggle.com/datasets/ivannikolov/longterm-thermal-drift-dataset) (one 19.2 GB zip), unzipped into `workspace/media/ltd/archive/`, checked against the zip's CRCs (32,747 files, all match, 2026-12-06), zip deleted. `workspace/media/ltd/annotated/` holds the probe's copy of the 300 test frames (same files).

- **Not continuous.** One 2-minute clip every 28 minutes, around the clock: 8,940 clips in `LTD Dataset/LTD Dataset/Video Clips/<YYYYMMDD>/clip_<n>_<HHMM>.mp4`, over 188 days, 298 h in all (7% of the clock). H.264, 384×288, 25 fps, about 3,000 frames per clip; 17 GB.
- **Days per month:** 2020: May 18, Jun 25, Jul 9, Aug 22, Sep 1. 2021: Jan 24, Feb 28, Mar 31, Apr 30. Nothing from October to December, so summer and winter are two separate blocks.
- **Weather per clip:** `LTD Dataset/LTD Dataset/metadata.csv` (temperature −13 to 29 °C, humidity, rain, wind, sun), keyed by day folder and clip name.
- **LTD's labels** (`Data_Annotated_Subset_Object_Detectors/`): pedestrians only (3,268 boxes, class 0), YOLO format, one frame per clip. Test: 300 frames (Jan 2021, Apr 2021, Aug 2020; the probe's). Training: 400 frames from Feb 2021, plus 100 frames and the 51 in `validation/` from Feb–Mar 2020, which predate the videos. The frames from May 2020 on map to a clip (700 files, but the training folders `Feb Day`, `Feb Week` and `Feb Month` overlap: 658 unique frames on 607 clips, and 20 of them carry different labels in different copies): `<day>_clip_<n>_<HHMM>_img_<k>` is frame 25·k (the closest frame in 6 of 6 samples; neighbours differ little on a still scene).
- `Data_Subset_Autoencoders_Anomaly_Detectors/` (1 GB): frames extracted from the same videos for the paper's autoencoders. Not used.
- **Licence:** CC BY 4.0. Cite [Seasons in Drift, NeurIPS 2021](https://datasets-benchmarks-proceedings.neurips.cc/paper/2021/hash/c45147dee729311ef5b5c3003946c48f-Abstract-round2.html).

## JRDB (M8)

JRDB's train split "with activity" (the 2022 release), the user's own download, moved from `D:\Downloads` into `workspace/media/jrdb/train_dataset_with_activity/` on 2026-12-09 (40 GB, 226,098 files).

- **What:** Stanford's JackRabbot robot driving or standing among people, indoors and outdoors on campus, early 2019: 27 sequences of about 1,726 frames (about 2 minutes at JRDB's stated 15 fps, not yet measured here).
- **Images:** `images/image_{0,2,4,6,8}/<sequence>/NNNNNN.jpg`, five cameras at 752×480 around the robot; `images/image_stitched/`, a 3760×480 panorama (its centre faces forward); camera intrinsics in `calibration/cameras.yaml`.
- **Labels:** `labels/labels_2d/<sequence>_image<n>.json`, per camera, and `labels_2d_stitched/`. Each person's box per frame carries an id (`pedestrian:<n>`), occlusion level, truncation and `no_eval`, plus per-person actions, social groups and social activity. Also: head boxes, COCO pose, panoptic, and 3D. `detections/` holds a baseline detector's output.
- **Not used:** `pointclouds/` (12 GB, the two Velodynes) and the 3D labels: 3D is out of scope ([direction §4](direction.md#4-scope-and-order)).
- **Licence:** used under Monash's permission to the user (emails, 2026-12-09), not an open licence: nothing from it is published. Cite [JRDB, TPAMI 2021](https://arxiv.org/abs/1910.11792).

## Samples

`workspace/media/samples/`: small media for quick checks and demos (smoke tests of a servant, not experiments).

| Kind | Files |
|---|---|
| Images (11) | `aquatic`, `crowd`, `dishes`, `girl`, `groceries`, `human`, `kitchen`, `merchandise`, `merchandise2`, `trash`, `wildlife` (`.jpg`) |
| Videos (8) | `01_dog`, `02_cups`, `03_blocks`, `04_coffee` (720p, 29.97 fps, about 10 s); `05_juggle` (720p, 24 fps, 10 s); `30s_vid` (720p, 30 fps, 35 s); `demo_skeleton` (1080p, 30 fps, 2.6 s); `vestTrainingVideo` (1799×908, 29.33 fps, 49 s) |

## Weights

```mermaid
flowchart LR
    subgraph LOCAL["workspace/checkpoints/ (plain files)"]
      SAM["sam3/<br/>sam3.pt · sam3.1_multiplex.pt · BPE vocab"]
      YOLO["yolo/<br/>yolo26* · yolov8* · yolo11n · rtdetr-l"]
    end
    subgraph HF["~/.cache/huggingface/hub (loaded with from_pretrained)"]
      D3["DINOv3 ViT-L/16 · ViT-H+/16"]
      SP["Sapiens2 1B: pretrain · pose · seg"]
      EG["EmbeddingGemma 2"]
      QW["Qwen3-VL 4B · 8B FP8"]
      S3["facebook/sam3"]
    end
```

- **Local files** are for libraries that take a file path (the SAM3 engine, Ultralytics).
- **Everything that loads with `from_pretrained`** stays in the HF cache: don't copy it into `workspace/`.
- v1's tuned `botsort_best.yaml` was left behind on purpose, because its tuning was broken (v1 CR-29). Sapiens 1 checkpoints stay in `dev/rin_v1`, unused.
