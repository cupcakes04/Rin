# M7 footage: real, long, fixed-camera video for a scenario

**The question:** which public footage lets Rin run its loop on real video, not synthetic? It is a desk search (2026-12-05) run during the direction talk, covering both M7's footage and the dense concept ([where_distillation_pays](../../notes/ideas/where_distillation_pays.md#gap-and-quantity-together-the-user-2026-12-02)).

**What the footage must have:**
1. **Real, long, fixed-camera footage**, either continuous or recorded on a fixed schedule. Clips cut around events don't count: someone has already done the selection Rin is meant to do (the reason most candidates failed in [m5_datasets](../m5_datasets/README.md)).
2. **An open licence.**
3. **A concept stock yolo26s is weak on** (D-17): an object COCO lacks, a modifier, or a COCO class in a domain stock was never trained on.
4. **Idle stretches**, so filtering before the teacher has something to save (D-46).
5. **Several cameras, days or groups**, so pool, val and test can be split.

**Labels are not required:** Rin checks its own test sets (M3, M5, M6). Labels that do exist are a bonus, because they score the teacher without a person.

## Candidates

| Footage | 1 Real, long | 2 Licence | 3 Gap | 4 Idle | 5 Split | Verdict |
|---|---|---|---|---|---|---|
| **LTD, "Seasons in Drift"** (Aalborg harbour, thermal) | One thermal camera; 298 h, 2-min clips at 25 fps every 28 min, day and night, 188 days May 2020–Apr 2021 (as downloaded: [heavy_data](../../notes/heavy_data.md#ltd-thermal-m7)). A separate box extension for the ECCV 2022 challenge has 1,689 clips at 1 fps, 6.9 M boxes with track ids, classes person, bicycle, motorcycle, vehicle; its zips are encrypted with keys from the challenge's Codalab page, and only train and val annotations were published, so M7 doesn't use it | CC BY 4.0 | COCO classes, but **thermal**: stock was trained on colour, so its gap is likely (not measured) | Nights, winter, rain | Days and seasons, one camera; weather data per clip | **Best fit for M7.** Risk: SAM3 on thermal is untested, so measure stock and SAM3 first |
| **Ocean Networks Canada** seafloor cameras | 90,000+ h of video since 2006 (seafloor cameras and ROVs) | CC BY 4.0 for data ONC owns alone; partner data may be NC or restricted | Fish, crabs: not in COCO | Mostly empty water, so rarity is real | Many sites, years | **Strong in principle, unverified:** the recording schedule, the format and how to download all sit in a wiki that refused automated reads. Needs a look in a browser |
| **PigTracking** (Zenodo, SRUC/UWE) | Frames at 1, 2, 5 fps from 22 pig groups, 216 recording days; 48.3 GB. It isn't clear how much is continuous. The full original (about 1.7 TB) is on request, licence unstated | CC BY 4.0 (the Zenodo part) | Pig: not in COCO; 7.6 per frame | No: pigs are always present | 22 groups | **Dense candidate**; not for the before-teacher step. Boxes, masks and track ids exist |
| **Edinburgh Pig Behaviour** | One overhead camera, one pen of 8 pigs, 23 days, daytime, 6 fps at 1280×720, 5-min chunks (about 159 h by our sum, 459 GB) | **CC BY-NC** (a badge only) | Pig; 17 behaviours labelled on 7,200 frames, with tracks | No | Days, one pen | Dense, tracks and actions; non-commercial and one pen |
| **Fish4Knowledge** (Taiwan reefs) | 9 fixed cameras, 2010–13. Downloadable: one 10-min clip per camera at 08:00 daily (5,824 clips), plus one full day, 06:00–19:00 (690 clips) | **None stated** (cite only) | Fish, dense | Partly | 3 sites | Licence unclear, small clips: weak |
| **MEVA** (on disk in part) | 328 h public, ground cameras, a school site | CC BY 4.0 | Person, vehicle: no gap (M4) | Yes | Many cameras | The fallback for a cost table without students (D-46 as written) |

**Rejected:** SA-FARI (camera-trap videos about 14 s each, motion-triggered, so already selected); LILA camera traps (stills); FieldWorkArena (real warehouse, 8 fixed cameras, but registration and a restrictive licence); hive-entrance sets (about 30-s clips under CC BY-NC, or stills); ChickenVerse (CC BY-NC, frames); construction and warehouse video (no open long footage found: public sets are stills or short action clips); UCF-Crime (clips cut around anomalies).

## What the search shows

Same as M5: **no open, real, long footage exists for industrial scenes** (warehouses, construction, factories). Real long footage is published in nature and agriculture (sea floor, reefs, barns) and in one thermal set. A warehouse or safety scenario on real footage needs the user's own footage.

## Recommendation (the user decides)

- **M7: LTD thermal.** It meets all five points, its idle hours and weather are what D-46 wanted to measure, and its track ids feed the tracks branch. The first step is a short measurement of stock and SAM3 on a checked sample. If SAM3 fails on thermal, M7 falls back to ONC or MEVA.
- **Dense, a later milestone: PigTracking** (CC BY 4.0, 22 groups to split by). Edinburgh is the actions candidate, if its NC licence is acceptable.
- **ONC: rarity on real footage.** Kept as a candidate until its recording schedule and download are checked in a browser.

**Sources:** [LTD project page](https://vap.aau.dk/ltd/) · [LTD on Kaggle](https://www.kaggle.com/datasets/ivannikolov/longterm-thermal-drift-dataset) · [LTD, NeurIPS 2021](https://datasets-benchmarks-proceedings.neurips.cc/paper/2021/hash/c45147dee729311ef5b5c3003946c48f-Abstract-round2.html) · [ONC data policy](https://www.oceannetworks.ca/data/data-policy/) · [ONC Barkley Canyon fish clips](https://openpolar.no/Record/ftborealisdata:doi:10.5683%2FSP2%2FAAGZDG) · [PigTracking, Zenodo](https://zenodo.org/records/18155637) · [Pig ID full data, UWE](https://researchdata.uwe.ac.uk/id/eprint/791/) · [Edinburgh Pig Behaviour](https://homepages.inf.ed.ac.uk/rbf/PIGDATA/) · [Fish4Knowledge samples](https://groups.inf.ed.ac.uk/vision/DATASETS/FISH4KNOWLEDGE/WEBSITE/F4KDATASAMPLES/INTERFACE/DATASAMPLES/search.php) · [SA-FARI](https://arxiv.org/abs/2511.15622v2) · [LILA](https://source.coop/agentmorris/lila-wildlife) · [FieldWorkArena](https://arxiv.org/pdf/2505.19662) · [hive entrance (HF)](https://huggingface.co/datasets/mrkschtr/thehiveisreal) · [ChickenVerse](https://zenodo.org/records/20672799) · [MEVA](https://openaccess.thecvf.com/content/WACV2021/papers/Corona_MEVA_A_Large-Scale_Multiview_Multimodal_Video_Dataset_for_Activity_Detection_WACV_2021_paper.pdf) · [UCF-Crime](https://arxiv.org/html/1801.04264v3)
