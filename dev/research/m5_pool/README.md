# M5 step 3: the pool and val on Smart Spaces

**The question:** do D-41's chain (sample, DINOv3, dedupe 0.99) and SAM3 give a usable pool and val on the test scenes' own warehouses (D-43)? **Pass:** candidates per scene and camera, their forklift share, SAM3's cost, and the user's look at SAM3's boxes above 0.5 on about 30 random candidates. **Fail:** dedupe keeps almost nothing (a static synthetic scene), or SAM3's boxes on pool frames look unlike the test's.

**Verdict: passes** (the user's look at 30 random and 30 hard candidates, 2026-11-29). SAM3's misses are mostly hidden forklifts at low scores. Its boxes at 0.3–0.6 are vague cases, such as part-hidden forklifts or a yellow pallet robot at 0.33, and fall below the 0.5 gate. The chain ran cleanly. 51,119 pool and 4,625 val candidates; SAM3 labelled every one (D-37). Dedupe keeps 93–99% of frames in busy scenes and 28–40% in quiet ones. SAM3's forklift frames track the dataset's.

## Runs

Script: [chain.py](chain.py) (resumable); per-scene numbers: [measure.py](measure.py); the look: [look_view.py](look_view.py) (30 random candidates), then [hard_look_view.py](hard_look_view.py) (`20261129-122441-research.m5_pool_hard-1bd3`: 10 each where SAM3's best box is 0.3–0.5, where it misses a dataset forklift ≥ 32 px, and where it boxes one the dataset hasn't; 3.2%, 5.0% and 0.5% of candidates).

| | Pool | Val |
|---|---|---|
| Scenes | 2025 W001, W003, W005, W008, W010; 2026 W012, W013, W000, W002, W004 (212 cameras) | 2026 W016, W006 (29 cameras) |
| Ingest | 10 runs, `20261128-142659-core.ingest-0527` … `20261128-144909-core.ingest-598e` | `20261128-160352-core.ingest-c8eb`, `20261128-160501-core.ingest-4135` |
| Sampled at 1 fps | `20261128-145143-curate.union-1097`: 63,600 frames | `20261128-160724-curate.union-7c31`: 8,700 |
| DINOv3 | `20261128-145143-dinov3.embed-43da` | `20261128-160724-dinov3.embed-dc6a` |
| Candidates (dedupe 0.99) | `20261128-160352-curate.dedupe-c39b`: **51,119** (80%) | `20261128-161751-curate.dedupe-dafe`: **4,625** (53%) |

**SAM3 "forklift"** on all 55,744 candidates, boxes only: `20261128-161751-sam3.concept-119f`, 139,957 detections above 0.1.

**Why 1 fps, not D-41's 2:** at 2 fps the frame cache would be about 110 GB (parked debt, frame cache). At 1 fps, a 5-minute clip still gives 300 frames per camera before dedupe. A stream is one camera of one scene (the site names the scene).

**Cost:** ingest 25 min for the pool's 212 videos (each decoded to count it); frame cache about 11 s per camera at 1 fps (the whole cache is 50 GB after both splits); DINOv3 31 frames/s (72 min for the pool, caching included); SAM3 0.18 s per frame, 2 h 50 min, peak 5.6 GiB.

## Per scene

| Split | Scene | Sampled | Candidates | Kept | Forklift (dataset's boxes, ≥ 32 px) | Forklift (SAM3 > 0.5) |
|---|---|---|---|---|---|---|
| pool | 2025 W001 | 12,600 | 12,172 | 97% | 57% | 48% |
| pool | 2025 W003 | 9,000 | 8,937 | 99% | 0% | 0% |
| pool | 2025 W005 | 9,000 | 8,577 | 95% | 63% | 59% |
| pool | 2025 W008 | 2,700 | 2,587 | 96% | 0% | 0% |
| pool | 2025 W010 | 7,500 | 7,319 | 98% | 0% | 0% |
| pool | 2026 W000 | 5,700 | 1,826 | 32% | 59% | 25% |
| pool | 2026 W002 | 6,000 | 2,269 | 38% | 55% | 19% |
| pool | 2026 W004 | 5,700 | 2,260 | 40% | 79% | 45% |
| pool | 2026 W012 | 2,400 | 2,237 | 93% | 0% | 1% |
| pool | 2026 W013 | 3,000 | 2,935 | 98% | 0% | 3% |
| val | 2026 W006 | 5,400 | 1,492 | 28% | 56% | 35% |
| val | 2026 W016 | 3,300 | 3,133 | 95% | 64% | 64% |

The dataset's column over-counts (it includes hidden forklifts, [m5_stock_teacher](../m5_stock_teacher/README.md)); SAM3's column under-counts (it misses about a quarter at 0.5).

## Why dedupe keeps so much

Frames one second apart are less alike in the busy scenes: the median cosine between consecutive frames' DINOv3 vectors is 0.965 on 2025 W001 and W003 and 2026 W012 (1–10% of pairs above 0.99), against 0.994 on 2026 W000 and W004 (68–77% above). It is real motion, not rendering noise: on a 2025 W001 camera, 30% of pixels change by more than 10 grey levels in a second (dozens of workers walking), against 4% on a 2026 W000 camera (a quiet warehouse). So 77% of the pool's candidates come from 2025's busy scenes. Selection takes turns over streams (one camera of one scene, D-38), so this doesn't tilt the selected frames towards busy scenes; random over candidates and over raw frames would follow the counts.

**Seen on the way:** the 2025 workers wear hi-vis vests and hard hats, the physical-modifier kind of concept ([where_distillation_pays](../../notes/ideas/where_distillation_pays.md)), for a later variant.

**Does dedupe lose the rare objects?** Measured on the dataset's own boxes (≥ 32 px tall) over all 63,600 pool frames (2026-11-30, the user's question): it keeps 80% of frames, 75% of forklift frames, and 43% of pallet-jack (`PalletTruck`) frames. The loss follows the scenes, not the object. Pallet jacks appear only in the quiet 2026 W000, W002 and W004, where dedupe keeps 32–40% of all frames, and within those scenes it keeps pallet-jack frames slightly more often (38–46%). What it drops there is a parked pallet jack repeated second after second. That leaves 2,910 candidate frames with a pallet jack for its milestone.
