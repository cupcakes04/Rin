# M8 step 1: JRDB in the store, its truth, the split

**The question:** what do JRDB's tracks look like as truth for "stay on one person", and which sequences test it? ([M8.md, step 1](../../notes/milestones/M8.md#step-1-jrdb-in-the-store-its-truth-the-split)). The footage: [heavy_data, JRDB](../../notes/heavy_data.md#jrdb-m8).

Scripts:
- [survey.py](survey.py): per-sequence label stats, camera motion, the contact sheet;
- [look.py](look.py): pictures for checking the truth by eye;
- [../../scripts/encode_jrdb.sh](../../scripts/encode_jrdb.sh): JPG folders to MP4.

Outputs are in `workspace/research/m8/`.

## The cameras

Five cameras around the robot, 752×480 each. Matched against the panorama, whose centre faces forward (x = 1880 of 3760), on two sequences:

| Camera | Centre in the panorama | Faces |
|---|---|---|
| 0 | 1926, 1930 | **forward** (the FYP robot's view) |
| 8 | 1152, 1141 | front left, about 72° |
| 2 | 2644, 2615 | front right, about 72° |
| 6 | 397, 405 | rear left |
| 4 | 3381, 3378 | rear right |

## 1a · Media

Each camera's JPG folder becomes one MP4, so ingest and every servant read it unchanged. The setting was picked on huang-lane, camera 0 (723 frames):

| x264 CRF | PSNR against the JPGs, mean / worst frame | Size (the JPGs: 70 MB) |
|---|---|---|
| **12** | 49.3 / 47.5 dB | 25 MB |
| 17 | 45.2 / 43.4 dB | 14 MB |

CRF 12, at JRDB's stated 15 fps (checked by the [2026-12-09 audit](../../audits/2026-12-09.md#24-targetspy-leaves-truncatedslivertiny-visible-targets-in-test-plus-minor-step-1-split-and-reporting-discrepancies-medium) on JRDB's 3D labels: moving people cover a median 0.94–1.48 m per 15 frames on three standing sequences, a walking pace), full range like the JPGs (`yuvj420p`).

## 1b · The truth

**What the label files hold** (all 27 sequences × 5 cameras, 1,089,478 boxes, all `pedestrian:<n>`):
- every camera's labels have as many frames as its images, keyed 0 .. n − 1;
- **each box's `file_id` is its key + 2, in every file**, panorama labels included. The key is right: on three sequences, stock yolo26s's people match the boxes filed under frame k with mean IoU 0.86–0.88 at frame k, against 0.56–0.80 at k ± 2 and 0.43–0.69 at k ± 4. `truth.jrdb` ignores `file_id`;
- occlusion: 38% fully visible, 17% mostly visible, 28% severely occluded, **16% fully occluded**. Half the boxes (531,106) are interpolated between hand-drawn keyframes, and 11% are `no_eval`;
- box height: 5th percentile 25 px, median 110, 95th 433.

**Defects, and what `truth.jrdb` does:**
- 6 boxes with negative width, at the panorama seam (tressider-2019-04-26_2, cameras 4 and 6): dropped;
- 1,288 boxes run past the frame edge: 1,059 by float rounding alone (about 1e-13 px), 229 visibly (median 0.7 px, at most 32 px). 1,283 are clipped, and the 5 lying wholly past it dropped;
- one id on two people: `pedestrian:0` in tressider-2019-04-26_2, on 46 frames of cameras 0 and 2. Its boxes stay as person boxes with no track;
- 82 boxes (one track in hewlett-packard-intersection, camera 0) have no attributes, so they get no decisions.

**The three checks, the agent's look** (seed 0, all five cameras; pictures in `workspace/research/m8/look/`):
1. **Does an id stay on one person?** 8 tracks drawn at random, one crop per second: each stays on one person, including through doors and behind pillars. Far-off people (packard, gates-to-clark) are blobs whose identity can't be told by eye.
2. **Is an id shared across cameras?** Yes: 32,534 same-frame pairs at the seams between neighbouring cameras, and all 10 drawn show the same person in both.
3. **How are hidden people boxed?** Around the whole body, hidden parts included: a person behind a pillar's edge, seated people behind chairs boxed down to the floor, and fully hidden people boxed where they stand behind others. People seen through a glass wall are labelled too (huang-2).

**The user's check (2026-12-09), the same pictures: pass.** One or two boxes off in all of them:
- a track that keeps a box on a door the person walked through: these are flagged as hidden. jordan-hall camera 0, `pedestrian:95` is `fully_occluded` behind the door for frames 1327–1332, then `severely_occluded` while half through; `pedestrian:80` does the same at 908–909 and 990–993;
- one stray box far in the background of an occlusion frame.
Neither changes how the truth is used.

**What that does to scoring** (step 2): SAM3 and the student draw boxes around what shows, while JRDB draws the whole body, so a fixed IoU against JRDB's box would call a right lock on a half-hidden person lost. "On target" is therefore decided by which person JRDB's boxes say the system's box best matches, and frames are scored per occlusion level. A fully hidden target expects no box.

## 1c · Per sequence, and the split

From the labels ([survey.py](survey.py) `labels`; per camera in `survey_labels.json`). A **candidate target** is a track seen for at least 3 s in one camera that has a fully visible, hand-drawn box at least 60 px tall to point at.

- **2,397 candidate targets** over the five cameras, **730 on camera 0**.
- About 30 minutes of footage per camera: 27 sequences of 29–116 s.

Indoor or outdoor, by eye on the contact sheet (`survey_sheet.jpg`):
- **outdoor (10):** clark-center _0 and _1, clark-center-intersection, gates-to-clark, hewlett-packard-intersection, huang-lane, memorial-court, meyer-green, tressider-2019-03-16 _0 and _1;
- **indoor (17):** the rest.

Kept together, so a test never sees a place dev tuned on:
- packard-poster-session _0 to _2;
- tressider-2019-03-16 _0 and _1;
- svl-meeting-gates-2 _0 and _1;
- clark-center _0 and _1.

**How much the robot drives** ([survey.py](survey.py) `motion`, cameras 0 and 2, one frame pair per second): the median Farneback flow at half size. On its own it mixes two things: people walking close to one camera raise that camera alone (jordan-hall: 0.36 px on camera 0, 0.04 on camera 2). So a second counts as **driving** when the flow on *both* cameras is above 0.3 px, since only the robot's own motion moves every view at once. The lower of the two cameras' flows, over all 1,871 seconds, has two humps (most seconds under 0.1 px, a second hump at 0.4–2 px) with a valley at about 0.15–0.27 px; 0.3 sits at the valley's top. At 0.5 a sequence's share of driving seconds drops by up to 21 points (memorial-court 96% to 75%), but every sequence keeps its kind.

**The split** ([split.py](split.py), seed 0): a unit is a place, and a unit's kind is its share of driving seconds: **driving** (≥ 60%), **mixed** (5–60%), **standing** (< 5%). A third of the units of each kind go to dev, the rest to test. **clark-center-intersection is dropped** from both: it was filmed in the same courtyard on the same day as clark-center (test), noticed by the [2026-12-09 audit](../../audits/2026-12-09.md#triage-2026-12-09-the-agent-decisions-the-users-in-chat) after the ingest; a redraw with the place grouped would have moved the pilot's sequences into test. Its media stay in the store as `val`, unused. Step 2 also tags each target's own seconds driving or standing, which is finer than a sequence's kind.

| Sequence | Split | Kind (unit) | Driving | Outdoor | Seconds | Targets (cam 0) |
|---|---|---|---|---|---|---|
| memorial-court-2019-03-16_0 | dev | driving | 96% | yes | 73 | 62 (20) |
| meyer-green-2019-03-16_0 | dev | driving | 100% | yes | 31 | 23 (6) |
| clark-center-intersection-2019-02-28_0 | dropped | mixed | 29% | yes | 67 | 128 (41) |
| forbes-cafe-2019-01-22_0 | dev | mixed | 54% | no | 96 | 90 (16) |
| huang-2-2019-01-25_0 | dev | mixed | 39% | no | 58 | 40 (17) |
| stlc-111-2019-04-19_0 | dev | standing | 0% | no | 116 | 141 (90) |
| svl-meeting-gates-2-2019-04-08_0 | dev | standing | 0% | no | 58 | 11 (1) |
| svl-meeting-gates-2-2019-04-08_1 | dev | standing | 0% | no | 58 | 38 (11) |
| tressider-2019-03-16_0 | dev | standing | 0% | yes | 29 | 26 (8) |
| tressider-2019-03-16_1 | dev | standing | 0% | yes | 34 | 23 (4) |
| clark-center-2019-02-28_0 | test | driving | 49% | yes | 39 | 64 (19) |
| clark-center-2019-02-28_1 | test | driving | 88% | yes | 96 | 189 (41) |
| gates-to-clark-2019-02-28_1 | test | driving | 90% | yes | 48 | 41 (13) |
| huang-basement-2019-01-25_0 | test | driving | 70% | no | 77 | 73 (14) |
| cubberly-auditorium-2019-04-22_0 | test | mixed | 22% | no | 86 | 275 (66) |
| gates-159-group-meeting-2019-04-03_0 | test | mixed | 29% | no | 57 | 22 (6) |
| nvidia-aud-2019-04-18_0 | test | mixed | 24% | no | 67 | 74 (23) |
| packard-poster-session-2019-03-20_0 | test | mixed | 44% | no | 48 | 95 (33) |
| packard-poster-session-2019-03-20_1 | test | mixed | 4% | no | 57 | 93 (34) |
| packard-poster-session-2019-03-20_2 | test | mixed | 0% | no | 91 | 81 (26) |
| tressider-2019-04-26_2 | test | mixed | 26% | no | 96 | 240 (53) |
| bytes-cafe-2019-02-07_0 | test | standing | 0% | no | 115 | 44 (8) |
| gates-ai-lab-2019-02-08_0 | test | standing | 0% | no | 31 | 19 (7) |
| gates-basement-elevators-2019-01-17_1 | test | standing | 0% | no | 67 | 81 (21) |
| hewlett-packard-intersection-2019-01-24_0 | test | standing | 0% | yes | 115 | 104 (40) |
| huang-lane-2019-02-12_0 | test | standing | 0% | yes | 48 | 122 (30) |
| jordan-hall-2019-04-22_0 | test | standing | 4% | no | 101 | 198 (82) |

- dev: 9 sequences, 9.2 min, 454 targets (173 on camera 0), 4 outdoor, kinds {'driving': 2, 'mixed': 2, 'standing': 5}
- dropped: clark-center-intersection, 1.1 min, 128 targets (41 on camera 0)
- test: 17 sequences, 20.7 min, 1815 targets (516 on camera 0), 5 outdoor, kinds {'driving': 4, 'mixed': 7, 'standing': 6}

## In the store

[store.py](store.py) ingests each split per camera batch, samples every frame, and files the truth.

- **Media:** 135 videos (27 sequences × 5 cameras), `site=jrdb/<sequence>`, `camera=image_<n>`; dev as split `val`, test as `test`. Frame k of a video is JPG k: on three sequences, frames 0, 1, 500, 501 and 700 differ from their JPG by a mean of 0.3–1.4 grey levels, and from the neighbouring JPGs by 2.4–26.
- **Ingests and every-frame samples:**
  - cameras 0 and 2: dev `20261209-144353-core.ingest-be91` → `20261209-144404-core.sample-0876` (18,554 frames); test `20261209-144405-core.ingest-b245` → `20261209-144429-core.sample-1085` (37,232);
  - cameras 4, 6 and 8: dev `20261209-150813-core.ingest-6e61` → `20261209-150834-core.sample-965e` (27,831); test `20261209-150837-core.ingest-a413` → `20261209-150926-core.sample-c3a4` (55,848).
- **The truth, `20261209-150953-truth.jrdb-8b80`,** on the union of the four samples `20261209-150934-curate.union-5e8d` (139,465 frames): 1,089,467 boxes. 6 dropped with no width and 5 lying wholly past the edge; 1,283 clipped; the doubled id's 1,281 boxes left trackless; 82 boxes without attributes.

**Step 1 passes.** The truth scores identity: ids hold, are shared across cameras, and each box's visibility is filed beside it.
