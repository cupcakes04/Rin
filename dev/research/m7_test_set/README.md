# M7 step 2: LTD split by days, and a test set checked per track

**The question:** can a person check a real-footage test set, at a known cost per clip, and does it hold LTD's tiny people? **Pass, set before looking:** the 24 clips checked, minutes per frame known, the checked truth stored as a person's work and backed up, SAM3 and stock scored on it per season and part of day. **Fail:** the person can't decide on the tiniest people even with the clip (then the test gets a stated minimum size).

## 2a · The split and the ingest

[split.py](split.py) (`split`, `time`, `ingest`). The draw is [split.json](split.json): every clip's split, and the days of each.

- **Whole days, drawn at random within each month** (seed 0): 2 test days and 1 val day per month, the rest pool. September 2020 has one day, which goes to the pool. Every split spans both seasons.
- **LTD's labelled clips:** the 607 clips holding one of LTD's labelled frames (May 2020 on) leave pool and val, so LTD's labels give a second score on clips no student trained on. 577 of them become split `ltd_labelled`; the 30 on test days stay `test`. LTD ships 700 label files, but its training folders overlap.
- **Checked before the draw:** the clips on disk and `metadata.csv` match one to one, with the same start times.

| Split | Days | Clips |
|---|---|---|
| test | 16 | 807 |
| val | 8 | 384 |
| pool | 164 | 7,172 |
| ltd_labelled | (on pool and val days) | 577 |
| **all** | 188 | 8,940 |

Test days: 2020-05-26, 05-27, 06-09, 06-17, 07-09, 07-11, 08-21, 08-28; 2021-01-12, 01-24, 02-05, 02-25, 03-20, 03-26, 04-18, 04-30. Val days: 2020-05-15, 06-16, 07-08, 08-16; 2021-01-17, 02-04, 03-09, 04-23.

**Ingest** (2026-12-06, 39 min in all): `test` `20261206-073305-core.ingest-9f26`, `val` `20261206-073641-core.ingest-31e6`, `ltd_labelled` `20261206-073824-core.ingest-c45f`, `pool` `20261206-074049-core.ingest-4712`. 30.8 M frames.

- **Cost:** counting a clip's frames (ingest decodes each) takes 0.29 s per clip, about 44 min for all 8,940 by the 50-clip timing, 39 min as run. A one-off background job, so the parked "ingest decodes every frame" row does not fire.
- **59 clips are cut short** (under 2,975 frames, under 119 s; the shortest 71 frames): 6 test, 5 val, 43 pool, 5 `ltd_labelled`. They stay in their splits; 2b draws its test clips from full-length clips only, so each gives its 12 test frames.

## 2b · Tracks to check

[tracks.py](tracks.py) (`cpu`, `gpu`, `track`); the tracker is the new `boxmot.track` servant (ByteTrack; why, and its settings, below).

- **The clips** ([test_clips.json](test_clips.json), seed 0): one full-length test clip per month and part of day (day 09–17, night 21–06, twilight the rest, by the clip's start hour, as in the probe), 24 in all, on 14 of the 16 test days.
- **Frame sets:** the clips at 5 fps, `20261206-081926-research.m7_test_clips-8b18` (14,424 frames, 601 per clip); the test frames, every 50th of those (one every 10 s, 0 to 120 s), `20261206-081926-research.m7_test_frames-6835` (312 frames, 13 per clip).
- **Why ByteTrack** (the user and the agent, 2026-12-06, from the vendored BoxMOT at `8351f5c7`):
  - **Its one idea fits SAM3's weak spot.** It matches confident boxes first, then uses low-score boxes to keep existing tracks alive, so a person whose score dips below the gate for a few frames stays one track.
  - **No appearance model is possible here.** ReID weights are trained on colour crops of people; these are 8×20 px thermal blobs. That removes what makes the trackers above it in BoxMOT's table win (OccluBoost, BoostTrack, StrongSort); OccluBoost without ReID is ByteTrack's second pass plus MOT17-tuned extras (tentative confirmation, a 73 px² box-area floor, shrink-gated motion damping) that can drop tiny people.
  - **OC-SORT's gain is erratic motion** (SportsMOT 76.3 vs ByteTrack 67.9 HOTA); on walking pedestrians (MOT17) ByteTrack leads, 67.7 vs 66.4, and people on a quay walk straight.
  - **Not SAM3's own video tracking:** at most 16 objects per session, VRAM per object, and every frame up front.
- **Settings** (BoxMOT's names): `min_conf` 0.1, SAM3's floor, so the second pass sees every box; `track_thresh` 0.5, the training gate (D-39), not the default 0.6; `max_lost_frames` 30 (6 s at 5 fps, the default); IoU association; no camera-motion compensation (a fixed camera).
- **ByteTrack's behaviour, checked on toy input before the run:** a frame with no boxes gives no rows (no predicted phantom boxes); a new track's first box gets no id (a track is confirmed on its second hit); a low-score box during a short dropout is not re-attached, and the track resumes with the same id on the next confident box. So some boxes ≥ 0.5 stay untracked; at the check, each one on a test frame gets its own answer.
- **Runs:** SAM3 "person" (floor 0.1, no masks) `20261206-081935-sam3.concept-1022`: 645,655 boxes on 14,424 frames, 0.17 s per frame (40 min), peak 5.6 GiB. ByteTrack `20261206-090239-boxmot.track-b958`: 562 tracks, 10 s on CPU.

**What the tracks hold** (boxes ≥ 0.5, the training gate):

| | Tracks | Median length | Under 5 boxes | Moving under 3 px | Median height |
|---|---|---|---|---|---|
| With a box on a test frame | 319 | 91 boxes (18 s) | 3 | 15 | 25 px |
| Without | 243 | 23 boxes | 29 | 77 | 17 px |

- **On the 312 test frames:** 658 boxes ≥ 0.5 on 167 frames (145 frames have none); 37 of them in no track. A check per track needs 319 + 37 = 356 answers against 658 per box: about half, not the large saving the hard-hat recheck gave (56 sheets against 616 tiles).
- **The look** (the agent, prototype sheets from [sheets.py](sheets.py), `workspace/research/m7_test_set/sheets/`):
  - **The paths are good context.** On the busiest clip (2021-01-24 16:33, 72 tracks) walkers draw long clean diagonals; a box that walks is plainly a person.
  - **Identity can't be checked on distant people.** The longest tracks are far-off people about 6×16 px in a group; at 6× their crops are blobs, and nobody can say it is the same one throughout.
  - **Swaps happen, and for this concept most don't matter.** Several tracks jump straight across the frame from one person to another. For a person test set, a box moving from one person to another is still a person.
  - **What does matter can't be answered once per track.** A seated group on a summer evening (2020-06-17 18:06, track 222): the track starts on a walker, moves to a seated person, and from 87 s its box spans two people. Those frames' boxes are wrong, and a single yes/no per track misses that.

**So for a presence concept the track is context, not the unit of checking.** One answer per track pays for a modifier (a hat belongs to one person, so a whole track shares the answer), not for presence, where each box can be right or wrong on its own. 2c, agreed, follows from this: [2c](#2c--the-check).

## 2c · The check

Per frame with tracks as context (the user, 2026-12-06). [check.py](check.py) `view` builds it, `file` files it with the effort.

- **The rules the person checked by** (the user, 2026-12-06), from SAM3's boxes ≥ 0.5 (D-33):
  - delete or fix wrong boxes, draw missed people;
  - a distant group whose members can't be told apart is one `crowd` box (an ignore region, D-34), with a `person` box kept on anyone inside it who can be;
  - **a box is about this frame:** the clip says what a blob is (a blob that walks off as a person is a `person`), not where someone will be; a person fully hidden on this frame gets no box, a partly hidden one is boxed where visible.
- **Order:** `20261206-121350-research.m7_check_order-b12b`, the 312 test frames ranked clip by clip. The day, twilight and night clips are drawn first (seed 0) and the other 21 follow, each in time order. The effort is measured on the first 39 frames.
- **The view** `m7_test_check` (FiftyOne, grouped: slice `frame`, the still you draw on, and slice `clip`, ±2 s at 25 fps; the clips take 27 MB in `store/clips/`):

| Layer | What | Count |
|---|---|---|
| `checked` (drawn) | SAM3's boxes above 0.5, to start from (D-33) | 652 |
| `hints_sam3_1022_0_3_to_0_5` | SAM3's boxes from 0.3 to 0.5 | 1,110 |
| `lines_paths` | a track's path (the feet) over ±5 s | 1,558 |
| `marks_track` (tag `track_hint`) | a track box below 0.5, or a gap in a track across the frame | 426 (14 gaps), 140 frames |
| `marks_suspects` (tag `flagged`) | `human.suspects`: the same spot, near-duplicates | 6 |

**The AI pre-check's notes, not yet confirmed by a person** (Gemini on ranks 0–38; [the trial](../../notes/ideas/review_by_exception.md#first-trial-an-ai-pre-check-of-m7s-test-frames-2026-12-06)):
- **Static things SAM3 and the tracker fire on:** a mast edge (x ≈ 0.50, y ≈ 0.36–0.43; once at 0.64), rigging cables at night (`20200527/clip_2_0051`), a bollard (x ≈ 0.44), a bright spot on a building (x ≈ 0.17, y ≈ 0.28).
- **Real people in the 0.3–0.5 band:** walkers passing the mast edge and tiny distant walkers.

**Crowds over the far band (the user's review of ranks 0–38, read before tagging; the snapshot is `workspace/research/m7_test_set/review_2026-12-06_before_tagging.json`):**
- **What the user did:** kept Gemini's person boxes and drew one `crowd` box on 21 of the 26 frames with people. Each covers 0.1–3.2 % of the frame, in the far band at y ≈ 0.27–0.30, where people are blobs about 0.03–0.05 of the frame high.
- **What filing would have deleted:** 16 of Gemini's person boxes sit at least half inside those crowd boxes, and D-34 then removed them.
- **What the tracks say about those 16:**
  - 6 sit on tracks of 18–82 s (track 77 moves 0.14 of the frame's width), so these are people who can be told apart;
  - 2 sit on tracks of 2–4 s;
  - 8 are in no track at all, and SAM3 scored them 0.31–0.48, so the crowd box is the honest call for these.
- **Done:** D-34 changed (the user, 2026-12-06): person boxes inside a crowd are kept at filing, so the 16 stay as the user left them.

**The person's review of ranks 0–38 (D-55), filed** as `20261206-153520-human.annotate-a627`. That's 146 boxes on 39 frames; the 16 person boxes inside crowds are kept (D-34).

| Clip | Frames | Min per frame* | SAM3 start (> 0.5) | Kept | Deleted or moved | Added or moved | Crowd |
|---|---|---|---|---|---|---|---|
| `20210320/clip_36_1615` (day) | 13 | 0.12 | 67 | 64 | 3 | 19 | 12 |
| `20210320/clip_40_1807` (twilight) | 13 | 0.60 | 31 | 28 | 3 | 14 | 9 |
| `20200527/clip_2_0051` (night) | 13 | none | 0 | 0 | 0 | 0 | 0 |

\* The median gap between the last change on each frame and on the one before. A frame the person looked at but didn't change has no time, so the night clip has none. This counts the person's time on top of Gemini's work, not the time to check from scratch.

- **Against Gemini's work, not SAM3's start:** the person kept all 123 of Gemini's person boxes unchanged and added 2 people (ranks 22 and 23) and 21 crowd boxes.
- **The judges against this check** (`judge.py score`). Candidates are SAM3's boxes: S above 0.5, H from 0.3 to 0.5, T track marks.

| Judge | Real people: yes / no / unsure | Not people: no / yes / unsure | People no candidate covered (2): found | Boxes it added that are nobody |
|---|---|---|---|---|
| Gemini | 122 / 1 / 0 | 46 / 0 / 0 | 0 | 0 |
| Sonnet | 99 / 9 / 15 | 35 / 6 / 5 | 2 | 3 |

- **What the table shows:** the truth is almost exactly Gemini's answers, so Gemini's score measures how much the person agreed with it, not how often it was right ([the trial](../../notes/ideas/review_by_exception.md#first-trial-an-ai-pre-check-of-m7s-test-frames-2026-12-06)). Sonnet's misses are disagreements with Gemini that the person didn't overturn; who is right is open until the person takes a blind look at them.
- **The blind look** ([dispute.py](dispute.py), run `20261206-154039-research.m7_dispute-e76c`, view `m7_test_dispute`): 35 disputed boxes (the check says person and Sonnet said no on 9 and was unsure on 15; the check says no one and Sonnet said yes on 7 and was unsure on 4) plus 10 agreed controls, on 23 frames. Every box starts as `unanswered`; the view shows the clip and the track paths, not the check, SAM3's scores or the judges.
- **Result of the blind look** (all 45 boxes answered; answers in `workspace/research/m7_test_set/dispute_answers.json`):

| Disputed group | Boxes | Blind answer: person / not_person / crowd |
|---|---|---|
| check person, Sonnet no | 9 | 5 / 2 / 2 |
| check person, Sonnet unsure | 15 | 2 / 0 / 13 |
| check no one, Sonnet yes | 7 | 3 / 3 / 1 |
| check no one, Sonnet unsure | 4 | 0 / 0 / 4 |
| controls, agreed person | 5 | 5 / 0 / 0 |
| controls, agreed no one | 5 | 0 / 4 / 1 |

  - **The person is consistent:** on the controls, 9 of 10 answers match.
  - **The filed check holds on only 10 of the 35 disputed boxes.** On the other 25, the person seen blind sides against it: 20 are `crowd`, 3 are people it missed and 2 are no one.
  - **Anchoring on Gemini's work is real.** It shows up mostly as individual boxes kept on far people who can't be told apart.
  - **Where the two judges disagreed, counting clear answers only:** Gemini (the filed check) was right 10 times and wrong 5, Sonnet right 5 and wrong 8.
  - **On the 20 crowds:** Gemini committed to an individual every time, while Sonnet was unsure on 17.
  - **Sonnet's `unsure`:** 17 of its 19 unsure boxes are `crowd` seen blind, so its doubt is a good signal.

**Ranks 0–38 refiled with the blind answers** ([apply_blind.py](apply_blind.py)): `20261206-161654-human.annotate-8a62`. The 45 answers kept 12 person boxes, added 3, removed 17 and added 21 crowd boxes.

**Ranks 39–311, Sonnet as a router (D-55):**
- **The inputs:** judge.py's, rendered for 273 frames in 3.6 min: 1,709 candidates (554 S, 1,023 H, 132 T); 82 frames have none.
- **The judges:** 30 Sonnet subagents of up to about 70 candidates each, writing `workspace/research/m7_test_set/judge/sonnet_<first>-<last>.json`.
  - **What went wrong:** the first 10 often judged from boxes.png alone, without reading frame.png, motion.png or crops.png.
  - **The fix:** each was sent back to read what it skipped, and the later prompts require every image. The redos changed answers.
  - **Motion traces:** several "missed people" were only a walker's position 1 s earlier or later in motion.png, and were dropped once frame.png was read.
- **Routed** ([route.py](route.py)):

| What | Boxes |
|---|---|
| SAM3 boxes above 0.5 that Sonnet called a person, kept as `person` | 504 |
| SAM3 boxes above 0.5 that Sonnet doubted, now `unanswered` | 49 |
| Hints and track marks Sonnet called a person, crowd, badly placed or unsure, added as `unanswered` | 790 |
| People Sonnet says no candidate covers, added as `unanswered` | 125 |
| A SAM3 box the person had already deleted (rank 39, first pass), left deleted | 1 |

  That makes 964 `unanswered` boxes on 213 frames, tagged `check`: a median of 3 per frame and up to 19. Only 31 of them overlap another box at IoU ≥ 0.5.
- **The person's pass over ranks 39–150:**
  - Faced with groups of routed boxes, the person drew one `crowd` box over the group instead of setting each box (238 covered, removed at filing by [settle.py](settle.py)).
  - The done tags on 39–150 were set by the agent at the user's request (the user had checked the frames; FiftyOne has no quick way to tag 100+ frames). The filing records this.
  - Edit times are saved before tagging, in `review_2026-12-06_39-150_before_tagging.json`.
- **Night:** only 3 of the first 12 clips are night clips. The user's view is that this matters less than it looks: in thermal, people are the bright shapes.

**Ranks 151–311:**
- **151–176** were checked in FiftyOne, and the agent tagged them `done` at the user's request (edit times saved first: `review_2026-12-07_151-176_before_tagging.json`).
- **155 and 177–311** were checked in the quick check page ([quick.py](quick.py), D-16). Answers and times are in `workspace/research/m7_test_set/quick/answers.json`.
- **The user's report:** about 16 min for the pass, and "quality also much higher". Saved changes span 25 min of clock time.
- **Approval mix-up:** the user moved on with D, which then didn't approve. So the agent approved frames with nothing left open on the user's word, each marked as such (a copy from before: `answers_before_retro_approval_2026-12-07.json`). On 28 frames the user had moved past 95 open boxes; those were sent back first. In the end, per `answers.json`, **127 of the 136 frames carry the agent's approval** (stamped in two batches, 102 and 25) and 9 the user's own. The filing's note says "135 of 136", which is wrong; the counts here are from the answers (audit 2026-12-07 §2.6). Either way every frame's boxes are the user's. D now approves a frame that has no open box.

**Filed: all 312 frames, `20261207-004943-human.annotate-3c62`** (24 clips; backed up in `workspace/backups/rin_human_runs_20261207-004949.tar.gz`). This supersedes the 0–150 filing `20261206-180222-human.annotate-c27b`, which 2d's first spread used.
- **What it holds:** 737 `person` boxes on 199 frames, and 284 `crowd` boxes on 182 frames. 86 person boxes sit inside a crowd box and are kept (D-34).
- **Pace per clip** (`check.py file`, the median gap between frames finished in turn):
  - **FiftyOne, ranks 0–176:** 0.12–0.71 min per frame on clips with people.
  - **The quick page, ranks 177–311:** 0.04–0.36 min per frame on its 11 whole clips, a median of 0.12. The clip that straddles both tools (2020-06-17 18:06, a busy summer evening) took 0.54.
  - **What a page frame's time is:** the user's last saved change to it. A frame left as it was has no time of its own.
- **What changed against SAM3's start** (boxes above 0.5, matched at IoU 0.5), over all 24 clips: 652 start boxes, 594 kept, 58 deleted or moved, 143 added or moved.

## 2d · SAM3 and stock on the checked frames (M7 step 3a)

[score.py](score.py), on all 312 checked frames (`20261207-004943-human.annotate-3c62`, 24 clips, 737 people; crowds are ignore regions), exported as `20261207-021039-export.coco-69be`. SAM3 is 2b's run (`sam3.concept-1022`, floor 0.1). Stock yolo26s, person only: `imgsz` 640 and 1280. All results: `workspace/research/m7_test_set/score_3a.json`; the first pass on ranks 0–150 is in `score_3a_ranks0-150.json`.

**AP50 by group** (season and part of day by the clip's start, as in 2b):

| Group | Clips | Frames | People | SAM3 | Stock @ 640 | Stock @ 1280 |
|---|---|---|---|---|---|---|
| all | 24 | 312 | 737 | 0.906 | 0.608 | 0.391 |
| summer 2020 | 12 | 156 | 341 | 0.911 | 0.576 | 0.385 |
| winter 2021 | 12 | 156 | 396 | 0.904 | 0.647 | 0.402 |
| day | 8 | 104 | 345 | 0.903 | 0.646 | 0.424 |
| twilight | 8 | 104 | 325 | 0.931 | 0.624 | 0.419 |
| night | 8 | 104 | 67 | 0.814 | 0.358 | 0.146 |

No model puts a box ≥ 0.5 on any of the 82 frames with no person and no crowd.

**The spread** (1,000 resamples of the 24 clips with replacement, seed 0, the same draw for every model, so differences are paired; 95% intervals):

| | AP50, 24 clips | 12 clips (ranks 0–150) |
|---|---|---|
| SAM3 | [0.869, 0.931] | [0.873, 0.951] |
| stock @ 640 | [0.513, 0.673] | [0.549, 0.741] |
| stock @ 1280 | [0.259, 0.500] | [0.264, 0.573] |
| SAM3 − stock @ 640 | [+0.243, +0.372], above 0 in every resample | [+0.189, +0.354] |
| stock @ 640 − stock @ 1280 | [+0.147, +0.300], above 0 in every resample | [+0.134, +0.353] |

**What it shows:**
- **SAM3's 0.91 is not an independent score.** The check started from SAM3's boxes ≥ 0.5 (D-33), and the boxes the person kept are SAM3's own boxes, which is why its mAP50-95 (0.894) almost equals its AP50. It measures how much the person changed, an upper bound on SAM3. Stock's score is independent of it.
- **Stock agrees with the probe:** 0.608 here, against 0.48–0.68 on LTD's own labels. It is lower in summer than in winter (the probe's drift), and weakest at night (0.36). The teacher's lead is +0.24 to +0.37 on every resample.
- **Night is where SAM3 is weakest too** (0.81), on few people (67 in 104 frames).
- **Upscaling hurts stock on 384-wide frames** (1280 below 640 on every resample), as in the probe. Step 4 checks `imgsz` before the curve.
- **The full set narrows the spread:** a mid-range model's interval goes from about 0.19 wide to 0.16. That still separates the teacher from stock and a student from stock. Past selection gaps were +0.02 to +0.10 (D-49), and the paired gap between two students will be tighter than these intervals; how much tighter is unknown until there are students.

## 2e · The recheck: the same 30 frames checked again (M7 close, 2026-12-08)

[recheck.py](recheck.py). 30 of the 312 frames, all with a person (10 day, 10 twilight, 10 night; seed 0, at most 3 per clip), frame set `20261208-002834-research.m7_blind-a9d4`. The user checked them again in `rin.check` from SAM3's boxes ≥ 0.5, each open, with the ±2 s clip; no judge, no flags. Filed as `human.annotate` (in `recheck.json`), compared with the first filing at IoU 0.5. A blind redraw was tried first and dropped: drawing blind misses about a tenth ([m3_pilot](../m3_pilot/README.md)), so it is no yardstick.

| People | Count |
|---|---|
| In both checks | 67 |
| Only in the first | 35, of which **31 sit inside a crowd box of the recheck** |
| Only in the recheck | 3, of which 1 inside a crowd box of the first |
| Crowd boxes, first / recheck | 42 / 41 |

- **Clear people hold:** away from crowds the two checks differ on 6 people against 67 agreed.
- **The crowd edge doesn't:** 31 people the first check kept as people inside a crowd (D-34) went into the crowd the second time. 11 of them are SAM3 boxes the recheck's crowd box answered on its own (an open box inside a crowd is settled by it); the first check had started them as `person` (D-55's confirmed boxes). The other 20 the person drew the first time, partly from the judge's "missed person" hints; this time they drew only the crowd.

**What it does to scores** (AP50 on the 30 frames, against the first check and the recheck):

| Model | First | Recheck | Shift |
|---|---|---|---|
| SAM3 | 0.877 | 0.930 | +0.053 |
| stock@640 | 0.575 | 0.704 | +0.129 |
| random in turns 25 (3 seeds, per-day curve) | 0.803 | 0.888 | +0.045 to +0.134 |
| people in turns 25 | 0.821 | 0.925 | +0.068 to +0.136 |
| random in turns 500 | 0.914 | 0.972 | +0.053 to +0.062 |
| people in turns 500 | 0.925 | 0.983 | +0.045 to +0.068 |

**Verdict:**
- **Absolute scores rest on where the crowd edge falls.** Against the recheck, every model scores 0.05–0.13 higher on these frames, because far blobs the first check asked models to find are ignore regions there. That is bigger than people-vs-random's small-budget gap.
- **The comparisons hold.** People in turns stays ahead of random at 25 (+0.018 first, +0.037 recheck) and level at 500 (+0.011 both), and every student stays well above stock under both checks.
- **The crowd edge is a definition, and it should be set by rule, not by the check's starting state.** Where a check starts boxes as `person`, the people inside a crowd stay; where it starts them open, a crowd box settles them.
- **For the next check's labelling talk (the agent's suggestion; the rule itself is agreed before each check, D-16):**
  - a person is anyone you can follow on their own over the ±2 s clip, however far; the rest of a group is one crowd box, and inside it `1` on each blob you can follow;
  - every starting box open, the judge's confirmed ones included (one key each: 504 on this test set);
  - every result scored twice: everyone, and with people shorter than the far band as ignore regions (`export.coco(min_height_px=...)`, the floor set from the footage first; here the far band is about 9–14 px tall). M7's write-up reports both.
