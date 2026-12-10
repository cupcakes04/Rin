# Review by exception: a person checks only what the teacher is unsure of

**Status:** raw, with a first measurement (the user, 2026-11-26, during M3).

## The idea

Checking every teacher label by hand doesn't scale. Many frames are easy (a few people standing apart, clear boxes) and a teacher gets them right; a person's time is worth most on the hard ones (crowds, people half hidden, objects that look like people). Route each frame: trust the teacher where it has *earned* trust, send the rest to a person.

```mermaid
flowchart LR
    T["Teacher labels<br/>(SAM3)"] --> R{"Frame looks<br/>easy?"}
    R -->|"yes: trusted, by a measured rule"| A["Accepted as is"]
    R -->|"no"| P["A person checks"]
    P --> C["Checked labels"]
    C -.->|"how often were 'easy' frames<br/>right? keeps the rule honest"| R
```

## How to make it measurable

"Easy" must be a rule learned from checked frames, never a guess:
- **The data:** M3 step 4 (D-33) gives, for each of the 300 test frames, SAM3's boxes and the person's corrected boxes. Comparing them counts the edits a frame needed (boxes deleted, added, moved).
- **The candidate signals,** per frame: number of boxes above the gate; boxes in the uncertain band (0.3–0.5); how much boxes overlap (crowding); the smallest box; whether the frame looks like the rest of its camera.
- **The test:** which rule keeps "frames trusted without a check" almost always edit-free, and how many frames it spares. One trap is already visible in the pilot: frame 1680 has nobody on it, yet SAM3 put 4 boxes above 0.5 there ([m3_pilot](../../research/m3_pilot/README.md)), so "empty" is not automatically easy.
- **Keeping it honest:** a random share of "trusted" frames still goes to a person, so the error rate of trusted frames is always measured, never assumed.

## A cheap AI reviewer in the gap (the user's thought)

Between "trusted" and "a person checks" there may be a middle lane: a small vision-language model that runs at the edge (about 8B, e.g. Gemma 4) looks at the frames or boxes the rule doesn't trust and answers narrow questions, e.g. "is this crop a person?" for each uncertain box, or "is anyone in this frame not boxed?". It would clear the obvious cases (a coat on a bench, a duplicate box) and leave the person only what it can't settle. Same rule as everywhere: its answers are measured against checked frames before they're trusted, and its cost per frame against a person's seconds per box (the pilot: about 7 s per box drawn from scratch). The VLM work for actions ([vlm_window_actions.md](vlm_window_actions.md)) already runs such models locally. Large models behind an API (Gemini, Claude) set the ceiling: if a large model can't judge a box, an 8B model won't. They are also usable wherever footage may leave the machine, as the user leans to for on-the-spot use (D-59), at a cost per frame and a network.

## One level up: per task, not per frame (the user, 2026-11-27)

The same routing applies to whole tasks. How hard a task is matters less than **how reliable the teacher is on it**, and that is cheap to measure: a small blind check (the M3 pilot: 20 frames, 22 minutes) gives the teacher's precision and recall. Where both are high (cars, traffic lights, clearly visible people) the loop can run with no person except on the test set. Where they aren't (dense crowds, fine actions), a person stays in the loop, the hard part becomes an ignore region (D-34 is this, inside one task), or the task is out of scope. Rin would then offer two workflows, and the boundary between them is a measurement, not a judgement of the task.

```mermaid
flowchart LR
    T["New task or scene"] --> P["Small blind check<br/>(~20 frames)"]
    P -->|"teacher reliable"| A["Automatic loop<br/>(a person checks only the test set)"]
    P -->|"teacher unreliable"| H["Person in the loop,<br/>ignore regions,<br/>or out of scope"]
```

What the boundary is in numbers is open; M5 gives the first point on it: whether a student trained on SAM3's unchecked labels at this gym's measured reliability (precision 0.93 at its gate, [m4_training_labels](../../research/m4_training_labels/README.md)) learns well enough.

## First measurement (M3, 300 test frames)

From SAM3's detector boxes above 0.5 to the checked test set ([m3_checked_test_set](../../research/m3_checked_test_set/README.md)), with frames flagged by `human.suspects` (a box on the same spot on at least half of a camera's frames that day, or a near-duplicate):
- **"Trust frames with 20 boxes or fewer"** would have spared 215 frames, 94 of them needing a change: sparse frames are where SAM3 boxes bags and coats.
- **"Trust frames with 20 boxes or fewer and no flag"** would have spared 116 frames, 2 of them needing a change. 139 of the 152 flagged frames needed one.

Optimistic: the flag thresholds were picked on these same frames. The next check of new footage tests the rule honestly. An earlier try on a check without flags counted only the errors the person noticed (audit [2026-11-26-m3](../../audits/2026-11-26-m3.md) §1.1): a rule learned from a person's edits is only as good as the check behind them.

## Where it may not apply

- **The test set:** every test frame is checked (D-13, D-30). Letting the teacher decide which test frames skip the check measures agreement with the teacher.
- **Training labels in the holy grail** are the teacher's, unchecked (D-39); this idea would add checking there, not remove it. It pays when unchecked labels turn out to hurt the student (M5 shows whether they do).

## When to pick it up

After M3 step 4 (the data exists), as an analysis; as a feature, when labelling footage beyond the test set by hand becomes the bottleneck (the loop milestone).

## Check by group, not by box (the user, 2026-12-02, after M6 step 4c's groups)

Grouping the teacher's boxes by their own look (k-means on per-box DINOv3 vectors) put SAM3's Transporter false alarms into groups of their own: 2 of 25 groups were 93–96% errors, the parked yellow forklift cut off at a frame's edge ([m6_curve](../../research/m6_curve/README.md#before-training-what-the-box-groups-hold)). A teacher's systematic mistake looks alike every time, so it clusters. That makes a group, not a box, the unit a person checks: show a few boxes from each group, and one "no, that's not it" rejects hundreds of boxes at once. The groups also tell a variety-seeking selection where not to look. **Not measured yet:** how many groups hold errors that a few samples would miss, and whether the errors still form their own groups on real footage, where mistakes vary more. **Trigger fired (M6 step 4d, 2026-12-03):** on a pool thinned to 1% Transporter frames, only 33–40% of the boxes selection trained on were real, and it lost 0.18–0.34 AP50 against the full pool ([m6_curve](../../research/m6_curve/README.md#4d-the-rarity-arm)). **Measured in M6 step 4e (2026-12-03, passes; [m6_curve](../../research/m6_curve/README.md#4e-review-by-group-at-1)):** on each 1% pool, 25 groups with 5 boxes shown from each (125 boxes, the person simulated by the dataset's boxes) removed 99% of SAM3's wrong boxes (2,102 of 2,120 over 3 seeds) and lost 1–5% of the real ones. Students on the reviewed boxes won back +0.190 of 4d's −0.273 at N = 100; two of three seeds matched the full pool. **A cheaper rule came first (found after the M6 audit, 2026-12-04):** those errors stood still, and `human.suspects`' same-spot rule on SAM3's Transporter frames flags 93% of them and no real box, with no person and no GPU. On the full pool it also flags 1% of the real boxes (74 of 7,726, where a real Transporter paused), so its flags are suspects a person glances at, one per spot, not drops. So cheap checks go first (same spot, then a person), and grouping is for what they leave: errors that move. **Still open:** whether grouping catches moving errors, a real person's time and mistakes, and whether a teacher's errors group this cleanly on real footage (here they were one look-alike, the parked forklift).

## Check by track, not by frame (the user, 2026-12-04, after the hard-hat recheck)

**The idea:** for a modifier (hard hat, vest), a person answers once per tracked person, from a short clip or a sheet of their crops, and the answer labels every frame of the track. The M6 hard-hat recheck did this by hand: 56 sheets, one per worker, against 616 lone tiles in the first check. The lone tiles missed 34 of 255 hatted people's boxes (13%); one answer per worker fixed all of them ([m6_hat_test](../../research/m6_hat_test/README.md)). A worker seen many times makes the answer easy, where one small tile doesn't.

**Agent's view: worth it, with three limits.**
- **A hidden modifier still gets the track's label.** A hat seen from behind or under a shelf is labelled "hat" on that frame. For a test set that is right: the person wears one. For training it teaches the student to call a person whose hat it can't see "hat". So training keeps the track's label only on frames where the teacher also sees the modifier (SAM3's hat box), and makes the rest ignore regions or drops them. That uses the teacher for visibility only; the person's answer stays the label.
- **Identity switches are the real risk, more than track quality.** In a crowd, a tracker that swaps two people puts one answer on both. Smart Spaces gives true track ids; real footage needs a tracker (`sam3_engine` ships SAM3's video tracking, `boxmot` is vendored). A sheet shows all of a track's crops at once, so a swap shows as two different people, and the person can mark it.
- **A modifier can change inside a track** on real footage (a hat taken off). Rare in short clips; an answer "changes" splits the track, or marks it unsure.

**Measured for presence (M7 2b):** on LTD people, tracks are context, not the unit: identity can't be told on distant people, a swap between two people doesn't change a presence label, and a box can go wrong part-way through a track ([m7_test_set, 2b](../../research/m7_test_set/README.md#2b--tracks-to-check)). One answer per track stays the idea for modifiers.

**Where it fits:** it is the "identity/tracks" row of the capability map (direction talk, before M7), and it lets a person check many frames in few answers, whether by group (above) or by track. Not planned; picked up when a modifier is labelled on real footage.

## The working method: teacher, judge, person (D-55, from M7's test set)

This is the way a check runs now. The rule is D-55; this section only shows the flow. The M7 scripts that run it are [check.py](../../research/m7_test_set/check.py), [judge.py](../../research/m7_test_set/judge.py), [route.py](../../research/m7_test_set/route.py) and [dispute.py](../../research/m7_test_set/dispute.py).

```mermaid
flowchart LR
    T["Teacher (SAM3)<br/>boxes above the gate start the view;<br/>0.3-0.5 hints and track marks are candidates"] --> J["Judge (Sonnet subagents)<br/>answers every candidate into a file,<br/>from frame, motion and crops"]
    J -->|confirms| P["starts as person"]
    J -->|doubts, or a hint it calls a person,<br/>or someone missed| U["unanswered:<br/>no default, the judge hidden"]
    P & U --> H["Person decides every frame<br/>(tags done)"]
    H --> F["Filed truth<br/>(assisted_by names the judge)"]
    F -.->|"blind second look where<br/>two judges disagree"| D["measures anchoring"]
```

- **Each part's role:** the teacher is the workhorse that proposes. The judge routes the person's attention and never answers in the view. The person decides.
- **Where the judge stands:** Sonnet is a large model. The edge tier (an ~8B VLM, the original idea above) is the target, and it gets measured against this truth.
- **Not yet part of Rin:** the scripts are M7 research code. They become a Rin step once a second checked set needs them ([parked debt](../milestones/README.md#parked-debt)).

## The training pool: a judge ladder taught by the checked set (the user, 2026-12-07)

**The idea:** a test set's check does more than score students. It writes down what the concept means on this footage: a group that can't be told apart is one crowd box; a box is about its own frame; a fully hidden person gets no box. So that definition can teach a ladder of judges for the training pool, which no person checks:
1. a person defines it on a few hundred frames;
2. a strong judge (Sonnet) learns it from the person's decisions and routes the pool's doubtful boxes to a person;
3. a local VLM (Qwen3-VL or Gemma 4, both taking video and text, on the 16 GB card) applies it to the whole pool.

D-55 keeps the person deciding every test frame; this is about training labels, where nobody can.

```mermaid
flowchart LR
    P["person: the definition,<br/>~300 checked frames"] --> S["strong judge (Sonnet):<br/>thousands of boxes"] --> V["local VLM:<br/>the whole pool"] --> L["judged training labels"]
    P -. "scores every judge<br/>before it is trusted" .-> S & V
```

**The agent's view:**
- **Right direction.** The teacher's errors are the hard part (D-49), and M7's 312 checked frames are already the measuring stick: a person's answer per box, the blind look, Sonnet's answers.
- **Definition versus operating point.** "Ambitious or precise" (more false alarms for fewer misses) is mostly the confidence threshold at use time, set per scenario, with no relabelling. What has to live in the labels is the definition (is a far blob a person or a crowd to ignore).
- **Doubts:**
  - Small VLMs on 8–20 px thermal people may judge worse than Sonnet, which itself only got crowds right as "unsure". **The answer is a tubelet** (the user): the box as a short clip, so the judge sees motion, the strongest cue in thermal (a blob that walks is a person). The camera is fixed, so a fixed window around the box, padded for a walker, over ±2 s, enlarged, is a tubelet without a tracker. That matters because the pool at 0.2 fps has no tracks, and tracks at 1 fps break (step 3). Video tokens cost more than an image, so the judge takes the doubtful boxes (D-55's routing), not every box.
  - At round-1 budgets (500 frames, about 2,000 boxes) Sonnet plus a person's spot checks is cheap. A local VLM pays when the pool is huge or never ends (S2, live).
  - Whether cleaner labels help on a busy concept is unmeasured: M6 showed it at rarity. **On LTD the headroom is small** (audit 2026-12-07 §3.2): the 500-frame students on raw labels score 0.91 AP50 and raise 0.8 judged false alarms per idle hour (random, [m7_students](../../research/m7_students/README.md#verdict)). A ladder proves itself where raw labels hurt: a rare concept (M6), a modifier like a vest, or footage where SAM3 errs more.
  - **Sonnet routes; it doesn't label.** On M7's blind look its confident answers on disputed boxes were right 5 times and wrong 8; its "unsure" was the signal (17 of 19 were crowds). So on the pool it sends doubtful boxes to a person, and its yes/no answers are not training labels until a check says otherwise.
  - **Cost of a local judge on tubelets:** v1 measured Qwen3-VL-8B FP8 at 4.46 s per clip of up to 10 s on this GPU (`dev/rin_v1/docs/notes/services/qwen/qwen_install.md`); 20,000 pool boxes would be about 25 GPU hours before cutting the clips. Judging only routed boxes cuts that, but routing on the pool needs its own judge first.

**How to make it measurable** (after M7 step 4):
1. **A calibration set, not the test set** (audit 2026-12-07 §3.2, D-13): a person checks a few hundred frames from pool or val days. Judges are prompted and tuned on it; the 312 test frames only score the students at the end, so no definition tuned on them leaks into training.
2. Score Sonnet and one local VLM (e.g. Qwen3-VL 8B) as box judges on the calibration set, box by box, looking hardest at crowds and tiny people.
3. If one judges well enough, judge the training labels of the 500-frame students, retrain, and compare on the checked test with intervals over clips and seeds.

That is the first job that pulls a VLM servant (D-51).

**When to pick it up:** not inside M7. M7's question is whether round-1 students from raw labels beat stock, and this test needs those students as its baseline. The servant is new infrastructure, and M7 closes with its audit first. M8 went to S2 (D-62); this is a candidate inside M9, the loop on real footage (D-63), with S1 on the same footage and the measuring stick built.

## Masks and panoptic: where the person stays (the user, 2026-12-06)

For masks, refining SAM3 with clicks is where a person's eye matters most, unlike box presence.
- **A person clicks first** (the user, 2026-12-09: the realistic start): SAM3 turns each click into a mask, and the person's clicks and corrections are stored, so they become the measuring stick for an agent later.
- **Then an agent could do the clicking:** a VLM (Gemma 4 locally) proposes and judges the clicks in an agentic loop, scored against the person's clicks; the person then decides only what the VLM routes to them (D-55's method applied to clicks instead of boxes).
- **Untested:** whether a VLM's click judgments are good enough for that is unmeasured.

## First trial: an AI pre-check of M7's test frames (2026-12-06)

The user worked ranks 0–38 of `m7_test_check` (3 clips, 39 frames) with Gemini 4 Hydrogen ([its note](../brainstorms/raw_2026-12-06.md)), a large model: the ceiling, not the edge tier. The AI looked at overlays, crops and the clips, then edited the view by script; the user decided 6 frames it left open. Counted against SAM3 from a snapshot of the view (`workspace/research/m7_test_set/gemini_precheck_2026-12-06.json`):

- The 98 boxes above the gate became 123 `person` boxes and 3 `crowd` boxes. It deleted 4 boxes (2 duplicates, a mast edge, a box merging 4 walkers) and promoted 32 of SAM3's own lower boxes (29 from 0.3 to 0.5, 3 tracked below 0.3). Only 1 `person` box isn't one of SAM3's boxes.
- **If those answers hold, SAM3 at the 0.5 gate misses about a quarter of the people on these frames.** That is a recall gap in the teacher, and a reason the hint band and the tracks are worth showing.
- **Why it couldn't be truth as it stood:**
  - **No person looked at the 33 frames it tagged done**, so its errors were unknown. Hence D-55: the AI goes first, a person reviews every frame. Its 33 "done" tags became `ai_done`.
  - **Every promoted box is SAM3's own box.** Someone SAM3 never proposed above 0.1 couldn't be added, and SAM3 would be scored against its own box shapes. Scoring SAM3 on this truth would flatter it.
  - **The pace on these frames measures a script, not a person.**
- **A cheaper judge on the same frames:** Claude Sonnet, mid-tier, with no video. Instead it gets the frame with numbered candidates, a motion image (1 s before against 1 s after) and a crop strip from −2 to +2 s per candidate ([judge.py](../../research/m7_test_set/judge.py)). It writes its own file, never touching the view. Both judges are scored against the person's reviewed check of ranks 0–38. Haiku comes next if Sonnet holds up; an edge model if Haiku does.

**Results of the person's review** (check `20261206-153520-human.annotate-a627`, numbers in [the write-up](../../research/m7_test_set/README.md#2c--the-check)):
- **The person changed almost none of Gemini's people.** All 123 of Gemini's person boxes were kept unchanged; no box was removed or moved. The person added 2 people and 21 crowd boxes.
- **So the truth is close to Gemini's answers, and the scores lean that way.** Gemini scores near-perfect against it. That shows the person agreed with Gemini; it doesn't show Gemini was right. This is D-55's anchoring caveat, now measured: the review by itself can't tell "Gemini was right" from "the person accepted it".
- **Sonnet, which never saw Gemini's work, disagrees on about 30 boxes.**
  - It said no to 9 real people and yes to 6 non-people, and was unsure about 15 real people, mostly in the 0.3–0.5 band.
  - It found both people that no candidate covered, which Gemini missed.
  - On the 18 frames it settled, it was wrong on 1 box.
- **Settled by a blind second look** ([the dispute view](../../research/m7_test_set/README.md#2c--the-check)): the person, not knowing who said what, reversed 25 of the 35 disputed boxes and was consistent on 9 of 10 controls. Most of the reversals (20) were crowds that Gemini boxed one by one and Sonnet doubted. Hence D-55 as agreed: the AI's doubt routes boxes to the person blind, and its answers never go into the view.
