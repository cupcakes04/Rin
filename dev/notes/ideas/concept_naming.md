# A VLM names the concept for SAM3

**Status:** raw (the user, 2026-12-03).

**The idea.** A user points at something on a camera ("track that"), SAM3 tracks it, and a VLM (Qwen3-VL or Gemma 4, [vlm.md](../models/vlm.md)) watches the annotated clip and proposes the text prompt that finds it. After a person approves the name, SAM3 runs that prompt over the camera's footage to collect training data, and the usual loop takes over: selection, a student.

```mermaid
flowchart LR
    U["User points at an object<br/>(click or box)"] --> T["SAM3 tracks it<br/>through the clip"]
    T --> V["VLM sees the clip with the track drawn<br/>→ a few candidate names"]
    V --> S["SAM3 runs each name on the clip<br/>→ scored against the track"]
    S --> P["A person approves<br/>the best name"]
    P --> D["SAM3 + that name over the camera's<br/>footage → data → selection → student"]
```

**Why it's worth having:** finding the prompt is manual and it matters. In M6, "transporter" made SAM3 find the wrong robot (the NovaCarter), and "yellow cart" won only after 12 prompts were tried on 300 labelled frames ([m6_stock_teacher](../../research/m6_stock_teacher/README.md)). Automating it could work like this:
- The VLM proposes several names.
- SAM3 runs each one on the clip.
- Each name is scored against the object the user pointed at: how well it recovers the tracked boxes (recall) and how few other boxes it adds (precision).

The track is the reference, so the scoring needs no labelling. The person only approves a name; they don't search for one.

**Agent's view:**
- **The candidates are where the VLM earns its place.** The scoring is cheap and objective, so a weak VLM costs little: it only has to put one good name among its 5–10 candidates.
- **A name beats an example image** where it works. It is readable, a person can approve it, it works on other cameras, and another teacher can use it. Two fallbacks exist for objects no name describes well:
  - SAM3 itself also accepts example boxes as a prompt, and `sam3_engine` exposes it ([image-session.md](../../../vendors/sam3_engine/docs/api/image-session.md)): on an image, boxes labelled 1 (more like this) or 0 (not this), with or without text; on video, one positive box alone (`VideoConceptSession`), or text plus any number of positive and negative boxes (`MultiplexConceptSession`). A "not this" box on a look-alike (the parked forklift that "yellow cart" fired on) is untried. `sam3.concept` passes none yet;
  - the concept head on per-box vectors ([embedding_uses](embedding_uses.md)).
- **The risk** is a name that finds the object in this clip but fires on lookalikes elsewhere, as "yellow cart" fired on parked yellow forklifts (M6). So score each name on a second clip from the same camera that doesn't contain the object, and count its false alarms there.
- **The same VLM servant** would serve the box judge already filed in [review_by_exception](review_by_exception.md#a-cheap-ai-reviewer-in-the-gap-the-users-thought) and the action windows in [vlm_window_actions](vlm_window_actions.md). One environment would serve three uses.

**Live, with a hand-off to the edge (the user, 2026-12-06).**
- **The flow:** on a continuous feed, the user points at someone or names a concept. SAM3 starts tracking from the frames on the spot, and a VLM judges the track at once. Then a lighter, reliable edge detector (e.g. RF-DETR) plus a tracker takes over the id, so the heavy models can stop.
- **The pieces exist after M7:** SAM3, a tracker (BoxMOT), a judge (D-55's method) and students.
- **What's new:** the online hand-off, from teacher to edge model mid-stream.
- **Robotics adds camera jitter:** a moving camera, which the tracker and the hand-off must survive (camera-motion compensation, [tracker_tuning](tracker_tuning.md)).

**Not now:** there's no VLM servant yet, and Rin's concepts so far each needed one prompt search. **Trigger:** a concept whose prompt takes more than a few tries, the first VLM servant (for actions or the box judge), or a user-facing "track this" feature.
