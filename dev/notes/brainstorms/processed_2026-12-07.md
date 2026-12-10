# Brainstorm 2026-12-07: Mirage, decisions, on-the-spot mode, robots (processed)

The raw text is in [raw_2026-12-07.md](raw_2026-12-07.md): a chat session, not the inbox. Mirage itself is not useful to Rin; it sparked the points below. Its detail lives here only, so nobody evaluates it again.

## Mirage, as looked at

What it is (the vendor's claims: [model card](https://huggingface.co/Cactus-Compute/mirage), [blog](https://cactuscompute.com/blog/mirage), 2026-11-06): one 51.3M-parameter image model, about 22 MB at 2 bits, for phones and robots. One pass gives a JSON record: a scene description, open-vocabulary boxes, masks, Latin OCR, relations, and "decisions" (a question with a fixed answer list, answered with probabilities). Apache 2.0, `pip install cactus-compute` (downloads prebuilt binaries). Images only, no video or tracking. **No standard benchmark is published**, nor its training data, teachers or training code; the one number beyond latency (74 ms on a Galaxy S26 NPU) is 31.3/100 on 256 VQAv2 questions with a 0.6B LLM reading its output.

The user's test (the browser demo, a live office scene): every object named was right, scores 38–72%; relations were about ten "on" and one "part of"; one description sentence was a dictionary line ("office chairs are seating furniture for work"); floor and carpet were both boxed over one area; 5.1 s per frame in a phone browser.

Verdict:
- **Relations come in two kinds.** Geometric ones (left of, on, inside) follow from two boxes in a few lines of code. Semantic ones (holding, riding, wearing) need scene understanding, and small scene-graph models mostly learn priors ("person wearing shirt" is right most of the time without looking; Zellers et al. 2018, *Neural Motifs*). Mirage's "on" everywhere fits that. Untested: the adversarial check (a shirt on a chair with no person, a cup under a table).
- **A small generalist trades every head for integration.** 51M weights shared across six jobs; each is weaker than a specialist of the same size. No published mAP is a signal. Likely, not stated: a big VLM's output distilled into it.
- **Not a student** (no training code; the user's point: it would lose anyway). **Not a baseline either:** a colour-photo generalist on thermal footage proves little, and stock yolo26s (0.608 AP50 on M7's test) is already the fairer bar. Dropped.

## Where each point went

| Point | Agent's verdict | Where it lives now |
|---|---|---|
| Does Mirage coincide with Rin, or is it an addition? | Neither: Rin makes specialists, Mirage is a generalist; not a student or a baseline | One line in [where_distillation_pays](../ideas/where_distillation_pays.md); detail above |
| Its relations, and "one spatial tool for all tasks, done well" | Overpromised as "done well"; practical as "a bit of everything on a phone". The general tool that works today is a stack (SAM3 + geometry in code + a VLM for semantic questions), on a GPU | Relations: [actors](../ideas/actors.md#relations-geometric-for-free-semantic-by-a-vlm-2026-12-07); the stack: D-59 |
| Decisions are good for Rin? | Yes, and Rin has done one (M6's hard hat). A decision runs the same loop as a box: VLM teacher restricted to the options, a person checks the unsure ones, the cheapest student that passes (a classifier on the enlarged box crop first), checked crops calibrate it | D-58, [data_model](../data_model.md#the-record-types-the-capability-maps-branches), S1 and S3 in [direction](../direction.md#what-the-product-should-do-the-scenarios) |
| Rin has no out-of-the-box mechanism, and stops before the edge | Right: every model is prepared per task, and Rin stops at PyTorch weights (no ONNX or TensorRT export) | The export gap: [parked debt](../milestones/README.md#parked-debt) |
| General-purpose on the spot (robotics), via a VLM + SAM3 loop or an API | Practical as S2's first half, not as a separate tool; everything it sees is stored for the loop, so the specialist takes over the common cases. Risks: seconds per frame (unmeasured), API privacy and cost, the teacher's errors taught without checks (D-49), and blind spots (a model collects only what it detects) | D-59, S2 in [direction](../direction.md#what-the-product-should-do-the-scenarios) |
| Autonomous collection needs a body, real or Gazebo with ROS 2 | Agreed. A body turns collection from passive (choose among recorded frames) to active (go and look where the model is unsure). Sim tests the policy; real footage tests the perception (M5–M6's lesson, D-54) | [active_collection](../ideas/active_collection.md) |
| The user's FYP (a diff-drive AMR, 2D LiDAR + camera, Nav2 MPPI, Gazebo) builds on this; the boundary must be noted | It is Rin's first robot consumer: Rin's boxes and ids fill its D-cam slot. Rin owns perception and the loop and never drives; the robot project owns motion, map and sim. Interface only until the thesis is in (31 Mar 2027) | D-60, [direction §4](../direction.md#4-scope-and-order) |
| Keep Mirage short in the notes, detail in the ingested brainstorm | Agreed: one fact in one place | This file |
| M8 | S2 is now the stronger candidate: it exercises live use, storing for the loop and the hand-off together | [state.md](../state.md), waiting on the user |
