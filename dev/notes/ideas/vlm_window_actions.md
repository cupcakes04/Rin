# Actions as window classification with VLMs

> Status: **explored; comes after the holy grail.** The principle is agreed (D-05).

## Idea

VLMs are good at "what is this person doing" and bad at "exactly when did it start". So we never ask for the "when".

```mermaid
flowchart LR
    T["Actor track<br/>(SAM3 or tracker)"] --> P["Mark the actor: a light box on<br/>the frame, or a crop padded 25–40%"]
    P --> W["Cut into windows<br/>W s long, every S s"]
    W --> Q["VLM per window<br/>which actions? (multi-label)"]
    Q --> M["Merge consecutive<br/>positive windows"]
    M --> SPAN["Action spans<br/>precision = stride S"]
```

- **Two ways to show the actor, compared on the same windows before one is picked:**
  - **a light numbered box on the full frame** (the user's v1 finding, and their lean, 2026-12-06): "what does actor 2 do?" keeps the scene, which actions depend on;
  - **a padded crop** (v1 ADR 6: a tight crop cuts off held tools and objects): spends the visual tokens on the actor, which helps a small, far one.
- **Window size per task:** fast actions (grabbing) need short windows and a higher sampling fps; slow ones (walking, waiting) need longer windows at a low fps. W, S and fps are settings of each run, not global constants.

## Why it fits the hardware

- Qwen3-VL 8B FP8 handles about 10 s of video, 4B about 1 min ([../models/vlm.md](../models/vlm.md)). Short windows stay well inside both.
- A full frame spreads the visual token budget over the scene ("token dilution"); a crop doesn't. That is the cost the marked-box way pays for its context.

## Distillation

```mermaid
flowchart LR
    VLM["VLM window labels"] --> CHK["Person checks a sample"]
    CHK --> EVAL["Eval set<br/>(v1's TempBridge never had one)"]
    CHK --> TRAIN["Training data"]
    DINO["Features per window<br/>(DINOv3 for research)"] --> HEAD["Cheapest action student<br/>that passes (D-58)"]
    TRAIN --> HEAD
    EVAL --> HEAD
```

## Ground truth

JRDB's train sequences (on disk since M8, [heavy_data](../heavy_data.md)) label each tracked person's actions per frame (e.g. walking, standing, holding sth), with occlusion. MEVA ships activity annotations (37 types). They can measure the VLM windows themselves before anyone trusts them. They are pulled ([heavy_data](../heavy_data.md)), and the share of time each activity takes per camera is measured ([m5_candidates](../../research/m5_candidates/README.md)).

## Open

- Cost: actors × windows × prompts. Bound it by running only on windows where the actor moves, or on windows a Gemma clip query ranks high (scene-level, where Gemma fits: [search](search.md)).
- Gemma 4 vs Qwen3-VL: Gemma 4 is untested here.
- A head on DINOv3 ViT-L features is a research baseline, not an edge model: ViT-L runs at about 32 fps at 896×512 on this desktop GPU ([models](../models/README.md)), far beyond a Pi-class board. An edge action student is a small video or crop model, picked by D-58's rule.
- Video tubelet models (VideoMAE2 etc.): revisit only if the DINOv3 head clearly underperforms on the eval set. v1 design notes for a DINOv3 temporal head: `dev/rin_v1/docs/notes/TAD/offlineTAD_opticalflow_dino.md` (motion from patch correlation) and `dev/rin_v1/docs/notes/TAD/online_TAD_kvcache.md` (causal transformer head).

**The user, 2026-12-06:**
- **Mark the actors with light boxes drawn on the frames** (visual prompting), so the VLM keeps the scene around them. In the user's experience, Qwen3-VL did well at this in v1. (In the flow above, compared against crops.)
- **Spatial first:** detection finds the actors, then the VLM labels at scene level.
- **Actions could feed back into spatial:** an action label confirms that a person is there, or flags one the detector missed.
- **The actors' boxes come from SAM3 or the edge detector** (with its tracker), and **the head may be temporal**, a model over a window of frames like v1's temporal head (2026-12-09). Feeding actions back into spatial is to explore, with no method yet.
