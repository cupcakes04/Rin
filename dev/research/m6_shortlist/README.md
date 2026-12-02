# M6 step 3: a shortlist before the teacher

**The question:** can a ranking from frame vectors, read before SAM3 runs, spare SAM3 most of the pool without losing the Transporter frames (D-44, "before the teacher")? **Pass, set before looking** ([M6.md](../../notes/milestones/M6.md)): for the best method, confirmed on val, at some K up to 25% of the candidates, the top K holds at least 90% of SAM3's Transporter frames. **Fail:** the shortlist stays an idea, and the before-the-teacher selection stays dedupe.

**Verdict: fails** (2026-12-02), and not narrowly. The best method, a small classifier on DINOv3 frame vectors trained from 300 labelled frames, holds **72%** of SAM3's Transporter frames in the pool's top 25% and **64%** on val. To keep 90% it needs **51%** of the pool and **45%** of val. Every query that needs no labels does worse: text, the label gap, example crops and crops plus text keep **41–51%** at 25% on val, against random's 28%, and need **53–67%** of val for 90%. A whole-frame vector barely sees a small robot in a busy warehouse.

The cost side says the same. EmbeddingGemma 2 took **49 min** for the pool's 51,119 frames, a third of SAM3's **2 h 25 min**, so even a perfect shortlist would save less than it looks. The best method measured (51% for 90%) would spare about 1.2 h of SAM3 per concept and lose a tenth of the frames.

## The setup

```mermaid
flowchart LR
    P["Pool candidates<br/>51,119 (M5)"] --> S3["SAM3 'yellow cart'<br/>frames with a box ≥ 0.3"]
    P --> G["Gemma 2 image vectors<br/>280 tokens, once"]
    P --> D["DINOv3 CLS<br/>(already there)"]
    G & D --> R["Each method<br/>ranks the pool"]
    S3 --> SC["Share of SAM3's frames<br/>in the top K"]
    R --> SC
    SC --> V["Best method<br/>confirmed on val"]
```

- **Frames:** M5's pool candidates (`20261128-160352-curate.dedupe-c39b`), less the 300 prompt-picking frames of step 2 (`20261201-205106-curate.random-cb0f`), the seed some methods learn from: 50,819 scored. Val candidates (`20261128-161751-curate.dedupe-dafe`): 4,625.
- **The reference:** a Transporter frame is one where SAM3 "yellow cart" has a box at 0.3 or more (D-47). Pool `20261201-230727-sam3.concept-1bab`: **6,583 frames (13%)**. Val `20261202-013228-sam3.concept-7c73`: **409 (9%)**. Beside it, the dataset's Transporter boxes at least 32 px tall (pool `20261202-014739-truth.smartspaces-0743`: 15,617 frames, 31%; val `20261202-014746-truth.smartspaces-75df`: 2,213). SAM3 at 0.3 finds fewer than half of the dataset's frames, as its test recall said (0.41, [m6_stock_teacher](../m6_stock_teacher/README.md)).
- **Vectors:** Gemma (revision `f9972ac`) at 280 image tokens, pool `20261202-014749-gemma.embed-2c86`, val `20261202-023647-gemma.embed-a8f3`. At 1120 tokens on 5,000 random pool candidates (`20261202-014746-curate.random-4bdc`): `20261202-024119-gemma.embed-a3fa`. DINOv3: the dedupe runs' inputs (pool `…-43da`, val `…-dc6a`).
- **The methods:**
  - text queries, `search` task: "yellow cart", and "a flat yellow robot carrying a cart in a warehouse";
  - the label gap, `similarity` task: that sentence's score minus the best of "an empty warehouse aisle", "a forklift" and "people walking in a warehouse";
  - the mean of 10 example crops (dataset boxes ≥ 64 px in the seed frames, one per stream, 30% context), alone and mixed with "yellow cart";
  - a logistic regression on the 300 seed frames' SAM3 labels (40 positive), on Gemma vectors and on DINOv3 vectors, each standardised first;
  - on the 5,000 only: 1120 tokens, and 2×2 tiles at 280 (a frame scores its best tile).

## Results

Share of SAM3's Transporter frames in the top K. "Share for 90%": the top share of candidates that holds 90% of them.

**Pool** (50,819 frames, 6,583 Transporter frames; the methods were picked here):

| Method | top 5% | top 10% | top 25% | top 50% | share for 90% |
|---|---|---|---|---|---|
| text "yellow cart" | 0.11 | 0.21 | 0.41 | 0.70 | 75% |
| text, a sentence | 0.10 | 0.19 | 0.45 | 0.74 | 69% |
| label gap | 0.16 | 0.26 | 0.50 | 0.79 | 65% |
| 10 example crops | 0.17 | 0.27 | 0.46 | 0.73 | 75% |
| 10 crops + "yellow cart" | 0.15 | 0.26 | 0.49 | 0.77 | 66% |
| classifier on Gemma | 0.24 | 0.39 | 0.64 | 0.84 | 64% |
| **classifier on DINOv3** | **0.26** | **0.43** | **0.72** | **0.89** | **51%** |
| random | 0.05 | 0.10 | 0.25 | 0.50 | 90% |

**Val** (4,625 frames, 409 Transporter frames; nothing fitted or chosen here):

| Method | top 5% | top 10% | top 25% | top 50% | share for 90% |
|---|---|---|---|---|---|
| text "yellow cart" | 0.07 | 0.13 | 0.41 | 0.78 | 67% |
| text, a sentence | 0.04 | 0.13 | 0.36 | 0.84 | 54% |
| label gap | 0.11 | 0.20 | 0.41 | 0.83 | 56% |
| 10 example crops | 0.11 | 0.21 | 0.51 | 0.81 | 65% |
| 10 crops + "yellow cart" | 0.09 | 0.19 | 0.49 | 0.86 | 53% |
| classifier on Gemma | 0.24 | 0.40 | 0.63 | 0.84 | 62% |
| **classifier on DINOv3** | **0.20** | **0.37** | **0.64** | **0.95** | **45%** |
| random | 0.05 | 0.10 | 0.28 | 0.51 | 88% |

**More detail per frame** (5,000 random pool candidates, 4,959 after the seed, 638 Transporter frames):

| Query | whole frame, 280 | whole frame, 1120 | best 2×2 tile, 280 |
|---|---|---|---|
| text "yellow cart", top 25% | 0.41 | 0.43 | 0.46 |
| label gap, top 25% | 0.53 | 0.54 | 0.55 |
| 10 crops, top 25% | 0.47 | **0.61** | 0.55 |
| 10 crops, share for 90% | 74% | **57%** | 65% |

Against the dataset's frames instead of SAM3's, the order and the gap are the same (the DINOv3 classifier keeps 0.58 at 25%). The full tables, with 15% and 20%, are printed by `measure`.

## What it means

- **Frame vectors dilute a small object.** The vector is a mean over the whole image, and a Transporter is a few percent of a 1080p warehouse frame. More detail helps only by example: 1120 tokens lift the crops from 0.47 to 0.61 at 25%, tiles to 0.55, but text and the label gap gain at most 0.05. Neither comes near 0.90, and 1120 tokens cost 4× the embedding time.
- **Labels beat queries.** A classifier on 300 labelled frames (40 positive) beats every zero-shot query, and DINOv3 vectors, which the pipeline already has for dedupe, do as well as Gemma's or better. But it needs a seed of teacher labels first, so it is half "after the teacher" already.
- **SAM3 isn't expensive enough to save.** At 5.9 frames/s, the teacher over the whole pool is 2.4 h per concept; Gemma is 0.8 h once for every concept. In D-44's terms, the scarce budget is still the person's check, not SAM3's time.
- **Not measured here:** whether a shortlist drops idle footage, where most frames are empty rather than busy without the concept. That is a different question (empty versus not), and M7's motion filter already asks it (D-46).

## Files

- [run.py](run.py): `sam3`, `prepare`, `embed`, `queries` (GPU), then `measure` (CPU, `uv run --with scikit-learn`). Each step reuses runs already made with the same inputs and config.
- [queries_job.py](queries_job.py): the query vectors (text, labels, crops, mixed, tiles), run in the `gemma` servant's environment.
- The query spec, `queries.npz` and the full tables (`measure.txt`) are in `workspace/research/m6_shortlist/` (derived, gitignored).
