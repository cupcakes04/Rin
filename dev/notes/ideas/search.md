# Search over footage

> Status: **raw.** Partly needed by the holy grail (targeted mining).

- **By text:** EmbeddingGemma 2 puts text, images and video in one 768-d space. Query "person carrying a box" against per-frame or per-clip embeddings. The user's `gemma_emb_engine` already handles prefixes, normalisation and limits.
- **By example:** DINOv3 CLS for whole frames; pooled patch tokens inside a box for "find more objects like this one" (v1's `Pooler` did bilinear RoI pooling over patch grids, a good reference).
- **Where a whole-frame or clip vector fits** (the user, 2026-12-02, after [m6_shortlist](../../research/m6_shortlist/README.md)): at the scene level, not the object level. A Gemma vector is an average over the whole image or clip, so it carries what fills the frame (an event, an activity, a crowded or empty scene) and loses a small object: in M6, text and crop queries kept only 36–51% of SAM3's Transporter frames in the top quarter. So it belongs on the actions side ([vlm_window_actions](vlm_window_actions.md)): find windows that look like "people unloading a truck" by text or by example clip (the engine's video items), before a VLM or a person looks. An object's search belongs to box vectors (by example, below) or to SAM3 itself. Not measured yet on an action.
- **Index:** brute-force cosine similarity is fine up to roughly a million vectors on this machine. Add a vector index only when it gets slow (to be measured).
