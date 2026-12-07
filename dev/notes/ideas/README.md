# Ideas

One file per idea, each serving a [scenario](../direction.md#what-the-product-should-do-the-scenarios) (S1–S7). Status moves **raw → explored → adopted** (it becomes a decision or a milestone) or **rejected** (the file says why, briefly, then gets deleted once that no longer matters).

| Idea | Serves | Status | One line |
|---|---|---|---|
| [holy_grail.md](holy_grail.md) | S1 | adopted (D-04, D-17) | Choose what to label from raw video, and prove it helped |
| [vlm_window_actions.md](vlm_window_actions.md) | S4 | explored (D-05) | Actions as VLM window classification, distilled into a DINOv3 head |
| [tracker_tuning.md](tracker_tuning.md) | S6 | raw | Tune BoxMOT against SAM3 tracks; one config per edge deployment |
| [actors.md](actors.md) | S4, S7 | raw | People first, generic tracks for everything |
| [search.md](search.md) | S5 | raw | Text and example search over footage; Gemma's whole-frame or clip vectors fit scene-level concepts (actions), not small objects (M6) |
| [embedding_uses.md](embedding_uses.md) | S1, S5 | raw | What frame embeddings are for: dedupe, explore, search, coverage; picking frames failed on whole-frame vectors, raw and centred (M5), and on per-box groups in equal shares (M6) |
| [crowd_labelling.md](crowd_labelling.md) | S3 | raw | Crowds make each frame expensive to label; a labelling-cost problem (public truth, review by exception), kept apart from selection |
| [where_distillation_pays.md](where_distillation_pays.md) | S1 | adopted (D-17) | Distil where the stock student is weak (new concepts, rare events, odd domains), not where COCO already works; the gap is required, rarity a bonus; M5 runs it on forklifts (synthetic warehouses); a new *and* dense concept is the next idea (trigger: M6 step 4c) |
| [review_by_exception.md](review_by_exception.md) | S3 | raw, first measurement | A person checks only what the teacher is unsure of, by a rule measured on checked frames; per task, the teacher's measured reliability picks the workflow; per-box groups gather the teacher's systematic errors, so a person can reject a group at once: at 1% rarity, 125 boxes shown removed 99% of SAM3's errors and won back most of the loss (M6 4e) |
| [active_collection.md](active_collection.md) | S2, S1 | raw | A robot body lets Rin go and look where it is unsure; sim tests the policy, real footage the perception; after the FYP's thesis (D-60) |
| [concept_naming.md](concept_naming.md) | S2 | raw | A user points at an object, SAM3 tracks it, a VLM proposes names, each scored against the track; the approved name collects data on that camera |

New thoughts go to the inbox, [../brainstorms/brainstorm.md](../brainstorms/brainstorm.md), first. The agent turns them into files here.
