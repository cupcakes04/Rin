# Brainstorm 2026-12-05: the direction talk (processed)

The raw text is in [raw_2026-12-05.md](raw_2026-12-05.md), unedited: the inbox from the end of M6, plus the user's answers in chat. This table records where each point went.

| User's point | Agent's verdict | Where it lives now |
|---|---|---|
| M1–M6 feel like exploring the toolkit (selection, distillation, training), drifting from the original intent | Not drift: depth in one column, as direction §4 ordered. But the intent ("raw video in") has never been tested beyond people on MEVA | [direction §1](../direction.md#1-intent), D-49 |
| The practical holy grail includes on-the-spot tracking, VLM concept probing, actions, selection from the action side | The column taught that clever selection barely matters; the teacher's errors and checking cost do. Tracks enter as the unit of checking, a VLM as a judge | D-49, [direction §4](../direction.md#4-scope-and-order) |
| Many spatial modalities (rare, augmented, concept refining, domain tuning, counting, sparse, segmentation), then atomic actions and scenes | Kept as leaves of the map, worked only when a scenario pulls them | [research findings, the map](../../research/README.md#the-map), D-50 |
| No proper injection of new ideas | The map plus one scenario is the injection point | D-50, D-53 |
| A knowledge graph, like a tree or the periodic table, but an ill-defined slot to fill is dumb | Agreed on the risk. A tree whose branches are the data model's record types; a leaf exists only when something names it. The user preferred a tree (mind map) over a table | D-50, [the map](../../research/README.md#the-map) |
| Build the VLM servant now, or when needed? | When a job pulls it | D-51 |
| Is the research foundation solid now? | Mostly, for what synthetic was meant to settle; transfer to real footage is the open part. Graded per finding | [research findings](../../research/README.md#findings-by-branch), D-54 |
| Search what datasets are needed before deciding on own footage | Done: no open real industrial footage; LTD thermal fits all five needs; PigTracking for dense; ONC for rarity | [m7_datasets](../../research/m7_datasets/README.md) |
| LTD: probe whether SAM3 sees thermal on a few clips before downloading all; a failure there may itself be a finding | Agreed | D-52, [M7](../milestones/README.md) |
| Consolidate M1–M6 research and decisions: they read like discovery mode, messy and bloated | Done: findings by question on top of frozen write-ups; decisions grouped by topic, closed-scope entries reduced to pointers | [research/README.md](../../research/README.md), [decisions.md](../decisions.md) |
| Next M7 is real footage and real data | Agreed: M7 as one real scenario end to end, M8 the loop on the same footage; no more synthetic ablations unless a scenario needs them | D-53, D-54 |
