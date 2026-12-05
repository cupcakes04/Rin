# Rin docs

```mermaid
flowchart TB
    ST["state.md<br/>where we are · what's next"]
    DIR["direction.md<br/>why · principle · roles"]
    DEC["decisions.md<br/>agreed · proposed · open"]
    IDE["ideas/<br/>holy grail · actions · tracking · …"]
    MS["milestones/<br/>next one in detail"]
    RES["../research/README.md<br/>findings: the capability map"]
    REF["models/ · heavy_data.md · lessons/rin_v1.md"]
    BR["brainstorms/<br/>brainstorm.md inbox + processed archive"]
    ST --> MS
    DIR --> DEC --> MS
    IDE --> DEC
    RES --> DEC & MS
    BR --> IDE & DEC
    REF -.-> MS
```

Read in this order: [state.md](state.md) → [direction.md](direction.md) → [research findings](../research/README.md) (what is known, as a tree) → [decisions.md](decisions.md) → [usage.md](usage.md) → [data_model.md](data_model.md) → [ideas/holy_grail.md](ideas/holy_grail.md) → [milestones/README.md](milestones/README.md).

The core, agreed in M0: [data_model.md](data_model.md) (the tables) · [usage.md](usage.md) (the notebook the code must read like)

Reference: [models/](models/README.md) · [heavy_data.md](heavy_data.md) · [lessons/rin_v1.md](lessons/rin_v1.md) · [ideas/](ideas/README.md) · [brainstorms/](brainstorms/README.md)
