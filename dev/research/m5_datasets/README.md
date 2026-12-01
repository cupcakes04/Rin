# M5 step 1: a dataset chosen for the task

**The question:** which public dataset has long fixed-camera video with a native concept (an object COCO lacks that comes and goes, or a physical modifier on people)? Criteria: the concept must be one stock yolo26s can't detect, so the curve has room to climb (D-17). Desk search, 2026-11-28; the user searched too.

| Dataset | Long fixed video? | Native concept | Labels that locate it | Verdict |
|---|---|---|---|---|
| PPE sets: Roboflow Construction Site Safety (717 images), Ultralytics Construction-PPE (1,000 images, CC BY 4.0), hard-hat sets (about 2,300 images) | No: still images | Hard hat, vest | Boxes | Fails 1 |
| Forklift and warehouse sets on Roboflow / Ultralytics | No: frames, lengths not stated | Forklift, pallet | Boxes | Fails 1 |
| Brackish / BrackishMOT (Aalborg, 3 fixed underwater cameras) | No: 98 short sequences, about 10 s at 15 fps | Crab, starfish, jellyfish, shrimp | Boxes on every frame | Fails 1: the clips are already a selection, and crab and starfish "barely move" (on the seabed in every frame) |
| HELMET (Myanmar roadside, 254 h recorded) | Released as 910 clips of 10 s | Helmet on rider | Boxes plus helmet use per seat | Fails 1, and no helmet is common, not rare |
| Street Scene (MERL, one fixed street camera) | 81 sequences, summer daylight | Anomalies: mostly behaviour and location | Boxes for anomalies | Mostly activity, one camera |
| NWPU Campus (43 scenes, about 16 h) | Yes, but about 20 min per scene | 28 anomaly classes, mostly behaviour | Frame-level | Activity; academic use only |
| NVIDIA Physical AI Smart Spaces (AI City Challenge 2024–26 Track 1, warehouses) | Static cameras, but 5 min each (many cameras per scene) | Forklift, pallet truck, mobile robots, humanoids | 2D and 3D boxes, every frame | **Synthetic** (Omniverse). Chosen; measured below |

**What the search shows:** public datasets ship frames someone already chose (images, or clips cut around the interesting moments). That is exactly the step Rin is meant to do. Long raw fixed footage is released mostly for activity and anomaly work (MEVA, VIRAT, NWPU), whose labels are activities. A public dataset with both hours of raw fixed footage and a native object or physical modifier was not found.

**The pick:** the user chose Smart Spaces (2026-11-28): synthetic, so the verdict holds for synthetic footage; camera artefacts come after the idea holds. MEVA stays the fallback.

## Smart Spaces, measured from its labels

**Source:** [nvidia/PhysicalAI-SmartSpaces](https://huggingface.co/datasets/nvidia/PhysicalAI-SmartSpaces) at revision `d38193be`, CC BY 4.0, labels pulled by [pull_smartspaces.sh](../../scripts/pull_smartspaces.sh): 37 scenes with labels (2025 and 2026, train and val), 7.5 GB. Each camera is exactly 5 minutes at 30 fps (one 5.15 min), 51 camera-hours in all. The files write the label keys with spaces ("object type"), not the card's underscores.

**Measure:** share of camera-frames (one camera at one frame) with at least one box of the class at least 32 px tall, so edge slivers don't count ([smartspaces_rates.py](../../scripts/smartspaces_rates.py)):

```
python3 -I dev/scripts/smartspaces_rates.py workspace/media/smartspaces/d38193be60906679124732a4be9a6516821e2bed
```

| Class | In COCO? | Pooled share | Scenes with it (of 37) | Inside a scene that has it |
|---|---|---|---|---|
| Person | yes | 96.2% | 37 | nearly every frame |
| Transporter (robot) | no | 28.7% | 27 | |
| NovaCarter (robot) | no | 26.1% | 23 | |
| **Forklift** | no ("truck" may catch some) | **25.0%** | **18** | 40–75% |
| FourierGR1T2 (humanoid) | no, but stock likely calls it "person" | 16.0% | 11 | |
| AgilityDigit (humanoid) | as above | 13.7% | 10 | |
| Pallet truck | no | 7.9% | 8 (2026 only; three are 3-camera scenes) | 30–100% |

**Reading:** no class is rare in time: where an object is in a scene, it is in much of it. Rarity here only exists across scenes. Forklift gives the gap with 18 scenes to split pool from test; pallet truck is rare across the pool and kept as the rarity variant.

## Splitting it: scenes and warehouses

- **A whole scene stays on one side** of any split: its cameras film the same moment.
- **A Cosmos Transfer re-rendering stays with its source scene.** In 2026, scenes 001/003/005/007/021/024 are 000/002/004/006/020/023 re-rendered.
- **The 37 scenes come from about six warehouses.** Top-down maps match, and some share every camera:
  - 2025 {000, 002, 006, 007} with 2026 {010, 011};
  - 2025 {001, 003, 005, 008, 010, val 015} with 2026 {012, 013, 016};
  - 2025 {004, 009, 011} with 2026 {014, 015};
  - 2025 {012, 013, 014, val 016} with 2026 {008, 009};
  - 2026 {000, 002, 004, 006, val 020};
  - 2026 {017, 018, 019}.
  - Alone: 2025 Hospital_000 and Lab_000, and 2026 Warehouse_022.
- **M5's test** is 2025 Warehouse_015 and 2026 Warehouse_020 (D-43). The pool and val come from those two warehouses' other scenes ([m5_pool](../m5_pool/README.md)). 2026 Warehouse_022 (4 cameras, a forklift in 4% of frames) stays out of everything: too few forklifts to be worth a person's check.

**Sources:** [Smart Spaces dataset card](https://huggingface.co/datasets/nvidia/PhysicalAI-SmartSpaces) · [Roboflow construction safety](https://universe.roboflow.com/roboflow-universe-projects/construction-site-safety) · [Ultralytics Construction-PPE](https://docs.ultralytics.com/datasets/detect/construction-ppe) · [Roboflow forklift](https://universe.roboflow.com/use-cases/forklift-detection) · [Brackish](https://vap.aau.dk/the-brackish-dataset/) · [BrackishMOT, arXiv 2302.10645](https://arxiv.org/abs/2302.10645) (sequence length and class counts read from the PDF) · [HELMET, arXiv 1910.13232](https://arxiv.org/abs/1910.13232) · [Street Scene](https://www.merl.com/research/downloads/StreetScene) · [NWPU Campus](https://campusvad.github.io) · [9th AI City Challenge, arXiv 2508.13564](https://arxiv.org/abs/2508.13564) · [NVIDIA blog](https://blogs.nvidia.com/blog/ai-city-challenge-omniverse-cvpr)
