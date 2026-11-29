"""M5 step 3: the pool and val chains on Smart Spaces, and SAM3 on every candidate (D-37).

    uv run python dev/research/m5_pool/chain.py

Pool: 10 scenes of the test scenes' own warehouses; val: one scene of each (D-43, M5.md step 3).
Chain per split: one ingest per scene -> sample 1 fps -> union -> DINOv3 CLS -> dedupe 0.99 (no
motion filter: D-41). Then SAM3 "forklift" on pool and val candidates, boxes only (no masks: M5
trains boxes). Resumable: a run with the same step, inputs and config is reused.
"""
import json
import re
import time
from pathlib import Path

from rin import Master, core, curate
from rin.servants import dinov3, sam3

MODEL = "facebook/dinov3-vitl16-pretrain-lvd1689m"
DINO_REV = "ea8dc2863c51be0a264bab82070e3e8836b02d51"
ROOT = Path("workspace/media/smartspaces/d38193be60906679124732a4be9a6516821e2bed")
SCENES = {
    "pool": ["MTMC_Tracking_2025/train/Warehouse_001", "MTMC_Tracking_2025/train/Warehouse_003",
             "MTMC_Tracking_2025/train/Warehouse_005", "MTMC_Tracking_2025/train/Warehouse_008",
             "MTMC_Tracking_2025/train/Warehouse_010", "MTMC_Tracking_2026/train/Warehouse_012",
             "MTMC_Tracking_2026/train/Warehouse_013", "MTMC_Tracking_2026/train/Warehouse_000",
             "MTMC_Tracking_2026/train/Warehouse_002", "MTMC_Tracking_2026/train/Warehouse_004"],
    "val": ["MTMC_Tracking_2026/train/Warehouse_016", "MTMC_Tracking_2026/train/Warehouse_006"],
}
FPS = 1

m = Master("workspace/store")


def smartspaces_name(path: Path) -> dict:
    """Site = year and scene, camera = the file's stem; a synthetic scene has no wall clock."""
    match = re.search(r"MTMC_Tracking_(\d{4})/[^/]+/([^/]+)/videos/([^/]+)\.mp4$", path.as_posix())
    if not match:
        raise ValueError(f"not a Smart Spaces video: {path}")
    year, scene, camera = match.groups()
    return {"site": f"smartspaces-{year}/{scene}", "camera": camera}


def existing(step: str, inputs: list[str], **config) -> str | None:
    """The latest run of `step` on exactly these inputs whose config holds these values."""
    for run_id, cfg in m.sql("SELECT run_id, config FROM runs WHERE step = ? AND inputs = ? ORDER BY run_id DESC",
                             [step, inputs]).fetchall():
        if all(json.loads(cfg).get(k) == v for k, v in config.items()):
            return run_id
    return None


def reuse(run_id, make):
    return m.run(run_id) if run_id else make()


def ingest(scene: str, split: str):
    folder = ROOT / scene / "videos"
    rel = m.layout.relative_media_path(folder)
    found = m.sql("SELECT run_id FROM runs WHERE step = 'core.ingest' AND config->>'source' = ?", [rel]).fetchall()
    return reuse(found[0][0] if found else None,
                 lambda: core.ingest(m, folder, split=split, describe=smartspaces_name))


cands = {}
for split, scenes in SCENES.items():
    t = time.time()
    runs = [ingest(s, split) for s in scenes]
    print(split, "ingested", [r.id for r in runs], f"{time.time() - t:.0f} s", flush=True)
    samples = [reuse(existing("core.sample", [r.id], fps=FPS), lambda r=r: core.sample(m, r, fps=FPS)) for r in runs]
    frames = reuse(existing("curate.union", [s.id for s in samples]), lambda: curate.union(m, samples))
    t = time.time()
    emb = reuse(existing("dinov3.embed", [frames.id]), lambda: dinov3.embed(m, frames, model=MODEL, revision=DINO_REV))
    print(split, "frames", frames.id, len(frames), "emb", emb.id, f"{time.time() - t:.0f} s", flush=True)
    cands[split] = reuse(existing("curate.dedupe", [frames.id, emb.id], cosine_max=0.99),
                         lambda: curate.dedupe(m, frames, emb, cosine_max=0.99))
    print(split, "cands", cands[split].id, len(cands[split]), flush=True)

both = reuse(existing("curate.union", [cands["pool"].id, cands["val"].id]),
             lambda: curate.union(m, [cands["pool"], cands["val"]]))
t = time.time()
labels = reuse(existing("sam3.concept", [both.id], prompts={"forklift": "forklift"}), lambda: sam3.concept(
    m, both, prompts={"forklift": "forklift"}, checkpoint="workspace/checkpoints/sam3/sam3.pt", score_floor=0.1,
    masks=False))
print("sam3", labels.id, f"{time.time() - t:.0f} s", flush=True)
