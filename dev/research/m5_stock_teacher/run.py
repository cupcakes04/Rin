"""M5 step 2: is stock yolo26s weak on forklifts, and can SAM3 teach them? Scored against Smart Spaces' labels.

The two larger test scenes (D-43), ingested as `test`; 300 frames drawn at random from them at
2 fps (D-30); the dataset's boxes filed as truth (D-42) and exported for forklift only, boxes
under 32 px tall as ignore regions. Then stock yolo26s (every class, to see what it calls a
forklift; and truck only, scored as forklift) and SAM3 ("forklift"), each scored.
Resumable: a run of a step on the same inputs with the same config is reused, not redone.

    uv run python dev/research/m5_stock_teacher/run.py cpu   # ingest .. export (no GPU)
    uv run python dev/research/m5_stock_teacher/run.py gpu   # predictions and scores
"""
import json
import re
import sys
from pathlib import Path

from rin import Master, core, curate, evaluate, export, truth
from rin.servants import sam3, yolo

REV = "d38193be60906679124732a4be9a6516821e2bed"
ROOT = Path("workspace/media/smartspaces") / REV
SCENES = ["MTMC_Tracking_2025/val/Warehouse_015", "MTMC_Tracking_2026/val/Warehouse_020"]
YOLO = "workspace/checkpoints/yolo/yolo26s.pt"
SAM3 = "workspace/checkpoints/sam3/sam3.pt"
MIN_HEIGHT_PX = 32

m = Master("workspace/store")


def existing(step: str, inputs: list[str], **config) -> str | None:
    """The latest run of `step` on exactly these inputs whose config holds these values."""
    for run_id, cfg in m.sql("SELECT run_id, config FROM runs WHERE step = ? AND inputs = ? ORDER BY run_id DESC",
                             [step, inputs]).fetchall():
        cfg = json.loads(cfg)
        if all(cfg.get(k) == v for k, v in config.items()):
            return run_id
    return None


def smartspaces_name(path: Path) -> dict:
    """Site = year and scene, camera = the file's stem; a synthetic scene has no wall clock."""
    match = re.search(r"MTMC_Tracking_(\d{4})/[^/]+/([^/]+)/videos/([^/]+)\.mp4$", path.as_posix())
    if not match:
        raise ValueError(f"not a Smart Spaces video: {path}")
    year, scene, camera = match.groups()
    return {"site": f"smartspaces-{year}/{scene}", "camera": camera}


def cpu() -> dict:
    ingests = []
    for scene in SCENES:
        folder = ROOT / scene / "videos"
        rel = m.layout.relative_media_path(folder)
        found = m.sql("SELECT run_id FROM runs WHERE step = 'core.ingest' AND config->>'source' = ?", [rel]).fetchall()
        ingests.append(m.run(found[0][0]) if found else core.ingest(m, folder, split="test", describe=smartspaces_name))
        print("INGEST", scene, ingests[-1].id, flush=True)
    samples = []
    for ing in ingests:
        sid = existing("core.sample", [ing.id], fps=2)
        samples.append(m.run(sid) if sid else core.sample(m, ing, fps=2))
    uid = existing("curate.union", [s.id for s in samples])
    frames2fps = m.run(uid) if uid else curate.union(m, samples)
    rid = existing("curate.random", [frames2fps.id], n=300, seed=0)
    frames = m.run(rid) if rid else curate.random(m, frames2fps, n=300, seed=0)
    tid = existing("truth.smartspaces", [frames.id], revision=REV)
    labels = m.run(tid) if tid else truth.smartspaces(m, frames, revision=REV)
    others = sorted(set(labels.instances().df()["class"]) - {"forklift"})
    eid = existing("export.coco", [labels.id], classes=["forklift"], min_height_px=MIN_HEIGHT_PX)
    gt = m.run(eid) if eid else export.coco(m, labels, classes=["forklift"], drop=others, min_height_px=MIN_HEIGHT_PX)
    print("FRAMES", frames.id, "TRUTH", labels.id, "EXPORT", gt.id, flush=True)
    return {"frames": frames, "labels": labels, "gt": gt}


def gpu(c: dict) -> None:
    frames, gt = c["frames"], c["gt"]
    pid = existing("yolo.predict", [frames.id], classes=None, imgsz=1280)
    allc = m.run(pid) if pid else yolo.predict(m, YOLO, frames, imgsz=1280)
    tid = existing("yolo.predict", [frames.id], classes=["truck"], imgsz=1280)
    truck = m.run(tid) if tid else yolo.predict(m, YOLO, frames, imgsz=1280, classes=["truck"])
    sid = existing("sam3.concept", [frames.id], prompts={"forklift": "forklift"})
    teach = m.run(sid) if sid else sam3.concept(m, frames, prompts={"forklift": "forklift"}, checkpoint=SAM3,
                                                score_floor=0.1, masks=False)
    for name, preds, rename in (("stock truck as forklift", truck, {"truck": "forklift"}), ("sam3 forklift", teach, None)):
        ev = evaluate.coco(m, preds, gt, rename=rename, tags={"m5": "step2", "what": name})
        print("EVAL", name, preds.id, ev.id, flush=True)
    print("ALL-CLASS", allc.id, flush=True)


if __name__ == "__main__":
    ctx = cpu()
    if sys.argv[1:] == ["gpu"]:
        gpu(ctx)
