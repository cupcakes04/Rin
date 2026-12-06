"""M7 step 1: the LTD probe. Does SAM3 see people in thermal, and how does stock yolo26s do?

Footage: LTD's annotated test frames (January, April, August; 100 each, 384x288, 8-bit thermal),
the only part fetchable without a Kaggle token. Their pedestrian boxes (labelImg, YOLO format)
are filed as truth unchecked (D-42: a dataset's labels are where a check starts, not the truth),
so this is a probe, not a verdict.

    uv run python dev/research/m7_ltd_probe/probe.py download  # the 600 files in files_testing.txt
    uv run python dev/research/m7_ltd_probe/probe.py cpu       # ingest, truth, export
    uv run python dev/research/m7_ltd_probe/probe.py gpu       # stock and SAM3, scored
"""
import json
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import pyarrow as pa

from rin import Master, core, evaluate, export
from rin.servants import sam3, yolo
from rin.store.schema import TABLES

HERE = Path(__file__).parent
URL = "https://www.kaggle.com/api/v1/datasets/download/ivannikolov/longterm-thermal-drift-dataset/"
MEDIA = Path("workspace/media/ltd/annotated/testing")
MONTHS = {"Jan Month": "jan", "Apr Month": "apr", "Aug Month": "aug"}
YOLO = "workspace/checkpoints/yolo/yolo26s.pt"
SAM3 = "workspace/checkpoints/sam3/sam3.pt"
PERSON = {"person": "person"}             # SAM3, scored against the dataset's boxes
LOOK = {"car": "car", "bicycle": "bicycle"}  # SAM3, not scored (LTD labels pedestrians only): for a look
OVERSHOOT = 0.01  # a labelImg box may poke past the edge by a pixel; more than this is refused

m = Master("workspace/store")


def existing(step: str, inputs: list[str], **config) -> str | None:
    """The latest run of `step` on exactly these inputs whose config holds these values."""
    for run_id, cfg in m.sql("SELECT run_id, config FROM runs WHERE step = ? AND inputs = ? ORDER BY run_id DESC",
                             [step, inputs]).fetchall():
        if all(json.loads(cfg).get(k) == v for k, v in config.items()):
            return run_id
    return None


def download() -> None:
    names = (HERE / "files_testing.txt").read_text().split("\n")
    names = [n for n in names if n]

    def fetch(name: str) -> None:
        """One file; Kaggle spends about 10 s on each redirect, hence the threads. Written to a
        temporary name first, so a stopped download never leaves half a file under the real one."""
        target = MEDIA / MONTHS[name.split("/")[2]] / name.rsplit("/", 1)[1]
        if target.exists():
            return
        target.parent.mkdir(parents=True, exist_ok=True)
        for attempt in range(5):  # Kaggle answers 404 now and then under parallel load; the same file loads on retry
            try:
                with urllib.request.urlopen(URL + urllib.parse.quote(name, safe=""), timeout=120) as r:
                    data = r.read()
                break
            except urllib.error.HTTPError as e:
                if attempt == 4:
                    raise RuntimeError(f"{name}: HTTP {e.code} after 5 attempts") from e
                time.sleep(5 * 2 ** attempt)
        part = target.with_name(target.name + ".part")
        part.write_bytes(data)
        part.rename(target)

    with ThreadPoolExecutor(max_workers=8) as pool:
        for _ in pool.map(fetch, names):  # re-raises the first failure
            pass
    print("DOWNLOADED", len(names), "files under", MEDIA, flush=True)


def ltd_name(path: Path) -> dict:
    """20210401_clip_31_1333_img_115.jpg: day, clip number, clip start HHMM, frame in the clip."""
    day, _, _, hhmm, _, _ = path.stem.split("_")
    return {"site": "ltd/aalborg-harbour", "camera": "thermal",
            "started_at": datetime.strptime(day + hhmm, "%Y%m%d%H%M")}


def truth(frames, month: str):
    """The dataset's pedestrian boxes on every frame of `frames` (one month's images), as class
    person. YOLO format: class cx cy w h, normalised; class 0 is the only one."""
    tid = existing("research.m7_ltd_truth", [frames.id], month=month)
    if tid:
        return m.run(tid)
    rows = m.sql("""SELECT s.media_id, s.frame_idx, d.path FROM frame_sets s JOIN media d USING (media_id)
                    WHERE s.run_id = ? ORDER BY d.path""", [frames.id]).fetchall()
    fs = {"media_id": [], "frame_idx": [], "rank": []}
    inst = {f.name: [] for f in TABLES["instances"]}
    clamped = 0
    for media_id, frame_idx, rel in rows:
        fs["media_id"].append(media_id)
        fs["frame_idx"].append(frame_idx)
        fs["rank"].append(None)
        label = (Path("workspace") / rel).with_suffix(".txt")
        if not label.exists():
            raise FileNotFoundError(f"no label file beside {rel}")
        for line in label.read_text().split("\n"):
            if not line.strip():
                continue
            c, cx, cy, w, h = line.split()
            if c != "0":
                raise ValueError(f"{label}: class {c}, but LTD labels only pedestrians (0)")
            cx, cy, w, h = map(float, (cx, cy, w, h))
            box = [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2]
            if min(box) < -OVERSHOOT or max(box) > 1 + OVERSHOOT:
                raise ValueError(f"{label}: box {box} leaves the frame by more than {OVERSHOOT}")
            fixed = [min(max(v, 0.0), 1.0) for v in box]
            clamped += fixed != box
            row = {f.name: None for f in TABLES["instances"]}
            row.update(instance_idx=len(inst["instance_idx"]), media_id=media_id, frame_idx=frame_idx,
                       x0=fixed[0], y0=fixed[1], x1=fixed[2], y1=fixed[3], **{"class": "person"})
            for k, v in row.items():
                inst[k].append(v)
    with m.writer(step="research.m7_ltd_truth", inputs=[frames.id],
                  config={"month": month, "clamped": clamped}) as w:
        w.write("frame_sets", pa.table(fs, schema=TABLES["frame_sets"]))
        w.write("instances", pa.table(inst, schema=TABLES["instances"]))
    print("TRUTH", month, len(rows), "frames", len(inst["instance_idx"]), "boxes", clamped, "clamped", flush=True)
    return m.run(w.run_id)


def cpu() -> dict:
    out = {}
    for month in MONTHS.values():
        folder = MEDIA / month
        rel = m.layout.relative_media_path(folder)
        found = m.sql("SELECT run_id FROM runs WHERE step = 'core.ingest' AND config->>'source' = ?", [rel]).fetchall()
        ing = m.run(found[0][0]) if found else core.ingest(m, folder, split="test", describe=ltd_name)
        sid = existing("core.sample", [ing.id], fps=1)
        frames = m.run(sid) if sid else core.sample(m, ing, fps=1)
        labels = truth(frames, month)
        eid = existing("export.coco", [labels.id], classes=["person"])
        gt = m.run(eid) if eid else export.coco(m, labels, classes=["person"])
        out[month] = {"frames": frames, "labels": labels, "gt": gt}
        print("MONTH", month, "INGEST", ing.id, "FRAMES", frames.id, "TRUTH", labels.id, "EXPORT", gt.id, flush=True)
    return out


def gpu(c: dict) -> None:
    for month, r in c.items():
        frames, gt = r["frames"], r["gt"]
        preds = {}
        for size in (640, 1280):
            pid = existing("yolo.predict", [frames.id], classes=["person"], imgsz=size)
            preds[f"stock person @{size}"] = m.run(pid) if pid else yolo.predict(
                m, YOLO, frames, imgsz=size, classes=["person"])
        sid = existing("sam3.concept", [frames.id], prompts=PERSON)
        preds["sam3 person"] = m.run(sid) if sid else sam3.concept(m, frames, prompts=PERSON, checkpoint=SAM3,
                                                                   score_floor=0.1, masks=False)
        lid = existing("sam3.concept", [frames.id], prompts=LOOK)
        look = m.run(lid) if lid else sam3.concept(m, frames, prompts=LOOK, checkpoint=SAM3,
                                                   score_floor=0.1, masks=False)
        print("LOOK", month, look.id, flush=True)
        for name, run in preds.items():
            ev = evaluate.coco(m, run, gt, tags={"m7": "probe", "month": month, "what": name})
            print("EVAL", month, name, run.id, ev.id, flush=True)


if __name__ == "__main__":
    stage = sys.argv[1:]
    if stage == ["download"]:
        download()
    elif stage in (["cpu"], ["gpu"]):
        ctx = cpu()
        if stage == ["gpu"]:
            gpu(ctx)
    else:
        raise SystemExit("usage: probe.py download | cpu | gpu")
