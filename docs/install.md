# Installing Rin

Rin runs on Linux (developed on WSL2 with one 16 GB GPU). This page sets up the **core environment** (the store, ingest, sampling, curation) and, in sections 6 to 9, the DINOv3 and SAM3 environments, the YOLO environment and the EmbeddingGemma 2 environment. The check page, where a person answers boxes, needs nothing beyond the core environment and a browser. Each model gets its own separate environment, added to this page when its servant is built.

## What you need first

| Tool | Why | Check |
|---|---|---|
| git | Rin and the vendor engines are git repos | `git --version` |
| [uv](https://docs.astral.sh/uv/) | Creates and fills every Rin environment | `uv --version` |
| curl | Only for downloading the MEVA dataset | `curl --version` |

uv downloads the right Python (3.12) by itself. Video decoding comes from PyAV, which ships its own FFmpeg libraries, so the core needs no system FFmpeg.

## 1. Get the code

```bash
git clone --recurse-submodules <repo-url> Rin
cd Rin
```

Already cloned without `--recurse-submodules`? Run `git submodule update --init` to fetch `vendors/`.

## 2. Create the core environment

```bash
uv sync
```

This reads `pyproject.toml` (what Rin needs) and `uv.lock` (the exact versions last tested), creates `.venv/`, and installs Rin itself in editable mode: a change in `src/` takes effect without reinstalling. Run it again after pulling changes; it only installs what changed.

Run anything inside the environment with `uv run`, e.g. `uv run python` or `uv run jupyter lab`.

## 3. Check it works

```bash
uv run pytest
```

Pass: every test passes, in a few seconds. The tests make their own tiny videos, so they need no data or GPU.

## 4. Get the data

```bash
bash dev/scripts/pull_meva.sh
```

Downloads the MEVA slice (about 5.3 GB) into `workspace/media/meva/`. Files already on disk are skipped. What the slice is and why: [dev/notes/heavy_data.md](../dev/notes/heavy_data.md).

## 5. First use

```python
from datetime import datetime
from rin import Master, core

def meva_name(path):            # MEVA keeps camera and start time in the filename
    day, start, _end, site, camera, _rest = path.name.split(".", 5)
    return {"site": site, "camera": camera,
            "started_at": datetime.strptime(f"{day} {start}", "%Y-%m-%d %H-%M-%S")}

m = Master("workspace/store")
pool = core.ingest(m, "workspace/media/meva/pool", split="pool", describe=meva_name)
frames = core.sample(m, pool, fps=2)

m.sql("SELECT camera, count(*) AS clips, sum(n_frames) AS frames FROM media GROUP BY camera").df()
```

Ingesting the 24 pool clips decodes every frame once, which took about 100 s on this machine. Everything Rin writes goes to `workspace/store/`. Once it holds a person's work (a `human.annotate` run), never delete it to start over: only its frame cache, `store/frames/`, is safe to delete. Back up a person's work after each labelling session: `bash dev/scripts/backup_human_runs.sh` writes the human runs, the checks' answers (filed or not) and the research pages' answer files to a dated archive to `workspace/backups/` (it survives a deleted store, not a broken disk; pass a folder to put it elsewhere). What each call does, and the rules behind it: [core.md](core.md).

## 6. The DINOv3 environment (GPU)

`dinov3.embed` runs its model in a separate environment, defined in `src/rin/servants/dinov3/pyproject.toml` (PyTorch built for CUDA 13.0, `transformers`). The first `embed` call creates it; to create it ahead of time:

```bash
uv sync --locked --project src/rin/servants/dinov3
```

Check: `src/rin/servants/dinov3/.venv/bin/python -c "import torch; print(torch.cuda.is_available())"` prints `True`. If it prints `False`, the NVIDIA driver doesn't support CUDA 13.0; `nvidia-smi` shows the version it supports.

The weights load from the Hugging Face cache. DINOv3 is gated: accept its licence on the [model page](https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m), run `hf auth login` once, then `hf download facebook/dinov3-vitl16-pretrain-lvd1689m`.

## 7. The SAM3 environment (GPU)

`sam3.concept` runs SAM3 in a separate environment, defined in `src/rin/servants/sam3/pyproject.toml`: the user's engine `vendors/sam3_engine` (installed editable, so it runs the submodule's code), PyTorch for CUDA 13.0, and `numpy<2`, which the engine needs and the core can't share. Fetch the engine, then create the environment (the first `concept` call also creates it):

```bash
git submodule update --init vendors/sam3_engine
uv sync --locked --project src/rin/servants/sam3
```

Check: `src/rin/servants/sam3/.venv/bin/python -c "import torch, sam3_engine; print(torch.cuda.is_available())"` prints `True`.

The checkpoint is not downloaded by Rin: put `sam3.pt` from [facebook/sam3](https://huggingface.co/facebook/sam3) (gated: accept the licence first) in `workspace/checkpoints/sam3/`, and pass its path to `concept`.

**For `sam3.stream`** (frames fed as if live), the environment also carries the engine's `streaming` extra (Transformers' port of SAM 3, pinned in the lock), and two one-time steps need the network:
1. The Hugging Face model: `hf download facebook/sam3` (into the Hugging Face cache, 3.3 GB). Then link it into the workspace without copying, with the commit it came from: `workspace/checkpoints/sam3/sam3-hf/` holds a `REVISION` file (the 40-character commit, `cat ~/.cache/huggingface/hub/models--facebook--sam3/refs/main`) and one symlink per file of `~/.cache/huggingface/hub/models--facebook--sam3/snapshots/<commit>/`. `sam3.stream` refuses a `model.safetensors` that isn't such a link, since the cache's file name is the weights' SHA-256, recorded in the run.
2. The mask post-processing kernel: `src/rin/servants/sam3/.venv/bin/python -c "import sam3_engine; sam3_engine.prefetch_streaming_kernel()"`. The engine never downloads at run time and refuses to load the streaming model without it.

## 8. The YOLO environment (GPU)

`yolo.train` runs Ultralytics in a separate environment, defined in `src/rin/servants/yolo/pyproject.toml` (Ultralytics, PyTorch for CUDA 13.0). The first `train` call creates it; to create it ahead of time:

```bash
uv sync --locked --project src/rin/servants/yolo
```

Check: `src/rin/servants/yolo/.venv/bin/python -c "import torch, ultralytics; print(torch.cuda.is_available())"` prints `True`.

Stock checkpoints live in `workspace/checkpoints/yolo/` (e.g. `yolo26s.pt`); pass the file to `train`. The job runs in that folder, where Ultralytics' mixed-precision check looks for `yolo26n.pt`: keep `yolo26n.pt` there, or Ultralytics downloads it into the folder on the first run.

## 9. The EmbeddingGemma 2 environment (GPU)

`gemma.embed` runs the user's engine `vendors/gemma_emb_engine` (installed editable) in a separate environment, defined in `src/rin/servants/gemma/pyproject.toml`: the engine needs `sentence-transformers` 6.1 or newer and `transformers` 5.19 or newer, which no other job shares. Fetch the engine, create the environment, and download the weights at the commit the engine pins:

```bash
git submodule update --init vendors/gemma_emb_engine
uv sync --locked --project src/rin/servants/gemma
hf download google/embeddinggemma-2 --revision f9972ac22e696a105c482202646979e33e4b5a1e
```

Check: `src/rin/servants/gemma/.venv/bin/python -c "import torch, embeddinggemma_engine; print(torch.cuda.is_available())"` prints `True`.

## 10. The BoxMOT environment

`boxmot.track` links a detection run's boxes into tracks with BoxMOT, an upstream repo vendored unchanged in `vendors/boxmot`, in a separate environment defined in `src/rin/servants/boxmot/pyproject.toml`. ByteTrack runs on the CPU with no model. BotSort also needs a ReID model, BoxMOT's stock OSNet, fetched once into the workspace (BoxMOT itself would write it into `vendors/boxmot`, which stays unchanged):

```bash
uv run --project src/rin/servants/boxmot python -I -c "from pathlib import Path; from boxmot.resources.download import download_file; download_file('https://drive.google.com/uc?id=1sSwXSUlj4_tHZequ_iZ8w_Jh0VaRQMqF', Path('workspace/checkpoints/boxmot/osnet_x0_25_msmt17.pt'))"
sha256sum workspace/checkpoints/boxmot/osnet_x0_25_msmt17.pt  # 6f57607fed9f502b9efed546108132ee715df5a5b6e6932c6269bacb47f59f99
```
 The first `track` call creates it; to create it ahead of time:

```bash
git submodule update --init vendors/boxmot
uv sync --locked --project src/rin/servants/boxmot
```

Check: `src/rin/servants/boxmot/.venv/bin/python -c "import boxmot; print(boxmot.__version__)"` prints a version.

BoxMOT is AGPL-3.0: Rin uses it to make labels for research, not inside anything shipped.
