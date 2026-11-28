#!/usr/bin/env bash
# Download NVIDIA's Physical AI Smart Spaces labels (CC BY 4.0), pinned to one revision (see dev/notes/heavy_data.md).
# No arguments: labels and calibration (ground_truth.json + calibration.json) for every labelled scene.
# With scene paths, e.g. `pull_smartspaces.sh MTMC_Tracking_2025/val/Warehouse_015`: that scene's videos/*.mp4.
# Re-runnable: files already on disk are skipped. Needs only curl.
# Skips 2026's Cosmos Transfer re-renderings (001/003/005/007/021/024): same cameras and labels as their source scene.
# 2025 and 2026 test scenes ship without labels.
set -euo pipefail
REV=d38193be60906679124732a4be9a6516821e2bed
BASE=https://huggingface.co/datasets/nvidia/PhysicalAI-SmartSpaces/resolve/$REV
D="$(cd "$(dirname "$0")/../.." && pwd)/workspace/media/smartspaces/$REV"

get() { # path inside the dataset
  f="$D/$1"; mkdir -p "$(dirname "$f")"
  [ -s "$f" ] && { echo "skip $1"; return; }
  curl -sL --fail -o "$f.part" "$BASE/$1" && mv "$f.part" "$f" && echo "ok $1"
}

if [ $# -gt 0 ]; then
  for scene in "$@"; do
    files=$(curl -s --fail "https://huggingface.co/api/datasets/nvidia/PhysicalAI-SmartSpaces/tree/$REV/$scene/videos" \
      | grep -oP '"path":"\K[^"]+\.mp4')
    [ -n "$files" ] || { echo "no videos listed for $scene" >&2; exit 1; }
    for f in $files; do get "$f"; done
  done
  echo DONE; exit 0
fi

S2025="train/Warehouse_000 train/Warehouse_001 train/Warehouse_002 train/Warehouse_003 train/Warehouse_004
train/Warehouse_005 train/Warehouse_006 train/Warehouse_007 train/Warehouse_008 train/Warehouse_009 train/Warehouse_010
train/Warehouse_011 train/Warehouse_012 train/Warehouse_013 train/Warehouse_014 val/Hospital_000 val/Lab_000
val/Warehouse_015 val/Warehouse_016"
S2026="train/Warehouse_000 train/Warehouse_002 train/Warehouse_004 train/Warehouse_006 train/Warehouse_008
train/Warehouse_009 train/Warehouse_010 train/Warehouse_011 train/Warehouse_012 train/Warehouse_013 train/Warehouse_014
train/Warehouse_015 train/Warehouse_016 train/Warehouse_017 train/Warehouse_018 train/Warehouse_019 val/Warehouse_020
val/Warehouse_022"

for s in $S2025; do for f in ground_truth.json calibration.json; do get "MTMC_Tracking_2025/$s/$f"; done; done
for s in $S2026; do for f in ground_truth.json calibration.json; do get "MTMC_Tracking_2026/$s/$f"; done; done
echo DONE
