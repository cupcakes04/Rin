"""M7 step 3: frames spared against moving appearances kept, every cut (grid.csv, dedupe.json) -> frontier.png.

    uv run --project src/rin/servants/yolo python dev/research/m7_cost/plot.py   # matplotlib lives there, not in the core env
"""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE, DATA = Path(__file__).parent, Path("workspace/research/m7_cost")
SERIES = [  # fixed categorical order (dataviz default palette, light); marker shape is the second encoding
    ("rate alone", "#257de0", "o"),
    ("rate + dedupe", "#f47230", "s"),
    ("rate + motion per frame", "#00b894", "^"),
    ("rate + motion per clip", "#f2a600", "D"),
]
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"


def family(r: dict) -> str:
    if r["dedupe"] != "none":
        return "rate + dedupe" if r["motion"] == "none" else ""
    return "rate alone" if r["motion"] == "none" else "rate + motion per clip" if r["motion"].startswith("clip") \
        else "rate + motion per frame"


rows = list(csv.DictReader((DATA / "grid.csv").open())) + [
    {k: str(v) for k, v in r.items()} for r in json.loads((DATA / "dedupe.json").read_text())]
fig, ax = plt.subplots(figsize=(8, 5.2), dpi=150)
for name, color, marker in SERIES:
    pts = [(float(r["spared"]) * 100, min(float(r["iou_moving"]), float(r["diou_moving"])) * 100)
           for r in rows if family(r) == name]
    ax.scatter(*zip(*pts), s=36 if name == "rate alone" else 22, color=color, marker=marker, label=name,
               edgecolors="white", linewidths=0.8, zorder=3 if name == "rate alone" else 2)
ax.axhline(95, color=MUTED, lw=1, ls="--", zorder=1)
ax.text(1, 95.3, "the bar: 95% of moving appearances kept", color=MUTED, fontsize=8)
for r in rows:
    if family(r) == "rate alone":
        x, y = float(r["spared"]) * 100, min(float(r["iou_moving"]), float(r["diou_moving"])) * 100
        ax.annotate(f"{r['rate']} fps alone", (x, y), xytext=(6, -14) if r["rate"] != "0.1" else (-8, -14),
                    textcoords="offset points", fontsize=8, color=TEXT, ha="left" if r["rate"] != "0.1" else "right")
pick = next(r for r in rows if r["rate"] == "0.2" and r["motion"] == "motion_block >= q0.5" and r["dedupe"] == "none")
ax.annotate("picked: 0.2 fps + motion_block ≥ median", (float(pick["spared"]) * 100,
            min(float(pick["iou_moving"]), float(pick["diou_moving"])) * 100), xytext=(48, 84), ha="left",
            textcoords="data", fontsize=8, color=TEXT, arrowprops={"arrowstyle": "-", "color": MUTED, "lw": 0.8})
ax.set_xlim(-2, 100)
ax.set_ylim(80, 101)
ax.set_xlabel("frames spared from the teacher (%)", color=TEXT)
ax.set_ylabel("moving appearances kept (%), the worse of IoU and DIoU", color=TEXT)
ax.set_title("What each cut before the teacher costs: 8 LTD pool days at 1 fps", color=TEXT, fontsize=11, loc="left", pad=12)
ax.grid(color=GRID, lw=0.6)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
for s in ("left", "bottom"):
    ax.spines[s].set_color(MUTED)
ax.tick_params(colors=MUTED)
ax.legend(loc="lower left", frameon=False, fontsize=8)
fig.tight_layout()
fig.savefig(HERE / "frontier.png", facecolor="white")
print("WROTE", HERE / "frontier.png")
