"""M7 step 4: the curve, AP50 on the checked test against frames, both methods and stock -> curve.png.

    uv run --project src/rin/servants/yolo python dev/research/m7_students/plot.py   # matplotlib lives there
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE, DATA = Path(__file__).parent, Path("workspace/research/m7_students")
SERIES = [("random_turns", "random in turns", "#257de0", "o"),   # dataviz default palette, fixed order
          ("people_turns", "people in turns", "#f47230", "s")]
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
SAM3 = 0.906  # 3a, an upper bound (the check started from its boxes)

r = json.loads((DATA / "report.json").read_text())
budgets = sorted({int(k.split()[1]) for k in r["seeds"]})
fig, ax = plt.subplots(figsize=(8, 5.2), dpi=150)
for key, label, color, marker in SERIES:
    y = [r["points"]["all"][f"{key} {n}"] for n in budgets]
    lo = [r["spread"][f"{key} {n}"][0] for n in budgets]
    hi = [r["spread"][f"{key} {n}"][1] for n in budgets]
    ax.fill_between(budgets, lo, hi, color=color, alpha=0.12, lw=0)
    ax.plot(budgets, y, color=color, lw=2, marker=marker, ms=8, mec="white", mew=1.5, label=f"{label} (mean of 3 seeds)")
    for n in budgets:
        ax.scatter([n] * 3, r["seeds"][f"{key} {n}"], s=10, color=color, alpha=0.5, lw=0, zorder=1)
stock = r["points"]["all"]["stock@640"]
ax.axhline(stock, color=MUTED, lw=1, ls="--")
ax.text(budgets[0], stock + 0.008, f"stock yolo26s @640: {stock:.3f}", color=MUTED, fontsize=8)
ax.axhline(SAM3, color=MUTED, lw=1, ls=":")
ax.text(budgets[0], SAM3 + 0.006, f"SAM3, the teacher: {SAM3} (an upper bound)", color=MUTED, fontsize=8)
ax.set_xscale("log")
ax.set_xticks(budgets, [str(n) for n in budgets])
ax.minorticks_off()
ax.set_ylim(0.55, 0.97)
ax.set_xlabel("training frames (SAM3's labels, unchecked)", color=TEXT)
ax.set_ylabel("AP50 on the 312 checked test frames", color=TEXT)
ax.set_title("LTD thermal, person: students against stock (bands: 95% from resampling the 24 test clips)",
             color=TEXT, fontsize=10, loc="left", pad=12)
ax.grid(color=GRID, lw=0.6)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
for s in ("left", "bottom"):
    ax.spines[s].set_color(MUTED)
ax.tick_params(colors=MUTED)
ax.legend(loc="lower right", frameon=False, fontsize=8)
fig.tight_layout()
fig.savefig(HERE / "curve.png", facecolor="white")
print("WROTE", HERE / "curve.png")
