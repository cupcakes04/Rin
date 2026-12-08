"""M7 step 4: the curve, AP50 on the checked test against frames, both methods, stock and SAM3 -> curve.png.
Two panels: the truth as filed, and with people under 16 px as ignore regions too (report.py).

    uv run --project src/rin/servants/yolo python dev/research/m7_students/plot.py   # matplotlib lives there
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE, DATA = Path(__file__).parent, Path("workspace/research/m7_students")
SERIES = [("random_turns", "random", "#257de0", "o"),   # dataviz default palette, fixed order
          ("people_turns", "people first", "#f47230", "s")]
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"

r = json.loads((DATA / "report.json").read_text())
truths = ["as filed", f"under {r['far_px']} px ignored"]
budgets = sorted({int(k.split()[1]) for k in r["seeds"]})
fig, axes = plt.subplots(1, 2, figsize=(11, 5), dpi=150, sharey=True)
for ax, t in zip(axes, truths):
    pts = r["points"][f"{t} | all | AP50 | all"]
    for key, label, color, marker in SERIES:
        y = [pts[f"{key} {n}"] for n in budgets]
        lo = [r["spread"][f"{t} | {key} {n}"][0] for n in budgets]
        hi = [r["spread"][f"{t} | {key} {n}"][1] for n in budgets]
        ax.fill_between(budgets, lo, hi, color=color, alpha=0.12, lw=0)
        ax.plot(budgets, y, color=color, lw=2, marker=marker, ms=7, mec="white", mew=1.5, label=f"{label} (mean of 3 seeds)")
    for value, name, ls, dy in ((pts["stock@640"], "stock yolo26s @640", "--", 0.007),
                                (pts["sam3"], "SAM3, the teacher (boxes from 0.1; an upper bound)", ":", -0.016)):
        ax.axhline(value, color=MUTED, lw=1, ls=ls)
        ax.text(budgets[0], value + dy, f"{name}: {value:.3f}", color=MUTED, fontsize=7.5)
    ax.set_xscale("log")
    ax.set_xticks(budgets, [str(n) for n in budgets])
    ax.minorticks_off()
    ax.set_ylim(0.55, 1.0)
    ax.set_xlabel("training frames (SAM3's labels, unchecked)", color=TEXT)
    ax.set_title(f"truth {t}", color=TEXT, fontsize=10, loc="left")
    ax.grid(color=GRID, lw=0.6)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=MUTED)
axes[0].set_ylabel("AP50 on the 312 checked test frames", color=TEXT)
axes[1].legend(loc="lower right", frameon=False, fontsize=8)
fig.suptitle("LTD thermal, person: students against stock (bands: 95% from resampling the 24 test clips and the seeds)",
             color=TEXT, fontsize=10, x=0.01, ha="left")
fig.tight_layout()
fig.savefig(HERE / "curve.png", facecolor="white")
print("WROTE", HERE / "curve.png")
