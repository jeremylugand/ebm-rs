"""Plot the scaling runs (needs matplotlib) into docs/scaling.svg.

.venv/bin/python scripts/plot_scaling.py target/bench_rust.jsonl target/bench_python_parallel.jsonl
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

MODELS = {"binary": "#2a6fdb", "multiclass": "#e07b00", "breast_cancer": "#2e9d5b"}
OUT = Path(__file__).resolve().parent.parent / "docs" / "scaling.svg"

recs = []
for path in sys.argv[1:]:
    with open(path) as f:
        recs.extend(json.loads(line) for line in f)
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
panels = [
    ("scaling_batch", "100k-row batch: rows per second"),
    ("scaling_single", "Single-row calls: rows per second"),
]
for ax, (mode, title) in zip(axes, panels, strict=True):
    for model, color in MODELS.items():
        for impl, style in [("rust", "-"), ("interpret (processes)", "--")]:
            pts = sorted(
                (r["threads"], r["rows"] / r["seconds_per_call"])
                for r in recs
                if r["mode"] == mode and r["model"] == model and r["impl"] == impl
            )
            if pts:
                label = f"{model} ({'ebm-rs' if impl == 'rust' else 'interpret'})"
                ax.plot(*zip(*pts, strict=True), style, marker="o", ms=4, color=color, label=label)
    ax.set_yscale("log")
    ax.set_xlabel("threads (ebm-rs) / processes (interpret)")
    ax.set_title(title)
    ax.axvline(4, color="#999", lw=0.8, ls=":")
    ax.text(4.1, ax.get_ylim()[0] * 1.3, "4 performance cores", fontsize=8, color="#666")
    ax.grid(True, which="major", alpha=0.3)
    ax.set_xticks([1, 2, 4, 6, 8, 10])
axes[1].legend(fontsize=7.5, loc="center right")
fig.suptitle(
    "Apple M5 (4 performance + 6 efficiency cores). Solid: ebm-rs, dashed: interpret", fontsize=10
)
fig.tight_layout()
fig.savefig(OUT)
print(f"wrote {OUT}")
