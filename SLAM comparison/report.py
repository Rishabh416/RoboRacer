"""Score the runs in output/runs: results.csv, results.png and a table.

    uv run --project roboracer_sim --with matplotlib python "SLAM comparison/report.py"
"""

import csv
import re
from collections import defaultdict
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from layouts import LAYOUTS  # noqa: E402

HERE = Path(__file__).resolve().parent
CARS = (("lidar", "Lidar only", "#f47230"), ("fusion", "Vision + lidar", "#257de0"),
        ("vision", "Vision only", "#00b894"))
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"


def load():
    """{(track, car, extra setting): {seed: run}}; the shared drives are split into their SLAMs."""
    runs = defaultdict(dict)
    for path in sorted((HERE / "output" / "runs").glob("*.npz")):
        track, car, seed, extra = re.fullmatch(
            r"(\w+?)_(lidar|fusion|vision|stock|same)_s(\d+)_?(\w*)", path.stem).groups()
        r = np.load(path)
        gap = np.linalg.norm(r["estimate"][..., :2] - r["truth"][:, None, :2], axis=2)
        for k, name in enumerate(r["names"]):
            runs[track, f"same {name}" if car == "same" else car, extra][int(seed)] = dict(
                error=gap[:, k], laps=float(r["progress"][-1] / r["lap"]), code=int(r["code"]),
                time=len(gap) * float(r["dt"]))
    return runs


def main():
    runs = load()
    rows = []
    for (track, car, extra), group in runs.items():
        for seed, r in sorted(group.items()):
            rows.append(dict(track=track, car=car, setting=extra or "realistic", run=seed,
                             result="crashed" if r["code"] > 0 else "too slow" if r["code"] else "finished",
                             laps=f"{r['laps']:.2f}", mean_error_m=f"{r['error'].mean():.3f}",
                             max_error_m=f"{r['error'].max():.3f}"))
    with (HERE / "output" / "results.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, rows[0])
        writer.writeheader()
        writer.writerows(rows)

    print("track                car            setting   finished  laps before the end    mean error m (max)")
    for (track, car, extra), group in sorted(runs.items(), key=lambda g: (g[0][2], list(LAYOUTS).index(g[0][0]), g[0][1])):
        g = list(group.values())
        print(f"{track:20} {car:14} {extra or 'realistic':9} {sum(not r['code'] for r in g):2} of {len(g):2}  "
              f"{' '.join(f'{r["laps"]:.1f}' for r in g):50} {np.mean([r['error'].mean() for r in g]):6.2f} "
              f"({max(r['error'].max() for r in g):.2f})")

    plt.rcParams.update({"font.family": "Segoe UI", "font.size": 12, "text.color": INK,
                         "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": INK,
                         "axes.edgecolor": GRID, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.spines.left": False})
    figure, (left, right) = plt.subplots(1, 2, figsize=(14, 6.6), dpi=140, sharey=True, facecolor="white")
    for t, track in enumerate(LAYOUTS):
        for c, (car, label, color) in enumerate(CARS):
            y = t + (c - 1) * 0.25
            g = runs[track, car, ""]
            done = sum(not r["code"] for r in g.values())
            left.barh(y, done, 0.21, color=color, label=label if t == 0 else None)
            left.text(done + 0.15, y, f"{done} of {len(g)}", va="center", fontsize=10.5, color=INK)
            errors = [r["error"].mean() for r in runs[track, f"same {car}", ""].values()]
            right.plot(errors, [y] * len(errors), "o", ms=6, color=color, alpha=0.45, mew=0)
            middle = np.median(errors)
            right.plot(middle, y, "o", ms=10, color=color, mec="white", mew=2)
            right.annotate(f"{middle:.2f} m" if middle < 10 else f"{middle:.0f} m", (max(errors), y), (9, 0),
                           textcoords="offset points", va="center", fontsize=10.5, color=INK)
    left.set_yticks(range(len(LAYOUTS)), [v[0] for v in LAYOUTS.values()])
    left.invert_yaxis()
    left.set_xlim(0, 11.5)
    left.set_xticks(range(0, 11, 2))
    left.set_title("Runs that finished 3 laps, steering by their own SLAM", loc="left", weight="bold", fontsize=13, pad=34)
    right.set_xscale("log")
    right.set_xlim(0.008, 40)
    right.set_xticks((0.01, 0.1, 1, 10), ("1 cm", "10 cm", "1 m", "10 m"))
    right.set_title("Average position error on the same drives", loc="left", weight="bold", fontsize=13, pad=34)
    right.set_xlabel("each small dot is one drive, the large one is the middle drive (log scale)")
    left.legend(loc="lower left", bbox_to_anchor=(-0.01, 1.0), ncols=3, frameon=False)
    for axis in (left, right):
        axis.tick_params(length=0)
        axis.grid(axis="x", color=GRID, lw=0.8)
        axis.set_axisbelow(True)
    figure.tight_layout(w_pad=3)
    figure.savefig(HERE / "output" / "results.png")


if __name__ == "__main__":
    main()
