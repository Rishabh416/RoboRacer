"""Score the runs in output/runs: a table, comparison.png and comparison.csv.

    uv run --project roboracer_sim --with matplotlib python RaceTest/compare.py
"""

import csv
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from track import middle_line  # noqa: E402

HERE = Path(__file__).resolve().parent
# lidar30 and lidar10 trust their steady-speed guess more, chosen by looking at this very track.
CARS = (("lidar", "LiDAR SLAM", "#f47230"), ("lidar30", "LiDAR, retuned (3 cm)", "#00b894"),
        ("lidar10", "LiDAR, retuned (1 cm)", "#6a4ce2"), ("vision", "Vision + LiDAR", "#257de0"))
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
LOST = 0.85  # metres: an estimate off by half the track's width is no use for driving


def load(car):
    files = sorted((HERE / "output" / "runs").glob(f"race_track_{car}_3ms_n10_s*.npz"),
                   key=lambda f: int(f.stem.rsplit("s", 1)[1]))
    return {int(f.stem.rsplit("s", 1)[1]): np.load(f) for f in files}


def score(run, line):
    truth, estimate = run["truth"], run["estimate"]
    gap = estimate[:, :2] - truth[:, :2]
    error = np.linalg.norm(gap, axis=1)
    c, s = np.cos(truth[:, 2]), np.sin(truth[:, 2])
    middle = np.array([np.linalg.norm(line - p, axis=1).min() for p in truth[:, :2]])
    laps = run["progress"] / float(run["lap"])
    dt = float(run["dt"])
    crossings = [np.argmax(laps >= k) * dt for k in range(1, int(laps[-1] + 0.02) + 1)
                 if (laps >= k).any()]
    if int(run["code"]) == 0 and len(crossings) < int(run["laps"]):
        crossings.append(len(laps) * dt)
    return dict(
        laps=float(laps[-1]), crashed=int(run["code"]) != 0, error=error, at=laps,
        mean=error.mean(), p95=np.percentile(error, 95), worst=error.max(),
        along=np.abs(c * gap[:, 0] + s * gap[:, 1]).mean(),
        across=np.abs(c * gap[:, 1] - s * gap[:, 0]).mean(),
        middle=middle.mean(), middle_worst=middle.max(),
        lap_times=np.diff([0, *crossings]))


def main():
    line = middle_line("race_track")
    runs = {car: load(car) for car, _, _ in CARS}
    scores = {car: {k: score(r, line) for k, r in runs[car].items()} for car in runs}
    rows = []
    for car, label, _ in CARS:
        for seed, s in scores[car].items():
            rows.append({
                "car": label, "run": seed, "laps driven": f"{s['laps']:.2f}",
                "result": "crashed" if s["crashed"] else "finished",
                "error mean (m)": f"{s['mean']:.3f}", "error 95% (m)": f"{s['p95']:.3f}",
                "error max (m)": f"{s['worst']:.3f}", "along track (m)": f"{s['along']:.3f}",
                "across track (m)": f"{s['across']:.3f}", "off middle mean (m)": f"{s['middle']:.3f}",
                "off middle max (m)": f"{s['middle_worst']:.3f}",
                "lap times (s)": " ".join(f"{t:.1f}" for t in s["lap_times"])})
    with (HERE / "output" / "comparison.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, rows[0])
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print("  ".join(f"{k}: {v}" for k, v in row.items() if k != "car"), "|", row["car"])

    plt.rcParams.update({"font.family": "Segoe UI", "font.size": 11, "text.color": INK,
                         "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
                         "axes.edgecolor": GRID, "axes.spines.top": False,
                         "axes.spines.right": False})
    figure = plt.figure(figsize=(16, 7.2), dpi=140, facecolor="white")
    grid = figure.add_gridspec(2, 4, height_ratios=(1, 1.6), hspace=0.12, wspace=0.08)
    first = None
    for k, (car, label, color) in enumerate(CARS):
        axis = figure.add_subplot(grid[0, k])
        axis.plot(*np.vstack((line, line[:1])).T, color=GRID, lw=11, zorder=0)
        for run in runs[car].values():
            axis.plot(*run["truth"][:, :2].T, color=color, lw=0.8, alpha=0.6)
            if int(run["code"]):
                axis.plot(*run["truth"][-1, :2], "x", color=INK, ms=9, mew=2.2, zorder=5)
        done = sum(not s["crashed"] for s in scores[car].values())
        axis.set_title(f"{label}\n{done} of {len(runs[car])} runs finished", loc="left",
                       weight="bold", fontsize=12, pad=12)
        axis.plot(*line[0], "o", color=INK, ms=5)
        axis.annotate("start", line[0], (0, 7), textcoords="offset points", ha="center",
                      color=MUTED, fontsize=9)
        axis.set_aspect("equal")
        axis.axis("off")

        axis = first = figure.add_subplot(grid[1, k], sharey=first)
        for s in scores[car].values():
            axis.plot(s["at"], np.maximum(s["error"], 1e-3), color=color, lw=0.9, alpha=0.7)
            if s["crashed"]:
                axis.plot(s["at"][-1], s["error"][-1], "x", color=INK, ms=9, mew=2.2, zorder=5)
        axis.set_yscale("log")
        axis.set_ylim(1e-3, 10)
        axis.set_yticks((0.001, 0.01, 0.1, 1, 10), ("1 mm", "1 cm", "10 cm", "1 m", "10 m"))
        axis.tick_params(labelleft=k == 0)
        axis.axhline(LOST, color=MUTED, lw=1, ls="--")
        axis.set_xlim(0, 5.05)
        axis.grid(axis="y", color=GRID, lw=0.8)
        axis.set_axisbelow(True)
        axis.set_xlabel("laps driven")
        if k == 0:
            axis.set_title("Error in the car's own position", loc="left", fontsize=11)
            axis.text(5, LOST * 1.1, "half the track width", color=MUTED, ha="right", fontsize=9)
    figure.text(0.125, -0.01, "x = crash. Every run: 5 laps at up to 3 m/s, same line and driver, "
                "steering only by its own estimate.", color=MUTED)
    figure.savefig(HERE / "output" / "comparison.png", bbox_inches="tight")


if __name__ == "__main__":
    main()
