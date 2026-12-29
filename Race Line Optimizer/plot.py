"""Draw the race line against the middle line, from the laps drive.py recorded.

    uv run --project roboracer_sim --with matplotlib python "Race Line Optimizer/plot.py"
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

FOLDER = Path(__file__).resolve().parent / "output" / (sys.argv[1] if len(sys.argv) > 1 else "race_track")
LINES = {"race_line": ("Race line", "#257de0"), "middle": ("Track middle", "#f47230")}
INK, SOFT, GRID = "#191919", "#666666", "#e4e4e4"


def main():
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 10, "text.color": INK,
                         "axes.edgecolor": GRID, "axes.labelcolor": SOFT, "xtick.color": SOFT,
                         "ytick.color": SOFT})
    figure, (above, below) = plt.subplots(
        2, 1, figsize=(11, 10), height_ratios=(2.1, 1), layout="constrained")
    track = np.loadtxt(FOLDER / "track.csv", delimiter=",")
    ahead = np.roll(track[:, :2], -1, 0) - np.roll(track[:, :2], 1, 0)
    ahead /= np.linalg.norm(ahead, axis=1, keepdims=True)
    left = np.column_stack((-ahead[:, 1], ahead[:, 0]))
    for edge in (track[:, :2] + track[:, 3:4] * left, track[:, :2] - track[:, 2:3] * left):
        above.plot(*np.vstack((edge, edge[:1])).T, color="#9c9c9c", lw=1.2)
    for name, (label, color) in reversed(LINES.items()):
        run = np.load(FOLDER / f"{name}_drive.npz")
        log, times = run["log"], run["lap_times"]
        length = np.linalg.norm(np.roll(track[:, :2], -1, 0) - track[:, :2], axis=1).sum()
        best = 1 + int(np.nanargmin(times[1:]))  # the first lap starts from rest
        lap = log[(log[:, 5] >= best * length) & (log[:, 5] < (best + 1) * length)]
        text = f"{label}, best lap {times[best]:.2f} s"
        above.plot(lap[:, 0], lap[:, 1], color=color, lw=2, label=text)
        below.plot(lap[:, 5] - best * length, lap[:, 3], color=color, lw=2, label=text)
    above.set_aspect("equal")
    above.axis("off")
    above.legend(frameon=False, loc="upper center", ncols=2, bbox_to_anchor=(0.5, 1.06))
    start, on = track[0, :2], left[0] * 0.8
    above.plot(*np.array((start - on, start + on)).T, color=INK, lw=2)
    above.annotate("start", start + on, xytext=(0, -14), textcoords="offset points", ha="center",
                   color=SOFT)
    above.annotate("", start + ahead[0] * 2.2 - left[0] * 1.35, start - left[0] * 1.35,
                   arrowprops={"arrowstyle": "->", "color": SOFT})
    below.set(xlabel="Distance round the track, measured along its middle (m)",
              ylabel="Speed (m/s)", ylim=(0, 10.3), xlim=(0, length))
    below.grid(axis="y", color=GRID, lw=0.8)
    below.set_axisbelow(True)
    below.spines[["top", "right", "left"]].set_visible(False)
    figure.savefig(FOLDER / "comparison.png", dpi=150, facecolor="white")


if __name__ == "__main__":
    main()
