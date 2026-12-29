"""Draw output/training.png and output/limits.png: python charts.py

training.png: average lap of every training run against the hand-tuned limits, and the crashes.
limits.png: the limits the policy chose round the track in the filmed races."""

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import policy

OUT = Path(__file__).resolve().parent / "output"
SURFACE, INK, SOFT, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
BLUE, ORANGE = "#257de0", "#f47230"
HAND_LAP = dict(icra=10.94, iros=9.13)  # s, average flying lap of the hand-tuned limits
plt.rcParams.update({"font.family": "Segoe UI", "font.size": 11, "text.color": INK,
                     "axes.edgecolor": GRID, "axes.labelcolor": SOFT, "xtick.color": SOFT,
                     "ytick.color": SOFT, "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True})


def training():
    rows, before = [], 0
    for name in ("training.csv", "training_2.csv"):
        part = list(csv.DictReader(open(OUT / name)))
        rows += [dict(r, at=before + float(r["minutes"])) for r in part]
        if name == "training.csv":
            before = max(r["at"] for r in rows)
    figure, plots = plt.subplots(2, 1, figsize=(11, 7.6), sharex=True)
    for plot, track in zip(plots, ("icra", "iros")):
        mine = [r for r in rows if r["track"] == track]
        for noisy, color, size, name in ((True, "#9ec5f4", 26, "run with exploration"),
                                         (False, BLUE, 46, "run without exploration")):
            done = [(r["at"], float(r["mean_lap"])) for r in mine if (float(r["noise"]) > 0) == noisy]
            plot.scatter(*zip(*done), s=size, color=color, edgecolors=SURFACE, linewidths=1, label=name,
                         zorder=3)
        low, high = plot.get_ylim()
        hits = [r["at"] for r in mine if r["crashed"] == "1"]
        plot.plot(hits, np.full(len(hits), high + 0.12), "|", color=ORANGE, ms=9, mew=1.4,
                  label="run ended at a wall")
        plot.axhline(HAND_LAP[track], color=SOFT, lw=1.5, ls=(0, (5, 3)), label="hand-tuned limits")
        plot.axvline(before, color=SOFT, lw=1)
        plot.set_ylim(low, high + 0.3)
        plot.set_title(f"{track.upper()} 2026", loc="left", fontsize=12, weight="bold")
        plot.set_ylabel("average flying lap (s)")
        plot.grid(axis="x", visible=False)
    plots[0].text(before, plots[0].get_ylim()[1] + 0.04, "second round: late commands, bigger crash penalty",
                  color=SOFT, fontsize=10)
    plots[1].set_xlabel("minutes of training")
    handles, names = plots[0].get_legend_handles_labels()
    figure.suptitle("Learned limits became faster than the hand-tuned ones on both tracks",
                    x=0.065, ha="left", fontsize=15, weight="bold")
    figure.legend(handles, names, loc="upper left", bbox_to_anchor=(0.055, 0.945), ncol=4, frameon=False)
    figure.tight_layout(rect=(0, 0, 1, 0.92))
    figure.savefig(OUT / "training.png", dpi=150)


def limits():
    names = ("Sideways, wide bends (m/s²)", "Sideways, hairpins (m/s²)", "Speeding up (m/s²)",
             "Braking (m/s²)", "Front wheel angle against travel (rad)")
    figure, plots = plt.subplots(5, 2, figsize=(12, 11), sharex="col", sharey="row")
    for column, track in enumerate(("icra", "iros")):
        log = np.load(OUT / track / "race.npz")
        length = log["along"].max()
        grid = np.arange(0, length, 0.5)
        for k, plot in enumerate(plots[:, column]):
            laps = []
            for lap in np.unique(log["lap"]):
                here = log["lap"] == lap
                if lap and here.sum() > 100:
                    order = np.argsort(log["along"][here])
                    laps.append(np.interp(grid, log["along"][here][order], log["limits"][here, k][order]))
            plot.fill_between(grid, np.min(laps, 0), np.max(laps, 0), color="#cde2fb", lw=0)
            plot.plot(grid, np.mean(laps, 0), color=BLUE, lw=2, label="learned, average of the laps (band: all laps)")
            plot.axhline(policy.HAND[k], color=SOFT, lw=1.5, ls=(0, (5, 3)), label="hand-tuned")
            if column == 0:
                plot.set_title(names[k], loc="left", fontsize=11)
        plots[0, column].text(1, 1.02, f"{track.upper()} 2026", transform=plots[0, column].transAxes,
                              ha="right", va="bottom", weight="bold")
        plots[-1, column].set_xlabel("metres along the racing line")
    handles, words = plots[0, 0].get_legend_handles_labels()
    figure.suptitle("The limits the policy chose in the filmed races", x=0.05, ha="left", fontsize=15,
                    weight="bold")
    figure.legend(handles, words, loc="upper left", bbox_to_anchor=(0.04, 0.965), ncol=2, frameon=False)
    figure.tight_layout(rect=(0, 0, 1, 0.945))
    figure.savefig(OUT / "limits.png", dpi=150)


if __name__ == "__main__":
    training()
    limits()
