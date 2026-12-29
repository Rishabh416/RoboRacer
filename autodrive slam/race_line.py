"""Find the racing line on a SLAM map with our race line optimizer: python race_line.py icra|iros

"Race Line Optimizer/optimize.py" (TUM's minimum curvature line) looks for the line sideways from
a reference line. In these hairpins the middle of the track bends too tightly for that, so it runs
several times, each time with the line it found last as the new reference.

Reads output/<track>/slam_map.npz and middle.csv, writes output/<track>/race_line.csv and .png
"""

import subprocess
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
from scipy.spatial import cKDTree

from car import LIMITS, MARGIN, body
from make_map import HERE, capped, evenly, sides, solid, widths_along
from racing import RaceLine

ROOT = HERE.parent
ROUNDS = 4


def clearance(line, walls):
    """Metres between the car's body, driving along the line, and the nearest wall."""
    ahead, _ = sides(line)
    heading = np.arctan2(ahead[:, 1], ahead[:, 0])
    tree = cKDTree(walls)
    return np.array([tree.query(body(np.r_[p, h]))[0].min() for p, h in zip(line, heading)])


def main():
    track = sys.argv[1]
    folder, name = HERE / "output" / track, f"autodrive_{track}"
    target = ROOT / "Race Line Optimizer" / "output" / name
    target.mkdir(parents=True, exist_ok=True)
    walls = solid(np.load(folder / "slam_map.npz")["points"])
    line = np.loadtxt(folder / "middle.csv", delimiter=",")[:, :2]
    best = None
    for turn in range(ROUNDS):
        for share in (0.8, 0.7, 0.6, 0.5):
            widths = capped(line, widths_along(line, walls), share)
            np.savetxt(target / "track.csv", np.column_stack((line, widths)), "%.4f", ",",
                       header="x_m,y_m,w_tr_right_m,w_tr_left_m")
            done = subprocess.run(
                ["uv", "run", "-q", "Race Line Optimizer/optimize.py", "--track", name,
                 "--margin", str(MARGIN), "--corner", str(LIMITS.sideways),
                 "--accel", str(LIMITS.accelerate), "--brake", str(LIMITS.brake),
                 "--top-speed", str(LIMITS.top_speed), "--only", "mincurv"],
                cwd=ROOT, capture_output=True, text=True)
            if done.returncode == 0:
                break
            print("  widths capped at", share, "failed:", done.stderr.strip().splitlines()[-1])
        else:
            break
        found = np.loadtxt(target / "race_line.csv", delimiter=",")[:, 1:3]
        line = evenly(found)
        plan, room = RaceLine(found, LIMITS), clearance(line, walls).min()
        print(f"{track} round {turn + 1}: planned lap {plan.lap_time:.2f} s, {plan.length:.1f} m, "
              f"tightest radius {1 / np.abs(plan.bend).max():.2f} m, top speed "
              f"{plan.speed.max():.1f} m/s, body at least {100 * room:.0f} cm from a wall", flush=True)
        if room > 0.05 and (best is None or plan.lap_time < best.lap_time):
            best, keep = plan, found
    np.savetxt(folder / "race_line.csv", keep, "%.5f", ",", header="x_m,y_m")
    middle = RaceLine(np.loadtxt(folder / "middle.csv", delimiter=",")[:, :2], LIMITS)
    print(f"{track}: racing line {best.lap_time:.2f} s, middle of the track {middle.lap_time:.2f} s")

    fig, ax = plt.subplots(figsize=(13, 7), dpi=130)
    ax.plot(*walls[::3].T, ".", color="#22262b", ms=1)
    ax.plot(*middle.xy.T, "--", color="#9aa3ad", lw=1, label="Middle of the track")
    pieces = LineCollection(np.stack((best.xy, np.roll(best.xy, -1, axis=0)), 1), cmap="viridis", lw=3)
    pieces.set_array(best.speed)
    ax.add_collection(pieces)
    fig.colorbar(pieces, label="Planned speed (m/s)", shrink=0.7)
    ax.set_aspect("equal")
    ax.set_title(f"{track.upper()} 2026: racing line on the SLAM map, planned lap {best.lap_time:.2f} s")
    ax.legend(loc="upper right")
    fig.savefig(folder / "race_line.png", bbox_inches="tight")


if __name__ == "__main__":
    main()
