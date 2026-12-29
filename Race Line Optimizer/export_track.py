"""Write the track in the TUM optimizer's format: middle line and distance to each wall.

    uv run --project roboracer_sim python "Race Line Optimizer/export_track.py"

The middle comes from the script that generated the track, not from the simulator importer's
route. The widths are measured in the simulator's own height map, so they are what the car hits.
"""

import argparse
import sys
import tomllib
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "RaceTest"))

import track as tracks  # noqa: E402


def wall_distance(heights, low, points, directions, reach=1.2):
    """Metres from each point to the first cell taller than 5 cm, along its direction."""
    steps = np.arange(0, reach, 0.005)
    column, row = np.moveaxis(np.rint(
        (points[:, None] + steps[None, :, None] * directions[:, None] - low) / tracks.CELL
    ).astype(int), -1, 0)
    wall = heights[row.clip(0, heights.shape[0] - 1), column.clip(0, heights.shape[1] - 1)] > 0.05
    if not wall.any(1).all():
        raise SystemExit("no wall beside part of the line: line and track do not match")
    return steps[wall.argmax(1)] - tracks.CELL / 2  # the cell's near face


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--track", choices=tracks.NAMES, default="race_track")
    name = parser.parse_args().track
    if name in tracks.RED_BULL_RING:
        # No walls to measure: the simulator's own line and widths (left, right) are the edges.
        spec, line = tracks.load(name)[0], tracks.middle_line(name)
        gaps = np.linalg.norm(line[:, None] - np.asarray(
            spec.reference_line.points)[None, :, :2], axis=2)
        save(name, line, *np.asarray(spec.reference_line.widths)[gaps.argmin(1)].T)
        return
    folder = tracks.bundle(name)
    heights = np.load(folder / "heightfield.npy")
    bounds = tomllib.loads((folder / "manifest.toml").read_text())["bounds"]
    low = np.array([bounds["x"][0], bounds["y"][0]])
    line = tracks.middle_line(name)
    ahead = np.roll(line, -1, axis=0) - np.roll(line, 1, axis=0)
    ahead /= np.linalg.norm(ahead, axis=1, keepdims=True)
    left = np.column_stack((-ahead[:, 1], ahead[:, 0]))
    to_left, to_right = (wall_distance(heights, low, line, side) for side in (left, -left))
    save(name, line, to_left, to_right)


def save(name, line, to_left, to_right):
    folder = HERE / "output" / name
    folder.mkdir(parents=True, exist_ok=True)
    np.savetxt(folder / "track.csv", np.column_stack((line, to_right, to_left)), "%.5f", ",",
               header="x_m,y_m,w_tr_right_m,w_tr_left_m")
    print(f"{len(line)} points, right wall {to_right.min():.2f} to {to_right.max():.2f} m, "
          f"left wall {to_left.min():.2f} to {to_left.max():.2f} m")


if __name__ == "__main__":
    main()
