"""Make the map of a track from a recorded mapping lap: python make_map.py icra|iros

Reads   output/<track>/mapping_laps.npz (record.py)
Writes  output/<track>/slam_map.npz      walls and pictures, what the racing car uses
        output/<track>/map.pgm, map.yaml the same map as an occupancy grid, for ROS
        output/<track>/slam_map.png      the picture of it
        output/<track>/middle.csv        the middle of the track and its width, for race_line.py
"""

import io
import sys
from pathlib import Path
from types import SimpleNamespace

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree

import slam

HERE = Path(__file__).resolve().parent


def replay(path):
    """The recorded messages, as the car received them. No true position."""
    d = dict(np.load(path))
    ends = np.r_[0, d["jpeg_ends"]]
    laps = np.r_[0, np.diff(d["lap_time"])]
    for i in range(len(d["time"])):
        last = d["lap_time"][i - 1] + 0.007 if laps[i] < 0 else 0.0
        picture = d["jpeg"][ends[i]:ends[i + 1]].tobytes()
        yield SimpleNamespace(
            received=d["time"][i], timer=(d["lap_time"][i], last), wheels=d["wheels"][i],
            gyro=d["gyro"][i], acceleration=d["acceleration"][i],
            ranges=d["ranges"][i].astype(float),
            image=np.asarray(Image.open(io.BytesIO(picture)).convert("RGB")))


def truth(path):
    """The lidar's true poses, measured from the first: only to check the map."""
    d = np.load(path)
    q, p = d["quaternion"], d["position"]
    yaw = 2 * np.arctan2(q[:, 2], q[:, 3])
    axle = np.column_stack((p[:, 0] - 0.08 * np.cos(yaw), p[:, 1] - 0.08 * np.sin(yaw), yaw))
    poses = np.array([slam.compose(a, slam.MOUNT) for a in axle])
    return np.array([slam.relative(poses[0], a) for a in poses]), poses[0]


def one_lap(xy):
    """The last full lap of the driven path, as evenly spaced points."""
    along = np.r_[0, np.linalg.norm(np.diff(xy, axis=0), axis=1).cumsum()]
    end = len(xy) - 1
    back = along[end] - along
    earlier = np.flatnonzero(back > 20)
    start = earlier[np.linalg.norm(xy[earlier] - xy[end], axis=1).argmin()]
    lap = xy[start:end]
    along = along[start:end] - along[start]
    s = np.arange(0, along[-1], 0.1)
    return np.column_stack([np.interp(s, along, lap[:, k]) for k in (0, 1)])


def smooth(line, metres):
    return gaussian_filter1d(line, metres / 0.1, axis=0, mode="wrap")


def sides(line):
    ahead = np.roll(line, -1, axis=0) - np.roll(line, 1, axis=0)
    ahead /= np.linalg.norm(ahead, axis=1)[:, None]
    return ahead, np.column_stack((-ahead[:, 1], ahead[:, 0]))


def widths_along(line, walls):
    """How far the walls are to the right and left of every point of a line.

    Every wall point belongs to the side of the line it lies on, and only to that stretch of it:
    where two lanes run side by side, each has its own walls.
    """
    _, side = sides(line)
    away, stretch = cKDTree(line).query(walls)
    left = ((walls - line[stretch]) * side[stretch]).sum(1) > 0
    widths = np.empty((len(line), 2))
    for i, p in enumerate(line):
        gap = np.abs(stretch - i)
        close = (np.minimum(gap, len(line) - gap) < 40) & (away < 3)
        for k, of_side in enumerate((~left, left)):
            widths[i, k] = np.linalg.norm(walls[close & of_side] - p, axis=1).min(initial=3)
    return widths


def evenly(line, spacing=0.1):
    closed = np.vstack((line, line[:1]))
    along = np.r_[0, np.linalg.norm(np.diff(closed, axis=0), axis=1).cumsum()]
    s = np.linspace(0, along[-1], round(along[-1] / spacing), endpoint=False)
    return np.column_stack([np.interp(s, along, closed[:, k]) for k in (0, 1)])


def capped(line, widths, share):
    """The optimizer cannot look past the point a bend turns round: keep widths inside it."""
    ahead, side = sides(line)
    bend = ((np.roll(ahead, -1, axis=0) - np.roll(ahead, 1, axis=0)) * side).sum(1) / 0.2
    bend = gaussian_filter1d(bend, 2, mode="wrap")
    return np.minimum(widths, share / np.maximum(np.column_stack((-bend, bend)), 1e-3))


def middle(path, walls):
    line = evenly(smooth(path, 0.3))
    for _ in range(14):
        widths = widths_along(line, walls)
        line = line + sides(line)[1] * (widths[:, 1] - widths[:, 0])[:, None] / 4
        line = evenly(smooth(line, 0.35))
    return line


def solid(points):
    """The wall points several scans agree on."""
    return points[cKDTree(points).query_ball_point(points, 0.04, return_length=True) >= 4]


def main():
    track = sys.argv[1]
    folder = HERE / "output" / track
    record = folder / "mapping_laps.npz"
    made = slam.VisionLidarSLAM()
    for sensors in replay(record):
        made.update(sensors)
    made.save(folder / "slam_map.npz")
    grid = slam.lidar.OccupancyMap(made)
    grid.update()
    grid.save(folder / "map")

    path = made.trajectory()
    walls = solid(np.load(folder / "slam_map.npz")["points"])
    line = middle(one_lap(path[:, :2]), walls)
    widths = widths_along(line, walls)
    np.savetxt(folder / "middle.csv", np.column_stack((line, widths)), "%.4f", ",",
               header="x_m,y_m,right_m,left_m")
    print(f"{track}: {len(line) / 10:.1f} m round, "
          f"{widths.sum(1).min():.2f} to {widths.sum(1).max():.2f} m wide")

    true, start = truth(record)
    np.savetxt(folder / "true_start.csv", start[None], "%.6f", ",",
               header="where the map's origin really is; only for measuring errors")
    a, b = path[:, :2], true[:, :2]
    H = (a - a.mean(0)).T @ (b - b.mean(0))
    turn = np.arctan2(H[0, 1] - H[1, 0], H[0, 0] + H[1, 1])
    error = np.linalg.norm((a - a.mean(0)) @ slam.rotation(turn).T + b.mean(0) - b, axis=1)
    print(f"  mapping path against the true path: mean {100 * error.mean():.1f} cm, "
          f"worst {100 * error.max():.1f} cm; {len(made.loops)} loops closed, "
          f"{len(made.recognized)} places recognized by the camera, {len(made.pictures)} pictures kept")

    cells = grid.cells()
    extent = (grid.low[0], grid.low[0] + cells.shape[1] * grid.resolution,
              grid.low[1], grid.low[1] + cells.shape[0] * grid.resolution)
    size = np.array(cells.shape[::-1]) / max(cells.shape)
    fig, ax = plt.subplots(figsize=np.maximum(size * 13, 5) + (0, 0.8), dpi=140)
    shades = np.array(((0.80, 0.82, 0.84), (1, 1, 1), (0.08, 0.10, 0.13)))
    ax.imshow(shades[cells], origin="lower", extent=extent, interpolation="nearest")
    ax.plot(*path[:, :2].T, color="#1f77b4", lw=1, label="Car during mapping (SLAM)")
    places = made.places()
    ax.scatter(*places[::5, :2].T, s=9, color="#e4572e", zorder=3,
               label="Camera pictures kept for recognizing places (every 5th)")
    ax.plot(0, 0, "o", color="#2a9d4a", ms=9, label="Start")
    ax.set_title(f"{track.upper()} 2026: vision + lidar SLAM map")
    ax.set_xlabel("metres")
    ax.set_ylabel("metres")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.09), ncol=3, fontsize=8, frameon=False)
    fig.savefig(folder / "slam_map.png", bbox_inches="tight")


if __name__ == "__main__":
    main()
