"""Five duct tracks on the wooden floor, each built to trip up lidar SLAM in its own way.

    uv run --project roboracer_sim python "SLAM comparison/layouts.py" [track ...]

Writes an OBJ file and a picture of each track to "SLAM comparison/tracks". Floor, ducts and
width (1.7 m) are those of CustomMaps/duct_track. The tracks in CustomMaps are not touched.

A lidar on the car sees one flat slice of the ducts, and nothing of the floor. So it is weak
wherever that slice stays the same while the car moves, or is the same in two places.
"""

import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "CustomMaps"), str(HERE.parent / "RaceTest")]

import generate_map as base  # noqa: E402
import generate_race_map  # noqa: E402
from scipy.ndimage import gaussian_filter1d  # noqa: E402


def zigzag(xs, low, high, radius):
    return [(x, low if k % 2 else high, radius) for k, x in enumerate(xs)]


def clover(apart, lobe, neck):
    """Four equal lobes, each 246 degrees of one constant radius, joined by equal necks."""
    rise = np.sqrt((lobe + neck) ** 2 - apart**2)
    end = np.arctan2(rise, -apart)  # where a lobe's circle touches the neck's
    points = []
    for quarter in range(4):
        turn = quarter * np.pi / 2
        c, s = np.cos(turn), np.sin(turn)
        a = np.linspace(np.pi / 2 - end, end, 200)[:, None]
        arc = np.array((apart, apart)) + lobe * np.hstack((np.cos(a), np.sin(a)))
        # The neck's circle bends the other way: from this lobe's edge round to the next one's.
        b = np.linspace(end - np.pi, -end, 100)[1:-1, None]
        bend = np.array((0, apart + rise)) + neck * np.hstack((np.cos(b), np.sin(b)))
        points.append(np.vstack((arc, bend)) @ np.array(((c, s), (-s, c))))
    points = np.vstack(points)
    points = np.vstack((points, points[:1]))
    along = np.r_[0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    at = np.linspace(0, along[-1], round(along[-1] / 0.05), endpoint=False)
    even = np.column_stack([np.interp(at, along, axis) for axis in points.T])
    return gaussian_filter1d(even, base.EASING / 0.05, axis=0, mode="wrap")


WAVES = np.arange(0, 22.5, 2.8)
# name: (title, what trips up the lidar, corners (x, y, radius) in driving order, preview distance)
LAYOUTS = {
    "long_hall": (
        "Long hall", "two bare 33 m straights: the walls look the same all the way along",
        [(36.0, 3.2, 1.6), (0.0, 3.2, 1.6), (0.0, 0.0, 1.6), (36.0, 0.0, 1.6)], 27.0),
    "big_ring": (
        "Big ring", "270 degrees of one constant radius, then a sudden notch",
        [(12.0, 12.0, 6.0), (0.0, 12.0, 6.0), (0.0, 0.0, 6.0),
         (8.6, 0.0, 1.4), (8.6, 3.4, 1.4), (12.0, 3.4, 1.4)], 21.5),
    "copycat_switchbacks": (
        "Copycat switchbacks", "equal lanes and equal bends side by side: the wrong place looks right",
        [(15.6, 9.4, 1.5), (0.0, 9.4, 1.5),
         (0.0, 0.0, 1.3), (2.6, 0.0, 1.3), (2.6, 6.6, 1.3), (5.2, 6.6, 1.3),
         (5.2, 0.0, 1.3), (7.8, 0.0, 1.3), (7.8, 6.6, 1.3), (10.4, 6.6, 1.3),
         (10.4, 0.0, 1.3), (13.0, 0.0, 1.3), (13.0, 6.6, 1.3), (15.6, 6.6, 1.3)], 18.0),
    "snake": (
        "Snake", "the same S bend again and again: one bend too few still looks like a match",
        [(24.8, 7.4, 1.5), *zigzag(WAVES[::-1], 5.6, 7.4, 1.8), (-2.4, 7.4, 1.5),
         (-2.4, 0.0, 1.5), *zigzag(WAVES, 1.8, 0.0, 1.8), (24.8, 0.0, 1.5)], 23.0),
    "four_leaf_clover": (
        "Four-leaf clover", "four equal leaves, each 246 degrees of one constant radius",
        None, 26.0),
}
CLOVER = dict(apart=4.4, lobe=3.0, neck=1.5)


def generator(name):
    """What RaceTest/track.py and CustomMaps expect of a module that makes a track."""
    corners = LAYOUTS[name][2]
    line = clover(**CLOVER) if corners is None else base.rounded_corners(corners)
    return SimpleNamespace(
        CENTER=line[::4], CORNERS=corners or [(0, 0, 1), (-4.4, 7.4, 3), (-7.4, 4.4, 3)],
        OBJ=HERE / "tracks" / f"{name}.obj", PREVIEW=HERE / "tracks" / f"{name}.png",
        TRACK_WIDTH=base.TRACK_WIDTH, DUCT_RADIUS=base.DUCT_RADIUS, MARGIN=base.MARGIN)


def register(in_bend=False):
    """Make the five tracks known to RaceTest/track.py, and return that module.

    Cars start where the track is straightest, or with ``in_bend`` in its tightest bend, where a
    lidar can see how the car sets off.
    """
    import track

    for name in LAYOUTS:
        sys.modules[f"slam_comparison_{name}"] = generator(name)
        track.GENERATORS[name] = f"slam_comparison_{name}"
    track.BUNDLES = HERE / "output" / ("tracks_from_bend" if in_bend else "tracks")
    if in_bend:
        straightest = track.middle_line

        def tightest(name):
            line = straightest(name)
            ahead = np.roll(line, -1, axis=0) - line
            turn = np.arctan2(*ahead.T)
            turn = np.abs(np.sin(np.roll(turn, -1) - turn))
            return np.roll(line, -gaussian_filter1d(turn, 20, mode="wrap").argmax(), axis=0)

        track.middle_line = tightest
    return track


def long_floor(low, high, rng, floor=base.floor):
    """CustomMaps' floor runs out of planks after about 30 m: lay a long one in two parts."""
    if high[0] - low[0] < 28:
        return floor(low, high, rng)
    middle = low[0] + round((high[0] - low[0]) / 2 / base.GRID) * base.GRID
    left = floor(low, np.array((middle, high[1])), rng)
    right = floor(np.array((middle, low[1])), high, rng)
    columns = round((middle - low[0]) / base.GRID)
    return tuple(np.hstack((a[:, :columns], b)) for a, b in zip(left, right, strict=True))


if __name__ == "__main__":
    base.floor = long_floor
    (HERE / "tracks").mkdir(exist_ok=True)
    for name in sys.argv[1:] or LAYOUTS:
        made = generator(name)
        print(f"--- {name}", flush=True)
        with tempfile.TemporaryDirectory() as scratch:  # its own, so tracks can be made side by side
            base.HERE = Path(scratch)
            try:
                generate_race_map.build(
                    made.CORNERS, made.CENTER, made.OBJ, made.PREVIEW, top_view=LAYOUTS[name][3])
            except ValueError as problem:
                if "zero-size" not in str(problem):  # raised when no two lanes are neighbours
                    raise
                print("no neighbouring lanes")
