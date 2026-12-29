"""Distances to the walls from one camera picture, without lidar.

The walls are tubes of a known size and the camera's height and tilt are known. So the rows where a
wall begins under the sky and ends on the floor tell how far away it is, for each picture column.
"""

import cv2
import numpy as np

FOCAL, TILT, HEIGHT = 125.2, np.radians(14.52), 0.214  # pixels, down, metres above the floor
RADIUS, CENTRE = 0.176, 0.150  # of the wall tubes, metres
FURTHEST = 4.0  # metres; beyond, one picture row is more than half a metre
COLUMNS = np.arange(192)
HIDDEN = (COLUMNS > 70) & (COLUMNS < 122)  # the car's own lidar tower covers the floor here


def edges(image):
    """Rows of the walls' upper and lower edge in every column, and whether each is clear."""
    gray = cv2.GaussianBlur(cv2.cvtColor(image, cv2.COLOR_RGB2GRAY).astype(np.float32), (3, 3), 0.5)
    step = np.diff(np.log(gray[:62] + 6), axis=0)
    top = step[:40].argmin(0)
    rows = np.arange(61)[:, None]
    below = np.where((rows >= top + 2) & (rows < 58), step, -9)
    foot = below.argmax(0)
    exact = []
    for sign, row in ((-1, top), (1, foot)):  # the edge lies where the brightness changes most
        near = np.clip(row + np.arange(-1, 2)[:, None], 0, 60)
        weight = np.maximum(sign * step[near, COLUMNS], 0)
        exact.append((weight * near).sum(0) / np.maximum(weight.sum(0), 1e-6) + 0.5)
    return (exact[0], step[top, COLUMNS] < -0.5, exact[1],
            (below[foot, COLUMNS] > 0.3) & ~HIDDEN)


def straightened(row, clear, reach=8, passes=3):
    """The edge rows with the picture's staircase smoothed out by a straight line through each
    column's neighbours; columns whose neighbours do not lie on such a line are not clear."""
    apart = COLUMNS - COLUMNS[:, None]
    weight = (np.abs(apart) <= reach) & clear & (np.abs(row - row[:, None]) < 6)
    weight = weight.astype(float)
    start = weight.copy()
    for _ in range(passes):
        n, y = weight.sum(1), weight @ row
        x = (weight * apart).sum(1)
        xx, xy = (weight * apart**2).sum(1), (weight * apart * row).sum(1)
        with np.errstate(invalid="ignore", divide="ignore"):
            lean = (n * xy - x * y) / (n * xx - x * x)
            level = (y - lean * x) / n
        off = np.nan_to_num(row - (level[:, None] + lean[:, None] * apart), nan=99)
        weight = start * (np.abs(off) < 1.2)
    return level, clear & (n >= 0.7 * (reach + 1)) & np.isfinite(level) & (np.abs(level - row) < 1.5)


def walls(image):
    """Points on the ridge of the walls (metres ahead, left of the camera), and how exact each is.

    Seen from the camera, a tube's upper edge is its ridge, 11 cm above the camera, and its lower
    edge is 24 cm below it. A ray's slope then gives its length whatever way the wall runs."""
    top, top_ok, foot, foot_ok = edges(image)
    top, top_ok = straightened(top, top_ok)
    foot, foot_ok = straightened(foot, foot_ok)
    across = (95.5 - COLUMNS) / FOCAL
    found = []
    for row, clear, side in ((top, top_ok, 1), (foot, foot_ok, -1)):
        down = (row - 53.5) / FOCAL
        ahead = np.cos(TILT) - down * np.sin(TILT)
        flat = np.hypot(ahead, across)
        slope = -(down * np.cos(TILT) + np.sin(TILT)) / flat
        height = CENTRE + side * RADIUS / np.sqrt(1 + (slope / 0.8) ** 2) - HEIGHT
        clear = clear & (slope * side > 0.01)
        away = np.where(clear, height / np.where(clear, slope, 1), 0)
        error = np.where(clear, 0.3 * away**2 / (abs(height) * FOCAL), np.inf)
        found.append((away * ahead / flat, away * across / flat, away, error))
    (x1, y1, far1, e1), (x2, y2, far2, e2) = found
    # In the dark the lower edge is easily mistaken: it only counts where it agrees with the upper.
    e2 = np.where(np.isfinite(e1) & (np.abs(far1 - far2) > 3 * np.hypot(e1, e2) + 0.05), np.inf, e2)
    w1, w2 = e1**-2.0, e2**-2.0
    good = (w1 + w2) > 0
    total = np.where(good, w1 + w2, 1)
    points = np.column_stack((x1 * w1 + x2 * w2, y1 * w1 + y2 * w2)) / total[:, None]
    good &= np.hypot(*points.T) < FURTHEST
    return points[good], total[good] ** -0.5, COLUMNS[good]


_v, _u = np.mgrid[0:48, 0:192].astype(np.float32)
_right, _down = (_u - 95.5) / FOCAL, (_v - 53.5) / FOCAL
_ahead, _up = np.cos(TILT) - _down * np.sin(TILT), -(_down * np.cos(TILT) + np.sin(TILT))
TURNS = np.arange(-0.16, 0.161, 0.01)  # radians to the left


def _seen_after(turn):
    """Where in the older picture each pixel is found if the car has turned left since."""
    x = _ahead * np.cos(turn) + _right * np.sin(turn)
    z = -_ahead * np.sin(turn) + _right * np.cos(turn)
    front = x * np.cos(TILT) - _up * np.sin(TILT)
    return ((95.5 + FOCAL * z / front).astype(np.float32),
            (53.5 - FOCAL * (x * np.sin(TILT) + _up * np.cos(TILT)) / front).astype(np.float32))


_MAPS = [_seen_after(t) for t in TURNS]


def light(image):
    return np.log(cv2.cvtColor(image, cv2.COLOR_RGB2GRAY).astype(np.float32) + 6)


def turned(before, now):
    """Radians the car turned left between two pictures (``light``), from how the view shifted."""
    cost = []
    for across, down in _MAPS:
        moved = cv2.remap(before, across, down, cv2.INTER_LINEAR, borderValue=float("nan"))
        ok = np.isfinite(moved)
        cost.append(np.minimum(np.abs(moved[ok] - now[:48][ok]), 0.5).mean())
    k = int(np.clip(np.argmin(cost), 1, len(cost) - 2))
    bowl = cost[k - 1] + cost[k + 1] - 2 * cost[k]
    return TURNS[k] + 0.01 * float(np.clip(0.5 * (cost[k - 1] - cost[k + 1]) / max(bowl, 1e-6), -0.5, 0.5))
