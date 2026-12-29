"""Lidar centerline driving, one scan at a time.

Every plan steers one way for a metre and then another way for two more. The car takes the
plan that keeps its axles midway between the left and right wall, and does so afresh each scan.
"""

import numpy as np
from scipy.spatial import cKDTree

from link import ANGLES, STEERING_LIMIT

WHEELBASE = 0.324
SCANNER = 0.2733  # metres the lidar sits ahead of the rear axle
CLEAR = 0.23  # a plan ends where an axle's middle comes this close (m) to a wall
DIRECTIONS = np.column_stack((np.cos(ANGLES), np.sin(ANGLES)))
STEERS = np.linspace(-STEERING_LIMIT, STEERING_LIMIT, 21)
OPENING, REACH = 0.8, 1.5  # metres
STEP, FIRST, LATER = 0.2, 5, 10  # metres; steps with each of the two steering angles


def _plans():
    """Front and rear axle positions from the scanner: first angle, second angle, step, 2, xy."""
    one, two = np.meshgrid(STEERS, STEERS, indexing="ij")
    pose = np.zeros((3, *one.shape))
    out = []
    for k in range(FIRST + LATER):
        turn = STEP * np.tan(one if k < FIRST else two) / WHEELBASE
        pose[0] += STEP * np.cos(pose[2] + turn / 2)
        pose[1] += STEP * np.sin(pose[2] + turn / 2)
        pose[2] += turn
        rear = np.stack((pose[0] - SCANNER, pose[1]), axis=-1)
        ahead = np.stack((np.cos(pose[2]), np.sin(pose[2])), axis=-1)
        out.append(np.stack((rear, rear + WHEELBASE * ahead), axis=-2))
    return np.stack(out, axis=2)


PLANS = _plans()


class Middle:
    """The track goes on through an opening between two walls: a jump of at least OPENING
    metres from one beam's wall point to the next. Everything to its right is the right wall,
    everything to its left the left wall, and the best plan stays equally far from both.
    """

    def __init__(self):
        self.last, self.opening = 0.0, 0.0  # rad

    def split(self, points, turned):
        """How many points belong to the right wall."""
        gap = np.linalg.norm(np.diff(points, axis=0), axis=1)
        jumps = np.flatnonzero(gap > OPENING)
        expected = self.opening - turned
        if not len(jumps):
            self.opening = expected
            return int((np.arctan2(points[:, 1], points[:, 0]) < expected).sum())
        middle = np.arctan2(*((points[jumps] + points[jumps + 1]) / 2).T[::-1])
        # The same opening as last time, unless another is much more in line with the car.
        best = (np.abs(middle - expected) + 0.3 * np.abs(middle)).argmin()
        self.opening = middle[best]
        return int(jumps[best]) + 1

    def steer(self, ranges, turned=0.0):
        """Steering angle, rad. ``turned``: how far the car turned since the last scan."""
        good = np.isfinite(ranges) & (ranges > 0.06)
        walls = ranges[good, None] * DIRECTIONS[good]
        count = self.split(walls, turned)
        room = []
        for side in (walls[:count], walls[count:]):
            if len(side) < 3:
                room.append(np.full(PLANS.shape[:3], REACH))
                continue
            _, one = np.unique(np.floor(side / 0.05), axis=0, return_index=True)
            room.append(np.minimum(cKDTree(side[one]).query(
                PLANS, distance_upper_bound=REACH)[0], REACH).min(-1))
        right, left = room
        open_ = np.cumprod(np.minimum(right, left) > CLEAR, axis=2)
        score = ((1.5 - np.abs(left - right)) * open_).sum(2)
        score -= 1.0 * np.abs(STEERS - self.last)[:, None]
        score = score.max(1)
        weight = np.exp((score - score.max()) / 0.1) * (np.abs(STEERS - STEERS[score.argmax()]) < 0.1)
        self.last = float(weight @ STEERS / weight.sum())
        return self.last

    def speed(self, most, sideways=2.5):
        """m/s: ``most``, or less where the steering is so tight that the tyres would slide."""
        return min(most, np.sqrt(sideways * WHEELBASE / max(np.tan(abs(self.last)), 1e-6)))
