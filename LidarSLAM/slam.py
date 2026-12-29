"""Compact 2-D lidar SLAM. Input: laser scans. Output: scanner poses + occupancy map.

    track     slide and turn each scan until it lies on the walls of the last few
              keyframes (point-to-line ICP)
    keyframe  every ~0.5 m or 15 degrees, save the scan to the map
    loop      match the scan against an old part of the map when passing it again, and
              spread the accumulated drift over the whole path (pose graph)

Poses are (x, y, heading) in metres and radians; the world frame is the first scan.
Axes follow the scanner: x forward, y left, heading positive to the left.
"""

from dataclasses import dataclass

import numpy as np
from scipy.sparse import csc_matrix
from scipy.sparse.linalg import spsolve
from scipy.spatial import cKDTree

MIN_RANGE, MAX_RANGE = 0.1, 15.0  # metres; returns outside this are ignored
SPACING = 0.05  # metres between the wall points kept from a scan
WALL_PATCH = 0.25  # metres around a point used to find which way its wall faces
SUBMAP = 10  # keyframes a scan is matched against
KEYFRAME_DISTANCE, KEYFRAME_ANGLE = 0.5, np.radians(15)
MIN_INLIERS = 0.6  # a scan with fewer of its points on a wall counts as lost
LOOP_MIN_GAP = 30  # keyframes that must pass before a place can count as revisited
LOOP_MIN_INLIERS = 0.85
LOOP_COOLDOWN = 5  # keyframes between loop closures
SCAN_NOISE = 0.02  # metres, scanner noise plus wall roughness
MOTION_NOISE = np.array((0.05, 0.05, 0.05))  # how far one scan can stray from the last motion


@dataclass
class Keyframe:
    pose: np.ndarray
    points: np.ndarray  # wall points in this scan's frame
    normals: np.ndarray  # direction each point's wall faces
    ranges: np.ndarray  # the whole scan, for the occupancy map


def rotation(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array(((c, -s), (s, c)))


def compose(a, b):
    """Pose ``b``, given relative to pose ``a``, in the frame ``a`` is given in."""
    return np.r_[a[:2] + rotation(a[2]) @ b[:2], wrap(a[2] + b[2])]


def relative(a, b):
    """Pose ``b`` as seen from pose ``a``."""
    return np.r_[rotation(a[2]).T @ (b[:2] - a[:2]), wrap(b[2] - a[2])]


def relatives(a, b):
    """``relative`` for arrays of poses."""
    (x, y), c, s = (b[:, :2] - a[:, :2]).T, np.cos(a[:, 2]), np.sin(a[:, 2])
    return np.column_stack((c * x + s * y, c * y - s * x, wrap(b[:, 2] - a[:, 2])))


def wrap(angle):
    return (angle + np.pi) % (2 * np.pi) - np.pi


def transform(pose, points):
    return points @ rotation(pose[2]).T + pose[:2]


class LidarSLAM:
    def __init__(self, angles, loop_closing=True):
        self.directions = np.column_stack((np.cos(angles), np.sin(angles)))
        self.loop_closing = loop_closing
        self.keyframes: list[Keyframe] = []
        self.edges = []  # (i, j, pose of j seen from i, how certain each direction is)
        self.loops = []  # (i, j) keyframe pairs
        self.frames = []  # (keyframe index, pose relative to it), one per scan
        self.lost_scans = 0
        # The live pose is relative to the newest keyframe, so a loop closure that
        # moves the keyframes moves the car with them.
        self.relative = np.zeros(3)
        self.motion = np.zeros(3)

    @property
    def pose(self):
        return compose(self.keyframes[-1].pose, self.relative)

    def trajectory(self):
        """Every scan's pose, including all loop corrections so far."""
        return np.array([compose(self.keyframes[k].pose, rel) for k, rel in self.frames])

    def process(self, ranges, motion=None, motion_noise=MOTION_NOISE):
        """Add one scan (metres, one range per angle) and return the scanner's pose.

        ``motion`` is the (x, y, heading) step since the last scan according to another
        sensor, and ``motion_noise`` how far off it can be. Without one, the car is
        assumed to have kept its speed.
        """
        ranges = np.asarray(ranges, float)
        points, normals = self._walls(ranges)
        if not self.keyframes:
            self._add_keyframe(np.zeros(3), points, normals, ranges)
        else:
            guess = compose(self.relative, self.motion if motion is None else motion)
            pose, inliers, certainty = match(
                points, self.submap, guess, reach=0.3, motion_noise=motion_noise)
            if inliers >= MIN_INLIERS:
                self.motion = relative(self.relative, pose)
                self.relative = pose
            else:  # coast on the last motion
                self.lost_scans += 1
                self.relative, certainty = guess, np.diag(motion_noise**-2)
            if (np.linalg.norm(self.relative[:2]) > KEYFRAME_DISTANCE
                    or abs(self.relative[2]) > KEYFRAME_ANGLE):
                index = len(self.keyframes)
                self.edges.append((index - 1, index, self.relative, certainty))
                self._add_keyframe(self.pose, points, normals, ranges)
        self.frames.append((len(self.keyframes) - 1, self.relative.copy()))
        return self.pose

    def _walls(self, ranges):
        """The scan's wall points and the direction each piece of wall faces."""
        good = (ranges > MIN_RANGE) & (ranges < MAX_RANGE)
        points = ranges[good, None] * self.directions[good]
        # Average the beams in each small square: less noise, and near walls, which most
        # beams hit, no longer outweigh far ones.
        _, square, count = np.unique(np.floor(points / SPACING), axis=0,
                                     return_inverse=True, return_counts=True)
        points = np.column_stack(
            [np.bincount(square.ravel(), axis) for axis in points.T]) / count[:, None]
        # A wall faces the direction in which the points around it spread the least.
        distance, near = cKDTree(points).query(points, k=8, distance_upper_bound=WALL_PATCH)
        use = np.isfinite(distance)
        around = np.append(points, [[0, 0]], axis=0)[near]
        number = use.sum(1)
        around -= (around.sum(1) / number[:, None])[:, None]
        around *= use[..., None]
        spread, axes = np.linalg.eigh(around.transpose(0, 2, 1) @ around)
        flat = (number >= 4) & (spread[:, 0] < 0.2 * spread[:, 1])
        return points[flat], axes[flat, :, 0]

    def _add_keyframe(self, pose, points, normals, ranges):
        self.keyframes.append(Keyframe(pose, points, normals, ranges))
        self.relative = np.zeros(3)
        if self.loop_closing:
            self._close_loop()
        newest = len(self.keyframes) - 1
        self.submap = self._submap(newest, range(max(0, newest - SUBMAP + 1), newest + 1))

    def _submap(self, center, indices):
        """The walls seen from some keyframes, in the frame of keyframe ``center``."""
        origin = self.keyframes[center].pose
        frames = [self.keyframes[i] for i in indices]
        poses = [relative(origin, k.pose) for k in frames]
        points = np.concatenate(
            [transform(p, k.points) for p, k in zip(poses, frames, strict=True)])
        normals = np.concatenate(
            [k.normals @ rotation(p[2]).T for p, k in zip(poses, frames, strict=True)])
        return cKDTree(points), normals

    def _close_loop(self):
        current = len(self.keyframes) - 1
        old = current - LOOP_MIN_GAP
        if old <= 0 or (self.loops and current - self.loops[-1][1] < LOOP_COOLDOWN):
            return
        poses = np.array([k.pose for k in self.keyframes])
        distance = np.linalg.norm(poses[:old, :2] - poses[current, :2], axis=1)
        # Drift grows with distance driven, so the search radius does too.
        travelled = np.linalg.norm(np.diff(poses[:, :2], axis=0), axis=1).sum()
        candidate = int(distance.argmin())
        if distance[candidate] > 0.5 + 0.02 * travelled:
            return
        near = range(max(0, candidate - SUBMAP // 2), min(old, candidate + SUBMAP // 2) + 1)
        pose, inliers, certainty = match(
            self.keyframes[current].points, self._submap(candidate, near),
            relative(poses[candidate], poses[current]), reach=1.0, motion_noise=None)
        if inliers >= LOOP_MIN_INLIERS:
            self.edges.append((candidate, current, pose, certainty))
            self.loops.append((candidate, current))
            for keyframe, pose in zip(
                    self.keyframes, optimize_poses(poses, self.edges), strict=True):
                keyframe.pose = pose


def match(points, submap, guess, reach, motion_noise=MOTION_NOISE, iterations=30):
    """Pose that lays the scan's points on the submap's walls, starting from a guess.

    Returns the pose, the share of points within 10 cm of a wall, and a 3x3 matrix of
    how firmly the walls fix each direction: along a bare straight, hardly at all.
    There the guess decides, if it comes from the car's motion (``motion_noise`` given).
    """
    tree, normals = submap
    pose = guess.copy()
    trust = np.zeros((3, 3)) if motion_noise is None else np.diag(motion_noise**-2)
    for _ in range(iterations):
        distance, nearest = tree.query(transform(pose, points), distance_upper_bound=reach)
        found = np.isfinite(distance)
        if found.sum() < 20:
            return guess, 0.0, trust
        # Distance from each point to the line of its nearest wall, and how it changes
        # as the scan moves forward, moves left and turns.
        normal, here = normals[nearest[found]], points[found]
        gap = ((transform(pose, here) - tree.data[nearest[found]]) * normal).sum(1)
        turned = normal @ rotation(pose[2])
        slope = np.column_stack(
            (turned, turned[:, 1] * here[:, 0] - turned[:, 0] * here[:, 1]))
        weight = 1 / (1 + (gap / (2 * SCAN_NOISE)) ** 2) / SCAN_NOISE**2  # doubt outliers
        certainty = (slope * weight[:, None]).T @ slope
        step = np.linalg.solve(
            certainty + trust + 1e-6 * np.eye(3),
            trust @ relative(pose, guess) - (slope * weight[:, None]).T @ gap)
        pose = compose(pose, step)
        reach = max(0.7 * reach, 0.1)
        if reach == 0.1 and np.abs(step).max() < 1e-4:
            break
    distance, _ = tree.query(transform(pose, points), distance_upper_bound=0.1)
    return pose, np.isfinite(distance).mean(), certainty + trust


def optimize_poses(poses, edges, iterations=10):
    """Move the poses to best agree with every relative measurement; pose 0 stays put."""
    poses = poses.copy()
    first, second = np.array([e[0] for e in edges]), np.array([e[1] for e in edges])
    measured, certainty = np.array([e[2] for e in edges]), np.array([e[3] for e in edges])
    size = 3 * len(poses)
    # Each edge fills four 3x3 blocks of the system: (i, i), (i, j), (j, i), (j, j).
    rows = [np.repeat(3 * k[:, None] + np.arange(3), 3, axis=1) for k in (first, second)]
    columns = [np.tile(3 * k[:, None] + np.arange(3), 3) for k in (first, second)]
    row = np.stack((rows[0], rows[0], rows[1], rows[1])).ravel()
    column = np.stack((columns[0], columns[1], columns[0], columns[1])).ravel()
    for _ in range(iterations):
        error = relatives(measured, relatives(poses[first], poses[second]))
        # How the error changes with pose i; for pose j it is close to one-to-one.
        x, y, angle = relatives(poses[second], poses[first]).T
        c, s, zero = np.cos(angle), np.sin(angle), np.zeros(len(angle))
        by_first = -np.array(((c, -s, -y), (s, c, x), (zero, zero, zero + 1)))
        by_first[:2, 2] *= -1
        by_first = by_first.transpose(2, 0, 1)
        weighted = by_first.transpose(0, 2, 1) @ certainty
        blocks = np.stack((weighted @ by_first, weighted, certainty @ by_first, certainty))
        matrix = csc_matrix((blocks.ravel(), (row, column)), (size, size))
        vector = np.zeros((len(poses), 3))
        np.subtract.at(vector, first, (weighted @ error[..., None])[..., 0])
        np.subtract.at(vector, second, (certainty @ error[..., None])[..., 0])
        change = np.zeros_like(poses)
        change[1:] = spsolve(matrix[3:, 3:], vector.ravel()[3:]).reshape(-1, 3)
        poses = np.array([compose(p, c) for p, c in zip(poses, change, strict=True)])
        if np.abs(change).max() < 1e-5:
            break
    return poses


class OccupancyMap:
    """Grid of how often beams stopped in each cell versus passed through it."""

    def __init__(self, slam, resolution=0.05):
        self.slam, self.resolution = slam, resolution
        self.low, self.high = np.zeros(2), np.zeros(2)
        self.added = self.loops = 0

    def update(self):
        """Add new keyframes; after a loop closure, or off the grid's edge, redraw it all."""
        frames = self.slam.keyframes
        if self.added == len(frames):
            return
        walls = np.concatenate([transform(k.pose, k.points) for k in frames[self.added:]])
        fits = (walls.min(0) > self.low + 0.5).all() and (walls.max(0) < self.high - 0.5).all()
        if self.loops != len(self.slam.loops) or not fits:
            walls = np.concatenate([transform(k.pose, k.points) for k in frames])
            self.low, self.high = walls.min(0) - 2, walls.max(0) + 2
            shape = np.ceil((self.high - self.low) / self.resolution).astype(int)[::-1]
            self.stopped, self.passed = np.zeros(shape, int), np.zeros(shape, int)
            self.added, self.loops = 0, len(self.slam.loops)
        for keyframe in frames[self.added:]:
            self._add(keyframe)
        self.added = len(frames)

    def _add(self, keyframe):
        ranges = keyframe.ranges
        hit = (ranges > MIN_RANGE) & (ranges < MAX_RANGE)
        steps = np.arange(0, MAX_RANGE, self.resolution)
        # Each beam (every second one is enough) is clear up to just before the wall it hit.
        beam, step = np.nonzero(steps < np.where(hit, ranges - self.resolution, 0)[::2, None])
        clear = self._mask(keyframe.pose, steps[step, None] * self.slam.directions[::2][beam])
        wall = self._mask(keyframe.pose, ranges[hit, None] * self.slam.directions[hit])
        self.stopped += wall
        self.passed += clear & ~wall

    def _mask(self, pose, points):
        column, row = ((transform(pose, points) - self.low) / self.resolution).astype(int).T
        mask = np.zeros(self.stopped.shape, bool)
        inside = ((row >= 0) & (row < mask.shape[0]) & (column >= 0) & (column < mask.shape[1]))
        mask[row[inside], column[inside]] = True
        return mask

    def cells(self):
        """0 unknown, 1 free, 2 wall; row 0 is the lowest y."""
        seen = self.stopped + self.passed
        return np.where(seen == 0, 0, np.where(self.stopped > 0.3 * seen, 2, 1))

    def wall_points(self):
        """Centers of the wall cells, in metres."""
        row, column = np.nonzero(self.cells() == 2)
        return self.low + (np.column_stack((column, row)) + 0.5) * self.resolution

    def save(self, path):
        """Write ``path``.pgm and .yaml, the format ROS map_server and F1TENTH tools load."""
        shades = np.array((205, 254, 0), np.uint8)[self.cells()[::-1]]
        header = f"P5\n{shades.shape[1]} {shades.shape[0]}\n255\n".encode()
        path.with_suffix(".pgm").write_bytes(header + shades.tobytes())
        path.with_suffix(".yaml").write_text(
            f"image: {path.with_suffix('.pgm').name}\nresolution: {self.resolution}\n"
            f"origin: [{self.low[0]:.4f}, {self.low[1]:.4f}, 0.0]\nnegate: 0\n"
            "occupied_thresh: 0.65\nfree_thresh: 0.196\n")
