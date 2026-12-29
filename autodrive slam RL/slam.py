"""Vision + lidar SLAM for the AutoDRIVE car.

Built on our LidarSLAM (scan matching, keyframes, loop closing). For every scan:
    motion   the wheels, gyro and accelerometer say how far the car moved and turned
    lidar    the scan is laid on the walls mapped so far
    camera   pictures taken earlier say how far along the track the car is (camera.py)
The simulator's true position is never used here.
"""

import sys
from pathlib import Path

import numpy as np

import camera
from link import ANGLES

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "RaceTest"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "LidarSLAM"))
import importlib.util  # noqa: E402

_spec = importlib.util.spec_from_file_location(
    "lidar_slam", Path(__file__).resolve().parent.parent / "LidarSLAM" / "slam.py")
lidar = sys.modules["lidar_slam"] = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(lidar)
compose, relative, rotation, transform = lidar.compose, lidar.relative, lidar.rotation, lidar.transform

lidar.MAX_RANGE = 9.9  # this lidar reaches 10 m
WHEEL = 0.0583  # rolling radius, metres
MOUNT = np.array((0.2733, 0.0, 0.0))  # the lidar, from the middle of the rear axle
SLIDES = np.arange(-2, 2.01, 0.2)  # metres ahead or behind that are searched when the scan does not fit
NEARBY = np.arange(-8, 9) * 0.1  # metres along the track, tried on every fourth scan
ALBUM_STEP = 0.1  # metres between the pictures kept for recognizing places
DRIFT_START, DRIFT = np.array((0.02, 0.02, 0.005)), np.array((0.01, 0.004, 0.0005))


class Wheels:
    """The lidar's motion between two sensor messages, from wheels, gyro and accelerometer.

    Messages arrive unevenly and the simulator can run slower than real time, so the time between
    them is taken from the simulator's own timer.
    """

    def __init__(self):
        self.before, self.speed, self.clock, self.rolling = None, None, 0.0, 0.0

    def __call__(self, now):
        before, self.before = self.before, now
        if before is None:
            return np.zeros(3), np.full(3, 0.01)
        time = now.timer[0] - before.timer[0]
        if time < 0:  # a new lap has started
            time = now.timer[1] - before.timer[0] + now.timer[0]
        time = float(np.clip(time, 0.001, 0.3))
        self.clock += time
        rolling = WHEEL * np.mean(now.wheels - before.wheels) / time
        self.rolling = rolling
        if self.speed is None:
            self.speed = rolling
        # The driven tyres slip while pushing or braking, by up to half the speed. Then the
        # accelerometer says how the speed changes; the wheels correct it when they roll freely.
        # The numbers are fitted to recorded races: 0.14 m of error in 2 s of racing, and 0.14 m
        # after the first 2.6 s from a standing start (it was 0.32 m with the first folder's).
        first, last = before.acceleration[0], now.acceleration[0]
        if time > 0.03:  # a long gap: the push changed on the way
            push = 0.58 * first + 0.42 * last
            push *= 0.970 if push > 0 else 0.841
        else:
            push = 0.5 * (first + last)
            push *= 0.884 if push > 0 else 0.967
        speed = self.speed + push * time
        trust = min(time / (0.001 + 0.106 * push**2), 0.9)
        speed += trust * (rolling / (1 + 0.0178 * max(push, 0)) - speed)
        distance = 0.5 * (self.speed + speed) * time
        self.speed = max(speed, 0.0) if rolling >= 0 else speed
        turn = 0.5 * (before.gyro[2] + now.gyro[2]) * time
        axle = np.array((distance * np.cos(turn / 2), distance * np.sin(turn / 2), turn))
        noise = np.array((0.002, 0.003, 0.002)) + np.array(
            (0.03, 0.03, 0.01)) * abs(distance)
        return relative(MOUNT, compose(axle, MOUNT)), noise


def readable(sensors):
    return np.where(np.isfinite(sensors.ranges), sensors.ranges, 0.0)


class VisionLidarSLAM(lidar.LidarSLAM):
    """Makes the map. ``use_camera=False`` leaves the camera out, to see what it adds."""

    def __init__(self, use_camera=True):
        super().__init__(ANGLES)
        self.use_camera, self.wheels = use_camera, Wheels()
        self.recognized = []
        self.pictures, self.taken_at = [], []  # small pictures, and the frame of each

    def update(self, sensors):
        motion, noise = self.wheels(sensors)
        self.small = camera.picture(sensors.image) if self.use_camera else None
        pose = self.process(readable(sensors), motion, noise)
        if self.use_camera and (not self.pictures or np.linalg.norm(
                pose[:2] - self._place(self.taken_at[-1])[:2]) > ALBUM_STEP):
            self.pictures.append(self.small)
            self.taken_at.append(len(self.frames) - 1)
        return pose

    def _place(self, frame):
        keyframe, pose = self.frames[frame]
        return compose(self.keyframes[keyframe].pose, pose)

    def places(self):
        return np.array([self._place(i) for i in self.taken_at])

    def process(self, ranges, motion=None, motion_noise=lidar.MOTION_NOISE):
        points, normals = self._walls(ranges)
        if not self.keyframes:
            self._add_keyframe(np.zeros(3), points, normals, ranges)
        else:
            guess = compose(self.relative, motion)
            pose, inliers, certainty = lidar.match(
                points, self.submap, guess, reach=0.3, motion_noise=motion_noise)
            if inliers < lidar.MIN_INLIERS:
                self.lost_scans += 1
                pose, certainty = guess, np.diag(motion_noise**-2)
            self.motion, self.relative = relative(self.relative, pose), pose
            if (np.linalg.norm(self.relative[:2]) > lidar.KEYFRAME_DISTANCE
                    or abs(self.relative[2]) > lidar.KEYFRAME_ANGLE):
                index = len(self.keyframes)
                self.edges.append((index - 1, index, self.relative, certainty))
                self._add_keyframe(self.pose, points, normals, ranges)
        self.frames.append((len(self.keyframes) - 1, self.relative.copy()))
        return self.pose

    def _close_loop(self):
        """Recognize a place seen a lap ago: the picture says how far along, the scan the rest."""
        current = len(self.keyframes) - 1
        old = current - lidar.LOOP_MIN_GAP
        since = current - (self.loops[-1][1] if self.loops else 0)
        if old <= 0 or (self.loops and since < lidar.LOOP_COOLDOWN):
            return
        poses = np.array([k.pose for k in self.keyframes])
        distance = np.linalg.norm(poses[:old, :2] - poses[current, :2], axis=1)
        drift = DRIFT_START + DRIFT * since * lidar.KEYFRAME_DISTANCE
        candidate = int(distance.argmin())
        if distance[candidate] > 0.5 + 3 * drift[0]:
            return
        here, noise = poses[current], drift.copy()
        if self.small is not None:
            places = self.places()
            earlier = [k for k, f in enumerate(self.taken_at) if self.frames[f][0] < old]
            match = camera.recognize(
                self.small, here, [self.pictures[k] for k in earlier], places[earlier])
            if match is not None:
                ahead, unsure = match
                gain = drift[0] ** 2 / (drift[0] ** 2 + unsure**2)
                here = compose(here, np.array((gain * ahead, 0, 0)))
                noise[0] = drift[0] * np.sqrt(1 - gain)
                self.recognized.append((current, ahead, unsure))
        half = lidar.SUBMAP // 2
        near = range(max(0, candidate - half), min(old, candidate + half) + 1)
        guess = relative(poses[candidate], here)
        pose, inliers, certainty = lidar.match(
            self.keyframes[current].points, self._submap(candidate, near), guess,
            reach=1.0 if not self.loops else 0.4, motion_noise=noise)
        if inliers < lidar.LOOP_MIN_INLIERS or (np.abs(relative(guess, pose)) > 3 * drift).any():
            return
        self.edges.append((candidate, current, pose, certainty))
        self.loops.append((candidate, current))
        for keyframe, pose in zip(
                self.keyframes, lidar.optimize_poses(poses, self.edges), strict=True):
            keyframe.pose = pose

    def save(self, path):
        """Everything the race needs: the walls, and the pictures with where they were taken."""
        points, normals = [], []
        for k in self.keyframes:
            points.append(transform(k.pose, k.points))
            normals.append(k.normals @ rotation(k.pose[2]).T)
        np.savez_compressed(path, points=np.concatenate(points), normals=np.concatenate(normals),
                            pictures=np.array(self.pictures, np.float16), places=self.places(),
                            trajectory=self.trajectory())


class Localizer(lidar.LidarSLAM):
    """Finds the car on a finished map while it races: wheels and gyro, then lidar, then camera."""

    def __init__(self, path, use_camera=True, start=np.zeros(3)):
        super().__init__(ANGLES)
        saved = np.load(path)
        # One wall point every 4 cm is enough, and keeps the matching quick.
        _, first = np.unique(np.round(saved["points"] / 0.04), axis=0, return_index=True)
        self.walls = lidar.cKDTree(saved["points"][first]), saved["normals"][first]
        self.pictures, self.places = saved["pictures"].astype(np.float32), saved["places"]
        self.use_camera, self.wheels, self.place = use_camera, Wheels(), start.copy()
        self.count = 0
        self.spread, self.unseen, self.recognized, self.lost_now = 0.05, 0, [], 0

    @property
    def speed(self):
        return self.wheels.speed or 0.0

    def _points(self, ranges):
        """At most 200 wall points, evenly spread. Matching needs no more, and a late command
        costs the car more than a slightly rougher position."""
        good = np.flatnonzero((ranges > lidar.MIN_RANGE) & (ranges < lidar.MAX_RANGE))
        points = ranges[good, None] * self.directions[good]
        cell = np.floor(points / lidar.SPACING).astype(np.int64)
        _, first = np.unique(cell[:, 0] * 100003 + cell[:, 1], return_index=True)
        first.sort()  # back in the order of the beams, so that every wall keeps its share
        self.thinned = max(len(first) / 200, 1.0)
        return points[first[np.linspace(0, len(first) - 1, min(len(first), 200)).astype(int)]]

    def _search(self, points, guess, noise):
        """The scan does not fit here: see whether it fits a little further along or back."""
        few = points[::2]
        ahead = [compose(guess, np.array((d, 0, 0))) for d in SLIDES]
        fits = [np.isfinite(self.walls[0].query(
            transform(a, few), distance_upper_bound=0.1)[0]).mean() for a in ahead]
        pose, share, certainty = lidar.match(
            points, self.walls, ahead[int(np.argmax(fits))], reach=0.3,
            motion_noise=np.array((0.2, 0.05, 0.03)), iterations=12)
        if share > 0.75:
            self.spread = 0.2
            return pose, share, certainty
        return guess, 0.0, np.diag(noise**-2.0)

    def _slipped(self, points, guess):
        """Metres along the track by which the walls ahead say the guess is wrong.

        Matching only trusts walls within some 10 cm of where it expects them, so on a long
        straight it would not notice the end wall standing 40 cm closer than expected."""
        few = points[::2]
        moved = transform(guess, few)[None] + NEARBY[:, None, None] * (
            np.cos(guess[2]), np.sin(guess[2]))
        near = self.walls[0].query(moved.reshape(-1, 2), distance_upper_bound=0.08)[0]
        fits = np.isfinite(near).reshape(len(NEARBY), -1).mean(1)
        best = int(np.argmax(fits - 0.02 * np.abs(NEARBY)))
        return NEARBY[best] if fits[best] > fits[len(NEARBY) // 2] + 0.06 else 0.0

    def update(self, sensors):
        motion, noise = self.wheels(sensors)
        guess = compose(self.place, motion)
        points = self._points(sensors.ranges)
        self.count += 1
        straight = abs(sensors.gyro[2]) < 0.5  # in a bend the walls fix the place anyway
        if self.count % 4 == 0 and straight and (slipped := self._slipped(points, guess)):
            guess = compose(guess, np.array((slipped, 0, 0)))
            noise = np.maximum(noise, (0.1, 0, 0))
        pose, share, certainty = lidar.match(
            points, self.walls, guess, reach=0.3, motion_noise=noise, iterations=8)
        certainty = certainty * self.thinned + np.diag(noise**-2.0) * (1 - self.thinned)
        if share < lidar.MIN_INLIERS:
            self.lost_scans += 1
            self.lost_now += 1
            pose, certainty = guess, np.diag(noise**-2.0)
            if self.lost_now >= 3:  # one odd scan is not a reason to jump
                pose, share, certainty = self._search(points, guess, noise)
        else:
            self.lost_now = 0
        if share >= lidar.MIN_INLIERS and certainty[0, 0] > 2 * noise[0] ** -2.0 and self.wheels.speed:
            # The walls ahead also show when the speed was wrong.
            self.wheels.speed += float(np.clip(relative(guess, pose)[0], -0.05, 0.05))
        # How far along the track the car may be off: grows with the wheels' error, and shrinks
        # to what the lidar's view of the walls ahead allows.
        self.spread = np.hypot(self.spread, noise[0])
        walls = max(certainty[0, 0] - noise[0] ** -2.0, 0) * 0.02  # neighbouring beams err alike
        self.spread = (self.spread**-2 + walls) ** -0.5
        self.unseen += 1
        if self.use_camera and self.unseen >= 8:
            self.unseen = 0
            match = camera.recognize(camera.picture(sensors.image), pose, self.pictures, self.places)
            if match is not None:
                ahead, unsure = match
                unsure *= 3  # pictures shortly after each other make the same mistake
                gain = self.spread**2 / (self.spread**2 + unsure**2)
                pose = compose(pose, np.array((gain * ahead, 0, 0)))
                self.spread *= np.sqrt(1 - gain)
                self.recognized.append((ahead, unsure, gain))
        self.motion, self.place = relative(self.place, pose), pose
        return pose
