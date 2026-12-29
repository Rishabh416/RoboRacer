"""SLAM from the camera alone: python vision_slam.py icra|iros

Uses only the pictures of the recorded mapping laps and the time each was taken: no lidar, wheels,
gyro or accelerometer. The simulator's true position and the lidar map only measure the error.

    walls    each picture's wall outlines give wall points up to 4 m away (outline.py)
    motion   the car is expected to go on as it was going; laying the wall points on those of the
             last metres corrects that
    loops    a picture that looks like one from a lap earlier shows the car is back at that place,
             and the whole path is adjusted to fit

Writes output/<track>/vision_slam.npz (path and walls after every picture, for vision_film.py).
"""

import sys
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
from scipy.spatial import cKDTree

import camera
import outline
import slam

HERE = Path(__file__).resolve().parent
compose, relative, rotation, transform = slam.compose, slam.relative, slam.rotation, slam.transform
STEP = 0.2  # metres between keyframes
RECENT = 22  # keyframes whose walls the newest picture is laid on
WALL = 0.06  # metres, how rough the wall points are at best
ALIKE = 0.05  # share of a picture's wall points that count: neighbouring columns err together
SPEEDS_UP, TURNS = 0.1, 5.0  # how fast speed (m/s2) and turning (rad/s2) usually change
LOOP_TRUST = np.diag(np.array((0.15, 0.3, 0.2)) ** -2)  # a picture that matches was taken this close by
SHIFT, SHIFT_ERROR = 0.65, 2.0  # the view shifts less than the car turns; rad/s it is unsure
DRIFT = 0.3, 0.012  # the same for the wheels and gyro
LOOP_GAP = 60  # keyframes that must lie between two visits


class Walls:
    """Wall points of some keyframes, with the direction each piece of wall faces."""

    def __init__(self, points):
        self.tree = cKDTree(points)
        away, near = self.tree.query(points, k=16, distance_upper_bound=0.35)
        use = np.isfinite(away)
        around = np.append(points, [[0, 0]], axis=0)[near]
        number = use.sum(1)
        around -= (around.sum(1) / number[:, None])[:, None]
        around *= use[..., None]
        spread, axes = np.linalg.eigh(around.transpose(0, 2, 1) @ around)
        self.normals = axes[:, :, 0]
        self.flat = (number >= 6) & (spread[:, 0] < 0.35 * spread[:, 1])

    def fit(self, points, rough, guess, trust, reach=0.5, rounds=8):
        """Pose that lays the points on these walls, given how much the guess is trusted."""
        pose, seen = guess.copy(), 0.0
        for _ in range(rounds):
            away, near = self.tree.query(transform(pose, points), distance_upper_bound=reach)
            ok = np.isfinite(away)
            ok[ok] = self.flat[near[ok]]
            if ok.sum() < 15:
                return guess, np.zeros((3, 3)), 0.0
            normal, here = self.normals[near[ok]], points[ok]
            gap = ((transform(pose, here) - self.tree.data[near[ok]]) * normal).sum(1)
            turned = normal @ rotation(pose[2])
            slope = np.column_stack((turned, turned[:, 1] * here[:, 0] - turned[:, 0] * here[:, 1]))
            size = np.hypot(WALL, rough[ok])
            weight = ALIKE / (1 + (gap / (2 * size)) ** 2) / size**2
            known = (slope * weight[:, None]).T @ slope
            step = np.linalg.solve(known + trust, trust @ relative(pose, guess)
                                   - (slope * weight[:, None]).T @ gap)
            pose = compose(pose, step)
            reach = max(0.8 * reach, 0.25)
            seen = float((np.abs(gap) < 2 * size).sum() / len(points))
        return pose, known, seen


class VisionSLAM:
    def __init__(self, speed=2.0, drift=(0.6, 0.05), pure=False):
        """``pure``: told nothing but the pictures; speed and turning are its own estimates."""
        self.speeds_up, self.shift, self.shift_error = (
            (3.0, 1.0, 1.0) if pure else (SPEEDS_UP, SHIFT, SHIFT_ERROR))
        speed = 0.0 if pure else speed
        self.drift = drift  # metres the path may be off: at once, and for every metre driven
        self.pose, self.speed, self.turning = np.zeros(3), speed, 0.0
        self.spread = np.diag((1e-6, 1e-6, 1e-6, 1.0 if pure else 0.01, 0.2))  # of pose, speed, turning
        self.keys, self.scans, self.rough, self.small = [], [], [], []
        self.edges, self.loops, self.frames, self.walls = [], [], [], None
        self.views, self.clock = [], 0.0

    def update(self, image, time, measured=None):
        """``measured``: (speed, turning) from the wheels and gyro, if they may be used."""
        points, rough, _ = outline.walls(image)
        if self.keys and measured is None:
            self._watch_turning(image, time)
        if self.keys:
            # The camera sits over the rear axle, which moves the way the car points.
            if measured is not None:
                self.speed, self.turning = measured
                self.spread[3:, :] = self.spread[:, 3:] = 0
                self.spread[3, 3], self.spread[4, 4] = 0.06**2, 0.03**2
            gone, turn = self.speed * time, self.turning * time
            motion = np.array((gone * np.cos(turn / 2), gone * np.sin(turn / 2), turn))
            guess = compose(self.pose, motion)
            change = np.eye(5)
            change[0, 2], change[1, 2] = -motion[1], motion[0]  # in the car's own directions
            change[0, 3], change[1, 4], change[2, 4] = time, gone * time / 2, time
            self.spread = change @ self.spread @ change.T
            self.spread[:2, :2] += 1e-6 * np.eye(2)
            self.spread[3, 3] += self.speeds_up**2 * time
            self.spread[4, 4] += TURNS**2 * time
            trust = np.linalg.inv(self.spread[:3, :3] + 1e-9 * np.eye(3))
            pose, known, seen = self.walls.fit(points, rough, guess, trust)
            if seen > 0.4:
                moved = relative(guess, pose)
                gain = self.spread[:, :3] @ np.linalg.inv(self.spread[:3, :3] + 1e-9 * np.eye(3))
                self.speed += float(gain[3] @ moved)
                self.turning += float(gain[4] @ moved)
                after = np.linalg.inv(trust + known)
                self.spread += gain @ (after - self.spread[:3, :3]) @ gain.T
                self.pose = pose
            else:
                self.pose = guess
        self.seen = points
        if not self.keys or np.hypot(*relative(self.keys[-1], self.pose)[:2]) > STEP:
            self._keyframe(points, rough, camera.picture(image))
        self.frames.append((len(self.keys) - 1, relative(self.keys[-1], self.pose)))
        return self.pose

    def _watch_turning(self, image, time):
        """How fast the view shifts sideways says how fast the car turns, though roughly."""
        self.clock += time
        self.views.append((self.clock, outline.light(image)))
        while len(self.views) > 2 and self.clock - self.views[1][0] >= 0.05:
            self.views.pop(0)
        gap = self.clock - self.views[0][0]
        if gap < 0.03:
            return
        rate = outline.turned(self.views[0][1], self.views[-1][1]) / gap / self.shift
        gain = self.spread[:, 4] / (self.spread[4, 4] + self.shift_error**2)
        surprise = rate - self.turning
        self.speed += gain[3] * surprise
        self.turning += gain[4] * surprise
        self.pose = compose(self.pose, gain[:3] * surprise)
        self.spread = self.spread - np.outer(gain, self.spread[4])

    def _keyframe(self, points, rough, small):
        if self.keys:
            step = relative(self.keys[-1], self.pose)
            sure = np.diag((0.02, 0.006, 0.006)) ** 2
            self.edges.append((len(self.keys) - 1, len(self.keys), step, np.linalg.inv(sure)))
        self.keys.append(self.pose.copy())
        self.scans.append(points)
        self.rough.append(rough)
        self.small.append(small)
        self._close_loop()
        now = len(self.keys)
        self._gather(range(max(0, now - RECENT), now))

    def _gather(self, which):
        self.walls = Walls(np.vstack([transform(self.keys[k], self.scans[k]) for k in which]))

    def _close_loop(self):
        now = len(self.keys) - 1
        if now < LOOP_GAP + 5 or (self.loops and now - self.loops[-1][1] < 4):
            return
        turns = np.array((-0.16, -0.08, 0, 0.08, 0.16))
        new = [camera._turned(self.small[now], t) for t in turns]
        new = np.array([v / np.linalg.norm(v) for v in new])
        old = np.array([s[:, 14:-14].ravel() for s in self.small[:now - LOOP_GAP]])
        old /= np.linalg.norm(old, axis=1)[:, None]
        alike = (new @ old.T).max(0)
        where = np.arange(len(alike))
        if self.loops:  # where the car should be, going by the last loop
            before, then = self.loops[-1][0], self.loops[-1][1]
            alike[np.abs(where - (before + now - then)) > 6] = -1
        # Many places look alike: only those the car can be at, given how far it may have drifted.
        since = STEP * (now - (self.loops[-1][1] if self.loops else 0))
        keys = np.array(self.keys)
        off = keys[:len(alike)] - keys[now]
        turned = np.abs((off[:, 2] + np.pi) % (2 * np.pi) - np.pi)
        alike[(np.hypot(off[:, 0], off[:, 1]) > self.drift[0] + self.drift[1] * since) | (turned > 0.4 + 0.01 * since)] = -1
        best = int(alike.argmax())
        if alike[best] < (0.7 if self.loops else 0.8):
            return
        near = range(max(0, best - 10), min(now - LOOP_GAP, best + 12))
        walls = Walls(np.vstack([transform(relative(self.keys[best], self.keys[k]), self.scans[k])
                                 for k in near]))
        pose, known, seen = walls.fit(self.scans[now], self.rough[now], np.zeros(3),
                                      LOOP_TRUST, reach=0.8, rounds=15)
        if seen < 0.55 or abs(pose[0]) > 0.4 or abs(pose[1]) > 0.7:
            return
        self.edges.append((best, now, pose, known + LOOP_TRUST))
        self.loops.append((best, now))
        self.keys = list(slam.lidar.optimize_poses(np.array(self.keys), self.edges))
        self.pose = self.keys[-1].copy()

    def path(self):
        return np.array([compose(self.keys[k], p) for k, p in self.frames])

    def points(self):
        return np.vstack([transform(k, s) for k, s in zip(self.keys, self.scans)])


def aligned(a, b):
    """Turn and move path ``a`` onto ``b``: (rotation, shift)."""
    H = (a - a.mean(0)).T @ (b - b.mean(0))
    R = rotation(np.arctan2(H[0, 1] - H[1, 0], H[0, 0] + H[1, 1]))
    return R, b.mean(0) - R @ a.mean(0)


def pictures(record):
    """Each picture and the seconds since the one before."""
    d = np.load(record)
    ends, data, timer = np.r_[0, d["jpeg_ends"]], d["jpeg"], d["lap_time"]
    for i in range(len(timer)):
        time = timer[i] - timer[i - 1] if i else 0.0
        image = cv2.imdecode(data[ends[i]:ends[i + 1]], cv2.IMREAD_COLOR)
        yield image[..., ::-1].copy(), float(np.clip(time if time >= 0 else timer[i] + 0.007, 0, 0.3))


def driven(record):
    """Speed and turning from the wheels and gyro, for every picture."""
    d, wheels, out = np.load(record), slam.Wheels(), []
    timer = d["lap_time"]
    for i in range(len(timer)):
        last = timer[i - 1] + 0.007 if i and timer[i] < timer[i - 1] else 0.0
        wheels(SimpleNamespace(timer=(timer[i], last), wheels=d["wheels"][i], gyro=d["gyro"][i],
                               acceleration=d["acceleration"][i]))
        out.append((wheels.speed or 0.0, d["gyro"][i][2]))
    return np.array(out)


def main():
    from make_map import truth
    track = sys.argv[1]
    folder = HERE / "output" / track
    live, seen, keys_at, moved, felt = [], [], [], [], []
    helped = "--wheels" in sys.argv  # wheels and gyro too, but still no lidar
    pure = "--pure" in sys.argv  # not even told the mapping speed
    made = VisionSLAM(drift=DRIFT) if helped else VisionSLAM(pure=pure)
    motion = driven(folder / "mapping_laps.npz") if helped else None
    for i, (image, time) in enumerate(pictures(folder / "mapping_laps.npz")):
        live.append(made.update(image, time, motion[i] if helped else None).copy())
        seen.append(made.seen)
        felt.append((made.speed, made.turning))
        if len(made.loops) > (keys_at[-1][1] if keys_at else 0):
            moved.append(np.array(made.keys))  # the path as this loop has just corrected it
        keys_at.append((len(made.keys), len(made.loops)))
    path, (true, _) = made.path(), truth(folder / "mapping_laps.npz")
    true = np.array([compose(t, np.array((-0.2883, 0, 0))) for t in true])  # the camera's place
    R, shift = aligned(path[:, :2], true[:, :2])
    error = np.linalg.norm(path[:, :2] @ R.T + shift - true[:, :2], axis=1)
    length = lambda p: np.linalg.norm(np.diff(p[:, :2], axis=0), axis=1).sum()
    start = np.linalg.norm(np.array(live)[:, :2] - true[:, :2], axis=1)
    print(f"  while driving, from the common start: mean {start.mean():.2f} m, worst {start.max():.2f} m")
    print(f"{track}: {len(made.loops)} loops {made.loops[:3]}, path {length(path):.1f} m (truly {length(true):.1f}), "
          f"error mean {100 * error.mean():.0f} cm, worst {100 * error.max():.0f} cm")
    np.savez_compressed(
        folder / ("vision_slam_wheels.npz" if helped else "vision_slam_pure.npz" if pure else "vision_slam.npz"), path=path, live=np.array(live), true=true, points=made.points(),
        keys=np.array(made.keys), keys_at=np.array(keys_at), loops=np.array(made.loops), R=R, shift=shift,
        error=error, seen=np.vstack(seen), seen_ends=np.cumsum([len(s) for s in seen]),
        moved=np.vstack(moved) if moved else np.zeros((0, 3)), moved_ends=np.cumsum([len(m) for m in moved]),
        felt=np.array(felt), scans=np.vstack(made.scans), point_key=np.repeat(np.arange(len(made.keys)), [len(s) for s in made.scans]))


if __name__ == "__main__":
    main()
