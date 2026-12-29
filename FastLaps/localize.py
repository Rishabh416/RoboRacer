"""Vision + LiDAR SLAM that keeps its place at racing speed.

RaceTest's version loses metres on the long straight above 6 m/s. The floorboards and the
ribs of the ducts repeat every few centimetres while the car moves up to 40 cm between
images, so the camera matched each corner to a look-alike and reported hardly any motion.

Here the camera starts from how the car was just moving. A car cannot change its speed by
much in 0.04 s, so a corner may only be found close to where that motion puts it, and the
camera's new position is the one that best fits both the corners and that motion.

Recognizing a place again is held to the same idea: see ``SteadySLAM``.
"""

import cv2
import numpy as np
from fusion import VISION_NOISE, VisionLidar, lidar_slam, vision_slam

SURPRISE = 0.015  # metres the car's motion usually differs from the last one, at 10 m/s2
JOLT = 45.0  # pixels the whole image can shift when the car pitches or turns
PIXELS = 1.5  # how exactly a corner is found again
# How far the car's motion can differ from the last one when the camera has lost track: forward,
# left (m), heading (rad). LidarSLAM's own 5 cm lets a scan slide round the half circle, whose
# wall looks the same everywhere, and the wrong motion then keeps the camera from recovering.
BLIND_NOISE = np.array((0.012, 0.008, 0.012))
# How far the position can have drifted since a place was last recognized: a fixed part, and a
# part for each metre driven. Forward, left (m), heading (rad).
DRIFT_START, DRIFT = np.array((0.02, 0.02, 0.005)), np.array((0.004, 0.004, 0.0005))

# With a known map: how far ahead or behind (m) the car may really be, after a straight.
SLIDES = np.array([d for d in np.arange(-4, 4.1, 0.25) if d])
# With a known map: the camera's forward step is not believed when it is this far (m) from what
# the speed command should have given. The command's is right to 0.01 m in 2 of 3 steps.
DOUBT = 0.03


class GuidedVision(vision_slam.VisualSLAM):
    """VisualSLAM that looks for the camera's motion near the one it expects."""

    def _track(self, gray):
        guess = self.relative @ self.motion
        self.relative = guess
        camera = vision_slam.transform(np.linalg.inv(guess), self.points)
        expected = self._project(camera).astype(np.float32)
        height, width = gray.shape
        seen = (camera[:, 2] > 0.15) & np.all(
            (expected >= 0) & (expected < (width, height)), axis=1)
        self.points, self.pixels = self.points[seen], self.pixels[seen]
        camera, expected = camera[seen], expected[seen]
        if len(expected) >= vision_slam.MIN_INLIERS:
            nearer = self._project(camera - (0, 0, 2 * SURPRISE))
            allowed = np.linalg.norm(nearer - expected, axis=1) + 4 * PIXELS
            # A jolt that tips or turns the camera shifts the whole image by about the same
            # amount: find that shift first, then look for each corner where it now should be.
            total = np.zeros(2)
            for _ in range(2):
                pixels, found, _ = cv2.calcOpticalFlowPyrLK(
                    self.previous, gray, self.pixels, expected.copy(), winSize=(21, 21),
                    maxLevel=2, flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
                shift = self._shift(pixels - expected, found.ravel() == 1)
                expected, total = expected + shift, total + shift
            keep = ((found.ravel() == 1) & np.all((pixels >= 0) & (pixels < (width, height)), axis=1)
                    & (np.linalg.norm(pixels - expected, axis=1) < allowed))
            self.pixels, self.points = pixels[keep], self.points[keep]
            move, fits = self._fit(camera[keep], self.pixels, total)
            if fits.sum() >= vision_slam.MIN_INLIERS:
                self.relative = guess @ move
                self.pixels, self.points = self.pixels[fits], self.points[fits]
                return True
        self.pixels, self.points = self.pixels[:0], self.points[:0]
        return False

    @staticmethod
    def _shift(moved, found):
        """The image shift most corners agree on: the one with the most others within 3 px."""
        moved = moved[found & (np.abs(moved) < JOLT).all(1)]
        if len(moved) < vision_slam.MIN_INLIERS:
            return np.zeros(2, np.float32)
        near = np.linalg.norm(moved[:, None] - moved[None], axis=2) < 3
        return moved[near[near.sum(1).argmax()]].mean(0)

    def _fit(self, points, pixels, shift):
        """The camera's move away from the expected pose, and which corners agree with it.

        Gauss-Newton on turn and position: corners far from where the pose puts them count
        less (they are look-alikes), and the position is held near the expected one.
        """
        focal = self.K[0, 0]
        turn, place = np.array((-shift[1], shift[0], 0)) / -focal, np.zeros(3)
        held = np.r_[np.full(3, 0.05), np.full(3, SURPRISE)] ** -2.0
        for _ in range(10):
            R = cv2.Rodrigues(turn)[0]
            x, y, z = ((points - place) @ R).T  # from the moved camera
            z = np.maximum(z, 0.05)
            error = np.column_stack((focal * x / z, focal * y / z)) + self.K[:2, 2] - pixels
            size = np.linalg.norm(error, axis=1)
            weight = 1 / (1 + (size / (2 * PIXELS)) ** 2) / PIXELS**2
            zero = np.zeros(len(z))
            by_point = focal * np.stack((
                np.column_stack((1 / z, zero, -x / z**2)),
                np.column_stack((zero, 1 / z, -y / z**2))), axis=1)
            # A small further turn w of the camera moves a point p by p x w, a step by -R^T step.
            seen = np.column_stack((x, y, z))
            by_turn = by_point @ np.cross(np.eye(3)[None], -seen[:, None]).transpose(0, 2, 1)
            slope = np.concatenate((by_turn, -by_point @ R.T), axis=2)
            weighted = slope * weight[:, None, None]
            matrix = np.einsum("nki,nkj->ij", weighted, slope) + np.diag(held)
            vector = np.einsum("nki,nk->i", weighted, error) + held * np.r_[turn * 0, place]
            step = -np.linalg.solve(matrix, vector)
            turn = cv2.Rodrigues(R @ cv2.Rodrigues(step[:3])[0])[0].ravel()
            place = place + step[3:]
            if np.abs(step).max() < 1e-5:
                break
        move = np.eye(4)
        move[:3, :3], move[:3, 3] = cv2.Rodrigues(turn)[0], place
        return move, size < 3 * PIXELS


class SteadySLAM(lidar_slam.LidarSLAM):
    """LidarSLAM that is not fooled by the half circle when it recognizes a place.

    All round the half circle a scan looks the same, so matching it with an old part of the map
    could turn the car's position by 10 degrees along the bend. Here the match also weighs how
    far the position can have drifted since the last time a place was recognized: directions
    that the walls do not settle stay where they were.
    """

    def _close_loop(self):
        current = len(self.keyframes) - 1
        old = current - lidar_slam.LOOP_MIN_GAP
        since = current - (self.loops[-1][1] if self.loops else 0)
        if old <= 0 or (self.loops and since < lidar_slam.LOOP_COOLDOWN):
            return
        poses = np.array([k.pose for k in self.keyframes])
        distance = np.linalg.norm(poses[:old, :2] - poses[current, :2], axis=1)
        drift = DRIFT_START + DRIFT * since * lidar_slam.KEYFRAME_DISTANCE
        candidate = int(distance.argmin())
        if distance[candidate] > 0.5 + 3 * drift[0]:
            return
        half = lidar_slam.SUBMAP // 2
        near = range(max(0, candidate - half), min(old, candidate + half) + 1)
        guess = lidar_slam.relative(poses[candidate], poses[current])
        pose, inliers, certainty = lidar_slam.match(
            self.keyframes[current].points, self._submap(candidate, near), guess,
            reach=1.0 if not self.loops else 0.3, motion_noise=drift)
        moved = np.abs(lidar_slam.relative(guess, pose))
        if inliers < lidar_slam.LOOP_MIN_INLIERS or (moved > 3 * drift).any():
            return
        self.edges.append((candidate, current, pose, certainty))
        self.loops.append((candidate, current))
        for keyframe, pose in zip(
                self.keyframes, lidar_slam.optimize_poses(poses, self.edges), strict=True):
            keyframe.pose = pose


class KnownWalls(lidar_slam.LidarSLAM):
    """Matches each scan with a wall map made beforehand, so the position error cannot build up.

    SLAM drifts until it sees a place again. On a 430 m lap that is more than the width of the
    track. The walls here are the ones the race line was planned between.
    """

    def __init__(self, angles, track):
        super().__init__(angles)
        middle, right, left = track[:, :2], track[:, 2:3], track[:, 3:4]
        ahead = np.roll(middle, -1, axis=0) - np.roll(middle, 1, axis=0)
        side = np.column_stack((-ahead[:, 1], ahead[:, 0])) / np.linalg.norm(ahead, axis=1)[:, None]
        points, normals = [], []
        for wall, width in ((middle + left * side, left), (middle - right * side, right)):
            along = np.roll(wall, -1, axis=0) - np.roll(wall, 1, axis=0)
            along /= np.maximum(np.linalg.norm(along, axis=1), 1e-6)[:, None]
            # Where a bend is tighter than the track is wide, the offset line folds over itself.
            clear = lidar_slam.cKDTree(middle).query(wall)[0] > width[:, 0] - 0.05
            points.append(wall[clear])
            normals.append(np.column_stack((-along[:, 1], along[:, 0]))[clear])
        self.walls = np.concatenate(points), np.concatenate(normals)
        self.slides = 0
        self.map, self.place, self.motion = None, np.zeros(3), np.zeros(3)

    def start_at(self, start):
        """The walls as seen from the start, which is where poses are measured from."""
        points, normals = self.walls
        turn = lidar_slam.rotation(start[2])
        self.map = lidar_slam.cKDTree((points - start[:2]) @ turn), normals @ turn

    def _fit(self, pose, points):
        """The share of points within 10 cm of a wall."""
        distance, _ = self.map[0].query(
            lidar_slam.transform(pose, points), distance_upper_bound=0.1)
        return np.isfinite(distance).mean()

    def process(self, ranges, motion=None, motion_noise=lidar_slam.MOTION_NOISE):
        points, _ = self._walls(np.asarray(ranges, float))
        guess = lidar_slam.compose(self.place, self.motion if motion is None else motion)
        pose, share, _ = lidar_slam.match(
            points, self.map, guess, reach=0.3, motion_noise=motion_noise)
        # Along a straight nothing holds the car's place, so by the next bend it can be metres
        # off. If the scan fits clearly better further ahead or behind, it is there.
        ahead = np.column_stack((SLIDES, 0 * SLIDES, 0 * SLIDES))
        fits = [self._fit(lidar_slam.compose(pose, a), points) for a in ahead]
        best = int(np.argmax(fits))
        if fits[best] > self._fit(pose, points) + 0.1:
            other, new_share, _ = lidar_slam.match(
                points, self.map, lidar_slam.compose(pose, ahead[best]), reach=0.3,
                motion_noise=np.array((0.3, 0.05, 0.05)))
            if new_share > share + 0.1:
                # The motion stays what was measured: the car did not jump, its place did.
                self.motion, self.place = lidar_slam.relative(self.place, pose), other
                self.slides += 1
                return other
        if share < lidar_slam.MIN_INLIERS:
            self.lost_scans += 1
            pose = guess
        self.motion, self.place = lidar_slam.relative(self.place, pose), pose
        return pose


class FastVisionLidar(VisionLidar):
    def __init__(self, angles, K, camera_to_scanner, track=None):
        # The scanner reaches 30 m. LidarSLAM stops at 15, but the wall at the far end of the
        # straight is what tells the car how far along it is.
        lidar_slam.MAX_RANGE = 30.0
        super().__init__(angles, K, camera_to_scanner)
        self.slam = SteadySLAM(angles) if track is None else KnownWalls(angles, track)
        self.vision = GuidedVision(K, loop_closing=False)

    def process(self, ranges, rgb, depth, expected=None):
        """``expected``: metres the car should have moved forward, going by its speed command."""
        x, y, turn = self.slam.motion
        if expected is not None:
            x = expected
        moved = np.eye(4)
        moved[:2] = ((np.cos(turn), -np.sin(turn), 0, x), (np.sin(turn), np.cos(turn), 0, y))
        self.vision.motion = np.linalg.inv(self.mount) @ moved @ self.mount
        lost = self.vision.lost_frames
        before, self.camera_pose = self.camera_pose, self.vision.process(rgb, depth)
        if before is None or self.vision.lost_frames != lost:
            self.steps.append(np.full(3, np.nan))
            if expected is not None:
                return self.slam.process(ranges, np.array((x, y, turn)), BLIND_NOISE)
            return self.slam.process(ranges, motion_noise=BLIND_NOISE)
        moved = self.mount @ np.linalg.inv(before) @ self.camera_pose @ np.linalg.inv(self.mount)
        step = np.array((moved[0, 3], moved[1, 3], np.arctan2(moved[1, 0], moved[0, 0])))
        self.steps.append(step)
        if expected is not None and abs(step[0] - expected) > DOUBT:
            return self.slam.process(ranges, np.array((x, y, turn)), BLIND_NOISE)
        return self.slam.process(ranges, step, VISION_NOISE)


class VisionOnly:
    """Vision SLAM on its own: colour and depth images, no lidar. Its loops are closed by VisionSLAM."""

    def __init__(self, K, camera_to_scanner):
        self.vision, self.mount = GuidedVision(K, loop_closing=True), camera_to_scanner
        self.slam = self  # race.py reads the last motion from here
        self.motion, self.steps = np.zeros(3), []

    def _flat(self, pose):
        """A camera pose as the scanner's x, y, heading."""
        moved = self.mount @ pose @ np.linalg.inv(self.mount)
        return np.array((moved[0, 3], moved[1, 3], np.arctan2(moved[1, 0], moved[0, 0])))

    def process(self, ranges, rgb, depth, expected=None):
        vision = self.vision
        before = vision.pose if vision.keyframes else None
        loops, lost = len(vision.loops), vision.lost_frames
        pose = vision.process(rgb, depth)
        if before is not None and len(vision.loops) == loops:  # a closed loop is not a movement
            vision.motion = np.linalg.inv(before) @ pose
            self.motion = self._flat(vision.motion)
        self.steps.append(self.motion if vision.lost_frames == lost else np.full(3, np.nan))
        return self._flat(pose)
