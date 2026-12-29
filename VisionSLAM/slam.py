"""Compact RGB-D visual SLAM. Input: colour + depth images. Output: camera poses + map.

    track     follow corners from frame to frame (optical flow) and solve the camera
              pose from their known 3-D positions (PnP + RANSAC)
    keyframe  every ~0.6 m, or when corners run out, add new corners and save the
              view to the map
    loop      recognise an earlier keyframe (ORB matching) and spread the accumulated
              drift over the whole path (pose graph)

Poses are 4x4 camera-to-world matrices; the world frame is the first camera.
Camera axes follow OpenCV: x right, y down, z forward.
"""

from dataclasses import dataclass

import cv2
import numpy as np
from scipy.sparse import csr_matrix, diags
from scipy.sparse.linalg import spsolve
from scipy.spatial.transform import Rotation

MIN_DEPTH, MAX_DEPTH = 0.4, 8.0  # metres; nearer is the car itself, farther is too noisy
MAX_TRACKS = 500
MIN_INLIERS = 15  # fewer than this and the frame counts as lost
KEYFRAME_DISTANCE, KEYFRAME_ANGLE = 0.6, np.radians(8)
LOOP_MIN_GAP = 30  # keyframes that must pass before a place can count as revisited
LOOP_MIN_INLIERS = 40
LOOP_COOLDOWN = 5  # keyframes between loop closures


@dataclass
class Keyframe:
    pose: np.ndarray
    points: np.ndarray  # ORB feature positions in this camera's frame
    descriptors: np.ndarray
    cloud: np.ndarray  # sampled surface points in this camera's frame, for the map
    colors: np.ndarray


def transform(pose, points):
    return points @ pose[:3, :3].T + pose[:3, 3]


def rotation_angle(pose):
    return np.arccos(np.clip((np.trace(pose[:3, :3]) - 1) / 2, -1, 1))


class VisualSLAM:
    def __init__(self, K, loop_closing=True):
        self.K = np.asarray(K, dtype=np.float64)
        self.loop_closing = loop_closing
        self.orb = cv2.ORB_create(1500)
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
        self.keyframes: list[Keyframe] = []
        self.edges = []  # (i, j, pose of j seen from i)
        self.loops = []  # (i, j) keyframe pairs
        self.frames = []  # (keyframe index, pose relative to it), one per image
        self.lost_frames = 0
        # Everything live is relative to the newest keyframe, so a loop closure
        # that moves the keyframes moves the camera and its tracks with them.
        self.relative = np.eye(4)
        self.motion = np.eye(4)
        self.pixels = np.empty((0, 2), np.float32)
        self.points = np.empty((0, 3))

    @property
    def pose(self):
        return self.keyframes[-1].pose @ self.relative

    def trajectory(self):
        """Every frame's pose, including all loop corrections so far."""
        return np.array([self.keyframes[k].pose @ rel for k, rel in self.frames])

    def map_points(self):
        clouds = [transform(k.pose, k.cloud) for k in self.keyframes]
        return np.concatenate(clouds), np.concatenate([k.colors for k in self.keyframes])

    def process(self, rgb, depth):
        """Add one image pair (uint8 RGB, depth in metres) and return the camera pose."""
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        if not self.keyframes:
            self._add_keyframe(np.eye(4), gray, rgb, depth)
        else:
            tracked = self._track(gray)
            self.lost_frames += not tracked
            moved = np.linalg.norm(self.relative[:3, 3]) > KEYFRAME_DISTANCE
            turned = rotation_angle(self.relative) > KEYFRAME_ANGLE
            if moved or turned or not tracked or len(self.points) < MAX_TRACKS // 8:
                self._add_keyframe(self.pose, gray, rgb, depth)
        self.previous = gray
        self.frames.append((len(self.keyframes) - 1, self.relative.copy()))
        return self.pose

    # --- tracking -----------------------------------------------------------------

    def _track(self, gray):
        """Update the camera pose from the last image; False when tracking is lost."""
        guess = self.relative @ self.motion  # constant velocity
        if len(self.points) >= MIN_INLIERS:
            camera = transform(np.linalg.inv(guess), self.points)
            start = self._project(camera)
            start = np.where(camera[:, 2:] > 0.1, start, self.pixels).astype(np.float32)
            pixels, found, _ = cv2.calcOpticalFlowPyrLK(
                self.previous, gray, self.pixels, start.copy(),
                winSize=(21, 21), maxLevel=3, flags=cv2.OPTFLOW_USE_INITIAL_FLOW,
            )
            height, width = gray.shape
            inside = np.all((pixels >= 0) & (pixels < (width, height)), axis=1)
            keep = (found.ravel() == 1) & inside
            self.pixels, self.points = pixels[keep], self.points[keep]
            solved = self._solve_pose(self.points, self.pixels)
            if solved is not None and len(solved[1]) >= MIN_INLIERS:
                pose, inliers = solved
                self.motion = np.linalg.inv(self.relative) @ pose
                self.relative = pose
                self.pixels, self.points = self.pixels[inliers], self.points[inliers]
                return True
        self.relative = guess  # coast on the last motion and start new tracks
        self.pixels, self.points = self.pixels[:0], self.points[:0]
        return False

    def _solve_pose(self, points, pixels):
        """Camera pose in the frame of ``points``, and which points agree with it."""
        if len(points) < 6:
            return None
        points, pixels = points.astype(np.float64), pixels.astype(np.float64)
        ok, rvec, tvec, inliers = cv2.solvePnPRansac(
            points, pixels, self.K, None,
            iterationsCount=200, reprojectionError=2.0, flags=cv2.SOLVEPNP_AP3P,
        )
        if not ok or inliers is None or len(inliers) < 6:
            return None
        inliers = inliers.ravel()
        rvec, tvec = cv2.solvePnPRefineLM(
            points[inliers], pixels[inliers], self.K, None, rvec, tvec
        )
        world_to_camera = np.eye(4)
        world_to_camera[:3, :3] = cv2.Rodrigues(rvec)[0]
        world_to_camera[:3, 3] = tvec.ravel()
        return np.linalg.inv(world_to_camera), inliers

    # --- mapping ------------------------------------------------------------------

    def _add_keyframe(self, pose, gray, rgb, depth):
        valid = ((depth > MIN_DEPTH) & (depth < MAX_DEPTH)).astype(np.uint8) * 255
        # Stay off the borders of valid depth, where a pixel mixes near and far.
        valid = cv2.erode(valid, np.ones((7, 7), np.uint8))

        if self.keyframes:
            self.edges.append((len(self.keyframes) - 1, len(self.keyframes), self.relative))
            self.points = transform(np.linalg.inv(self.relative), self.points)
        self.relative = np.eye(4)

        # Top up the tracked corners, away from the ones already followed.
        free = valid.copy()
        for x, y in self.pixels.astype(int):
            cv2.circle(free, (int(x), int(y)), 10, 0, -1)
        wanted = MAX_TRACKS - len(self.pixels)
        corners = (
            cv2.goodFeaturesToTrack(gray, wanted, 0.005, 10, mask=free) if wanted > 0 else None
        )
        if corners is not None:
            corners = corners.reshape(-1, 2)
            self.pixels = np.concatenate((self.pixels, corners)).astype(np.float32)
            self.points = np.concatenate((self.points, self._lift(corners, depth)))

        keypoints, descriptors = self.orb.detectAndCompute(gray, valid)
        pixels = np.array([k.pt for k in keypoints], np.float32).reshape(-1, 2)
        rows, columns = np.nonzero(valid[::12, ::12])
        sample = np.column_stack((columns, rows)) * 12
        self.keyframes.append(
            Keyframe(pose, self._lift(pixels, depth), descriptors,
                     self._lift(sample, depth), rgb[sample[:, 1], sample[:, 0]])
        )
        if self.loop_closing and descriptors is not None:
            self._close_loop(pixels, descriptors)

    def _lift(self, pixels, depth):
        """Pixels to 3-D points in the camera frame, using the depth image."""
        column, row = np.rint(pixels).astype(int).T
        z = depth[row, column]
        x = (pixels[:, 0] - self.K[0, 2]) / self.K[0, 0] * z
        y = (pixels[:, 1] - self.K[1, 2]) / self.K[1, 1] * z
        return np.column_stack((x, y, z)).astype(np.float64)

    def _project(self, points):
        z = np.maximum(points[:, 2:], 1e-3)
        return points[:, :2] / z * self.K[[0, 1], [0, 1]] + self.K[:2, 2]

    # --- loop closing -------------------------------------------------------------

    def _close_loop(self, pixels, descriptors):
        current = len(self.keyframes) - 1
        old = current - LOOP_MIN_GAP
        if old <= 0 or (self.loops and current - self.loops[-1][1] < LOOP_COOLDOWN):
            return
        poses = np.array([k.pose for k in self.keyframes])
        distance = np.linalg.norm(poses[:old, :3, 3] - poses[current, :3, 3], axis=1)
        facing = poses[:old, :3, 2] @ poses[current, :3, 2]
        # Drift grows with distance driven, so the search radius does too.
        travelled = np.linalg.norm(np.diff(poses[:, :3, 3], axis=0), axis=1).sum()
        distance[(facing < 0.7) | (distance > 1.0 + 0.05 * travelled)] = np.inf

        for candidate in np.argsort(distance)[:3]:
            keyframe = self.keyframes[candidate]
            if not np.isfinite(distance[candidate]) or keyframe.descriptors is None:
                continue
            pairs = self.matcher.knnMatch(descriptors, keyframe.descriptors, k=2)
            good = [p[0] for p in pairs if len(p) == 2 and p[0].distance < 0.8 * p[1].distance]
            solved = self._solve_pose(
                keyframe.points[[m.trainIdx for m in good]], pixels[[m.queryIdx for m in good]]
            ) if good else None
            if solved is not None and len(solved[1]) >= LOOP_MIN_INLIERS:
                self.edges.append((int(candidate), current, solved[0]))
                self.loops.append((int(candidate), current))
                for keyframe, pose in zip(self.keyframes, optimize_poses(poses, self.edges)):
                    keyframe.pose = pose
                return


def optimize_poses(poses, edges, iterations=8):
    """Move the poses to best agree with every relative measurement; pose 0 stays put.

    Gauss-Newton: each edge gives six errors (rotation, position) that depend on its
    two poses only, so every iteration is one small sparse linear solve.
    """
    first, second = np.array([e[0] for e in edges]), np.array([e[1] for e in edges])
    measured = np.array([e[2] for e in edges])
    measured_inverse = Rotation.from_matrix(measured[:, :3, :3]).inv()
    rotations, positions = Rotation.from_matrix(poses[:, :3, :3]), poses[:, :3, 3].copy()
    weights = np.tile((3.0, 3.0, 3.0, 1.0, 1.0, 1.0), len(edges))  # radians vs metres
    rows = np.arange(6 * len(edges)).reshape(-1, 6, 1).repeat(6, axis=2)
    columns = [(6 * k[:, None, None] + np.arange(6)).repeat(6, axis=1) for k in (first, second)]
    shape = (6 * len(edges), 6 * len(poses))

    for _ in range(iterations):
        back = rotations[first].inv()
        offset = back.apply(positions[second] - positions[first])
        error = np.hstack((
            (measured_inverse * back * rotations[second]).as_rotvec(),
            offset - measured[:, :3, 3],
        )).ravel()

        # How the errors change with each pose's (rotation, position).
        by_first, by_second = np.zeros((2, len(edges), 6, 6))
        by_first[:, :3, :3] = -(rotations[second].inv() * rotations[first]).as_matrix()
        by_first[:, 3:, :3] = np.cross(offset[:, None], np.eye(3)).transpose(0, 2, 1)
        by_first[:, 3:, 3:] = -back.as_matrix()
        by_second[:, :3, :3] = np.eye(3)
        by_second[:, 3:, 3:] = back.as_matrix()

        jacobian = sum(
            csr_matrix((block.ravel(), (rows.ravel(), column.ravel())), shape)
            for block, column in zip((by_first, by_second), columns)
        )[:, 6:]
        weighted = jacobian.T @ diags(weights**2)
        change = spsolve((weighted @ jacobian).tocsc(), -weighted @ error).reshape(-1, 6)
        change = np.vstack((np.zeros(6), change))
        rotations = rotations * Rotation.from_rotvec(change[:, :3])
        positions += change[:, 3:]
        if np.abs(change).max() < 1e-5:
            break

    result = np.tile(np.eye(4), (len(poses), 1, 1))
    result[:, :3, :3], result[:, :3, 3] = rotations.as_matrix(), positions
    return result
