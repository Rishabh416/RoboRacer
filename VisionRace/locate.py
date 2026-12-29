"""Part 3's position: find the car in the map that vision SLAM drew on the first lap.

SLAM on its own adds one small error to the next. With a finished map there is nothing to add up:
each image is compared with the nearest view stored in the map.

    predict   the car keeps moving the way it just did
    redraw    the stored view as it should look from the predicted place (the road is nearly flat)
    compare   where each stored corner really is in the image (optical flow)
    solve     the camera position that puts all corners there
"""

import cv2
import numpy as np
from fusion import vision_slam
from localize import PIXELS, GuidedVision

CORNERS = 250  # per stored view
WINDOW = 12  # stored views before and after the last one used that may be nearest now
ALLOWED = 12.0  # pixels a corner may be from where it is expected, after the image's shift


def view(image, depth, K):
    """What the map stores of one place: the image, corners with their 3-D points, the ground."""
    valid = ((depth > vision_slam.MIN_DEPTH) & (depth < vision_slam.MAX_DEPTH)).astype(np.uint8)
    valid = cv2.erode(valid * 255, np.ones((7, 7), np.uint8))
    pixels = np.empty((0, 2), np.float32)
    # Half of the corners from the near half of the ground, which shows most exactly where we are.
    for share in ((depth < 1.5), (depth >= 1.5)):
        found = cv2.goodFeaturesToTrack(
            image, CORNERS // 2, 0.005, 9, mask=valid * share.astype(np.uint8))
        if found is not None:
            pixels = np.concatenate((pixels, found.reshape(-1, 2)))
    smooth = cv2.blur(depth.astype(np.float32), (5, 5))  # less noise in the depth
    column, row = np.rint(pixels).astype(int).T
    z = smooth[row, column]
    points = np.column_stack(((pixels[:, 0] - K[0, 2]) / K[0, 0] * z,
                              (pixels[:, 1] - K[1, 2]) / K[1, 1] * z, z)).astype(float)
    near = points[points[:, 2] < 3]
    near = near if len(near) > 10 else points
    ground = np.linalg.lstsq(near, np.ones(len(near)), rcond=None)[0]  # ground . point = 1
    return dict(image=image, pixels=pixels, points=points, ground=ground)


class MapLocator:
    def __init__(self, K, poses, views, start):
        self.K, self.poses, self.views = np.asarray(K, float), np.asarray(poses), views
        self.solver = GuidedVision(K, loop_closing=False)
        self.pose, self.motion = np.array(start), np.eye(4)
        self.near = int(self._score(np.arange(len(views))).argmin())
        self.lost, self.found = 0, np.empty((0, 2))

    def _score(self, which):
        """How badly each stored view suits the current place: distance, and turn."""
        poses = self.poses[which]
        distance = np.linalg.norm(poses[:, :3, 3] - self.pose[:3, 3], axis=1)
        facing = np.clip(poses[:, :3, 2] @ self.pose[:3, 2], -1, 1)
        return distance + 1.5 * np.arccos(facing)

    def process(self, rgb):
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        before, self.pose = self.pose, self.pose @ self.motion
        window = (self.near + np.arange(-WINDOW, WINDOW + 1)) % len(self.views)
        self.near = int(window[self._score(window).argmin()])
        self.found = np.empty((0, 2))
        for _ in range(2):  # the second time from a better place, when the first was far out
            moved = self._compare(gray)
            if moved is None or moved < 0.03:
                break
        if moved is None:
            self.lost += 1
        self.motion = np.linalg.inv(before) @ self.pose
        return self.pose

    def _compare(self, gray):
        """Correct the pose with this image; metres it moved, or None without enough corners."""
        stored, (height, width) = self.views[self.near], gray.shape
        change = np.linalg.inv(self.pose) @ self.poses[self.near]  # stored view -> here
        points = vision_slam.transform(change, stored["points"])
        flat = self.K @ (change[:3, :3] + np.outer(change[:3, 3], stored["ground"])) @ np.linalg.inv(self.K)
        drawn = cv2.warpPerspective(stored["image"], flat, (width, height), flags=cv2.INTER_LINEAR)
        at = cv2.perspectiveTransform(stored["pixels"][:, None].astype(np.float64), flat)[:, 0]
        expected = self.solver._project(points)
        seen = (points[:, 2] > 0.2) & ((at > 8) & (at < (width - 8, height - 8))).all(1) & (
            (expected > 0) & (expected < (width, height))).all(1)
        points, at, expected = points[seen], at[seen].astype(np.float32), expected[seen].astype(np.float32)
        if len(points) < vision_slam.MIN_INLIERS:
            return None
        total = np.zeros(2)
        for _ in range(2):
            pixels, found, _ = cv2.calcOpticalFlowPyrLK(
                drawn, gray, at, expected.copy(), winSize=(21, 21), maxLevel=2,
                flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
            shift = GuidedVision._shift(pixels - expected, found.ravel() == 1)
            expected, total = expected + shift, total + shift
        keep = (found.ravel() == 1) & (np.linalg.norm(pixels - expected, axis=1) < ALLOWED)
        if keep.sum() < vision_slam.MIN_INLIERS:
            return None
        move, fits = self.solver._fit(points[keep], pixels[keep], total)
        if fits.sum() < vision_slam.MIN_INLIERS:
            return None
        self.pose = self.pose @ move
        self.found = pixels[keep][fits]
        return float(np.linalg.norm(move[:3, 3]))
