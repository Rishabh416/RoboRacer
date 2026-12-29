"""Part 1's map: vision SLAM that finds its way back to the start of a long lap."""

import numpy as np
from fusion import vision_slam
from localize import GuidedVision

LAP_AT_LEAST = 100.0  # metres driven before a place can be the start again
SEARCH = 0.1  # a place is looked for within this share of the distance driven
NEARBY = 1.5  # metres between two views of one place
TRIES = 80  # older views compared with each new one until the lap is closed


class TrackMapper(GuidedVision):
    """VisualSLAM whose first loop is searched for much wider than the drift it expects.

    VisualSLAM compares a new view with the three old ones nearest to where it thinks it is.
    After 430 m that is tens of metres off, so none of the three is the right one.
    """

    def __init__(self, K):
        super().__init__(K, loop_closing=True)
        self.images = []  # one grey image per keyframe, to find the way by when racing
        self.driven = 0.0

    def _add_keyframe(self, pose, gray, rgb, depth):
        self.driven += np.linalg.norm(self.relative[:3, 3])
        self.images.append(gray)
        super()._add_keyframe(pose, gray, rgb, depth)

    def _close_loop(self, pixels, descriptors):
        current = len(self.keyframes) - 1
        if self.driven < LAP_AT_LEAST or (
                self.loops and current - self.loops[-1][1] < vision_slam.LOOP_COOLDOWN):
            return
        poses = np.array([k.pose for k in self.keyframes])
        if self.loops:  # the next views follow on from the last one recognized
            old = self.loops[-1][0] + current - self.loops[-1][1]
            candidates = [k for k in range(old - 6, old + 7) if 0 <= k < current - 50]
        else:
            old = current - round(LAP_AT_LEAST / vision_slam.KEYFRAME_DISTANCE)
            distance = np.linalg.norm(poses[:max(old, 0), :3, 3] - poses[current, :3, 3], axis=1)
            candidates = [k for k in np.argsort(distance)[:TRIES] if distance[k] < SEARCH * self.driven]
        best = None
        for candidate in candidates:
            keyframe = self.keyframes[candidate]
            if keyframe.descriptors is None:
                continue
            pairs = self.matcher.knnMatch(descriptors, keyframe.descriptors, k=2)
            good = [p[0] for p in pairs if len(p) == 2 and p[0].distance < 0.8 * p[1].distance]
            if len(good) < vision_slam.LOOP_MIN_INLIERS:
                continue
            solved = self._solve_pose(
                keyframe.points[[m.trainIdx for m in good]], pixels[[m.queryIdx for m in good]])
            # Views that look alike from further apart than this are not the same place.
            if solved is not None and np.linalg.norm(solved[0][:3, 3]) < NEARBY and (best is None or len(solved[1]) > best[2]):
                best = int(candidate), solved[0], len(solved[1])
        if best is None or best[2] < vision_slam.LOOP_MIN_INLIERS:
            return
        self.edges.append((best[0], current, best[1]))
        self.loops.append((best[0], current))
        for keyframe, pose in zip(
                self.keyframes, vision_slam.optimize_poses(poses, self.edges), strict=True):
            keyframe.pose = pose
