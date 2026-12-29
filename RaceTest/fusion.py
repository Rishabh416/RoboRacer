"""The two cars' localization: lidar SLAM alone, and lidar SLAM helped by the camera.

The lidar SLAM starts matching each scan from a guess of the car's motion, and leans on that
guess in directions the walls do not fix (along a bare straight, round an even bend). The
lidar car guesses that it kept its speed. The vision + lidar car averages that guess with the
motion its camera saw (visual odometry, the tracking half of VisionSLAM), each weighted by
how accurate it is. Everything else, the map and the loop closures included, is the same
code for both cars.
"""

import importlib.util
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent


def _load(name, path):
    """LidarSLAM and VisionSLAM both call their module ``slam``; load each under its own name."""
    spec = importlib.util.spec_from_file_location(name, path)
    module = sys.modules[name] = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


lidar_slam = _load("lidar_slam", ROOT / "LidarSLAM" / "slam.py")
vision_slam = _load("vision_slam", ROOT / "VisionSLAM" / "slam.py")

# How far each motion guess is off from one scan to the next: forward, left (m), heading (rad).
# The steady-speed value is LidarSLAM's own. The camera's is 2.5 times its scan-to-scan error,
# because its errors persist from scan to scan. Both chosen on duct_track, not the race track.
STEADY_NOISE = lidar_slam.MOTION_NOISE
VISION_NOISE = 2.5 * np.array((0.010, 0.006, 0.0025))


class LidarOnly:
    name = "LiDAR SLAM"
    uses_camera = False

    def __init__(self, angles, noise=STEADY_NOISE):
        self.slam = lidar_slam.LidarSLAM(angles)
        self.noise = noise

    def process(self, ranges):
        return self.slam.process(ranges, motion_noise=self.noise)


class VisionLidar:
    name = "Vision + LiDAR SLAM"
    uses_camera = True

    def __init__(self, angles, K, camera_to_scanner):
        self.slam = lidar_slam.LidarSLAM(angles)
        self.vision = vision_slam.VisualSLAM(K, loop_closing=False)
        self.mount = camera_to_scanner  # 4x4: camera axes to scanner axes
        self.camera_pose = None
        self.steps = []  # the camera's motion for each scan, NaN where it lost track

    def process(self, ranges, rgb, depth):
        lost = self.vision.lost_frames
        before, self.camera_pose = self.camera_pose, self.vision.process(rgb, depth)
        step = None
        if before is not None and self.vision.lost_frames == lost:
            moved = self.mount @ np.linalg.inv(before) @ self.camera_pose @ np.linalg.inv(self.mount)
            step = np.array((moved[0, 3], moved[1, 3], np.arctan2(moved[1, 0], moved[0, 0])))
        self.steps.append(np.full(3, np.nan) if step is None else step)
        if step is None:  # no camera motion this time: assume steady speed, like the other car
            return self.slam.process(ranges)
        steady, seen = STEADY_NOISE**-2, VISION_NOISE**-2
        guess = (steady * self.slam.motion + seen * step) / (steady + seen)
        return self.slam.process(ranges, guess, (steady + seen) ** -0.5)
