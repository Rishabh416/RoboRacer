"""How noisy the simulated sensors are: a Hokuyo UST-10LX lidar and a RealSense D435-type camera.

Those are the usual sensors on this kind of car. Where each number comes from is in README.md.
"""

import cv2
import mujoco
import numpy as np

# --- lidar ---
LIDAR_NOISE = 0.010  # m, on every beam. Data sheet: under 0.030. Measured on its sister, the UST-20LX: 0.005
LIDAR_RANGE = 10.0  # m, how far the data sheet promises it sees; farther beams come back empty

# --- camera ---
# Stereo depth noise is distance^2 * SUBPIXEL / (FOCAL * BASELINE): 1.5 cm at 2 m, 6 cm at 4 m.
SUBPIXEL, FOCAL, BASELINE = 0.08, 424.0, 0.050  # pixels, pixels (848 wide, 90 degrees), m
DEPTH_NOISE = SUBPIXEL / (FOCAL * BASELINE)
PATCH = 1.5  # pixels: stereo matches small patches, so neighbouring pixels share their error
# Colour noise grows with brightness: 2 grey levels of 255 in the dark, 3 in the middle, 4 in white.
SHOT, READ = 0.06, 2.0  # variance = SHOT * brightness + READ
DEPTH_RANGE = 10.0  # m; farther, a RealSense gives no reading, which it reports as 0
EXPOSURE, BLUR_STEPS = 0.008, 5  # s the shutter is open, and how many moments of it are drawn


def noisy_camera(base):
    """RaceTest's Camera with the noise above, and motion blur, instead of its own."""

    class RealCamera(base):
        def capture(self, qpos, qvel):
            total = 0
            for moment in np.linspace(-0.5, 0.5, BLUR_STEPS) * EXPOSURE:
                self.data.qpos[:] = qpos
                mujoco.mj_integratePos(self.model, self.data.qpos, np.asarray(qvel, float), moment)
                mujoco.mj_forward(self.model, self.data)
                self.color.update_scene(self.data, camera=self.id)
                total = total + self.color.render().astype(np.float32)
            image = total / BLUR_STEPS
            image += self.rng.standard_normal(image.shape, np.float32) * np.sqrt(SHOT * image + READ)

            self.data.qpos[:] = qpos
            mujoco.mj_forward(self.model, self.data)
            self.depth.update_scene(self.data, camera=self.id)
            depth = self.depth.render()
            noise = cv2.GaussianBlur(self.rng.standard_normal(depth.shape, np.float32), (0, 0), PATCH)
            seen = depth < DEPTH_RANGE
            depth = np.where(seen, depth + noise / noise.std() * DEPTH_NOISE * depth**2, 0)
            return np.rint(image).clip(0, 255).astype(np.uint8), depth

    return RealCamera
