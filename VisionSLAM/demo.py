# /// script
# requires-python = ">=3.13"
# dependencies = ["roboracer-sim[training]", "opencv-python-headless", "imageio-ffmpeg", "scipy"]
# [tool.uv]
# override-dependencies = ["uvloop; sys_platform != 'win32'"]
# [tool.uv.sources]
# roboracer-sim = { path = "../roboracer_sim", editable = true }
# ///
"""Drive a lap in RoboRacer Sim, run visual SLAM on the car's camera, and save a video.

    uv run VisionSLAM/demo.py

The SLAM sees only the camera images. The simulator's true pose is used to steer
the car (pure pursuit) and to measure the SLAM's error, never as a SLAM input.
"""

import argparse
import sys
import time
from pathlib import Path

import cv2
import imageio_ffmpeg
import jax
import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
SIM = HERE.parent / "roboracer_sim"
sys.path.insert(0, str(SIM / "examples"))

from run_pure_pursuit import PurePursuitConfig, make_policy  # noqa: E402

from roboracer_sim import (  # noqa: E402
    ActionConfig, EnvConfig, EpisodeConfig, TrackConfig, VehicleConfig, make,
)
from roboracer_sim.jax_cache import enable_compilation_cache  # noqa: E402
from roboracer_sim.model import apply_exact_heightfield, scene_source  # noqa: E402
from roboracer_sim.multi import MultiCarWorld  # noqa: E402
from slam import VisualSLAM  # noqa: E402

WIDTH, HEIGHT = 640, 360  # SLAM camera
VIEW = 900  # simulator view (square) and video height
STEPS_PER_IMAGE = 2  # 50 Hz control -> 25 images per second
GREEN, RED, YELLOW, WHITE = (80, 220, 100), (255, 80, 80), (255, 210, 60), (235, 235, 235)


def camera_scene(env):
    """The simulator's scene, with the track's full-resolution photo on the ground.

    The physics scene uses a low-resolution copy with featureless asphalt. Fine
    grain is added because real asphalt has it, and SLAM needs something to see.
    """
    track = env.track_spec
    xml, assets = scene_source(env.config.vehicle, track=track)
    photo = SIM / "assets" / "tracks" / track.track_id / "albedo.png"
    image = cv2.imread(str(photo)) if photo.exists() else cv2.imdecode(
        np.frombuffer(assets["track_albedo.png"], np.uint8), cv2.IMREAD_COLOR)
    scale = 4096 / max(image.shape[:2])
    image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    grain = np.random.default_rng(0).normal(0, 14, image.shape[:2])
    image = np.clip(image + grain[..., None], 0, 255).astype(np.uint8)
    assets["track_albedo.png"] = cv2.imencode(".png", image)[1].tobytes()
    model = mujoco.MjModel.from_xml_string(xml, assets=assets)
    apply_exact_heightfield(model, track)
    model.vis.global_.offwidth = model.vis.global_.offheight = VIEW
    return model


class Cameras:
    """Renders the car's camera (colour + depth) and the chase view."""

    def __init__(self, model, camera):
        self.model, self.data = model, mujoco.MjData(model)
        self.camera = model.camera(camera).id
        self.color = mujoco.Renderer(model, HEIGHT, WIDTH)
        self.depth = mujoco.Renderer(model, HEIGHT, WIDTH)
        self.depth.enable_depth_rendering()
        self.chase = mujoco.Renderer(model, VIEW, VIEW)
        for renderer in (self.color, self.depth, self.chase):
            renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 0  # twice as fast
        self.rng = np.random.default_rng(1)
        focal = HEIGHT / 2 / np.tan(np.radians(model.cam_fovy[self.camera]) / 2)
        self.K = [[focal, 0, (WIDTH - 1) / 2], [0, focal, (HEIGHT - 1) / 2], [0, 0, 1]]

    def capture(self, qpos):
        self.data.qpos[:] = qpos
        mujoco.mj_forward(self.model, self.data)
        for renderer, camera in (
            (self.color, self.camera), (self.depth, self.camera), (self.chase, "third_person")
        ):
            renderer.update_scene(self.data, camera=camera)
        depth = self.depth.render()
        # Stereo depth error grows with distance squared: 1 cm at 2 m, 16 cm at 8 m.
        depth = depth + self.rng.normal(0, 1, depth.shape) * 0.0025 * depth**2
        return self.color.render(), depth, self.chase.render()

    def true_pose(self):
        """The camera's real pose, in OpenCV axes."""
        pose = np.eye(4)
        pose[:3, :3] = self.data.cam_xmat[self.camera].reshape(3, 3) * (1, -1, -1)
        pose[:3, 3] = self.data.cam_xpos[self.camera]
        return pose

    def close(self):
        for renderer in (self.color, self.depth, self.chase):
            renderer.close()


def label(image, text, position, color=WHITE, size=0.55):
    cv2.putText(image, text, position, cv2.FONT_HERSHEY_SIMPLEX, size, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(image, text, position, cv2.FONT_HERSHEY_SIMPLEX, size, color, 1, cv2.LINE_AA)


def draw_map(slam, truth, size):
    """Top-down map: surface points, estimated path, true path, and loop closures."""
    width, height = size
    image = np.full((height, width, 3), 18, np.uint8)
    points, colors = slam.map_points()
    path = slam.trajectory()[:, :3, 3]
    ground = points[:, [0, 2]]
    low, high = ground.min(0) - 1, ground.max(0) + 1
    scale = min(width / (high - low)[0], (height - 50) / (high - low)[1])
    middle = (low + high) / 2

    def to_pixels(xz):
        offset = (np.asarray(xz) - middle) * scale * (1, -1)
        return np.rint(offset + (width / 2, height / 2 + 20)).astype(int)

    column, row = to_pixels(ground).T
    inside = (column >= 0) & (column < width) & (row >= 0) & (row < height)
    image[row[inside], column[inside]] = colors[inside]
    image = cv2.dilate(image, np.ones((2, 2), np.uint8))  # fatter dots
    cv2.polylines(image, [to_pixels(truth[:, [0, 2]])], False, WHITE, 1, cv2.LINE_AA)
    cv2.polylines(image, [to_pixels(path[:, [0, 2]])], False, GREEN, 2, cv2.LINE_AA)
    for i, j in slam.loops:
        ends = [to_pixels(slam.keyframes[k].pose[[0, 2], 3]) for k in (i, j)]
        cv2.line(image, *map(tuple, ends), YELLOW, 2)
        cv2.circle(image, tuple(ends[1]), 5, YELLOW, 2)
    cv2.circle(image, tuple(to_pixels(path[-1, [0, 2]])), 6, RED, -1)
    label(image, "SLAM map", (12, 24))
    label(image, "estimated", (width - 330, 24), GREEN)
    label(image, "true", (width - 215, 24))
    label(image, "loop closure", (width - 150, 24), YELLOW)
    return image


def draw(chase, rgb, slam, truth, seconds, speed):
    """One video frame: the simulator on the left, the SLAM window on the right."""
    error = np.linalg.norm(slam.pose[:3, 3] - truth[-1])
    simulator, camera = chase.copy(), rgb.copy()
    label(simulator, f"Simulator   {seconds:5.1f} s   {speed:.1f} m/s", (16, 32), size=0.8)
    for x, y in slam.pixels:
        cv2.circle(camera, (int(x), int(y)), 3, GREEN, 1, cv2.LINE_AA)
    label(camera, f"SLAM camera   {len(slam.pixels)} points   {len(slam.keyframes)} keyframes   "
                  f"{len(slam.loops)} loops   error {error * 100:.0f} cm", (12, 24))
    right = np.vstack((camera, draw_map(slam, truth, (WIDTH, VIEW - HEIGHT))))
    return np.hstack((simulator, right))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--track", default="bristol_motor_speedway")
    parser.add_argument("--camera", default="first_person", help="first_person works; zed currently loses track")
    parser.add_argument("--speed", type=float, default=3.0, help="top speed, m/s")
    parser.add_argument("--laps", type=float, default=1.15, help="past 1.0 shows loop closure")
    parser.add_argument("--no-loop", action="store_true", help="turn loop closure off")
    parser.add_argument("--output", type=Path, default=HERE / "output" / "slam_demo.mp4")
    args = parser.parse_args()

    from roboracer_sim.replay.teleop import resolve_track

    enable_compilation_cache()
    env = make(EnvConfig(
        track=TrackConfig(track=resolve_track(args.track)),
        vehicle=VehicleConfig(spawn_xy_noise=0.0, spawn_yaw_noise=0.0),
        action=ActionConfig(mode="physical"),
        episode=EpisodeConfig(duration_seconds=600.0),
    ))
    policy, route, _ = make_policy(env, PurePursuitConfig(
        maximum_speed=args.speed, obstacle_speed=min(2.2, args.speed)))
    world = MultiCarWorld([env])  # steps on MuJoCo's C engine: far faster than MJX for one car
    world.reset()
    car = world.states[0]

    cameras = Cameras(camera_scene(env), args.camera)
    slam = VisualSLAM(cameras.K, loop_closing=not args.no_loop)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    video = imageio_ffmpeg.write_frames(
        str(args.output), (VIEW + WIDTH, VIEW), fps=50 / STEPS_PER_IMAGE, macro_block_size=2)
    video.send(None)

    truth, live_errors, slam_times, done = [], [], [], False
    print(f"driving {args.laps} laps of {args.track} ({route.total_length:.0f} m each)")
    while not done and float(car.unwrapped_progress) < args.laps * route.total_length:
        qpos, qvel = jax.device_get((car.data.qpos, car.data.qvel))
        rgb, depth, chase = cameras.capture(qpos)
        if not truth:
            to_slam = np.linalg.inv(cameras.true_pose())  # SLAM's world is the first camera
        truth.append((to_slam @ cameras.true_pose())[:3, 3])

        started = time.perf_counter()
        pose = slam.process(rgb, depth)
        slam_times.append(time.perf_counter() - started)
        live_errors.append(np.linalg.norm(pose[:3, 3] - truth[-1]))

        seconds = len(truth) * STEPS_PER_IMAGE * env.control_timestep
        video.send(draw(chase, rgb, slam, np.array(truth), seconds, np.linalg.norm(qvel[:2])))
        for _ in range(STEPS_PER_IMAGE):
            result = world.step([policy(None, None, car)])[0]
            car, done = result.state, bool(result.done)
            if done:
                print("run ended early, termination code", int(result.info.termination_code))
                break
    video.close()
    cameras.close()

    truth = np.array(truth)
    errors = np.linalg.norm(slam.trajectory()[:, :3, 3] - truth, axis=1)
    distance = np.linalg.norm(np.diff(truth, axis=0), axis=1).sum()
    print(f"drove {distance:.1f} m in {len(truth)} images, {slam.lost_frames} lost")
    print(f"keyframes {len(slam.keyframes)}, loop closures {len(slam.loops)}")
    print(f"live error   max {max(live_errors):.2f} m, final {live_errors[-1]:.2f} m")
    print(f"path error   RMS {np.sqrt(np.mean(errors**2)):.2f} m, max {errors.max():.2f} m")
    print(f"SLAM time    median {np.median(slam_times) * 1e3:.0f} ms, "
          f"max {max(slam_times) * 1e3:.0f} ms per image")
    print(f"video        {args.output}")


if __name__ == "__main__":
    main()
