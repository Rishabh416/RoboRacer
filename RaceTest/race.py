# /// script
# requires-python = ">=3.13"
# dependencies = ["roboracer-sim[training]", "opencv-python-headless", "scipy"]
# [tool.uv]
# override-dependencies = ["uvloop; sys_platform != 'win32'"]
# [tool.uv.sources]
# roboracer-sim = { path = "../roboracer_sim", editable = true }
# ///
"""Time trial: one car drives several laps steering only by its own SLAM estimate.

    uv run RaceTest/race.py lidar
    uv run RaceTest/race.py vision

Both cars get the same track, driver, target line, start and sensor noise. The simulator's
true position is recorded for scoring and never reaches the SLAM or the driver.
"""

import argparse
import sys
import time
from pathlib import Path

import jax
import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "roboracer_sim" / "examples"))

import track as tracks  # noqa: E402
from fusion import LidarOnly, VisionLidar, lidar_slam  # noqa: E402
from run_pure_pursuit import PurePursuitConfig, pure_pursuit_action  # noqa: E402

from roboracer_sim import (  # noqa: E402
    ActionConfig, EnvConfig, EpisodeConfig, LidarConfig, TrackConfig, VehicleConfig, make,
)
from roboracer_sim.jax_cache import enable_compilation_cache  # noqa: E402
from roboracer_sim.lidar import scan_angles  # noqa: E402
from roboracer_sim.model import apply_exact_heightfield, scene_source  # noqa: E402
from roboracer_sim.multi import MultiCarWorld  # noqa: E402

WIDTH, HEIGHT = 640, 360  # camera image
STEPS_PER_SCAN = 2  # 50 Hz control -> 25 scans and images per second
compose, relative, rotation = lidar_slam.compose, lidar_slam.relative, lidar_slam.rotation


class Camera:
    """The car's forward camera: colour and noisy depth."""

    def __init__(self, env, photo, seed, name="first_person"):
        xml, assets = scene_source(env.config.vehicle, track=env.track_spec)
        assets["track_albedo.png"] = photo
        self.model = mujoco.MjModel.from_xml_string(xml, assets=assets)
        apply_exact_heightfield(self.model, env.track_spec)
        self.data, self.id = mujoco.MjData(self.model), self.model.camera(name).id
        self.color, self.depth = (mujoco.Renderer(self.model, HEIGHT, WIDTH) for _ in range(2))
        self.depth.enable_depth_rendering()
        for renderer in (self.color, self.depth):
            renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 0
        self.rng = np.random.default_rng(seed)
        focal = HEIGHT / 2 / np.tan(np.radians(self.model.cam_fovy[self.id]) / 2)
        self.K = [[focal, 0, (WIDTH - 1) / 2], [0, focal, (HEIGHT - 1) / 2], [0, 0, 1]]

    def to_scanner(self, lidar):
        """Where the camera is mounted: OpenCV camera axes to scanner axes."""
        pose, turn = np.eye(4), np.zeros(9)
        mujoco.mju_quat2Mat(turn, self.model.cam_quat[self.id])
        pose[:3, :3] = turn.reshape(3, 3) * (1, -1, -1)
        pose[:3, 3] = self.model.cam_pos[self.id] - (lidar.mount_x, 0, lidar.mount_z)
        return pose

    def capture(self, qpos):
        self.data.qpos[:] = qpos
        mujoco.mj_forward(self.model, self.data)
        for renderer in (self.color, self.depth):
            renderer.update_scene(self.data, camera=self.id)
        depth = self.depth.render()
        # Stereo depth error grows with distance squared: 1 cm at 2 m, 16 cm at 8 m.
        depth = depth + self.rng.normal(0, 1, depth.shape) * 0.0025 * depth**2
        return self.color.render(), depth


class Driver:
    """Pure pursuit along the track's middle, from a pose estimate alone."""

    def __init__(self, line, top_speed, authored_speeds):
        self.line, self.speeds = line, authored_speeds
        self.config = PurePursuitConfig(
            maximum_speed=top_speed, obstacle_speed=min(2.2, top_speed))
        self.at = 0  # where on the line the car believes it is

    def drive(self, pose, speed):
        near = (self.at + np.arange(-20, 41)) % len(self.line)  # 1 m back to 2 m ahead
        self.at = near[np.linalg.norm(self.line[near] - pose[:2], axis=1).argmin()]
        c = self.config
        ahead = np.clip(c.base_lookahead + c.speed_lookahead_gain * speed,
                        c.base_lookahead, c.maximum_lookahead)
        aim = (self.at + round(ahead / 0.05)) % len(self.line)
        target = rotation(pose[2]).T @ (self.line[aim] - pose[:2])
        return pure_pursuit_action(np.r_[target, 0], self.speeds[aim], c, xp=np)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("car", choices=("lidar", "vision"))
    parser.add_argument("--track", choices=tracks.GENERATORS, default="race_track")
    parser.add_argument("--laps", type=float, default=5)
    parser.add_argument("--speed", type=float, default=3.0, help="top speed, m/s")
    parser.add_argument("--seed", type=int, default=0, help="sensor noise")
    parser.add_argument("--lidar-noise", type=float, default=0.01, help="metres")
    parser.add_argument("--steady-noise", type=float,
                        help="lidar car only: how far (m, rad) its steady-speed guess may be "
                             "off per scan (LidarSLAM's own value is 0.05)")
    parser.add_argument("--steer-by-truth", action="store_true",
                        help="steer by the true position (to measure a SLAM on its own)")
    parser.add_argument("--output", type=Path, default=HERE / "output" / "runs")
    args = parser.parse_args()

    enable_compilation_cache()
    spec, photo = tracks.load(args.track)
    line = tracks.middle_line(args.track)
    lidar = LidarConfig(enabled=True, seed=args.seed, std_dev=args.lidar_noise)
    env = make(EnvConfig(
        track=TrackConfig(track=spec),
        vehicle=VehicleConfig(spawn_xy_noise=0.0, spawn_yaw_noise=0.0),
        action=ActionConfig(mode="physical"),
        episode=EpisodeConfig(duration_seconds=3600.0),
        lidar=lidar,
    ))
    world = MultiCarWorld([env])
    world.reset()
    car, done = world.states[0], False

    reference = spec.reference_line
    nearest = np.linalg.norm(
        line[:, None] - np.asarray(reference.points)[None, :, :2], axis=2).argmin(1)
    driver = Driver(line, args.speed, np.asarray(reference.target_speeds)[nearest])
    if args.car == "vision":
        camera = Camera(env, photo, args.seed)
        car_slam = VisionLidar(scan_angles(lidar), camera.K, camera.to_scanner(lidar))
    else:
        car_slam = LidarOnly(scan_angles(lidar), *(
            [np.full(3, args.steady_noise)] if args.steady_noise else []))

    lap = float(reference.total_length)
    log = {k: [] for k in ("truth", "estimate", "qpos", "speed", "progress", "seconds", "offroad",
                              "ranges")}
    action, start, code = np.zeros(2, np.float32), None, 0
    dt = STEPS_PER_SCAN * env.control_timestep
    began = time.time()
    while not done and float(car.unwrapped_progress) < args.laps * lap:
        offroad = 0.0
        for _ in range(STEPS_PER_SCAN):
            result = world.step([action])[0]
            car, done = result.state, bool(result.done)
            offroad = max(offroad, float(result.info.offroad_fraction))
            if done:
                code = int(result.info.termination_code)
                break
        if done:
            break
        ranges, pose, qpos, qvel = jax.device_get((
            result.info.lidar_scan, result.info.lidar_pose, car.data.qpos, car.data.qvel))
        truth = np.asarray(pose[:3], float)
        if start is None:
            start = truth  # both cars are told where on the track they start, and nothing after
        images = camera.capture(qpos) if car_slam.uses_camera else ()

        clock = time.perf_counter()
        estimate = compose(start, car_slam.process(ranges, *images))
        seconds = time.perf_counter() - clock

        steer_by = truth if args.steer_by_truth else estimate
        chassis = compose(steer_by, np.array((-lidar.mount_x, 0, 0)))
        action = np.asarray(
            driver.drive(chassis, np.linalg.norm(car_slam.slam.motion[:2]) / dt), np.float32)

        for key, value in dict(truth=truth, estimate=estimate, qpos=qpos,
                               speed=np.linalg.norm(qvel[:2]), offroad=offroad, seconds=seconds,
                               ranges=np.asarray(ranges, np.float32),
                               progress=float(car.unwrapped_progress)).items():
            log[key].append(value)
        if len(log["truth"]) % 500 == 0:
            error = np.linalg.norm(np.array(log["truth"])[:, :2] - np.array(log["estimate"])[:, :2], axis=1)
            print(f"{len(error) * dt:5.0f} s  lap {log['progress'][-1] / lap:.2f}  "
                  f"error now {error[-1]:.3f} m  loops {len(car_slam.slam.loops)}  "
                  f"({time.time() - began:.0f} s)", flush=True)

    log = {k: np.array(v) for k, v in log.items()}
    slam = car_slam.slam
    args.output.mkdir(parents=True, exist_ok=True)
    tuned = f"{args.steady_noise * 1000:g}" if args.steady_noise else ""
    name = f"{args.track}_{args.car}{tuned}_{args.speed:g}ms_n{args.lidar_noise * 1000:g}_s{args.seed}"
    name += "_truth" if args.steer_by_truth else ""
    np.savez_compressed(
        args.output / f"{name}.npz", **log, dt=dt, lap=lap, laps=args.laps, code=code, start=start,
        final_path=np.array([compose(start, p) for p in slam.trajectory()]),
        loops=np.array([(i, j) for i, j in slam.loops]).reshape(-1, 2),
        keyframe_scans=np.unique([k for k, _ in slam.frames], return_index=True)[1],
        lost_scans=slam.lost_scans,
        lost_images=car_slam.vision.lost_frames if car_slam.uses_camera else 0,
        vision_steps=np.array(getattr(car_slam, "steps", [])).reshape(-1, 3))
    error = np.linalg.norm(log["truth"][:, :2] - log["estimate"][:, :2], axis=1)
    outcome = "finished" if not done else f"ENDED EARLY, code {code}"
    print(f"{name}: {outcome} after {log['progress'][-1] / lap:.2f} laps, {len(error) * dt:.1f} s, "
          f"error mean {error.mean():.3f} max {error.max():.3f} m, loops {len(slam.loops)}, lost "
          f"{slam.lost_scans} scans, SLAM {np.median(log['seconds']) * 1e3:.0f} ms median "
          f"{log['seconds'].max() * 1e3:.0f} max, wall {time.time() - began:.0f} s")


if __name__ == "__main__":
    main()
