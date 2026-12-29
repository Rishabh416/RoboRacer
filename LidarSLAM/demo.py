# /// script
# requires-python = ">=3.13"
# dependencies = ["roboracer-sim[training]", "opencv-python-headless", "imageio-ffmpeg", "scipy"]
# [tool.uv]
# override-dependencies = ["uvloop; sys_platform != 'win32'"]
# [tool.uv.sources]
# roboracer-sim = { path = "../roboracer_sim", editable = true }
# ///
"""Drive a lap in RoboRacer Sim, run lidar SLAM on the car's scanner, save the map and a video.

    uv run LidarSLAM/demo.py

The SLAM sees only the laser scans. The simulator's true pose is used to steer the
car (pure pursuit) and to measure the SLAM's error, never as a SLAM input.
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
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "roboracer_sim" / "examples"))

from run_pure_pursuit import PurePursuitConfig, make_policy  # noqa: E402
from slam import LidarSLAM, OccupancyMap, relative, transform  # noqa: E402

from roboracer_sim import (  # noqa: E402
    ActionConfig, EnvConfig, EpisodeConfig, LidarConfig, TrackConfig, VehicleConfig, make,
)
from roboracer_sim.jax_cache import enable_compilation_cache  # noqa: E402
from roboracer_sim.lidar import obstacle_cells, scan_angles  # noqa: E402
from roboracer_sim.model import apply_exact_heightfield, scene_source  # noqa: E402
from roboracer_sim.multi import MultiCarWorld  # noqa: E402

VIEW = 900  # simulator view (square) and video height
WIDTH, SCAN_HEIGHT = 900, 380  # SLAM window: live scan above, map below
SCAN_VIEW = 4.0  # metres shown to each side of the car in the live scan
STEPS_PER_SCAN = 2  # 50 Hz control -> 25 scans per second
GREEN, RED, YELLOW, WHITE = (80, 220, 100), (255, 80, 80), (255, 210, 60), (235, 235, 235)
SHADES = np.array(((18,) * 3, (62, 66, 74), (120, 190, 255)), np.uint8)  # unknown, free, wall


class ChaseView:
    """Renders the simulator from behind the car."""

    def __init__(self, env):
        xml, assets = scene_source(env.config.vehicle, track=env.track_spec)
        self.model = mujoco.MjModel.from_xml_string(xml, assets=assets)
        apply_exact_heightfield(self.model, env.track_spec)
        self.model.vis.global_.offwidth = self.model.vis.global_.offheight = VIEW
        self.data = mujoco.MjData(self.model)
        self.renderer = mujoco.Renderer(self.model, VIEW, VIEW)
        self.renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 0  # twice as fast

    def render(self, qpos):
        self.data.qpos[:] = qpos
        mujoco.mj_forward(self.model, self.data)
        self.renderer.update_scene(self.data, camera="third_person")
        return self.renderer.render().copy()


def label(image, text, position, color=WHITE, size=0.55):
    for ink, thickness in (((0, 0, 0), 4), (color, 1)):
        cv2.putText(image, text, position, cv2.FONT_HERSHEY_SIMPLEX, size, ink, thickness,
                    cv2.LINE_AA)


def draw_scan(slam, ranges):
    """The latest scan from above, car in the middle facing right."""
    image = np.full((SCAN_HEIGHT, WIDTH, 3), 18, np.uint8)
    scale = SCAN_HEIGHT / 2 / SCAN_VIEW
    center = np.array((WIDTH / 3, SCAN_HEIGHT / 2))
    ends = np.rint(center + ranges[:, None] * slam.directions * scale * (1, -1)).astype(int)
    origin = tuple(np.rint(center).astype(int))
    for end in ends[::6]:
        cv2.line(image, origin, tuple(end), (45, 50, 58), 1, cv2.LINE_AA)
    for end in ends:
        cv2.circle(image, tuple(end), 2, SHADES[2].tolist(), -1)
    cv2.circle(image, origin, 6, RED, -1)
    return image


def draw_map(slam, grid, truth, size):
    """Occupancy map with the estimated path, the true path and the loop closures."""
    width, height = size
    cells = SHADES[grid.cells()[::-1]]
    scale = min(width / cells.shape[1], (height - 50) / cells.shape[0])
    small = cv2.resize(cells, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
    image = np.full((height, width, 3), 18, np.uint8)
    left, top = (width - small.shape[1]) // 2, 40 + (height - 50 - small.shape[0]) // 2
    image[top:top + small.shape[0], left:left + small.shape[1]] = small
    scale /= grid.resolution

    def to_pixels(points):
        x, y = (np.asarray(points)[..., :2] - grid.low).T
        return np.rint(np.column_stack(
            (left + x * scale, top + small.shape[0] - y * scale))).astype(int)

    path = to_pixels(slam.trajectory())
    cv2.polylines(image, [to_pixels(truth)], False, WHITE, 1, cv2.LINE_AA)
    cv2.polylines(image, [path], False, GREEN, 2, cv2.LINE_AA)
    for pair in slam.loops:
        ends = to_pixels([slam.keyframes[k].pose for k in pair])
        cv2.line(image, *map(tuple, ends), YELLOW, 2)
        cv2.circle(image, tuple(ends[1]), 5, YELLOW, 2)
    cv2.circle(image, tuple(path[-1]), 6, RED, -1)
    label(image, "SLAM map", (12, 24))
    label(image, "estimated", (width - 330, 24), GREEN)
    label(image, "true", (width - 215, 24))
    label(image, "loop closure", (width - 150, 24), YELLOW)
    return image


def draw(chase, ranges, slam, grid, truth, seconds, speed):
    """One video frame: the simulator on the left, the SLAM window on the right."""
    error = np.linalg.norm(slam.pose[:2] - truth[-1][:2])
    label(chase, f"Simulator   {seconds:5.1f} s   {speed:.1f} m/s", (16, 32), size=0.8)
    scan = draw_scan(slam, ranges)
    label(scan, f"Lidar scan   {len(slam.keyframes)} keyframes   {len(slam.loops)} loops   "
                f"error {error * 100:.0f} cm", (12, 24))
    return np.hstack((chase, np.vstack(
        (scan, draw_map(slam, grid, truth, (WIDTH, VIEW - SCAN_HEIGHT))))))


def true_walls(track, start):
    """The track's real wall cells, in the SLAM's frame."""
    row, column = np.nonzero(obstacle_cells(track.heightfield_m, LidarConfig().obstacle_height))
    bounds, (rows, columns) = track.bounds, track.heightfield_m.shape
    x = bounds.x_min + column * (bounds.x_max - bounds.x_min) / (columns - 1)
    y = bounds.y_min + row * (bounds.y_max - bounds.y_min) / (rows - 1)
    return transform(relative(start, np.zeros(3)), np.column_stack((x, y)))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--track", help="a simulator track with walls (default: the duct track)")
    parser.add_argument("--speed", type=float, default=3.0, help="top speed, m/s")
    parser.add_argument("--laps", type=float, default=1.15, help="past 1.0 shows loop closure")
    parser.add_argument("--no-loop", action="store_true", help="turn loop closure off")
    parser.add_argument("--no-video", action="store_true", help="only make the map")
    parser.add_argument("--output", type=Path, default=HERE / "output", help="folder")
    args = parser.parse_args()

    if args.track:
        from roboracer_sim.replay.teleop import resolve_track
        track = resolve_track(args.track)
    else:
        from track import load_duct_track
        track = load_duct_track()

    enable_compilation_cache()
    lidar = LidarConfig(enabled=True)
    env = make(EnvConfig(
        track=TrackConfig(track=track),
        vehicle=VehicleConfig(spawn_xy_noise=0.0, spawn_yaw_noise=0.0),
        action=ActionConfig(mode="physical"),
        episode=EpisodeConfig(duration_seconds=600.0),
        lidar=lidar,
    ))
    policy, route, _ = make_policy(env, PurePursuitConfig(
        maximum_speed=args.speed, obstacle_speed=min(2.2, args.speed)))
    world = MultiCarWorld([env])  # steps on MuJoCo's C engine: far faster than MJX for one car
    world.reset()
    car, done = world.states[0], False

    slam = LidarSLAM(scan_angles(lidar), loop_closing=not args.no_loop)
    grid = OccupancyMap(slam)
    args.output.mkdir(parents=True, exist_ok=True)
    if not args.no_video:
        chase = ChaseView(env)
        video = imageio_ffmpeg.write_frames(
            str(args.output / "slam_demo.mp4"), (VIEW + WIDTH, VIEW),
            fps=50 / STEPS_PER_SCAN, macro_block_size=2)
        video.send(None)

    truth, live_errors, slam_times = [], [], []
    print(f"driving {args.laps} laps of {env.track_spec.track_id} ({route.total_length:.0f} m each)")
    while not done and float(car.unwrapped_progress) < args.laps * route.total_length:
        for _ in range(STEPS_PER_SCAN):
            result = world.step([policy(None, None, car)])[0]
            car, done = result.state, bool(result.done)
            if done:
                print("run ended early, termination code", int(result.info.termination_code))
                break
        if done:
            break
        ranges, pose = jax.device_get((result.info.lidar_scan, result.info.lidar_pose))
        pose = np.asarray(pose[:3], float)
        if not truth:
            start = pose  # SLAM's world is the first scan
        truth.append(relative(start, pose))

        started = time.perf_counter()
        estimate = slam.process(ranges)
        grid.update()
        slam_times.append(time.perf_counter() - started)
        live_errors.append(np.linalg.norm(estimate[:2] - truth[-1][:2]))

        if not args.no_video:
            qpos, qvel = jax.device_get((car.data.qpos, car.data.qvel))
            seconds = len(truth) * STEPS_PER_SCAN * env.control_timestep
            video.send(draw(chase.render(qpos), ranges, slam, grid, np.array(truth), seconds,
                            np.linalg.norm(qvel[:2])))
    if not args.no_video:
        video.close()
        chase.renderer.close()

    truth = np.array(truth)
    grid.save(args.output / "map")
    picture = draw_map(slam, grid, truth, (1600, 900))
    cv2.imwrite(str(args.output / "map.png"), picture[..., ::-1])

    errors = np.linalg.norm(slam.trajectory()[:, :2] - truth[:, :2], axis=1)
    wall_errors = cKDTree(true_walls(env.track_spec, start)).query(grid.wall_points())[0]
    distance = np.linalg.norm(np.diff(truth[:, :2], axis=0), axis=1).sum()
    print(f"drove {distance:.1f} m in {len(truth)} scans, {slam.lost_scans} lost")
    print(f"keyframes {len(slam.keyframes)}, loop closures {len(slam.loops)}")
    print(f"live error   max {max(live_errors):.3f} m, final {live_errors[-1]:.3f} m")
    print(f"path error   RMS {np.sqrt(np.mean(errors**2)):.3f} m, max {errors.max():.3f} m")
    print(f"map walls    median {np.median(wall_errors):.3f} m from the real ones, "
          f"95% within {np.percentile(wall_errors, 95):.3f} m")
    print(f"SLAM time    median {np.median(slam_times) * 1e3:.0f} ms, "
          f"max {max(slam_times) * 1e3:.0f} ms per scan")
    print(f"saved to     {args.output}")


if __name__ == "__main__":
    main()
