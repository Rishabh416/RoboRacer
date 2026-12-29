# /// script
# requires-python = ">=3.13"
# dependencies = ["roboracer-sim[training]", "opencv-python-headless", "scipy"]
# [tool.uv]
# override-dependencies = ["uvloop; sys_platform != 'win32'"]
# [tool.uv.sources]
# roboracer-sim = { path = "../roboracer_sim", editable = true }
# ///
"""One run: a car drives laps steering only by its own SLAM.

    uv run "SLAM comparison/race.py" snake lidar --seed 1     # lidar, fusion, vision or stock
    uv run "SLAM comparison/race.py" snake same --seed 1      # all three SLAMs on the same drive

With ``same`` the car steers by its true position, and lidar, fusion and vision all get the same
sensor data. That measures the SLAMs alone, without a crash ending the test. ``lidar`` is LidarSLAM with the
best setting found on the older tracks; ``stock`` is LidarSLAM exactly as it was written.

The true position is otherwise used for scoring only, apart from where the car starts.
"""

import argparse
import sys
import time
from pathlib import Path

import jax
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(HERE), str(ROOT / "FastLaps"), str(ROOT / "roboracer_sim" / "examples")]

import sensors  # noqa: E402
from layouts import LAYOUTS, register  # noqa: E402

IN_BEND = "--start-in-bend" in sys.argv
tracks = register(IN_BEND)  # also makes RaceTest importable
import fusion  # noqa: E402
import importlib.util  # noqa: E402
from localize import FastVisionLidar, VisionOnly  # noqa: E402
from vision import SteadyVision  # noqa: E402

from roboracer_sim import (  # noqa: E402
    ActionConfig, EnvConfig, EpisodeConfig, LidarConfig, TrackConfig, VehicleConfig, make,
)
from roboracer_sim.jax_cache import enable_compilation_cache  # noqa: E402
from roboracer_sim.lidar import scan_angles  # noqa: E402
from roboracer_sim.multi import MultiCarWorld  # noqa: E402

_spec = importlib.util.spec_from_file_location("race_test", ROOT / "RaceTest" / "race.py")
race_test = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(race_test)
lidar_slam = fusion.lidar_slam
compose = lidar_slam.compose
# The lidar car's guess is that it kept its speed: how far off that may be from one scan to the next
# (m, m, rad). Best of seven lidar versions on the older tracks (duct, fast, race, twisty_track).
STEADY_NOISE = np.full(3, 0.01)
STEPS_PER_SCAN = 2  # 50 Hz control -> 25 scans and images per second


class Lidar(fusion.LidarOnly):
    def process(self, ranges, rgb=None, depth=None):
        return super().process(ranges)


def build(car, angles, camera, lidar):
    if car == "stock":
        return Lidar(angles)
    if car == "lidar":
        return Lidar(angles, STEADY_NOISE)
    mount = camera.to_scanner(lidar)
    if car == "vision":
        system = VisionOnly(camera.K, mount)
        system.vision = SteadyVision(camera.K, loop_closing=True)
    else:
        system = FastVisionLidar(angles, camera.K, mount)
        system.vision = SteadyVision(camera.K, loop_closing=False)
    return system


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("track", choices=LAYOUTS)
    parser.add_argument("car", choices=("lidar", "fusion", "vision", "stock", "same"))
    parser.add_argument("--laps", type=float, default=3)
    parser.add_argument("--speed", type=float, default=3.0, help="top speed, m/s")
    parser.add_argument("--seed", type=int, default=1, help="which random noise")
    parser.add_argument("--lidar-noise", type=float, default=sensors.LIDAR_NOISE, help="metres")
    parser.add_argument("--lidar-range", type=float, default=sensors.LIDAR_RANGE, help="metres")
    parser.add_argument("--start-in-bend", action="store_true",
                        help="start in the tightest bend instead of the straightest part")
    parser.add_argument("--output", type=Path, default=HERE / "output" / "runs")
    args = parser.parse_args()

    enable_compilation_cache()
    spec, photo = tracks.load(args.track)
    line = tracks.middle_line(args.track)
    lidar = LidarConfig(enabled=True, seed=args.seed, std_dev=args.lidar_noise,
                        max_range=args.lidar_range)
    env = make(EnvConfig(
        track=TrackConfig(track=spec),
        vehicle=VehicleConfig(spawn_xy_noise=0.0, spawn_yaw_noise=0.0),
        action=ActionConfig(mode="physical"),
        episode=EpisodeConfig(duration_seconds=3600.0), lidar=lidar))
    world = MultiCarWorld([env])
    world.reset()
    car, done = world.states[0], False
    reference = spec.reference_line
    nearest = np.linalg.norm(
        line[:, None] - np.asarray(reference.points)[None, :, :2], axis=2).argmin(1)
    driver = race_test.Driver(line, args.speed, np.asarray(reference.target_speeds)[nearest])

    same = args.car == "same"
    names = ("lidar", "fusion", "vision") if same else (args.car,)
    looks = bool({"fusion", "vision"} & set(names))
    camera = sensors.noisy_camera(race_test.Camera)(env, photo, args.seed) if looks else None
    systems = [build(name, scan_angles(lidar), camera, lidar) for name in names]
    # Beams that hit nothing come back as the full range: leave those out, for every system.
    lidar_slam.MAX_RANGE = args.lidar_range - 0.1

    lap, dt = float(reference.total_length), STEPS_PER_SCAN * env.control_timestep
    log = {k: [] for k in ("truth", "estimate", "qpos", "qvel", "speed", "progress", "seconds",
                           "ranges")}
    action, start, code = np.zeros(2, np.float32), None, 0
    began = time.time()
    while not done and float(car.unwrapped_progress) < args.laps * lap:
        if len(log["truth"]) * dt > args.laps * lap:  # slower than 1 m/s on average
            code = -1
            break
        for _ in range(STEPS_PER_SCAN):
            result = world.step([action])[0]
            car, done = result.state, bool(result.done)
            if done:
                code = int(result.info.termination_code)
                break
        if done:
            break
        ranges, pose, qpos, qvel = map(np.asarray, jax.device_get((
            result.info.lidar_scan, result.info.lidar_pose, car.data.qpos, car.data.qvel)))
        truth = pose[:3].astype(float)
        start = truth if start is None else start  # the car is told where it starts
        images = camera.capture(qpos, qvel) if looks else ()
        estimates, seconds = [], []
        for system in systems:
            clock = time.perf_counter()
            estimates.append(compose(start, system.process(ranges, *images)))
            seconds.append(time.perf_counter() - clock)
        speed = np.linalg.norm(qvel[:2])
        steer_by = truth if same else estimates[0]
        pace = speed if same else np.linalg.norm(systems[0].slam.motion[:2]) / dt
        action = np.asarray(driver.drive(
            compose(steer_by, np.array((-lidar.mount_x, 0, 0))), pace), np.float32)
        for key, value in dict(
                truth=truth, estimate=estimates, qpos=qpos, qvel=qvel, speed=speed,
                progress=float(car.unwrapped_progress), seconds=seconds,
                ranges=ranges.astype(np.float16)).items():
            log[key].append(value)

    log = {k: np.array(v) for k, v in log.items()}
    args.output.mkdir(parents=True, exist_ok=True)
    name = f"{args.track}_{args.car}_s{args.seed}"
    if args.lidar_noise != sensors.LIDAR_NOISE:
        name += f"_noise{args.lidar_noise * 1000:g}"
    if args.lidar_range != sensors.LIDAR_RANGE:
        name += f"_range{args.lidar_range:g}"
    name += "_bend" * args.start_in_bend
    np.savez_compressed(args.output / f"{name}.npz", **log, names=names, dt=dt, lap=lap,
                        laps=args.laps, code=code, start=start)
    error = np.linalg.norm(log["estimate"][..., :2] - log["truth"][:, None, :2], axis=2)
    ended = "finished" if not code else f"STOPPED (code {code})"
    print(f"{name}: {ended} at lap {log['progress'][-1] / lap:.2f}, {len(error) * dt:.0f} s; " + "; ".join(
        f"{n} error mean {e.mean():.2f} max {e.max():.2f} m, {np.median(s) * 1e3:.0f} ms"
        for n, e, s in zip(names, error.T, log["seconds"].T, strict=True))
        + f"; wall {time.time() - began:.0f} s")


if __name__ == "__main__":
    main()
