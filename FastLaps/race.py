# /// script
# requires-python = ">=3.13"
# dependencies = ["roboracer-sim[training]", "opencv-python-headless", "scipy"]
# [tool.uv]
# override-dependencies = ["uvloop; sys_platform != 'win32'"]
# [tool.uv.sources]
# roboracer-sim = { path = "../roboracer_sim", editable = true }
# ///
"""Fast laps: the car locates itself with vision + LiDAR SLAM and races along a given line.

    uv run FastLaps/race.py                  # the optimized line, 5 fast laps
    uv run FastLaps/race.py --line middle    # the middle of the track, for comparison
    uv run FastLaps/race.py --truth          # steer by the true position (no SLAM), to test
                                             # the driver on its own
    uv run FastLaps/race.py --track fast_track --noisy    # another track, noisier sensors

The first lap is a slower one down the middle of the track, on which the SLAM draws its map.
From then on it recognizes the track, and the car races.

The simulator's true position scores the run. The SLAM and the driver never see it, except
for the start position and with --truth.
"""

import argparse
import io
import sys
import time
from pathlib import Path

import jax
import mujoco
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "RaceTest"))

import importlib.util  # noqa: E402

import track as tracks  # noqa: E402
from driver import Driver, DriverConfig, Limits, RaceLine, crossing  # noqa: E402
from fusion import lidar_slam  # noqa: E402
from localize import FastVisionLidar, VisionOnly  # noqa: E402

from roboracer_sim import (  # noqa: E402
    ActionConfig, EnvConfig, EpisodeConfig, LidarConfig, TrackConfig, VehicleConfig, make,
)
from roboracer_sim.jax_cache import enable_compilation_cache  # noqa: E402
from roboracer_sim.lidar import scan_angles  # noqa: E402
from roboracer_sim.multi import MultiCarWorld  # noqa: E402

# For the mapping lap, and for moving over to the race line after it.
CAREFUL = Limits(top_speed=5.0, accelerate=3.0, brake=3.0, sideways=3.0)
LINES = HERE.parent / "Race Line Optimizer" / "output"
# Sensor noise: the usual, and --noisy. Each can also be set on its own.
#   lidar  metres, on every beam (the simulator's own setting; 0.03 is the limit the Hokuyo
#          UST-10LX's data sheet gives)
#   depth  metres at 1 m, growing with distance squared (0.005 is 2 cm at 2 m)
#   image  grey levels out of 255, on every pixel and colour
USUAL = dict(lidar=0.01, depth=0.0025, image=0.0)
NOISY = dict(lidar=0.03, depth=0.005, image=8.0)
STEPS_PER_SCAN = 2  # 50 Hz control -> 25 scans and images per second
compose, relative = lidar_slam.compose, lidar_slam.relative


def race_test():
    """RaceTest/race.py, for its camera (this file has the same name)."""
    spec = importlib.util.spec_from_file_location("race_test", HERE.parent / "RaceTest" / "race.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def noisy_camera(env, photo, seed, depth_noise, image_noise):
    """RaceTest's camera, with adjustable noise. The simulator has no camera noise of its own."""

    class NoisyCamera(race_test().Camera):
        grain = np.random.default_rng((seed, 1))  # its own, so the depth noise stays the same

        def capture(self, qpos):
            self.data.qpos[:] = qpos
            mujoco.mj_forward(self.model, self.data)
            for renderer in (self.color, self.depth):
                renderer.update_scene(self.data, camera=self.id)
            depth = self.depth.render()
            depth = depth + self.rng.normal(0, 1, depth.shape) * depth_noise * depth**2
            image = self.color.render()
            if image_noise:
                grain = self.grain.standard_normal(image.shape, np.float32) * image_noise
                image = np.clip(image + grain, 0, 255).astype(np.uint8)
            return image, depth

    return NoisyCamera(env, photo, seed)


def with_grain(photo):
    """The track's photo with asphalt grain, as in VisionSLAM's demo: the simulator's asphalt is
    one flat colour, which leaves a camera next to nothing to follow."""
    image = np.array(Image.open(io.BytesIO(photo)).convert("RGB"), float)
    image += np.random.default_rng(0).normal(0, 14, image.shape[:2])[..., None]
    file = io.BytesIO()
    Image.fromarray(image.clip(0, 255).astype(np.uint8)).save(file, "PNG", compress_level=1)
    return file.getvalue()


def load_line(track, name, limits):
    if name == "middle":
        return RaceLine(tracks.middle_line(track), limits)
    path = LINES / track / "race_line.csv" if name == "race" else Path(name)
    return RaceLine(np.loadtxt(path, delimiter=",", comments="#")[:, 1:3], limits)


class FinishLine:
    """Times the laps by when the car truly crosses a line through its start position.

    The simulator's own progress count cannot do this: it runs slow for a car that cuts across
    the track, as race lines do, and would add seconds to each lap.
    """

    def __init__(self, start):
        self.start, self.crossed, self.before = start, [0.0], None

    def update(self, truth, now, dt):
        ahead, left, _ = relative(self.start, truth)
        before, self.before = self.before, ahead
        near = abs(left) < 1.2 and abs(ahead) < 1
        if before is not None and near and before < 0 <= ahead and now > self.crossed[-1] + 5:
            self.crossed.append(now - dt * ahead / (ahead - before))

    @property
    def laps(self):
        """Seconds for each full lap, the mapping lap included."""
        return np.diff(self.crossed)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--track", choices=tracks.NAMES, default="race_track")
    parser.add_argument("--line", default="race", help="race, middle, or a CSV like race_line.csv")
    parser.add_argument("--truth", action="store_true", help="steer by the true position")
    parser.add_argument("--watch", action="store_true",
                        help="with --truth: run the SLAM too, without letting it steer")
    parser.add_argument("--known-map", action="store_true",
                        help="match the lidar with the track's known walls instead of mapping them")
    parser.add_argument("--vision-only", action="store_true", help="vision SLAM, no lidar")
    parser.add_argument("--grain", action="store_true", help="give the asphalt a texture")
    parser.add_argument("--laps", type=int, default=5, help="fast laps")
    parser.add_argument("--no-mapping-lap", action="store_true", help="race from standstill")
    parser.add_argument("--seed", type=int, default=0, help="which random noise")
    parser.add_argument("--noisy", action="store_true", help=f"noisier sensors: {NOISY}")
    parser.add_argument("--lidar-noise", type=float, help="metres")
    parser.add_argument("--depth-noise", type=float, help="metres at 1 m")
    parser.add_argument("--image-noise", type=float, help="grey levels")
    parser.add_argument("--set", nargs="*", default=[], metavar="NAME=VALUE",
                        help="change a driver.Limits or driver.DriverConfig value")
    parser.add_argument("--name", default="", help="added to the output file's name")
    parser.add_argument("--output", type=Path, default=HERE / "output" / "runs")
    args = parser.parse_args()
    noise = dict(NOISY if args.noisy else USUAL)
    noise.update({k: v for k in noise if (v := getattr(args, f"{k}_noise")) is not None})
    changed = {k: float(v) for k, v in (item.split("=") for item in args.set)}
    limits = Limits(**{k: v for k, v in changed.items() if k in Limits.__dataclass_fields__})
    config = DriverConfig(
        **{k: v for k, v in changed.items() if k in DriverConfig.__dataclass_fields__})
    if unknown := changed.keys() - vars(limits).keys() - vars(config).keys():
        parser.error(f"unknown setting: {', '.join(unknown)}")

    line = load_line(args.track, args.line, limits)
    print(f"line {line.length:.1f} m, planned lap {line.lap_time:.2f} s, "
          f"speeds {line.speed.min():.1f} to {line.speed.max():.1f} m/s", flush=True)

    with_slam = args.watch or not args.truth
    enable_compilation_cache()
    spec, photo = tracks.load(args.track)
    photo = with_grain(photo) if args.grain else photo
    lidar = LidarConfig(enabled=with_slam and not args.vision_only, seed=args.seed, std_dev=noise["lidar"])
    env = make(EnvConfig(
        track=TrackConfig(track=spec),
        vehicle=VehicleConfig(
            maximum_target_speed=limits.top_speed, spawn_xy_noise=0.0, spawn_yaw_noise=0.0),
        action=ActionConfig(mode="physical"),
        episode=EpisodeConfig(duration_seconds=3600.0),
        lidar=lidar,
    ))
    world = MultiCarWorld([env])
    world.reset()
    car, done = world.states[0], False
    mapping = not args.no_mapping_lap
    middle = load_line(args.track, "middle", CAREFUL)
    driver = Driver(middle if mapping else line, config)
    across = crossing(middle, line, CAREFUL, config.merge)
    total = args.laps + mapping
    if with_slam:
        camera = noisy_camera(env, photo, args.seed, noise["depth"], noise["image"])
        car_slam = FastVisionLidar(scan_angles(lidar), camera.K, camera.to_scanner(lidar), np.loadtxt(
            LINES / args.track / "track.csv", delimiter=",") if args.known_map else None)
        if args.vision_only:
            car_slam = VisionOnly(camera.K, camera.to_scanner(lidar))
        slam = car_slam.slam

    lap, dt = float(spec.reference_line.total_length), env.control_timestep
    mount = np.array((lidar.mount_x, 0, 0))
    expected_speed, expected = 0.0, 0.0  # going by the speed command alone
    log = {k: [] for k in ("truth", "estimate", "qpos", "speed", "progress", "seconds", "off",
                              "steer", "command", "planned", "offroad")}
    action, code, step, start = np.zeros(2, np.float32), 0, 0, None
    scans = []
    began = time.time()
    while not done and float(car.unwrapped_progress) < (total + 1) * lap:
        if step * env.control_timestep > total * max(60, middle.length):
            code = -1  # stuck
            break
        result = world.step([action])[0]
        car, done, step = result.state, bool(result.done), step + 1
        if done:
            code = int(result.info.termination_code)
            break
        qpos, qvel = jax.device_get((car.data.qpos, car.data.qvel))
        w, x, y, z = map(float, qpos[3:7])
        yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
        truth = compose(np.array((qpos[0], qpos[1], yaw), float), mount)  # the scanner's position
        true_speed = float(np.linalg.norm(qvel[:2]))
        start = truth if start is None else start  # the car is told where it starts
        finish = FinishLine(truth) if step == 1 else finish
        finish.update(truth, step * dt, dt)
        if len(finish.laps) == total:
            break
        seconds = 0.0
        if with_slam:
            if step == 1 and args.known_map:
                slam.start_at(start)
            if (step - 1) % STEPS_PER_SCAN == 0:
                ranges = np.zeros(0) if args.vision_only else np.asarray(
                    jax.device_get(result.info.lidar_scan))
                images = camera.capture(qpos)
                clock = time.perf_counter()
                estimate = compose(start, car_slam.process(
                    ranges, *images, expected if args.known_map else None))
                expected = 0.0
                seconds = time.perf_counter() - clock
                scans.append(ranges.astype(np.float32))
            else:  # between scans the car carries on the way it was moving
                estimate = compose(estimate, slam.motion / STEPS_PER_SCAN)
            speed = float(np.linalg.norm(slam.motion[:2])) / (STEPS_PER_SCAN * dt)
        else:
            estimate, speed = truth, true_speed
        steer_by, pace = (truth, true_speed) if args.truth else (estimate, speed)
        if driver.line is middle and driver.laps:
            driver.switch(across, line, compose(steer_by, -mount)[:2])
        action = np.asarray(
            driver.drive(compose(steer_by, -mount), pace), np.float32)
        # How the simulated car answers its command, fitted to recorded laps: within 0.25 m/s.
        expected_speed += dt * np.clip(5 * (float(action[1]) - 0.2 - expected_speed), -7, 7)
        expected += max(expected_speed, 0) * dt
        for key, value in dict(
                truth=truth, estimate=estimate, qpos=qpos, speed=true_speed, seconds=seconds,
                progress=float(car.unwrapped_progress), off=driver.off, steer=action[0],
                command=action[1], planned=driver.line.speed[driver.at],
                offroad=float(result.info.offroad_fraction)).items():
            log[key].append(value)

    log = {k: np.array(v) for k, v in log.items()}
    laps = finish.laps
    chassis = np.array([compose(p, -mount) for p in log["truth"]])
    off = np.array([np.linalg.norm(line.xy - p[:2], axis=1).min() for p in chassis])
    times = np.arange(1, len(chassis) + 1) * dt
    racing = times > (laps[0] + 3 if mapping and len(laps) else 0)
    racing = racing if racing.any() else times > 0  # it crashed before racing
    error = np.linalg.norm(log["truth"][:, :2] - log["estimate"][:, :2], axis=1)
    name = f"{Path(args.line).stem}_{'truth' if args.truth else 'slam'}_s{args.seed}{args.name}"
    if noise != USUAL:
        name = "noisy_" + name if noise == NOISY else "l{lidar:g}_d{depth:g}_i{image:g}_".format(
            **noise) + name
    if args.grain:
        name = "grain_" + name
    if args.vision_only:
        name = "vision_" + name
    if args.known_map:
        name = "map_" + name
    if args.track != "race_track":
        name = f"{args.track}_{name}"
    args.output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output / f"{name}.npz", **log, dt=dt, lap=lap, laps=total, mapping=mapping, lap_times=laps,
        code=code, track=args.track, noise=list(noise.values()), true_off=off, line=line.xy, plan=line.speed, lap_plan=line.lap_time,
        **(dict(ranges=np.array(scans), camera_steps=np.array(car_slam.steps)) if with_slam else {}))
    outcome = f"CRASHED (code {code}) on lap {len(laps) + 1}" if code else "finished"
    print(f"{name}: {outcome}, laps {np.round(laps, 2)}, top speed {log['speed'].max():.1f} m/s, "
          f"off the line mean {off[racing].mean():.3f} max {off[racing].max():.3f} m, position error mean "
          f"{error[racing].mean():.3f} max {error[racing].max():.3f} m, wall {time.time() - began:.0f} s")
    if code:
        k = slice(-40, None, 4)
        for row in zip(log["progress"][k] % lap, log["speed"][k], log["planned"][k], off[k],
                       error[k], log["steer"][k], strict=True):
            print("  at %.1f m  speed %.1f (plan %.1f)  off %.2f  error %.2f  steer %.2f" % row)


if __name__ == "__main__":
    main()
