# /// script
# requires-python = ">=3.13"
# dependencies = ["roboracer-sim[training]", "opencv-python-headless", "scipy"]
# [tool.uv]
# override-dependencies = ["uvloop; sys_platform != 'win32'"]
# [tool.uv.sources]
# roboracer-sim = { path = "../roboracer_sim", editable = true }
# ///
"""Drive planned lines in the simulator and time the laps.

    uv run "Race Line Optimizer/drive.py" middle mincurv mintime

The car knows its true position, so this tests the line and its speeds, not a SLAM. Every line
gets the same driver. The first lap starts from rest; the laps after it are the ones to compare.
"""

import argparse
import sys
import time
from pathlib import Path

import jax
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "RaceTest"))

import track as tracks  # noqa: E402

from roboracer_sim import (  # noqa: E402
    ActionConfig, EnvConfig, EpisodeConfig, TrackConfig, VehicleConfig, make,
)
from roboracer_sim.jax_cache import enable_compilation_cache  # noqa: E402
from roboracer_sim.multi import MultiCarWorld  # noqa: E402

ENDINGS = {0: "finished", 1: "HIT A WALL", 2: "ROLLED OVER", 3: "LEFT THE TRACK", 4: "BROKE"}
WHEELBASE, WIDTH, STEERING = 0.325, 0.273, 0.4189
TOP_SPEED = 10.0  # the most the simulator's own drive page offers (its default is 5)


class Follower:
    """Steers along a line: its curvature a moment ahead, plus corrections for being off it."""

    def __init__(self, table, preview=0.06, offset_gain=8.0, heading_gain=5.0, slip_gain=0.0, speed_gain=3.0):
        self.s, self.xy = table[:, 0], table[:, 1:3]
        self.heading, self.bend, self.speed, self.accel = table[:, 3:7].T
        self.spacing = self.s[1]
        self.preview, self.slip_gain = preview, slip_gain
        self.offset_gain, self.heading_gain = offset_gain, heading_gain
        self.speed_gain, self.at = speed_gain, None

    def drive(self, x, y, yaw, speed):
        away = np.linalg.norm(self.xy - (x, y), axis=1)
        if self.at is not None:  # only look near the last place: lanes lie side by side
            far = np.abs((np.arange(len(away)) - self.at + len(away) // 2) % len(away)
                         - len(away) // 2) > 40
            away[far] = np.inf
        self.at = i = int(away.argmin())
        j = (i + round(self.preview * speed / self.spacing)) % len(self.xy)
        left = np.array((-np.sin(self.heading[i]), np.cos(self.heading[i])))
        self.offset = float(left @ (np.array((x, y)) - self.xy[i]))
        turned = (yaw - self.heading[i] + np.pi) % (2 * np.pi) - np.pi
        bend = self.bend[j] - self.offset_gain * self.offset - self.heading_gain * turned
        steer = np.arctan(WHEELBASE * bend) + self.slip_gain * speed ** 2 * self.bend[j]
        # The motor pushes with 40 N per m/s of difference on a 3.55 kg car.
        ask = (self.speed[j] + 0.089 * self.accel[j]
               + self.speed_gain * (self.speed[i] - speed))
        return np.array((np.clip(steer, -STEERING, STEERING), np.clip(ask, 0, TOP_SPEED)), np.float32)


class LapClock:
    """Distance driven round the track, from where the car is beside the track's middle.

    The simulator's own progress count is not used: it runs up to 20% slow for a car that cuts
    across the track, which would time a race line's laps several seconds too long.
    """

    def __init__(self, middle):
        self.middle, self.at, self.laps = middle, None, 0
        steps = np.roll(middle, -1, 0) - middle
        self.step = np.linalg.norm(steps, axis=1)
        self.along, self.length = np.r_[0, np.cumsum(self.step)[:-1]], self.step.sum()
        self.ahead = steps / self.step[:, None]

    def update(self, position):
        away = np.linalg.norm(self.middle - position, axis=1)
        if self.at is not None:
            n = len(away)
            away[np.abs((np.arange(n) - self.at + n // 2) % n - n // 2) > 60] = np.inf
        i = int(away.argmin())
        if self.at is not None:
            self.laps += (i < 100 and self.at > len(away) - 100) - (self.at < 100
                                                                 and i > len(away) - 100)
        self.at = i
        return (self.laps * self.length + self.along[i]
                + np.clip(self.ahead[i] @ (position - self.middle[i]), -0.05, 0.05))


def run(env, clock, driver, laps):
    world = MultiCarWorld([env])
    world.reset()
    car, done, code, driven = world.states[0], False, 0, 0.0
    log = []
    while not done and driven < laps * clock.length + 0.3 and len(log) < laps * 2500:
        qpos, qvel = jax.device_get((car.data.qpos, car.data.qvel))
        w, x, y, z = qpos[3:7]
        yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
        speed = float(np.linalg.norm(qvel[:2]))
        driven = clock.update(np.asarray(qpos[:2], float))
        result = world.step([driver.drive(qpos[0], qpos[1], yaw, speed)])[0]
        log.append((qpos[0], qpos[1], yaw, speed, driver.offset, driven))
        car, done = result.state, bool(result.done)
        code = int(result.info.termination_code) if done else 0
    return np.array(log), code


def corner_room(log, heights, low):
    """Smallest gap between any wall and the car's outline (its four tyre corners), metres."""
    from scipy.ndimage import distance_transform_edt
    gap = distance_transform_edt(heights <= 0.05) * tracks.CELL - tracks.CELL / 2
    c, s = np.cos(log[:, 2]), np.sin(log[:, 2])
    least = np.inf
    for ahead in (-0.21, 0, 0.21):
        for side in (-WIDTH / 2, WIDTH / 2):
            x, y = log[:, 0] + c * ahead - s * side, log[:, 1] + s * ahead + c * side
            column, row = np.rint((np.column_stack((x, y)) - low) / tracks.CELL).astype(int).T
            least = min(least, gap[row, column].min())
    return least


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("lines", nargs="+", help="CSV files, or names in output/<track>")
    parser.add_argument("--track", choices=tracks.GENERATORS, default="race_track")
    parser.add_argument("--laps", type=int, default=5)
    parser.add_argument("--driver", type=float, nargs=5, metavar="GAIN",
                        default=Follower.__init__.__defaults__, help="the Follower's gains")
    args = parser.parse_args()
    enable_compilation_cache()
    spec, _ = tracks.load(args.track)
    import tomllib
    bundle = tracks.BUNDLES / args.track
    bounds = tomllib.loads((bundle / "manifest.toml").read_text())["bounds"]
    heights, low = np.load(bundle / "heightfield.npy"), np.array((bounds["x"][0], bounds["y"][0]))
    env = make(EnvConfig(
        track=TrackConfig(track=spec),
        vehicle=VehicleConfig(spawn_xy_noise=0.0, spawn_yaw_noise=0.0,
                              maximum_target_speed=TOP_SPEED),
        action=ActionConfig(mode="physical"),
        episode=EpisodeConfig(duration_seconds=3600.0)))
    for name in args.lines:
        path = Path(name) if name.endswith(".csv") else (
            HERE / "output" / args.track / f"{name}.csv")
        began = time.time()
        clock = LapClock(np.loadtxt(HERE / "output" / args.track / "track.csv",
                                    delimiter=",")[:, :2])
        lap = clock.length
        log, code = run(env, clock, Follower(np.loadtxt(path, delimiter=","), *args.driver), args.laps)
        passed = np.interp(np.arange(args.laps + 1) * lap, log[:, 5],
                           np.arange(len(log)) * env.control_timestep, right=np.nan)
        times = np.diff(passed)
        np.savez_compressed(path.with_name(f"{path.stem}_drive.npz"), log=log, code=code,
                            lap_times=times, dt=env.control_timestep)
        flying = log[log[:, 5] > lap] if log[-1, 5] > 1.1 * lap else log  # after lap 1
        off = np.abs(flying[:, 4]) * 100
        print(f"{path.parent.name}/{path.stem}: {ENDINGS[code]} after {log[-1, 5] / lap:.2f} laps, "
              f"laps {np.round(times, 2)} s, top speed {log[:, 3].max():.2f} m/s, off the line "
              f"mean {off.mean():.0f} max {off.max():.0f} cm, "
              f"closest to a wall {corner_room(flying, heights, low) * 100:.0f} cm "
              f"({time.time() - began:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
