"""Race on the SLAM map with nobody driving: python race.py icra|iros [--laps 5]

For every message from the simulator:
    where    slam.Localizer finds the car on the map (wheels and gyro, lidar, camera)
    limits   the learned policy says how hard to push here (policy.py)
    plan     the racing line gives the bend and the speed for that place
    drive    steering and throttle; letting the throttle go is this car's brake
The true position is only recorded, to report how far off the car's own estimate was.
"""

import argparse
import dataclasses
import time
from pathlib import Path

import numpy as np

import policy
import slam
from car import CENTER, LIDAR, LIMITS, SPEED_PER_THROTTLE, WHEELBASE
from client import Car
from link import STEERING_LIMIT
from racing import RaceLine

HERE = Path(__file__).resolve().parent
TO_CENTER = np.array((CENTER - LIDAR, 0.0, 0.0))


@dataclasses.dataclass
class Tuning:
    correct: float = 0.9  # steering (rad) per metre off the line, at 4 m/s and below
    look: float = 0.7  # metres ahead at which the car should be back on the line
    delay: float = 0.04  # s until a command shows in the car's motion, once it has arrived
    slide: float = 0.0  # extra steering (rad) per m/s2 of cornering: the front tyres slip
    grip: float = 0.2  # rad between the front wheels and where the car goes, at most
    careful: float = 2.0  # share to slow down per metre further than 6 cm off the line
    push: float = 0.02  # share the wheels must turn faster than the car, per m/s2 wanted
    drag: float = 0.05  # the same for slowing down
    gain: float = 2.0  # m/s of command per m/s too slow
    spin: float = 1.5  # most m/s the wheels may be told to turn faster than the car


class Lateness:
    """How late commands reach the wheels, in the simulator's seconds: on average half the gap
    between messages (long gaps count for more) plus the time this program thinks. On a busy or hot
    laptop it doubles, so the driver looks further ahead."""

    def __init__(self):
        self.gap, self.square, self.think, self.rate, self.last = 0.015, 0.0008, 0.004, 0.8, None

    def __call__(self, clock, received, spent):
        if self.last is not None and clock > self.last[0]:
            gap, wall = clock - self.last[0], max(received - self.last[1], 1e-3)
            self.gap += 0.02 * (gap - self.gap)
            self.square += 0.02 * (gap**2 - self.square)
            self.rate += 0.02 * (min(gap / wall, 5) - self.rate)
            self.think += 0.02 * (spent - self.think)
        self.last = clock, received
        return float(np.clip(self.square / 2 / self.gap + self.think * min(self.rate, 1), 0.01, 0.08))


class Driver:
    def __init__(self, line, tuning):
        self.line, self.tuning, self.at, self.off = line, tuning, None, 0.0
        self.first = None  # where on the line the car started, and how far beside it

    def drive(self, pose, speed, turning):
        """(throttle, steering rad) for the car's middle at ``pose``, moving at ``speed``."""
        t, line = self.tuning, self.line
        # Where the car will be when the command takes effect.
        pose = slam.compose(pose, np.array((speed * t.delay, 0.0, turning * t.delay)))
        at = self.at = line.nearest(pose[:2], self.at)
        heading = line.heading[at]
        self.off = off = float((pose[:2] - line.xy[at]) @ (-np.sin(heading), np.cos(heading)))
        # The start is up to 40 cm beside the line: join it over the first 6 m, not at once.
        if self.first is None:
            self.first = at, off
        gone = (at - self.first[0] + 5) % line.count * line.step if self.first[1] else np.inf
        if gone < 6:
            left = 1 - gone / 6
            off -= self.first[1] * left**2 * (3 - 2 * left)
        elif self.first[1]:
            self.first = at, 0.0  # joined
        # In a bend the car's middle moves a little outward of where its nose points.
        heading -= np.arctan(CENTER * line.bend[at])
        turned = (pose[2] - heading + np.pi) % (2 * np.pi) - np.pi
        bend = line.ahead(line.bend, at, 0.03 * speed)
        steering = (np.arctan(WHEELBASE * bend) + t.slide * speed**2 * bend
                    - t.correct * min(1, 4 / max(speed, 1)) * (off + t.look * np.sin(turned)))
        # Turned further than this against the way the car goes, the front tyres lose grip.
        if speed > 1:
            going = np.arctan(WHEELBASE * turning / speed)
            steering = np.clip(steering, going - t.grip, going + t.grip)
        wanted = line.ahead(line.speed, at, 0.02 * speed)
        accel = line.ahead(line.accel, at, 0.02 * speed)
        # Running wide means the tyres are at their limit: first come back, then speed up.
        wide = np.clip(t.careful * (abs(off) - 0.06), 0, 0.5)
        if wide > 0:
            wanted, accel = wanted * (1 - wide), min(accel, 0.0)
        # The force comes from the wheels turning faster or slower than the road goes by.
        push = t.drag if accel < 0 else t.push
        command = speed * (1 + push * accel) + t.gain * (wanted - speed)
        command = np.clip(command, 0, speed + t.spin)
        return command / SPEED_PER_THROTTLE, np.clip(steering, -STEERING_LIMIT, STEERING_LIMIT)


def true_pose(referee):
    """The middle of the car, truly."""
    q = referee.quaternion
    yaw = 2 * np.arctan2(q[2], q[3])
    ahead = CENTER - 0.08  # the position is reported 8 cm ahead of the rear axle
    return np.array((referee.position[0] + ahead * np.cos(yaw),
                     referee.position[1] + ahead * np.sin(yaw), yaw))


def race(track, laps, limits=LIMITS, tuning=Tuning(), use_camera=True, on_step=None,
         pilot=None):
    """Drive ``laps`` timed laps after a first one from standstill. Returns the log.

    ``pilot`` (policy.Pilot) chooses the limits while racing; without it they stay as given."""
    folder = HERE / "output" / track
    line = RaceLine(np.loadtxt(folder / "race_line.csv", delimiter=","), limits)
    planned = line.lap_time
    car, driver = Car(track), Driver(line, dataclasses.replace(tuning))
    try:
        _, sensors, referee = car.restart()
        finder = slam.Localizer(folder / "slam_map.npz", use_camera)
        first, touched = referee.laps, referee.collisions
        start = np.loadtxt(folder / "true_start.csv", delimiter=",")
        rows, times, clock = [], [], time.perf_counter()
        lateness, spent = Lateness(), 0.004
        seen = referee.laps
        while referee.laps < first + laps + 1 and time.perf_counter() - clock < 150 + 100 * laps:
            began = time.perf_counter()
            pose = slam.compose(finder.update(sensors), TO_CENTER)
            late = lateness(finder.wheels.clock, sensors.received, spent)
            driver.tuning.delay = tuning.delay + late
            if pilot:  # the learned policy sets the limits
                pilot(line, driver, pose, finder.speed, sensors, finder.wheels.clock, late)
            throttle, steering = driver.drive(pose, finder.speed, sensors.gyro[2])
            spent = time.perf_counter() - began
            rows.append((sensors.received, *pose, *slam.relative(start, true_pose(referee)),
                         finder.speed, np.hypot(*referee.velocity[:2]), throttle, steering,
                         referee.lap_time, referee.laps - first, driver.off, spent,
                         finder.wheels.clock, driver.at * line.step, finder.wheels.rolling,
                         sensors.acceleration[0], late))
            if on_step:
                on_step(rows[-1], sensors, referee)
            _, sensors, referee = car.step(throttle, steering)
            if referee.laps > seen:
                seen = referee.laps
                times.append(referee.last_lap)
            if referee.collisions > touched:
                break
        car.restart()
    finally:
        car.close()
    names = ("time x y heading true_x true_y true_heading speed true_speed throttle steering "
             "lap_time lap off spent clock along rolling acceleration late").split()
    log = {n: np.array(v) for n, v in zip(names, zip(*rows))}
    log |= dict(laps=np.array(times), touched=referee.collisions - touched, planned=planned,
                start=start, lost=finder.lost_scans)
    if pilot:  # what the policy chose, at every message
        latest = np.searchsorted(pilot.clocks, log["clock"], side="right") - 1
        log["limits"] = policy.limits(np.array(pilot.actions))[np.maximum(latest, 0)]
    return log


def aligned_error(log):
    """Metres between the car's estimate and where it truly was on the map."""
    return np.hypot(log["x"] - log["true_x"], log["y"] - log["true_y"])


def report(track, log):
    error, off = aligned_error(log), np.abs(log["off"])
    laps = log["laps"]
    rate = len(log["time"]) / (log["time"][-1] - log["time"][0])
    print(f"{track}: laps {np.round(laps, 2)} s (planned {log['planned']:.2f}), "
          f"touched a wall {log['touched']} times")
    print(f"  position error mean {100 * error.mean():.0f} cm, worst {100 * error.max():.0f}; off the "
          f"line mean {100 * off.mean():.0f} cm, worst {100 * off.max():.0f}; top speed "
          f"{log['true_speed'].max():.1f} m/s; {rate:.0f} messages/s, thinking "
          f"{1e3 * np.median(log['spent']):.0f} ms (99%: {1e3 * np.percentile(log['spent'], 99):.0f}); "
          f"lost scans {log['lost']}; simulator at "
          f"{log['clock'][-1] / (log['time'][-1] - log['time'][0]):.2f} x real time")
    if log["touched"]:
        print(f"  hit at map ({log['x'][-1]:.1f}, {log['y'][-1]:.1f}), lap {log['lap'][-1]}, "
              f"speed {log['true_speed'][-5]:.1f}, off {log['off'][-1]:.2f}, "
              f"estimate error {error[-1]:.2f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("track", choices=("icra", "iros"))
    parser.add_argument("--laps", type=int, default=5, help="timed laps after the first")
    parser.add_argument("--hand", action="store_true", help="the hand-tuned limits, not the learned")
    parser.add_argument("--policy", type=Path, default=HERE / "output" / "policy.npz")
    parser.add_argument("--share", type=float, default=policy.SHARE,
                        help="part of the learned change from the hand-tuned limits to use")
    parser.add_argument("--no-camera", action="store_true")
    parser.add_argument("--output", type=Path)
    known = [("limit", dataclasses.fields(LIMITS)), ("tune", dataclasses.fields(Tuning))]
    for _, fields in known:
        for f in fields:
            parser.add_argument("--" + f.name.replace("_", "-"), type=float)
    args = parser.parse_args()
    given = lambda fields: {f.name: getattr(args, f.name) for f in fields
                            if getattr(args, f.name) is not None}
    log = race(args.track, args.laps, dataclasses.replace(LIMITS, **given(known[0][1])),
               Tuning(**given(known[1][1])), not args.no_camera,
               pilot=None if args.hand else policy.Pilot(policy.load(args.policy), share=args.share))
    report(args.track, log)
    if args.output:
        np.savez_compressed(args.output, **log)


if __name__ == "__main__":
    main()
