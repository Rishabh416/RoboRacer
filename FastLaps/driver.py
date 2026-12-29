"""The racing driver: plan the fastest speed along a line, then hold the car on it.

    line    a closed path in map coordinates (x, y), here the optimized race line
    plan    the highest speed at every point that the tyres allow, given that corners must be
            braked for in time (corner speeds, then one pass forward, one backward)
    drive   steering = what the line's bend needs + a correction for being off the line

Positions are the chassis centre's. The car is always given as an estimate, never the truth.
"""

from dataclasses import dataclass

import numpy as np
from scipy.interpolate import CubicSpline

STEP = 0.05  # metres between points of the line


@dataclass
class Limits:
    """What the plan may ask of the car, m/s and m/s2.

    The car manages about 7 speeding up and braking and 8 sideways on this track. Planning
    closer to that gained 0.1 s a lap at most, and let the car slide 20 cm wide or more.
    """

    top_speed: float = 10.0  # the highest the simulator offers
    accelerate: float = 6.5
    brake: float = 6.5
    sideways: float = 6.5


class RaceLine:
    def __init__(self, points, limits):
        points = np.asarray(points, float)
        closed = np.vstack((points, points[:1]))
        along = np.r_[0, np.linalg.norm(np.diff(closed, axis=0), axis=1).cumsum()]
        curve = CubicSpline(along, closed, bc_type="periodic")
        self.length = along[-1]
        self.count = round(self.length / STEP)
        self.step = self.length / self.count
        s = np.arange(self.count) * self.step
        self.xy, first, second = curve(s), curve(s, 1), curve(s, 2)
        self.heading = np.arctan2(first[:, 1], first[:, 0])
        bend = first[:, 0] * second[:, 1] - first[:, 1] * second[:, 0]
        bend /= np.linalg.norm(first, axis=1) ** 3
        # Average over 25 cm, less than a car length: waypoint noise is not a corner.
        self.bend = sum(np.roll(bend, k) for k in range(-2, 3)) / 5
        self.limits = limits
        self.speed = self._plan()
        after = np.roll(self.speed, -1)
        self.accel = (after**2 - self.speed**2) / (2 * self.step)
        self.lap_time = (2 * self.step / (self.speed + after)).sum()

    def _plan(self):
        c, bend = self.limits, np.abs(self.bend)
        speed = np.minimum(c.top_speed, np.sqrt(c.sideways / np.maximum(bend, 1e-6)))
        # Twice round, because the lap is closed: its end sets the speed its start begins at.
        for order, most in ((range(2 * self.count), c.accelerate),
                            (range(2 * self.count, 0, -1), c.brake)):
            toward = 1 if order.step > 0 else -1
            for k in order:
                here, there = k % self.count, (k + toward) % self.count
                # Tyres share their grip between turning and speeding up or braking.
                used = min(1.0, speed[here] ** 2 * bend[here] / c.sideways)
                reach = speed[here] ** 2 + 2 * self.step * most * np.sqrt(1 - used**2)
                speed[there] = min(speed[there], np.sqrt(reach))
        return speed

    def nearest(self, position, at=None):
        """Index of the closest point; near ``at`` when given, since lanes run side by side."""
        near = np.arange(self.count) if at is None else (at + np.arange(-20, 41)) % self.count
        return near[np.linalg.norm(self.xy[near] - position, axis=1).argmin()]

    def ahead(self, values, at, distance):
        """``values`` at ``distance`` metres past point ``at``."""
        k = distance / self.step
        low = int(np.floor(k))
        return (values[(at + low) % self.count] * (low + 1 - k)
                + values[(at + low + 1) % self.count] * (k - low))


def crossing(old, new, limits, distance):
    """A path that starts on the old line's first point and is on the new line ``distance`` on.

    Every point lies between the two lines, so if both keep clear of the walls it does too. Its
    last stretch, which is not driven, moves back to the old line so that the path is closed.
    """
    start = new.nearest(old.xy[0])
    along = (np.arange(new.count) - start) * new.step
    along = np.minimum(along % new.length, -along % new.length)
    near = np.array([old.nearest(p) for p in new.xy])
    forward = np.column_stack((np.cos(old.heading[near]), np.sin(old.heading[near])))
    beside = old.xy[near] + ((new.xy - old.xy[near]) * forward).sum(1)[:, None] * forward
    t = np.minimum(along / distance, 1)[:, None]
    return RaceLine(beside + (new.xy - beside) * (3 * t**2 - 2 * t**3), limits)


@dataclass
class DriverConfig:
    wheelbase: float = 0.34  # fits the simulated car's measured turning radius
    steering_limit: float = 0.4189
    correct: float = 2.6  # steering (rad) per metre off the line
    look: float = 0.8  # the error is judged this far ahead (m), where the car is heading
    delay: float = 0.06  # time (s) for the wheels to turn and the tyres to respond
    push: float = 0.09  # speed command (m/s) above the plan per m/s2 wanted
    speed_gain: float = 4.0  # speed command (m/s) per m/s too slow
    merge: float = 10.0  # metres over which the car moves across to a new line


class Driver:
    def __init__(self, line, config=None):
        self.line, self.config, self.at = line, config or DriverConfig(), None
        self.after, self.laps = None, 0

    def switch(self, across, line, position):
        """Follow the path ``across`` (see ``crossing``), and then ``line``."""
        self.line, self.after = across, line
        self.at = self.crossed = across.nearest(position)

    def _off(self, position):
        """Metres left of the line."""
        heading = self.line.heading[self.at]
        return float((position - self.line.xy[self.at]) @ (-np.sin(heading), np.cos(heading)))

    def drive(self, pose, speed):
        """(steering rad, speed command m/s) for a car at ``pose`` = (x, y, heading)."""
        c = self.config
        if self.after and (self.at - self.crossed) % self.line.count * self.line.step > c.merge:
            if self.line.count - (self.at - self.crossed) % self.line.count > 40:  # not behind
                self.line, self.after = self.after, None
                self.at = self.line.nearest(pose[:2])
        line = self.line
        before, self.at = self.at, line.nearest(pose[:2], self.at)
        at = self.at
        if before is not None and abs(at - before) > line.count // 2:  # past the line's end
            self.laps += 1 if at < before else -1
        self.off = off = self._off(pose[:2])
        turned = (pose[2] - line.heading[at] + np.pi) % (2 * np.pi) - np.pi
        coming = c.delay * speed
        bend = line.ahead(line.bend, at, coming)
        steer = np.arctan(c.wheelbase * bend) - c.correct * (off + c.look * np.sin(turned))
        wanted = line.ahead(line.speed, at, coming)
        push = c.push * line.ahead(line.accel, at, coming)
        command = wanted + push + c.speed_gain * (line.speed[at] - speed)
        return np.array((np.clip(steer, -c.steering_limit, c.steering_limit),
                         np.clip(command, 0, line.limits.top_speed)))
