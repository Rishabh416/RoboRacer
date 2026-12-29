"""Our racing driver's line and speed planner (FastLaps/driver.py), fitted to this car."""

import importlib.util
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

_spec = importlib.util.spec_from_file_location(
    "fast_driver", Path(__file__).resolve().parent.parent / "FastLaps" / "driver.py")
_module = sys.modules["fast_driver"] = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_module)


@dataclass
class Limits(_module.Limits):
    hairpin: float = 4.5  # m/s2 sideways where the bend is tighter than 1.25 m, where the
    # front tyres are turned so far that they lose grip


class RaceLine(_module.RaceLine):
    """The same plan, with a sideways limit that depends on how tight the bend is."""

    def _plan(self):
        c, bend = self.limits, np.abs(self.bend)
        side = np.interp(bend, (0.4, 0.8), (c.sideways, c.hairpin))
        speed = np.minimum(c.top_speed, np.sqrt(side / np.maximum(bend, 1e-6)))
        for order, most in ((range(2 * self.count), c.accelerate),
                            (range(2 * self.count, 0, -1), c.brake)):
            toward = 1 if order.step > 0 else -1
            for k in order:
                here, there = k % self.count, (k + toward) % self.count
                used = min(1.0, speed[here] ** 2 * bend[here] / side[here])
                reach = speed[here] ** 2 + 2 * self.step * most * np.sqrt(1 - used**2)
                speed[there] = min(speed[there], np.sqrt(reach))
        return speed
