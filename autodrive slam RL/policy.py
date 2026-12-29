"""The learned part: which limits to race with, chosen anew every 2 m of track.

The hand-tuned car races with five fixed numbers. Here a small neural network picks them from what
the car knows at that moment: the bends coming up on the racing line, its speed, how far it is off
the line, how hard it is cornering and how late its commands arrive. All of that comes from the SLAM position and the car's own
sensors. The planner and the driver that use the limits are the same as before.
"""

import itertools

import numpy as np

from car import LIMITS, WHEELBASE

EVERY = 2.0  # metres between decisions
NAMES = ("sideways", "hairpin", "accelerate", "brake", "grip")
HAND = np.array((LIMITS.sideways, LIMITS.hairpin, LIMITS.accelerate, LIMITS.brake, 0.2))
SPREAD = np.array((0.40, 0.40, 0.30, 0.40, 0.50))  # the policy may move each limit by this share
SHARE = 0.75  # of the learned change used when racing: in full it still touched a wall in 2 of 6 runs
AHEAD = np.array((0, 1, 2, 3, 4.5, 6, 8, 11))  # metres ahead at which it looks at the bends
STATE = len(AHEAD) + 7
MIRROR = np.r_[-np.ones(len(AHEAD)), 1, 1, -1, -1, -1, -1, 1]  # the same place, left and right swapped


def limits(action):
    return HAND * (1 + SPREAD * np.clip(action, -1, 1))


class Plans:
    """The speed plans for a grid of limits, so that a new plan takes no time while racing."""

    GRID = np.linspace(-1, 1, 5)

    def __init__(self, line):
        self.line = line
        actions = np.array(list(itertools.product(self.GRID, repeat=4)))
        side, hairpin, accel, brake = (HAND[:4] * (1 + SPREAD[:4] * actions)).T
        bend, n, step = np.abs(line.bend), line.count, line.step
        share = np.clip((bend - 0.4) / 0.4, 0, 1)  # as racing.RaceLine: hairpins have their own
        grip = side + share[:, None] * (hairpin - side)
        speed = np.minimum(line.limits.top_speed, np.sqrt(grip / np.maximum(bend, 1e-6)[:, None]))
        for order, most in ((range(2 * n), accel), (range(2 * n, 0, -1), brake)):
            toward = 1 if order.step > 0 else -1
            for k in order:
                here, there = k % n, (k + toward) % n
                used = np.minimum(1, speed[here] ** 2 * bend[here] / grip[here])
                reach = speed[here] ** 2 + 2 * step * most * np.sqrt(1 - used**2)
                speed[there] = np.minimum(speed[there], np.sqrt(reach))
        self.speed = speed.T.reshape(*[len(self.GRID)] * 4, n)

    def use(self, action):
        """Give the racing line the plan for these limits (between the nearest plans made)."""
        place = (np.clip(action[:4], -1, 1) + 1) / 2 * (len(self.GRID) - 1)
        low = np.minimum(place.astype(int), len(self.GRID) - 2)
        part = place - low
        speed = 0
        for corner in itertools.product((0, 1), repeat=4):
            weight = np.prod(np.where(corner, part, 1 - part))
            if weight:
                speed = speed + weight * self.speed[tuple(low + corner)]
        self.line.speed = speed
        self.line.accel = (np.roll(speed, -1) ** 2 - speed**2) / (2 * self.line.step)


class Net:
    """A small network, two hidden layers, written out so that nothing needs installing."""

    def __init__(self, sizes, rng, last=1.0):
        self.w = [rng.normal(0, np.sqrt(2 / a), (a, b)) for a, b in zip(sizes, sizes[1:])]
        self.b = [np.zeros(b) for b in sizes[1:]]
        self.w[-1] *= last

    def __call__(self, x):
        self.layers = [x]
        for k, (w, b) in enumerate(zip(self.w, self.b)):
            x = x @ w + b
            if k < len(self.w) - 1:
                x = np.maximum(x, 0)
            self.layers.append(x)
        return x

    def back(self, slope):
        """Gradients for the last call, given the loss's slope at the output. Also at the input."""
        gw, gb = [], []
        for k in reversed(range(len(self.w))):
            if k < len(self.w) - 1:
                slope = slope * (self.layers[k + 1] > 0)
            gw.append(self.layers[k].T @ slope)
            gb.append(slope.sum(0))
            slope = slope @ self.w[k].T
        return gw[::-1] + gb[::-1], slope

    @property
    def parts(self):
        return self.w + self.b

    def load(self, parts):
        half = len(parts) // 2
        self.w, self.b = [np.array(p) for p in parts[:half]], [np.array(p) for p in parts[half:]]


def actor(rng=None):
    """Starts out choosing exactly the hand-tuned limits."""
    return Net((STATE, 64, 64, len(NAMES)), rng or np.random.default_rng(0), last=0.0)


def load(path):
    net = actor()
    saved = np.load(path)
    parts = [saved[f"p{k}"] for k in range(len(saved.files))]
    missing = STATE - len(parts[0])  # a policy from before it was told how late commands are
    parts[0] = np.vstack((parts[0], np.zeros((missing, parts[0].shape[1]))))
    net.load(parts)
    return net


def save(path, net):
    np.savez(path, **{f"p{k}": p for k, p in enumerate(net.parts)})


class Pilot:
    """Asks the policy for new limits every 2 m, and keeps what happened for learning."""

    def __init__(self, net, noise=0.0, rng=None, share=1.0):
        self.net, self.noise, self.rng = net, noise, rng or np.random.default_rng()
        self.share = share  # of the learned change from the hand-tuned limits that is used
        self.plans, self.next = None, None
        self.states, self.actions, self.clocks, self.travel, self.offs = [], [], [], [], []
        self.gone, self.before, self.wide = 0.0, None, 0.0
        self.bias = self.rng.normal(0, noise, len(NAMES))

    def __call__(self, line, driver, pose, speed, sensors, clock, late):
        if self.plans is None:
            self.plans = Plans(line)
            self.hand = line.speed.copy()
        at = line.nearest(pose[:2], driver.at)
        if self.before is not None:
            self.gone += ((at - self.before + line.count // 2) % line.count - line.count // 2) * line.step
        self.before = at
        self.wide = max(self.wide, abs(driver.off))
        if self.next is not None and self.gone < self.next:
            return
        self.next = self.gone + EVERY
        heading = line.heading[at] - np.arctan(0.162 * line.bend[at])
        turned = (pose[2] - heading + np.pi) % (2 * np.pi) - np.pi
        bends = np.array([line.ahead(line.bend, at, d) for d in AHEAD])
        turning = sensors.gyro[2]
        slip = sensors.steering - np.arctan(WHEELBASE * turning / max(speed, 1))
        state = np.r_[bends, speed / 5 - 1, (speed - self.hand[at]) / 2, driver.off / 0.1,
                      turned / 0.1, turning * speed / 6, slip / 0.2, (late - 0.03) / 0.02]
        action = self.share * np.tanh(self.net(state[None])[0])
        if self.noise:
            # Part of the noise stays the same for a lap or so: limits only pay off over a stretch.
            if self.rng.random() < 0.05:
                self.bias = self.rng.normal(0, self.noise, len(NAMES))
            action = np.clip(action + self.bias + self.rng.normal(0, self.noise / 2, len(NAMES)), -1, 1)
        self.plans.use(action)
        driver.tuning.grip = limits(action)[4]
        self.states.append(state)
        self.actions.append(action)
        self.clocks.append(clock)
        self.travel.append(at * line.step)
        self.offs.append(self.wide)
        self.wide = 0.0
