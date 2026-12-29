"""Learn the racing limits by reinforcement learning: python train.py --minutes 60

Two cars race at the same time, one on each track, in the simulator windows that hub.py keeps open.
Both follow the newest version of one policy, with some noise so that they try new limits, and
find their way with SLAM exactly as when racing. After every run the policy learns from all runs so
far, with TD3 (Fujimoto et al., 2018): two critics learn what a choice of limits leads to, and the
policy moves towards what the more doubtful critic likes best.

Reward for each 2 m: ten times the seconds won against the hand-tuned plan, less for running more
than 10 cm off the line, and -25 for touching a wall.

Every fourth run is driven without noise. Writes output/training.csv, and the policy after each
run to output/training/. --resume goes on from a policy, with the runs of the first round.
"""

import argparse
import multiprocessing as mp
import time
from pathlib import Path

import numpy as np

import policy

HERE = Path(__file__).resolve().parent
TRACKS = ("icra", "iros")
GAMMA, CRASH, SOFT = 0.93, 25.0, 0.005
BATCH, SHARE = 256, 6  # updates for every 2 m driven
START = 3  # decisions at the standing start that nothing is learned from


def drive(track, orders, results, seed):
    """One car's process: races whenever it gets a policy, and sends back what happened."""
    import race
    rng, times = np.random.default_rng(seed), None
    while (order := orders.get()) is not None:
        number, parts, noise, laps = order
        net = policy.actor()
        net.load(parts)
        pilot = policy.Pilot(net, noise, rng)
        try:
            log = race.race(track, laps, pilot=pilot)
        except Exception as problem:  # say so and let the training go on
            results.put((track, number, noise, None, repr(problem)))
            time.sleep(2)
            continue
        if times is None:  # seconds the hand-tuned plan needs to each point of the line
            step, hand = pilot.plans.line.step, pilot.hand
            times = np.r_[0, np.cumsum(2 * step / (hand + np.roll(hand, -1)))]
            places = np.arange(len(times)) * step
        crashed = bool(log["touched"])
        planned = np.interp(pilot.travel, places, times)
        won = (np.diff(planned) % times[-1]) - np.diff(pilot.clocks)
        reward = 10 * won - 3 * np.clip((np.array(pilot.offs[1:]) - 0.10) / 0.1, 0, 3)
        states, actions = np.array(pilot.states), np.array(pilot.actions)
        after, over = states[1:], np.zeros(len(reward))
        if crashed:  # the last choice ends in the wall
            reward = np.r_[reward, -CRASH]
            after, over = np.vstack((after, states[-1:])), np.r_[over, 1]
        else:
            states, actions = states[:-1], actions[:-1]
        data = [a[START:] for a in (states, actions, reward, after, over)]
        results.put((track, number, noise, data, (list(log["laps"]), crashed, int(log["lost"]))))


class Adam:
    def __init__(self, parts, rate):
        self.parts, self.rate, self.t = parts, rate, 0
        self.m, self.v = [np.zeros_like(p) for p in parts], [np.zeros_like(p) for p in parts]

    def step(self, slopes):
        self.t += 1
        for p, m, v, g in zip(self.parts, self.m, self.v, slopes):
            m += 0.1 * (g - m)
            v += 0.001 * (g * g - v)
            p -= self.rate * m / (1 - 0.9**self.t) / (np.sqrt(v / (1 - 0.999**self.t)) + 1e-8)


class Learner:
    def __init__(self, seed=0):
        self.rng = np.random.default_rng(seed)
        self.actor = policy.actor(self.rng)
        size = (policy.STATE + len(policy.NAMES), 128, 128, 1)
        self.critics = [policy.Net(size, self.rng, last=0.1) for _ in range(2)]
        self.old_actor = policy.actor()
        self.old_critics = [policy.Net(size, self.rng) for _ in range(2)]
        for old, new in self.pairs():
            old.load(new.parts)
        self.actor_steps = Adam(self.actor.parts, 3e-4)
        self.critic_steps = [Adam(c.parts, 1e-3) for c in self.critics]
        self.memory, self.updates = None, 0

    def pairs(self):
        return [(self.old_actor, self.actor), *zip(self.old_critics, self.critics)]

    def remember(self, data):
        self.memory = data if self.memory is None else [
            np.concatenate(pair) for pair in zip(self.memory, data)]

    def update(self, move_actor=True):
        pick = self.rng.integers(len(self.memory[0]), size=BATCH)
        s, a, r, s2, over = (m[pick] for m in self.memory)
        flip = self.rng.random((BATCH, 1)) < 0.5  # a left bend teaches about right bends too
        s, s2 = np.where(flip, s * policy.MIRROR, s), np.where(flip, s2 * policy.MIRROR, s2)
        noise = np.clip(self.rng.normal(0, 0.1, a.shape), -0.25, 0.25)
        a2 = np.clip(np.tanh(self.old_actor(s2)) + noise, -1, 1)
        best = np.minimum(*(c(np.hstack((s2, a2)))[:, 0] for c in self.old_critics))
        goal = r + GAMMA * (1 - over) * best
        loss = 0
        for critic, steps in zip(self.critics, self.critic_steps):
            error = critic(np.hstack((s, a)))[:, 0] - goal
            loss += np.mean(error**2) / 2
            slopes, _ = critic.back((np.clip(error, -5, 5) / BATCH)[:, None])
            steps.step(slopes)
        self.updates += 1
        if move_actor and self.updates % 2 == 0:
            raw = self.actor(s)
            chosen = np.tanh(raw)
            values = [c(np.hstack((s, chosen)))[:, 0] for c in self.critics]
            low = values[1] < values[0]
            slope = 0
            for critic, mine in zip(self.critics, (~low, low)):
                slope = slope + critic.back(mine[:, None].astype(float))[1][:, policy.STATE:]
            scale = 1 / max(np.abs(np.minimum(*values)).mean(), 1)
            down = -scale * slope + 0.02 * chosen  # and stay near the hand-tuned limits
            slopes, _ = self.actor.back(down * (1 - chosen**2) / BATCH)
            self.actor_steps.step(slopes)
        for old, new in self.pairs():
            for p, q in zip(old.parts, new.parts):
                p += SOFT * (q - p)
        return loss


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--minutes", type=float, default=60)
    parser.add_argument("--laps", type=int, default=3, help="laps after the first, in every run")
    parser.add_argument("--noise", type=float, default=0.35)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--resume", type=Path, help="go on from this policy and training_memory.npz")
    args = parser.parse_args()
    folder = HERE / "output" / "training"
    folder.mkdir(parents=True, exist_ok=True)
    learner, results = Learner(args.seed), mp.Queue()
    if args.resume:
        saved = np.load(HERE / "output" / "training_memory.npz")
        s, a, r, s2, over = (saved[k] for k in saved.files)
        wide = policy.STATE - s.shape[1]
        s, s2 = (np.hstack((m, np.zeros((len(m), wide)))) for m in (s, s2))
        learner.memory = [s, a, np.where(over == 1, -CRASH, r), s2, over]
        for net in (learner.actor, learner.old_actor):
            net.load(policy.load(args.resume).parts)
        learner.actor_steps = Adam(learner.actor.parts, 1e-4)
        for k in range(4000):  # the critics first, on what is known already
            loss = learner.update(move_actor=False)
        print(f"critics ready, loss {loss:.2f}", flush=True)
    orders = {t: mp.Queue() for t in TRACKS}
    cars = [mp.Process(target=drive, args=(t, orders[t], results, args.seed + k), daemon=True)
            for k, t in enumerate(TRACKS)]
    for car in cars:
        car.start()
    began, number = time.time(), 0

    def send(track):
        nonlocal number
        number += 1
        part = min((time.time() - began) / 60 / args.minutes, 1)
        noise = 0.0 if number % 8 in (0, 7) else args.noise * (1 - 0.6 * part)
        orders[track].put((number, [p.copy() for p in learner.actor.parts], noise, args.laps))

    table = open(HERE / "output" / ("training_2.csv" if args.resume else "training.csv"), "w")
    print("run,minutes,track,noise,best_lap,mean_lap,laps,crashed,lost_scans," + ",".join(policy.NAMES),
          file=table, flush=True)
    for track in TRACKS:
        send(track)
    waiting, failed = len(TRACKS), 0
    while waiting:
        track, run, noise, data, outcome = results.get(timeout=300)
        waiting -= 1
        minutes = (time.time() - began) / 60
        if data is None:
            failed += 1
            print("run failed:", track, outcome, flush=True)
            if failed > 5:
                break
        else:
            laps, crashed, lost = outcome
            learner.remember(data)
            flying = laps[1:]
            mean = policy.limits(data[1]).mean(0)
            print(f"{run},{minutes:.1f},{track},{noise:.2f},{min(flying, default=np.nan):.2f},"
                  f"{np.mean(flying) if flying else np.nan:.3f},{len(laps)},{int(crashed)},{lost},"
                  + ",".join(f"{m:.2f}" for m in mean), file=table, flush=True)
            policy.save(folder / f"{'b' if args.resume else 'policy_'}{run:04d}.npz", learner.actor)
        if minutes < args.minutes:  # race on while the policy learns from what came back
            send(track)
            waiting += 1
        if data is not None and len(learner.memory[0]) > 1000:
            for _ in range(SHARE * len(data[0])):
                learner.update(move_actor=len(learner.memory[0]) > 2000)
    for track in TRACKS:
        orders[track].put(None)
    policy.save(HERE / "output" / "policy_last.npz", learner.actor)
    name = "training_memory_2.npz" if args.resume else "training_memory.npz"
    np.savez_compressed(HERE / "output" / name, *learner.memory)
    print("done:", number, "runs,", len(learner.memory[0]), "choices of limits", flush=True)


if __name__ == "__main__":
    main()
