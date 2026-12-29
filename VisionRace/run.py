# /// script
# requires-python = ">=3.13"
# dependencies = ["roboracer-sim[training]", "opencv-python-headless", "scipy"]
# [tool.uv]
# override-dependencies = ["uvloop; sys_platform != 'win32'"]
# [tool.uv.sources]
# roboracer-sim = { path = "../roboracer_sim", editable = true }
# ///
"""Race the Red Bull Ring with nothing but a camera, in three parts.

    uv run VisionRace/run.py            # all three
    uv run VisionRace/run.py --part 3   # race again on the saved map

    1  map    drive down the middle of the road as the camera sees it. Vision SLAM draws the map,
              and closes it when it recognizes the start.
    2  plan   the road's edges in that map -> TUM's optimizer -> the fastest line
    3  race   follow that line, with the position found by comparing each image with the map

The simulator's true position only scores the run: nothing that steers ever sees it.
"""

import argparse
import pickle
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "FastLaps"), str(HERE)]

import cv2  # noqa: E402
import jax  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402
import race  # noqa: E402
from driver import Driver, DriverConfig, Limits, RaceLine  # noqa: E402
from locate import MapLocator, view  # noqa: E402
from mapping import TrackMapper  # noqa: E402
from road import RoadDriver  # noqa: E402
from scipy.ndimage import gaussian_filter1d  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402

from roboracer_sim import (  # noqa: E402
    ActionConfig, EnvConfig, EpisodeConfig, LidarConfig, TrackConfig, VehicleConfig, make,
)
from roboracer_sim.jax_cache import enable_compilation_cache  # noqa: E402
from roboracer_sim.multi import MultiCarWorld  # noqa: E402

TRACK, DT, EVERY = "red_bull_ring", 0.02, 2  # one image per two control steps: 25 a second
PLACES = 3  # places recognized before the map counts as closed
compose = race.compose


class Simulator:
    """The car on the track, and its camera."""

    def __init__(self, seed, grain, noisy=False):
        enable_compilation_cache()
        self.spec, photo = race.tracks.load(TRACK)
        env = make(EnvConfig(
            track=TrackConfig(track=self.spec),
            vehicle=VehicleConfig(maximum_target_speed=10.0, spawn_xy_noise=0.0, spawn_yaw_noise=0.0),
            action=ActionConfig(mode="physical"), episode=EpisodeConfig(duration_seconds=3600.0)))
        self.world = MultiCarWorld([env])
        self.world.reset()
        self.camera = race.noisy_camera(
            env, race.with_grain(photo) if grain else photo, seed,
            *((race.NOISY if noisy else race.USUAL)[k] for k in ("depth", "image")))
        # The camera as seen from the chassis centre, on the ground below it.
        self.mount = self.camera.to_scanner(LidarConfig())
        self.mount[:3, 3] = self.camera.model.cam_pos[self.camera.id]
        self.code = 0

    def qpos(self):
        return np.asarray(jax.device_get(self.world.states[0].data.qpos), float)

    def truth(self):
        """The chassis centre's true x, y, heading, and speed. For scoring only."""
        data = self.world.states[0].data
        (x, y, _, w, i, j, k), v = np.asarray(data.qpos, float)[:7], np.asarray(data.qvel, float)
        return np.array((x, y, np.arctan2(2 * (w * k + i * j), 1 - 2 * (j * j + k * k)))), float(
            np.linalg.norm(v[:2]))

    def step(self, action):
        result = self.world.step([np.asarray(action, np.float32)])[0]
        self.code = int(result.info.termination_code) if bool(result.done) else 0
        self.offroad = float(result.info.offroad_fraction)
        return not self.code

    def flat(self, pose):
        """A camera pose in the SLAM's world as the chassis centre's x, y, heading."""
        moved = self.mount @ pose @ np.linalg.inv(self.mount)
        return np.array((moved[0, 3], moved[1, 3], np.arctan2(moved[1, 0], moved[0, 0])))


# --- part 1 ---------------------------------------------------------------------------


def draw_map(folder, args):
    sim = Simulator(args.seed, args.grain, args.noisy)
    vehicle = VehicleConfig()
    rear = sim.mount.copy()
    rear[0, 3] += vehicle.wheelbase / 2
    driver = RoadDriver(sim.camera.K, rear, vehicle.wheelbase, vehicle.steering_limit,
                        top_speed=args.map_speed)
    slam, frames, views, began, stopping = TrackMapper(sim.camera.K), [], [], time.time(), False
    for n in range(20000):
        qpos, (truth, speed) = sim.qpos(), sim.truth()
        rgb, depth = sim.camera.capture(qpos)
        steer, command = driver.drive(rgb, depth)
        loops, before = len(slam.loops), slam.pose if slam.keyframes else None
        pose = slam.process(rgb, depth)
        if before is not None and len(slam.loops) == loops:
            slam.motion = np.linalg.inv(before) @ pose
        if len(slam.keyframes) > len(views):
            views.append(view(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), depth, np.asarray(sim.camera.K)))
        stopping = stopping or len(slam.loops) >= PLACES
        edges = np.concatenate((driver.left, driver.right)) - (vehicle.wheelbase / 2, 0)
        frames.append(dict(
            qpos=qpos, truth=truth, speed=speed, estimate=sim.flat(pose), keyframe=len(slam.keyframes) - 1,
            relative=slam.relative.copy(), loops=len(slam.loops), pixels=slam.pixels.copy(),
            depths=slam.points[:, 2].copy(), left=driver.left_pixels, right=driver.right_pixels,
            edges=edges, found=driver.road_found))
        if not all(sim.step((steer, 0.0 if stopping else command)) for _ in range(EVERY)):
            raise SystemExit(f"part 1: off the road, code {sim.code}, after {slam.driven:.0f} m")
        if stopping and speed < 0.02:
            break
        if n % 500 == 0:
            print(f"  {n * EVERY * DT:.0f} s, {slam.driven:.0f} m, {len(views)} views", flush=True)
    else:
        raise SystemExit("part 1: the start was never recognized")
    np.save(folder / "mount.npy", sim.mount)
    print(f"part 1: {slam.driven:.0f} m in {len(frames) * EVERY * DT:.0f} s, {len(views)} views, places "
          f"recognized {slam.loops}, lost {slam.lost_frames} images, wall {time.time() - began:.0f} s")
    with open(folder / "map.pkl", "wb") as file:
        pickle.dump(dict(
            frames=frames, views=views, poses=np.array([k.pose for k in slam.keyframes]),
            loops=slam.loops, end=slam.pose, grain=args.grain, seed=args.seed,
            clouds=[(k.cloud[::9], k.colors[::9]) for k in slam.keyframes],
            car=jax.device_get(sim.world.states[0])), file)


def load_map(folder):
    with open(folder / "map.pkl", "rb") as file:
        return pickle.load(file)


# --- part 2 ---------------------------------------------------------------------------


def _edge(at, width, count):
    """Distance to one edge at each point of the middle; NaN where no clear line of points shows."""
    result = np.full(count, np.nan)
    order = np.argsort(at, kind="stable")
    at, width = at[order], width[order]
    low, high = np.searchsorted(at, np.arange(count) - 3), np.searchsorted(at, np.arange(count) + 4)
    for k in range(count):
        near = width[low[k]:high[k]]
        if len(near) < 25:
            continue
        votes, bins = np.histogram(near, np.arange(0.3, 1.7, 0.1))
        best = votes.argmax()
        line = near[(near > bins[best] - 0.05) & (near < bins[best + 1] + 0.05)]
        if len(line) >= 25:  # a few stray points are not an edge
            result[k] = np.median(line)
    return result


def track_from_map(saved, flat):
    """The road in the map: its middle every 10 cm, and the distance to its right and left edge."""
    path = np.array([flat(saved["poses"][f["keyframe"]] @ f["relative"]) for f in saved["frames"]])
    keyframe = np.array([f["keyframe"] for f in saved["frames"]])
    first, last = saved["loops"][0]  # two views of one place: exactly one lap apart
    a, b = np.searchsorted(keyframe, first), np.searchsorted(keyframe, last)
    lap = path[a:b, :2]
    b = a + 1000 + np.linalg.norm(lap[1000:] - lap[0], axis=1).argmin()  # where the lap closes
    lap = path[a:b, :2]
    along = np.r_[0, np.linalg.norm(np.diff(np.vstack((lap, lap[:1])), axis=0), axis=1).cumsum()]
    count = round(along[-1] / 0.1)
    s = np.arange(count) * along[-1] / count
    keep = np.r_[True, np.diff(along[:-1]) > 1e-4]
    middle = np.column_stack([np.interp(s, along[:-1][keep], lap[keep, k], period=along[-1]) for k in (0, 1)])
    middle = gaussian_filter1d(middle, 3, axis=0, mode="wrap")

    spots = []
    for pose, frame in zip(path, saved["frames"], strict=True):
        near = frame["edges"][np.hypot(*frame["edges"].T) < 2.5]
        c, d = np.cos(pose[2]), np.sin(pose[2])
        spots.append(near @ np.array(((c, d), (-d, c))) + pose[:2])
    spots = np.concatenate(spots)
    for _ in range(2):  # the second time from the measured middle
        ahead = np.roll(middle, -2, axis=0) - np.roll(middle, 2, axis=0)
        ahead /= np.linalg.norm(ahead, axis=1)[:, None]
        left = np.column_stack((-ahead[:, 1], ahead[:, 0]))
        distance, at = cKDTree(middle).query(spots, workers=4)
        side = ((spots - middle[at]) * left[at]).sum(1)
        seen = [_edge(at[use], np.abs(side[use]), count) for use in (
            (sign * side > 0.3) & (distance < 1.6) for sign in (1, -1))]
        # In a tight bend the inner kerb passes beside the car, out of the camera's view. There
        # the road is taken to be as wide as where both edges show, before and after the bend.
        both = np.flatnonzero(~np.isnan(seen[0] + seen[1]))
        across = np.interp(np.arange(count), both, (seen[0] + seen[1])[both], period=count)
        widths = [np.where(np.isnan(one), across - other, one)
                  for one, other in (seen, seen[::-1])]
        for k in (0, 1):  # neither edge in view: carry on from the neighbours
            known = np.flatnonzero(~np.isnan(widths[k]))
            widths[k] = gaussian_filter1d(np.interp(
                np.arange(count), known, widths[k][known], period=count), 4, mode="wrap")
        shift = gaussian_filter1d((widths[0] - widths[1]) / 2, 5, mode="wrap")
        moved, middle = shift, middle + left * shift[:, None]
    return middle, widths[1] + moved, widths[0] - moved


def plan_line(folder, args):
    saved, began = load_map(folder), time.time()
    sim_mount = Mount(folder)
    middle, right, left = track_from_map(saved, sim_mount.flat)
    np.savetxt(folder / "track.csv", np.column_stack((middle, right, left)), "%.5f", ",",
               header="x_m,y_m,w_tr_right_m,w_tr_left_m")
    length = np.linalg.norm(np.diff(np.vstack((middle, middle[:1])), axis=0), axis=1).sum()
    print(f"part 2: road {length:.1f} m, {np.mean(left + right):.2f} m wide "
          f"({np.min(left + right):.2f} to {np.max(left + right):.2f})", flush=True)
    optimizer = HERE.parent / "Race Line Optimizer"
    name = f"vision_race_{folder.name}"
    (optimizer / "output" / name).mkdir(parents=True, exist_ok=True)
    (optimizer / "output" / name / "track.csv").write_bytes((folder / "track.csv").read_bytes())
    subprocess.run(["uv", "run", str(optimizer / "optimize.py"), "--track", name, "--margin",
                    str(args.margin), "--step", "0.4", "--only", "mincurv", "--output", str(folder)],
                   check=True)
    print(f"part 2 took {time.time() - began:.0f} s", flush=True)


class Mount:
    """Turns camera poses into car poses without starting the simulator."""

    def __init__(self, folder):
        self.mount = np.load(folder / "mount.npy")

    flat = Simulator.flat


# --- part 3 ---------------------------------------------------------------------------


class Score:
    """Turns a position in the map into the real place it stands for.

    The map as a whole is slightly bent, which does no harm: the race line is bent the same way.
    So an estimate is judged by its place next to the mapping lap's path, whose true position the
    simulator knows.
    """

    def __init__(self, saved, flat):
        self.mapped = np.array([flat(saved["poses"][f["keyframe"]] @ f["relative"]) for f in saved["frames"]])
        self.true = np.array([f["truth"] for f in saved["frames"]])
        self.tree = cKDTree(self.mapped[:, :2])

    def real(self, estimate):
        _, near = self.tree.query(estimate[:2], k=12)
        turn = np.abs(np.angle(np.exp(1j * (self.mapped[near, 2] - estimate[2]))))
        near = near[turn < 1.2][0] if (turn < 1.2).any() else near[0]
        return compose(self.true[near], race.relative(self.mapped[near], estimate))


def race_line(folder, args):
    saved = load_map(folder)
    sim = Simulator(args.seed + 100, saved["grain"], args.noisy)
    car = jax.tree.map(jax.numpy.asarray, saved["car"])
    sim.world.states[0] = car  # carry on from where part 1 stopped
    sim.world._write_car(0, car)
    changed = {k: float(v) for k, v in (item.split("=") for item in args.set)}
    limits = Limits(**{k: v for k, v in changed.items() if k in Limits.__dataclass_fields__})
    config = DriverConfig(**{k: v for k, v in changed.items() if k in DriverConfig.__dataclass_fields__})
    line = RaceLine(np.loadtxt(folder / "race_line.csv", delimiter=",")[:, 1:3], limits)
    print(f"part 3: line {line.length:.1f} m, planned lap {line.lap_time:.2f} s, "
          f"{line.speed.min():.1f} to {line.speed.max():.1f} m/s", flush=True)
    driver, score = Driver(line, config), Score(saved, sim.flat)
    lap = slice(*saved["loops"][0])  # each place once, so that the last view leads to the first
    locator = MapLocator(sim.camera.K, saved["poses"][lap], saved["views"][lap], saved["end"])
    first = np.asarray(sim.spec.reference_line.points)[:2, :2]  # the start-finish line
    start = np.r_[first[0], np.arctan2(*(first[1] - first[0])[::-1])]
    frames, crossed, began = [], [], time.time()
    ahead_before, step, log = None, 0, []
    while step * DT < 40 + args.laps * 80:
        truth, true_speed = sim.truth()
        ahead, side, _ = race.relative(start, truth)
        if ahead_before is not None and ahead_before < 0 <= ahead and abs(ahead) < 1 and abs(side) < 1.5:
            crossed.append(step * DT - DT * ahead / (ahead - ahead_before))
            print(f"  crossed the line at {crossed[-1]:.2f} s", flush=True)
            if len(crossed) > args.laps:
                break
        ahead_before = ahead
        if step % EVERY == 0:
            qpos = sim.qpos()
            rgb, _ = sim.camera.capture(qpos)
            clock = time.perf_counter()
            lost = locator.lost
            estimate = sim.flat(locator.process(rgb))
            motion = sim.flat(locator.motion)
            frames.append(dict(
                qpos=qpos, truth=truth, speed=true_speed, estimate=estimate, real=score.real(estimate),
                near=locator.near, pixels=locator.found.copy(), lost=locator.lost > lost, time=step * DT,
                seconds=time.perf_counter() - clock))
        else:
            estimate = compose(estimate, motion / EVERY)
        action = driver.drive(estimate, float(np.linalg.norm(motion[:2])) / (EVERY * DT))
        log.append((driver.off, action[0], action[1], line.speed[driver.at]))
        alive = sim.step(action)
        frames[-1]["offroad"] = max(frames[-1].get("offroad", 0), sim.offroad)
        step += 1
        if not alive:
            break
    error = np.array([np.linalg.norm(f["real"][:2] - f["truth"][:2]) for f in frames])
    laps = np.diff(crossed)
    print(f"part 3 seed {args.seed}: {'finished' if len(laps) >= args.laps else f'STOPPED, code {sim.code}'}, laps {np.round(laps, 2)}, "
          f"top {max(f['speed'] for f in frames):.1f} m/s, position error mean {error.mean():.3f} "
          f"max {error.max():.3f} m, lost {locator.lost} of {len(frames)}, off the line mean "
          f"{np.abs(log)[:, 0].mean():.3f} max {np.abs(log)[:, 0].max():.3f} m, any wheel off the road in "
          f"{np.mean([f['offroad'] > 0 for f in frames]):.1%} of images, "
          f"{1000 * np.mean([f['seconds'] for f in frames]):.0f} ms an image, wall {time.time() - began:.0f} s")
    if sim.code or len(laps) < args.laps:
        for f, e in list(zip(frames, error, strict=True))[-60::4]:
            print("  %.2f s speed %.1f error %.2f corners %d view %d true %s" % (
                f["time"], f["speed"], e, len(f["pixels"]), f["near"], np.round(f["truth"], 1)))
    with open(folder / f"race{args.name}_s{args.seed}.pkl", "wb") as file:
        pickle.dump(dict(frames=frames, log=np.array(log), crossed=crossed, laps=laps,
                         line=line.xy, code=sim.code, seed=args.seed), file)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--part", type=int, choices=(1, 2, 3))
    parser.add_argument("--laps", type=int, default=3, help="racing laps, after a run-up")
    parser.add_argument("--map-speed", type=float, default=3.0, help="m/s in part 1")
    parser.add_argument("--margin", type=float, default=0.25, help="metres from tyre to road edge")
    parser.add_argument("--plain", dest="grain", action="store_false",
                        help="the simulator's own flat grey asphalt, without the added texture")
    parser.add_argument("--seed", type=int, default=1, help="which camera noise")
    parser.add_argument("--noisy", action="store_true",
                        help="a grainy image and twice the depth noise (FastLaps' NOISY)")
    parser.add_argument("--set", nargs="*", default=[], metavar="NAME=VALUE")
    parser.add_argument("--name", default="")
    parser.add_argument("--output", type=Path, default=HERE / "output" / "run1")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.part in (None, 1):
        draw_map(args.output, args)
    if args.part in (None, 2):
        plan_line(args.output, args)
    if args.part in (None, 3):
        race_line(args.output, args)


if __name__ == "__main__":
    main()
