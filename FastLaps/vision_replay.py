# /// script
# requires-python = ">=3.13"
# dependencies = ["roboracer-sim[training]", "opencv-python-headless", "scipy"]
# [tool.uv]
# override-dependencies = ["uvloop; sys_platform != 'win32'"]
# [tool.uv.sources]
# roboracer-sim = { path = "../roboracer_sim", editable = true }
# ///
"""Run vision SLAM again over a recorded drive and keep its inner workings, for vision_video.py.

    uv run FastLaps/vision_replay.py red_bull_ring_vision_grain_race_slam_s1 --grain

The camera sees exactly what it saw on the drive: same positions, same noise.
"""

import argparse
import pickle
import time
from types import SimpleNamespace

import numpy as np
import race
from localize import VisionOnly

from roboracer_sim import LidarConfig, VehicleConfig

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("run")
parser.add_argument("--grain", action="store_true")
parser.add_argument("--seed", type=int, default=1)
args = parser.parse_args()
folder = race.HERE / "output" / "runs"
run = np.load(folder / f"{args.run}.npz")
spec, photo = race.tracks.load(str(run["track"]))
photo = race.with_grain(photo) if args.grain else photo
env = SimpleNamespace(config=SimpleNamespace(vehicle=VehicleConfig()), track_spec=spec)
camera = race.noisy_camera(env, photo, args.seed, race.USUAL["depth"], race.USUAL["image"])
slam = VisionOnly(camera.K, camera.to_scanner(LidarConfig()))
vision, start = slam.vision, run["truth"][0]
frames, clouds, corrections = [], [], []
began = time.time()
for i in range(0, len(run["qpos"]), race.STEPS_PER_SCAN):
    clock = time.perf_counter()
    images = camera.capture(run["qpos"][i])
    lost, loops, count = vision.lost_frames, len(vision.loops), len(vision.keyframes)
    clock = time.perf_counter()
    estimate = race.compose(start, slam.process(None, *images))
    seconds = time.perf_counter() - clock
    if len(vision.keyframes) > count:
        keyframe = vision.keyframes[-1]
        pick = np.random.default_rng(count).permutation(len(keyframe.cloud))[:200]
        clouds.append((keyframe.cloud[pick], keyframe.colors[pick]))
    if len(vision.loops) > loops:  # every keyframe has moved
        corrections.append((len(frames), vision.loops[-1], np.array([slam._flat(k.pose) for k in vision.keyframes])))
    frames.append(dict(
        step=i, estimate=estimate, pixels=vision.pixels.copy(), points=vision.points[:, 2].copy(),
        lost=vision.lost_frames > lost, loops=len(vision.loops), keyframes=len(vision.keyframes),
        keyframe=vision.keyframes[-1].pose.copy(), seconds=seconds))
    if len(frames) % 500 == 0:
        error = np.linalg.norm(estimate[:2] - run["truth"][i, :2])
        print(f"{i * 0.02:.0f} s, error {error:.2f} m, {len(vision.keyframes)} keyframes, "
              f"{len(vision.loops)} loops, {time.time() - began:.0f} s", flush=True)
error = [np.linalg.norm(f["estimate"][:2] - run["truth"][f["step"], :2]) for f in frames]
print(f"error mean {np.mean(error):.2f} max {max(error):.2f} m, recorded mean "
      f"{np.linalg.norm(run['truth'][:, :2] - run['estimate'][:, :2], axis=1).mean():.2f} m, "
      f"{len(vision.loops)} loops, lost {vision.lost_frames} of {len(frames)}")
with open(folder / f"{args.run}_replay.pkl", "wb") as file:
    pickle.dump(dict(frames=frames, clouds=clouds, corrections=corrections, mount=slam.mount,
                     start=start, grain=args.grain, seed=args.seed), file)
