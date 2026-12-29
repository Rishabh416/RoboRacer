"""One row per track and noise level, from the recorded runs.

    uv run --project roboracer_sim python FastLaps/summary.py [folder of runs]
"""

import sys
import tomllib
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "RaceTest"), str(HERE.parent / "Race Line Optimizer")]

import track as tracks  # noqa: E402
from drive import corner_room  # noqa: E402

folder = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "output" / "runs"
groups = defaultdict(list)
for path in sorted(folder.glob("*_slam_s*.npz")):
    run = np.load(path)
    track = str(run["track"]) if "track" in run else "race_track"
    groups[track, path.stem.rsplit("_s", 1)[0].removeprefix(f"{track}_")].append(run)

print("track         run                          finished  lap s   position error cm  wall cm  crashes on lap")
for (track, name), runs in groups.items():
    bundle = tracks.BUNDLES / track
    bounds = tomllib.loads((bundle / "manifest.toml").read_text())["bounds"]
    heights, low = np.load(bundle / "heightfield.npy"), np.array((bounds["x"][0], bounds["y"][0]))
    good = [r for r in runs if not r["code"]]
    laps, error, room = [], [], []
    for r in good:  # from fast lap 2 on, as the first includes moving over to the line
        laps += list(r["lap_times"][2:])
        after = slice(round(r["lap_times"][0] / float(r["dt"])), None)
        error.append(np.linalg.norm((r["truth"] - r["estimate"])[after, :2], axis=1) * 100)
        chassis = r["truth"][after].copy()
        chassis[:, :2] = r["qpos"][after, :2]
        room.append(corner_room(chassis, heights, low) * 100)
    crashed = sorted(len(r["lap_times"]) + 1 for r in runs if r["code"])  # 1 is the mapping lap
    numbers = (f"{np.mean(laps):6.2f}  mean {np.mean(np.concatenate(error)):4.1f} max "
               f"{max(e.max() for e in error):5.1f}  {min(room):5.0f}   " if good else " " * 38)
    print(f"{track:13} {name:28} {len(good):3} of {len(runs):2} {numbers} {crashed or ''}")
