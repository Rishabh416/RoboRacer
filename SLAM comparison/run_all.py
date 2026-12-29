"""Run the whole comparison, four runs at a time (each needs about 1 GB). Finished runs are kept.

    uv run --no-project python "SLAM comparison/run_all.py"
"""

import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
TRACKS = ("long_hall", "big_ring", "copycat_switchbacks", "snake", "four_leaf_clover")
AT_ONCE = 4
JOBS = [(track, car, seed, {}) for seed in range(1, 11) for track in TRACKS
        for car in ("lidar", "fusion", "vision", "stock", *(("same",) if seed <= 5 else ()))]
# Does the answer hang on the lidar's settings? Its noise at the data sheet's limit, and beams
# that still see at 30 m.
JOBS += [(track, car, seed, extra) for seed in range(1, 4) for track in TRACKS
         for car in ("lidar", "fusion")
         for extra in ({"noise": 0.03}, {"range": 30.0})]
# And does it hang on where the car starts? From a standstill in the tightest bend.
JOBS += [(track, car, seed, {"bend": True}) for seed in range(1, 6) for track in TRACKS
         for car in ("lidar", "fusion", "vision")]
# The first asks laptops to use the NVIDIA card; the second stops small sums from using 24 threads.
ENVIRONMENT = os.environ | {"SHIM_MCCOMPAT": "0x800000001", "OPENBLAS_NUM_THREADS": "1"}


def run(job):
    track, car, seed, extra = job
    name = f"{track}_{car}_s{seed}" + "".join(
        "_bend" if k == "bend" else f"_{k}{v * (1000 if k == 'noise' else 1):g}" for k, v in extra.items())
    if (HERE / "output" / "runs" / f"{name}.npz").exists():
        return
    command = ["uv", "run", str(HERE / "race.py"), track, car, "--seed", str(seed)]
    for k, v in extra.items():
        command += ["--start-in-bend"] if k == "bend" else [f"--lidar-{k}", str(v)]
    done = subprocess.run(command, env=ENVIRONMENT, capture_output=True, text=True)
    lines = (done.stdout if done.returncode == 0 else "FAILED " + name + "\n" + done.stderr[-800:])
    with (HERE / "output" / "log.txt").open("a", encoding="utf-8") as log:
        log.write(lines.strip() + "\n")
    print(lines.strip(), flush=True)


if __name__ == "__main__":
    with ThreadPoolExecutor(AT_ONCE) as pool:
        list(pool.map(run, JOBS))
    sys.exit(0)
