# Race Line Optimizer

Finds the fastest line round a track with TUM's open-source optimizer
([global_racetrajectory_optimization](https://github.com/TUMFTM/global_racetrajectory_optimization)),
and times it in the simulator against the middle of the track.

Run from the `RoboRacer3D` folder:

```powershell
uv run --project roboracer_sim python "Race Line Optimizer/export_track.py"  # walls and middle
uv run "Race Line Optimizer/optimize.py"                                     # lines and speeds
uv run "Race Line Optimizer/drive.py" race_line middle                       # 5 timed laps each
uv run --project roboracer_sim --with matplotlib python "Race Line Optimizer/plot.py"
```

## Results on race_track

Five laps each in the full simulator, up to 10 m/s, with the same driver and limits. Lap times
leave out the first lap, which starts from rest.

| Line | Planned lap | Driven lap | Closest to a wall |
| --- | --- | --- | --- |
| Race line (`mincurv`) | 14.49 s | 14.69 s | 10 cm |
| Track middle | 17.35 s | 17.82 s | 52 cm |

TUM's minimum lap time line (`mintime.csv`) came out level: 14.54 s planned, and 14.74 s in a quicker
simulator loop where the race line took 14.69 s. So the simpler line was kept.

In `RaceTest` the cars followed the middle in about 37.8 s, but that driver was held to 3 m/s and
gentle cornering. Most of the gain over it comes from driving faster; the line itself is worth
about 3.1 s a lap.

![Both lines and their speeds](output/race_track/comparison.png)

Other tracks: add `--track fast_track`, `twisty_track`, `red_bull_ring` or `red_bull_ring_walls`
to `export_track.py` and `optimize.py`. On the 432 m Red Bull Ring use `--step 0.4`, or the solver
takes many minutes.

## The line file

`output/race_track/race_line.csv`: one lap, a point every 5 cm, in driving order. Columns are
distance, x, y, heading (0 = +x, counter-clockwise), curvature (left positive), speed and
acceleration, in metres, seconds and radians. x, y is the car's centre, midway between the
axles. The last row does not repeat the first. `middle.csv` has the same layout.

## How it works

1. **Track.** The middle comes from the script that generated the track, and the distance to
   each wall is measured in the simulator's height map. The importer's own route is not used.
2. **Line.** `mincurv` is TUM's minimum curvature line: the smoothest path that keeps the car's
   tyres 15 cm from the walls (`--margin`). `mintime` is TUM's minimum lap time line, which
   also simulates the car; it takes about 10 minutes, so it only runs with `--only mintime`.
   Whichever plans the faster lap is copied to `race_line.csv`.
3. **Speed.** TUM's speed planner gives every line the fastest speeds within the same limits.
4. **Check.** `drive.py` drives the line in the simulator with the same driver for every line.

## The car's limits

| | Measured (`measure_car.py`) | Planned with |
| --- | --- | --- |
| Top speed | 9.9 m/s | 10 m/s |
| Cornering | 7 to 9.5 m/s² | 6.5 m/s² |
| Accelerating | 7.1 m/s² | 6.5 m/s² |
| Braking | 6 to 10 m/s², less below 1 m/s | 6.5 m/s² |

The top speed is the most the simulator's own drive page offers. `VehicleConfig` stops the car
at 5 m/s unless `maximum_target_speed=10` is set. Planning 7 m/s² or more of cornering did not
make laps faster: the car slides wide of the line.

## Things to know

- **Do not time a race line with the simulator's `unwrapped_progress`.** It counts too little
  distance for a car that cuts across the track, which made laps look 2 to 3 s slower than they
  were. `drive.py` times laps by when the car passes the same place again.
- The car knows its true position here. A car steering by SLAM needs more room: raise `--margin`.
- `tum_optimizer/` is TUM's code (LGPL-3.0, commit a9995e2) with one line changed. In
  `opt_mintime.py`, the front tyres' turning force used the track width where it needs the
  distance from the centre to the front axle. The two are equal for TUM's car, but not for ours.
- TUM's code assumes a full-size car, so `optimize.py` solves the problem ten times larger and
  scales the answer back. Gravity is unchanged and the physics is equivalent.
