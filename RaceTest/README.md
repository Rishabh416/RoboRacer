# RaceTest

A time trial between two ways of knowing where the car is:

- **LiDAR SLAM**: `LidarSLAM` alone.
- **Vision + LiDAR SLAM**: the same LiDAR SLAM, also told by the camera how the car moved
  between scans (`fusion.py`).

Each car drives alone and steers only by its own position estimate. Track, driver, target
line, known start position and sensor noise settings are the same. The simulator's true
position only scores the runs.

```powershell
uv run --project roboracer_sim python CustomMaps/generate_race_map.py  # the track
uv run RaceTest/race.py lidar --seed 1                                 # one run, 5 laps
uv run RaceTest/race.py vision --seed 1
uv run --project roboracer_sim --with matplotlib python RaceTest/compare.py
uv run RaceTest/video.py --seed 4 --laps 3
```

Run them from the `RoboRacer3D` folder. Results go to `RaceTest/output`. After changing the
track, delete `output/tracks/race_track` so it is rebuilt.

## The track

`race_track` has a 73 m lap, 1.7 m wide, on duct_track's floor and ducts: a long bare
straight, a half circle of constant radius, equal switchbacks side by side, and a chicane.

## Results

10 runs per car with different sensor noise, 5 laps each, up to 3 m/s. The errors are
averages over the runs that finished; the worst is the largest in any finished run.

| Car | Finished | Average position error | Worst |
| --- | --- | --- | --- |
| LiDAR SLAM, as it came | 2 of 10 | 0.09 m | 1.17 m |
| LiDAR SLAM, retuned to 3 cm | 6 of 10 | 0.09 m | 1.21 m |
| LiDAR SLAM, retuned to 1 cm | 10 of 10 | 0.14 m | 0.94 m |
| Vision + LiDAR SLAM | 10 of 10 | 0.04 m | 0.35 m |

- Lap times are the same (about 37.8 s), because the driver sets the speed, not the SLAM.
- Most LiDAR crashes start in the half circle: scans look the same all the way round, so the
  estimate can slide along it by metres.
- "Retuned" (`--steady-noise`) makes the LiDAR SLAM trust its guess of steady speed more.
  Those values were picked after seeing this track, which favours the LiDAR car. On duct_track
  they made no clear difference.
- Alone on the computer, a scan takes 2 ms with LiDAR and 5 ms with the camera (medians).

## Limits

- The simulator waits for the SLAM, so slow scans cost nothing here.
- The camera has depth noise but no motion blur or changing light. The scanner has 1 cm of
  noise and no sweep. A real car's camera will do worse than this.
- Wheel odometry, which a real car has, is not used. It would help the LiDAR car on the half
  circle and the straight.
- The cars never race each other, so nothing here tests other cars blocking the sensors.
- The vision noise setting was chosen on duct_track (`fusion.py`), not on this track.
