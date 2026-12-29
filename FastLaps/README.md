# FastLaps

The car races `race_track` along the optimized race line and knows its position only from
vision + LiDAR SLAM. It gets one fact from outside: where it stands at the start.

```powershell
uv run FastLaps/race.py                  # one mapping lap, then 5 fast laps
uv run FastLaps/race.py --line middle    # the middle of the track instead
uv run FastLaps/race.py --truth          # steer by the true position, to test the driver alone
uv run FastLaps/video.py race_slam_s1    # video of a recorded run
uv run FastLaps/race.py --track fast_track --noisy          # another track, noisier sensors
uv run FastLaps/race.py --track red_bull_ring --vision-only # camera only, no lidar
uv run --project roboracer_sim python FastLaps/summary.py   # one row per track and noise level
```

Run them from the `RoboRacer3D` folder. Results go to `FastLaps/output`. The line is
`Race Line Optimizer/output/race_track/race_line.csv`; only its x and y are used, because the
driver plans its own speeds.

## How it works

- **Top speed** is 10 m/s, the most the simulator's own drive page offers (its default is 5).
  Corners are slower: the plan allows 6.5 m/s² sideways, speeding up and braking. Planning up
  to 7.3 gained at most 0.1 s a lap and let the car slide 20 cm or more off the line.
- **First lap** (26 s): down the middle at up to 5 m/s while the SLAM draws its map. The map
  can be up to 40 cm off until the car comes round and recognizes the start. Then it moves over
  to the race line, still at a careful speed, and races. `--no-mapping-lap` skips this; an
  early version without a mapping lap crashed in 1 of 4 runs.
- **`localize.py`** is RaceTest's vision + LiDAR SLAM, changed to work at speed. The old one was
  2 to 4 m off after the 10 m/s straight, because floorboards and duct ribs repeat and the
  camera mixed them up. The new one looks for each corner only where the car's motion can have
  put it, and does not let the half circle, where every scan looks alike, turn its position.
- **`driver.py`** plans the speeds and steers.

## Results

5 fast laps per run, each run with different sensor noise, 24 December 2026. The line was the
optimizer's minimum curvature line planned for 10 m/s (65.6 m).

| Car | Finished | Lap | Average position error | Worst |
| --- | --- | --- | --- | --- |
| Race line, vision + LiDAR SLAM | 30 of 30 | 14.71 s | 2 cm | 11 cm |
| Race line, steered by the true position | 1 of 1 | 14.65 s | | |
| Middle of the track, vision + LiDAR SLAM | 3 of 3 | 17.75 s | 2 cm | 9 cm |

- The lap time is the average of fast laps 2 to 5. The first fast lap takes 15.5 s on the race
  line, because it starts at 5 m/s and includes moving over to the line.
- Top speed reached: 9.8 m/s. RaceTest's car took 37.8 s a lap at up to 3 m/s.
- The closest a tyre came to a wall was about 6 cm (the walls are known to 4 cm).
- Laps are timed by when the car truly passes its start position. The simulator's own progress
  count runs slow for a car that cuts across the track.

## Other tracks and stronger noise

`fast_track` (long straights) and `twisty_track` (constant bends), 24 December 2026. "Usual" is
1 cm of lidar noise and depth noise of 1 cm at 2 m. `--noisy` is 3 cm of lidar noise, twice the
depth noise and a grainy colour image. The simulator itself only has a setting for lidar noise
(`--lidar-noise` in its own scripts); the camera noise is added here.

| Track | Noise | Finished | Lap |
| --- | --- | --- | --- |
| fast_track | usual | 10 of 10 | 12.33 s |
| fast_track | noisy | 0 of 10 | |
| twisty_track | usual | 10 of 10 | 9.67 s |
| twisty_track | noisy | 1 of 10 | 9.75 s |
| race_track | noisy | 0 of 5 | |

- The lidar noise is what breaks it. On the two new tracks, 3 cm of lidar noise alone finished
  0 of 6, 2 cm finished 5 of 6, and the camera noises alone 12 of 12.
- The driver used to move over to the race line at a fixed distance from it, which hit a wall
  on twisty_track (0 of 5, even with the true position). It now drives a path that lies between
  the middle and the race line (`crossing`). race_track still takes 14.71 s (5 of 5).

## Red Bull Ring

The simulator's own 1:10 track, 432 m with hills. `red_bull_ring_walls` is a copy with 30 cm
barriers along both edges, because the original gives the lidar nothing to see. Its race line
was made with `--step 0.4 --margin 0.25`; with 15 cm the car clipped a barrier.

| Car | Result |
| --- | --- |
| True position, race line | 48.4 s a lap |
| Vision + LiDAR SLAM, no walls | 0 of 3, off the track within 25 m |
| Vision + LiDAR SLAM, barriers | 0 of 3, crashed after 180 to 325 m of the first lap |
| `--known-map --no-mapping-lap`, barriers | 4 of 4, one lap each from standstill, 49.7 s |
| `--vision-only`, no walls | 0 of 3, ended after 29 to 35 m |
| `--vision-only --grain`, no walls | 0 of 3, ended after 41 to 69 m |

SLAM drifts until it completes a lap, and on 432 m it drifts further than the track is wide.
`--known-map` matches the lidar with the track's known walls instead of drawing a map, and
checks the camera against the speed command. It has not been tested over several laps in its final
form. `--grain` gives the flat grey asphalt a texture.

`vision_replay.py` and `vision_video.py` show the vision SLAM at work (tracked points, map,
position error).

## Limits

- The simulator waits for the SLAM. A step took 17 ms in the middle case with five runs sharing
  the computer, but 1 in 100 took over 50 ms, longer than the 40 ms between scans. A real car
  would have to deal with that delay.
- The camera has no motion blur, which would matter most at these speeds.
- Settings were chosen on this track, partly on the same noise seeds. Seeds 21 to 30 were run
  only once, with the final code.
