# LidarSLAM

Lidar SLAM for RoboRacer Sim: it works out where the car is, and maps the track, from
the car's 2-D laser scanner alone.

```powershell
uv run LidarSLAM/demo.py
```

Run it from the `RoboRacer3D` folder. It drives a little over one lap of the track in
`CustomMaps` and writes to `LidarSLAM/output`:

| File | What it is |
| --- | --- |
| `map.png` | the finished map with the estimated and true paths |
| `map.pgm` + `map.yaml` | the same map in the format ROS `map_server` loads |
| `slam_demo.mp4` | the simulator on the left, the live scan and growing map on the right |

| Option | Use |
| --- | --- |
| `--track NAME` | another simulator track; it needs walls, or the lidar sees nothing |
| `--speed 3` / `--laps 1.15` | top speed in m/s / how far to drive |
| `--no-loop` | turn loop closure off, to see the drift it removes |
| `--no-video` | only make the map |
| `--output FOLDER` | save somewhere else |

## Reading the video

- **Blue**: walls. **Grey**: floor the beams passed over. **Dark**: not seen.
- **Green line**: the path SLAM estimates. **White line**: the true path.
- **Yellow**: loop closures, where SLAM recognised a place and corrected its drift.
- **error**: distance between the estimated and true position right now.

## How it works (`slam.py`)

1. **Track**: slide and turn each scan until it lies on the walls of the last few
   keyframes (point-to-line ICP), starting from the car's last motion.
2. **Keyframe**: every 0.5 m or 15 degrees, save the scan.
3. **Loop closure**: match the scan against an old part of the map when passing it again,
   then spread the correction over the whole path (pose graph).
4. **Map**: a 5 cm grid. A cell is a wall if beams often stopped there, and floor if they
   passed through.

```python
from slam import LidarSLAM, OccupancyMap

slam = LidarSLAM(angles)       # beam angles in radians, 0 = forward, positive = left
grid = OccupancyMap(slam)
pose = slam.process(ranges)    # one scan in metres -> (x, y, heading)
grid.update(); grid.save(path) # path without an extension
```

Poses are relative to the first scan, in metres and radians (x forward, y left).

`track.py` loads the walls from `CustomMaps/duct_track.obj` and the driving line from
`CustomMaps/generate_map.py`, so a new layout is used on the next run.

## Results

The duct track (38 m lap, long straight and hairpin) at up to 3 m/s, 1.15 laps:

| Run | Distance | Scans lost | Final error | Path error (RMS) | Map walls off by (median) |
| --- | --- | --- | --- | --- | --- |
| loop closure on | 44 m | 0 of 509 | 0.03 m | 0.01 m | 0.02 m |
| `--no-loop` | 44 m | 0 of 509 | 0.12 m | 0.05 m | 0.03 m |

A scan takes about 9 ms. Each loop closure also redraws the map, which takes about 1 s,
so a real car should do that step in the background.

## Limits

- The true pose steers the car and scores the SLAM; it is never a SLAM input.
- The scans are the simulator's: flat, taken in an instant, with 1 cm of noise. A real
  scanner sweeps while the car moves, which bends scans at speed.
- A long bare corridor with neither end in view gives nothing to measure forward motion
  by. There it assumes the car kept its speed.
- With 3 cm of extra noise the path error (RMS) on this track grows to about 0.2 m.
- After losing tracking it continues on its last motion, and only a loop closure can
  correct the error.
