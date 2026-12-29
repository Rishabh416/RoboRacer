# VisionSLAM

Visual SLAM for RoboRacer Sim: it works out where the car is, and maps the track,
from the car's camera (colour + depth) alone.

```powershell
uv run VisionSLAM/demo.py
```

Run it from the `RoboRacer3D` folder. It drives a little over one lap and writes
`VisionSLAM/output/slam_demo.mp4`: the simulator on the left, the SLAM window on the
right. The first run installs its own libraries, leaving `roboracer_sim` untouched.

| Option | Use |
| --- | --- |
| `--track NAME` | another track (default `bristol_motor_speedway`) |
| `--camera NAME` | `first_person` (default); see Limits for the others |
| `--speed 3` / `--laps 1.15` | top speed in m/s / how far to drive |
| `--no-loop` | turn loop closure off, to see the drift it removes |

## Reading the video

- **Circles on the camera image**: the corners being tracked.
- **Green line**: the path SLAM estimates. **White line**: the true path.
- **Yellow**: loop closures, where SLAM recognised a place and corrected its drift.
- **error**: distance between the estimated and true position right now.

## How it works (`slam.py`)

1. **Track**: follow corners between images with optical flow; solve the camera pose
   from their 3-D positions (PnP + RANSAC).
2. **Keyframe**: every ~0.6 m, or when corners run out, add new corners and map points.
3. **Loop closure**: match ORB features against older keyframes nearby, then spread the
   correction over the whole path (pose graph).

```python
from slam import VisualSLAM

slam = VisualSLAM(K)                  # 3x3 camera matrix
pose = slam.process(rgb, depth)       # uint8 RGB, depth in metres -> 4x4 camera pose
slam.trajectory(); slam.map_points()  # whole path and map, corrected by loop closures
```

Poses are relative to the first camera, in metres (x right, y down, z forward).

## Results

| Track | Distance | Images lost | Final error | Path error (RMS) |
| --- | --- | --- | --- | --- |
| `bristol_motor_speedway`, 3 m/s | 97 m | 0 of 834 | 0.11 m | 0.33 m |
| `rock_garden_v2`, 2 m/s | 71 m | 4 of 968 | 0.07 m | 0.61 m |

Until the first loop closure the error grows by roughly 1-3% of the distance driven.

## Limits

- **The `zed` camera does not work yet**: at 3 m/s on Bristol it drifted by over 20 m and
  never closed the loop. `terrain_depth` is untested.
- The true pose steers the car and scores the SLAM; it is never a SLAM input.
- The demo's camera sees the track's full-resolution photo with added asphalt grain and
  depth noise. The simulator's own asphalt is one flat colour, which leaves visual SLAM
  little to track. Real surfaces, lighting and motion blur will be harder.
- After losing tracking it continues on its last motion, and only a loop closure can
  correct the error.
