# VisionCenterline

Drives the car down the middle of the road using its camera only: no map, no SLAM, no
stored centerline and no position.

```powershell
uv run VisionCenterline/demo.py
```

Run it from the `RoboRacer3D` folder. It drives one lap and writes
`VisionCenterline/output/centerline_demo.mp4`: the simulator on the left, the camera with
the detected asphalt at top right, and the measured road from above at bottom right.

| Option | Use |
| --- | --- |
| `--track NAME` | another track (default `bristol_motor_speedway`) |
| `--speed 2` / `--laps 1` | top speed in m/s / how far to drive |
| `--max-seconds 300` | stop after this much simulated time |

## How it works (`centerline.py`)

1. **Asphalt**: learn the road colour from the patch just ahead of the car, then keep
   the matching pixels connected to it. Brightness is followed quickly, because banking
   and light change it; a different colour (kerb, grass) is never learned.
2. **Edges**: scan the image row by row for the left and right ends of the asphalt.
3. **Center**: use the depth image to place the edges in metres, then fit one curve
   midway between them. Once the road width is known, one visible edge is enough.
4. **Drive**: pure pursuit along that curve, slower for bends. With no road in view it
   brakes to a stop.

```python
from centerline import CenterlineDriver

driver = CenterlineDriver(K, camera_to_car, wheelbase=0.325, steering_limit=0.4189)
steering, speed = driver.drive(rgb, depth)  # uint8 RGB, depth in metres -> rad, m/s
```

It needs the camera's lens matrix `K` and where the camera is mounted on the car.

## Results

| Run | Distance | Average off center | Worst off center | Wheels off track |
| --- | --- | --- | --- | --- |
| Bristol, up to 2 m/s | 85 m (1 lap) | 0.06 m | 0.18 m | never |
| Bristol, up to 3.5 m/s | 85 m (1 lap) | 0.03 m | 0.10 m | never |
| Red Bull Ring, up to 2 m/s | 114 m of 432 m | 0.03 m | 0.13 m | never |

The simulator's true centerline is used only for this scoring. The roads are 1.8 m and
1.65 m wide.

## Limits

- The car must start on the road, facing along it: the first patch it sees is taken to
  be asphalt.
- It needs a colour change at the road's edge. Dirt tracks and grey ground right beside
  grey asphalt are untested and likely to fail.
- The images are clean simulator renders without shadows or motion blur, with some noise
  added to the depth. A real camera will need the colour tolerances tuned.
