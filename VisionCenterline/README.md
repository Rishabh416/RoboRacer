# VisionCenterline

Drives the car down the middle of a wooden-floor track using its camera only: no map, no
SLAM, no stored centerline and no position.

```powershell
uv run VisionCenterline/demo.py
```

Run it from the `RoboRacer3D` folder. It drives one lap of `duct_track` and writes
`VisionCenterline/output/duct_track.mp4`: the simulator on the left, the camera with the
detected floor at top right, and the measured road from above at bottom right.

| Option | Use |
| --- | --- |
| `--track NAME` | another track (default `duct_track`) |
| `--speed 2` / `--laps 1` | top speed in m/s / how far to drive |
| `--max-seconds 300` | stop after this much simulated time |

## How it works (`centerline.py`)

1. **Floor**: learn the wood's colour from the patch just ahead of the car, then keep the
   matching pixels connected to it. Lightness is ignored, so light planks, dark planks and
   seams all count as floor. Pixels more than 5 cm above the ground (from the depth image)
   are dropped, because the simulator paints the lower sides of the ducts wood-coloured.
2. **Edges**: go up the image column by column to where the floor ends. The widest gap
   between those ends is the way ahead, and separates the left barrier from the right one.
3. **Center**: use the depth image to place the edges in metres, then move each edge point
   half a road width inward. This also works in a hairpin, where the outer barrier fills
   the view. Once the road width is known, one visible edge is enough.
4. **Drive**: pure pursuit along those points, slower for bends. With no road in view it
   brakes to a stop.

```python
from centerline import CenterlineDriver

driver = CenterlineDriver(K, camera_to_car, wheelbase=0.325, steering_limit=0.4189)
steering, speed = driver.drive(rgb, depth)  # uint8 RGB, depth in metres -> rad, m/s
```

It needs the camera's lens matrix `K` and where the camera is mounted on the car.

## Results

| Run on `duct_track` | Distance | Average off center | Worst off center | Floor lost |
| --- | --- | --- | --- | --- |
| up to 2 m/s | 36 m (1 lap) | 0.09 m | 0.24 m | never (0 of 481 images) |
| up to 3 m/s | 72 m (2 laps) | 0.11 m | 0.25 m | never (0 of 692 images) |
| old asphalt version, up to 2 m/s | 36 m (1 lap) | 0.10 m | 0.24 m | 52 of 545 images |

No wheel left the track in any run. The floor is 1.7 m wide between the ducts.

The off-center distances for `duct_track` are measured from the middle of the shape in
`CustomMaps/generate_map.py`. The car starts about 0.24 m off center, because the
simulator's own reference line, where it spawns, is not in the middle of this track. The
demo prints its own estimate from the map's 8 cm cells, so its numbers differ slightly.

## Limits

- The car must start on the floor, facing along the track, with both barriers in view.
- It needs flat ground and barriers that are not wood-coloured above 5 cm. The banked
  asphalt of Bristol is no longer what it is tuned for: it still finishes the lap, but
  0.28 m off center on average. The earlier asphalt version is in `asphalt_backup/`.
- The images are clean simulator renders without shadows or motion blur, with some noise
  added to the depth. A real camera will need the colour tolerance tuned.
