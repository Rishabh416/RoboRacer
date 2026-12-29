# VisionRace

Races the simulator's Red Bull Ring (1:10, 432 m) with only a colour and depth camera, in three parts.
The true position is used for scoring only.

```powershell
uv run VisionRace/run.py                  # all three parts, about 7 minutes
uv run VisionRace/run.py --part 3 --noisy # race again on the saved map, with a noisy camera
uv run VisionRace/video.py                # video of the three parts
```

1. **Map** (`road.py`, `mapping.py`): drive down the middle of the road the camera sees, at up to
   3 m/s, while vision SLAM draws the map. When it recognizes the start, the lap closes and the
   drift is spread out. The car stops.
2. **Plan**: the road's edges seen on that lap, placed in the map, go to `Race Line Optimizer`.
3. **Race** (`locate.py`): follow the line with FastLaps' driver. Each image is compared with the
   nearest view stored in the map, so errors do not add up.

## Results (24 December 2026)

| Run | Mapping lap | Racing laps | Lap | Position error (mean, max) |
| --- | --- | --- | --- | --- |
| run1 | closed | 5 of 5 | 48.7 to 48.8 s | 0.5 cm, 3 cm |
| run2, all parts again | closed | 5 of 5 | 48.7 to 48.8 s | 0.5 cm, 5 cm |
| run1's map, noisy camera, 2 races | | 3 of 3, both | 48.7 to 48.8 s | 0.5 cm, 3 cm |
| run3, all parts with a noisy camera | closed | 3 of 3 | 48.7 s | 0.4 cm, 5 cm |

No wheel left the road in the races. The driver steering by the true position on a line made from
the true track took 48.4 s.

The position error is measured against the mapping lap: the map as a whole is bent by up to 3 m,
which does no harm because the race line is bent with it.

## Limits

- `run.py` gives the asphalt a texture. On the simulator's flat grey asphalt the centerline driver
  works too, but SLAM did not recognize the start, so there was no closed map (`--plain`).
- No motion blur, changing light or other cars. The images are the same on every lap unless
  `--noisy` is given, so other seeds alone repeat the same race.
- In tight bends the inner kerb is out of view. There the road is taken to be as wide as before
  and after the bend.
- The car must start on the road with both edges in view.
