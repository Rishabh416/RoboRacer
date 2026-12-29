# AutoDRIVE SLAM: racing the ICRA 2026 and IROS 2026 tracks

A car that maps a track with camera and lidar, works out the fastest line, and then races it on its
own. It runs in the official AutoDRIVE RoboRacer race simulators for ICRA 2026 and IROS 2026.

| | ICRA 2026 | IROS 2026 |
|---|---|---|
| Track length (middle) | 57.5 m | 44.4 m |
| Map error, car's path against the true path | 4.8 cm on average | 5.4 cm on average |
| Flying lap in the video (best) | 11.02 s | 9.12 s |
| Planned lap | 10.71 s | 8.89 s |
| Top speed | 9.7 m/s | 9.9 m/s |
| Position error while racing | 6 cm on average, 17 cm at worst | 10 cm on average, 35 cm at worst |
| Laps at the final settings, all without touching a wall | 28 (5 runs) | 30 (6 runs) |

Lap times are the simulator's own.

## Results, in `output/<track>/`

- `race.mp4`: four laps in the simulator, with lap time, place on the SLAM map, steering, throttle
  and brake
- `slam_map.png`: the vision + lidar SLAM map; `map.pgm` and `map.yaml` are the same map for ROS
- `race_line.png`, `race_line.csv`: the racing line and its planned speeds
- `mapping_laps.npz`, `slam_map.npz`, `race.npz`: the recordings behind them

## How it works

1. **Mapping laps** (`record.py`, `centerline.py`): the lidar keeps the car in the middle of the
   track for two laps at 2 m/s.
2. **SLAM** (`slam.py`, `camera.py`, `make_map.py`): our LidarSLAM with two additions. The wheels,
   gyro and accelerometer say how far the car moved between scans. The camera recognizes places from
   pictures taken a lap earlier.
3. **Racing line** (`race_line.py`): `Race Line Optimizer/optimize.py` on the SLAM map, run four
   times, each time starting from the line found before.
4. **Race** (`race.py`): the car finds itself on the map about 50 times a second, looks up the bend
   and the speed on the racing line, and steers. Letting go of the throttle is this car's brake.

The simulator also reports the true position. It is recorded to measure the errors above and was
used to measure the car's tyres and speed (`measure_car.py`), but never to drive.

## What the camera adds

Less than the lidar. Its picture is 192 x 108 pixels, half of it is the car itself, and the floor is
nearly plain, so following points from picture to picture did not work. Recognizing places does: in
bends it is right to about 10 cm, but on the long IROS straight all pictures look alike.

In normal racing the car was just as fast and as exact with the camera switched off. The camera
matters when the car has lost its place: with the position pushed 80 cm along the track again and
again, it cut the average error on IROS from 51 to 41 cm. On ICRA the lidar recovers by itself.

## Running it

    uv run python hub.py icra 4567        # opens the simulator; press Connect in its menu once
    uv run python hub.py iros 4568        # the same for the other track, in another terminal
    uv run python record.py icra 2 2 output/icra
    uv run python make_map.py icra
    uv run python race_line.py icra
    uv run python race.py icra --laps 5   # prints lap times and errors; --no-camera to compare
    uv run python film.py icra --laps 3   # races again and makes the video

Choose High graphics quality in the simulator. At the default the car's camera is almost black for
half a lap. Close the side menus before filming.

The speed limits are in `car.py`: 5.6 m/s2 sideways in hairpins, 7.5 in wider bends, 4.4 speeding up
and 5.5 braking. One step higher (6 and 8), the car slid into a wall on ICRA in its sixth lap.

## Without lidar

`vision_slam.py` maps the recorded laps without lidar, and `vision_film.py` makes a video of it
(`output/icra/vision_slam.mp4`, ICRA only). The walls' upper and lower edges in the picture give their
distance. A place that looks like one from the lap before corrects the path.

| ICRA, finished path against the true one | Average | Worst |
|---|---|---|
| Camera, wheels and gyro | 13 cm | 25 cm |
| Camera only, told the mapping speed of 2 m/s | 3.1 m | 9.5 m |
| Lidar, camera, wheels and gyro (the map used for racing) | 4.8 cm | |

The camera alone is not enough on this car: the floor and walls are so plain that the pictures hardly
show how fast it moves and turns. The settings were chosen on this same recording, so another track may
do worse. The car has not raced on this map.

    uv run python vision_slam.py icra
    uv run python vision_slam.py icra --wheels
    uv run python vision_film.py icra

## Standard visual SLAM, camera only

`visual_slam.py` follows the usual ORB-SLAM steps on the recorded ICRA laps: ORB features, a first map
from two views, tracking, keyframes, triangulation, local bundle adjustment, relocalization, and a new
map when it stays lost. It is written here with OpenCV. It is not the ORB-SLAM3 program, and it does not
close loops between laps. It gets only the pictures and the camera's focal length.

It fails on this car: 7 separate maps in two laps, and the longer ones end 5 to 28 m off. The same program
on made-up pictures with a sharp pattern on walls and floor kept one map over 10 m, 16 to 21 cm off on
average after fitting it to the true path. With a coarse, blurry pattern it lost track once.

    uv run python visual_slam.py icra     # about 5 minutes
    uv run python visual_film.py icra     # output/icra/visual_slam.mp4
