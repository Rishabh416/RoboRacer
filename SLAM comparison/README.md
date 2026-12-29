# SLAM comparison

Lidar only, vision + lidar and vision only SLAM on five new tracks of duct pipes on a wooden floor. Each track is
meant to trip up a lidar SLAM.

## Results

A car steers only by its own SLAM and tries to finish 3 laps at up to 3 m/s. Ten runs each, with new noise every time.

| Track | What should fool the lidar | Lidar only | Vision + lidar | Vision only | Original lidar SLAM |
|---|---|---|---|---|---|
| Long hall | two bare 33 m straights look the same all along | 0 of 10 | 0 of 10 | 0 of 10 | 0 of 10 |
| Big ring | 270 degrees of one constant radius | 0 | 10 | 10 | 2 |
| Copycat switchbacks | equal lanes side by side | 4 | 10 | 8 | 10 |
| Snake | the same S bend again and again | 10 | 10 | 9 | 10 |
| Four-leaf clover | four equal leaves of constant radius | 0 | 7 | 7 | 0 |
| **Total** | | **14 of 50** | **37 of 50** | **34 of 50** | **22 of 50** |

"Lidar only" is `LidarSLAM` told that the lidar has 1 cm of noise. That was the best of seven versions on the older
tracks. "Original" is `LidarSLAM` as written, and it did better on two of these new tracks.

Average position error when all three SLAMs get the same drive (steered by the true position, so nothing crashes).
This is the middle one of five drives:

| Track | Lidar only | Vision + lidar | Vision only |
|---|---|---|---|
| Long hall | 18 m | 0.45 m | 0.79 m |
| Big ring | 6.12 m | 0.06 m | 0.12 m |
| Copycat switchbacks | 0.21 m | 0.02 m | 0.19 m |
| Snake | 0.07 m | 0.07 m | 0.19 m |
| Four-leaf clover | 2.02 m | 0.14 m | 0.20 m |

The start position matters. These runs start in each track's tightest bend instead of at the
usual start line, 5 runs each:

| Track | Lidar only | Vision + lidar | Vision only |
|---|---|---|---|
| Long hall | 0 of 5 | 0 of 5 | 0 of 5 |
| Big ring | 5 | 5 | 5 |
| Copycat switchbacks | 0 | 5 | 2 |
| Snake | 4 | 5 | 5 |
| Four-leaf clover | 1 | 5 | 4 |
| **Total** | **10 of 25** | **20 of 25** | **16 of 25** |

Harder and easier lidars, 3 runs each, finished runs summed over the five tracks:

| Lidar | Lidar only | Vision + lidar |
|---|---|---|
| 3 cm noise, the data sheet's upper limit | 0 of 15 | 1 of 15 |
| 30 m range instead of 10 m | 6 of 15 | 14 of 15 |

With 30 m of range, vision + lidar also finishes the long hall (3 of 3).

Every run is in `output/results.csv`, and the chart is `output/results.png`.

## Sensor noise

Modelled on a Hokuyo UST-10LX lidar and a RealSense D435 camera. The values are in `sensors.py`.

| | Value | Where it comes from |
|---|---|---|
| Lidar noise | 1 cm per beam | [Data sheet](https://www.hokuyo-aut.jp/search/single.php?serial=167): under 3 cm. A [lab test](https://www.mdpi.com/2304-6732/5/2/12) of its sister, the UST-20LX: about 0.5 cm |
| Lidar range | 10 m | Data sheet |
| Depth noise | 1.5 cm at 2 m, 6 cm at 4 m | Stereo formula in [Intel's calibration paper](https://intelrealsense.com/download/9277), with 0.08 pixels of matching error |
| Colour noise | 2 to 4 grey levels of 255 | My estimate; I found no published figure |
| Motion blur | 8 ms exposure | My estimate |

## Limits

- The lidar has no fixed offset, and all beams are measured at the same moment. A real one sweeps for 25 ms.
- The simulator waits for the SLAM, so a slow SLAM is not punished.
- No car uses its wheel speed. A real car could, and it would help most in the long hall.
- The simulator's walls are made of 4 cm cells.
- The videos show one typical run per track, and the three cars drove separately.

## Run it

From the `RoboRacer3D` folder:

    uv run --project roboracer_sim python "SLAM comparison/layouts.py"         # make the tracks
    uv run "SLAM comparison/race.py" snake lidar --seed 1                      # one run
    uv run --no-project python "SLAM comparison/run_all.py"                    # all runs, skips finished ones
    uv run --project roboracer_sim --with matplotlib python "SLAM comparison/report.py"   # table and chart
    uv run "SLAM comparison/video.py" snake --seed 1                           # one video

`tracks/` has the five tracks as `.obj` with pictures. `output/videos/` has the videos, and `output/videos/small/`
has compressed copies of the three largest.
