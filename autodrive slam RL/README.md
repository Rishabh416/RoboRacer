# AutoDRIVE SLAM RL: learned racing limits on the ICRA 2026 and IROS 2026 tracks

The car of the folder `autodrive slam`, with one difference: how hard it corners, speeds up, brakes
and turns its front wheels is no longer five fixed numbers found by trial and error. A policy trained
with reinforcement learning (RL) chooses them anew every 2 m. The car still finds itself with the
vision + lidar SLAM map and follows the same optimal racing line.

| | ICRA, learned | ICRA, hand-tuned | IROS, learned | IROS, hand-tuned |
|---|---|---|---|---|
| Average flying lap | **10.09 s** | 10.94 s | **8.51 s** | 9.13 s |
| Best lap | 9.98 s | 10.93 s | 8.43 s | 9.08 s |
| First lap, from standstill | 11.72 s | 12.03 s | 9.55 s | 9.69 s |
| Races that touched a wall | 0 of 4 | 0 of 3 | 0 of 4 | 0 of 3 |
| Laps | 22 | 18 | 22 | 18 |
| Position error, average / worst | 6 / 19 cm | 6 / 16 cm | 11 / 67 cm | 11 / 54 cm |
| Top speed | 10.6 m/s | 9.5 m/s | 10.2 m/s | 9.8 m/s |

Lap times are the simulator's own. Both cars ran the same program, in turn, on the same laptop.

## Results

- `output/<track>/race.mp4`: laps with the learned limits, with lap time, place on the SLAM map,
  steering, throttle, brake and the limits the policy sets
- `output/limits.png`: the limits it chose round both tracks
- `output/training.png`: how it learned; `training.csv` and `training_2.csv` hold every run
- `output/comparison/`: the logs of the races in the table, besides the two filmed ones
- `output/policy.npz`: the trained policy, one for both tracks

## What is learned, and what is not

| Limit | Hand-tuned | Policy may choose |
|---|---|---|
| Sideways, wide bends (m/s2) | 7.5 | 4.5 to 10.5 |
| Sideways, hairpins tighter than 1.25 m (m/s2) | 5.6 | 3.4 to 7.8 |
| Speeding up (m/s2) | 4.4 | 3.1 to 5.7 |
| Braking (m/s2) | 5.5 | 3.3 to 7.7 |
| Front wheels against the way the car goes (rad) | 0.20 | 0.10 to 0.30 |

- **It sees** the bends of the next 11 m, its speed, how far it is off the line, how hard it is
  cornering and how late its commands arrive. All of that comes from SLAM and the car's own sensors.
  The simulator's true position is only used to measure errors.
- **It does not steer.** The limits go into the same speed planner and driver as before, which keeps
  the car on the racing line.
- **Reward**, for each 2 m: ten times the seconds won against the hand-tuned plan, less for running
  more than 10 cm off the line, and minus 25 for touching a wall (15 in the first round).
- **Method**: TD3, written in numpy (`train.py`). 379 training runs in the two simulators, about 2 h
  15 min in two rounds.
- **75% is used**: `policy.SHARE` takes three quarters of the learned change. In full it was slightly
  faster, but touched a wall in 2 of 6 races.

## What else had to change

Driving closer to the limit showed weak spots in the car's program. These fixes also apply to the
hand-tuned car in the table:

- **Late commands**: on a busy laptop commands arrive up to twice as late. The driver now measures
  this and looks further ahead. Finding the position takes half as long as before.
- **Long straights**: SLAM could be 40 cm out along the IROS straight and only notice at the hairpin.
  The car now tries places up to 80 cm ahead or behind, on straights only.
- **Running wide**: more than 6 cm off the line, the car slows down before it speeds up again.
- **Standing start**: it joins the racing line over 6 m instead of at once.

## Limits of this result

- The policy knows these two tracks. It has not been tried on another one.
- Close heavy programs such as games first. With one running, the simulator at times only takes a
  command every 0.1 s, and the car hit walls.

## Running it

    uv run --frozen python hub.py icra 4567         # opens the simulator; press Connect in its menu once
    uv run --frozen python hub.py iros 4568         # the same for the other track, in another terminal
    uv run --frozen python race.py icra --laps 5    # learned limits; --hand for the hand-tuned ones
    uv run --frozen python film.py icra --laps 3    # races again and makes the video
    uv run --frozen python train.py --minutes 75    # trains from the start, on both simulators
    uv run --frozen python train.py --minutes 60 --noise 0.2 --seed 1 --resume output/training/policy_0144.npz   # the second round
    uv run --frozen python charts.py

Training writes `output/policy_last.npz`; copy it to `output/policy.npz` to race with it. The mapping
and racing line steps are those of `autodrive slam` and its README.
