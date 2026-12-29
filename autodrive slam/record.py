"""Drive the middle of the track by lidar and record everything: python record.py icra 2 1.5"""

import sys
import time
from pathlib import Path

import numpy as np

import centerline
from client import Car

TOP = 25.0  # m/s per unit of throttle (measured: 0.08 gives 2.0 m/s)


def main(track, laps, speed, out):
    car, rows, middle = Car(track), [], centerline.Middle()
    _, sensors, referee = car.restart()
    first = referee.laps
    turned = 0.0
    began = time.perf_counter()
    while referee.laps < first + laps and time.perf_counter() - began < 55 * laps:
        steering = middle.steer(sensors.ranges, turned)
        before = sensors.received
        _, sensors, referee = car.step(middle.speed(speed) / TOP, steering)
        turned = sensors.gyro[2] * (sensors.received - before)
        rows.append((sensors.received, sensors.ranges.astype(np.float32), sensors.jpeg, sensors.wheels,
                     sensors.gyro, sensors.acceleration, sensors.throttle, sensors.steering,
                     referee.position, referee.quaternion, referee.velocity, referee.lap_time,
                     referee.laps))
        if referee.collisions:
            print("COLLISION at", referee.position.round(2))
            break
    car.restart()
    car.close()
    names = ("time ranges jpeg wheels gyro acceleration throttle steering position quaternion "
             "velocity lap_time laps").split()
    data = {n: list(v) for n, v in zip(names, zip(*rows))}
    data["jpeg_ends"] = np.cumsum([len(j) for j in data["jpeg"]])
    data["jpeg"] = np.frombuffer(b"".join(data["jpeg"]), np.uint8)
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "mapping_laps.npz", **data)
    print(track, len(rows), "messages, laps", referee.laps - first, "last lap", referee.last_lap,
          "rate", round(len(rows) / (rows[-1][0] - rows[0][0]), 1))


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), float(sys.argv[3]), Path(sys.argv[4]))
