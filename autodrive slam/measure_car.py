"""Measure what the car can do, on the IROS track's 18 m straight: python measure_car.py

The results are the limits the racing line is planned with. The true position is used here to
measure the car, never while racing.
"""

import numpy as np

from client import Car


def heading(referee):
    return 2 * np.arctan2(referee.quaternion[2], referee.quaternion[3])


def run(car, command, distance=11.0):
    """Drive down the straight; ``command(speed, travelled, time)`` gives throttle and steering."""
    _, sensors, referee = car.restart()
    start, rows, clock, before = referee.position[:2], [], 0.0, sensors.timer[0]
    for _ in range(900):
        travelled = abs(referee.position[1] - start[1])
        speed = np.hypot(*referee.velocity[:2])
        throttle, steering = command(speed, travelled, clock)
        if steering is None:  # hold the straight
            off = referee.position[0] - start[0]
            turned = (heading(referee) + np.pi / 2 + np.pi) % (2 * np.pi) - np.pi
            steering = np.clip(-0.6 * off - 0.8 * turned, -0.2, 0.2)
        rows.append((clock, travelled, speed, sensors.acceleration[0], sensors.acceleration[1],
                     sensors.gyro[2], throttle, steering, np.mean(sensors.wheels) * 0.0583))
        _, sensors, referee = car.step(throttle, steering)
        clock += max(sensors.timer[0] - before, 0)
        before = sensors.timer[0]
        if travelled > distance + 4 or (travelled > distance and speed < 0.1):
            break
    return np.array(rows), referee.collisions


def main():
    car = Car("iros")
    for throttle in (0.2, 0.5, 1.0):
        for brake in (0.0, -1.0):
            rows, hits = run(car, lambda v, s, t: (throttle if s < 7 else brake, None), 7.5)
            top = rows[:, 2].argmax()
            up = np.polyfit(rows[5:top, 0], rows[5:top, 2], 1)[0]
            down = rows[top + 8:][rows[top + 8:, 2] > 1]
            print(f"throttle {throttle}: speeds up {up:.1f} m/s2 to {rows[top, 2]:.1f} m/s; "
                  f"throttle {brake}: slows {-np.polyfit(down[:, 0], down[:, 2], 1)[0]:.1f} m/s2;"
                  f" touched {hits}", flush=True)
    for speed in (3.0, 5.0, 7.0):
        for steer in (0.1, 0.2, 0.4):
            begin = 6.0
            swing = 0.35 * 5 / speed * min(1, 0.2 / steer)

            def command(v, s, t, state={}):
                if s < begin:
                    state["t"] = t
                    return speed / 25, None
                part = (t - state["t"]) / swing
                if part < 2:
                    return speed / 25, steer if part < 0.5 or 1.5 < part else -steer
                return 0.0, None
            rows, hits = run(car, command, 8.0)
            turning = rows[(np.abs(rows[:, 7]) > 0.9 * steer) & (rows[:, 1] > begin)]
            side = np.abs(turning[:, 5] * turning[:, 2])
            bend = np.abs(turning[:, 5]) / np.maximum(turning[:, 2], 0.5)
            print(f"{speed} m/s, steering {steer}: sideways {np.percentile(side, 90):.1f} m/s2, "
                  f"bend {np.percentile(bend, 90):.2f} 1/m (wheels ask {np.tan(steer) / 0.324:.2f}),"
                  f" touched {hits}", flush=True)
    car.close()


if __name__ == "__main__":
    main()
