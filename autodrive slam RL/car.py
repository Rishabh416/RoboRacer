"""The AutoDRIVE RoboRacer car: its size, and the limits measured with measure_car.py."""

import numpy as np

from racing import Limits

WHEELBASE = 0.324
LENGTH, WIDTH = 0.50, 0.27
CENTER = 0.162  # metres from the rear axle to the middle of the car, the point kept on the line
LIDAR = 0.2733  # and to the lidar
SPEED_PER_THROTTLE = 25.0  # m/s the wheels turn at full throttle
MARGIN = 0.15  # metres kept between the car's side and the walls

# Measured: speeds up 4.1 to 4.3 m/s2, slows 6.4 to 6.7, turns at 5 to 8 sideways.
LIMITS = Limits(top_speed=20.0, accelerate=4.4, brake=5.5, sideways=7.5, hairpin=5.6)


def body(pose, spacing=0.05):
    """Points round the edge of the car, whose middle is at ``pose``."""
    x = np.linspace(-LENGTH / 2, LENGTH / 2, round(LENGTH / spacing) + 1)
    y = np.linspace(-WIDTH / 2, WIDTH / 2, round(WIDTH / spacing) + 1)
    edge = np.vstack([np.column_stack((x, 0 * x + s * WIDTH / 2)) for s in (-1, 1)]
                     + [np.column_stack((0 * y + s * LENGTH / 2, y)) for s in (-1, 1)])
    c, s = np.cos(pose[2]), np.sin(pose[2])
    return edge @ np.array(((c, s), (-s, c))) + pose[:2]
