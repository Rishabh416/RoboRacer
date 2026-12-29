"""Measure what the simulated car can do on a flat floor with the track's grip (1.0).

    uv run --project roboracer_sim python "Race Line Optimizer/measure_car.py"

Prints top cornering, acceleration and braking. optimize.py's limits are set below these.
"""

import mujoco
import numpy as np

from roboracer_sim import VehicleConfig
from roboracer_sim.model import load_mujoco_model

FLOOR = '<geom name="terrain" type="plane" size="200 200 1" friction="0.225 0.001 0.0001"/>'
DT, TOP = 0.02, 10.0  # s; m/s, the most the simulator's own drive page offers


def car():
    model = load_mujoco_model(terrain_worldbody_xml=FLOOR, spawn_position=(0, 0, 0.055),
                              spawn_yaw=0.0,
                              vehicle_config=VehicleConfig(maximum_target_speed=TOP))
    data = mujoco.MjData(model)
    mujoco.mj_step(model, data, nstep=200)
    return model, data


def drive(model, data, steer, speed, seconds):
    """Hold one command; returns (speed, yaw rate) every 0.02 s."""
    log = []
    for _ in range(round(seconds / DT)):
        data.ctrl[0], data.ctrl[1:] = steer, speed
        mujoco.mj_step(model, data, nstep=round(DT / model.opt.timestep))
        log.append((np.linalg.norm(data.qvel[:2]), data.qvel[5], data.qacc[0]))
    return np.array(log)


def rates(speed):
    """Average change of speed across each 1 m/s step."""
    at = [np.argmax(speed >= v) * DT for v in (0.05, *range(1, 10))]
    return np.round(1 / np.diff(at), 1)


def main():
    model, _ = car()
    print(f"mass {model.body_subtreemass[1]:.2f} kg, yaw inertia about {model.body_inertia[1].max():.3f}")
    model, data = car()
    speed = np.r_[0, drive(model, data, 0, TOP, 5)[:, 0]]
    print(f"0 to 9.5 m/s in {(speed < 9.5).sum() * DT:.2f} s, top {speed[-1]:.2f} m/s")
    print("accelerating, m/s2 from 0, 1, 2 ... m/s:", rates(speed))
    speed = drive(model, data, 0, 0, 4)[:, 0]
    print("braking, m/s2 from 0, 1, 2 ... m/s:     ", rates(speed[::-1]))
    print("steer  asked speed  speed  radius  sideways m/s2 (steady)")
    for steer in (0.03, 0.06, 0.1, 0.2, 0.3, 0.4189):
        for ask in (2.0, 3.0, 4.0, 5.0, 6.5, 8.0, 10.0):
            model, data = car()
            v, yaw, _ = drive(model, data, steer, ask, 4)[-50:].mean(0)
            tilt = np.degrees(np.arccos(np.clip(data.body("chassis").xmat[8], -1, 1)))
            print(f"{steer:.2f}   {ask:.1f}   {v:.2f}   {v / abs(yaw):.2f}   {v * abs(yaw):.1f}  tilt {tilt:.0f}")


if __name__ == "__main__":
    main()
