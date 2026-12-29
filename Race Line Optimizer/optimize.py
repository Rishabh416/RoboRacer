# /// script
# requires-python = "==3.8.*"
# dependencies = [
#     "numpy==1.18.1", "scipy==1.3.3", "matplotlib==3.3.1", "scikit-learn==0.23.1",
#     "casadi==3.5.1", "trajectory_planning_helpers==0.76",
# ]
# [tool.uv]
# override-dependencies = ["quadprog>=0.1.11"]
# ///
"""Find the fastest line round a track with TUM's race line optimizer (tum_optimizer/).

    uv run "Race Line Optimizer/optimize.py"

Reads output/<track>/track.csv and writes, for each line, a CSV with the path and a speed for
every point. The same TUM speed planner and the same car limits are used for all lines:
    middle.csv      the middle of the track, for comparison
    mincurv.csv     TUM's minimum curvature line
    mintime.csv     TUM's minimum lap time line (about 10 minutes; add it with --only)
    race_line.csv   a copy of the faster of the last two (by planned lap time)

TUM's code is written for full-size cars: its solver starts from 20 m/s and allows at most
1.57 rad/s of turning. So the problem is solved ten times larger (lengths x10, times x3.16,
masses x1000), where gravity is unchanged and the physics is exactly equivalent.
"""

import argparse
import configparser
import contextlib
import io
import json
import shutil
import sys
import time
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
warnings.filterwarnings("ignore")
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
TUM = HERE / "tum_optimizer"
sys.path.insert(0, str(TUM))

import helper_funcs_glob  # noqa: E402,F401
import opt_mintime_traj  # noqa: E402
import trajectory_planning_helpers as tph  # noqa: E402

SIZE = 10.0
SPEED = SIZE ** 0.5  # speeds and times grow with the root of the lengths

# The simulated car (vehicle.xml; measure_car.py).
WIDTH, LENGTH, WHEELBASE = 0.273, 0.421, 0.325
MASS, YAW_INERTIA, COG_HEIGHT, TRACK = 3.55, 0.041, 0.075, 0.226
STEERING, TURN_LIMIT = 0.38, 1.2  # rad; 1/m, a little less than the car can steer
TOP_SPEED = 10.0  # the most the simulator's own drive page offers (its default is 5)


def settings(args):
    """TUM's own parameter file, with the car, step sizes and margins replaced."""
    parser = configparser.ConfigParser()
    parser.read(str(TUM / "params" / "racecar.ini"), encoding="utf8")
    pars = {key: json.loads(value) for section in parser.sections()
            for key, value in parser.items(section)}
    force = MASS * SIZE ** 3
    room = (WIDTH + 2 * args.margin) * SIZE
    pars["stepsize_opts"] = {"stepsize_prep": 0.5, "stepsize_reg": args.step * SIZE,
                             "stepsize_interp_after_opt": 0.5}
    pars["reg_smooth_opts"]["s_reg"] = args.smooth
    pars["veh_params"].update(v_max=args.top_speed * SPEED, length=LENGTH * SIZE, width=WIDTH * SIZE,
                              mass=force, dragcoeff=0.0, curvlim=TURN_LIMIT / SIZE)
    pars["vel_calc_opts"]["dyn_model_exp"] = 2.0
    pars["mincurv"] = pars.pop("optim_opts_mincurv")
    pars["mincurv"]["width_opt"] = room
    pars["optim_opts"] = pars.pop("optim_opts_mintime")
    pars["optim_opts"].update(
        width_opt=room, mue=1.0, safe_traj=True, ax_pos_safe=args.accel, ax_neg_safe=-args.brake,
        ay_safe=args.corner, var_friction=None, warm_start=False)
    pars["vehicle_params_mintime"].update(
        wheelbase=WHEELBASE * SIZE, wheelbase_front=WHEELBASE / 2 * SIZE,
        wheelbase_rear=WHEELBASE / 2 * SIZE, track_width_front=TRACK * SIZE,
        track_width_rear=TRACK * SIZE, cog_z=COG_HEIGHT * SIZE, I_z=YAW_INERTIA * SIZE ** 5,
        liftcoeff_front=0.0, liftcoeff_rear=0.0, k_drive_front=0.5, k_brake_front=0.5,
        t_delta=0.1 * SPEED, power_max=1e9, f_drive_max=34.57 * SIZE ** 3,
        f_brake_max=34.57 * SIZE ** 3, delta_max=STEERING)
    pars["tire_params_mintime"].update(c_roll=0.015, f_z0=force * 9.81 / 4)
    return pars


def finish(refline, normals, shift, pars, limits):
    """TUM's last steps: a fine line from the solution, then the fastest speeds along it."""
    line, _, cx, cy, at, t, s, _, steps = tph.create_raceline.create_raceline(
        refline=refline, normvectors=normals, alpha=shift,
        stepsize_interp=pars["stepsize_opts"]["stepsize_interp_after_opt"])
    heading, bend = tph.calc_head_curv_an.calc_head_curv_an(
        coeffs_x=cx, coeffs_y=cy, ind_spls=at, t_spls=t)
    v = tph.calc_vel_profile.calc_vel_profile(
        ggv=limits, ax_max_machines=limits[:, :2], v_max=pars["veh_params"]["v_max"],
        kappa=bend, el_lengths=steps, closed=True, dyn_model_exp=2.0, drag_coeff=0.0,
        m_veh=pars["veh_params"]["mass"])
    a = tph.calc_ax_profile.calc_ax_profile(
        vx_profile=np.append(v, v[0]), el_lengths=steps, eq_length_output=False)
    lap = tph.calc_t_profile.calc_t_profile(vx_profile=v, ax_profile=a, el_lengths=steps)[-1]
    # TUM measures heading from +y; the simulator measures it from +x.
    heading = (heading + np.pi / 2 + np.pi) % (2 * np.pi) - np.pi
    table = np.column_stack((s / SIZE, line / SIZE, heading, bend * SIZE, v / SPEED, a))
    return table, lap / SPEED, steps.sum() / SIZE


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--track", default="race_track")
    parser.add_argument("--margin", type=float, default=0.15, help="metres from tyre to wall")
    parser.add_argument("--corner", type=float, default=6.5, help="sideways limit, m/s2")
    parser.add_argument("--accel", type=float, default=6.5, help="m/s2")
    parser.add_argument("--brake", type=float, default=6.5, help="m/s2")
    parser.add_argument("--step", type=float, default=0.2, help="metres between solver points")
    parser.add_argument("--smooth", type=float, default=1.0, help="TUM's s_reg")
    parser.add_argument("--top-speed", type=float, default=TOP_SPEED, help="m/s")
    parser.add_argument("--only", nargs="*", default=("middle", "mincurv"),
                        choices=("middle", "mincurv", "mintime"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    folder = args.output or HERE / "output" / args.track
    folder.mkdir(parents=True, exist_ok=True)
    pars = settings(args)
    # Columns: speed, acceleration limit, sideways limit. Braking uses the same column as
    # acceleration in TUM's planner, so the smaller of the two is used.
    limits = np.array([[v, min(args.accel, args.brake), args.corner] for v in (0.0, 100.0)])

    source = np.loadtxt(HERE / "output" / args.track / "track.csv", delimiter=",") * SIZE
    track, normals, A, cx, cy = helper_funcs_glob.src.prep_track.prep_track(
        reftrack_imp=source, reg_smooth_opts=pars["reg_smooth_opts"],
        stepsize_opts=pars["stepsize_opts"], debug=False, min_width=None)

    for kind in args.only:
        began, talk = time.time(), io.StringIO()
        ref, nrm = track.copy(), normals.copy()
        with contextlib.redirect_stdout(talk):
            if kind == "middle":
                shift = np.zeros(len(track))
            elif kind == "mincurv":
                shift, ref, nrm = tph.iqp_handler.iqp_handler(
                    reftrack=ref, normvectors=nrm, A=A, kappa_bound=pars["veh_params"]["curvlim"],
                    w_veh=pars["mincurv"]["width_opt"], print_debug=True, plot_debug=False,
                    stepsize_interp=pars["stepsize_opts"]["stepsize_reg"], iters_min=5,
                    curv_error_allowed=0.01)
            else:
                export = folder / "mintime_details"
                export.mkdir(exist_ok=True)
                shift, speeds, ref, _, nrm = opt_mintime_traj.src.opt_mintime.opt_mintime(
                    reftrack=ref, coeffs_x=cx, coeffs_y=cy, normvectors=nrm, pars=pars,
                    tpamap_path="", tpadata_path="", export_path=str(export),
                    print_debug=True, plot_debug=False)
        table, lap, length = finish(ref[:, :2], nrm, shift, pars, limits)
        np.savetxt(folder / (kind + ".csv"), table, "%.5f", ",", header=(
            "s_m,x_m,y_m,heading_rad,curvature_1pm,speed_mps,accel_mps2"))
        print("%-8s planned lap %.2f s, %.1f m, tightest radius %.2f m, slowest %.2f m/s, "
              "average %.2f m/s (%.0f s to solve)" % (
                  kind, lap, length, 1 / np.abs(table[:, 4]).max(), table[:, 5].min(),
                  length / lap, time.time() - began))
        if kind == "mintime":
            print("         " + "; ".join(l.strip() for l in talk.getvalue().splitlines()
                                          if "INFO" in l or "WARN" in l or "ptimal" in l))
    planned = {}
    for kind in ("mincurv", "mintime"):
        path = folder / (kind + ".csv")
        if path.exists():
            table = np.loadtxt(str(path), delimiter=",")
            steps = np.linalg.norm(np.roll(table[:, 1:3], -1, axis=0) - table[:, 1:3], axis=1)
            planned[path] = (2 * steps / (table[:, 5] + np.roll(table[:, 5], -1))).sum()
    if planned:
        best = min(planned, key=planned.get)
        shutil.copyfile(str(best), str(folder / "race_line.csv"))
        print("race_line.csv is " + best.name)


if __name__ == "__main__":
    main()
