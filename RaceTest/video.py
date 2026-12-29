# /// script
# requires-python = ">=3.13"
# dependencies = ["roboracer-sim[training]", "opencv-python-headless", "imageio-ffmpeg", "scipy"]
# [tool.uv]
# override-dependencies = ["uvloop; sys_platform != 'win32'"]
# [tool.uv.sources]
# roboracer-sim = { path = "../roboracer_sim", editable = true }
# ///
"""Play one recorded run of each car side by side, as if they had started together.

    uv run RaceTest/video.py --seed 4 --laps 3
"""

import argparse
from pathlib import Path

import cv2
import imageio_ffmpeg
import mujoco
import numpy as np
import track as tracks

from roboracer_sim import VehicleConfig
from roboracer_sim.model import apply_exact_heightfield, scene_source

HERE = Path(__file__).resolve().parent
VIEW, MAP = (640, 450), (960, 900)  # width, height
CARS = (("lidar", "LiDAR SLAM", (244, 114, 48)), ("vision", "Vision + LiDAR SLAM", (51, 140, 237)))
WHITE, GRAY, RED = (240, 240, 240), (150, 150, 150), (255, 70, 70)


def text(image, words, at, color=WHITE, size=0.6):
    for ink, shift in (((0, 0, 0), 2), (color, 0)):  # shadow, then the words
        cv2.putText(image, words, (at[0] + shift, at[1] + shift), cv2.FONT_HERSHEY_SIMPLEX, size,
                    ink, 1, cv2.LINE_AA)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seed", type=int, default=4)
    parser.add_argument("--laps", type=float, default=3)
    parser.add_argument("--output", type=Path, default=HERE / "output" / "race.mp4")
    args = parser.parse_args()
    spec, photo = tracks.load("race_track")
    xml, assets = scene_source(VehicleConfig(), track=spec)
    assets["track_albedo.png"] = photo
    model = mujoco.MjModel.from_xml_string(xml, assets=assets)
    apply_exact_heightfield(model, spec)
    model.vis.global_.offwidth, model.vis.global_.offheight = VIEW
    data, renderer = mujoco.MjData(model), mujoco.Renderer(model, VIEW[1], VIEW[0])
    renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 0

    runs = []
    for car, name, color in CARS:
        run = np.load(HERE / "output" / "runs" / f"race_track_{car}_3ms_n10_s{args.seed}.npz")
        run = {k: run[k] for k in ("truth", "estimate", "qpos", "progress", "speed", "code", "lap", "dt")}
        run["error"] = np.linalg.norm(run["truth"][:, :2] - run["estimate"][:, :2], axis=1)
        runs.append((name, color, run))
    count = max(np.searchsorted(r["progress"], args.laps * r["lap"]) for *_, r in runs)

    floor = cv2.imdecode(np.frombuffer(photo, np.uint8), cv2.IMREAD_COLOR)[..., ::-1]
    scale = MAP[0] / floor.shape[1]
    floor = cv2.resize(floor, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    floor = (floor * 0.55).astype(np.uint8)
    bounds, top = spec.bounds, 60

    def pixels(points):
        points = np.asarray(points)[..., :2]
        x = (points[..., 0] - bounds.x_min) / (bounds.x_max - bounds.x_min) * floor.shape[1]
        y = (bounds.y_max - points[..., 1]) / (bounds.y_max - bounds.y_min) * floor.shape[0]
        return np.rint(np.stack((x, y + top), -1)).astype(int)

    plot = np.array((70, 640, MAP[0] - 20, 870))  # left, top, right, bottom of the error chart
    marks = ((0.01, "1 cm"), (0.1, "10 cm"), (1, "1 m"))

    def error_row(error):
        part = (np.log10(np.clip(error, 0.003, 8)) - np.log10(0.003)) / np.log10(8 / 0.003)
        return plot[3] - part * (plot[3] - plot[1])

    args.output.parent.mkdir(parents=True, exist_ok=True)
    video = imageio_ffmpeg.write_frames(
        str(args.output), (VIEW[0] + MAP[0], MAP[1]), fps=25, macro_block_size=2)
    video.send(None)
    hold = [None, None]
    for frame in range(count):
        board = np.full((MAP[1], MAP[0], 3), 18, np.uint8)
        board[top:top + floor.shape[0]] = floor
        text(board, f"{frame * 0.04:5.1f} s    dot = true position    ring = where the car thinks it is",
             (14, 36))
        text(board, "error in own position", (14, plot[1] - 14))
        for value, name in marks:
            row = int(error_row(value))
            cv2.line(board, (plot[0], row), (plot[2], row), (60, 60, 60), 1)
            text(board, name, (8, row + 5), GRAY, 0.45)
        views = []
        for k, (name, color, run) in enumerate(runs):
            last = len(run["qpos"]) - 1
            i = min(frame, last)
            over = frame > last
            if not over or hold[k] is None:
                data.qpos[:] = run["qpos"][i]
                mujoco.mj_forward(model, data)
                renderer.update_scene(data, camera="third_person")
                hold[k] = renderer.render().copy()
            view = hold[k].copy()
            text(view, name, (14, 32), color, 0.8)
            if over and int(run["code"]):
                view = (view * 0.5).astype(np.uint8)
                text(view, name, (14, 32), color, 0.8)
                text(view, "CRASHED", (220, 235), RED, 1.4)
            elif over:
                text(view, "FINISHED", (210, 235), WHITE, 1.4)
            text(view, f"lap {int(run['progress'][i] / run['lap']) + 1}   {run['speed'][i]:.1f} m/s   "
                       f"error {run['error'][i] * 100:.0f} cm", (14, 62))
            views.append(view)
            cv2.polylines(board, [pixels(run["truth"][max(0, i - 60):i + 1])], False, color, 2, cv2.LINE_AA)
            true, guess = (tuple(map(int, pixels(run[key][i]))) for key in ("truth", "estimate"))
            cv2.line(board, true, guess, WHITE, 1, cv2.LINE_AA)
            cv2.circle(board, guess, 13, color, 2, cv2.LINE_AA)
            cv2.circle(board, true, 7, color, -1, cv2.LINE_AA)
            columns = plot[0] + np.arange(i + 1) / count * (plot[2] - plot[0])
            curve = np.column_stack((columns, error_row(run["error"][:i + 1])))
            cv2.polylines(board, [np.rint(curve).astype(np.int32)], False, color, 2, cv2.LINE_AA)
        video.send(np.ascontiguousarray(np.hstack((np.vstack(views), board))))
    video.close()
    print(f"{args.output}: {count * 0.04:.0f} s")


if __name__ == "__main__":
    main()
