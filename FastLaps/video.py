# /// script
# requires-python = ">=3.13"
# dependencies = ["roboracer-sim[training]", "opencv-python-headless", "imageio-ffmpeg", "scipy"]
# [tool.uv]
# override-dependencies = ["uvloop; sys_platform != 'win32'"]
# [tool.uv.sources]
# roboracer-sim = { path = "../roboracer_sim", editable = true }
# ///
"""Turn a recorded run into a video: the car, and its place on the map.

    uv run FastLaps/video.py race_slam_s1        # the mapping lap at 4x, then two fast laps
"""

import argparse
import sys
from pathlib import Path

import cv2
import imageio_ffmpeg
import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "RaceTest"))

import track as tracks  # noqa: E402

from roboracer_sim import VehicleConfig  # noqa: E402
from roboracer_sim.model import apply_exact_heightfield, scene_source  # noqa: E402

VIEW, MAP = (800, 600), 800  # width, height of the car view; width of the map
WHITE, BLUE, ORANGE, GRAY = (240, 240, 240), (90, 170, 255), (255, 150, 60), (150, 150, 150)


def text(image, words, at, size=0.6, color=WHITE):
    for ink, shift in (((0, 0, 0), 2), (color, 0)):  # shadow, then the words
        cv2.putText(image, words, (at[0] + shift, at[1] + shift), cv2.FONT_HERSHEY_SIMPLEX,
                    size, ink, 1 + (size > 1), cv2.LINE_AA)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run")
    parser.add_argument("--laps", type=int, default=2, help="fast laps to show")
    args = parser.parse_args()
    run = np.load(HERE / "output" / "runs" / f"{args.run}.npz")
    spec, photo = tracks.load(str(run["track"]) if "track" in run else "race_track")
    xml, assets = scene_source(VehicleConfig(), track=spec)
    assets["track_albedo.png"] = photo
    model = mujoco.MjModel.from_xml_string(xml, assets=assets)
    apply_exact_heightfield(model, spec)
    model.vis.global_.offwidth, model.vis.global_.offheight = VIEW
    data, renderer = mujoco.MjData(model), mujoco.Renderer(model, VIEW[1], VIEW[0])
    renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 0

    floor = cv2.imdecode(np.frombuffer(photo, np.uint8), cv2.IMREAD_COLOR)[..., ::-1]
    scale = MAP / floor.shape[1]
    floor = (cv2.resize(floor, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) * 0.5)
    bounds, top = spec.bounds, (VIEW[1] - floor.shape[0]) // 2

    def pixels(points):
        points = np.asarray(points)[..., :2]
        x = (points[..., 0] - bounds.x_min) / (bounds.x_max - bounds.x_min) * floor.shape[1]
        y = (bounds.y_max - points[..., 1]) / (bounds.y_max - bounds.y_min) * floor.shape[0]
        return np.rint(np.stack((x, y + top), -1)).astype(np.int32)

    base = np.full((VIEW[1], MAP, 3), 18, np.uint8)
    base[max(top, 0):top + floor.shape[0]] = floor[max(-top, 0):VIEW[1] - top]
    cv2.polylines(base, [pixels(run["line"])], True, GRAY, 1, cv2.LINE_AA)

    dt, ends = float(run["dt"]), np.cumsum(run["lap_times"])
    mapping = bool(run["mapping"]) and len(ends) > 0  # crashed before the first lap: real time
    first = round(ends[0] / dt) if mapping else 0
    shown = args.laps + mapping
    last = round(ends[shown - 1] / dt) if len(ends) >= shown else len(run["speed"])
    frames = np.r_[np.arange(0, first, 8), np.arange(first, last, 2)]  # 25 per second
    path = HERE / "output" / f"{args.run}.mp4"
    video = imageio_ffmpeg.write_frames(
        str(path), (VIEW[0] + MAP, VIEW[1]), fps=25, macro_block_size=8)
    video.send(None)
    for i in frames:
        data.qpos[:] = run["qpos"][i]
        mujoco.mj_forward(model, data)
        renderer.update_scene(data, camera="third_person")
        view, board = renderer.render().copy(), base.copy()
        lap = int(np.searchsorted(ends, i * dt, side="right"))
        clock = i * dt - (ends[lap - 1] if lap else 0)
        title = "mapping lap (4x speed)" if mapping and lap == 0 else (
            f"fast lap {lap + (not run['mapping'])}" if lap or not run["mapping"] else "first lap")
        text(view, title, (16, 34), 0.8)
        text(view, f"{clock:5.2f} s", (16, 66), 0.8)
        text(view, f"{run['speed'][i]:4.1f} m/s", (16, 575), 1.2, BLUE)
        for k in range(int(run["mapping"]), lap):
            number = k + (not run["mapping"])
            text(view, f"lap {number}: {run['lap_times'][k]:.2f} s", (620, 10 + 26 * number), 0.6)
        cv2.polylines(board, [pixels(run["truth"][max(0, i - 75):i + 1])], False, BLUE, 2,
                      cv2.LINE_AA)
        true, guess = (tuple(map(int, pixels(run[key][i]))) for key in ("truth", "estimate"))
        cv2.circle(board, guess, 10, ORANGE, 2, cv2.LINE_AA)
        cv2.circle(board, true, 5, BLUE, -1, cv2.LINE_AA)
        error = np.linalg.norm(run["truth"][i, :2] - run["estimate"][i, :2]) * 100
        text(board, f"blue: true position    ring: where the SLAM thinks it is, {error:.0f} cm off",
             (16, 24), 0.5)
        video.send(np.ascontiguousarray(np.hstack((view, board))))
    if run["code"] and last == len(run["speed"]):  # hold the last picture, and say what happened
        text(view, "off the track" if run["code"] == 3 else "crashed", (300, 300), 1.2, ORANGE)
        for _ in range(50):
            video.send(np.ascontiguousarray(np.hstack((view, board))))
    video.close()
    print(path)


if __name__ == "__main__":
    main()
