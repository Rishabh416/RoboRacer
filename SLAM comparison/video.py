# /// script
# requires-python = ">=3.13"
# dependencies = ["roboracer-sim[training]", "opencv-python-headless", "imageio-ffmpeg", "scipy"]
# [tool.uv]
# override-dependencies = ["uvloop; sys_platform != 'win32'"]
# [tool.uv.sources]
# roboracer-sim = { path = "../roboracer_sim", editable = true }
# ///
"""Video of one track: the three cars side by side, what their sensors give them, and the map.

    uv run "SLAM comparison/video.py" snake --seed 1
    uv run "SLAM comparison/video.py" snake --seed 1 --still 400 frame.png    # one picture of it

The three runs were driven separately and are played back as if they had started together. The
camera pictures are drawn again with the same noise the SLAM was given.
"""

import argparse
from pathlib import Path
from types import SimpleNamespace

import cv2
import imageio_ffmpeg
import mujoco
import numpy as np
import race
from PIL import Image, ImageDraw, ImageFont

from roboracer_sim import LidarConfig, VehicleConfig
from roboracer_sim.lidar import scan_angles
from roboracer_sim.model import apply_exact_heightfield, scene_source

HERE = Path(__file__).resolve().parent
W, H, COLUMN, TOP = 1920, 1080, 640, 64
CHASE, SENSE = 340, 240  # heights of the two rows of pictures
CARS = (("lidar", "Lidar only", (231, 102, 36)), ("fusion", "Vision + lidar", (51, 140, 237)),
        ("vision", "Vision only", (0, 168, 136)))
BACK, INK, MUTED, LINE, RED = (23, 24, 27), (239, 239, 239), (160, 160, 160), (62, 64, 70), (235, 98, 99)
FONTS = {(b, s): ImageFont.truetype(f"C:/Windows/Fonts/{'segoeuib' if b else 'segoeui'}.ttf", s)
         for b in (0, 1) for s in (18, 20, 24, 28, 44)}
MAP = (20, TOP + CHASE + SENSE + 44, 1180, H - 16)  # left, top, right, bottom
PLOT = (1290, TOP + CHASE + SENSE + 84, W - 30, H - 50)
LOW, HIGH = 0.01, 20  # metres on the error chart


def scan_picture(ranges, angles, reach, color):
    """The scan from above, the car in the middle heading up."""
    image = np.full((SENSE, COLUMN, 3), (12, 12, 14), np.uint8)
    scale, at = 30, np.array((COLUMN // 2, SENSE - 90))
    for r in (2, 4, 6, 8, 10):
        cv2.circle(image, at, r * scale, (38, 39, 43), 1, cv2.LINE_AA)
    good = ranges < reach - 0.1
    points = ranges[good, None] * np.column_stack((-np.sin(angles[good]), -np.cos(angles[good])))
    for x, y in np.rint(points * scale + at).astype(int):
        cv2.circle(image, (int(x), int(y)), 1, color, -1)
    cv2.circle(image, at, 5, INK, -1, cv2.LINE_AA)
    return image


def crop_camera(image, width):
    scaled = cv2.resize(image, (width, round(width * image.shape[0] / image.shape[1])),
                        interpolation=cv2.INTER_AREA)
    if scaled.shape[0] >= SENSE:  # leave out some of the black sky
        return scaled[-SENSE:]
    out = np.full((SENSE, width, 3), (12, 12, 14), np.uint8)
    out[-scaled.shape[0]:] = scaled
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("track", choices=race.LAYOUTS)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--still", nargs=2, metavar=("FRAME", "FILE"))
    args = parser.parse_args()
    title, trap = race.LAYOUTS[args.track][:2]
    spec, photo = race.tracks.load(args.track)
    env = SimpleNamespace(config=SimpleNamespace(vehicle=VehicleConfig()), track_spec=spec)
    lidar = LidarConfig(max_range=race.sensors.LIDAR_RANGE)
    angles = scan_angles(lidar)

    xml, assets = scene_source(VehicleConfig(), track=spec)
    assets["track_albedo.png"] = photo
    model = mujoco.MjModel.from_xml_string(xml, assets=assets)
    apply_exact_heightfield(model, spec)
    model.vis.global_.offwidth, model.vis.global_.offheight = COLUMN, CHASE
    data, renderer = mujoco.MjData(model), mujoco.Renderer(model, CHASE, COLUMN)
    renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 0

    runs = []
    for car, name, color in CARS:
        run = dict(np.load(HERE / "output" / "runs" / f"{args.track}_{car}_s{args.seed}.npz"))
        run["estimate"] = run["estimate"][:, 0]
        run["error"] = np.linalg.norm(run["truth"][:, :2] - run["estimate"][:, :2], axis=1)
        camera = race.sensors.noisy_camera(race.race_test.Camera)(env, photo, args.seed) if car != "lidar" else None
        runs.append((name, color, run, camera))
    dt = float(runs[0][2]["dt"])
    longest = max(len(r["truth"]) for _, _, r, _ in runs)
    count = longest + 75  # hold the ending for 3 s

    floor = cv2.imdecode(np.frombuffer(photo, np.uint8), cv2.IMREAD_COLOR)[..., ::-1]
    scale = min((MAP[2] - MAP[0]) / floor.shape[1], (MAP[3] - MAP[1]) / floor.shape[0])
    floor = (cv2.resize(floor, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) * 0.5).astype(np.uint8)
    corner = np.array((MAP[0] + (MAP[2] - MAP[0] - floor.shape[1]) // 2,
                       MAP[1] + (MAP[3] - MAP[1] - floor.shape[0]) // 2))
    b = spec.bounds

    def pixels(points):
        points = np.asarray(points, float)[..., :2]
        part = np.stack(((points[..., 0] - b.x_min) / (b.x_max - b.x_min),
                         (b.y_max - points[..., 1]) / (b.y_max - b.y_min)), -1)
        return np.rint(part * (floor.shape[1], floor.shape[0]) + corner).astype(int)

    def height(error):
        part = np.log(np.clip(error, LOW, HIGH) / LOW) / np.log(HIGH / LOW)
        return PLOT[3] - part * (PLOT[3] - PLOT[1])

    # Everything that stays the same from frame to frame.
    base = Image.new("RGB", (W, H), BACK)
    draw = ImageDraw.Draw(base)
    draw.text((20, 14), title, INK, FONTS[1, 28])
    draw.text((36 + draw.textlength(title, FONTS[1, 28]), 19), trap[0].upper() + trap[1:], MUTED, FONTS[0, 24])
    draw.text((MAP[0], MAP[1] - 34), "Dot: where the car is.  Ring: where it thinks it is.", MUTED, FONTS[0, 20])
    draw.text((PLOT[0] - 60, PLOT[1] - 74), "Error in the car's own position", INK, FONTS[0, 20])
    for value, label in ((0.01, "1 cm"), (0.1, "10 cm"), (1, "1 m"), (10, "10 m")):
        y = height(value)
        draw.line((PLOT[0], y, PLOT[2], y), LINE)
        draw.text((PLOT[0] - 10, y), label, MUTED, FONTS[0, 18], anchor="rm")
    y = height(0.85)
    for x in range(PLOT[0], PLOT[2], 14):
        draw.line((x, y, x + 7, y), MUTED)
    draw.text((PLOT[2], y - 3), "half the track's width", MUTED, FONTS[0, 18], anchor="rb")
    for second in range(0, int(longest * dt) + 1, 20):
        x = PLOT[0] + second / (longest * dt) * (PLOT[2] - PLOT[0])
        draw.text((x, PLOT[3] + 8), f"{second} s", MUTED, FONTS[0, 18], anchor="mt")
    base = np.array(base)
    base[corner[1]:corner[1] + floor.shape[0], corner[0]:corner[0] + floor.shape[1]] = floor

    if args.still:
        frames = [int(args.still[0])]
    else:
        frames = range(count)
        out = HERE / "output" / "videos" / f"{args.track}.mp4"
        out.parent.mkdir(parents=True, exist_ok=True)
        video = imageio_ffmpeg.write_frames(str(out), (W, H), fps=1 / dt, macro_block_size=2,
                                            codec="libx264", output_params=["-crf", "25", "-preset", "fast"])
        video.send(None)
    hold = [None] * 3
    for frame in frames:
        board = base.copy()
        for k, (name, color, run, camera) in enumerate(runs):
            i, left = min(frame, len(run["truth"]) - 1), k * COLUMN
            if frame == i or hold[k] is None:
                data.qpos[:] = run["qpos"][i]
                mujoco.mj_forward(model, data)
                renderer.update_scene(data, camera="third_person")
                chase = renderer.render().copy()
                scan = scan_picture(run["ranges"][i].astype(float), angles, lidar.max_range, color)
                if camera is None:
                    sense = scan
                else:
                    image = camera.capture(run["qpos"][i], run["qvel"][i])[0]
                    if name == "Vision only":
                        sense = crop_camera(image, COLUMN)
                    else:
                        sense = np.hstack((scan[:, 160:480], crop_camera(image, 320)))
                hold[k] = np.vstack((chase, sense))
            view = hold[k]
            if frame > i:
                view = (view * 0.4).astype(np.uint8)
            board[TOP:TOP + CHASE + SENSE, left:left + COLUMN] = view
            if k:
                board[TOP:TOP + CHASE + SENSE, left - 1:left + 1] = BACK
            trail = pixels(run["truth"][max(0, i - 75):i + 1])
            cv2.polylines(board, [trail], False, color, 2, cv2.LINE_AA)
            true, guess = (tuple(map(int, pixels(run[key][i]))) for key in ("truth", "estimate"))
            cv2.line(board, true, guess, INK, 1, cv2.LINE_AA)
            # Rings and dots of different sizes, so that cars in the same place all show.
            cv2.circle(board, guess, 20 - 4 * k, color, 3, cv2.LINE_AA)
            cv2.circle(board, true, 8 - 2 * k, color, -1, cv2.LINE_AA)
            if frame > i and run["code"]:
                for sign in (1, -1):
                    cv2.line(board, (true[0] - 9, true[1] - 9 * sign), (true[0] + 9, true[1] + 9 * sign), INK, 3, cv2.LINE_AA)
            x = PLOT[0] + np.arange(i + 1) / longest * (PLOT[2] - PLOT[0])
            curve = np.column_stack((x, height(run["error"][:i + 1])))
            cv2.polylines(board, [np.rint(curve).astype(np.int32)], False, color, 2, cv2.LINE_AA)
        picture = Image.fromarray(board)
        draw = ImageDraw.Draw(picture)
        draw.text((W - 20, 19), f"{min(frame, longest) * dt:5.1f} s", INK, FONTS[0, 24], anchor="ra")
        key = PLOT[0] - 60
        for k, (name, color, run, _) in enumerate(runs):
            i, left = min(frame, len(run["truth"]) - 1), k * COLUMN
            lap = run["progress"][i] / run["lap"]
            shade = dict(stroke_width=2, stroke_fill=(0, 0, 0))
            draw.rectangle((left + 14, TOP + 18, left + 32, TOP + 36), color)
            draw.text((left + 42, TOP + 8), name, INK, FONTS[1, 24], **shade)
            draw.text((left + 14, TOP + 44), f"Lap {min(int(lap), int(run['laps']) - 1) + 1} of {int(run['laps'])}   "
                      f"{run['speed'][i]:.1f} m/s   error {run['error'][i]:.2f} m", INK, FONTS[0, 20], **shade)
            for label, at in {"lidar": (("Lidar scan", 14),), "fusion": (("Lidar scan", 14), ("Camera", 334)),
                              "vision": (("Camera", 14),)}[CARS[k][0]]:
                draw.text((left + at, TOP + CHASE + 6), label, INK, FONTS[0, 18], **shade)
            if frame > i:
                crashed = int(run["code"]) != 0
                draw.text((left + COLUMN // 2, TOP + CHASE // 2 + 20),
                          f"CRASHED on lap {int(lap) + 1}" if crashed else "FINISHED",
                          RED if crashed else INK, FONTS[1, 44], anchor="mm", **shade)
            draw.rectangle((key, PLOT[1] - 34, key + 14, PLOT[1] - 20), color)
            draw.text((key + 20, PLOT[1] - 40), name, MUTED, FONTS[0, 18])
            key += 40 + draw.textlength(name, FONTS[0, 18])
        if args.still:
            picture.save(args.still[1])
        else:
            video.send(np.ascontiguousarray(picture))
    if not args.still:
        video.close()
        print(f"{out}: {count * dt:.0f} s, {out.stat().st_size / 1e6:.0f} MB")


if __name__ == "__main__":
    main()
