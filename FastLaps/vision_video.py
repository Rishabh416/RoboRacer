# /// script
# requires-python = ">=3.13"
# dependencies = ["roboracer-sim[training]", "opencv-python-headless", "imageio-ffmpeg", "scipy"]
# [tool.uv]
# override-dependencies = ["uvloop; sys_platform != 'win32'"]
# [tool.uv.sources]
# roboracer-sim = { path = "../roboracer_sim", editable = true }
# ///
"""Video of vision SLAM at work: what the camera follows, the map it draws, and how far off it is.

    uv run FastLaps/vision_replay.py RUN --grain      # first, for each run
    uv run FastLaps/vision_video.py                   # the Red Bull Ring runs
    uv run FastLaps/vision_video.py --still 300 out.png --part 1
"""

import argparse
import pickle
from types import SimpleNamespace

import cv2
import imageio_ffmpeg
import mujoco
import numpy as np
import race

from roboracer_sim import VehicleConfig

W, H, HALF = 1600, 900, 800
WHITE, GRAY, DARK = (238, 238, 238), (150, 150, 150), (18, 18, 20)
BLUE, ORANGE, GREEN, YELLOW, RED = (90, 170, 255), (255, 150, 60), (110, 220, 120), (255, 215, 70), (255, 85, 85)
PARTS = [
    dict(run="red_bull_ring_vision_grain_race_slam_s1", first=1, fast=1, steer="STEERING BY VISION SLAM",
         card=["Part 1: vision SLAM steers the car", "The car only knows where the camera says it is.",
               "Red Bull Ring, textured asphalt, no lidar. Real time."]),
    dict(run="red_bull_ring_race_truth_s1", first=4, fast=2, steer="STEERING BY TRUE POSITION",
         card=["Part 2: the first lap, then two racing laps",
               "Vision SLAM alone never completes a lap, so here the car is steered by its true position.",
               "The camera still has to work out where it is. Watch the orange estimate against the blue truth.",
               "First lap at 4x speed, racing laps at 2x."]),
]


def text(image, words, at, size=0.55, color=WHITE, thick=1):
    for ink, shift in (((0, 0, 0), 1), (color, 0)):
        cv2.putText(image, words, (at[0] + shift, at[1] + shift), cv2.FONT_HERSHEY_SIMPLEX, size, ink,
                    thick, cv2.LINE_AA)


def card(lines):
    image = np.full((H, W, 3), DARK, np.uint8)
    for k, line in enumerate(lines):
        text(image, line, (130, 380 + 60 * k), 1.3 if k == 0 else 0.8, WHITE if k == 0 else GRAY, 2 if k == 0 else 1)
    return image


class Part:
    def __init__(self, part):
        folder = race.HERE / "output" / "runs"
        self.part, self.run = part, dict(np.load(folder / f"{part['run']}.npz"))
        with open(folder / f"{part['run']}_replay.pkl", "rb") as file:
            self.replay = pickle.load(file)
        self.frames, run = self.replay["frames"], self.run
        spec, photo = race.tracks.load(str(run["track"]))
        photo = race.with_grain(photo) if self.replay["grain"] else photo
        env = SimpleNamespace(config=SimpleNamespace(vehicle=VehicleConfig()), track_spec=spec)
        self.camera = race.noisy_camera(env, photo, self.replay["seed"], race.USUAL["depth"], 0.0)
        self.chase = mujoco.Renderer(self.camera.model, 225, 400)
        self.chase.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 0
        self.bounds = spec.bounds
        self.floor = cv2.imdecode(np.frombuffer(photo, np.uint8), cv2.IMREAD_COLOR)[..., ::-1]
        self.scale = self.floor.shape[1] / (spec.bounds.x_max - spec.bounds.x_min)  # pixels per m
        small = cv2.resize(self.floor, (HALF, round(HALF * self.floor.shape[0] / self.floor.shape[1])),
                           interpolation=cv2.INTER_AREA)
        self.small = (small * 0.45).astype(np.uint8)
        cv2.polylines(self.small, [self.on_map(run["line"])], True, GRAY, 1, cv2.LINE_AA)
        self.truth = run["truth"][[f["step"] for f in self.frames]]
        self.guess = np.array([f["estimate"] for f in self.frames])
        self.error = np.linalg.norm(self.truth[:, :2] - self.guess[:, :2], axis=1)
        self.ends = np.cumsum(run["lap_times"])
        dt = float(run["dt"])
        self.times = np.array([f["step"] for f in self.frames]) * dt
        # Which images to show: every one that keeps the wanted speed at 25 per second.
        lap = np.searchsorted(self.ends, self.times, side="right")
        self.lap = lap
        k, self.shown = 0, []
        while k < len(self.frames) and (not len(self.ends) or self.times[k] < self.ends[-1]):
            self.shown.append(k)
            k += part["first"] if lap[k] == 0 else part["fast"]
        self.drawn, self.poses, self.seen = self.small.copy(), [], 0
        self.fixes, self.at = 0, -1
        mount = self.replay["mount"]
        self.clouds = [(cloud @ mount[:3, :3].T + mount[:3, 3])[:, :2] for cloud, _ in self.replay["clouds"]]
        # Seconds since the last loop closure, to flash a message.
        self.fixed_at = np.array([c[0] for c in self.replay["corrections"]] or [-10**6])

    def on_map(self, points):
        points = np.asarray(points, float)[..., :2]
        x = (points[..., 0] - self.bounds.x_min) / (self.bounds.x_max - self.bounds.x_min) * HALF
        y = (self.bounds.y_max - points[..., 1]) / (self.bounds.y_max - self.bounds.y_min) * self.small.shape[0]
        return np.rint(np.stack((x, y), -1)).astype(np.int32)

    def flat(self, pose):
        mount = self.replay["mount"]
        moved = mount @ pose @ np.linalg.inv(mount)
        return np.array((moved[0, 3], moved[1, 3], np.arctan2(moved[1, 0], moved[0, 0])))

    def add_cloud(self, k):
        pose = race.compose(self.replay["start"], self.poses[k])
        c, s = np.cos(pose[2]), np.sin(pose[2])
        spots = self.on_map(self.clouds[k] @ np.array(((c, s), (-s, c))) + pose[:2])
        inside = ((spots >= 0) & (spots < (HALF, self.small.shape[0]))).all(1)
        self.drawn[spots[inside, 1], spots[inside, 0]] = GREEN

    def advance(self, k):
        """Bring the drawn map up to image k."""
        for i in range(self.at + 1, k + 1):
            frame = self.frames[i]
            while len(self.poses) < frame["keyframes"]:
                self.poses.append(self.flat(frame["keyframe"]))
                self.add_cloud(len(self.poses) - 1)
            if self.fixes < len(self.replay["corrections"]) and self.replay["corrections"][self.fixes][0] == i:
                self.poses = list(self.replay["corrections"][self.fixes][2])
                self.fixes += 1
                self.drawn = self.small.copy()
                for j in range(len(self.poses)):
                    self.add_cloud(j)
        self.at = max(self.at, k)

    def eye(self, k):
        """The camera image with the followed points, coloured near (red) to far (blue)."""
        frame, step = self.frames[k], self.frames[k]["step"]
        color, depth = self.camera.capture(self.run["qpos"][step])
        image = cv2.resize(color, (HALF, 450), interpolation=cv2.INTER_LINEAR)
        if len(frame["pixels"]):
            tone = 255 - np.clip(frame["points"] / 6 * 255, 0, 255).astype(np.uint8)
            hue = cv2.applyColorMap(tone[:, None], cv2.COLORMAP_TURBO)[:, 0, ::-1]
            for (x, y), ink in zip(frame["pixels"] * HALF / 640, hue, strict=True):
                cv2.circle(image, (int(x), int(y)), 4, tuple(map(int, ink)), 2, cv2.LINE_AA)
        near = 255 - np.clip(depth / 8 * 255, 0, 255).astype(np.uint8)
        shade = cv2.resize(cv2.applyColorMap(near, cv2.COLORMAP_TURBO)[..., ::-1], (400, 225))
        self.chase.update_scene(self.camera.data, camera="third_person")
        return image, shade, self.chase.render().copy()

    def close_up(self, k, size=(400, 382), span=12.0):
        """The track around the car, straight down: where it is and where it thinks it is."""
        w, h = size
        x, y = self.truth[k, :2]
        zoom = w / span
        def spot(p):
            p = np.asarray(p, float)[..., :2]
            return np.rint(np.stack(((p[..., 0] - x) * zoom + w / 2, (y - p[..., 1]) * zoom + h / 2), -1)).astype(np.int32)
        ratio = zoom / self.scale
        middle = ((x - self.bounds.x_min) * self.scale, (self.bounds.y_max - y) * self.scale)
        move = np.array(((ratio, 0, w / 2 - ratio * middle[0]), (0, ratio, h / 2 - ratio * middle[1])))
        image = (cv2.warpAffine(self.floor, move, size) * 0.75).astype(np.uint8)
        cv2.polylines(image, [spot(self.run["line"])], True, WHITE, 1, cv2.LINE_AA)
        back = max(0, k - 60)
        for path, ink in ((self.guess, ORANGE), (self.truth, BLUE)):
            cv2.polylines(image, [spot(path[back:k + 1])], False, ink, 2, cv2.LINE_AA)
            px, py, turn = path[k]
            c, s = np.cos(turn), np.sin(turn)
            body = np.array(((.21, .14), (.21, -.14), (-.21, -.14), (-.21, .14))) - (0.1125, 0)
            corners = spot(body @ np.array(((c, s), (-s, c))) + (px, py))
            cv2.fillPoly(image, [corners], ink) if ink is BLUE else cv2.polylines(image, [corners], True, ink, 2, cv2.LINE_AA)
        gx, gy = spot(self.guess[k])
        if not (0 <= gx < w and 0 <= gy < h):  # too far away to show: point at it
            way = np.array((gx - w / 2, gy - h / 2))
            way /= np.linalg.norm(way)
            tip = np.array((w / 2, h / 2)) + way * 130
            cv2.arrowedLine(image, tuple(map(int, tip - way * 60)), tuple(map(int, tip)), ORANGE, 3, cv2.LINE_AA, tipLength=0.4)
            text(image, f"estimate {self.error[k]:.0f} m that way", (12, h - 14), 0.55, ORANGE)
        return image

    def graph(self, k, size=(HALF, 225)):
        w, h = size
        image = np.full((h, w, 3), DARK, np.uint8)
        left, right, top, low = 52, w - 14, 34, h - 26
        end, most = max(self.times[self.shown[-1]], 1), max(2.0, self.error[self.shown].max() * 1.1)
        px = lambda t: int(left + (right - left) * t / end)
        py = lambda e: int(low - (low - top) * min(e, most) / most)
        step = next(s for s in (0.5, 1, 2, 5, 10, 20, 50) if most / s <= 5)
        for e in np.arange(0, most, step):
            cv2.line(image, (left, py(e)), (right, py(e)), (48, 48, 52), 1)
            text(image, f"{e:g}", (14, py(e) + 5), 0.42, GRAY)
        cv2.line(image, (left, py(0.8)), (right, py(0.8)), RED, 1)
        text(image, "track edge (about 0.8 m)", (right - 190, py(0.8) - 6), 0.42, RED)
        for n, e in enumerate(self.ends[:-1]):
            cv2.line(image, (px(e), top), (px(e), low), (90, 90, 95), 1)
            text(image, f"racing lap {n + 1}", (px(e) + 5, low + 17), 0.42, GRAY)
        text(image, "first lap", (left + 5, low + 17), 0.42, GRAY)
        line = np.array([(px(t), py(e)) for t, e in zip(self.times[:k + 1], self.error[:k + 1])], np.int32)
        cv2.polylines(image, [line], False, ORANGE, 2, cv2.LINE_AA)
        text(image, "Position error, metres", (14, 21), 0.55)
        return image

    def picture(self, k):
        self.advance(k)
        frame, step = self.frames[k], self.frames[k]["step"]
        image = np.full((H, W, 3), DARK, np.uint8)
        image[:450, :HALF], image[450:675, 400:HALF], image[450:675, :400] = self.eye(k)
        image[675:, :HALF] = self.graph(k)
        racing = self.lap[k] > 0
        pace = self.part["fast"] if racing else self.part["first"]
        name = f"RACING LAP {self.lap[k]}" if racing else "FIRST LAP: building the map"
        text(image, name + (f"  ({pace}x speed)" if pace > 1 else ""), (14, 30), 0.8, WHITE, 2)
        text(image, self.part["steer"], (14, 56), 0.55, YELLOW)
        text(image, f"What the camera follows: {len(frame['pixels'])} points", (14, 436), 0.6, GREEN)
        text(image, "red = near, blue = far", (590, 436), 0.5, GRAY)
        text(image, "Behind the car", (12, 470), 0.5)
        text(image, "Depth camera", (412, 470), 0.5)
        if frame["lost"]:
            text(image, "TRACKING LOST: guessing from the last motion", (14, 88), 0.7, RED, 2)

        board = self.drawn.copy()
        poses = race.compose(self.replay["start"], self.poses[0])
        poses = np.array([race.compose(self.replay["start"], p) for p in self.poses])
        since = self.shown[0] if not racing else int(np.searchsorted(self.times, self.ends[self.lap[k] - 1]))
        cv2.polylines(board, [self.on_map(poses)], False, (200, 105, 30), 1, cv2.LINE_AA)
        cv2.polylines(board, [self.on_map(self.truth[since:k + 1])], False, BLUE, 2, cv2.LINE_AA)
        cv2.polylines(board, [self.on_map(self.guess[since:k + 1])], False, ORANGE, 2, cv2.LINE_AA)
        if self.fixes:
            for _, (a, b), _ in self.replay["corrections"][:self.fixes]:
                cv2.circle(board, tuple(map(int, self.on_map(poses[b]))), 3, YELLOW, -1, cv2.LINE_AA)
        cv2.circle(board, tuple(map(int, self.on_map(self.truth[k]))), 6, BLUE, -1, cv2.LINE_AA)
        cv2.circle(board, tuple(map(int, self.on_map(self.guess[k]))), 9, ORANGE, 2, cv2.LINE_AA)
        board[:56] = board[:56] // 4  # so the words can be read over the map
        text(board, "Map drawn by vision SLAM", (12, 24), 0.65)
        text(board, "green: surfaces it has mapped    orange: where it thinks it is    blue: true position",
             (12, 46), 0.45, GRAY)
        recent = k - self.fixed_at[self.fixed_at <= k].max() if (self.fixed_at <= k).any() else 10**6
        if recent < 50:
            text(board, "PLACE RECOGNIZED: map corrected", (12, 76), 0.7, YELLOW, 2)
        image[:board.shape[0], HALF:] = board
        image[518:, HALF:1200] = self.close_up(k)
        text(image, "Close-up, 12 m wide", (812, 540), 0.5)

        turned = np.degrees((self.guess[k, 2] - self.truth[k, 2] + np.pi) % (2 * np.pi) - np.pi)
        c, s = np.cos(self.truth[k, 2]), np.sin(self.truth[k, 2])
        dx, dy = self.guess[k, :2] - self.truth[k, :2]
        rows = [("Lap time", f"{self.times[k] - (self.ends[self.lap[k] - 1] if racing else 0):.1f} s", WHITE),
                ("Speed", f"{self.run['speed'][step]:.1f} m/s", BLUE),
                ("Position error", f"{self.error[k]:.2f} m", ORANGE),
                ("   ahead (+) / behind (-)", f"{c * dx + s * dy:+.2f} m", ORANGE),
                ("   left (+) / right (-)", f"{-s * dx + c * dy:+.2f} m", ORANGE),
                ("Heading error", f"{turned:+.1f} deg", ORANGE),
                ("Points followed", f"{len(frame['pixels'])}", GREEN),
                ("Views in the map", f"{frame['keyframes']}", GREEN),
                ("Places recognized", f"{frame['loops']}", YELLOW)]
        for n, (label, value, ink) in enumerate(rows):
            text(image, label, (1222, 560 + 37 * n), 0.58, GRAY)
            text(image, value, (1460, 560 + 37 * n), 0.68, ink)
        return image


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--part", type=int, choices=(1, 2))
    parser.add_argument("--still", nargs=2, metavar=("SECONDS", "FILE"))
    parser.add_argument("--output", default=str(race.HERE / "output" / "red_bull_ring_vision_slam.mp4"))
    args = parser.parse_args()
    chosen = PARTS if args.part is None else [PARTS[args.part - 1]]
    if args.still:
        part = Part(chosen[0])
        k = int(np.searchsorted(part.times, float(args.still[0])).clip(0, len(part.frames) - 1))
        cv2.imwrite(args.still[1], part.picture(k)[..., ::-1])
        return
    video = imageio_ffmpeg.write_frames(args.output, (W, H), fps=25, macro_block_size=4, quality=7)
    video.send(None)
    for spec in chosen:
        part = Part(spec)
        for _ in range(110 if len(spec["card"]) > 3 else 80):
            video.send(card(spec["card"]))
        for n, k in enumerate(part.shown):
            image = part.picture(k)
            video.send(np.ascontiguousarray(image))
            if n % 250 == 0:
                print(f"{n} of {len(part.shown)}", flush=True)
        if part.run["code"]:
            text(image, "OFF THE TRACK", (230, 250), 1.6, RED, 4)
        for _ in range(75):  # hold the last picture
            video.send(np.ascontiguousarray(image))
    video.close()
    print(args.output)


if __name__ == "__main__":
    main()
