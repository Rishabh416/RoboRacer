# /// script
# requires-python = ">=3.13"
# dependencies = ["roboracer-sim[training]", "opencv-python-headless", "imageio-ffmpeg", "scipy"]
# [tool.uv]
# override-dependencies = ["uvloop; sys_platform != 'win32'"]
# [tool.uv.sources]
# roboracer-sim = { path = "../roboracer_sim", editable = true }
# ///
"""Video of the three parts of run.py: mapping lap, race line, race.

    uv run VisionRace/video.py                       # run1, race with seed 1
    uv run VisionRace/video.py --only 3 --still 900 out.png
"""

import argparse
import pickle
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "FastLaps")]

import cv2  # noqa: E402
import imageio_ffmpeg  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402
import run as pipeline  # noqa: E402

race = pipeline.race
W, H, HALF = 1600, 900, 800
WHITE, GRAY, DARK = (238, 238, 238), (150, 150, 150), (18, 18, 20)
BLUE, ORANGE, GREEN, YELLOW, RED = (90, 170, 255), (255, 150, 60), (110, 220, 120), (255, 215, 70), (255, 85, 85)
SPEEDS = {1: 8, 3: 2}


def text(image, words, at, size=0.55, color=WHITE, thick=1):
    for ink, shift in (((0, 0, 0), 1), (color, 0)):
        cv2.putText(image, words, (at[0] + shift, at[1] + shift), cv2.FONT_HERSHEY_SIMPLEX, size, ink,
                    thick, cv2.LINE_AA)


def card(lines):
    image = np.full((H, W, 3), DARK, np.uint8)
    for k, line in enumerate(lines):
        text(image, line, (130, 380 + 60 * k), 1.3 if k == 0 else 0.8, WHITE if k == 0 else GRAY, 2 if k == 0 else 1)
    return image


class Film:
    def __init__(self, folder, seed):
        self.saved = pipeline.load_map(folder)
        self.flat = pipeline.Mount(folder).flat
        self.sim = pipeline.Simulator(self.saved["seed"], self.saved["grain"])
        self.camera = self.sim.camera
        self.chase = mujoco.Renderer(self.camera.model, 225, 400)
        self.chase.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 0
        with open(folder / f"race_s{seed}.pkl", "rb") as file:
            self.race = pickle.load(file)
        track = np.loadtxt(folder / "track.csv", delimiter=",")
        self.middle = track[:, :2]
        ahead = np.roll(self.middle, -1, axis=0) - np.roll(self.middle, 1, axis=0)
        ahead /= np.linalg.norm(ahead, axis=1)[:, None]
        side = np.column_stack((-ahead[:, 1], ahead[:, 0]))
        self.right, self.left = self.middle - track[:, 2:3] * side, self.middle + track[:, 3:4] * side
        self.line = pipeline.RaceLine(np.loadtxt(folder / "race_line.csv", delimiter=",")[:, 1:3], pipeline.Limits())
        self.speeds = cv2.applyColorMap(np.interp(
            self.line.speed, (3, 10), (255, 60)).astype(np.uint8)[:, None], cv2.COLORMAP_JET)[:, 0, ::-1]
        self.low, self.high = self.middle.min(0) - 6, self.middle.max(0) + 6
        size = self.high - self.low
        self.zoom = min(HALF / size[0], 430 / size[1])  # below the title
        self.shift = (np.array((HALF, 430)) - size * self.zoom) / 2
        mount = self.sim.mount
        self.clouds = []  # map points of every stored view, in the closed map
        for pose, (cloud, colors) in zip(self.saved["poses"], self.saved["clouds"], strict=True):
            place = mount @ pose @ np.linalg.inv(mount)
            points = cloud @ mount[:3, :3].T + mount[:3, 3]
            self.clouds.append(((points @ place[:3, :3].T + place[:3, 3])[:, :2], colors))
        # The same as the SLAM saw it while driving, before it recognized the start.
        self.live = []
        frames = self.saved["frames"]
        for k in range(len(self.clouds)):
            first = next(f for f in frames[k:] if f["keyframe"] >= k)
            points = self.saved["clouds"][k][0] @ mount[:3, :3].T + mount[:3, 3]
            x, y, turn = race.compose(first["estimate"], race.relative(
                self.flat(first["relative"]), np.zeros(3)))
            c, s = np.cos(turn), np.sin(turn)
            self.live.append(points[:, :2] @ np.array(((c, s), (-s, c))) + (x, y))
        self.closed = next(k for k, f in enumerate(frames) if f["loops"])
        self.score = pipeline.Score(self.saved, self.flat)

    def spot(self, points):
        points = np.asarray(points, float)[..., :2]
        return np.rint(np.stack((
            (points[..., 0] - self.low[0]) * self.zoom + self.shift[0],
            518 - (points[..., 1] - self.low[1]) * self.zoom - self.shift[1]), -1)).astype(np.int32)

    def board(self, views, live=False):
        image = np.full((518, HALF, 3), DARK, np.uint8)
        for k in range(views):
            spots = self.spot(self.live[k] if live else self.clouds[k][0])
            inside = ((spots >= 0) & (spots < (HALF, 518))).all(1)
            image[spots[inside, 1], spots[inside, 0]] = (60, 120, 66)
        return image

    def colored_line(self, image, spot, upto=None, width=2):
        points, last = spot(self.line.xy), self.line.count if upto is None else upto
        for k in range(0, last, 8):
            cv2.line(image, tuple(map(int, points[k])), tuple(map(int, points[(k + 8) % self.line.count])),
                     tuple(map(int, self.speeds[k])), width, cv2.LINE_AA)

    def base(self, frame, dots, title, subtitle, note):
        """Camera view with its points, chase view and depth image."""
        rgb, depth = self.camera.capture(frame["qpos"])
        image = np.full((H, W, 3), DARK, np.uint8)
        eye = cv2.resize(rgb, (HALF, 450), interpolation=cv2.INTER_LINEAR)
        for (x, y), ink in dots:
            cv2.circle(eye, (int(x * 1.25), int(y * 1.25)), 4, ink, 1, cv2.LINE_AA)
        self.chase.update_scene(self.camera.data, camera="third_person")
        image[:450, :HALF], image[450:675, :400] = eye, self.chase.render()
        near = 255 - np.clip(depth / 8 * 255, 0, 255).astype(np.uint8)
        image[450:675, 400:HALF] = cv2.resize(cv2.applyColorMap(near, cv2.COLORMAP_TURBO)[..., ::-1], (400, 225))
        text(image, title, (14, 30), 0.8, WHITE, 2)
        text(image, subtitle, (14, 56), 0.55, YELLOW)
        text(image, note, (14, 436), 0.6, GREEN)
        text(image, "Behind the car", (12, 470), 0.5)
        text(image, "Depth camera", (412, 470), 0.5)
        return image

    def close_up(self, estimate, trail, real=None, span=9.0, line=False):
        """The map around the car, from above: road edges, line, and the car."""
        w, h = 400, 382
        image, zoom = np.full((h, w, 3), DARK, np.uint8), w / span
        def spot(p):
            p = np.asarray(p, float)[..., :2] - estimate[:2]
            return np.rint(np.stack((p[..., 0] * zoom + w / 2, h / 2 - p[..., 1] * zoom), -1)).astype(np.int32)
        cv2.fillPoly(image, [spot(self.left), spot(self.right)], (52, 52, 56))
        for edge in (self.left, self.right):
            cv2.polylines(image, [spot(edge)], True, GRAY, 1, cv2.LINE_AA)
        if line:
            self.colored_line(image, spot)
        if len(trail) > 1:
            cv2.polylines(image, [spot(trail)], False, ORANGE, 1, cv2.LINE_AA)
        for (px, py, turn), ink in ([(real, BLUE)] if real is not None else []) + [(estimate, ORANGE)]:
            c, s = np.cos(turn), np.sin(turn)
            body = np.array(((.21, .14), (.21, -.14), (-.21, -.14), (-.21, .14)))
            corners = spot(body @ np.array(((c, s), (-s, c))) + (px, py))
            (cv2.fillPoly(image, [corners], ink) if ink is BLUE
             else cv2.polylines(image, [corners], True, ink, 2, cv2.LINE_AA))
        return image

    def graph(self, image, series, k, title, names, unit_step, ends=()):
        """Lines up to frame k, in the bottom left."""
        left, right, top, low = 52, HALF - 14, 712, 874
        most = max(s.max() for s, _ in series) * 1.08
        px = lambda n: int(left + (right - left) * n / len(series[0][0]))
        py = lambda v: int(low - (low - top) * v / most)
        for v in np.arange(0, most, unit_step):
            cv2.line(image, (left, py(v)), (right, py(v)), (48, 48, 52), 1)
            text(image, f"{v:g}", (10, py(v) + 5), 0.42, GRAY)
        for n, words in ends:
            cv2.line(image, (px(n), top), (px(n), low), (90, 90, 95), 1)
            text(image, words, (px(n) + 5, low + 17), 0.42, GRAY)
        for values, ink in series:
            points = np.array([(px(n), py(values[n])) for n in range(0, k + 1, 3)], np.int32)
            cv2.polylines(image, [points], False, ink, 2, cv2.LINE_AA)
        text(image, title, (14, 697), 0.55)
        for (words, ink), x in zip(names, (470, 640), strict=False):
            text(image, words, (x, 697), 0.5, ink)

    @staticmethod
    def table(image, rows):
        for n, (label, value, ink) in enumerate(rows):
            text(image, label, (1222, 560 + 40 * n), 0.58, GRAY)
            text(image, value, (1440, 560 + 40 * n), 0.68, ink)

    def mapping(self, k):
        frames = self.saved["frames"]
        frame, closed = frames[k], k >= self.closed
        dots = [(p, GREEN) for p in frame["pixels"]]
        dots += [(p, YELLOW) for p in np.concatenate((frame["left"], frame["right"]))[::2]]
        image = self.base(frame, dots, f"PART 1: MAPPING LAP  ({SPEEDS[1]}x speed)",
                          "Steering down the middle of the road that the camera sees",
                          "green: points SLAM follows   yellow: road edges")
        if not hasattr(self, "truth_off"):
            line = self.sim.spec.reference_line
            points = np.asarray(line.points)[:, :2]
            tree = pipeline.cKDTree(points)
            true = np.array([f["truth"][:2] for f in frames])
            at = tree.query(true)[1]
            self.truth_off = 100 * np.abs(((true - points[at]) * np.asarray(line.lateral_axes)[at, :2]).sum(1))
            self.path = np.array([f["estimate"] for f in frames])
            self.drawn = None
        self.graph(image, [(self.truth_off, YELLOW)], k, "Distance from the true middle of the road, cm", [], 10)
        board = self.board(frame["keyframe"] + 1, live=not closed)
        path = self.path[:k + 1] if not closed else np.array(
            [self.flat(self.saved["poses"][f["keyframe"]] @ f["relative"]) for f in frames[:k + 1:4]])
        cv2.polylines(board, [self.spot(path)], False, ORANGE, 2, cv2.LINE_AA)
        cv2.circle(board, tuple(map(int, self.spot(path[-1]))), 7, ORANGE, 2, cv2.LINE_AA)
        board[:56] //= 3
        text(board, "Map drawn by vision SLAM", (12, 24), 0.65)
        text(board, "green: surfaces it has mapped    orange: where it thinks it has driven", (12, 46), 0.45, GRAY)
        if closed:
            text(board, "START RECOGNIZED: the lap closes and the map is corrected", (12, 78), 0.6, YELLOW, 2)
        image[:518, HALF:] = board
        # The edges it measures right now, from above.
        view = np.full((382, 400, 3), DARK, np.uint8)
        place = lambda p: (int(200 - p[1] * 75), int(350 - p[0] * 60))
        for p in frame["edges"]:
            cv2.circle(view, place(p), 2, YELLOW, -1)
        cv2.rectangle(view, (190, 337), (210, 363), ORANGE, 2)
        image[518:, HALF:1200] = view
        text(image, "Road edges seen now, from above", (812, 540), 0.5)
        self.table(image, [
            ("Time", f"{k * 0.04:.0f} s", WHITE), ("Speed", f"{frame['speed']:.1f} m/s", BLUE),
            ("Off the middle", f"{self.truth_off[k]:.0f} cm", YELLOW),
            ("Points followed", f"{len(frame['pixels'])}", GREEN),
            ("Views in the map", f"{frame['keyframe'] + 1}", GREEN),
            ("Start recognized", "yes" if closed else "not yet", YELLOW)])
        return image

    def planning(self, share):
        """The road's edges, then the race line growing along it, coloured by speed."""
        size = self.high - self.low
        zoom = min(W / size[0], (H - 120) / size[1])
        spot = lambda p: np.rint(np.stack((
            (np.asarray(p)[..., 0] - self.low[0]) * zoom + (W - size[0] * zoom) / 2,
            H - 10 - (np.asarray(p)[..., 1] - self.low[1]) * zoom), -1)).astype(np.int32)
        image = np.full((H, W, 3), DARK, np.uint8)
        cv2.fillPoly(image, [spot(self.left), spot(self.right)], (58, 58, 62))
        cv2.polylines(image, [spot(self.middle)], True, (105, 105, 110), 1, cv2.LINE_AA)
        self.colored_line(image, spot, int(min(1, share) * self.line.count), 3)
        # The tightest corner, larger.
        corner = self.line.xy[np.abs(self.line.bend).argmax()]
        inset, z = np.full((360, 420, 3), (28, 28, 31), np.uint8), 48
        near = lambda p: np.rint(np.stack(((np.asarray(p)[..., 0] - corner[0]) * z + 210,
                                           180 - (np.asarray(p)[..., 1] - corner[1]) * z), -1)).astype(np.int32)
        cv2.fillPoly(inset, [near(self.left), near(self.right)], (64, 64, 70))
        cv2.polylines(inset, [near(self.middle)], True, (125, 125, 130), 1, cv2.LINE_AA)
        self.colored_line(inset, near, int(min(1, share) * self.line.count), 3)
        text(inset, "Tightest corner", (12, 24), 0.55)
        image[H - 375:H - 15, 15:435] = inset
        text(image, "PART 2: THE RACE LINE", (24, 40), 1.0, WHITE, 2)
        text(image, "Grey: the road from the SLAM map, with its middle. Colour: fastest line, red slow (3 m/s) to blue fast (10 m/s).",
             (24, 72), 0.6, GRAY)
        text(image, f"{self.line.length:.0f} m, planned lap {self.line.lap_time:.1f} s", (24, 100), 0.65, YELLOW)
        return image

    def racing(self, k):
        frames, crossed = self.race["frames"], self.race["crossed"]
        if not hasattr(self, "wrong"):
            self.wrong = 100 * np.array([np.linalg.norm(f["real"][:2] - f["truth"][:2]) for f in frames])
            self.quick = np.array([f["speed"] for f in frames])
            self.where = np.array([f["estimate"] for f in frames])
            self.full = self.board(len(self.clouds))
            cv2.polylines(self.full, [self.spot(self.line.xy)], True, (120, 120, 125), 1, cv2.LINE_AA)
        frame = frames[k]
        lap = sum(c <= frame["time"] for c in crossed)
        since = crossed[lap - 1] if lap else 0
        name = f"RACING LAP {lap}" if lap else "RUN-UP LAP"
        image = self.base(frame, [(p, GREEN) for p in frame["pixels"]],
                          f"PART 3: {name}  ({SPEEDS[3]}x speed)",
                          "Steering along the race line, by the position found in the map",
                          f"{len(frame['pixels'])} points matched with the map")
        self.graph(image, [(self.wrong, ORANGE)], k, "Position error, cm", [], 1,
                   [(c / 0.04, f"lap {n + 1}") for n, c in enumerate(crossed[:-1])])
        board = self.full.copy()
        begin = int(since / 0.04)
        spots = self.spot(self.where[begin:k + 1])
        cv2.polylines(board, [spots], False, ORANGE, 2, cv2.LINE_AA)
        cv2.circle(board, tuple(map(int, spots[-1])), 7, ORANGE, 2, cv2.LINE_AA)
        board[:56] //= 3
        text(board, "Position in the map from part 1", (12, 24), 0.65)
        text(board, "green: map    grey: race line    orange: where the car thinks it is", (12, 46), 0.45, GRAY)
        image[:518, HALF:] = board
        # The true car, moved into the map, so that the two can be compared there.
        real = race.compose(frame["estimate"], race.relative(frame["real"], frame["truth"]))
        image[518:, HALF:1200] = self.close_up(frame["estimate"], self.where[max(0, k - 40):k + 1], real, line=True)
        text(image, "Close-up: orange estimate, blue true car", (812, 540), 0.5)
        done = np.diff(crossed)
        self.table(image, [
            ("Lap time", f"{frame['time'] - since:.1f} s", WHITE), ("Speed", f"{frame['speed']:.1f} m/s", BLUE),
            ("Position error", f"{self.wrong[k]:.1f} cm", ORANGE),
            ("Points matched", f"{len(frame['pixels'])}", GREEN),
            ("Map view in use", f"{frame['near']}", GREEN)] + [
            (f"Lap {n + 1}", f"{done[n]:.2f} s", YELLOW) for n in range(max(0, lap - 1))])
        return image


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", type=Path, default=HERE / "output" / "run1")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--only", type=int, choices=(1, 2, 3))
    parser.add_argument("--still", nargs=2, metavar=("FRAME", "FILE"))
    parser.add_argument("--output", type=Path, default=HERE / "output" / "vision_race.mp4")
    args = parser.parse_args()
    film = Film(args.run, args.seed)
    draw = {1: film.mapping, 2: lambda k: film.planning(k / 150), 3: film.racing}
    counts = {1: len(film.saved["frames"]), 2: 225, 3: int(film.race["crossed"][-1] / 0.04)}
    if args.still:
        cv2.imwrite(args.still[1], draw[args.only](min(int(args.still[0]), counts[args.only] - 1))[..., ::-1])
        return
    cards = {1: ["Part 1: map the track", "The camera finds the edges of the road, and the car drives down the middle.",
                 "Meanwhile vision SLAM draws a map. No lidar, no true position."],
             2: ["Part 2: plan the race line", "The road's edges in that map go to the optimizer."],
             3: ["Part 3: race", "The car follows the race line. Each camera image is compared with the map",
                 "to find out where the car is. Still no lidar and no true position."]}
    video = imageio_ffmpeg.write_frames(
        str(args.output), (W, H), fps=25, macro_block_size=4, codec="libx264", quality=None, bitrate=None,
        output_params=["-crf", "27", "-preset", "fast", "-movflags", "+faststart"])
    video.send(None)
    for part in ([args.only] if args.only else (1, 2, 3)):
        for _ in range(75):
            video.send(card(cards[part]))
        for k in range(0, counts[part], SPEEDS.get(part, 1)):
            image = np.ascontiguousarray(draw[part](k))
            video.send(image)
            if k % 800 == 0:
                print(part, k, "of", counts[part], flush=True)
        for _ in range(50):
            video.send(image)
    video.close()
    print(args.output)


if __name__ == "__main__":
    main()
