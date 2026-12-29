"""Race and film the simulator window: python film.py icra|iros [--laps 3]

Needs hub.py running for the track, with the simulator's side menus closed. Writes
output/<track>/race.npz (the log), and output/<track>/race.mp4. The video runs at the simulator's
own time, so its clock is the lap timer's, even when the laptop could not simulate at full speed.
"""

import argparse
import io
import subprocess
import threading
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import policy
import race
import slam
from car import LIMITS, SPEED_PER_THROTTLE, body
from link import ANGLES, STEERING_LIMIT
from racing import RaceLine

HERE = Path(__file__).resolve().parent
VIEW = (1280, 662)  # the simulator's picture, without the window's title and header bars
SIZE = (1920, 1080)
FPS = 30
BACK, PANEL, LINE = (15, 18, 24), (24, 29, 37), (52, 60, 72)
WHITE, GRAY = (238, 241, 245), (150, 160, 172)
CYAN, GREEN, RED, AMBER = (64, 196, 255), (76, 210, 120), (255, 92, 92), (255, 184, 64)


def font(size, bold=False):
    return ImageFont.truetype("segoeuib.ttf" if bold else "segoeui.ttf", size)


class Film:
    """Takes pictures of one window in the background, each with the time it was taken."""

    def __init__(self, track):
        # The simulator may have been opened by the hub of the folder this one was copied from.
        exe = f"\\simulators\\{track}\\autodrive_simulator\\autodrive simulator.exe"
        found = subprocess.run(
            ["powershell", "-NoProfile", "-Command",
             "Get-Process 'AutoDRIVE Simulator' | ForEach-Object { \"$($_.MainWindowHandle)|$($_.Path)\" }"],
            capture_output=True, text=True).stdout.splitlines()
        window = next(line.split("|")[0] for line in found if line.split("|")[1].lower().endswith(exe))
        self.program = subprocess.Popen(
            ["ffmpeg", "-v", "fatal", "-f", "lavfi", "-i",
             f"gfxcapture=hwnd={window}:max_framerate=60:capture_cursor=0:width=1280:height=720,"
             "hwdownload,format=bgra", "-vf", f"crop={VIEW[0]}:{VIEW[1]}:0:58", "-fps_mode", "passthrough",
             "-f", "rawvideo", "-pix_fmt", "bgr24", "-"], stdout=subprocess.PIPE, bufsize=10**7)
        self.frames, self.times = [], []
        self.thread = threading.Thread(target=self._read, daemon=True)
        self.thread.start()

    def _read(self):
        size = VIEW[0] * VIEW[1] * 3
        while len(data := self.program.stdout.read(size)) == size:
            self.times.append(time.perf_counter())
            picture = np.frombuffer(data, np.uint8).reshape(VIEW[1], VIEW[0], 3)
            self.frames.append(cv2.imencode(".jpg", picture, (cv2.IMWRITE_JPEG_QUALITY, 92))[1])

    def stop(self):
        self.program.terminate()
        self.thread.join(5)


class Board:
    """Everything round the simulator's picture."""

    def __init__(self, track, log):
        self.log, self.track = log, track
        folder = HERE / "output" / track
        self.line = RaceLine(np.loadtxt(folder / "race_line.csv", delimiter=","), LIMITS)
        walls = np.load(folder / "slam_map.npz")["points"]
        low, high = walls.min(0) - 0.35, walls.max(0) + 0.35
        self.box = (24, VIEW[1] + 52, 1000, SIZE[1] - 20)
        room = np.array((self.box[2] - self.box[0], self.box[3] - self.box[1]))
        self.scale = (room / (high - low)).min()
        self.low = low - (room / self.scale - (high - low)) / 2
        image = Image.new("RGB", SIZE, BACK)
        draw = ImageDraw.Draw(image)
        for box in ((12, VIEW[1] + 12, 1012, SIZE[1] - 12), (1024, VIEW[1] + 12, 1908, SIZE[1] - 12),
                    (1292, 12, 1908, VIEW[1])):
            draw.rounded_rectangle(box, 10, PANEL)
        draw.text((28, VIEW[1] + 20), "Position on the vision + lidar SLAM map", WHITE, font(20, True))
        x = 440
        for color, words in ((CYAN, "where the SLAM puts the car"), (AMBER, "lidar"), (GRAY, "racing line")):
            draw.ellipse((x, VIEW[1] + 29, x + 10, VIEW[1] + 39), color)
            draw.text((x + 16, VIEW[1] + 22), words, GRAY, font(16))
            x += 40 + draw.textlength(words, font(16))
        spots = self.pixels(walls)
        array = np.array(image)
        for dx in (0, 1):
            for dy in (0, 1):
                array[spots[:, 1] + dy, spots[:, 0] + dx] = (214, 220, 228)
        cv2.polylines(array, [self.pixels(self.line.xy)], True, (96, 106, 120), 2, cv2.LINE_AA)
        self.base = Image.fromarray(array)

    def pixels(self, points):
        p = (np.asarray(points)[:, :2] - self.low) * self.scale
        return np.rint(np.column_stack((self.box[0] + p[:, 0], self.box[3] - p[:, 1]))).astype(np.int32)

    def draw(self, view, i, camera_jpeg, ranges, done):
        log = self.log
        image = self.base.copy()
        image.paste(Image.fromarray(view), (0, 0))
        array = np.array(image)
        pose = np.array((log["x"][i], log["y"][i], log["heading"][i]))
        lidar = slam.compose(pose, -race.TO_CENTER)
        seen = np.flatnonzero(np.isfinite(ranges))[::6]
        ends = slam.transform(lidar, ranges[seen, None] * np.column_stack(
            (np.cos(ANGLES[seen]), np.sin(ANGLES[seen]))))
        for x, y in self.pixels(ends):
            cv2.circle(array, (int(x), int(y)), 2, AMBER, -1, cv2.LINE_AA)
        since = np.searchsorted(log["clock"], log["clock"][i] - 1.5)
        trail = np.column_stack((log["x"], log["y"]))[since:i + 1]
        cv2.polylines(array, [self.pixels(trail)], False, CYAN, 3, cv2.LINE_AA)
        corners = body(pose, 0.05)
        cv2.fillConvexPoly(array, cv2.convexHull(self.pixels(corners)), CYAN, cv2.LINE_AA)
        image = Image.fromarray(array)
        d = ImageDraw.Draw(image)

        # Lap time, lap list, speed
        lap = int(log["lap"][i])
        d.text((1316, 24), f"{self.track.upper()} 2026", GRAY, font(20, True))
        d.text((1316, 48), "LAP TIME", GRAY, font(16))
        d.text((1312, 58), f"{log['lap_time'][i]:.2f}", WHITE, font(82, True))
        d.text((1316, 164), "First lap, from standstill" if lap == 0 else f"Lap {lap + 1}", GRAY, font(20))
        d.text((1640, 48), "LAPS", GRAY, font(16))
        best = min(done) if done else None
        for k, seconds in enumerate(done[-5:]):
            number = len(done) - len(done[-5:]) + k + 1
            d.text((1640, 72 + 27 * k), f"{number}    {seconds:.2f} s",
                   GREEN if seconds == best else WHITE, font(21, seconds == best))
        d.text((1316, 206), "SPEED", GRAY, font(16))
        d.text((1316, 220), f"{log['speed'][i]:.1f}", WHITE, font(50, True))
        d.text((1420, 246), "m/s", GRAY, font(22))

        if "limits" in log:
            d.text((1510, 212), "LIMITS THE RL POLICY SETS (m/s², change from hand-tuned)", GRAY, font(13))
            for k, name in enumerate(("sideways", "hairpin", "speed up", "brake")):
                value, change = log["limits"][i, k], log["limits"][i, k] / policy.HAND[k] - 1
                x = 1510 + 98 * k
                d.text((x, 228), name, GRAY, font(15))
                d.text((x, 245), f"{value:.1f}", WHITE, font(24, True))
                d.text((x + 40 + 14 * (value >= 9.95), 254), f"{100 * change:+.0f}%",
                       GREEN if change >= 0 else AMBER, font(14, True))

        # Steering wheel and pedals
        steer = float(log["steering"][i])
        cx, cy, r = 1400, 376, 60
        turn = steer / STEERING_LIMIT * 120
        d.text((1316, 288), "STEERING", GRAY, font(16))
        d.ellipse((cx - r, cy - r, cx + r, cy + r), outline=WHITE, width=9)
        for spoke in (0, 180, 90):
            a = np.radians(spoke - turn)
            d.line((cx, cy, cx + (r - 6) * np.cos(a), cy + (r - 6) * np.sin(a)), WHITE, 9)
        a = np.radians(-90 - turn)
        d.ellipse((cx + r * np.cos(a) - 7, cy + r * np.sin(a) - 7,
                   cx + r * np.cos(a) + 7, cy + r * np.sin(a) + 7), CYAN)
        side = "left" if steer > 0.005 else "right" if steer < -0.005 else ""
        d.text((1480, 356), f"{abs(np.degrees(steer)):.0f}° {side}", WHITE, font(26, True))
        throttle, brake = pedals(log, i)
        for x, name, value, color in ((1640, "THROTTLE", throttle, GREEN), (1780, "BRAKE", brake, RED)):
            d.text((x, 288), name, GRAY, font(16))
            d.rounded_rectangle((x, 314, x + 52, 436), 6, LINE)
            if value > 0.01:
                d.rounded_rectangle((x, 436 - 122 * value, x + 52, 436), 6, color)
            d.text((x + 60, 408), f"{100 * value:.0f}%", WHITE, font(20, True))

        # What the car sees
        d.text((1316, 456), "THE CAR'S OWN CAMERA", GRAY, font(16))
        shot = Image.open(io.BytesIO(camera_jpeg)).convert("RGB").resize((306, 172), Image.BICUBIC)
        image.paste(shot, (1316, 482))
        d.text((1640, 456), "LIDAR", GRAY, font(16))
        d.rectangle((1640, 482, 1892, 654), BACK)
        good = np.isfinite(ranges)
        px = 1766 - 24 * ranges[good] * np.sin(ANGLES[good])
        py = 596 - 24 * ranges[good] * np.cos(ANGLES[good])
        inside = (px > 1642) & (px < 1890) & (py > 484) & (py < 652)
        d.point(list(zip(px[inside], py[inside])), AMBER)
        d.polygon(((1766, 588), (1761, 602), (1771, 602)), CYAN)

        # The last five seconds
        now, left, right = log["clock"][i], 1150, 1884
        window = slice(np.searchsorted(log["clock"], now - 5), i + 1)
        t = right - (now - log["clock"][window]) / 5 * (right - left)
        self.curve(d, (left, 716, right, 846), "Steering", t,
                   [(0.5 + log["steering"][window] / STEERING_LIMIT / 2, CYAN)], ("left", "right"))
        on, off = pedals(log, window)
        self.curve(d, (left, 890, right, 1020), "Throttle", t, [(on, GREEN), (off, RED)], ("100%", "0%"),
                   "Brake")
        d.text((left, 1030), "5 s ago", GRAY, font(15))
        d.text((right - 28, 1030), "now", GRAY, font(15))
        return np.asarray(image)

    @staticmethod
    def curve(d, box, name, t, series, ends, second=None):
        x0, y0, x1, y1 = box
        d.rectangle(box, BACK)
        d.line((x0, (y0 + y1) / 2, x1, (y0 + y1) / 2), LINE)
        d.text((1040, y0 + 38), name, series[0][1], font(20, True))
        if second:
            d.text((1040, y0 + 64), second, series[1][1], font(20, True))
        d.text((x0 - 48, y0 - 4), ends[0], GRAY, font(15))
        d.text((x0 - 48, y1 - 18), ends[1], GRAY, font(15))
        for values, color in series:
            y = y1 - np.clip(values, 0, 1) * (y1 - y0)
            if len(t) > 1:
                d.line(list(zip(t, y)), color, 3)


def pedals(log, i):
    """The simulator has one input: throttle. The car brakes when it asks the wheels to turn slower
    than the car moves, so the brake shown is how much slower."""
    throttle, speed = log["throttle"][i], np.maximum(log["speed"][i], 0.5)
    slower = np.clip(1 - throttle * SPEED_PER_THROTTLE / speed, 0, 1)
    braking = (slower > 0.03) & (log["speed"][i] > 0.5)
    return np.where(braking, 0, throttle), np.where(braking, slower, 0)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("track", choices=("icra", "iros"))
    parser.add_argument("--laps", type=int, default=3, help="laps after the first")
    parser.add_argument("--policy", type=Path, default=HERE / "output" / "policy.npz")
    args = parser.parse_args()
    seen = []
    film = Film(args.track)
    try:
        time.sleep(1)
        log = race.race(args.track, args.laps,
                        pilot=policy.Pilot(policy.load(args.policy), share=policy.SHARE),
                        on_step=lambda row, sensors, _: seen.append((sensors.jpeg, sensors.ranges)))
        time.sleep(0.3)
    finally:
        film.stop()
    race.report(args.track, log)
    folder = HERE / "output" / args.track
    np.savez_compressed(folder / "race.npz", **log)
    make(args.track, log, seen, np.array(film.times), film.frames, folder / "race.mp4")


def make(track, log, seen, times, frames, path):
    board, clock = Board(track, log), log["clock"]
    print(f"  {len(frames)} pictures, {len(frames) / (times[-1] - times[0]):.0f} a second")
    out = subprocess.Popen(
        ["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "%dx%d" % SIZE,
         "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "medium", "-crf", "28",
         "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path)], stdin=subprocess.PIPE)
    changes = np.flatnonzero(np.diff(log["lap"])) + 1
    # The timer jumps by up to 0.1 s between messages, so the real time in between is spread evenly.
    for t in np.arange(0, clock[-1], 1 / FPS):
        i = min(np.searchsorted(clock, t), len(clock) - 1)
        wall = np.interp(t, clock, log["time"])
        shot = frames[min(np.searchsorted(times, wall), len(frames) - 1)]
        view = cv2.imdecode(shot, cv2.IMREAD_COLOR)[..., ::-1]
        done = list(log["laps"][:np.searchsorted(changes, i, side="right")])
        out.stdin.write(board.draw(view, i, *seen[i], done).tobytes())
    out.stdin.close()
    out.wait()
    print("  wrote", path)


if __name__ == "__main__":
    main()
