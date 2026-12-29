"""Video of the maps vision_slam.py makes without lidar: python vision_film.py icra

Left: the car's camera with the wall outlines it measures, and the map from the camera alone.
Right: the map from the camera, wheels and gyro. Writes output/<track>/vision_slam.mp4."""

import subprocess
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw

import outline
from film import BACK, CYAN, GRAY, GREEN, HERE, LINE, PANEL, WHITE, AMBER, font
from slam import transform
from vision_slam import pictures

FAST, FPS = 2, 30  # times real speed


class Map:
    def __init__(self, path, box):
        self.d = d = dict(np.load(path))
        self.box = box
        parts = np.split(d["moved"], d["moved_ends"][:-1]) if len(d["moved_ends"]) else []
        self.moved, self.starts = parts, np.r_[0, np.cumsum(np.bincount(d["point_key"]))]
        first = np.searchsorted(d["keys_at"][:, 0], np.arange(1, len(d["keys"]) + 1))
        self.made = d["live"][first]  # where each keyframe was put at first
        shown = np.vstack((d["live"][:, :2], d["true"][:, :2]))
        low, high = shown.min(0) - 1.7, shown.max(0) + 1.7
        room = np.array((box[2] - box[0], box[3] - box[1]))
        self.scale = (room / (high - low)).min()
        self.low = low - (room / self.scale - (high - low)) / 2

    def pixels(self, p):
        q = (np.asarray(p)[:, :2] - self.low) * self.scale
        q = np.column_stack((self.box[0] + q[:, 0], self.box[3] - q[:, 1]))
        return np.rint(np.clip(q, -9999, 9999)).astype(np.int32)

    def draw(self, array, i):
        d, (count, loops) = self.d, self.d["keys_at"][i]
        keys = self.made[:count].copy()
        if loops:
            fixed = self.moved[min(loops, len(self.moved)) - 1]
            keys[:len(fixed)] = fixed[:count]
        x0, y0, x1, y1 = self.box
        view = array[y0:y1, x0:x1]
        corner = np.array((x0, y0))
        cv2.polylines(view, [self.pixels(d["true"][:i + 1]) - corner], False, (120, 128, 140), 2, cv2.LINE_AA)
        n = self.starts[count]
        who = d["point_key"][:n]
        c, s, p = np.cos(keys[who, 2]), np.sin(keys[who, 2]), d["scans"][:n]
        spots = self.pixels(np.column_stack((c * p[:, 0] - s * p[:, 1], s * p[:, 0] + c * p[:, 1])) + keys[who, :2]) - corner
        ok = (spots >= 0).all(1) & (spots[:, 0] < x1 - x0 - 1) & (spots[:, 1] < y1 - y0 - 1)
        for dx, dy in ((0, 0), (1, 0), (0, 1)):
            view[spots[ok, 1] + dy, spots[ok, 0] + dx] = (214, 220, 228)
        cv2.polylines(view, [self.pixels(np.vstack((keys, d["live"][i:i + 1]))) - corner], False, CYAN, 2, cv2.LINE_AA)
        a, b = (d["seen_ends"][i - 1] if i else 0), d["seen_ends"][i]
        for spot in self.pixels(transform(d["live"][i], d["seen"][a:b])) - corner:
            cv2.circle(view, tuple(map(int, spot)), 2, AMBER, -1, cv2.LINE_AA)
        x, y, h = d["live"][i]
        nose = np.array(((x + 0.45 * np.cos(h), y + 0.45 * np.sin(h)), (x - 0.2 * np.sin(h), y + 0.2 * np.cos(h)),
                         (x + 0.2 * np.sin(h), y - 0.2 * np.cos(h))))
        cv2.fillConvexPoly(view, self.pixels(nose) - corner, CYAN, cv2.LINE_AA)
        return float(np.hypot(*(d["live"][i, :2] - d["true"][i, :2]))), int(loops)


def main():
    track = sys.argv[1]
    folder = HERE / "output" / track
    seen = list(pictures(folder / "mapping_laps.npz"))
    clock = np.cumsum([t for _, t in seen])
    alone = Map(folder / "vision_slam.npz", (24, 622, 796, 1034))
    helped = Map(folder / "vision_slam_wheels.npz", (844, 80, 1896, 976))
    base = Image.new("RGB", (1920, 1080), BACK)
    d = ImageDraw.Draw(base)
    for box in ((12, 12, 808, 560), (12, 572, 808, 1068), (832, 12, 1908, 1068)):
        d.rounded_rectangle(box, 10, PANEL)
    d.text((28, 20), f"{track.upper()} 2026: the car's camera and the wall edges it finds", WHITE, font(21, True))
    d.text((28, 580), "Camera only", WHITE, font(24, True))
    d.text((848, 22), "Camera + wheels and gyro", WHITE, font(30, True))
    d.text((1300, 32), "no lidar in either map", GRAY, font(20))
    x = 848
    for color, words in ((CYAN, "where the SLAM puts the car"), ((214, 220, 228), "mapped walls"),
                         (AMBER, "walls seen now"), ((120, 128, 140), "true path, only to compare")):
        d.ellipse((x, 1034, x + 12, 1046), color)
        d.text((x + 18, 1027), words, GRAY, font(18))
        x += 46 + d.textlength(words, font(18))
    base = np.array(base)
    out = subprocess.Popen(
        ["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "1920x1080", "-r", str(FPS),
         "-i", "-", "-c:v", "libx264", "-preset", "fast", "-crf", "25", "-pix_fmt", "yuv420p",
         "-movflags", "+faststart", str(folder / "vision_slam.mp4")], stdin=subprocess.PIPE)
    times = np.r_[np.arange(0, clock[-1], FAST / FPS), np.full(2 * FPS, clock[-1])]
    for t in times:
        i = min(int(np.searchsorted(clock, t)), len(seen) - 1)
        array, image = base.copy(), seen[i][0]
        big = cv2.resize(image, (772, 434), interpolation=cv2.INTER_CUBIC)
        top, top_ok, foot, foot_ok = outline.edges(image)
        for row, ok, color in ((*outline.straightened(top, top_ok), CYAN), (*outline.straightened(foot, foot_ok), AMBER)):
            for c in np.flatnonzero(ok):
                cv2.circle(big, (round((c + 0.5) * 772 / 192), round((row[c] + 0.5) * 434 / 108)), 2, color, -1, cv2.LINE_AA)
        array[56:490, 24:796] = big
        off1, loops1 = alone.draw(array, i)
        off2, loops2 = helped.draw(array, i)
        picture = Image.fromarray(array)
        d = ImageDraw.Draw(picture)
        d.text((28, 500), f"{t:.0f} s", WHITE, font(30, True))
        d.text((110, 510), f"mapping laps at 2 m/s, shown {FAST}x faster", GRAY, font(19))
        d.text((190, 585), f"off by {off1:.1f} m now", GRAY, font(19))
        d.text((848, 984), f"off by {off2:.1f} m now", WHITE, font(24, True))
        d.text((1080, 989), f"places recognized from an earlier lap: {loops2}", GRAY, font(19))
        out.stdin.write(np.asarray(picture).tobytes())
    out.stdin.close()
    out.wait()


if __name__ == "__main__":
    main()
