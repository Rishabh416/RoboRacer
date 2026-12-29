"""Video of the feature-based visual SLAM and where it fails: python visual_film.py icra

Needs visual_slam.py first. One camera cannot tell size or where it starts, so each separate map is
placed with the true path of its first 3 m. After that nothing is corrected. The true path is used
for nothing else. Writes output/<track>/visual_slam.mp4."""

import subprocess
import sys
from multiprocessing import Pool

import cv2
import numpy as np
from PIL import Image, ImageDraw

import outline
from film import AMBER, BACK, CYAN, GRAY, GREEN, HERE, PANEL, WHITE, font
from vision_slam import pictures
from visual_slam import EVERY, KEEP

FAST, FPS = 2, 30
RED, DIM = (255, 92, 92), (120, 128, 140)
COLORS = [CYAN, (250, 204, 84), (190, 140, 255), (110, 220, 140), (255, 150, 90), (240, 130, 200), (120, 170, 255)]
MAP, CHART = (844, 80, 1896, 960), (90, 660, 790, 1000)
S = {}


def ground(p):
    """Seen from above, as complex numbers: the camera's tilt is known, so its first view gives level."""
    c, s = np.cos(outline.TILT), np.sin(outline.TILT)
    return (p[:, 2] * c - p[:, 1] * s) - 1j * p[:, 0]


def placed(own, true):
    a, b = own - own.mean(), true - true.mean()
    grow = (a.conj() @ b) / max((a.conj() @ a).real, 1e-12)
    return lambda p: (p - own.mean()) * grow + true.mean()


def setup(track):
    folder = HERE / "output" / track
    seen = list(pictures(folder / "mapping_laps.npz"))
    d = dict(np.load(folder / "visual_slam.npz"))
    clock = np.cumsum([t for _, t in seen])[::EVERY]
    true, gone, which = d["true"] @ [1, 1j], d["gone"], d["which"]
    where = np.full(len(true), np.nan + 0j)
    own = ground(d["where"])
    points = []
    for m in range(which.max() + 1):
        on = np.flatnonzero(which == m)
        begin = on[gone[on] <= gone[on[0]] + 3]
        put = placed(own[begin], true[begin])
        where[on] = put(own[on])
        points.append(put(ground(d["points"][d["point_map"] == m])))
    xy = np.column_stack((true.real, true.imag))
    low, high = xy.min(0) - 3.5, xy.max(0) + 3.5
    room = np.array((MAP[2] - MAP[0], MAP[3] - MAP[1]))
    scale = (room / (high - low)).min()
    low = low - (room / scale - (high - low)) / 2
    used = np.array([u.sum() for u in np.split(d["used"], d["ends"][:-1])])
    S.update(d=d, folder=folder, seen=[i for i, _ in seen[::EVERY]], clock=clock, true=true, where=where, which=which,
             low=low, scale=scale, used=used, points=points, gone=gone, state=d["state"], base=background(track))


def pixels(z):
    x = np.nan_to_num((z.real - S["low"][0]) * S["scale"], nan=-999)
    y = np.nan_to_num(MAP[3] - MAP[1] - (z.imag - S["low"][1]) * S["scale"], nan=-999)
    return np.rint(np.clip(np.column_stack((x, y)), -9999, 9999)).astype(np.int32)


def height(v):
    return CHART[3] - np.clip(v, 0, 150) / 150 * (CHART[3] - CHART[1])


def background(track):
    base = Image.new("RGB", (1920, 1080), BACK)
    d = ImageDraw.Draw(base)
    for box in ((12, 12, 808, 560), (12, 572, 808, 1068), (832, 12, 1908, 1068)):
        d.rounded_rectangle(box, 10, PANEL)
    d.text((28, 20), f"{track.upper()} 2026: the car's camera and its ORB features", WHITE, font(21, True))
    d.text((848, 22), "Visual SLAM, camera only, nothing corrected", WHITE, font(30, True))
    d.text((28, 582), "Features matched to the map", WHITE, font(24, True))
    d.text((400, 589), f"under {KEEP} it is lost", RED, font(18))
    x = 848
    for color, words in ((DIM, "true path"), (CYAN, "where it thinks the car is (new color = new map)"), (RED, "lost here")):
        d.ellipse((x, 1034, x + 12, 1046), color)
        d.text((x + 18, 1027), words, GRAY, font(18))
        x += 46 + d.textlength(words, font(18))
    d.text((848, 1000), "Each new map is given the true place, direction and size for its first 3 m.", GRAY, font(18))
    for v in (0, 50, 100, 150):
        d.line((CHART[0], height(v), CHART[2], height(v)), (52, 60, 72), 1)
        d.text((CHART[0] - 44, height(v) - 12), str(v), GRAY, font(18))
    d.line((CHART[0], height(KEEP), CHART[2], height(KEEP)), RED, 1)
    return np.array(base)


def frame(t):
    clock, state, which, d = S["clock"], S["state"], S["which"], S["d"]
    i = min(int(np.searchsorted(clock, t)), len(clock) - 1)
    array = S["base"].copy()
    big = cv2.resize(S["seen"][i], (772, 434), interpolation=cv2.INTER_CUBIC)
    a, b = (d["ends"][i - 1] if i else 0), d["ends"][i]
    for (x, y), used in zip(d["spots"][a:b], d["used"][a:b]):
        at = (round((x / 768) * 772), round((y / 432) * 434))
        if used:
            cv2.circle(big, at, 5, GREEN, 2, cv2.LINE_AA)
        else:
            cv2.circle(big, at, 1, DIM, -1)
    array[56:490, 24:796] = big
    view = array[MAP[1]:MAP[3], MAP[0]:MAP[2]]
    cv2.polylines(view, [pixels(S["true"])], False, (60, 68, 80), 2, cv2.LINE_AA)
    cv2.polylines(view, [pixels(S["true"][:i + 1])], False, DIM, 2, cv2.LINE_AA)
    spots = pixels(S["true"])
    bad = state != "tracking"
    for k in np.flatnonzero(bad[1:i + 1]):
        cv2.line(view, tuple(map(int, spots[k])), tuple(map(int, spots[k + 1])), RED, 5, cv2.LINE_AA)
    for m in range(which[:i + 1].max() + 1):
        on = np.flatnonzero(which[:i + 1] == m)
        color = COLORS[m % len(COLORS)]
        for spot in pixels(S["where"][on]):
            cv2.circle(view, tuple(map(int, spot)), 3, color, -1, cv2.LINE_AA)
    cv2.circle(view, tuple(map(int, spots[i])), 10, WHITE, 2, cv2.LINE_AA)
    if which[i] >= 0:
        cv2.circle(view, tuple(map(int, pixels(S["where"][i:i + 1])[0])), 9, COLORS[which[i] % len(COLORS)], -1, cv2.LINE_AA)
    x = np.rint(CHART[0] + clock / clock[-1] * (CHART[2] - CHART[0])).astype(int)
    for k in np.flatnonzero(bad[1:i + 1]) + 1:
        cv2.rectangle(array, (int(x[k - 1]), CHART[1]), (int(x[k]), CHART[3]), (88, 40, 46), -1)
    line = np.column_stack((x, np.rint(height(S["used"])).astype(int)))[:i + 1]
    cv2.polylines(array, [line.astype(np.int32)], False, GREEN, 2, cv2.LINE_AA)
    picture = Image.fromarray(array)
    p = ImageDraw.Draw(picture)
    p.text((28, 500), f"{t:.0f} s", WHITE, font(30, True))
    p.text((110, 510), f"{S['gone'][i]:.0f} m driven, shown {FAST}x faster. Green = matched to the map", GRAY, font(19))
    p.text((28, 1025), f"{S['used'][i]} of {b - a} features matched now", WHITE, font(20))
    if state[i] == "tracking":
        off = abs(S["where"][i] - S["true"][i])
        p.text((848, 68), f"tracking on map {which[i] + 1}, off by {off:.1f} m", COLORS[which[i] % len(COLORS)], font(24, True))
    else:
        p.text((848, 68), "LOST: too few features match" if state[i] == "lost" else "trying to start a new map", RED, font(24, True))
    p.text((1540, 68), f"had to start over {max(which[:i + 1].max(), 0)} times so far", GRAY, font(22))
    return np.asarray(picture).tobytes()


def main():
    setup(sys.argv[1])
    clock, state = S["clock"], S["state"]
    off = np.abs(S["where"] - S["true"])
    for m in range(S["which"].max() + 1):
        on = np.flatnonzero(S["which"] == m)
        past = [f"{S['gone'][on[np.argmax(off[on] > e)]] - S['gone'][on[0]]:.1f} m" if (off[on] > e).any() else "never" for e in (0.5, 1, 2)]
        print(f"map {m + 1}: {S['gone'][on[0]]:.1f}-{S['gone'][on[-1]]:.1f} m, at {S['true'][on[0]]:.1f} to {S['true'][on[-1]]:.1f}, "
              f"end off {off[on[-1]]:.1f} m, over 0.5/1/2 m after {past}")
    times = np.r_[np.arange(0, clock[-1], FAST / FPS), np.full(2 * FPS, clock[-1])]
    if len(sys.argv) > 2:  # single pictures, to check the layout
        for t in sys.argv[3:]:
            Image.frombytes("RGB", (1920, 1080), frame(float(t))).save(f"{sys.argv[2]}/f_{t}.png")
        return
    out = subprocess.Popen(
        ["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "1920x1080", "-r", str(FPS),
         "-i", "-", "-c:v", "libx264", "-preset", "fast", "-crf", "24", "-pix_fmt", "yuv420p",
         "-movflags", "+faststart", str(S["folder"] / "visual_slam.mp4")], stdin=subprocess.PIPE)
    sys.path.insert(0, str(HERE))  # the helpers must find this folder's race.py first
    with Pool(4, setup, (sys.argv[1],)) as pool:
        for data in pool.imap(frame, times, chunksize=4):
            out.stdin.write(data)
    out.stdin.close()
    if out.wait():
        raise SystemExit("ffmpeg failed")


if __name__ == "__main__":
    main()
