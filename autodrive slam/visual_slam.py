"""Feature-based visual SLAM from the car's camera alone: python visual_slam.py icra

The usual ORB-SLAM steps: ORB features, a first map from two views, tracking against the map (PnP),
keyframes, new points by triangulation, local bundle adjustment, relocalization, and a new map when
it stays lost. It gets the pictures and the camera's focal length, nothing else. One camera cannot
measure size, so every map has its own unknown scale."""

import sys

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix

import outline
from film import HERE
from vision_slam import pictures

EVERY = 2  # of the 50 pictures a second, so 25 a second like an ordinary camera
ZOOM = 4  # the pictures are only 192 x 108
K = np.array([[outline.FOCAL * ZOOM, 0, 95.5 * ZOOM], [0, outline.FOCAL * ZOOM, 53.5 * ZOOM], [0, 0, 1.0]])
FEATURES, ALIKE, NEAR = 1000, 64, 40  # per picture; largest descriptor distance; pixels searched around a prediction
FIRST, KEEP = 50, 15  # points needed to start a map and to stay tracked
MOST = None  # points a bundle adjustment may move (no limit)
PATIENCE = 25  # pictures it tries to find itself again before starting a new map
MASK = np.zeros((108, 192), np.uint8)
MASK[:58] = 255
MASK[34:, 76:116] = 0  # the car itself
MASK = cv2.resize(MASK, None, fx=ZOOM, fy=ZOOM, interpolation=cv2.INTER_NEAREST)


def apart(a, b):
    """Squared distances between two sets of points."""
    a, b = np.asarray(a, np.float32), np.asarray(b, np.float32)
    return np.maximum((a * a).sum(1)[:, None] + (b * b).sum(1) - 2 * a @ b.T, 0)


def features(image, orb=cv2.ORB_create(FEATURES, 1.2, 8, fastThreshold=7)):
    gray = cv2.resize(cv2.cvtColor(image, cv2.COLOR_RGB2GRAY), None, fx=ZOOM, fy=ZOOM, interpolation=cv2.INTER_CUBIC)
    spots, looks = orb.detectAndCompute(gray, MASK)
    if looks is None:
        return np.zeros((0, 2)), np.zeros((0, 32), np.uint8)
    return np.array([s.pt for s in spots]), looks


def match(spots_a, looks_a, spots_b, looks_b, radius):
    """Pairs (a, b) that look alike, lie within ``radius`` and are each other's best."""
    if not len(looks_a) or not len(looks_b):
        return np.zeros((0, 2), int)
    far = apart(np.unpackbits(looks_a, axis=1), np.unpackbits(looks_b, axis=1))  # bits that differ
    far[apart(spots_a, spots_b) > min(radius, 1e4) ** 2] = 999
    best = far.argmin(1)
    a = np.arange(len(far))
    low = far[a, best]
    others = far.copy()
    # A second-best at nearly the same pixel is the same corner seen at another size, not a rival.
    others[apart(spots_b, spots_b)[best] < 36] = 999
    ok = (low < ALIKE) & (low < 0.85 * others.min(1)) & (far.argmin(0)[best] == a)
    return np.column_stack((a[ok], best[ok]))


def project(R, t, points):
    p = points @ R.T + t
    z = np.where(np.abs(p[:, 2]) < 1e-9, 1e-9, p[:, 2])
    return np.column_stack((K[0, 0] * p[:, 0] / z + K[0, 2], K[1, 1] * p[:, 1] / z + K[1, 2])), p[:, 2]


def triangulate(pose_a, pose_b, a, b, least=1.0):
    """Points from two views, and which are sound (in front, fit both views, ``least`` degrees apart)."""
    if not len(a):
        return np.zeros((0, 3)), np.zeros(0, bool)
    h = cv2.triangulatePoints(K @ np.column_stack(pose_a), K @ np.column_stack(pose_b), a.T, b.T)
    points = (h[:3] / np.where(np.abs(h[3]) < 1e-12, 1e-12, h[3])).T
    ok = np.isfinite(points).all(1)
    rays = []
    for (R, t), seen in ((pose_a, a), (pose_b, b)):
        spot, ahead = project(R, t, points)
        ok &= (ahead > 0) & (np.linalg.norm(spot - seen, axis=1) < 4)
        rays.append(points + R.T @ t)
    cos = (rays[0] * rays[1]).sum(1) / np.maximum(np.linalg.norm(rays[0], axis=1) * np.linalg.norm(rays[1], axis=1), 1e-12)
    return points, ok & (cos < np.cos(np.radians(least)))


class Map:
    def __init__(self):
        self.points, self.looks, self.alive = np.zeros((0, 3)), np.zeros((0, 32), np.uint8), np.zeros(0, bool)
        self.found, self.tried = np.zeros(0), np.zeros(0)
        self.keys = []  # [R, t, spots, looks, point of each spot or -1, picture number]

    def add(self, points, looks):
        first, n = len(self.points), len(points)
        self.points = np.vstack((self.points, points))
        self.looks = np.vstack((self.looks, looks))
        self.alive = np.r_[self.alive, np.ones(n, bool)]
        self.found, self.tried = np.r_[self.found, np.ones(n)], np.r_[self.tried, np.ones(n)]
        return np.arange(first, first + n)


class VisualSLAM:
    def __init__(self):
        self.maps, self.map, self.first = [], None, None
        self.pose = self.step = None
        self.lost, self.number = 0, -1

    def update(self, image):
        """State, pose (world to camera, or None), spots, and which of them are matched to the map."""
        self.number += 1
        spots, looks = features(image)
        used = np.full(len(spots), -1)
        if self.map is None:
            return self._start(spots, looks), self.pose, spots, used
        guess = (self.step[0] @ self.pose[0], self.step[0] @ self.pose[1] + self.step[1]) if not self.lost else None
        pose, used = self._track(guess, spots, looks) if guess else self._relocalize(spots, looks)
        if pose is None:
            self.lost += 1
            if self.lost > PATIENCE:
                self.map, self.first, self.pose = None, None, None
            return "lost", None, spots, used
        if self.lost:
            self.step = (np.eye(3), np.zeros(3))
        else:
            turn = pose[0] @ self.pose[0].T
            self.step = (turn, pose[1] - turn @ self.pose[1])
        self.pose, self.lost = pose, 0
        key = self.map.keys[-1]
        if self.number - key[5] >= 3 and ((used >= 0).sum() < 0.75 * (key[4] >= 0).sum() or self.number - key[5] >= 20):
            self._keyframe(spots, looks, used)
        return "tracking", self.pose, spots, used

    def _start(self, spots, looks):
        """The first two views: motion from the essential matrix or, for a flat scene, a homography."""
        if self.first is None or self.number - self.first[2] > 40:
            self.first = (spots, looks, self.number) if len(spots) >= FIRST else None
            return "starting"
        a, b, _ = self.first
        pairs = match(a, b, spots, looks, 100)
        if len(pairs) < FIRST:
            self.first = None
            return "starting"
        p, q = a[pairs[:, 0]], spots[pairs[:, 1]]
        if np.median(np.linalg.norm(p - q, axis=1)) < 8:
            return "starting"
        moves = []
        E, _ = cv2.findEssentialMat(p, q, K, cv2.RANSAC, 0.999, 2.0)
        if E is not None and E.shape == (3, 3):
            one, two, t = cv2.decomposeEssentialMat(E)
            moves += [(R, s * t.ravel()) for R in (one, two) for s in (1, -1)]
        H, _ = cv2.findHomography(p, q, cv2.RANSAC, 3.0)
        if H is not None:
            _, turns, shifts, _ = cv2.decomposeHomographyMat(H, K)
            moves += [(R, t.ravel() / np.linalg.norm(t)) for R, t in zip(turns, shifts) if np.linalg.norm(t) > 1e-6]
        still = (np.eye(3), np.zeros(3))
        tried = [(*triangulate(still, m, p, q), m) for m in moves]
        if not tried:
            return "starting"
        points, ok, move = max(tried, key=lambda x: x[1].sum())
        if ok.sum() < max(FIRST, 0.5 * len(pairs)):
            return "starting"
        size = np.median(points[ok, 2])
        points, move = points / size, (move[0], move[1] / size)
        self.map = made = Map()
        self.maps.append(made)
        ids = made.add(points[ok], looks[pairs[ok, 1]])
        for pose, where, look, column, number in ((still, a, b, 0, self.first[2]), (move, spots, looks, 1, self.number)):
            has = np.full(len(where), -1)
            has[pairs[ok, column]] = ids
            made.keys.append([*pose, where, look, has, number])
        self._adjust()
        self.pose = tuple(made.keys[-1][:2])
        n = self.number - self.first[2]
        turn, _ = cv2.Rodrigues(self.pose[0])
        self.step = (cv2.Rodrigues(turn / n)[0], self.pose[1] / n)
        self.lost = 0
        return "tracking"

    def _solve(self, guess, ids, seen):
        if len(ids) < KEEP:
            return None, None
        points = self.map.points[ids]
        start = (cv2.Rodrigues(guess[0])[0], guess[1].reshape(3, 1).copy()) if guess else (None, None)
        ok, turn, shift, good = cv2.solvePnPRansac(
            points, seen, K, None, *start, useExtrinsicGuess=guess is not None, iterationsCount=200, reprojectionError=6.0)
        if not ok or good is None or len(good) < KEEP:
            return None, None
        good = good.ravel()
        turn, shift = cv2.solvePnPRefineLM(points[good], seen[good], K, None, turn, shift)
        pose = cv2.Rodrigues(turn)[0], shift.ravel()
        spot, ahead = project(*pose, points)
        good = (np.linalg.norm(spot - seen, axis=1) < 6) & (ahead > 0)
        return (pose, good) if good.sum() >= KEEP else (None, None)

    def _track(self, guess, spots, looks):
        m = self.map
        near = np.unique(np.concatenate([k[4] for k in m.keys[-10:]]))
        near = near[near >= 0]
        near = near[m.alive[near]]
        spot, ahead = project(*guess, m.points[near])
        inside = (ahead > 0) & (spot > 0).all(1) & (spot[:, 0] < 192 * ZOOM) & (spot[:, 1] < 58 * ZOOM)
        near, spot = near[inside], spot[inside]
        used = np.full(len(spots), -1)
        for radius in (NEAR, 2 * NEAR):
            pairs = match(spot, m.looks[near], spots, looks, radius)
            pose, good = self._solve(guess, near[pairs[:, 0]], spots[pairs[:, 1]])
            if pose is not None:
                used[pairs[good, 1]] = near[pairs[good, 0]]
                m.tried[near] += 1
                m.found[used[used >= 0]] += 1
                return pose, used
        return None, used

    def _relocalize(self, spots, looks):
        used = np.full(len(spots), -1)
        for key in self.map.keys[::-1][:30]:
            has = np.flatnonzero(key[4] >= 0)
            pairs = match(key[2][has], key[3][has], spots, looks, 1e9)
            ids = key[4][has][pairs[:, 0]]
            pose, good = self._solve(None, ids, spots[pairs[:, 1]])
            if pose is not None:
                used[pairs[good, 1]] = ids[good]
                return pose, used
        return None, used

    def _keyframe(self, spots, looks, used):
        m, used = self.map, used.copy()
        for key in m.keys[-1:-4:-1]:
            free, theirs = np.flatnonzero(used < 0), np.flatnonzero(key[4] < 0)
            pairs = match(key[2][theirs], key[3][theirs], spots[free], looks[free], 100)
            i, j = theirs[pairs[:, 0]], free[pairs[:, 1]]
            points, ok = triangulate(key[:2], self.pose, key[2][i], spots[j])
            ids = m.add(points[ok], looks[j[ok]])
            key[4][i[ok]], used[j[ok]] = ids, ids
        m.keys.append([*self.pose, spots, looks, used, self.number])
        m.alive &= (m.found / m.tried > 0.25) | (m.tried < 8)
        self._adjust()
        self.pose = tuple(m.keys[-1][:2])

    def _adjust(self, window=6):
        """Local bundle adjustment: the last keyframes and the points they see, the oldest two held."""
        m = self.map
        keys = m.keys[-window - 2:]
        held = min(2, len(keys) - 1)
        rows = [(k, p, *key[2][s]) for k, key in enumerate(keys) for s, p in enumerate(key[4]) if p >= 0 and m.alive[p]]
        if not rows:
            return
        rows = np.array(rows)
        k, seen = rows[:, 0].astype(int), rows[:, 2:]
        ids, p, times = np.unique(rows[:, 1].astype(int), return_inverse=True, return_counts=True)
        many = times[p] > 1
        if MOST and (times > 1).sum() > MOST:  # those seen most often
            many &= np.isin(p, np.argsort(-times, kind="stable")[:MOST])
        k, seen, p = k[many], seen[many], p[many]
        if len(k) < 20:
            return
        free = len(keys) - held
        x0 = np.concatenate([np.r_[cv2.Rodrigues(key[0])[0].ravel(), key[1]] for key in keys[held:]] + [m.points[ids].ravel()])
        fixed = np.array([np.r_[cv2.Rodrigues(key[0])[0].ravel(), key[1]] for key in keys[:held]])

        def miss(x):
            poses = np.vstack((fixed, x[:6 * free].reshape(-1, 6)))
            turns = np.array([cv2.Rodrigues(q[:3])[0] for q in poses])
            c = np.einsum("nij,nj->ni", turns[k], x[6 * free:].reshape(-1, 3)[p]) + poses[k, 3:]
            z = np.maximum(c[:, 2], 1e-3)
            return np.column_stack((K[0, 0] * c[:, 0] / z + K[0, 2], K[1, 1] * c[:, 1] / z + K[1, 2])).ravel() - seen.ravel()

        shape = lil_matrix((2 * len(k), len(x0)), dtype=int)
        r = np.arange(len(k))
        for axis in range(2):
            moving = k >= held
            for c in range(6):
                shape[2 * r[moving] + axis, 6 * (k[moving] - held) + c] = 1
            for c in range(3):
                shape[2 * r + axis, 6 * free + 3 * p + c] = 1
        x = least_squares(miss, x0, jac_sparsity=shape, loss="huber", f_scale=2.5, x_scale="jac", max_nfev=8).x
        if not np.isfinite(x).all():
            return
        for key, q in zip(keys[held:], x[:6 * free].reshape(-1, 6)):
            key[0], key[1] = cv2.Rodrigues(q[:3])[0], q[3:].copy()
        m.points[ids] = x[6 * free:].reshape(-1, 3)
        far = np.linalg.norm(miss(x).reshape(-1, 2), axis=1) > 8
        for a, b in zip(k[far], ids[p[far]]):
            keys[a][4][keys[a][4] == b] = -1


def main():
    from make_map import truth
    track = sys.argv[1]
    folder = HERE / "output" / track
    cv2.setRNGSeed(int(sys.argv[2]) if len(sys.argv) > 2 else 0)
    made, state, where, which, spots, ends, used = VisualSLAM(), [], [], [], [], [], []
    for number, (image, _) in enumerate(pictures(folder / "mapping_laps.npz")):
        if number % EVERY:
            continue
        if number % 400 == 0:
            print(number, len(made.maps), flush=True)
        word, pose, spot, use = made.update(image)
        state.append(word)
        which.append(len(made.maps) - 1 if made.map is not None and pose is not None else -1)
        where.append(-pose[0].T @ pose[1] if pose is not None else np.full(3, np.nan))
        spots.append(spot)
        used.append(use >= 0)
        ends.append(len(spot))
    state = np.array(state)
    true = truth(folder / "mapping_laps.npz")[0][::EVERY, :2]
    gone = np.r_[0, np.cumsum(np.hypot(*np.diff(true, axis=0).T))]
    which = np.array(which)
    print(f"{track}: {len(made.maps)} maps; " + ", ".join(f"{s} {100 * (state == s).mean():.0f}%" for s in ("tracking", "lost", "starting")))
    for i in range(len(made.maps)):
        on = np.flatnonzero(which == i)
        print(f"  map {i}: from {gone[on[0]]:.1f} to {gone[on[-1]]:.1f} m driven, {len(made.maps[i].keys)} keyframes, {made.maps[i].alive.sum()} points")
    keep = [m.alive for m in made.maps]
    if keep:
        name = "visual_slam.npz" if len(sys.argv) < 3 else f"visual_slam_{sys.argv[2]}.npz"
        np.savez_compressed(folder / name, state=state, where=np.array(where), which=which, true=true, gone=gone,
                            spots=np.vstack(spots).astype(np.float32), ends=np.cumsum(ends), used=np.concatenate(used),
                            points=np.vstack([m.points[k] for m, k in zip(made.maps, keep)] or [np.zeros((0, 3))]),
                            point_map=np.concatenate([np.full(k.sum(), i) for i, k in enumerate(keep)] or [[]]))


if __name__ == "__main__":
    main()
