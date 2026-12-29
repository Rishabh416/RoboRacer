"""Drive down the middle of the road using the camera only.

    floor     learn the wood's colour from the patch ahead of the car, keep matching pixels
              that lie flat on the ground (depth image)
    edges     go up the image column by column to where the floor ends, left and right
    center    place the edges in metres (depth image) and move each half a road width inward
    drive     pure pursuit along those center points, slower for bends and short views

Each image is handled on its own: no map, no position, no stored centerline. Only the
road's colour, width and last speed carry over. Car axes: x forward, y left, origin at the rear axle.
"""

import cv2
import numpy as np

MIN_RANGE, MAX_RANGE = 0.4, 6.0  # metres of road used
COLOR_TOLERANCE = 0.13  # in colour strength (Lab a, b over lightness): wood 0.3, grey 0
DARKEST = 12  # Lab lightness (0-255) below which a pixel's colour means nothing
FLOOR_HEIGHT = 0.05  # metres above the ground where the floor ends and a barrier starts
OPENING = 1.0  # metres between two barriers that the road can pass through
MIN_EDGE_POINTS = 12  # fewer than this and the road counts as lost


class CenterlineDriver:
    def __init__(self, K, camera_to_car, wheelbase, steering_limit, top_speed=2.0,
                 lateral_acceleration=3.0):
        self.K, self.camera_to_car = np.asarray(K), np.asarray(camera_to_car)
        self.wheelbase, self.steering_limit = wheelbase, steering_limit
        self.top_speed, self.lateral_acceleration = top_speed, lateral_acceleration
        self.floor_color = None  # learned from the first image, then updated slowly
        self.rise = None  # height gained per metre of depth, for every pixel
        self.width = None  # road width in metres, measured whenever both edges show
        self.centers = np.zeros((0, 2))  # points on the middle of the road, in metres
        self.steering = self.speed = 0.0
        self.road_found = False

    def drive(self, rgb, depth):
        """One image pair (uint8 RGB, depth in metres) to (steering rad, speed m/s)."""
        self.mask = self._find_floor(rgb, depth)
        self.left_pixels, self.right_pixels = self._find_edges(self.mask, depth)
        self.left = self._to_car(self.left_pixels, depth)
        self.right = self._to_car(self.right_pixels, depth)
        self.road_found = self._find_center()
        if self.road_found:
            self._steer()
        else:
            self.speed = max(0.0, self.speed - 0.1)  # brake, holding the steering
        return self.steering, self.speed

    def _find_floor(self, rgb, depth):
        """Mask of the floor: wood coloured, flat, and connected to the ground ahead of the car."""
        lab = cv2.cvtColor(cv2.GaussianBlur(rgb, (5, 5), 0), cv2.COLOR_RGB2LAB).astype(np.float32)
        height, width = depth.shape
        patch = np.s_[int(0.80 * height) : int(0.97 * height), int(0.4 * width) : int(0.6 * width)]
        # Planks, seams and shadows differ in lightness but share one colour, so divide it out.
        lightness = np.maximum(lab[..., 0], 1)
        a, b = (lab[..., 1] - 128) / lightness, (lab[..., 2] - 128) / lightness
        seen = np.array((np.median(a[patch]), np.median(b[patch])))
        if self.floor_color is None:
            self.floor_color = seen
        mask = (
            ((a - self.floor_color[0]) ** 2 + (b - self.floor_color[1]) ** 2 < COLOR_TOLERANCE**2)
            & (lightness > DARKEST)
            & (self._height(depth) < FLOOR_HEIGHT)
            & (depth < MAX_RANGE)
        ).astype(np.uint8)
        kernel = np.ones((5, 5), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        _, labels = cv2.connectedComponents(mask)
        ahead = labels[patch]
        ahead = ahead[ahead > 0]
        if not len(ahead):
            return np.zeros_like(mask)
        # Follow slow changes in the wood, but never learn a barrier's colour.
        if np.linalg.norm(seen - self.floor_color) < COLOR_TOLERANCE:
            self.floor_color = 0.7 * self.floor_color + 0.3 * seen
        return (labels == np.bincount(ahead).argmax()).astype(np.uint8)

    def _height(self, depth):
        """Height of every pixel above the ground the car stands on, in metres."""
        up = self.camera_to_car[2]
        if self.rise is None:
            v, u = np.indices(depth.shape)
            x, y = (u - self.K[0, 2]) / self.K[0, 0], (v - self.K[1, 2]) / self.K[1, 1]
            self.rise = (up[0] * x + up[1] * y + up[2]).astype(np.float32)
        return depth * self.rise + up[3]

    def _find_edges(self, mask, depth):
        """Pixels (column, row) where the floor ends, left and right of the way ahead.

        Going up each column, the floor ends at a barrier. The way ahead is the widest gap
        between neighbouring ends. With no gap there is one barrier across the whole view, the
        outside of a bend, and the road leaves on the side where that barrier is farther away.
        """
        height, width = mask.shape
        columns = np.arange(2, width - 2, 4)
        columns = columns[mask[height - 3, columns] > 0]  # elsewhere a barrier is beside the car
        if not len(columns):
            return np.zeros((0, 2), int), np.zeros((0, 2), int)
        rows = height - 2 - np.argmin(mask[height - 3 :: -1, columns], axis=0)
        ends = np.column_stack((columns, rows))
        reach = depth[rows, columns]
        near = reach < 0.9 * MAX_RANGE  # farther is where the view stops, not the floor
        ends, reach = ends[near], reach[near]
        if len(ends) < 2:
            return ends[:0], ends[:0]
        rays = (ends[:, 0] - self.K[0, 2]) / self.K[0, 0]
        gaps = np.hypot(np.diff(rays * reach), np.diff(reach))
        if gaps.max() > OPENING:
            split = gaps.argmax() + 1
        else:
            split = 0 if reach[:5].mean() > reach[-5:].mean() else len(ends)
        return ends[:split], ends[split:]

    def _to_car(self, pixels, depth):
        """Pixels to (x forward, y left) in metres."""
        z = depth[pixels[:, 1], pixels[:, 0]].astype(np.float64)
        rays = np.column_stack(((pixels - self.K[:2, 2]) / self.K[[0, 1], [0, 1]], np.ones(len(z))))
        points = (rays * z[:, None]) @ self.camera_to_car[:3, :3].T + self.camera_to_car[:3, 3]
        return points[(z > MIN_RANGE) & (z < MAX_RANGE), :2]

    def _find_center(self):
        """Points on the middle of the road, half a width inward from each edge point.

        This holds at any angle, even for a barrier straight ahead, and one visible edge is
        enough once the width is known.
        """
        edges = [_smooth(edge) for edge in (self.left, self.right) if len(edge) >= MIN_EDGE_POINTS]
        if len(edges) == 2:
            # Straight across: from each left point to the nearest right point. Where the two
            # do not lie side by side the distance is too long, so take a low percentile.
            left, right = edges[0][0], edges[1][0]
            across = np.linalg.norm(left[:, None] - right[None], axis=2).min(axis=1)
            width = np.percentile(across, 20)
            if self.width is None:
                self.width = width if 0.3 < width < 10 else None
            elif abs(width - self.width) < 0.2 * self.width:  # it changes slowly
                self.width += 0.1 * (width - self.width)
        if self.width is None or not edges:
            return False
        self.sides = [points + normals * self.width / 2 for points, normals in edges]
        self.centers = np.concatenate(self.sides)
        return True

    def _steer(self):
        distance = 0.9 + 0.35 * self.speed
        targets = []
        for points in self.sides:  # the center point at that distance, or the closest to it
            miss = np.abs(np.hypot(*points.T) - distance)
            targets.append((miss.min(), np.median(points[miss < miss.min() + 0.15], axis=0)))
        best = min(miss for miss, _ in targets)
        self.target = np.mean([at for miss, at in targets if miss < best + 0.3], axis=0)
        curvature = 2 * self.target[1] / (self.target @ self.target)
        self.steering = float(np.clip(
            np.arctan(self.wheelbase * curvature), -self.steering_limit, self.steering_limit))
        # Slow down for the bends ahead too: the arc from the car to each center point.
        reach = np.hypot(*self.centers.T)
        ahead = self.centers[reach > distance]
        arcs = np.abs(2 * ahead[:, 1] / np.sum(ahead**2, axis=1)) if len(ahead) else np.zeros(1)
        bend = max(abs(curvature), np.percentile(arcs, 80), 1e-3)
        wanted = min(self.top_speed, np.sqrt(self.lateral_acceleration / bend), reach.max())
        self.speed = float(np.clip(wanted, self.speed - 0.1, self.speed + 0.1))


def _smooth(points, radius=0.3):
    """Edge points averaged with their neighbours, and the direction from each to the road."""
    apart = points[:, None] - points[None]
    weight = np.exp(-np.sum(apart**2, axis=2) / radius**2)
    weight /= weight.sum(axis=1, keepdims=True)
    middle = weight @ points
    x, y = points.T
    xx, yy = weight @ x**2 - middle[:, 0] ** 2, weight @ y**2 - middle[:, 1] ** 2
    xy = weight @ (x * y) - middle[:, 0] * middle[:, 1]
    angle = 0.5 * np.arctan2(2 * xy, xx - yy)  # along the edge
    normal = np.column_stack((-np.sin(angle), np.cos(angle)))
    # The car sees the edge from the road, so the road is on the car's side of it.
    return middle, normal * np.where(np.sum(normal * middle, axis=1) > 0, -1, 1)[:, None]
