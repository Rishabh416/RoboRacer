"""Drive down the middle of the road using the camera only.

    asphalt   learn the road colour from the patch ahead of the car, keep matching pixels
    edges     scan the image row by row for the left and right ends of the asphalt
    center    place the edges in metres (depth image) and fit one curve midway between them
    drive     pure pursuit along that curve, slower for bends and short views

Each image is handled on its own: no map, no position, no stored centerline. Only the
road's colour, width and last speed carry over. Car axes: x forward, y left, origin at the rear axle.
"""

import cv2
import numpy as np

MIN_RANGE, MAX_RANGE = 0.4, 6.0  # metres of road used
LIGHTNESS_TOLERANCE, COLOR_TOLERANCE = 28, 12  # Lab units (0-255)
MIN_EDGE_POINTS = 12  # fewer than this and the road counts as lost


class CenterlineDriver:
    def __init__(self, K, camera_to_car, wheelbase, steering_limit, top_speed=2.0,
                 lateral_acceleration=3.0):
        self.K, self.camera_to_car = np.asarray(K), np.asarray(camera_to_car)
        self.wheelbase, self.steering_limit = wheelbase, steering_limit
        self.top_speed, self.lateral_acceleration = top_speed, lateral_acceleration
        self.road_color = None  # learned from the first image, then updated slowly
        self.width = None  # road width in metres, measured whenever both edges show
        self.curve = np.zeros(3)  # center: y = c0 + c1 x + c2 x^2
        self.steering = self.speed = 0.0
        self.road_found = False

    def drive(self, rgb, depth):
        """One image pair (uint8 RGB, depth in metres) to (steering rad, speed m/s)."""
        self.mask = self._find_asphalt(rgb, depth)
        self.left_pixels, self.right_pixels = self._find_edges(self.mask)
        self.left = self._to_car(self.left_pixels, depth)
        self.right = self._to_car(self.right_pixels, depth)
        self.road_found = self._fit_center()
        if self.road_found:
            self._steer()
        else:
            self.speed = max(0.0, self.speed - 0.1)  # brake, holding the steering
        return self.steering, self.speed

    def _find_asphalt(self, rgb, depth):
        """Mask of the road: right colour, and connected to the ground ahead of the car."""
        lab = cv2.cvtColor(cv2.GaussianBlur(rgb, (5, 5), 0), cv2.COLOR_RGB2LAB).astype(np.float32)
        height, width = depth.shape
        patch = np.s_[int(0.80 * height) : int(0.97 * height), int(0.4 * width) : int(0.6 * width)]
        seen = np.median(lab[patch].reshape(-1, 3), axis=0)
        if self.road_color is None:
            self.road_color = seen
        difference = np.abs(lab - self.road_color)
        mask = (
            (difference[..., 0] < LIGHTNESS_TOLERANCE)
            & (np.hypot(difference[..., 1], difference[..., 2]) < COLOR_TOLERANCE)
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
        # Follow the light (banking alone changes it a lot), but only while the patch
        # still looks like road, so a kerb or grass is never learned.
        lightness, *color = np.abs(seen - self.road_color)
        if lightness < LIGHTNESS_TOLERANCE and np.hypot(*color) < COLOR_TOLERANCE:
            self.road_color = 0.7 * self.road_color + 0.3 * seen
        return (labels == np.bincount(ahead).argmax()).astype(np.uint8)

    def _find_edges(self, mask):
        """Pixels (column, row) where the asphalt ends, left and right, going up the image."""
        height, width = mask.shape
        middle, left, right = width // 2, [], []
        for row in range(height - 2, 0, -2):
            road = np.flatnonzero(mask[row])
            if not len(road):
                break
            # The stretch of road nearest to where the row below had its middle.
            start = road[np.abs(road - middle).argmin()]
            gaps = np.flatnonzero(mask[row] == 0)
            split = np.searchsorted(gaps, start)
            first = gaps[split - 1] + 1 if split else 0
            last = gaps[split] - 1 if split < len(gaps) else width - 1
            # An end at the image border is where the view stops, not the road.
            if first > 3:
                left.append((first, row))
            if last < width - 4:
                right.append((last, row))
            middle = (first + last) // 2
        return np.array(left, int).reshape(-1, 2), np.array(right, int).reshape(-1, 2)

    def _to_car(self, pixels, depth):
        """Pixels to (x forward, y left) in metres."""
        z = depth[pixels[:, 1], pixels[:, 0]].astype(np.float64)
        rays = np.column_stack(((pixels - self.K[:2, 2]) / self.K[[0, 1], [0, 1]], np.ones(len(z))))
        points = (rays * z[:, None]) @ self.camera_to_car[:3, :3].T + self.camera_to_car[:3, 3]
        return points[(z > MIN_RANGE) & (z < MAX_RANGE), :2]

    def _fit_center(self):
        """Fit the center curve with the left edge half a width to one side, right to the other.

        Fitting both edges together means one visible edge is enough once the width is known.
        """
        if len(self.left) + len(self.right) < MIN_EDGE_POINTS:
            return False
        both = min(len(self.left), len(self.right)) >= MIN_EDGE_POINTS
        if self.width is None and not both:
            return False
        x, y = np.concatenate((self.left, self.right)).T
        side = np.repeat((0.5, -0.5), (len(self.left), len(self.right)))
        weight, curve = np.ones(len(x)), self.curve
        for _ in range(5):
            # A road at an angle to the car is wider along y than straight across.
            slant = np.sqrt(1 + np.clip(curve[1] + 2 * curve[2] * x, -2, 2) ** 2)
            A = np.column_stack((np.ones_like(x), x, x**2, side * slant)) * weight[:, None]
            b = y * weight
            if self.width is not None:  # the road's width changes slowly
                A = np.vstack((A, (0, 0, 0, 10.0)))
                b = np.append(b, 10.0 * self.width)
            *curve, width = np.linalg.lstsq(A, b, rcond=None)[0]
            curve = np.array(curve)
            error = y - (curve[0] + curve[1] * x + curve[2] * x**2 + side * slant * width)
            weight = 1 / np.maximum(1, np.abs(error) / 0.05)  # play down stray points
        if not 0.3 < width < 10 or abs(curve[0]) > width:  # the car must be on the road
            return False
        self.curve, self.view = curve, x.max()
        if both:
            self.width = width
        return True

    def center(self, x):
        return self.curve[0] + self.curve[1] * x + self.curve[2] * x**2

    def _steer(self):
        distance = 0.9 + 0.35 * self.speed
        x = np.linspace(0, distance, 50)
        self.target = np.array([x, self.center(x)]).T[
            np.abs(np.hypot(x, self.center(x)) - distance).argmin()
        ]
        curvature = 2 * self.target[1] / (self.target @ self.target)
        self.steering = float(np.clip(
            np.arctan(self.wheelbase * curvature), -self.steering_limit, self.steering_limit))
        bend = max(abs(curvature), abs(2 * self.curve[2]), 1e-3)
        wanted = min(self.top_speed, np.sqrt(self.lateral_acceleration / bend), self.view)
        self.speed = float(np.clip(wanted, self.speed - 0.1, self.speed + 0.1))
