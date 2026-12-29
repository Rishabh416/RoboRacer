"""Part 1's driver: down the middle of an asphalt road between kerbs, by camera only.

VisionCenterline's driver finds the way ahead between two edges, hairpins included, but looks for
wood. Here it looks for asphalt instead, and treats a kerb as an edge however thin it looks: grey
gravel starts right behind the kerbs of the Red Bull Ring and must not join up with the road.
"""

import importlib.util
from pathlib import Path

import cv2
import numpy as np

_spec = importlib.util.spec_from_file_location(
    "vision_centerline", Path(__file__).resolve().parent.parent / "VisionCenterline" / "centerline.py")
centerline = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(centerline)

LIGHTNESS, COLOR = 28, 12  # how far (Lab units, 0-255) asphalt may be from the learned colour
KERB = 14  # Lab units redder than the road, or twice this lighter: a kerb


class RoadDriver(centerline.CenterlineDriver):
    def _find_floor(self, rgb, depth):
        lab = cv2.cvtColor(cv2.GaussianBlur(rgb, (5, 5), 0), cv2.COLOR_RGB2LAB).astype(np.float32)
        height, width = depth.shape
        patch = np.s_[int(0.80 * height) : int(0.97 * height), int(0.4 * width) : int(0.6 * width)]
        seen = np.median(lab[patch].reshape(-1, 3), axis=0)
        if self.floor_color is None:
            self.floor_color = seen
        difference = lab - self.floor_color
        road = (np.abs(difference[..., 0]) < LIGHTNESS) & (
            np.hypot(difference[..., 1], difference[..., 2]) < COLOR) & (depth < centerline.MAX_RANGE)
        kernel = np.ones((5, 5), np.uint8)
        mask = cv2.morphologyEx(road.astype(np.uint8), cv2.MORPH_CLOSE, kernel)
        kerb = (difference[..., 1] > KERB) | (difference[..., 0] > 2 * KERB)
        kerb = cv2.morphologyEx(kerb.astype(np.uint8), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
        mask[cv2.dilate(kerb, np.ones((3, 3), np.uint8)) > 0] = 0
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        _, labels = cv2.connectedComponents(mask, connectivity=4)
        ahead = labels[patch]
        ahead = ahead[ahead > 0]
        if not len(ahead):
            return np.zeros_like(mask)
        change = np.abs(seen - self.floor_color)
        if change[0] < LIGHTNESS and np.hypot(*change[1:]) < COLOR:
            self.floor_color = 0.7 * self.floor_color + 0.3 * seen
        return (labels == np.bincount(ahead).argmax()).astype(np.uint8)
