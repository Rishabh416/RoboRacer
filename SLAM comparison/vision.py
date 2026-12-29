"""FastLaps' camera tracking, made to cope with a grainy image.

Grain looks like texture. The original picks "corners" in it, cannot find them again, and leaves
them where it expected them, so they always vote for "the car kept its speed". Here a corner only
counts where the picture has clearly more structure than grain has.
"""

import cv2
import localize
import numpy as np

# Least corner strength: squared brightness change per pixel, in the direction it changes least.
# Chosen on the older tracks (duct, fast, race and twisty_track), not on the five tested here.
# There it cut the error of a step from 4-15 mm to 2-3 mm. Smoothing the image first did not help.
STRUCTURE = 1.0


class SteadyVision(localize.GuidedVision):
    def _add_keyframe(self, pose, gray, rgb, depth):
        super()._add_keyframe(pose, gray, rgb, depth)
        if len(self.pixels):
            dx, dy = (cv2.Sobel(gray, cv2.CV_32F, *d, scale=1 / 8) for d in ((1, 0), (0, 1)))
            xx, xy, yy = (cv2.blur(p, (21, 21)) for p in (dx * dx, dx * dy, dy * dy))
            weak = (xx + yy) / 2 - np.sqrt(((xx - yy) / 2) ** 2 + xy**2)
            column, row = np.rint(self.pixels).astype(int).T
            row, column = row.clip(0, gray.shape[0] - 1), column.clip(0, gray.shape[1] - 1)
            keep = weak[row, column] > STRUCTURE
            self.pixels, self.points = self.pixels[keep], self.points[keep]
