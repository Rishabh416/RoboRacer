"""What the car's camera adds to the lidar: recognizing places from pictures.

The picture is 192 x 108 pixels and the floor and walls are nearly plain, so there are no corners
to follow as in our earlier vision SLAM. But the light, the ribs and the outline of the walls make
most places look a little different, so a picture tells the car how far along the track it is.
That is just what the lidar cannot see on a straight between two parallel walls.
"""

import cv2
import numpy as np

FOCAL = 125.2  # pixels, fitted to wall outlines and lidar scans from both tracks
WIDTH, ROWS = 192, 60  # below row 60 the picture shows the car itself
REACH = 1.5  # metres ahead and behind that are searched for the matching picture
SHARPNESS = 150.0  # how fast a picture loses credit as it correlates less than the best one


def picture(image):
    """A small, light-independent version of the picture, for comparing two places."""
    gray = cv2.cvtColor(image[:ROWS], cv2.COLOR_RGB2GRAY).astype(np.float32)
    gray = np.log(cv2.GaussianBlur(gray, (3, 3), 0.7) + 6)
    gray = np.clip(gray - cv2.GaussianBlur(gray, (0, 0), 8), -0.6, 0.6)
    return cv2.resize(gray, (WIDTH // 2, ROWS // 2), interpolation=cv2.INTER_AREA)


def _turned(small, turn):
    """The middle of the picture as it would look with the car turned by ``turn`` radians."""
    shift = FOCAL / 2 * np.tan(np.clip(turn, -0.2, 0.2))
    moved = cv2.warpAffine(small, np.float32(((1, 0, shift), (0, 1, 0))), (WIDTH // 2, ROWS // 2),
                           borderMode=cv2.BORDER_REPLICATE)
    return moved[:, 14:-14].ravel()


def recognize(small, pose, pictures, places):
    """How far ahead of ``pose`` the car really is, going by pictures taken earlier.

    Returns metres forward and how uncertain that is, or None without pictures from here. Along
    a plain straight all pictures look alike; the uncertainty then comes out large by itself.
    """
    offset = places[:, :2] - pose[:2]
    c, s = np.cos(pose[2]), np.sin(pose[2])
    forward, left = offset[:, 0] * c + offset[:, 1] * s, -offset[:, 0] * s + offset[:, 1] * c
    turn = (places[:, 2] - pose[2] + np.pi) % (2 * np.pi) - np.pi
    near = np.flatnonzero((np.abs(forward) < REACH) & (np.abs(left) < 0.6) & (np.abs(turn) < 0.5))
    if len(near) < 5 or forward[near].min() > -0.5 or forward[near].max() < 0.5:
        return None
    alike = np.empty(len(near))
    for k, i in enumerate(near):
        new, old = _turned(small, turn[i]), pictures[i][:, 14:-14].ravel()
        alike[k] = new @ old / np.sqrt((new @ new) * (old @ old) + 1e-9)
    weight = np.exp(SHARPNESS * (alike - alike.max()))
    weight /= weight.sum()
    mean = weight @ forward[near]
    return mean, np.sqrt(weight @ (forward[near] - mean) ** 2 + 0.1**2)
