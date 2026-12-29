"""Generate the race-test track: same floor and ducts as duct_track, a harder layout.

    uv run --project roboracer_sim python CustomMaps/generate_race_map.py

Writes CustomMaps/race_track.obj and race_track.png. duct_track is not touched.

What makes it hard for localization:
  * a long straight between bare parallel ducts: little to fix forward motion by
  * a half circle of constant radius: a laser scan looks the same all the way round it
  * four equal switchbacks side by side: different places that look alike
  * a chicane and a right-angle bend: fast turning, short sight lines
"""

from pathlib import Path

import generate_map as base
import numpy as np
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
OBJ, PREVIEW = HERE / "race_track.obj", HERE / "race_track.png"
TRACK_WIDTH, DUCT_RADIUS = base.TRACK_WIDTH, base.DUCT_RADIUS
MARGIN = base.MARGIN

# (x, y, radius) of each corner in metres, driven in this order (counter-clockwise).
CORNERS = [(18.6, 12.0, 1.6),  # onto the long straight
           (-1.6, 12.0, 3.6), (-1.6, 4.8, 3.6),  # half circle of constant radius
           (5.4, 4.8, 1.3),  # right angle into the switchbacks
           (5.4, 9.3, 1.3), (8.0, 9.3, 1.3),  # four equal switchbacks
           (8.0, 2.0, 1.3), (10.6, 2.0, 1.3),
           (10.6, 9.3, 1.3), (13.2, 9.3, 1.3),
           (13.2, 2.0, 1.3), (15.8, 2.0, 1.3),
           (15.8, 5.6, 1.3), (18.6, 7.4, 1.3)]  # chicane back to the straight
CENTER = base.rounded_corners(CORNERS)[::4]


def build(corners, center, obj, preview, top_view):
    # The generator reads its layout from these module-level names.
    base.CORNERS, base.CENTER, base.OBJ, base.PREVIEW = corners, center, obj, preview
    base.TOP_VIEW = top_view
    base.main()
    path, normal, length = base.closed_curve(center, 0.05)
    # Lanes that lie side by side must not share or cut into each other's ducts.
    apart = np.arange(len(path)) * length / len(path)
    pairs = cKDTree(path).query_pairs(3.2, output_type="ndarray")
    along = np.abs(apart[pairs[:, 0]] - apart[pairs[:, 1]])
    pairs = pairs[np.minimum(along, length - along) > 6]
    gap = np.linalg.norm(path[pairs[:, 0]] - path[pairs[:, 1]], axis=1)
    need = TRACK_WIDTH + 4 * DUCT_RADIUS
    print(f"closest neighbouring lanes {gap.min():.2f} m apart (needs {need:.2f} m)")


if __name__ == "__main__":
    build(CORNERS, CENTER, OBJ, PREVIEW, top_view=16.5)
