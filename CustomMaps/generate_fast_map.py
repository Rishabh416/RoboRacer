"""Generate the fast track: same floor and ducts as duct_track, long straights and wide bends.

    uv run --project roboracer_sim python CustomMaps/generate_fast_map.py

Writes CustomMaps/fast_track.obj and fast_track.png. The other tracks are not touched.

What it tests: hard braking from top speed into three half circles, and long stretches between
bare parallel ducts, where little tells the car how far along it is.
"""

from pathlib import Path

import generate_map as base
import generate_race_map

HERE = Path(__file__).resolve().parent
OBJ, PREVIEW = HERE / "fast_track.obj", HERE / "fast_track.png"
TRACK_WIDTH, DUCT_RADIUS, MARGIN = base.TRACK_WIDTH, base.DUCT_RADIUS, base.MARGIN

# (x, y, radius) of each corner in metres, driven in this order (counter-clockwise).
CORNERS = [(19.0, 10.4, 2.6),  # onto the long straight
           (0.0, 10.4, 2.0), (0.0, 6.4, 2.0),  # half circle
           (9.5, 6.4, 1.6), (9.5, 3.2, 1.6),  # half circle the other way
           (0.0, 3.2, 1.6), (0.0, 0.0, 1.6),  # and back again
           (8.0, 0.0, 6.0), (12.0, 1.6, 6.0),  # a fast bend left, then right
           (19.0, 1.6, 2.6)]
CENTER = base.rounded_corners(CORNERS)[::4]

if __name__ == "__main__":
    generate_race_map.build(CORNERS, CENTER, OBJ, PREVIEW, top_view=16.0)
