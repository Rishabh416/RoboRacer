"""Generate the twisty track: same floor and ducts as duct_track, one bend after another.

    uv run --project roboracer_sim python CustomMaps/generate_twisty_map.py

Writes CustomMaps/twisty_track.obj and twisty_track.png. The other tracks are not touched.

What it tests: quick changes between left and right, where the car is always turning, braking
or speeding up, and short sight lines. No straight is longer than about 3 m.
"""

from pathlib import Path

import generate_map as base
import generate_race_map

HERE = Path(__file__).resolve().parent
OBJ, PREVIEW = HERE / "twisty_track.obj", HERE / "twisty_track.png"
TRACK_WIDTH, DUCT_RADIUS, MARGIN = base.TRACK_WIDTH, base.DUCT_RADIUS, base.MARGIN

# (x, y, radius) of each corner in metres, driven in this order (counter-clockwise).
CORNERS = [(15.0, 9.0, 1.8),
           (9.6, 9.0, 1.8), (7.6, 6.6, 1.5), (5.2, 9.0, 1.6),  # dip: left, right, left
           (0.0, 9.0, 1.9),
           (0.6, 4.6, 1.5), (4.4, 4.4, 1.5),  # S bend
           (3.2, 0.0, 1.4), (6.6, 0.0, 1.4),  # hairpin
           (8.2, 3.6, 1.5), (11.4, 3.6, 1.5),  # over the hump
           (11.6, 0.0, 1.5), (15.0, 0.6, 1.5),  # second hairpin
           (14.2, 4.6, 3.0)]  # kink back to the top
CENTER = base.rounded_corners(CORNERS)[::4]

if __name__ == "__main__":
    generate_race_map.build(CORNERS, CENTER, OBJ, PREVIEW, top_view=13.5)
