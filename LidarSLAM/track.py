"""Load the duct track from CustomMaps into the simulator.

The walls come from ``CustomMaps/duct_track.obj`` and the driving line from the script
that generated it, so a new layout is picked up on the next run. Nothing is added to the
simulator's own track library.
"""

import sys
import tempfile
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "CustomMaps"))

from generate_map import CENTER, OBJ, TRACK_WIDTH, closed_curve  # noqa: E402

from roboracer_sim.tracks import load_track  # noqa: E402
from roboracer_sim.tracks.centerline_import import (  # noqa: E402
    CenterlineImportConfig,
    write_bundle,
)
from roboracer_sim.tracks.mesh_import import (  # noqa: E402
    FusedTerrain,
    build_scan_circuit,
    read_obj,
)

CELL = 0.04  # metres; the lidar sees walls in steps of this size


def load_duct_track():
    mesh = read_obj(OBJ, up="z")
    # Heights and colours seen from above: the highest point in each cell wins.
    order = mesh.vertices[:, 2].argsort(kind="stable")
    points, colors = mesh.vertices[order], mesh.colors[order]
    low = points[:, :2].min(0)
    column, row = np.rint((points[:, :2] - low) / CELL).astype(int).T
    heights = np.zeros((row.max() + 1, column.max() + 1), np.float32)
    top = np.zeros((*heights.shape, 3))
    heights[row, column], top[row, column] = points[:, 2], colors
    walls = heights > 0.1
    terrain = FusedTerrain(heights, top, np.ones_like(walls), low, CELL, blocked=walls)

    line, _, _ = closed_curve(CENTER, 0.05)
    # Start where the track is straightest: in the middle of the long straight.
    ahead = np.roll(line, -1, axis=0) - line
    turn = np.arctan2(*ahead.T)
    turn = np.sin(np.roll(turn, -1) - turn)
    line = np.roll(line, -gaussian_filter1d(np.abs(turn), 60, mode="wrap").argmin(), axis=0)
    column, row = np.rint((line - low) / CELL).astype(int).T
    if walls[row, column].any():
        raise ValueError(f"{OBJ.name} does not match generate_map.py; run that script again")

    config = CenterlineImportConfig("duct_track", "Duct track", scale=1.0, cell_size=CELL)
    circuit = build_scan_circuit(terrain, line, config, half_width=TRACK_WIDTH / 2,
                                 texture_resolution=0, drivable_track=True)
    with tempfile.TemporaryDirectory() as folder:
        return load_track(write_bundle(circuit, config, Path(folder) / "track",
                                       browser_mesh=False))
