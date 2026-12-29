"""Load a track made in CustomMaps into the simulator, with its exact middle line.

The simulator's own importer guesses the route and stores 8 cm cells. Here the route comes
from the script that generated the track and cells are 4 cm, so the walls the lidar sees and
the line the cars follow are both right. The floor photo the camera sees is 2 cm per pixel.
"""

import dataclasses
import functools
import importlib
import io
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter1d, zoom
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "CustomMaps"))

from generate_map import closed_curve  # noqa: E402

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

CELL, PIXEL = 0.04, 0.02
GENERATORS = {"race_track": "generate_race_map", "duct_track": "generate_map",
              "fast_track": "generate_fast_map", "twisty_track": "generate_twisty_map"}
# The simulator's own 1:10 Red Bull Ring, hills included. It has no walls, so the lidar sees
# next to nothing; red_bull_ring_walls is the same track with a barrier along both edges.
RED_BULL_RING = ("red_bull_ring", "red_bull_ring_walls")
NAMES = (*GENERATORS, *RED_BULL_RING)
BARRIER = 0.3  # metres, its height and its thickness
BUNDLES = Path(__file__).resolve().parent / "output" / "tracks"


def middle_line(name):
    """The track's true middle, every 5 cm, starting where it is straightest."""
    if name in RED_BULL_RING:  # it already starts on its start-finish straight
        return closed_curve(np.asarray(load(name)[0].reference_line.points)[::4, :2], 0.05)[0]
    line, _, _ = closed_curve(importlib.import_module(GENERATORS[name]).CENTER, 0.05)
    ahead = np.roll(line, -1, axis=0) - line
    turn = np.arctan2(*ahead.T)
    turn = np.sin(np.roll(turn, -1) - turn)
    return np.roll(line, -gaussian_filter1d(np.abs(turn), 60, mode="wrap").argmin(), axis=0)


def from_above(mesh, cell):
    """Height and colour of the highest point in each cell."""
    order = mesh.vertices[:, 2].argsort(kind="stable")
    points, colors = mesh.vertices[order], mesh.colors[order]
    low = points[:, :2].min(0)
    column, row = np.rint((points[:, :2] - low) / cell).astype(int).T
    heights = np.zeros((row.max() + 1, column.max() + 1), np.float32)
    top = np.zeros((*heights.shape, 3))
    heights[row, column], top[row, column] = points[:, 2], colors
    return heights, top, low


def bundle(name):
    """Folder with the track in the simulator's format, built when missing or out of date."""
    generator = importlib.import_module(GENERATORS[name])
    folder = BUNDLES / name
    if folder.exists():
        if (folder / "manifest.toml").stat().st_mtime > generator.OBJ.stat().st_mtime:
            return folder
        raise SystemExit(f"{folder} is older than {generator.OBJ.name}; delete it to rebuild it")
    mesh = read_obj(generator.OBJ, up="z")
    heights, top, low = from_above(mesh, CELL)
    photo = from_above(mesh, PIXEL)[1]
    walls = heights > 0.1
    line = middle_line(name)
    column, row = np.rint((line - low) / CELL).astype(int).T
    if walls[row, column].any():
        raise SystemExit(f"{generator.OBJ.name} does not match its generator; run that again")
    config = CenterlineImportConfig(
        name, name.replace("_", " ").capitalize(), scale=1.0, cell_size=CELL)
    circuit = build_scan_circuit(
        FusedTerrain(heights, top, np.ones_like(walls), low, CELL, blocked=walls), line, config,
        half_width=generator.TRACK_WIDTH / 2, texture_resolution=PIXEL,
        texture_renderer=lambda *_: photo, drivable_track=True)
    folder.parent.mkdir(parents=True, exist_ok=True)
    return write_bundle(circuit, config, folder, browser_mesh=False)


def edges(spec, points):
    """Each point's distance past the edge of the track, metres; negative on the track."""
    line = spec.reference_line
    distance, at = cKDTree(np.asarray(line.points)[:, :2]).query(points, workers=4)
    left = ((points - np.asarray(line.points)[at, :2]) * np.asarray(line.lateral_axes)[at, :2]).sum(-1)
    widths = np.asarray(line.widths)[at]
    return distance - np.where(left > 0, widths[..., 0], widths[..., 1]), at, left > 0


def grid(spec, rows, columns):
    """The x, y of every cell in a grid over the track; row zero at the lowest y."""
    b = spec.bounds
    return np.stack(np.meshgrid(np.linspace(b.x_min, b.x_max, columns),
                                np.linspace(b.y_min, b.y_max, rows)), axis=-1)


def with_barriers(spec, photo):
    """The track with a barrier just outside both edges, on a grid twice as fine."""
    rows, columns = (2 * n - 1 for n in spec.heightfield_m.shape)
    past, _, _ = edges(spec, grid(spec, rows, columns))
    heights = zoom(spec.heightfield_m, (rows / spec.heightfield_m.shape[0],
                                        columns / spec.heightfield_m.shape[1]), order=1)
    heights = heights + BARRIER * ((past > 0) & (past < BARRIER))
    nearest = np.ix_(np.arange(rows) // 2, np.arange(columns) // 2)
    image = np.array(Image.open(io.BytesIO(photo)).convert("RGB"))
    past, at, left = (np.flipud(v) for v in edges(spec, grid(spec, *image.shape[:2])))
    wall = (past > 0) & (past < BARRIER)
    # Like the ducts of the other tracks: grey, unevenly dirty, a dark joint every 3 m.
    line = spec.reference_line
    along = at[wall] * line.total_length / len(line.points)
    dirt = np.random.default_rng(7).normal(0, 1, (2, len(line.points), 4))
    band = (past[wall] / BARRIER * 4).astype(int).clip(0, 3)
    shade = np.where(along % 3 < 0.15, 25, 170 + 22 * dirt[left[wall].astype(int), at[wall], band])
    image[wall] = shade.clip(0, 255)[:, None]
    file = io.BytesIO()
    Image.fromarray(image).save(file, "PNG", compress_level=1)
    return dataclasses.replace(
        spec, heightfield_m=heights.astype(np.float32), albedo_rgb=spec.albedo_rgb[nearest],
        surface_labels=spec.surface_labels[nearest], browser_assets={}, asset_hashes={},
        bounds=dataclasses.replace(spec.bounds, z_max=spec.bounds.z_max + BARRIER)), file.getvalue()


@functools.cache
def load(name):
    if name in RED_BULL_RING:
        folder = ROOT / "roboracer_sim" / "assets" / "tracks" / "red_bull_ring"
        spec, photo = load_track(folder), (folder / "albedo.png").read_bytes()
        return with_barriers(spec, photo) if name.endswith("_walls") else (spec, photo)
    folder = bundle(name)
    return load_track(folder), (folder / "albedo.png").read_bytes()
