"""Generate a walled race track as an OBJ: wooden floor, flexible-duct barriers.

    uv run --project roboracer_sim python CustomMaps/generate_map.py

Writes CustomMaps/duct_track.obj (metres, Z up, colours stored per vertex, which is what
the simulator's importer reads) and CustomMaps/duct_track.png, a render of that file.
"""

from pathlib import Path

import mujoco
import numpy as np
from PIL import Image
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter, gaussian_filter1d, map_coordinates
from scipy.spatial import cKDTree

from roboracer_sim.model import load_mujoco_model
from roboracer_sim.tracks.mesh_import import read_obj

HERE = Path(__file__).resolve().parent
OBJ, PREVIEW = HERE / "duct_track.obj", HERE / "duct_track.png"

# Middle of the track: straight lines between these corners, each rounded to a radius.
# (x, y, radius) in metres, driven in this order (counter-clockwise). Keep the straight at the
# top: with it at the bottom, the importer's route finder cuts through the hairpin and gives up.
CORNERS = [(16.5, 5.6, 2.0),  # last corner, onto the long straight
           (0.0, 5.6, 1.5), (0.0, 2.6, 1.5),  # hairpin: two right angles make a half circle
           (4.8, 2.6, 3.5), (8.2, 0.3, 2.8), (12.1, 1.2, 3.5),  # light right, left, right
           (16.5, 0.0, 2.0)]  # sweeper back towards the straight
EASING = 0.3  # metres over which a bend tightens and opens
TRACK_WIDTH = 1.7  # clear floor between the barriers
DUCT_RADIUS = 0.15
DUCT_COLOR = (0.74, 0.75, 0.77)  # aluminium grey
JOINT_COLOR = (0.10, 0.10, 0.11)  # tape where two ducts meet
DUCT_LENGTH, RIB = 3.0, 0.06  # one duct's length and the spacing of its ribs
SIDES = 24  # points around a duct
GRID = 0.02  # floor detail, the finest the importer keeps
PLANK_WIDTH = 0.14
TOP_VIEW = 12.0  # preview camera distance, metres
MARGIN = 0.25  # floor beyond the barriers: too narrow for a route around the outside


def rounded_corners(corners, spacing=0.05):
    """Points along the closed line through the corners, with each corner an eased arc."""
    corners = np.array(corners, float)
    points = []
    for before, (*at, radius), after in zip(np.roll(corners, 1, 0), corners,
                                            np.roll(corners, -1, 0), strict=True):
        u, v = (d / np.linalg.norm(d) for d in (before[:2] - at, after[:2] - at))
        half = np.arccos(u @ v) / 2
        middle = at + (u + v) / np.linalg.norm(u + v) * radius / np.sin(half)
        first, last = (at + d * radius / np.tan(half) - middle for d in (u, v))
        part = np.linspace(0, 1, 50)[:, None]
        sweep = np.pi - 2 * half
        points.append(middle + (np.sin((1 - part) * sweep) * first
                                + np.sin(part * sweep) * last) / np.sin(sweep))
    points = np.vstack((*points, points[0][:1]))
    along = np.r_[0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    at = np.linspace(0, along[-1], round(along[-1] / spacing), endpoint=False)
    even = np.column_stack([np.interp(at, along, axis) for axis in points.T])
    return gaussian_filter1d(even, EASING / spacing, axis=0, mode="wrap")


def closed_curve(points, spacing):
    """Smooth closed curve through the points, evenly spaced: positions and left normals."""
    points = np.array([*points, points[0]], float)
    knots = np.r_[0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    spline = CubicSpline(knots, points, bc_type="periodic")
    fine = np.linspace(0, knots[-1], 20001)
    length = np.r_[0, np.cumsum(np.linalg.norm(np.diff(spline(fine), axis=0), axis=1))]
    count = round(length[-1] / spacing)
    at = np.interp(np.arange(count) * length[-1] / count, length, fine)
    tangent = spline(at, 1)
    tangent /= np.linalg.norm(tangent, axis=1, keepdims=True)
    return spline(at), np.column_stack((-tangent[:, 1], tangent[:, 0])), length[-1]


CENTER = rounded_corners(CORNERS)[::4]


def duct(side, rng):
    """One barrier: a ribbed tube lying on the floor, as (rings, SIDES, 3) points + colours."""
    offset = side * (TRACK_WIDTH / 2 + DUCT_RADIUS)
    center, normal, _ = closed_curve(CENTER, 0.05)
    path, normal, length = closed_curve((center + offset * normal)[::4], RIB / 5)
    along = np.arange(len(path)) * length / len(path)
    ribs = np.sin(2 * np.pi * along * round(length / RIB) / length)
    joint = np.abs((along + DUCT_LENGTH / 2) % DUCT_LENGTH - DUCT_LENGTH / 2) < 0.04
    radius = DUCT_RADIUS * np.where(joint, 1.0, 0.97 + 0.03 * ribs)
    angle = np.linspace(0, 2 * np.pi, SIDES, endpoint=False)
    points = np.empty((len(path), SIDES, 3))
    points[..., :2] = path[:, None] + (radius[:, None] * np.cos(angle))[..., None] * normal[:, None]
    points[..., 2] = DUCT_RADIUS + radius[:, None] * np.sin(angle)
    # Grooves are darker, and hand-laid ducts are never evenly clean.
    dirt = gaussian_filter(rng.normal(size=(len(path), SIDES)), (12, 2), mode="wrap")
    shade = 0.84 + 0.16 * ribs[:, None] + 0.05 * dirt / dirt.std()
    colors = np.where(joint[:, None, None], JOINT_COLOR, shade[..., None] * DUCT_COLOR)
    return points, colors


def floor(low, high, rng):
    """Flat floor of staggered oak planks running along x."""
    x, y = (np.arange(a, b + GRID, GRID) for a, b in zip(low, high, strict=True))
    X, Y = np.meshgrid(x, y)
    row = np.floor((Y - low[1]) / PLANK_WIDTH).astype(int)
    tone, seam = np.zeros(X.shape), np.zeros(X.shape, bool)
    shift = np.zeros(X.shape)
    for r in range(row.max() + 1):
        ends = low[0] - rng.uniform(0, 1.8) + np.cumsum(rng.uniform(1.1, 2.1, 20))
        plank = np.searchsorted(ends, x)
        here = row == r
        columns = np.nonzero(here)[1]
        tone[here] = rng.normal(0, 1, 21)[plank][columns]
        shift[here] = rng.uniform(0, 50, 21)[plank][columns]
        seam[here] = np.r_[False, np.diff(plank) > 0][columns]
    seam |= np.vstack((np.zeros((1, X.shape[1]), bool), np.diff(row, axis=0) > 0))
    # Grain: noise stretched along the plank, read at a different place for each plank.
    noise = gaussian_filter(rng.normal(size=(400, 3000)), (0.8, 14), mode="wrap")
    broad = gaussian_filter(rng.normal(size=(400, 3000)), (3, 45), mode="wrap")
    where = (Y / GRID + 7 * shift) % 400, (X / GRID + 53 * shift) % 3000
    fine, broad = (map_coordinates(n / n.std(), where, order=1, mode="wrap") for n in (noise, broad))
    rings = np.sin(9 * broad + 60 * Y)
    light = 1 + 0.06 * tone + 0.055 * fine + 0.04 * broad + 0.03 * rings
    colors = light[..., None] * np.array((0.70, 0.48, 0.28))
    colors[..., 2] *= 1 - 0.05 * tone  # planks differ in warmth, not only brightness
    colors[seam] *= 0.62
    return np.dstack((X, Y, np.zeros_like(X))), np.clip(colors, 0, 1)


def grid_faces(rows, columns, wrap):
    """Two triangles per cell; ``wrap`` joins the last row and column to the first."""
    r, c = np.meshgrid(*(np.arange(n if wrap else n - 1) for n in (rows, columns)), indexing="ij")
    r, c = r.ravel(), c.ravel()
    corner = [((r + i) % rows) * columns + (c + j) % columns for i, j in
              ((0, 0), (0, 1), (1, 1), (1, 0))]
    a, b, c, d = corner
    return np.vstack((np.column_stack((a, b, c)), np.column_stack((a, c, d))))


def write_obj(parts):
    with OBJ.open("w", newline="\n") as file:
        file.write("# Z-up, metres. Vertex lines are: v x y z red green blue\n")
        start = 1
        for name, (points, colors) in parts.items():
            faces = grid_faces(*points.shape[:2], wrap=name != "floor") + start
            file.write(f"o {name}\n")
            table = np.hstack((points.reshape(-1, 3), np.clip(colors, 0, 1).reshape(-1, 3)))
            np.savetxt(file, table, "v %.4f %.4f %.4f %.3f %.3f %.3f")
            np.savetxt(file, faces, "f %d %d %d")
            start += len(table)


def render(shapes):
    """Render the OBJ file with the RoboRacer car on it for scale."""
    mesh = read_obj(OBJ, up="z")
    assets, materials, geoms, start = {}, "", "", 0
    for name, (rows, columns) in shapes.items():
        count = rows * columns
        points = mesh.vertices[start : start + count].reshape(rows, columns, 3)
        colors = (mesh.colors[start : start + count].reshape(rows, columns, 3) * 255).astype(np.uint8)
        start += count
        if name == "floor":  # flat, so its four corners carry the whole texture
            points = points[:: rows - 1, :: columns - 1]
        else:  # close the tube
            points, colors = (np.pad(v, ((0, 1), (0, 1), (0, 0)), "wrap") for v in (points, colors))
        r, c = points.shape[:2]
        v, u = np.meshgrid(np.linspace(0, 1, r), np.linspace(0, 1, c), indexing="ij")
        lines = [f"v {x:.4f} {y:.4f} {z:.4f}" for x, y, z in points.reshape(-1, 3)]
        lines += [f"vt {a:.6f} {b:.6f}" for a, b in zip(u.ravel(), v.ravel(), strict=True)]
        lines += ["f " + " ".join(f"{i}/{i}" for i in f) for f in grid_faces(r, c, False) + 1]
        assets[f"{name}.obj"] = "\n".join(lines).encode()
        path = HERE / f".{name}.png"
        Image.fromarray(np.flipud(colors)).save(path)
        assets[f"{name}.png"] = path.read_bytes()
        path.unlink()
        materials += (f'<mesh name="{name}" file="{name}.obj" inertia="shell"/>'
                      f'<texture name="{name}" type="2d" file="{name}.png"/>'
                      f'<material name="{name}" texture="{name}" specular="0.15"/>')
        geoms += f'<geom type="mesh" mesh="{name}" material="{name}" contype="0" conaffinity="0"/>'
    low, high = mesh.vertices.min(0), mesh.vertices.max(0)
    x, y = (low + high)[:2] / 2
    lights = f'<light pos="{x - 3} {y - 4} 9" dir="0.25 0.35 -1" directional="true" diffuse="0.45 0.45 0.45"/>'
    ground = '<geom name="terrain" type="plane" size="50 50 1" pos="0 0 -0.02" rgba="0.2 0.2 0.22 1"/>'
    path, normal, _ = closed_curve(CENTER, 0.05)
    hairpin = np.array(CORNERS)[1:3, :2].mean(0)
    car = np.linalg.norm(path - (CORNERS[1][0] + 3.5, CORNERS[1][1]), axis=1).argmin()
    (cx, cy), (nx, ny) = path[car], normal[car]
    model = load_mujoco_model(
        terrain_assets_xml=materials, terrain_worldbody_xml=ground + geoms + lights,
        terrain_asset_bytes=assets, spawn_position=(cx, cy, 0.05),
        spawn_yaw=float(np.arctan2(-nx, ny)))
    model.vis.global_.offwidth, model.vis.global_.offheight = 1600, 1000
    model.vis.headlight.ambient[:], model.vis.headlight.diffuse[:] = 0.35, 0.25
    model.light_diffuse[:] *= 0.5  # the car scene brings a light of its own
    model.light_specular[:] *= 0.3
    model.vis.quality.shadowsize = 8192
    model.stat.center[:], model.stat.extent = (x, y, 0), 10
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)

    def shot(width, height, camera):
        renderer = mujoco.Renderer(model, height, width)
        renderer.update_scene(data, camera)
        image = renderer.render().copy()
        renderer.close()
        return image

    def view(distance, azimuth, elevation, at=(x, y, 0)):
        camera = mujoco.MjvCamera()
        camera.lookat[:], camera.distance = at, distance
        camera.azimuth, camera.elevation = azimuth, elevation
        return camera

    top = shot(1600, 760, view(TOP_VIEW, 90, -65, (x, y - 0.25, 0)))
    bottom = np.hstack((shot(800, 500, view(6.6, 220, -42, (*(hairpin + (1.3, 0.6)), 0))),
                        shot(800, 500, "first_person")))
    Image.fromarray(np.vstack((top, bottom))).save(PREVIEW)


def main():
    rng = np.random.default_rng(7)
    _, normal, length = closed_curve(CENTER, 0.05)
    turn = np.unwrap(np.arctan2(normal[:, 1], normal[:, 0]))
    radius = 0.05 / np.abs(np.gradient(turn)[5:-5]).max()
    parts = {"outer_duct": duct(-1, rng), "inner_duct": duct(1, rng)}
    edge = parts["outer_duct"][0].reshape(-1, 3)[:, :2]
    low, high = edge.min(0) - MARGIN, edge.max(0) + MARGIN
    parts = {"floor": floor(low, high, rng), **parts}
    write_obj(parts)
    render({name: points.shape[:2] for name, (points, _) in parts.items()})
    # Clear width everywhere: nearest distance between the two barriers' center lines.
    a, b = (parts[k][0].mean(1)[:, :2] for k in ("outer_duct", "inner_duct"))
    gap = cKDTree(a).query(b)[0] - 2 * DUCT_RADIUS
    print(f"lap {length:.1f} m, tightest bend {radius:.2f} m radius, floor "
          f"{high[0] - low[0]:.1f} x {high[1] - low[1]:.1f} m")
    print(f"clear width {gap.min():.2f} to {gap.max():.2f} m, barriers {2 * DUCT_RADIUS:.2f} m tall")
    print(f"{OBJ.name}: {OBJ.stat().st_size / 1e6:.0f} MB")


if __name__ == "__main__":
    main()
