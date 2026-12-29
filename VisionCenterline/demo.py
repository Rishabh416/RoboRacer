# /// script
# requires-python = ">=3.13"
# dependencies = ["roboracer-sim", "opencv-python-headless", "imageio-ffmpeg"]
# [tool.uv]
# override-dependencies = ["uvloop; sys_platform != 'win32'"]
# [tool.uv.sources]
# roboracer-sim = { path = "../roboracer_sim", editable = true }
# ///
"""Drive RoboRacer Sim down the middle of the road by camera, and save a video.

    uv run VisionCenterline/demo.py

The driver sees only the camera's colour and depth images. The simulator's map and the
car's true position are used just to score the run.
"""

import argparse
from pathlib import Path

import cv2
import imageio_ffmpeg
import jax
import mujoco
import numpy as np
from centerline import MAX_RANGE, CenterlineDriver

from roboracer_sim import (
    ActionConfig,
    EnvConfig,
    EpisodeConfig,
    TrackConfig,
    VehicleConfig,
    make,
)
from roboracer_sim.jax_cache import enable_compilation_cache
from roboracer_sim.model import apply_exact_heightfield, scene_source
from roboracer_sim.multi import MultiCarWorld
from roboracer_sim.replay.teleop import resolve_track
from roboracer_sim.tracks.loader import user_track_dir

HERE = Path(__file__).resolve().parent
TRACKS = (user_track_dir(), HERE.parent / "roboracer_sim" / "assets" / "tracks")
WIDTH, HEIGHT = 640, 360  # driving camera
VIEW = 900  # simulator view (square) and video height
STEPS_PER_IMAGE = 2  # 50 Hz control -> 25 images per second
GREEN, RED, BLUE, YELLOW = (80, 220, 100), (255, 80, 80), (90, 170, 255), (255, 210, 60)
WHITE = (235, 235, 235)


def camera_scene(track, vehicle):
    """The simulator's scene, with the track's full-resolution photo when it has one."""
    xml, assets = scene_source(vehicle, track=track)
    for photo in (folder / track.track_id / "albedo.png" for folder in TRACKS):
        if photo.exists():
            assets["track_albedo.png"] = photo.read_bytes()
            break
    model = mujoco.MjModel.from_xml_string(xml, assets=assets)
    apply_exact_heightfield(model, track)
    model.vis.global_.offwidth = model.vis.global_.offheight = VIEW
    return model


class Cameras:
    """Renders the car's camera (colour + depth) and the chase view."""

    def __init__(self, model, name="first_person"):
        self.model, self.data = model, mujoco.MjData(model)
        self.camera = model.camera(name).id
        self.color = mujoco.Renderer(model, HEIGHT, WIDTH)
        self.depth = mujoco.Renderer(model, HEIGHT, WIDTH)
        self.depth.enable_depth_rendering()
        self.chase = mujoco.Renderer(model, VIEW, VIEW)
        for renderer in (self.color, self.depth, self.chase):
            renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 0  # twice as fast
        self.rng = np.random.default_rng(1)
        focal = HEIGHT / 2 / np.tan(np.radians(model.cam_fovy[self.camera]) / 2)
        self.K = np.array([[focal, 0, WIDTH / 2], [0, focal, HEIGHT / 2], [0, 0, 1]])

    def camera_to_car(self, wheelbase):
        """Where the camera is mounted: OpenCV camera axes to rear-axle car axes."""
        pose = np.eye(4)
        rotation = np.zeros(9)
        mujoco.mju_quat2Mat(rotation, self.model.cam_quat[self.camera])
        pose[:3, :3] = rotation.reshape(3, 3) * (1, -1, -1)
        pose[:3, 3] = self.model.cam_pos[self.camera] + (wheelbase / 2, 0, 0)
        return pose

    def capture(self, qpos):
        self.data.qpos[:] = qpos
        mujoco.mj_forward(self.model, self.data)
        for renderer, camera in (
            (self.color, self.camera), (self.depth, self.camera), (self.chase, "third_person")
        ):
            renderer.update_scene(self.data, camera=camera)
        depth = self.depth.render()
        # Stereo depth error grows with distance squared: 1 cm at 2 m, 9 cm at 6 m.
        depth = depth + self.rng.normal(0, 1, depth.shape) * 0.0025 * depth**2
        return self.color.render(), depth, self.chase.render()

    def close(self):
        for renderer in (self.color, self.depth, self.chase):
            renderer.close()


class TrueRoad:
    """Where the road really is, from the map's surface labels, to score the driver.

    The simulator's own reference line is not used: on an imported map it can run well away
    from the middle (up to 0.4 m on duct_track).
    """

    def __init__(self, track):
        line = track.reference_line
        self.track, self.points = track, np.asarray(line.points)[:, :2]
        self.left = np.asarray(line.lateral_axes)[:, :2]
        self.outside = [surface.id for surface in track.surfaces if surface.off_track]

    def measure(self, position):
        """(metres left of the middle, road width) at the car, to about half a map cell."""
        left = self.left[np.linalg.norm(self.points - position, axis=1).argmin()]
        steps = np.arange(0, 10, 0.01)
        room = []
        for side in (left, -left):
            surface = self.track.sample_surface(position + steps[:, None] * side)
            room.append(steps[np.isin(surface, self.outside).argmax()])
        return (room[1] - room[0]) / 2, sum(room)


def label(image, text, position, color=WHITE, size=0.55):
    for ink, thickness in (((0, 0, 0), 4), (color, 1)):
        cv2.putText(image, text, position, cv2.FONT_HERSHEY_SIMPLEX, size, ink, thickness,
                    cv2.LINE_AA)


def draw_camera(rgb, driver):
    """The camera image with the detected floor tinted and its edges marked."""
    image = rgb.copy()
    road = driver.mask > 0
    image[road] = (0.65 * image[road] + 0.35 * np.array(GREEN)).astype(np.uint8)
    for pixels, color in ((driver.left_pixels, BLUE), (driver.right_pixels, RED)):
        for x, y in pixels[::2]:
            cv2.circle(image, (int(x), int(y)), 2, color, -1)
    label(image, "Car camera: detected floor", (12, 24))
    return image


def draw_top_view(driver, size):
    """What the driver measured in this image, from above, car at the bottom."""
    width, height = size
    image = np.full((height, width, 3), 18, np.uint8)
    scale = (height - 90) / MAX_RANGE

    def to_pixels(points):
        points = np.asarray(points, dtype=float).reshape(-1, 2)
        return np.rint(np.column_stack(
            (width / 2 - points[:, 1] * scale, height - 40 - points[:, 0] * scale))).astype(int)

    for meters in range(1, int(MAX_RANGE) + 1):
        row = int(to_pixels((meters, 0))[0, 1])
        cv2.line(image, (0, row), (width, row), (45, 45, 45), 1)
        label(image, f"{meters} m", (8, row - 4), (130, 130, 130), 0.4)
    for points, color in ((driver.left, BLUE), (driver.right, RED)):
        for x, y in to_pixels(points):
            cv2.circle(image, (int(x), int(y)), 2, color, -1)
    if driver.road_found:
        for x, y in to_pixels(driver.centers):
            cv2.circle(image, (int(x), int(y)), 2, GREEN, -1)
        cv2.circle(image, tuple(map(int, to_pixels(driver.target)[0])), 7, YELLOW, 2, cv2.LINE_AA)
    x, y = map(int, to_pixels((0.16, 0))[0])
    cv2.rectangle(image, (x - 9, y - 18), (x + 9, y + 18), WHITE, 2)
    for text, color, column in (("left edge", BLUE, 12), ("right edge", RED, 112),
                                ("center", GREEN, 222), ("aiming at", YELLOW, 302)):
        label(image, text, (column, 24), color)
    return image


def draw(chase, rgb, driver, seconds, speed, offset):
    """One video frame: the simulator on the left, the driver's view on the right."""
    simulator = chase.copy()
    label(simulator, f"Simulator   {seconds:5.1f} s   {speed:.1f} m/s", (16, 32), size=0.8)
    label(simulator, f"{abs(offset) * 100:.0f} cm from true middle", (16, 64), size=0.8)
    top = draw_top_view(driver, (WIDTH, VIEW - HEIGHT))
    status = f"steering {np.degrees(driver.steering):+.0f} deg   speed {driver.speed:.1f} m/s"
    label(top, status if driver.road_found else "ROAD LOST: braking", (12, VIEW - HEIGHT - 12),
          WHITE if driver.road_found else RED)
    return np.hstack((simulator, np.vstack((draw_camera(rgb, driver), top))))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--track", default="duct_track")
    parser.add_argument("--speed", type=float, default=2.0, help="top speed, m/s")
    parser.add_argument("--laps", type=float, default=1.0)
    parser.add_argument("--max-seconds", type=float, default=300.0, help="simulated time limit")
    parser.add_argument("--output", type=Path, help="default output/<track>.mp4")
    args = parser.parse_args()
    args.output = args.output or HERE / "output" / f"{Path(args.track).name}.mp4"

    enable_compilation_cache()
    vehicle = VehicleConfig(spawn_xy_noise=0.0, spawn_yaw_noise=0.0)
    env = make(EnvConfig(
        track=TrackConfig(track=resolve_track(args.track)),
        vehicle=vehicle,
        action=ActionConfig(mode="physical"),
        episode=EpisodeConfig(duration_seconds=3600.0),
    ))
    world = MultiCarWorld([env])  # MuJoCo's C engine: far faster than MJX for one car
    world.reset()
    car, done = world.states[0], False

    cameras = Cameras(camera_scene(env.track_spec, vehicle))
    driver = CenterlineDriver(
        cameras.K, cameras.camera_to_car(vehicle.wheelbase), vehicle.wheelbase,
        vehicle.steering_limit, top_speed=args.speed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    video = imageio_ffmpeg.write_frames(
        str(args.output), (VIEW + WIDTH, VIEW), fps=50 / STEPS_PER_IMAGE, macro_block_size=2)
    video.send(None)

    length = env.track_spec.reference_line.total_length
    road = TrueRoad(env.track_spec)
    offsets, widths, speeds, offroad, lost, images = [], [], [], [], 0, 0
    print(f"driving {args.laps:g} laps of {args.track} ({length:.0f} m each) by camera")
    image_limit = args.max_seconds / (STEPS_PER_IMAGE * env.control_timestep)
    while (not done and images < image_limit
           and float(car.unwrapped_progress) < args.laps * length):
        qpos, qvel = jax.device_get((car.data.qpos, car.data.qvel))
        rgb, depth, chase = cameras.capture(qpos)
        action = np.array(driver.drive(rgb, depth), np.float32)
        images += 1
        lost += not driver.road_found
        speed = np.linalg.norm(qvel[:2])
        offset, width = road.measure(np.asarray(qpos[:2]))
        offsets.append(offset)
        widths.append(width)
        seconds = images * STEPS_PER_IMAGE * env.control_timestep
        video.send(draw(chase, rgb, driver, seconds, speed, offset))
        for _ in range(STEPS_PER_IMAGE):
            result = world.step([action])[0]
            car, done = result.state, bool(result.done)
            speeds.append(speed)
            offroad.append(float(result.info.offroad_fraction) > 0)
            if done:
                print("run ended early, termination code", int(result.info.termination_code))
                break
    video.close()
    cameras.close()

    offsets = np.abs(offsets)
    print(f"drove {float(car.unwrapped_progress):.1f} m in {len(speeds) * env.control_timestep:.1f} s, "
          f"average {np.mean(speeds):.2f} m/s")
    print(f"distance from true middle   average {offsets.mean():.2f} m, max {offsets.max():.2f} m")
    print(f"road width                  {driver.width or 0:.2f} m measured, {np.median(widths):.2f} m true")
    print(f"any wheel off the track     {100 * np.mean(offroad):.1f}% of the time")
    print(f"images without a road       {lost} of {images}")
    print(f"video                       {args.output}")


if __name__ == "__main__":
    main()
