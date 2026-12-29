"""The connection to the AutoDRIVE simulator (protocol of the official RoboRacer devkit).

The simulator connects to us on port 4567, sends all its sensors in one "Bridge" message, and
waits for an answer holding the throttle and steering. It never pauses, so the answer is always
the newest command there is, and the slower work (SLAM) happens in another thread.
"""

import base64
import gzip
import subprocess
import threading
import time
from dataclasses import dataclass, field
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image

PORT = 4567
NEEDED = {"V1 LIDAR Range Array", "V1 Front Camera Image", "V1 Position", "V1 Encoder Angles"}
STEERING_LIMIT = 0.5236  # rad, at a command of 1
ANGLES = np.linspace(-2.35619, 2.35619, 1081)


@dataclass
class Sensors:
    """What the car may use to drive."""

    received: float  # seconds on this computer's clock
    timer: tuple  # the simulator's lap timer and its last lap: the time these readings were made
    throttle: float
    steering: float
    wheels: np.ndarray  # left, right rear wheel angle, rad
    gyro: np.ndarray
    acceleration: np.ndarray
    ranges: np.ndarray
    image: np.ndarray
    jpeg: bytes


@dataclass
class Referee:
    """For scoring and timing only. The driver and the SLAM must not read this."""

    position: np.ndarray
    quaternion: np.ndarray
    velocity: np.ndarray
    laps: int
    lap_time: float
    last_lap: float
    best_lap: float
    collisions: int


def numbers(text):
    return np.array(text.split(), float)


def decode(data, received):
    scan = gzip.decompress(base64.b64decode(data["V1 LIDAR Range Array"])).decode()
    jpeg = base64.b64decode(data["V1 Front Camera Image"])
    image = Image.open(BytesIO(jpeg)).convert("RGB")
    sensors = Sensors(
        received, (float(data["V1 Lap Time"]), float(data["V1 Last Lap Time"])),
        float(data["V1 Throttle"]), float(data["V1 Steering"]),
        numbers(data["V1 Encoder Angles"]), numbers(data["V1 Angular Velocity"]),
        numbers(data["V1 Linear Acceleration"]), numbers(scan), np.asarray(image), jpeg)
    referee = Referee(
        numbers(data["V1 Position"]), numbers(data["V1 Orientation Quaternion"]),
        numbers(data["V1 Linear Velocity"]), int(float(data["V1 Lap Count"])),
        float(data["V1 Lap Time"]), float(data["V1 Last Lap Time"]),
        float(data["V1 Best Lap Time"]), int(float(data["V1 Collisions"])))
    return sensors, referee


def encode(throttle, steering, reset=False):
    return {"V1 Throttle": str(round(float(np.clip(throttle, -1, 1)), 3)),
            "V1 Steering": str(round(float(np.clip(steering / STEERING_LIMIT, -1, 1)), 3)),
            "V1 Reset": str(bool(reset))}


@dataclass
class Link:
    command: tuple = (0.0, 0.0, False)  # throttle -1..1, steering rad, reset
    newest: tuple = None
    count: int = 0
    fresh: threading.Condition = field(default_factory=threading.Condition)

    def receive(self, data):
        """Keep the newest message and answer with the newest command."""
        with self.fresh:
            self.newest, self.count = (data, time.perf_counter()), self.count + 1
            self.fresh.notify_all()
        return encode(*self.command)

    def wait(self, after, timeout=5.0):
        """(count, sensors, referee) for the first message newer than ``after``."""
        with self.fresh:
            if not self.fresh.wait_for(lambda: self.count > after, timeout):
                raise TimeoutError("the simulator stopped sending")
            count, (data, received) = self.count, self.newest
        return count, *decode(data, received)


class Simulator:
    """Our server and one simulator window. Use as ``with Simulator("icra") as link:``."""

    def __init__(self, track, port=PORT, window=None, patience=25):
        """``window``: (width, height) to show it; without one it runs unseen, and faster."""
        self.track, self.port, self.window, self.link = track, port, window, Link()
        self.missing, self.patience = None, patience

    def __enter__(self):
        import socketio  # noqa: F401  (it can only be loaded from the main thread)

        ready = threading.Event()
        threading.Thread(target=self._serve, args=(ready,), daemon=True).start()
        if not ready.wait(10):
            raise RuntimeError(f"could not open port {self.port}: is another program using it?")
        folder = Path(__file__).resolve().parent / "simulators" / self.track / "autodrive_simulator"
        look = ["-batchmode"]  # the IROS build only connects by itself without a window
        if self.window:
            look = ["-screen-fullscreen", "0", "-screen-width", str(self.window[0]),
                    "-screen-height", str(self.window[1])]
        self.program = subprocess.Popen(
            [str(folder / "AutoDRIVE Simulator.exe"), "-ip", "127.0.0.1", "-port", str(self.port), *look],
            cwd=folder)
        try:
            self.link.wait(0, timeout=self.patience)
        except BaseException as problem:
            self.__exit__()
            if isinstance(problem, TimeoutError):
                raise RuntimeError("the simulator sent no complete message") from None
            raise
        return self.link

    def __exit__(self, *_):
        self.program.terminate()  # only the window we opened
        self.program.wait(10)

    def _serve(self, ready):
        import socketio
        from gevent import pywsgi
        from geventwebsocket.handler import WebSocketHandler

        server = socketio.Server(async_mode="gevent")

        @server.on("connect")
        def connect(sid, environ):
            print("simulator connected", flush=True)

        @server.on("Bridge")
        def bridge(sid, data):
            if data and NEEDED <= data.keys():  # the first messages can lack some sensors
                server.emit("Bridge", data=self.link.receive(data))
            elif data:
                missing = NEEDED - data.keys()
                if missing != self.missing:
                    print("message without", sorted(missing), flush=True)
                self.missing = missing
                server.emit("Bridge", data=encode(*self.link.command))

        # This computer only: nothing outside it needs to reach the car.
        web = pywsgi.WSGIServer(("127.0.0.1", self.port), socketio.WSGIApp(server),
                                handler_class=WebSocketHandler, log=None)
        web.start()
        ready.set()
        web.serve_forever()
