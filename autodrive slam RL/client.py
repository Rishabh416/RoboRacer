"""A run's side of the hub (hub.py): newest sensors in, newest command out."""

import sys
import ctypes
import time
from multiprocessing.connection import Client

import numpy as np

from hub import KEY
from link import decode

PORTS = dict(icra=4567, iros=4568)


def full_speed():
    """Ask Windows not to run this program in its power-saving mode, which makes it 4 times slower."""
    if sys.platform == "win32":
        kernel = ctypes.WinDLL("kernel32")
        kernel.GetCurrentProcess.restype = ctypes.c_void_p
        state = (ctypes.c_ulong * 3)(1, 1, 0)  # version, take control of the speed, no throttling
        kernel.SetProcessInformation(ctypes.c_void_p(kernel.GetCurrentProcess()), 4, state, 12)


full_speed()


class Car:
    def __init__(self, track):
        self.line = Client(("127.0.0.1", PORTS[track] + 1000), authkey=KEY)
        self.command = (0.0, 0.0, False)

    def step(self, throttle=0.0, steering=0.0, reset=False):
        """Send the command and return (message number, sensors, referee) that follow it."""
        self.line.send((float(throttle), float(steering), bool(reset)))
        count, data, received = self.line.recv()
        return count, *decode(data, received)

    def restart(self):
        """Put the car back at the start and wait until it and its lidar have settled there."""
        for _ in range(2):  # the first can leave the car rolling with the speed it had
            for _ in range(5):
                self.step(reset=True)
            old, still, end = None, 0, time.perf_counter() + 10
            while still < 40 and time.perf_counter() < end:
                result = self.step()
                scan = np.minimum(result[1].ranges, 10)
                moved = old is None or np.abs(scan - old).max() > 0.01
                still, old = 0 if moved else still + 1, scan
        return result

    def close(self):
        self.line.close()
