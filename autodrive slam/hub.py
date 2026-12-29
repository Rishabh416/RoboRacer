"""Keeps one simulator open and connected, so that many runs can use it one after another.

    uv run python hub.py icra 4567        then press Connect in the simulator's menu once

The window must be open for the car's camera to see anything, and a windowed simulator only
connects when its Connect button is pressed. Runs talk to the hub on the next port + 1000.
"""

import sys
import threading
import time
from multiprocessing.connection import Listener

from link import Simulator

KEY = b"autodrive slam"  # both ends are on this computer; the port is not open to others


def serve(link, port):
    with Listener(("127.0.0.1", port + 1000), authkey=KEY) as listener:
        while True:
            try:
                with listener.accept() as run:
                    print("run started", flush=True)
                    seen = 0
                    while True:
                        # The run asks for the next message, giving its newest command.
                        link.command = run.recv()
                        with link.fresh:
                            link.fresh.wait_for(lambda: link.count > seen, 5)
                            seen, (data, received) = link.count, link.newest
                        run.send((seen, data, received))
            except (EOFError, ConnectionError, OSError) as problem:
                print("run ended", type(problem).__name__, flush=True)
            link.command = (0.0, 0.0, False)  # nobody is driving: stand still


if __name__ == "__main__":
    track, port = sys.argv[1], int(sys.argv[2])
    simulator = Simulator(track, port=port, window=(1280, 720), patience=1800)
    with simulator as link:
        print("connected", track, flush=True)
        threading.Thread(target=serve, args=(link, port), daemon=True).start()
        while simulator.program.poll() is None:
            time.sleep(1)
    print("simulator closed", flush=True)
