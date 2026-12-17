"""Optional G1-H-v1 sidecar for the 200 Hz AHRS worker.

Only the child imports the FK runtime. The control/visualization processes
can keep using the baseline MuJoCo version. No DDS handle or simulator state
is shared. A request always finishes before the next sample is accepted.
"""

from collections import deque
from multiprocessing.connection import Connection
from pathlib import Path
import socket
import subprocess
import sys

import numpy as np


TAIL = 40
WIDTH = 1 + 29 + 29 + 3 + 3
# valid, support status, lost, pelvis xy, pelvis vxy
UNAVAILABLE = (0, -1, 0, 0, 0, 0, 0)


class HFeedback:
    def __init__(self, release, names, timeout):
        self.timeout = timeout
        self.tail = deque(maxlen=TAIL)
        self.active = False
        client, server = socket.socketpair()
        with client, server:
            fd = server.fileno()
            self.child = subprocess.Popen(
                [sys.executable, "-B", str(Path(__file__).resolve()), str(fd), str(release), *names],
                pass_fds=(fd,), stdin=subprocess.DEVNULL,
            )
            self.link = Connection(client.detach())
        try:
            if self._read(12.0) != b"ready":
                raise RuntimeError("Invalid H worker startup")
        except BaseException:
            self.close()
            raise

    def close(self):
        self.link.close()
        try:
            self.child.wait(timeout=0.5)
        except subprocess.TimeoutExpired:
            self.child.kill()
            self.child.wait()

    def _read(self, timeout):
        if not self.link.poll(timeout):
            raise TimeoutError("G1-H-v1 estimator timeout")
        try:
            packet = self.link.recv_bytes(2048)
        except (OSError, EOFError) as exc:
            raise RuntimeError("G1-H-v1 estimator stopped") from exc
        if packet[:1] == b"!":
            raise RuntimeError(packet[1:].decode(errors="replace"))
        return packet

    def reset(self):
        self.tail.clear()
        self.active = False

    def step(self, sample, ahrs):
        if not self.active and not ahrs["count"]:
            self.tail.clear()
            return UNAVAILABLE
        row = np.concatenate(([sample.timestamp], sample.q, sample.dq, sample.gyro, sample.force))
        if not self.active:
            self.tail.append(row)
            if not ahrs["ready"]:
                return UNAVAILABLE
            if len(self.tail) != TAIL:
                raise RuntimeError("Incomplete G1-H-v1 calibration window")
            # The last stationary packet is shared with AHRS, never sent twice.
            row = np.concatenate((ahrs["R"].ravel(), *self.tail))
            self.tail.clear()
            self.active = True
        self.link.send_bytes(row.astype(np.float64, copy=False).tobytes())
        packet = self._read(self.timeout)
        if packet[:1] != b"+" or len(packet) != 1 + 8 * len(UNAVAILABLE):
            raise RuntimeError("Invalid G1-H-v1 reply")
        return np.frombuffer(packet, dtype=np.float64, offset=1)


def _worker(link, release, names):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
    from setup_ufo_tasks import use_task_mujoco

    use_task_mujoco(require_h=True)
    from g1_h import G1H

    # Load the pinned geometry/ABI and check joint order before control starts.
    G1H(release, names, np.eye(3)).close()
    link.send_bytes(b"ready")
    estimator = None
    try:
        while True:
            try:
                values = np.frombuffer(link.recv_bytes(8 * (9 + TAIL * WIDTH)), dtype=np.float64)
            except EOFError:
                break
            calibrating = values.size == 9 + TAIL * WIDTH
            if calibrating:
                if estimator is not None:
                    estimator.close()
                estimator = G1H(release, names, values[:9].reshape(3, 3))
                values = values[9:]
            elif estimator is None or values.size != WIDTH:
                raise RuntimeError("G1-H-v1 stream requires a stationary calibration window")
            for row in values.reshape(-1, WIDTH):
                out = estimator.step(row[0], row[1:30], row[30:59], row[59:62], row[62:65])
            if calibrating and not out["valid"]:
                raise RuntimeError("No valid support during G1-H-v1 calibration")
            payload = [out["valid"], out["status"], out["lost"], *out["p"][:2], *out["v"][:2]]
            link.send_bytes(b"+" + np.asarray(payload, dtype=np.float64).tobytes())
    finally:
        if estimator is not None:
            estimator.close()


if __name__ == "__main__":
    with Connection(int(sys.argv[1])) as channel:
        try:
            _worker(channel, sys.argv[2], sys.argv[3:])
        except Exception as error:
            channel.send_bytes(b"!" + f"G1-H-v1: {error}".encode()[:2000])
