"""Local B-triggered visual reset handshake; separate from RZ02/RZ03 packets."""
import json
import logging
import os
from pathlib import Path
import secrets
import socket
import time

ENV = 'UFO_VISION_RESET_SOCKET'
ACK = b'VR01'
logger = logging.getLogger(__name__)


class VisualResetServer:
    """Polled by the inference thread BEFORE preprocessing the next frame."""
    def __init__(self, endpoint):
        self.endpoint = str(endpoint)
        self.socket = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
        self.socket.bind(self.endpoint)
        os.chmod(self.endpoint, 0o600)
        self.socket.setblocking(False)
        self.responses = {}
        self.cutoff = float('-inf')

    def poll(self, worker):
        reset = False
        for _ in range(16):
            try:
                payload, address = self.socket.recvfrom(2048)
            except BlockingIOError:
                break
            try:
                request = json.loads(payload)
                request_id = request['id']
                if (request.get('command') != 'reset' or not isinstance(request_id, str)
                        or len(request_id) != 32 or not address):
                    continue
            except (ValueError, KeyError, TypeError):
                continue
            if request_id not in self.responses:
                worker.reset_for_calibration()
                self.cutoff = time.monotonic()
                worker.visual_reset_id = request_id
                worker.visual_reset_at = self.cutoff
                self.responses[request_id] = ACK + json.dumps(dict(
                    id=request_id, session_id=worker.session_id, reset_at=self.cutoff)).encode()
                while len(self.responses) > 16:
                    self.responses.pop(next(iter(self.responses)))
                logger.info('Visual reset complete: request=%s session=%s', request_id, worker.session_id)
                reset = True
            try:
                self.socket.sendto(self.responses[request_id], address)
            except OSError:
                pass  # The control side retries idempotently without blocking.
        return reset

    def close(self):
        self.socket.close()
        Path(self.endpoint).unlink(missing_ok=True)


class VisualResetClient:
    def __init__(self, channel, endpoint):
        self.channel, self.endpoint = channel, endpoint
        self.request_id = None
        self.session = self.cutoff = None
        self.next_send = 0.
        self.ready = False

    def request(self):
        self.request_id = secrets.token_hex(16)
        self.session = self.cutoff = None
        self.ready = False
        self.next_send = 0.
        self.retry()
        return self.request_id

    def retry(self):
        if self.request_id is None or self.session is not None or time.monotonic() < self.next_send:
            return
        self.next_send = time.monotonic() + .1
        try:
            self.channel.sendto(json.dumps(dict(command='reset', id=self.request_id)).encode(), self.endpoint)
        except OSError:
            pass

    def acknowledge(self, packet):
        try:
            row = json.loads(packet[len(ACK):])
            if (row['id'] == self.request_id and isinstance(row['session_id'], int)
                    and 0 <= time.monotonic()-float(row['reset_at']) < 30):
                self.session, self.cutoff = row['session_id'], float(row['reset_at'])
        except (ValueError, KeyError, TypeError):
            pass

    def accept(self, item):
        if self.request_id is None:
            return True
        # After readiness, normal person-loss session changes remain supported,
        # but no delayed packet captured before this reset can re-enter history.
        if self.cutoff is None or item.capture_time < self.cutoff:
            return False
        if not self.ready and (item.session_id != self.session or item.held or item.person_lost or item.eof):
            return False
        return True
