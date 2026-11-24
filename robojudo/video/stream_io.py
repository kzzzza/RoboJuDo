"""Shared local/TCP packet transport; no model or robot SDK dependencies."""
from contextlib import contextmanager
from pathlib import Path
import socket
import time
from .latent_transport import LatestTcpSender


def wait_for_control(socket_path, tcp_host=None):
    if tcp_host is not None:
        return
    endpoint = Path(socket_path)
    deadline = time.monotonic() + 30.0
    while not endpoint.exists():
        if time.monotonic() > deadline:
            raise TimeoutError(f"Control socket did not appear: {endpoint}")
        time.sleep(.05)


@contextmanager
def packet_sender(socket_path, tcp_host=None, tcp_port=5541):
    if tcp_host is not None:
        sender = LatestTcpSender(tcp_host, tcp_port)
        try:
            yield sender.send, sender
        finally:
            sender.close()
    else:
        with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as sock:
            yield lambda packet: sock.sendto(packet, str(socket_path)), None
