"""Optional P01 recorder. No file I/O or serialization during control."""
import atexit
from collections import deque
import itertools
import json
import os
from pathlib import Path
import socket
import time

_directory = None
enabled = False
_rows = deque(maxlen=65536)
_index = itertools.count()


def configure(directory=None):
    """Configure this process before starting capture or control."""
    global _directory, enabled, _index
    target = None if directory is None else Path(directory).expanduser().resolve()
    if target is not None:
        target.mkdir(parents=True, exist_ok=True)
    if enabled:
        flush()
        atexit.unregister(flush)
    _rows.clear()
    _index = itertools.count()
    _directory = target
    enabled = target is not None
    if enabled:
        atexit.register(flush)


def mark(event, at=None, **fields):
    _rows.append(dict(event=event, t=time.monotonic() if at is None else at,
                      index=next(_index), **fields))


def packet(event, item, **fields):
    mark(event, session=item.session_id, seq=item.sequence, frame=item.source_frame_id,
         capture=item.capture_time, produced=item.produced_time, held=item.held,
         lost=item.person_lost, eof=item.eof, **fields)


def policy(event, source, **fields):
    if source.get("unified_reference") and source.get("video_session") is None:
        return
    mark(event, session=source.get("video_session", source.get("session_id")),
         seq=source.get("video_frame", source.get("frame_id")),
         frame=source.get("source_frame_id"), capture=source.get("capture_time"),
         produced=source.get("produced_time"), held=source.get("held", False), **fields)


def flush():
    if not enabled or not _rows:
        return
    path = _directory / f"{socket.gethostname()}-{os.getpid()}-{time.time_ns()}.jsonl"
    with path.open("x") as stream:
        for row in tuple(_rows):
            stream.write(json.dumps(row, default=lambda x: x.tolist()) + "\n")
    _rows.clear()
