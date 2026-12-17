"""Fixed-size local datagram carrying one UFO latent and source timing."""

import struct
import time
from typing import NamedTuple

import numpy as np

MAGIC = b"RZ02"
VARIANT_IDS = {"tcn": 1, "tcn-gru": 3, "teacher": 5}
# IDs 0, 2 and 4 are retired; never renumber or reuse a wire ID.
ID_VARIANTS = {value: key for key, value in VARIANT_IDS.items()}
VARIANTS = tuple(VARIANT_IDS)
ROOT_VARIANTS = ("tcn-gru", "teacher")
HEADER = struct.Struct("<4sBBIQIddd")
# magic, variant, flags, sample index, session, source frame, sample time,
# capture monotonic time, produced monotonic time
Z_BYTES = 256 * 4
PACKET_BYTES = HEADER.size + Z_BYTES
ROOT_PACKET_BYTES = PACKET_BYTES + 7 * 4
# Local RZ04 appends the other 29 qpos values plus the exact two B inputs.
# Root xyz and wxyz are already contiguous at the start of the RZ03 suffix.
EDIT_PACKET_BYTES = ROOT_PACKET_BYTES + (29 + 64 + 463) * 4
MAX_PACKET_BYTES = EDIT_PACKET_BYTES
WIRE_SIZES = {MAGIC: PACKET_BYTES, b"RZ03": ROOT_PACKET_BYTES, b"RZ04": EDIT_PACKET_BYTES}
FLAG_EOF = 1
FLAG_PERSON_LOST = 2
FLAG_XY_VALID = 8  # RZ04 only, current token observation updated the calibrated estimate.
FLAG_HELD = 4  # Explicit live detection grace; original capture time is retained.


class LatentPacket(NamedTuple):
    variant: str
    sequence: int
    capture_time: float
    z: np.ndarray
    eof: bool
    session_id: int
    source_frame_id: int
    sample_time: float
    produced_time: float
    person_lost: bool
    root_position: np.ndarray | None = None
    root_quaternion: np.ndarray | None = None
    held: bool = False
    qpos: np.ndarray | None = None
    state: np.ndarray | None = None
    privileged_state: np.ndarray | None = None
    xy_valid: bool = False


def reference_time(source):
    """Freshness of an actual reference or an explicit live hold decision."""
    return source.get("produced_time") if source.get("held", False) else source.get("capture_time")


def encode_packet(variant: str, sequence: int, capture_time: float, z: np.ndarray, *,
                  eof=False, session_id=0, source_frame_id=None,
                  sample_time=0.0, produced_time=None, person_lost=False,
                  root_position=None, root_quaternion=None, held=False,
                  qpos=None, state=None, privileged_state=None, xy_valid=False) -> bytes:
    if variant not in VARIANTS:
        raise ValueError(f"Unknown latent variant: {variant}")
    value = np.asarray(z, dtype="<f4")
    if value.shape != (256,) or not np.all(np.isfinite(value)):
        raise ValueError("Expected finite z[256]")
    if person_lost and (eof or np.any(value)):
        raise ValueError("Person-lost packet must contain zero z and cannot be EOF")
    if held and (person_lost or eof):
        raise ValueError("Held reference cannot be person-lost or EOF")
    if source_frame_id is None:
        source_frame_id = sequence
    if produced_time is None:
        produced_time = time.monotonic()
    if (not 0 <= sequence <= 0xffffffff or not 0 <= source_frame_id <= 0xffffffff
            or not 0 <= session_id <= 0xffffffffffffffff
            or not all(np.isfinite(v) for v in (capture_time, produced_time, sample_time))
            or capture_time <= 0 or produced_time < capture_time or sample_time < 0):
        raise ValueError("Invalid latent timing or identity")
    flags = (FLAG_EOF if eof else 0) | (FLAG_PERSON_LOST if person_lost else 0) | (FLAG_HELD if held else 0)
    root = root_position is not None or root_quaternion is not None
    suffix = b""
    if root:
        if variant not in ROOT_VARIANTS:
            raise ValueError("Root reference requires a root-capable variant")
        p, q = np.asarray(root_position, dtype="<f4"), np.asarray(root_quaternion, dtype="<f4")
        if p.shape != (3,) or q.shape != (4,) or not np.isfinite(p).all() or not np.isfinite(q).all() or abs(np.linalg.norm(q)-1) > 1e-3:
            raise ValueError("Invalid root reference")
        suffix = p.tobytes() + q.tobytes()
    magic = b"RZ03" if root else MAGIC
    if any(field is not None for field in (qpos, state, privileged_state)):
        if not root or variant != "teacher" or person_lost:
            raise ValueError("Editable reference requires a teacher root and a person")
        qpos, state, privileged_state = (np.asarray(a, dtype="<f4") for a in
                                         (qpos, state, privileged_state))
        if (qpos.shape != (36,) or state.shape != (64,) or privileged_state.shape != (463,)
                or not np.array_equal(qpos[:3], p) or not np.array_equal(qpos[3:7], q)
                or not all(np.isfinite(a).all() for a in (qpos, state, privileged_state))):
            raise ValueError("Invalid editable teacher reference")
        magic = b"RZ04"
        suffix += qpos[7:].tobytes() + state.tobytes() + privileged_state.tobytes()
    if xy_valid:
        if magic != b"RZ04" or held or eof:
            raise ValueError("XY validity requires a fresh RZ04 observation")
        flags |= FLAG_XY_VALID
    return HEADER.pack(magic, VARIANT_IDS[variant], flags,
                       sequence, session_id, source_frame_id, sample_time,
                       capture_time, produced_time) + value.tobytes() + suffix


def decode_packet(packet: bytes) -> LatentPacket:
    if len(packet) != WIRE_SIZES.get(bytes(packet[:4])):
        raise ValueError("Invalid latent packet length")
    magic, variant_id, flags, sequence, session_id, source_id, sample_time, capture_time, produced_time = HEADER.unpack_from(packet)
    root = magic != MAGIC
    editable = magic == b"RZ04"
    if (variant_id not in ID_VARIANTS or root and ID_VARIANTS[variant_id] not in ROOT_VARIANTS
            or editable and (ID_VARIANTS[variant_id] != "teacher" or flags & FLAG_PERSON_LOST)
            or flags & FLAG_XY_VALID and (not editable or flags & (FLAG_HELD | FLAG_EOF))
            or flags & ~(FLAG_EOF | FLAG_PERSON_LOST | FLAG_HELD | FLAG_XY_VALID)):
        raise ValueError("Invalid latent packet header")
    z = np.frombuffer(packet, dtype="<f4", count=256, offset=HEADER.size).copy()
    p = q = None
    if root:
        values = np.frombuffer(packet, dtype="<f4", count=7, offset=PACKET_BYTES)
        p, q = values[:3].copy(), values[3:].copy()
        if not np.isfinite(values).all() or abs(np.linalg.norm(q)-1) > 1e-3:
            raise ValueError("Invalid root reference")
    if (not all(np.isfinite(v) for v in (capture_time, produced_time, sample_time))
            or capture_time <= 0 or produced_time < capture_time or sample_time < 0
            or not np.all(np.isfinite(z)) or
            (flags & FLAG_PERSON_LOST and (flags & FLAG_EOF or np.any(z))) or
            (flags & FLAG_HELD and flags & (FLAG_EOF | FLAG_PERSON_LOST))):
        raise ValueError("Invalid latent packet data")
    qpos = state = privileged_state = None
    if editable:
        fields = np.frombuffer(packet, dtype="<f4", offset=PACKET_BYTES)
        if not np.isfinite(fields).all():
            raise ValueError("Invalid editable teacher reference")
        qpos, state, privileged_state = fields[:36].copy(), fields[36:100].copy(), fields[100:].copy()
    return LatentPacket(ID_VARIANTS[variant_id], sequence, capture_time, z, bool(flags & FLAG_EOF),
                        session_id, source_id, sample_time, produced_time,
                        bool(flags & FLAG_PERSON_LOST), p, q, bool(flags & FLAG_HELD),
                        qpos, state, privileged_state, bool(flags & FLAG_XY_VALID))
