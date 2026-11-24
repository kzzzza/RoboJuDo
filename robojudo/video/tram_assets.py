"""Paths and integrity checks for the pinned TRAM G1 online visual frontend."""

import hashlib
import json
from pathlib import Path

from .model_assets import ROOT, digest

TRAM_DIR = ROOT / ".local/ufo_tram"
TRAM_MANIFEST = "SHA256.json"
TRAM_MANIFEST_SHA = "75b9e5ad8ad39f80e49f95c3c870e74a8a6b0fb40bb631216b97a9872a956cce"
TRAM_VIMO = "assets/tram/data/pretrain/vimo_checkpoint.pth.tar"
TRAM_YOLO = "assets/detector/yolov8x.pt"
TRAM_SMPL = "assets/tram/data/smpl/SMPL_NEUTRAL.pkl"
BACKWARD_SHA = "4e79c623773cd9da38a3b8c91bd9799fe8dc5804ece51682f223b33bcbbaaa19"
DEFAULT_TRAM_B = ROOT / ".local/rgb_bfm/original_pipeline/models/ufo_g1/backward_encoder.onnx"


def decode_tram_manifest(content):
    if hashlib.sha256(content).hexdigest() != TRAM_MANIFEST_SHA:
        raise ValueError("Unrecognized TRAM G1 online asset manifest")
    inventory = json.loads(content)
    for name in inventory:
        relative = Path(name)
        if relative.is_absolute() or ".." in relative.parts or str(relative) != name:
            raise ValueError(f"Invalid TRAM manifest path: {name}")
    return inventory


def verify_tram(root=TRAM_DIR, *, full=False):
    """Verify the online package; the runtime loader checks the 2.8 GB ViMo weight."""
    root = Path(root).expanduser().resolve()
    manifest = root / TRAM_MANIFEST
    if not manifest.is_file():
        raise FileNotFoundError(f"TRAM assets not installed at {root}; run scripts/setup_ufo_tram.py")
    inventory = decode_tram_manifest(manifest.read_bytes())
    for name, expected in inventory.items():
        path = root / name
        if not path.is_file() or not path.resolve().is_relative_to(root):
            raise FileNotFoundError(f"Missing or unsafe TRAM asset: {name}")
        if (full or name != TRAM_VIMO) and digest(path) != expected:
            raise ValueError(f"TRAM asset SHA-256 mismatch: {name}")
    return root


def resolve_tram_b_model(path=None):
    """Resolve and verify the same backward encoder used by the M0 and V8 Actors."""
    if path is None:
        candidates = (DEFAULT_TRAM_B, ROOT / ".local/ufo_v8/models/backward_encoder.onnx")
        selected = next((candidate for candidate in candidates if candidate.is_file()), DEFAULT_TRAM_B)
    else:
        selected = Path(path).expanduser()
    if not selected.is_file():
        raise FileNotFoundError(f"UFO backward encoder not found: {selected}; supply --tram-b-model")
    if digest(selected) != BACKWARD_SHA:
        raise ValueError(f"UFO backward encoder SHA-256 mismatch: {selected}")
    return selected.resolve()
