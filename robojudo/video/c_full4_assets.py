"""Pinned selected16000 z-correction source package and shared frozen Actor."""

import json
from pathlib import Path

from .model_assets import ROOT, digest
ACTOR_SHA = "2f9b19917f6d432b1ab62ec8eacd88704eda23b898ce7a8d7ef7968a3b4f9d74"
BACKWARD_SHA = "4e79c623773cd9da38a3b8c91bd9799fe8dc5804ece51682f223b33bcbbaaa19"
CONTRACT_SHA = "c5be113ffe393dd412295738c6e2c119c1add6a076843ee1c60eb95dc24a99e4"


MODEL_DIR = ROOT / ".local/ufo_c_full4"
DEFAULT_POLICY = MODEL_DIR / "best.pt"
CHECKPOINT_SHA = "d67eda4c55b1c06fcb9e818d0a1ef3e0a98f5fd914ea663c00ff93e8cfcec4b7"
DOCUMENTATION_SHA = "7d00cbb04202abcc56e7ab5c30434945bec3a75e7091f124ef90bffcd1b83d7f"
PROTOCOL = "ufo_c_full4_heading_v1"


def resolve_policy(path=None, directory=MODEL_DIR):
    candidate = Path(path or Path(directory) / "best.pt").expanduser().resolve()
    if not candidate.is_file():
        raise FileNotFoundError(f"C_full4 checkpoint not found: {candidate}; run scripts/setup_ufo_c_full4.py")
    if digest(candidate) != CHECKPOINT_SHA:
        raise ValueError("C_full4 requires the selected16000 checkpoint SHA-256")
    return candidate


def verify_source(directory=MODEL_DIR):
    root = Path(directory).expanduser().resolve()
    manifest = root / "DOCUMENTATION_SHA256.json"
    if digest(manifest) != DOCUMENTATION_SHA:
        raise ValueError("C_full4 documentation manifest SHA mismatch")
    inventory = json.loads(manifest.read_text())
    for name, expected in inventory.items():
        member = Path(name)
        if member.is_absolute() or ".." in member.parts or not (root / member).resolve().is_relative_to(root):
            raise ValueError("Unsafe C_full4 asset path")
        if digest(root / member) != expected:
            raise ValueError(f"C_full4 asset SHA mismatch: {name}")
    interface = json.loads((root / "INTERFACE.json").read_text())
    if (interface["checkpoint_sha256"], interface["actor_sha256"], interface["backward_sha256"]) != (
        CHECKPOINT_SHA,
        ACTOR_SHA,
        BACKWARD_SHA,
    ):
        raise ValueError("Unsupported C_full4 frozen model contract")
    return interface


def verify_c_full4(directory=MODEL_DIR):
    interface = verify_source(directory)
    root = Path(directory)
    if digest(root / "models/ufo_policy.onnx") != ACTOR_SHA:
        raise ValueError("C_full4 frozen Actor SHA mismatch")
    if digest(root / "models/contract.json") != CONTRACT_SHA:
        raise ValueError("C_full4 robot contract SHA mismatch")
    return interface


def policy_identity(directory=MODEL_DIR, policy_path=None):
    verify_c_full4(directory)
    path = resolve_policy(policy_path, directory)
    return dict(
        policy_path=str(path),
        policy_sha256=digest(path),
        actor_sha256=ACTOR_SHA,
        contract_sha256=CONTRACT_SHA,
        interface_sha256=digest(Path(directory) / "INTERFACE.json"),
        correction_space="z",
        selected_step=16000,
    )


def load_checkpoint(path):
    """Allow only the pinned checkpoint's NumPy RNG containers, never arbitrary pickle globals."""
    import numpy as np
    import torch
    from numpy.core.multiarray import _reconstruct

    path = resolve_policy(path)
    allowed = [(_reconstruct, "numpy.core.multiarray._reconstruct"), np.ndarray, np.dtype, type(np.dtype("uint32"))]
    with torch.serialization.safe_globals(allowed):
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if (
        checkpoint["state"]["step"] != 16000
        or checkpoint["config"]["group"] != "C_full4"
        or checkpoint["config"]["correction_space"] != "z"
        or checkpoint["config"]["frozen_hashes"]["actor"] != ACTOR_SHA
        or checkpoint["config"]["frozen_hashes"]["backward"] != BACKWARD_SHA
    ):
        raise ValueError("Incompatible C_full4 checkpoint contract")
    return checkpoint
