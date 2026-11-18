"""Verified, project-local V7 assets and isolated inference package imports."""

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
V7_DIR = ROOT / ".local/ufo_v7/runtime"
TCN_GRU_DIR = ROOT / ".local/ufo_tcn_gru"
TCN_SHA = "b60099d39ae68108431c739bbc4c067523286c877b8243a4debdf5ff980418ba"


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for data in iter(lambda: f.read(8 << 20), b""):
            h.update(data)
    return h.hexdigest()


def package(name, path):
    path = Path(path).resolve()
    if name in sys.modules:
        if Path(sys.modules[name].__file__).resolve() != path / "__init__.py":
            raise ValueError(f"Inference package collision: {name}")
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path / "__init__.py", submodule_search_locations=[str(path)])
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def verify_v7(directory=V7_DIR):
    directory = Path(directory)
    m = json.loads((directory / "manifest.json").read_text())
    if (m.get("protocol"), m.get("observation_dim"), m.get("z_dim")) != ("v7_proprio_v3", 481, 256):
        raise ValueError("Unsupported V7 model contract")
    for name, sha in m["files_sha256"].items():
        p = Path(name)
        if p.is_absolute() or ".." in p.parts or digest(directory / p) != sha:
            raise ValueError(f"V7 asset verification failed: {name}")
    return m


def estimator_modules(directory=V7_DIR):
    import importlib

    package("_robojudo_v7_estimator", Path(directory) / "g1_state_estimator")
    return tuple(
        importlib.import_module("_robojudo_v7_estimator." + name)
        for name in ("batched_runtime", "deployment", "contracts")
    )


def load_root_head(device="cpu", directory=TCN_GRU_DIR):
    import importlib

    directory = Path(directory)
    if digest(directory / "best.pt") != TCN_SHA:
        raise ValueError("TCN-GRU weight SHA mismatch")
    sources = json.loads((directory / "installed_sources.json").read_text())
    for name, sha in sources.items():
        p = Path(name)
        if p.is_absolute() or ".." in p.parts or digest(directory / p) != sha:
            raise ValueError(f"TCN-GRU source SHA mismatch: {name}")
    package("_robojudo_root_head", directory / "inference_code/distill_uz")
    module = importlib.import_module("_robojudo_root_head.root_motion.model")
    return (
        module.load_model(
            directory / "best.pt",
            device=device,
            expected_snapshot_sha256="3df17b03ec58bc0d4399e6ed2ea3b6800c568283fe4dcc80e6b9129f5131e7ac",
        )
        .float()
        .eval()
    )
