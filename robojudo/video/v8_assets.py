"""Verified heading-residual assets, for the frozen M0 actor and yaw residual."""

import json
import os
from pathlib import Path

from .model_assets import ROOT, digest
from .cpu_affinity import cpu_override

V8_DIR = ROOT / ".local/ufo_v8"
MODEL_NAMES = ("abc", "A24", "A36", "A48", "A60", "Afull", "C32", "C64")
DEFAULT_POLICY = V8_DIR / "models/C64.pt"
ACTOR_SHA = "2f9b19917f6d432b1ab62ec8eacd88704eda23b898ce7a8d7ef7968a3b4f9d74"
BACKWARD_SHA = "4e79c623773cd9da38a3b8c91bd9799fe8dc5804ece51682f223b33bcbbaaa19"
CONTRACT_SHA = "c5be113ffe393dd412295738c6e2c119c1add6a076843ee1c60eb95dc24a99e4"


def actor_worker_cpu(allowed):
    """Use a spare physical performance core, separate from control/IMU/vision."""
    if allowed is None:
        return None
    override = os.environ.get("UFO_V8_ACTOR_CPU")
    topology = []
    for cpu in sorted(allowed):
        base = Path(f"/sys/devices/system/cpu/cpu{cpu}")
        try:
            topology.append(
                (
                    cpu,
                    int((base / "cpufreq/cpuinfo_max_freq").read_text()),
                    (
                        int((base / "topology/physical_package_id").read_text()),
                        int((base / "topology/core_id").read_text()),
                    ),
                )
            )
        except OSError:
            if override is not None:
                raise ValueError("Cannot verify the V8 Actor CPU's physical-core topology") from None
            return None
    if not topology:
        return None
    maximum = max(v[1] for v in topology)
    cores = {}
    performance = []
    # Match the existing shared pin_cpu() defaults exactly when locating the
    # reserved logical CPUs; compare their full socket/core identity below.
    default_cores, defaults = set(), []
    for cpu, freq, core in topology:
        if freq >= 0.8 * maximum and core not in cores:
            cores[core] = cpu
            performance.append(cpu)
        if freq >= 0.8 * maximum and core[1] not in default_cores:
            default_cores.add(core[1])
            defaults.append(cpu)
    physical = {cpu: core for cpu, _, core in topology}
    reserved = {
        int(cpu_override(role, defaults[index % len(defaults)]))
        for role, index in (("CONTROL", 1), ("ESTIMATOR", 2), ("VISION", 3))
    }
    if not reserved.issubset(physical):
        raise ValueError("A reserved V8 control/IMU/vision CPU is unavailable")
    reserved_cores = {physical[cpu] for cpu in reserved}
    if override is not None:
        selected = int(override)
        if selected not in physical or physical[selected] in reserved_cores:
            raise ValueError(
                "V8 Actor worker CPU must be available and on a separate physical core from control/IMU/vision"
            )
        return selected
    if len(performance) > 4:
        for cpu in performance[4:] + performance[:4]:
            if physical[cpu] not in reserved_cores:
                return cpu
    return None


def resolve_policy(path=None, directory=V8_DIR):
    root = Path(directory).expanduser().resolve()
    candidate = Path(path or root / "models/C64.pt").expanduser()
    if candidate.is_file():
        return candidate.resolve()
    if len(candidate.parts) == 1 and candidate.stem in MODEL_NAMES:
        candidate = root / "models" / (candidate.stem + ".pt")
    if not candidate.is_file():
        raise FileNotFoundError(f"V8 policy not found: {candidate}; install the model package first")
    return candidate.resolve()


def verify_v8(directory=V8_DIR):
    root = Path(directory).expanduser().resolve()
    inventory = {}
    for line in (root / "SHA256SUMS").read_text().splitlines():
        sha, name = line.split(maxsplit=1)
        name = name.lstrip("*")
        item = Path(name)
        if item.is_absolute() or ".." in item.parts or not (root / item).resolve().is_relative_to(root):
            raise ValueError("Unsafe V8 asset member")
        if digest(root / item) != sha:
            raise ValueError(f"V8 asset SHA mismatch: {name}")
        inventory[name] = sha
    if inventory.get("models/ufo_policy.onnx") != ACTOR_SHA or inventory.get("models/contract.json") != CONTRACT_SHA:
        raise ValueError("Unsupported V8 Actor/observation contract")
    if any(f"models/{name}.pt" not in inventory for name in MODEL_NAMES):
        raise ValueError("Incomplete V8 model package")
    contract = json.loads((root / "models/contract.json").read_text())
    if (contract.get("state_dim"), contract.get("z_dim")) != (64, 256) or len(set(contract["joint_names"])) != 29:
        raise ValueError("Unsupported V8 state or joint dimensions")
    return contract, inventory


def control_profile(directory=V8_DIR):
    import yaml

    contract, _ = verify_v8(directory)
    control = yaml.safe_load((Path(directory) / "robot/control_reference.yaml").read_text())["training"]["control"]

    def gains(kind):
        result = []
        for name in contract["joint_names"]:
            matches = [value for key, value in control[kind].items() if key in name]
            if len(matches) != 1:
                raise ValueError(f"Ambiguous V8 {kind} mapping: {name}")
            result.append(matches[0])
        return result

    return dict(
        kp=gains("stiffness"),
        kd=gains("damping"),
        effort_limits=control["effort_limit"],
        action_scale=control["action_scale"],
        normalization=control["normalize_action_to"],
        action_clip=control["action_clip_value"],
    )


def policy_identity(directory=V8_DIR, policy_path=None):
    _, inventory = verify_v8(directory)
    path = resolve_policy(policy_path, directory)
    return dict(
        policy_path=str(path),
        policy_sha256=digest(path),
        actor_sha256=inventory["models/ufo_policy.onnx"],
        contract_sha256=inventory["models/contract.json"],
    )
