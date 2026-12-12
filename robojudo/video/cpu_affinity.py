"""Process-local CPU selection for the independent control, estimator and vision runtimes."""

import os
import logging
from pathlib import Path


def cpu_override(role, default=None):
    """Version-neutral override; retain the old environment spelling for migration."""
    key = "UFO_" + role.upper() + "_CPU"
    if key in os.environ:
        return os.environ[key]
    legacy = "UFO_V7_" + role.upper() + "_CPU"
    if legacy in os.environ:
        logging.getLogger(__name__).warning("%s is deprecated; use %s", legacy, key)
        return os.environ[legacy]
    return default


def pin_cpu(role):
    """Keep the two CPU loops on different performance cores, on this process only.

    Linux's hybrid-core migration otherwise produces 3x estimator tail latency.
    Overrides are explicit logical CPU IDs; no governor/priority/system changes.
    """
    if not hasattr(os, "sched_getaffinity"):
        return None
    allowed = sorted(os.sched_getaffinity(0))
    override = cpu_override(role)
    if override is not None:
        cpu = int(override)
        if cpu not in allowed:
            raise ValueError(f"Unavailable {role} CPU: {cpu}")
    else:
        topology = []
        for cpu_id in allowed:
            base = Path(f"/sys/devices/system/cpu/cpu{cpu_id}")
            try:
                topology.append(
                    (
                        cpu_id,
                        int((base / "cpufreq/cpuinfo_max_freq").read_text()),
                        int((base / "topology/core_id").read_text()),
                    )
                )
            except OSError:
                return None
        highest = max(row[1] for row in topology)
        cores = {}
        candidates = []
        for cpu_id, freq, core in topology:
            if freq >= highest * 0.8 and core not in cores:
                candidates.append(cpu_id)
                cores[core] = True
        index = {"control": 1, "estimator": 2, "vision": 3}[role]
        cpu = candidates[index % len(candidates)]
    os.sched_setaffinity(0, {cpu})
    return cpu


def actor_worker_cpu(allowed):
    """Use a spare physical performance core, separate from control/IMU/vision."""
    if allowed is None:
        return None
    override = cpu_override("ACTOR")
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
                raise ValueError("Cannot verify the Heading Actor CPU's physical-core topology") from None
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
        raise ValueError("A reserved Heading control/IMU/vision CPU is unavailable")
    reserved_cores = {physical[cpu] for cpu in reserved}
    if override is not None:
        selected = int(override)
        if selected not in physical or physical[selected] in reserved_cores:
            raise ValueError(
                "Heading Actor worker CPU must be available and on a separate physical core from control/IMU/vision"
            )
        return selected
    if len(performance) > 4:
        for cpu in performance[4:] + performance[:4]:
            if physical[cpu] not in reserved_cores:
                return cpu
    return None
