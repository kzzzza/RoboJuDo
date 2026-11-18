"""Process-local CPU selection for the opt-in V7 runtime."""

import os
from pathlib import Path


def pin_cpu(role):
    """Keep the two CPU loops on different performance cores, on this process only.

    Linux's hybrid-core migration otherwise produces 3x estimator tail latency.
    Overrides are explicit logical CPU IDs; no governor/priority/system changes.
    """
    if not hasattr(os, "sched_getaffinity"):
        return None
    allowed = sorted(os.sched_getaffinity(0))
    override = os.environ.get("UFO_V7_" + role.upper() + "_CPU")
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
