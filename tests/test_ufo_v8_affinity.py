"""Mocked CPU topology, no model loading, process affinity changes or hardware."""

from pathlib import Path

import pytest

from robojudo.video.v8_assets import actor_worker_cpu


@pytest.fixture
def topology(monkeypatch):
    for role in ("CONTROL", "ESTIMATOR", "VISION"):
        monkeypatch.delenv(f"UFO_V7_{role}_CPU", raising=False)
    monkeypatch.delenv("UFO_V8_ACTOR_CPU", raising=False)
    original = Path.read_text
    entries = {}

    def read(path, *args, **kwargs):
        name = str(path)
        if name.startswith("/sys/devices/system/cpu/cpu"):
            if name not in entries:
                raise FileNotFoundError(name)
            return str(entries[name])
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", read)

    def configure(rows):
        entries.clear()
        for cpu, package, core, freq in rows:
            base = f"/sys/devices/system/cpu/cpu{cpu}"
            entries[base + "/topology/physical_package_id"] = package
            entries[base + "/topology/core_id"] = core
            entries[base + "/cpufreq/cpuinfo_max_freq"] = freq
        return {row[0] for row in rows}

    return configure


def p_cores(count=6):
    return [(cpu, 0, cpu // 2, 5000000) for cpu in range(count * 2)]


def test_default_assignment_unchanged(topology):
    allowed = topology(p_cores() + [(i, 0, i - 6, 3700000) for i in range(12, 20)])
    assert actor_worker_cpu(allowed) == 8


@pytest.mark.parametrize("cpu", [2, 3, 4, 5, 6, 7])
def test_override_rejects_reserved_cores_and_smt_siblings(topology, monkeypatch, cpu):
    allowed = topology(p_cores())
    monkeypatch.setenv("UFO_V8_ACTOR_CPU", str(cpu))
    with pytest.raises(ValueError, match="physical core"):
        actor_worker_cpu(allowed)


def test_override_can_select_unused_sibling(topology, monkeypatch):
    allowed = topology(p_cores())
    monkeypatch.setenv("UFO_V8_ACTOR_CPU", "9")
    assert actor_worker_cpu(allowed) == 9


def test_auto_avoids_sibling_of_explicit_reserved_cpu(topology, monkeypatch):
    allowed = topology(p_cores())
    monkeypatch.setenv("UFO_V7_CONTROL_CPU", "9")
    assert actor_worker_cpu(allowed) == 10


def test_override_outside_allowed_is_rejected(topology, monkeypatch):
    allowed = topology(p_cores())
    monkeypatch.setenv("UFO_V8_ACTOR_CPU", "99")
    with pytest.raises(ValueError, match="available"):
        actor_worker_cpu(allowed)


def test_identical_core_ids_on_different_packages_are_distinct(topology, monkeypatch):
    rows = [
        (0, 0, 0, 5000000),
        (1, 0, 0, 5000000),
        (2, 0, 1, 5000000),
        (3, 0, 1, 5000000),
        (4, 1, 0, 5000000),
        (5, 1, 0, 5000000),
        (6, 1, 1, 5000000),
        (7, 1, 1, 5000000),
        (8, 1, 2, 5000000),
        (9, 1, 2, 5000000),
        (10, 1, 3, 5000000),
        (11, 1, 3, 5000000),
    ]
    allowed = topology(rows)
    for role, cpu in (("CONTROL", 2), ("ESTIMATOR", 4), ("VISION", 6)):
        monkeypatch.setenv(f"UFO_V7_{role}_CPU", str(cpu))
    monkeypatch.setenv("UFO_V8_ACTOR_CPU", "0")
    assert actor_worker_cpu(allowed) == 0


def test_auto_defaults_match_shared_pin_selection_on_multiple_packages(topology):
    # pin_cpu deduplicates core_id across packages. Its defaults here are
    # control=2, estimator=8, vision=10, so the automatic actor cannot pick 8.
    rows = [
        (0, 0, 0, 5000000),
        (1, 0, 0, 5000000),
        (2, 0, 1, 5000000),
        (3, 0, 1, 5000000),
        (4, 1, 0, 5000000),
        (5, 1, 0, 5000000),
        (6, 1, 1, 5000000),
        (7, 1, 1, 5000000),
        (8, 1, 2, 5000000),
        (9, 1, 2, 5000000),
        (10, 1, 3, 5000000),
        (11, 1, 3, 5000000),
    ]
    allowed = topology(rows)
    assert actor_worker_cpu(allowed) == 0


def test_unknown_topology_falls_back_without_override(topology, monkeypatch):
    topology([])
    assert actor_worker_cpu({0}) is None
    monkeypatch.setenv("UFO_V8_ACTOR_CPU", "0")
    with pytest.raises(ValueError, match="topology"):
        actor_worker_cpu({0})


def test_insufficient_physical_cores_preserves_single_thread_fallback(topology):
    assert actor_worker_cpu(topology(p_cores(4))) is None
    assert actor_worker_cpu(set()) is None
    assert actor_worker_cpu(None) is None
