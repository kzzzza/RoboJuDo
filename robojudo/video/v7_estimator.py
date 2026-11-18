"""Ordered raw sensors -> isolated CPU 200Hz FK/contact/InEKF process.

Only this module's owner transports DDS. The child has no robot SDK or publisher.
"""

import gc
import json
import multiprocessing as mp
import os
import queue
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .cpu_affinity import pin_cpu
from .model_assets import V7_DIR, estimator_modules, verify_v7


class EstimatorFault(RuntimeError):
    pass


@dataclass(frozen=True)
class SensorSample:
    timestamp: float
    received_at: float
    q: np.ndarray
    dq: np.ndarray
    gyro: np.ndarray
    force: np.ndarray


class SensorResampler:
    """Device-clock interpolation, never interpolate over a missing native sample."""

    def __init__(self):
        self.previous = None
        self.period = None
        self.next_time = None

    def push(self, sample):
        values = np.concatenate((sample.q, sample.dq, sample.gyro, sample.force))
        if (
            sample.q.shape != (29,)
            or sample.dq.shape != (29,)
            or sample.gyro.shape != (3,)
            or sample.force.shape != (3,)
            or not np.isfinite(values).all()
            or not np.isfinite([sample.timestamp, sample.received_at]).all()
        ):
            raise EstimatorFault("Invalid raw sensor sample")
        old = self.previous
        self.previous = sample
        if old is None:
            self.next_time = sample.timestamp + 0.005
            return [sample]
        dt = sample.timestamp - old.timestamp
        if self.period is None:
            if min(abs(dt - 0.002), abs(dt - 0.005)) > 1e-5:
                raise EstimatorFault(f"Unsupported native sensor period {dt:.6f}s")
            self.period = 0.002 if abs(dt - 0.002) < abs(dt - 0.005) else 0.005
        if abs(dt - self.period) > 1e-5:
            raise EstimatorFault(f"Missing/out-of-order native sensor sample: dt={dt:.6f}s")
        result = []
        while self.next_time <= sample.timestamp + 1e-8:
            a = np.clip((self.next_time - old.timestamp) / dt, 0.0, 1.0)
            result.append(
                SensorSample(
                    self.next_time,
                    old.received_at * (1 - a) + sample.received_at * a,
                    *(getattr(old, key) * (1 - a) + getattr(sample, key) * a for key in ("q", "dq", "gyro", "force")),
                )
            )
            self.next_time += 0.005
        return result


class DeviceTickClock:
    def __init__(self, unit=0.001):
        self.unit = unit
        self.previous = None
        self.total = 0

    def convert(self, tick):
        tick = int(tick)
        if self.previous is not None:
            delta = (tick - self.previous) & 0xFFFFFFFF
            if not 0 < delta < 0x80000000:
                raise EstimatorFault("Repeated/out-of-order device tick")
            self.total += delta
        self.previous = tick
        return self.total * self.unit


class SensorEngine:
    """Exact supplied inference math; Actor/reference clocks live in the parent."""

    def __init__(self, directory=V7_DIR):
        import torch

        self.torch = torch
        self.directory = Path(directory)
        self.manifest = verify_v7(directory)
        runtime, deployment, contracts = estimator_modules(directory)
        config = json.loads((self.directory / "estimator.json").read_text())
        contact = runtime.load_contact(self.directory / "contact.pt", self.manifest["contact_sha256"], "cpu")
        contact.eval().requires_grad_(False)
        self.runtime = runtime.BatchedEstimator(contact, config, 1, device="cpu", dtype=torch.float64)
        self.fk = torch.jit.load(str(self.directory / "kinematics.pt"), map_location="cpu").eval()
        self.R_BI = torch.tensor(self.manifest["R_BI"], dtype=torch.float64)
        t_BI = torch.tensor(self.manifest["t_BI"], dtype=torch.float64)
        self.frontend = deployment.SensorFrontend(self.runtime, self.R_BI.T, -(self.R_BI.T @ t_BI))
        self.leg = [self.manifest["joint_names"].index(k) for k in contracts.LEG_JOINTS]
        self.reset()

    def reset(self):
        # The supplied GRU/filter replace buffers inside inference_mode; resetting
        # those buffers must remain in the same mode as sensor inference.
        with self.torch.inference_mode():
            self.frontend.reset(self.torch.tensor([0]))
        self.initialized = False
        self.ticks = 0

    def step(self, sample):
        torch = self.torch
        with torch.inference_mode():
            q, dq, gyro, force = (
                torch.as_tensor(v, dtype=torch.float64).reshape(1, -1)
                for v in (sample.q, sample.dq, sample.gyro, sample.force)
            )
            feet, velocity = self.fk(q, dq)
            f = self.frontend
            if not self.initialized:
                R, p = f.initial_pose(force, feet)
                self.runtime.reset(torch.tensor([0]), R, torch.zeros_like(p), p)
                f.q.copy_(q)
                f.dq.copy_(dq)
                f.gyro.copy_(gyro)
                self.initialized = True
            else:
                f.step(gyro, force, q, dq, feet, velocity, self.leg)
                self.ticks += 1
                if self.ticks % 4 == 0:
                    f.control_tick()
            R, p, v = f.pelvis()
            omega = (self.R_BI @ (gyro - self.runtime.filter.bg)[0]).numpy()
            result = dict(
                ready=bool(f.ready[0]),
                count=int(f.count[0]),
                R=R[0].numpy().copy(),
                p=p[0].numpy().copy(),
                v=v[0].numpy().copy(),
                q=sample.q.copy(),
                dq=sample.dq.copy(),
                omega=omega.copy(),
                rho=float(f.confidence()[0, 0]),
                timestamp=sample.timestamp,
                received_at=sample.received_at,
                gyro_norm=float(np.linalg.norm(sample.gyro)),
                dq_max=float(np.max(np.abs(sample.dq))),
                force_norm=float(np.linalg.norm(sample.force)),
                contact_probability=float(self.runtime.probability.max()),
                upright=float(sample.force[2] / max(np.linalg.norm(sample.force), 1e-12)),
            )
            if not np.isfinite(np.concatenate([result[k].ravel() for k in ("R", "p", "v", "q", "dq", "omega")])).all():
                raise EstimatorFault("Nonfinite state estimate")
            return result


# Fixed, atomic shared-memory snapshot. Raw queue is lossless/fail-closed; snapshots
# are latest-value and can be overwritten between 50Hz control observations.
SNAPSHOT_SIZE = 93


def _run(directory, raw, commands, shared, started, stop, fault, errors, affinity):
    import torch

    try:
        # Spawn inherits its parent's affinity; restore the original allowed set
        # before selecting the separate estimator core.
        if affinity is not None:
            os.sched_setaffinity(0, affinity)
        pin_cpu("estimator")
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        engine = SensorEngine(directory)
        q = np.array(engine.manifest["default_q"])
        # Exercise calibration completion and contact corrections too: first use
        # of those branches must not compile/allocate during a real handoff.
        for i in range(240):
            engine.step(
                SensorSample(i * 0.005, time.monotonic(), q, np.zeros(29), np.zeros(3), np.array([0.0, 0.0, 9.81]))
            )
        engine.reset()
        gc.collect()
        gc.disable()  # Streaming objects are acyclic/refcounted; no cyclic-GC pause in the 5ms loop.
        resampler = SensorResampler()
        epoch, reset_after = 0, -float("inf")
        durations = []
        maximum, samples, overruns = 0.0, 0, 0
        started.set()
        while not stop.is_set():
            try:
                sample = raw.get(timeout=0.05)
            except queue.Empty:
                continue
            while True:
                try:
                    epoch, reset_after = commands.get_nowait()
                    engine.reset()
                except queue.Empty:
                    break
            for current in resampler.push(sample):
                if current.received_at < reset_after:
                    continue
                if time.monotonic() - current.received_at > 0.02:
                    raise EstimatorFault(
                        f"Sensor processing backlog exceeded 20ms (samples={samples}, max_compute={maximum:.6f}s)"
                    )
                began = time.monotonic()
                result = engine.step(current)
                duration = time.monotonic() - began
                maximum = max(maximum, duration)
                overruns += int(duration > 0.005)
                samples += 1
                durations.append(duration)
                if len(durations) > 4096:
                    durations.pop(0)
                payload = [
                    epoch,
                    result["ready"],
                    result["timestamp"],
                    result["received_at"],
                    time.monotonic(),
                    result["rho"],
                    result["count"],
                    duration,
                    maximum,
                    samples,
                    float(np.percentile(durations, 99)),
                    overruns,
                ]
                payload.extend(
                    result[k] for k in ("gyro_norm", "dq_max", "force_norm", "contact_probability", "upright")
                )
                for key in ("R", "p", "v", "omega", "q", "dq"):
                    payload.extend(result[key].ravel())
                with shared.get_lock():
                    shared[: len(payload)] = payload
    except KeyboardInterrupt:
        stop.set()
        started.set()
    except BaseException as exc:
        fault.set()
        try:
            errors.put_nowait(str(exc))
        except queue.Full:
            pass
        started.set()


class EstimatorProcess:
    def __init__(self, directory=V7_DIR, *, affinity=None):
        context = mp.get_context("spawn")
        self.raw = context.Queue(128)
        self.commands = context.Queue(8)
        self.errors = context.Queue(1)
        self.shared = context.Array("d", SNAPSHOT_SIZE)
        self.started, self.stop, self.fault = (context.Event() for _ in range(3))
        self.epoch = 0
        self._error = None
        self.process = context.Process(
            target=_run,
            args=(
                str(directory),
                self.raw,
                self.commands,
                self.shared,
                self.started,
                self.stop,
                self.fault,
                self.errors,
                affinity,
            ),
            daemon=True,
            name="V7Estimator",
        )
        self.process.start()
        try:
            if not self.started.wait(20):
                raise EstimatorFault("Estimator startup timeout")
            self.check()
        except BaseException:
            self.close()
            raise

    def check(self):
        if self.fault.is_set() or not self.process.is_alive():
            if self._error is None:
                try:
                    self._error = self.errors.get(timeout=0.001)
                except queue.Empty:
                    self._error = "Estimator worker exited"
            raise EstimatorFault(self._error)

    def submit(self, sample):
        self.check()
        try:
            self.raw.put_nowait(sample)
        except queue.Full as exc:
            self.fault.set()
            self._error = "Raw sensor buffer overflow"
            raise EstimatorFault(self._error) from exc

    def calibrate(self):
        self.check()
        self.epoch += 1
        self.commands.put_nowait((self.epoch, time.monotonic()))
        return self.epoch

    def latest(self, *, require_fresh=False, clock=time.monotonic):
        self.check()
        with self.shared.get_lock():
            values = np.array(self.shared[:])
        if not values[9]:
            if require_fresh:
                raise EstimatorFault("No sensor estimate")
            return None
        result = dict(
            epoch=int(values[0]),
            ready=bool(values[1]),
            timestamp=values[2],
            received_at=values[3],
            processed_at=values[4],
            rho=values[5],
            count=int(values[6]),
            compute_s=values[7],
            compute_max_s=values[8],
            samples=int(values[9]),
            compute_p99_s=values[10],
            overruns=int(values[11]),
        )
        result.update(
            zip(("gyro_norm", "dq_max", "force_norm", "contact_probability", "upright"), values[12:17], strict=True)
        )
        offset = 17
        for key, size, shape in (
            ("R", 9, (3, 3)),
            ("p", 3, (3,)),
            ("v", 3, (3,)),
            ("omega", 3, (3,)),
            ("q", 29, (29,)),
            ("dq", 29, (29,)),
        ):
            result[key] = values[offset : offset + size].reshape(shape).copy()
            offset += size
        result["age_s"] = clock() - result["received_at"]
        if require_fresh and not 0 <= result["age_s"] <= 0.02:
            raise EstimatorFault(f"State estimate stale: {result['age_s']:.4f}s")
        return result

    def close(self):
        self.stop.set()
        self.process.join(timeout=2)
        if self.process.is_alive():
            self.process.terminate()
            self.process.join(timeout=2)
        for q in (self.raw, self.commands, self.errors):
            q.cancel_join_thread()
            q.close()
