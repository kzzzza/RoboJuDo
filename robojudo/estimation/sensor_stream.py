"""Raw robot sensors, device clocks and ordered 200 Hz resampling."""
from dataclasses import dataclass
import numpy as np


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
    """Interpolate strict native samples or an upstream-validated DDS time stream."""

    def __init__(self, native_rates_hz=(200, 500), *, variable_rate=False):
        self.native_periods = tuple(1 / rate for rate in native_rates_hz)
        self.variable_rate = variable_rate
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
        if self.variable_rate:
            if dt <= 0:
                raise EstimatorFault(f"Repeated/out-of-order timed sensor sample: dt={dt:.6f}s")
        elif self.period is None:
            period = min(self.native_periods, key=lambda value: abs(dt - value))
            if abs(dt - period) > 1e-5:
                raise EstimatorFault(f"Unsupported native sensor period {dt:.6f}s")
            self.period = period
        elif abs(dt - self.period) > 1e-5:
            raise EstimatorFault(
                f"Missing/out-of-order native sensor sample: dt={dt:.6f}s, expected {self.period:.6f}s"
            )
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
