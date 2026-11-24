"""Frame/reference adapter contract; model-specific timing remains in each worker."""
from abc import ABC, abstractmethod
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class VisionReference:
    frame_id: int
    source_frame_id: int
    sample_time: float
    captured_at: float
    z: np.ndarray | None
    eof: bool = False
    root_position: np.ndarray | None = None
    root_quaternion: np.ndarray | None = None  # wxyz in RZ03, not env xyzw


class VisionBackend(ABC):
    outputs = frozenset({"z"})
    requires_calibration = False
    supports_fast_camera = False
    runtime_imports = ("torch", "torchvision", "cv2", "timm", "av", "ultralytics", "lap")

    @classmethod
    def verification_commands(cls, python, packages):
        """Additional vendor checks before the common backend load/warmup."""
        return []

    def run(self, **kwargs):
        # Workers retain their tested file/live timing, loss and EOF semantics.
        return self.worker.run(**kwargs)

    @abstractmethod
    def process(self, frames, *, finalize=False, on_frame=None):
        """Yield references for ordered Frames, with zero or more results per frame."""

    @abstractmethod
    def reset(self):
        """Discard temporal history on a new person/session."""

    def finish(self):
        return self.process((), finalize=True)

    def close(self):
        # Capture, preview and senders are scoped by run(); model resources live
        # only in the vision process. Do not clear a process-wide CUDA cache.
        close = getattr(self.worker, "close", None)
        if close is not None:
            close()
