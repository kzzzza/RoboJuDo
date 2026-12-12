"""Original robot-motion teacher using the shared capture/transport lifecycle."""
from pathlib import Path

from . import vision_registry
from .tcn import TcnBackend


@vision_registry.register
class TeacherBackend(TcnBackend):
    variant = "teacher"
    outputs = frozenset({"z", "root_position", "root_quaternion"})
    # Preserve the teacher experiment's explicit budget across the raw-decoder
    # migration. Capture timestamps remain unchanged; other backends keep theirs.
    reference_max_age_s = .5

    def __init__(self, options):
        from robojudo.video.teacher import TeacherVisionWorker, FastTeacherVisionWorker

        fast = options.vision_profile == "low-latency" or (
            options.vision_profile == "auto" and options.camera is not None
            and options.device.startswith("cuda"))
        if fast:
            self.worker = FastTeacherVisionWorker(
                Path(options.packages), self.variant, options.device,
                cache_dir=options.accel_dir, hmr_backend=options.hmr_backend,
                detector_backend=options.detector_backend)
        else:
            self.worker = TeacherVisionWorker(Path(options.packages), self.variant, options.device)
