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
        self.reference_display = None
        from robojudo.video.teacher import TeacherVisionWorker, FastTeacherVisionWorker

        teacher_options = dict(
            teacher_joint=getattr(options, "teacher_joint", False),
            teacher_angular=getattr(options, "teacher_angular", False),
            teacher_valid_dt=getattr(options, "teacher_valid_dt", False),
            xy_config=getattr(options, "xy_config", None),
        )
        fast = options.vision_profile == "low-latency" or (
            options.vision_profile == "auto" and options.camera is not None
            and options.device.startswith("cuda"))
        if fast:
            self.worker = FastTeacherVisionWorker(
                Path(options.packages), self.variant, options.device,
                cache_dir=options.accel_dir, hmr_backend=options.hmr_backend,
                detector_backend=options.detector_backend, **teacher_options)
        else:
            self.worker = TeacherVisionWorker(Path(options.packages), self.variant, options.device,
                                              **teacher_options)

    def start_reference_display(self, *, allowed_cpus=None):
        import os
        from robojudo.video.reference_display import ReferenceDisplay, ReferencePublisher, RECORD_REFERENCE_ENV
        from robojudo.video.sim_recording import SOCKET_ENV, DISPLAY_ENV
        if os.environ.get(DISPLAY_ENV) != '1':
            self.reference_display = ReferenceDisplay(allowed_cpus=allowed_cpus)
        recorder = os.environ.get(SOCKET_ENV) if os.environ.get(RECORD_REFERENCE_ENV) == "1" else None
        self.worker.reference_publisher = ReferencePublisher(self.reference_display.socket_path if self.reference_display else None,
                                                            self.worker.head.adapter, recorder)

    def close(self):
        publisher = getattr(self.worker, "reference_publisher", None)
        if publisher:
            publisher.close()
        if self.reference_display:
            self.reference_display.close()
        super().close()
