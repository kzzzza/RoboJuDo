"""TCN adapters: shared image/TCAM front end, independent causal heads."""
from pathlib import Path
from . import vision_registry
from .base import VisionBackend, VisionReference


@vision_registry.register
class TcnBackend(VisionBackend):
    supports_fast_camera = True
    variant = "tcn"

    @classmethod
    def verification_commands(cls, python, packages):
        names = ["original"] + (["tcn"] if cls.variant == "tcn" else [])
        return [[python, str(Path(packages) / f"{name}_pipeline/pipeline.py"), "--verify"] for name in names]

    def __init__(self, options):
        fast = options.vision_profile == "low-latency" or (
            options.vision_profile == "auto" and options.camera is not None
            and options.device.startswith("cuda"))
        if fast:
            from robojudo.video.vision_fast import FastVisionWorker
            self.worker = FastVisionWorker(Path(options.packages), self.variant, options.device,
                                           cache_dir=options.accel_dir, hmr_backend=options.hmr_backend,
                                           detector_backend=options.detector_backend)
        else:
            from robojudo.video.vision_worker import VisionWorker
            self.worker = VisionWorker(Path(options.packages), self.variant, options.device)

    def reset(self):
        self.worker.reset_stream()

    def process(self, frames, *, finalize=False, on_frame=None):
        for batch in self.worker.process(frames, finalize=finalize, on_frame=on_frame):
            # The root worker exposes the root of the latest emitted sample.
            # Never pair an earlier z with that root.
            selected = batch[-1:] if "root_quaternion" in self.outputs else batch
            for sample, z, eof in selected:
                root = self.worker.last_root_reference
                p, q = (root[1], root[2]) if root is not None and root[0] == sample.index else (None, None)
                yield VisionReference(sample.index, sample.source_frame_id, sample.sample_time,
                                      sample.captured_at, z, eof, p, q)


@vision_registry.register
class TcnGruBackend(TcnBackend):
    variant = "tcn-gru"
    outputs = frozenset({"z", "root_position", "root_quaternion"})
