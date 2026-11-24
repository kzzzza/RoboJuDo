"""TRAM adapter, retaining its causal window and fixed-camera estimation."""
from dataclasses import replace
from . import vision_registry
from .base import VisionBackend, VisionReference


@vision_registry.register
class TramBackend(VisionBackend):
    outputs = frozenset({"z", "root_position", "root_quaternion"})
    requires_calibration = False  # auto-fixed estimates it at startup; other modes require a file.

    def __init__(self, options):
        from robojudo.video.tram_worker import TramVisionWorker
        self.worker = TramVisionWorker(options.tram_dir, options.tram_calibration, options.tram_b_model,
                                       options.device, cache_dir=options.accel_dir, profile=options.vision_profile,
                                       hmr_backend=options.hmr_backend, detector_backend=options.detector_backend,
                                       extrinsics_mode=options.tram_extrinsics)

    def reset(self):
        self.worker.reset()
        self._last_reference = None

    def process(self, frames, *, finalize=False, on_frame=None):
        last = getattr(self, "_last_reference", None)
        for frame in frames:
            frame = replace(frame, rgb=self.worker.calibration.rectify(frame.rgb))
            try:
                command = self.worker.push(frame)
            except self.worker.track_unavailable:
                self.reset()
                last = None
                command = None
            if on_frame is not None and not on_frame(frame, self.worker.detected_box):
                break
            if command is not None:
                last = VisionReference(frame.index, frame.index, command.timestamp_s,
                                       frame.captured_at, command.z, False,
                                       command.pose[:3], command.pose[[6, 3, 4, 5]])
                self._last_reference = last
                yield last
        if finalize and last is not None:
            yield replace(last, eof=True)
            self._last_reference = None
