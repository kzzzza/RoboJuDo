"""Low latency execution of the fixed 16-frame TRAM ViMo contract."""

import json
from pathlib import Path

import torch
from torch import nn

from robojudo.video.vision_accel import gpu_identity, sha256, trt_detector_predictor

DETECTOR_SHA256 = "3df4ada6b4dad6d657868f2fdf7faecfb34dcfccf3a25c4b82079064718524c8"
WINDOW = 16


class _RollingBackbone(nn.Module):
    """Keep the per-crop ViT feature maps on their original device."""

    def __init__(self, backbone):
        super().__init__()
        self.backbone = backbone
        self.reset()

    def reset(self):
        self.features = None
        self.primed = []

    def prime(self, image):
        if self.features is not None or len(self.primed) >= WINDOW - 1:
            raise RuntimeError("TRAM can prime at most the first 15 crops of a new window")
        self.primed.append(self.backbone(image))

    def forward(self, images):
        if len(images) != WINDOW or self.training:
            raise ValueError("TRAM backbone caching requires one evaluation window of 16 ordered crops")
        if self.features is None:
            # Bound warmup activation memory and use the same batch size for
            # every crop. ViT evaluates each image independently.
            remaining = images[len(self.primed) :]
            self.features = torch.cat(self.primed + [self.backbone(crop) for crop in remaining.split(1)], dim=0)
            self.primed.clear()
        else:
            self.features = torch.cat((self.features[1:], self.backbone(images[-1:])), dim=0)
        return self.features


class _WindowHMR(nn.Module):
    def __init__(self, hmr, accelerated):
        super().__init__()
        self.hmr = hmr
        self.device = next(hmr.parameters()).device
        use_cuda = self.device.type == "cuda"
        self.tf32 = accelerated and use_cuda and torch.cuda.get_device_capability(self.device)[0] >= 8
        if accelerated and use_cuda:
            # The original backbone already autocasts these operations to
            # FP16. Keeping only their weights in that dtype avoids recasting
            # ~600M frozen parameters on each crop. Leave residuals, layer
            # norms, positional embeddings and the temporal model in FP32.
            for operation in hmr.backbone.modules():
                if isinstance(operation, nn.Linear | nn.Conv2d):
                    operation.half()
        self.cached_backbone = _RollingBackbone(hmr.backbone) if accelerated else None
        self.backend = ("vimo-cached-fp16" if use_cuda else "vimo-cached-fp32") if accelerated else "vimo-reference"
        if self.tf32:
            self.backend += "-tf32-temporal"

    @property
    def motion_module(self):
        # The bundle's capture_window hooks the original last motion layer.
        return self.hmr.motion_module

    def reset(self):
        if self.cached_backbone is not None:
            self.cached_backbone.reset()

    @torch.inference_mode()
    def prime_crop(self, image):
        """Evaluate one normalized CHW crop while collecting the first window."""
        if self.cached_backbone is None:
            return
        image = torch.as_tensor(image, dtype=torch.float32, device=self.device)
        if image.shape != (3, 256, 256):
            raise ValueError("Expected one normalized TRAM crop with shape (3, 256, 256)")
        with torch.autocast("cuda", enabled=image.is_cuda):
            self.cached_backbone.prime(image[None, :, :, 32:-32])

    def forward(self, batch):
        if self.cached_backbone is None:
            return self.hmr(batch)

        from lib.utils.geometry import rot6d_to_rotmat_hmr2

        image = batch["img"]
        center, scale = batch["center"], batch["scale"]
        focal, principal = batch["img_focal"], batch["img_center"]
        bbox_info = self.hmr.bbox_est(center, scale, focal, principal)
        # This is also the original ViMo CUDA precision. Preserve FP32 in
        # the temporal, SMPL decoder, and motion stages below.
        with torch.autocast("cuda", enabled=image.is_cuda):
            features = self.cached_backbone(image[:, :, :, 32:-32]).float()

        # Keep the temporal tensors in FP32 while using TF32 matmul on
        # supported GPUs. Restore the caller's setting before decoding the
        # root geometry or running Stage 1/2, IK, and the B encoder.
        previous_precision = torch.get_float32_matmul_precision() if self.tf32 else None
        if previous_precision is not None:
            torch.set_float32_matmul_precision("high")
        try:
            if self.hmr.st_module is not None:
                _, _, height, width = features.shape
                boxes = bbox_info[:, :, None, None].expand(-1, -1, height, width)
                tokens = torch.cat((features, boxes), dim=1).permute(2, 3, 0, 1).flatten(0, 1)
                features = self.hmr.st_module(tokens).reshape(height, width, WINDOW, -1).permute(2, 3, 0, 1)
            pose, shape, camera, decoder = self.hmr.smpl_head(features, return_features=True)
            if self.motion_module is not None:
                pose = self.motion_module(torch.cat((pose, bbox_info), dim=-1)[None])[0]
        finally:
            if previous_precision is not None:
                torch.set_float32_matmul_precision(previous_precision)
        rotations = rot6d_to_rotmat_hmr2(pose).reshape(-1, 24, 3, 3)
        translation = self.hmr.get_trans(camera, center, scale, focal, principal)
        # ViMo.forward also skins a full SMPL mesh and projects its joints.
        # The bundle only reads the six fields captured here or by its hook;
        # the separate Stage 2 SMPL-foot geometry still runs unchanged.
        return dict(
            decoder_layer6=decoder["decoder_layer6"],
            pred_pose=pose,
            pred_shape=shape,
            pred_rotmat=rotations,
            trans_full=translation,
        ), None


def window_hmr(hmr, *, accelerated=True):
    """Wrap one pinned ViMo model for the bundle's `capture_window` API.

    The caller must reset on a track discontinuity or identity change.
    """
    if hmr.training:
        raise ValueError("TRAM window inference requires hmr.eval()")
    return _WindowHMR(hmr, accelerated).eval()


def _detector_engine(cache_dir, weights, device):
    """The shared detector cache is independent of HMR2 and TCAM."""
    import tensorrt
    import ultralytics

    cache_dir = Path(cache_dir)
    manifest = json.loads((cache_dir / "manifest.json").read_text())
    engine = cache_dir / "yolov8x.engine"
    if (
        manifest.get("version") != 1
        or manifest.get("sources", {}).get("models/yolov8x.pt") != sha256(weights)
        or manifest.get("torch") != torch.__version__
        or manifest.get("gpu") != gpu_identity(device)
        or manifest.get("tensorrt") != tensorrt.__version__
        or manifest.get("ultralytics") != ultralytics.__version__
        or not manifest.get("validation", {}).get("yolov8x")
        or manifest.get("artifacts", {}).get(engine.name) != sha256(engine)
    ):
        raise ValueError("TRAM detector TensorRT cache does not match the verified weights or local runtime")
    return engine


class _TrackRuntime:
    def __init__(self, model, predictor=None, half=False):
        self.model = model
        self.predictor = predictor
        self.half = half
        if predictor is not None:
            # Model.track registers persistent identity callbacks on the model.
            # An externally constructed TensorRT predictor must use that same
            # collection, just as Ultralytics' default predictor does.
            self.predictor.callbacks = self.model.callbacks

    def track(self, **kwargs):
        return self.model.track(predictor=self.predictor, half=self.half, **kwargs)


class _TramDetector:
    def __init__(self, adapter, yolo, backend):
        self.adapter = adapter
        self.yolo = yolo
        self.backend = backend

    def box(self, rgb):
        return self.adapter.box(rgb)

    def reset(self):
        self.adapter.track_id = None
        for tracker in getattr(self.yolo.predictor, "trackers", ()):
            tracker.reset()


def make_tram_detector(tram_root, device, cache_dir, backend="auto", *, accelerated=True):
    """Use the bundle's single-person tracking rules with a validated detector."""
    from bbox_detector import SinglePersonDetector
    from ultralytics import YOLO

    if backend not in ("auto", "torch", "tensorrt"):
        raise ValueError(f"Unknown TRAM detector backend: {backend}")
    weights = Path(tram_root) / "assets/detector/yolov8x.pt"
    if sha256(weights) != DETECTOR_SHA256:
        raise ValueError("Unexpected SHA-256 for TRAM YOLOv8x weights")
    is_cuda = torch.device(device).type == "cuda"
    if backend == "tensorrt" and not is_cuda:
        raise ValueError("TRAM detector TensorRT requires CUDA")
    engine = None
    if is_cuda and (backend == "tensorrt" or (backend == "auto" and accelerated)):
        try:
            engine = _detector_engine(cache_dir, weights, device)
        except (OSError, ValueError, ImportError) as exc:
            if backend == "tensorrt":
                raise RuntimeError("No usable YOLOv8x TensorRT cache for TRAM") from exc
            print(f"TRAM detector using Torch: {exc}", flush=True)
    half = is_cuda and (accelerated or engine is not None)
    yolo = YOLO(str(engine or weights), task="detect")
    predictor = trt_detector_predictor(device) if engine is not None else None
    name = "tensorrt-fp16" if engine is not None else "torch-fp16" if half else "torch-fp32"
    return _TramDetector(SinglePersonDetector(_TrackRuntime(yolo, predictor, half), device=device), yolo, name)
