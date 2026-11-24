"""Full-video TCN preparation; distinct from causal live/video replay."""
from pathlib import Path
import numpy as np
from .vision_worker import _load_bundle


def extract_full_video_u(video, packages, output, device):
    import torch
    from ultralytics import YOLO
    bundle = _load_bundle(Path(packages) / "original_pipeline")
    import video_frontend as vf
    vf.ROOT = Path(output)
    info = bundle.load_info()
    temporal = info["inference_config"]
    window = info["window"]
    cross = temporal["cross_window_config"]
    # The feature-only path must select exactly the same windows as the former
    # teacher path. Reject a changed package rather than silently changing u.
    if (window["length"], window["overlap"], window["context_span"], window["bidirectional"]) != (
        temporal["window_length"], cross["overlap_frames"], cross["context_span"], cross["attention"]["bidirectional"]):
        raise ValueError("Full-video frontend window contracts differ")
    boxes, fps, _ = vf.track_boxes(Path(video), YOLO(str(bundle.ROOT / "models/yolov8x.pt")), device, 18000)
    features, source_times = vf.visual_features(Path(video), boxes, bundle.load_visual(device), torch, device, 4)
    indices, times, _ = vf.frame_selection(source_times, fps, "resample30")
    u, windows = bundle.encode_features(features[indices], bundle.load_frontend(device), device)
    output = Path(output)
    for name, array in (("u", u), ("timestamps", times), ("source_frame_index", indices), ("bbox", boxes),
                        ("u_window_start", windows)):
        np.save(output / (name + ".npy"), array)
    return output / "u.npy", output / "timestamps.npy"
