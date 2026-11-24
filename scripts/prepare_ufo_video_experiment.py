"""Prepare full-video TCN latents using the shared RGB/TCAM feature extractor."""

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _check(path, variant):
    z = np.load(path / "z.npy", allow_pickle=False)
    timestamps = np.load(path / "timestamps.npy", allow_pickle=False)
    if (z.dtype != np.float32 or z.ndim != 2 or z.shape[1] != 256 or
            timestamps.shape != (len(z),) or not np.isfinite(z).all() or
            not np.allclose(np.linalg.norm(z, axis=1), 16, atol=1e-3)):
        raise ValueError(f"Invalid {variant} output")
    return z, timestamps


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", default=str(Path.home() / "Videos/dance_bilbil.mp4"))
    parser.add_argument("--packages", default=".local/rgb_bfm")
    parser.add_argument("--output", default=".local/video_runs/dance_bilbil")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    video = Path(args.video).expanduser().resolve()
    packages = Path(args.packages).expanduser().resolve()
    output = Path(args.output).expanduser().resolve()
    if not video.is_file():
        raise FileNotFoundError(video)
    output.mkdir(parents=True, exist_ok=True)
    target = output / "tcn"
    shared = output / "features"
    for directory in (target, shared):
        if directory.exists() and any(directory.iterdir()):
            raise FileExistsError(f"Experiment output must be empty: {directory}")
    shared.mkdir(exist_ok=True)
    from robojudo.video.offline import extract_full_video_u
    began = time.monotonic()
    u, timestamps = extract_full_video_u(video, packages, shared, args.device)
    subprocess.run([sys.executable, str(packages / "tcn_pipeline/pipeline.py"), "--u", str(u),
                    "--timestamps", str(timestamps), "--output", str(target), "--device", args.device], check=True)
    z, times = _check(target, "tcn")
    metadata = {"variant": "tcn", "algorithm": "full-video", "video_sha256": _sha256(video),
                "z_sha256": _sha256(target / "z.npy")}
    (target / "latent_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    report = {"video": str(video), "frames": len(times), "device": args.device,
              "wall_seconds": time.monotonic() - began, "variants": {"tcn": metadata}}
    (output / "offline_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
