"""Create the fixed-camera XY configuration for a stationary Azure Kinect DK."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import zipfile

# Use the vision environment without importing the robot controller package.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "robojudo"))
from video.k4a_calibration import CalibrationCamera
from video.root_xy import configured

TOKEN_SHA256 = "8debf00c2e6250b0fc98f9b6a593f341c4b722ec6878b8d69f2ab720a31f4451"


def calibrate(args):
    output = args.output.expanduser().absolute()
    if output.suffix.lower() != ".json" or output.is_symlink():
        raise ValueError("--output must be a JSON file, not a symlink")
    if output.exists() and not args.overwrite:
        raise FileExistsError(f"{output} exists. Use --overwrite to recalibrate")
    weights = (args.coefficients.expanduser().absolute() if args.coefficients
               else output.with_name("token.npz"))
    if not weights.is_file():
        raise FileNotFoundError(f"Place the HMR2 XY model at {weights} or specify --coefficients")
    if weights.stat().st_size > 65536 or hashlib.sha256(weights.read_bytes()).hexdigest() != TOKEN_SHA256:
        raise ValueError(f"Unexpected token.npz SHA-256: {weights}")
    print("Keep the camera stationary. Leave a wide area of floor visible for automatic height.",
          flush=True)
    data = CalibrationCamera(args.camera).measure(args.height_m, args.camera_rotate)
    data.update(schema="rgb-bfm-hmr2-xy-v1", sha256=TOKEN_SHA256,
                coefficients=os.path.relpath(weights, output.parent))
    output.parent.mkdir(parents=True, exist_ok=True)
    stream = tempfile.NamedTemporaryFile("w", dir=output.parent, encoding="utf-8", delete=False)
    temporary = Path(stream.name)
    try:
        with stream:
            json.dump(data, stream, indent=2, allow_nan=False)
            stream.write("\n")
        # Validate using the exact deployment reader before publishing the file.
        configured(temporary)
        if args.overwrite:
            os.replace(temporary, output)
        else:
            os.link(temporary, output)
    finally:
        temporary.unlink(missing_ok=True)
    method = "measured" if args.height_m is not None else "floor estimate"
    print(f"RGB {data['image_size']}, up={data['up']}, height={data['height_m']:.3f} m ({method})")
    print(f"Verify the height, then launch Teacher with --xy-config {str(output)!r}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera-backend", choices=("k4a",), default="k4a")
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--camera-rotate", type=int, choices=(0, 90, 180, 270), default=0,
                        help="Same clockwise rotation in degrees as the camera launcher")
    parser.add_argument("--height-m", type=float,
                        help="RGB optical center height above floor in meters (default: estimate from depth)")
    parser.add_argument("--coefficients", type=Path, help="Default: token.npz next to the output")
    parser.add_argument("--output", type=Path, default=Path(".local/xy/camera.json"))
    parser.add_argument("--overwrite", action="store_true", help="Replace an existing camera JSON after validation")
    args = parser.parse_args(argv)
    if args.camera < 0:
        parser.error("--camera must be nonnegative")
    if args.height_m is not None and not .35 <= args.height_m <= 3.5:
        parser.error("--height-m must be between 0.35 and 3.5 meters")
    try:
        calibrate(args)
    except (OSError, RuntimeError, ValueError, AttributeError, zipfile.BadZipFile) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
