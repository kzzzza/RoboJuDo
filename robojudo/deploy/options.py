"""Shared vision options and fixed-camera validation for all launchers."""
from pathlib import Path


def add_vision_arguments(parser):
    parser.add_argument("--camera-rotate", type=int, choices=(0, 90, 180, 270), default=0)
    parser.add_argument("--packages", default=".local/rgb_bfm")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--vision-profile", choices=("auto", "legacy", "low-latency"), default="auto")
    parser.add_argument("--hmr-backend", choices=("auto", "torch", "tensorrt"), default="auto")
    parser.add_argument("--detector-backend", choices=("auto", "torch", "tensorrt"), default="auto")
    parser.add_argument("--accel-dir", default=".local/vision_accel")
    parser.add_argument("--tram-dir", default=".local/ufo_tram", help="Installed TRAM model directory")
    parser.add_argument("--tram-calibration", help="Camera .npz for static/online-fixed; omit with auto-fixed")
    parser.add_argument("--tram-b-model", help="Optional compatible TRAM backward encoder ONNX file")
    parser.add_argument("--tram-extrinsics", choices=("static", "online-fixed", "auto-fixed"), default="static",
                        help="auto-fixed: estimate from an initially upright person without a calibration file; "
                             "online-fixed: live k4a tilt/floor updates from a calibrated seed")


def tram_options(args, parser, root):
    if args.tram_extrinsics == "auto-fixed" and args.variant != "tram":
        parser.error("--tram-extrinsics auto-fixed requires --variant tram")
    if args.tram_extrinsics == "online-fixed" and (args.variant != "tram"
            or args.camera_backend != "k4a" or args.camera_rotate != 0
            or args.camera is None):
        parser.error("--tram-extrinsics online-fixed requires live unrotated k4a with --variant tram")
    if args.variant != "tram":
        return []
    if args.tram_extrinsics == "auto-fixed" and args.tram_calibration:
        parser.error("--tram-extrinsics auto-fixed cannot be combined with --tram-calibration")
    if args.tram_extrinsics != "auto-fixed" and not args.tram_calibration:
        parser.error("--variant tram requires --tram-calibration or --tram-extrinsics auto-fixed")
    options = ["--tram-dir",
               str((root / Path(args.tram_dir).expanduser()).resolve()), "--tram-extrinsics", args.tram_extrinsics]
    if args.tram_calibration:
        calibration = Path(args.tram_calibration).expanduser().resolve()
        if not calibration.is_file():
            parser.error(f"TRAM calibration file does not exist: {calibration}")
        options += ["--tram-calibration", str(calibration)]
    if args.tram_b_model is not None:
        options += ["--tram-b-model", str(Path(args.tram_b_model).expanduser().resolve())]
    return options
