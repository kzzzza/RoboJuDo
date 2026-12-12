"""Shared TCN vision options for all launchers."""


def add_vision_arguments(parser):
    parser.add_argument("--display_ref", "--display-ref", action="store_true",
                        help="Teacher: live RGB/follow/fixed comparison in sim; raw Decoder reference on real")
    parser.add_argument("--camera-rotate", type=int, choices=(0, 90, 180, 270), default=0)
    parser.add_argument("--packages", default=".local/rgb_bfm")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--vision-profile", choices=("auto", "legacy", "low-latency"), default="auto")
    parser.add_argument("--hmr-backend", choices=("auto", "torch", "tensorrt"), default="auto")
    parser.add_argument("--detector-backend", choices=("auto", "torch", "tensorrt"), default="auto")
    parser.add_argument("--accel-dir", default=".local/vision_accel")


def validate_display_ref(args, parser):
    import os
    if not getattr(args, "display_ref", False):
        return
    if args.variant != "teacher":
        parser.error("--display_ref requires --variant teacher")
    if not getattr(args, "check_runtime", False) and not os.environ.get("DISPLAY"):
        parser.error("--display_ref requires a desktop DISPLAY")
