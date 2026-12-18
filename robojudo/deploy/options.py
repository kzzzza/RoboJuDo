"""Shared vision and control options for UFO launchers."""
import json
from pathlib import Path


def _absolute_path(value):
    if not value.strip():
        raise ValueError("Empty path")
    return str(Path(value).expanduser().resolve())


def add_trial_arguments(parser, *, vision=False, control=False):
    group = parser.add_argument_group("RGB-BFM experiments")
    if vision:
        group.add_argument("--teacher-angular", action="store_true",
                           help="Teacher: use the latest angular velocity interval")
        group.add_argument("--teacher-joint", action="store_true",
                           help="Teacher: use the latest joint velocity interval")
        group.add_argument("--teacher-valid-dt", action="store_true",
                           help="Teacher: use capture intervals and ignore held slots")
        group.add_argument("--xy-config", type=_absolute_path, metavar="JSON",
                           help="Teacher: fixed-camera XY reference only (live timing for video)")
    if control:
        group.add_argument("--yaw-blend", choices=("full", "mid", "adaptive"),
                           help="C_full4 yaw correction strength (default: full)")
    group.add_argument("--trace-dir", type=_absolute_path, metavar="DIR",
                       help="Record timing events to a separate directory for this run")


def teacher_argv(args):
    flags = []
    for option in ("teacher-angular", "teacher-joint", "teacher-valid-dt"):
        if getattr(args, option.replace("-", "_")):
            flags.append("--" + option)
    if args.xy_config is not None:
        flags.extend(["--xy-config", args.xy_config])
    return flags


def validate_trial_arguments(args, parser):
    # Combined launchers call this after selecting the actual default variant.
    if teacher_argv(args):
        variants = getattr(args, "variants", None) or [args.variant]
        if "teacher" not in variants or getattr(args, "mode", None) == "transport":
            parser.error("Teacher options require the teacher variant and RGB inference")
        if args.xy_config is not None and not Path(args.xy_config).is_file():
            parser.error(f"--xy-config file not found: {args.xy_config}")
        if args.xy_config is not None and getattr(args, "camera", None) is not None:
            try:
                config = json.loads(Path(args.xy_config).read_text(encoding="utf-8"))
            except (OSError, ValueError) as error:
                parser.error(f"Invalid --xy-config: {error}")
            if not isinstance(config, dict):
                parser.error("--xy-config must contain a JSON object")
            feedback = getattr(args, "h_release", None) or getattr(args, "mt_release", None)
            if feedback and config.get("schema") != "rgb-bfm-hmr2-xy-v1":
                parser.error("Position feedback requires a token camera calibration from scripts/calibrate_ufo_camera.py")
            if config.get("camera_rotate", args.camera_rotate) != args.camera_rotate:
                parser.error("--camera-rotate must match the XY calibration")
    if getattr(args, "yaw_blend", None) is not None and args.policy_version != "c-full4":
        parser.error("--yaw-blend requires --policy-version c-full4")
    if args.trace_dir and Path(args.trace_dir).exists() and not Path(args.trace_dir).is_dir():
        parser.error("--trace-dir must be a directory")


def trial_commands(args, variant=None):
    """Return separate argument lists for vision and control, before changing cwd."""
    trace = []
    if args.trace_dir:
        directory = Path(args.trace_dir)
        if variant is not None:
            directory = directory / variant
        trace = ["--trace-dir", str(directory)]
    vision = teacher_argv(args) if (variant or args.variant) == "teacher" else []
    yaw = getattr(args, "yaw_blend", None)
    control = ["--yaw-blend", yaw] if yaw is not None else []
    return vision + trace, control + trace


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
