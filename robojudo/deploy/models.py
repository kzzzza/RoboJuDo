"""Control selection metadata; policy implementations use the native registry."""
from dataclasses import dataclass
from importlib import import_module
import logging
from pathlib import Path
from robojudo.video.backends import backend_type


@dataclass(frozen=True)
class ControlModel:
    policy_type: str
    default_vision: str
    reference_inputs: frozenset[str]
    config_suffix: str = ""
    requires_amo: bool = False
    supports_policy_path: bool = False
    supports_sensor_clock: bool = False
    assets_module: str | None = None

    def assets(self):
        if self.assets_module is None:
            raise ValueError(f"{self.policy_type} has no heading checkpoint bundle")
        return import_module(self.assets_module)


CONTROL_MODELS = {
    "m0": ControlModel("UfoM0Policy", "tcn", frozenset({"z"})),
    "c-full4": ControlModel("UfoCFull4Policy", "tcn-gru", frozenset({"z", "root_quaternion"}),
                            "_c_full4", True, True, True,
                            "robojudo.video.c_full4_assets"),
}


def validate_reference(model, variant):
    missing = model.reference_inputs - backend_type(variant).outputs
    if missing:
        raise ValueError(f"{model.policy_type} requires reference fields {sorted(missing)}; {variant} cannot provide them")


def add_unified_arguments(parser, *, launcher=False):
    parser.add_argument("--model", choices=("stable", "192m"), dest="ufo_model",
                        help="Unified UFO motion bundle: stable (default) or experimental 192m + C14000")
    parser.add_argument("--new-assets", help="192m assets directory (default: .local/ufo_192m/assets)")
    if launcher:
        parser.add_argument("--ufo-only", action="store_true",
                            help="One matched UFO Actor for walking and editable Teacher video")
    else:
        parser.add_argument("--backward-path", help="Stable UFO B ONNX used by the Teacher")
    parser.add_argument("--control-input", choices=("unitree", "keyboard", "joystick"))
    parser.add_argument("--mouse-hands", action="store_true", help="Enable drag/wheel hand edits")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--h-release", help="G1-H-v1 directory for video XY feedback")
    group.add_argument("--mt-release", help="MT mt2 precise release for video XY feedback (3 s stationary at Y)")


def _has_edits(args):
    keys = ("control_input", "mouse_hands", "h_release", "mt_release", "backward_path", "ufo_model", "new_assets")
    return any(getattr(args, key, None) for key in keys)


def _check_bundle(args):
    new = getattr(args, "ufo_model", None) == "192m"
    path = getattr(args, "new_assets", None)
    if path is not None and (not new or not path.strip()):
        raise ValueError("--new-assets needs --model 192m and a non-empty path")
    if new and (args.policy_path is not None or getattr(args, "backward_path", None) is not None):
        raise ValueError("192m loads its own B and C14000. Remove --policy-path and --backward-path")


def new_directory(args, root):
    """Resolve the selected 192M package relative to the deployment repository."""
    return (root / Path(args.new_assets or ".local/ufo_192m/assets").expanduser()).resolve()


def unified_flags(args, root, *, real):
    if not args.ufo_only:
        return [], []
    source = args.control_input or ("unitree" if real else "keyboard")
    flags = ["--control-input", source]
    if getattr(args, "ufo_model", None) == "192m":
        flags += ["--model", "192m", "--new-assets", str(new_directory(args, root))]
    else:
        packages = (root / args.packages).resolve()
        flags += ["--backward-path", str(packages / "original_pipeline/models/ufo_g1/backward_encoder.onnx")]
    if args.mouse_hands:
        flags.append("--mouse-hands")
    for flag, path in (("--h-release", args.h_release), ("--mt-release", args.mt_release)):
        if path is not None:
            flags += [flag, str((root / Path(path).expanduser()).resolve())]
    return ["--emit-editable"], flags


def select_control(args, parser):
    unified = getattr(args, "ufo_only", False)
    if unified:
        try:
            _check_bundle(args)
        except ValueError as exc:
            parser.error(str(exc))
        if args.with_amo or args.policy_version not in (None, "c-full4") or args.variant not in (None, "teacher"):
            parser.error("--ufo-only requires Teacher + C_full4 without --with-amo")
        for path in (args.h_release, args.mt_release):
            if path is not None and (not path.strip() or not args.xy_config):
                parser.error("Position feedback requires a release directory and calibrated token --xy-config")
        if args.control_input == "unitree" and not hasattr(args, "net_if"):
            parser.error("unitree input requires a real G1 DDS workstation")
        args.policy_version, args.variant = "c-full4", "teacher"
    elif _has_edits(args):
        parser.error("manual editing options require --ufo-only")
    args.policy_version = args.policy_version or "m0"
    model = CONTROL_MODELS[args.policy_version]
    if args.policy_path is not None and not model.supports_policy_path:
        parser.error("--policy-path requires --policy-version c-full4")
    if getattr(args, "sensor_clock", "tick") != "tick" and not model.supports_sensor_clock:
        parser.error("--sensor-clock dds-source requires --policy-version c-full4")
    args.variant = args.variant or model.default_vision
    from .options import validate_display_ref
    validate_display_ref(args, parser)
    try:
        validate_reference(model, args.variant)
    except ValueError as exc:
        parser.error(str(exc))
    args.with_amo |= model.requires_amo and not unified
    return model


def configure_policy_options(cfg, args):
    if getattr(cfg, "pipeline_type", "") == "UfoUnifiedPipeline":
        _check_bundle(args)
        if args.latent_variant not in (None, "teacher"):
            raise ValueError("Unified control requires an editable Teacher stream")
        args.latent_variant = "teacher"
        cfg.control_input = args.control_input or cfg.control_input
        if cfg.control_input == "unitree" and cfg.env.is_sim:
            raise ValueError("Unitree input requires real G1 DDS")
        cfg.mouse_hands = args.mouse_hands
        cfg.h_release, cfg.mt_release, cfg.backward_path = args.h_release, args.mt_release, args.backward_path
    elif _has_edits(args):
        raise ValueError("Manual editing requires a unified pipeline configuration")
    policy_type = cfg.policy.policy_type
    model = next((m for m in CONTROL_MODELS.values() if m.policy_type == policy_type), None)
    yaw_blend = getattr(args, "yaw_blend", None)
    if yaw_blend is not None:
        if model is not CONTROL_MODELS["c-full4"]:
            raise ValueError("--yaw-blend requires a C_full4 configuration")
        if yaw_blend not in ("full", "mid", "adaptive"):
            raise ValueError("--yaw-blend must be full, mid or adaptive")
        cfg.policy.yaw_blend = yaw_blend
    sensor_clock = getattr(args, "sensor_clock", None)
    if sensor_clock is not None:
        if model is None or not model.supports_sensor_clock or not hasattr(cfg.env, "sensor_clock"):
            raise ValueError("--sensor-clock requires a heading-policy real environment")
        if sensor_clock not in ("tick", "dds-source"):
            raise ValueError("Unknown sensor clock")
        cfg.env.sensor_clock = sensor_clock
    if model is None:
        if args.policy_path is not None:
            raise ValueError("--policy-path requires a C_full4 configuration")
        return
    args.latent_variant = args.latent_variant or model.default_vision
    validate_reference(model, args.latent_variant)
    budget = backend_type(args.latent_variant).reference_max_age_s
    if budget is not None:
        logging.getLogger("robojudo").info("%s visual reference age/idle budget: %.3fs",
                                            args.latent_variant, budget)
        for controller in cfg.ctrl:
            if controller.ctrl_type == "LatentCtrl" and controller.source != "file":
                controller.max_age_seconds = budget
                controller.stale_seconds = budget
        if hasattr(cfg, "visual_timeout_s"):
            cfg.visual_timeout_s = budget
    if args.policy_path is not None:
        if not model.supports_policy_path:
            raise ValueError("--policy-path requires a C_full4 configuration")
        cfg.policy.policy_path = str(model.assets().resolve_policy(args.policy_path, cfg.policy.model_dir))
    if getattr(args, "ufo_model", None) == "192m":
        # Same heading/Teacher transport, separate and indivisible motion bundle.
        if model is not CONTROL_MODELS["c-full4"] or cfg.pipeline_type != "UfoUnifiedPipeline":
            raise ValueError("192m requires unified Teacher control")
        directory = new_directory(args, Path(__file__).resolve().parents[2])
        cfg.policy.model_dir = str(directory)
        cfg.policy.policy_path = str(directory / "heading.pt")
        cfg.policy.policy_type = "Ufo192Policy"
