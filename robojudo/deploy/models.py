"""Control selection metadata; policy implementations use the native registry."""
from dataclasses import dataclass
from importlib import import_module
import logging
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


def select_control(args, parser):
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
    args.with_amo |= model.requires_amo
    return model


def configure_policy_options(cfg, args):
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
