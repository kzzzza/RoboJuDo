# Fix OMP perfmance issue on ARM platform (Jetson)
import os
import platform
import sys
from pathlib import Path

if platform.machine().startswith("aarch64"):
    os.environ["OMP_NUM_THREADS"] = "1"

import argparse
import logging
import time
from collections import deque


logger = logging.getLogger("robojudo")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "-c",
        "--config",
        type=str,
        default="g1",
        help="Name of the config class to use",
    )
    parser.add_argument("--show-reference", action="store_true", help="Show a translucent reference in the viewer")
    parser.add_argument("--record-video", default=None, metavar="PATH", help="Record a headless MP4")
    parser.add_argument("--video-content", choices=("actual", "comparison"), default="actual")
    parser.add_argument("--latent-dir", help="Directory with z.npy and timestamps.npy for a video-file config")
    parser.add_argument("--latent-variant", choices=("tcn", "tcn-gru", "teacher"), default=None)
    parser.add_argument("--latent-socket", default="/tmp/robojudo_ufo_latent.sock")
    parser.add_argument("--latent-port", type=int, default=5541,
                        help="Jetson loopback TCP port for SSH-forwarded video z")
    parser.add_argument("--max-steps", type=int, default=None, help="Stop after this many control cycles")
    parser.add_argument("--metrics-json", help="Write video experiment metrics to this JSON path")
    parser.add_argument("--net-if", help="Explicit workstation/robot DDS network interface")
    parser.add_argument(
        "--policy-path", help="Heading .pt checkpoint (C_full4); preserve the configured default when omitted"
    )
    parser.add_argument("--sensor-clock", choices=("tick", "dds-source"), default=None,
                        help="Raw sensor clock for heading-policy real environments")
    add_unified_arguments(parser)
    add_trial_arguments(parser, control=True)
    args = parser.parse_args()
    if args.record_video and args.show_reference:
        parser.error("--record-video is headless; use --video-content comparison for the reference")
    return args


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from robojudo.deploy.models import add_unified_arguments, configure_policy_options
from robojudo.deploy.options import add_trial_arguments
from robojudo.deploy.reporting import write_video_report
from robojudo.video import ufo_trace


def main():
    args = parse_args()
    if args.record_video:
        os.environ["MUJOCO_GL"] = "egl"

    import robojudo.pipeline
    from robojudo.config.config_manager import ConfigManager

    logger.info(f"Using config: {args.config}")
    config_manager = ConfigManager(config_name=args.config)

    cfg = config_manager.get_cfg()
    from robojudo.video.sim_recording import DISPLAY_ENV
    if cfg.env.is_sim and os.environ.get(DISPLAY_ENV) == '1':
        # The independent comparison process renders the live simulator state.
        cfg.env.render = False
    configure_policy_options(cfg, args)
    ufo_trace.configure(args.trace_dir)
    if args.net_if:
        if not hasattr(cfg.env, "unitree"):
            raise ValueError("--net-if requires a Unitree environment")
        cfg.env.unitree.net_if = args.net_if
    if cfg.env.env_type == "UnitreeG1DdsEnv" and not cfg.env.unitree.net_if:
        raise ValueError("Workstation G1 control requires --net-if")
    for controller in cfg.ctrl:
        if controller.ctrl_type == "LatentCtrl":
            controller.variant = args.latent_variant
            if controller.source == "file":
                if not args.latent_dir:
                    raise ValueError("--latent-dir is required for a video-file config")
                controller.z_dir = args.latent_dir
            elif controller.source == "socket":
                controller.socket_path = args.latent_socket
            elif controller.source == "tcp":
                if not 1 <= args.latent_port <= 65535:
                    raise ValueError("--latent-port must be between 1 and 65535")
                controller.tcp_port = args.latent_port
            if args.video_content == "comparison":
                raise ValueError("Video z has no reference qpos; use --video-content actual")
    if args.record_video or args.show_reference:
        if cfg.env.env_type not in ("MujocoEnv", "SensorMujocoEnv"):
            raise ValueError("Reference visualization and video recording require MujocoEnv")
        cfg.env.video_path = args.record_video
        cfg.env.video_content = args.video_content
        cfg.env.render = args.show_reference or (cfg.env.render and not args.record_video)
        cfg.env.show_reference = args.show_reference

    pipeline_type = cfg.pipeline_type

    pipeline_class = getattr(robojudo.pipeline, pipeline_type)
    logger.info(f"Using pipeline: {pipeline_type} -> {pipeline_class}")

    pipeline = pipeline_class(cfg=cfg)
    from robojudo.video.sim_recording import SimulationPublisher
    recording = SimulationPublisher.from_environment(pipeline.env)
    cycle_times = deque(maxlen=4096)
    started_at = time.monotonic()
    cycle_count = 0
    full_compute_max = 0.0
    overrun_count = 0

    try:
        if not cfg.env.is_sim:
            pipeline.prepare()
        elif getattr(pipeline, "_has_default_pose_mode", False):
            pipeline._set_default_pose_mode(True)
            logger.warning("Sim mode — holding default pose, press R to start motion")

        while args.max_steps is None or pipeline.timestep < args.max_steps:
            time_start = time.monotonic()
            pipeline.step()
            if recording is not None:
                recording.publish(getattr(pipeline, "real_state", "RUNNING"))
            time_end = time.monotonic()
            time_diff = time_end - time_start
            cycle_times.append(time_diff)
            cycle_count += 1
            full_compute_max = max(full_compute_max, time_diff)
            overrun_count += int(time_diff > pipeline.dt)

            # keep the pipeline running at the desired frequency
            if not cfg.run_fullspeed:
                time_diff = pipeline.dt - time_diff
                if time_diff > 0:
                    time.sleep(time_diff)
                elif not cfg.env.is_sim:
                    logger.error(f"Warning: frame drop -> {time_diff}")
                    if time_diff < -0.2:
                        logger.critical("Exiting due to excessive frame drop")
                        break
            if getattr(pipeline, "video_sim_done", False):
                break
    except KeyboardInterrupt:
        logger.info("Interrupted; finalizing simulation outputs")
    finally:
        if recording is not None:
            recording.close()
        stop_before_report = getattr(pipeline, "stop_before_report", False)
        try:
            if stop_before_report:
                # Finalize the dual-policy state and fresh-feedback hold before
                # writing potentially slow metrics, and preserve the exit reason.
                pipeline.safe_stop()
            if args.metrics_json and getattr(pipeline, "_video_mode", False):
                write_video_report(pipeline, cfg, args, cycle_times, started_at,
                                   cycle_count, full_compute_max, overrun_count)
        finally:
            try:
                safe_stop = getattr(pipeline, "safe_stop", None)
                if safe_stop is not None and not stop_before_report:
                    safe_stop()
            finally:
                try:
                    pipeline.ctrl_manager.shutdown()
                finally:
                    pipeline.env.shutdown()


if __name__ == "__main__":
    main()
