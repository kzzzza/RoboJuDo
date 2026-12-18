"""Stable UFO run reports, separate from the generic control runner."""
import json
import time
import numpy as np


def write_video_report(pipeline, cfg, args, cycle_times, started_at, cycle_count, full_compute_max, overrun_count):
    metrics = list(pipeline.video_metrics)
    ages = np.asarray([row["capture_to_pd_s"] for row in metrics
                       if row["capture_to_pd_s"] is not None], dtype=np.float64)
    produced = np.asarray([row["produce_to_pd_s"] for row in metrics
                           if row["produce_to_pd_s"] is not None], dtype=np.float64)
    heights = np.asarray([row["base_height_m"] for row in metrics
                          if "base_height_m" in row], dtype=np.float64)
    first_low = next((row["step"] for row in metrics
                      if row.get("base_height_m", float("inf")) < 0.45), None)
    first_fall = next((row["step"] for row in metrics
                       if row.get("base_height_m", float("inf")) < 0.45
                       and row.get("base_tilt_rad", 0.0) > 1.0), None)
    report = {"config": args.config, "variant": args.latent_variant,
              "steps": pipeline.timestep, "policy_steps": len(metrics),
              "unique_latent_frames": len({row["latent_frame"] for row in metrics}),
              "low_height_step": first_low, "fall_step": first_fall,
              "min_base_height_m": float(heights.min()) if len(heights) else None,
              "capture_to_pd_p50_s": float(np.percentile(ages, 50)) if len(ages) else None,
              "capture_to_pd_p95_s": float(np.percentile(ages, 95)) if len(ages) else None,
              "produce_to_pd_p50_s": float(np.percentile(produced, 50)) if len(produced) else None,
              "produce_to_pd_p95_s": float(np.percentile(produced, 95)) if len(produced) else None,
              "samples": metrics}
    if getattr(pipeline, "ufo_only", False):
        report["unique_latent_frames"] = len({
            (row["video_session"], row["video_frame"]) for row in metrics if row.get("z_source") == "video"
        })
        report["ufo_only"] = True
        report["ufo_model"] = pipeline.ufo_model
    if getattr(cfg.policy, "policy_path", None) is not None:
        report["policy_version"] = pipeline.policy_version
        report["policy_path"] = cfg.policy.policy_path
    if hasattr(pipeline, "metrics"):
        report["dual_policy"] = pipeline.metrics()
        report["policy_steps_total"] = pipeline.counts["video_policy_steps"]
    if cfg.env.env_type == "UnitreeG1DdsEnv":
        report["dds"] = pipeline.env.metrics()
        report["real_state"] = pipeline.real_state
        report["fault_stopped"] = pipeline._fault_stop
        report["stop_reason"] = pipeline.stop_reason
    report["control_timing"] = {
        "configured_hz": pipeline.freq, "cycles": cycle_count,
        "elapsed_s": time.monotonic() - started_at,
        "compute_p95_s": float(np.percentile(cycle_times, 95)) if cycle_times else None,
        "compute_p99_s": float(np.percentile(cycle_times, 99)) if cycle_times else None,
        "compute_p95_scope": "last 4096 cycles",
        "compute_max_s": full_compute_max if cycle_count else None,
        "overrun_count": overrun_count,
    }
    from pathlib import Path
    target = Path(args.metrics_json)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, indent=2) + "\n")
