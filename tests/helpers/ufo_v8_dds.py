"""V8/HG transport fixture: domain 121, loopback only, no physical dynamics.

This program is intentionally not a real-robot launcher. Both participants are
forced onto lo with multicast disabled before any SDK channel is constructed.
"""

import argparse
import json
import multiprocessing as mp
import os
import queue
import socket
import struct
import sys
import threading
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
from workstation_dds_loopback import DOMAIN, ROOT, configure_loopback

sys.path.insert(0, str(ROOT))


def isolated_participant():
    assert DOMAIN == 121
    os.environ.pop("CYCLONEDDS_URI", None)
    configure_loopback()


def peer(inbox, outbox, hz, sensor_clock):
    if hasattr(os, "sched_getaffinity") and 6 in os.sched_getaffinity(0):
        os.sched_setaffinity(0, {6})  # Spare core; no vision process is used in this fixture.
    isolated_participant()
    from unitree_sdk2py.core.channel import ChannelFactory, ChannelPublisher, ChannelSubscriber
    from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowState_
    from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_, LowState_
    from unitree_sdk2py.utils.crc import CRC

    from robojudo.config.g1.env.g1_env_cfg import G1_29DoF
    from robojudo.video.v8_assets import verify_v8

    contract, _ = verify_v8()
    names = G1_29DoF().joint_names
    positions = np.asarray([contract["default_joint_angles"][name] for name in names], dtype=float)
    limits = np.asarray(G1_29DoF().position_limits)
    crc = CRC()
    lock = threading.Lock()
    statistics = dict(commands=0, bad_crc=0, bad_fields=0, states=0)

    def command(message):
        q = np.asarray([motor.q for motor in message.motor_cmd[:29]])
        kp = np.asarray([motor.kp for motor in message.motor_cmd[:29]])
        kd = np.asarray([motor.kd for motor in message.motor_cmd[:29]])
        invalid = (
            message.mode_pr != 0
            or message.mode_machine != 5
            or any(m.mode != 1 or m.dq != 0 or m.tau != 0 for m in message.motor_cmd[:29])
            or any(m.mode != 0 for m in message.motor_cmd[29:])
            or not np.isfinite(np.r_[q, kp, kd]).all()
            or np.any(kp <= 0)
            or np.any(kd < 0)
            or np.any(q < limits[:, 0] - 1e-5)
            or np.any(q > limits[:, 1] + 1e-5)
        )
        with lock:
            statistics["commands"] += 1
            statistics["bad_crc"] += int(crc.Crc(message) != message.crc)
            statistics["bad_fields"] += int(invalid)
            positions[:] = q

    subscriber = ChannelSubscriber("rt/lowcmd", LowCmd_)
    subscriber.Init(command, 128)
    if sensor_clock == "dds-source":
        from cyclonedds.pub import DataWriter
        from cyclonedds.topic import Topic

        # Use a deterministic synthetic write clock even when loopback
        # scheduling batches writes. Tests exercise the real DDS metadata.
        participant = ChannelFactory()._ChannelFactory__participant
        publisher = DataWriter(participant, Topic(participant, "rt/lowstate", LowState_))
    else:
        publisher = ChannelPublisher("rt/lowstate", LowState_)
        publisher.Init()
    outbox.put(dict(ready=True))
    keys, paused, tick = 0, False, 0
    period = 0.00096 if sensor_clock == "dds-source" else 1 / hz
    frame = 0
    source_start = time.time_ns()
    due = time.monotonic()
    try:
        while True:
            try:
                while True:
                    request = inbox.get_nowait()
                    if request["op"] == "stop":
                        return
                    if request["op"] == "keys":
                        keys = request["value"]
                    if request["op"] == "pause":
                        paused = request["value"]
                    if request["op"] == "status":
                        with lock:
                            outbox.put(dict(statistics))
            except queue.Empty:
                pass
            frame += 1  # Both sample clocks keep advancing during loss.
            tick = (frame * 24 // 25 if sensor_clock == "dds-source" else frame * round(period * 1000)) & 0xFFFFFFFF
            if not paused:
                message = unitree_hg_msg_dds__LowState_()
                message.tick, message.mode_machine = tick, 5
                message.imu_state.quaternion = [1.0, 0.0, 0.0, 0.0]
                message.imu_state.accelerometer = [0.0, 0.0, 9.81]
                message.wireless_remote[2:4] = struct.pack("<H", keys)
                with lock:
                    for index, position in enumerate(positions):
                        message.motor_state[index].q = float(position)
                    statistics["states"] += 1
                message.crc = crc.Crc(message)
                if sensor_clock == "dds-source":
                    publisher.write(message, timestamp=source_start + frame * 960_000)
                else:
                    publisher.Write(message)
            due += period
            time.sleep(max(0.0, due - time.monotonic()))
    finally:
        subscriber.Close()
        if sensor_clock != "dds-source":
            publisher.Close()


def run(output, hz=200, policy_path=None, latent_variant="tcn-gru", *, sensor_clock="tick", policy_version="v8"):
    from robojudo.config.config_manager import ConfigManager
    from robojudo.environment.utils.g1_dds import G1DdsError
    from robojudo.pipeline import pipeline_registry
    from robojudo.deploy.models import CONTROL_MODELS
    from robojudo.video.latent_packet import encode_packet
    model = CONTROL_MODELS[policy_version]
    resolve_policy = model.assets().resolve_policy

    context = mp.get_context("spawn")
    inbox, outbox = context.Queue(), context.Queue()
    process = context.Process(target=peer, args=(inbox, outbox, hz, sensor_clock))
    process.start()
    sender = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
    pipeline = None
    endpoint = ROOT / f".local/ufo_v8/dds-{os.getpid()}.sock"
    rows = []
    z = np.r_[16.0, np.zeros(255)].astype(np.float32)
    mask = dict(A=1 << 8, Y=1 << 11, B=1 << 9, X=1 << 10, R2=1 << 4)
    try:
        assert outbox.get(timeout=15)["ready"]
        isolated_participant()
        cfg = ConfigManager("g1_ufo_video_real_workstation" + model.config_suffix).get_cfg()
        cfg.env.unitree.net_if, cfg.env.dds_domain_id, cfg.auto_debug_mode = "lo", 121, False
        cfg.ctrl[-1].socket_path = str(endpoint)
        cfg.ctrl[-1].variant = latent_variant
        if policy_path is not None:
            cfg.policy.policy_path = str(resolve_policy(policy_path, cfg.policy.model_dir))
        os.environ["UFO_REAL_ROBOT_OK"] = "1"

        def loopback_gate(configuration, **_):
            assert not configuration.env.is_sim
            assert configuration.env.unitree.net_if == "lo" and configuration.env.dds_domain_id == 121
            assert not configuration.auto_debug_mode
            return sensor_clock

        pipeline_class = pipeline_registry.get(cfg.pipeline_type)
        with patch(pipeline_class.__module__ + ".check_real_gate", side_effect=loopback_gate):
            pipeline = pipeline_class(cfg)
        origin = time.monotonic()
        last_frame = -1
        yaw = 0.0

        def status():
            inbox.put(dict(op="status"))
            return outbox.get(timeout=5)

        def keys(*names):
            inbox.put(dict(op="keys", value=sum(mask[name] for name in names)))
            time.sleep(0.015)

        def cycle(*, visual=True):
            nonlocal last_frame
            began = time.monotonic()
            frame = int((began - origin) * 30)
            if visual and frame > last_frame:
                last_frame = frame
                sender.sendto(
                    encode_packet(
                        latent_variant,
                        frame,
                        began,
                        z,
                        session_id=8,
                        sample_time=frame / 30,
                        root_position=np.zeros(3),
                        root_quaternion=[np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)],
                    ),
                    str(endpoint),
                )
            before = pipeline.env.metrics()["commands_sent"]
            inference = pipeline.counts["UFO_inferences"]
            try:
                pipeline.step()
            finally:
                sent = pipeline.env.metrics()["commands_sent"] - before
                assert sent in (0, 1), f"More than one command in a control cycle: {sent}"
                row = dict(state=pipeline.real_state, sent=sent, compute_s=time.monotonic() - began)
                if pipeline._estimate is not None:
                    row["estimate_age_s"] = time.monotonic() - pipeline._estimate["received_at"]
                rows.append(row)
                if pipeline.counts["UFO_inferences"] > inference:
                    snapshot = pipeline._estimate
                    assert snapshot["ready"] and snapshot["epoch"] == pipeline._epoch and snapshot["count"] >= 200
                time.sleep(max(0.0, 0.02 - (time.monotonic() - began)))

        def wait(state, *, visual=True, timeout=12):
            until = time.monotonic() + timeout
            while pipeline.real_state != state:
                assert time.monotonic() < until, (state, pipeline.real_state, pipeline.stop_reason)
                assert not pipeline._fault_stop, pipeline.stop_reason
                cycle(visual=visual)

        def press(name):
            keys(name)
            cycle()
            keys()

        def begin_video():
            previous_epoch = pipeline._epoch
            press("B")
            wait("TRACKING")
            assert pipeline._epoch == previous_epoch + 1
            assert pipeline._estimate["count"] == 200

        for _ in range(5):
            cycle()
        assert status()["commands"] == 0 and not pipeline.counts["UFO_inferences"]
        press("A")
        wait("PREPARED")
        press("Y")
        wait("AMO")
        begin_video()
        for i in range(25):
            yaw = 0.2 * (i + 1) / 25
            cycle()
        for _ in range(3):
            cycle()
        assert abs(pipeline.policy.policy.command_yaw - 0.2) < 1e-5

        press("Y")
        wait("AMO")
        assert not pipeline._fault_stop
        begin_video()
        assert abs(pipeline.policy.policy.command_yaw) < 1e-5  # B anchors the current video heading.
        for _ in range(14):
            cycle(visual=False)
        wait("AMO", visual=False)
        for _ in range(5):
            cycle()
        assert pipeline.real_state == "AMO"  # Fresh video never auto-resumes.
        begin_video()

        keys("R2", "Y", "B", "A")
        before = (pipeline.counts["AMO_inferences"], pipeline.counts["UFO_inferences"])
        cycle()
        assert pipeline.real_state == "STOPPED" and not pipeline._fault_stop
        assert before == (pipeline.counts["AMO_inferences"], pipeline.counts["UFO_inferences"])
        keys()
        cycle()
        press("B")
        assert pipeline.real_state == "STOPPED"
        press("Y")
        assert pipeline.real_state == "STOPPED"
        cycle()
        press("A")
        wait("PREPARED")
        press("Y")
        wait("AMO")
        begin_video()

        inbox.put(dict(op="pause", value=True))
        # A 150 ms AHRS timeout still permits a measured hold while the
        # configured 200 ms lowstate deadline has not expired. This case tests
        # stale feedback (no writes), so wait beyond the actual env budget.
        status()  # peer has processed the pause request
        time.sleep(pipeline.cfg.env.feedback_timeout_s + .05)
        before = status()["commands"]
        try:
            cycle()
        except G1DdsError:
            pass
        assert pipeline._fault_stop and pipeline.real_state == "STOPPED"
        assert status()["commands"] == before
        inbox.put(dict(op="pause", value=False))
        time.sleep(0.025)
        try:
            press("A")
        except G1DdsError:
            if sensor_clock != "dds-source":
                raise
        assert pipeline.real_state == "STOPPED" and pipeline._fault_stop

        deadline = time.monotonic() + 2
        final = status()
        while final["commands"] != pipeline.env.metrics()["commands_sent"] and time.monotonic() < deadline:
            time.sleep(0.01)
            final = status()
        assert final["commands"] == pipeline.env.metrics()["commands_sent"] == sum(row["sent"] for row in rows)
        assert final["bad_crc"] == final["bad_fields"] == 0
        report = dict(
            passed=True,
            domain=121,
            net_if="lo",
            multicast=False,
            robot_connected=False,
            native_hz=1 / 0.00096 if sensor_clock == "dds-source" else hz,
            sensor_clock=sensor_clock,
            latent_variant=latent_variant,
            source="synthetic atomic z/yaw at 30Hz",
            policy_path=str(pipeline.policy.policy.policy_path),
            peer=final,
            max_commands_per_cycle=max(row["sent"] for row in rows),
            cycles=len(rows),
            successful_command_cycles=sum(row["sent"] for row in rows),
            calibration_epochs=pipeline._epoch,
            compute_p99_s=float(np.percentile([row["compute_s"] for row in rows], 99)),
            control=pipeline.metrics(),
            dds=pipeline.env.metrics(),
        )
        target = Path(output)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(report, indent=2) + "\n")
        print(
            json.dumps(
                {key: report[key] for key in ("passed", "domain", "net_if", "native_hz", "peer", "calibration_epochs")}
            ),
            flush=True,
        )
    except Exception as exc:
        # Preserve timing evidence on safety stops; a failed run never becomes a pass.
        report = dict(
            passed=False,
            domain=121,
            net_if="lo",
            multicast=False,
            robot_connected=False,
            native_hz=1 / 0.00096 if sensor_clock == "dds-source" else hz,
            sensor_clock=sensor_clock,
            latent_variant=latent_variant,
            error=f"{type(exc).__name__}: {exc}",
            cycles=len(rows),
            last_cycles=rows[-10:],
            control=pipeline.metrics() if pipeline is not None else None,
            dds=pipeline.env.metrics() if pipeline is not None else None,
        )
        target = Path(output)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(report, indent=2) + "\n")
        raise
    finally:
        if pipeline is not None:
            pipeline.safe_stop()
            pipeline.ctrl_manager.shutdown()
            pipeline.env.shutdown()
        sender.close()
        endpoint.unlink(missing_ok=True)
        inbox.put(dict(op="stop"))
        process.join(timeout=5)
        if process.is_alive():
            process.terminate()
            process.join(timeout=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output")
    from robojudo.estimation.v8_sensor import NATIVE_RATES_HZ

    parser.add_argument("--hz", type=int, choices=NATIVE_RATES_HZ, default=200)
    parser.add_argument("--sensor-clock", choices=("tick", "dds-source"), default="tick")
    parser.add_argument("--policy-path", help="Optional installed heading checkpoint")
    parser.add_argument("--policy-version", choices=("v8", "c-full4"), default="v8")
    parser.add_argument("--latent-variant", choices=("tcn-gru", "tram"), default="tcn-gru")
    arguments = parser.parse_args()
    run(arguments.output, arguments.hz, arguments.policy_path, arguments.latent_variant,
        sensor_clock=arguments.sensor_clock, policy_version=arguments.policy_version)
