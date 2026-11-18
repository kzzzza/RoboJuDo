"""Isolated real HG/CRC transport with synthetic sensors; never physical dynamics."""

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
import torch
from workstation_dds_loopback import DOMAIN, ROOT, configure_loopback

sys.path.insert(0, str(ROOT))


def peer(inbox, outbox, hz):
    # Give the paced fake robot its own physical performance core; it must not
    # emit a catch-up burst after being descheduled onto a slow efficiency core.
    if hasattr(os, "sched_getaffinity") and 6 in os.sched_getaffinity(0):
        os.sched_setaffinity(0, {6})
    configure_loopback()
    from unitree_sdk2py.core.channel import ChannelPublisher, ChannelSubscriber
    from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowState_
    from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_, LowState_
    from unitree_sdk2py.utils.crc import CRC

    from robojudo.video.model_assets import verify_v7

    crc = CRC()
    positions = np.array(verify_v7()["default_q"])
    lock = threading.Lock()
    stats = dict(commands=0, bad_crc=0, bad_fields=0)

    def command(msg):
        with lock:
            stats["commands"] += 1
            stats["bad_crc"] += int(crc.Crc(msg) != msg.crc)
            stats["bad_fields"] += int(
                msg.mode_pr != 0
                or msg.mode_machine != 5
                or any(m.mode != 1 or m.dq != 0 or m.tau != 0 for m in msg.motor_cmd[:29])
            )
            positions[:] = [m.q for m in msg.motor_cmd[:29]]

    sub = ChannelSubscriber("rt/lowcmd", LowCmd_)
    sub.Init(command, 128)
    pub = ChannelPublisher("rt/lowstate", LowState_)
    pub.Init()
    outbox.put({"ready": True})
    keys = 0
    paused = False
    tick = 0
    deadline = time.monotonic()
    period = 1 / hz
    try:
        while True:
            try:
                while True:
                    item = inbox.get_nowait()
                    if item["op"] == "stop":
                        return
                    if item["op"] == "keys":
                        keys = item["value"]
                    if item["op"] == "pause":
                        paused = item["value"]
                    if item["op"] == "status":
                        with lock:
                            outbox.put(dict(stats))
            except queue.Empty:
                pass
            tick = (tick + round(period * 1000)) & 0xFFFFFFFF
            if not paused:
                msg = unitree_hg_msg_dds__LowState_()
                msg.tick = tick
                msg.mode_machine = 5
                msg.imu_state.quaternion = [1.0, 0.0, 0.0, 0.0]
                msg.imu_state.accelerometer = [0.0, 0.0, 9.81]
                msg.wireless_remote[2:4] = struct.pack("<H", keys)
                with lock:
                    for i, v in enumerate(positions):
                        msg.motor_state[i].q = float(v)
                msg.crc = crc.Crc(msg)
                pub.Write(msg)
            deadline += period
            time.sleep(max(0.0, deadline - time.monotonic()))
    finally:
        sub.Close()
        pub.Close()


def run(output, hz):
    from robojudo.config.config_manager import ConfigManager
    from robojudo.environment.utils.g1_dds import G1DdsError
    from robojudo.pipeline.ufo_v7_pipeline import UfoV7Pipeline
    from robojudo.video.latent_packet import encode_packet
    from robojudo.video.model_assets import V7_DIR

    torch.set_num_threads(1)
    context = mp.get_context("spawn")
    inbox = context.Queue()
    outbox = context.Queue()
    process = context.Process(target=peer, args=(inbox, outbox, hz))
    process.start()
    sender = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
    pipeline = None
    path = str(ROOT / f".local/ufo_v7/dds-{os.getpid()}.sock")
    z = torch.load(V7_DIR / "tasks/walk2_subject4.pt", weights_only=True)["z"][0].numpy()
    try:
        assert outbox.get(timeout=15)["ready"]
        configure_loopback()
        cfg = ConfigManager("g1_ufo_video_real_workstation_v7").get_cfg()
        cfg.env.unitree.net_if = "lo"
        cfg.env.dds_domain_id = DOMAIN
        cfg.auto_debug_mode = False
        cfg.ctrl[-1].socket_path = path
        os.environ["UFO_REAL_ROBOT_OK"] = "1"

        def gate(c):
            assert c.env.unitree.net_if == "lo" and c.env.dds_domain_id == 121 and not c.auto_debug_mode

        with patch("robojudo.pipeline.ufo_v7_pipeline.check_real_gate", side_effect=gate):
            pipeline = UfoV7Pipeline(cfg)
        frame = 0

        def cycle(visual=True, lost=False):
            nonlocal frame
            began = time.monotonic()
            if visual:
                frame += 1
                sender.sendto(
                    encode_packet(
                        "tcn-gru",
                        frame,
                        time.monotonic(),
                        np.zeros_like(z) if lost else z,
                        session_id=9,
                        sample_time=frame / 50,
                        person_lost=lost,
                        root_position=np.zeros(3),
                        root_quaternion=[1, 0, 0, 0],
                    ),
                    path,
                )
            pipeline.step()
            time.sleep(max(0.0, 0.02 - (time.monotonic() - began)))

        def keys(mask):
            inbox.put(dict(op="keys", value=mask))
            time.sleep(0.015)

        def wait(state):
            until = time.monotonic() + 12
            while pipeline.real_state != state:
                assert time.monotonic() < until, (state, pipeline.real_state, pipeline.stop_reason)
                assert not pipeline._fault_stop, pipeline.stop_reason
                cycle()

        def status():
            inbox.put(dict(op="status"))
            return outbox.get(timeout=5)

        for _ in range(5):
            cycle()
        assert status()["commands"] == 0
        keys(1 << 8)
        cycle()
        keys(0)
        wait("PREPARED")
        keys(1 << 11)
        cycle()
        keys(0)
        wait("AMO")
        keys(1 << 9)
        cycle()
        keys(0)
        wait("TRACKING")
        for _ in range(50):
            cycle()
        for _ in range(13):
            cycle(visual=False)
        wait("AMO")  # 200ms visual expiry, no automatic reacquisition
        keys(1 << 9)
        cycle()
        keys(0)
        wait("TRACKING")
        keys(1 << 4)
        before = pipeline.counts["UFO_inferences"]
        cycle()
        assert pipeline.real_state == "STOPPED" and before == pipeline.counts["UFO_inferences"]
        keys(0)
        cycle()
        keys(1 << 8)
        cycle()
        keys(0)
        wait("PREPARED")
        keys(1 << 11)
        cycle()
        keys(0)
        wait("AMO")
        inbox.put(dict(op="pause", value=True))
        time.sleep(0.15)
        before = status()["commands"]
        try:
            cycle()
        except G1DdsError:
            pass
        assert pipeline._fault_stop and status()["commands"] == before
        inbox.put(dict(op="pause", value=False))
        time.sleep(0.02)
        keys(1 << 8)
        cycle()
        assert pipeline.real_state == "STOPPED"
        final = status()
        assert final["bad_crc"] == final["bad_fields"] == 0
        Path(output).write_text(
            json.dumps(
                dict(
                    passed=True,
                    domain=121,
                    net_if="lo",
                    robot_connected=False,
                    native_hz=hz,
                    peer=final,
                    control=pipeline.metrics(),
                    dds=pipeline.env.metrics(),
                ),
                indent=2,
            )
            + "\n"
        )
        print(json.dumps(final), flush=True)
    finally:
        if pipeline:
            pipeline.safe_stop()
            pipeline.ctrl_manager.shutdown()
            pipeline.env.shutdown()
        sender.close()
        Path(path).unlink(missing_ok=True)
        inbox.put(dict(op="stop"))
        process.join(timeout=5)
        if process.is_alive():
            process.terminate()
            process.join(timeout=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output")
    parser.add_argument("--hz", type=int, choices=(200, 500), default=200)
    args = parser.parse_args()
    run(args.output, args.hz)
