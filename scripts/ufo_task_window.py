"""Private GLFW worker. The simulation process owns every controller and physics step."""
import json
from pathlib import Path
import signal
import socket
import sys
import time
import traceback
from xml.sax.saxutils import escape

from setup_ufo_tasks import use_task_mujoco


def serve(sock):
    mj = use_task_mujoco()
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "robojudo/tasks"))
    import glfw
    from live_input import Gamepad
    from live_window import LiveWindow

    spec = json.loads(sock.recv(65536))
    xml = Path(spec["xml"]).read_text().replace(
        'meshdir="meshes"', 'meshdir="' + escape(spec["meshes"], {'"': "&quot;"}) + '"')
    model = mj.MjModel.from_xml_string(xml)
    window = LiveWindow(model, spec["task"], spec["mode"], spec["sides"], spec["frame"], spec["title"])
    try:
        pad = Gamepad(glfw, spec["device"], spec["raw"]) if spec["mode"] == "joystick" else None
        frame = spec["first"]
        window.draw(**frame)
        sock.send(b'{"ready":true}')
        sock.setblocking(False)
        next_draw = time.monotonic()
        while True:
            for _ in range(256):
                try:
                    data = sock.recv(65536)
                except BlockingIOError:
                    break
                if not data or data == b"close":
                    return
                frame = json.loads(data)
            stamp = time.monotonic()
            event = window.poll()
            axes, boost, brake = pad.read() if pad else ([0., 0., 0.], False, False)
            event.update(time=stamp, axes=axes, boost=boost, stop=event["stop"] or brake)
            # Do not discard a click, stop or disconnect if the consumer has stalled.
            sock.send(json.dumps(event, allow_nan=False).encode())
            if event["quit"]:
                return
            if stamp >= next_draw:
                window.draw(**frame)
                next_draw = stamp + 1 / 30
            time.sleep(max(0., stamp + .008 - time.monotonic()))
    finally:
        window.close()


if __name__ == "__main__":
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    with socket.socket(fileno=int(sys.argv[1])) as channel:
        try:
            serve(channel)
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception as exc:
            traceback.print_exc()
            try:
                channel.send(json.dumps(dict(error=str(exc))).encode())
            except OSError:
                pass
            raise SystemExit(1)
