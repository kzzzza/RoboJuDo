"""Replay one RoboJuDo simulation or compare two at the same 50 Hz tick.

Pass output directories from run_ufo_tasks.py. V switches the visible robot.
Gold is its current target. Cyan and violet show the two recorded paths.
No policy inference, odometry, DDS or robot commands are involved.
"""

import argparse
import json
import threading
import time
from pathlib import Path
from xml.sax.saxutils import escape

if __package__:
    from .setup_ufo_tasks import use_task_mujoco
else:
    from setup_ufo_tasks import use_task_mujoco

mj = use_task_mujoco()
import numpy as np

XML = Path(__file__).resolve().parents[1] / "assets/robots/g1/g1_ufo_m0.xml"
DT = 0.02
COLORS = ((0.03, 0.87, 0.97, 1.), (0.83, 0.36, 1., 1.))
GOLD = (1., 0.72, 0.08, 1.)


def check(condition, reason):
    if not condition:
        raise ValueError(reason)


def array(data, field, shape):
    x = np.asarray(data[field], dtype=float)
    check(x.shape == shape and np.isfinite(x).all(), f"Malformed {field}")
    return x


class Replay:
    def __init__(self, directory, model):
        request = json.loads((directory / "request.json").read_text())
        stats = json.loads((directory / "summary.json").read_text())
        for key in ("task", "model", "feedback"):
            check(request[key] == stats[key], f"Metadata mismatch for {key}")
        self.name = stats["model"]
        self.mode = request.get("input")
        self.input_path = directory / "input.jsonl"
        check(self.mode == stats.get("input_mode"), "Input mode mismatch")
        self.walk = stats["task"] == "walk"
        check(stats["task"] in ("walk", "hand"), "Unexpected task")
        sides = tuple(request["sides"])
        check(sides in ((), ("left",), ("right",), ("left", "right")), "Invalid palm order")
        check(self.walk == (not sides), "Wrong palm count")
        frame = "world" if self.walk else request["frame"]
        check(frame in ("world", "torso"), "Unknown palm frame")
        self.contract = (stats["task"], stats["feedback"], request["yaw"], frame, sides)
        n = stats["steps"]
        check(type(n) is int and 1 <= n <= 15000, "Invalid trajectory length")
        with np.load(directory / "execution.npz", allow_pickle=False) as data:
            check(data["dt"].shape == () and float(data["dt"]) == DT, "Expected a 50 Hz recording")
            self.initial = array(data, "initial", (36,))
            self.pose = array(data, "qpos", (n, 36))
            self.goal = array(data, "goal", (n, 2) if self.walk else (n, len(sides), 3))
            if not self.walk:
                measured = array(data, "palm", self.goal.shape)
        roots = np.vstack((self.initial[3:7], self.pose[:, 3:7]))
        check(np.allclose(np.linalg.norm(roots, axis=1), 1., atol=1e-6), "Invalid WXYZ pose")

        # Recorded qpos[i] is the measured result after applying goal[i].
        self.free=stats.get("walk_metric")=="free"
        if self.walk:
            level = np.full((n, 1), 0.025)
            self.target = np.c_[self.goal, level][:, None, :]
            self.path = np.c_[self.pose[:, :2], level][:, None, :]
            reference = self.initial[:2] if self.free else self.goal[-1]
            error = np.linalg.norm(self.pose[-1, :2] - reference) * 100
            expected = stats["displacement_cm" if self.free else "end_cm"]
        else:
            self.target = self.goal.copy()
            self.path = np.empty_like(measured)
            d = mj.MjData(model)
            torso = model.body("torso_link").id
            ids = [model.site(side + "_palm").id for side in sides]
            world = measured.copy()
            for i, pose in enumerate(self.pose):
                d.qpos[:] = pose
                mj.mj_fwdPosition(model, d)
                self.path[i] = d.site_xpos[ids]
                if frame == "torso":
                    rot = d.xmat[torso].reshape(3, 3)
                    self.target[i] = d.xpos[torso] + self.goal[i] @ rot.T
                    world[i] = d.xpos[torso] + measured[i] @ rot.T
            check(np.allclose(world, self.path, atol=1e-7, rtol=0.), "Palm FK mismatch")
            error = 100 * np.sqrt(np.mean(np.sum((self.path - self.target) ** 2, axis=2), axis=0))
            expected = stats["rms_cm"]
        check(np.allclose(error, expected, atol=1e-6, rtol=0.), "Recorded tracking metric mismatch")
        print(f"{self.name}: {n} frames, {frame}, {'displacement' if self.free else 'end' if self.walk else 'RMS'} cm = "
              f"{np.round(error, 3)}, motion_ok={stats['motion_ok']}")

    def require_match(self, other):
        check(self.contract == other.contract, "Task, sides, frame, yaw or feedback differs")
        check(np.allclose(self.initial, other.initial, atol=1e-6, rtol=0.), "Initial poses differ")
        check(self.mode == other.mode and self.goal.shape == other.goal.shape, "Input or duration differs")
        if self.mode is None:
            check(np.allclose(self.goal, other.goal, atol=1e-6, rtol=0.), "Different preset targets")
        else:
            # The display arrow and brake anchor depend on each robot's measured pose.
            # Pair live runs by the inputs, never by the resulting closed-loop references.
            with self.input_path.open() as first, other.input_path.open() as second:
                for tick in range(len(self.goal)):
                    a, b = json.loads(first.readline()), json.loads(second.readline())
                    check(a["tick"] == b["tick"] == tick and a["command"] == b["command"],
                          f"Different operator input at tick {tick}")
                check(not first.readline() and not second.readline(), "Extra input ticks")


def add(scene, xyz, color, radius, end=None, label=""):
    if end is not None and np.linalg.norm(xyz - end) < 1.e-6:
        return
    check(scene.ngeom < scene.maxgeom, "Replay overlay exceeds scene capacity")
    geom = scene.geoms[scene.ngeom]
    shape = mj.mjtGeom.mjGEOM_SPHERE if end is None else mj.mjtGeom.mjGEOM_CAPSULE
    mj.mjv_initGeom(geom, shape, np.full(3, radius), xyz, np.eye(3).ravel(), np.asarray(color, np.float32))
    if end is not None:
        mj.mjv_connector(geom, shape, radius, xyz, end)
    geom.label = label
    scene.ngeom += 1


def draw(model, d, scene, runs, active, i):
    current = runs[active]
    d.qpos[:] = current.pose[i]
    d.time = (i + 1) * DT
    mj.mj_forward(model, d)
    scene.ngeom = 0
    label = f"{current.name}  {d.time:.2f} s"
    add(scene, d.qpos[:3] + [0., 0., .66], COLORS[active], .015, label=label)
    for p in current.target[i]:
        add(scene, p, GOLD, .045 if current.walk else .023)
    begin = max(0, i - 250)
    indices = np.linspace(begin, i, min(51, i - begin + 1), dtype=int)
    for run, color in zip(runs, COLORS):
        for trail in run.path[indices].transpose(1, 0, 2):
            for p, q in zip(trail, trail[1:]):
                add(scene, p, color, .006, q)
            add(scene, trail[-1], color, .017)


def show(model, runs, speed):
    from mujoco import viewer

    d = mj.MjData(model)
    toggle = threading.Event()

    def key(code):
        if code == ord("V"):
            toggle.set()

    with viewer.launch_passive(model, d, key_callback=key) as view:
        with view.lock():
            view.cam.distance = 3.2 if runs[0].walk else 2.2
            view.cam.azimuth = 125.
            view.cam.elevation = -24.
        start = time.monotonic()
        active = 0
        while view.is_running():
            if toggle.is_set():
                toggle.clear()
                active = (active + 1) % len(runs)
            i = int((time.monotonic() - start) * speed / DT) % len(runs[0].pose)
            with view.lock():
                draw(model, d, view.user_scn, runs, active, i)
                view.cam.lookat[:] = d.qpos[:3]
            view.sync()
            time.sleep(.005)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result", type=Path)
    parser.add_argument("--compare", type=Path)
    parser.add_argument("--speed", type=float, default=1.)
    parser.add_argument("--meshes", type=Path, default=XML.parent / "meshes")
    parser.add_argument("--check-only", action="store_true", help="verify all states and overlays without a display")
    args = parser.parse_args()
    check(0 < args.speed <= 10, "Set speed in (0, 10]")
    directory = escape(str(args.meshes.resolve(strict=True)), {'"': "&quot;"})
    xml = XML.read_text().replace('meshdir="meshes"', f'meshdir="{directory}"')
    model = mj.MjModel.from_xml_string(xml)
    check(model.nq == 36 and model.nu == 29, "Expected G1 29 DOF")
    runs = [Replay(args.result, model)]
    if args.compare:
        runs.append(Replay(args.compare, model))
        runs[0].require_match(runs[1])
    if args.check_only:
        d = mj.MjData(model)
        scene = mj.MjvScene(model, maxgeom=500)
        for active, run in enumerate(runs):
            for i in range(len(run.pose)):
                draw(model, d, scene, runs, active, i)
        print("All FK and overlay checks passed")
    else:
        print("Gold: target. Cyan: first run. Violet: second run. V: switch visible robot.")
        show(model, runs, args.speed)


if __name__ == "__main__":
    main()
