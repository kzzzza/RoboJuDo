"""Exercise actual launchers and parsers without hardware, sockets or child processes."""
from contextlib import redirect_stderr
import importlib.util
import io
import os
import signal
from pathlib import Path
import sys
import tempfile
from types import ModuleType
import unittest
from unittest.mock import Mock, patch

import numpy  # noqa: F401  Keep native modules loaded across temporary sys.modules patches.


ROOT = Path(__file__).resolve().parents[1]


def script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / (name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class TrialCli(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.addCleanup(os.chdir, Path.cwd())
        os.chdir(temp.name)
        self.base = Path.cwd()
        self.config = Path("fixed camera.json")
        self.config.write_text("{}")
        self.vision = ["--teacher-angular", "--teacher-joint", "--teacher-valid-dt",
                       "--xy-config", str(self.config)]
        self.trace = ["--trace-dir", "timing events"]
        self.both = self.vision + ["--yaw-blend", "adaptive"] + self.trace
        # Avoid loading the robot SDK from the top-level package initializer.
        package = ModuleType("robojudo")
        package.__path__ = [str(ROOT / "robojudo")]
        for scope in (patch.dict(sys.modules, {"robojudo": package}),
                      patch.object(sys, "path", sys.path.copy()), patch.dict(os.environ)):
            scope.start()
            self.addCleanup(scope.stop)
        from robojudo.deploy import camera, workstation, source
        self.camera, self.workstation, self.source = camera, workstation, source

    def capture(self, module, options):
        commands = []
        self.children = []
        exists = Path.exists
        unlink = Path.unlink

        def spawn(cmd, **kwargs):
            commands.append(cmd)
            if "--ready-file" in cmd:
                Path(cmd[cmd.index("--ready-file") + 1]).touch()
            child = Mock(returncode=0)
            child.poll.return_value = None if "g1_ufo_video_stream" in cmd else 0

            def wait(**kwargs):
                child.poll.return_value = 0
                return 0

            child.wait.side_effect = wait
            self.children.append(child)
            return child

        # Simulate readiness without touching a real socket or granting the
        # parent shell or any subprocess permission to control a robot.
        with patch("subprocess.Popen", side_effect=spawn), \
             patch.object(Path, "exists", lambda p: p.suffix == ".sock" or exists(p)), \
             patch.object(Path, "unlink", lambda p, **kw: None if p.suffix == ".sock" else unlink(p, **kw)), \
             patch.object(sys, "argv", ["demo", "--output", str(self.base / module.__name__), *options]):
            if module is self.workstation:
                env = dict(os.environ, UFO_REAL_ROBOT_OK="1")
                with patch.object(module, "os", Mock(wraps=os, environ=env, pathsep=os.pathsep)):
                    module.main()
            else:
                module.main()
        return commands

    def test_camera_and_workstation(self):
        runner = script("run_pipeline")
        for module in (self.camera, self.workstation):
            args = ["--no-preview", "--variant", "teacher", "--policy-version", "c-full4",
                    "--vision-python", sys.executable, "--control-python", sys.executable]
            if module is self.workstation:
                args.extend(["--net-if", "lo"])
            vision, control = self.capture(module, args + self.both)
            self.assertIn("--emit-root", vision)
            self.assertNotIn("--yaw-blend", vision)
            for flag in self.vision[:-1]:
                self.assertEqual(vision.count(flag), 1)
                self.assertNotIn(flag, control)
            self.assertEqual(vision[vision.index("--xy-config") + 1], str(self.config.resolve()))
            for cmd in (vision, control):
                self.assertEqual(cmd[cmd.index("--trace-dir") + 1], str(self.base / self.trace[1]))
            with patch.object(sys, "argv", control[1:]):
                self.assertEqual(runner.parse_args().yaw_blend, "adaptive")

    def test_defaults_and_control_first(self):
        control, vision = self.capture(self.camera, ["--no-preview"])
        self.assertIn("--latent-variant", control)
        self.assertIn("--variant", vision)
        for flag in self.both:
            self.assertNotIn(flag, control + vision)
        with patch.object(sys, "argv", control[1:]):
            args = script("run_pipeline").parse_args()
            self.assertIsNone(args.yaw_blend)
            self.assertIsNone(args.trace_dir)

    def test_invalid_combinations_fail_before_spawn(self):
        batch = script("run_ufo_video_experiments")
        cases = [(self.camera, ["--variant", "tcn", "--teacher-angular"]),
                 (self.camera, ["--policy-version", "m0", "--yaw-blend", "mid"]),
                 (self.camera, ["--variant", "teacher", "--xy-config", "missing.json"]),
                 (self.camera, ["--trace-dir", str(self.config)]),
                 (batch, ["--mode", "transport", "--variants", "teacher", "--teacher-joint"]),
                 (batch, ["--variants", "tcn-gru", "--teacher-valid-dt"])]
        for module, args in cases:
            with self.subTest(args=args), patch("subprocess.Popen") as child, \
                 patch.object(sys, "argv", ["demo", *args]), redirect_stderr(io.StringIO()), \
                 self.assertRaises(SystemExit) as error:
                module.main()
            self.assertEqual(error.exception.code, 2)
            child.assert_not_called()

    def test_xy_rotation_mismatch_before_spawn(self):
        self.config.write_text('{"camera_rotate": 180}')
        args = ["demo", "--variant", "teacher", "--no-preview", "--xy-config", str(self.config)]
        with patch.object(sys, "argv", args), patch("subprocess.Popen") as child, \
             redirect_stderr(io.StringIO()) as err, self.assertRaises(SystemExit):
            self.camera.main()
        self.assertIn("--camera-rotate", err.getvalue())
        child.assert_not_called()
        self.capture(self.camera, [*args[1:], "--camera-rotate", "180"])

    def test_batch_variants(self):
        batch = script("run_ufo_video_experiments")
        commands = self.capture(batch, ["--variants", "tcn", "teacher", *self.vision, *self.trace])
        self.assertEqual(len(commands), 4)
        self.children[2].send_signal.assert_called_once_with(signal.SIGINT)
        for i in (0, 1, 3):
            self.children[i].send_signal.assert_not_called()
        for i, cmd in enumerate(commands):
            variant = ("tcn", "teacher")[i // 2]
            self.assertEqual(cmd[cmd.index("--trace-dir") + 1], str(self.base / self.trace[1] / variant))
            self.assertEqual("--teacher-angular" in cmd, i == 3)
            self.assertEqual("--xy-config" in cmd, i == 3)

    def test_source_and_both_teacher_backends(self):
        for profile in ("legacy", "low-latency"):
            fake = ModuleType("robojudo.video.teacher")
            fake.TeacherVisionWorker = Mock()
            fake.FastTeacherVisionWorker = Mock()
            args = ["source", "--variant", "teacher", "--video", "example.mp4",
                    "--vision-profile", profile, *self.vision, *self.trace]
            with patch.object(sys, "argv", args), patch.dict(sys.modules, {fake.__name__: fake}), \
                 patch.object(self.source.ufo_trace, "configure") as trace:
                self.source.main()
            trace.assert_called_once_with(str(self.base / self.trace[1]))
            cls = fake.TeacherVisionWorker if profile == "legacy" else fake.FastTeacherVisionWorker
            self.assertTrue(cls.return_value.run.call_args.kwargs["live_replay"])
            self.assertEqual(cls.call_args.kwargs["xy_config"], str(self.config.resolve()))
            for name in ("teacher_angular", "teacher_joint", "teacher_valid_dt"):
                self.assertIs(cls.call_args.kwargs[name], True)


if __name__ == "__main__":
    unittest.main()
