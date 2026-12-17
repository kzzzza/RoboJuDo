"""Provision only MuJoCo for the G1-H simulation tools. Never modify the base venv."""
from importlib import metadata
from pathlib import Path
import subprocess
import sys
import tempfile


VERSION = "3.8.1"
ROOT = Path(__file__).resolve().parents[1]
TARGET = ROOT / ".local" / "ufo_tasks" / sys.implementation.cache_tag / f"mujoco-{VERSION}"


def _load(directory):
    if directory is not None:
        if not (directory / "mujoco" / "__init__.py").is_file():
            raise RuntimeError(f"Incomplete MuJoCo install in {directory}")
        sys.path.insert(0, str(directory))
    try:
        import mujoco
    finally:
        if directory is not None:
            sys.path.remove(str(directory))
    if mujoco.__version__ != VERSION or mujoco.mj_versionString() != VERSION:
        raise RuntimeError(f"G1-H requires MuJoCo {VERSION}. Run .venv/bin/python scripts/setup_ufo_tasks.py "
                           "and start a new process. Do not upgrade the baseline environment.")
    if directory is not None and Path(mujoco.__file__).resolve().parent != (directory / "mujoco").resolve():
        raise RuntimeError("Another MuJoCo package was already loaded. Start a new process.")
    return mujoco


def use_task_mujoco(*, require_h=False):
    """Select the isolated wheel before any simulator imports. Never reload an older ABI."""
    if TARGET.exists():
        return _load(TARGET)
    if require_h:
        return _load(None)
    import mujoco
    return mujoco


def main():
    try:
        native = metadata.version("mujoco")
    except metadata.PackageNotFoundError:
        raise SystemExit("Start this script with the existing RoboJuDo control .venv/bin/python")
    if not TARGET.exists() and native != VERSION:
        TARGET.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=TARGET.parent) as tmp:
            stage = Path(tmp) / "wheel"
            subprocess.run([sys.executable, "-m", "pip", "install", "--only-binary=:all:", "--no-deps",
                            "--target", str(stage), f"mujoco=={VERSION}"], check=True)
            # Verify both Python and C versions in a fresh process before publishing the directory.
            subprocess.run([sys.executable, "-c",
                            "import sys; from pathlib import Path; sys.path.insert(0, sys.argv[1]); "
                            "from setup_ufo_tasks import _load; _load(Path(sys.argv[2]))",
                            str(ROOT / "scripts"), str(stage)], check=True)
            stage.rename(TARGET)
    mj = use_task_mujoco(require_h=True)
    print(f"Control environment: {native} (unchanged)")
    print(f"Task MuJoCo: {mj.__version__} at {mj.__file__}")


if __name__ == "__main__":
    main()
