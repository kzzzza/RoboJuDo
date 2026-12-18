"""Offline MT package/ABI check. No camera, motors, DDS, Torch or GUI."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mt-release", type=Path, required=True)
    args = parser.parse_args()

    from setup_ufo_tasks import use_task_mujoco

    mj = use_task_mujoco(require_h=True)
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "robojudo/estimation"))
    from mt_estimator import MT, verify

    path = args.mt_release.expanduser().resolve()
    verify(path)
    names = json.loads((path / "interface.json").read_bytes())["joints"]
    estimator = MT(path, names[::-1])
    estimator.preflight()
    estimator.start(np.eye(3), np.zeros((600, 3)))
    valid, displacement = 0, 0.
    for k in range(500):
        # Synthetic stationary fixture, only for hardware-free smoke testing.
        result = estimator.step(np.r_[k * .005, np.zeros(5), 9.81, np.zeros(58)])
        valid += int(result[0])
        displacement = max(displacement, float(np.linalg.norm(result[3:5])))
    if valid < 480 or displacement > .001:
        raise RuntimeError("Unexpected MT response to stationary sensor packets")
    print(f"OK {estimator.version}, MuJoCo {mj.__version__}, {valid}/500 valid, max XY {displacement:.3g} m")


if __name__ == "__main__":
    main()
