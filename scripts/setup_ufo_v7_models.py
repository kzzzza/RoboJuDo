"""Install the two supplied ZIPs locally, preserving original runtime file hashes."""

import argparse
import json
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.dont_write_bytecode = True
from robojudo.video.model_assets import TCN_GRU_DIR, V7_DIR, digest, load_root_head, verify_v7  # noqa: E402


def extract(source, prefix, target):
    with zipfile.ZipFile(source) as z:
        for item in z.infolist():
            if not item.filename.startswith(prefix) or item.is_dir():
                continue
            p = Path(item.filename[len(prefix) :])
            if p.is_absolute() or ".." in p.parts:
                raise ValueError("Unsafe ZIP member")
            out = target / p
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(z.read(item))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--v7-package", required=True)
    p.add_argument("--tcn-gru-package", required=True)
    a = p.parse_args()
    (ROOT / ".local").mkdir(exist_ok=True)
    for destination in (V7_DIR.parent, TCN_GRU_DIR):
        if destination.exists():
            raise FileExistsError(f"Refusing to overwrite existing model installation: {destination}")
    with tempfile.TemporaryDirectory(dir=ROOT / ".local", prefix="v7-install-") as tmp:
        tmp = Path(tmp)
        extract(a.v7_package, "v7-deployment-20261115/", tmp / "v7")
        extract(a.tcn_gru_package, "causal_tcn_gru_20261114/", tmp / "root")
        verify_v7(tmp / "v7/runtime")
        root = tmp / "root"
        # Verify every delivered source against the supplied SHA256SUMS.
        for line in (root / "inference_code/SHA256SUMS").read_text().splitlines():
            sha, name = line.split(maxsplit=1)
            name = name.lstrip("*")
            candidate = (root / "inference_code" / name).resolve()
            if not candidate.is_relative_to((root / "inference_code").resolve()) or digest(candidate) != sha:
                raise ValueError(f"TCN source verification failed: {name}")
        files = {str(f.relative_to(root)): digest(f) for f in (root / "inference_code").rglob("*.py")}
        (root / "installed_sources.json").write_text(json.dumps(files, indent=2))
        load_root_head(directory=root)
        for src, dst in ((tmp / "v7", V7_DIR.parent), (root, TCN_GRU_DIR)):
            if dst.exists():
                raise FileExistsError(f"Refusing to overwrite existing model installation: {dst}")
            shutil.move(str(src), str(dst))
    provenance = {str(Path(path).resolve()): digest(path) for path in (a.v7_package, a.tcn_gru_package)}
    (V7_DIR.parent / "installed_archives.json").write_text(json.dumps(provenance, indent=2) + "\n")
    print(json.dumps(dict(v7=str(V7_DIR), tcn_gru=str(TCN_GRU_DIR), verified=True)))


if __name__ == "__main__":
    main()
