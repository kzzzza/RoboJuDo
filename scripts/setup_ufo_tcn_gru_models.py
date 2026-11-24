"""Install the independent TCN-GRU package with source and weight verification."""
import argparse
import json
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from robojudo.video.model_assets import ROOT, TCN_GRU_DIR, digest, load_root_head


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tcn-gru-package", required=True)
    args = parser.parse_args()
    archive = Path(args.tcn_gru_package).expanduser().resolve()
    if TCN_GRU_DIR.exists():
        raise FileExistsError(f"Refusing to overwrite existing model installation: {TCN_GRU_DIR}")
    (ROOT / ".local").mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=ROOT / ".local", prefix="tcn-gru-install-") as tmp:
        target = Path(tmp) / "root"
        target.mkdir()
        prefix = "causal_tcn_gru_20261114/"
        with zipfile.ZipFile(archive) as source:
            for item in source.infolist():
                if not item.filename.startswith(prefix) or item.is_dir():
                    continue
                relative = Path(item.filename[len(prefix):])
                if relative.is_absolute() or ".." in relative.parts:
                    raise ValueError("Unsafe ZIP member")
                output = target / relative
                output.parent.mkdir(parents=True, exist_ok=True)
                output.write_bytes(source.read(item))
        for line in (target / "inference_code/SHA256SUMS").read_text().splitlines():
            sha, name = line.split(maxsplit=1)
            candidate = (target / "inference_code" / name.lstrip("*")).resolve()
            if not candidate.is_relative_to(target / "inference_code") or digest(candidate) != sha:
                raise ValueError(f"TCN source verification failed: {name}")
        inventory = {str(f.relative_to(target)): digest(f) for f in (target / "inference_code").rglob("*.py")}
        (target / "installed_sources.json").write_text(json.dumps(inventory, indent=2))
        load_root_head(directory=target)
        (target / "installed_archives.json").write_text(json.dumps({str(archive): digest(archive)}, indent=2))
        shutil.move(str(target), str(TCN_GRU_DIR))
    print(json.dumps(dict(tcn_gru=str(TCN_GRU_DIR), verified=True)))


if __name__ == "__main__":
    main()
