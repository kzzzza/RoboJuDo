"""Install the verified TRAM G1 online frontend assets into the project."""

import argparse
import hashlib
import json
import sys
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.dont_write_bytecode = True

from robojudo.video.tram_assets import TRAM_DIR, TRAM_MANIFEST, decode_tram_manifest, verify_tram  # noqa: E402

ZIP_PREFIX = "tram-vision-full-kit/"


def install(archive, destination=TRAM_DIR):
    destination = Path(destination).expanduser().resolve()
    if destination.exists():
        return verify_tram(destination, full=True)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent, prefix="tram-install-") as directory:
        temporary = Path(directory)
        online = temporary / "online"
        online.mkdir()
        with zipfile.ZipFile(archive) as bundle:
            names = bundle.namelist()
            if len(names) != len(set(names)):
                raise ValueError("Duplicate names in TRAM archive")
            manifest = bundle.read(ZIP_PREFIX + TRAM_MANIFEST)
            for name, expected in decode_tram_manifest(manifest).items():
                target = online / name
                target.parent.mkdir(parents=True, exist_ok=True)
                checksum = hashlib.sha256()
                with bundle.open(ZIP_PREFIX + name) as source, target.open("xb") as output:
                    for block in iter(lambda: source.read(8 << 20), b""):
                        checksum.update(block)
                        output.write(block)
                if checksum.hexdigest() != expected:
                    raise ValueError(f"TRAM archive member SHA-256 mismatch: {name}")
        (online / TRAM_MANIFEST).write_bytes(manifest)
        # Keep the installed directory absent until all selected members verify.
        online.rename(destination)
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=TRAM_DIR)
    args = parser.parse_args()
    destination = install(args.package, args.output)
    print(json.dumps(dict(installed=str(destination), verified=True, includes_offline_camera=False)))


if __name__ == "__main__":
    main()
