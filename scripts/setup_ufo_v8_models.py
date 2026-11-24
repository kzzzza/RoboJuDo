"""Install a read-only UFO heading residual ZIP into the project, with hashes."""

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
from robojudo.video.model_assets import digest  # noqa: E402
from robojudo.video.v8_assets import V8_DIR, verify_v8  # noqa: E402


def install(archive, destination=V8_DIR):
    destination = Path(destination).resolve()
    if destination.exists():
        verify_v8(destination)
        return destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent, prefix="v8-install-") as temporary:
        temporary = Path(temporary)
        with zipfile.ZipFile(archive) as bundle:
            for item in bundle.infolist():
                if item.is_dir():
                    continue
                name = Path(item.filename)
                if not name.parts or name.parts[0] != "ufo-ac-abc" or name.is_absolute() or ".." in name.parts:
                    raise ValueError(f"Unsafe archive member: {name}")
                target = temporary.joinpath(*name.parts[1:])
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(bundle.read(item))
        verify_v8(temporary)
        (temporary / "installed_archive.json").write_text(
            json.dumps(dict(source=str(Path(archive).resolve()), sha256=digest(archive)), indent=2) + "\n"
        )
        shutil.move(str(temporary), str(destination))
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", required=True)
    args = parser.parse_args()
    print(json.dumps(dict(installed=str(install(args.package)), verified=True)))


if __name__ == "__main__":
    main()
