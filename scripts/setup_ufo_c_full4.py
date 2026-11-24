"""Install the pinned C_full4 source ZIP; reuse a locally verified frozen Actor."""

import argparse
import json
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from robojudo.video.c_full4_assets import MODEL_DIR, verify_c_full4, verify_source  # noqa: E402
from robojudo.video.model_assets import digest  # noqa: E402
from robojudo.video.v8_assets import ACTOR_SHA, V8_DIR  # noqa: E402


def install(archive, destination=MODEL_DIR, actor=None):
    archive, destination = Path(archive).expanduser().resolve(), Path(destination).resolve()
    candidates = (
        [Path(actor).expanduser()]
        if actor
        else [V8_DIR / "models/ufo_policy.onnx", ROOT / "assets/models/g1/ufo_m0/FBcprAuxModel.onnx"]
    )
    selected = next((p for p in candidates if p.is_file() and digest(p) == ACTOR_SHA), None)
    if selected is None:
        raise FileNotFoundError("Supply --actor with the verified frozen ufo_policy.onnx")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent, prefix="c-full4-install-") as temporary:
        stage = Path(temporary)
        with zipfile.ZipFile(archive) as bundle:
            for member in bundle.infolist():
                name = Path(member.filename)
                if member.is_dir() or name.parts[0] == "__MACOSX" or name.name == ".DS_Store":
                    continue
                if name.is_absolute() or ".." in name.parts or name.parts[0] != "C_full4_selected16000_source":
                    raise ValueError(f"Unsafe C_full4 archive member: {name}")
                if (member.external_attr >> 16) & 0o170000 == 0o120000:
                    raise ValueError("Symlinks are not accepted in the C_full4 source package")
                target = stage.joinpath(*name.parts[1:])
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(bundle.read(member))
        verify_source(stage)
        shutil.copyfile(selected, stage / "models/ufo_policy.onnx")
        verify_c_full4(stage)
        # Idempotent completion, never replace existing different assets or reports.
        for item in stage.rglob("*"):
            if item.is_file():
                target = destination / item.relative_to(stage)
                if target.exists() and digest(target) != digest(item):
                    raise ValueError(f"Refusing to replace a different installed asset: {target}")
        shutil.copytree(stage, destination, dirs_exist_ok=True)
    (destination / "installed_archive.json").write_text(
        json.dumps(
            dict(
                source=str(archive),
                sha256=digest(archive),
                actor_source=str(selected.resolve()),
                actor_sha256=ACTOR_SHA,
            ),
            indent=2,
        )
        + "\n"
    )
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", required=True)
    parser.add_argument("--actor")
    args = parser.parse_args()
    print(json.dumps(dict(installed=str(install(args.package, actor=args.actor)), verified=True)))


if __name__ == "__main__":
    main()
