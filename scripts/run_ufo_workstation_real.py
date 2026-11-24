"""Compatibility entry point for robojudo.deploy.workstation."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from robojudo.deploy.workstation import main


if __name__ == "__main__":
    main()
