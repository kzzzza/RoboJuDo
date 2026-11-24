"""Read-only C_full4 preflight; never creates a motor publisher."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from robojudo.deploy.heading_preflight import main

if __name__ == "__main__":
    main(policy_version="c-full4")
