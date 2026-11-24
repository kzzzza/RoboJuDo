"""Read-only V8 heading preflight (synthetic by default)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from robojudo.deploy.heading_preflight import main, run_checks, run_startup_checks

if __name__ == "__main__":
    main()
