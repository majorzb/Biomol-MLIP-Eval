"""Single-point entry for ubio_molfm_v1_stage3."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mlip_singlepoint.cli import main

if __name__ == "__main__":
    raise SystemExit(main(model_id='ubio_molfm_v1_stage3'))
