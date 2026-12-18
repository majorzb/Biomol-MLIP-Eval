"""Single-point entry for aimnet2_2025_b973c_d3."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mlip_singlepoint.cli import main

if __name__ == "__main__":
    raise SystemExit(main(model_id='aimnet2_2025_b973c_d3'))
