"""Single-point entry for orb_v3_conservative_omol_20250820."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mlip_singlepoint.cli import main

if __name__ == "__main__":
    raise SystemExit(main(model_id='orb_v3_conservative_omol_20250820'))
