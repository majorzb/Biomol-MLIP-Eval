from dataclasses import dataclass
from pathlib import Path

@dataclass(frozen=True)
class ModelSpec:
    name: str
    family: str
    path: Path
    dtype: str = "float32"

def project_root() -> Path:
    return Path(__file__).resolve().parents[1]
