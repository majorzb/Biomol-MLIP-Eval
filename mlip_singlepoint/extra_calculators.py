"""ASE adapters for OrbMol and AceFF isolated-molecule energies."""
from __future__ import annotations

from .common import ModelSpec


def build_extra_calculator(spec: ModelSpec, device: str):
    if spec.family in {"orb_omol", "orbmol_v2"}:
        from orb_models.forcefield import pretrained
        from orb_models.forcefield.inference.calculator import ORBCalculator

        loader = (
            pretrained.orbmol_v2 if spec.family == "orbmol_v2"
            else pretrained.orb_v3_conservative_omol
        )
        model, adapter = loader(
            weights_path=str(spec.path), device=device,
            precision="float32-highest" if spec.dtype == "float32" else "float64",
            compile=False,
        )
        return ORBCalculator(model, atoms_adapter=adapter, device=device)
    if spec.family == "aceff":
        import torch
        from torchmdnet.calculators import TMDNETCalculator

        return TMDNETCalculator(
            str(spec.path), device=device,
            dtype=torch.float32 if spec.dtype == "float32" else torch.float64,
            # This benchmark uses isolated gas-phase structures. A finite
            # cutoff selects TorchMD-Net's reaction-field solver; None uses
            # all atom pairs with the model's original short-range damping.
            compile=False, coulomb_cutoff=None,
        )
    raise ValueError(f"Unsupported additional backend: {spec.family}")
