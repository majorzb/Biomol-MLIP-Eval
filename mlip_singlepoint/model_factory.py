from __future__ import annotations

import sys

from .common import ModelSpec, project_root


def _add_project_dependency(relative_path: str) -> None:
    dependency_path = project_root() / relative_path
    if not dependency_path.is_dir():
        raise FileNotFoundError(f"Missing source {relative_path}; run python scripts/fetch_sources.py")
    path_text = str(dependency_path)
    if path_text not in sys.path:
        sys.path.insert(0, path_text)


def build_calculator(spec: ModelSpec, device: str):
    if spec.family in {"orb_omol", "orbmol_v2", "aceff"}:
        if spec.family == "orbmol_v2":
            _add_project_dependency("vendor/orb-models-v2")
        from .extra_calculators import build_extra_calculator

        return build_extra_calculator(spec, device)

    # Import only the selected backend in this process.
    if spec.family in {
        "mace_off",
        "mace_omol",
        "mace_polar",
        "mace_les",
    }:
        from mace.calculators import MACECalculator, mace_off, mace_omol, mace_polar

    kwargs = {
        "model": str(spec.path),
        "device": device,
        "default_dtype": spec.dtype,
    }
    if spec.family == "mace_off":
        return mace_off(**kwargs)
    if spec.family == "mace_omol":
        return mace_omol(**kwargs)
    if spec.family == "mace_polar":
        return mace_polar(**kwargs)
    if spec.family == "mace_les":
        _add_project_dependency("vendor/les/src")
        try:
            import les  # noqa: F401  # required while unpickling/running MACELES
        except ImportError as exc:
            raise RuntimeError(
                "MACELES requires the pinned LES source and a matching MACE version."
            ) from exc
        # Older MACELES checkpoints recorded the class under
        # mace.modules.models rather than mace.modules.extensions.
        import mace.modules.models as legacy_models
        from mace.modules.extensions import MACELES

        if not hasattr(legacy_models, "MACELES"):
            legacy_models.MACELES = MACELES
        return MACECalculator(
            model_paths=str(spec.path), device=device, default_dtype=spec.dtype
        )
    if spec.family == "fennol":
        try:
            from fennol.ase import FENNIXCalculator
        except ImportError as exc:
            raise RuntimeError(
                "FeNNix-Bio1 requires FeNNol and a working JAX backend."
            ) from exc
        return FENNIXCalculator(model=str(spec.path))
    if spec.family == "aimnet2":
        try:
            from aimnet.calculators import AIMNet2ASE, AIMNet2Calculator
        except ImportError as error:
            raise RuntimeError("Install the matched AIMNetCentral environment (aimnet==0.1.1). "
                               "Legacy aimnet2calc substitution is intentionally disabled.") from error

        base_calc = AIMNet2Calculator(
            str(spec.path),
            device=device,
            compile_model=False,
        )
        # The single-point entry also calls available charge/spin setters.
        return AIMNet2ASE(base_calc)
    if spec.family in {"ubio_molfm", "ubio_molfm_v15"}:
        is_v15 = spec.family == "ubio_molfm_v15"
        _add_project_dependency(
            "vendor/ubio_v15/src" if is_v15 else "vendor/ubio_v1/src"
        )
        try:
            import torch

            # Required by e3nn constants with PyTorch >= 2.6 safe loading.
            torch.serialization.add_safe_globals([slice])
            from .ubio_inference import UBioEnergyCalculator
        except (ImportError, AttributeError) as exc:
            raise RuntimeError(
                "UBio-MolFM requires matching e3nn/PyG/Triton dependencies. "
                "Run scripts/fetch_sources.py and use the matched UBio environment."
            ) from exc

        config_path = project_root() / "config" / ("ubio_v15.yaml" if is_v15 else "ubio_v1.yaml")
        return UBioEnergyCalculator(
            checkpoint_path=str(spec.path),
            config_path=str(config_path),
            head_name="omol25",
            device=device,
            add_ref_energy=True,
        )
    raise ValueError(f"Unsupported model family: {spec.family}")
