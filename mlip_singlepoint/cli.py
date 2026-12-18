"""One structure, one checkpoint, one ASE potential-energy request; no MD."""
from __future__ import annotations

import argparse
from contextlib import nullcontext, redirect_stdout
import hashlib
from importlib.metadata import PackageNotFoundError, version
import json
import math
import os
from pathlib import Path
import platform
import sys
import time
import warnings

from .common import ModelSpec
from .registry import MODELS

os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE', 'false')
os.environ.setdefault('JAX_DEFAULT_MATMUL_PRECISION', 'highest')

EV_TO_KCAL_MOL = 23.060547830619


def file_sha256(path: Path) -> str:
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def check_state(family, charge, multiplicity, allow_clipping=False):
    if isinstance(charge, bool) or int(charge) != charge:
        raise ValueError('charge must be an integer formal net charge')
    if isinstance(multiplicity, bool) or int(multiplicity) != multiplicity or multiplicity < 1:
        raise ValueError('multiplicity must be a positive integer (2S+1)')
    effective = charge
    if family in {'ubio_molfm', 'ubio_molfm_v15'}:
        if not -10 <= charge <= 10:
            if not allow_clipping:
                raise ValueError('Released UBio code clips charge embeddings to [-10, 10]. '
                                 'Use --allow-ubio-charge-clipping only to explicitly reproduce this behavior.')
            effective = max(-10, min(10, charge))
            warnings.warn(f'Physical charge {charge} uses the UBio charge embedding {effective}.', stacklevel=2)
        if multiplicity > 20:
            raise ValueError('Released UBio code clips multiplicity embeddings above 20.')
    return effective


def _device_context(family, device):
    if family == 'fennol':
        import jax

        backend = 'gpu' if device.startswith('cuda') else 'cpu'
        index = int(device.split(':')[1]) if ':' in device else 0
        return jax.default_device(jax.devices(backend)[index])
    import torch

    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if device.startswith('cuda') and not torch.cuda.is_available():
        raise RuntimeError('CUDA is unavailable in this model environment.')
    return nullcontext()


def predict(*, model_id, structure, checkpoint, charge=0, multiplicity=1,
            device='cuda', allow_ubio_charge_clipping=False, native_polar_grid=False):
    import numpy as np
    from ase.io import read

    from .electronic_state import configure_electronic_state
    from .model_factory import build_calculator

    model = MODELS[model_id]
    effective_charge = check_state(model.family, charge, multiplicity, allow_ubio_charge_clipping)
    structure = Path(structure).expanduser().resolve(strict=True)
    checkpoint = Path(checkpoint).expanduser().resolve(strict=True)
    if not structure.is_file() or not checkpoint.is_file():
        raise ValueError('structure and checkpoint must be regular files')
    atoms = read(structure, index=0)
    if not len(atoms) or not np.isfinite(atoms.positions).all():
        raise ValueError('The structure is empty or contains nonfinite coordinates.')
    if np.any(atoms.pbc):
        warnings.warn('This gas-phase entry disables the structure file PBC flags.', stacklevel=2)
    atoms.pbc = False
    configure_electronic_state(atoms, model.family, charge, multiplicity)
    spec = ModelSpec(model_id, model.family, checkpoint)
    grid_fix = model.family == 'mace_polar' and not native_polar_grid
    started = time.perf_counter()
    with _device_context(model.family, device):
        calc = build_calculator(spec, device)
        atoms.calc = calc
        if model.family == 'aimnet2':
            for method, value in [('set_charge', charge), ('set_mult', multiplicity)]:
                setter = getattr(calc, method, None)
                if callable(setter):
                    setter(float(value))
        if grid_fix:
            from .polar_grid import gas_only_grid_fix
            context = gas_only_grid_fix(calc)
        else:
            context = nullcontext()
        with context:
            energy = float(atoms.get_potential_energy())
    if not math.isfinite(energy):
        raise FloatingPointError('The model returned a nonfinite energy.')
    elapsed = time.perf_counter() - started
    packages = {}
    for package in ['ase', 'numpy', 'torch', 'mace-torch', 'graph-longrange', 'aimnet',
                    'orb-models', 'torchmd-net', 'fennol', 'jax', 'e3nn']:
        try:
            packages[package] = version(package)
        except PackageNotFoundError:
            pass
    return {
        'model': model_id, 'label': model.label, 'family': model.family,
        'structure': structure.name, 'structure_sha256': file_sha256(structure),
        'checkpoint': checkpoint.name, 'checkpoint_sha256': file_sha256(checkpoint),
        'frame_index': 0, 'n_atoms': len(atoms), 'charge': charge, 'multiplicity': multiplicity,
        'ubio_effective_charge_embedding': effective_charge if model.family.startswith('ubio') else None,
        'device_requested': device, 'network_dtype': 'float32', 'pbc': False,
        'aceff_coulomb_cutoff': None if model.family == 'aceff' else 'not_applicable',
        'gas_only_polar_grid_fix': grid_fix,
        'energy_eV': energy, 'energy_kcal_mol': energy * EV_TO_KCAL_MOL,
        'elapsed_including_model_load_s': elapsed,
        'python': platform.python_version(), 'packages': packages,
    }


def main(argv=None, *, model_id=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('structure', nargs='?', help='All-atom PDB/XYZ/extxyz; first frame only')
    if model_id is None:
        parser.add_argument('--model', choices=sorted(MODELS))
    parser.add_argument('--list', action='store_true', help='List the 17 checkpoint IDs')
    parser.add_argument('--checkpoint', help='Path to the exact locally obtained checkpoint')
    parser.add_argument('--charge', type=int, default=0)
    parser.add_argument('--multiplicity', type=int, default=1)
    parser.add_argument('--device', default='cuda', help='cpu, cuda, or cuda:N (FeNNix uses JAX device selection)')
    parser.add_argument('--output', type=Path, help='Write JSON; existing files are never overwritten')
    parser.add_argument('--allow-ubio-charge-clipping', action='store_true')
    parser.add_argument('--native-polar-grid', action='store_true', help='Disable the MACE 0.3.16 gas-only grid workaround')
    args = parser.parse_args(argv)
    if args.list:
        for name, model in MODELS.items():
            print(f'{name}\t{model.label}\t{model.environment}')
        return 0
    model_id = model_id or args.model
    if not model_id or not args.structure or not args.checkpoint:
        parser.error('structure, --model (for the common entry), and --checkpoint are required')
    if args.device != 'cpu' and args.device != 'cuda' and not (
        args.device.startswith('cuda:') and args.device[5:].isdigit()
    ):
        parser.error('--device must be cpu, cuda, or cuda:N')
    if args.output and args.output.exists():
        parser.error(f'Output already exists: {args.output}')
    try:
        # Backend messages go to stderr; stdout remains one JSON document.
        with redirect_stdout(sys.stderr):
            result = predict(model_id=model_id, structure=args.structure,
                             checkpoint=args.checkpoint, charge=args.charge,
                             multiplicity=args.multiplicity, device=args.device,
                             allow_ubio_charge_clipping=args.allow_ubio_charge_clipping,
                             native_polar_grid=args.native_polar_grid)
        payload = json.dumps(result, indent=2, allow_nan=False) + '\n'
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            with args.output.open('x', encoding='utf-8') as handle:
                handle.write(payload)
        print(payload, end='')
    except Exception as error:
        print(f'{type(error).__name__}: {error}', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
