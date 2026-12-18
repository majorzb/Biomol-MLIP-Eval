"""Process-local, nonperiodic workaround used with MACE 0.3.16.

Only an unused reciprocal grid is bypassed. Coordinates, cutoffs, weights,
and the real-space electrostatic evaluator are unchanged. No package is edited.
The context changes a module global: use a separate process, never threads.
"""
from contextlib import contextmanager
from importlib.metadata import version


def origin_only_k_vectors(cutoff, cell_vectors, r_cell_vectors):
    import torch

    count = cell_vectors.shape[0]
    vectors = torch.zeros((count, 3), dtype=r_cell_vectors.dtype, device=cell_vectors.device)
    norms = torch.zeros(count, dtype=r_cell_vectors.dtype, device=cell_vectors.device)
    batch = torch.arange(count, dtype=torch.long, device=cell_vectors.device)
    mask = torch.ones(count, dtype=r_cell_vectors.dtype, device=cell_vectors.device)
    return vectors, norms, batch, mask


@contextmanager
def gas_only_grid_fix(calculator):
    import torch
    import mace.modules.extensions as extensions

    if version('mace-torch') != '0.3.16' or version('graph-longrange') != '0.4.0':
        raise RuntimeError('The gas-only grid workaround requires mace-torch==0.3.16 '
                           'and graph-longrange==0.4.0. Use --native-polar-grid for another version.')
    original_grid = extensions.compute_k_vectors_flat
    original_forwards = []
    try:
        for model in calculator.models:
            original = model.forward
            original_forwards.append((model, original))

            def guarded(data, *args, _original=original, **kwargs):
                if bool(torch.any(data['pbc'])) or kwargs.get('use_pbc_evaluator', False):
                    raise ValueError('The unused-grid workaround only supports nonperiodic real-space evaluation.')
                return _original(data, *args, **kwargs)

            model.forward = guarded
        extensions.compute_k_vectors_flat = origin_only_k_vectors
        yield
    finally:
        extensions.compute_k_vectors_flat = original_grid
        for model, forward in original_forwards:
            model.forward = forward
