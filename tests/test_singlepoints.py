from contextlib import nullcontext
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from ase import Atoms
from ase.calculators.calculator import Calculator, all_changes
from ase.io import write

from mlip_singlepoint import cli
from mlip_singlepoint.common import ModelSpec
from mlip_singlepoint.electronic_state import configure_electronic_state
from mlip_singlepoint.extra_calculators import build_extra_calculator
from mlip_singlepoint.model_factory import build_calculator
from mlip_singlepoint.registry import MODELS
from mlip_singlepoint.polar_grid import gas_only_grid_fix

ROOT = Path(__file__).resolve().parents[1]


class ConstantCalculator(Calculator):
    implemented_properties = ['energy']

    def calculate(self, atoms=None, properties=None, system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        self.results['energy'] = 2.0


class SinglepointTests(unittest.TestCase):
    def test_exactly_17_individual_entries(self):
        entries = {path.stem for path in (ROOT / 'singlepoints').glob('*.py')}
        self.assertEqual(entries, set(MODELS))
        self.assertEqual(len(entries), 17)
        for model_id in entries:
            result = subprocess.run([sys.executable, str(ROOT / 'singlepoints' / (model_id + '.py')), '--help'],
                                    capture_output=True, text=True, timeout=15)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn('--checkpoint', result.stdout)

    def test_single_structure_energy_and_provenance(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            structure, checkpoint = directory / 'water.xyz', directory / 'weights.pt'
            atoms = Atoms('OH2', positions=[[0, 0, 0], [0.96, 0, 0], [-0.24, 0.93, 0]])
            write(structure, atoms)
            checkpoint.write_text('mock checkpoint, not a model')
            calc = ConstantCalculator()
            with patch('mlip_singlepoint.model_factory.build_calculator', return_value=calc), \
                    patch.object(cli, '_device_context', return_value=nullcontext()):
                result = cli.predict(model_id='aceff_2_0', structure=structure,
                                     checkpoint=checkpoint, charge=-1, multiplicity=2, device='cpu')
            self.assertEqual(result['energy_eV'], 2.0)
            self.assertAlmostEqual(result['energy_kcal_mol'], 2.0 * cli.EV_TO_KCAL_MOL)
            self.assertEqual(result['n_atoms'], 3)
            self.assertEqual(result['checkpoint_sha256'], cli.file_sha256(checkpoint))
            self.assertEqual(calc.atoms.info['charge'], -1)
            self.assertEqual(calc.atoms.info['spin'], 2)
            np.testing.assert_allclose(calc.atoms.positions, atoms.positions, atol=1e-12)

    def test_charge_clipping_requires_explicit_choice(self):
        for family in ['ubio_molfm', 'ubio_molfm_v15']:
            with self.assertRaisesRegex(ValueError, 'clips charge'):
                cli.check_state(family, -11, 1)
            with self.assertWarns(UserWarning):
                self.assertEqual(cli.check_state(family, -11, 1, True), -10)
            self.assertEqual(cli.check_state(family, -10, 1), -10)
            with self.assertRaises(ValueError):
                cli.check_state(family, 0, 21)

    def test_invalid_spin_or_fractional_charge(self):
        for charge, mult in [(0, 0), (0, 1.5), (0.5, 1)]:
            with self.assertRaises(ValueError):
                cli.check_state('mace_polar', charge, mult)

    def test_fennix_initial_charge_is_only_bookkeeping(self):
        atoms = Atoms('OH2')
        configure_electronic_state(atoms, 'fennol', -3, 1)
        self.assertEqual(atoms.get_initial_charges().sum(), -3)
        configure_electronic_state(atoms, 'mace_polar', -2, 1)
        self.assertEqual(atoms.info['charge'], -2)

    def test_existing_output_is_not_overwritten(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / 'energy.json'
            output.write_text('original')
            with self.assertRaises(SystemExit):
                cli.main(['missing.xyz', '--checkpoint', 'missing.pt', '--output', str(output)], model_id='aceff_2_0')
            self.assertEqual(output.read_text(), 'original')

    def test_nonfinite_energy_rejected(self):
        class NaNCalculator(ConstantCalculator):
            def calculate(self, *args, **kwargs):
                super().calculate(*args, **kwargs)
                self.results['energy'] = float('nan')
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            write(directory / 'water.xyz', Atoms('OH2'))
            (directory / 'weights.pt').write_text('fake')
            with patch('mlip_singlepoint.model_factory.build_calculator', return_value=NaNCalculator()), \
                    patch.object(cli, '_device_context', return_value=nullcontext()):
                with self.assertRaises(FloatingPointError):
                    cli.predict(model_id='aceff_2_0', structure=directory / 'water.xyz',
                                checkpoint=directory / 'weights.pt', device='cpu')

    def test_modern_aimnet_loads_exact_checkpoint(self):
        calls = {}
        module = ModuleType('aimnet.calculators')
        def create(path, **kwargs):
            calls.update(path=path, **kwargs)
            return 'base'
        module.AIMNet2Calculator = create
        module.AIMNet2ASE = lambda base: ('ASE', base)
        with patch.dict(sys.modules, {'aimnet': ModuleType('aimnet'), 'aimnet.calculators': module}):
            result = build_calculator(ModelSpec('model', 'aimnet2', Path('member0.pt')), 'cuda')
        self.assertEqual(result, ('ASE', 'base'))
        self.assertEqual(calls, {'path': 'member0.pt', 'device': 'cuda', 'compile_model': False})

    def test_aceff_vacuum_all_pairs(self):
        calls = {}
        module = ModuleType('torchmdnet.calculators')
        def create(path, **kwargs):
            calls.update(path=path, **kwargs)
            return 'calculator'
        module.TMDNETCalculator = create
        modules = {'torch': SimpleNamespace(float32='fp32', float64='fp64'),
                   'torchmdnet': ModuleType('torchmdnet'), 'torchmdnet.calculators': module}
        with patch.dict(sys.modules, modules):
            build_extra_calculator(ModelSpec('aceff', 'aceff', Path('aceff.ckpt')), 'cuda')
        self.assertIsNone(calls['coulomb_cutoff'])
        self.assertFalse(calls['compile'])

    def test_both_orb_versions_use_matching_loader(self):
        for family, loader in [('orb_omol', 'orb_v3_conservative_omol'), ('orbmol_v2', 'orbmol_v2')]:
            calls = {}
            def load(**kwargs):
                calls.update(kwargs)
                return 'network', 'adapter'
            forcefield = ModuleType('orb_models.forcefield')
            forcefield.pretrained = SimpleNamespace(**{loader: load})
            calculator = ModuleType('orb_models.forcefield.inference.calculator')
            calculator.ORBCalculator = lambda model, **kwargs: (model, kwargs)
            modules = {'orb_models': ModuleType('orb_models'), 'orb_models.forcefield': forcefield,
                       'orb_models.forcefield.inference': ModuleType('orb_models.forcefield.inference'),
                       'orb_models.forcefield.inference.calculator': calculator}
            with patch.dict(sys.modules, modules):
                build_extra_calculator(ModelSpec('orb', family, Path('orb.ckpt')), 'cuda')
            self.assertEqual(calls['precision'], 'float32-highest')
            self.assertFalse(calls['compile'])

    def test_mace_and_fennix_routes(self):
        for family, constructor in [('mace_off', 'mace_off'), ('mace_omol', 'mace_omol'),
                                    ('mace_polar', 'mace_polar'), ('fennol', 'FENNIXCalculator')]:
            calls = {}
            def create(**kwargs):
                calls.update(kwargs)
                return 'calculator'
            if family == 'fennol':
                module = ModuleType('fennol.ase')
                module.FENNIXCalculator = create
                modules = {'fennol': ModuleType('fennol'), 'fennol.ase': module}
            else:
                module = ModuleType('mace.calculators')
                for name in ['MACECalculator', 'mace_off', 'mace_omol', 'mace_polar']:
                    setattr(module, name, create if name == constructor else lambda **kw: self.fail('Wrong MACE route'))
                modules = {'mace': ModuleType('mace'), 'mace.calculators': module}
            with patch.dict(sys.modules, modules):
                self.assertEqual(build_calculator(ModelSpec('model', family, Path('exact.weights')), 'cuda'), 'calculator')
            self.assertEqual(calls['model'], 'exact.weights')

    def test_polar_fix_restores_functions_and_rejects_pbc(self):
        extensions = ModuleType('mace.modules.extensions')
        original_grid = lambda *args: 'native-grid'
        extensions.compute_k_vectors_flat = original_grid
        original_forward = lambda data, **kwargs: 'energy'
        model = SimpleNamespace(forward=original_forward)
        modules = {'torch': SimpleNamespace(any=np.any), 'mace': ModuleType('mace'),
                   'mace.modules': ModuleType('mace.modules'), 'mace.modules.extensions': extensions}
        def matched_version(name):
            return {'mace-torch': '0.3.16', 'graph-longrange': '0.4.0'}[name]
        with patch.dict(sys.modules, modules), patch('mlip_singlepoint.polar_grid.version', side_effect=matched_version):
            with gas_only_grid_fix(SimpleNamespace(models=[model])):
                self.assertEqual(model.forward({'pbc': [False, False, False]}), 'energy')
                with self.assertRaises(ValueError):
                    model.forward({'pbc': [True, False, False]})
                with self.assertRaises(ValueError):
                    model.forward({'pbc': [False] * 3}, use_pbc_evaluator=True)
            self.assertIs(model.forward, original_forward)
            self.assertIs(extensions.compute_k_vectors_flat, original_grid)
            with self.assertRaisesRegex(RuntimeError, 'probe failure'):
                with gas_only_grid_fix(SimpleNamespace(models=[model])):
                    raise RuntimeError('probe failure')
            self.assertIs(extensions.compute_k_vectors_flat, original_grid)


if __name__ == '__main__':
    unittest.main()
