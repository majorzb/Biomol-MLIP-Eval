from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from ase.calculators.calculator import Calculator, CalculatorSetupError, all_changes


def _collate_inference(samples: list[dict[str, Any]]) -> dict[str, Any]:
    """Pad molecule dictionaries without importing UBio's training datasets."""
    max_atoms = max(int(sample["pos"].shape[0]) for sample in samples)
    atom_masks = torch.zeros((len(samples), max_atoms), dtype=torch.bool)
    batch: dict[str, Any] = {key: [] for key in samples[0]}

    for index, sample in enumerate(samples):
        n_atoms = int(sample["pos"].shape[0])
        pad = max_atoms - n_atoms
        atom_masks[index, :n_atoms] = True
        for key, value in sample.items():
            if key == "pos":
                value = F.pad(value, (0, 0, 0, pad))
            elif key == "atomic_numbers":
                value = F.pad(value, (0, pad))
            batch[key].append(value)

    for key, values in list(batch.items()):
        if key not in {"data_name", "idx"}:
            batch[key] = torch.stack(values)
    batch["atom_masks"] = atom_masks
    return batch


def _inference_config(raw: dict[str, Any]) -> SimpleNamespace:
    defaults: dict[str, Any] = {
        "loss_fn": "mae",
        "energy_loss_weight": 0.01,
        "force_loss_weight": 0.99,
        "AutoGradForce": False,
        "with_moe": "None",
        "head_cfg_str": "",
        "dataset_name_list": "omol25",
        "loss_unit": "ev",
    }
    defaults.update(raw)
    return SimpleNamespace(**defaults)


class UBioEnergyCalculator(Calculator):
    """Energy-only inference with version-matched UBio source/config and strict weights."""

    implemented_properties = ["energy"]
    discard_results_on_any_change = True

    def __init__(
        self,
        *,
        checkpoint_path: str,
        config_path: str,
        head_name: str = "omol25",
        device: str = "cuda",
        add_ref_energy: bool = True,
    ) -> None:
        super().__init__()
        self.checkpoint_path = Path(checkpoint_path)
        self.config_path = Path(config_path)
        self.head_name = head_name
        self.device = torch.device(device)
        self.add_ref_energy = add_ref_energy
        self.model, self.ref_energy = self._build_model()

    def _build_model(self):
        # These are inference architecture modules. Importantly, this path does
        # not import molfm.tasks.pretrain_smallmol or molfm.data.collator.
        from torch_geometric.data import Data

        from molfm.data.utils import get_data_defult_config
        from molfm.models.e2former.e2former_wrapper import E2FormerBackbone
        from molfm.pipeline.head import MDEnergyForceMultiHead

        with self.config_path.open("r", encoding="utf-8") as handle:
            raw = yaml.safe_load(handle)
        config = _inference_config(raw)
        config.backbone_config = dict(config.backbone_config)
        config.backbone_config["use_faiss"] = False

        class EnergyOnlyHead(MDEnergyForceMultiHead):
            def forward(self, result, batched_data):
                if "pred_energy" in result:
                    return result
                scalar = result["node_featuresBxN"]
                irreps = result["node_irrepsBxN"]
                data_name = batched_data["data_name"][0]
                head = self.dataset_rename.get(data_name, data_name)
                atom_energy = self.energy_heads[head](scalar, irreps).squeeze(-1)
                atom_energy = atom_energy.masked_fill(
                    ~batched_data["atom_masks"], 0.0
                )
                energy = atom_energy.sum(dim=-1)
                result.update(
                    {
                        "pred_energy": energy,
                        "pred_energy_per_atom": energy
                        / batched_data["atom_masks"].sum(dim=-1),
                    }
                )
                return result

        class EnergyOnlyModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.decoder = E2FormerBackbone(**config.backbone_config)
                self.head = EnergyOnlyHead(config)

            def forward(self, batched_data):
                batched_data["pos"].requires_grad_(False)
                decoded = self.decoder(Data(**batched_data))
                return self.head(decoded, batched_data)

        model = EnergyOnlyModel()
        torch.serialization.add_safe_globals([slice])
        try:
            checkpoint = torch.load(
                self.checkpoint_path,
                map_location=self.device,
                weights_only=False,
            )
        except TypeError:  # PyTorch versions before weights_only was added
            checkpoint = torch.load(self.checkpoint_path, map_location=self.device)
        state_dict = checkpoint.get("model", checkpoint)
        # The stage-3 architecture differs substantially from the repository
        # defaults (local/long-range layer count, attention type and neighbor
        # construction). Never allow a partially loaded model to produce
        # plausible-looking but invalid energies.
        model.load_state_dict(state_dict, strict=True)

        model.to(self.device)
        model.eval()
        atom_reference, *_metadata, unit, _others = get_data_defult_config(
            self.head_name
        )
        ref_energy = np.asarray(atom_reference, dtype=np.float64) * float(unit)
        return model, ref_energy

    def _prepare_input(self, atoms) -> dict[str, Any]:
        n_atoms = len(atoms)
        sample = {
            "data_name": self.head_name,
            "multiplicity": torch.tensor(
                [int(round(float(atoms.info.get("spin", 1))))], dtype=torch.int32
            ),
            "pbc": torch.zeros(3, dtype=torch.int32),
            "cell": torch.zeros((3, 3), dtype=torch.float32),
            "atomic_numbers": torch.as_tensor(atoms.numbers, dtype=torch.int32),
            "charge": torch.tensor(
                [int(round(float(atoms.info.get("charge", 0))))], dtype=torch.int32
            ),
            "pos": torch.as_tensor(atoms.positions, dtype=torch.float32),
            "num_atoms": torch.tensor([n_atoms], dtype=torch.int32),
            "idx": 0,
        }
        batch = _collate_inference([sample])
        for key, value in list(batch.items()):
            if isinstance(value, torch.Tensor):
                batch[key] = value.to(self.device)
        batch["data_name"] = [self.head_name]
        return batch

    def calculate(self, atoms=None, properties=None, system_changes=all_changes):
        properties = properties or ["energy"]
        if any(prop != "energy" for prop in properties):
            raise NotImplementedError("轻量 UBio 计算器只提供单点能")
        super().calculate(atoms, properties, system_changes)
        if self.atoms is None:
            raise CalculatorSetupError("必须提供 ASE Atoms")

        with torch.inference_mode():
            output = self.model(self._prepare_input(self.atoms))
        energy = float(output["pred_energy"].reshape(-1)[0].cpu())
        if self.add_ref_energy:
            energy += float(self.ref_energy[self.atoms.numbers].sum())
        self.results = {"energy": energy}
