"""The 17 evaluated checkpoints; model IDs retain the research result keys."""
from dataclasses import dataclass

@dataclass(frozen=True)
class Model:
    family: str
    environment: str
    label: str

MODELS = {
    'mace_off23_small': Model('mace_off', 'mace', 'MACE-OFF23 (S)'),
    'mace_off24_medium': Model('mace_off', 'mace', 'MACE-OFF24 (M)'),
    'mace_omol_extra_large': Model('mace_omol', 'mace', 'MACE-OMOL-0 (XL)'),
    'mace_polar_1_s': Model('mace_polar', 'mace', 'MACE-POLAR-1 (S)'),
    'mace_polar_1_m': Model('mace_polar', 'mace', 'MACE-POLAR-1 (M)'),
    'mace_polar_1_l': Model('mace_polar', 'mace', 'MACE-POLAR-1 (L)'),
    'egret_1': Model('mace_off', 'mace', 'Egret-1'),
    'maceles_off_small': Model('mace_les', 'mace', 'MACELES-OFF (S)'),
    'aimnet2_wb97m_d3_modern_v011': Model('aimnet2', 'aimnet2', 'AIMNet2 (omegaB97M-D3)'),
    'aimnet2_2025_b973c_d3': Model('aimnet2', 'aimnet2', 'AIMNet2-2025'),
    'orb_v3_conservative_omol_20250820': Model('orb_omol', 'orb', 'OrbMol-v1'),
    'orbmol_v2_20260523': Model('orbmol_v2', 'orb_v2', 'OrbMol-v2'),
    'aceff_2_0': Model('aceff', 'aceff', 'AceFF-2.0'),
    'fennix_bio1_s': Model('fennol', 'fennix', 'FeNNix-Bio1 (S)'),
    'fennix_bio1_m': Model('fennol', 'fennix', 'FeNNix-Bio1 (M)'),
    'ubio_molfm_v1_stage3': Model('ubio_molfm', 'ubio', 'UBio-MolFM-v1'),
    'ubio_molfm_v15_stage3': Model('ubio_molfm_v15', 'ubio_v15', 'UBio-MolFM-v1.5'),
}
