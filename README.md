# Biomolecular MLIP Evaluation

**17 pretrained MLIP checkpoints, with a separate single-point entry for each.**

This repository contains the single-point calling code extracted from our protein/RNA energy evaluation. Each entry reads one all-atom structure, attaches the matching ASE calculator, and requests its potential energy. It does not run molecular dynamics, optimize geometries, calculate benchmark statistics, or download model weights.

## Evaluated structures

The repository also includes [all 240 evaluated conformers](data/README.md): 20 all-atom PDB structures for each of eight main protein systems, three RNA systems, and the separate 1K43 case study. The [structure index](data/conformers.csv) records charges, spin multiplicities, atom counts, original conformer IDs, and file checksums. The structures occupy 4.17 MB in total. QM/MLIP energy tables and model weights are not included.

## Run one model

Use Python **3.12 or later**, from the repository root, inside the model's own software environment:

```bash
python singlepoints/aceff_2_0.py molecule.xyz \
  --checkpoint /path/to/aceff_v2.0.ckpt \
  --charge 0 --multiplicity 1 --device cuda --output energy.json
```

Or use the common entry:

```bash
python -m mlip_singlepoint.cli --list
python -m mlip_singlepoint.cli molecule.pdb \
  --model mace_polar_1_l --checkpoint /path/to/MACE-POLAR-1-L.model \
  --charge -3 --multiplicity 1 --device cuda --output energy.json
```

`charge` is the formal molecular net charge; `multiplicity` is **2S+1**, not the number of unpaired electrons. Supply the correct protonation state and all hydrogens yourself. Inputs are isolated gas-phase molecules: PBC is disabled, coordinates are unchanged, and only the **first frame** is read. There is no automatic protonation, capping, solvation, or charge neutralization.

Choose a GPU with the usual `CUDA_VISIBLE_DEVICES` environment variable before starting Python. A device such as `cuda:0` is relative to the visible devices. Run each model/version in a **separate process**; OrbMol and UBio versions import different source snapshots under the same Python module names. Backend CPU support varies; the recorded production calculations used NVIDIA GPUs on Linux.

The JSON contains energy in **eV** and kcal/mol, input/checkpoint SHA-256 hashes, requested charge/spin/device, package versions, and relevant implementation settings. Existing output files are refused. Its elapsed time includes model loading and is **not** a warmed inference-speed benchmark. Absolute energies from different model families have different references and should not be directly subtracted from one another.

## Entries and exact weight filenames

Each model ID below has an identically named Python file in `singlepoints/`. Obtain the weights separately from their authors and pass the local file through `--checkpoint`.

| Model | Model ID | Evaluated checkpoint |
|---|---|---|
| AceFF-2.0 | `aceff_2_0` | `aceff_v2.0.ckpt` |
| AIMNet2 (ωB97M-D3) | `aimnet2_wb97m_d3_modern_v011` | `aimnet2_wb97m_d3_0.pt` |
| AIMNet2-2025 | `aimnet2_2025_b973c_d3` | `aimnet2_2025_b973c_d3_0.pt` |
| Egret-1 | `egret_1` | `EGRET_1.model` |
| FeNNix-Bio1 (S) | `fennix_bio1_s` | `fennix-bio1S.fnx` |
| FeNNix-Bio1 (M) | `fennix_bio1_m` | `fennix-bio1M.fnx` |
| MACE-OFF23 (S) | `mace_off23_small` | `MACE-OFF23_small.model` |
| MACE-OFF24 (M) | `mace_off24_medium` | `MACE-OFF24_medium.model` |
| MACE-OMOL-0 (XL) | `mace_omol_extra_large` | `MACE-omol-0-extra-large-1024.model` |
| MACE-POLAR-1 (S) | `mace_polar_1_s` | `MACE-POLAR-1-S.model` |
| MACE-POLAR-1 (M) | `mace_polar_1_m` | `MACE-POLAR-1-M.model` |
| MACE-POLAR-1 (L) | `mace_polar_1_l` | `MACE-POLAR-1-L.model` |
| MACELES-OFF (S) | `maceles_off_small` | `MACELES-OFF_small.model` |
| OrbMol-v1 | `orb_v3_conservative_omol_20250820` | `orb-v3-conservative-omol-20250820.ckpt` |
| OrbMol-v2 | `orbmol_v2_20260523` | `orbmol-v2-teqabfhg-20260523.ckpt` |
| UBio-MolFM-v1 | `ubio_molfm_v1_stage3` | `UBio-MolFM-v1-stage-3.pt` |
| UBio-MolFM-v1.5 | `ubio_molfm_v15_stage3` | `molfm-v1p5-stage-3.pt` |

AIMNet2 entries use **ensemble member 0**, not a four-member ensemble. Legacy `aimnet2calc` fallback is removed to prevent silently replacing a checkpoint. UBio entries use the stage-3 OMol25 head with strict state-dictionary loading, FP32 residual energies and FP64 atomic reference energies. The two included YAML files are the matched architecture settings, not environment or server configurations.

## Native dependencies

Install dependencies in separate environments as appropriate. The following are the **recorded evaluation versions**, not a claim of compatibility with all newer releases. No combined environment is assumed.

| Backend | Recorded core dependencies |
|---|---|
| Common structure I/O | ASE 3.26.0, NumPy |
| MACE/Egret/MACELES | PyTorch 2.9.1 (CUDA 12.8), mace-torch 0.3.16, graph-longrange 0.4.0; MACELES also needs pinned LES source |
| AIMNet2 | PyTorch 2.9.1 (CUDA 12.8), aimnet 0.1.1 |
| OrbMol | PyTorch 2.9.1 (CUDA 12.8), orb-models 0.6.2; v2 additionally needs pinned source and nvalchemi-toolkit-ops 0.4.1 |
| AceFF | PyTorch 2.9.1 (CUDA 12.8), torchmd-net 3.0.3 |
| FeNNix | FeNNol 2026.4.2, JAX 0.8.1 with CUDA support |
| UBio | PyTorch 2.7.0 (CUDA 12.6), torch-geometric 2.5.3, matching torch-cluster, e3nn 0.5.1, Triton 3.3.0, opt-einsum-fx, SciPy, PyYAML, loguru; v1.5 also pydantic 2.14.2 and faiss-cpu 1.13.2 |

For graph-longrange, the recorded source is [graph_electrostatics v0.4.0](https://github.com/WillBaldwin0/graph_electrostatics/tree/v0.4.0). Install Torch/CUDA and PyG extensions from the matching upstream wheel sources. UBio's lightweight adapter avoids its training entry points; it does not need training datasets or experiment-tracking services. `use_faiss=False` preserves the neighbor-construction route used in the evaluation, although the v1.5 source imports FAISS.

Only the following backends require additional source checkout. This helper downloads selected **source code**, not checkpoints:

```bash
python scripts/fetch_sources.py les          # MACELES
python scripts/fetch_sources.py orb_v2       # OrbMol-v2
python scripts/fetch_sources.py ubio_v1      # UBio-v1
python scripts/fetch_sources.py ubio_v15     # UBio-v1.5
```

`git` is required to apply the v1 compatibility patch. Source commits are pinned in the helper. The archived UBio-v1 runtime is reconstructed from the verified v1.5 upstream commit plus the included patch; it is **not mislabeled as an independently archived upstream v1 commit**. Hash checks cover all 24 archived runtime files, including the basis tensor. The patch only includes runtime modules; third-party training and MD code is not published here. Downloaded `vendor/` files remain ignored by Git.

## Settings retained from the evaluation

- **AceFF:** `coulomb_cutoff=None` selects nonperiodic all-pairs Coulomb evaluation, preserving the model's short-range damping. A finite reaction-field cutoff must not silently replace it.
- **MACE-POLAR:** the default process-local workaround avoids an unused reciprocal-grid allocation in the recorded MACE 0.3.16/graph-longrange 0.4.0 combination. It is restricted to nonperiodic real-space evaluation and restores the original functions afterwards. `--native-polar-grid` explicitly selects unmodified grid construction, for example when testing another software version. This workaround is not a periodic electrostatics implementation.
- **UBio:** released source clips charge embeddings to [−10, +10]. Out-of-range charges are rejected by default. For intentional reproduction, add `--allow-ubio-charge-clipping`; a physical charge of −11 is then passed unchanged to the model input but embedded as −10, with both values recorded. The charge limitation is not corrected by this adapter. Multiplicities above the source embedding range are rejected.
- **FeNNix:** total charge is passed through ASE initial charges; these are bookkeeping values whose sum gives the formal charge, not predicted atomic charges. Device selection uses a JAX device context.
- **Precision:** network FP32 with PyTorch TF32 disabled. Native backend accumulators/reference energies may use FP64. Models without explicit net-charge input retain that behavior; merely supplying ASE metadata does not make them charge-aware.

This extraction was checked with lightweight routing, input, and output tests. It was **not** used to rerun the 17 GPU checkpoints during code cleanup. The adapters retain the previously used model-loading calls; historical validation is not a fresh end-to-end validation of this extracted repository.

## Upstream implementations and rights

[MACE](https://github.com/ACEsuit/mace), [AIMNetCentral](https://github.com/isayevlab/aimnetcentral), [Orb models](https://github.com/orbital-materials/orb-models), [TorchMD-Net](https://github.com/torchmd/torchmd-net), [FeNNol](https://github.com/FeNNol-tools/FeNNol), [LES](https://github.com/ChengUCB/les), [UBio-MolFM](https://github.com/IQuestLab/UBio-MolFM).

Model weights and third-party implementations retain their own licenses; this repository does not redistribute weights or grant rights to them. UBio patch excerpts retain the upstream MIT notice in `patches/UBio-MIT-LICENSE.txt`. No separate reuse license has been selected for this repository's original code.

Run lightweight tests (no model downloads, no GPU inference):

```bash
python -m unittest discover -s tests -v
```
