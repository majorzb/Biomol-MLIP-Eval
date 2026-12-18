# Evaluated molecular conformers

**240 all-atom PDB files: 20 conformers for each of 12 systems.**

These are byte-for-byte copies of the frozen input structures used in the 17-model evaluation. No coordinates, hydrogen atoms, atom order, or PDB records were changed for this release. No geometry optimization or new sampling was performed. The files contain the isolated molecular systems, without solvent or counterions.

The main evaluation comprises eight protein systems and three RNA systems. **1K43 is a separate case study and is excluded from the 11-system overall averages.** The excluded systems 1L2Y and 9GEC are not included in this release. RNA display names are RNA04, RNA08 and RNA12; the original internal IDs are retained in the index.

| System | Group | Units | All atoms | Heavy atoms | Net charge | Conformers |
|---|---|---:|---:|---:|---:|---:|
| 1PLX | Main protein | 5 aa | 75 | 40 | +0 | 20 |
| 1N9V | Main protein | 8 aa | 146 | 75 | +0 | 20 |
| 6QAX | Main protein | 13 aa | 211 | 109 | +0 | 20 |
| 1E0Q | Main protein | 17 aa | 285 | 135 | +0 | 20 |
| 7P3M | Main protein | 13 aa | 211 | 107 | -2 | 20 |
| 9U4P | Main protein | 14 aa | 221 | 114 | -1 | 20 |
| 2EVQ | Main protein | 12 aa | 197 | 101 | +1 | 20 |
| 2FBU | Main protein | 12 aa | 216 | 104 | +2 | 20 |
| 1K43 | 1K43 case study | 14 aa | 236 | 121 | +2 | 20 |
| RNA04 | RNA | 4 nt | 128 | 82 | -3 | 20 |
| RNA08 | RNA | 8 nt | 254 | 166 | -7 | 20 |
| RNA12 | RNA | 12 nt | 389 | 256 | -11 | 20 |

`n_atoms` includes hydrogen atoms. All structures have spin multiplicity 1. RNA net charges are the physical molecular charges (−3, −7 and −11), not clipped model embedding values.

## Index and integrity

- `conformers.csv`: one row per structure, with original system/conformer IDs, display name, group, unit and atom counts, charge, spin multiplicity and SHA-256. `structure_path` is relative to this `data/` directory.
- `conformer_index`: one-based position (1–20) in the frozen evaluation manifest; this is not an energy rank, and the file names have not been renumbered.
- `SHA256SUMS`: file fingerprints for verifying download integrity. They are not model inputs or physical quantities.

On Linux/macOS, from this directory:

```bash
sha256sum -c SHA256SUMS
```

## Use a structure

From the repository root, activate the matching model environment and provide the local checkpoint separately:

```bash
python singlepoints/aceff_2_0.py data/structures/1PLX/rep.c39.11.pdb \
  --checkpoint /path/to/aceff_v2.0.ckpt --charge 0 --multiplicity 1 \
  --device cuda --output outputs/1PLX_aceff.json
```

For other structures, use the charge and multiplicity in the index. A single-point entry processes one structure per invocation. In particular, RNA12 has charge −11: the released UBio models require an explicit `--allow-ubio-charge-clipping` choice to reproduce their charge-embedding clipping, while the structure's physical charge remains −11.

This release contains input structures and their metadata. It does not include QM output files, reference/predicted energy tables, trajectories, or pretrained model weights.
