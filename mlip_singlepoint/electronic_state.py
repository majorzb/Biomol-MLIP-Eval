from __future__ import annotations


def configure_electronic_state(
    atoms, family: str, charge: float, multiplicity: float
) -> None:
    """Pass charge/spin through the input convention expected by each backend.

    MACE OMOL/POLAR, AIMNet2, and UBio read the system-level values from
    ``atoms.info``. FeNNol's ASE calculator instead obtains total charge from
    ``atoms.get_initial_charges().sum()``. Put the full formal charge on one
    atom so that the floating-point sum remains exactly the requested integer;
    FeNNol uses only the sum, not these values as physical atomic charges.
    """
    charge = float(charge)
    multiplicity = float(multiplicity)
    atoms.info["charge"] = charge
    atoms.info["total_charge"] = charge
    atoms.info["spin"] = multiplicity
    atoms.info["multiplicity"] = multiplicity
    atoms.info["external_field"] = [0.0, 0.0, 0.0]

    if family == "fennol":
        if len(atoms) == 0:
            raise ValueError("Cannot assign total charge to an empty Atoms object")
        initial_charges = [0.0] * len(atoms)
        initial_charges[0] = charge
        atoms.set_initial_charges(initial_charges)
        effective_charge = float(atoms.get_initial_charges().sum())
        if abs(effective_charge - charge) > 1.0e-12:
            raise RuntimeError(
                "Failed to pass total charge through ASE initial_charges: "
                f"requested={charge}, effective={effective_charge}"
            )
