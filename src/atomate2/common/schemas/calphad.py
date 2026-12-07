"""Schemas for the CALPHAD workflow outputs."""

from __future__ import annotations

from pydantic import BaseModel, Field
from pymatgen.core import Structure


class SqsCalculation(BaseModel):
    """Energy of one special quasirandom structure."""

    lattice: str = Field(description="ATAT lattice name, e.g. FCC_A1 or LIQUID.")
    folder: str = Field(description="Name of the ATAT folder of the structure.")
    energy: float = Field(
        description="Energy of the SQS cell in eV. For a solid, the total energy "
        "of the relaxed structure. For the liquid, the mean potential energy of "
        "the liquid MD after the equilibration frames, per SQS cell."
    )
    energy_standard_error: float | None = Field(
        None,
        description="Standard error of the liquid energy in eV per SQS cell, from "
        "the mean energies of five blocks of the liquid MD. Only for the liquid.",
    )
    structure: Structure | None = Field(
        None, description="Relaxed structure. None for the liquid."
    )
    relaxation_strain: float | None = Field(
        None,
        description="Cell distortion of the relaxation, as ATAT checkrelax reports "
        "it. None for the liquid.",
    )
    is_force_converged: bool | None = Field(
        None,
        description="Whether the forces reached fmax within the relaxation steps. "
        "None for the liquid.",
    )
    vibrational_entropy: float | None = Field(
        None,
        description="Harmonic vibrational entropy of the relaxed SQS cell in k_B "
        "at 3000 K. None for the liquid and without a phonon run.",
    )
    imaginary_fraction: float | None = Field(
        None,
        description="Fraction of the phonon frequencies on the q-point mesh below "
        "-0.05 THz. None for the liquid and without a phonon run.",
    )
    mean_squared_displacement: float | None = Field(
        None,
        description="Mean squared displacement of the atoms over the liquid MD "
        "after the equilibration frames, without the motion of the centre of "
        "mass, in Angstrom^2. Only for the liquid.",
    )
    dir_name: str | None = Field(
        None, description="Folder of the relaxation or of the liquid MD."
    )
    excess_entropy: float | None = Field(
        None,
        description="Excess entropy of mixing of the liquid SQS cell in k_B, from "
        "thermodynamic integration at free_energy_temperature. It leaves out the "
        "ideal mixing entropy and is 0 for the pure elements. Only for the liquid "
        "with a thermodynamic integration.",
    )
    excess_entropy_standard_error: float | None = Field(
        None,
        description="Standard error of excess_entropy in k_B per SQS cell, from "
        "the errors of the excess free energy and of the liquid energies.",
    )
    excess_free_energy: float | None = Field(
        None,
        description="Excess free energy of mixing of the liquid SQS cell in eV at "
        "free_energy_temperature, without the ideal mixing entropy.",
    )
    excess_free_energy_standard_error: float | None = Field(
        None,
        description="Standard error of excess_free_energy in eV per SQS cell, from "
        "five blocks of each MD run of the thermodynamic integration.",
    )
    mixing_energy: float | None = Field(
        None,
        description="Energy of the liquid SQS cell minus the energies of the pure "
        "liquids, weighted with their fractions, in eV.",
    )
    free_energy_temperature: float | None = Field(
        None, description="Temperature of the thermodynamic integration in K."
    )
    alchemical_lambdas: list[float] | None = Field(
        None, description="Values of lambda of the thermodynamic integration."
    )
    alchemical_derivatives: list[float] | None = Field(
        None,
        description="Mean derivative of the energy with respect to lambda at each "
        "lambda, in eV per SQS cell: the energy with the true elements minus the "
        "energy with every atom as the first element.",
    )
    alchemical_derivative_standard_errors: list[float] | None = Field(
        None,
        description="Standard errors of alchemical_derivatives in eV per SQS cell.",
    )


class CalphadDoc(BaseModel):
    """Output of the CALPHAD workflow."""

    elements: list[str] = Field(description="The two elements.")
    lattices: list[str] = Field(description="ATAT lattice names that were fitted.")
    level: int = Field(description="Level of the ATAT SQS database that was used.")
    terms: dict[str, list[str]] = Field(
        description="Lines of the sqs2tdb terms.in file for each lattice."
    )
    calculations: list[SqsCalculation] = Field(
        description="Energies of all special quasirandom structures."
    )
    fit_logs: dict[str, str] = Field(
        description="Output of sqs2tdb -fit for each lattice."
    )
    tdb: str = Field(description="Text of the TDB file written by sqs2tdb -tdb -oc.")
