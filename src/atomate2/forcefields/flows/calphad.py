"""Define the force field CALPHAD maker."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np
from ase import units
from ase.calculators.calculator import Calculator, all_changes
from ase.md.nose_hoover_chain import IsotropicMTKNPT
from emmet.core.types.enums import StoreTrajectoryOption
from jobflow import job

from atomate2.ase.md import MDEnsemble
from atomate2.common.flows.calphad import BaseCalphadMaker
from atomate2.forcefields.flows.phonons import PhononMaker
from atomate2.forcefields.jobs import ForceFieldRelaxMaker, ForceFieldStaticMaker
from atomate2.forcefields.md import ForceFieldMDMaker

if TYPE_CHECKING:
    from pathlib import Path
    from typing import Self

    from ase import Atoms
    from pymatgen.core import Structure

    from atomate2.forcefields import MLFF

_DEFAULT_FORCE_FIELD = "MACE-MP-0"
_DEFAULT_CALCULATOR_KWARGS = {"model": "medium-omat-0", "default_dtype": "float64"}


class AlchemicalCalculator(Calculator):
    """
    Mix the energies of two labellings of the same atoms.

    The calculator evaluates the same positions and cell twice with one base
    calculator: once with every atom labelled as reference_element (state 0) and
    once with the true elements (state 1). The energy, forces and stress are
    (1 - lam) times those of state 0 plus lam times those of state 1.

    The difference of the two energies, state 1 minus state 0, is the derivative
    of the mixed energy with respect to lam. It is stored in ``dudl`` and added
    to ``history`` at every calculation. Its average over an MD run at fixed lam
    is the integrand of thermodynamic integration.

    Parameters
    ----------
    calculator : Calculator
        The calculator that is evaluated for both labellings.
    reference_element : str
        Element of every atom in state 0, e.g. "Ag".
    lam : float
        Mixing parameter. 0 gives state 0 and 1 the true elements.
    """

    def __init__(
        self, calculator: Calculator, reference_element: str, lam: float, **kwargs
    ) -> None:
        super().__init__(**kwargs)
        self.calculator = calculator
        self.reference_element = reference_element
        self.lam = float(lam)
        self.implemented_properties = [
            prop
            for prop in ("energy", "forces", "stress")
            if prop in calculator.implemented_properties
        ]
        self.dudl: float | None = None
        self.history: list[float] = []

    def calculate(
        self,
        atoms: Atoms | None = None,
        properties: list[str] | None = None,
        system_changes: list[str] = all_changes,
    ) -> None:
        """Evaluate both labellings and mix them."""
        super().calculate(atoms, properties, system_changes)
        states = []
        for relabel in (True, False):
            state = self.atoms.copy()
            if relabel:
                state.symbols[:] = self.reference_element
            self.calculator.calculate(state, self.implemented_properties, all_changes)
            states.append(
                {
                    prop: np.array(self.calculator.results[prop], dtype=float)
                    for prop in self.implemented_properties
                }
            )
        self.results = {
            prop: (1 - self.lam) * states[0][prop] + self.lam * states[1][prop]
            for prop in self.implemented_properties
        }
        self.results["energy"] = float(self.results["energy"])
        self.results["free_energy"] = self.results["energy"]
        self.dudl = float(states[1]["energy"] - states[0]["energy"])
        self.history.append(self.dudl)


@dataclass
class AlchemicalMDMaker(ForceFieldMDMaker):
    """
    Maker for MD on an energy that mixes two labellings of the atoms.

    The MD runs with :obj:`AlchemicalCalculator` around the calculator of the
    force field. It is one window of a thermodynamic integration that changes
    every atom from reference_element into its true element. See
    :obj:`.ForceFieldMDMaker` for the MD settings.

    The job does not return a task document. It returns the energy difference
    between the two labellings at every traj_interval steps.

    Parameters
    ----------
    lam : float
        Mixing parameter. 0 labels every atom as reference_element and 1 uses
        the true elements.
    reference_element : str or None
        Element of every atom at lam = 0. It must be set before the job runs.
    """

    name: str = "alchemical MD"
    lam: float = 1.0
    reference_element: str | None = None

    def _get_calculator(self) -> Calculator:
        """Wrap the calculator of the force field."""
        if self.reference_element is None:
            raise ValueError("AlchemicalMDMaker needs a reference_element.")
        return AlchemicalCalculator(
            super()._get_calculator(), self.reference_element, self.lam
        )

    @job
    def make(
        self, structure: Structure, prev_dir: str | Path | None = None
    ) -> dict[str, Any]:
        """
        Run the MD and return the energy differences.

        Parameters
        ----------
        structure : Structure
            Structure with the true elements.
        prev_dir : str or Path or None
            Unused, as in the other MD makers.

        Returns
        -------
        dict
            lam, the temperature in K, dudl and dir_name. dudl is the energy with
            the true elements minus the energy with every atom as
            reference_element, in eV for the whole cell, at every traj_interval
            steps of the run.
        """
        result = self._run_ase_safe(structure, prev_dir=prev_dir)
        return {
            "lam": self.lam,
            "reference_element": self.reference_element,
            "temperature": float(self.t_schedule[0]),
            "dudl": self.calculator.history[:: self.traj_interval],
            "dir_name": str(result.dir_name),
        }


def _get_liquid_md_maker(
    calculator: dict[str, Any],
    temperature: float,
    n_steps: int,
    maker_class: type[ForceFieldMDMaker] = ForceFieldMDMaker,
    **kwargs,
) -> ForceFieldMDMaker:
    """Get an isotropic NPT maker at zero pressure with a 2 fs time step."""
    return maker_class(
        store_trajectory=StoreTrajectoryOption.NO,
        zero_linear_momentum=True,
        ensemble=MDEnsemble.npt,
        # AseMDMaker takes the class, its type hint says an instance
        dynamics=IsotropicMTKNPT,  # type: ignore[arg-type]
        temperature=temperature,
        pressure=0.0,
        time_step=2.0,
        n_steps=n_steps,
        ase_md_kwargs={"tdamp": 200 * units.fs, "pdamp": 2000 * units.fs},
        **calculator,
        **kwargs,
    )


def _get_makers(
    force_field_name: str | MLFF | dict,
    melt_temperature: float | None = None,
    liquid_temperature: float | None = None,
    calculator_kwargs: dict | None = None,
    thermodynamic_integration: bool = False,
) -> dict:
    """Get the relaxation, phonon and liquid MD makers for one force field."""
    calculator: dict[str, Any] = {
        "force_field_name": force_field_name,
        "calculator_kwargs": dict(calculator_kwargs or {}),
    }
    makers: dict[str, Any] = {
        "relax_maker": ForceFieldRelaxMaker(
            relax_cell=True,
            steps=1000,
            relax_kwargs={"fmax": 0.01},
            optimizer_kwargs={"optimizer": "FIRE"},
            **calculator,
        ),
        "phonon_maker": PhononMaker(
            min_length=20.0,
            prefer_90_degrees=False,
            get_supercell_size_kwargs={"force_diagonal": True},
            bulk_relax_maker=ForceFieldRelaxMaker(
                relax_cell=False, steps=1000, relax_kwargs={"fmax": 0.001}, **calculator
            ),
            phonon_displacement_maker=ForceFieldStaticMaker(**calculator),
            socket=True,
        ),
    }
    if melt_temperature is not None and liquid_temperature is not None:
        makers["liquid_melt_maker"] = _get_liquid_md_maker(
            calculator, melt_temperature, 5000, name="liquid melt"
        )
        makers["liquid_md_maker"] = _get_liquid_md_maker(
            calculator,
            liquid_temperature,
            10000,
            name="liquid MD",
            ionic_step_data=("energy", "structure"),
            traj_interval=10,
        )
        if thermodynamic_integration:
            makers["liquid_alchemy_maker"] = _get_liquid_md_maker(
                calculator,
                liquid_temperature,
                10000,
                maker_class=AlchemicalMDMaker,
                name="liquid TI",
                traj_interval=10,
            )
    return makers


@dataclass
class CalphadMaker(BaseCalphadMaker):
    """
    Maker to fit a CALPHAD database for a binary system with a force field.

    The solid SQS are relaxed with FIRE, including the cell, to fmax = 0.01 eV/A
    in at most 1000 steps. For the phonons, the atoms are relaxed again at fixed cell
    to fmax = 0.001 eV/A. The displacements of 0.01 A are run in one job, in a
    diagonal supercell with all lattice vectors at least 20 A long.

    Each liquid SQS is repeated three times along each lattice vector. It is
    melted for 10 ps at melt_temperature and then run for 20 ps at
    liquid_temperature. Both runs are isotropic NPT at zero pressure with a 2 fs
    time step and no net momentum. The first 5 ps of the second run are left out
    of the mean energy.

    With thermodynamic_integration in :obj:`from_force_field_name`, the excess
    entropy of the liquid is computed as well. For each liquid SQS that holds the
    second element, n_lambda further MD runs of 20 ps start from the end of the
    liquid MD, with the same settings. Each runs on an energy that mixes the SQS
    with all atoms labelled as the first element and the SQS with its true
    elements, so every step costs two force evaluations. With 5 compositions and
    n_lambda = 5 these are 20 runs. See :obj:`.BaseCalphadMaker`.

    By default, the solids are relaxed and their phonons are run with
    MACE-OMAT-0-medium in float64. There are no liquid makers, so LIQUID must be
    removed from the lattices. Use :obj:`from_force_field_name` to set the force
    field of every step and the liquid temperatures, which depend on the system.

    See :obj:`.BaseCalphadMaker` for what the TDB file contains.

    This workflow is new and has not been tested widely. It might still change
    in future versions.

    Parameters
    ----------
    name : str
        Name of the flows produced by this maker.
    lattices : list[str]
        ATAT lattice names.
    level : int
        Level of the ATAT SQS database.
    terms : dict[str, list[str]]
        Lines of the sqs2tdb terms.in file for each lattice.
    relax_maker : .ForceFieldRelaxMaker
        Maker to relax the solid SQS.
    phonon_maker : .PhononMaker or None
        Phonon maker whose relaxation, supercell, displacement and force
        settings are used for the vibrational entropy of the relaxed solid SQS.
        None fits the energies only.
    liquid_melt_maker : .ForceFieldMDMaker or None
        MD maker that melts the liquid SQS.
    liquid_md_maker : .ForceFieldMDMaker or None
        MD maker for the liquid energy. It must store the energy and structure
        of each frame.
    n_equilibration_frames : int
        Number of stored frames at the start of the liquid MD that are left out
        of the mean energy.
    liquid_supercell : int
        Number of repeats of each liquid SQS along each lattice vector.
    liquid_alchemy_maker : .AlchemicalMDMaker or None
        MD maker of the thermodynamic integration of the liquid. None fits the
        liquid to the energies only.
    n_lambda : int
        Number of MD runs of the thermodynamic integration per liquid SQS.
    """

    relax_maker: ForceFieldRelaxMaker = field(
        default_factory=lambda: _get_makers(
            _DEFAULT_FORCE_FIELD, calculator_kwargs=_DEFAULT_CALCULATOR_KWARGS
        )["relax_maker"]
    )
    phonon_maker: PhononMaker | None = field(
        default_factory=lambda: _get_makers(
            _DEFAULT_FORCE_FIELD, calculator_kwargs=_DEFAULT_CALCULATOR_KWARGS
        )["phonon_maker"]
    )
    n_equilibration_frames: int = 250
    liquid_supercell: int = 3

    @classmethod
    def from_force_field_name(
        cls,
        force_field_name: str | MLFF | dict,
        melt_temperature: float | None = None,
        liquid_temperature: float | None = None,
        calculator_kwargs: dict | None = None,
        thermodynamic_integration: bool = False,
        **kwargs,
    ) -> Self:
        """
        Create a CALPHAD maker that uses one force field for all steps.

        Parameters
        ----------
        force_field_name : str or .MLFF or dict
            The name of the force field.
        melt_temperature : float or None
            Temperature in K at which the liquid SQS are melted.
        liquid_temperature : float or None
            Temperature in K of the liquid MD used for the energy.
        calculator_kwargs : dict or None
            Keyword arguments passed to the force field calculator.
        thermodynamic_integration : bool
            Whether to compute the excess entropy of the liquid by thermodynamic
            integration at liquid_temperature. It needs both liquid temperatures.
        **kwargs
            Further keyword arguments passed to CalphadMaker. A maker given here
            replaces the one built for the force field.

        Returns
        -------
        CalphadMaker
        """
        if thermodynamic_integration and None in (melt_temperature, liquid_temperature):
            raise ValueError(
                "thermodynamic_integration needs melt_temperature and "
                "liquid_temperature."
            )
        makers = _get_makers(
            force_field_name,
            melt_temperature,
            liquid_temperature,
            calculator_kwargs,
            thermodynamic_integration,
        )
        return cls(**{**makers, **kwargs})
