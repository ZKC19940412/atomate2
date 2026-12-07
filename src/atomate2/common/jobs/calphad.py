"""Jobs for CALPHAD free energy models from special quasirandom structures."""

from __future__ import annotations

import os
import re
import shlex
import subprocess
import tempfile
import warnings
from collections import defaultdict
from copy import deepcopy
from itertools import pairwise
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from jobflow import Flow, Response, job
from pymatgen.io.atat import Mcsqs
from scipy.constants import R, physical_constants

from atomate2 import SETTINGS
from atomate2.common.jobs.phonons import (
    _generate_phonon_object,
    generate_phonon_displacements,
    get_supercell_size,
    run_phonon_displacements,
)
from atomate2.common.schemas.calphad import CalphadDoc, SqsCalculation

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

    from jobflow import Maker
    from pymatgen.core import Structure

    from atomate2.common.flows.phonons import BasePhononMaker


def _copy_sqs(
    elements: Sequence[str], lattices: Sequence[str], level: int, cwd: str = "."
) -> None:
    """Copy the SQS of each lattice from the ATAT database and add bump files."""
    cmd = shlex.split(SETTINGS.SQS2TDB_CMD)
    for lattice in lattices:
        # the first call only writes species.in, the second copies the structures
        for _ in range(2):
            subprocess.run(
                [
                    *cmd,
                    "-cp",
                    f"-sp={','.join(elements)}",
                    f"-l={lattice}",
                    f"-lv={level}",
                ],
                cwd=cwd,
                check=True,
            )
        _add_bump_files(lattice, cwd)


def _add_bump_files(lattice: str, cwd: str) -> None:
    """
    Write a bump file for each SQS with a higher symmetry than in the database.

    sqs2tdb -cp does this check with the shell pipe |&, which only bash 4 and
    newer understand. Where /bin/sh is another shell, such as dash on Ubuntu or
    bash 3.2 on macOS, it writes no bump files. sqs2tdb -fit raises the energy
    of an SQS with a bump file by 5 meV/atom.
    """
    # sqs2tdb reads the lower-case variable
    atatdir = os.environ.get("atatdir") or re.sub(  # noqa: SIM112
        r".*atatdir\s*=\s*", "", (Path.home() / ".atat.rc").read_text().split("\n")[0]
    )
    database = Path(atatdir, "data", "sqsdb", lattice)
    sqs_files = {}
    for line in (database / "sqsgen.in").read_text().splitlines():
        level, *sites = line.split()
        level = level.replace("level", "lev")
        name = "_".join(["sqsdb", level, *sites])
        sqs_files[level, _get_occupations(site.split("=") for site in sites)] = (
            database / name / "bestsqs.out"
        )

    for str_in in Path(cwd, lattice).glob("sqs_lev=*/str.in"):
        folder = str_in.parent
        level, _, decoration = folder.name.removeprefix("sqs_").partition("_")
        concentrations = defaultdict(list)
        for entry in decoration.split(","):
            site, _, species = entry.partition("_")
            concentrations[site].append(species.partition("=")[2])
        occupations = (
            (site, ",".join(values)) for site, values in concentrations.items()
        )
        sqs_file = sqs_files[level, _get_occupations(occupations)]
        if _get_symmetry_count(sqs_file) < _get_symmetry_count(str_in):
            (folder / "bump").touch()


def _get_occupations(sites: Iterable[Sequence[str]]) -> frozenset:
    """Get the site occupations of an SQS from (site, "x1,x2,...") pairs."""
    return frozenset(
        (site, tuple(sorted(map(float, values.split(",")), reverse=True)))
        for site, values in sites
    )


def _get_symmetry_count(path: Path) -> int:
    """Get the number of symmetry operations that ATAT cellcvrt finds."""
    with path.open() as file:
        output = subprocess.run(
            ["cellcvrt", "-sym"],  # noqa: S607
            stdin=file,
            capture_output=True,
            text=True,
            check=True,
        ).stdout
    return int(output.split()[0])


def _get_relaxation_strain(initial: Structure, relaxed: Structure) -> float:
    """
    Get the cell distortion of a relaxation, as ATAT checkrelax reports it.

    Both cells are scaled to unit volume. The norm of the symmetric part of the
    deformation from the initial to the relaxed cell, minus the identity, is
    returned. Isotropic scaling does not count.
    """
    before, after = (
        s.lattice.matrix.T / s.volume ** (1 / 3) for s in (initial, relaxed)
    )
    deformation = np.linalg.solve(before, after)
    return float(np.linalg.norm((deformation + deformation.T) / 2 - np.eye(3)))


def _remove_vibrational_entropy(
    lattices: Sequence[str], unstable: set[str]
) -> set[str]:
    """
    Remove the svib_ht files of the lattices that cannot use them.

    A lattice in unstable, or one that reads an SQS without an svib_ht file
    through a link, cannot use them. This is repeated, since a removal can
    affect the lattices that link to it. Lattices without svib_ht files are
    left alone. The lattices whose files were removed are returned.
    """

    def get_target(folder: Path) -> Path:
        if not (link := folder / "link").exists():
            return folder
        target = link.read_text().strip()
        return (
            Path(folder.parent, target)
            if Path(folder.parent, target).is_dir()
            else Path(target)
        )

    removed: set[str] = set()
    while remove := {
        lattice
        for lattice in lattices
        if any(Path(lattice).glob("*/svib_ht"))
        and (
            lattice in unstable
            or not all(
                (get_target(folder) / "svib_ht").exists()
                for folder in Path(lattice).glob("sqs_*")
            )
        )
    }:
        for lattice in remove:
            for file in Path(lattice).glob("*/svib_ht"):
                file.unlink()
        removed |= remove
    return removed


@job
def get_sqs_structures(
    elements: Sequence[str], lattices: Sequence[str], level: int
) -> list[dict[str, Any]]:
    """
    Get the special quasirandom structures from the ATAT database.

    Only the folders that need a calculation are returned. These hold a ``wait``
    file. Folders that link to another folder are left out. The ATAT folders
    are written to a temporary folder, which is deleted afterwards.

    Parameters
    ----------
    elements : Sequence[str]
        The two elements, e.g. ("Ni", "Re").
    lattices : Sequence[str]
        ATAT lattice names, e.g. ("FCC_A1", "HCP_A3", "LIQUID").
    level : int
        Level of the ATAT SQS database.

    Returns
    -------
    list of dict
        The lattice, folder name and structure of each SQS.
    """
    with tempfile.TemporaryDirectory() as tmp_dir:
        _copy_sqs(elements, lattices, level, tmp_dir)
        return [
            {
                "lattice": lattice,
                "folder": wait.parent.name,
                "structure": Mcsqs.structure_from_str(
                    (wait.parent / "str.out").read_text()
                ),
            }
            for lattice in lattices
            for wait in sorted(Path(tmp_dir, lattice).glob("*/wait"))
        ]


@job
def run_sqs_calculations(
    sqs: list[dict[str, Any]],
    relax_maker: Maker,
    liquid_melt_maker: Maker,
    liquid_md_maker: Maker,
    n_equilibration_frames: int,
    liquid_supercell: int,
    phonon_maker: BasePhononMaker | None = None,
    elements: Sequence[str] | None = None,
    liquid_alchemy_maker: Maker | None = None,
    n_lambda: int = 5,
) -> Response:
    """
    Relax each solid SQS and run MD for each liquid SQS.

    Each liquid SQS is repeated liquid_supercell times along each lattice vector
    and melted with liquid_melt_maker. The melt is then run with liquid_md_maker.
    The first n_equilibration_frames frames of that run are discarded before the
    energy is averaged. If phonon_maker is given, it is run on each relaxed solid
    SQS for the vibrational entropy.

    If liquid_alchemy_maker is given, each liquid SQS that holds the second
    element is also run with it at n_lambda values of lambda, from the last
    structure of the liquid MD. get_liquid_excess_entropy then gives the excess
    entropy of each liquid SQS.

    Parameters
    ----------
    sqs : list of dict
        Output of get_sqs_structures.
    relax_maker : Maker
        Maker to relax the solid SQS.
    liquid_melt_maker : Maker
        MD maker that melts the liquid SQS.
    liquid_md_maker : Maker
        MD maker for the liquid energy. It must store the energy and structure
        of each frame.
    n_equilibration_frames : int
        Number of frames of the liquid MD that are discarded.
    liquid_supercell : int
        Number of repeats of the liquid SQS along each lattice vector.
    phonon_maker : BasePhononMaker or None
        Phonon maker whose relaxation, supercell, displacement and force
        settings are used for the vibrational entropy of the solid SQS. None
        skips the phonons.
    elements : Sequence[str] or None
        The two elements. Needed with liquid_alchemy_maker.
    liquid_alchemy_maker : Maker or None
        MD maker of the thermodynamic integration of the liquid, with the fields
        lam and reference_element. None skips it.
    n_lambda : int
        Number of Gauss-Legendre values of lambda between 0 and 1.

    Returns
    -------
    Response
        Replaces this job with the calculations. The output is a list of dicts
        with the fields of SqsCalculation. Each solid also has relax_state and
        relax_input, the state and the input of its relaxation.
    """
    jobs = []
    outputs: list[Any] = []
    liquids: list[dict[str, Any]] = []
    if liquid_alchemy_maker is not None and elements is None:
        raise ValueError("liquid_alchemy_maker needs the elements.")
    nodes, weights = np.polynomial.legendre.leggauss(n_lambda)
    lambdas = [float(node) for node in (nodes + 1) / 2]
    for calc in sqs:
        name = f" {calc['lattice']} {calc['folder']}"
        if calc["lattice"] == "LIQUID":
            melt = liquid_melt_maker.make(calc["structure"] * liquid_supercell)
            md = liquid_md_maker.make(melt.output.structure)
            energy = get_liquid_energy(
                md.output,
                calc["lattice"],
                calc["folder"],
                n_equilibration_frames,
                liquid_supercell**3,
            )
            for new_job in (melt, md, energy):
                new_job.append_name(name)
            jobs += [melt, md, energy]
            if liquid_alchemy_maker is None:
                outputs.append(energy.output)
                continue
            # one MD at each lambda, unless the SQS is the pure first element
            composition = calc["structure"].composition
            fraction = composition[elements[1]] / composition.num_atoms
            windows = []
            for lam in lambdas if fraction > 0 else ():
                maker = deepcopy(liquid_alchemy_maker)
                maker.lam = lam
                maker.reference_element = elements[0]
                window = maker.make(md.output.structure)
                window.append_name(f" lambda={lam:.3f}{name}")
                windows.append(window)
            jobs += windows
            liquids.append(
                {
                    "energy": energy.output,
                    "fraction": float(fraction),
                    "n_atoms": len(calc["structure"]),
                    "windows": [window.output for window in windows],
                    "index": len(outputs),
                }
            )
            outputs.append(None)
        else:
            relax = relax_maker.make(calc["structure"])
            relax.append_name(name)
            jobs.append(relax)
            output = {
                "lattice": calc["lattice"],
                "folder": calc["folder"],
                "energy": relax.output.output.energy,
                "structure": relax.output.structure,
                "is_force_converged": relax.output.is_force_converged,
                "relax_state": relax.output.state,
                "relax_input": relax.output.input,
                "dir_name": relax.output.dir_name,
            }
            if phonon_maker is not None:
                phonon_jobs = _get_phonon_jobs(relax.output.structure, phonon_maker)
                for new_job in phonon_jobs:
                    new_job.append_name(name)
                jobs += phonon_jobs
                for key in ("vibrational_entropy", "imaginary_fraction"):
                    output[key] = phonon_jobs[-1].output[key]
            outputs.append(output)
    if liquids:
        entropy = get_liquid_excess_entropy(
            [liquid["energy"] for liquid in liquids],
            [liquid["fraction"] for liquid in liquids],
            [liquid["n_atoms"] for liquid in liquids],
            [liquid["windows"] for liquid in liquids],
            [float(weight) / 2 for weight in weights],
            n_equilibration_frames,
            liquid_supercell**3,
        )
        jobs.append(entropy)
        for number, liquid in enumerate(liquids):
            outputs[liquid["index"]] = entropy.output[number]
    return Response(replace=Flow(jobs, output=outputs))


def _get_phonon_jobs(structure: Structure, phonon_maker: BasePhononMaker) -> list:
    """
    Get the jobs of the vibrational entropy of one relaxed solid SQS.

    These are the jobs of the phonon maker up to the forces of the displaced
    supercells, followed by get_vibrational_entropy.
    """
    jobs = []
    if phonon_maker.bulk_relax_maker is not None:
        jobs.append(phonon_maker.bulk_relax_maker.make(structure))
        structure = jobs[-1].output.structure
    supercell = get_supercell_size(
        structure,
        phonon_maker.min_length,
        phonon_maker.max_length,
        phonon_maker.prefer_90_degrees,
        phonon_maker.allow_orthorhombic,
        **phonon_maker.get_supercell_size_kwargs,
    )
    displacements = generate_phonon_displacements(
        structure,
        supercell.output,
        phonon_maker.displacement,
        phonon_maker.sym_reduce,
        phonon_maker.symprec,
        phonon_maker.use_symmetrized_structure,
        phonon_maker.kpath_scheme,
        phonon_maker.code,
    )
    forces = run_phonon_displacements(
        displacements.output,
        structure,
        supercell.output,
        phonon_maker.phonon_displacement_maker,
        socket=phonon_maker.socket,
    )
    entropy = get_vibrational_entropy(
        structure, supercell.output, forces.output["forces"], phonon_maker
    )
    return [*jobs, supercell, displacements, forces, entropy]


@job
def get_vibrational_entropy(
    structure: Structure,
    supercell_matrix: list[list[float]],
    forces: list,
    phonon_maker: BasePhononMaker,
    temperature: float = 3000,
) -> dict[str, float]:
    """
    Get the harmonic vibrational entropy of a relaxed SQS cell.

    The force constants come from the forces of the displaced supercells. The
    entropy at temperature is phonopy's sum over a q-point mesh of density 50.
    It leaves out the three acoustic modes at Gamma, as PhononBSDOSDoc does.
    It is converted from J/(K mol) per primitive cell to k_B per SQS cell.
    sqs2tdb uses it as the high temperature limit of the vibrational entropy.
    The imaginary fraction is the part of the frequencies on the mesh below
    -0.05 THz.

    Parameters
    ----------
    structure : Structure
        Relaxed SQS used for the displacements.
    supercell_matrix : list of list of float
        Supercell matrix of the displacements.
    forces : list
        Forces of the displaced supercells.
    phonon_maker : BasePhononMaker
        Phonon maker that set up the displacements.
    temperature : float
        Temperature of the entropy in K.

    Returns
    -------
    dict
        The vibrational_entropy and imaginary_fraction of SqsCalculation.
    """
    phonon = _generate_phonon_object(
        structure,
        supercell_matrix,
        phonon_maker.displacement,
        phonon_maker.sym_reduce,
        phonon_maker.symprec,
        phonon_maker.use_symmetrized_structure,
        phonon_maker.kpath_scheme,
        phonon_maker.code,
    )
    phonon.forces = np.array(forces)
    phonon.produce_force_constants()
    phonon.run_mesh(50.0)
    phonon.run_thermal_properties(
        temperatures=[temperature], exclude_gamma_acoustic=True
    )
    entropy = phonon.get_thermal_properties_dict()["entropy"][0]
    frequencies = phonon.mesh.frequencies
    return {
        "vibrational_entropy": float(
            entropy / R / len(phonon.primitive) * len(structure)
        ),
        "imaginary_fraction": float((frequencies < -0.05).mean()),
    }


@job
def get_liquid_energy(
    md_output: Any,
    lattice: str,
    folder: str,
    n_equilibration_frames: int,
    n_cells: int,
) -> dict[str, Any]:
    """
    Get the mean potential energy and the mean squared displacement of a liquid MD.

    The energy is divided by n_cells, the number of SQS cells in the MD cell. Its
    standard error comes from the mean energies of five equal blocks of frames.
    The displacement between two frames is the minimum image of the change in
    fractional coordinates, converted with the lattice of the later frame. The
    displacement of the centre of mass is removed.

    Parameters
    ----------
    md_output : Any
        Task document of the MD, with the energy and structure of each frame.
    lattice : str
        ATAT lattice name.
    folder : str
        Name of the ATAT folder of the structure.
    n_equilibration_frames : int
        Number of frames at the start that are discarded.
    n_cells : int
        Number of SQS cells in the MD cell.

    Returns
    -------
    dict
        The fields of SqsCalculation.
    """
    steps = md_output.output.ionic_steps[n_equilibration_frames:]
    energies = np.array([step.energy for step in steps]) / n_cells
    blocks = [block.mean() for block in np.array_split(energies, 5)]
    structures = [step.structure for step in steps]
    displacement = np.zeros((len(structures[0]), 3))
    for previous, current in pairwise(structures):
        delta = current.frac_coords - previous.frac_coords
        displacement += (delta - np.round(delta)) @ current.lattice.matrix
    masses = np.array([site.specie.atomic_mass for site in structures[0]])
    displacement -= masses @ displacement / masses.sum()
    return {
        "lattice": lattice,
        "folder": folder,
        "energy": float(energies.mean()),
        "energy_standard_error": float(np.std(blocks, ddof=1) / np.sqrt(5)),
        "mean_squared_displacement": float(np.mean(np.sum(displacement**2, axis=1))),
        "dir_name": md_output.dir_name,
    }


def _get_block_mean(values: Sequence[float]) -> tuple[float, float]:
    """Get the mean and its standard error from five equal blocks of values."""
    blocks = [block.mean() for block in np.array_split(np.asarray(values), 5)]
    return float(np.mean(values)), float(np.std(blocks, ddof=1) / np.sqrt(5))


@job
def get_liquid_excess_entropy(
    energies: list[dict[str, Any]],
    fractions: list[float],
    n_atoms: list[int],
    windows: list[list[dict[str, Any]]],
    weights: list[float],
    n_equilibration_frames: int,
    n_cells: int,
) -> list[dict[str, Any]]:
    """
    Get the excess entropy of each liquid SQS from thermodynamic integration.

    Each window is an MD run at one lambda on the energy
    (1 - lambda) E(all atoms as the first element) + lambda E(true elements). Its
    dudl is the difference of the two energies at regular intervals. The first
    n_equilibration_frames values are discarded. The weighted sum of the means
    over lambda is the free energy of changing the first element into the SQS,
    without the change of the masses and without the ideal mixing entropy. The
    masses change it by an amount that is linear in the fraction, which drops
    out below.

    For an SQS with the fraction x of the second element, per atom:

    - excess free energy = free energy of the SQS - x times that of the pure
      second element
    - mixing energy = energy - (1 - x) and x times the energies of the pure
      first and second elements, from the liquid MD
    - excess entropy = (mixing energy - excess free energy) / temperature

    The runs are at zero pressure, so the energies are enthalpies and the free
    energies are Gibbs energies. The standard errors come from five blocks of
    each run and are added in quadrature.

    Parameters
    ----------
    energies : list of dict
        Output of get_liquid_energy for each liquid SQS.
    fractions : list of float
        Fraction of the second element in each liquid SQS.
    n_atoms : list of int
        Number of atoms of each liquid SQS cell.
    windows : list of list of dict
        Outputs of the MD runs of each liquid SQS, one per lambda, with lam,
        temperature and dudl. Empty for the pure first element.
    weights : list of float
        Integration weight of each lambda. They add up to 1.
    n_equilibration_frames : int
        Number of values of dudl at the start of each run that are discarded.
    n_cells : int
        Number of SQS cells in the MD cell.

    Returns
    -------
    list of dict
        The fields of SqsCalculation for each liquid SQS, in the order of
        energies. excess_entropy is in k_B per SQS cell.
    """
    k_b = physical_constants["Boltzmann constant in eV/K"][0]
    pure = {}
    for fraction in (0, 1):
        found = [i for i, x in enumerate(fractions) if abs(x - fraction) < 1e-8]
        if len(found) != 1:
            raise ValueError(
                "The thermodynamic integration needs one liquid SQS of each pure "
                "element."
            )
        pure[fraction] = found[0]
    temperatures = {window["temperature"] for runs in windows for window in runs}
    if len(temperatures) != 1:
        raise ValueError(f"The MD runs have the temperatures {temperatures}.")
    temperature = temperatures.pop()

    # free energy of changing the first element into each SQS, per atom
    free_energies, free_energy_errors, derivatives = [], [], []
    for runs, n_sites in zip(windows, n_atoms, strict=True):
        if not runs:
            free_energies.append(0.0)
            free_energy_errors.append(0.0)
            derivatives.append(None)
            continue
        if len(runs) != len(weights):
            raise ValueError("Each liquid SQS needs one MD run per lambda.")
        ordered = sorted(runs, key=lambda window: window["lam"])
        means, errors = zip(
            *(
                _get_block_mean(
                    np.array(window["dudl"][n_equilibration_frames:]) / n_cells
                )
                for window in ordered
            ),
            strict=True,
        )
        free_energies.append(float(np.dot(weights, means)) / n_sites)
        free_energy_errors.append(
            float(np.sqrt(np.dot(np.square(weights), np.square(errors)))) / n_sites
        )
        derivatives.append(
            {
                "alchemical_lambdas": [window["lam"] for window in ordered],
                "alchemical_derivatives": list(means),
                "alchemical_derivative_standard_errors": list(errors),
            }
        )

    per_atom = [
        energy["energy"] / n for energy, n in zip(energies, n_atoms, strict=True)
    ]
    per_atom_errors = [
        (energy.get("energy_standard_error") or 0) / n
        for energy, n in zip(energies, n_atoms, strict=True)
    ]
    outputs = []
    for i, (energy, x, n_sites) in enumerate(
        zip(energies, fractions, n_atoms, strict=True)
    ):
        a, b = pure[0], pure[1]
        mixing_energy = per_atom[i] - (1 - x) * per_atom[a] - x * per_atom[b]
        excess = free_energies[i] - x * free_energies[b]
        is_pure = i in (a, b)
        excess_error = (
            0.0
            if is_pure
            else float(np.hypot(free_energy_errors[i], x * free_energy_errors[b]))
        )
        entropy_error = (
            0.0
            if is_pure
            else float(
                np.sqrt(
                    excess_error**2
                    + per_atom_errors[i] ** 2
                    + ((1 - x) * per_atom_errors[a]) ** 2
                    + (x * per_atom_errors[b]) ** 2
                )
            )
            / (k_b * temperature)
        )
        outputs.append(
            {
                **energy,
                "excess_entropy": 0.0
                if is_pure
                else (mixing_energy - excess) / (k_b * temperature) * n_sites,
                "excess_entropy_standard_error": entropy_error * n_sites,
                "excess_free_energy": 0.0 if is_pure else excess * n_sites,
                "excess_free_energy_standard_error": excess_error * n_sites,
                "mixing_energy": 0.0 if is_pure else mixing_energy * n_sites,
                "free_energy_temperature": temperature,
                **(derivatives[i] or {}),
            }
        )
    return outputs


@job(output_schema=CalphadDoc)
def fit_tdb(
    elements: Sequence[str],
    level: int,
    terms: dict[str, list[str]],
    calculations: list[dict[str, Any]],
    max_imaginary_fraction: float = 0.03,
    short_range_order: bool = False,
) -> CalphadDoc:
    """
    Fit the CALPHAD models with sqs2tdb and write the TDB file.

    The ATAT folders of all lattices are copied again into the folder of this
    job, since the ordered lattices link to the end members of other lattices.
    The energy and the vibrational entropy of each SQS are written to its
    folder. For a liquid SQS with an excess_entropy from thermodynamic
    integration, that entropy is written in the same way, so the mixing terms of
    the liquid get a term linear in T. Then sqs2tdb -fit is run for each
    lattice, and sqs2tdb -tdb -oc joins the fits into one TDB file. A warning is
    given for each solid whose relaxation did not converge or has a
    relaxation_strain above 0.1.

    The vibrational entropy of a lattice is only used if every SQS that the
    lattice reads, also through links, has one. All SQS of the lattice must
    also have an imaginary_fraction of at most max_imaginary_fraction. Otherwise
    a warning is given and the lattice is fitted to the energy only.

    With short_range_order, sqs2tdb -fit -sro adds its low-order CVM approximation
    of the short range order to the mixing terms. It does so for the lattices
    with a coordination number in the ATAT database, which are FCC_A1, BCC_A2,
    HCP_A3 and DIAMOND_A4.

    Parameters
    ----------
    elements : Sequence[str]
        The two elements.
    level : int
        Level of the ATAT SQS database.
    terms : dict
        Lines of the sqs2tdb terms.in file for each lattice to fit.
    calculations : list of dict
        Output of run_sqs_calculations.
    max_imaginary_fraction : float
        Largest imaginary_fraction of an SQS for which the vibrational entropy
        of its lattice is used.
    short_range_order : bool
        Whether to add the short range order approximation of sqs2tdb.

    Returns
    -------
    CalphadDoc
        The energies, the fit logs and the TDB file.
    """
    lattices = list(terms)
    _copy_sqs(elements, lattices, level)
    by_folder = {(calc["lattice"], calc["folder"]): calc for calc in calculations}
    for wait in Path().glob("*/*/wait"):
        key = (wait.parent.parent.name, wait.parent.name)
        if key not in by_folder:
            raise ValueError(f"No energy for {'/'.join(key)}.")
        (wait.parent / "energy").write_text(f"{by_folder[key]['energy']}\n")
        # a solid has a vibrational entropy, a liquid an excess entropy of mixing
        entropy = by_folder[key].get("vibrational_entropy")
        if entropy is None:
            entropy = by_folder[key].get("excess_entropy")
        if entropy is not None:
            (wait.parent / "svib_ht").write_text(f"{entropy}\n")
    # a link points into its own lattice folder or into another lattice folder
    for link in Path().glob("*/*/link"):
        target = link.read_text().strip()
        if not (Path(link.parent.parent, target).is_dir() or Path(target).is_dir()):
            raise ValueError(f"{link.parent} links to {target}, which does not exist.")
    unstable = {
        calc["lattice"]
        for calc in calculations
        if (calc.get("imaginary_fraction") or 0) > max_imaginary_fraction
    }
    for lattice in sorted(_remove_vibrational_entropy(lattices, unstable)):
        warnings.warn(
            f"The vibrational entropy of {lattice} is not used, since one of its "
            "SQS has none or has an imaginary_fraction above "
            f"{max_imaginary_fraction}.",
            stacklevel=1,
        )
    for calc in calculations:
        if "structure" in calc:
            initial = Mcsqs.structure_from_str(
                Path(calc["lattice"], calc["folder"], "str.out").read_text()
            )
            calc["relaxation_strain"] = _get_relaxation_strain(
                initial, calc["structure"]
            )
            name = f"{calc['lattice']}/{calc['folder']}"
            relax = dict(calc.get("relax_input") or {})
            settings = ", ".join(
                f"{key}={relax.get(key)}"
                for key in (
                    "optimizer_kwargs",
                    "relax_kwargs",
                    "steps",
                    "relax_cell",
                    "relax_shape",
                )
            )
            # the state also covers the stress of a cell relaxation
            if (
                calc.get("relax_state") == "failed"
                or calc.get("is_force_converged") is False
            ):
                warnings.warn(
                    f"The relaxation of {name} ({settings}) did not converge within "
                    "its steps.",
                    stacklevel=1,
                )
            if calc["relaxation_strain"] > 0.1:
                warnings.warn(
                    f"The relaxation of {name} ({settings}) changed the cell shape "
                    f"by a relaxation_strain of {calc['relaxation_strain']:.3f}, above "
                    "0.1. It is dimensionless and leaves out the change of volume, as "
                    "in ATAT checkrelax.",
                    stacklevel=1,
                )

    cmd = shlex.split(SETTINGS.SQS2TDB_CMD)
    fit_logs = {}
    for lattice in lattices:
        Path(lattice, "terms.in").write_text("\n".join(terms[lattice]) + "\n")
        fit_logs[lattice] = subprocess.run(
            [*cmd, "-fit", *(["-sro"] if short_range_order else [])],
            cwd=lattice,
            check=True,
            capture_output=True,
            text=True,
        ).stdout
    subprocess.run([*cmd, "-tdb", "-oc"], check=True)
    tdb = next(Path().glob("*.tdb")).read_text()
    # the ordered lattices use the energy of each element's stable lattice, which
    # sqs2tdb leaves undefined if that lattice is not fitted
    if re.search(r"298\.15\s+;", tdb):
        raise ValueError(
            "The TDB file has an empty parameter. A Redlich-Kister level in terms "
            "needs more compositions, so use a higher SQS level."
        )
    if undefined := sorted(set(re.findall(r"ABIN_\w+", tdb))):
        raise ValueError(
            f"The TDB file uses {', '.join(undefined)}, which is not defined. Add "
            "the stable lattice of each element to the lattices."
        )

    return CalphadDoc(
        elements=list(elements),
        lattices=lattices,
        level=level,
        terms=terms,
        calculations=[SqsCalculation(**calc) for calc in calculations],
        fit_logs=fit_logs,
        tdb=tdb,
    )
