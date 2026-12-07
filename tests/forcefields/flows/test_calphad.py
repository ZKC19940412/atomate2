"""Tests for the force field CALPHAD workflow with ASE's EMT potential on Cu-Ni."""

import re
import shutil

import numpy as np
import pytest
from ase.build import bulk
from ase.calculators import emt
from jobflow import run_locally

from atomate2.forcefields.flows.calphad import AlchemicalCalculator, CalphadMaker

EMT = {"@module": "ase.calculators.emt", "@callable": "EMT"}


@pytest.mark.skipif(shutil.which("sqs2tdb") is None, reason="ATAT is not installed")
def test_calphad_maker_emt(clean_dir):
    lattices = ["FCC_A1", "LIQUID"]
    maker = CalphadMaker.from_force_field_name(
        EMT,
        melt_temperature=2500,
        liquid_temperature=2000,
        lattices=lattices,
        level=1,
        terms={lattice: ["1,0", "2,0"] for lattice in lattices},
        n_equilibration_frames=50,
        liquid_supercell=1,
    )
    # short runs: 2 ps melt, 3 ps liquid MD with the first 1 ps left out
    maker.liquid_melt_maker.n_steps = 1000
    maker.liquid_md_maker.n_steps = 1500
    for md_maker in (maker.liquid_melt_maker, maker.liquid_md_maker):
        md_maker.mb_velocity_seed = 1234
    # 10 A supercells give the same EMT entropies as 20 A to 1e-4 k_B/atom
    maker.phonon_maker.min_length = 10.0

    flow = maker.make(["Cu", "Ni"])
    responses = run_locally(flow, create_folders=True, ensure_success=True)
    doc = responses[flow.output.uuid][1].output
    assert len(doc.calculations) == 6

    solids = [calc for calc in doc.calculations if calc.lattice != "LIQUID"]
    assert all(calc.is_force_converged for calc in solids)
    assert max(calc.relaxation_strain for calc in solids) < 0.1
    assert all(calc.imaginary_fraction == 0 for calc in solids)
    # EMT vibrational entropy in k_B/atom of the end members and the SQS
    entropy = [calc.vibrational_entropy / len(calc.structure) for calc in solids]
    assert entropy == pytest.approx([10.543, 9.748, 10.131], abs=1e-3)
    liquid = [calc for calc in doc.calculations if calc.lattice == "LIQUID"]
    # a crystal stays well below 1 A^2, the melt diffuses much further
    assert min(calc.mean_squared_displacement for calc in liquid) > 1
    assert all(calc.energy_standard_error > 0 for calc in liquid)
    # the 32-atom liquid at 2000 K is about 0.54 eV/atom above the relaxed solid
    solid = {calc.folder: calc.energy / len(calc.structure) for calc in solids}
    for calc in liquid:
        assert calc.energy / 32 - solid[calc.folder] == pytest.approx(0.54, abs=0.05)

    line = next(line for line in doc.tdb.splitlines() if "L(FCC_A1,CU,NI;0)" in line)
    # EMT mixing energy of the relaxed 32-atom SQS, 0.0212 eV/atom, and its
    # excess vibrational entropy, -0.015 k_B/atom
    enthalpy, entropy_term = re.fullmatch(
        r"([-+][\d.]+)([-+][\d.]+)\*T", line.split()[3]
    ).groups()
    assert float(enthalpy) == pytest.approx(8169.4, abs=1)
    assert float(entropy_term) == pytest.approx(0.503, abs=0.01)


def test_calphad_maker_needs_liquid_makers():
    with pytest.raises(ValueError, match="LIQUID needs"):
        CalphadMaker().make(["Cu", "Ni"])


def test_alchemical_calculator():
    """The energy, forces and stress mix the two labellings linearly."""
    atoms = bulk("Ag", cubic=True) * (2, 2, 2)
    atoms.symbols[::3] = "Cu"
    atoms.rattle(0.1, seed=3)
    reference = atoms.copy()
    reference.symbols[:] = "Ag"
    results = []
    for labelling in (reference, atoms):
        state = labelling.copy()
        state.calc = emt.EMT()
        results.append(
            (state.get_potential_energy(), state.get_forces(), state.get_stress())
        )
    for lam in (0.0, 0.3, 1.0):
        mixed = atoms.copy()
        mixed.calc = AlchemicalCalculator(emt.EMT(), "Ag", lam)
        for value, state_0, state_1 in zip(
            (mixed.get_potential_energy(), mixed.get_forces(), mixed.get_stress()),
            *results,
            strict=True,
        ):
            assert np.allclose(value, (1 - lam) * state_0 + lam * state_1, atol=1e-10)
        assert mixed.calc.dudl == pytest.approx(results[1][0] - results[0][0])
        assert mixed.calc.history == [mixed.calc.dudl]
        assert list(mixed.symbols) == list(atoms.symbols)

    # no difference for the pure reference element
    reference.calc = AlchemicalCalculator(emt.EMT(), "Ag", 0.5)
    reference.get_potential_energy()
    assert reference.calc.dudl == 0


@pytest.mark.skipif(shutil.which("sqs2tdb") is None, reason="ATAT is not installed")
def test_calphad_maker_emt_thermodynamic_integration(clean_dir):
    lattices = ["FCC_A1", "LIQUID"]
    maker = CalphadMaker.from_force_field_name(
        EMT,
        melt_temperature=2500,
        liquid_temperature=2000,
        thermodynamic_integration=True,
        n_lambda=2,
        lattices=lattices,
        level=1,
        terms={lattice: ["1,0", "2,0"] for lattice in lattices},
        n_equilibration_frames=10,
        liquid_supercell=1,
        phonon_maker=None,
    )
    assert maker.liquid_alchemy_maker.temperature == 2000
    # short runs: 0.6 ps each
    for md_maker in (
        maker.liquid_melt_maker,
        maker.liquid_md_maker,
        maker.liquid_alchemy_maker,
    ):
        md_maker.n_steps = 300
        md_maker.mb_velocity_seed = 1234

    flow = maker.make(["Cu", "Ni"])
    responses = run_locally(flow, create_folders=True, ensure_success=True)
    doc = responses[flow.output.uuid][1].output
    liquid = {
        calc.folder: calc for calc in doc.calculations if calc.lattice == "LIQUID"
    }
    assert len(liquid) == 3
    pure_cu, pure_ni = liquid["sqs_lev=0_a_Cu=1"], liquid["sqs_lev=0_a_Ni=1"]
    mixed = liquid["sqs_lev=1_a_Cu=0.5,a_Ni=0.5"]
    # the first element is the reference, so pure Cu needs no MD at any lambda
    assert pure_cu.alchemical_derivatives is None
    for calc in (pure_ni, mixed):
        assert calc.alchemical_lambdas == pytest.approx(
            [0.5 - 0.5 / np.sqrt(3), 0.5 + 0.5 / np.sqrt(3)]
        )
        assert len(calc.alchemical_derivatives) == 2
    assert pure_cu.excess_entropy == 0
    assert pure_ni.excess_entropy == 0
    assert all(calc.free_energy_temperature == 2000 for calc in liquid.values())
    # entropy = (mixing energy - excess free energy) / T, in k_B per SQS cell
    k_b = 8.617333262e-5
    assert mixed.excess_entropy == pytest.approx(
        (mixed.mixing_energy - mixed.excess_free_energy) / (k_b * 2000)
    )
    assert mixed.excess_free_energy_standard_error > 0

    # the liquid mixing term has a part linear in T, the solid has none
    line = next(line for line in doc.tdb.splitlines() if "L(LIQUID,CU,NI;0)" in line)
    assert re.fullmatch(r"[-+][\d.]+[-+][\d.]+\*T", line.split()[3])
    line = next(line for line in doc.tdb.splitlines() if "L(FCC_A1,CU,NI;0)" in line)
    assert "*T" not in line


def test_thermodynamic_integration_needs_temperatures():
    with pytest.raises(ValueError, match="thermodynamic_integration needs"):
        CalphadMaker.from_force_field_name(EMT, thermodynamic_integration=True)
