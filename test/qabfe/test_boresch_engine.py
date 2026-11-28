"""Engine tests for Q6 [boresch_restraints]: scaling, NVE conservation, MPI parity."""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pytest

from QligFEP.analyze_fhe import read_fhe

from .conftest import (
    TOPO_DIR,
    parse_boresch_log,
    parse_energy_summaries,
    read_en_records,
    run_qdyn,
)

# Anchors on benzene-water.top: water residue 570 (1717,1718,1719) -> benzene (1,2,3).
# Initial geometry: r=3.760 A, thA=53.813 deg, thB=91.326 deg, phA=87.437, phB=-67.531, phC=74.534.
# Target values below are intentionally offset so the Boresch restraint energy is ~9 kcal/mol at step 0.
SOLVENT_BORESCH_ATOMS = "1717 1718 1719 1 2 3"
SOLVENT_BORESCH_PARAMS = "4.26 60.0 95.0 80.0 -60.0 70.0  50.0 100.0 100.0 100.0 100.0 100.0"

BENZENE_2STATE_IDENTITY_FEP = """[FEP]
states 2
[atoms]
1 1
2 2
3 3
4 4
5 5
6 6
7 7
8 8
9 9
10 10
11 11
12 12
"""


def _write_boresch_solvent_case(
    workdir: Path,
    *,
    lam2: float = 0.0,
    ipsi: int = 0,
    lambda_restr: float = 1.0,
    steps: int = 4,
    stepsize: float = 0.0001,
) -> Path:
    workdir.mkdir(parents=True, exist_ok=True)
    shutil.copy(TOPO_DIR / "benzene-water.top", workdir / "test.top")
    (workdir / "test.fep").write_text(BENZENE_2STATE_IDENTITY_FEP)
    (workdir / "test.inp").write_text(
        f"""[MD]
steps                     {steps}
stepsize                  {stepsize}
temperature               1.0
initial_temperature       1.0
random_seed               1
bath_coupling             10.0
constrain_solvent         on
constrain_hydrogens       on
constraint_algorithm      lincs settle
lrf                       on

[cut-offs]
solute_solute             10
solute_solvent            10
solvent_solvent           10
q_atom                    99
lrf                       99

[sphere]
shell_radius              18
shell_force               10

[intervals]
non_bond                  2
output                    1
energy                    1

[files]
topology                  test.top
fep                       test.fep
final                     test.re
energy                    test.en

[lambdas]
{1.0 - lam2:.6f} {lam2:.6f}

[boresch_restraints]
{SOLVENT_BORESCH_ATOMS}  {SOLVENT_BORESCH_PARAMS}  {ipsi} {lambda_restr:.6f}
"""
    )
    return workdir


def test_boresch_energy_lambda_scaling_and_log(tmp_path: Path, qdyn_bin: Path):
    """Test 1: linear scaling with lambda_restr (ipsi=0) and EQ(2)%lambda (ipsi=2) + .boresch log."""
    # Part A: ipsi = 0, vary lambda_restr in (0.0, 0.5, 1.0)
    lambdas = (0.0, 0.5, 1.0)
    pot0: dict[float, float] = {}
    restr0: dict[float, float] = {}
    eq_restr: dict[float, float] = {}

    for lam_r in lambdas:
        d = _write_boresch_solvent_case(tmp_path / f"ipsi0_{lam_r}", lam2=0.0, ipsi=0, lambda_restr=lam_r)
        log = run_qdyn(d, mpi=False)
        summaries = parse_energy_summaries(log)
        step0 = summaries[0]
        assert step0["step"] == 0
        pot0[lam_r] = step0["potential"]
        restr0[lam_r] = step0["restraint_total"]

        en = read_en_records(d / "test.en", nstates=2)
        eq_restr[lam_r] = float(en["restraint"][0, 0])

        _, bdata = parse_boresch_log(d / "test.en.boresch")
        assert bdata.shape[0] >= 3

    delta_full = pot0[1.0] - pot0[0.0]
    assert delta_full > 5.0
    assert (pot0[0.5] - pot0[0.0]) == pytest.approx(0.5 * delta_full, abs=0.02)
    assert (restr0[0.5] - restr0[0.0]) == pytest.approx(0.5 * (restr0[1.0] - restr0[0.0]), abs=0.02)
    # If ipsi=0 populates EQ(:)%restraint, verify full-precision linear scaling too.
    if eq_restr[1.0] > 1.0:
        assert eq_restr[0.0] == pytest.approx(0.0, abs=1e-12)
        assert eq_restr[0.5] == pytest.approx(0.5 * eq_restr[1.0], rel=1e-4, abs=1e-4)

    # Part B: ipsi = 2, lambda_restr = 1.0, vary EQ(2)%lambda in (0.0, 0.5, 1.0)
    pot2: dict[float, float] = {}
    restr2: dict[float, float] = {}
    for lam2 in lambdas:
        d = _write_boresch_solvent_case(tmp_path / f"ipsi2_{lam2}", lam2=lam2, ipsi=2, lambda_restr=1.0)
        log = run_qdyn(d, mpi=False)
        step0 = parse_energy_summaries(log)[0]
        assert step0["step"] == 0
        pot2[lam2] = step0["potential"]
        restr2[lam2] = step0["restraint_total"]

        en = read_en_records(d / "test.en", nstates=2)
        assert float(en["restraint"][0, 0]) == pytest.approx(0.0, abs=1e-12)
        assert float(en["restraint"][0, 1]) > 5.0

        _, bdata = parse_boresch_log(d / "test.en.boresch")
        assert bdata.shape[0] >= 3

    delta_full_2 = pot2[1.0] - pot2[0.0]
    assert delta_full_2 == pytest.approx(delta_full, abs=0.02)
    assert (pot2[0.5] - pot2[0.0]) == pytest.approx(0.5 * delta_full_2, abs=0.02)
    assert (restr2[0.5] - restr2[0.0]) == pytest.approx(0.5 * (restr2[1.0] - restr2[0.0]), abs=0.02)


def test_boresch_10ps_nve_energy_conservation(tmp_path: Path, qdyn_bin: Path):
    """Test 2: 10 ps NVE on benzene-vacuum with [boresch_restraints] at equilibrium -> drift < 1e-4 kcal/mol/ps."""
    shutil.copy(TOPO_DIR / "benzene-vacuum.top", tmp_path / "test.top")
    # Use equilibrium Boresch coordinates for atoms 1..6 (the 6 ring carbons: r=2.7655 A,
    # thA=59.98 deg, thB=59.98 deg, phA=0.0 deg, phB=179.95 deg, phC=0.10 deg) so the
    # dihedral does not sit on the antipodal +/-180 deg discontinuity, with 0.1 fs step
    # for clean unconstrained C-H symplectic NVE energy conservation over 10 ps.
    (tmp_path / "test.inp").write_text(
        """[MD]
steps                     100000
stepsize                  0.1
temperature               300.0
initial_temperature       300.0
random_seed               42
bath_coupling             1.0e20
constrain_solvent         off
constrain_solute          off
constrain_hydrogens       off
lrf                       off

[cut-offs]
solute_solute             99
solute_solvent            99
solvent_solvent           99
q_atom                    99
lrf                       99

[intervals]
non_bond                  10
output                    100
energy                    0
trajectory                0

[files]
topology                  test.top
final                     test.re

[boresch_restraints]
1 2 3 4 5 6  2.7655 59.98 59.98 0.0 179.95 0.10  20.0 50.0 50.0 50.0 50.0 50.0  0 1.0
"""
    )
    log = run_qdyn(tmp_path, mpi=False, timeout=60)
    summaries = [s for s in parse_energy_summaries(log) if s["step"] is not None]
    assert len(summaries) >= 900

    t_ps = np.array([s["step"] * 0.1 / 1000.0 for s in summaries], dtype=float)
    e_total = np.array([s["total"] for s in summaries], dtype=float)
    e_kin = np.array([s["kinetic"] for s in summaries], dtype=float)

    assert np.mean(e_kin) > 5.0
    assert np.any(np.array([s["restraint_total"] for s in summaries]) > 0.0)

    slope, _ = np.polyfit(t_ps, e_total, 1)
    assert abs(slope) < 1e-4, f"NVE energy drift {slope:.3e} kcal/mol/ps exceeds 1e-4"


def test_boresch_serial_vs_mpi_parity(tmp_path: Path, qdyn_bin: Path, qdynp_bin: Path):
    """Test 3: 50 steps with [boresch_restraints] + decouple_only + beutler + [foreign_lambdas] serial vs MPI."""
    fep_text = """[FEP]
states 2
softcore_method beutler
softcore_use_max_potential off
decouple_only on
[atoms]
1 1
2 2
3 3
4 4
5 5
6 6
7 7
8 8
9 9
10 10
11 11
12 12
[atom_types]
C   1059.13 23.67 0 0 748.92 16.74 12.011
H     69.58  4.91 0 0  49.20  3.47  1.008
DUM    0.00  0.00 0 0   0.00  0.00  1.008
[change_atoms]
1 C DUM
2 C DUM
3 C DUM
4 C DUM
5 C DUM
6 C DUM
7 H DUM
8 H DUM
9 H DUM
10 H DUM
11 H DUM
12 H DUM
[change_charges]
1 -0.115 0.0
2 -0.115 0.0
3 -0.115 0.0
4 -0.115 0.0
5 -0.115 0.0
6 -0.115 0.0
7  0.115 0.0
8  0.115 0.0
9  0.115 0.0
10 0.115 0.0
11 0.115 0.0
12 0.115 0.0
[softcore]
1 1 0
2 1 0
3 1 0
4 1 0
5 1 0
6 1 0
7 1 0
8 1 0
9 1 0
10 1 0
11 1 0
12 1 0
"""
    inp_text = f"""[MD]
steps                     50
stepsize                  0.5
temperature               298.0
initial_temperature       298.0
random_seed               123
bath_coupling             10.0
constrain_solvent         on
constrain_hydrogens       on
constraint_algorithm      lincs settle
lrf                       on

[cut-offs]
solute_solute             10
solute_solvent            10
solvent_solvent           10
q_atom                    99
lrf                       99

[sphere]
shell_radius              18
shell_force               10

[intervals]
non_bond                  10
output                    10
energy                    10

[files]
topology                  test.top
fep                       test.fep
final                     test.re
energy                    test.en

[lambdas]
0.5 0.5

[foreign_lambdas]
0.0
0.5
1.0

[boresch_restraints]
{SOLVENT_BORESCH_ATOMS}  {SOLVENT_BORESCH_PARAMS}  2 1.0
"""
    serial_dir = tmp_path / "serial"
    mpi_dir = tmp_path / "mpi"
    for d in (serial_dir, mpi_dir):
        d.mkdir()
        shutil.copy(TOPO_DIR / "benzene-water.top", d / "test.top")
        (d / "test.fep").write_text(fep_text)
        (d / "test.inp").write_text(inp_text)

    serial_log = run_qdyn(serial_dir, mpi=False)
    mpi_log = run_qdyn(mpi_dir, mpi=True, nprocs=2)

    # Check high-precision binary .en totals and restraints
    en_s = read_en_records(serial_dir / "test.en", nstates=2)
    en_m = read_en_records(mpi_dir / "test.en", nstates=2)
    np.testing.assert_allclose(en_m["restraint"], en_s["restraint"], atol=1e-6, rtol=0.0)
    np.testing.assert_allclose(en_m["total"], en_s["total"], atol=1e-6, rtol=0.0)

    # Check stdout summary total energy parity
    sum_s = parse_energy_summaries(serial_log)
    sum_m = parse_energy_summaries(mpi_log)
    assert len(sum_s) == len(sum_m)
    for rs, rm in zip(sum_s, sum_m):
        assert rm["total"] == pytest.approx(rs["total"], abs=1e-6)
        assert rm["restraint_total"] == pytest.approx(rs["restraint_total"], abs=1e-6)

    # Check .boresch sidecar parity
    _, bor_s = parse_boresch_log(serial_dir / "test.en.boresch")
    _, bor_m = parse_boresch_log(mpi_dir / "test.en.boresch")
    np.testing.assert_allclose(bor_m, bor_s, atol=1e-6, rtol=0.0)

    # Check .fhe foreign work parity
    fhe_s = read_fhe(serial_dir / "test.en.fhe")
    fhe_m = read_fhe(mpi_dir / "test.en.fhe")
    np.testing.assert_allclose(fhe_m.values, fhe_s.values, atol=1e-6, rtol=0.0)
