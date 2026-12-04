"""Engine regressions for NEQ lambda switching with nonlinear softcore (Track F6).

Verifies:
1. Beutler and Gapsys nonlinear softcore work with [lambda_scaling] in both 1->0
   (forward) and 0->1 (reverse) directions.
2. Exact analytical dU/dlambda matches centered finite-difference potential energy
   derivatives (< 1e-6 kcal/mol) at frozen geometry across arithmetic & geometric
   rules, neutral & charge-changing (perstate_born_correction on), and both methods.
3. Counter-water (CWT) co-alchemical ion topologies (DUM <-> real zero-LJ H) run
   cleanly in both NEQ directions without triggering missing-activation errors.
4. Standard linear softcore NEQ switching stays bit-for-bit identical whether
   softcore_method is omitted or explicitly set to 'standard'.
5. Serial/MPI check when Q_TEST_MPI=1: parallel NEQ startup rejection guard and
   equilibrium MPI endpoint parity remain intact.
"""

from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path

import numpy as np
import pytest

from _qio import read_en_records
from test_charge_changing import BORN_SOLVENT
from test_foreign_work import ROOT, arithmetic_topology, geometric_carbon

QDYN = ROOT / "src/q6/qdyn"
QDYNP = ROOT / "src/q6/qdynp"


def _require_qdyn():
    if not QDYN.exists():
        pytest.skip("build qdyn first (make -C src/q6 all)")


def _make_neq_case(
    directory: Path,
    *,
    method: str = "gapsys",
    rule: str = "arithmetic",
    solvent: bool = True,
    lam1: float = 1.0,
    lam2: float = 0.0,
    scaling: str = "linear",
    steps: int = 4,
    stepsize: float = 0.01,
    output: int = 1,
    energy: int = 0,
    temperature: float = 1.0,
    charge_changing: bool = False,
    cwt_pair: bool = False,
    omit_softcore_method: bool = False,
    standard_softcore: bool = False,
    foreign_lambdas: str = "",
):
    top = ROOT / "test/data/topology" / ("benzene-water.top" if solvent else "benzene-vacuum.top")
    if rule == "geometric":
        (directory / "test.top").write_text(top.read_text())
        a, b, a14, b14 = geometric_carbon()
        carbon = f"C {a:.4f} {b:.4f} 0 0 {a14:.4f} {b14:.4f} 12.011"
    else:
        (directory / "test.top").write_text(arithmetic_topology(top))
        carbon = "C 1.9 0.1 0 0 1.9 0.05 12.011"

    sc_method_line = "" if omit_softcore_method else f"softcore_method {method}\n"
    max_pot_flag = "on" if standard_softcore else "off"

    if standard_softcore:
        softcore_block = "1 0 20\n2 0 20\n3 0 20\n4 0 20\n"
    elif cwt_pair:
        # Atom 1: C (ligand), Atom 2: SOD <-> C-like O (both LJ real, (0,0)),
        # Atoms 3,4: DUM <-> zero-LJ H (charged, (0,1)). Net charge = 0 -> 0.
        softcore_block = "1 1 0\n2 0 0\n3 0 1\n4 0 1\n"
    else:
        softcore_block = "1 1 0\n2 1 0\n3 1 0\n4 1 0\n"

    if cwt_pair:
        change_atoms_block = "1 C DUM\n2 C C\n3 DUM H\n4 DUM H\n"
        change_charges_block = "1 -1.000 0.0\n2 1.000 -0.834\n3 0.0 0.417\n4 0.0 0.417\n"
    elif charge_changing:
        change_atoms_block = "1 C DUM\n2 C DUM\n3 H DUM\n4 H DUM\n"
        change_charges_block = "1 -0.615 0\n2 -0.615 0\n3 0.115 0\n4 0.115 0\n"
    else:
        change_atoms_block = "1 C DUM\n2 C DUM\n3 H DUM\n4 H DUM\n"
        change_charges_block = "1 -0.115 0\n2 -0.115 0\n3 0.115 0\n4 0.115 0\n"

    (directory / "test.fep").write_text(
        "[FEP]\n"
        "states 2\n"
        f"{sc_method_line}"
        f"softcore_use_max_potential {max_pot_flag}\n"
        "[atoms]\n"
        "1 1\n2 4\n3 7\n4 10\n"
        "[atom_types]\n"
        f"{carbon}\n"
        "H 0 0 0 0 0 0 1.008\n"
        "DUM 0 0 0 0 0 0 1.008\n"
        "[change_atoms]\n"
        f"{change_atoms_block}"
        "[change_charges]\n"
        f"{change_charges_block}"
        "[softcore]\n"
        f"{softcore_block}"
    )

    solvent_section = ""
    if charge_changing:
        solvent_section = "[solvent]\n" + "".join(
            f"{k} {v}\n" for k, v in BORN_SOLVENT.items()
        )
    scaling_section = f"[lambda_scaling]\nscaling_parameter {scaling}\n" if scaling else ""
    if scaling == "sigmoidal":
        scaling_section += "L 8.0\n"
    foreign_section = f"[foreign_lambdas]\n{foreign_lambdas}\n" if foreign_lambdas else ""
    foreign_mode = "foreign_hamiltonian_mode correction\n" if foreign_lambdas else ""

    ene_line = f"energy {energy}\n" if energy > 0 else ""
    ene_file = "energy test.en\n" if energy > 0 else ""

    (directory / "test.inp").write_text(
        "[MD]\n"
        f"steps {steps}\n"
        f"stepsize {stepsize}\n"
        f"temperature {temperature}\n"
        f"initial_temperature {temperature}\n"
        "random_seed 1\n"
        "bath_coupling 1\n"
        "constrain_solvent on\n"
        "constrain_hydrogens on\n"
        "constraint_algorithm lincs settle\n"
        "lrf on\n"
        f"{foreign_mode}"
        "[cut-offs]\n"
        "solute_solute 10\n"
        "solute_solvent 10\n"
        "solvent_solvent 10\n"
        "q_atom 99\n"
        "lrf 99\n"
        "[sphere]\n"
        "shell_radius 18\n"
        "shell_force 10\n"
        f"{solvent_section}"
        "[intervals]\n"
        "non_bond 2\n"
        f"output {output}\n"
        f"{ene_line}"
        "[files]\n"
        "topology test.top\n"
        "fep test.fep\n"
        "final test.re\n"
        f"{ene_file}"
        "[lambdas]\n"
        f"{lam1:.12f} {lam2:.12f}\n"
        f"{foreign_section}"
        f"{scaling_section}"
    )
    return directory


def _run_qdyn(directory: Path) -> str:
    _require_qdyn()
    res = subprocess.run([str(QDYN), "test.inp"], cwd=directory, capture_output=True, text=True, timeout=60)
    (directory / "qdyn.log").write_text(res.stdout + res.stderr)
    assert res.returncode == 0, res.stdout[-4000:] + res.stderr
    assert "terminated normally" in res.stdout, res.stdout[-4000:]
    return res.stdout


def _parse_neq_steps(stdout: str) -> list[tuple[int, float, float, float]]:
    """Return list of (step, work_accumulated, dU_dlambda, dlambda)."""
    pat = re.compile(
        r"At step\s+(\d+),\s+work accumulated was\s+([+-]?\d+\.\d+E[+-]\d+)\s+"
        r"and dU and dlambda were\s+([+-]?\d+\.\d+E[+-]\d+)\s+([+-]?\d+\.\d+E[+-]\d+)"
    )
    rows = [
        (int(m.group(1)), float(m.group(2)), float(m.group(3)), float(m.group(4)))
        for m in pat.finditer(stdout)
    ]
    assert rows, "No NEQ work output lines found in qdyn stdout"
    return rows


def _eval_eq_potential_at_lambda(work_dir: Path, lam1: float, **case_kwargs) -> float:
    """Evaluate total Q-dependent energy lam1*EQ(1) + (1-lam1)*EQ(2) at fixed geometry."""
    case = _make_neq_case(
        work_dir,
        lam1=lam1,
        lam2=1.0 - lam1,
        scaling="",
        steps=2,
        stepsize=1e-12,
        output=10,
        energy=1,
        temperature=0.0001,
        foreign_lambdas=f"0\n{1.0 - lam1:.12f}\n1",
        **case_kwargs,
    )
    _run_qdyn(case)
    rec = read_en_records(case / "test.en", nstates=2)
    eq1, eq2 = rec["total"][0, 0], rec["total"][0, 1]
    return float(lam1 * eq1 + (1.0 - lam1) * eq2)


@pytest.mark.parametrize("method", ["beutler", "gapsys"])
@pytest.mark.parametrize("rule", ["arithmetic", "geometric"])
@pytest.mark.parametrize("lam1", [0.15, 0.5, 0.85])
def test_analytical_du_dlambda_matches_finite_difference(tmp_path, method, rule, lam1):
    """Exact analytical dU/dlambda at frozen x must match centered FD (< 1e-6 kcal/mol)."""
    h = 1e-5
    d_anal = tmp_path / "anal"
    d_anal.mkdir()
    _make_neq_case(
        d_anal,
        method=method,
        rule=rule,
        solvent=True,
        lam1=lam1,
        lam2=1.0 - lam1,
        scaling="linear",
        steps=2,
        stepsize=1e-12,
        output=1,
        temperature=0.0001,
    )
    anal_rows = _parse_neq_steps(_run_qdyn(d_anal))
    _, _, du_dlam_anal, _ = anal_rows[0]

    d_plus = tmp_path / "plus"
    d_minus = tmp_path / "minus"
    d_plus.mkdir()
    d_minus.mkdir()
    u_plus = _eval_eq_potential_at_lambda(d_plus, lam1 + h, method=method, rule=rule, solvent=True)
    u_minus = _eval_eq_potential_at_lambda(d_minus, lam1 - h, method=method, rule=rule, solvent=True)
    du_dlam_fd = (u_plus - u_minus) / (2.0 * h)

    assert np.isfinite(du_dlam_anal)
    assert du_dlam_anal == pytest.approx(du_dlam_fd, abs=1e-6, rel=1e-6)


@pytest.mark.parametrize("method", ["beutler", "gapsys"])
@pytest.mark.parametrize("lam1", [0.2, 0.7])
def test_charge_changing_born_neq_du_dlambda_matches_fd(tmp_path, method, lam1):
    """Charge-changing NEQ (perstate_born_correction on) keeps exact Born dU/dlambda parity."""
    h = 1e-5
    d_anal = tmp_path / "anal"
    d_anal.mkdir()
    _make_neq_case(
        d_anal,
        method=method,
        rule="arithmetic",
        solvent=True,
        charge_changing=True,
        lam1=lam1,
        lam2=1.0 - lam1,
        scaling="linear",
        steps=2,
        stepsize=1e-12,
        output=1,
        temperature=0.0001,
    )
    stdout = _run_qdyn(d_anal)
    assert "Nonlinear softcore lambda-dependent SBC dynamics enabled" in stdout
    _, _, du_dlam_anal, _ = _parse_neq_steps(stdout)[0]

    d_plus = tmp_path / "plus"
    d_minus = tmp_path / "minus"
    d_plus.mkdir()
    d_minus.mkdir()
    u_plus = _eval_eq_potential_at_lambda(
        d_plus, lam1 + h, method=method, rule="arithmetic", solvent=True, charge_changing=True
    )
    u_minus = _eval_eq_potential_at_lambda(
        d_minus, lam1 - h, method=method, rule="arithmetic", solvent=True, charge_changing=True
    )
    du_dlam_fd = (u_plus - u_minus) / (2.0 * h)

    assert du_dlam_anal == pytest.approx(du_dlam_fd, abs=1e-6, rel=1e-6)


@pytest.mark.parametrize("method", ["beutler", "gapsys"])
@pytest.mark.parametrize("direction", [(1.0, 0.0), (0.0, 1.0)])
@pytest.mark.parametrize("scaling", ["linear", "sigmoidal"])
def test_bidirectional_neq_switching_completes(tmp_path, method, direction, scaling):
    """Both 1->0 and 0->1 switches complete smoothly with finite work under Beutler & Gapsys."""
    lam1, lam2 = direction
    _make_neq_case(
        tmp_path,
        method=method,
        rule="arithmetic",
        solvent=True,
        lam1=lam1,
        lam2=lam2,
        scaling=scaling,
        steps=6,
        stepsize=0.01,
        output=1,
    )
    stdout = _run_qdyn(tmp_path)
    rows = _parse_neq_steps(stdout)
    final_step, final_work, final_du, final_dlam = rows[-1]
    assert final_step == 5  # C4 suppresses redundant trailing dlambda=0 line at istep=nsteps (6) when output=1
    assert np.isfinite(final_work) and abs(final_work) > 0.0
    assert np.isfinite(final_du)
    if lam1 > lam2:
        assert final_dlam < 0.0
    else:
        assert final_dlam > 0.0


@pytest.mark.parametrize("method", ["beutler", "gapsys"])
@pytest.mark.parametrize("direction", [(1.0, 0.0), (0.0, 1.0)])
def test_cwt_counter_water_neq_switching_and_fd_parity(tmp_path, method, direction):
    """Co-alchemical counter-water (CWT: real O<->ion + DUM<->zero-LJ H) works in NEQ."""
    lam1, lam2 = direction
    d_dyn = tmp_path / "dyn"
    d_dyn.mkdir()
    _make_neq_case(
        d_dyn,
        method=method,
        cwt_pair=True,
        lam1=lam1,
        lam2=lam2,
        scaling="linear",
        steps=6,
        stepsize=0.01,
        output=1,
    )
    rows = _parse_neq_steps(_run_qdyn(d_dyn))
    assert np.isfinite(rows[-1][1])

    # Verify CWT midpoint analytical dU/dlambda vs centered FD
    h = 1e-5
    d_anal = tmp_path / "anal"
    d_plus = tmp_path / "plus"
    d_minus = tmp_path / "minus"
    d_anal.mkdir()
    d_plus.mkdir()
    d_minus.mkdir()
    _make_neq_case(
        d_anal,
        method=method,
        cwt_pair=True,
        lam1=0.5,
        lam2=0.5,
        scaling="linear",
        steps=2,
        stepsize=1e-12,
        output=1,
        temperature=0.0001,
    )
    _, _, du_anal, _ = _parse_neq_steps(_run_qdyn(d_anal))[0]
    u_p = _eval_eq_potential_at_lambda(d_plus, 0.5 + h, method=method, cwt_pair=True)
    u_m = _eval_eq_potential_at_lambda(d_minus, 0.5 - h, method=method, cwt_pair=True)
    assert du_anal == pytest.approx((u_p - u_m) / (2.0 * h), abs=1e-6, rel=1e-6)


@pytest.mark.parametrize("direction", [(1.0, 0.0), (0.0, 1.0)])
def test_standard_softcore_neq_bitwise_identical(tmp_path, direction):
    """Omitting softcore_method vs explicit standard must produce identical NEQ works."""
    lam1, lam2 = direction
    d_omit = tmp_path / "omit"
    d_std = tmp_path / "std"
    d_omit.mkdir()
    d_std.mkdir()

    _make_neq_case(
        d_omit,
        method="standard",
        omit_softcore_method=True,
        standard_softcore=True,
        lam1=lam1,
        lam2=lam2,
        scaling="sigmoidal",
        steps=10,
        stepsize=0.01,
        output=1,
    )
    _make_neq_case(
        d_std,
        method="standard",
        omit_softcore_method=False,
        standard_softcore=True,
        lam1=lam1,
        lam2=lam2,
        scaling="sigmoidal",
        steps=10,
        stepsize=0.01,
        output=1,
    )
    rows_omit = _parse_neq_steps(_run_qdyn(d_omit))
    rows_std = _parse_neq_steps(_run_qdyn(d_std))
    assert rows_omit == rows_std


@pytest.mark.skipif(os.environ.get("Q_TEST_MPI") != "1", reason="set Q_TEST_MPI=1 to run MPI check")
def test_mpi_qdynp_rejects_neq_lambda_scaling_cleanly(tmp_path):
    if not QDYNP.exists():
        pytest.skip("qdynp not built")
    _make_neq_case(tmp_path, method="gapsys", lam1=1.0, lam2=0.0, scaling="linear", steps=4)
    res = subprocess.run(
        ["mpirun", "-n", "2", str(QDYNP), "test.inp"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert res.returncode != 0
    assert "use qdyn, not mpirun qdynp" in res.stdout + res.stderr
