"""Engine tests for Q6 [neq_abfe]: 1-step Zwanzig, telescoping, vacuum invariance, MPI parity."""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pytest

from .conftest import (
    TOPO_DIR,
    parse_energy_summaries,
    read_en_records,
    run_qdyn,
)

# Anchors on benzene-water.top: water residue 570 (1717,1718,1719) -> benzene (1,2,3).
# Target values are intentionally offset so the Boresch restraint energy is ~9 kcal/mol at step 0.
SOLVENT_BORESCH_ATOMS = "1717 1718 1719 1 2 3"
SOLVENT_BORESCH_PARAMS = "4.26 60.0 95.0 80.0 -60.0 70.0  50.0 100.0 100.0 100.0 100.0 100.0"


def _benzene_fep_text(*, method: str = "beutler", decouple_only: bool = True) -> str:
    """Build a geometric-rule 12-atom benzene decoupling .fep file."""
    lines = [
        "[FEP]",
        "states 2",
        f"softcore_method {method}",
        "softcore_use_max_potential off",
    ]
    if decouple_only:
        lines.append("decouple_only on")

    lines.append("[atoms]")
    for i in range(1, 13):
        lines.append(f"{i} {i}")

    lines.extend(
        [
            "[atom_types]",
            "C   1059.13 23.67 0 0 748.92 16.74 12.011",
            "H     69.58  4.91 0 0  49.20  3.47  1.008",
            "DUM    0.00  0.00 0 0   0.00  0.00  1.008",
            "[change_atoms]",
        ]
    )
    for i in range(1, 13):
        atype = "C" if i <= 6 else "H"
        lines.append(f"{i} {atype} DUM")

    lines.append("[change_charges]")
    for i in range(1, 13):
        q = -0.115 if i <= 6 else 0.115
        lines.append(f"{i} {q:.4f} 0.0000")

    lines.append("[softcore]")
    for i in range(1, 13):
        lines.append(f"{i} 1 0")

    return "\n".join(lines) + "\n"


def _parse_work_file(path: Path) -> tuple[float, np.ndarray, list[str]]:
    """Parse a Q6 ``[neq_abfe]`` ``.work`` output file.

    Expected format:
      - Header ``# Q_NEQ_ABFE_WORK_V1``
      - Columns ``step u lam_restr lam_elec lam_vdw dW W_total``
      - Summary ``# FINAL_WORK <val>``
    """
    assert path.is_file(), f"Missing NEQ work file: {path}"
    headers: list[str] = []
    rows: list[list[float]] = []
    final_work: float | None = None

    for raw in path.read_text().splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith(("#", "!")):
            headers.append(line)
            if line.startswith("# FINAL_WORK"):
                parts = line.split()
                assert len(parts) >= 3, f"Malformed FINAL_WORK line: {line!r}"
                final_work = float(parts[2])
            continue
        cols = [float(tok) for tok in line.split()]
        assert len(cols) == 7, f"Expected 7 columns (step u lam_restr lam_elec lam_vdw dW W_total), got {len(cols)}: {line!r}"
        rows.append(cols)

    assert any("Q_NEQ_ABFE_WORK_V1" in h for h in headers), f"Missing # Q_NEQ_ABFE_WORK_V1 header in {path}: {headers}"
    assert final_work is not None and np.isfinite(final_work), f"Missing/non-finite # FINAL_WORK in {path}"
    assert rows, f"Work file {path} contains no numeric rows"
    data = np.asarray(rows, dtype=float)
    assert np.isfinite(data).all(), f"Non-finite values in {path}"
    return final_work, data, headers


def _write_solvent_case(
    workdir: Path,
    *,
    method: str = "beutler",
    steps: int = 1,
    stepsize: float = 0.5,
    lam2: float = 0.0,
    temperature: float = 298.0,
    random_seed: int = 123,
    boresch_lambda_restr: float | None = 1.0,
    boresch_ipsi: int = 0,
    neq_block: str | None = None,
) -> Path:
    """Write a benzene-water test directory with optional [boresch_restraints] and [neq_abfe]."""
    workdir.mkdir(parents=True, exist_ok=True)
    shutil.copy(TOPO_DIR / "benzene-water.top", workdir / "test.top")
    (workdir / "test.fep").write_text(_benzene_fep_text(method=method, decouple_only=True))

    boresch_sec = ""
    if boresch_lambda_restr is not None:
        boresch_sec = (
            "\n[boresch_restraints]\n"
            f"{SOLVENT_BORESCH_ATOMS}  {SOLVENT_BORESCH_PARAMS}  {boresch_ipsi} {boresch_lambda_restr:.6f}\n"
        )
    neq_sec = f"\n{neq_block.strip()}\n" if neq_block else ""
    foreign_sec = (
        f"\n[foreign_lambdas]\n{lam2:.6f}\n" if neq_block is None and method in {"beutler", "gapsys"} else ""
    )

    (workdir / "test.inp").write_text(
        f"""[MD]
steps                     {steps}
stepsize                  {stepsize}
temperature               {temperature}
initial_temperature       {temperature}
random_seed               {random_seed}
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
non_bond                  1
output                    1
energy                    {"0" if neq_block is not None else "1"}

[files]
topology                  test.top
fep                       test.fep
final                     test.re
{"energy                    test.en" if neq_block is None else ""}

[lambdas]
{1.0 - lam2:.6f} {lam2:.6f}
{foreign_sec}{boresch_sec}{neq_sec}"""
    )
    return workdir


def _static_endpoint_diff(
    workdir: Path,
    *,
    method: str,
    use_boresch: bool = True,
) -> float:
    """Evaluate exact U(x0, end) - U(x0, start) at frozen step-0 coordinates via float64 .en records."""
    start_dir = _write_solvent_case(
        workdir / "static_start",
        method=method,
        steps=2,
        stepsize=0.0,
        lam2=0.0,
        boresch_lambda_restr=0.0 if use_boresch else None,
        boresch_ipsi=0,
    )
    end_dir = _write_solvent_case(
        workdir / "static_end",
        method=method,
        steps=2,
        stepsize=0.0,
        lam2=1.0,
        boresch_lambda_restr=1.0 if use_boresch else None,
        boresch_ipsi=0,
    )
    out_start = run_qdyn(start_dir, mpi=False)
    out_end = run_qdyn(end_dir, mpi=False)

    en_start = read_en_records(start_dir / "test.en", nstates=2)
    en_end = read_en_records(end_dir / "test.en", nstates=2)
    # EQ(:)%total already includes ipsi=0 Boresch restraint energy in EQ(:)%restraint.
    p_start = parse_energy_summaries(out_start)[0]["potential"]
    p_end = parse_energy_summaries(out_end)[0]["potential"]
    dq = float(en_end["total"][0, 1]) - float(en_start["total"][0, 0])
    assert dq == pytest.approx(p_end - p_start, abs=0.05)
    return dq


def test_neq_exact_one_step_zwanzig_limit(tmp_path: Path, qdyn_bin: Path):
    """Test 1: 1-step [neq_abfe] switch matches static U(x0, end) - U(x0, start) to < 1e-8 kcal/mol."""
    delta_u = _static_endpoint_diff(tmp_path, method="beutler", use_boresch=True)
    assert abs(delta_u) > 1.0

    neq_dir = _write_solvent_case(
        tmp_path / "neq_1step",
        method="beutler",
        steps=1,
        stepsize=0.5,
        lam2=0.0,
        boresch_lambda_restr=1.0,
        boresch_ipsi=0,
        neq_block="""[neq_abfe]
direction                 forward
work_file                 neq.work
work_interval             1
restr_schedule            0.0 1.0 0.0 1.0
elec_schedule             1.0 0.0 0.0 1.0
vdw_schedule              1.0 0.0 0.0 1.0""",
    )
    run_qdyn(neq_dir, mpi=False)

    final_work, data, _ = _parse_work_file(neq_dir / "neq.work")
    assert final_work == pytest.approx(delta_u, abs=1e-8)
    assert data[-1, 6] == pytest.approx(final_work, abs=1e-12)


@pytest.mark.parametrize("method", ["beutler", "gapsys"])
def test_neq_multistep_telescoping_and_antisymmetry(tmp_path: Path, qdyn_bin: Path, method: str):
    """Test 2: 10-step frozen forward & reverse switches telescope to U(end)-U(start) and satisfy W_rev == -W_fwd."""
    delta_u = _static_endpoint_diff(tmp_path / method, method=method, use_boresch=True)
    assert abs(delta_u) > 1.0

    fwd_dir = _write_solvent_case(
        tmp_path / method / "fwd",
        method=method,
        steps=10,
        stepsize=0.0,
        lam2=0.0,
        boresch_lambda_restr=1.0,
        boresch_ipsi=0,
        neq_block="""[neq_abfe]
direction                 forward
work_file                 neq.work
work_interval             1
restr_schedule            0.0 1.0 0.0 1.0
elec_schedule             1.0 0.0 0.0 0.4
vdw_schedule              1.0 0.0 0.4 1.0""",
    )
    rev_dir = _write_solvent_case(
        tmp_path / method / "rev",
        method=method,
        steps=10,
        stepsize=0.0,
        lam2=1.0,
        boresch_lambda_restr=1.0,
        boresch_ipsi=0,
        neq_block="""[neq_abfe]
direction                 reverse
work_file                 neq.work
work_interval             1
restr_schedule            0.0 1.0 0.0 1.0
elec_schedule             1.0 0.0 0.0 0.4
vdw_schedule              1.0 0.0 0.4 1.0""",
    )
    run_qdyn(fwd_dir, mpi=False)
    run_qdyn(rev_dir, mpi=False)

    w_fwd, data_fwd, _ = _parse_work_file(fwd_dir / "neq.work")
    w_rev, data_rev, _ = _parse_work_file(rev_dir / "neq.work")

    assert w_fwd == pytest.approx(delta_u, abs=1e-8)
    assert w_rev == pytest.approx(-w_fwd, abs=1e-8)
    assert float(np.sum(data_fwd[:, 5])) == pytest.approx(w_fwd, abs=1e-8)
    assert float(np.sum(data_rev[:, 5])) == pytest.approx(w_rev, abs=1e-8)

    # Verify piecewise-linear schedule values at u = 0.2, 0.4, 0.7, 1.0 (end-of-step u_next)
    for u_target, exp_r, exp_e, exp_v in (
        (0.2, 0.2, 0.5, 1.0),
        (0.4, 0.4, 0.0, 1.0),
        (0.7, 0.7, 0.0, 0.5),
        (1.0, 1.0, 0.0, 0.0),
    ):
        matches = data_fwd[np.isclose(data_fwd[:, 1], u_target, atol=1e-6)]
        assert len(matches) >= 1, f"Missing u={u_target} row in {fwd_dir / 'neq.work'}"
        row = matches[0]
        assert row[2] == pytest.approx(exp_r, abs=1e-6)
        assert row[3] == pytest.approx(exp_e, abs=1e-6)
        assert row[4] == pytest.approx(exp_v, abs=1e-6)


@pytest.mark.parametrize("method", ["beutler", "gapsys"])
def test_neq_vacuum_decouple_only_invariance(tmp_path: Path, qdyn_bin: Path, method: str):
    """Test 3: 20-step dynamic [neq_abfe] switch on benzene-vacuum with decouple_only yields W == 0."""
    vac_dir = tmp_path / f"vac_{method}"
    vac_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy(TOPO_DIR / "benzene-vacuum.top", vac_dir / "test.top")
    (vac_dir / "test.fep").write_text(_benzene_fep_text(method=method, decouple_only=True))
    (vac_dir / "test.inp").write_text(
        """[MD]
steps                     20
stepsize                  0.5
temperature               298.0
initial_temperature       298.0
random_seed               42
bath_coupling             10.0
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
non_bond                  5
output                    5
energy                    0

[files]
topology                  test.top
fep                       test.fep
final                     test.re

[lambdas]
1.0 0.0

[neq_abfe]
direction                 forward
work_file                 neq.work
work_interval             1
restr_schedule            0.0 0.0 0.0 1.0
elec_schedule             1.0 0.0 0.0 0.4
vdw_schedule              1.0 0.0 0.4 1.0
"""
    )
    run_qdyn(vac_dir, mpi=False)

    final_work, data, _ = _parse_work_file(vac_dir / "neq.work")
    assert final_work == pytest.approx(0.0, abs=1e-9)
    np.testing.assert_allclose(data[:, 5], 0.0, atol=1e-9, rtol=0.0)
    np.testing.assert_allclose(data[:, 6], 0.0, atol=1e-9, rtol=0.0)


@pytest.mark.parametrize("direction", ["forward", "reverse"])
def test_neq_hydration_dynamic_serial_vs_mpi_parity(
    tmp_path: Path,
    qdyn_bin: Path,
    qdynp_bin: Path,
    direction: str,
):
    """Test 4: 20-step dynamic forward/reverse benzene-water switch has serial vs MPI parity (< 1e-6 kcal/mol)."""
    lam2 = 0.0 if direction == "forward" else 1.0
    neq_block = f"""[neq_abfe]
direction                 {direction}
work_file                 neq.work
work_interval             1
restr_schedule            0.0 0.0 0.0 1.0
elec_schedule             1.0 0.0 0.0 0.4
vdw_schedule              1.0 0.0 0.4 1.0"""

    serial_dir = _write_solvent_case(
        tmp_path / f"{direction}_serial",
        method="beutler",
        steps=20,
        stepsize=0.5,
        lam2=lam2,
        temperature=298.0,
        random_seed=123,
        boresch_lambda_restr=None,
        neq_block=neq_block,
    )
    mpi_dir = _write_solvent_case(
        tmp_path / f"{direction}_mpi",
        method="beutler",
        steps=20,
        stepsize=0.5,
        lam2=lam2,
        temperature=298.0,
        random_seed=123,
        boresch_lambda_restr=None,
        neq_block=neq_block,
    )

    run_qdyn(serial_dir, mpi=False)
    run_qdyn(mpi_dir, mpi=True, nprocs=2)

    w_ser, data_ser, _ = _parse_work_file(serial_dir / "neq.work")
    w_mpi, data_mpi, _ = _parse_work_file(mpi_dir / "neq.work")

    assert abs(w_ser) > 0.1
    assert w_mpi == pytest.approx(w_ser, abs=1e-6)
    np.testing.assert_allclose(data_mpi, data_ser, atol=1e-6, rtol=0.0)
