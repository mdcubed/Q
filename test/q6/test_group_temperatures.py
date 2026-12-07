"""Tests for [MD] group_temperatures constrained-DOF equipartition diagnostic."""

from __future__ import annotations

import math
import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[2]
Q6_SRC = PROJECT_ROOT / "src" / "q6"
Q6_BIN = Q6_SRC / "bin" / "q6"
TOPO_DIR = PROJECT_ROOT / "test" / "data" / "topology"

QDYN = Path(os.environ.get("QDYN", str(Q6_BIN / "qdyn")))
if not QDYN.is_file():
    QDYN = Q6_SRC / "qdyn"
QDYNP = Path(os.environ.get("QDYNP", str(Q6_BIN / "qdynp")))
if not QDYNP.is_file():
    QDYNP = Q6_SRC / "qdynp"


def _require_qdyn() -> Path:
    if not QDYN.is_file():
        pytest.skip("qdyn binary not built")
    return QDYN


def _write_benzene_water_setup(
    workdir: Path,
    *,
    steps: int,
    stepsize: float,
    hmr_mass: float,
    hmr_qatoms: bool,
    group_temperatures: str | None,
    output: int = 250,
    seed: int = 101,
) -> None:
    shutil.copy(TOPO_DIR / "benzene-water.top", workdir / "test.top")
    (workdir / "test.fep").write_text(
        "[FEP]\nstates 2\n[atoms]\n" + "\n".join(f"{i} {i}" for i in range(1, 13)) + "\n"
    )
    gt_line = f"group_temperatures {group_temperatures}\n" if group_temperatures is not None else ""
    (workdir / "test.inp").write_text(
        "[MD]\n"
        f"steps {steps}\n"
        f"stepsize {stepsize}\n"
        "temperature 300.0\n"
        "initial_temperature 300.0\n"
        "thermostat csvr\n"
        "bath_coupling 100.0\n"
        "separate_scaling on\n"
        f"random_seed {seed}\n"
        "constrain_hydrogens on\n"
        "constrain_solvent on\n"
        "constraint_algorithm LINCS SETTLE\n"
        f"hmr_mass {hmr_mass}\n"
        f"hmr_qatoms {'on' if hmr_qatoms else 'off'}\n"
        f"{gt_line}"
        "lrf on\n"
        "[cut-offs]\n"
        "solute_solute 10.0\n"
        "solute_solvent 10.0\n"
        "solvent_solvent 10.0\n"
        "q_atom 99.0\n"
        "lrf 99.0\n"
        "[sphere]\n"
        "shell_radius 18.0\n"
        "shell_force 10.0\n"
        "[intervals]\n"
        "non_bond 25\n"
        f"output {output}\n"
        "[files]\n"
        "topology test.top\n"
        "fep test.fep\n"
        "final test.re\n"
        "[lambdas]\n"
        "1.0 0.0\n"
    )


def _run_qdyn(workdir: Path, *, mpi: bool = False, expect_fail: bool = False) -> str:
    if mpi:
        if not QDYNP.is_file() or shutil.which("mpirun") is None:
            pytest.skip("qdynp or mpirun not available")
        cmd = ["mpirun", "-np", "2", str(QDYNP), "test.inp"]
    else:
        cmd = [str(_require_qdyn()), "test.inp"]
    res = subprocess.run(cmd, cwd=workdir, capture_output=True, text=True, timeout=180)
    out = res.stdout + res.stderr
    if expect_fail:
        assert res.returncode != 0 or "terminated normally" not in res.stdout
        return out
    assert res.returncode == 0, out[-3000:]
    assert "terminated normally" in res.stdout, out[-3000:]
    return out


def _parse_group_line(line: str) -> dict[str, float]:
    vals = {}
    for key in ("Q-H", "Q-heavy", "solute-H", "solute-heavy", "solvent"):
        m = re.search(rf"{re.escape(key)}=([^\s]+)", line)
        assert m, f"Missing {key} in line: {line}"
        tok = m.group(1)
        vals[key] = math.nan if tok == "N/A" else float(tok)
    return vals


def test_group_temperatures_default_off_and_invalid_rejected(tmp_path: Path):
    """Default off emits zero group lines; invalid token fails fast."""
    d_def = tmp_path / "default"
    d_off = tmp_path / "off"
    d_bad = tmp_path / "bad"
    for d in (d_def, d_off, d_bad):
        d.mkdir()

    _write_benzene_water_setup(
        d_def, steps=10, stepsize=2.0, hmr_mass=0.0, hmr_qatoms=False, group_temperatures=None, output=5
    )
    _write_benzene_water_setup(
        d_off, steps=10, stepsize=2.0, hmr_mass=0.0, hmr_qatoms=False, group_temperatures="off", output=5
    )
    _write_benzene_water_setup(
        d_bad, steps=10, stepsize=2.0, hmr_mass=0.0, hmr_qatoms=False, group_temperatures="maybe", output=5
    )

    out_def = _run_qdyn(d_def)
    out_off = _run_qdyn(d_off)
    assert "Group temperatures" not in out_def
    assert "Group DOFs" not in out_def
    assert "Mean group temperatures" not in out_def
    assert "Group temperatures" not in out_off

    out_bad = _run_qdyn(d_bad, expect_fail=True)
    assert "group_temperatures must be on or off" in out_bad


def test_group_temperatures_constrained_dof_conservation(tmp_path: Path):
    """Exact constrained Gram-matrix DOFs sum to Ndegfree on benzene-water and ala-wat."""
    # Benzene-in-water (all 12 solute atoms are Q-atoms; 6 constrained C-H bonds => 30 total solute DOFs)
    for idx, (hmr_mass, hmr_qatoms) in enumerate([(0.0, False), (2.5, False), (3.024, True)]):
        d = tmp_path / f"benz_{idx}"
        d.mkdir()
        _write_benzene_water_setup(
            d, steps=10, stepsize=2.0, hmr_mass=hmr_mass, hmr_qatoms=hmr_qatoms, group_temperatures="on", output=10
        )
        out = _run_qdyn(d)
        dof_lines = [l for l in out.splitlines() if l.strip().startswith("Group DOFs:")]
        assert len(dof_lines) == 1
        dofs = _parse_group_line(dof_lines[0])
        assert dofs["Q-H"] + dofs["Q-heavy"] == pytest.approx(30.0, abs=0.02)
        assert dofs["solute-H"] == pytest.approx(0.0, abs=1e-6)
        assert dofs["solute-heavy"] == pytest.approx(0.0, abs=1e-6)
        assert dofs["Q-H"] > 0.0 and dofs["Q-heavy"] > 0.0 and dofs["solvent"] > 0.0
        mean_line = next(l for l in out.splitlines() if l.strip().startswith("Mean group temperatures (K):"))
        assert "solute-H=N/A" in mean_line and "solute-heavy=N/A" in mean_line
        assert "NaN" not in out

    # Alanine-in-water (no Q-atoms: solute-H and solute-heavy are populated)
    d_ala = tmp_path / "ala"
    d_ala.mkdir()
    shutil.copy(TOPO_DIR / "ala_wat.top", d_ala / "test.top")
    (d_ala / "test.inp").write_text(
        "[MD]\n"
        "steps 10\n"
        "stepsize 2.0\n"
        "temperature 300.0\n"
        "initial_temperature 300.0\n"
        "thermostat csvr\n"
        "bath_coupling 100.0\n"
        "constrain_hydrogens off\n"
        "constrain_solvent on\n"
        "constraint_algorithm LINCS SETTLE\n"
        "group_temperatures on\n"
        "lrf on\n"
        "[cut-offs]\n"
        "solute_solute 10.0\n"
        "solute_solvent 10.0\n"
        "solvent_solvent 10.0\n"
        "q_atom 99.0\n"
        "lrf 99.0\n"
        "[sphere]\n"
        "shell_radius 12.0\n"
        "shell_force 10.0\n"
        "[intervals]\n"
        "non_bond 10\n"
        "output 10\n"
        "[files]\n"
        "topology test.top\n"
        "final test.re\n"
    )
    out_ala = _run_qdyn(d_ala)
    dof_line = next(l for l in out_ala.splitlines() if l.strip().startswith("Group DOFs:"))
    dofs_ala = _parse_group_line(dof_line)
    assert dofs_ala["Q-H"] == pytest.approx(0.0, abs=1e-6)
    assert dofs_ala["Q-heavy"] == pytest.approx(0.0, abs=1e-6)
    assert dofs_ala["solute-H"] > 0.0
    assert dofs_ala["solute-heavy"] > 0.0
    assert dofs_ala["solvent"] > 0.0


@pytest.mark.parametrize(
    "stepsize,steps,hmr_mass,hmr_qatoms",
    [
        (2.0, 25000, 0.0, False),
        (3.0, 16667, 2.5, False),
        (3.0, 16667, 2.5, True),
        (4.0, 12500, 3.024, True),
    ],
)
def test_group_temperatures_benzene_water_equipartition(
    tmp_path: Path, stepsize: float, steps: int, hmr_mass: float, hmr_qatoms: bool
):
    """50 ps benzene-water equipartition across Q-H, Q-heavy, and solvent at 2fs/3fs/4fs."""
    _write_benzene_water_setup(
        tmp_path,
        steps=steps,
        stepsize=stepsize,
        hmr_mass=hmr_mass,
        hmr_qatoms=hmr_qatoms,
        group_temperatures="on",
        output=50,
    )
    out = _run_qdyn(tmp_path)
    mean_lines = [l for l in out.splitlines() if l.strip().startswith("Mean group temperatures (K):")]
    assert len(mean_lines) == 1
    # Average over post-burn-in blocks (step >= 2000) to match equilibrated sampling.
    gt_lines = [l for l in out.splitlines() if l.strip().startswith("Group temperatures (K):")]
    burn_blocks = 2000 // 50
    assert len(gt_lines) > burn_blocks
    samples = [_parse_group_line(l) for l in gt_lines[burn_blocks:]]
    for key, tol in [("Q-H", 25.0), ("Q-heavy", 25.0), ("solvent", 10.0)]:
        mean_val = sum(s[key] for s in samples) / len(samples)
        assert abs(mean_val - 300.0) < tol, f"{key}={mean_val:.2f} K"


@pytest.mark.skipif(os.environ.get("Q_TEST_MPI") != "1", reason="set Q_TEST_MPI=1 to run MPI checks")
def test_group_temperatures_mpi_broadcast_parity(tmp_path: Path):
    """2-rank qdynp broadcasts group_temperatures and matches serial output."""
    d_ser = tmp_path / "ser"
    d_mpi = tmp_path / "mpi"
    d_ser.mkdir()
    d_mpi.mkdir()

    for d in (d_ser, d_mpi):
        _write_benzene_water_setup(
            d, steps=20, stepsize=3.0, hmr_mass=2.5, hmr_qatoms=True, group_temperatures="on", output=10
        )

    out_ser = _run_qdyn(d_ser, mpi=False)
    out_mpi = _run_qdyn(d_mpi, mpi=True)

    ser_dof = next(l for l in out_ser.splitlines() if l.strip().startswith("Group DOFs:"))
    mpi_dof = next(l for l in out_mpi.splitlines() if l.strip().startswith("Group DOFs:"))
    assert _parse_group_line(ser_dof) == _parse_group_line(mpi_dof)

    ser_mean = next(l for l in out_ser.splitlines() if l.strip().startswith("Mean group temperatures (K):"))
    mpi_mean = next(l for l in out_mpi.splitlines() if l.strip().startswith("Mean group temperatures (K):"))
    for k in ("Q-H", "Q-heavy", "solvent"):
        assert _parse_group_line(mpi_mean)[k] == pytest.approx(_parse_group_line(ser_mean)[k], abs=0.5)
