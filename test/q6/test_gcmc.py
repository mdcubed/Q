"""Tests for WP-P4 Stage 4B-1 active-site GCMC water insertion/deletion in Q6."""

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

QPREP = Path(os.environ.get("QPREP", str(Q6_BIN / "qprep")))
if not QPREP.is_file():
    QPREP = Q6_SRC / "qprep"

QDYN = Path(os.environ.get("QDYN", str(Q6_BIN / "qdyn")))
if not QDYN.is_file():
    QDYN = Q6_SRC / "qdyn"

QDYNP = Path(os.environ.get("QDYNP", str(Q6_BIN / "qdynp")))
if not QDYNP.is_file():
    QDYNP = Q6_SRC / "qdynp"


def _require_qprep() -> Path:
    if not QPREP.is_file():
        pytest.skip("qprep binary not built")
    return QPREP


def _require_qdyn() -> Path:
    if not QDYN.is_file():
        pytest.skip("qdyn binary not built")
    return QDYN


def _run_qprep(workdir: Path, script: str) -> str:
    res = subprocess.run(
        [str(_require_qprep())],
        input=script,
        cwd=str(workdir),
        capture_output=True,
        text=True,
        timeout=60,
    )
    out = res.stdout + res.stderr
    assert res.returncode == 0, out[-2000:]
    return out


def _run_qdyn(
    workdir: Path,
    inp_name: str = "test.inp",
    *,
    mpi: bool = False,
    expect_fail: bool = False,
) -> str:
    if mpi:
        if os.environ.get("Q_TEST_MPI", "0") != "1":
            pytest.skip("Q_TEST_MPI=1 not set")
        if not QDYNP.is_file() or shutil.which("mpirun") is None:
            pytest.skip("qdynp or mpirun not available")
        cmd = ["mpirun", "-np", "2", str(QDYNP), inp_name]
    else:
        cmd = [str(_require_qdyn()), inp_name]
    res = subprocess.run(cmd, cwd=str(workdir), capture_output=True, text=True, timeout=180)
    out = res.stdout + res.stderr
    if expect_fail:
        assert res.returncode != 0 or "terminated normally" not in res.stdout
        return out
    assert res.returncode == 0, out[-3000:]
    assert "terminated normally" in res.stdout, out[-3000:]
    return res.stdout


def _write_probe_ff(workdir: Path, *, ideal_gas: bool = False) -> None:
    if ideal_gas:
        p1_q, p2_q = 0.0, 0.0
        o_q, h_q = 0.0, 0.0
        prb_r, prb_eps = 0.0, 0.0
        ow_r, ow_eps = 0.0, 0.0
    else:
        p1_q, p2_q = 0.25, -0.25
        o_q, h_q = -0.834, 0.417
        prb_r, prb_eps = 1.8000, 0.1500
        ow_r, ow_eps = 1.7683, 0.1520

    (workdir / "probe.lib").write_text(
        "{PRB} ! generic diatomic probe\n"
        "[info]\n"
        "SYBYLtype RESIDUE\n"
        "[atoms]\n"
        f"  1  P1  prb  {p1_q:7.4f}\n"
        f"  2  P2  prb  {p2_q:7.4f}\n"
        "[bonds]\n"
        "  P1  P2\n"
        "[charge_groups]\n"
        "  P1 P2\n"
        "*----\n"
        "{HOH} ! TIP3P water\n"
        "[info]\n"
        "solvent 1\n"
        "density 0.0335\n"
        "[atoms]\n"
        f"  1 O  OW {o_q:7.4f}\n"
        f"  2 H1 HW {h_q:7.4f}\n"
        f"  3 H2 HW {h_q:7.4f}\n"
        "[bonds]\n"
        "  O H1\n"
        "  O H2\n"
        "  H1 H2\n"
    )
    (workdir / "probe.prm").write_text(
        "[options]\n"
        "name                           Probe-FF\n"
        "type                           AMBER\n"
        "vdw_rule                       arithmetic\n"
        "scale_14                       0.8333\n"
        "switch_atoms                   on\n"
        "improper_potential             periodic\n"
        "improper_definition            explicit\n"
        "\n"
        "[atom_types]\n"
        f"prb               {prb_r:6.4f}      0.0     {prb_eps:6.4f}     {prb_r:6.4f}    {prb_eps*0.5:6.4f}      12.01\n"
        f"OW                {ow_r:6.4f}      0.0     {ow_eps:6.4f}     {ow_r:6.4f}    {ow_eps*0.5:6.4f}      16.00\n"
        "HW                0.0000      0.0     0.0000     0.0000    0.0000       1.008\n"
        "\n"
        "[bonds]\n"
        "prb  prb   500.0   1.5000\n"
        "HW   OW   1106.0   0.9572\n"
        "HW   HW   1106.0   1.5136\n"
        "\n"
        "[angles]\n"
        "prb  prb  prb  100.0  109.50\n"
        "HW   OW   HW   200.0  104.52\n"
        "OW   HW   HW     0.0   37.74\n"
        "\n"
        "[torsions]\n"
        "prb  prb  prb  prb  0.0  1.0  0.0  1\n"
        "\n"
        "[impropers]\n"
        "prb  prb  prb  prb  0.0  180.0\n"
    )


def _parse_qprep_nwat(out: str) -> int:
    m = re.search(r"solvent atoms\s*:\s*(\d+)", out)
    assert m, f"Could not parse solvent atom count from qprep output:\n{out[-1500:]}"
    nat_solv = int(m.group(1))
    assert nat_solv % 3 == 0 and nat_solv > 0
    return nat_solv // 3


def _build_spherical_system(
    workdir: Path,
    radius: float,
    *,
    ideal_gas: bool = False,
    top_name: str = "sys.top",
) -> int:
    _write_probe_ff(workdir, ideal_gas=ideal_gas)
    (workdir / "solute.pdb").write_text(
        f"ATOM      1  P1  PRB     1    {0.0:8.3f}{0.0:8.3f}{0.0:8.3f}  1.00  0.00\n"
        f"ATOM      2  P2  PRB     1    {1.5:8.3f}{0.0:8.3f}{0.0:8.3f}  1.00  0.00\n"
        "END\n"
    )
    out = _run_qprep(
        workdir,
        "rl probe.lib\n"
        "rprm probe.prm\n"
        "rp solute.pdb\n"
        f"boundary sphere 0 0 0 {radius:.3f}\n"
        f"solvate 0 0 0 {radius:.3f} 1 HOH\n"
        f"mt {top_name}\n"
        f"wt {top_name}\n"
        "q\n",
    )
    return _parse_qprep_nwat(out)


def _build_box_system(
    workdir: Path,
    box_xyz: tuple[float, float, float],
    *,
    top_name: str = "box.top",
) -> int:
    _write_probe_ff(workdir, ideal_gas=False)
    (workdir / "solute.pdb").write_text(
        f"ATOM      1  P1  PRB     1    {0.0:8.3f}{0.0:8.3f}{0.0:8.3f}  1.00  0.00\n"
        f"ATOM      2  P2  PRB     1    {1.5:8.3f}{0.0:8.3f}{0.0:8.3f}  1.00  0.00\n"
        "END\n"
    )
    lx, ly, lz = box_xyz
    out = _run_qprep(
        workdir,
        "rl probe.lib\n"
        "rprm probe.prm\n"
        "rp solute.pdb\n"
        f"boundary box 0 0 0 {lx:.3f} {ly:.3f} {lz:.3f}\n"
        "solvate 1 HOH\n"
        f"mt {top_name}\n"
        f"wt {top_name}\n"
        "q\n",
    )
    return _parse_qprep_nwat(out)


def _parse_total_energies(out: str) -> list[tuple[int, float, float, float]]:
    rows = []
    for m in re.finditer(
        r"Energy summary at step\s+(\d+).*?^SUM\s+([+-]?\d+\.\d+)\s+([+-]?\d+\.\d+)\s+([+-]?\d+\.\d+)",
        out,
        flags=re.MULTILINE | re.DOTALL,
    ):
        rows.append((int(m.group(1)), float(m.group(2)), float(m.group(3)), float(m.group(4))))
    return rows


def _parse_temps(out: str) -> list[float]:
    temps = []
    for m in re.finditer(r"Temperature at step\s+\d+:\s+T_tot=\s*([+-]?\d+\.\d+)", out):
        temps.append(float(m.group(1)))
    return temps


def _parse_gcmc_steps(out: str) -> list[dict[str, int]]:
    rows = []
    for m in re.finditer(
        r"GCMC step\s+(\d+):\s+N_in=\s*(\d+)\s+N_active_ghost=\s*(\d+)\s+"
        r"ins=\s*(\d+)/\s*(\d+)\s+del=\s*(\d+)/\s*(\d+)",
        out,
    ):
        rows.append(
            {
                "step": int(m.group(1)),
                "n_in": int(m.group(2)),
                "n_active_ghost": int(m.group(3)),
                "ins_acc": int(m.group(4)),
                "ins_try": int(m.group(5)),
                "del_acc": int(m.group(6)),
                "del_try": int(m.group(7)),
            }
        )
    return rows


def _parse_gcmc_summary(out: str) -> dict[str, float]:
    m = re.search(
        r"GCMC summary:\s+<N_in>=\s*([+-]?\d+\.\d+)\s+final_active_ghost=\s*(\d+)\s+"
        r"ins=\s*(\d+)/\s*(\d+)\s+del=\s*(\d+)/\s*(\d+)",
        out,
    )
    assert m, f"Missing GCMC summary line in output:\n{out[-2000:]}"
    return {
        "mean_n_in": float(m.group(1)),
        "final_active_ghost": int(m.group(2)),
        "ins_acc": int(m.group(3)),
        "ins_try": int(m.group(4)),
        "del_acc": int(m.group(5)),
        "del_try": int(m.group(6)),
    }


def _write_gcmc_inp(
    workdir: Path,
    *,
    name: str,
    top_name: str,
    steps: int,
    stepsize: float = 1.0,
    thermostat: str = "csvr",
    lrf: str = "off",
    use_pbc: bool = False,
    solvent_block: str = "",
    gcmc_block: str = "",
    restart_file: str | None = None,
    fep_file: str | None = None,
    lambdas: str | None = None,
    final_file: str = "out.re",
    output_interval: int = 5,
    constrain_solvent: str = "on",
) -> None:
    files_lines = [
        f"topology {top_name}",
        f"final {final_file}",
    ]
    if restart_file is not None:
        files_lines.append(f"restart {restart_file}")
    if fep_file is not None:
        files_lines.append(f"fep {fep_file}")

    lambdas_block = f"[lambdas]\n{lambdas}\n" if lambdas is not None else ""
    pbc_block = (
        "[PBC]\n"
        "constant_pressure off\n"
        "put_solvent_back_in_box on\n"
        "put_solute_back_in_box on\n"
        if use_pbc
        else ""
    )
    lrf_cutoff_line = "lrf 10.0\n" if lrf == "on" else ""

    (workdir / name).write_text(
        "[MD]\n"
        f"steps {steps}\n"
        f"stepsize {stepsize}\n"
        "temperature 300.0\n"
        "initial_temperature 300.0\n"
        f"thermostat {thermostat}\n"
        "bath_coupling 50.0\n"
        "random_seed 31415\n"
        f"constrain_solvent {constrain_solvent}\n"
        "constraint_algorithm LINCS SETTLE\n"
        f"lrf {lrf}\n"
        f"{pbc_block}"
        f"{solvent_block}"
        "[cut-offs]\n"
        "solute_solute 9.0\n"
        "solute_solvent 9.0\n"
        "solvent_solvent 9.0\n"
        "q_atom 9.0\n"
        f"{lrf_cutoff_line}"
        "[intervals]\n"
        "non_bond 5\n"
        f"output {output_interval}\n"
        f"{lambdas_block}"
        f"{gcmc_block}"
        "[files]\n"
        + "\n".join(files_lines)
        + "\n"
    )


def test_gcmc_off_invariance(tmp_path: Path) -> None:
    """Omitting [GCMC] or setting gcmc off gives identical trajectory energies."""
    nwat = _build_spherical_system(tmp_path, radius=10.0)
    assert nwat > 5

    _write_gcmc_inp(
        tmp_path,
        name="base.inp",
        top_name="sys.top",
        steps=20,
        final_file="base.re",
        gcmc_block="",
    )
    _write_gcmc_inp(
        tmp_path,
        name="off.inp",
        top_name="sys.top",
        steps=20,
        final_file="off.re",
        gcmc_block=(
            "[GCMC]\n"
            "gcmc off\n"
            "radius 6.0\n"
            "n_ghost 5\n"
        ),
    )

    out_base = _run_qdyn(tmp_path, "base.inp")
    out_off = _run_qdyn(tmp_path, "off.inp")

    assert "GCMC                = on" not in out_off
    assert "GCMC summary:" not in out_off
    e_base = _parse_total_energies(out_base)
    e_off = _parse_total_energies(out_off)
    assert e_base and e_base == e_off
    assert _parse_temps(out_base) == _parse_temps(out_off)


def test_gcmc_invalid_config_fail_fast(tmp_path: Path) -> None:
    """Invalid [GCMC] configuration parameters must fail cleanly."""
    nwat = _build_spherical_system(tmp_path, radius=9.0)
    assert nwat >= 4

    bad_blocks = [
        "[GCMC]\ngcmc on\nn_ghost 2\n",  # missing radius
        "[GCMC]\ngcmc on\nradius 5.0\nn_ghost 0\n",  # n_ghost <= 0
        f"[GCMC]\ngcmc on\nradius 5.0\nn_ghost {nwat + 10}\n",  # n_ghost > nwat
        "[GCMC]\ngcmc on\nradius 5.0\nn_ghost 2\nn_init_active 3\n",  # n_init_active > n_ghost
        "[GCMC]\ngcmc on\nradius 5.0\nn_ghost 2\ncycle_interval 0\n",  # invalid cycle_interval
    ]
    for idx, block in enumerate(bad_blocks):
        inp = f"bad_{idx}.inp"
        _write_gcmc_inp(
            tmp_path,
            name=inp,
            top_name="sys.top",
            steps=2,
            gcmc_block=block,
        )
        _run_qdyn(tmp_path, inp, expect_fail=True)


def test_gcmc_ideal_gas_occupancy_and_zero_dof(tmp_path: Path) -> None:
    """Non-interacting GCMC sphere matches ideal-gas <N> ~= exp(B) and survives N=0 DOFs."""
    nwat = _build_spherical_system(tmp_path, radius=9.5, ideal_gas=True)
    assert nwat >= 12, f"Expected >= 12 waters in R=9.5 sphere, got {nwat}"

    adams_b = 1.4
    expected_n = math.exp(adams_b)  # ~4.055
    _write_gcmc_inp(
        tmp_path,
        name="ideal.inp",
        top_name="sys.top",
        steps=500,
        stepsize=0.002,
        thermostat="csvr",
        solvent_block="[solvent]\npolarization off\nradial_force 0.0\n",
        output_interval=100,
        final_file="ideal.re",
        gcmc_block=(
            "[GCMC]\n"
            "gcmc on\n"
            "center 0.0 0.0 0.0\n"
            "radius 9.5\n"
            f"adams_b {adams_b}\n"
            "trials_per_cycle 10\n"
            "cycle_interval 1\n"
            "gcmc_seed 777\n"
            f"n_ghost {nwat}\n"
            "n_init_active 4\n"
        ),
    )
    out = _run_qdyn(tmp_path, "ideal.inp")
    summary = _parse_gcmc_summary(out)
    assert summary["ins_acc"] > 20
    assert summary["del_acc"] > 20
    assert abs(summary["mean_n_in"] - expected_n) <= 0.85, (
        f"Ideal-gas <N_in>={summary['mean_n_in']:.3f}, expected exp({adams_b})={expected_n:.3f}"
    )

    # Strongly negative Adams B drives active reservoir empty (N_in = 0) repeatedly;
    # verifies dynamic DOF updates and thermostats do not produce NaN.
    _write_gcmc_inp(
        tmp_path,
        name="empty_test.inp",
        top_name="sys.top",
        steps=40,
        stepsize=0.5,
        thermostat="berendsen",
        solvent_block="[solvent]\npolarization off\nradial_force 0.0\n",
        output_interval=10,
        final_file="empty.re",
        gcmc_block=(
            "[GCMC]\n"
            "gcmc on\n"
            "center 0.0 0.0 0.0\n"
            "radius 9.5\n"
            "adams_b -8.0\n"
            "trials_per_cycle 10\n"
            "cycle_interval 2\n"
            "gcmc_seed 888\n"
            f"n_ghost {nwat}\n"
            "n_init_active 3\n"
        ),
    )
    out_empty = _run_qdyn(tmp_path, "empty_test.inp")
    s_empty = _parse_gcmc_summary(out_empty)
    assert s_empty["final_active_ghost"] == 0
    for _, tot, pot, kin in _parse_total_energies(out_empty):
        assert math.isfinite(tot) and math.isfinite(pot) and math.isfinite(kin)


def test_gcmc_condensed_tip3p_thermostats_seed_and_restart(tmp_path: Path) -> None:
    """Condensed TIP3P GCMC runs stably under CSVR/Berendsen, reproduces with seed, and restarts."""
    nwat = _build_box_system(tmp_path, (24.0, 24.0, 24.0), top_name="box.top")
    assert nwat >= 40
    n_ghost = 20
    n_init = 8

    for thermostat in ("csvr", "berendsen"):
        gcmc_block = (
            "[GCMC]\n"
            "gcmc on\n"
            "center 0.0 0.0 0.0\n"
            "radius 6.0\n"
            "adams_b 0.0\n"
            "trials_per_cycle 15\n"
            "cycle_interval 5\n"
            "gcmc_seed 2026\n"
            f"n_ghost {n_ghost}\n"
            f"n_init_active {n_init}\n"
        )
        inp = f"cond_{thermostat}.inp"
        _write_gcmc_inp(
            tmp_path,
            name=inp,
            top_name="box.top",
            steps=40,
            stepsize=1.0,
            thermostat=thermostat,
            lrf="on",
            use_pbc=True,
            output_interval=10,
            final_file=f"cond_{thermostat}.re",
            gcmc_block=gcmc_block,
        )
        out = _run_qdyn(tmp_path, inp)
        steps = _parse_gcmc_steps(out)
        assert len(steps) == 7
        summary = _parse_gcmc_summary(out)
        assert 0 <= summary["final_active_ghost"] <= n_ghost
        for row in steps:
            assert 0 <= row["n_active_ghost"] <= n_ghost
        for _, tot, pot, kin in _parse_total_energies(out):
            assert math.isfinite(tot) and math.isfinite(pot) and math.isfinite(kin)
        for temp in _parse_temps(out):
            assert 50.0 <= temp <= 1500.0

    # Seed reproducibility check (CSVR)
    _write_gcmc_inp(
        tmp_path,
        name="cond_csvr_dup.inp",
        top_name="box.top",
        steps=40,
        stepsize=1.0,
        thermostat="csvr",
        lrf="on",
        use_pbc=True,
        output_interval=10,
        final_file="cond_csvr_dup.re",
        gcmc_block=(
            "[GCMC]\n"
            "gcmc on\n"
            "center 0.0 0.0 0.0\n"
            "radius 6.0\n"
            "adams_b 0.0\n"
            "trials_per_cycle 15\n"
            "cycle_interval 5\n"
            "gcmc_seed 2026\n"
            f"n_ghost {n_ghost}\n"
            f"n_init_active {n_init}\n"
        ),
    )
    out_dup = _run_qdyn(tmp_path, "cond_csvr_dup.inp")
    out_orig = _run_qdyn(tmp_path, "cond_csvr.inp")
    assert _parse_gcmc_steps(out_dup) == _parse_gcmc_steps(out_orig)
    assert _parse_total_energies(out_dup) == _parse_total_energies(out_orig)

    # Restart continuation reads ghost mask and RNG cleanly
    _write_gcmc_inp(
        tmp_path,
        name="cond_restart.inp",
        top_name="box.top",
        steps=20,
        stepsize=1.0,
        thermostat="csvr",
        lrf="on",
        use_pbc=True,
        output_interval=10,
        restart_file="cond_csvr.re",
        final_file="cond_restart.re",
        gcmc_block=(
            "[GCMC]\n"
            "gcmc on\n"
            "center 0.0 0.0 0.0\n"
            "radius 6.0\n"
            "adams_b 0.0\n"
            "trials_per_cycle 15\n"
            "cycle_interval 5\n"
            "gcmc_seed 2026\n"
            f"n_ghost {n_ghost}\n"
            f"n_init_active {n_init}\n"
        ),
    )
    out_re = _run_qdyn(tmp_path, "cond_restart.inp")
    assert len(_parse_gcmc_steps(out_re)) == 3


def test_gcmc_qatom_fep_and_mpi_parity(tmp_path: Path) -> None:
    """Q-atom FEP GCMC runs cleanly and 2-rank MPI qdynp matches serial qdyn."""
    nwat = _build_box_system(tmp_path, (22.0, 22.0, 22.0), top_name="box.top")
    assert nwat >= 30
    (tmp_path / "probe.fep").write_text(
        "[FEP]\n"
        "states 2\n"
        "[PBC]\n"
        "switching_atom 1\n"
        "[atoms]\n"
        "1 1\n"
        "2 2\n"
        "[change_charges]\n"
        "1  0.25 -0.10\n"
        "2 -0.25  0.10\n"
    )

    gcmc_block = (
        "[GCMC]\n"
        "gcmc on\n"
        "center 0.0 0.0 0.0\n"
        "radius 5.5\n"
        "adams_b 0.5\n"
        "trials_per_cycle 12\n"
        "cycle_interval 5\n"
        "gcmc_seed 9001\n"
        "n_ghost 15\n"
        "n_init_active 6\n"
    )
    _write_gcmc_inp(
        tmp_path,
        name="fep_serial.inp",
        top_name="box.top",
        steps=30,
        stepsize=1.0,
        thermostat="csvr",
        lrf="on",
        use_pbc=True,
        output_interval=10,
        fep_file="probe.fep",
        lambdas="0.5 0.5",
        final_file="fep_serial.re",
        gcmc_block=gcmc_block,
    )
    out_serial = _run_qdyn(tmp_path, "fep_serial.inp", mpi=False)
    ser_steps = _parse_gcmc_steps(out_serial)
    ser_sum = _parse_gcmc_summary(out_serial)
    ser_e = _parse_total_energies(out_serial)
    assert len(ser_steps) == 5

    _write_gcmc_inp(
        tmp_path,
        name="fep_mpi.inp",
        top_name="box.top",
        steps=30,
        stepsize=1.0,
        thermostat="csvr",
        lrf="on",
        use_pbc=True,
        output_interval=10,
        fep_file="probe.fep",
        lambdas="0.5 0.5",
        final_file="fep_mpi.re",
        gcmc_block=gcmc_block,
    )
    out_mpi = _run_qdyn(tmp_path, "fep_mpi.inp", mpi=True)
    mpi_steps = _parse_gcmc_steps(out_mpi)
    mpi_sum = _parse_gcmc_summary(out_mpi)
    mpi_e = _parse_total_energies(out_mpi)

    assert mpi_steps == ser_steps
    assert mpi_sum["final_active_ghost"] == ser_sum["final_active_ghost"]
    assert mpi_sum["ins_acc"] == ser_sum["ins_acc"]
    assert mpi_sum["del_acc"] == ser_sum["del_acc"]
    for (_, s_tot, s_pot, s_kin), (_, m_tot, m_pot, m_kin) in zip(ser_e, mpi_e):
        assert abs(m_tot - s_tot) < 1e-2
        assert abs(m_pot - s_pot) < 1e-2
        assert abs(m_kin - s_kin) < 1e-2


def test_gcmc_rust_aliases_and_water_model_adams_b(tmp_path: Path) -> None:
    """Rust [GCMC] key aliases and water_model TIP3P/OPC3 auto Adams B match canonical/explicit values."""
    nwat = _build_box_system(tmp_path, (24.0, 24.0, 24.0), top_name="box.top")
    assert nwat >= 40
    n_ghost = 15
    n_init = 5

    # 1. Alias keys must produce bit-identical GCMC trajectories & energies vs canonical Fortran keys
    _write_gcmc_inp(
        tmp_path,
        name="canon.inp",
        top_name="box.top",
        steps=20,
        stepsize=1.0,
        thermostat="csvr",
        lrf="on",
        use_pbc=True,
        output_interval=10,
        final_file="canon.re",
        gcmc_block=(
            "[GCMC]\n"
            "gcmc on\n"
            "center 0.0 0.0 0.0\n"
            "radius 6.0\n"
            "adams_b -2.5\n"
            "trials_per_cycle 8\n"
            "cycle_interval 5\n"
            "gcmc_seed 4242\n"
            f"n_ghost {n_ghost}\n"
            f"n_init_active {n_init}\n"
        ),
    )
    _write_gcmc_inp(
        tmp_path,
        name="alias.inp",
        top_name="box.top",
        steps=20,
        stepsize=1.0,
        thermostat="csvr",
        lrf="on",
        use_pbc=True,
        output_interval=10,
        final_file="alias.re",
        gcmc_block=(
            "[GCMC]\n"
            "gcmc on\n"
            "center 0.0 0.0 0.0\n"
            "radius 6.0\n"
            "adams_b -2.5\n"
            "moves_per_step 8\n"
            "trial_interval 5\n"
            "seed 4242\n"
            f"n_ghost {n_ghost}\n"
            f"initial_active {n_init}\n"
        ),
    )
    out_canon = _run_qdyn(tmp_path, "canon.inp")
    out_alias = _run_qdyn(tmp_path, "alias.inp")
    assert _parse_gcmc_steps(out_alias) == _parse_gcmc_steps(out_canon)
    assert _parse_total_energies(out_alias) == _parse_total_energies(out_canon)

    # 2. water_model TIP3P / OPC3 auto Adams B matches exact calibrated formula from gcmc.rs
    radius = 6.0
    temp0 = 300.0
    vol = (4.0 / 3.0) * math.pi * (radius ** 3)
    rho0 = 0.0333287
    boltz = 0.001986
    for model, mu_ex in [("TIP3P", -5.85), ("OPC3", -7.08)]:
        expected_b = mu_ex / (boltz * temp0) + math.log(rho0 * vol)
        _write_gcmc_inp(
            tmp_path,
            name=f"auto_{model}.inp",
            top_name="box.top",
            steps=10,
            stepsize=1.0,
            thermostat="csvr",
            lrf="on",
            use_pbc=True,
            output_interval=10,
            final_file=f"auto_{model}.re",
            gcmc_block=(
                "[GCMC]\n"
                "gcmc on\n"
                "center 0.0 0.0 0.0\n"
                f"radius {radius}\n"
                f"water_model {model}\n"
                "moves_per_step 6\n"
                "trial_interval 5\n"
                "seed 1357\n"
                f"n_ghost {n_ghost}\n"
                f"initial_active {n_init}\n"
            ),
        )
        _write_gcmc_inp(
            tmp_path,
            name=f"exp_{model}.inp",
            top_name="box.top",
            steps=10,
            stepsize=1.0,
            thermostat="csvr",
            lrf="on",
            use_pbc=True,
            output_interval=10,
            final_file=f"exp_{model}.re",
            gcmc_block=(
                "[GCMC]\n"
                "gcmc on\n"
                "center 0.0 0.0 0.0\n"
                f"radius {radius}\n"
                f"adams_b {expected_b:.12f}\n"
                "moves_per_step 6\n"
                "trial_interval 5\n"
                "seed 1357\n"
                f"n_ghost {n_ghost}\n"
                f"initial_active {n_init}\n"
            ),
        )
        out_auto = _run_qdyn(tmp_path, f"auto_{model}.inp")
        out_exp = _run_qdyn(tmp_path, f"exp_{model}.inp")
        m_b = re.search(r"GCMC resolved Adams B\s*=\s*([+-]?\d+\.\d+)", out_auto)
        assert m_b is not None, out_auto[-2000:]
        assert float(m_b.group(1)) == pytest.approx(expected_b, abs=1e-4)
        assert _parse_gcmc_steps(out_auto) == _parse_gcmc_steps(out_exp)
        assert _parse_total_energies(out_auto) == _parse_total_energies(out_exp)

    # 3. Explicit adams_b overrides water_model
    _write_gcmc_inp(
        tmp_path,
        name="override.inp",
        top_name="box.top",
        steps=10,
        stepsize=1.0,
        thermostat="csvr",
        lrf="on",
        use_pbc=True,
        output_interval=10,
        final_file="override.re",
        gcmc_block=(
            "[GCMC]\n"
            "gcmc on\n"
            "center 0.0 0.0 0.0\n"
            "radius 6.0\n"
            "water_model OPC3\n"
            "adams_b -1.25\n"
            "trials_per_cycle 4\n"
            "cycle_interval 5\n"
            "n_ghost 10\n"
            "n_init_active 3\n"
        ),
    )
    out_ovr = _run_qdyn(tmp_path, "override.inp")
    assert "GCMC resolved Adams B" not in out_ovr
    assert re.search(r"GCMC Adams B\s*=\s*-1\.2500", out_ovr)

    # 4. Invalid water_model fails fast
    _write_gcmc_inp(
        tmp_path,
        name="bad_wmodel.inp",
        top_name="box.top",
        steps=2,
        gcmc_block="[GCMC]\ngcmc on\nradius 5.0\nn_ghost 2\nwater_model BOGUS\n",
    )
    out_bad = _run_qdyn(tmp_path, "bad_wmodel.inp", expect_fail=True)
    assert "unknown water_model" in out_bad


def test_gcmc_cross_engine_single_water_du_parity(tmp_path: Path) -> None:
    """Cross-engine parity: Fortran qdyn vs rustfep single-water GCMC dU agrees < 1e-8 kcal/mol (RUSTFEP_FAST=0)."""
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from _qio import read_en_records

    rustfep_bin = PROJECT_ROOT.parent / "QFEP" / "rustfep" / "target" / "release" / "rustfep"
    if not rustfep_bin.is_file():
        pytest.skip(f"rustfep binary not present at {rustfep_bin}")

    # Build spherical probe+water system with exact binary charges (-0.5/+0.25) and coulomb_constant=324.0
    # so f32 charges in RUSTFEP_FAST=0 match Fortran f64 charges without f32 decimal rounding noise.
    (tmp_path / "probe.lib").write_text(
        "{PRB} ! generic diatomic probe\n"
        "[info]\n"
        "SYBYLtype RESIDUE\n"
        "[atoms]\n"
        "  1  P1  prb   0.2500\n"
        "  2  P2  prb  -0.2500\n"
        "[bonds]\n"
        "  P1  P2\n"
        "[charge_groups]\n"
        "  P1 P2\n"
        "*----\n"
        "{HOH} ! 3-site water with exact binary charges\n"
        "[info]\n"
        "solvent 1\n"
        "density 0.0335\n"
        "[atoms]\n"
        "  1 O  OW -0.5000\n"
        "  2 H1 HW  0.2500\n"
        "  3 H2 HW  0.2500\n"
        "[bonds]\n"
        "  O H1\n"
        "  O H2\n"
        "  H1 H2\n"
    )
    (tmp_path / "probe.prm").write_text(
        "[options]\n"
        "name                           Probe-FF\n"
        "type                           AMBER\n"
        "vdw_rule                       arithmetic\n"
        "scale_14                       0.8333\n"
        "switch_atoms                   on\n"
        "improper_potential             periodic\n"
        "improper_definition            explicit\n"
        "\n"
        "[atom_types]\n"
        "prb               1.8000      0.0     0.1500     1.8000    0.0750      12.01\n"
        "OW                1.7683      0.0     0.1520     1.7683    0.0760      16.00\n"
        "HW                0.0000      0.0     0.0000     0.0000    0.0000       1.008\n"
        "\n"
        "[bonds]\n"
        "prb  prb   500.0   1.5000\n"
        "HW   OW   1106.0   0.9572\n"
        "HW   HW   1106.0   1.5136\n"
        "\n"
        "[angles]\n"
        "prb  prb  prb  100.0  109.50\n"
        "HW   OW   HW   200.0  104.52\n"
        "OW   HW   HW     0.0   37.74\n"
        "\n"
        "[torsions]\n"
        "prb  prb  prb  prb  0.0  1.0  0.0  1\n"
        "\n"
        "[impropers]\n"
        "prb  prb  prb  prb  0.0  180.0\n"
    )
    (tmp_path / "solute.pdb").write_text(
        "ATOM      1  P1  PRB     1       0.000   0.000   0.000  1.00  0.00\n"
        "ATOM      2  P2  PRB     1       1.500   0.000   0.000  1.00  0.00\n"
        "END\n"
    )
    out_q = _run_qprep(
        tmp_path,
        "rl probe.lib\n"
        "rprm probe.prm\n"
        "rp solute.pdb\n"
        "boundary sphere 0 0 0 9.000\n"
        "solvate 0 0 0 9.000 1 HOH\n"
        "mt sys.top\n"
        "wt sys.top\n"
        "q\n",
    )
    nwat = _parse_qprep_nwat(out_q)
    assert nwat >= 4
    # Patch coulomb_constant to 324.0 (sqrt=18.0 exact) so f32 vs f64 charge scaling is exact
    top_txt = (tmp_path / "sys.top").read_text()
    top_txt_exact = re.sub(
        r"(0\.83330\s+)332\.(\d+)",
        r"\g<1>324.0000",
        top_txt,
    )
    (tmp_path / "sys.top").write_text(top_txt_exact)
    (tmp_path / "probe.fep").write_text(
        "[FEP]\n"
        "states 1\n"
        "[atoms]\n"
        "1 1\n"
        "2 2\n"
    )

    def eval_qw(engine: str, init_active: int) -> tuple[float, float]:
        wdir = tmp_path / f"{engine}_act{init_active}"
        wdir.mkdir()
        shutil.copy(tmp_path / "sys.top", wdir / "sys.top")
        shutil.copy(tmp_path / "probe.fep", wdir / "probe.fep")
        (wdir / "test.inp").write_text(
            "[MD]\n"
            "steps 2\n"
            "stepsize 1e-8\n"
            "temperature 300.0\n"
            "initial_temperature 300.0\n"
            "thermostat csvr\n"
            "bath_coupling 50.0\n"
            "random_seed 11\n"
            "constrain_solvent off\n"
            "constraint_algorithm LINCS SETTLE\n"
            "lrf off\n"
            "[cut-offs]\n"
            "solute_solute 9.0\n"
            "solute_solvent 9.0\n"
            "solvent_solvent 9.0\n"
            "q_atom 99.0\n"
            "[solvent]\n"
            "polarization off\n"
            "radial_force 0.0\n"
            "[intervals]\n"
            "non_bond 10\n"
            "output 1\n"
            "energy 1\n"
            "[GCMC]\n"
            "gcmc on\n"
            "center 0.0 0.0 0.0\n"
            "radius 8.0\n"
            "water_model TIP3P\n"
            "moves_per_step 0\n"
            "trial_interval 10\n"
            "n_ghost 1\n"
            f"initial_active {init_active}\n"
            "[files]\n"
            "topology sys.top\n"
            "fep probe.fep\n"
            "energy test.en\n"
            "final final.re\n"
            "[lambdas]\n"
            "1.0\n"
        )
        env = dict(os.environ)
        env["RUSTFEP_FAST"] = "0"
        cmd = [str(_require_qdyn()), "test.inp"] if engine == "q6" else [str(rustfep_bin), "qdyn", "test.inp"]
        res = subprocess.run(cmd, cwd=wdir, env=env, capture_output=True, text=True, timeout=60)
        assert res.returncode == 0, res.stdout + res.stderr
        if engine == "q6":
            assert "terminated normally" in res.stdout, res.stdout
            m_upot = re.search(
                r"FINAL\s+Energy summary.*?^SUM\s+[-\d.]+\s+([-\d.]+)\s+[-\d.]+",
                res.stdout,
                re.MULTILINE | re.DOTALL,
            )
        else:
            assert "GCMC summary:" in res.stdout, res.stdout
            m_upot = re.search(r"^Upot\s+([-\d.]+)", res.stdout, re.MULTILINE)
        assert m_upot is not None, res.stdout
        rec = read_en_records(wdir / "test.en", nstates=1)
        return float(rec["total"][0, 0]), float(m_upot.group(1))

    q_eq1, q_up1 = eval_qw("q6", 1)
    q_eq0, q_up0 = eval_qw("q6", 0)
    r_eq1, r_up1 = eval_qw("rust", 1)
    r_eq0, r_up0 = eval_qw("rust", 0)
    du_q6 = q_eq1 - q_eq0
    du_rust = r_eq1 - r_eq0
    assert abs(du_q6) > 1e-3, f"Expected non-trivial single-water interaction dU, got {du_q6}"
    assert abs(du_q6 - du_rust) < 1e-8, (
        f"Cross-engine GCMC dU mismatch: q6={du_q6:.12f}, rustfep={du_rust:.12f}, diff={abs(du_q6 - du_rust):.3e}"
    )
    du_upot_q6 = q_up1 - q_up0
    du_upot_rust = r_up1 - r_up0
    assert abs(du_upot_q6 - du_upot_rust) < 0.02, (
        f"Cross-engine Upot dU mismatch: q6={du_upot_q6:.6f}, rustfep={du_upot_rust:.6f}"
    )
