"""WP-09e tests for [MD] LINCS parameters, failure diagnostics, tolerance guard, and HMR mass floor."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _qio import read_en_records

PROJECT_ROOT = Path(__file__).resolve().parents[2]
Q6_SRC = PROJECT_ROOT / "src" / "q6"
QDYN = Path(os.environ.get("QDYN", str(Q6_SRC / "qdyn")))
QDYNP = Path(os.environ.get("QDYNP", str(Q6_SRC / "qdynp")))
QPREP = Path(os.environ.get("QPREP", str(Q6_SRC / "qprep")))

AMBER_LIB = PROJECT_ROOT / "src" / "QligFEP" / "FF" / "AMBER14sb.lib"
T4L_WATER_INP = (
    PROJECT_ROOT
    / "tutorials"
    / "soluble"
    / "qligfep"
    / "precomputed"
    / "4_fep"
    / "1.water"
    / "FEP_benzene_toluene"
    / "inputfiles"
)

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        not (QDYN.is_file() and QPREP.is_file()),
        reason="qdyn and qprep must be compiled in src/q6",
    ),
]


def _build_t4l_water_leg(workdir: Path) -> None:
    workdir.mkdir(parents=True, exist_ok=True)
    for fname in ("benzene.lib", "toluene_renumber.lib", "AMBER14sb_benzene_toluene_merged.prm", "benzene_toluene.pdb", "FEP1.fep"):
        shutil.copy(T4L_WATER_INP / fname, workdir / fname)
    shutil.copy(AMBER_LIB, workdir / "AMBER14sb.lib")
    qprep_in = (
        "rl AMBER14sb.lib\n"
        "rl benzene.lib\n"
        "rl toluene_renumber.lib\n"
        "rprm AMBER14sb_benzene_toluene_merged.prm\n"
        "rp benzene_toluene.pdb\n"
        "set solvent_pack 2.3\n"
        "boundary 1 27.281 6.207 4.097 25\n"
        "solvate 27.281 6.207 4.097 25 1 HOH\n"
        "maketop t4l_wat\n"
        "writetop dualtop.top\n"
        "q\n"
    )
    res = subprocess.run([str(QPREP)], input=qprep_in, cwd=str(workdir), capture_output=True, text=True, check=True)
    assert "Topology successfully generated" in res.stdout


def _make_inp(*, steps: int, stepsize: float, extra_md: str = "", restart: str | None = None) -> str:
    init_line = "" if restart else "random_seed               101\ninitial_temperature       298.0\n"
    restart_line = f"restart                   {restart}\n" if restart else ""
    return f"""[MD]
steps                     {steps}
stepsize                  {stepsize}
temperature               298.0
bath_coupling             100.0
thermostat                csvr
{init_line}constrain_solvent         on
constrain_hydrogens       on
constrain_solute          off
constraint_algorithm      lincs settle
lrf                       on
separate_scaling          on
fast_nonbond              on
nb_precision              double
{extra_md}

[cut-offs]
solute_solvent            10
solute_solute             10
solvent_solvent           10
q_atom                    99
lrf                       99

[sphere]
shell_force               10.0
shell_radius              25

[solvent]
radial_force              60.0
polarization              on
polarization_force        20.0

[intervals]
energy                    1
output                    5

[files]
topology                  dualtop.top
{restart_line}final                     final.re
fep                       FEP1.fep
energy                    md.en

[lambdas]
0.500 0.500
"""


def _run_qdyn(wdir: Path, leg: Path, inp: str, *, mpi_ranks: int = 1, restart_src: Path | None = None) -> subprocess.CompletedProcess[str]:
    wdir.mkdir(parents=True, exist_ok=True)
    shutil.copy(leg / "dualtop.top", wdir / "dualtop.top")
    shutil.copy(leg / "FEP1.fep", wdir / "FEP1.fep")
    if restart_src is not None:
        shutil.copy(restart_src, wdir / "start.re")
    (wdir / "md.inp").write_text(inp)
    cmd = [str(QDYN), "md.inp"] if mpi_ranks == 1 else ["mpirun", "-np", str(mpi_ranks), str(QDYNP), "md.inp"]
    return subprocess.run(cmd, cwd=str(wdir), capture_output=True, text=True, timeout=120)


def test_wp09e_lincs_keys_defaults_overrides_and_mpi(tmp_path: Path):
    """WP-09e: [MD] lincs_order/iter/max_iter/tol parse, default to 8/2/8/1e-6, and work in MPI."""
    leg = tmp_path / "leg"
    _build_t4l_water_leg(leg)

    # Defaults preserved
    res_def = _run_qdyn(tmp_path / "def", leg, _make_inp(steps=5, stepsize=1.0))
    assert res_def.returncode == 0 and "terminated normally" in res_def.stdout, res_def.stdout[-1200:]
    assert re.search(r"expansion order = 8, rotations = 2\.\.8, tolerance =\s*1\.000E-06", res_def.stdout)

    # Explicit overrides parsed & logged (including lincs_iter > 8 without explicit lincs_max_iter)
    res_ovr = _run_qdyn(
        tmp_path / "ovr",
        leg,
        _make_inp(
            steps=5,
            stepsize=1.0,
            extra_md="lincs_order               6\nlincs_iter                9\nlincs_tol                 1.0e-4",
        ),
    )
    assert res_ovr.returncode == 0 and "terminated normally" in res_ovr.stdout, res_ovr.stdout[-1200:]
    assert re.search(r"expansion order = 6, rotations = 9\.\.9, tolerance =\s*1\.000E-04", res_ovr.stdout)

    # Explicit all 4 keys + 2-rank MPI parity
    extra_all4 = "lincs_order               6\nlincs_iter                3\nlincs_max_iter            10\nlincs_tol                 1.0e-5"
    res_ser = _run_qdyn(tmp_path / "ser4", leg, _make_inp(steps=5, stepsize=1.0, extra_md=extra_all4))
    assert res_ser.returncode == 0 and "terminated normally" in res_ser.stdout
    assert re.search(r"expansion order = 6, rotations = 3\.\.10, tolerance =\s*1\.000E-05", res_ser.stdout)

    if os.environ.get("Q_TEST_MPI") == "1" and QDYNP.is_file() and shutil.which("mpirun"):
        res_mpi = _run_qdyn(tmp_path / "mpi4", leg, _make_inp(steps=5, stepsize=1.0, extra_md=extra_all4), mpi_ranks=2)
        assert res_mpi.returncode == 0 and "terminated normally" in res_mpi.stdout
        en_ser = read_en_records(tmp_path / "ser4" / "md.en", nstates=2)
        en_mpi = read_en_records(tmp_path / "mpi4" / "md.en", nstates=2)
        assert float(np.max(np.abs(en_mpi["total"] - en_ser["total"]))) <= 1.0e-10

    # Invalid lincs_tol rejected cleanly
    res_bad = _run_qdyn(tmp_path / "bad_tol", leg, _make_inp(steps=1, stepsize=1.0, extra_md="lincs_tol                 -1.0e-6"))
    assert res_bad.returncode != 0
    assert "lincs_tol" in (res_bad.stdout + res_bad.stderr)


def test_wp09e_lincs_tol_guard_and_failure_diagnostics(tmp_path: Path):
    """WP-09e + C15: LINCS failed prints atom/res detail and fixed 1.0d-4 fatal threshold is enforced regardless of lincs_tol."""
    leg = tmp_path / "leg"
    _build_t4l_water_leg(leg)

    # First equilibrate slightly at 1 fs so start.re is stable, then force a controlled
    # finite residual (> 1e-4) using lincs_order 1, lincs_iter 0, lincs_max_iter 0.
    res_eq = _run_qdyn(tmp_path / "eq", leg, _make_inp(steps=50, stepsize=1.0))
    assert res_eq.returncode == 0

    # Under strict default lincs_tol=1e-6 with 0 rotation iterations, LINCS fails and prints (atoms ia [type res:id] - ja [...])
    res_fail = _run_qdyn(
        tmp_path / "fail_diag",
        leg,
        _make_inp(
            steps=5,
            stepsize=1.0,
            restart="start.re",
            extra_md="lincs_order               1\nlincs_iter                0\nlincs_max_iter            0\nlincs_tol                 1.0e-6",
        ),
        restart_src=tmp_path / "eq" / "final.re",
    )
    out_fail = res_fail.stdout + res_fail.stderr
    assert res_fail.returncode != 0
    assert re.search(
        r"LINCS failed for constraint \d+ \(atoms \d+ \[\S+ \S+:\d+\] - \d+ \[\S+ \S+:\d+\]\)",
        out_fail,
    ), f"Missing atom/residue detail in LINCS failure:\n{out_fail[-1500:]}"

    # C15: Even with loose lincs_tol=5.0e-1 (> 1.0e-4), the 0-rotation step (~6.9e-2 error > 1e-4)
    # must abort with the fixed 1.0d-4 fatal error threshold.
    res_loose = _run_qdyn(
        tmp_path / "tol_abort",
        leg,
        _make_inp(
            steps=2,
            stepsize=1.0,
            restart="start.re",
            extra_md="lincs_order               1\nlincs_iter                0\nlincs_max_iter            0\nlincs_tol                 5.0e-1",
        ),
        restart_src=tmp_path / "eq" / "final.re",
    )
    out_loose = res_loose.stdout + res_loose.stderr
    assert res_loose.returncode != 0
    assert "LINCS maximum relative constraint error" in out_loose, out_loose[-1500:]


def test_wp09e_hmr_heavy_atom_mass_floor_4_amu(tmp_path: Path):
    """WP-09e: HMR heavy-atom floor 4.0 amu skips -CH3 third H at hmr_mass=4.0 (where old 1.0 amu allowed 3.03 amu) but keeps hmr_mass=3.024 intact."""
    leg = tmp_path / "leg"
    _build_t4l_water_leg(leg)

    # Normal 3.024 amu on toluene (-CH3 C ends at 12.01 - 3*(3.024-1.008) = 5.962 >= 4.0) skips 0 bonds
    res_3024 = _run_qdyn(
        tmp_path / "hmr_3024",
        leg,
        _make_inp(steps=2, stepsize=1.0, extra_md="hmr_mass                  3.024\nhmr_qatoms                on"),
    )
    assert res_3024.returncode == 0 and "terminated normally" in res_3024.stdout
    assert "would drop below 4.0 amu" not in res_3024.stdout

    # Aggressive 4.0 amu on toluene -CH3: 3rd H would leave C at 3.034 amu (< 4.0, >= 1.0), so the 4.0 floor must skip it
    res_40 = _run_qdyn(
        tmp_path / "hmr_40",
        leg,
        _make_inp(steps=2, stepsize=1.0, extra_md="hmr_mass                  4.0\nhmr_qatoms                on"),
    )
    assert res_40.returncode == 0 and "terminated normally" in res_40.stdout
    assert "bonds where heavy-atom mass would drop below 4.0 amu" in res_40.stdout, res_40.stdout[-1500:]
