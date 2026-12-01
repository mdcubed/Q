"""WP-11 tests for [intervals] energy_final exact final-step binary .en output."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _qio import EN_FIELDS, read_en_records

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


def _make_inp(
    *,
    steps: int,
    stepsize: float,
    energy_interval: int,
    energy_final: str | None,
    restart_file: str | None = None,
    constrain: str = "on",
) -> str:
    md_init = "" if restart_file else "random_seed               101\ninitial_temperature       298.0\n"
    file_restart = f"restart                   {restart_file}\n" if restart_file else ""
    final_line = f"energy_final              {energy_final}\n" if energy_final is not None else ""
    return f"""[MD]
steps                     {steps}
stepsize                  {stepsize}
temperature               298.0
bath_coupling             10.0
{md_init}constrain_solvent         {constrain}
constrain_hydrogens       {constrain}
constrain_solute          off
constraint_algorithm      lincs settle
lrf                       on
separate_scaling          on
fast_nonbond              on
nb_precision              double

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
energy                    {energy_interval}
{final_line}output                    5

[files]
topology                  dualtop.top
{file_restart}final                     final.re
fep                       FEP1.fep
energy                    md.en

[lambdas]
0.500 0.500
"""


def test_wp11_energy_final_matches_final_restart_exact(tmp_path: Path):
    """WP-11: [intervals] energy_final writes the exact final-step .en record for final.re."""
    leg = tmp_path / "leg"
    _build_t4l_water_leg(leg)

    def run_case(subdir: str, inp: str, restart_src: Path | None = None, mpi_ranks: int = 1) -> tuple[Path, dict[str, np.ndarray]]:
        wdir = tmp_path / subdir
        wdir.mkdir(parents=True, exist_ok=True)
        shutil.copy(leg / "dualtop.top", wdir / "dualtop.top")
        shutil.copy(leg / "FEP1.fep", wdir / "FEP1.fep")
        if restart_src is not None:
            shutil.copy(restart_src, wdir / "start.re")
        (wdir / "md.inp").write_text(inp)
        cmd = [str(QDYN), "md.inp"] if mpi_ranks == 1 else ["mpirun", "-np", str(mpi_ranks), str(QDYNP), "md.inp"]
        res = subprocess.run(cmd, cwd=str(wdir), capture_output=True, text=True, timeout=120)
        out = res.stdout + res.stderr
        assert res.returncode == 0 and "terminated normally" in out, out[-1500:]
        return wdir, read_en_records(wdir / "md.en", nstates=2)

    # Default off: steps=10, energy=5 writes only step 5 (1 record)
    _, en_default = run_case(
        "default_off",
        _make_inp(steps=10, stepsize=1.0, energy_interval=5, energy_final=None),
    )
    assert en_default["total"].shape == (1, 2)

    # energy_final on + energy 5: writes step 5 (loop) AND step 10 (final.re) -> 2 records
    wdir_on, en_on = run_case(
        "final_on",
        _make_inp(steps=10, stepsize=1.0, energy_interval=5, energy_final="on"),
    )
    assert en_on["total"].shape == (2, 2)
    assert np.allclose(en_on["total"][0], en_default["total"][0], atol=1.0e-12, rtol=0.0)

    # Zero-step energy probe directly on final.re with constraints off so initial_shaking does not perturb x
    _, en_probe = run_case(
        "probe_final",
        _make_inp(steps=0, stepsize=0.0, energy_interval=0, energy_final="on", restart_file="start.re", constrain="off"),
        restart_src=wdir_on / "final.re",
    )
    assert en_probe["total"].shape == (1, 2)

    diffs = {k: float(np.max(np.abs(en_on[k][-1] - en_probe[k][0]))) for k in EN_FIELDS}
    assert max(diffs.values()) <= 1.0e-12, f"energy_final mismatches: {diffs}"

    # energy=0 + energy_final=on over 10 steps writes exactly 1 record matching final.re
    _, en_only_final = run_case(
        "only_final",
        _make_inp(steps=10, stepsize=1.0, energy_interval=0, energy_final="on"),
    )
    assert en_only_final["total"].shape == (1, 2)
    for k in EN_FIELDS:
        assert float(np.max(np.abs(en_only_final[k][0] - en_probe[k][0]))) <= 1.0e-12

    if os.environ.get("Q_TEST_MPI") == "1" and QDYNP.is_file() and shutil.which("mpirun"):
        _, en_mpi = run_case(
            "mpi_on",
            _make_inp(steps=10, stepsize=1.0, energy_interval=5, energy_final="on"),
            mpi_ranks=2,
        )
        assert en_mpi["total"].shape == (2, 2)
        for k in EN_FIELDS:
            assert float(np.max(np.abs(en_mpi[k][-1] - en_on[k][-1]))) <= 1.0e-10
