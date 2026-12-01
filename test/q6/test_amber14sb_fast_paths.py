"""WP-02 parity and correctness tests for AMBER14sb / VDW_ARITHMETIC fast paths.

Covers:
  - T4L benzene->toluene water and protein legs built with qprep from repo files
    (AMBER14sb + SOLVENT_SPC + standard softcore nstates=2).
  - 10-step full-precision binary .en parity (energy 1, read via test/q6/_qio.py):
    <= 1e-9 kcal/mol at steps 0-2 and <= 1e-6 kcal/mol at step 10 vs legacy
    (fast_nonbond=off).
  - Direct step-0 force parity via -DQ_DEBUG_FORCES build (max|dF| < 1e-10).
  - 2-rank MPI (qdynp) parity vs serial legacy when Q_TEST_MPI=1.
"""

from __future__ import annotations

import os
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


def _resolve_q6_bin(name: str, env_var: str) -> Path:
    if env_var in os.environ:
        return Path(os.environ[env_var])
    for cand in (
        Q6_SRC / name,
        Q6_SRC / "bin" / "q6" / name,
        PROJECT_ROOT.parent / "Q" / "src" / "q6" / "bin" / "q6" / name,
    ):
        if cand.is_file():
            return cand
    found = shutil.which(name)
    return Path(found) if found else (Q6_SRC / name)


QDYN = _resolve_q6_bin("qdyn", "QDYN")
QDYNP = _resolve_q6_bin("qdynp", "QDYNP")
QPREP = _resolve_q6_bin("qprep", "QPREP")

T4L_PRECOMP = PROJECT_ROOT / "tutorials" / "soluble" / "qligfep" / "precomputed" / "4_fep"
T4L_WATER_INP = T4L_PRECOMP / "1.water" / "FEP_benzene_toluene" / "inputfiles"
T4L_PROT_INP = T4L_PRECOMP / "2.protein" / "FEP_benzene_toluene" / "inputfiles"
T4L_SYSTEM_PDB = PROJECT_ROOT / "tutorials" / "soluble" / "inputs" / "system.pdb"
AMBER_LIB = PROJECT_ROOT / "src" / "QligFEP" / "FF" / "AMBER14sb.lib"
FF_DATA_DIR = PROJECT_ROOT / "test" / "ff" / "data"
T4L_181L_PDB = FF_DATA_DIR / "t4l_181l_amber.pdb"

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        not (QDYN.is_file() and QPREP.is_file()),
        reason="qdyn and qprep must be compiled in src/q6",
    ),
]


def _make_t4l_inp(
    *,
    steps: int,
    stepsize: float,
    extra_md: str,
    distance_restraints: str,
    restart_file: str | None = None,
    energy_interval: int = 1,
    constrain_hydrogens: str = "on",
    initial_temp: str = "298.0",
) -> str:
    restart_line = f"restart                   {restart_file}\n" if restart_file else ""
    energy_file_line = "energy                    md.en\n" if energy_interval > 0 else ""
    init_block = "" if restart_file else f"random_seed               101\ninitial_temperature       {initial_temp}\n"
    return f"""[MD]
steps                     {steps}
stepsize                  {stepsize}
temperature               298.0
bath_coupling             10.0
{init_block}constrain_solvent         on
constrain_hydrogens       {constrain_hydrogens}
constrain_solute          off
constraint_algorithm      lincs settle
lrf                       on
separate_scaling          on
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
output                    1
energy                    {energy_interval}
trajectory                0
non_bond                  25

[files]
topology                  dualtop.top
{restart_line}{energy_file_line}final                     md.re
fep                       FEP1.fep

[lambdas]
0.500 0.500

[sequence_restraints]

[distance_restraints]
{distance_restraints}

[wall_restraints]
"""


@pytest.fixture(scope="module")
def t4l_legs(tmp_path_factory: pytest.TempPathFactory) -> dict[str, dict[str, Path | str]]:
    """Build T4L water and protein topologies using qprep from repo files."""
    from QligFEP.CLI import pdb_to_amber, qprep_cli
    from QligFEP.pdb_utils import append_pdb_to_another
    from QligFEP.settings import settings as q_settings

    base = tmp_path_factory.mktemp("t4l_amber14sb")

    # 1. Water leg
    wat_dir = base / "water"
    wat_dir.mkdir()
    qprep_wat_inp = "\n".join(
        [
            f"rl {AMBER_LIB}",
            f"rl {T4L_WATER_INP / 'benzene.lib'}",
            f"rl {T4L_WATER_INP / 'toluene_renumber.lib'}",
            f"rprm {T4L_WATER_INP / 'AMBER14sb_benzene_toluene_merged.prm'}",
            f"rp {T4L_WATER_INP / 'benzene_toluene.pdb'}",
            "set solvent_pack 2.3",
            "boundary 1 27.281 6.207 4.097 25",
            "solvate 27.281 6.207 4.097 25 1 HOH",
            "maketop T4L_W",
            "writetop dualtop.top",
            "q",
            "",
        ]
    )
    res_w = subprocess.run(
        [str(QPREP)],
        input=qprep_wat_inp,
        cwd=str(wat_dir),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "qprep ended normally" in res_w.stdout + res_w.stderr
    assert (wat_dir / "dualtop.top").is_file()
    shutil.copy(T4L_WATER_INP / "FEP1.fep", wat_dir / "FEP1.fep")

    # 2. Protein leg
    prot_dir = base / "protein"
    prot_dir.mkdir()
    prot_lines = [
        line
        for line in T4L_SYSTEM_PDB.read_text().splitlines()
        if not line.startswith("CONECT") and " BNZ " not in line
    ]
    (prot_dir / "prot_raw.pdb").write_text("\n".join(prot_lines) + "\n")
    pdb_to_amber.fix_pdb(prot_dir / "prot_raw.pdb", out_name=str(prot_dir / "prot_amber.pdb"))

    old_cwd = Path.cwd()
    old_argv = sys.argv
    old_path = os.environ.get("PATH", "")
    old_qprep = q_settings.CONFIGS.get("QPREP")
    old_bin = q_settings.CONFIGS.get("BIN")
    try:
        os.chdir(prot_dir)
        os.environ["PATH"] = f"{QPREP.parent}:{old_path}"
        q_settings.CONFIGS["QPREP"] = str(QPREP)
        q_settings.CONFIGS["BIN"] = str(QPREP.parent)
        sys.argv = [
            "qprep_prot",
            "-i",
            "prot_amber.pdb",
            "-FF",
            "AMBER14sb",
            "-r",
            "25",
            "-cog",
            "27.281",
            "6.207",
            "4.097",
            "-l",
            "warning",
        ]
        qprep_cli.main(qprep_cli.parse_arguments())
    finally:
        os.chdir(old_cwd)
        sys.argv = old_argv
        os.environ["PATH"] = old_path
        if old_qprep is not None:
            q_settings.CONFIGS["QPREP"] = old_qprep
        if old_bin is not None:
            q_settings.CONFIGS["BIN"] = old_bin

    append_pdb_to_another(
        prot_dir / "protein_processed.pdb",
        T4L_WATER_INP / "benzene_toluene.pdb",
        prot_dir / "complex.pdb",
    )
    qprep_prot_inp = "\n".join(
        [
            f"rl {AMBER_LIB}",
            f"rl {T4L_PROT_INP / 'benzene.lib'}",
            f"rl {T4L_PROT_INP / 'toluene_renumber.lib'}",
            f"rprm {T4L_PROT_INP / 'AMBER14sb_benzene_toluene_merged.prm'}",
            "rp complex.pdb",
            "set solvent_pack 2.3",
            "boundary 1 27.281 6.207 4.097 25",
            "solvate 27.281 6.207 4.097 25 1 HOH",
            "maketop T4L_P",
            "writetop dualtop.top",
            "q",
            "",
        ]
    )
    res_p = subprocess.run(
        [str(QPREP)],
        input=qprep_prot_inp,
        cwd=str(prot_dir),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "qprep ended normally" in res_p.stdout + res_p.stderr
    assert (prot_dir / "dualtop.top").is_file()
    shutil.copy(T4L_PROT_INP / "FEP1.fep", prot_dir / "FEP1.fep")

    wat_dr = "\n".join(
        [
            "1 17 0.0 0.1 0.5 0",
            "2 16 0.0 0.1 0.5 0",
            "3 15 0.0 0.1 0.5 0",
            "4 14 0.0 0.1 0.5 0",
            "5 19 0.0 0.1 0.5 0",
            "6 18 0.0 0.1 0.5 0",
        ]
    )
    prot_dr = "\n".join(
        [
            "2609 2625 0.0 0.1 0.5 0",
            "2610 2624 0.0 0.1 0.5 0",
            "2611 2623 0.0 0.1 0.5 0",
            "2612 2622 0.0 0.1 0.5 0",
            "2613 2627 0.0 0.1 0.5 0",
            "2614 2626 0.0 0.1 0.5 0",
        ]
    )

    # Run a short minimization + gentle eq for each leg so 2 fs LINCS MD is stable
    for leg_dir, dr in ((wat_dir, wat_dr), (prot_dir, prot_dr)):
        eq_inp = _make_t4l_inp(
            steps=200,
            stepsize=0.5,
            extra_md=(
                "minimize                  on\n"
                "max_minimize_steps        200\n"
                "minimize_tolerance        0.5\n"
                "minimize_step_size        0.001\n"
                "fast_nonbond              off"
            ),
            distance_restraints=dr,
            energy_interval=0,
            constrain_hydrogens="off",
            initial_temp="50.0",
        )
        (leg_dir / "eq.inp").write_text(eq_inp)
        res_eq = subprocess.run(
            [str(QDYN), "eq.inp"], cwd=str(leg_dir), capture_output=True, text=True, timeout=180
        )
        assert res_eq.returncode == 0 and "terminated normally" in res_eq.stdout + res_eq.stderr, (
            f"Equilibration failed in {leg_dir}:\n{(res_eq.stdout + res_eq.stderr)[-2000:]}"
        )
        shutil.copy(leg_dir / "md.re", leg_dir / "eq.re")

    return {
        "water": {"dir": wat_dir, "dr": wat_dr},
        "protein": {"dir": prot_dir, "dr": prot_dr},
    }


@pytest.fixture(scope="module")
def qdyn_debug_forces(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Compile qdyn with -DQ_DEBUG_FORCES in a temporary build directory."""
    bdir = tmp_path_factory.mktemp("qdyn_dbg_forces")
    for path in Q6_SRC.iterdir():
        if path.is_file() and (path.suffix == ".f90" or path.name == "makefile"):
            shutil.copy2(path, bdir / path.name)
    subprocess.run(
        ["make", "COMP=gcc_native", "EXTRA_FFLAGS=-DQ_DEBUG_FORCES", "qdyn"],
        cwd=str(bdir),
        capture_output=True,
        text=True,
        check=True,
    )
    qdyn_dbg = bdir / "qdyn"
    assert qdyn_dbg.is_file()
    return qdyn_dbg


def _run_case(
    workdir: Path,
    leg_dir: Path,
    inp_text: str,
    *,
    binary: Path = QDYN,
    mpi_ranks: int = 0,
) -> tuple[str, dict[str, np.ndarray]]:
    workdir.mkdir(parents=True, exist_ok=True)
    shutil.copy(leg_dir / "dualtop.top", workdir / "dualtop.top")
    shutil.copy(leg_dir / "FEP1.fep", workdir / "FEP1.fep")
    shutil.copy(leg_dir / "eq.re", workdir / "eq.re")
    (workdir / "md.inp").write_text(inp_text)
    if mpi_ranks > 0:
        cmd = ["mpirun", "--oversubscribe", "-np", str(mpi_ranks), str(binary), "md.inp"]
    else:
        cmd = [str(binary), "md.inp"]
    res = subprocess.run(cmd, cwd=str(workdir), capture_output=True, text=True, timeout=180)
    log = res.stdout + res.stderr
    assert res.returncode == 0, f"qdyn failed in {workdir}:\n{log[-2500:]}"
    assert "terminated normally" in log, f"qdyn abnormal termination in {workdir}:\n{log[-2500:]}"
    return log, read_en_records(workdir / "md.en", nstates=2)


@pytest.mark.parametrize("leg", ["water", "protein"])
def test_wp02_qw_spc2_10step_en_parity(
    tmp_path: Path, t4l_legs: dict[str, dict[str, Path | str]], leg: str
):
    """Verify full-precision .en parity for 10 steps (<=1e-9 steps 0-2, <=1e-6 step 10)."""
    leg_dir = Path(t4l_legs[leg]["dir"])
    dr = str(t4l_legs[leg]["dr"])

    # Step-0 check via stepsize=0.0, steps=2 (first .en record evaluates exact step-0 coordinates)
    _, en0_off = _run_case(
        tmp_path / "step0_off",
        leg_dir,
        _make_t4l_inp(
            steps=2,
            stepsize=0.0,
            extra_md="fast_nonbond              off",
            distance_restraints=dr,
            restart_file="eq.re",
        ),
    )
    log0_on, en0_on = _run_case(
        tmp_path / "step0_on",
        leg_dir,
        _make_t4l_inp(
            steps=2,
            stepsize=0.0,
            extra_md="fast_nonbond              on\nnb_precision              double",
            distance_restraints=dr,
            restart_file="eq.re",
        ),
    )
    assert "vdW  rule [ 1=G / 2=A ] =          2" in log0_on

    # 10-step dynamics check (steps=11 runs istep=0..10 -> frames 0..9 are steps 1..10)
    _, en_off = _run_case(
        tmp_path / "dyn_off",
        leg_dir,
        _make_t4l_inp(
            steps=11,
            stepsize=2.0,
            extra_md="fast_nonbond              off",
            distance_restraints=dr,
            restart_file="eq.re",
        ),
    )
    _, en_on = _run_case(
        tmp_path / "dyn_on",
        leg_dir,
        _make_t4l_inp(
            steps=11,
            stepsize=2.0,
            extra_md="fast_nonbond              on\nnb_precision              double",
            distance_restraints=dr,
            restart_file="eq.re",
        ),
    )

    assert en_on["total"].shape == (10, 2)
    assert en_off["total"].shape == (10, 2)
    assert float(np.max(np.abs(en_on["qw_vdw"]))) > 0.1
    assert float(np.max(np.abs(en_on["qw_el"]))) > 0.1

    check_keys = (
        "total",
        "qw_el",
        "qw_vdw",
        "qp_el",
        "qp_vdw",
        "qq_el",
        "qq_vdw",
        "qx_el",
        "qx_vdw",
        "restraint",
    )
    for k in check_keys:
        d0 = float(np.max(np.abs(en0_on[k][0] - en0_off[k][0])))
        assert d0 <= 1.0e-9, f"{leg} step-0 .en mismatch on {k}: {d0}"
        for idx in (0, 1):  # steps 1 and 2
            d_early = float(np.max(np.abs(en_on[k][idx] - en_off[k][idx])))
            assert d_early <= 1.0e-9, f"{leg} step-{idx + 1} .en mismatch on {k}: {d_early}"
        for idx in range(2, 10):  # steps 3..10
            d_late = float(np.max(np.abs(en_on[k][idx] - en_off[k][idx])))
            assert d_late <= 1.0e-6, f"{leg} step-{idx + 1} .en mismatch on {k}: {d_late}"


@pytest.mark.parametrize("leg", ["water", "protein"])
def test_wp02_qw_spc2_step0_force_parity(
    tmp_path: Path,
    t4l_legs: dict[str, dict[str, Path | str]],
    qdyn_debug_forces: Path,
    leg: str,
):
    """Direct step-0 force parity via -DQ_DEBUG_FORCES dump (max|dF| < 1e-10)."""
    leg_dir = Path(t4l_legs[leg]["dir"])
    dr = str(t4l_legs[leg]["dr"])

    d_off = tmp_path / "f_off"
    d_on = tmp_path / "f_on"
    _run_case(
        d_off,
        leg_dir,
        _make_t4l_inp(
            steps=2,
            stepsize=0.0,
            extra_md="fast_nonbond              off",
            distance_restraints=dr,
            restart_file="eq.re",
        ),
        binary=qdyn_debug_forces,
    )
    _run_case(
        d_on,
        leg_dir,
        _make_t4l_inp(
            steps=2,
            stepsize=0.0,
            extra_md="fast_nonbond              on\nnb_precision              double",
            distance_restraints=dr,
            restart_file="eq.re",
        ),
        binary=qdyn_debug_forces,
    )

    f_off = np.fromfile(d_off / "forces_step0.bin", dtype="<f8")
    f_on = np.fromfile(d_on / "forces_step0.bin", dtype="<f8")
    assert f_off.size > 0 and f_off.shape == f_on.shape
    max_df = float(np.max(np.abs(f_on - f_off)))
    assert max_df < 1.0e-10, f"{leg} step-0 force max|dF|={max_df} >= 1e-10"


@pytest.mark.parametrize("leg", ["water", "protein"])
def test_wp02_qw_spc2_mpi_parity(
    tmp_path: Path, t4l_legs: dict[str, dict[str, Path | str]], leg: str
):
    """2-rank MPI (qdynp) 10-step .en parity against serial legacy."""
    if os.environ.get("Q_TEST_MPI") != "1":
        pytest.skip("set Q_TEST_MPI=1 to run MPI parity tests")
    if not QDYNP.is_file() or shutil.which("mpirun") is None:
        pytest.skip("qdynp or mpirun unavailable")

    leg_dir = Path(t4l_legs[leg]["dir"])
    dr = str(t4l_legs[leg]["dr"])

    _, en_ser_off = _run_case(
        tmp_path / "ser_off",
        leg_dir,
        _make_t4l_inp(
            steps=11,
            stepsize=2.0,
            extra_md="fast_nonbond              off",
            distance_restraints=dr,
            restart_file="eq.re",
        ),
    )
    _, en_mpi_on = _run_case(
        tmp_path / "mpi_on",
        leg_dir,
        _make_t4l_inp(
            steps=11,
            stepsize=2.0,
            extra_md="fast_nonbond              on\nnb_precision              double",
            distance_restraints=dr,
            restart_file="eq.re",
        ),
        binary=QDYNP,
        mpi_ranks=2,
    )

    for k in ("total", "qw_el", "qw_vdw", "qp_el", "qp_vdw", "qq_el", "qq_vdw"):
        for idx in (0, 1):
            d_early = float(np.max(np.abs(en_mpi_on[k][idx] - en_ser_off[k][idx])))
            assert d_early <= 1.0e-9, f"{leg} MPI step-{idx + 1} mismatch on {k}: {d_early}"
        d_last = float(np.max(np.abs(en_mpi_on[k][9] - en_ser_off[k][9])))
        assert d_last <= 1.0e-6, f"{leg} MPI step-10 mismatch on {k}: {d_last}"


def test_wp03_qp_std2_parity_and_forces(
    tmp_path: Path,
    t4l_legs: dict[str, dict[str, Path | str]],
    qdyn_debug_forces: Path,
):
    """WP-03: Verify EQ(:)%qp & step-0 forces <= 1e-12 rel vs legacy, plus NEQ Gate A1 parity."""
    import re

    leg_dir = Path(t4l_legs["protein"]["dir"])
    dr = str(t4l_legs["protein"]["dr"])

    # 1. Step-0 EQ(:)%qp and force parity (<= 1e-12 relative)
    d_off = tmp_path / "qp_off"
    d_on = tmp_path / "qp_on"
    _, en_off = _run_case(
        d_off,
        leg_dir,
        _make_t4l_inp(
            steps=2,
            stepsize=0.0,
            extra_md="fast_nonbond              off",
            distance_restraints=dr,
            restart_file="eq.re",
        ),
        binary=qdyn_debug_forces,
    )
    _, en_on = _run_case(
        d_on,
        leg_dir,
        _make_t4l_inp(
            steps=2,
            stepsize=0.0,
            extra_md="fast_nonbond              on\nnb_precision              double",
            distance_restraints=dr,
            restart_file="eq.re",
        ),
        binary=qdyn_debug_forces,
    )

    assert float(np.max(np.abs(en_on["qp_vdw"]))) > 1.0
    for k in ("qp_el", "qp_vdw", "qw_el", "qw_vdw", "total"):
        a, b = en_on[k][0], en_off[k][0]
        rel = float(np.max(np.abs(a - b) / np.maximum(1.0, np.abs(b))))
        assert rel <= 1.0e-12, f"WP-03 {k} rel diff {rel} > 1e-12"

    f_off = np.fromfile(d_off / "forces_step0.bin", dtype="<f8")
    f_on = np.fromfile(d_on / "forces_step0.bin", dtype="<f8")
    assert f_off.size > 0 and f_off.shape == f_on.shape
    rel_f = float(np.max(np.abs(f_on - f_off)) / max(1.0, float(np.max(np.abs(f_off)))))
    assert rel_f <= 1.0e-12, f"WP-03 step-0 force rel diff {rel_f} > 1e-12"

    # 2. Gate A1 NEQ parity for standard softcore [lambda_scaling] on T4L protein
    neq_off_inp = (
        _make_t4l_inp(
            steps=20,
            stepsize=2.0,
            extra_md="fast_nonbond              off",
            distance_restraints=dr,
            restart_file="eq.re",
            energy_interval=0,
        ).replace("[lambdas]\n0.500 0.500", "[lambdas]\n1.000 0.000")
        + "\n[lambda_scaling]\nscaling_parameter         sigmoidal\n"
    )
    neq_on_inp = (
        _make_t4l_inp(
            steps=20,
            stepsize=2.0,
            extra_md="fast_nonbond              on\nnb_precision              double",
            distance_restraints=dr,
            restart_file="eq.re",
            energy_interval=0,
        ).replace("[lambdas]\n0.500 0.500", "[lambdas]\n1.000 0.000")
        + "\n[lambda_scaling]\nscaling_parameter         sigmoidal\n"
    )

    def run_neq(subdir: str, inp_txt: str) -> float:
        wdir = tmp_path / subdir
        wdir.mkdir(parents=True, exist_ok=True)
        shutil.copy(leg_dir / "dualtop.top", wdir / "dualtop.top")
        shutil.copy(leg_dir / "FEP1.fep", wdir / "FEP1.fep")
        shutil.copy(leg_dir / "eq.re", wdir / "eq.re")
        (wdir / "md.inp").write_text(inp_txt)
        res = subprocess.run([str(QDYN), "md.inp"], cwd=str(wdir), capture_output=True, text=True, timeout=180)
        out = res.stdout + res.stderr
        assert res.returncode == 0 and "terminated normally" in out, out[-2000:]
        m = re.search(r"work accumulated was\s+([-\d.eEdD+]+)", out)
        assert m, f"Missing accumulated work in NEQ output:\n{out[-1500:]}"
        return float(m.group(1).replace("D", "E"))

    w_off = run_neq("neq_off", neq_off_inp)
    w_on = run_neq("neq_on", neq_on_inp)
    assert abs(w_on - w_off) <= 1.0e-6, f"WP-03 NEQ Gate A1 work diff {abs(w_on - w_off)} > 1e-6"


def test_wp10_verlet_cutoff_mask_arithmetic_and_mpi(
    tmp_path: Path,
    t4l_legs: dict[str, dict[str, Path | str]],
    qdyn_debug_forces: Path,
):
    """WP-10: VDW_ARITHMETIC + LRF verlet_skin=1.5 matches verlet_skin=0.0 & 2-rank MPI."""
    leg_dir = Path(t4l_legs["protein"]["dir"])
    dr = str(t4l_legs["protein"]["dr"])

    d0 = tmp_path / "s0_0"
    d1 = tmp_path / "s0_15"
    d1_leg = tmp_path / "s0_15_leg"
    _, en0 = _run_case(
        d0,
        leg_dir,
        _make_t4l_inp(
            steps=2,
            stepsize=0.0,
            extra_md="fast_nonbond              on\nnb_precision              double\nverlet_skin               0.0",
            distance_restraints=dr,
            restart_file="eq.re",
        ),
        binary=qdyn_debug_forces,
    )
    _, en1 = _run_case(
        d1,
        leg_dir,
        _make_t4l_inp(
            steps=2,
            stepsize=0.0,
            extra_md="fast_nonbond              on\nnb_precision              double\nverlet_skin               1.5",
            distance_restraints=dr,
            restart_file="eq.re",
        ),
        binary=qdyn_debug_forces,
    )
    _, en1_leg = _run_case(
        d1_leg,
        leg_dir,
        _make_t4l_inp(
            steps=2,
            stepsize=0.0,
            extra_md="fast_nonbond              off\nverlet_skin               1.5",
            distance_restraints=dr,
            restart_file="eq.re",
        ),
        binary=qdyn_debug_forces,
    )

    for k in ("total", "qw_el", "qw_vdw", "qp_el", "qp_vdw", "qq_el", "qq_vdw", "restraint"):
        assert float(np.max(np.abs(en1[k][0] - en0[k][0]))) <= 1.0e-12
        assert float(np.max(np.abs(en1[k][0] - en1_leg[k][0]))) <= 1.0e-12

    f0 = np.fromfile(d0 / "forces_step0.bin", dtype="<f8")
    f1 = np.fromfile(d1 / "forces_step0.bin", dtype="<f8")
    f1_leg = np.fromfile(d1_leg / "forces_step0.bin", dtype="<f8")
    assert float(np.max(np.abs(f1 - f0))) < 1.0e-10
    assert float(np.max(np.abs(f1 - f1_leg))) < 1.0e-10

    if os.environ.get("Q_TEST_MPI") == "1" and QDYNP.is_file() and shutil.which("mpirun"):
        _, en_ser = _run_case(
            tmp_path / "mpi_ref",
            leg_dir,
            _make_t4l_inp(
                steps=11,
                stepsize=2.0,
                extra_md="fast_nonbond              on\nnb_precision              double\nverlet_skin               1.5",
                distance_restraints=dr,
                restart_file="eq.re",
            ),
        )
        _, en_mpi = _run_case(
            tmp_path / "mpi_skin15",
            leg_dir,
            _make_t4l_inp(
                steps=11,
                stepsize=2.0,
                extra_md="fast_nonbond              on\nnb_precision              double\nverlet_skin               1.5",
                distance_restraints=dr,
                restart_file="eq.re",
            ),
            binary=QDYNP,
            mpi_ranks=2,
        )
        for k in ("total", "qw_el", "qw_vdw", "qp_el", "qp_vdw"):
            assert float(np.max(np.abs(en_mpi[k][0] - en_ser[k][0]))) <= 1.0e-9
            assert float(np.max(np.abs(en_mpi[k][9] - en_ser[k][9]))) <= 1.0e-6


@pytest.fixture(scope="module")
def opc3_t4l_leg(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path | str]:
    """Build T4L benzene->toluene protein leg with OFF300rc1 + OPC3 (SOLVENT_SPC)."""
    from QligFEP.CLI import qligfep_cli, qprep_cli
    from QligFEP.CLI.parser_base import parse_arguments
    from QligFEP.forcefields import get_water_model
    from QligFEP.forcefields.parity import read_q_topology
    from QligFEP.qligfep import check_qprep_missing_parameters
    from QligFEP.settings import settings as q_settings

    work = tmp_path_factory.mktemp("t4l_off300rc1_opc3")
    shutil.copy(T4L_181L_PDB, work / "t4l_amber.pdb")
    for lig in ("benzene", "toluene"):
        for ext in (".pdb", ".lib", ".prm"):
            shutil.copy(FF_DATA_DIR / f"{lig}{ext}", work / f"{lig}{ext}")

    old_cwd = Path.cwd()
    old_argv = list(sys.argv)
    old_path = os.environ.get("PATH", "")
    old_qprep = q_settings.CONFIGS.get("QPREP")
    old_bin = q_settings.CONFIGS.get("BIN")
    old_local_qprep = q_settings.LOCAL.get("QPREP")
    old_cdict_local = dict(q_settings.CLUSTER_DICT["LOCAL"])
    try:
        os.chdir(work)
        os.environ["PATH"] = f"{QPREP.parent}:{old_path}"
        q_settings.CONFIGS["QPREP"] = str(QPREP)
        q_settings.CONFIGS["BIN"] = str(QPREP.parent)
        q_settings.LOCAL["QPREP"] = str(QPREP)
        q_settings.CLUSTER_DICT["LOCAL"] = {**old_cdict_local, "QPREP": str(QPREP)}

        sys.argv = [
            "qprep_prot",
            "-i",
            "t4l_amber.pdb",
            "-FF",
            "OFF300rc1",
            "-r",
            "25",
            "-cog",
            "27.002",
            "5.996",
            "4.245",
        ]
        qprep_cli.main_exe()
        check_qprep_missing_parameters(work / "qprep.out", "OFF300rc1")
        shutil.copy(work / "protein_processed.pdb", work / "protein.pdb")

        args = parse_arguments(
            "QligFEP",
            [
                "-l1", "benzene",
                "-l2", "toluene",
                "-FF", "OFF300rc1",
                "-s", "protein",
                "-c", "LOCAL",
                "-r", "25",
                "-w", "3",
                "-R", "1",
                "-rs", "42",
                "-cm", "ion_match",
                "-l", "0.5",
                "-S", "sigmoidal",
                "-rest", "overlap",
            ],
        )
        qligfep_cli.main(args)
    finally:
        os.chdir(old_cwd)
        sys.argv = old_argv
        os.environ["PATH"] = old_path
        if old_qprep is not None:
            q_settings.CONFIGS["QPREP"] = old_qprep
        if old_bin is not None:
            q_settings.CONFIGS["BIN"] = old_bin
        if old_local_qprep is not None:
            q_settings.LOCAL["QPREP"] = old_local_qprep
        q_settings.CLUSTER_DICT["LOCAL"] = old_cdict_local

    leg_dir = work / "FEP_benzene_toluene" / "inputfiles"
    check_qprep_missing_parameters(leg_dir / "qprep.out", "OFF300rc1")
    top_path = leg_dir / "dualtop.top"
    assert top_path.is_file()
    top_text = top_path.read_text(encoding="utf-8", errors="replace")
    assert "0 = solvent type (0=SPC,1=3-atom,2=general)" in top_text

    wm_opc3 = get_water_model("OPC3")
    top = read_q_topology(top_path)
    assert top.natoms > top.natoms_solute
    assert float(top.charges[top.natoms_solute]) == pytest.approx(wm_opc3.q_O, abs=1e-4)
    assert float(top.charges[top.natoms_solute + 1]) == pytest.approx(wm_opc3.q_H, abs=1e-4)

    # Extract [distance_restraints] emitted by QligFEP
    eq1_text = (leg_dir / "eq1.inp").read_text(encoding="utf-8")
    dr = eq1_text.split("[distance_restraints]")[1].split("[wall_restraints]")[0].strip()

    # Relax briefly so 2 fs LINCS MD is stable
    eq_inp = _make_t4l_inp(
        steps=200,
        stepsize=0.5,
        extra_md=(
            "minimize                  on\n"
            "max_minimize_steps        200\n"
            "minimize_tolerance        0.5\n"
            "minimize_step_size        0.001\n"
            "fast_nonbond              off"
        ),
        distance_restraints=dr,
        energy_interval=0,
        constrain_hydrogens="off",
        initial_temp="50.0",
    )
    (leg_dir / "eq.inp").write_text(eq_inp)
    res_eq = subprocess.run(
        [str(QDYN), "eq.inp"], cwd=str(leg_dir), capture_output=True, text=True, timeout=180
    )
    assert res_eq.returncode == 0 and "terminated normally" in res_eq.stdout + res_eq.stderr, (
        f"OPC3 equilibration failed:\n{(res_eq.stdout + res_eq.stderr)[-2000:]}"
    )
    shutil.copy(leg_dir / "md.re", leg_dir / "eq.re")
    return {"dir": leg_dir, "dr": dr}


def test_opc3_solvent_spc_fast_path_parity(
    tmp_path: Path,
    opc3_t4l_leg: dict[str, Path | str],
    qdyn_debug_forces: Path,
):
    """Section 4: OPC3 (SOLVENT_SPC) with OFF300rc1 gives fast_nonbond on == off parity."""
    leg_dir = Path(opc3_t4l_leg["dir"])
    dr = str(opc3_t4l_leg["dr"])

    _, en0_off = _run_case(
        tmp_path / "step0_off",
        leg_dir,
        _make_t4l_inp(
            steps=2,
            stepsize=0.0,
            extra_md="fast_nonbond              off",
            distance_restraints=dr,
            restart_file="eq.re",
        ),
    )
    log0_on, en0_on = _run_case(
        tmp_path / "step0_on",
        leg_dir,
        _make_t4l_inp(
            steps=2,
            stepsize=0.0,
            extra_md="fast_nonbond              on\nnb_precision              double",
            distance_restraints=dr,
            restart_file="eq.re",
        ),
    )
    assert "vdW  rule [ 1=G / 2=A ] =          2" in log0_on

    _, en_off = _run_case(
        tmp_path / "dyn_off",
        leg_dir,
        _make_t4l_inp(
            steps=11,
            stepsize=2.0,
            extra_md="fast_nonbond              off",
            distance_restraints=dr,
            restart_file="eq.re",
        ),
    )
    _, en_on = _run_case(
        tmp_path / "dyn_on",
        leg_dir,
        _make_t4l_inp(
            steps=11,
            stepsize=2.0,
            extra_md="fast_nonbond              on\nnb_precision              double",
            distance_restraints=dr,
            restart_file="eq.re",
        ),
    )

    assert float(np.max(np.abs(en_on["qw_vdw"]))) > 0.1
    assert float(np.max(np.abs(en_on["qw_el"]))) > 0.01
    assert float(np.max(np.abs(en_on["qp_vdw"]))) > 0.1

    check_keys = (
        "total",
        "qw_el",
        "qw_vdw",
        "qp_el",
        "qp_vdw",
        "qq_el",
        "qq_vdw",
        "qx_el",
        "qx_vdw",
        "restraint",
    )
    for k in check_keys:
        assert float(np.max(np.abs(en0_on[k][0] - en0_off[k][0]))) <= 1.0e-9
        for idx in (0, 1):
            assert float(np.max(np.abs(en_on[k][idx] - en_off[k][idx]))) <= 1.0e-9
        for idx in range(2, 10):
            assert float(np.max(np.abs(en_on[k][idx] - en_off[k][idx]))) <= 1.0e-6

    d_f_off = tmp_path / "f_off"
    d_f_on = tmp_path / "f_on"
    _run_case(
        d_f_off,
        leg_dir,
        _make_t4l_inp(
            steps=2,
            stepsize=0.0,
            extra_md="fast_nonbond              off",
            distance_restraints=dr,
            restart_file="eq.re",
        ),
        binary=qdyn_debug_forces,
    )
    _run_case(
        d_f_on,
        leg_dir,
        _make_t4l_inp(
            steps=2,
            stepsize=0.0,
            extra_md="fast_nonbond              on\nnb_precision              double",
            distance_restraints=dr,
            restart_file="eq.re",
        ),
        binary=qdyn_debug_forces,
    )
    f_off = np.fromfile(d_f_off / "forces_step0.bin", dtype="<f8")
    f_on = np.fromfile(d_f_on / "forces_step0.bin", dtype="<f8")
    assert f_off.size > 0 and f_off.shape == f_on.shape
    assert float(np.max(np.abs(f_on - f_off))) < 1.0e-10

    if os.environ.get("Q_TEST_MPI") == "1" and QDYNP.is_file() and shutil.which("mpirun"):
        _, en_mpi = _run_case(
            tmp_path / "mpi_on",
            leg_dir,
            _make_t4l_inp(
                steps=11,
                stepsize=2.0,
                extra_md="fast_nonbond              on\nnb_precision              double",
                distance_restraints=dr,
                restart_file="eq.re",
            ),
            binary=QDYNP,
            mpi_ranks=2,
        )
        for k in ("total", "qw_el", "qw_vdw", "qp_el", "qp_vdw", "qq_el", "qq_vdw"):
            for idx in (0, 1):
                assert float(np.max(np.abs(en_mpi[k][idx] - en_off[k][idx]))) <= 1.0e-9
            assert float(np.max(np.abs(en_mpi[k][9] - en_off[k][9]))) <= 1.0e-6
