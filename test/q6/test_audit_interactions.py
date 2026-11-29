"""Batch 4 Q6 engine interaction and audit regression tests (AUD-006..AUD-034).

Verifies cross-feature combinations and audit fixes in qdyn / qdynp:
  - hmr + boresch (including AUD-026 Boresch anchor/parameter validation)
  - hmr + qsoftcore (nonlinear beutler & standard softcore with max_potential)
  - hmr + neq ([neq_abfe] 4fs dynamics & AUD-010 overlapping nonlinear schedules)
  - VDW_ARITHMETIC + fast_nonbond fallback parity (AUD-006)
  - lrf_mts + fast_nonbond caching parity (AUD-007)
  - AUD-011 ipsi=1 vs ipsi=0 Boresch restraint weighting in [neq_abfe]
  - AUD-013 perstate_born + wpol_born & [foreign_lambdas] + NEQ fail-closed guards
  - MPI parity for nstates=0 + HMR, [neq_abfe] + Boresch(ipsi=1) + HMR, and
    [lambda_scaling] MPI guard via equilibrium_simulation broadcast (AUD-008)
"""

import math
import os
import re
import shutil
import subprocess
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_Q6_DIR = PROJECT_ROOT / "src" / "q6"
BIN_Q6_DIR = SRC_Q6_DIR / "bin" / "q6"
TOPO_DIR = PROJECT_ROOT / "test" / "data" / "topology"

ALA_WAT_TOP = TOPO_DIR / "ala_wat.top"
BENZENE_WAT_TOP = TOPO_DIR / "benzene-water.top"

SOLVENT_BORESCH_ATOMS = "1717 1718 1719 1 2 3"
SOLVENT_BORESCH_PARAMS = (
    "4.26 60.0 95.0 80.0 -60.0 70.0  50.0 100.0 100.0 100.0 100.0 100.0"
)
EQUIL_BORESCH_PARAMS = (
    "3.760 53.813 91.326 87.437 -67.531 74.534  10.0 10.0 10.0 10.0 10.0 10.0"
)


def _locate_binary(mpi: bool = False) -> Path:
    env_key = "QDYNP" if mpi else "QDYN"
    name = "qdynp" if mpi else "qdyn"
    candidates: List[Path] = []
    if env_val := os.environ.get(env_key):
        candidates.append(Path(env_val))
    candidates.extend([SRC_Q6_DIR / name, BIN_Q6_DIR / name])
    for cand in candidates:
        if cand.is_file():
            return cand
    pytest.skip(f"{name} binary not compiled (checked {candidates})")


def _run_qdyn(
    workdir: Path,
    inp_name: str = "test.inp",
    *,
    mpi: bool = False,
    nprocs: int = 2,
    expect_fail: bool = False,
    timeout: int = 120,
) -> str:
    binary = _locate_binary(mpi=mpi)
    cmd = [str(binary), inp_name]
    if mpi:
        mpirun = shutil.which("mpirun")
        if not mpirun:
            pytest.skip("mpirun not available")
        cmd = [mpirun, "-np", str(nprocs), *cmd]

    env = dict(os.environ)
    env.setdefault("OMP_NUM_THREADS", "1")
    res = subprocess.run(
        cmd,
        cwd=str(workdir),
        capture_output=True,
        text=True,
        timeout=timeout,
        env=env,
    )
    log = res.stdout + res.stderr
    if expect_fail:
        assert res.returncode != 0 or "terminated normally" not in res.stdout, (
            f"Expected failure in {workdir}, but run succeeded:\n{log[-2000:]}"
        )
        return log

    assert res.returncode == 0, f"Command failed in {workdir}:\n{log[-2500:]}"
    assert "terminated normally" in res.stdout, (
        f"Missing normal termination marker in {workdir}:\n{log[-2500:]}"
    )
    return log


def _parse_energy_blocks(log: str) -> List[Dict[str, float]]:
    blocks: List[Dict[str, float]] = []
    parts = re.split(
        r"=+\s+(?:FINAL\s+)?Energy summary(?:\s+at step\s+\d+)?\s+=+", log
    )
    for chunk in parts[1:]:
        section = chunk.split("===")[0]
        rec: Dict[str, float] = {}
        m = re.search(
            r"^\s*solute\s+([-\d.]+)\s+([-\d.]+)", section, re.MULTILINE
        )
        if m:
            rec["pp_el"] = float(m.group(1))
            rec["pp_vdw"] = float(m.group(2))
        m = re.search(
            r"^\s*solvent\s+([-\d.]+)\s+([-\d.]+)", section, re.MULTILINE
        )
        if m:
            rec["ww_el"] = float(m.group(1))
            rec["ww_vdw"] = float(m.group(2))
        m = re.search(
            r"^\s*solute-solvent\s+([-\d.]+)\s+([-\d.]+)",
            section,
            re.MULTILINE,
        )
        if m:
            rec["pw_el"] = float(m.group(1))
            rec["pw_vdw"] = float(m.group(2))
        m = re.search(r"^\s*LRF\s+([-\d.]+)", section, re.MULTILINE)
        if m:
            rec["lrf"] = float(m.group(1))
        m = re.search(
            r"^\s*restraints\s+([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)",
            section,
            re.MULTILINE,
        )
        if m:
            rec["restr_total"] = float(m.group(1))
            rec["restr_solute"] = float(m.group(6))
        m = re.search(
            r"^\s*SUM\s+([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)",
            section,
            re.MULTILINE,
        )
        if m:
            rec["total"] = float(m.group(1))
            rec["potential"] = float(m.group(2))
            rec["kinetic"] = float(m.group(3))
        if rec:
            blocks.append(rec)
    return blocks


def _parse_work_file(path: Path) -> Tuple[float, List[List[float]]]:
    assert path.is_file(), f"Missing work file: {path}"
    rows: List[List[float]] = []
    final_work: Optional[float] = None
    for raw in path.read_text().splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith(("#", "!")):
            if line.startswith("# FINAL_WORK"):
                final_work = float(line.split()[2])
            continue
        cols = [float(tok) for tok in line.split()]
        assert len(cols) == 7
        rows.append(cols)
    assert final_work is not None and math.isfinite(final_work)
    assert rows
    return final_work, rows


def _arithmetic_topology_text(source: Path) -> str:
    """Convert geometric-rule Q topology (sqrt(Aii), sqrt(Bii)) to arithmetic rule 2."""
    text = re.sub(r"1 = vdW combination rule", "2 = vdW combination rule", source.read_text())
    pattern = (
        r"sqrt \(Aii\) ([^:]+):\n(.*?)sqrt \(Bii\) \1:\n(.*?)"
        r"(?=sqrt \(Aii\)|\s+0 = No\. of type-2)"
    )

    def convert(match: re.Match) -> str:
        a_vals = [float(x) for x in match.group(2).split()]
        b_vals = [float(x) for x in match.group(3).split()]
        radii: List[str] = []
        epsilons: List[str] = []
        for a, b in zip(a_vals, b_vals):
            if a > 0.0 and b > 0.0:
                r = (2.0 * (a / b) ** 2) ** (1.0 / 6.0) / 2.0
                eps = (b ** 4) / (4.0 * a ** 2)
                radii.append(repr(r))
                epsilons.append(repr(eps))
            else:
                radii.append("0.0")
                epsilons.append("0.0")
        return (
            f"Rmin/2 {match.group(1)}:\n"
            + " ".join(radii)
            + "\n"
            + f"epsilon {match.group(1)}:\n"
            + " ".join(epsilons)
            + "\n"
        )

    converted, count = re.subn(pattern, convert, text, flags=re.S)
    assert count == 3
    return converted


def _benzene_fep_text(
    *,
    method: str = "beutler",
    decouple_only: bool = True,
    softcore_use_max_potential: str = "off",
    charge_state2: float = 0.0,
) -> str:
    lines = [
        "[FEP]",
        "states 2",
        f"softcore_method {method}",
        f"softcore_use_max_potential {softcore_use_max_potential}",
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
        q1 = -0.115 if i <= 6 else 0.115
        q2 = charge_state2 if i <= 2 else 0.0
        lines.append(f"{i} {q1:.4f} {q2:.4f}")

    lines.append("[softcore]")
    sc_val1 = "20.0" if softcore_use_max_potential == "on" else "1"
    for i in range(1, 13):
        lines.append(f"{i} {sc_val1} 0")

    return "\n".join(lines) + "\n"


def _write_benzene_inp(
    workdir: Path,
    *,
    steps: int = 10,
    stepsize: float = 4.0,
    hmr_mass: float = 3.024,
    hmr_qatoms: Optional[str] = None,
    fast_nonbond: str = "on",
    nb_precision: str = "double",
    lrf: str = "on",
    lrf_mts: int = 1,
    lam1: float = 1.0,
    lam2: float = 0.0,
    has_fep: bool = True,
    boresch_line: Optional[str] = None,
    neq_block: Optional[str] = None,
    foreign_block: Optional[str] = None,
    solvent_block: Optional[str] = None,
    lambda_scaling: bool = False,
    output: int = 10,
    energy: int = 0,
) -> None:
    lines = [
        "[MD]",
        f"steps                     {steps}",
        f"stepsize                  {stepsize}",
        "temperature               298.0",
        "initial_temperature       298.0",
        "random_seed               314",
        "bath_coupling             10.0",
        f"hmr_mass                  {hmr_mass}",
        *(
            [f"hmr_qatoms                {hmr_qatoms}"]
            if hmr_qatoms is not None
            else []
        ),
        "constrain_solvent         on",
        "constrain_hydrogens       on",
        "constraint_algorithm      lincs settle",
        f"fast_nonbond              {fast_nonbond}",
        f"nb_precision              {nb_precision}",
        f"lrf                       {lrf}",
        f"lrf_mts                   {lrf_mts}",
    ]

    lines.extend(
        [
            "",
            "[cut_offs]",
            "solute_solute             10",
            "solute_solvent            10",
            "solvent_solvent           10",
            "q_atom                    99",
            "lrf                       99",
            "",
            "[sphere]",
            "shell_radius              18",
            "shell_force               10",
        ]
    )
    if solvent_block:
        lines.extend(["", solvent_block.strip()])

    lines.extend(
        [
            "",
            "[intervals]",
            "non_bond                  12",
            f"output                    {output}",
            f"energy                    {energy}",
            "",
            "[files]",
            "topology                  test.top",
            "final                     test.re",
        ]
    )
    if has_fep:
        lines.append("fep                       test.fep")
    if energy > 0:
        lines.append("energy                    test.en")
    if has_fep:
        lines.extend(["", "[lambdas]", f"{lam1:.6f} {lam2:.6f}"])
    if foreign_block:
        lines.extend(["", foreign_block.strip()])
    if boresch_line:
        lines.extend(["", "[boresch_restraints]", boresch_line.strip()])
    if neq_block:
        lines.extend(["", neq_block.strip()])
    if lambda_scaling:
        lines.extend(["", "[lambda_scaling]", "scaling_parameter         sigmoidal"])

    (workdir / "test.inp").write_text("\n".join(lines) + "\n")


# ---------------------------------------------------------------------------
# 1. hmr + boresch (+ AUD-026 Boresch input validation)
# ---------------------------------------------------------------------------
def test_hmr_plus_boresch_and_validation_guards(tmp_path: Path):
    run_dir = tmp_path / "hmr_boresch_ok"
    run_dir.mkdir()
    shutil.copy(BENZENE_WAT_TOP, run_dir / "test.top")
    _write_benzene_inp(
        run_dir,
        steps=20,
        stepsize=4.0,
        hmr_mass=3.024,
        has_fep=False,
        boresch_line=f"{SOLVENT_BORESCH_ATOMS}  {EQUIL_BORESCH_PARAMS}  0 1.0",
        output=10,
    )
    log = _run_qdyn(run_dir)
    assert re.search(r"HMR applied to\s+6 solute H-bonds", log)
    blocks = _parse_energy_blocks(log)
    assert len(blocks) >= 2
    assert blocks[0]["restr_solute"] >= 0.0
    assert blocks[-1]["restr_solute"] > 0.0
    assert all(math.isfinite(b["potential"]) for b in blocks)


@pytest.mark.parametrize(
    "bad_line, expected_err",
    [
        (
            f"{SOLVENT_BORESCH_ATOMS}  0.0 60.0 95.0 80.0 -60.0 70.0  50.0 100.0 100.0 100.0 100.0 100.0  0 1.0",
            "r0 must be > 0",
        ),
        (
            f"{SOLVENT_BORESCH_ATOMS}  4.26 180.0 95.0 80.0 -60.0 70.0  50.0 100.0 100.0 100.0 100.0 100.0  0 1.0",
            "strictly in (0, 180)",
        ),
        (
            f"{SOLVENT_BORESCH_ATOMS}  4.26 60.0 95.0 80.0 -60.0 70.0  -5.0 100.0 100.0 100.0 100.0 100.0  0 1.0",
            "must be >= 0",
        ),
        (
            f"1717 1717 1719 1 2 3  {SOLVENT_BORESCH_PARAMS}  0 1.0",
            "duplicate atom index",
        ),
        (
            f"1717 1718 999999 1 2 3  {SOLVENT_BORESCH_PARAMS}  0 1.0",
            "atom index out of range",
        ),
    ],
)
def test_aud026_boresch_validation_rejects_bad_inputs(
    tmp_path: Path, bad_line: str, expected_err: str
):
    bad_dir = tmp_path / "bad_boresch"
    bad_dir.mkdir()
    shutil.copy(BENZENE_WAT_TOP, bad_dir / "test.top")
    (bad_dir / "test.fep").write_text(_benzene_fep_text(method="beutler"))
    _write_benzene_inp(
        bad_dir,
        steps=2,
        stepsize=4.0,
        hmr_mass=3.024,
        boresch_line=bad_line,
    )
    log = _run_qdyn(bad_dir, expect_fail=True)
    assert expected_err in log


# ---------------------------------------------------------------------------
# 2. hmr + qsoftcore (nonlinear beutler & standard softcore + AUD-012)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "method, use_max_pot",
    [
        ("beutler", "off"),
        ("standard", "on"),
    ],
)
def test_hmr_plus_qsoftcore_runs_stably(
    tmp_path: Path, method: str, use_max_pot: str
):
    workdir = tmp_path / f"hmr_sc_{method}"
    workdir.mkdir()
    shutil.copy(BENZENE_WAT_TOP, workdir / "test.top")
    (workdir / "test.fep").write_text(
        _benzene_fep_text(
            method=method,
            softcore_use_max_potential=use_max_pot,
        )
    )
    _write_benzene_inp(
        workdir,
        steps=20,
        stepsize=4.0,
        hmr_mass=3.024,
        lam1=0.5,
        lam2=0.5,
        output=10,
    )
    log = _run_qdyn(workdir)
    assert "HMR applied to" in log
    assert "bonds involving Q-atoms" in log
    blocks = _parse_energy_blocks(log)
    assert len(blocks) >= 2
    assert all(math.isfinite(b["potential"]) and math.isfinite(b["kinetic"]) for b in blocks)


def test_hmr_qatoms_on_repartitions_q_bonds_and_4fs_stable(tmp_path: Path):
    """Opt-in hmr_qatoms=on repartitions Q-atom X-H bonds and stabilizes 4 fs MD."""
    workdir = tmp_path / "hmr_qatoms_on"
    workdir.mkdir()
    shutil.copy(BENZENE_WAT_TOP, workdir / "test.top")
    (workdir / "test.fep").write_text(_benzene_fep_text(method="beutler"))
    _write_benzene_inp(
        workdir,
        steps=50,
        stepsize=4.0,
        hmr_mass=3.024,
        hmr_qatoms="on",
        lam1=0.5,
        lam2=0.5,
        output=25,
    )
    log = _run_qdyn(workdir)
    assert "HMR include Q-atoms = on" in log
    assert re.search(r"HMR applied to\s+6 solute H-bonds", log)
    blocks = _parse_energy_blocks(log)
    assert len(blocks) >= 2
    assert all(math.isfinite(b["potential"]) and math.isfinite(b["kinetic"]) for b in blocks)


# ---------------------------------------------------------------------------
# 3. hmr + neq AND AUD-010 overlapping elec/vdw schedules with nonlinear softcore
# ---------------------------------------------------------------------------
def test_hmr_plus_neq_abfe_4fs_dynamic(tmp_path: Path):
    workdir = tmp_path / "hmr_neq_4fs"
    workdir.mkdir()
    shutil.copy(BENZENE_WAT_TOP, workdir / "test.top")
    (workdir / "test.fep").write_text(_benzene_fep_text(method="beutler"))
    _write_benzene_inp(
        workdir,
        steps=10,
        stepsize=4.0,
        hmr_mass=3.024,
        boresch_line=f"{SOLVENT_BORESCH_ATOMS}  {EQUIL_BORESCH_PARAMS}  0 1.0",
        neq_block="""[neq_abfe]
direction                 forward
work_file                 neq.work
work_interval             1
restr_schedule            0.0 1.0 0.0 1.0
elec_schedule             1.0 0.0 0.0 0.4
vdw_schedule              1.0 0.0 0.4 1.0""",
    )
    _run_qdyn(workdir)
    w_tot, rows = _parse_work_file(workdir / "neq.work")
    assert len(rows) == 10
    assert math.isfinite(w_tot)


@pytest.mark.parametrize("method", ["beutler", "gapsys"])
def test_aud010_overlapping_neq_schedules_with_nonlinear_softcore(
    tmp_path: Path, method: str
):
    """Overlapping elec/vdw windows must keep state-2 DUM uncharged (no 1/r explosion)."""
    def _static_u(sub: str, lam2: float) -> float:
        d = tmp_path / sub
        d.mkdir()
        shutil.copy(BENZENE_WAT_TOP, d / "test.top")
        (d / "test.fep").write_text(_benzene_fep_text(method=method))
        _write_benzene_inp(
            d,
            steps=1,
            stepsize=0.0,
            hmr_mass=0.0,
            lam1=1.0 - lam2,
            lam2=lam2,
            output=1,
        )
        blocks = _parse_energy_blocks(_run_qdyn(d))
        return blocks[0]["potential"]

    delta_u = _static_u(f"{method}_end", 1.0) - _static_u(f"{method}_start", 0.0)

    overlap_neq = """[neq_abfe]
direction                 {direction}
work_file                 neq.work
work_interval             1
restr_schedule            1.0 1.0 0.0 1.0
elec_schedule             1.0 0.0 0.0 1.0
vdw_schedule              1.0 0.0 0.0 1.0"""

    fwd = tmp_path / f"{method}_fwd"
    fwd.mkdir()
    shutil.copy(BENZENE_WAT_TOP, fwd / "test.top")
    (fwd / "test.fep").write_text(_benzene_fep_text(method=method))
    _write_benzene_inp(
        fwd,
        steps=10,
        stepsize=0.0,
        hmr_mass=0.0,
        lam1=1.0,
        lam2=0.0,
        neq_block=overlap_neq.format(direction="forward"),
    )
    _run_qdyn(fwd)
    w_fwd, _ = _parse_work_file(fwd / "neq.work")

    rev = tmp_path / f"{method}_rev"
    rev.mkdir()
    shutil.copy(BENZENE_WAT_TOP, rev / "test.top")
    (rev / "test.fep").write_text(_benzene_fep_text(method=method))
    _write_benzene_inp(
        rev,
        steps=10,
        stepsize=0.0,
        hmr_mass=0.0,
        lam1=0.0,
        lam2=1.0,
        neq_block=overlap_neq.format(direction="reverse"),
    )
    _run_qdyn(rev)
    w_rev, _ = _parse_work_file(rev / "neq.work")

    assert w_fwd == pytest.approx(delta_u, abs=0.02)
    assert w_rev == pytest.approx(-w_fwd, abs=1e-8)


# ---------------------------------------------------------------------------
# 4. VDW_ARITHMETIC + fast_nonbond fallback parity (AUD-006)
# ---------------------------------------------------------------------------
def test_vdw_arithmetic_fast_nonbond_fallback_parity(tmp_path: Path):
    arith_top = _arithmetic_topology_text(BENZENE_WAT_TOP)
    energies: Dict[str, List[Dict[str, float]]] = {}

    for mode, prec in [("off", "double"), ("on", "double"), ("on", "mixed")]:
        d = tmp_path / f"arith_{mode}_{prec}"
        d.mkdir()
        (d / "test.top").write_text(arith_top)
        _write_benzene_inp(
            d,
            steps=20,
            stepsize=2.0,
            hmr_mass=0.0,
            fast_nonbond=mode,
            nb_precision=prec,
            has_fep=False,
            output=10,
        )
        energies[f"{mode}_{prec}"] = _parse_energy_blocks(_run_qdyn(d))

    ref = energies["off_double"]
    for key in ("on_double", "on_mixed"):
        got = energies[key]
        assert len(got) == len(ref)
        for idx, (b_ref, b_got) in enumerate(zip(ref, got)):
            for field in ("pp_el", "pp_vdw", "ww_el", "ww_vdw", "pw_el", "pw_vdw", "lrf", "potential"):
                assert b_got[field] == pytest.approx(b_ref[field], abs=0.05), (
                    f"{key} step-block {idx} {field}: {b_got[field]} vs {b_ref[field]}"
                )


# ---------------------------------------------------------------------------
# 5. lrf_mts + fast_nonbond caching parity (AUD-007)
# ---------------------------------------------------------------------------
def test_lrf_mts_fast_nonbond_uses_cache_and_matches_step0(tmp_path: Path):
    def _run_ala(sub: str, *, fast_nb: str, lrf_mts: int) -> List[Dict[str, float]]:
        d = tmp_path / sub
        d.mkdir()
        shutil.copy(ALA_WAT_TOP, d / "ala_wat.top")
        (d / "test.inp").write_text(
            f"""[MD]
steps                     2
stepsize                  2.0
temperature               298.0
initial_temperature       298.0
random_seed               971
bath_coupling             10.0
shake_solvent             on
shake_hydrogens           off
fast_nonbond              {fast_nb}
nb_precision              double
lrf                       on
lrf_mts                   {lrf_mts}

[cut_offs]
solute_solute             10
solute_solvent            10
solvent_solvent           10
q_atom                    99
lrf                       99

[intervals]
non_bond                  25
output                    1

[files]
topology                  ala_wat.top
final                     test.re
"""
        )
        return _parse_energy_blocks(_run_qdyn(d))

    fast_mts1 = _run_ala("fast_mts1", fast_nb="on", lrf_mts=1)
    fast_mts2 = _run_ala("fast_mts2", fast_nb="on", lrf_mts=2)
    leg_mts2 = _run_ala("leg_mts2", fast_nb="off", lrf_mts=2)

    # Step 0 must match lrf_mts=1 and legacy lrf_mts=2
    assert fast_mts2[0]["lrf"] == pytest.approx(fast_mts1[0]["lrf"], abs=1e-12)
    assert fast_mts2[0]["lrf"] == pytest.approx(leg_mts2[0]["lrf"], abs=1e-12)
    # Odd step 1 must hit the LRF MTS cache (matching step 0 & legacy lrf_mts=2 step 1)
    assert fast_mts2[1]["lrf"] == pytest.approx(fast_mts2[0]["lrf"], abs=1e-12)
    assert fast_mts2[1]["lrf"] == pytest.approx(leg_mts2[1]["lrf"], abs=1e-12)


# ---------------------------------------------------------------------------
# 6. AUD-011: ipsi=1 vs ipsi=0 Boresch restraint weighting in [neq_abfe]
# ---------------------------------------------------------------------------
def test_aud011_ipsi1_boresch_neq_matches_ipsi0(tmp_path: Path):
    neq_block = """[neq_abfe]
direction                 forward
work_file                 neq.work
work_interval             1
restr_schedule            0.2 0.8 0.0 1.0
elec_schedule             1.0 0.0 0.0 0.4
vdw_schedule              1.0 0.0 0.4 1.0"""

    results: Dict[int, Tuple[float, List[Dict[str, float]]]] = {}
    for ipsi in (0, 1):
        d = tmp_path / f"ipsi_{ipsi}"
        d.mkdir()
        shutil.copy(BENZENE_WAT_TOP, d / "test.top")
        (d / "test.fep").write_text(_benzene_fep_text(method="beutler"))
        _write_benzene_inp(
            d,
            steps=10,
            stepsize=0.0,
            hmr_mass=0.0,
            boresch_line=f"{SOLVENT_BORESCH_ATOMS}  {SOLVENT_BORESCH_PARAMS}  {ipsi} 1.0",
            neq_block=neq_block,
            output=1,
        )
        blocks = _parse_energy_blocks(_run_qdyn(d))
        w_tot, _ = _parse_work_file(d / "neq.work")
        results[ipsi] = (w_tot, blocks)

    w0, b0 = results[0]
    w1, b1 = results[1]
    assert w1 == pytest.approx(w0, abs=1e-12)
    assert b1[0]["restr_solute"] == pytest.approx(b0[0]["restr_solute"], abs=1e-6)
    assert b1[-1]["restr_solute"] == pytest.approx(b0[-1]["restr_solute"], abs=1e-6)


# ---------------------------------------------------------------------------
# 7. AUD-013: perstate_born + wpol_born & [foreign_lambdas] + NEQ fail-closed
# ---------------------------------------------------------------------------
def test_aud013_born_and_foreign_lambda_guards(tmp_path: Path):
    # (a) standard softcore must still reject perstate_born_correction on + charge_correction on
    born_dir = tmp_path / "std_born_conflict"
    born_dir.mkdir()
    shutil.copy(BENZENE_WAT_TOP, born_dir / "test.top")
    (born_dir / "test.fep").write_text(
        _benzene_fep_text(method="standard", charge_state2=-0.5)
    )
    _write_benzene_inp(
        born_dir,
        steps=2,
        stepsize=2.0,
        hmr_mass=0.0,
        solvent_block="""[solvent]
polarization              on
charge_correction         on
polarization_adaptation   off
polarization_zero_offsets on
perstate_born_correction  on
born_dielectric           80.0""",
    )
    log_born = _run_qdyn(born_dir, expect_fail=True)
    assert "requires charge_correction off" in log_born

    # (b) [foreign_lambdas] + Boresch + lambda_scaling on must fail in get_fep
    fhe_dir = tmp_path / "fhe_boresch_neq"
    fhe_dir.mkdir()
    shutil.copy(BENZENE_WAT_TOP, fhe_dir / "test.top")
    (fhe_dir / "test.fep").write_text(_benzene_fep_text(method="standard"))
    _write_benzene_inp(
        fhe_dir,
        steps=4,
        stepsize=2.0,
        hmr_mass=0.0,
        lambda_scaling=True,
        energy=1,
        foreign_block="[foreign_lambdas]\n0.5",
        boresch_line=f"{SOLVENT_BORESCH_ATOMS}  {SOLVENT_BORESCH_PARAMS}  0 1.0",
    )
    log_fhe = _run_qdyn(fhe_dir, expect_fail=True)
    assert "[foreign_lambdas] does not yet support NEQ lambda scaling" in log_fhe


# ---------------------------------------------------------------------------
# 8. MPI + ABFE / HMR / non-FEP / equilibrium_simulation guard (Q_TEST_MPI=1)
# ---------------------------------------------------------------------------
@pytest.mark.skipif(
    os.environ.get("Q_TEST_MPI") != "1",
    reason="set Q_TEST_MPI=1 to run MPI regression tests",
)
def test_mpi_abfe_hmr_and_nstates0_and_neq_guard(tmp_path: Path):
    # (a) Non-FEP (nstates == 0) + HMR serial vs MPI parity (AUD-008 QATOM guard)
    ser0 = tmp_path / "mpi_nstates0_ser"
    mpi0 = tmp_path / "mpi_nstates0_mpi"
    for d in (ser0, mpi0):
        d.mkdir()
        shutil.copy(BENZENE_WAT_TOP, d / "test.top")
        _write_benzene_inp(
            d,
            steps=6,
            stepsize=4.0,
            hmr_mass=3.024,
            has_fep=False,
            output=6,
        )
    b_ser0 = _parse_energy_blocks(_run_qdyn(ser0, mpi=False))
    b_mpi0 = _parse_energy_blocks(_run_qdyn(mpi0, mpi=True, nprocs=2))
    assert b_mpi0[-1]["potential"] == pytest.approx(b_ser0[-1]["potential"], abs=0.02)

    # (b) [neq_abfe] + Boresch(ipsi=1) + HMR serial vs MPI parity
    neq_block = """[neq_abfe]
direction                 forward
work_file                 neq.work
work_interval             1
restr_schedule            0.2 0.8 0.0 1.0
elec_schedule             1.0 0.0 0.0 0.4
vdw_schedule              1.0 0.0 0.4 1.0"""
    ser1 = tmp_path / "mpi_neq_ser"
    mpi1 = tmp_path / "mpi_neq_mpi"
    for d in (ser1, mpi1):
        d.mkdir()
        shutil.copy(BENZENE_WAT_TOP, d / "test.top")
        (d / "test.fep").write_text(_benzene_fep_text(method="beutler"))
        _write_benzene_inp(
            d,
            steps=6,
            stepsize=4.0,
            hmr_mass=3.024,
            boresch_line=f"{SOLVENT_BORESCH_ATOMS}  {EQUIL_BORESCH_PARAMS}  1 1.0",
            neq_block=neq_block,
            output=6,
        )
    _run_qdyn(ser1, mpi=False)
    _run_qdyn(mpi1, mpi=True, nprocs=2)
    w_ser1, _ = _parse_work_file(ser1 / "neq.work")
    w_mpi1, _ = _parse_work_file(mpi1 / "neq.work")
    assert w_mpi1 == pytest.approx(w_ser1, abs=1e-3)

    # (c) [lambda_scaling] NEQ under MPI must abort cleanly via equilibrium_simulation broadcast
    bad_mpi = tmp_path / "mpi_lambda_scaling_guard"
    bad_mpi.mkdir()
    shutil.copy(BENZENE_WAT_TOP, bad_mpi / "test.top")
    (bad_mpi / "test.fep").write_text(_benzene_fep_text(method="standard"))
    _write_benzene_inp(
        bad_mpi,
        steps=4,
        stepsize=2.0,
        hmr_mass=0.0,
        lambda_scaling=True,
    )
    log_bad = _run_qdyn(bad_mpi, mpi=True, nprocs=2, expect_fail=True)
    assert "lambda_scaling (NEQ) must run serially" in log_bad
