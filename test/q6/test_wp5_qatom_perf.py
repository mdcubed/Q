"""Acceptance tests for WP5: PERF-3 (Q-atom nonlinear kernels), PERF-4 (foreign work),
PERF-5 (fused NEQ-ABFE step work), and F8 (Crooks switch-then-propagate).

All fixtures are public topologies under test/data/topology (ala_wat25.top,
benzene-water.top, benzene-vacuum.top).
"""

from __future__ import annotations

import os
import re
import shutil
import struct
import subprocess
from pathlib import Path

import numpy as np
import pytest

from QligFEP.analyze_fhe import read_fhe
from QligFEP.CLI.qabfe_cli import build_setup_parser
from QligFEP.qabfe.setup import QABFEConfig, QABFESetup

PROJECT_ROOT = Path(__file__).resolve().parents[2]
Q6_SRC = PROJECT_ROOT / "src" / "q6"
QDYN = Path(os.environ.get("QDYN", str(Q6_SRC / "qdyn")))
ALA25_TOP = PROJECT_ROOT / "test" / "data" / "topology" / "ala_wat25.top"
BENZ_WAT_TOP = PROJECT_ROOT / "test" / "data" / "topology" / "benzene-water.top"
BENZ_VAC_TOP = PROJECT_ROOT / "test" / "data" / "topology" / "benzene-vacuum.top"

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        not QDYN.is_file(),
        reason="qdyn must be compiled in src/q6 (or set QDYN env var)",
    ),
]

LAMBDAS_21 = [
    0.0, 0.1, 0.2, 0.3, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65,
    0.7, 0.75, 0.8, 0.85, 0.88, 0.91, 0.94, 0.96, 0.98, 0.99, 1.0,
]

SOLVENT_BORESCH_ATOMS = "1717 1718 1719 1 2 3"
SOLVENT_BORESCH_PARAMS = "4.26 60.0 95.0 80.0 -60.0 70.0  50.0 100.0 100.0 100.0 100.0 100.0"


def _to_arithmetic_topology(top_text: str) -> str:
    text = re.sub(r"1 = vdW combination rule", "2 = vdW combination rule", top_text)
    pattern = (
        r"sqrt \(Aii\) ([^:]+):\n(.*?)sqrt \(Bii\) \1:\n(.*?)"
        r"(?=sqrt \(Aii\)|\s+0 = No\. of type-2)"
    )

    def convert(match: re.Match) -> str:
        a = np.fromstring(match[2], sep=" ")
        b = np.fromstring(match[3], sep=" ")
        radius = np.zeros_like(a)
        epsilon = np.zeros_like(b)
        real = (a > 0) & (b > 0)
        radius[real] = (2.0 * (a[real] / b[real]) ** 2) ** (1.0 / 6.0) / 2.0
        epsilon[real] = b[real] ** 4 / (4.0 * a[real] ** 2)
        return (
            f"Rmin/2 {match[1]}:\n" + " ".join(map(str, radius)) + "\n"
            + f"epsilon {match[1]}:\n" + " ".join(map(str, epsilon)) + "\n"
        )

    converted, count = re.subn(pattern, convert, text, flags=re.S)
    assert count == 3
    return converted


def _make_fep(
    nq: int,
    *,
    method: str = "beutler",
    rule: str = "arithmetic",
    dual_state: bool = False,
    decouple_only: bool = False,
) -> str:
    if rule == "geometric":
        c_line = "C  1059.13  23.67  0 0  748.92  16.74  12.011"
        h_line = "H    69.58   4.91  0 0   49.20   3.47   1.008"
        d_line = "DUM   0.00   0.00  0 0    0.00   0.00   1.008"
    else:
        c_line = "C   1.90  0.10  0 0  1.90  0.05  12.011"
        h_line = "H   1.20  0.02  0 0  1.20  0.01   1.008"
        d_line = "DUM 0.00  0.00  0 0  0.00  0.00   1.008"
    lines = [
        "[FEP]",
        "states 2",
        f"softcore_method {method}",
        "softcore_use_max_potential off",
    ]
    if decouple_only:
        lines.append("decouple_only on")
    lines.append("[atoms]")
    for i in range(1, nq + 1):
        lines.append(f"{i} {i}")
    lines += ["[atom_types]", c_line, h_line, d_line, "[change_atoms]"]
    for i in range(1, nq + 1):
        t = "C" if i % 2 == 1 else "H"
        if dual_state and i > nq // 2:
            lines.append(f"{i} DUM {t}")
        else:
            lines.append(f"{i} {t} DUM")
    lines.append("[change_charges]")
    for i in range(1, nq + 1):
        q = -0.15 if i % 2 == 1 else 0.15
        if dual_state and i > nq // 2:
            lines.append(f"{i} 0.0000 {q:.4f}")
        else:
            lines.append(f"{i} {q:.4f} 0.0000")
    lines.append("[softcore]")
    for i in range(1, nq + 1):
        if dual_state and i > nq // 2:
            lines.append(f"{i} 0 1")
        else:
            lines.append(f"{i} 1 0")
    return "\n".join(lines) + "\n"


def _read_restart_re(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Read Q6 unformatted Fortran restart file (x and v float64 arrays)."""
    data = path.read_bytes()
    off = 0
    records = []
    while off + 4 <= len(data):
        (nbytes,) = struct.unpack_from("<i", data, off)
        off += 4
        payload = data[off : off + nbytes]
        off += nbytes
        (nbytes2,) = struct.unpack_from("<i", data, off)
        assert nbytes == nbytes2
        off += 4
        records.append(payload)
    x_arr = np.frombuffer(records[0][4:], dtype="<f8").copy()
    v_arr = np.frombuffer(records[1][4:], dtype="<f8").copy()
    return x_arr, v_arr


def _read_en_records(en_path: Path, nstates: int = 2) -> dict[str, np.ndarray]:
    """Read Q6 binary .en records (int32 state + 15 float64 fields per state)."""
    raw = en_path.read_bytes()
    fields = (
        "lambda", "total", "q_bond", "q_angle", "q_torsion", "q_improper",
        "qx_el", "qx_vdw", "qq_el", "qq_vdw", "qp_el", "qp_vdw",
        "qw_el", "qw_vdw", "restraint",
    )
    per_frame: list[dict[str, float] | None] = [None] * nstates
    frames: list[list[dict[str, float]]] = []
    offset = 0
    while offset + 4 <= len(raw):
        reclen = struct.unpack_from("<i", raw, offset)[0]
        if offset + 8 + reclen > len(raw):
            break
        if reclen >= 124:
            state = struct.unpack_from("<i", raw, offset + 4)[0]
            vals = struct.unpack_from("<15d", raw, offset + 8)
            if 1 <= state <= nstates:
                per_frame[state - 1] = dict(zip(fields, vals))
                if state == nstates and all(r is not None for r in per_frame):
                    frames.append(per_frame)  # type: ignore[arg-type]
                    per_frame = [None] * nstates
        offset += 8 + reclen
    assert frames, f"No EQ records found in {en_path}"
    return {
        k: np.asarray([[frame[s][k] for s in range(nstates)] for frame in frames], dtype=float)
        for k in fields
    }


def _parse_work_file(path: Path) -> tuple[float, np.ndarray]:
    rows = []
    final_work = None
    for raw in path.read_text().splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith("#"):
            if line.startswith("# FINAL_WORK"):
                final_work = float(line.split()[2])
            continue
        rows.append([float(t) for t in line.split()])
    assert final_work is not None and np.isfinite(final_work)
    return final_work, np.asarray(rows, dtype=float)


def _run_qdyn(workdir: Path, inp_text: str, *, binary: Path = QDYN, timeout: int = 180) -> str:
    (workdir / "md.inp").write_text(inp_text)
    res = subprocess.run(
        [str(binary), "md.inp"],
        cwd=str(workdir),
        capture_output=True,
        text=True,
        errors="replace",
        timeout=timeout,
    )
    out = res.stdout + res.stderr
    assert res.returncode == 0, f"qdyn failed in {workdir}:\n{out[-3000:]}"
    assert "terminated normally" in out, f"qdyn abnormal termination:\n{out[-3000:]}"
    return out


# ---------------------------------------------------------------------------
# 1. Direct Fortran unit verification of PERF-3/4 qsoftcore helpers
# ---------------------------------------------------------------------------


def test_qsoftcore_direct_r6_r2_and_gapsys_r_parity(tmp_path: Path):
    """Verify new Beutler R^6/R^2 and Gapsys r helpers match reference evaluators <= 1e-13 rel."""
    gfortran = shutil.which("gfortran")
    if gfortran is None:
        pytest.skip("gfortran not found in PATH")

    driver = tmp_path / "test_wp5_sc_driver.f90"
    driver.write_text(
        """program test_wp5_sc_driver
  use qsoftcore
  implicit none
  real(8), parameter :: ws(5) = (/ 0.0_8, 0.0001_8, 0.5_8, 0.9999_8, 1.0_8 /)
  real(8), parameter :: rs(5) = (/ 0.05_8, 0.5_8, 2.0_8, 3.5_8, 12.0_8 /)
  real(8) :: sig, eps, c12, c6, qq, alpha_lj, alpha_c, w, r, r2, r6
  real(8) :: rlj, rq, rlj_g, rq_g, rsc6, rsc2, u1, dv1, u2, dv2, ue, ug1, ug2, err, worst
  logical :: ov1, ov2
  integer :: iw, ir

  sig = 3.2_8; eps = 0.25_8; qq = -18.5_8
  c12 = 4.0_8 * eps * sig**12
  c6  = 4.0_8 * eps * sig**6
  alpha_lj = 0.5_8; alpha_c = 10.0_8
  worst = 0.0_8

  do iw = 1, size(ws)
    w = ws(iw)
    rlj  = beutler_lj_radius(alpha_lj, sig, 1.0_8 - w)
    rq   = beutler_coulomb_radius(alpha_c, 1.0_8 - w)
    rsc6 = alpha_lj * (sig**6) * (1.0_8 - w)**2
    rsc2 = alpha_c * (1.0_8 - w)**2
    do ir = 1, size(rs)
      r = rs(ir); r2 = r*r; r6 = r2*r2*r2
      call eval_beutler_lj(c12, c6, rlj, r2, u1, dv1, ov1)
      call eval_beutler_lj_r6(c12, c6, rsc6, r2, u2, dv2, ov2)
      ue = beutler_lj_energy_r6(c12, c6, rsc6, r6)
      err = max(abs(u2 - u1)/max(1.0_8, abs(u1)), abs(dv2 - dv1)/max(1.0_8, abs(dv1)), &
                abs(ue - u1)/max(1.0_8, abs(u1)))
      worst = max(worst, err)

      call eval_beutler_coulomb(qq, rq, r2, u1, dv1, ov1)
      call eval_beutler_coulomb_r2(qq, rsc2, r2, u2, dv2, ov2)
      ue = beutler_coulomb_energy_r2(qq, rsc2, r2)
      err = max(abs(u2 - u1)/max(1.0_8, abs(u1)), abs(dv2 - dv1)/max(1.0_8, abs(dv1)), &
                abs(ue - u1)/max(1.0_8, abs(u1)))
      worst = max(worst, err)

      rlj_g = gapsys_lj_radius(GAPSYS_ALPHA_LJ_DEFAULT, sig, 1.0_8 - w)
      rq_g  = gapsys_coulomb_radius(GAPSYS_ALPHA_Q_ANGSTROM_DEFAULT, GAPSYS_SIGMA_Q_DEFAULT, 0.3_8, -0.834_8, 1.0_8 - w)
      ug1 = gapsys_lj_energy(c12, c6, rlj_g, r2)
      ug2 = gapsys_lj_energy_r(c12, c6, rlj_g, r2, r)
      worst = max(worst, abs(ug2 - ug1)/max(1.0_8, abs(ug1)))
      ug1 = gapsys_coulomb_energy(qq, rq_g, r2)
      ug2 = gapsys_coulomb_energy_r(qq, rq_g, r2, r)
      worst = max(worst, abs(ug2 - ug1)/max(1.0_8, abs(ug1)))
    end do
  end do

  write(*,'(a,es12.4)') 'WORST_REL=', worst
  if (worst > 1.0e-13_8) stop 1
  write(*,'(a)') 'PASS'
end program test_wp5_sc_driver
"""
    )
    exe = tmp_path / "test_wp5_sc_driver"
    comp = subprocess.run(
        [gfortran, "-ffree-line-length-none", "-O3", str(Q6_SRC / "qsoftcore.f90"), str(driver), "-o", str(exe)],
        cwd=str(tmp_path),
        capture_output=True,
        text=True,
    )
    assert comp.returncode == 0, comp.stderr
    run = subprocess.run([str(exe)], cwd=str(tmp_path), capture_output=True, text=True)
    assert run.returncode == 0 and "PASS" in run.stdout, run.stdout + run.stderr


# ---------------------------------------------------------------------------
# 2. PERF-3 & PERF-4: EQ(:)%qp/%qw parity (<= 1e-12 rel) + .fhe validate (<= 1e-10)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("rule", ["arithmetic", "geometric"])
@pytest.mark.parametrize("method", ["beutler", "gapsys"])
@pytest.mark.parametrize("dual_state", [False, True])
def test_perf3_perf4_qatom_and_foreign_validate_parity(
    tmp_path: Path, rule: str, method: str, dual_state: bool
):
    """Verify EQ(:)%qp/%qw parity (<= 1e-12 rel) and 21-target .fhe validate parity (<= 1e-10 kcal/mol)."""
    top_txt = ALA25_TOP.read_text() if rule == "geometric" else _to_arithmetic_topology(ALA25_TOP.read_text())
    fep_txt = _make_fep(16, method=method, rule=rule, dual_state=dual_state)
    foreign_block = "[foreign_lambdas]\n" + "\n".join(f"{w:.3f}" for w in LAMBDAS_21) + "\n"

    def build_inp(fast_nb: str, fmode: str) -> str:
        return f"""[MD]
steps                     2
stepsize                  0.0
temperature               298.0
initial_temperature       298.0
random_seed               123
bath_coupling             100.0
constrain_solvent         on
constrain_hydrogens       on
constraint_algorithm      lincs settle
lrf                       on
fast_nonbond              {fast_nb}
nb_precision              double
foreign_hamiltonian_mode  {fmode}

[cut-offs]
solute_solute             10
solute_solvent            10
solvent_solvent           10
q_atom                    99
lrf                       99

[sphere]
shell_radius              25
shell_force               10

[intervals]
non_bond                  25
output                    1
energy                    1

[files]
topology                  test.top
fep                       test.fep
final                     test.re
energy                    test.en

[lambdas]
0.5 0.5

{foreign_block}"""

    # Run with foreign_hamiltonian_mode validate (compares optimized correction vs direct oracle)
    d_val = tmp_path / "val"
    d_val.mkdir()
    (d_val / "test.top").write_text(top_txt)
    (d_val / "test.fep").write_text(fep_txt)
    out_val = _run_qdyn(d_val, build_inp("on", "validate"))

    m = re.search(r"Foreign correction/direct max abs work difference:\s*([0-9.eEdD+-]+)", out_val)
    assert m, f"Missing foreign work validation line in output:\n{out_val[-2000:]}"
    max_fhe_diff = float(m.group(1).replace("D", "E"))
    assert max_fhe_diff <= 1.0e-10, f"Foreign work validate diff {max_fhe_diff} > 1e-10"

    # Also compare fast_nonbond on vs off EQ(:)%qp, %qw, %total and .fhe
    d_off = tmp_path / "off"
    d_off.mkdir()
    (d_off / "test.top").write_text(top_txt)
    (d_off / "test.fep").write_text(fep_txt)
    _run_qdyn(d_off, build_inp("off", "correction"))

    en_on = _read_en_records(d_val / "test.en", nstates=2)
    en_off = _read_en_records(d_off / "test.en", nstates=2)
    for key in ("qp_el", "qp_vdw", "qw_el", "qw_vdw", "qq_el", "qq_vdw", "total"):
        a, b = en_on[key][0], en_off[key][0]
        rel = float(np.max(np.abs(a - b) / np.maximum(1.0, np.abs(a))))
        assert rel <= 1.0e-12, f"{key} fast_nonbond on vs off rel diff {rel} > 1e-12"

    fhe_on = read_fhe(d_val / "test.en.fhe").values
    fhe_off = read_fhe(d_off / "test.en.fhe").values
    np.testing.assert_allclose(fhe_on, fhe_off, atol=1.0e-10, rtol=0.0)


# ---------------------------------------------------------------------------
# 3. PERF-5 + F8: NEQ fast_nonbond parity (<= 1e-9) & switch-then-propagate
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("method", ["beutler", "gapsys"])
@pytest.mark.parametrize("direction", ["forward", "reverse"])
def test_perf5_neq_fast_nonbond_parity(tmp_path: Path, method: str, direction: str):
    """Verify fused NEQ-ABFE work matches between fast_nonbond on (double) and off to <= 1e-9 kcal/mol."""
    lam2 = 0.0 if direction == "forward" else 1.0
    fep_txt = _make_fep(12, method=method, rule="geometric", dual_state=False, decouple_only=True)
    top_txt = BENZ_WAT_TOP.read_text()

    def build_inp(fast_nb: str) -> str:
        return f"""[MD]
steps                     20
stepsize                  0.5
temperature               298.0
initial_temperature       298.0
random_seed               321
bath_coupling             100.0
constrain_solvent         on
constrain_hydrogens       on
constraint_algorithm      lincs settle
lrf                       on
fast_nonbond              {fast_nb}
nb_precision              double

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
non_bond                  5
output                    10
energy                    0

[files]
topology                  test.top
fep                       test.fep
final                     test.re

[lambdas]
{1.0 - lam2:.6f} {lam2:.6f}

[boresch_restraints]
{SOLVENT_BORESCH_ATOMS}  {SOLVENT_BORESCH_PARAMS}  0 1.000000

[neq_abfe]
direction                 {direction}
work_file                 neq.work
work_interval             1
restr_schedule            0.0 1.0 0.0 1.0
elec_schedule             1.0 0.0 0.0 0.4
vdw_schedule              1.0 0.0 0.4 1.0
"""

    d_on = tmp_path / "on"
    d_off = tmp_path / "off"
    for d, flag in ((d_on, "on"), (d_off, "off")):
        d.mkdir()
        (d / "test.top").write_text(top_txt)
        (d / "test.fep").write_text(fep_txt)
        _run_qdyn(d, build_inp(flag))

    w_on, data_on = _parse_work_file(d_on / "neq.work")
    w_off, data_off = _parse_work_file(d_off / "neq.work")
    assert abs(w_on) > 0.1
    assert abs(w_on - w_off) <= 1.0e-9, f"NEQ fast_nonbond diff {abs(w_on - w_off)} > 1e-9"
    np.testing.assert_allclose(data_on, data_off, atol=1.0e-9, rtol=0.0)


@pytest.mark.parametrize("method", ["beutler", "gapsys"])
def test_f8_crooks_switch_then_propagate_forces(tmp_path: Path, method: str):
    """F8: Verify 1-step NEQ-ABFE propagates x_0 -> x_1 under lambda_1 forces, NOT lambda_0."""
    top_txt = BENZ_WAT_TOP.read_text()
    fep_txt = _make_fep(12, method=method, rule="geometric", dual_state=False, decouple_only=True)

    def plain_inp(lam2: float, boresch_lam: float) -> str:
        return f"""[MD]
steps                     1
stepsize                  0.5
temperature               298.0
initial_temperature       298.0
random_seed               123
bath_coupling             100.0
constrain_solvent         on
constrain_hydrogens       on
constraint_algorithm      lincs settle
lrf                       on
fast_nonbond              on
nb_precision              double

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
non_bond                  25
output                    1
energy                    0

[files]
topology                  test.top
fep                       test.fep
final                     test.re

[lambdas]
{1.0 - lam2:.6f} {lam2:.6f}

[boresch_restraints]
{SOLVENT_BORESCH_ATOMS}  {SOLVENT_BORESCH_PARAMS}  0 {boresch_lam:.6f}
"""

    neq_inp = plain_inp(0.0, 1.0) + """
[neq_abfe]
direction                 forward
work_file                 neq.work
work_interval             1
restr_schedule            0.0 1.0 0.0 1.0
elec_schedule             1.0 0.0 0.0 1.0
vdw_schedule              1.0 0.0 0.0 1.0
"""

    d_neq = tmp_path / "neq"
    d_lam0 = tmp_path / "lam0"
    d_lam1 = tmp_path / "lam1"
    for d, txt in ((d_neq, neq_inp), (d_lam0, plain_inp(0.0, 0.0)), (d_lam1, plain_inp(1.0, 1.0))):
        d.mkdir()
        (d / "test.top").write_text(top_txt)
        (d / "test.fep").write_text(fep_txt)
        _run_qdyn(d, txt)

    x_neq, v_neq = _read_restart_re(d_neq / "test.re")
    x_l0, v_l0 = _read_restart_re(d_lam0 / "test.re")
    x_l1, v_l1 = _read_restart_re(d_lam1 / "test.re")

    # Under F8 (switch lambda_0 -> lambda_1, then propagate under lambda_1):
    # x_neq and v_neq MUST match lambda_1 to machine precision and clearly differ from lambda_0!
    diff_x_l1 = float(np.max(np.abs(x_neq - x_l1)))
    diff_v_l1 = float(np.max(np.abs(v_neq - v_l1)))
    diff_x_l0 = float(np.max(np.abs(x_neq - x_l0)))
    assert diff_x_l1 <= 1.0e-12, f"F8 failed: x_neq deviated from lambda_1 by {diff_x_l1}"
    assert diff_v_l1 <= 1.0e-12, f"F8 failed: v_neq deviated from lambda_1 by {diff_v_l1}"
    assert diff_x_l0 > 1.0e-4, f"Expected lambda_1 propagation to differ from lambda_0 (got {diff_x_l0})"


# ---------------------------------------------------------------------------
# 4. PERF-4 CLI/setup flag: --foreign-targets {all,adjacent}
# ---------------------------------------------------------------------------


def test_foreign_targets_cli_and_setup_rendering(tmp_path: Path):
    """Verify --foreign-targets defaults to 'all' (MBAR preserved) and supports 'adjacent' (k+/-1)."""
    parser = build_setup_parser()
    args_default = parser.parse_args(["--ligand", "lig.sdf", "-o", str(tmp_path)])
    assert args_default.foreign_targets == "all"

    args_adj = parser.parse_args(["--ligand", "lig.sdf", "-o", str(tmp_path), "--foreign-targets", "adjacent"])
    assert args_adj.foreign_targets == "adjacent"

    # Verify QABFESetup stage window rendering for 'all' vs 'adjacent'
    dummy_pdb = tmp_path / "lig.pdb"
    dummy_pdb.write_text(
        "ATOM      1  C1  LIG     1       0.000   0.000   0.000  1.00  0.00           C\nEND\n"
    )
    (tmp_path / "lig.lib").write_text("{LIG}\n[atoms]\n1 C1 c 0.0\n")
    dummy_prm = tmp_path / "lig.prm"
    dummy_prm.write_text("[options]\n")
    lig_atoms = [{"name": "C1", "type": "c", "charge": 0.0}]
    lambdas = [0.0, 0.25, 0.5, 0.75, 1.0]
    for mode, expected_counts in (("all", [5, 5, 5, 5, 5]), ("adjacent", [1, 2, 2, 2, 1])):
        cfg = QABFEConfig(
            ligand_pdb=dummy_pdb,
            out_dir=tmp_path / mode,
            mode="hydration",
            foreign_targets=mode,
            vdw_lambdas=lambdas,
            dry_run=True,
        )
        setup = QABFESetup(cfg)
        stage_dir = tmp_path / mode / "stage_vdw"
        setup._write_stage_files(
            stage_dir=stage_dir,
            stage_kind="vdw",
            lambdas=lambdas,
            leg_name="water",
            lig_atoms=lig_atoms,
            lig_serials=[1],
            fep_vdw_lines=["c  1.9 0.1 0 0 1.9 0.05 12.011"],
            merged_pdb_path=dummy_pdb,
            merged_prm_path=dummy_prm,
            center=np.zeros(3),
            solvate_cmd="boundary sphere 0 0 0 25",
            solute_density=0.0,
            cwt_serials=None,
            cwt_info=None,
            boresch_params=None,
        )
        for idx, l2 in enumerate(lambdas):
            l2_s = f"{l2:.3f}"
            l1_s = f"{1.0 - l2:.3f}"
            stem = f"md_{l1_s.replace('.', '')}_{l2_s.replace('.', '')}"
            inp_txt = (stage_dir / "inputfiles" / f"{stem}.inp").read_text()
            m = re.search(r"\[foreign_lambdas\]\n(.*?)\n\n", inp_txt, flags=re.S)
            assert m, f"Missing [foreign_lambdas] in {stem}.inp"
            targets = [line.strip() for line in m.group(1).splitlines() if line.strip()]
            assert len(targets) == expected_counts[idx]
            if mode == "adjacent":
                expected_targets = [
                    f"{lambdas[j]:.3f}" for j in (idx - 1, idx + 1) if 0 <= j < len(lambdas)
                ]
                assert targets == expected_targets

    with pytest.raises(ValueError, match="foreign_targets"):
        cfg_bad = QABFEConfig(
            ligand_pdb=dummy_pdb,
            out_dir=tmp_path / "bad",
            mode="hydration",
            foreign_targets="invalid",  # type: ignore[arg-type]
            dry_run=True,
        )
        QABFESetup(cfg_bad)._write_stage_files(
            stage_dir=tmp_path / "bad" / "stage_vdw",
            stage_kind="vdw",
            lambdas=lambdas,
            leg_name="water",
            lig_atoms=lig_atoms,
            lig_serials=[1],
            fep_vdw_lines=["c  1.9 0.1 0 0 1.9 0.05 12.011"],
            merged_pdb_path=dummy_pdb,
            merged_prm_path=dummy_prm,
            center=np.zeros(3),
            solvate_cmd="boundary sphere 0 0 0 25",
            solute_density=0.0,
            cwt_serials=None,
            cwt_info=None,
            boresch_params=None,
        )
