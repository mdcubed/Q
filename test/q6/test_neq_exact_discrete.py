"""Tests for [lambda_scaling] neq_work_convention (exact_discrete vs q_legacy)."""

from __future__ import annotations

import math
import os
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from _qio import read_en_records
from test_foreign_work import ROOT, arithmetic_topology, geometric_carbon

Q6_SRC = ROOT / "src" / "q6"
Q6_OBJ = Q6_SRC / "obj"
QDYN = Path(os.environ.get("QDYN", str(Q6_SRC / "bin" / "q6" / "qdyn")))
if not QDYN.is_file():
    QDYN = Q6_SRC / "qdyn"

BOLTZ_KCAL = 0.001986


def _require_qdyn() -> Path:
    if not QDYN.is_file():
        pytest.skip("qdyn binary not built")
    return QDYN


def _write_benzene_neq_case(
    workdir: Path,
    *,
    method: str = "gapsys",
    rule: str = "arithmetic",
    solvent: bool = False,
    lam1: float = 1.0,
    lam2: float = 0.0,
    scaling: str = "sigmoidal",
    work_convention: str | None = None,
    steps: int = 10,
    stepsize: float = 0.0,
    temperature: float = 300.0,
    output: int = 1,
    energy: int = 0,
    seed: int = 17,
    restart_file: str | None = None,
) -> None:
    top_src = ROOT / "test/data/topology" / ("benzene-water.top" if solvent else "benzene-vacuum.top")
    if rule == "geometric":
        (workdir / "test.top").write_text(top_src.read_text())
        a, b, a14, b14 = geometric_carbon()
        carbon = f"C {a:.4f} {b:.4f} 0 0 {a14:.4f} {b14:.4f} 12.011"
    else:
        (workdir / "test.top").write_text(arithmetic_topology(top_src))
        carbon = "C 1.9 0.1 0 0 1.9 0.05 12.011"

    if method == "standard":
        sc_block = "1 0 20\n2 0 20\n3 0 20\n4 0 20\n"
        max_pot = "on"
    else:
        sc_block = "1 1 0\n2 1 0\n3 1 0\n4 1 0\n"
        max_pot = "off"

    (workdir / "test.fep").write_text(
        "[FEP]\n"
        "states 2\n"
        f"softcore_method {method}\n"
        f"softcore_use_max_potential {max_pot}\n"
        "[atoms]\n"
        "1 1\n2 4\n3 7\n4 10\n"
        "[atom_types]\n"
        f"{carbon}\n"
        "H 0 0 0 0 0 0 1.008\n"
        "DUM 0 0 0 0 0 0 1.008\n"
        "[change_atoms]\n"
        "1 C DUM\n2 C DUM\n3 H DUM\n4 H DUM\n"
        "[change_charges]\n"
        "1 -0.115 0\n2 -0.115 0\n3 0.115 0\n4 0.115 0\n"
        "[softcore]\n"
        f"{sc_block}"
    )

    conv_line = f"neq_work_convention {work_convention}\n" if work_convention is not None else ""
    sig_line = "L_sigmoid 8.0\n" if scaling == "sigmoidal" else ""
    ene_line = f"energy {energy}\n" if energy > 0 else ""
    ene_file = "energy test.en\n" if energy > 0 else ""
    restart_line = f"restart {restart_file}\n" if restart_file else ""
    init_temp_line = "" if restart_file else f"initial_temperature {temperature}\n"

    (workdir / "test.inp").write_text(
        "[MD]\n"
        f"steps {steps}\n"
        f"stepsize {stepsize}\n"
        f"temperature {temperature}\n"
        f"{init_temp_line}"
        "thermostat csvr\n"
        f"random_seed {seed}\n"
        "bath_coupling 50.0\n"
        "constrain_solvent on\n"
        "constrain_hydrogens on\n"
        "constraint_algorithm lincs settle\n"
        "lrf on\n"
        "[cut-offs]\n"
        "solute_solute 10\n"
        "solute_solvent 10\n"
        "solvent_solvent 10\n"
        "q_atom 99\n"
        "lrf 99\n"
        "[sphere]\n"
        "shell_radius 18\n"
        "shell_force 10\n"
        "[intervals]\n"
        "non_bond 10\n"
        f"output {output}\n"
        f"{ene_line}"
        "[files]\n"
        "topology test.top\n"
        "fep test.fep\n"
        f"{restart_line}"
        "final test.re\n"
        f"{ene_file}"
        "[lambdas]\n"
        f"{lam1:.12f} {lam2:.12f}\n"
        "[lambda_scaling]\n"
        f"scaling_parameter {scaling}\n"
        f"{sig_line}"
        f"{conv_line}"
    )


def _run_qdyn(workdir: Path, *, expect_fail: bool = False) -> str:
    qdyn = _require_qdyn()
    res = subprocess.run([str(qdyn), "test.inp"], cwd=workdir, capture_output=True, text=True, timeout=60)
    out = res.stdout + res.stderr
    if expect_fail:
        assert res.returncode != 0 or "terminated normally" not in res.stdout
        return out
    assert res.returncode == 0, out[-3000:]
    assert "terminated normally" in res.stdout, out[-3000:]
    return out


def _parse_work_rows(stdout: str) -> list[tuple[int, float, float, float]]:
    pat = re.compile(
        r"At step\s+(\d+),\s+work accumulated was\s+([+-]?\d+\.\d+E[+-]\d+)\s+"
        r"and dU and dlambda were\s+([+-]?\d+\.\d+E[+-]\d+)\s+([+-]?\d+\.\d+E[+-]\d+)"
    )
    rows = [(int(m[1]), float(m[2]), float(m[3]), float(m[4])) for m in pat.finditer(stdout)]
    assert rows, f"No NEQ work lines found:\n{stdout[-1500:]}"
    return rows


def _solve_bar(wf: np.ndarray, wr: np.ndarray, beta: float) -> float:
    """Solve the Bennett acceptance ratio equation for Delta F (in kcal/mol)."""
    nf = float(len(wf))
    nr = float(len(wr))
    c_shift = math.log(nf / nr) / beta

    def residual(df: float) -> float:
        lhs = np.mean(1.0 / (1.0 + np.exp(np.clip(beta * (wf - df - c_shift), -60.0, 60.0))))
        rhs = np.mean(1.0 / (1.0 + np.exp(np.clip(beta * (wr + df + c_shift), -60.0, 60.0))))
        return float(lhs - rhs)

    lo, hi = -200.0, 200.0
    for _ in range(120):
        mid = 0.5 * (lo + hi)
        if residual(mid) > 0.0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def test_neq_work_convention_parsing_and_fail_fast(tmp_path: Path):
    """Default is exact_discrete; unknown neq_work_convention fails fast."""
    d_def = tmp_path / "default"
    d_exp = tmp_path / "explicit"
    d_bad = tmp_path / "bad"
    for d in (d_def, d_exp, d_bad):
        d.mkdir()

    _write_benzene_neq_case(d_def, work_convention=None, steps=6, stepsize=0.5)
    _write_benzene_neq_case(d_exp, work_convention="EXACT_DISCRETE", steps=6, stepsize=0.5)
    _write_benzene_neq_case(d_bad, work_convention="bogus_mode", steps=6, stepsize=0.5)

    rows_def = _parse_work_rows(_run_qdyn(d_def))
    rows_exp = _parse_work_rows(_run_qdyn(d_exp))
    assert rows_def == rows_exp

    bad_out = _run_qdyn(d_bad, expect_fail=True)
    assert "unknown [lambda_scaling] neq_work_convention" in bad_out


@pytest.mark.parametrize("method", ["gapsys", "beutler", "standard"])
@pytest.mark.parametrize("scaling", ["linear", "sigmoidal"])
def test_exact_discrete_frozen_telescopes_exactly(tmp_path: Path, method: str, scaling: str):
    """At frozen geometry, exact_discrete telescopes to U(lam_end)-U(lam_start) exactly."""
    d_fwd = tmp_path / "fwd"
    d_rev = tmp_path / "rev"
    d_eq_start = tmp_path / "eq_start"
    d_eq_end = tmp_path / "eq_end"
    for d in (d_fwd, d_rev, d_eq_start, d_eq_end):
        d.mkdir()

    _write_benzene_neq_case(
        d_fwd, method=method, scaling=scaling, lam1=1.0, lam2=0.0, steps=12, stepsize=0.0, output=1
    )
    _write_benzene_neq_case(
        d_rev, method=method, scaling=scaling, lam1=0.0, lam2=1.0, steps=12, stepsize=0.0, output=1
    )
    _write_benzene_neq_case(
        d_eq_start, method=method, scaling=scaling, lam1=1.0, lam2=0.0, steps=2, stepsize=0.0, output=1, energy=1
    )
    _write_benzene_neq_case(
        d_eq_end, method=method, scaling=scaling, lam1=0.0, lam2=1.0, steps=2, stepsize=0.0, output=1, energy=1
    )
    for d_eq in (d_eq_start, d_eq_end):
        inp_txt = (d_eq / "test.inp").read_text().split("[lambda_scaling]")[0]
        if method in ("gapsys", "beutler"):
            inp_txt += "[foreign_lambdas]\n0.0\n1.0\n"
        (d_eq / "test.inp").write_text(inp_txt)
    _run_qdyn(d_eq_start)
    _run_qdyn(d_eq_end)
    rec_start = read_en_records(d_eq_start / "test.en", nstates=2)
    rec_end = read_en_records(d_eq_end / "test.en", nstates=2)
    u_start = float(rec_start["total"][0, 0])
    u_end = float(rec_end["total"][0, 1])
    expected_du = u_end - u_start

    w_fwd = _parse_work_rows(_run_qdyn(d_fwd))[-1][1]
    w_rev = _parse_work_rows(_run_qdyn(d_rev))[-1][1]
    assert w_fwd == pytest.approx(expected_du, abs=1e-10)
    assert w_rev == pytest.approx(-expected_du, abs=1e-10)


def test_q_legacy_backward_compatibility(tmp_path: Path):
    """neq_work_convention q_legacy reproduces exact sum(dU_dlambda * dlambda) step-by-step."""
    d_leg = tmp_path / "legacy"
    d_disc = tmp_path / "discrete"
    d_leg.mkdir()
    d_disc.mkdir()

    _write_benzene_neq_case(
        d_leg,
        method="gapsys",
        scaling="sigmoidal",
        work_convention="Q_LEGACY",
        lam1=1.0,
        lam2=0.0,
        steps=8,
        stepsize=0.0,
        output=1,
    )
    _write_benzene_neq_case(
        d_disc,
        method="gapsys",
        scaling="sigmoidal",
        work_convention="exact_discrete",
        lam1=1.0,
        lam2=0.0,
        steps=8,
        stepsize=0.0,
        output=1,
    )

    rows_leg = _parse_work_rows(_run_qdyn(d_leg))
    # For steps 0..nsteps-1, q_legacy accumulates dU_dlambda * dlambda at each step.
    manual_sum = 0.0
    for step, w_acc, du, dlam in rows_leg[:-1]:
        manual_sum += du * dlam
        assert w_acc == pytest.approx(manual_sum, abs=1e-12), f"step {step} mismatch"

    w_leg_final = rows_leg[-1][1]
    w_disc_final = _parse_work_rows(_run_qdyn(d_disc))[-1][1]
    # On nonlinear softcore with 8 steps, tangent integration differs from exact discrete.
    assert abs(w_leg_final - w_disc_final) > 1e-4


def test_harmonic_oscillator_jarzynski_below_0_02_kt(tmp_path: Path):
    """Analytic 3D harmonic oscillator switching verifies |dF_Jarzynski - dF_exact| < 0.02 kT."""
    gfortran = shutil.which("gfortran")
    if gfortran is None:
        pytest.skip("gfortran not available")
    needed = [
        "boundary_corrections", "md", "mpiglob", "qatom", "qsoftcore",
        "sizes", "trj", "topo", "lincs", "settle", "hmr", "nb_fast",
        "cell_list", "boresch", "neq_abfe", "gcmc", "misc", "nrgy", "prmfile",
        "index", "mask",
    ]
    if not all((Q6_OBJ / f"{m}.o").is_file() for m in needed):
        pytest.skip("Q6 object files not built in src/q6/obj")

    (tmp_path / "harm.top").write_text(
        """Q topology file
TITLE      harmonic_1atom
DATE       20261203
VERSION    6.0
END        of header
      1       1 = Total no. of atoms, no. of solute atoms.
  0.000  0.000  0.000
      1 = No. of integer atom codes. iac's:
   1
      0       0 = No. of bonds, no. of solute bonds.
      0 = No. of bond codes.
      0       0 = No. of angles, no. of solute angles.
      0 = No. of angle codes.
      0       0 = No. of torsions, solute torsions.
      0 = No. of torsion codes.
      0       0 = No. of impropers, solute impr.
      0       0 = No. of improper codes.
      1 = No. of atomic charges
  0.0000
      1       1       1 = No. of charge groups, no of solvent cgps, switch atoms flag.
   1   1
   1
      1 = No. of atom types
      1 = vdW combination rule (1 = Geom. / 2 = Arit.)
  1.00000 332.0000 = Electrostatic 1-4 scaling factor and Coulomb constant
Masses:
  12.000
sqrt (Aii) normal:
   0.00
sqrt (Bii) normal:
   0.00
sqrt (Aii) polar:
   0.00
sqrt (Bii) polar:
   0.00
sqrt (Aii) 1-4:
   0.00
sqrt (Bii) 1-4:
   0.00
      0 = No. of type-2 vdW interactions.
      0 = No. of 1-4 neighbours.
0000000000000000000000000
      0 = No. of long-range 1-4 nbrs.
      0 = No. of exclusions.
0000000000000000000000000
      0 = No. of long-range exclusions.
      1 = No. of residues.
   1
Sequence:
LIG
      1 = No. of separate molecules.
   1
      1 = No. of atom types:
C
      1 = No. of SYBYL atom types:
C.3
      0 = solvent type
 50.000  45.000 = Exclusion, solvent radii
  0.000   0.000   0.000 = Solute centre
  0.000   0.000   0.000 = Solvent centre
      0       0 = No. of excluded atoms, no. of excluded waters
F
"""
    )
    (tmp_path / "harm.fep").write_text("[FEP]\nstates 2\n[atoms]\n1 1\n")
    (tmp_path / "harm.inp").write_text(
        """[MD]
steps                     25
stepsize                  0.5
temperature               300.0
initial_temperature       300.0
thermostat                csvr
bath_coupling             50.0
random_seed               17
lrf                       off
[cut-offs]
solute_solute             10.0
solute_solvent            10.0
solvent_solvent           10.0
q_atom                    99.0
lrf                       99.0
[intervals]
non_bond                  100
[files]
topology                  harm.top
fep                       harm.fep
final                     harm.re
[lambdas]
1.0 0.0
[lambda_scaling]
scaling_parameter         linear
neq_work_convention       exact_discrete
[atom_restraints]
1 0.0 0.0 0.0 2.0 2.0 2.0 1
1 0.0 0.0 0.0 6.0 6.0 6.0 2
"""
    )

    driver_src = r"""program jarz_harmonic
  use md
  implicit none
  integer, parameter :: ntraj = 25000
  real(8), parameter :: k1 = 2.0_8, k2 = 6.0_8, mass_c = 12.0_8
  real(8) :: kt, beta, sigma_x, sigma_v, exact_df_kt
  real(8) :: works_kt(ntraj), min_w, mean_exp, jarz_df_kt, err_kt
  real(8) :: Temp_out, ts_sol, ts_wat, ekin_max, scale_c
  integer :: itraj, step_count, nsteps_list(3), idx, k
  integer(8) :: state

  nodeid = 0
  numnodes = 1
  call md_startup
  if (.not. initialize()) stop 2
  call open_files
  call topology
  call prep_coord
  if (nstates > 0) call get_fep
  call prep_sim
  call init_constraints
  call make_nbqqlist
  call shrink_topology

  kt = real(boltz, 8) * Temp0
  beta = 1.0_8 / kt
  sigma_x = sqrt(kt / k1)
  sigma_v = sqrt(kt / mass_c)
  exact_df_kt = 1.5_8 * log(k2 / k1)

  nsteps_list = (/ 1, 5, 25 /)
  state = 123456789_8
  ekin_max = 1.0e12_8

  do idx = 1, 3
    nsteps = nsteps_list(idx)
    do itraj = 1, ntraj
      do k = 1, 3
        x(k) = sigma_x * next_norm(state)
        v(k) = sigma_v * next_norm(state)
      end do
      call temperature(Temp_out, ts_sol, ts_wat, ekin_max)
      work_accumulated = 0.0_8
      do istep = 0, nsteps - 1
        call neq_exact_discrete_step(.true.)
        scale_c = ts_sol
        do k = 1, 3
          v(k) = v(k) * scale_c - d(k) * winv(1) * dt
          x(k) = x(k) + v(k) * dt
        end do
        call temperature(Temp_out, ts_sol, ts_wat, ekin_max)
      end do
      works_kt(itraj) = beta * work_accumulated
    end do

    min_w = minval(works_kt)
    mean_exp = sum(exp(-(works_kt - min_w))) / real(ntraj, 8)
    jarz_df_kt = min_w - log(mean_exp)
    err_kt = abs(jarz_df_kt - exact_df_kt)
    write(*,'(a,i2,3(a,f10.6))') 'nsteps=', nsteps, ' jarz_kt=', jarz_df_kt, &
      ' exact_kt=', exact_df_kt, ' err_kt=', err_kt
    if (err_kt >= 0.02_8) stop 3
  end do

  call close_output_files
  call md_shutdown

contains

  real(8) function next_u01(s)
    integer(8), intent(inout) :: s
    integer(8), parameter :: m = 2147483647_8
    integer(8), parameter :: a = 48271_8
    s = mod(a * s, m)
    next_u01 = max(real(s, 8) / real(m, 8), 1.0e-15_8)
  end function next_u01

  real(8) function next_norm(s)
    integer(8), intent(inout) :: s
    real(8) :: u1, u2
    u1 = next_u01(s)
    u2 = next_u01(s)
    next_norm = sqrt(-2.0_8 * log(u1)) * cos(2.0_8 * 3.14159265358979323846_8 * u2)
  end function next_norm

end program jarz_harmonic
"""
    drv_f90 = tmp_path / "jarz_harmonic.f90"
    drv_exe = tmp_path / "jarz_harmonic"
    drv_f90.write_text(driver_src)
    objs = [str(Q6_OBJ / f"{m}.o") for m in needed]
    comp = subprocess.run(
        [
            gfortran,
            "-O3",
            "-flto",
            "-ffree-line-length-none",
            "-fall-intrinsics",
            "-std=legacy",
            f"-I{Q6_OBJ}",
            str(drv_f90),
            *objs,
            "-o",
            str(drv_exe),
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
    )
    assert comp.returncode == 0, comp.stderr
    run = subprocess.run([str(drv_exe), "harm.inp"], cwd=tmp_path, capture_output=True, text=True, timeout=60)
    assert run.returncode == 0, run.stdout + run.stderr


def test_alchemical_crooks_bar_agrees_with_equilibrium_bar(tmp_path: Path):
    """Forward/reverse Crooks BAR on softcore benzene-vacuum agrees with equilibrium BAR."""
    from QligFEP.analyze_fhe import read_fhe

    temp_k = 300.0
    beta = 1.0 / (BOLTZ_KCAL * temp_k)

    # 1) Equilibrate at lambda=1 and lambda=0, recording equilibrium BAR endpoints
    eq_works = {}
    eq_restarts = {}
    for label, lam1, seed in [("f", 1.0, 201), ("r", 0.0, 301)]:
        frames: list[Path] = []
        d_init = tmp_path / f"eq_{label}_0"
        d_init.mkdir()
        _write_benzene_neq_case(
            d_init,
            method="gapsys",
            lam1=lam1,
            lam2=1.0 - lam1,
            scaling="linear",
            steps=400,
            stepsize=1.0,
            temperature=temp_k,
            output=400,
            energy=0,
            seed=seed,
        )
        inp_txt = (d_init / "test.inp").read_text().split("[lambda_scaling]")[0]
        (d_init / "test.inp").write_text(inp_txt)
        _run_qdyn(d_init)

        prev_re = d_init / "test.re"
        du_samples = []
        target_lam2 = 1.0 if lam1 > 0.5 else 0.0
        for idx in range(48):
            d_samp = tmp_path / f"eq_{label}_{idx + 1}"
            d_samp.mkdir()
            shutil.copy(prev_re, d_samp / "start.re")
            _write_benzene_neq_case(
                d_samp,
                method="gapsys",
                lam1=lam1,
                lam2=1.0 - lam1,
                scaling="linear",
                steps=51,
                stepsize=1.0,
                temperature=temp_k,
                output=51,
                energy=50,
                seed=seed + idx + 1,
                restart_file="start.re",
            )
            inp_txt = (d_samp / "test.inp").read_text().split("[lambda_scaling]")[0]
            inp_txt += "[foreign_lambdas]\n0.0\n1.0\n"
            (d_samp / "test.inp").write_text(inp_txt)
            _run_qdyn(d_samp)
            fhe = read_fhe(d_samp / "test.en.fhe")
            du_samples.append(float(fhe.work_to(target_lam2)[-1]))
            frames.append(d_samp / "test.re")
            prev_re = d_samp / "test.re"
        eq_works[label] = np.asarray(du_samples, dtype=float)
        eq_restarts[label] = frames

    df_eq = _solve_bar(eq_works["f"], eq_works["r"], beta)

    # 2) Run 48 forward & 48 reverse NEQ switches from the same equilibrium frames
    neq_works = {}
    for label, lam1 in [("f", 1.0), ("r", 0.0)]:
        ws = []
        for idx, re_path in enumerate(eq_restarts[label]):
            d_sw = tmp_path / f"sw_{label}_{idx}"
            d_sw.mkdir()
            shutil.copy(re_path, d_sw / "start.re")
            _write_benzene_neq_case(
                d_sw,
                method="gapsys",
                lam1=lam1,
                lam2=1.0 - lam1,
                scaling="sigmoidal",
                work_convention="exact_discrete",
                steps=40,
                stepsize=1.0,
                temperature=temp_k,
                output=40,
                seed=500 + idx,
                restart_file="start.re",
            )
            w_final = _parse_work_rows(_run_qdyn(d_sw))[-1][1]
            ws.append(w_final)
        neq_works[label] = np.asarray(ws, dtype=float)

    df_crooks = _solve_bar(neq_works["f"], neq_works["r"], beta)
    diff_kt = abs(df_crooks - df_eq) * beta
    assert math.isfinite(df_eq) and math.isfinite(df_crooks)
    assert diff_kt < 0.02, f"Crooks BAR {df_crooks:.5f} vs Eq BAR {df_eq:.5f} kcal/mol (diff={diff_kt:.5f} kT)"
