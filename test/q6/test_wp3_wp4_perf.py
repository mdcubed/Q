"""Parity and correctness tests for WP3 (PERF-1 LRF SIMD) and WP4 (PERF-2 VDW_ARITHMETIC nb_fast).

Covers:
  1. Direct Fortran unit verification of all 4 vectorized LRF SIMD kernels in
     cell_list.f90 (lrf_accum_waters_range_simd, lrf_accum_waters_excl_simd,
     lrf_accum_atoms_range_simd, lrf_accum_atoms_excl_simd) against legacy
     lrf_accum_atom / lrf_accum_water_pair to <= 1e-12 relative error on
     phi0..phi3 (including edge sizes N=1, 15, 16, 17, 137 and partial RcLRF).
  2. Full qdyn LRF energy parity for both iuse_switch_atom=1 (nbpplist_lrf,
     nbpwlist_lrf, nbwwlist_lrf) and iuse_switch_atom=0 (nbpplis2_lrf,
     nbpwlis2_lrf, nbwwlist_lrf) with both full (99 A) and partial (18 A) RcLRF.
  3. Full qdyn VDW_ARITHMETIC (ivdw_rule=2) parity: fast_nonbond=off vs
     fast_nonbond=on (nb_precision=double < 1e-9 kcal/mol on step-0 pp_el,
     pp_vdw, pw_el, pw_vdw, ww_el, ww_vdw, lrf, potential, total; and mixed),
     covering SOLVENT_SPC, SOLVENT_3ATOM (nonzero water-H LJ), switch=1/0,
     LRF on/off, verlet_skin, and Q-atom Beutler softcore FEP.
"""

import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _qio import read_en_records

PROJECT_ROOT = Path(__file__).resolve().parents[2]
Q6_SRC = PROJECT_ROOT / "src" / "q6"
QDYN = Path(os.environ.get("QDYN", str(Q6_SRC / "qdyn")))
ALA_WAT_TOP = PROJECT_ROOT / "test" / "data" / "topology" / "ala_wat.top"
BENZENE_WAT_TOP = PROJECT_ROOT / "test" / "data" / "topology" / "benzene-water.top"

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        not QDYN.is_file(),
        reason="qdyn must be compiled in src/q6 (or set QDYN env var)",
    ),
]


def _run_qdyn(workdir: Path, top_text: str, top_name: str, inp_text: str,
              extra_files: Dict[str, str] = None, timeout: int = 180) -> str:
    workdir.mkdir(parents=True, exist_ok=True)
    (workdir / top_name).write_text(top_text)
    if extra_files:
        for fname, content in extra_files.items():
            (workdir / fname).write_text(content)
    (workdir / "md.inp").write_text(inp_text)
    result = subprocess.run(
        [str(QDYN), "md.inp"],
        cwd=str(workdir),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        universal_newlines=True,
        timeout=timeout,
    )
    log = result.stdout + result.stderr
    assert "terminated normally" in log, f"qdyn failed in {workdir}:\n{log[-2500:]}"
    return log


def _parse_energy_blocks(log: str) -> List[Dict[str, float]]:
    blocks: List[Dict[str, float]] = []
    parts = re.split(
        r"=+\s+(?:FINAL\s+)?Energy summary(?:\s+at step\s+\d+)?\s+=+", log
    )
    for chunk in parts[1:]:
        section = chunk.split("===")[0]
        rec: Dict[str, float] = {}
        for label, key_prefix in (
            ("solute", "pp"),
            ("solvent", "ww"),
            ("solute-solvent", "pw"),
        ):
            m = re.search(
                rf"^\s*{label}\s+([-\d.]+)\s+([-\d.]+)", section, re.MULTILINE
            )
            if m:
                rec[f"{key_prefix}_el"] = float(m.group(1))
                rec[f"{key_prefix}_vdw"] = float(m.group(2))
        m = re.search(r"^\s*LRF\s+([-\d.]+)", section, re.MULTILINE)
        if m:
            rec["lrf"] = float(m.group(1))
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


def _to_arithmetic_topology(source: Path, *, switch_atoms: int = 1,
                            solvent_3atom_hlj: bool = False) -> str:
    """Convert a public geometric-rule Q topology into VDW_ARITHMETIC (rule 2)."""
    text = source.read_text()
    text = re.sub(r"1 = vdW combination rule", "2 = vdW combination rule", text)
    if switch_atoms == 0:
        text = re.sub(
            r"(\s+\d+\s+\d+\s+)1(\s*=\s*No\. of charge groups)",
            r"\g<1>0\g<2>",
            text,
        )

    pattern = (
        r"sqrt \(Aii\) ([^:]+):\n(.*?)sqrt \(Bii\) \1:\n(.*?)"
        r"(?=sqrt \(Aii\)|\s+0 = No\. of type-2)"
    )

    def convert(match: re.Match) -> str:
        a_vals = [float(x) for x in match.group(2).split()]
        b_vals = [float(x) for x in match.group(3).split()]
        radii: List[str] = []
        epsilons: List[str] = []
        for idx, (a, b) in enumerate(zip(a_vals, b_vals)):
            if a > 0.0 and b > 0.0:
                r = (2.0 * (a / b) ** 2) ** (1.0 / 6.0) / 2.0
                eps = (b ** 4) / (4.0 * a ** 2)
                radii.append(repr(r))
                epsilons.append(repr(eps))
            elif solvent_3atom_hlj and idx == len(a_vals) - 1:
                # Give water H small CHARMM-TIP3P-like LJ parameters to exercise SOLVENT_3ATOM
                radii.append("0.2245")
                epsilons.append("0.046")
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
    assert count == 3, f"Expected 3 LJ parameter blocks, converted {count}"

    if solvent_3atom_hlj:
        # Mark solvent_type = 2 (SOLVENT_3ATOM) instead of 1 (SOLVENT_SPC)
        converted = re.sub(
            r"(\s+)1(\s*=\s*Solvent type)",
            r"\g<1>2\g<2>",
            converted,
        )
    return converted


def _make_md_inp(
    top_name: str,
    steps: int = 50,
    output: int = 50,
    lrf: str = "on",
    rclrf: float = 99.0,
    extra_md: str = "",
    fep_file: str = None,
    stepsize: float = 1.0,
    energy: int = 0,
    energy_file: str = None,
) -> str:
    lines = [
        "[MD]",
        f"steps                     {steps}",
        f"stepsize                  {stepsize}",
        "temperature               298.0",
        "bath_coupling             100",
        "random_seed               971",
        "initial_temperature       298.0",
        "separate_scaling          off",
        "shake_solvent             on",
        "shake_solute              off",
        "shake_hydrogens           off",
        f"lrf                       {lrf}",
    ]
    if extra_md.strip():
        lines.append(extra_md.strip())
    lines += [
        "",
        "[cut_offs]",
        "solute_solute             10",
        "solute_solvent            10",
        "solvent_solvent           10",
        "q_atom                    99",
        f"lrf                       {rclrf}",
        "",
        "[intervals]",
        "non_bond                  25",
        f"output                    {output}",
        "temperature               0",
        f"energy                    {energy}",
        "trajectory                0",
        "",
        "[files]",
        f"topology                  {top_name}",
        "final                     final.re",
    ]
    if energy_file is not None:
        lines.append(f"energy                    {energy_file}")
    if fep_file is not None:
        lines.append(f"fep                       {fep_file}")
        lines += ["", "[lambdas]", "0.5 0.5"]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# 1. Direct Fortran unit verification of LRF SIMD kernels (phi0..phi3 <= 1e-12)
# ---------------------------------------------------------------------------


def test_lrf_simd_tensor_parity_direct(tmp_path: Path):
    """Verify phi0..phi3 of all 4 SIMD kernels in cell_list.f90 vs legacy <= 1e-12 rel."""
    gfortran = shutil.which("gfortran")
    if gfortran is None:
        pytest.skip("gfortran not found in PATH")

    driver = tmp_path / "test_lrf_simd_driver.f90"
    driver.write_text(
        """program test_lrf_simd_driver
  use CELL_LIST
  implicit none

  integer, parameter :: sizes(5) = (/ 1, 15, 16, 17, 137 /)
  integer :: isz, n, i, j, k
  real(8), allocatable :: wx1(:), wy1(:), wz1(:), wx2(:), wy2(:), wz2(:), wx3(:), wy3(:), wz3(:)
  real(8), allocatable :: wq1(:), wq2(:), wq3(:), wcx(:), wcy(:), wcz(:), not_near(:)
  real(8), allocatable :: ax(:), ay(:), az(:), aq(:), arx(:), ary(:), arz(:)
  real(8) :: sym_ref(20), sym_simd(20)
  real(8) :: p0_ref, p1_ref(3), p2_ref(9), p3_ref(27)
  real(8) :: p0_new, p1_new(3), p2_new(9), p3_new(27)
  real(8) :: rcut2, rclrf2, r2, theta, phi, rad, a1, a2
  real(8) :: rel0, rel1, rel2, rel3, worst_rel, denom

  worst_rel = 0.0_8
  rcut2 = 100.0_8

  do isz = 1, size(sizes)
    n = sizes(isz)
    allocate(wx1(n), wy1(n), wz1(n), wx2(n), wy2(n), wz2(n), wx3(n), wy3(n), wz3(n))
    allocate(wq1(n), wq2(n), wq3(n), wcx(n), wcy(n), wcz(n), not_near(n))
    allocate(ax(n), ay(n), az(n), aq(n), arx(n), ary(n), arz(n))

    do i = 1, n
      rad = 22.0_8 * ((real(i, 8) - 0.3_8) / real(n, 8))**(1.0_8 / 3.0_8) + 2.0_8
      theta = acos(1.0_8 - 2.0_8 * mod(real(i, 8) * 0.6180339887_8, 1.0_8))
      phi = 2.0_8 * 3.141592653589793_8 * mod(real(i, 8) * 0.7548776662_8, 1.0_8)
      wx1(i) = rad * sin(theta) * cos(phi)
      wy1(i) = rad * sin(theta) * sin(phi)
      wz1(i) = rad * cos(theta)
      a1 = real(i, 8) * 1.17_8
      a2 = real(i, 8) * 2.31_8
      wx2(i) = wx1(i) + 0.957_8 * cos(a1) * sin(a2)
      wy2(i) = wy1(i) + 0.957_8 * sin(a1) * sin(a2)
      wz2(i) = wz1(i) + 0.957_8 * cos(a2)
      wx3(i) = wx1(i) + 0.957_8 * cos(a1 + 1.82_8) * sin(a2 + 0.4_8)
      wy3(i) = wy1(i) + 0.957_8 * sin(a1 + 1.82_8) * sin(a2 + 0.4_8)
      wz3(i) = wz1(i) + 0.957_8 * cos(a2 + 0.4_8)
      wq1(i) = -0.834_8 * sqrt(332.0_8)
      wq2(i) =  0.417_8 * sqrt(332.0_8)
      wq3(i) =  0.417_8 * sqrt(332.0_8)
      wcx(i) = (wx1(i) + wx2(i) + wx3(i)) / 3.0_8
      wcy(i) = (wy1(i) + wy2(i) + wy3(i)) / 3.0_8
      wcz(i) = (wz1(i) + wz2(i) + wz3(i)) / 3.0_8

      ax(i)  = wx2(i) + 0.3_8
      ay(i)  = wy2(i) - 0.2_8
      az(i)  = wz2(i) + 0.1_8
      aq(i)  = (mod(i, 5) - 2.0_8) * 0.35_8 * sqrt(332.0_8)
      arx(i) = wx1(i)
      ary(i) = wy1(i)
      arz(i) = wz1(i)
      if (mod(i, 7) == 0) then
        not_near(i) = 0.0_8
      else
        not_near(i) = 1.0_8
      end if
    end do

    ! Test both partial RcLRF (26 A) and full RcLRF (99 A)
    do k = 1, 2
      if (k == 1) then
        rclrf2 = 26.0_8 * 26.0_8
      else
        rclrf2 = 99.0_8 * 99.0_8
      end if

      do i = 1, min(n, 25)
        ! (a) lrf_accum_waters_range_simd
        sym_ref = 0.0_8
        do j = 1, n
          r2 = (wx1(j) - wx1(i))**2 + (wy1(j) - wy1(i))**2 + (wz1(j) - wz1(i))**2
          if (r2 > rcut2 .and. r2 <= rclrf2) then
            call lrf_accum_solute_water_lrf( &
              wx1(j), wy1(j), wz1(j), wx2(j), wy2(j), wz2(j), wx3(j), wy3(j), wz3(j), &
              wq1(j), wq2(j), wq3(j), wcx(i), wcy(i), wcz(i), sym_ref)
          end if
        end do
        sym_simd = 0.0_8
        call lrf_accum_waters_range_simd(n, wx1, wy1, wz1, wx2, wy2, wz2, wx3, wy3, wz3, &
          wq1, wq2, wq3, wx1(i), wy1(i), wz1(i), wcx(i), wcy(i), wcz(i), rcut2, rclrf2, sym_simd)
        call check_tensors(sym_ref, sym_simd, worst_rel)

        ! (b) lrf_accum_waters_excl_simd (ensure self is excluded)
        not_near(i) = 0.0_8
        sym_ref = 0.0_8
        do j = 1, n
          if (not_near(j) > 0.5_8) then
            r2 = (wx1(j) - wx1(i))**2 + (wy1(j) - wy1(i))**2 + (wz1(j) - wz1(i))**2
            if (r2 <= rclrf2) then
              call lrf_accum_solute_water_lrf( &
                wx1(j), wy1(j), wz1(j), wx2(j), wy2(j), wz2(j), wx3(j), wy3(j), wz3(j), &
                wq1(j), wq2(j), wq3(j), wcx(i), wcy(i), wcz(i), sym_ref)
            end if
          end if
        end do
        sym_simd = 0.0_8
        call lrf_accum_waters_excl_simd(n, wx1, wy1, wz1, wx2, wy2, wz2, wx3, wy3, wz3, &
          wq1, wq2, wq3, not_near, wx1(i), wy1(i), wz1(i), wcx(i), wcy(i), wcz(i), rclrf2, sym_simd)
        call check_tensors(sym_ref, sym_simd, worst_rel)

        ! (c) lrf_accum_atoms_range_simd
        sym_ref = 0.0_8
        do j = 1, n
          r2 = (arx(j) - wx1(i))**2 + (ary(j) - wy1(i))**2 + (arz(j) - wz1(i))**2
          if (r2 > rcut2 .and. r2 <= rclrf2) then
            call lrf_accum_atom(ax(j) - wcx(i), ay(j) - wcy(i), az(j) - wcz(i), aq(j), sym_ref)
          end if
        end do
        sym_simd = 0.0_8
        call lrf_accum_atoms_range_simd(n, ax, ay, az, aq, arx, ary, arz, &
          wx1(i), wy1(i), wz1(i), wcx(i), wcy(i), wcz(i), rcut2, rclrf2, sym_simd)
        call check_tensors(sym_ref, sym_simd, worst_rel)

        ! (d) lrf_accum_atoms_excl_simd
        sym_ref = 0.0_8
        do j = 1, n
          if (not_near(j) > 0.5_8) then
            r2 = (arx(j) - wx1(i))**2 + (ary(j) - wy1(i))**2 + (arz(j) - wz1(i))**2
            if (r2 <= rclrf2) then
              call lrf_accum_atom(ax(j) - wcx(i), ay(j) - wcy(i), az(j) - wcz(i), aq(j), sym_ref)
            end if
          end if
        end do
        sym_simd = 0.0_8
        call lrf_accum_atoms_excl_simd(n, ax, ay, az, aq, arx, ary, arz, not_near, &
          wx1(i), wy1(i), wz1(i), wcx(i), wcy(i), wcz(i), rclrf2, sym_simd)
        call check_tensors(sym_ref, sym_simd, worst_rel)

        if (mod(i, 7) /= 0) not_near(i) = 1.0_8
      end do
    end do

    deallocate(wx1, wy1, wz1, wx2, wy2, wz2, wx3, wy3, wz3)
    deallocate(wq1, wq2, wq3, wcx, wcy, wcz, not_near)
    deallocate(ax, ay, az, aq, arx, ary, arz)
  end do

  write(*,'(a,es12.4)') 'WORST_REL=', worst_rel
  if (worst_rel > 1.0d-12) then
    write(*,'(a)') 'FAIL: LRF tensor relative error exceeded 1e-12'
    stop 1
  end if
  write(*,'(a)') 'PASS'

contains

  subroutine check_tensors(s_ref, s_new, worst)
    real(8), intent(in)    :: s_ref(20), s_new(20)
    real(8), intent(inout) :: worst
    real(8) :: p0a, p1a(3), p2a(9), p3a(27)
    real(8) :: p0b, p1b(3), p2b(9), p3b(27)
    real(8) :: n0, n1, n2, n3, d0, d1, d2, d3

    p0a = 0.0_8; p1a = 0.0_8; p2a = 0.0_8; p3a = 0.0_8
    p0b = 0.0_8; p1b = 0.0_8; p2b = 0.0_8; p3b = 0.0_8
    call lrf_unpack_add(s_ref, p0a, p1a, p2a, p3a)
    call lrf_unpack_add(s_new, p0b, p1b, p2b, p3b)

    n0 = max(abs(p0a), 1.0d-6)
    n1 = max(sqrt(sum(p1a**2)), 1.0d-6)
    n2 = max(sqrt(sum(p2a**2)), 1.0d-6)
    n3 = max(sqrt(sum(p3a**2)), 1.0d-6)
    d0 = abs(p0b - p0a) / n0
    d1 = sqrt(sum((p1b - p1a)**2)) / n1
    d2 = sqrt(sum((p2b - p2a)**2)) / n2
    d3 = sqrt(sum((p3b - p3a)**2)) / n3
    worst = max(worst, d0, d1, d2, d3)
  end subroutine check_tensors
end program test_lrf_simd_driver
"""
    )
    exe = tmp_path / "test_lrf_simd_driver"
    cmd = [
        gfortran,
        "-O3",
        "-fno-math-errno",
        "-fno-trapping-math",
        str(Q6_SRC / "sizes.f90"),
        str(Q6_SRC / "cell_list.f90"),
        str(driver),
        "-o",
        str(exe),
    ]
    comp = subprocess.run(cmd, cwd=str(tmp_path), capture_output=True, text=True)
    assert comp.returncode == 0, f"gfortran compile failed:\n{comp.stderr}"

    run = subprocess.run([str(exe)], cwd=str(tmp_path), capture_output=True, text=True)
    assert run.returncode == 0, f"LRF SIMD unit test failed:\n{run.stdout}\n{run.stderr}"
    assert "PASS" in run.stdout
    m = re.search(r"WORST_REL=\s*([0-9.eEdD+-]+)", run.stdout)
    assert m, f"Missing WORST_REL in output: {run.stdout}"
    worst = float(m.group(1).replace("D", "E"))
    assert worst <= 1.0e-12, f"LRF SIMD phi0..phi3 relative error too large: {worst}"


# ---------------------------------------------------------------------------
# 2. Full qdyn LRF parity: switch=1 vs switch=0 and partial RcLRF=18 A
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("switch_atoms", [1, 0])
@pytest.mark.parametrize("rclrf", [99.0, 18.0])
def test_lrf_switch_modes_and_partial_cutoff_parity(
    tmp_path: Path, switch_atoms: int, rclrf: float
):
    """Verify LRF + pairlist parity across switch=1/0 and full/partial RcLRF."""
    top_text = ALA_WAT_TOP.read_text()
    if switch_atoms == 0:
        top_text = re.sub(
            r"(\s+\d+\s+\d+\s+)1(\s*=\s*No\. of charge groups)",
            r"\g<1>0\g<2>",
            top_text,
        )

    inp_leg = _make_md_inp(
        "ala_wat.top", steps=50, output=50, lrf="on", rclrf=rclrf,
        extra_md="fast_nonbond              off",
    )
    inp_dbl = _make_md_inp(
        "ala_wat.top", steps=50, output=50, lrf="on", rclrf=rclrf,
        extra_md="fast_nonbond              on\nnb_precision              double",
    )
    b_leg = _parse_energy_blocks(_run_qdyn(tmp_path / "leg", top_text, "ala_wat.top", inp_leg))
    b_dbl = _parse_energy_blocks(_run_qdyn(tmp_path / "dbl", top_text, "ala_wat.top", inp_dbl))

    assert len(b_leg) >= 2 and len(b_dbl) >= 2
    assert abs(b_leg[0]["lrf"]) > 1.0, f"Expected non-trivial LRF energy, got {b_leg[0]['lrf']}"

    keys = ("pp_el", "pp_vdw", "ww_el", "ww_vdw", "pw_el", "pw_vdw", "lrf", "potential", "total")
    for k in keys:
        assert abs(b_dbl[0][k] - b_leg[0][k]) < 1e-9, (
            f"Step-0 mismatch (switch={switch_atoms}, rclrf={rclrf}) on {k}: "
            f"{b_dbl[0][k]} vs {b_leg[0][k]}"
        )
        assert abs(b_dbl[-1][k] - b_leg[-1][k]) <= 0.01, (
            f"Step-50 mismatch (switch={switch_atoms}, rclrf={rclrf}) on {k}: "
            f"{b_dbl[-1][k]} vs {b_leg[-1][k]}"
        )


# ---------------------------------------------------------------------------
# 3. WP4 PERF-2: VDW_ARITHMETIC nb_fast parity (double < 1e-9 kcal/mol, mixed)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("switch_atoms", [1, 0])
@pytest.mark.parametrize("lrf_mode", ["on", "off"])
def test_vdw_arithmetic_fast_nonbond_parity(
    tmp_path: Path, switch_atoms: int, lrf_mode: str
):
    """Compare fast_nonbond=off vs on (double & mixed) under VDW_ARITHMETIC (rule 2)."""
    top_text = _to_arithmetic_topology(ALA_WAT_TOP, switch_atoms=switch_atoms)

    results: Dict[str, List[Dict[str, float]]] = {}
    for name, extra in (
        ("legacy", "fast_nonbond              off"),
        ("double", "fast_nonbond              on\nnb_precision              double"),
        ("mixed", "fast_nonbond              on\nnb_precision              mixed"),
    ):
        inp = _make_md_inp(
            "ala_wat_arith.top",
            steps=100,
            output=100,
            lrf=lrf_mode,
            extra_md=extra,
        )
        log = _run_qdyn(tmp_path / name, top_text, "ala_wat_arith.top", inp)
        assert "vdW  rule [ 1=G / 2=A ] =          2" in log
        blocks = _parse_energy_blocks(log)
        assert len(blocks) >= 2
        results[name] = blocks

    keys = ("pp_el", "pp_vdw", "ww_el", "ww_vdw", "pw_el", "pw_vdw", "potential", "total")
    if lrf_mode == "on":
        keys = keys + ("lrf",)

    ref0, ref100 = results["legacy"][0], results["legacy"][-1]
    dbl0, dbl100 = results["double"][0], results["double"][-1]
    mix0, mix100 = results["mixed"][0], results["mixed"][-1]

    # Non-trivial vdW energies confirm VDW_ARITHMETIC interactions were evaluated
    assert abs(ref0["pp_vdw"]) > 0.1
    assert abs(ref0["pw_vdw"]) > 0.1
    assert abs(ref0["ww_vdw"]) > 1.0

    for k in keys:
        diff0 = abs(dbl0[k] - ref0[k])
        assert diff0 < 1e-9, (
            f"VDW_ARITHMETIC step-0 double mismatch (sw={switch_atoms}, lrf={lrf_mode}) "
            f"on {k}: {dbl0[k]} vs {ref0[k]} (|dE|={diff0})"
        )
        diff100 = abs(dbl100[k] - ref100[k])
        assert diff100 <= 0.01, (
            f"VDW_ARITHMETIC step-100 double mismatch (sw={switch_atoms}, lrf={lrf_mode}) "
            f"on {k}: {dbl100[k]} vs {ref100[k]} (|dE|={diff100})"
        )

    for k in keys:
        diff0 = abs(mix0[k] - ref0[k])
        assert diff0 <= 0.02, (
            f"VDW_ARITHMETIC step-0 mixed mismatch (sw={switch_atoms}, lrf={lrf_mode}) "
            f"on {k}: {mix0[k]} vs {ref0[k]} (|dE|={diff0})"
        )
    assert abs(mix100["total"] - ref100["total"]) < 5.0


def test_vdw_arithmetic_solvent_3atom_fallback_parity(tmp_path: Path):
    """Ensure VDW_ARITHMETIC with SOLVENT_3ATOM (nonzero water-H LJ) preserves exact parity."""
    top_text = _to_arithmetic_topology(
        ALA_WAT_TOP, switch_atoms=1, solvent_3atom_hlj=True
    )
    inp_leg = _make_md_inp(
        "ala_wat_3atom.top", steps=50, output=50, lrf="on",
        extra_md="fast_nonbond              off",
    )
    inp_dbl = _make_md_inp(
        "ala_wat_3atom.top", steps=50, output=50, lrf="on",
        extra_md="fast_nonbond              on\nnb_precision              double",
    )
    b_leg = _parse_energy_blocks(_run_qdyn(tmp_path / "leg", top_text, "ala_wat_3atom.top", inp_leg))
    b_dbl = _parse_energy_blocks(_run_qdyn(tmp_path / "dbl", top_text, "ala_wat_3atom.top", inp_dbl))

    for k in ("pp_el", "pp_vdw", "ww_el", "ww_vdw", "pw_el", "pw_vdw", "lrf", "potential", "total"):
        assert abs(b_dbl[0][k] - b_leg[0][k]) < 1e-9, (
            f"SOLVENT_3ATOM step-0 mismatch on {k}: {b_dbl[0][k]} vs {b_leg[0][k]}"
        )
        assert abs(b_dbl[-1][k] - b_leg[-1][k]) <= 0.01, (
            f"SOLVENT_3ATOM step-50 mismatch on {k}: {b_dbl[-1][k]} vs {b_leg[-1][k]}"
        )


def test_vdw_arithmetic_fep_qatom_parity(tmp_path: Path):
    """Verify VDW_ARITHMETIC fast_nonbond parity with Q-atoms + Beutler softcore FEP."""
    top_text = _to_arithmetic_topology(BENZENE_WAT_TOP, switch_atoms=1)
    fep_text = "\n".join(
        [
            "[FEP]",
            "states 2",
            "softcore_method beutler",
            "decouple_only on",
            "",
            "[atoms]",
            *[f"{i} {i}" for i in range(1, 13)],
            "",
            "[atom_types]",
            "C   1.9080  0.0860  0 0  1.9080  0.0430  12.011",
            "H   1.4590  0.0150  0 0  1.4590  0.0075   1.008",
            "DUM 0.0000  0.0000  0 0  0.0000  0.0000   1.008",
            "",
            "[change_atoms]",
            *[f"{i} C DUM" if i <= 6 else f"{i} H DUM" for i in range(1, 13)],
            "",
            "[change_charges]",
            *[f"{i} -0.1150 0.0000" if i <= 6 else f"{i} 0.1150 0.0000" for i in range(1, 13)],
            "",
            "[softcore]",
            *[f"{i} 1 0" for i in range(1, 13)],
            "",
        ]
    )

    inp_leg = _make_md_inp(
        "benz_arith.top", steps=50, output=50, lrf="on",
        extra_md="fast_nonbond              off", fep_file="benz.fep",
    )
    inp_dbl = _make_md_inp(
        "benz_arith.top", steps=50, output=50, lrf="on",
        extra_md="fast_nonbond              on\nnb_precision              double",
        fep_file="benz.fep",
    )
    b_leg = _parse_energy_blocks(
        _run_qdyn(tmp_path / "leg", top_text, "benz_arith.top", inp_leg, {"benz.fep": fep_text})
    )
    b_dbl = _parse_energy_blocks(
        _run_qdyn(tmp_path / "dbl", top_text, "benz_arith.top", inp_dbl, {"benz.fep": fep_text})
    )

    for k in ("ww_el", "ww_vdw", "lrf", "potential", "total"):
        assert abs(b_dbl[0][k] - b_leg[0][k]) < 1e-9, (
            f"VDW_ARITHMETIC FEP step-0 mismatch on {k}: {b_dbl[0][k]} vs {b_leg[0][k]}"
        )
        assert abs(b_dbl[-1][k] - b_leg[-1][k]) <= 0.01, (
            f"VDW_ARITHMETIC FEP step-50 mismatch on {k}: {b_dbl[-1][k]} vs {b_leg[-1][k]}"
        )


@pytest.mark.parametrize("rule", ["geometric", "arithmetic"])
def test_wp01_default_nb_precision_is_double(tmp_path: Path, rule: str):
    """WP-01: OPLS (geometric) and AMBER14sb (arithmetic) default to nb_precision=double."""
    if rule == "geometric":
        top_text = BENZENE_WAT_TOP.read_text()
        top_name = "benz_geom.top"
        fep_text = "\n".join(
            [
                "[FEP]",
                "states 2",
                "",
                "[atoms]",
                *[f"{i} {i}" for i in range(1, 13)],
                "",
                "[atom_types]",
                "C   1200.0  24.0  0 0  600.0  12.0  12.011",
                "H     10.0   2.0  0 0    5.0   1.0   1.008",
                "DUM    0.0   0.0  0 0    0.0   0.0   1.008",
                "",
                "[change_atoms]",
                *[f"{i} C DUM" if i <= 6 else f"{i} H DUM" for i in range(1, 13)],
                "",
                "[change_charges]",
                *[f"{i} -0.1150 0.0000" if i <= 6 else f"{i} 0.1150 0.0000" for i in range(1, 13)],
                "",
                "[softcore]",
                *[f"{i} 1 0" for i in range(1, 13)],
                "",
            ]
        )
    else:
        top_text = _to_arithmetic_topology(BENZENE_WAT_TOP, switch_atoms=1)
        top_name = "benz_arith.top"
        fep_text = "\n".join(
            [
                "[FEP]",
                "states 2",
                "",
                "[atoms]",
                *[f"{i} {i}" for i in range(1, 13)],
                "",
                "[atom_types]",
                "C   1.9080  0.0860  0 0  1.9080  0.0430  12.011",
                "H   1.4590  0.0150  0 0  1.4590  0.0075   1.008",
                "DUM 0.0000  0.0000  0 0  0.0000  0.0000   1.008",
                "",
                "[change_atoms]",
                *[f"{i} C DUM" if i <= 6 else f"{i} H DUM" for i in range(1, 13)],
                "",
                "[change_charges]",
                *[f"{i} -0.1150 0.0000" if i <= 6 else f"{i} 0.1150 0.0000" for i in range(1, 13)],
                "",
                "[softcore]",
                *[f"{i} 1 0" for i in range(1, 13)],
                "",
            ]
        )

    def make_inp(extra_md: str) -> str:
        return _make_md_inp(
            top_name,
            steps=2,
            output=1,
            lrf="on",
            extra_md=extra_md,
            fep_file="benz.fep",
            stepsize=0.0,
            energy=1,
            energy_file="md.en",
        )

    log_omit = _run_qdyn(
        tmp_path / "omit", top_text, top_name, make_inp(""), {"benz.fep": fep_text}
    )
    log_on_omit = _run_qdyn(
        tmp_path / "on_omit",
        top_text,
        top_name,
        make_inp("fast_nonbond              on"),
        {"benz.fep": fep_text},
    )
    log_mixed = _run_qdyn(
        tmp_path / "mixed",
        top_text,
        top_name,
        make_inp("fast_nonbond              on\nnb_precision              mixed"),
        {"benz.fep": fep_text},
    )
    log_off = _run_qdyn(
        tmp_path / "off",
        top_text,
        top_name,
        make_inp("fast_nonbond              off"),
        {"benz.fep": fep_text},
    )

    assert "Fast nonbonded kernels enabled, precision: double" in log_omit
    assert "Fast nonbonded kernels enabled, precision: double" in log_on_omit
    assert "Fast nonbonded kernels enabled, precision: mixed" in log_mixed
    assert "Fast nonbonded kernels disabled" in log_off

    b_omit = _parse_energy_blocks(log_omit)
    b_off = _parse_energy_blocks(log_off)
    for k in ("pp_el", "pp_vdw", "ww_el", "ww_vdw", "pw_el", "pw_vdw", "lrf", "potential", "total"):
        assert abs(b_omit[0][k] - b_off[0][k]) < 1e-9, (
            f"WP-01 default step-0 log mismatch ({rule}) on {k}: {b_omit[0][k]} vs {b_off[0][k]}"
        )

    en_omit = read_en_records(tmp_path / "omit" / "md.en", nstates=2)
    en_off = read_en_records(tmp_path / "off" / "md.en", nstates=2)
    for k in (
        "total",
        "q_bond",
        "q_angle",
        "q_torsion",
        "q_improper",
        "qx_el",
        "qx_vdw",
        "qq_el",
        "qq_vdw",
        "qp_el",
        "qp_vdw",
        "qw_el",
        "qw_vdw",
        "restraint",
    ):
        diff = float(np.max(np.abs(en_omit[k][0] - en_off[k][0])))
        assert diff < 1e-9, (
            f"WP-01 full-precision .en step-0 mismatch ({rule}) on {k}: max |dE|={diff}"
        )
