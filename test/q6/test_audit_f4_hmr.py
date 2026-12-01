"""Audit Finding F4 (WP-A4) tests: per-heavy-atom uniform 4.0 amu HMR floor.

Verifies:
  1. Methyl (-CH3) groups at hmr_mass=4.0 receive a uniform capped per-H
     increment delta = (m_heavy - 4.0) / n_H so all 3 hydrogens get the
     bitwise-identical effective mass (~3.678 amu), C = 4.0 amu, total solute
     mass is conserved to <= 1e-12, and capped heavy atoms + effective H mass
     are logged.
  2. At hmr_mass=3.024 on systems without capped heavy centres (including the
     T4L benzene->toluene water leg), every atom's hmr_atom_mass and winv are
     bitwise-identical to the pre-F4 (fe64c831) sequential algorithm.
  3. Edge cases: CH4 at hmr_mass=3.024, heavy atom with mass <= 4.0 amu
     (delta <= 0, cleanly skipped), distinct H masses (H/D) on the same heavy
     atom (both uncapped and capped), solvent water exclusion, and Q-atom /
     redefined-qbond exclusions.
  4. End-to-end qdyn run on the T4L benzene->toluene water leg at hmr_mass=4.0
     and hmr_mass=3.024 (plus optional 2-rank MPI parity under Q_TEST_MPI=1).
"""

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
Q6_OBJ = Q6_SRC / "obj"
Q6_BIN = Q6_SRC / "bin" / "q6"


def _resolve_q6_bin(name: str, env_var: str) -> Path:
    if env_var in os.environ:
        return Path(os.environ[env_var])
    for cand in (Q6_BIN / name, Q6_SRC / name):
        if cand.is_file():
            return cand
    return Q6_SRC / name


QDYN = _resolve_q6_bin("qdyn", "QDYN")
QDYNP = _resolve_q6_bin("qdynp", "QDYNP")
QPREP = _resolve_q6_bin("qprep", "QPREP")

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

_MINIMAL_HMR_DEPS = [
    "sizes",
    "nrgy",
    "mpiglob",
    "misc",
    "prmfile",
    "index",
    "topo",
    "qsoftcore",
    "qatom",
    "hmr",
]


def _compile_hmr_driver(workdir: Path, driver_src: str) -> Path:
    """Compile a small Fortran test driver directly against Q6's hmr module."""
    gfortran = shutil.which("gfortran")
    if gfortran is None:
        pytest.skip("gfortran not available")

    workdir.mkdir(parents=True, exist_ok=True)
    driver_f90 = workdir / "driver.f90"
    driver_exe = workdir / "driver"
    driver_f90.write_text(driver_src)

    base_flags = [
        "-ffree-line-length-none",
        "-fcray-pointer",
        "-fall-intrinsics",
        "-std=legacy",
        "-O2",
        "-DG95=1",
        "-w",
    ]

    if all((Q6_OBJ / f"{m}.o").is_file() for m in _MINIMAL_HMR_DEPS) and (Q6_OBJ / "hmr.mod").is_file():
        objs = [str(Q6_OBJ / f"{m}.o") for m in _MINIMAL_HMR_DEPS]
        cmd = [gfortran, *base_flags, f"-I{Q6_OBJ}", str(driver_f90), *objs, "-o", str(driver_exe)]
        res = subprocess.run(cmd, cwd=str(workdir), capture_output=True, text=True)
        assert res.returncode == 0, f"Driver compile failed:\n{res.stderr}\n{res.stdout}"
        return driver_exe

    # Fallback: compile the minimal object set into workdir
    obj_paths: list[str] = []
    for m in _MINIMAL_HMR_DEPS:
        src = Q6_SRC / f"{m}.f90"
        obj = workdir / f"{m}.o"
        res = subprocess.run(
            [gfortran, *base_flags, f"-I{workdir}", f"-J{workdir}", "-c", str(src), "-o", str(obj)],
            cwd=str(workdir),
            capture_output=True,
            text=True,
        )
        assert res.returncode == 0, f"Failed compiling {m}.f90:\n{res.stderr}\n{res.stdout}"
        obj_paths.append(str(obj))

    res = subprocess.run(
        [gfortran, *base_flags, f"-I{workdir}", str(driver_f90), *obj_paths, "-o", str(driver_exe)],
        cwd=str(workdir),
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0, f"Driver link failed:\n{res.stderr}\n{res.stdout}"
    return driver_exe


def _build_t4l_water_leg(workdir: Path) -> Path:
    if not QPREP.is_file():
        pytest.skip("qprep must be compiled in src/q6")
    workdir.mkdir(parents=True, exist_ok=True)
    for fname in (
        "benzene.lib",
        "toluene_renumber.lib",
        "AMBER14sb_benzene_toluene_merged.prm",
        "benzene_toluene.pdb",
        "FEP1.fep",
    ):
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
    return workdir / "dualtop.top"


def _parse_mass_lines(stdout: str) -> dict[int, tuple[float, str, float, str]]:
    """Parse `MASS <idx> <m_f64> <m_hex64> <winv_f32> <winv_hex32>` lines."""
    out: dict[int, tuple[float, str, float, str]] = {}
    for line in stdout.splitlines():
        if line.startswith("MASS "):
            parts = line.split()
            idx = int(parts[1])
            out[idx] = (float(parts[2]), parts[3], float(parts[4]), parts[5])
    return out


# ---------------------------------------------------------------------------
# 1. Methyl groups at hmr_mass=4.0: uniform cap, C=4.0, total mass <= 1e-12
# ---------------------------------------------------------------------------
def test_f4_methyl_hmr_4_0_uniform_cap_and_mass_conservation(tmp_path: Path):
    """F4: At hmr_mass=4.0, all 3 H on -CH3 get identical ~3.678 amu, C=4.0 amu, mass conserved <= 1e-12."""
    driver = r"""
program test_methyl_4_0
  use sizes
  use topo
  use qatom
  use hmr
  implicit none

  integer :: i, natom
  integer(tiny), allocatable :: iqatom(:)
  real, allocatable :: winv(:)
  real(8) :: mass_before, mass_after
  integer(8) :: m_bits
  integer(4) :: w_bits

  ! Atoms:
  !  1: C (12.011) -CH3 (H: 2, 3, 4)
  !  5: C (12.01)  -CH3 (H: 6, 7, 8)
  !  9: C (12.01)  -CH  (H: 10)  [uncapped]
  ! 11: OW (16.0), 12: HW (1.008), 13: HW (1.008) [solvent, > nat_solute]
  natom = 13
  nat_solute = 10
  nat_pro = natom
  nqat = 0
  nqbond = 0

  allocate(iaclib(4))
  iaclib(1)%mass = 12.011_8
  iaclib(2)%mass = 12.01_8
  iaclib(3)%mass = 1.008_8
  iaclib(4)%mass = 16.0_8

  allocate(iac(natom))
  iac = (/ 1_tiny, 3_tiny, 3_tiny, 3_tiny, &
           2_tiny, 3_tiny, 3_tiny, 3_tiny, &
           2_tiny, 3_tiny, &
           4_tiny, 3_tiny, 3_tiny /)

  nbonds = 10
  allocate(bnd(nbonds))
  ! C1-H2, C1-H3, C1-H4
  bnd(1) = bond_type(1, 2, 1)
  bnd(2) = bond_type(1, 3, 1)
  bnd(3) = bond_type(1, 4, 1)
  ! C5-H6, C5-H7, C5-H8
  bnd(4) = bond_type(5, 6, 1)
  bnd(5) = bond_type(5, 7, 1)
  bnd(6) = bond_type(5, 8, 1)
  ! C9-H10
  bnd(7) = bond_type(9, 10, 1)
  ! C1-C5 (heavy-heavy)
  bnd(8) = bond_type(1, 5, 1)
  ! Water bonds (beyond nat_solute)
  bnd(9)  = bond_type(11, 12, 1)
  bnd(10) = bond_type(11, 13, 1)

  allocate(iqatom(natom), winv(natom))
  iqatom(:) = 0_tiny
  winv(:) = real(1.0_8 / iaclib(iac(:))%mass)
  mass_before = sum(iaclib(iac(1:nat_solute))%mass)

  hmr_mass = 4.0_8
  hmr_qatoms = .false.
  call apply_hmr(natom, iqatom, winv, .false.)
  mass_after = sum(hmr_atom_mass(1:nat_solute))

  write(*,'(a,es24.16,1x,es24.16,1x,es24.16)') 'TOTAL_MASS ', mass_before, mass_after, abs(mass_after - mass_before)
  do i = 1, natom
    m_bits = transfer(hmr_atom_mass(i), 0_8)
    w_bits = transfer(winv(i), 0_4)
    write(*,'(a,i4,1x,es24.16,1x,z16.16,1x,es16.8,1x,z8.8)') 'MASS ', i, hmr_atom_mass(i), m_bits, winv(i), w_bits
  end do

  call hmr_cleanup()
end program test_methyl_4_0
"""
    exe = _compile_hmr_driver(tmp_path / "methyl_4_0", driver)
    res = subprocess.run([str(exe)], capture_output=True, text=True, check=True)
    out = res.stdout

    masses = _parse_mass_lines(out)
    assert len(masses) == 13

    # Methyl 1 (C=12.011): all 3 H get bitwise-identical mass = 1.008 + (12.011 - 4.0)/3
    expected_h1 = 1.008 + (12.011 - 4.0) / 3.0
    assert masses[2][1] == masses[3][1] == masses[4][1], "Methyl-1 H masses must be bitwise identical"
    for hi in (2, 3, 4):
        assert abs(masses[hi][0] - expected_h1) < 1e-14
    assert masses[1][0] >= 4.0
    assert abs(masses[1][0] - 4.0) < 1e-14

    # Methyl 2 (C=12.01): all 3 H get bitwise-identical mass = 1.008 + (12.01 - 4.0)/3 = 3.678
    expected_h2 = 1.008 + (12.01 - 4.0) / 3.0
    assert masses[6][1] == masses[7][1] == masses[8][1], "Methyl-2 H masses must be bitwise identical"
    for hi in (6, 7, 8):
        assert abs(masses[hi][0] - expected_h2) < 1e-14
    assert masses[5][0] >= 4.0
    assert abs(masses[5][0] - 4.0) < 1e-14

    # Uncapped CH (C=12.01, H=1.008) -> H=4.0, C=9.018
    assert abs(masses[10][0] - 4.0) < 1e-15
    assert abs(masses[9][0] - (12.01 - (4.0 - 1.008))) < 1e-14

    # Solvent waters (> nat_solute) untouched
    assert masses[11][0] == pytest.approx(16.0, abs=0.0)
    assert masses[12][0] == pytest.approx(1.008, abs=0.0)
    assert masses[13][0] == pytest.approx(1.008, abs=0.0)

    # Total solute mass conserved to <= 1e-12
    m_tot = re.search(r"TOTAL_MASS\s+(\S+)\s+(\S+)\s+(\S+)", out)
    assert m_tot is not None, out
    assert float(m_tot.group(3)) <= 1e-12

    # Capped heavy atoms and effective H mass logged
    assert re.search(r"HMR applied to\s+7 solute H-bonds", out), out
    assert re.search(
        r"HMR capped\s+2 heavy atoms \(\s*6 bonds where heavy-atom mass would drop below 4\.0 amu; effective H mass =\s*3\.6780 \.\.\s*3\.6783 amu\)",
        out,
    ), out


# ---------------------------------------------------------------------------
# 2. Bitwise parity at hmr_mass=3.024 vs fe64c831 on real T4L benzene-toluene
# ---------------------------------------------------------------------------
def test_f4_hmr_3_024_bitwise_unchanged_vs_fe64c831(tmp_path: Path):
    """F4: At hmr_mass=3.024 (no capped centres), hmr_atom_mass and winv are bitwise-identical to fe64c831."""
    leg = tmp_path / "leg"
    top_path = _build_t4l_water_leg(leg)

    driver = f"""
program test_bitwise_3024
  use sizes
  use topo
  use qatom
  use hmr
  implicit none

  logical :: ok
  integer :: i, ib, ia, ja, ih, iheavy, n_diff_m, n_diff_w, n_repart_ref
  integer(tiny), allocatable :: iqatom(:)
  real, allocatable :: winv_new(:), winv_ref(:)
  real(8), allocatable :: mass_ref(:)
  logical, allocatable :: h_rep(:)
  real(8) :: m_i0, m_j0, delta_m, max_mass_err
  integer(8) :: b_new, b_ref
  integer(4) :: w_new, w_ref

  ok = topo_load('{top_path}', 6.01)
  if (.not. ok) stop 10

  ! Mark all solute atoms as Q-atoms (mirrors benzene->toluene FEP with hmr_qatoms=on)
  nqat = nat_solute
  nqbond = 0
  allocate(iqatom(nat_pro))
  iqatom(:) = 0_tiny
  do i = 1, nat_solute
    iqatom(i) = int(i, tiny)
  end do

  allocate(winv_new(nat_pro), winv_ref(nat_pro), mass_ref(nat_pro), h_rep(max(1, nat_solute)))
  winv_new(:) = real(1.0_8 / iaclib(iac(:))%mass)
  winv_ref(:) = winv_new(:)

  ! Reference: exact fe64c831 sequential per-bond loop at hmr_mass = 3.024
  mass_ref(1:nat_pro) = iaclib(iac(1:nat_pro))%mass
  h_rep(:) = .false.
  n_repart_ref = 0
  do ib = 1, nbonds
    if (bnd(ib)%cod <= 0) cycle
    ia = bnd(ib)%i
    ja = bnd(ib)%j
    if (ia > nat_solute .or. ja > nat_solute) cycle
    m_i0 = iaclib(iac(ia))%mass
    m_j0 = iaclib(iac(ja))%mass
    if (m_i0 <= 0.0_8 .or. m_j0 <= 0.0_8) cycle
    if (m_i0 < 3.0_8 .and. m_j0 >= 8.0_8) then
      ih = ia; iheavy = ja
    else if (m_j0 < 3.0_8 .and. m_i0 >= 8.0_8) then
      ih = ja; iheavy = ia
    else
      cycle
    end if
    if (h_rep(ih)) cycle
    delta_m = 3.024_8 - mass_ref(ih)
    if (delta_m <= 0.0_8) cycle
    if (mass_ref(iheavy) - delta_m < 4.0_8) cycle
    mass_ref(ih) = 3.024_8
    mass_ref(iheavy) = mass_ref(iheavy) - delta_m
    h_rep(ih) = .true.
    n_repart_ref = n_repart_ref + 1
  end do
  if (n_repart_ref > 0) then
    winv_ref(1:nat_solute) = real(1.0_8 / mass_ref(1:nat_solute))
  end if

  ! New apply_hmr at hmr_mass = 3.024
  hmr_mass = 3.024_8
  hmr_qatoms = .true.
  call apply_hmr(nat_pro, iqatom, winv_new, .true.)

  n_diff_m = 0
  n_diff_w = 0
  do i = 1, nat_pro
    b_new = transfer(hmr_atom_mass(i), 0_8)
    b_ref = transfer(mass_ref(i), 0_8)
    w_new = transfer(winv_new(i), 0_4)
    w_ref = transfer(winv_ref(i), 0_4)
    if (b_new /= b_ref) n_diff_m = n_diff_m + 1
    if (w_new /= w_ref) n_diff_w = n_diff_w + 1
  end do
  max_mass_err = abs(sum(hmr_atom_mass(1:nat_solute)) - sum(iaclib(iac(1:nat_solute))%mass))
  write(*,'(a,i6,1x,i6,1x,i6,1x,i6,1x,es24.16)') 'PARITY_3024 ', nat_solute, n_repart_ref, n_diff_m, n_diff_w, max_mass_err

  ! Also verify real toluene dualtop at hmr_mass = 4.0
  winv_new(:) = real(1.0_8 / iaclib(iac(:))%mass)
  hmr_mass = 4.0_8
  call apply_hmr(nat_pro, iqatom, winv_new, .true.)
  max_mass_err = abs(sum(hmr_atom_mass(1:nat_solute)) - sum(iaclib(iac(1:nat_solute))%mass))
  write(*,'(a,es24.16)') 'MASS_ERR_40 ', max_mass_err
  do i = 1, nat_solute
    b_new = transfer(hmr_atom_mass(i), 0_8)
    w_new = transfer(winv_new(i), 0_4)
    write(*,'(a,i4,1x,es24.16,1x,z16.16,1x,es16.8,1x,z8.8)') 'MASS ', i, hmr_atom_mass(i), b_new, winv_new(i), w_new
  end do

  call hmr_cleanup()
end program test_bitwise_3024
"""
    exe = _compile_hmr_driver(tmp_path / "bitwise_3024", driver)
    res = subprocess.run([str(exe)], capture_output=True, text=True, check=True)
    out = res.stdout

    m_par = re.search(r"PARITY_3024\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\S+)", out)
    assert m_par is not None, out
    nat_solute = int(m_par.group(1))
    n_repart_ref = int(m_par.group(2))
    n_diff_m = int(m_par.group(3))
    n_diff_w = int(m_par.group(4))
    err_3024 = float(m_par.group(5))

    assert nat_solute > 0 and n_repart_ref == 14
    assert n_diff_m == 0, f"Expected 0 bitwise mass diffs vs fe64c831, got {n_diff_m}"
    assert n_diff_w == 0, f"Expected 0 bitwise winv diffs vs fe64c831, got {n_diff_w}"
    assert err_3024 <= 1e-12

    # Check real toluene dualtop at 4.0 amu: tutorial toluene prm uses C=12.01, H=1.01 -> 1.01 + (12.01-4.0)/3 = 3.68
    m_err40 = re.search(r"MASS_ERR_40\s+(\S+)", out)
    assert m_err40 is not None and float(m_err40.group(1)) <= 1e-12
    masses = _parse_mass_lines(out)
    expected_tol_h = 1.01 + (12.01 - 4.0) / 3.0
    methyl_hs = [v for v in masses.values() if abs(v[0] - expected_tol_h) < 1e-12]
    capped_cs = [v for v in masses.values() if abs(v[0] - 4.0) < 1e-12 and v[0] >= 4.0]
    assert len(methyl_hs) == 3, f"Expected 3 methyl H at {expected_tol_h} amu, got {methyl_hs}"
    assert methyl_hs[0][1] == methyl_hs[1][1] == methyl_hs[2][1], "All 3 methyl H must be bitwise identical"
    # 11 uncapped H are also at 4.0 amu + 1 capped methyl C at 4.0 amu = 12 atoms at 4.0 amu
    assert len(capped_cs) == 12


# ---------------------------------------------------------------------------
# 3. Edge cases: CH4, m_heavy <= 4.0, mixed H/D isotopes, Q-atom exclusions
# ---------------------------------------------------------------------------
def test_f4_edge_cases_methane_light_heavy_mixed_isotopes_qatoms(tmp_path: Path):
    """F4: CH4 at 3.024, m_heavy <= 4.0 (delta<=0), distinct H/D masses, and Q-atom/qbnd exclusions."""
    driver = r"""
program test_edge_cases
  use sizes
  use topo
  use qatom
  use hmr
  implicit none

  integer :: i, natom
  integer(tiny), allocatable :: iqatom(:)
  real, allocatable :: winv(:)
  real(8) :: err
  integer(8) :: m_bits
  integer(4) :: w_bits

  ! Case A: CH4 (C=12.011, 4xH=1.008) + light heavy atom (m=3.5, 1xH=1.008) + boundary heavy atom (m=4.0, 1xH=1.008)
  natom = 9
  nat_solute = 9
  nat_pro = 9
  nqat = 0
  nqbond = 0

  allocate(iaclib(5))
  iaclib(1)%mass = 12.011_8
  iaclib(2)%mass = 1.008_8
  iaclib(3)%mass = 3.5_8
  iaclib(4)%mass = 4.0_8
  iaclib(5)%mass = 2.014_8

  allocate(iac(natom))
  iac = (/ 1_tiny, 2_tiny, 2_tiny, 2_tiny, 2_tiny, &
           3_tiny, 2_tiny, &
           4_tiny, 2_tiny /)

  nbonds = 6
  allocate(bnd(nbonds))
  bnd(1) = bond_type(1, 2, 1)
  bnd(2) = bond_type(1, 3, 1)
  bnd(3) = bond_type(1, 4, 1)
  bnd(4) = bond_type(1, 5, 1)
  bnd(5) = bond_type(6, 7, 1)
  bnd(6) = bond_type(8, 9, 1)

  allocate(iqatom(natom), winv(natom))
  iqatom(:) = 0_tiny
  winv(:) = real(1.0_8 / iaclib(iac(:))%mass)

  hmr_mass = 3.024_8
  hmr_qatoms = .false.
  call apply_hmr(natom, iqatom, winv, .false.)
  err = abs(sum(hmr_atom_mass(1:nat_solute)) - sum(iaclib(iac(1:nat_solute))%mass))
  write(*,'(a,es24.16)') 'CASE_A_ERR ', err
  do i = 1, natom
    m_bits = transfer(hmr_atom_mass(i), 0_8)
    w_bits = transfer(winv(i), 0_4)
    write(*,'(a,i4,1x,es24.16,1x,z16.16)') 'CASE_A ', i, hmr_atom_mass(i), m_bits
  end do

  ! Case B: Mixed H/D on same Q-atom heavy centre (C=12.011, H1=1.008, H2=1.008, D3=2.014, H4=1.008 in redefined qbond)
  deallocate(iac, bnd, iqatom, winv)
  natom = 5
  nat_solute = 5
  nat_pro = 5
  nqat = 5
  nqbond = 1
  allocate(qbnd(1))
  qbnd(1)%i = 1
  qbnd(1)%j = 5

  allocate(iac(natom), iqatom(natom), winv(natom))
  iac = (/ 1_tiny, 2_tiny, 2_tiny, 5_tiny, 2_tiny /)
  iqatom = (/ 1_tiny, 2_tiny, 3_tiny, 4_tiny, 5_tiny /)
  nbonds = 4
  allocate(bnd(nbonds))
  bnd(1) = bond_type(1, 2, 1)
  bnd(2) = bond_type(1, 3, 1)
  bnd(3) = bond_type(1, 4, 1)
  bnd(4) = bond_type(1, 5, 1)

  ! B1: hmr_qatoms = .false. -> all Q bonds skipped, masses unchanged
  winv(:) = real(1.0_8 / iaclib(iac(:))%mass)
  hmr_mass = 4.0_8
  hmr_qatoms = .false.
  call apply_hmr(natom, iqatom, winv, .false.)
  write(*,'(a,l2,1x,es24.16)') 'CASE_B1 ', hmr_active, hmr_atom_mass(1)

  ! B2: hmr_qatoms = .true., hmr_mass = 4.0 -> sum_req = 2*2.992 + 1.986 = 7.970 <= 8.011 (UNCAPPED), qbnd 1-5 skipped
  winv(:) = real(1.0_8 / iaclib(iac(:))%mass)
  hmr_mass = 4.0_8
  hmr_qatoms = .true.
  call apply_hmr(natom, iqatom, winv, .true.)
  err = abs(sum(hmr_atom_mass(1:nat_solute)) - sum(iaclib(iac(1:nat_solute))%mass))
  write(*,'(a,es24.16)') 'CASE_B2_ERR ', err
  do i = 1, natom
    m_bits = transfer(hmr_atom_mass(i), 0_8)
    write(*,'(a,i4,1x,es24.16,1x,z16.16)') 'CASE_B2 ', i, hmr_atom_mass(i), m_bits
  end do

  ! B3: hmr_qatoms = .true., hmr_mass = 4.5 -> sum_req = 2*3.492 + 2.486 = 9.470 > 8.011 (CAPPED)
  !     cap_delta = 8.011/3 = 2.670333..., H1 & H2 get 1.008 + cap_delta, D3 capped at 4.5 (no overshoot), C >= 4.0
  winv(:) = real(1.0_8 / iaclib(iac(:))%mass)
  hmr_mass = 4.5_8
  hmr_qatoms = .true.
  call apply_hmr(natom, iqatom, winv, .true.)
  err = abs(sum(hmr_atom_mass(1:nat_solute)) - sum(iaclib(iac(1:nat_solute))%mass))
  write(*,'(a,es24.16)') 'CASE_B3_ERR ', err
  do i = 1, natom
    m_bits = transfer(hmr_atom_mass(i), 0_8)
    write(*,'(a,i4,1x,es24.16,1x,z16.16)') 'CASE_B3 ', i, hmr_atom_mass(i), m_bits
  end do

  call hmr_cleanup()
end program test_edge_cases
"""
    exe = _compile_hmr_driver(tmp_path / "edge_cases", driver)
    res = subprocess.run([str(exe)], capture_output=True, text=True, check=True)
    out = res.stdout

    def _parse_tag(tag: str) -> dict[int, tuple[float, str]]:
        d: dict[int, tuple[float, str]] = {}
        for line in out.splitlines():
            if line.startswith(f"{tag} "):
                p = line.split()
                d[int(p[1])] = (float(p[2]), p[3])
        return d

    # Case A: CH4 at 3.024 capped uniformly + light/boundary heavy atoms skipped
    a_err = float(re.search(r"CASE_A_ERR\s+(\S+)", out).group(1))
    assert a_err <= 1e-12
    a = _parse_tag("CASE_A")
    exp_ch4_h = 1.008 + (12.011 - 4.0) / 4.0
    assert a[2][1] == a[3][1] == a[4][1] == a[5][1], "All 4 CH4 H must be bitwise identical"
    for hi in (2, 3, 4, 5):
        assert abs(a[hi][0] - exp_ch4_h) < 1e-14
    assert a[1][0] >= 4.0 and abs(a[1][0] - 4.0) < 1e-14
    # Heavy atoms with mass 3.5 and 4.0 untouched
    assert a[6][0] == pytest.approx(3.5, abs=0.0)
    assert a[7][0] == pytest.approx(1.008, abs=0.0)
    assert a[8][0] == pytest.approx(4.0, abs=0.0)
    assert a[9][0] == pytest.approx(1.008, abs=0.0)
    assert re.search(r"HMR skipped\s+2 bonds on\s+2 heavy atoms where heavy-atom mass would drop below 4\.0 amu", out), out

    # Case B1: hmr_qatoms=.false. -> inactive, unchanged
    m_b1 = re.search(r"CASE_B1\s+([TF])\s+(\S+)", out)
    assert m_b1 is not None and m_b1.group(1) == "F" and float(m_b1.group(2)) == pytest.approx(12.011, abs=0.0)

    # Case B2: mixed H/D at 4.0 -> uncapped (sum_req=7.970 <= 8.011), qbnd 1-5 skipped
    b2_err = float(re.search(r"CASE_B2_ERR\s+(\S+)", out).group(1))
    assert b2_err <= 1e-12
    b2 = _parse_tag("CASE_B2")
    assert abs(b2[2][0] - 4.0) < 1e-15
    assert abs(b2[3][0] - 4.0) < 1e-15
    assert abs(b2[4][0] - 4.0) < 1e-15
    assert abs(b2[1][0] - (12.011 - 2.0 * (4.0 - 1.008) - (4.0 - 2.014))) < 1e-14
    assert b2[5][0] == pytest.approx(1.008, abs=0.0)  # redefined qbond skipped

    # Case B3: mixed H/D at 4.5 -> capped uniformly, D does not overshoot 4.5, C >= 4.0
    b3_err = float(re.search(r"CASE_B3_ERR\s+(\S+)", out).group(1))
    assert b3_err <= 1e-12
    b3 = _parse_tag("CASE_B3")
    cap_d = (12.011 - 4.0) / 3.0
    assert b3[2][1] == b3[3][1], "Both protiums must receive identical mass"
    assert abs(b3[2][0] - (1.008 + cap_d)) < 1e-14
    assert abs(b3[4][0] - 4.5) < 1e-14  # deuterium capped at hmr_mass, not 2.014 + cap_d
    assert b3[1][0] >= 4.0
    assert abs(b3[1][0] - (12.011 - 2.0 * cap_d - (4.5 - 2.014))) < 1e-14
    assert b3[5][0] == pytest.approx(1.008, abs=0.0)  # redefined qbond still skipped


# ---------------------------------------------------------------------------
# 4. End-to-end qdyn test on T4L benzene->toluene water leg
# ---------------------------------------------------------------------------
@pytest.mark.integration
@pytest.mark.skipif(
    not (QDYN.is_file() and QPREP.is_file()),
    reason="qdyn and qprep must be compiled in src/q6",
)
def test_f4_qdyn_end_to_end_toluene_methyl_4_0_and_3_024(tmp_path: Path):
    """F4 end-to-end: qdyn repartitions all 14 solute H-bonds at hmr_mass=4.0 with 1 capped methyl C (~3.678 amu)."""
    leg = tmp_path / "leg"
    _build_t4l_water_leg(leg)

    def _run(name: str, hmr_mass: float, mpi_ranks: int = 1) -> tuple[Path, subprocess.CompletedProcess[str]]:
        wdir = tmp_path / name
        wdir.mkdir(parents=True, exist_ok=True)
        shutil.copy(leg / "dualtop.top", wdir / "dualtop.top")
        shutil.copy(leg / "FEP1.fep", wdir / "FEP1.fep")
        inp = f"""[MD]
steps                     5
stepsize                  1.0
temperature               298.0
bath_coupling             100.0
thermostat                csvr
random_seed               101
initial_temperature       298.0
constrain_solvent         on
constrain_hydrogens       on
constrain_solute          off
constraint_algorithm      lincs settle
lrf                       on
separate_scaling          on
fast_nonbond              on
nb_precision              double
hmr_mass                  {hmr_mass}
hmr_qatoms                on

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
final                     final.re
fep                       FEP1.fep
energy                    md.en

[lambdas]
0.500 0.500
"""
        (wdir / "md.inp").write_text(inp)
        cmd = [str(QDYN), "md.inp"] if mpi_ranks == 1 else ["mpirun", "-np", str(mpi_ranks), str(QDYNP), "md.inp"]
        return wdir, subprocess.run(cmd, cwd=str(wdir), capture_output=True, text=True, timeout=120)

    # hmr_mass = 4.0: all 14 H-bonds repartitioned, 1 methyl C capped (3 bonds, effective H mass 3.6800 amu for C=12.01, H=1.01)
    w40, res40 = _run("qdyn_40", 4.0)
    assert res40.returncode == 0 and "terminated normally" in res40.stdout, res40.stdout[-1500:]
    assert re.search(r"HMR applied to\s+14 solute H-bonds \(target H mass =\s*4\.0000 amu\)", res40.stdout), res40.stdout
    assert re.search(
        r"HMR capped\s+1 heavy atoms \(\s*3 bonds where heavy-atom mass would drop below 4\.0 amu; effective H mass =\s*3\.6800 amu\)",
        res40.stdout,
    ), res40.stdout
    m_tot40 = re.search(r"HMR solute total mass: before =\s*([0-9.]+) amu, after =\s*([0-9.]+) amu", res40.stdout)
    assert m_tot40 is not None and m_tot40.group(1) == m_tot40.group(2)

    # hmr_mass = 3.024: all 14 H-bonds repartitioned, 0 capped heavy atoms
    _, res3024 = _run("qdyn_3024", 3.024)
    assert res3024.returncode == 0 and "terminated normally" in res3024.stdout, res3024.stdout[-1500:]
    assert re.search(r"HMR applied to\s+14 solute H-bonds \(target H mass =\s*3\.0240 amu\)", res3024.stdout), res3024.stdout
    assert "HMR capped" not in res3024.stdout
    assert "would drop below 4.0 amu" not in res3024.stdout

    # Optional 2-rank MPI parity at hmr_mass=4.0
    if os.environ.get("Q_TEST_MPI") == "1" and QDYNP.is_file() and shutil.which("mpirun"):
        w40_mpi, res40_mpi = _run("qdynp_40", 4.0, mpi_ranks=2)
        assert res40_mpi.returncode == 0 and "terminated normally" in res40_mpi.stdout, res40_mpi.stdout[-1500:]
        en_ser = read_en_records(w40 / "md.en", nstates=2)
        en_mpi = read_en_records(w40_mpi / "md.en", nstates=2)
        assert float(np.max(np.abs(en_mpi["total"] - en_ser["total"]))) <= 1.0e-10
