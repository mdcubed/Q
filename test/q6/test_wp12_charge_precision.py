"""WP-12 tests for FP64 atomic charges, f10.6 topology format, and MPI broadcasts.

Covers:
  - FP64 charge pipeline in qprep (crg_lib, crg) writing 10(f10.6,1x) into .top:
    preserves 6-decimal AMBER14sb + Lipid21 POP charges to < 1e-12 e total charge
    error vs ~8e-3 e truncation drift under legacy f7.4.
  - Backward compatibility of legacy f7.4 topologies loaded by qdyn.
  - 2-rank MPI (qdynp) parity vs serial qdyn with 6-decimal crg / qcrg / crg_ow /
    crg_hw broadcast via MPI_REAL8 under nb_precision double.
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
QDYN = Path(os.environ.get("QDYN", str(Q6_SRC / "qdyn")))
QDYNP = Path(os.environ.get("QDYNP", str(Q6_SRC / "qdynp")))
QPREP = Path(os.environ.get("QPREP", str(Q6_SRC / "qprep")))

AMBER_LIB = PROJECT_ROOT / "src" / "QligFEP" / "FF" / "AMBER14sb.lib"
MEMB_PRM = (
    PROJECT_ROOT
    / "tutorials"
    / "membrane"
    / "qligfep"
    / "precomputed"
    / "4_fep"
    / "2.protein"
    / "FEP_2cb_2ch"
    / "inputfiles"
    / "AMBER14sb_2cb_2ch_merged.prm"
)
TYK2_PDB = PROJECT_ROOT / "tutorials" / "Tyk2" / "setupFEP" / "amber" / "protein.pdb"
WATER_PDB = (
    PROJECT_ROOT
    / "tutorials"
    / "membrane"
    / "qligfep"
    / "precomputed"
    / "4_fep"
    / "2.protein"
    / "FEP_2cb_2ch"
    / "inputfiles"
    / "water.pdb"
)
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


def _extract_lib_atom_names(lib_path: Path, resname: str) -> list[str]:
    lines = lib_path.read_text().splitlines()
    start = lines.index(f"{{{resname}}}") + 1
    in_atoms = False
    atoms: list[str] = []
    for line in lines[start:]:
        s = line.strip()
        if s.startswith("{"):
            break
        if s.startswith("["):
            in_atoms = s.lower() == "[atoms]"
            continue
        if in_atoms and s and not s.startswith("!"):
            atoms.append(s.split()[1])
    assert atoms, f"No atoms found for {{{resname}}} in {lib_path}"
    return atoms


def _parse_top_charges(top_path: Path) -> tuple[int, list[str], np.ndarray]:
    lines = top_path.read_text().splitlines()
    i = 0
    nat_pro = 0
    raw_tokens: list[str] = []
    while i < len(lines):
        if "No. of atomic charges" in lines[i]:
            nat_pro = int(lines[i].split()[0])
            i += 1
            while i < len(lines) and len(raw_tokens) < nat_pro:
                raw_tokens.extend(lines[i].split())
                i += 1
            break
        i += 1
    assert nat_pro > 0 and len(raw_tokens) == nat_pro
    return nat_pro, raw_tokens, np.asarray([float(t) for t in raw_tokens], dtype=float)


def _rewrite_top_charges_f7_4(src_top: Path, dst_top: Path) -> None:
    """Rewrite .top charges block using legacy 10(f7.4,1x) formatting."""
    lines = src_top.read_text().splitlines()
    out_lines: list[str] = []
    i = 0
    while i < len(lines):
        out_lines.append(lines[i])
        if "No. of atomic charges" in lines[i]:
            nat_pro = int(lines[i].split()[0])
            i += 1
            vals: list[float] = []
            while i < len(lines) and len(vals) < nat_pro:
                vals.extend(float(t) for t in lines[i].split())
                i += 1
            for start in range(0, nat_pro, 10):
                chunk = vals[start : start + 10]
                out_lines.append(" ".join(f"{v:7.4f}" for v in chunk) + " ")
            continue
        i += 1
    dst_top.write_text("\n".join(out_lines) + "\n")


def _build_t4l_water_leg(workdir: Path) -> Path:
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
    return workdir / "dualtop.top"


def test_wp12_amber14sb_and_lipid21_f10_6_charge_precision(tmp_path: Path):
    """WP-12: qprep preserves 6-decimal AMBER14sb + Lipid21 charges (err < 1e-12 e)."""
    pop_atoms = _extract_lib_atom_names(AMBER_LIB, "POP")
    n_lipids = 14

    pdb_lines: list[str] = []
    atom_idx = 1
    for res_idx in range(1, n_lipids + 1):
        z_off = (res_idx - 7) * 0.5
        for k, aname in enumerate(pop_atoms):
            x = (k % 10) * 1.5
            y = ((k // 10) % 14) * 1.5
            z = z_off
            pdb_lines.append(
                f"ATOM  {atom_idx:5d} {aname:<4s} POP  {res_idx:4d}    {x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00"
            )
            atom_idx += 1
    pdb_lines.append("END")

    (tmp_path / "pop14.pdb").write_text("\n".join(pdb_lines) + "\n")
    (tmp_path / "AMBER14sb.lib").symlink_to(AMBER_LIB)
    (tmp_path / "ff.prm").symlink_to(MEMB_PRM)

    qprep_pop = (
        "rl AMBER14sb.lib\n"
        "rprm ff.prm\n"
        "rp pop14.pdb\n"
        "boundary 1 7.0 10.0 0.0 100.0\n"
        "maketop pop14\n"
        "writetop pop14.top\n"
        "q\n"
    )
    res_pop = subprocess.run([str(QPREP)], input=qprep_pop, cwd=str(tmp_path), capture_output=True, text=True, check=True)
    assert "Topology successfully generated" in res_pop.stdout

    nat_pop, tok_pop, crg_pop = _parse_top_charges(tmp_path / "pop14.top")
    assert nat_pop == n_lipids * len(pop_atoms)
    # 6-decimal format preserved verbatim in .top
    assert "0.910403" in tok_pop
    assert "-0.671566" in tok_pop
    pop_err = abs(float(np.sum(crg_pop)) - round(float(np.sum(crg_pop))))
    assert pop_err < 1.0e-12, f"POP14 FP64 charge sum error {pop_err} >= 1e-12"

    # Legacy f7.4 truncation of those same 14 POP lipids produces ~8.4e-3 e error
    f74_sum = sum(float(f"{v:7.4f}") for v in crg_pop)
    assert abs(f74_sum - round(f74_sum)) > 5.0e-3

    # Also verify full AMBER14sb protein (Tyk2) preserves integer net charge -7 to < 1e-12 e
    prot_lines = [l for l in TYK2_PDB.read_text().splitlines() if l.startswith(("ATOM", "HETATM"))]
    coords = [(float(l[30:38]), float(l[38:46]), float(l[46:54])) for l in prot_lines]
    cx = sum(c[0] for c in coords) / len(coords)
    cy = sum(c[1] for c in coords) / len(coords)
    cz = sum(c[2] for c in coords) / len(coords)
    (tmp_path / "tyk2.pdb").symlink_to(TYK2_PDB)
    (tmp_path / "water.pdb").symlink_to(WATER_PDB)

    qprep_tyk2 = (
        "rl AMBER14sb.lib\n"
        "rprm ff.prm\n"
        "rp tyk2.pdb\n"
        f"boundary 1 {cx:.3f} {cy:.3f} {cz:.3f} 25.0\n"
        f"solvate {cx:.3f} {cy:.3f} {cz:.3f} 25.0 4 water.pdb\n"
        "maketop tyk2\n"
        "writetop tyk2.top\n"
        "q\n"
    )
    res_tyk2 = subprocess.run([str(QPREP)], input=qprep_tyk2, cwd=str(tmp_path), capture_output=True, text=True, check=True)
    assert "Topology successfully generated" in res_tyk2.stdout
    _, _, crg_tyk2 = _parse_top_charges(tmp_path / "tyk2.top")
    tyk2_err = abs(float(np.sum(crg_tyk2)) - round(float(np.sum(crg_tyk2))))
    assert tyk2_err < 1.0e-12, f"Tyk2 FP64 charge sum error {tyk2_err} >= 1e-12"


def test_wp12_legacy_f7_4_topology_and_mpi_charge_broadcast(tmp_path: Path):
    """WP-12: legacy f7.4 .top loads cleanly and qdynp MPI_REAL8 broadcasts match serial."""
    leg_dir = tmp_path / "t4l_wat"
    top_fp64 = _build_t4l_water_leg(leg_dir)
    top_f74 = tmp_path / "dualtop_f74.top"
    _rewrite_top_charges_f7_4(top_fp64, top_f74)

    # Inject 6-decimal Q-atom charge precision into FEP1.fep so qcrg MPI_REAL8 broadcast is exercised too
    fep_text = (leg_dir / "FEP1.fep").read_text()
    fep_lines = []
    in_qcrg = False
    patched_qcrg = False
    for line in fep_text.splitlines():
        s = line.strip()
        if s.startswith("["):
            in_qcrg = s.lower() == "[change_charges]"
            fep_lines.append(line)
            continue
        if in_qcrg and not patched_qcrg and s and not s.startswith("!"):
            toks = s.split()
            if len(toks) >= 3:
                toks[1] = f"{float(toks[1]) + 0.000123:.6f}"
                toks[2] = f"{float(toks[2]) - 0.000123:.6f}"
                line = "  ".join(toks)
                patched_qcrg = True
        fep_lines.append(line)
    assert patched_qcrg
    (leg_dir / "FEP1.fep").write_text("\n".join(fep_lines) + "\n")

    md_inp = """[MD]
steps                     5
stepsize                  1.0
temperature               298.0
bath_coupling             10.0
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
output                    1

[files]
topology                  dualtop.top
final                     md.re
fep                       FEP1.fep
energy                    md.en

[lambdas]
0.500 0.500
"""

    def run_md(subdir: str, top_src: Path, mpi_ranks: int = 1) -> dict[str, np.ndarray]:
        wdir = tmp_path / subdir
        wdir.mkdir(parents=True, exist_ok=True)
        shutil.copy(top_src, wdir / "dualtop.top")
        shutil.copy(leg_dir / "FEP1.fep", wdir / "FEP1.fep")
        (wdir / "md.inp").write_text(md_inp)
        cmd = [str(QDYN), "md.inp"] if mpi_ranks == 1 else ["mpirun", "-np", str(mpi_ranks), str(QDYNP), "md.inp"]
        res = subprocess.run(cmd, cwd=str(wdir), capture_output=True, text=True, timeout=120)
        out = res.stdout + res.stderr
        assert res.returncode == 0 and "terminated normally" in out, out[-1500:]
        return read_en_records(wdir / "md.en", nstates=2)

    en_fp64 = run_md("ser_fp64", top_fp64)
    en_f74 = run_md("ser_f74", top_f74)
    assert np.all(np.isfinite(en_f74["total"]))
    assert float(np.max(np.abs(en_fp64["total"][0] - en_f74["total"][0]))) < 0.5

    if os.environ.get("Q_TEST_MPI") == "1" and QDYNP.is_file() and shutil.which("mpirun"):
        en_mpi = run_md("mpi_fp64", top_fp64, mpi_ranks=2)
        for k in ("total", "qw_el", "qq_el", "qp_el", "qx_el"):
            assert float(np.max(np.abs(en_mpi[k][0] - en_fp64[k][0]))) <= 1.0e-12, f"step 0 MPI mismatch in {k}"
            assert float(np.max(np.abs(en_mpi[k] - en_fp64[k]))) <= 1.0e-10, f"steps 0..4 MPI mismatch in {k}"
