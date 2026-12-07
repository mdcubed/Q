"""Q6 regression tests for B1, A3/Q5, B3, and Q7 invariants."""

from __future__ import annotations

import math
import os
import re
import shutil
import subprocess
import sys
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


def _run_qdyn(workdir: Path, inp_name: str = "test.inp") -> str:
    res = subprocess.run(
        [str(_require_qdyn()), inp_name],
        cwd=str(workdir),
        capture_output=True,
        text=True,
        timeout=180,
    )
    out = res.stdout + res.stderr
    assert res.returncode == 0, out[-3000:]
    assert "terminated normally" in res.stdout, out[-3000:]
    return res.stdout


def _parse_step0_sum_energy(out: str) -> tuple[float, float, float]:
    m = re.search(
        r"Energy summary at step\s+0.*?^SUM\s+([+-]?\d+\.\d+)\s+([+-]?\d+\.\d+)\s+([+-]?\d+\.\d+)",
        out,
        flags=re.MULTILINE | re.DOTALL,
    )
    assert m is not None, f"Could not parse step-0 SUM energy:\n{out[-2000:]}"
    return float(m.group(1)), float(m.group(2)), float(m.group(3))


def _write_benzylammonium_ff(workdir: Path) -> list[tuple[str, float]]:
    """Write benzylammonium (BNZ, +1, 18 atoms) + TIP3P water force field."""
    # 18-atom benzylammonium: C1-C6 ring, C7 methylene, N1 ammonium, H1..H5 ring, H6-H7 methylene, H8-H10 NH3+
    atoms = [
        ("C1", "ca", 0.0500),
        ("C2", "ca", -0.1100),
        ("C3", "ca", -0.1100),
        ("C4", "ca", -0.1100),
        ("C5", "ca", -0.1100),
        ("C6", "ca", -0.1100),
        ("H1", "ha", 0.1300),
        ("H2", "ha", 0.1300),
        ("H3", "ha", 0.1300),
        ("H4", "ha", 0.1300),
        ("H5", "ha", 0.1300),
        ("C7", "c3", 0.0800),
        ("H6", "hc", 0.0900),
        ("H7", "hc", 0.0900),
        ("N1", "n4", -0.3400),
        ("H8", "hn", 0.3100),
        ("H9", "hn", 0.3100),
        ("H10", "hn", 0.3100),
    ]
    assert abs(sum(q for _, _, q in atoms) - 1.0) < 1e-12

    atom_lines = "\n".join(f"  {idx:2d}  {name:<3s}  {atype:<3s}  {q:8.4f}" for idx, (name, atype, q) in enumerate(atoms, 1))
    bonds = [
        ("C1", "C2"), ("C2", "C3"), ("C3", "C4"), ("C4", "C5"), ("C5", "C6"), ("C6", "C1"),
        ("C2", "H1"), ("C3", "H2"), ("C4", "H3"), ("C5", "H4"), ("C6", "H5"),
        ("C1", "C7"), ("C7", "H6"), ("C7", "H7"), ("C7", "N1"),
        ("N1", "H8"), ("N1", "H9"), ("N1", "H10"),
    ]
    bond_lines = "\n".join(f"  {a}  {b}" for a, b in bonds)
    (workdir / "bnz.lib").write_text(
        "{BNZ} ! Benzylammonium (+1)\n"
        "[info]\n"
        "SYBYLtype RESIDUE\n"
        "[atoms]\n"
        f"{atom_lines}\n"
        "[bonds]\n"
        f"{bond_lines}\n"
        "[charge_groups]\n"
        "  " + " ".join(name for name, _, _ in atoms) + "\n"
        "*----\n"
        "{HOH} ! TIP3P water\n"
        "[info]\n"
        "solvent 1\n"
        "density 0.0335\n"
        "[atoms]\n"
        "  1 O  OW -0.8340\n"
        "  2 H1 HW  0.4170\n"
        "  3 H2 HW  0.4170\n"
        "[bonds]\n"
        "  O H1\n"
        "  O H2\n"
        "  H1 H2\n"
    )
    (workdir / "bnz.prm").write_text(
        "[options]\n"
        "name                           BnzFF\n"
        "type                           AMBER\n"
        "vdw_rule                       arithmetic\n"
        "scale_14                       0.8333\n"
        "switch_atoms                   on\n"
        "improper_potential             periodic\n"
        "improper_definition            explicit\n"
        "\n"
        "[atom_types]\n"
        "ca                1.9080      0.0     0.0860     1.9080    0.0430      12.01\n"
        "c3                1.9080      0.0     0.1094     1.9080    0.0547      12.01\n"
        "n4                1.8240      0.0     0.1700     1.8240    0.0850      14.01\n"
        "ha                1.4590      0.0     0.0150     1.4590    0.0075       1.008\n"
        "hc                1.4870      0.0     0.0157     1.4870    0.00785      1.008\n"
        "hn                0.6000      0.0     0.0157     0.6000    0.00785      1.008\n"
        "OW                1.7683      0.0     0.1520     1.7683    0.0760      16.00\n"
        "HW                0.0000      0.0     0.0000     0.0000    0.0000       1.008\n"
        "\n"
        "[bonds]\n"
        "ca  ca   500.0  1.400\n"
        "ca  ha   500.0  1.080\n"
        "ca  c3   400.0  1.510\n"
        "c3  hc   400.0  1.090\n"
        "c3  n4   400.0  1.490\n"
        "n4  hn   500.0  1.010\n"
        "HW  OW  1106.0  0.9572\n"
        "HW  HW  1106.0  1.5136\n"
        "\n"
        "[angles]\n"
        "ca  ca  ca  100.0 120.0\n"
        "ca  ca  ha  100.0 120.0\n"
        "ca  ca  c3  100.0 120.0\n"
        "ca  c3  hc  100.0 109.5\n"
        "ca  c3  n4  100.0 109.5\n"
        "hc  c3  hc  100.0 109.5\n"
        "hc  c3  n4  100.0 109.5\n"
        "c3  n4  hn  100.0 109.5\n"
        "hn  n4  hn  100.0 109.5\n"
        "HW  OW  HW  200.0 104.52\n"
        "OW  HW  HW    0.0  37.74\n"
        "\n"
        "[torsions]\n"
        "ca  ca  ca  ca  1.0 2.0 180.0 1\n"
        "ca  ca  ca  ha  1.0 2.0 180.0 1\n"
        "ca  ca  ca  c3  1.0 2.0 180.0 1\n"
        "ca  ca  c3  hc  0.5 3.0   0.0 1\n"
        "ca  ca  c3  n4  0.5 3.0   0.0 1\n"
        "ha  ca  ca  ha  1.0 2.0 180.0 1\n"
        "ha  ca  ca  c3  1.0 2.0 180.0 1\n"
        "ca  c3  n4  hn  0.5 3.0   0.0 1\n"
        "hc  c3  n4  hn  0.5 3.0   0.0 1\n"
        "\n"
        "[impropers]\n"
        "ca  ca  ca  ha  1.0 180.0\n"
        "ca  ca  ca  c3  1.0 180.0\n"
    )
    coords = [
        ("C1", (1.40, 0.00, 0.00)),
        ("C2", (0.70, 1.21, 0.00)),
        ("C3", (-0.70, 1.21, 0.00)),
        ("C4", (-1.40, 0.00, 0.00)),
        ("C5", (-0.70, -1.21, 0.00)),
        ("C6", (0.70, -1.21, 0.00)),
        ("H1", (1.24, 2.15, 0.00)),
        ("H2", (-1.24, 2.15, 0.00)),
        ("H3", (-2.48, 0.00, 0.00)),
        ("H4", (-1.24, -2.15, 0.00)),
        ("H5", (1.24, -2.15, 0.00)),
        ("C7", (2.91, 0.00, 0.00)),
        ("H6", (3.27, 0.89, 0.51)),
        ("H7", (3.27, -0.89, 0.51)),
        ("N1", (3.41, 0.00, -1.40)),
        ("H8", (4.42, 0.00, -1.40)),
        ("H9", (3.07, 0.82, -1.89)),
        ("H10", (3.07, -0.82, -1.89)),
    ]
    pdb_lines = [
        f"ATOM  {i:5d}  {name:<3s} BNZ     1    {x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00\n"
        for i, (name, (x, y, z)) in enumerate(coords, 1)
    ]
    pdb_lines.append("END\n")
    (workdir / "bnz.pdb").write_text("".join(pdb_lines))
    return [(atype, q) for _, atype, q in atoms]


@pytest.mark.parametrize("softcore_method", ["standard", "beutler", "gapsys"])
@pytest.mark.parametrize("boundary", ["sphere", "pbc"])
def test_b1_benzylammonium_elec_vdw_closure(tmp_path: Path, softcore_method: str, boundary: str) -> None:
    """B1: |U(elec, lam=1) - U(vdw, lam=0)| < 1e-6 kcal/mol on benzylammonium with decouple_intra_charges library."""
    if boundary == "pbc" and softcore_method != "standard":
        pytest.skip("Q6 PBC uses linear softcore path")

    atom_meta = _write_benzylammonium_ff(tmp_path)
    n_atoms = len(atom_meta)

    if boundary == "sphere":
        _run_qprep(
            tmp_path,
            "rl bnz.lib\nrprm bnz.prm\nrp bnz.pdb\n"
            "boundary sphere 0 0 0 12.0\nsolvate 0 0 0 12.0 1 HOH\nmt sys.top\nwt sys.top\nq\n",
        )
        pbc_block = ""
    else:
        _run_qprep(
            tmp_path,
            "rl bnz.lib\nrprm bnz.prm\nrp bnz.pdb\n"
            "boundary box 0 0 0 26.0 26.0 26.0\nsolvate 1 HOH\nmt sys.top\nwt sys.top\nq\n",
        )
        pbc_block = "[PBC]\nput_solvent_back_in_box off\nput_solute_back_in_box off\n"

    atom_block = "\n".join(f"{i} {i}" for i in range(1, n_atoms + 1))
    type_lines = (
        "[atom_types]\n"
        "ca  1.9080  0.0860  0.0  0.0  1.9080  0.0430   12.01\n"
        "c3  1.9080  0.1094  0.0  0.0  1.9080  0.0547   12.01\n"
        "n4  1.8240  0.1700  0.0  0.0  1.8240  0.0850   14.01\n"
        "ha  1.4590  0.0150  0.0  0.0  1.4590  0.0075    1.008\n"
        "hc  1.4870  0.0157  0.0  0.0  1.4870  0.00785   1.008\n"
        "hn  0.6000  0.0157  0.0  0.0  0.6000  0.00785   1.008\n"
        "DUM 0.0000  0.0000  0.0  0.0  0.0000  0.0000    1.008\n"
    )
    chg_atoms_elec = "\n".join(f"{i} {at} {at}" for i, (at, _) in enumerate(atom_meta, 1))
    chg_atoms_vdw = "\n".join(f"{i} {at} DUM" for i, (at, _) in enumerate(atom_meta, 1))
    chg_q_elec = "\n".join(f"{i} {q:8.4f} 0.0000" for i, (_, q) in enumerate(atom_meta, 1))
    chg_q_vdw = "\n".join(f"{i} 0.0000 0.0000" for i in range(1, n_atoms + 1))
    sc_elec = "\n".join(f"{i} 0 0" for i in range(1, n_atoms + 1))
    sc_vdw = "\n".join(
        f"{i} 0 1" if softcore_method == "standard" else f"{i} 1 0"
        for i in range(1, n_atoms + 1)
    )
    pbc_fep = "\n[PBC]\nswitching_atom 1\n" if boundary == "pbc" else "\n"

    (tmp_path / "elec.fep").write_text(
        f"[FEP]\nstates 2\ndecouple_only on\nsoftcore_method standard\n"
        f"[atoms]\n{atom_block}\n{type_lines}"
        f"[change_atoms]\n{chg_atoms_elec}\n"
        f"[change_charges]\n{chg_q_elec}\n"
        f"[softcore]\n{sc_elec}\n"
        f"{pbc_fep}"
    )
    (tmp_path / "vdw.fep").write_text(
        f"[FEP]\nstates 2\ndecouple_only on\ndecouple_intra_charges library\nsoftcore_method {softcore_method}\n"
        f"[atoms]\n{atom_block}\n{type_lines}"
        f"[change_atoms]\n{chg_atoms_vdw}\n"
        f"[change_charges]\n{chg_q_vdw}\n"
        f"[softcore]\n{sc_vdw}\n"
        f"{pbc_fep}"
    )

    def eval_stage(stage: str, lam_line: str) -> float:
        wdir = tmp_path / f"{boundary}_{softcore_method}_{stage}"
        wdir.mkdir()
        shutil.copy(tmp_path / "sys.top", wdir / "sys.top")
        shutil.copy(tmp_path / f"{stage}.fep", wdir / "test.fep")
        solvent_block = (
            "[solvent]\ncharge_correction off\nperstate_born_correction on\n"
            if boundary == "sphere"
            else ""
        )
        (wdir / "test.inp").write_text(
            "[MD]\n"
            "steps 1\n"
            "stepsize 1e-8\n"
            "temperature 300.0\n"
            "initial_temperature 300.0\n"
            "thermostat csvr\n"
            "bath_coupling 50.0\n"
            "random_seed 17\n"
            "lrf off\n"
            f"{pbc_block}"
            f"{solvent_block}"
            "[cut-offs]\n"
            "solute_solute 9.0\n"
            "solute_solvent 9.0\n"
            "solvent_solvent 9.0\n"
            "q_atom 9.0\n"
            "[intervals]\n"
            "non_bond 10\n"
            "output 1\n"
            "[files]\n"
            "topology sys.top\n"
            "fep test.fep\n"
            "final out.re\n"
            "[lambdas]\n"
            f"{lam_line}\n"
        )
        out = _run_qdyn(wdir, "test.inp")
        _, pot, _ = _parse_step0_sum_energy(out)
        return pot

    u_elec_1 = eval_stage("elec", "0.0 1.0")
    u_vdw_0 = eval_stage("vdw", "1.0 0.0")
    assert abs(u_elec_1 - u_vdw_0) < 1e-6, (
        f"B1 closure mismatch ({boundary}/{softcore_method}): U(elec,1)={u_elec_1:.8f}, U(vdw,0)={u_vdw_0:.8f}"
    )


def test_b3_pbc_qatom_pairlist_qswitch_invariance(tmp_path: Path) -> None:
    """B3: PBC Q-atom LJ/Coulomb energies are invariant to switching_atom on an extended >12 A ligand."""
    (tmp_path / "ext.lib").write_text(
        "{EXT} ! Extended 2-atom ligand spanning >12 A\n"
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
        "{HOH} ! TIP3P water\n"
        "[info]\n"
        "solvent 1\n"
        "density 0.0335\n"
        "[atoms]\n"
        "  1 O  OW -0.8340\n"
        "  2 H1 HW  0.4170\n"
        "  3 H2 HW  0.4170\n"
        "[bonds]\n"
        "  O H1\n"
        "  O H2\n"
        "  H1 H2\n"
    )
    (tmp_path / "ext.prm").write_text(
        "[options]\n"
        "name ExtFF\n"
        "type AMBER\n"
        "vdw_rule arithmetic\n"
        "scale_14 0.8333\n"
        "switch_atoms on\n"
        "improper_potential periodic\n"
        "improper_definition explicit\n"
        "[atom_types]\n"
        "prb 1.8000 0.0 0.1500 1.8000 0.0750 12.01\n"
        "OW  1.7683 0.0 0.1520 1.7683 0.0760 16.00\n"
        "HW  0.0000 0.0 0.0000 0.0000 0.0000  1.008\n"
        "[bonds]\n"
        "prb prb 500.0 12.000\n"
        "HW  OW 1106.0  0.9572\n"
        "HW  HW 1106.0  1.5136\n"
        "[angles]\n"
        "HW OW HW 200.0 104.52\n"
        "OW HW HW   0.0  37.74\n"
        "[torsions]\n"
        "prb  prb  prb  prb  0.0  1.0  0.0  1\n"
        "[impropers]\n"
        "prb  prb  prb  prb  0.0  180.0\n"
    )
    (tmp_path / "ext.pdb").write_text(
        "ATOM      1  P1  EXT     1      -6.000   0.000   0.000  1.00  0.00\n"
        "ATOM      2  P2  EXT     1       6.000   0.000   0.000  1.00  0.00\n"
        "END\n"
    )
    _run_qprep(
        tmp_path,
        "rl ext.lib\nrprm ext.prm\nrp ext.pdb\n"
        "boundary box 0 0 0 32.0 32.0 32.0\nsolvate 1 HOH\nmt box.top\nwt box.top\nq\n",
    )

    pots = {}
    qxs = {}
    for sw in (1, 2):
        wdir = tmp_path / f"sw_{sw}"
        wdir.mkdir()
        shutil.copy(tmp_path / "box.top", wdir / "box.top")
        (wdir / "test.fep").write_text(
            "[FEP]\nstates 1\n"
            "[atoms]\n1 1\n2 2\n"
            f"[PBC]\nswitching_atom {sw}\n"
        )
        (wdir / "test.inp").write_text(
            "[MD]\n"
            "steps 1\n"
            "stepsize 1e-8\n"
            "temperature 300.0\n"
            "initial_temperature 300.0\n"
            "thermostat csvr\n"
            "bath_coupling 50.0\n"
            "random_seed 11\n"
            "lrf off\n"
            "[PBC]\n"
            "put_solvent_back_in_box off\n"
            "put_solute_back_in_box off\n"
            "[cut-offs]\n"
            "solute_solute 10.0\n"
            "solute_solvent 10.0\n"
            "solvent_solvent 10.0\n"
            "q_atom 10.0\n"
            "[intervals]\n"
            "non_bond 10\n"
            "output 1\n"
            "[files]\n"
            "topology box.top\n"
            "fep test.fep\n"
            "final out.re\n"
            "[lambdas]\n1.0\n"
        )
        out = _run_qdyn(wdir, "test.inp")
        _, pot, _ = _parse_step0_sum_energy(out)
        pots[sw] = pot
        m_qx = re.search(r"^Q-wat\s+1\s+1\.0000\s+([+-]?\d+\.\d+)\s+([+-]?\d+\.\d+)", out, re.MULTILINE)
        assert m_qx is not None, out[-2000:]
        qxs[sw] = (float(m_qx.group(1)), float(m_qx.group(2)))

    assert abs(pots[1] - pots[2]) < 1e-6, f"Potential depends on switching_atom: {pots}"
    assert abs(qxs[1][0] - qxs[2][0]) < 1e-6 and abs(qxs[1][1] - qxs[2][1]) < 1e-6, (
        f"Q-atom nonbonded energy depends on switching_atom: {qxs}"
    )


def test_a3_and_q5_mc_volume_active_molecules_and_undersized_box_reject(tmp_path: Path) -> None:
    """A3 & Q5: MC_volume uses active molecule count and rejects box_min <= 2*rc without calling die."""
    _write_benzylammonium_ff(tmp_path)
    _run_qprep(
        tmp_path,
        "rl bnz.lib\nrprm bnz.prm\nrp bnz.pdb\n"
        "boundary box 0 0 0 22.0 22.0 22.0\nsolvate 1 HOH\nmt box.top\nwt box.top\nq\n",
    )
    (tmp_path / "npt.inp").write_text(
        "[MD]\n"
        "steps 40\n"
        "stepsize 0.5\n"
        "temperature 300.0\n"
        "initial_temperature 300.0\n"
        "thermostat csvr\n"
        "bath_coupling 100.0\n"
        "random_seed 101\n"
        "constrain_solvent on\n"
        "constraint_algorithm LINCS SETTLE\n"
        "lrf off\n"
        "[PBC]\n"
        "constant_pressure on\n"
        "max_volume_displ 9000.0\n"
        "pressure_seed 12345\n"
        "pressure 1.0\n"
        "put_solvent_back_in_box on\n"
        "put_solute_back_in_box on\n"
        "[cut-offs]\n"
        "solute_solute 9.0\n"
        "solute_solvent 9.0\n"
        "solvent_solvent 9.0\n"
        "q_atom 9.0\n"
        "[intervals]\n"
        "non_bond 5\n"
        "output 10\n"
        "volume_change 1\n"
        "[GCMC]\n"
        "gcmc on\n"
        "center 0.0 0.0 0.0\n"
        "radius 6.0\n"
        "adams_b -2.0\n"
        "trials_per_cycle 0\n"
        "cycle_interval 100\n"
        "n_ghost 20\n"
        "n_init_active 0\n"
        "[files]\n"
        "topology box.top\n"
        "final npt.re\n"
    )
    out = _run_qdyn(tmp_path, "npt.inp")
    assert "Volume change rejected (undersized trial box_min <= 2*rc)" in out


def test_q7_foreign_hamiltonian_25_targets_ascii_clean(tmp_path: Path) -> None:
    """Q7: Printing 21+ Foreign Hamiltonian targets must use unlimited repeat format without binary bytes."""
    top_src = PROJECT_ROOT / "test" / "data" / "topology" / "benzene-water.top"
    if not top_src.is_file():
        pytest.skip("benzene-water.top fixture not found")
    shutil.copy(top_src, tmp_path / "test.top")
    (tmp_path / "test.fep").write_text(
        "[FEP]\n"
        "states 2\n"
        "softcore_method beutler\n"
        "[atoms]\n"
        "1 1\n"
        "2 4\n"
        "[atom_types]\n"
        "C 1.0 1.0 0 0 1.0 1.0 12.011\n"
        "DUM 0 0 0 0 0 0 1.008\n"
        "[change_atoms]\n"
        "1 C DUM\n"
        "2 C DUM\n"
        "[softcore]\n"
        "1 1 0\n"
        "2 1 0\n"
    )
    targets = [i / 24.0 for i in range(25)]
    fl_block = "\n".join(f"{w:.6f}" for w in targets)
    (tmp_path / "test.inp").write_text(
        "[MD]\n"
        "steps 1\n"
        "stepsize 0.5\n"
        "temperature 300.0\n"
        "initial_temperature 300.0\n"
        "thermostat csvr\n"
        "bath_coupling 50.0\n"
        "random_seed 7\n"
        "[cut-offs]\n"
        "solute_solute 10.0\n"
        "solute_solvent 10.0\n"
        "solvent_solvent 10.0\n"
        "q_atom 99.0\n"
        "[intervals]\n"
        "non_bond 5\n"
        "output 1\n"
        "energy 1\n"
        "[files]\n"
        "topology test.top\n"
        "fep test.fep\n"
        "energy test.en\n"
        "foreign_energies test.fhe\n"
        "final out.re\n"
        "[lambdas]\n"
        "0.5 0.5\n"
        "[foreign_lambdas]\n"
        f"{fl_block}\n"
    )
    out = _run_qdyn(tmp_path, "test.inp")
    m = re.search(r"Foreign Hamiltonian targets \(25 state-2 weights\):\s*(.+)", out)
    assert m is not None, out[-2000:]
    line = m.group(1)
    assert all(32 <= ord(ch) <= 126 for ch in line), f"Non-ASCII bytes in line: {line!r}"
    vals = [float(tok) for tok in line.split()]
    assert len(vals) == 25
    assert vals[0] == pytest.approx(0.0, abs=1e-4)
    assert vals[-1] == pytest.approx(1.0, abs=1e-4)
