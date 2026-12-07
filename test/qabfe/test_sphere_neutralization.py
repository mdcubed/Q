"""Unit and integration tests for WP-P2: sphere neutralization and shared batch centering."""

from __future__ import annotations

import json
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pytest
from rdkit import Chem
from rdkit.Chem import AllChem

from QligFEP.CLI import qabfe_cli
from QligFEP.forcefields.registry import get_forcefield
from QligFEP.logger import logger as qlig_logger
from QligFEP.pdb_utils import pdb_parse_in
from QligFEP.pipeline.qabfe_batch import BatchLigandSpec, run_qabfe_batch
from QligFEP.qabfe.charge_correction import (
    compute_interior_env_charge,
    neutralize_sphere_boundary_titrate,
    parse_ff_lib_residues,
    place_sphere_counterions,
)
from QligFEP.qabfe.setup import QABFEConfig, QABFESetup
from QligFEP.settings.settings import BIN


@contextmanager
def _capture_loguru_warnings():
    messages: list[str] = []
    sink_id = qlig_logger.add(lambda msg: messages.append(str(msg)), level="WARNING")
    try:
        yield messages
    finally:
        try:
            qlig_logger.remove(sink_id)
        except ValueError:
            pass


def _fmt_pdb(
    serial: int,
    name: str,
    resname: str,
    chain: str,
    resseq: int,
    xyz: tuple[float, float, float] | np.ndarray,
    element: str = "",
    record: str = "ATOM  ",
) -> str:
    nm = f" {name:<3}" if len(name) < 4 else f"{name:<4}"
    el = element or "".join(ch for ch in name if ch.isalpha())[:1]
    return (
        f"{record:<6}{serial:5d} {nm:4s} {resname:<4s}{chain:1s}{resseq:4d}    "
        f"{float(xyz[0]):8.3f}{float(xyz[1]):8.3f}{float(xyz[2]):8.3f}  1.00  0.00          {el:>2s}\n"
    )


def _residue_records_from_lib(
    resname: str,
    resseq: int,
    base_xyz: tuple[float, float, float],
    lib_defs: dict,
    *,
    cg_shift: tuple[float, float, float] = (0.0, 0.0, 0.0),
    chain: str = "A",
) -> list[list]:
    """Build a complete set of pdb_parse_in records for ``resname`` matching ``lib_defs``."""
    bx, by, bz = base_xyz
    cx, cy, cz = bx + cg_shift[0], by + cg_shift[1], bz + cg_shift[2]
    recs = []
    atoms = lib_defs[resname]["atoms"]
    for idx, (aname, _atype, _q) in enumerate(atoms, start=1):
        if aname in {"N", "H", "CA", "HA", "C", "O"}:
            x, y, z = bx + 0.1 * idx, by, bz
        else:
            x, y, z = cx + 0.1 * idx, cy + 0.05 * idx, cz
        el = "H" if aname.startswith("H") else aname[:1]
        line = _fmt_pdb(idx, aname, resname, chain, resseq, (x, y, z), element=el).rstrip("\n")
        recs.append(pdb_parse_in(line))
    return recs


def _write_synthetic_ligand(
    work_dir: Path,
    name: str,
    *,
    shift: tuple[float, float, float] = (0.0, 0.0, 0.0),
    charge: float = 0.0,
) -> tuple[Path, Path, Path, Path]:
    """Write a generic small-molecule SDF/PDB/LIB/PRM fixture shifted by ``shift``."""
    work_dir.mkdir(parents=True, exist_ok=True)
    mol = Chem.AddHs(Chem.MolFromSmiles("c1ccccc1" if abs(charge) < 0.5 else "C[NH3+]"))
    AllChem.EmbedMolecule(mol, randomSeed=42)
    conf = mol.GetConformer()
    for i in range(mol.GetNumAtoms()):
        p = conf.GetAtomPosition(i)
        conf.SetAtomPosition(i, (p.x + shift[0], p.y + shift[1], p.z + shift[2]))
    mol.SetProp("_Name", name)

    sdf_p = work_dir / f"{name}.sdf"
    w = Chem.SDWriter(str(sdf_p))
    w.SetKekulize(False)
    w.write(mol)
    w.close()

    pdb_lines: list[str] = []
    lib_atoms: list[str] = []
    lib_bonds: list[str] = []
    prm_types: set[str] = set()
    prm_bonds: set[tuple[str, str]] = set()
    n_atoms = mol.GetNumAtoms()
    per_atom_q = float(charge) / max(1, n_atoms)
    names: list[str] = []
    types: list[str] = []
    for idx in range(n_atoms):
        atom = mol.GetAtomWithIdx(idx)
        sym = atom.GetSymbol()
        aname = f"{sym}{idx + 1}"
        atype = f"L_{sym}"
        names.append(aname)
        types.append(atype)
        pos = conf.GetAtomPosition(idx)
        pdb_lines.append(_fmt_pdb(idx + 1, aname, "LIG", "L", 1, (pos.x, pos.y, pos.z), element=sym, record="HETATM"))
        lib_atoms.append(f"  {idx + 1:3d} {aname:<5s} {atype:<6s} {per_atom_q:9.5f}")
        prm_types.add(atype)

    for bond in mol.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        lib_bonds.append(f"  {names[i]} {names[j]}")
        t1, t2 = sorted((types[i], types[j]))
        prm_bonds.add((t1, t2))

    pdb_p = work_dir / f"{name}.pdb"
    pdb_p.write_text("".join(pdb_lines) + "END\n")

    lib_p = work_dir / f"{name}.lib"
    lib_p.write_text("{LIG}\n[atoms]\n" + "\n".join(lib_atoms) + "\n[bonds]\n" + "\n".join(lib_bonds) + "\n")

    prm_lines = ["[atom_types]"]
    for at in sorted(prm_types):
        mass = 1.008 if at.endswith("H") else (14.007 if at.endswith("N") else 12.011)
        prm_lines.append(f"{at:<10s} 1.8000 0.0 0.0500 1.8000 0.0250 {mass:8.4f}")
    prm_lines.append("\n[bonds]")
    for t1, t2 in sorted(prm_bonds):
        prm_lines.append(f"{t1:<10s} {t2:<10s} 300.0 1.40")
    prm_p = work_dir / f"{name}.prm"
    prm_p.write_text("\n".join(prm_lines) + "\n")

    return sdf_p, pdb_p, lib_p, prm_p


def test_boundary_titrate_protects_inner_and_active_site_residues():
    ff = get_forcefield("AMBER14sb")
    lib_defs = parse_ff_lib_residues(ff.lib)
    center = np.array([0.0, 0.0, 0.0])
    lig_heavy = np.array([[0.0, 0.0, 0.0], [1.4, 0.0, 0.0]])

    # Build negative pocket (Q_env = -2) with:
    # res 1: ASP at r=8 A (active site, <12 A from ligand & <16 A protect) -> must NOT touch
    # res 2: GLU at r=14 A (<16 A protect, >=12 A from ligand) -> must NOT touch
    # res 3: ASP at r=18 A (eligible)
    # res 4: GLU at r=21 A (outermost eligible -> must remap first)
    # res 5: ASP at r=24 A (>= 25 - 1.5 = 23.5 A boundary rim) -> must NOT touch
    # res 6: LYS at r=19 A (+1) -> net charge across {1,2,3,4,6} = -1 -1 -1 -1 +1 = -3;
    # wait: res 5 has backbone N at r=24 A, let's check both N and CG!
    # Keep res 5 N at 24 A (<25) and CG at 24 A (>= 23.5): contributes -1 to interior!
    # Add two LYS at r=17 and 18 (+2) so net interior = -5 + 2 = -3 -> need 3? Wait, only 2 eligible negative!
    # Instead balance with 1 LYS at r=17 (+1) and omit res 5 from charge by putting its N at r=26 (excluded),
    # or include 2 LYS at r=17, 17.5 (+2) and 1 more eligible ASP at r=17.5 (-1):
    records: list[list] = []
    records.extend(_residue_records_from_lib("ASP", 1, (8.0, 0.0, 0.0), lib_defs))
    records.extend(_residue_records_from_lib("GLU", 2, (0.0, 14.0, 0.0), lib_defs))
    records.extend(_residue_records_from_lib("ASP", 3, (18.0, 0.0, 0.0), lib_defs))
    records.extend(_residue_records_from_lib("GLU", 4, (0.0, 21.0, 0.0), lib_defs))
    records.extend(_residue_records_from_lib("ASP", 5, (24.0, 0.0, 0.0), lib_defs))  # r_CG >= 23.5
    records.extend(_residue_records_from_lib("LYS", 6, (0.0, -17.0, 0.0), lib_defs))
    records.extend(_residue_records_from_lib("LYS", 7, (-17.0, 0.0, 0.0), lib_defs))
    records.extend(_residue_records_from_lib("LYS", 8, (0.0, 0.0, 17.0), lib_defs))
    # Initial interior charge (all N < 25): -1*5 + 1*3 = -2; eligible outer neg residues = {3, 4} -> exact 2!

    new_recs, report = neutralize_sphere_boundary_titrate(
        records,
        lig_heavy,
        lib_defs,
        center,
        sphere_radius=25.0,
        protect_radius_A=16.0,
        min_lig_dist_A=12.0,
        protected_resseqs={3},  # protect res 3 as e.g. active-site/disulfide -> now only 1 eligible for -2 -> must fail!
    ) if False else (None, None)

    # First verify protected_resseqs raises ValueError when res 3 is protected
    with pytest.raises(ValueError, match="Insufficient outer ionizable residues"):
        neutralize_sphere_boundary_titrate(
            records,
            lig_heavy,
            lib_defs,
            center,
            sphere_radius=25.0,
            protect_radius_A=16.0,
            min_lig_dist_A=12.0,
            protected_resseqs={3},
        )

    # Now without protecting res 3: res 4 (r=21) and res 3 (r=18) are remapped; res 1, 2, 5 untouched!
    titrated_recs, rep = neutralize_sphere_boundary_titrate(
        records,
        lig_heavy,
        lib_defs,
        center,
        sphere_radius=25.0,
        protect_radius_A=16.0,
        min_lig_dist_A=12.0,
    )
    assert rep["initial_env_net_charge"] == pytest.approx(-2.0)
    assert rep["final_env_net_charge"] == pytest.approx(0.0, abs=1e-6)
    remapped_ids = [r["resseq"] for r in rep["neutralized_residues"]]
    assert remapped_ids == [4, 3]  # outermost first!

    by_res = {}
    for r in titrated_recs:
        by_res.setdefault(int(r[6]), []).append(r)
    assert by_res[1][0][4] == "ASP"
    assert by_res[2][0][4] == "GLU"
    assert by_res[3][0][4] == "ASH"
    assert by_res[4][0][4] == "GLH"
    assert by_res[5][0][4] == "ASP"
    # Added protons HD2 / HE2 must be present
    assert "HD2" in {str(r[2]).strip() for r in by_res[3]}
    assert "HE2" in {str(r[2]).strip() for r in by_res[4]}

    # Positive Q_env case: LYS -> LYN, ARG -> ARN
    pos_recs: list[list] = []
    pos_recs.extend(_residue_records_from_lib("LYS", 10, (0.0, 20.0, 0.0), lib_defs))
    pos_recs.extend(_residue_records_from_lib("ARG", 11, (21.0, 0.0, 0.0), lib_defs))
    pos_out, pos_rep = neutralize_sphere_boundary_titrate(
        pos_recs, lig_heavy, lib_defs, center, sphere_radius=25.0, protect_radius_A=16.0
    )
    assert pos_rep["final_env_net_charge"] == pytest.approx(0.0, abs=1e-6)
    assert [r["resseq"] for r in pos_rep["neutralized_residues"]] == [11, 10]
    pos_by_res = {}
    for r in pos_out:
        pos_by_res.setdefault(int(r[6]), []).append(r)
    assert pos_by_res[11][0][4] == "ARN"
    assert pos_by_res[10][0][4] == "LYN"
    assert "HH22" not in {str(r[2]).strip() for r in pos_by_res[11]}
    assert "HZ1" not in {str(r[2]).strip() for r in pos_by_res[10]}


def test_boundary_titrate_live_qprep_zero_charge_and_counterions_restraints(tmp_path: Path):
    ff = get_forcefield("AMBER14sb")
    lib_defs = parse_ff_lib_residues(ff.lib)
    sdf_p, pdb_p, lib_p, prm_p = _write_synthetic_ligand(tmp_path / "lig", "genlig", charge=0.0)

    # Construct a protein PDB with a 4-residue helix segment (non-terminal backbone anchors at r~6 A)
    # plus an outer ASP at r=19 A (Q_env = -1)
    prot_lines: list[str] = []
    serial = 1
    helix_positions = [
        (1, "ALA", (6.0, -2.5, -1.5)),
        (2, "ALA", (6.2, 0.0, 0.0)),
        (3, "ALA", (6.8, 2.0, 1.0)),
        (4, "ALA", (7.5, 4.0, 2.0)),
        (5, "ASP", (19.0, 0.0, 0.0)),
    ]
    for resseq, rname, pos in helix_positions:
        for r in _residue_records_from_lib(rname, resseq, pos, lib_defs):
            r[1] = serial
            serial += 1
            prot_lines.append(_fmt_pdb(r[1], str(r[2]).strip(), str(r[4]).strip(), "A", resseq, (r[8], r[9], r[10]), str(r[13]).strip()))
    prot_pdb = tmp_path / "prot.pdb"
    prot_pdb.write_text("".join(prot_lines) + "END\n")

    # Add explicit waters in 0.78-0.88 R (19.5 - 22.0 A) for counterions test
    wat_lines = ["25.0 SPHERE\n"]
    w_ser = 1
    for w_idx, w_xyz in enumerate(
        [(0.0, 20.5, 0.0), (0.0, -20.5, 0.0), (0.0, 0.0, 20.5)],
        start=10,
    ):
        wat_lines.append(_fmt_pdb(w_ser, "O", "HOH", "W", w_idx, w_xyz, "O"))
        wat_lines.append(_fmt_pdb(w_ser + 1, "H1", "HOH", "W", w_idx, (w_xyz[0] + 0.76, w_xyz[1] + 0.58, w_xyz[2]), "H"))
        wat_lines.append(_fmt_pdb(w_ser + 2, "H2", "HOH", "W", w_idx, (w_xyz[0] - 0.76, w_xyz[1] + 0.58, w_xyz[2]), "H"))
        w_ser += 3
    wat_pdb = tmp_path / "water.pdb"
    wat_pdb.write_text("".join(wat_lines))

    # 1. Counterions mode (dry_run)
    out_ci = tmp_path / "run_counterions"
    man_ci = QABFESetup(
        QABFEConfig(
            ligand_sdf=sdf_p,
            ligand_pdb=pdb_p,
            ligand_lib=lib_p,
            ligand_prm=prm_p,
            protein_pdb=prot_pdb,
            water_pdb=wat_pdb,
            out_dir=out_ci,
            charge_mode="none",
            neutralize_sphere="counterions",
            smoke=True,
            dry_run=True,
            run_pb=False,
        )
    ).run()
    assert man_ci["neutralize_sphere"] == "counterions"
    ci_rep = man_ci["neutralization_report"]
    assert ci_rep["initial_env_net_charge"] == pytest.approx(-1.0)
    assert ci_rep["final_env_net_charge"] == pytest.approx(0.0)
    assert len(ci_rep["neutralizing_ions"]) == 1
    ion_info = ci_rep["neutralizing_ions"][0]
    assert ion_info["resname"] == "SOD"
    assert 0.78 * 25.0 <= ion_info["r_A"] <= 0.88 * 25.0
    assert ion_info["min_clearance_A"] >= 6.0
    md_inp = sorted((out_ci / "complex" / "2.elec" / "inputfiles").glob("md_*.inp"))[0].read_text()
    assert "[sequence_restraints]" in md_inp
    assert f"{ion_info['serial']:<6d} {ion_info['serial']:<6d}  2.00 0  0" in md_inp

    # 2. Boundary titration mode (dry_run + live qprep on real protein/ligand fixture if binary present)
    qprep_exe = BIN / "qprep"
    ff_data_dir = Path(__file__).resolve().parents[1] / "ff" / "data"
    renum_lines: list[str] = []
    prev_res = None
    res_num = 0
    for line in (ff_data_dir / "t4l_181l_amber.pdb").read_text().splitlines():
        if line.startswith(("ATOM", "HETATM")):
            res_key = (line[21:22], line[22:27])
            if res_key != prev_res:
                prev_res = res_key
                res_num += 1
            renum_lines.append(f"{line[:22]}{res_num:4d} {line[27:]}")
        else:
            renum_lines.append(line)
    real_prot_pdb = tmp_path / "t4l_clean.pdb"
    real_prot_pdb.write_text("\n".join(renum_lines) + "\n")
    real_lig_pdb = ff_data_dir / "benzene.pdb"
    real_lig_lib = ff_data_dir / "benzene.lib"
    real_lig_prm = ff_data_dir / "benzene.prm"
    real_lig_mol = Chem.MolFromPDBFile(str(real_lig_pdb), sanitize=True, removeHs=False)
    assert real_lig_mol is not None
    real_lig_sdf = tmp_path / "benzene.sdf"
    with Chem.SDWriter(str(real_lig_sdf)) as wr:
        wr.write(real_lig_mol)

    out_bt = tmp_path / "run_bt"
    man_bt = QABFESetup(
        QABFEConfig(
            ligand_sdf=real_lig_sdf,
            ligand_pdb=real_lig_pdb,
            ligand_lib=real_lig_lib,
            ligand_prm=real_lig_prm,
            protein_pdb=real_prot_pdb,
            out_dir=out_bt,
            center=(27.002, 5.996, 4.245),
            sphere_radius=25.0,
            charge_mode="none",
            neutralize_sphere="boundary_titrate",
            neutralize_protect_radius_A=16.0,
            smoke=True,
            dry_run=not qprep_exe.is_file(),
            run_pb=False,
        )
    ).run()
    assert man_bt["complex_env_net_charge"] == pytest.approx(0.0, abs=1e-4)
    assert man_bt["neutralization_report"]["initial_env_net_charge"] == pytest.approx(4.0, abs=1e-4)
    assert any(r["new_resname"] in {"LYN", "ARN"} for r in man_bt["neutralization_report"]["neutralized_residues"])
    if qprep_exe.is_file():
        qprep_out = (out_bt / "complex" / "1.restr" / "inputfiles" / "qprep.out").read_text()
        assert "total charge of not excluded:" in qprep_out
        for line in qprep_out.splitlines():
            if "total charge of not excluded:" in line:
                q_val = float(line.split(":")[-1].strip().split()[0])
                assert q_val == pytest.approx(0.0, abs=1e-2)
                break


def test_batch_shared_series_center_default_and_per_ligand_opt_out(tmp_path: Path, capsys):
    lig_dir = tmp_path / "ligs"
    _write_synthetic_ligand(lig_dir, "lig_one", shift=(0.0, 0.0, 0.0))
    _write_synthetic_ligand(lig_dir, "lig_two", shift=(6.0, 4.0, -2.0))

    # Receptor PDB with 4 consecutive residues so middle residues provide non-terminal Boresch anchors
    prot_lines: list[str] = []
    ser = 1
    for resseq, base in (
        (1, (3.0, 6.0, -2.5)),
        (2, (3.2, 6.5, -1.0)),
        (3, (3.8, 7.2, 0.5)),
        (4, (4.5, 8.0, 2.0)),
    ):
        for aname, off, el in (
            ("N", (0.0, 0.0, 0.0), "N"),
            ("CA", (0.8, 0.6, 0.2), "C"),
            ("C", (1.6, 0.2, 0.8), "C"),
            ("O", (2.0, -0.5, 1.2), "O"),
        ):
            prot_lines.append(_fmt_pdb(ser, aname, "ALA", "A", resseq, (base[0] + off[0], base[1] + off[1], base[2] + off[2]), el))
            ser += 1
    prot_pdb = tmp_path / "prot.pdb"
    prot_pdb.write_text("".join(prot_lines) + "END\n")

    # 1. Default shared centroid from batch COMs
    out_shared = tmp_path / "batch_shared"
    m_shared = run_qabfe_batch(
        ligands=lig_dir,
        out_dir=out_shared,
        protein_pdb=prot_pdb,
        mode="abfe",
        charge_mode="none",
        replicates=1,
        smoke=True,
        dry_run=True,
        run_pb=False,
    )
    assert m_shared["per_ligand_center"] is False
    shared_center = m_shared["sphere_center"]
    assert shared_center is not None
    c1 = json.loads((out_shared / "lig_one" / "run_manifest.json").read_text())["sphere_center"]
    c2 = json.loads((out_shared / "lig_two" / "run_manifest.json").read_text())["sphere_center"]
    assert c1 == pytest.approx(shared_center, abs=1e-6)
    assert c2 == pytest.approx(shared_center, abs=1e-6)

    # 2. Explicit --per-ligand-center via CLI logs a warning and uses distinct per-ligand COMs
    out_per = tmp_path / "batch_per_lig"
    capsys.readouterr()
    qabfe_cli.main_batch(
        [
            "--ligands", str(lig_dir),
            "--protein", str(prot_pdb),
            "-o", str(out_per),
            "--charge-mode", "none",
            "--per-ligand-center",
            "-r", "1",
            "--smoke",
            "--dry-run",
            "--skip-pb",
        ]
    )
    captured = capsys.readouterr()
    assert "per_ligand_center" in (captured.err + captured.out)
    m_per = json.loads((out_per / "batch_manifest.json").read_text())
    assert m_per["per_ligand_center"] is True
    assert m_per["sphere_center"] is None
    p1 = json.loads((out_per / "lig_one" / "run_manifest.json").read_text())["sphere_center"]
    p2 = json.loads((out_per / "lig_two" / "run_manifest.json").read_text())["sphere_center"]
    assert np.linalg.norm(np.asarray(p1) - np.asarray(p2)) > 5.0


def test_fixed_titration_residues_and_batch_consistency_audit(tmp_path: Path) -> None:
    from QligFEP.qabfe.neutralize import audit_batch_neutralization_consistency, neutralize_sphere

    ff = get_forcefield("AMBER14sb")
    lib_defs = parse_ff_lib_residues(ff.lib)
    lines: list[str] = []
    serial = 1
    for resseq, rname, pos in ((1, "ASP", (20.0, 0.0, 0.0)), (2, "GLU", (0.0, 21.0, 0.0))):
        for r in _residue_records_from_lib(rname, resseq, pos, lib_defs, chain="A"):
            lines.append(_fmt_pdb(serial, str(r[2]).strip(), str(r[4]).strip(), "A", resseq, (r[8], r[9], r[10]), str(r[13]).strip()).rstrip("\n"))
            serial += 1
    pdb_path = tmp_path / "fixed_prot.pdb"
    pdb_path.write_text("\n".join(lines) + "\nEND\n")

    res = neutralize_sphere(
        pdb_path,
        center=(0.0, 0.0, 0.0),
        sphere_radius=25.0,
        mode="boundary_titrate",
        forcefield="AMBER14sb",
        ligand_coords=np.array([[0.0, 0.0, 0.0]]),
        fixed_titration_residues=[("A", 1, "")],
    )
    assert len(res.modified_residues) == 1
    assert res.modified_residues[0]["resseq"] == 1
    assert res.modified_residues[0]["new_resname"] == "ASH"
    assert res.final_env_charge == pytest.approx(-1.0, abs=1e-6)

    consistent = audit_batch_neutralization_consistency(
        {
            "ligA": {"initial_env_charge": -3.0, "modified_residues": [{"chain": "R", "resseq": 6, "icode": "", "original_resname": "GLU", "new_resname": "GLH"}]},
            "ligB": {"initial_env_charge": -3.0, "modified_residues": [{"chain": "R", "resseq": 6, "icode": "", "original_resname": "GLU", "new_resname": "GLH"}]},
        }
    )
    assert consistent["consistent"] is True
    assert consistent["warnings"] == []

    inconsistent = audit_batch_neutralization_consistency(
        {
            "DESOXY": {"initial_env_charge": -4.0, "modified_residues": [{"chain": "R", "resseq": 150, "icode": "", "original_resname": "ASP", "new_resname": "ASH"}]},
            "Psi_2C_P": {"initial_env_charge": -3.0, "modified_residues": [{"chain": "R", "resseq": 105, "icode": "", "original_resname": "ASP", "new_resname": "ASH"}]},
        }
    )
    assert inconsistent["consistent"] is False
    assert len(inconsistent["warnings"]) == 2
