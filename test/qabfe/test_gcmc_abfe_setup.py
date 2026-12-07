"""Tests for end-to-end GCMC wiring across Q6 templates, setup/NEQ, CLI/batch, and analysis."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np
import pytest
from rdkit import Chem
from rdkit.Chem import AllChem

from QligFEP.CLI import qabfe_cli
from QligFEP.pipeline import qabfe_batch
from QligFEP.qabfe.analysis import analyze_stage, parse_gcmc_log, summarize_replicate_gcmc
from QligFEP.qabfe.neq import QNEQABFEConfig, QNEQABFESetup
from QligFEP.qabfe.setup import (
    QABFEConfig,
    QABFESetup,
    pad_ghost_waters_pdb,
    resolve_gcmc_water_model,
)
from QligFEP.templates.md_template import MDParameters, format_gcmc_section, render_md_input

_REPO_ROOT = Path(__file__).resolve().parents[2]
_QPREP_BIN = _REPO_ROOT / "src" / "q6" / "bin" / "q6" / "qprep"
_QDYN_BIN = _REPO_ROOT / "src" / "q6" / "bin" / "q6" / "qdyn"


def _fmt_pdb(
    serial: int,
    name: str,
    resname: str,
    chain: str,
    resseq: int,
    xyz: tuple[float, float, float],
    element: str = "",
    record: str = "ATOM  ",
) -> str:
    nm = f" {name:<3}" if len(name) < 4 else f"{name:<4}"
    el = element or "".join(ch for ch in name if ch.isalpha())[:1]
    return (
        f"{record:<6}{serial:5d} {nm:4s} {resname:<4s}{chain:1s}{resseq:4d}    "
        f"{xyz[0]:8.3f}{xyz[1]:8.3f}{xyz[2]:8.3f}  1.00  0.00          {el:>2s}\n"
    )


def _write_test_ligand(work_dir: Path, name: str = "lig_gcmc", charge: float = 0.0) -> tuple[Path, Path, Path, Path]:
    work_dir.mkdir(parents=True, exist_ok=True)
    # Use propane (neutral, 3 heavy atoms for Boresch) or ethylammonium (charged, 3 heavy atoms)
    smi = "CC[NH3+]" if abs(charge) > 0.1 else "CCC"
    mol = Chem.AddHs(Chem.MolFromSmiles(smi))
    AllChem.EmbedMolecule(mol, randomSeed=11)
    conf = mol.GetConformer()
    pts = np.asarray(conf.GetPositions(), dtype=float)
    pts -= pts.mean(axis=0, keepdims=True)
    for idx in range(mol.GetNumAtoms()):
        conf.SetAtomPosition(idx, tuple(float(v) for v in pts[idx]))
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
    per_q = float(charge) / n_atoms
    names: list[str] = []
    types: list[str] = []
    for idx in range(n_atoms):
        sym = mol.GetAtomWithIdx(idx).GetSymbol()
        aname = f"{sym}{idx + 1}"
        atype = f"LG_{sym}"
        names.append(aname)
        types.append(atype)
        pos = conf.GetAtomPosition(idx)
        pdb_lines.append(_fmt_pdb(idx + 1, aname, "LIG", "L", 1, (pos.x, pos.y, pos.z), sym, record="HETATM"))
        lib_atoms.append(f"  {idx + 1:3d} {aname:<5s} {atype:<6s} {per_q:9.5f}")
        prm_types.add(atype)
    for b in mol.GetBonds():
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        lib_bonds.append(f"  {names[i]} {names[j]}")
        t1, t2 = sorted((types[i], types[j]))
        prm_bonds.add((t1, t2))

    # Enumerate unique angles and torsions from molecular graph
    adj: dict[int, list[int]] = {i: [] for i in range(n_atoms)}
    for b in mol.GetBonds():
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        adj[i].append(j)
        adj[j].append(i)
    prm_angles: set[tuple[str, str, str]] = set()
    prm_torsions: set[tuple[str, str, str, str]] = set()
    for j in range(n_atoms):
        for i in adj[j]:
            for k in adj[j]:
                if i < k:
                    t1, t3 = sorted((types[i], types[k]))
                    prm_angles.add((t1, types[j], t3))
    for b in mol.GetBonds():
        j, k = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        for i in adj[j]:
            if i == k:
                continue
            for m in adj[k]:
                if m == j or m == i:
                    continue
                fwd = (types[i], types[j], types[k], types[m])
                rev = (types[m], types[k], types[j], types[i])
                prm_torsions.add(min(fwd, rev))

    pdb_p = work_dir / f"{name}.pdb"
    pdb_p.write_text("".join(pdb_lines) + "END\n")
    lib_p = work_dir / f"{name}.lib"
    lib_p.write_text("{LIG}\n[atoms]\n" + "\n".join(lib_atoms) + "\n[bonds]\n" + "\n".join(lib_bonds) + "\n")
    prm_lines = ["[atom_types]"]
    for at in sorted(prm_types):
        if at.endswith("_H"):
            prm_lines.append(f"{at:<10s} 1.2000 0.0 0.0157 1.2000 0.0078  1.0080")
        else:
            mass = "14.0070" if at.endswith("_N") else "12.0110"
            prm_lines.append(f"{at:<10s} 1.9080 0.0 0.0860 1.9080 0.0430 {mass}")
    prm_lines += ["\n[bonds]"] + [
        f"{t1:<10s} {t2:<10s} {'340.0 1.09' if 'LG_H' in (t1, t2) else '310.0 1.52'}"
        for t1, t2 in sorted(prm_bonds)
    ]
    prm_lines += ["\n[angles]"] + [f"{t1:<10s} {t2:<10s} {t3:<10s} 50.0 109.5" for t1, t2, t3 in sorted(prm_angles)]
    prm_lines += ["\n[torsions]"] + [
        f"{t1:<10s} {t2:<10s} {t3:<10s} {t4:<10s} 0.15 3.0 0.0 1.0"
        for t1, t2, t3, t4 in sorted(prm_torsions)
    ]
    prm_p = work_dir / f"{name}.prm"
    prm_p.write_text("\n".join(prm_lines) + "\n")
    return sdf_p, pdb_p, lib_p, prm_p


def _write_protein_pdb(path: Path) -> Path:
    """Write a minimal valid 4-residue backbone peptide + bulk waters matching Boresch bounds."""
    lines: list[str] = []
    ser = 1
    res = 1
    # Use the 4-residue backbone geometry tested cleanly with select_boresch_anchors
    for _, base in (
        (1, (5.5, -2.0, -1.0)),
        (2, (6.0, 0.0, 0.0)),
        (3, (6.5, 1.8, 0.8)),
        (4, (7.0, 3.6, 1.5)),
    ):
        for aname, off, el in (
            ("N", (0.0, 0.0, 0.0), "N"),
            ("CA", (0.6, 0.7, 0.1), "C"),
            ("C", (1.3, 0.3, 0.8), "C"),
            ("O", (1.8, -0.4, 1.2), "O"),
        ):
            lines.append(_fmt_pdb(ser, aname, "ALA", "A", res, (base[0] + off[0], base[1] + off[1], base[2] + off[2]), el))
            ser += 1
        res += 1
    for wx, wy, wz in ((-15.0, 0.0, 0.0), (0.0, 0.0, 22.0)):
        for aname, dx, dy, el in (("O", 0.0, 0.0, "O"), ("H1", 0.76, 0.58, "H"), ("H2", -0.76, 0.58, "H")):
            lines.append(_fmt_pdb(ser, aname, "HOH", "W", res, (wx + dx, wy + dy, wz), el))
            ser += 1
        res += 1
    lines.append("END\n")
    path.write_text("".join(lines))
    return path


def test_format_gcmc_section_and_md_template():
    sec_tip = format_gcmc_section(center=(1.0, 2.0, -3.5), radius_A=6.5, water_model="TIP3P", n_ghost=32)
    assert "[GCMC]" in sec_tip
    assert "gcmc                      on" in sec_tip
    assert "center                    1.000 2.000 -3.500" in sec_tip
    assert "radius                    6.500" in sec_tip
    assert "water_model               TIP3P" in sec_tip
    assert "adams_b" not in sec_tip
    assert "n_ghost                   32" in sec_tip

    p = MDParameters(
        steps=100,
        stepsize=2.0,
        temperature=298.15,
        bath_coupling=100.0,
        thermostat="csvr",
        gcmc=True,
        gcmc_center=(1.0, 2.0, -3.5),
        gcmc_water_model="opc3_amber",
        gcmc_adams_b=-6.25,
        gcmc_ghost_waters=48,
    )
    txt = render_md_input(p, "1.000", "0.000", None, "out.re")
    assert "[GCMC]" in txt
    assert "water_model               OPC3" in txt
    assert "adams_b                   -6.2500" in txt
    assert "n_ghost                   48" in txt


def test_pad_ghost_waters_pdb_outside_sphere(tmp_path: Path):
    base_pdb = tmp_path / "base.pdb"
    base_pdb.write_text(_fmt_pdb(1, "CA", "ALA", "A", 1, (0.0, 0.0, 0.0), "C") + "END\n")
    out_pdb = tmp_path / "padded.pdb"
    n_added = pad_ghost_waters_pdb(
        base_pdb,
        out_pdb,
        n_ghost=10,
        center=(0.0, 0.0, 0.0),
        sphere_radius=20.0,
    )
    assert n_added == 10
    lines = [ln for ln in out_pdb.read_text().splitlines() if ln.startswith(("ATOM  ", "HETATM"))]
    assert len(lines) == 1 + 30
    ox_radii = []
    for ln in lines[1:]:
        if ln[12:16].strip() == "O":
            xyz = np.array([float(ln[30:38]), float(ln[38:46]), float(ln[46:54])])
            ox_radii.append(float(np.linalg.norm(xyz)))
    assert len(ox_radii) == 10
    assert min(ox_radii) > 25.0


def test_qabfe_and_cli_gcmc_setup_and_batch_forwarding(tmp_path: Path, monkeypatch):
    sdf_p, pdb_p, lib_p, prm_p = _write_test_ligand(tmp_path / "lig")
    prot_p = _write_protein_pdb(tmp_path / "prot.pdb")

    out_dir = tmp_path / "proj_gcmc"
    qabfe_cli.main_setup(
        [
            "--ligand", str(sdf_p),
            "--protein", str(prot_p),
            "--gcmc",
            "--gcmc-stages", "complex/3.vdw",
            "--gcmc-radius", "6.5",
            "--gcmc-ghost-waters", "32",
            "--gcmc-interval", "50",
            "--gcmc-trials", "8",
            "--gcmc-adams-b", "-6.125",
            "--smoke",
            "--dry-run",
            "--skip-pb",
            "-o", str(out_dir),
        ]
    )
    manifest = json.loads((out_dir / "run_manifest.json").read_text())
    assert manifest["gcmc"] is True
    assert manifest["gcmc_stages"] == ["complex/3.vdw"]
    assert manifest["gcmc_radius_A"] == pytest.approx(6.5)
    assert manifest["gcmc_ghost_waters"] == 32
    assert manifest["gcmc_interval"] == 50
    assert manifest["gcmc_trials"] == 8
    assert manifest["gcmc_adams_b"] == pytest.approx(-6.125)
    assert manifest["gcmc_water_model"] == resolve_gcmc_water_model(manifest["forcefield"])
    assert manifest["stages"]["complex/3.vdw"]["gcmc"] is True

    vdw_inps = sorted((out_dir / "complex" / "3.vdw" / "inputfiles").glob("md_*.inp"))
    elec_inps = sorted((out_dir / "complex" / "2.elec" / "inputfiles").glob("md_*.inp"))
    wat_inps = sorted((out_dir / "water" / "2.vdw" / "inputfiles").glob("md_*.inp"))
    assert vdw_inps and "[GCMC]" in vdw_inps[0].read_text()
    assert "adams_b                   -6.1250" in vdw_inps[0].read_text()
    assert "[GCMC]" not in (out_dir / "complex" / "3.vdw" / "inputfiles" / "eq1.inp").read_text()
    assert elec_inps and "[GCMC]" not in elec_inps[0].read_text()
    assert wat_inps and "[GCMC]" not in wat_inps[0].read_text()

    # Check batch forwarding from CLI to run_qabfe_batch
    captured: dict[str, object] = {}

    def _fake_batch(**kwargs):
        captured.update(kwargs)
        return {"protocol": "eq", "n_total": 1, "n_prepared": 1, "n_skipped": 0, "n_failed": 0, "manifest_path": "m", "submit_script": "s"}

    monkeypatch.setattr(qabfe_cli, "run_qabfe_batch", _fake_batch)
    qabfe_cli.main_setup(
        [
            "--sdf-batch", str(sdf_p),
            "--protein", str(prot_p),
            "--gcmc",
            "--gcmc-ghost-waters", "24",
            "--gcmc-interval", "80",
            "--gcmc-trials", "6",
            "--dry-run",
            "-o", str(tmp_path / "batch_fake"),
        ]
    )
    assert captured["gcmc"] is True
    assert captured["gcmc_ghost_waters"] == 24
    assert captured["gcmc_interval"] == 80
    assert captured["gcmc_trials"] == 6

    # Invalid or empty gcmc_stages when gcmc=True fail fast; multi-stage --gcmc-stages wires cleanly
    with pytest.raises(ValueError, match="gcmc_stages"):
        QABFEConfig(gcmc=True, gcmc_stages=["invalid/stage"])
    with pytest.raises(ValueError, match="gcmc_stages"):
        QABFEConfig(gcmc=True, gcmc_stages=())
    with pytest.raises(ValueError, match="gcmc_stages"):
        QNEQABFEConfig(gcmc=True, gcmc_stages=["invalid/stage"])
    neq_custom = QNEQABFEConfig(gcmc=True, gcmc_stages=("complex/decoupled_eq",))
    assert neq_custom.gcmc_stages == ("complex/decoupled_eq",)

    out_multi = tmp_path / "proj_gcmc_multi"
    qabfe_cli.main_setup(
        [
            "--ligand", str(sdf_p),
            "--protein", str(prot_p),
            "--gcmc",
            "--gcmc-stages", "complex/2.elec", "complex/3.vdw",
            "--smoke",
            "--dry-run",
            "--skip-pb",
            "-o", str(out_multi),
        ]
    )
    man_multi = json.loads((out_multi / "run_manifest.json").read_text())
    assert man_multi["gcmc_stages"] == ["complex/2.elec", "complex/3.vdw"]
    assert "gcmc" not in man_multi["stages"]["complex/1.restr"]
    assert man_multi["stages"]["complex/2.elec"]["gcmc"] is True
    assert man_multi["stages"]["complex/3.vdw"]["gcmc"] is True
    assert "gcmc" not in man_multi["stages"]["water/2.vdw"]
    assert "[GCMC]" not in sorted((out_multi / "complex" / "1.restr" / "inputfiles").glob("md_*.inp"))[0].read_text()
    assert "[GCMC]" in sorted((out_multi / "complex" / "2.elec" / "inputfiles").glob("md_*.inp"))[0].read_text()
    assert "[GCMC]" in sorted((out_multi / "complex" / "3.vdw" / "inputfiles").glob("md_*.inp"))[0].read_text()


def test_qneq_setup_gcmc_and_wp_parity(tmp_path: Path):
    sdf_p, pdb_p, lib_p, prm_p = _write_test_ligand(tmp_path / "lig_neq", charge=1.0)
    prot_p = _write_protein_pdb(tmp_path / "prot_neq.pdb")

    cfg = QNEQABFEConfig(
        ligand_sdf=sdf_p,
        ligand_pdb=pdb_p,
        ligand_lib=lib_p,
        ligand_prm=prm_p,
        protein_pdb=prot_p,
        out_dir=tmp_path / "neq_gcmc",
        membrane_preset="on",
        neutralize_sphere="boundary_titrate",
        neutralize_protect_radius_A=14.0,
        coion_env_restraint_k=1.5,
        gcmc=True,
        gcmc_ghost_waters=16,
        gcmc_radius_A=5.5,
        smoke=True,
        dry_run=True,
        run_pb=False,
    )
    manifest = QNEQABFESetup(cfg).run()
    assert manifest["membrane_preset"] == "on"
    assert manifest["membrane_preset_active"] is True
    assert manifest["neutralize_sphere"] == "boundary_titrate"
    assert manifest["coion_env_restraint_k"] == pytest.approx(1.5)
    assert manifest["gcmc"] is True
    assert manifest["gcmc_ghost_waters"] == 16

    holo_eq_prod = (cfg.out_dir / "complex" / "holo_eq" / "inputfiles" / "eq_prod.inp").read_text()
    fwd_sw = (cfg.out_dir / "complex" / "forward" / "inputfiles" / "switch.inp").read_text()
    rev_sw = (cfg.out_dir / "complex" / "reverse" / "inputfiles" / "switch.inp").read_text()
    wat_sw = (cfg.out_dir / "water" / "forward" / "inputfiles" / "switch.inp").read_text()
    assert "[GCMC]" in holo_eq_prod
    assert "[GCMC]" in fwd_sw
    assert "[GCMC]" in rev_sw
    assert "[GCMC]" not in wat_sw


def test_parse_gcmc_log_and_analyze_stage_diagnostics(tmp_path: Path):
    sdir = tmp_path / "3.vdw"
    rdir = sdir / "FEP1" / "298.15" / "1"
    rdir.mkdir(parents=True)
    log_txt = (
        "GCMC step      100: N_in=     3 N_active_ghost=     2 ins=     4/    10 del=     2/    10\n"
        "GCMC summary: <N_in>=    2.7500 final_active_ghost=     2 ins=     6/    20 del=     4/    20\n"
    )
    (rdir / "md_1000_0000.log").write_text(log_txt)
    parsed = parse_gcmc_log(rdir / "md_1000_0000.log")
    assert parsed is not None
    assert parsed["mean_n_in"] == pytest.approx(2.75)
    assert parsed["ins_acceptance_rate"] == pytest.approx(0.30)
    assert parsed["del_acceptance_rate"] == pytest.approx(0.20)

    rep_gcmc = summarize_replicate_gcmc(rdir)
    assert rep_gcmc is not None
    assert rep_gcmc["mean_n_in"] == pytest.approx(2.75)

    lams = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=float)
    eq = np.zeros((2, 10, 2), dtype=float)
    eq[0, :, 1] = 1.0
    eq[1, :, 1] = 0.5
    np.savez_compressed(rdir / "energies.npz", lambdas=lams, EQtot=eq, N_k=np.array([10, 10]))
    stage_res = analyze_stage(sdir, temperature=298.15)
    assert stage_res["gcmc"]["mean_n_in"] == pytest.approx(2.75)
    assert stage_res["gcmc"]["ins_acceptance_rate"] == pytest.approx(0.30)


@pytest.mark.skipif(not (_QPREP_BIN.is_file() and _QDYN_BIN.is_file()), reason="Q6 qprep/qdyn binaries required")
def test_live_qdyn_gcmc_smoke(tmp_path: Path):
    """Build a ligand+water sphere with trailing ghost reservoir via qprep and run qdyn GCMC."""
    sdf_p, pdb_p, lib_p, prm_p = _write_test_ligand(tmp_path / "lig_live")

    proj_dir = tmp_path / "live_proj"
    cfg = QABFEConfig(
        ligand_sdf=sdf_p,
        ligand_pdb=pdb_p,
        ligand_lib=lib_p,
        ligand_prm=prm_p,
        out_dir=proj_dir,
        mode="hydration",
        charge_mode="none",
        gcmc=True,
        gcmc_stages=("water/2.vdw",),
        gcmc_radius_A=5.0,
        gcmc_ghost_waters=8,
        gcmc_interval=2,
        gcmc_trials=2,
        gcmc_adams_b=-6.0,
        replicates=1,
        sphere_radius=12.0,
        elec_lambdas=[0.0, 1.0],
        vdw_lambdas=[0.0, 1.0],
        smoke=True,
        q_bin=_QPREP_BIN.parent,
        run_pb=False,
    )
    QABFESetup(cfg).run()

    vdw_in = proj_dir / "water" / "2.vdw" / "inputfiles"
    assert (vdw_in / "dualtop.top").is_file()

    run_dir = tmp_path / "live_exec"
    run_dir.mkdir()
    for fname in ("dualtop.top", "FEP1.fep", "eq1.inp", "md_1000_0000.inp"):
        src = vdw_in / fname
        (run_dir / fname).write_bytes(src.read_bytes())

    eq_txt = (
        (run_dir / "eq1.inp")
        .read_text()
        .replace("T_VAR", "298.15")
        .replace("FEP_VAR", "FEP1.fep")
        .replace("SEED_VAR", "42")
    )
    eq_lines = []
    sec = ""
    for ln in eq_txt.splitlines():
        s = ln.strip()
        if s.startswith("[") and s.endswith("]"):
            sec = s.lower()
            eq_lines.append(ln)
            continue
        if sec == "[md]" and ln.startswith("steps "):
            eq_lines.append("steps                     10")
        elif sec == "[intervals]" and ln.startswith("trajectory "):
            eq_lines.append("trajectory                0")
        elif sec == "[files]" and ln.startswith("trajectory "):
            continue
        elif sec == "[files]" and ln.startswith("final "):
            eq_lines.append("final                     eq5.re")
        else:
            eq_lines.append(ln)
    (run_dir / "eq_smoke.inp").write_text("\n".join(eq_lines) + "\n")
    proc_eq = subprocess.run(
        [str(_QDYN_BIN), "eq_smoke.inp"],
        cwd=str(run_dir),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc_eq.returncode == 0, proc_eq.stdout + "\n" + proc_eq.stderr

    inp_txt = (
        (run_dir / "md_1000_0000.inp")
        .read_text()
        .replace("T_VAR", "298.15")
        .replace("FEP_VAR", "FEP1.fep")
    )
    # Run short GCMC production restarting from eq5.re (without prior GCMC state)
    lines = inp_txt.splitlines()
    patched: list[str] = []
    section = ""
    for ln in lines:
        s = ln.strip()
        if s.startswith("[") and s.endswith("]"):
            section = s.lower()
            patched.append(ln)
            continue
        if section == "[md]" and ln.startswith("steps "):
            patched.append("steps                     6")
        elif section == "[intervals]" and ln.startswith("trajectory "):
            patched.append("trajectory                0")
        elif section == "[intervals]" and ln.startswith("energy "):
            patched.append("energy                    2")
        elif section == "[files]" and ln.startswith("trajectory "):
            continue
        else:
            patched.append(ln)
    (run_dir / "gcmc_smoke.inp").write_text("\n".join(patched) + "\n")

    proc = subprocess.run(
        [str(_QDYN_BIN), "gcmc_smoke.inp"],
        cwd=str(run_dir),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 0, proc.stdout + "\n" + proc.stderr
    assert "GCMC" in proc.stdout
    assert "terminated normally" in proc.stdout.lower() or "GCMC summary:" in proc.stdout
    gcmc_parsed = parse_gcmc_log(run_dir / "gcmc_smoke.out" if (run_dir / "gcmc_smoke.out").exists() else run_dir / "gcmc.log")
    if gcmc_parsed is None:
        (run_dir / "stdout.log").write_text(proc.stdout)
        gcmc_parsed = parse_gcmc_log(run_dir / "stdout.log")
    assert gcmc_parsed is not None
    assert gcmc_parsed["mean_n_in"] >= 0.0


def test_b1_decouple_intra_charges_and_a4_gcmc_seed_per_replicate(tmp_path: Path):
    """B1: vdw .fep emits decouple_intra_charges library; A4: run scripts rewrite gcmc_seed per replicate."""
    sdf_p, pdb_p, lib_p, prm_p = _write_test_ligand(tmp_path / "lig_b1_a4")
    out_dir = tmp_path / "b1_a4_proj"
    QABFESetup(
        QABFEConfig(
            ligand_sdf=sdf_p,
            ligand_pdb=pdb_p,
            ligand_lib=lib_p,
            ligand_prm=prm_p,
            out_dir=out_dir,
            mode="hydration",
            charge_mode="none",
            gcmc=True,
            gcmc_stages=("water/2.vdw",),
            gcmc_ghost_waters=4,
            replicates=3,
            elec_lambdas=[0.0, 1.0],
            vdw_lambdas=[0.0, 1.0],
            smoke=True,
            dry_run=True,
            run_pb=False,
        )
    ).run()
    vdw_fep = (out_dir / "water" / "2.vdw" / "inputfiles" / "FEP1.fep").read_text()
    elec_fep = (out_dir / "water" / "1.elec" / "inputfiles" / "FEP1.fep").read_text()
    assert "decouple_intra_charges    library" in vdw_fep
    assert "decouple_intra_charges" not in elec_fep

    run_sh = next((out_dir / "water" / "2.vdw").glob("run*.sh")).read_text()
    assert "gcmc_seed" in run_sh
    assert "rep > 1" in run_sh


def test_gcmc_tar_archive_fallback_and_energy_interval_autoscale(tmp_path: Path):
    import tarfile
    from QligFEP.qabfe.analysis import summarize_replicate_gcmc
    from QligFEP.qabfe.setup import resolve_stage_energy_interval

    rdir = tmp_path / "FEP1" / "298.15" / "1"
    rdir.mkdir(parents=True)
    log_file = tmp_path / "md_1000_0000.log"
    log_file.write_text(
        "GCMC step      100: N_in=     4 N_active_ghost=     2 ins=     3/    10 del=     1/    10\n"
        "GCMC summary: <N_in>=    3.5000 final_active_ghost=     2 ins=     5/    20 del=     2/    20\n",
        encoding="utf-8",
    )
    arch = rdir / "logs_rep1.tar.gz"
    with tarfile.open(arch, "w:gz") as tf:
        tf.add(log_file, arcname="md_1000_0000.log")

    res = summarize_replicate_gcmc(rdir)
    assert res is not None
    assert res["source"] == "archive:logs_rep1.tar.gz"
    assert res["mean_n_in"] == pytest.approx(3.5)

    assert resolve_stage_energy_interval(25_000, 10) == 10
    assert resolve_stage_energy_interval(125_000, 10) == 50
    assert resolve_stage_energy_interval(250_000, 10) == 100
    assert resolve_stage_energy_interval(500_000, 10) == 100
    assert resolve_stage_energy_interval(125_000, 25, auto_scale=False) == 25

    sdf_p, pdb_p, lib_p, prm_p = _write_test_ligand(tmp_path / "lig_autoscale")
    out_auto = tmp_path / "auto_scale"
    manifest = QABFESetup(
        QABFEConfig(
            mode="hydration",
            ligand_sdf=sdf_p,
            ligand_pdb=pdb_p,
            ligand_lib=lib_p,
            ligand_prm=prm_p,
            out_dir=out_auto,
            charge_mode="none",
            elec_lambdas=[0.0, 1.0],
            vdw_lambdas=[0.0, 1.0],
            prod_steps=250_000,
            dry_run=True,
            run_pb=False,
        )
    ).run()
    assert manifest["stages"]["water/1.elec"]["energy_interval"] == 100
    w_inp = (out_auto / "water" / "1.elec" / "inputfiles" / "md_1000_0000.inp").read_text()
    assert "energy                    100\n" in w_inp

    out_exp = tmp_path / "explicit_override"
    man_exp = QABFESetup(
        QABFEConfig(
            mode="hydration",
            ligand_sdf=sdf_p,
            ligand_pdb=pdb_p,
            ligand_lib=lib_p,
            ligand_prm=prm_p,
            out_dir=out_exp,
            charge_mode="none",
            elec_lambdas=[0.0, 1.0],
            vdw_lambdas=[0.0, 1.0],
            prod_steps=250_000,
            interval_energy=25,
            auto_scale_energy_interval=False,
            dry_run=True,
            run_pb=False,
        )
    ).run()
    assert man_exp["stages"]["water/1.elec"]["energy_interval"] == 25
    assert "energy                    25\n" in (
        out_exp / "water" / "1.elec" / "inputfiles" / "md_1000_0000.inp"
    ).read_text()
