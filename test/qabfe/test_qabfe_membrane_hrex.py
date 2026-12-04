"""Unit tests for WP-P3 (membrane preset, co-ion guard, diagnostics) and WP-P4 Stage 4A (HREX wiring)."""

from __future__ import annotations

import json
import subprocess
from contextlib import contextmanager
from pathlib import Path

import MDAnalysis as mda
import numpy as np
import pytest
from rdkit import Chem
from rdkit.Chem import AllChem

from QligFEP.CLI import qabfe_cli
from QligFEP.logger import logger as qlig_logger
from QligFEP.pipeline import hrex_driver
from QligFEP.qabfe.analysis import (
    analyze_abfe,
    analyze_stage,
    compute_pocket_hydration_diagnostic,
    parse_md_log_q_interactions,
)
from QligFEP.qabfe.charge_correction import (
    compute_coion_shell_water_fraction,
    validate_coion_shell_water_fraction,
)
from QligFEP.qabfe.setup import QABFEConfig, QABFESetup


@contextmanager
def _capture_loguru_warnings():
    messages: list[str] = []
    sink_id = qlig_logger.add(lambda msg: messages.append(str(msg)), level="WARNING")
    try:
        yield messages
    finally:
        qlig_logger.remove(sink_id)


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


def _write_cationic_ligand(work_dir: Path, name: str = "catlig") -> tuple[Path, Path, Path, Path]:
    work_dir.mkdir(parents=True, exist_ok=True)
    mol = Chem.AddHs(Chem.MolFromSmiles("CC[NH3+]"))
    AllChem.EmbedMolecule(mol, randomSeed=7)
    conf = mol.GetConformer()
    # Center ligand near origin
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
    per_q = 1.0 / n_atoms
    names: list[str] = []
    types: list[str] = []
    for idx in range(n_atoms):
        sym = mol.GetAtomWithIdx(idx).GetSymbol()
        aname = f"{sym}{idx + 1}"
        atype = f"C_{sym}"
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

    pdb_p = work_dir / f"{name}.pdb"
    pdb_p.write_text("".join(pdb_lines) + "END\n")
    lib_p = work_dir / f"{name}.lib"
    lib_p.write_text("{LIG}\n[atoms]\n" + "\n".join(lib_atoms) + "\n[bonds]\n" + "\n".join(lib_bonds) + "\n")
    prm_lines = ["[atom_types]"] + [f"{at:<10s} 1.8000 0.0 0.0500 1.8000 0.0250 12.0110" for at in sorted(prm_types)]
    prm_lines += ["\n[bonds]"] + [f"{t1:<10s} {t2:<10s} 300.0 1.40" for t1, t2 in sorted(prm_bonds)]
    prm_p = work_dir / f"{name}.prm"
    prm_p.write_text("\n".join(prm_lines) + "\n")
    return sdf_p, pdb_p, lib_p, prm_p


def _write_membrane_receptor_pdb(
    path: Path,
    *,
    water_coords: list[tuple[float, float, float]],
    include_lipids: bool = True,
) -> Path:
    lines: list[str] = []
    ser = 1
    res = 1
    # 4-residue protein segment so middle residues provide non-terminal Boresch CA/C/N anchors
    for resseq, base in (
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

    if include_lipids:
        # Place POP lipid headgroup near (0, 0, 15) and acyl tail carbons in [-12, +12]
        for z_sign in (-1.0, 1.0):
            lines.append(_fmt_pdb(ser, "N31", "POP", "M", res, (16.0, 0.0, z_sign * 21.0), "N"))
            ser += 1
            lines.append(_fmt_pdb(ser, "P31", "POP", "M", res, (15.0, 0.0, z_sign * 16.0), "P"))
            ser += 1
            lines.append(_fmt_pdb(ser, "O13", "POP", "M", res, (14.2, 0.5, z_sign * 15.8), "O"))
            ser += 1
            lines.append(_fmt_pdb(ser, "C28", "POP", "M", res, (15.5, 0.0, z_sign * 8.0), "C"))
            ser += 1
            res += 1

    for wx, wy, wz in water_coords:
        lines.append(_fmt_pdb(ser, "O", "HOH", "W", res, (wx, wy, wz), "O"))
        lines.append(_fmt_pdb(ser + 1, "H1", "HOH", "W", res, (wx + 0.76, wy + 0.58, wz), "H"))
        lines.append(_fmt_pdb(ser + 2, "H2", "HOH", "W", res, (wx - 0.76, wy + 0.58, wz), "H"))
        ser += 3
        res += 1

    lines.append("END\n")
    path.write_text("".join(lines))
    return path


def test_membrane_preset_defaults_clearance_fallback_and_restraints(tmp_path: Path, caplog):
    sdf_p, pdb_p, lib_p, prm_p = _write_cationic_ligand(tmp_path / "lig")

    # Case 1: Lipid PDB with one close water (~5.5 A from lipid headgroup at (15,0,16))
    # and one far water at (0, 0, 22) (> 7 A from lipid & protein, inside 28 - 4 = 24 A).
    mem_pdb = _write_membrane_receptor_pdb(
        tmp_path / "mem_both.pdb",
        water_coords=[(10.0, 0.0, 18.0), (0.0, 0.0, 22.0)],
        include_lipids=True,
    )
    out_auto = tmp_path / "out_auto"
    qabfe_cli.main_setup(
        [
            "--ligand", str(sdf_p),
            "--protein", str(mem_pdb),
            "--membrane", "auto",
            "--smoke",
            "--dry-run",
            "--skip-pb",
            "-o", str(out_auto),
        ]
    )
    m_auto = json.loads((out_auto / "run_manifest.json").read_text())
    assert m_auto["membrane_preset_active"] is True
    assert m_auto["sphere_radius_A"] == pytest.approx(28.0)
    assert m_auto["vdw_complex_ns"] == pytest.approx(0.5)
    assert m_auto.get("coion_relaxed_clearance", False) is False
    assert m_auto["coion_xyz"] == pytest.approx([0.0, 0.0, 22.0], abs=1e-3)
    assert m_auto["coion_shell_water_fraction"] >= 0.95

    # Explicit --sphere-radius 30.0 overrides 28.0 default even with --membrane
    out_exp = tmp_path / "out_exp"
    qabfe_cli.main_setup(
        [
            "--ligand", str(sdf_p),
            "--protein", str(mem_pdb),
            "--membrane",
            "--sphere-radius", "30.0",
            "--smoke",
            "--dry-run",
            "--skip-pb",
            "-o", str(out_exp),
        ]
    )
    m_exp = json.loads((out_exp / "run_manifest.json").read_text())
    assert m_exp["sphere_radius_A"] == pytest.approx(30.0)
    assert m_exp["membrane_preset_active"] is True

    # Soluble PDB with --membrane auto does NOT activate membrane preset
    sol_pdb = _write_membrane_receptor_pdb(
        tmp_path / "soluble.pdb",
        water_coords=[(0.0, 0.0, 19.0)],
        include_lipids=False,
    )
    out_sol = tmp_path / "out_sol"
    m_sol = QABFESetup(
        QABFEConfig(
            ligand_sdf=sdf_p,
            ligand_pdb=pdb_p,
            ligand_lib=lib_p,
            ligand_prm=prm_p,
            protein_pdb=sol_pdb,
            out_dir=out_sol,
            membrane_preset="auto",
            smoke=True,
            dry_run=True,
            run_pb=False,
        )
    ).run()
    assert m_sol["membrane_preset_active"] is False
    assert m_sol["sphere_radius_A"] == pytest.approx(25.0)
    assert m_sol["vdw_complex_ns"] is None

    # Case 2: Only marginal water (5.5 A from lipid headgroup, < 7.0 A) -> relaxes to 5.0 A & logs warning,
    # and coion_env_restraint_k > 0 restrains nearby lipid headgroup heavy atoms within 8 A!
    mem_tight = _write_membrane_receptor_pdb(
        tmp_path / "mem_tight.pdb",
        water_coords=[(9.5, 0.0, 16.0)],  # 5.5 A from P31 at (15,0,16), 4.7 A from O13 at (14.2,0.5,15.8)
        include_lipids=True,
    )
    out_tight = tmp_path / "out_tight"
    with _capture_loguru_warnings() as warnings_out:
        m_tight = QABFESetup(
            QABFEConfig(
                ligand_sdf=sdf_p,
                ligand_pdb=pdb_p,
                ligand_lib=lib_p,
                ligand_prm=prm_p,
                protein_pdb=mem_tight,
                out_dir=out_tight,
                membrane_preset="on",
                coion_env_restraint_k=1.5,
                smoke=True,
                dry_run=True,
                run_pb=False,
            )
        ).run()
    assert m_tight["coion_relaxed_clearance"] is True
    assert m_tight["coion_env_restraint_k"] == pytest.approx(1.5)
    assert m_tight["coion_env_restraint_atom_count"] >= 2  # P31, O13, N31 within 8 A
    assert any("falling back to 5.0 A" in msg for msg in warnings_out)

    md_inp = sorted((out_tight / "complex" / "2.elec" / "inputfiles").glob("md_*.inp"))[0].read_text()
    assert " 1.50 0  0" in md_inp

    # Case 3: Shell water fraction warning & strict check
    frac_low = compute_coion_shell_water_fraction(
        mem_tight,
        coion_xyz=(14.5, 0.0, 16.0),
        center=(0.0, 0.0, 0.0),
        sphere_radius=28.0,
    )
    assert frac_low < 0.95
    assert validate_coion_shell_water_fraction(frac_low, 0.95, strict=False) is False
    with pytest.raises(ValueError, match="Co-ion solvation shell water fraction"):
        validate_coion_shell_water_fraction(frac_low, 0.95, strict=True)


def test_q_prot_2_warning_and_pocket_hydration_diagnostic(tmp_path: Path):
    # 1. Q-prot_2 scatter warning on coion stage
    stage_dir = tmp_path / "proj" / "complex" / "2.elec"
    stage_dir.mkdir(parents=True, exist_ok=True)
    (tmp_path / "proj" / "run_manifest.json").write_text(json.dumps({"charge_mode": "coion", "mode": "abfe"}))
    rng = np.random.default_rng(1)
    for rep, qprot2_val in ((1, -120.0), (2, -135.0)):  # std ~ 10.6 > 5.0 kcal/mol
        rdir = stage_dir / "FEP1" / "298.15" / str(rep)
        rdir.mkdir(parents=True)
        for l2 in (0.0, 0.5, 1.0):
            stem = f"md_{int((1 - l2) * 1000):04d}_{int(l2 * 1000):04d}"
            rows = []
            for step in range(1, 21):
                w0 = 0.0 if abs(0.0 - l2) < 1e-6 else (0.0 - l2) * 2.0 + rng.normal(0.0, 0.1)
                w1 = 0.0 if abs(0.5 - l2) < 1e-6 else (0.5 - l2) * 2.0 + rng.normal(0.0, 0.1)
                w2 = 0.0 if abs(1.0 - l2) < 1e-6 else (1.0 - l2) * 2.0 + rng.normal(0.0, 0.1)
                rows.append(f"{step * 10:6d} {1 - l2:7.4f} {l2:7.4f} {w0:10.5f} {w1:10.5f} {w2:10.5f}")
            (rdir / f"{stem}.fhe").write_text(
                "# Q_FOREIGN_WORKS_V2\n# target_state2_weights 0.0000 0.5000 1.0000\n# units kcal/mol\n"
                + "\n".join(rows)
                + "\n"
            )
            (rdir / f"{stem}.log").write_text(
                "Q-prot  1  1.0000  -150.00   -5.00\n"
                f"Q-prot  2  0.0000  {qprot2_val:8.2f}    0.00\n"
                "Q-wat   1  1.0000   -40.00   -1.00\n"
                f"Q-wat   2  0.0000  {-qprot2_val:8.2f}    0.00\n"
            )

    parsed_log = parse_md_log_q_interactions(stage_dir / "FEP1" / "298.15" / "1" / "md_1000_0000.log")
    assert parsed_log["Q-prot_2"]["mean_total_kcal"] == pytest.approx(-120.0)

    with _capture_loguru_warnings() as warnings_out:
        st_res = analyze_stage(stage_dir, temperature=298.15, charge_mode="coion")
    assert "HIGH_Q_PROT_2_SCATTER" in st_res["qc_flags"]
    assert st_res["q_interactions"]["q_prot_2_std_kcal"] > 5.0
    assert any("std(Q-prot_2)" in msg for msg in warnings_out)

    # Non-coion (pb) must NOT emit HIGH_Q_PROT_2_SCATTER
    st_pb = analyze_stage(stage_dir, temperature=298.15, charge_mode="pb")
    assert "HIGH_Q_PROT_2_SCATTER" not in st_pb["qc_flags"]

    # 2. Pocket-hydration diagnostic using MDAnalysis .dcd endpoints (16-atom ligand, dry cavity)
    vdw_dir = tmp_path / "hyd_proj" / "complex" / "3.vdw"
    rep_dir = vdw_dir / "FEP1" / "298.15" / "1"
    rep_dir.mkdir(parents=True)
    # Write a 16-heavy-atom ligand + 3 distant waters (r=12 A) and 1 pocket water (r=3 A)
    top_lines = []
    ser = 1
    for idx in range(16):
        top_lines.append(_fmt_pdb(ser, f"C{idx + 1}", "LIG", "L", 1, (0.2 * idx - 1.5, 0.0, 0.0), "C", "HETATM"))
        ser += 1
    for w_i, w_xyz in enumerate([(3.0, 0.0, 0.0), (12.0, 0.0, 0.0), (0.0, 12.0, 0.0)], start=2):
        top_lines.append(_fmt_pdb(ser, "O", "HOH", "W", w_i, w_xyz, "O"))
        top_lines.append(_fmt_pdb(ser + 1, "H1", "HOH", "W", w_i, (w_xyz[0] + 0.76, w_xyz[1] + 0.58, w_xyz[2]), "H"))
        top_lines.append(_fmt_pdb(ser + 2, "H2", "HOH", "W", w_i, (w_xyz[0] - 0.76, w_xyz[1] + 0.58, w_xyz[2]), "H"))
        ser += 3
    top_pdb = rep_dir / "complexnotexcluded.pdb"
    top_pdb.write_text("".join(top_lines) + "END\n")

    u = mda.Universe(str(top_pdb))
    for dcd_name in ("md_1000_0000.dcd", "md_0000_1000.dcd"):
        with mda.Writer(str(rep_dir / dcd_name), n_atoms=len(u.atoms)) as wr:
            for _ in range(3):
                wr.write(u.atoms)

    with _capture_loguru_warnings() as hyd_warnings:
        ph = compute_pocket_hydration_diagnostic(vdw_dir, temperature=298.15, cutoff_A=6.0)
    assert ph is not None
    assert ph["n_ligand_heavy"] == 16
    assert ph["mean_n_wat_lambda0"] == pytest.approx(1.0)
    assert ph["mean_n_wat_lambda1"] == pytest.approx(1.0)
    assert ph["delta_n_wat"] == pytest.approx(0.0)
    assert ph["stalled_dry_cavity"] is True
    assert any("cavity" in msg.lower() or "pocket" in msg.lower() or "hydration" in msg.lower() for msg in hyd_warnings)


def test_hrex_cli_wiring_run_script_fep_and_analysis_npz(tmp_path: Path):
    sdf_p, pdb_p, lib_p, prm_p = _write_cationic_ligand(tmp_path / "lig")
    prot_pdb = _write_membrane_receptor_pdb(
        tmp_path / "mem.pdb",
        water_coords=[(0.0, 0.0, 21.0)],
        include_lipids=True,
    )

    out_hrex = tmp_path / "hrex_proj"
    qabfe_cli.main_setup(
        [
            "--ligand", str(sdf_p),
            "--protein", str(prot_pdb),
            "--membrane",
            "--hrex",
            "--hrex-swap-ps", "2.5",
            "--hrex-workers", "4",
            "--q-bin", "/opt/q6/bin",
            "--smoke",
            "--dry-run",
            "--skip-pb",
            "-o", str(out_hrex),
        ]
    )
    manifest = json.loads((out_hrex / "run_manifest.json").read_text())
    assert manifest["hrex_stages"] == ["complex/3.vdw"]
    assert manifest["hrex_swap_ps"] == pytest.approx(2.5)
    assert manifest["hrex_workers"] == 4
    assert manifest["stages"]["complex/3.vdw"]["hrex"] is True
    assert manifest["stages"]["complex/2.elec"].get("hrex", False) is False

    # complex/3.vdw FEP1.fep preserves nonlinear softcore for .fhe foreign-energy HREX
    fep_vdw = out_hrex / "complex" / "3.vdw" / "inputfiles" / "FEP1.fep"
    nl_sc, has_ls = hrex_driver.detect_fep_coupling(fep_vdw)
    assert nl_sc is True
    assert has_ls is False
    assert hrex_driver.detect_nonlinear_fep(fep_vdw) is True

    # Run script syntax + exact hrex_driver CLI compatibility
    run_sh = out_hrex / "complex" / "3.vdw" / "runILF.sh"
    bash_res = subprocess.run(["bash", "-n", str(run_sh)], capture_output=True, text=True)
    assert bash_res.returncode == 0, bash_res.stderr
    script_txt = run_sh.read_text()
    assert "QligFEP.pipeline.hrex_driver" in script_txt
    assert "--workers 4" in script_txt
    assert "--segment-steps 1250" in script_txt  # 2.5 ps at 2 fs = 1250 steps
    assert "--segments 200" in script_txt
    assert 'qdyn_hrex="${qdyn%p}"' in script_txt

    # Verify the emitted hrex_driver arguments parse cleanly with hrex_driver.build_parser()
    parsed_hrex = hrex_driver.build_parser().parse_args(
        [
            "--workdir", ".",
            "--qdyn", "/opt/q6/bin/qdyn",
            "--segments", "200",
            "--segment-steps", "1250",
            "--energy-interval", "5",
            "--temperature", "298.15",
            "--thermostat", "csvr",
            "--tau-t", "100",
            "--replicate", "1",
            "--base-seed", "42",
            "--eq-restart", "eq5.re",
            "--workers", "4",
        ]
    )
    assert parsed_hrex.segment_steps == 1250
    assert parsed_hrex.workers == 4

    # Non-HREX stage keeps sequential md_*.inp execution
    elec_sh = (out_hrex / "complex" / "2.elec" / "runILF.sh").read_text()
    assert "QligFEP.pipeline.hrex_driver" not in elec_sh

    # Verify qabfe/analysis.py can analyze HREX energies.npz stage outputs directly
    abfe_dir = tmp_path / "abfe_npz_test"
    stages_cfg = {
        k: {"lambdas": [0.0, 0.5, 1.0]}
        for k in ("water/1.elec", "water/2.vdw", "complex/1.restr", "complex/2.elec", "complex/3.vdw")
    }
    abfe_dir.mkdir()
    (abfe_dir / "run_manifest.json").write_text(
        json.dumps({"mode": "abfe", "temperature_K": 298.15, "config": {"replicates": 1}, "stages": stages_cfg})
    )
    rng = np.random.default_rng(123)
    for leg, st, slope in (
        ("water", "1.elec", 1.5),
        ("water", "2.vdw", 0.8),
        ("complex", "2.elec", 2.0),
        ("complex", "3.vdw", 1.2),
    ):
        rdir = abfe_dir / leg / st / "FEP1" / "298.15" / "1"
        rdir.mkdir(parents=True)
        lams = np.array([[1.0, 0.0], [0.5, 0.5], [0.0, 1.0]], dtype=np.float64)
        # Linear E_Q = [E1, E2] with E2 - E1 ~ slope -> work(i->j) = (l2_j - l2_i) * slope
        eqtot = np.zeros((3, 30, 2), dtype=np.float64)
        for k in range(3):
            eqtot[k, :, 1] = slope + rng.normal(0.0, 0.1, size=30)
        np.savez_compressed(rdir / "energies.npz", lambdas=lams, EQtot=eqtot, N_k=np.array([30, 30, 30]))
        (rdir / "hrex_summary.json").write_text(json.dumps({"overall_acceptance": 0.35, "total_round_trips": 4}))

    # Restraint stage
    restr_dir = abfe_dir / "complex" / "1.restr" / "FEP1" / "298.15" / "1"
    restr_dir.mkdir(parents=True)
    for stem, l_eff in (("md_1000_0000", 0.0), ("md_0500_0500", 0.5), ("md_0000_1000", 1.0)):
        rows = [f"{i * 10:6d} 1 5.0 90.0 90.0 0.0 0.0 0.0 0.5 {l_eff:.4f} {0.5 * l_eff:.4f}" for i in range(1, 21)]
        (restr_dir / f"{stem}.boresch").write_text("# header\n" + "\n".join(rows) + "\n")

    full_res = analyze_abfe(abfe_dir)
    assert full_res["status"] == "complete"
    assert full_res["stages"]["complex/3.vdw"]["replicates"][0]["source_format"] == "energies_npz"
    assert full_res["stages"]["complex/3.vdw"]["replicates"][0]["hrex_total_round_trips"] == 4
    assert full_res["stages"]["complex/3.vdw"]["mean_dg_kcal"] == pytest.approx(1.2, abs=0.2)
