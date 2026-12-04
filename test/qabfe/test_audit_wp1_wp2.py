"""Acceptance tests for Wave 1 Python audit fixes (F1 symmetry, F4 CLI, F5 APBS boundary, EQ5 bath_coupling)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
TYK2_DIR = ROOT / "test" / "qligfep" / "resources" / "tyk2_ejm_31_ejm_45"


def _embed_3d(smiles: str, seed: int = 42):
    """Build a deterministic 3D RDKit conformer (with explicit Hs) from a public SMILES."""
    from rdkit import Chem
    from rdkit.Chem import AllChem

    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    params = AllChem.ETKDGv3()
    params.randomSeed = seed
    status = AllChem.EmbedMolecule(mol, params)
    assert status == 0, f"ETKDG embedding failed for {smiles}"
    AllChem.MMFFOptimizeMolecule(mol, maxIters=500)
    return mol


def _ring_carbon_indices(mol) -> list[int]:
    """Return 0-based indices of aromatic 6-membered ring carbons in heavy-atom order."""
    from rdkit import Chem

    heavy = Chem.RemoveHs(mol)
    ring_info = heavy.GetRingInfo()
    for ring in ring_info.AtomRings():
        if len(ring) == 6 and all(heavy.GetAtomWithIdx(i).GetIsAromatic() for i in ring):
            return list(ring)
    raise AssertionError("Expected a 6-membered aromatic ring")


def _require_tyk2() -> tuple[Path, Path]:
    lig = TYK2_DIR / "ejm_31.sdf"
    prot = TYK2_DIR / "protein_neutralized.pdb"
    if not lig.is_file() or not prot.is_file():
        pytest.skip("Tyk2 test fixtures unavailable")
    return lig, prot


# ---------------------------------------------------------------------------
# WP1 — F1: Anchor-aware rigid-body ligand symmetry correction
# ---------------------------------------------------------------------------


def test_f1_benzene_three_ring_anchors_sigma_12():
    from QligFEP.qabfe.restraint_math import anchor_symmetry_number

    mol = _embed_3d("c1ccccc1")
    ring = _ring_carbon_indices(mol)
    assert anchor_symmetry_number(mol, (ring[0], ring[1], ring[2])) == 12


@pytest.mark.parametrize(
    ("name", "smiles", "min_raw_automorphisms"),
    [
        ("CF3-benzene", "FC(F)(F)c1ccccc1", 12),
        ("t-Bu-benzene", "CC(C)(C)c1ccccc1", 12),
        ("4-t-Bu-benzenesulfonamide", "CC(C)(C)c1ccc(S(N)(=O)=O)cc1", 24),
        ("benzenesulfonamide", "NS(=O)(=O)c1ccccc1", 4),
        ("ibuprofen", "CC(C)Cc1ccc(C(C)C(=O)O)cc1", 4),
    ],
)
def test_f1_internal_rotors_away_from_anchors_contribute_1(name: str, smiles: str, min_raw_automorphisms: int):
    from QligFEP.qabfe.restraint_math import anchor_symmetry_number, ligand_symmetry_number

    mol = _embed_3d(smiles)
    assert ligand_symmetry_number(mol) >= min_raw_automorphisms
    ring = _ring_carbon_indices(mol)
    assert anchor_symmetry_number(mol, (ring[0], ring[1], ring[2])) == 1, f"{name} should give sigma_eff=1"


def test_f1_toluene_on_axis_vs_off_axis_anchors():
    from rdkit import Chem

    from QligFEP.qabfe.restraint_math import anchor_symmetry_number

    mol = _embed_3d("Cc1ccccc1")
    heavy = Chem.RemoveHs(mol)
    # Identify methyl carbon (degree 1), ipso ring carbon (bonded to methyl), para carbon (graph dist 3 from ipso)
    c_me = next(a.GetIdx() for a in heavy.GetAtoms() if a.GetDegree() == 1)
    c_ipso = heavy.GetAtomWithIdx(c_me).GetNeighbors()[0].GetIdx()
    dmat = Chem.GetDistanceMatrix(heavy)
    c_para = next(
        a.GetIdx()
        for a in heavy.GetAtoms()
        if a.GetIsAromatic() and int(round(dmat[c_ipso, a.GetIdx()])) == 3
    )
    c_ortho = next(n.GetIdx() for n in heavy.GetAtomWithIdx(c_ipso).GetNeighbors() if n.GetIsAromatic())
    c_meta = next(
        n.GetIdx()
        for n in heavy.GetAtomWithIdx(c_ortho).GetNeighbors()
        if n.GetIsAromatic() and n.GetIdx() != c_ipso
    )

    # All 3 anchors on the C_me - C1 - C4 C2 flip axis -> orbit size 1
    assert anchor_symmetry_number(mol, (c_me, c_ipso, c_para)) == 1
    # Off-axis ring anchor -> C2 flip moves anchor triple -> orbit size 2
    assert anchor_symmetry_number(mol, (c_ipso, c_ortho, c_meta)) == 2


def test_f1_rejects_improper_mirror_reflection():
    """Mirror swap of two identical atoms on a non-planar prochiral center has det(R)=-1 -> sigma_eff=1."""
    from QligFEP.qabfe.restraint_math import anchor_symmetry_number, ligand_symmetry_number

    # 1,1-difluoro-1-chloroethane-like prochiral center: FC(F)(Cl)CC has mirror plane swapping the two Fs
    mol = _embed_3d("FC(F)(Cl)CC")
    assert ligand_symmetry_number(mol) == 2
    # Choose anchors including one F so a mirror reflection WOULD move the anchor triple if improper were allowed
    from rdkit import Chem

    heavy = Chem.RemoveHs(mol)
    f_atoms = [a.GetIdx() for a in heavy.GetAtoms() if a.GetAtomicNum() == 9]
    cl_atom = next(a.GetIdx() for a in heavy.GetAtoms() if a.GetAtomicNum() == 17)
    c_center = heavy.GetAtomWithIdx(cl_atom).GetNeighbors()[0].GetIdx()
    assert anchor_symmetry_number(mol, (f_atoms[0], c_center, cl_atom)) == 1


@pytest.mark.parametrize("protocol", ["eq", "neq"])
def test_f1_cli_default_off_manual_and_anchor_manifest(tmp_path: Path, protocol: str):
    from QligFEP.CLI import qabfe_cli
    from QligFEP.qabfe.restraint_math import KB_KCAL

    lig, prot = _require_tyk2()
    T = 298.15

    # 1. Default mode: symmetry_correction='off' -> dg_sym_kcal=0.0, ligand_sigma=1, sigma_method='off'
    out_off = tmp_path / f"{protocol}_off"
    qabfe_cli.main_setup(
        [
            "--protocol", protocol,
            "--mode", "abfe",
            "--ligand", str(lig),
            "--protein", str(prot),
            "--charge-mode", "none",
            "--smoke",
            "--dry-run",
            "--skip-pb",
            "-o", str(out_off),
        ]
    )
    m_off = json.loads((out_off / "run_manifest.json").read_text())
    assert m_off["sigma_method"] == "off"
    assert m_off["ligand_sigma"] == 1
    assert m_off["dg_sym_kcal"] == pytest.approx(0.0, abs=1e-12)

    # 2. Manual override: --ligand-sigma 4 -> sigma_method='manual'
    out_man = tmp_path / f"{protocol}_manual"
    qabfe_cli.main_setup(
        [
            "--protocol", protocol,
            "--mode", "abfe",
            "--ligand", str(lig),
            "--protein", str(prot),
            "--charge-mode", "none",
            "--ligand-sigma", "4",
            "--smoke",
            "--dry-run",
            "--skip-pb",
            "-o", str(out_man),
        ]
    )
    m_man = json.loads((out_man / "run_manifest.json").read_text())
    assert m_man["sigma_method"] == "manual"
    assert m_man["ligand_sigma"] == 4
    assert m_man["dg_sym_kcal"] == pytest.approx(-KB_KCAL * T * math.log(4.0), abs=1e-9)

    # 3. Anchor mode: --symmetry-correction anchor -> sigma_method='anchor'
    out_anc = tmp_path / f"{protocol}_anchor"
    qabfe_cli.main_setup(
        [
            "--protocol", protocol,
            "--mode", "abfe",
            "--ligand", str(lig),
            "--protein", str(prot),
            "--charge-mode", "none",
            "--symmetry-correction", "anchor",
            "--smoke",
            "--dry-run",
            "--skip-pb",
            "-o", str(out_anc),
        ]
    )
    m_anc = json.loads((out_anc / "run_manifest.json").read_text())
    assert m_anc["sigma_method"] == "anchor"
    assert m_anc["ligand_sigma"] >= 1
    assert m_anc["dg_sym_kcal"] == pytest.approx(-KB_KCAL * T * math.log(m_anc["ligand_sigma"]), abs=1e-9)


# ---------------------------------------------------------------------------
# WP2 — F4: CLI --bar-count-correction flag and n_F / n_R reporting
# ---------------------------------------------------------------------------


def test_f4_cli_bar_count_correction_flag_and_counts_reported(tmp_path: Path, monkeypatch):
    from scipy.stats import norm

    from QligFEP import analyze_neq

    monkeypatch.setattr("sys.argv", ["qligfep_neq_analyze"])
    assert analyze_neq.parse_arguments().bar_count_correction == "on"

    monkeypatch.setattr("sys.argv", ["qligfep_neq_analyze", "--bar-count-correction", "off"])
    assert analyze_neq.parse_arguments().bar_count_correction == "off"

    # Build an edge with unbalanced forward/reverse switches (n_F=100, n_R=20)
    def _write_log(path: Path, work: float) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            f"At step 1000, work accumulated was   {work:.16E} and dU and dlambda were 0.1 0.1\n"
            "qdyn version 6.0.1 terminated normally.\n"
        )

    true_df = 2.5
    sigma = 1.5
    var = sigma**2
    a = true_df + var / 2.0
    n_f, n_r = 100, 20
    wf = a + sigma * norm.ppf((np.arange(n_f) + 0.5) / n_f)
    wr = (var - a) + sigma * norm.ppf((np.arange(n_r) + 0.5) / n_r)

    p_rep = tmp_path / "2.protein" / "FEP_a_b" / "298" / "1"
    w_rep = tmp_path / "1.water" / "FEP_a_b" / "298" / "1"
    for i, w in enumerate(wf):
        _write_log(p_rep / f"neq_1_{i}.log", float(w))
    for i, w in enumerate(wr):
        _write_log(p_rep / f"neq_0_{i}.log", float(w))
    for i in range(10):
        _write_log(w_rep / f"neq_1_{i}.log", 0.0)
        _write_log(w_rep / f"neq_0_{i}.log", 0.0)

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("sys.argv", ["qligfep_neq_analyze", "-u", "kT", "--no-run-data", "-log", "warning"])
    df_on = analyze_neq.main(analyze_neq.parse_arguments())
    monkeypatch.setattr(
        "sys.argv",
        ["qligfep_neq_analyze", "-u", "kT", "--bar-count-correction", "off", "--no-run-data", "-log", "warning"],
    )
    df_off = analyze_neq.main(analyze_neq.parse_arguments())

    row_on = df_on.iloc[0]
    row_off = df_off.iloc[0]
    assert int(row_on["n_forward_protein"]) == n_f
    assert int(row_on["n_reverse_protein"]) == n_r
    assert int(row_on["n_forward_water"]) == 10
    assert int(row_on["n_reverse_water"]) == 10
    # In kT units, dF_to_kcal multiplies by KB_KCAL * 298.0
    expected_kcal = true_df * analyze_neq.KB_KCAL * 298.0
    assert row_on["ddG_kcal"] == pytest.approx(expected_kcal, abs=0.05)
    assert abs(row_off["ddG_kcal"] - expected_kcal) > 0.3


# ---------------------------------------------------------------------------
# WP2 — F5: APBS rwat & born_dielectric extraction, consistency, and manifest
# ---------------------------------------------------------------------------


def test_f5_extract_engine_born_params_priority_and_fallback(tmp_path: Path):
    from QligFEP.qabfe.charge_correction import BORN_DIELECTRIC_DEFAULT, extract_engine_born_params

    assert BORN_DIELECTRIC_DEFAULT == pytest.approx(80.0)

    # 1. Fallback when files do not exist
    fb = extract_engine_born_params(tmp_path / "missing.out", fallback_radius=25.0)
    assert fb["sphere_radius_A"] == pytest.approx(25.0)
    assert fb["eps_water"] == pytest.approx(80.0)
    assert fb["radius_source"] == "fallback"

    # 2. qprep.out with both "Effective water radius :" and "Eff. solvent radius ="
    qprep_out = tmp_path / "qprep.out"
    qprep_out.write_text(
        "Effective water radius                     : 23.95\n"
        "Exclusion radius        =     25.000\n"
        "Eff. solvent radius     =     23.980\n"
    )
    res_qprep = extract_engine_born_params(qprep_out, fallback_radius=25.0)
    assert res_qprep["sphere_radius_A"] == pytest.approx(23.980)
    assert res_qprep["eps_water"] == pytest.approx(80.0)
    assert res_qprep["radius_source"].startswith("eff_solvent_radius:")

    # 3. qdyn log takes priority with Born solvent radius & Born dielectric
    qdyn_log = tmp_path / "md.log"
    qdyn_log.write_text(
        "Per-state exterior Born term           : ON\n"
        "Born solvent radius                    =    23.8125\n"
        "Born dielectric                        =      78.50\n"
    )
    res_qdyn = extract_engine_born_params(qprep_out, qdyn_log, fallback_radius=25.0)
    assert res_qdyn["sphere_radius_A"] == pytest.approx(23.8125)
    assert res_qdyn["eps_water"] == pytest.approx(78.50)
    assert res_qdyn["radius_source"].startswith("born_solvent_radius:")
    assert res_qdyn["eps_source"].startswith("born_dielectric_log:")


@pytest.mark.parametrize("protocol", ["eq", "neq"])
def test_f5_setup_threads_qprep_rwat_and_eps_to_apbs_and_manifest(tmp_path: Path, monkeypatch, protocol: str):
    from QligFEP.qabfe import charge_correction as cc
    from QligFEP.qabfe import neq as neq_mod
    from QligFEP.qabfe import setup as setup_mod

    lig, prot = _require_tyk2()

    # Create a +1 charged copy of public Tyk2 ejm_31 ligand
    lig_dir = tmp_path / "lig_plus1"
    lig_dir.mkdir()
    for ext in (".pdb", ".prm", ".sdf"):
        (lig_dir / f"ejm_31{ext}").write_text((TYK2_DIR / f"ejm_31{ext}").read_text())
    lib_lines = (TYK2_DIR / "ejm_31.lib").read_text().splitlines()
    out_lib: list[str] = []
    in_atoms = False
    shifted = False
    for ln in lib_lines:
        s = ln.strip()
        if s.startswith("["):
            in_atoms = s.lower() == "[atoms]"
            out_lib.append(ln)
        elif in_atoms and not shifted and s and not s.startswith(("!", "*")):
            parts = ln.split()
            out_lib.append(f"   {parts[0]:<4s}{parts[1]:<10s}{parts[2]:<15s}{float(parts[3]) + 1.0:>7.3f}")
            shifted = True
        else:
            out_lib.append(ln)
    (lig_dir / "ejm_31.lib").write_text("\n".join(out_lib) + "\n")

    fake_qbin = tmp_path / "qbin"
    fake_qbin.mkdir()
    fake_qprep = fake_qbin / "qprep"
    fake_qprep.write_text("#!/bin/sh\nexit 0\n")
    fake_apbs = tmp_path / "apbs"
    fake_apbs.write_text("#!/bin/sh\nexit 0\n")

    # Mock subprocess.run for qprep so it writes realistic qprep.out with distinct water/complex rwat
    def fake_subprocess_run(cmd, *args, **kwargs):
        cwd = Path(kwargs.get("cwd", "."))
        is_water = "water" in cwd.parts
        rwat_val = 24.420 if is_water else 23.980
        tot_q = 1.0 if is_water else 0.0  # env_net_charge = 0 in water, -1 in complex
        stdout_fh = kwargs.get("stdout")
        text = (
            f"Effective water radius                     : {rwat_val:.2f}\n"
            f"Eff. solvent radius     =     {rwat_val:.3f}\n"
            f"total charge of not excluded:  {tot_q:.4f}\n"
        )
        if stdout_fh is not None:
            stdout_fh.write(text)
            stdout_fh.flush()
        # Write top_p.pdb matching system_abfe.pdb so serial remapping succeeds cleanly
        src_pdb = cwd / "system_abfe.pdb"
        if src_pdb.exists():
            (cwd / "top_p.pdb").write_bytes(src_pdb.read_bytes())

        class _Proc:
            returncode = 0

        return _Proc()

    monkeypatch.setattr(setup_mod.subprocess, "run", fake_subprocess_run)
    monkeypatch.setattr(neq_mod.subprocess, "run", fake_subprocess_run)

    # Intercept _run_apbs_pair and record the exact sphere_radius / eps_water passed to compute_pb_outer_sphere_correction
    apbs_calls: list[tuple[float, float]] = []
    active_r: list[float] = []
    orig_compute_pb = cc.compute_pb_outer_sphere_correction

    def spy_compute_pb(*args, **kwargs):
        active_r.append(float(kwargs["sphere_radius"]))
        try:
            return orig_compute_pb(*args, **kwargs)
        finally:
            active_r.pop()

    def fake_apbs_pair(apbs_path, run_dir, pqr_path, dime, glen, center, eps_in, eps_water, dx_fin, dx_inf, temp):
        r_used = active_r[-1]
        apbs_calls.append((float(eps_water), float(r_used)))
        qs = [
            float(ln.split()[-2])
            for ln in pqr_path.read_text().splitlines()
            if ln.startswith(("ATOM", "HETATM"))
        ]
        q_tot = sum(qs)
        dg_born = cc.analytical_born_sphere(q_tot, r_used, eps_in=1.0, eps_out=eps_water)
        return 0.0, dg_born

    monkeypatch.setattr(cc, "_run_apbs_pair", fake_apbs_pair)
    monkeypatch.setattr(setup_mod, "compute_pb_outer_sphere_correction", spy_compute_pb)
    monkeypatch.setattr(neq_mod, "compute_pb_outer_sphere_correction", spy_compute_pb)

    out_dir = tmp_path / f"proj_{protocol}"
    if protocol == "eq":
        cfg = setup_mod.QABFEConfig(
            ligand_sdf=lig_dir / "ejm_31.sdf",
            protein_pdb=prot,
            out_dir=out_dir,
            mode="abfe",
            charge_mode="pb",
            sphere_radius=25.0,
            q_bin=fake_qbin,
            apbs_bin=fake_apbs,
            smoke=True,
            dry_run=False,
            run_pb=True,
        )
        manifest = setup_mod.QABFESetup(cfg).run()
    else:
        cfg = neq_mod.QNEQABFEConfig(
            ligand_sdf=lig_dir / "ejm_31.sdf",
            protein_pdb=prot,
            out_dir=out_dir,
            mode="abfe",
            charge_mode="pb",
            sphere_radius=25.0,
            q_bin=fake_qbin,
            apbs_bin=fake_apbs,
            smoke=True,
            dry_run=False,
            run_pb=True,
        )
        manifest = neq_mod.QNEQABFESetup(cfg).run()

    # Manifest records exact engine rwat & eps_water
    assert manifest["apbs_sphere_radius_water_A"] == pytest.approx(24.420)
    assert manifest["apbs_sphere_radius_complex_A"] == pytest.approx(23.980)
    assert manifest["apbs_sphere_radius_A"] == pytest.approx(23.980)
    assert manifest["apbs_eps_water"] == pytest.approx(80.0)

    # PB dicts use the exact extracted rwat and eps_water=80.0 consistently for APBS and analytical Born
    assert manifest["pb_water"]["sphere_radius_A"] == pytest.approx(24.420)
    assert manifest["pb_water"]["eps_water"] == pytest.approx(80.0)
    assert manifest["pb_complex"]["sphere_radius_A"] == pytest.approx(23.980)
    assert manifest["pb_complex"]["eps_water"] == pytest.approx(80.0)

    expected_iso_wat = cc.analytical_born_sphere(1.0, 24.420, eps_in=1.0, eps_out=80.0)
    expected_iso_cpx = cc.analytical_born_sphere(0.0, 23.980, eps_in=1.0, eps_out=80.0) - cc.analytical_born_sphere(
        -1.0, 23.980, eps_in=1.0, eps_out=80.0
    )
    assert manifest["pb_water"]["dg_born_iso_subtracted_kcal"] == pytest.approx(expected_iso_wat, abs=1e-9)
    assert manifest["pb_complex"]["dg_born_iso_subtracted_kcal"] == pytest.approx(expected_iso_cpx, abs=1e-9)
    # Centered monopole PB raw minus isotropic Born cancels to 0 (< 0.02 kcal/mol)
    assert abs(manifest["pb_water"]["dg_pb_outer_kcal"]) < 1e-9
    assert abs(manifest["pb_complex"]["dg_pb_outer_kcal"]) < 1e-9
    assert all(eps == pytest.approx(80.0) for eps, _ in apbs_calls)
    assert {round(r, 3) for _, r in apbs_calls} == {24.420, 23.980}


# ---------------------------------------------------------------------------
# Bonus #50: resolve_eq_stage_md_params eq5 bath_coupling
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("timestep", ["1fs", "2fs", "3fs", "4fs"])
def test_bonus50_resolve_eq_stage_md_params_eq5_bath_coupling(timestep: str):
    from QligFEP.qabfe.setup import resolve_eq_stage_md_params

    dt, bc, _ = resolve_eq_stage_md_params(timestep, 5)
    assert bc == pytest.approx(10.0)
    assert dt / bc < 0.5


def test_f1_posthoc_analyze_symmetry_anchor_off_manual_and_error(tmp_path: Path):
    """Post-hoc symmetry_correction='anchor' in analyze_abfe & analyze_neq_abfe genuinely recomputes sigma_eff."""
    from rdkit import Chem

    from QligFEP.qabfe.analysis import analyze_abfe
    from QligFEP.qabfe.neq import analyze_neq_abfe
    from QligFEP.qabfe.restraint_math import KB_KCAL

    T = 298.15
    # Create a 3D benzene SDF + complex_merged.pdb with 3 protein atoms (serials 1..3) + benzene (serials 4..15)
    benz = _embed_3d("c1ccccc1", seed=7)
    benz_sdf = tmp_path / "benzene.sdf"
    w = Chem.SDWriter(str(benz_sdf))
    w.write(benz)
    w.close()

    conf = benz.GetConformer()
    pdb_lines = [
        "ATOM      1  CA  ALA A   1       0.000   0.000   5.000  1.00  0.00           C",
        "ATOM      2  CA  ALA A   2       1.500   0.000   5.000  1.00  0.00           C",
        "ATOM      3  CA  ALA A   3       1.500   1.500   5.000  1.00  0.00           C",
    ]
    heavy_serials: list[int] = []
    for idx in range(benz.GetNumAtoms()):
        serial = 4 + idx
        atom = benz.GetAtomWithIdx(idx)
        pos = conf.GetAtomPosition(idx)
        sym = atom.GetSymbol()
        if atom.GetAtomicNum() > 1:
            heavy_serials.append(serial)
        pdb_lines.append(
            f"HETATM{serial:5d}  {sym}{idx + 1:<2d} LIG A   2    "
            f"{pos.x:8.3f}{pos.y:8.3f}{pos.z:8.3f}  1.00  0.00          {sym:>2s}"
        )

    boresch = {
        "iA": 1, "iB": 2, "iC": 3,
        "ia": heavy_serials[0], "ib": heavy_serials[1], "ic": heavy_serials[2],
        "r0": 5.0, "thA0_deg": 90.0, "thB0_deg": 90.0,
        "phA0_deg": 0.0, "phB0_deg": 0.0, "phC0_deg": 0.0,
        "kr": 10.0, "kthA": 10.0, "kthB": 10.0, "kphA": 10.0, "kphB": 10.0, "kphC": 10.0,
    }

    # --- 1) Equilibrium project (analyze_abfe) with stale legacy dg_sym_kcal = -1.88 ---
    eq_proj = tmp_path / "eq_proj"
    (eq_proj / "complex").mkdir(parents=True)
    (eq_proj / "complex" / "complex_merged.pdb").write_text("\n".join(pdb_lines) + "\n")
    (eq_proj / "boresch_params.json").write_text(json.dumps(boresch))
    all_eq_stages = ("water/1.elec", "water/2.vdw", "complex/1.restr", "complex/2.elec", "complex/3.vdw")
    manifest_eq = {
        "mode": "abfe",
        "sigma_lig": 24,
        "dg_sym_kcal": -1.88,
        "dg_restr_on_bulk_kcal": 7.0,
        "config": {"ligand_sdf": str(benz_sdf), "replicates": 1},
        "stages": {k: {"lambdas": [0.0, 1.0]} for k in all_eq_stages},
    }
    (eq_proj / "run_manifest.json").write_text(json.dumps(manifest_eq))
    for st_key in all_eq_stages:
        fhe_dir = eq_proj / st_key / "FEP1" / "298.15" / "1"
        fhe_dir.mkdir(parents=True)
        for stem, src_l2 in (("md_1000_0000", 0.0), ("md_0000_1000", 1.0)):
            rows = [
                "# Q_FOREIGN_WORKS_V2",
                "# target_state2_weights 0.0000 1.0000",
                "# units kcal/mol",
            ]
            for s in range(1, 21):
                d0 = 0.0 if src_l2 == 0.0 else -1.0
                d1 = 1.0 if src_l2 == 0.0 else 0.0
                rows.append(f"{s * 100:8d} {1.0 - src_l2:8.4f} {src_l2:8.4f} {d0:12.6f} {d1:12.6f}")
            (fhe_dir / f"{stem}.fhe").write_text("\n".join(rows) + "\n")

    res_legacy = analyze_abfe(eq_proj, temperature=T)
    assert res_legacy["dg_sym_kcal"] == pytest.approx(-1.88)

    res_off = analyze_abfe(eq_proj, temperature=T, symmetry_correction="off")
    assert res_off["sigma_method"] == "off"
    assert res_off["ligand_sigma"] == 1
    assert res_off["dg_sym_kcal"] == pytest.approx(0.0, abs=1e-12)

    res_anchor = analyze_abfe(eq_proj, temperature=T, symmetry_correction="anchor")
    assert res_anchor["sigma_method"] == "anchor"
    assert res_anchor["ligand_sigma"] == 12
    assert res_anchor["dg_sym_kcal"] == pytest.approx(-KB_KCAL * T * math.log(12.0), abs=1e-9)
    assert res_anchor["dG_bind_kcal"] == pytest.approx(res_off["dG_bind_kcal"] + res_anchor["dg_sym_kcal"], abs=1e-9)

    res_manual = analyze_abfe(eq_proj, temperature=T, ligand_sigma=2)
    assert res_manual["sigma_method"] == "manual"
    assert res_manual["ligand_sigma"] == 2
    assert res_manual["dg_sym_kcal"] == pytest.approx(-KB_KCAL * T * math.log(2.0), abs=1e-9)

    # Missing boresch_params.json must raise ValueError (never silently fall back to legacy dg_sym_kcal)
    (eq_proj / "boresch_params.json").unlink()
    with pytest.raises(ValueError, match="boresch_params.json"):
        analyze_abfe(eq_proj, temperature=T, symmetry_correction="anchor")

    # --- 2) NEQ project (analyze_neq_abfe) ---
    neq_proj = tmp_path / "neq_proj"
    (neq_proj / "complex").mkdir(parents=True)
    (neq_proj / "complex" / "complex_merged.pdb").write_text("\n".join(pdb_lines) + "\n")
    (neq_proj / "boresch_params.json").write_text(json.dumps(boresch))
    manifest_neq = {
        "protocol": "neq",
        "mode": "abfe",
        "sigma_lig": 24,
        "dg_sym_kcal": -1.88,
        "dg_restr_on_bulk_kcal": 7.0,
        "config": {"ligand_sdf": str(benz_sdf)},
    }
    (neq_proj / "run_manifest.json").write_text(json.dumps(manifest_neq))
    for leg, w_val in (("water", 2.0), ("complex", 10.0)):
        for direction, sign in (("forward", 1.0), ("reverse", -1.0)):
            wdir = neq_proj / leg / direction / "298.15" / "1"
            wdir.mkdir(parents=True)
            for sw in range(1, 6):
                val = sign * w_val + 0.05 * (sw - 3)
                (wdir / f"switch_{sw}.work").write_text(
                    f"# Q_NEQ_ABFE_WORK_V1\n# direction {direction}\n"
                    f"100 1.0 1.0 0.0 0.0 {val:.6f} {val:.6f}\n"
                    f"# FINAL_WORK {val:.6f}\n"
                )

    neq_off = analyze_neq_abfe(neq_proj, temperature=T, n_boot=20, symmetry_correction="off")
    assert neq_off["sigma_method"] == "off"
    assert neq_off["dg_sym_kcal"] == pytest.approx(0.0, abs=1e-12)

    neq_anchor = analyze_neq_abfe(neq_proj, temperature=T, n_boot=20, symmetry_correction="anchor")
    assert neq_anchor["sigma_method"] == "anchor"
    assert neq_anchor["ligand_sigma"] == 12
    assert neq_anchor["dg_sym_kcal"] == pytest.approx(-KB_KCAL * T * math.log(12.0), abs=1e-9)
    assert neq_anchor["dG_bind_kcal"] == pytest.approx(neq_off["dG_bind_kcal"] + neq_anchor["dg_sym_kcal"], abs=1e-9)

