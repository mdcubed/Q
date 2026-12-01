"""Tests for read-only setup provenance parser and extended qfep_project.json manifests (v3.1 §2.3)."""

import json
from pathlib import Path

from QligFEP.gui.services.provenance import (
    has_existing_run_or_manifest,
    load_setup_provenance,
)
from QligFEP.gui.services.qligfep_service import export_qligfep_bundle
from QligFEP.gui.services.qresfep_service import (
    export_or_run_qresfep_setup,
    validate_qresfep_setup_plan,
)
from QligFEP.project import save_project_manifest


DEMO_ROOT = Path(__file__).resolve().parents[3] / "gui_demo_data"


def _snapshot_tree(root: Path):
    return sorted(
        (str(p.relative_to(root)), p.stat().st_mtime_ns, p.is_file())
        for p in root.rglob("*")
    )


def test_provenance_qligfep_windowed_tyk2_readonly_and_exact_counts():
    ds = DEMO_ROOT / "01_qligfep_windowed_tyk2"
    had_cache_before = (ds / ".qfep_gui_cache").exists()
    before = _snapshot_tree(ds)
    assert has_existing_run_or_manifest(ds, "qligfep") is True
    prov = load_setup_provenance(ds, "qligfep")
    after = _snapshot_tree(ds)
    assert before == after
    assert (ds / ".qfep_gui_cache").exists() == had_cache_before

    meta = prov["_meta"]
    assert meta["is_as_run"] is True
    assert len(meta["ligands"]) == 6
    assert len(meta["edges"]) == 7
    assert prov["n_ligands"]["value"] == 6
    assert prov["n_edges"]["value"] == 7
    assert prov["protocol"]["value"] == "eq"
    assert prov["temperature"]["value"] == "298"
    assert prov["replicates"]["value"] == 3
    assert prov["windows"]["value"] == 101
    assert prov["timestep"]["value"] == "2fs"
    assert prov["sphere_radius"]["value"] == 25.0
    assert prov["cluster"]["value"] == "ILF"
    assert prov["cluster"]["source"] == "inferred"
    assert "runILF.sh" in prov["cluster"]["origin"]
    # Demo has no .prm or manifest force field -> explicit Unknown, NEVER OPLS2015 default
    assert prov["force_field"]["source"] == "unknown"
    assert prov["force_field"]["value"] is None


def test_provenance_qligfep_5ht2a_and_neq_tyk2():
    ds_5ht = DEMO_ROOT / "02_qligfep_windowed_5ht2a_2cb_2ch"
    p_5ht = load_setup_provenance(ds_5ht, "qligfep")
    assert p_5ht["n_ligands"]["value"] == 2
    assert p_5ht["n_edges"]["value"] == 1
    assert p_5ht["temperature"]["value"] == "298"
    assert p_5ht["replicates"]["value"] == 10
    assert p_5ht["windows"]["value"] == 101
    assert p_5ht["cluster"]["value"] == "ILF"

    ds_neq = DEMO_ROOT / "03_qligfep_neq_tyk2"
    p_neq = load_setup_provenance(ds_neq, "qligfep")
    assert p_neq["n_ligands"]["value"] == 6
    assert p_neq["n_edges"]["value"] == 7
    assert p_neq["protocol"]["value"] == "neq"
    assert p_neq["force_field"]["value"] == "AMBER14sb"
    assert "fep_config.json" in p_neq["force_field"]["origin"]
    assert p_neq["cluster"]["value"] == "ILF"
    assert p_neq["temperature"]["value"] == "298"
    assert p_neq["_meta"]["qfep_version"]
    assert len(p_neq["_meta"]["cli_commands"]) >= 1


def test_provenance_qresfep_t4l_recovers_pdb_mutations_and_mixed_replicates():
    ds = DEMO_ROOT / "04_qresfep_t4l"
    before = _snapshot_tree(ds)
    assert has_existing_run_or_manifest(ds, "qresfep") is True
    prov = load_setup_provenance(ds, "qresfep")
    assert _snapshot_tree(ds) == before

    assert prov["structure"]["value"] == "2LZM_prep.pdb"
    assert prov["experimental_csv"]["value"] == "experimental.csv"
    assert prov["n_mutations"]["value"] == 5
    assert sorted(prov["mutations"]["value"]) == [
        "ASN55GLY",
        "GLN105GLY",
        "LEU39ALA",
        "PHE153LEU",
        "SER44ALA",
    ]
    assert prov["temperature"]["value"] == "298"
    assert prov["windows"]["value"] == 25
    assert prov["timestep"]["value"] == "2fs"
    assert prov["sphere_radius"]["value"] == 25.0
    assert prov["cluster"]["value"] == "ILF"
    assert prov["replicates"]["mixed"] is True
    assert set(prov["replicates"]["values"]) == {5, 7}


def test_provenance_qabfe_batch_and_neq_demoes():
    ds_batch = DEMO_ROOT / "05_qabfe_eq_batch"
    before = _snapshot_tree(ds_batch)
    prov_b = load_setup_provenance(ds_batch, "qabfe_batch")
    assert _snapshot_tree(ds_batch) == before
    assert prov_b["force_field"]["value"] == "AMBER14sb"
    assert prov_b["force_field"]["source"] == "recorded"
    assert prov_b["temperature"]["value"] == 298.15
    assert prov_b["sphere_radius"]["mixed"] is True
    assert set(prov_b["sphere_radius"]["values"]) == {22.0, 25.0}
    assert prov_b["mode"]["mixed"] is True
    assert set(prov_b["mode"]["values"]) == {"abfe", "hydration"}

    prov_single = load_setup_provenance(ds_batch / "t4l_benzene_eq", "qabfe")
    assert prov_single["mode"]["value"] == "abfe"
    assert prov_single["mode"]["source"] == "recorded"
    assert prov_single["sphere_radius"]["value"] == 25.0
    assert prov_single["cluster"]["value"] == "ILF"

    prov_neq = load_setup_provenance(DEMO_ROOT / "06_qabfe_neq", "qabfe_batch")
    assert prov_neq["protocol"]["value"] == "neq"
    assert prov_neq["protocol"]["source"] == "recorded"
    assert prov_neq["replicates"]["value"] == 2


def test_manifest_extension_roundtrip_all_three_workflows(tmp_path: Path):
    # 1. QligFEP extended manifest
    qlig_dir = tmp_path / "qlig_proj"
    net = {"nodes": [{"id": "ligA"}, {"id": "ligB"}], "edges": [{"from": "ligA", "to": "ligB"}]}
    out_q = export_qligfep_bundle(
        qlig_dir,
        net,
        {
            "force_field": "OPLS2015",
            "protocol": "eq",
            "replicates": 4,
            "windows": 15,
            "temperature": 310.0,
            "sampling": "sigmoidal",
            "cluster": "ILF_SERIAL",
            "hmr_mass": 2.5,
            "fast_nonbond": True,
            "compact_outputs": True,
            "receptor_pdb": "prot.pdb",
        },
        dry_run=True,
    )
    m_q = json.loads(Path(out_q["qfep_project_json"]).read_text(encoding="utf-8"))
    assert m_q["qfep_version"]
    assert m_q["cli_commands"]
    assert m_q["setup_params"]["temperature"] == 310.0
    assert m_q["setup_params"]["hmr_mass"] == 2.5
    p_q = load_setup_provenance(qlig_dir, "qligfep")
    assert p_q["force_field"]["source"] == "recorded"
    assert p_q["force_field"]["value"] == "OPLS2015"
    assert p_q["temperature"]["source"] == "recorded"
    assert p_q["temperature"]["value"] == 310.0
    assert p_q["replicates"]["value"] == 4
    assert p_q["windows"]["value"] == 15

    # 2. QresFEP extended manifest
    pdb = tmp_path / "t4l.pdb"
    pdb.write_text(
        "ATOM      1  CA  LEU A  39      10.000  10.000  10.000  1.00  0.00           C\nEND\n",
        encoding="utf-8",
    )
    qres_dir = tmp_path / "qres_proj"
    plan = validate_qresfep_setup_plan(
        structure_path=str(pdb),
        mutations="LEU39ALA",
        chain="A",
        force_field="AMBER14sb",
        cluster="ILF_SERIAL",
        windows=19,
        replicates=6,
        temperature="305",
        hmr_mass=2.5,
        timestep="3fs",
        workdir=str(qres_dir),
    )
    export_or_run_qresfep_setup(plan, action="export")
    m_r = json.loads((qres_dir / "qfep_project.json").read_text(encoding="utf-8"))
    assert m_r["qfep_version"]
    assert m_r["setup_params"]["windows"] == 19
    assert m_r["setup_params"]["hmr_mass"] == 2.5
    p_r = load_setup_provenance(qres_dir, "qresfep")
    assert p_r["force_field"]["source"] == "recorded"
    assert p_r["force_field"]["value"] == "AMBER14sb"
    assert p_r["windows"]["value"] == 19
    assert p_r["replicates"]["value"] == 6
    assert p_r["temperature"]["value"] == "305"

    # 3. Q-ABFE recorded manifest round-trip
    qabfe_dir = tmp_path / "qabfe_proj"
    save_project_manifest(
        qabfe_dir,
        {
            "workflow": "qabfe",
            "protocol": "eq",
            "qfep_version": "2.1.0",
            "cli_command": "qabfe --mode abfe --protocol eq --forcefield OPLS2015",
            "setup_params": {
                "mode": "abfe",
                "protocol": "eq",
                "forcefield": "OPLS2015",
                "cluster": "ILF_SERIAL",
                "replicates": 7,
                "temperature": 298.15,
                "sphere_radius": 24.0,
            },
        },
    )
    p_a = load_setup_provenance(qabfe_dir, "qabfe")
    assert p_a["force_field"]["source"] == "recorded"
    assert p_a["force_field"]["value"] == "OPLS2015"
    assert p_a["replicates"]["value"] == 7
    assert p_a["sphere_radius"]["value"] == 24.0
    assert p_a["_meta"]["cli_commands"] == ["qabfe --mode abfe --protocol eq --forcefield OPLS2015"]
    assert p_a["_meta"]["cli_reconstructed"] is False
