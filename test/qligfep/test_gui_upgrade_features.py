"""Focused tests for Q-FEP GUI upgrade features (depictions, discovery, browser, progress, logos)."""

from pathlib import Path
import time

import pytest

from QligFEP.gui import QFEP_LOGO_VARIANTS, load_qfep_logo_svg, qfep_logo_data_uri
from QligFEP.gui.components.dir_browser import (
    build_dir_browser_modal,
    get_quick_bookmarks,
    list_directory_entries,
)
from QligFEP.gui.components.graph_view import (
    build_cytoscape_elements,
    build_network_fallback_figure,
)
from QligFEP.gui.jobs import JobRecord, JobRunner, JobStatus, format_eta
from QligFEP.gui.services.qabfe_service import load_qabfe_batch, load_qabfe_run
from QligFEP.gui.services.qligfep_service import _extract_sdf_smiles, load_qligfep_project
from QligFEP.gui.services.qresfep_service import load_qresfep_project
from QligFEP.project import discover_project


REPO_ROOT = Path(__file__).resolve().parents[2]
TUTORIAL_MEMBRANE_PRECOMP = REPO_ROOT / "tutorials" / "membrane" / "qligfep" / "precomputed"


def test_tutorial_dict_nodes_sdf_smiles_and_image_rendering(tmp_path):
    """dict nodes + _extract_sdf_smiles depict 2cb/2ch SVGs onto Cytoscape & Plotly fallback."""
    assert TUTORIAL_MEMBRANE_PRECOMP.is_dir()

    events = []
    payload = load_qligfep_project(
        TUTORIAL_MEMBRANE_PRECOMP,
        use_cache=False,
        progress_cb=lambda done, total, label: events.append((done, total, label)),
    )
    assert payload["discovery"]["workflow"] == "qligfep"
    assert payload["discovery"]["protocol"] == "eq"
    assert events and events[-1][0] == events[-1][1]

    by_node = {n["node_id"]: n for n in payload["nodes"]}
    assert "2cb" in by_node and "2ch" in by_node
    for nid in ("2cb", "2ch"):
        assert by_node[nid]["depiction_uri"].startswith("data:image/svg+xml;base64,")

    elements = build_cytoscape_elements(payload)
    node_elems = {e["data"]["id"]: e for e in elements if "source" not in e["data"]}
    for nid in ("2cb", "2ch"):
        assert "has-image" in node_elems[nid]["classes"].split()
        assert node_elems[nid]["data"]["depiction_uri"].startswith("data:image/svg+xml;base64,")

    fig = build_network_fallback_figure(payload)
    assert len(fig.layout.images) == len(by_node)
    assert not (TUTORIAL_MEMBRANE_PRECOMP / ".qfep_gui_cache").exists()
    assert not (TUTORIAL_MEMBRANE_PRECOMP / "4_fep" / ".qfep_gui_cache").exists()

    # Also verify _extract_sdf_smiles fallback from 3_ligands/*.sdf
    from rdkit import Chem

    proj = tmp_path / "sdf_fallback"
    (proj / "3_ligands").mkdir(parents=True)
    fep_root = proj / "4_fep"
    fep_root.mkdir(parents=True)
    m = Chem.MolFromSmiles("c1ccccc1")
    m.SetProp("_Name", "ligX")
    w = Chem.SDWriter(str(proj / "3_ligands" / "ligX.sdf"))
    w.write(m)
    w.close()
    extracted = _extract_sdf_smiles(fep_root, needed_nodes=["ligX"])
    assert "ligX" in extracted and extracted["ligX"]["smiles"] == "c1ccccc1"


def test_discover_project_auto_descent_and_neq_classification(tmp_path):
    """discover_project descends into 4_fep/, legs/, qabfe_batch, and separates NEQ from Eq."""
    # 1. QligFEP auto-descent to 4_fep/ with direct <T>/<rep>/neq_*.log (NEQ vs Eq)
    qlig_neq = tmp_path / "tyk2_neq_proj"
    rep_dir = qlig_neq / "4_fep" / "1.water" / "FEP_ejm31_ejm42" / "298" / "1"
    rep_dir.mkdir(parents=True)
    (rep_dir / "neq_001.log").write_text("SWITCH WORK 0.0\n", encoding="utf-8")
    disc_neq = discover_project(qlig_neq)
    assert disc_neq["workflow"] == "qligfep"
    assert disc_neq["protocol"] == "neq"
    assert Path(disc_neq["resolved_root"]) == (qlig_neq / "4_fep").resolve() or Path(disc_neq["resolved_root"]) == (qlig_neq / "4_fep")

    # Eq runILF.sh (must NOT trigger NEQ)
    qlig_eq = tmp_path / "eq_proj"
    eq_in = qlig_eq / "4_fep" / "1.water" / "FEP_a_b" / "inputfiles"
    eq_in.mkdir(parents=True)
    (eq_in / "runILF.sh").write_text("#!/bin/bash\n", encoding="utf-8")
    disc_eq = discover_project(qlig_eq)
    assert disc_eq["workflow"] == "qligfep"
    assert disc_eq["protocol"] == "eq"

    # 2. QresFEP auto-descent to legs/
    qres = tmp_path / "resfep_proj"
    (qres / "legs" / "protein" / "FEP_SER242ALA").mkdir(parents=True)
    (qres / "legs" / "tripeptide" / "FEP_SER242ALA").mkdir(parents=True)
    disc_res = discover_project(qres)
    assert disc_res["workflow"] == "qresfep"
    assert Path(disc_res["resolved_root"]) == qres / "legs"

    # 3. QABFE batch auto-detection (>= 2 child QABFE targets)
    batch = tmp_path / "abfe_batch"
    for lig in ("ligA", "ligB"):
        t = batch / lig
        (t / "water" / "1.elec").mkdir(parents=True)
        (t / "complex" / "1.restr").mkdir(parents=True)
    disc_batch = discover_project(batch)
    assert disc_batch["workflow"] == "qabfe_batch"
    assert len(disc_batch["targets"]) == 2


def test_dir_browser_listing_bookmarks_and_modal(tmp_path):
    """list_directory_entries, get_quick_bookmarks, and build_dir_browser_modal behave cleanly."""
    (tmp_path / "alpha_qlig").joinpath("1.water").mkdir(parents=True)
    (tmp_path / "alpha_qlig").joinpath("2.protein").mkdir(parents=True)
    (tmp_path / "beta_qres").joinpath("protein").mkdir(parents=True)
    (tmp_path / "beta_qres").joinpath("tripeptide").mkdir(parents=True)
    (tmp_path / ".hidden_dir").mkdir()

    res = list_directory_entries(tmp_path)
    assert res["error"] == ""
    names = [e["name"] for e in res["entries"]]
    assert names == ["alpha_qlig", "beta_qres"]
    by_name = {e["name"]: e for e in res["entries"]}
    assert by_name["alpha_qlig"]["workflow"] == "qligfep"
    assert by_name["beta_qres"]["workflow"] == "qresfep"
    assert len(res["breadcrumbs"]) >= 1

    filtered = list_directory_entries(tmp_path, filter_text="alpha")
    assert [e["name"] for e in filtered["entries"]] == ["alpha_qlig"]

    bookmarks = get_quick_bookmarks(start_dir=REPO_ROOT)
    bm_labels = {b["label"] for b in bookmarks}
    assert "Home" in bm_labels
    assert "Tutorials" in bm_labels

    modal = build_dir_browser_modal(is_open=True, current_path=str(tmp_path), theme="light")
    assert modal.id == "md3-dir-modal"


def test_job_runner_progress_eta_and_service_progress_callbacks(tmp_path):
    """JobRunner.update_progress, JobRecord.to_dict, and loader progress_cb callbacks work end to end."""
    assert format_eta(None) == "—"
    assert format_eta(45) == "45s"
    assert format_eta(125) == "2m 05s"

    rec = JobRecord(job_id="abc", name="load", kind="callable", command="fn", started_at=time.time() - 5.0)
    d0 = rec.to_dict()
    for key in ("progress_pct", "step_label", "completed_items", "total_items", "eta_s", "eta_formatted", "elapsed_s"):
        assert key in d0

    import threading

    runner = JobRunner(max_workers=1)
    try:
        release = threading.Event()
        entered = threading.Event()

        def _work():
            entered.set()
            release.wait(timeout=5.0)
            return 42

        jid = runner.submit_callable("progress-test", _work)
        assert entered.wait(timeout=5.0)
        time.sleep(0.02)
        runner.update_progress(jid, 3, 6, "Halfway")
        snap = runner.get_job(jid)
        assert snap is not None
        snap_dict = snap.to_dict()
        assert snap_dict["status"] == JobStatus.RUNNING
        assert snap_dict["progress_pct"] == pytest.approx(50.0)
        assert snap_dict["step_label"] == "Halfway"
        assert snap_dict["completed_items"] == 3
        assert snap_dict["total_items"] == 6
        assert snap_dict["eta_s"] is not None and snap_dict["eta_s"] >= 0.0
        assert snap_dict["eta_formatted"] != "—"
        release.set()
        done = runner.wait(jid, timeout=5.0)
        assert done.status == JobStatus.COMPLETED
        assert done.progress_pct == pytest.approx(100.0)
    finally:
        runner.shutdown(wait=True)

    # progress_cb on QresFEP & QABFE single/batch loaders
    qres_dir = tmp_path / "qres_p"
    (qres_dir / "protein").mkdir(parents=True)
    (qres_dir / "tripeptide").mkdir(parents=True)
    qres_events = []
    load_qresfep_project(qres_dir, use_cache=False, progress_cb=lambda d, t, l: qres_events.append((d, t, l)))
    assert qres_events

    abfe_dir = tmp_path / "abfe_batch_p"
    for lig in ("lig1", "lig2"):
        (abfe_dir / lig / "water" / "1.elec").mkdir(parents=True)
        (abfe_dir / lig / "complex" / "1.restr").mkdir(parents=True)
    single_events = []
    load_qabfe_run(abfe_dir / "lig1", cache=False, progress_cb=lambda d, t, l: single_events.append((d, t, l)))
    assert single_events and single_events[-1][0] == single_events[-1][1]

    batch_events = []
    load_qabfe_batch(abfe_dir, cache=False, progress_cb=lambda d, t, l: batch_events.append((d, t, l)))
    assert batch_events and batch_events[-1][0] == batch_events[-1][1]


def test_qfep_overlap_logo_assets_and_app_theme_switching():
    """All 8 qfep-overlap-*.svg assets load and app.py updates md3-qfep-logo on light/dark toggle."""
    assert len(QFEP_LOGO_VARIANTS) == 8
    for variant in QFEP_LOGO_VARIANTS:
        svg = load_qfep_logo_svg(variant)
        assert "<svg" in svg
        assert qfep_logo_data_uri(variant).startswith("data:image/svg+xml;base64,")

    from QligFEP.gui import tool_logo_data_uri
    from QligFEP.gui.app import create_app

    # Light theme uses the transparent-background lockup (zero gold, no cream rect)
    assert qfep_logo_data_uri("lockup-blue") == tool_logo_data_uri("qfep", "lockup", "light")
    assert qfep_logo_data_uri("lockup-dark") == tool_logo_data_uri("qfep", "lockup", "dark")

    app = create_app(theme="light")
    layout_json = app.server.test_client().get("/_dash-layout").data.decode("utf-8")
    assert '"lockup-blue"' not in layout_json and qfep_logo_data_uri("lockup-blue") in layout_json.replace("\\u002f", "/").replace("\\/", "/")

    # Find registered _sync_qfep_logo callback by output id
    sync_cb = app.callback_map["md3-qfep-logo.src"]["callback"].__wrapped__
    assert sync_cb("light") == qfep_logo_data_uri("lockup-blue")
    assert sync_cb("dark") == qfep_logo_data_uri("lockup-dark")


def test_qligfep_setup_plan_compact_outputs_and_scratch_dir(tmp_path):
    """build_qligfep_setup_plan & export_qligfep_bundle propagate compact_outputs and scratch_dir."""
    from QligFEP.gui.services.qligfep_service import (
        build_qligfep_setup_plan,
        export_qligfep_bundle,
    )
    import json

    net = {"nodes": [{"name": "A"}, {"name": "B"}], "edges": [{"from": "A", "to": "B"}]}
    plan_default = build_qligfep_setup_plan(tmp_path / "p0", net, cluster="SNELLIUS")
    assert plan_default["compact_outputs"] is None
    assert plan_default["scratch_dir"] is None
    assert "--compact-outputs" not in plan_default["cli_commands"][0]
    assert "--no-compact-outputs" not in plan_default["cli_commands"][0]
    assert "--scratch-dir" not in plan_default["cli_commands"][0]

    plan_compact = build_qligfep_setup_plan(
        tmp_path / "p1",
        net,
        cluster="SNELLIUS",
        protocol="neq",
        compact_outputs=True,
        scratch_dir="/tmp/nvme space",
    )
    assert plan_compact["compact_outputs"] is True
    assert plan_compact["scratch_dir"] == "/tmp/nvme space"
    cmd_neq = plan_compact["cli_commands"][0]
    assert "--compact-outputs" in cmd_neq
    assert "--scratch-dir" in cmd_neq and "'/tmp/nvme space'" in cmd_neq

    plan_raw = build_qligfep_setup_plan(
        tmp_path / "p2",
        net,
        cluster="ILF_SERIAL",
        compact_outputs=False,
        scratch_dir="off",
    )
    assert plan_raw["compact_outputs"] is False
    assert plan_raw["scratch_dir"] == "off"
    assert "--no-compact-outputs" in plan_raw["cli_commands"][0]
    assert "--scratch-dir off" in plan_raw["cli_commands"][0]

    out = export_qligfep_bundle(
        tmp_path / "bundle",
        net,
        {"cluster": "SNELLIUS", "compact_outputs": True, "scratch_dir": "/scratch"},
        dry_run=True,
    )
    manifest = json.loads(Path(out["qfep_project_json"]).read_text(encoding="utf-8"))
    assert manifest["setup_plan"]["compact_outputs"] is True
    assert manifest["setup_plan"]["scratch_dir"] == "/scratch"


def test_qresfep_setup_plan_and_export_compact_outputs_and_scratch_dir(tmp_path):
    """validate_qresfep_setup_plan & export_or_run_qresfep_setup handle compact_outputs and scratch_dir."""
    import json
    from QligFEP.gui.services.qresfep_service import (
        export_or_run_qresfep_setup,
        validate_qresfep_setup_plan,
    )

    pdb_path = tmp_path / "mini.pdb"
    pdb_path.write_text(
        "ATOM      1  CA  LEU A  39       0.000   0.000   0.000  1.00  0.00           C\n"
        "ATOM      2  CB  LEU A  39       1.500   0.000   0.000  1.00  0.00           C\n"
        "END\n",
        encoding="utf-8",
    )

    plan_on = validate_qresfep_setup_plan(
        structure_path=pdb_path,
        mutations="LEU39ALA",
        cluster="SNELLIUS",
        workdir=tmp_path / "res_on",
        compact_outputs=True,
        scratch_dir="/tmp/nvme",
    )
    assert plan_on["ok"] is True
    assert plan_on["compact_outputs"] is True
    assert plan_on["scratch_dir"] == "/tmp/nvme"
    assert "--compact-outputs" in plan_on["cli_command"]
    assert "--scratch-dir /tmp/nvme" in plan_on["cli_command"]
    assert "--compact-outputs" in plan_on["series_kwargs"]["qresfep_options"]
    assert ["--scratch-dir", "/tmp/nvme"] == plan_on["series_kwargs"]["qresfep_options"][-2:]

    bundle = export_or_run_qresfep_setup(plan_on, action="export")
    setup_txt = Path(bundle["setup_script"]).read_text(encoding="utf-8")
    assert "--compact-outputs" in setup_txt
    assert "--scratch-dir /tmp/nvme" in setup_txt
    manifest = json.loads(Path(bundle["manifest_path"]).read_text(encoding="utf-8"))
    assert manifest["compact_outputs"] is True
    assert manifest["scratch_dir"] == "/tmp/nvme"

    plan_off = validate_qresfep_setup_plan(
        structure_path=pdb_path,
        mutations="LEU39ALA",
        cluster="ILF_SERIAL",
        workdir=tmp_path / "res_off",
        compact_outputs=False,
        scratch_dir="off",
    )
    assert plan_off["compact_outputs"] is False
    assert "--no-compact-outputs" in plan_off["cli_command"]
    assert "--scratch-dir off" in plan_off["cli_command"]


def test_qabfe_config_compact_outputs_and_scratch_dir(tmp_path):
    """build_qabfe_config preserves compact_outputs and scratch_dir for Eq and NEQ."""
    from rdkit import Chem
    from rdkit.Chem import AllChem
    from QligFEP.gui.services.qabfe_service import build_qabfe_config

    lig_sdf = tmp_path / "benz.sdf"
    mol = Chem.AddHs(Chem.MolFromSmiles("c1ccccc1"))
    AllChem.EmbedMolecule(mol, AllChem.ETKDGv3())
    mol.SetProp("_Name", "BNZ")
    writer = Chem.SDWriter(str(lig_sdf))
    writer.write(mol)
    writer.close()

    cfg_eq, extra_eq = build_qabfe_config(
        {
            "protocol": "eq",
            "mode": "hydration",
            "ligand_path": str(lig_sdf),
            "cluster": "SNELLIUS",
            "timestep": "3fs",
            "hmr_mass": 2.5,
            "compact_outputs": False,
            "scratch_dir": "/tmp/qabfe_scratch",
            "out_dir": str(tmp_path / "eq_cfg"),
        }
    )
    assert cfg_eq.compact_outputs is False
    assert cfg_eq.scratch_dir == "/tmp/qabfe_scratch"
    assert extra_eq["compact_outputs"] is False
    assert extra_eq["scratch_dir"] == "/tmp/qabfe_scratch"

    cfg_neq, extra_neq = build_qabfe_config(
        {
            "protocol": "neq",
            "mode": "hydration",
            "ligand_path": str(lig_sdf),
            "cluster": "ILF_SERIAL",
            "timestep": "3fs",
            "hmr_mass": 2.5,
            "compact_outputs": True,
            "scratch_dir": "/scratch",
            "out_dir": str(tmp_path / "neq_cfg"),
        }
    )
    assert cfg_neq.compact_outputs is True
    assert cfg_neq.scratch_dir == "/scratch"
    assert extra_neq["compact_outputs"] is True
    assert extra_neq["scratch_dir"] == "/scratch"


def test_cluster_tab_and_app_persist_scratch_and_compact_fields(tmp_path, monkeypatch):
    """Cluster Profiles tab and _handle_cluster_profile load and save SCRATCH_DIR, COMPACT_OUTPUTS, ARCHIVE_LOGS."""
    import dash
    from QligFEP.gui.app import create_app
    from QligFEP.gui.tabs.cluster_tab import (
        PROFILE_FIELDS,
        build_cluster_tab,
        load_user_profiles,
    )

    for key in ("SCRATCH_DIR", "ARCHIVE_LOGS", "COMPACT_OUTPUTS"):
        assert key in PROFILE_FIELDS

    clusters_json = tmp_path / "clusters.json"
    tab = build_cluster_tab(theme="light", selected_profile="ILF_SERIAL", user_path=clusters_json)
    rendered = repr(tab)
    assert "md3-cluster-scratch-dir" in rendered
    assert "md3-cluster-compact-outputs" in rendered

    fake_ctx = type("Ctx", (), {"triggered": []})()
    monkeypatch.setattr(dash, "callback_context", fake_ctx)
    app = create_app(theme="light", user_clusters_path=clusters_json)
    cb_key = next(k for k in app.callback_map if "md3-cluster-save-status.children" in k)
    cluster_cb = app.callback_map[cb_key]["callback"].__wrapped__

    # Load built-in ILF_SERIAL defaults
    fake_ctx.triggered = [{"prop_id": "md3-cluster-select.value"}]
    loaded = cluster_cb("ILF_SERIAL", 0, "", "", "", "", "", "")
    assert loaded[6] == "/scratch"
    assert set(loaded[7]) == {"compact_outputs", "archive_logs"}

    # Save custom profile enabling scratch + compact_outputs
    fake_ctx.triggered = [{"prop_id": "md3-cluster-save-btn.n_clicks"}]
    saved = cluster_cb(
        "SNELLIUS",
        1,
        "SNELLIUS_SCRATCH",
        "1",
        "8",
        "acct",
        "0-04:00:00",
        "module purge",
        "/scratch-local",
        ["compact_outputs", "archive_logs"],
    )
    assert saved[6] == "/scratch-local"
    assert set(saved[7]) == {"compact_outputs", "archive_logs"}

    persisted = load_user_profiles(clusters_json)
    assert persisted["SNELLIUS_SCRATCH"]["SCRATCH_DIR"] == "/scratch-local"
    assert persisted["SNELLIUS_SCRATCH"]["COMPACT_OUTPUTS"] is True
    assert persisted["SNELLIUS_SCRATCH"]["ARCHIVE_LOGS"] is True
