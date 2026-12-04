"""Unit & callback tests for the shared v3 Setup stepper and QligFEP Setup (§3.6)."""

import json
from pathlib import Path

import pytest

from QligFEP.gui.components import setup_layout as sl_mod
from QligFEP.gui.jobs import JobRunner
from QligFEP.gui.services.qligfep_service import (
    build_perturbation_network,
    export_qligfep_bundle,
)
from QligFEP.gui.tabs import qligfep_tab as qtab

try:
    from rdkit import Chem  # noqa: F401

    HAS_RDKIT = True
except ImportError:
    HAS_RDKIT = False

needs_rdkit = pytest.mark.skipif(not HAS_RDKIT, reason="RDKit required for SMILES/MCS tests")

LIGANDS = [
    {"name": "tol", "smiles": "Cc1ccccc1"},
    {"name": "pho", "smiles": "Oc1ccccc1"},
    {"name": "chl", "smiles": "Clc1ccccc1"},
    {"name": "anl", "smiles": "Nc1ccccc1"},
]


def _closure_dash_mods(fn):
    for cell in fn.__closure__ or ():
        contents = cell.cell_contents
        if isinstance(contents, dict) and "callback_context" in contents:
            return contents
    raise AssertionError("dash_mods closure not found")


def _iter_components(node):
    if node is None or isinstance(node, (str, bytes, int, float, bool)):
        return
    if isinstance(node, (list, tuple)):
        for item in node:
            yield from _iter_components(item)
        return
    yield node
    children = getattr(node, "children", None)
    if children is not None:
        yield from _iter_components(children)


def _assert_no_nested_cards(node, label, ancestor_is_card=False):
    if node is None or isinstance(node, (str, bytes, int, float, bool)):
        return
    if isinstance(node, (list, tuple)):
        for item in node:
            _assert_no_nested_cards(item, label, ancestor_is_card=ancestor_is_card)
        return
    cls_tokens = set(str(getattr(node, "className", "") or "").split())
    is_card = "md3-card" in cls_tokens
    if is_card and ancestor_is_card:
        raise AssertionError("Nested .md3-card found inside " + label)
    children = getattr(node, "children", None)
    if children is not None:
        _assert_no_nested_cards(children, label, ancestor_is_card=(ancestor_is_card or is_card))


def _find_by_id(tree, target_id):
    for comp in _iter_components(tree):
        if getattr(comp, "id", None) == target_id:
            return comp
    return None


def test_setup_layout_builders_contracts():
    from QligFEP.gui import get_dash_modules

    html = get_dash_modules()["html"]
    ph = sl_mod.build_viewer_placeholder("Load a protein to preview the sphere", comp_id="demo-ph")
    assert "md3-viewer-placeholder" in (ph.className or "")
    assert "Load a protein to preview the sphere" in repr(ph)

    step_open = sl_mod.build_setup_step(
        "s1", 1, "Ligands", "4 ligands", [html.P("body")], open_=True, completed=False, summary_id="s1-sum"
    )
    assert getattr(step_open, "open", None) is True
    assert "md3-setup-step" in (step_open.className or "")
    assert "\u2460" in repr(step_open)

    step_done = sl_mod.build_setup_step("s2", 2, "Map", "5 edges", [html.P("m")], open_=False, completed=True)
    assert getattr(step_done, "open", None) is None
    assert "\u2713" in repr(step_done)
    assert "is-done" in repr(step_done)

    grp = sl_mod.build_folded_group("Performance & storage", [html.P("hmr")], group_id="perf-g")
    assert getattr(grp, "open", None) is None
    assert "md3-folded-group" in (grp.className or "")

    card_local = sl_mod.build_review_write_card(
        "demo",
        subtitle="QligFEP \u00b7 Equilibrium",
        summary_rows=[("Edges", "5")],
        issues=[{"message": "Load protein", "target_id": "s1"}],
        cli_command="qligfep -l1 A -l2 B",
        env={"can_submit_now": False, "label": "Offline"},
        files_written=["mapping.json", "submit_all.sh"],
        bundle_dir="/tmp/demo_run",
    )
    r_local = repr(card_local)
    assert "Write Bundle" in r_local
    assert "Submit to Slurm" not in r_local
    assert 'href="#s1"' in r_local or "'#s1'" in r_local
    assert "Submit commands" in r_local
    assert "mapping.json" in r_local

    card_hpc = sl_mod.build_review_write_card(
        "demo",
        subtitle="QligFEP \u00b7 Equilibrium",
        env={"can_submit_now": True, "label": "Slurm"},
        submit_id="demo-submit-btn",
    )
    assert "Submit to Slurm" in repr(card_hpc)

    shell = sl_mod.build_setup_shell([step_open, step_done], card_local, shell_id="demo-shell")
    assert "md3-setup-shell" in (shell.className or "")


def test_qligfep_setup_uses_stepper_and_complies_with_rules():
    tree = qtab.build_qligfep_tab(theme="light", mode="setup")
    _assert_no_nested_cards(tree, "QligFEP Setup")

    # Step 1 open by default with placeholder until protein loads
    s1 = _find_by_id(tree, "qlig-step-inputs")
    s2 = _find_by_id(tree, "qlig-step-map")
    s3 = _find_by_id(tree, "qlig-step-sim")
    s4 = _find_by_id(tree, "qlig-step-cluster")
    assert s1 is not None and getattr(s1, "open", None) is True
    assert s2 is not None and getattr(s2, "open", None) is None
    assert s3 is not None and getattr(s3, "open", None) is None
    assert s4 is not None and getattr(s4, "open", None) is None
    assert "Load a protein to preview the sphere" in repr(_find_by_id(tree, "qlig-setup-3d-wrap"))

    # Folded groups in Step 2 & Step 3
    for fid in ("qlig-edge-list-fold", "qlig-sim-perf-fold", "qlig-sim-adv-fold"):
        grp = _find_by_id(tree, fid)
        assert grp is not None and getattr(grp, "open", None) is None

    # On-map edit buttons start disabled until nodes/edge are selected
    for bid in ("qlig-add-edge-btn", "qlig-del-edge-btn", "qlig-suggest-int-btn"):
        btn = _find_by_id(tree, bid)
        assert btn is not None and getattr(btn, "disabled", False) is True

    # Full-width map >= 480px tall
    assert "480px" in repr(_find_by_id(tree, "qlig-setup-graph-container"))

    # Intermediate dialog present and hidden by default with Close data-md3-close="true"
    backdrop = _find_by_id(tree, "qlig-intermediate-modal-backdrop")
    assert backdrop is not None and (backdrop.style or {}).get("display") == "none"
    assert _find_by_id(tree, "qlig-intermediate-modal") is not None
    assert getattr(_find_by_id(tree, "qlig-int-modal-close-btn"), "data-md3-close", None) == "true"

    # Hints stay concise (<= 60 chars) in Simulation settings
    for _tid, _lbl, help_txt, _on in qtab.SIM_TOGGLES:
        assert len(help_txt) <= 60


@needs_rdkit
def test_setup_selection_intermediate_modal_and_3d_callbacks():
    dash = pytest.importorskip("dash")
    app = dash.Dash(__name__, suppress_callback_exceptions=True)
    qtab.register_qligfep_callbacks(app)
    net = build_perturbation_network(LIGANDS, cycle_closure=False)

    # 1. Two-node selection enables Add Edge; edge selection enables Remove & Suggest Intermediate
    sync_key = next(k for k in app.callback_map if "qlig-add-edge-btn.disabled" in k)
    sync_cb = app.callback_map[sync_key]["callback"].__wrapped__
    add_dis, del_dis, int_dis, hint = sync_cb({"nodes": ["tol", "anl"], "edge": None}, None, None, net)
    edge_exists = any({e["from"], e["to"]} == {"tol", "anl"} for e in net["edges"])
    assert add_dis is edge_exists and int_dis is False and "tol" in hint and "anl" in hint

    e0 = net["edges"][0]
    add_dis2, del_dis2, int_dis2, hint2 = sync_cb(
        {"nodes": [e0["from"], e0["to"]], "edge": {"from": e0["from"], "to": e0["to"]}},
        None,
        None,
        net,
    )
    assert add_dis2 is True and del_dis2 is False and int_dis2 is False and "Selected edge" in hint2

    # 2. Clicking Suggest Intermediate opens qlig-intermediate-modal with pair A/B populated
    modal_key = next(k for k in app.callback_map if "qlig-intermediate-modal-backdrop.style" in k)
    modal_cb = app.callback_map[modal_key]["callback"].__wrapped__
    mods = _closure_dash_mods(modal_cb)
    real_ctx = mods["callback_context"]
    ctx = type("Ctx", (), {"triggered": [{"prop_id": "qlig-suggest-int-btn.n_clicks", "value": 1}]})()
    mods["callback_context"] = ctx
    try:
        style, pair_a, pair_b, is_open = modal_cb(
            1, 0, 0, net, {"nodes": [e0["from"], e0["to"]], "edge": {"from": e0["from"], "to": e0["to"]}}, None, None, False
        )
        assert style == {"display": "flex"} and pair_a == e0["from"] and pair_b == e0["to"] and is_open is True

        # Network update closes the open modal cleanly (after Insert into Map)
        ctx.triggered = [{"prop_id": "qlig-setup-network-store.data", "value": net}]
        style_c, _pa, _pb, is_open_c = modal_cb(1, 0, 0, net, None, None, None, True)
        assert style_c == {"display": "none"} and is_open_c is False
    finally:
        mods["callback_context"] = real_ctx

    # 3. Auto-suggest callback computes intermediates when pair A & B arrive
    sug_key = next(k for k in app.callback_map if "qlig-int-candidates.children" in k)
    sug_cb = app.callback_map[sug_key]["callback"].__wrapped__
    cards, cands, info = sug_cb(0, e0["from"], e0["to"], net)
    assert isinstance(cands, list) and e0["from"] in info

    # 4. Loading receptor.pdb replaces 3D viewer placeholder
    v3d_key = next(k for k in app.callback_map if "qlig-setup-3d-wrap.children" in k)
    v3d_cb = app.callback_map[v3d_key]["callback"].__wrapped__
    empty_children, btn_hide = v3d_cb("", 25.0, "", 0)
    assert "Load a protein to preview the sphere" in repr(empty_children)
    assert btn_hide == {"display": "none"}

    pdb_children, _btn_style = v3d_cb("/tmp/receptor.pdb", 22.0, "1,2,3", 0)
    assert "Load a protein to preview the sphere" not in repr(pdb_children)


@needs_rdkit
def test_setup_write_bundle_byte_identical_and_logs_cli(tmp_path):
    dash = pytest.importorskip("dash")
    runner = JobRunner()
    app = dash.Dash(__name__, suppress_callback_exceptions=True)
    app.qfep_job_runner = runner
    qtab.register_qligfep_callbacks(app)

    net = build_perturbation_network(LIGANDS[:3], cycle_closure=True)
    dir_direct = tmp_path / "direct"
    dir_cb = tmp_path / "cb"

    params = {
        "force_field": "OPLS2015",
        "protocol": "eq",
        "replicates": 5,
        "windows": 11,
        "sampling": "sigmoidal",
        "cluster": "ILF_SERIAL",
        "scratch_dir": None,
        "sphere_radius": 25.0,
        "sphere_center": None,
        "temperature": 300.0,  # the Write-bundle callback's default; now reaches -T in every leg command
    }
    params.update(qtab.resolve_md_settings(hmr=["on"], fast_nonbond=["on"], compact=["on"], fire=[], production=[], timestep_override="auto"))
    export_qligfep_bundle(dir_direct, net, params, dry_run=True)

    wb_key = next(k for k in app.callback_map if "qlig-setup-status.children" in k)
    wb_cb = app.callback_map[wb_key]["callback"].__wrapped__
    mods = _closure_dash_mods(wb_cb)
    real_ctx = mods["callback_context"]
    mods["callback_context"] = type("Ctx", (), {"triggered": [{"prop_id": "qlig-write-bundle-btn.n_clicks", "value": 1}]})()
    try:
        status, postwrite = wb_cb(
            1, 0, None, str(dir_cb), net, "OPLS2015", "eq", 5, 11, "sigmoidal", "auto", "ILF_SERIAL", "", 25.0, "", ["on"], ["on"], ["on"], [], []
        )
    finally:
        mods["callback_context"] = real_ctx

    assert "Wrote QligFEP bundle" in repr(status)
    assert "mapping.json" in repr(postwrite) and "Submit commands" in repr(postwrite)
    for rel in ("mapping.json", "setup_qligfep.sh", "submit_all.sh"):
        assert (dir_cb / rel).read_bytes() == (dir_direct / rel).read_bytes(), rel
    proj_cb = json.loads((dir_cb / "qfep_project.json").read_text(encoding="utf-8"))
    proj_dir = json.loads((dir_direct / "qfep_project.json").read_text(encoding="utf-8"))
    assert proj_cb["workflow"] == proj_dir["workflow"] == "qligfep"
    assert proj_cb["setup_plan"]["cli_commands"] == proj_dir["setup_plan"]["cli_commands"]

    jobs = runner.list_jobs()
    assert any("qligfep -l1" in str((getattr(j, "metadata", None) or {}).get("cli_command", "")) for j in jobs)
