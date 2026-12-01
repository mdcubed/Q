"""Tests for As-run read-only Setup view, provenance badges, shared map & Duplicate as New (v3.1 §2.1–2.3)."""

from pathlib import Path

from QligFEP.gui.services.provenance import load_setup_provenance
from QligFEP.gui.tabs.qabfe_tab import build_qabfe_tab
from QligFEP.gui.tabs.qligfep_tab import build_qligfep_tab
from QligFEP.gui.tabs.qresfep_tab import build_qresfep_tab


DEMO_ROOT = Path(__file__).resolve().parents[3] / "gui_demo_data"


def _walk(node):
    if node is None or isinstance(node, (str, bytes, int, float, bool)):
        return
    if isinstance(node, (list, tuple)):
        for x in node:
            yield from _walk(x)
        return
    yield node
    ch = getattr(node, "children", None)
    if ch is not None:
        yield from _walk(ch)


def _find(root, target_id):
    for comp in _walk(root):
        if getattr(comp, "id", None) == target_id:
            return comp
    return None


def _visible_values_text(root):
    parts = []
    for comp in _walk(root):
        cls = str(getattr(comp, "className", "") or "")
        if "md3-prov-val" in cls or "md3-review-v" in cls or "md3-setup-step-summary" in cls:
            parts.append(str(getattr(comp, "children", "")))
    return " | ".join(parts)


def test_qligfep_tyk2_asrun_setup_no_defaults_and_shared_map():
    ds = DEMO_ROOT / "01_qligfep_windowed_tyk2"
    root = build_qligfep_tab(
        theme="light",
        project_state={"path": str(ds), "workflow": "qligfep"},
        mode="setup",
        node_positions={"ejm_31": {"x": 111.0, "y": 222.0}},
    )
    txt = repr(root)
    vis_vals = _visible_values_text(root)
    assert _find(root, "qlig-asrun-bar") is not None
    assert _find(root, "qlig-duplicate-new-btn") is not None
    assert _find(root, "qlig-asrun-extend-btn") is not None
    assert _find(root, "qlig-run-record-card") is not None
    assert _find(root, "qlig-asrun-graph") is not None

    overlay = _find(root, "qlig-setup-results-overlay")
    assert overlay is not None
    assert overlay.value == []  # OFF by default in Setup

    # Real run values present; editable defaults must NOT appear in rendered values
    for expected in ("As run", "read-only", "298 K", "101", "2fs", "ILF", "Unknown"):
        assert expected in txt, expected
    for forbidden in ("OPLS2015", "ILF_SERIAL", "Load ligands and receptor", "300 K", "5 reps", "11 λ"):
        assert forbidden not in vis_vals, f"Forbidden default value leaked into As-run Setup: {forbidden}"

    # Shared positions passed into Cytoscape elements
    store = _find(root, "qlig-asrun-graph-elements-store")
    assert store is not None
    ejm31 = next(e for e in store.data if e.get("data", {}).get("id") == "ejm_31")
    assert ejm31["position"] == {"x": 111.0, "y": 222.0}


def test_qresfep_t4l_asrun_setup_shows_real_pdb_and_all_mutations():
    ds = DEMO_ROOT / "04_qresfep_t4l"
    root = build_qresfep_tab(
        theme="light",
        project_state={"path": str(ds), "workflow": "qresfep"},
        mode="setup",
    )
    txt = repr(root)
    vis_vals = _visible_values_text(root)
    assert _find(root, "qresfep-asrun-bar") is not None
    assert _find(root, "qresfep-duplicate-new-btn") is not None
    assert _find(root, "qresfep-run-record-card") is not None
    assert "2LZM_prep.pdb" in vis_vals
    for mut in ("ASN55GLY", "GLN105GLY", "LEU39ALA", "PHE153LEU", "SER44ALA"):
        assert mut in txt
    assert "Mixed (2 values)" in vis_vals
    assert "No PDB loaded" not in vis_vals
    assert "OPLSAAM" not in vis_vals


def test_qabfe_asrun_setup_shows_recorded_badges_and_no_defaults():
    ds = DEMO_ROOT / "05_qabfe_eq_batch" / "t4l_benzene_eq"
    root = build_qabfe_tab(
        theme="light",
        project_state={"path": str(ds), "workflow": "qabfe"},
        mode="setup",
    )
    txt = repr(root)
    vis_vals = _visible_values_text(root)
    assert _find(root, "qabfe-asrun-bar") is not None
    assert _find(root, "qabfe-duplicate-new-btn") is not None
    assert _find(root, "md3-qabfe-run-record-card") is not None
    assert "AMBER14sb" in vis_vals
    assert "298.15 K" in vis_vals
    assert "is-recorded" in txt
    assert "OPLS2015" not in vis_vals


def test_duplicate_as_new_prefills_copy_folder_without_writing_disk(tmp_path: Path):
    ds = DEMO_ROOT / "01_qligfep_windowed_tyk2"
    dup_root = build_qligfep_tab(
        theme="light",
        project_state={"path": str(ds), "workflow": "qligfep"},
        mode="setup",
        setup_intent={"intent": "duplicate", "source_path": str(ds), "nonce": 1},
    )
    assert _find(dup_root, "qlig-write-bundle-btn") is not None
    assert _find(dup_root, "qlig-asrun-bar") is None
    assert _find(dup_root, "qlig-replicates").value == 3
    assert _find(dup_root, "qlig-windows").value == 101
    assert _find(dup_root, "qlig-temperature").value == 298.0
    assert _find(dup_root, "qlig-output-dir").value == str(ds) + "_copy"
    assert not (Path(str(ds) + "_copy")).exists()

    # Duplicate QresFEP & Q-ABFE also prefill _copy output paths without writing to disk
    ds_res = DEMO_ROOT / "04_qresfep_t4l"
    dup_res = build_qresfep_tab(
        theme="light",
        project_state={"path": str(ds_res), "workflow": "qresfep"},
        mode="setup",
        setup_intent={"intent": "duplicate", "source_path": str(ds_res), "nonce": 2},
    )
    assert "2LZM_prep.pdb" in (_find(dup_res, "qresfep-setup-pdb-input").value or "")
    assert "PHE153LEU" in _find(dup_res, "qresfep-mutations-text").value
    assert _find(dup_res, "qresfep-setup-workdir").value == str(ds_res) + "_copy"
    assert not (Path(str(ds_res) + "_copy")).exists()

    ds_abfe = DEMO_ROOT / "05_qabfe_eq_batch" / "t4l_benzene_eq"
    dup_abfe = build_qabfe_tab(
        theme="light",
        project_state={"path": str(ds_abfe), "workflow": "qabfe"},
        mode="setup",
        setup_intent={"intent": "duplicate", "source_path": str(ds_abfe), "nonce": 3},
    )
    assert _find(dup_abfe, "md3-qabfe-ff").value == "AMBER14sb"
    assert _find(dup_abfe, "md3-qabfe-temperature").value == 298.15
    assert _find(dup_abfe, "md3-qabfe-out-dir").value == str(ds_abfe) + "_copy"
    assert not (Path(str(ds_abfe) + "_copy")).exists()


def test_clean_new_setup_renders_editable_form_not_asrun(tmp_path: Path):
    empty_q = build_qligfep_tab(theme="light", project_state={}, mode="setup")
    assert _find(empty_q, "qlig-write-bundle-btn") is not None
    assert _find(empty_q, "qlig-asrun-bar") is None
    assert load_setup_provenance(tmp_path, "qligfep")["_meta"]["is_as_run"] is False
