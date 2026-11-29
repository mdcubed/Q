"""Tests for QligFEP Extend Map workflow and safe extension exporter (v3.1 §2.4)."""

import hashlib
import json
import shutil
from pathlib import Path

import pytest

from QligFEP.gui.services.qligfep_service import (
    classify_qligfep_edge_states,
    export_qligfep_extension,
    load_qligfep_project,
    suggest_cycle_closure_edges,
)
from QligFEP.gui.tabs.qligfep_tab import (
    build_qligfep_tab,
    format_edge_triage_rows,
    load_setup_network_from_project,
)


DEMO_ROOT = Path(__file__).resolve().parents[3] / "gui_demo_data"
TYK2_DEMO = DEMO_ROOT / "01_qligfep_windowed_tyk2"


def _walk(node):
    if node is None or isinstance(node, (str, bytes, int, float, bool)):
        return
    if isinstance(node, (list, tuple)):
        for item in node:
            yield from _walk(item)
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


def _tree_sha256(folder: Path):
    hashes = {}
    for p in sorted(folder.rglob("*")):
        if p.is_file():
            hashes[str(p.relative_to(folder))] = hashlib.sha256(p.read_bytes()).hexdigest()
    return hashes


def test_classify_qligfep_edge_states_all_five_states(tmp_path):
    """classify_qligfep_edge_states distinguishes done, failed_partial, setup_not_run, missing, new."""
    root = tmp_path / "proj"
    for leg in ("1.water", "2.protein"):
        # Done edge (has FEP1/298/1/qfep.out)
        d_rep = root / leg / "FEP_a_b" / "FEP1" / "298" / "1"
        d_rep.mkdir(parents=True)
        (root / leg / "FEP_a_b" / "inputfiles").mkdir(parents=True)
        (root / leg / "FEP_a_b" / "inputfiles" / "md_0000_0001.inp").write_text("md", encoding="utf-8")
        (d_rep / "qfep.out").write_text("# empty failed or mock", encoding="utf-8")
        # failed_partial when qfep.out unreadable, vs valid if slurm says SUCCESS -> let's test missing qfep.out explicitly

        # Set up, not run
        s_dir = root / leg / "FEP_b_c" / "inputfiles"
        s_dir.mkdir(parents=True)
        (s_dir / "md_0000_0001.inp").write_text("md", encoding="utf-8")
        (s_dir / "FEP_submit.sh").write_text("#!/bin/bash\n", encoding="utf-8")

    # Use valid SLURM + valid 2-line qfep or parsed_edges_by_id to mark FEP_a_b done cleanly
    parsed = {
        "FEP_a_b": {
            "1.water": {"n_expected": 1, "replicates": [{"replicate": "1", "status": "SUCCESS", "failed": False}]},
            "2.protein": {"n_expected": 1, "replicates": [{"replicate": "1", "status": "SUCCESS", "failed": False}]},
        },
        "FEP_partial_x": {
            "1.water": {"n_expected": 2, "replicates": [{"replicate": "1", "status": "SUCCESS", "failed": False}]},
            "2.protein": {"n_expected": 2, "replicates": [{"replicate": "1", "status": "FAILED", "failed": True}]},
        },
    }
    for leg in ("1.water", "2.protein"):
        p_rep = root / leg / "FEP_partial_x" / "FEP1" / "298" / "1"
        p_rep.mkdir(parents=True)
        (root / leg / "FEP_partial_x" / "inputfiles").mkdir(parents=True)

    edges = [
        {"from": "a", "to": "b"},
        {"from": "partial", "to": "x"},
        {"from": "b", "to": "c"},
        {"from": "c", "to": "d"},
        {"from": "d", "to": "e"},
    ]
    states = classify_qligfep_edge_states(
        root,
        edges,
        session_new_edges=[("d", "e")],
        parsed_edges_by_id=parsed,
    )
    assert states["FEP_a_b"]["state"] == "done"
    assert states["FEP_a_b"]["locked"] is True
    assert states["FEP_partial_x"]["state"] == "failed_partial"
    assert states["FEP_partial_x"]["locked"] is True
    assert states["FEP_b_c"]["state"] == "setup_not_run"
    assert states["FEP_b_c"]["setup_needed"] is False
    assert states["FEP_b_c"]["submit_needed"] is True
    assert states["FEP_c_d"]["state"] == "missing"
    assert states["FEP_d_e"]["state"] == "new"


def test_suggest_cycle_closure_edges_prioritizes_focus_edge():
    """focus_edge puts cycle closures involving or subdividing the focus edge first."""
    net = {
        "nodes": [
            {"node_id": "A", "smiles": "c1ccccc1C"},
            {"node_id": "B", "smiles": "c1ccccc1CC"},
            {"node_id": "C", "smiles": "c1ccccc1CCC"},
            {"node_id": "D", "smiles": "c1ccccc1F"},
            {"node_id": "E", "smiles": "c1ccccc1Cl"},
        ],
        "edges": [
            {"from": "A", "to": "B"},
            {"from": "B", "to": "C"},
            {"from": "C", "to": "D"},
            {"from": "D", "to": "E"},
        ],
    }
    focused = suggest_cycle_closure_edges(net, max_suggestions=3, focus_edge="FEP_A_B")
    assert len(focused) >= 1
    assert focused[0].get("closes_focus") is True
    assert focused[0]["from"] in ("A", "B") or focused[0]["to"] in ("A", "B")


def test_export_qligfep_extension_safe_on_tyk2_copy(tmp_path):
    """Extension exporter preserves done checksums & submit_all.sh, backs up mapping.json, and refuses done edges."""
    if not TYK2_DEMO.is_dir():
        pytest.skip("TYK2 demo dataset absent")
    proj = tmp_path / "tyk2_copy"
    shutil.copytree(TYK2_DEMO, proj)

    orig_mapping = load_setup_network_from_project(proj)
    orig_edges = list(orig_mapping.get("edges") or [])
    assert len(orig_edges) >= 1
    first_edge = orig_edges[0]
    done_eid = "FEP_{0}_{1}".format(first_edge["from"], first_edge["to"])

    submit_all = proj / "submit_all.sh"
    submit_all.write_text("#!/bin/bash\necho original_submit_all\n", encoding="utf-8")
    submit_all_bytes = submit_all.read_bytes()
    setup_sh = proj / "setup_qligfep.sh"
    setup_sh.write_text("#!/bin/bash\necho original_setup_sh\n", encoding="utf-8")
    setup_sh_bytes = setup_sh.read_bytes()

    done_water_before = _tree_sha256(proj / "1.water" / done_eid)
    done_prot_before = _tree_sha256(proj / "2.protein" / done_eid)

    states_before = classify_qligfep_edge_states(proj, orig_edges)
    assert states_before[done_eid]["state"] == "done"

    params = {
        "force_field": "OPLS2015",
        "protocol": "eq",
        "cluster": "ILF_SERIAL",
        "replicates": 5,
        "windows": 11,
        "timestep": "3fs",
        "hmr_mass": 2.5,
        "fast_nonbond": True,
    }
    # Refuses to overwrite a done edge
    with pytest.raises(ValueError, match="Refusing to overwrite"):
        export_qligfep_extension(proj, orig_mapping, [done_eid], params)

    # Now add a new ligand + new edge + one setup_not_run edge
    nodes = list(orig_mapping.get("nodes") or [])
    n0 = str(nodes[0].get("node_id") or nodes[0].get("name"))
    ext_net = {
        **orig_mapping,
        "nodes": nodes + [{"node_id": "lig_new_99", "smiles": "c1ccccc1OC", "param_ready": False}],
        "edges": orig_edges + [{"from": n0, "to": "lig_new_99"}, {"from": "snr_a", "to": "snr_b"}],
    }
    for leg in ("1.water", "2.protein"):
        (proj / leg / "FEP_snr_a_snr_b" / "inputfiles").mkdir(parents=True)
        (proj / leg / "FEP_snr_a_snr_b" / "inputfiles" / "md_0000_0001.inp").write_text("md", encoding="utf-8")

    # Seed an original manifest with setup_plan so we verify it is NOT overwritten
    (proj / "qfep_project.json").write_text(
        json.dumps({"workflow": "qligfep", "protocol": "eq", "setup_plan": {"marker": "preserve_me"}}),
        encoding="utf-8",
    )

    out = export_qligfep_extension(
        proj,
        ext_net,
        ["FEP_{0}_lig_new_99".format(n0)],
        params,
        new_ligands=[{"name": "lig_new_99", "param_ready": False}],
    )

    # Check done folder checksums & original scripts untouched
    assert _tree_sha256(proj / "1.water" / done_eid) == done_water_before
    assert _tree_sha256(proj / "2.protein" / done_eid) == done_prot_before
    assert submit_all.read_bytes() == submit_all_bytes
    assert setup_sh.read_bytes() == setup_sh_bytes

    # Check backup, extension scripts, intermediates, manifest append
    assert out["mapping_backup"] and Path(out["mapping_backup"]).is_file()
    setup_ext_text = Path(out["setup_script"]).read_text(encoding="utf-8")
    assert "lig_new_99" in setup_ext_text
    assert done_eid not in setup_ext_text
    sub_ext_text = Path(out["submit_script"]).read_text(encoding="utf-8")
    assert "FEP_{0}_lig_new_99".format(n0) in sub_ext_text
    assert "FEP_snr_a_snr_b" in sub_ext_text
    assert done_eid not in sub_ext_text
    assert out["intermediates_smi"] and "lig_new_99" in Path(out["intermediates_smi"]).read_text(encoding="utf-8")

    manifest = json.loads(Path(out["qfep_project_json"]).read_text(encoding="utf-8"))
    assert manifest["setup_plan"] == {"marker": "preserve_me"}
    assert len(manifest["extensions"]) == 1
    assert manifest["extensions"][0]["added_edges"] == ["FEP_{0}_lig_new_99".format(n0)]
    assert "FEP_snr_a_snr_b" in manifest["extensions"][0]["submit_only_edges"]


def test_results_setup_not_run_row_and_extend_entry_points(tmp_path):
    """Results shows Set up, not run without altering stats; all 3 Extend entry points and gate render cleanly."""
    if not TYK2_DEMO.is_dir():
        pytest.skip("TYK2 demo dataset absent")
    proj = tmp_path / "tyk2_snr"
    shutil.copytree(TYK2_DEMO, proj)
    mapping_file = next(proj / name for name in ("mapping.json", "lomap.json", "qmap.json") if (proj / name).is_file())
    mp = json.loads(mapping_file.read_text(encoding="utf-8"))
    nodes = list(mp.get("nodes") or [])
    a = str(nodes[0].get("node_id") or nodes[0].get("name") or nodes[0].get("id")) if isinstance(nodes[0], dict) else str(nodes[0])
    b = str(nodes[1].get("node_id") or nodes[1].get("name") or nodes[1].get("id")) if isinstance(nodes[1], dict) else str(nodes[1])
    mp["edges"].append({"from": a, "to": b, "fep": "FEP_snr_only"})
    mapping_file.write_text(json.dumps(mp), encoding="utf-8")
    for leg in ("1.water", "2.protein"):
        inp = proj / leg / "FEP_snr_only" / "inputfiles"
        inp.mkdir(parents=True)
        (inp / "md_0000_0001.inp").write_text("md", encoding="utf-8")

    payload = load_qligfep_project(proj, use_cache=False)
    rows = format_edge_triage_rows(payload["edges"])
    snr_row = next(r for r in rows if r["edge_id"] == "FEP_snr_only")
    assert "Set up, not run" in snr_row["status"]

    # Entry 1: Results toolbar Extend Map & Entry 2: Drawer Add Cycle Closure
    res_tab = build_qligfep_tab(mode="analyze", project_state={"workflow": "qligfep", "path": str(proj)})
    assert _find(res_tab, "qlig-results-extend-btn") is not None
    assert _find(res_tab, "qlig-drawer-add-closure-btn") is not None

    # Entry 3: As-run Setup Extend Map
    asrun_tab = build_qligfep_tab(mode="setup", project_state={"workflow": "qligfep", "path": str(proj)})
    assert _find(asrun_tab, "qlig-asrun-extend-btn") is not None

    # Extend mode view with focus_edge + confirmation gate on unconfirmed inferred provenance
    ext_tab = build_qligfep_tab(
        mode="setup",
        project_state={"workflow": "qligfep", "path": str(proj)},
        setup_intent={"intent": "extend", "source_path": str(proj), "focus_edge": "FEP_snr_only"},
    )
    assert _find(ext_tab, "qlig-extend-cytoscape") is not None
    assert _find(ext_tab, "qlig-extend-confirm-chk") is not None
    write_btn = _find(ext_tab, "qlig-extend-write-btn")
    assert write_btn is not None and write_btn.disabled is True
