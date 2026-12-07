"""Comprehensive integration tests for Track F7 (Plan 2 + Upstream F1-F5 GUI integration)."""

from __future__ import annotations

import ast
import json
import sys
import types
from pathlib import Path

import numpy as np
import pytest

from QligFEP.gui import has_dash
from QligFEP.gui.components.corr_plot import compute_correlation_kpis, format_kpi_cards
from QligFEP.gui.components.edge_drawer import build_edge_drawer_component
from QligFEP.gui.components.home_views import MEMBRANE_MODAL_ID, MEMBRANE_OPEN_TYPE, build_membrane_prep_modal
from QligFEP.gui.reports import (
    export_benchmark_csv,
    generate_qabfe_report,
    generate_qligfep_report,
    generate_qresfep_report,
)
from QligFEP.gui.services import (
    membrane_service,
    qabfe_service,
    qligfep_service,
    qresfep_service,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
GUI_DIR = REPO_ROOT / "src" / "QligFEP" / "gui"


def _walk(node):
    if node is None or isinstance(node, (str, int, float, bool)):
        return
    yield node
    children = getattr(node, "children", None)
    if isinstance(children, (list, tuple)):
        for ch in children:
            yield from _walk(ch)
    elif children is not None:
        yield from _walk(children)


def _find_id(root, cid):
    for comp in _walk(root):
        if getattr(comp, "id", None) == cid:
            return comp
    return None


def _write_minimal_pdb(path: Path) -> Path:
    lines = [
        "ATOM      1  N   ALA A  10       0.000   0.000   0.000  1.00  0.00           N",
        "ATOM      2  CA  ALA A  10       1.458   0.000   0.000  1.00  0.00           C",
        "ATOM      3  CB  ALA A  10       2.000   1.200   0.500  1.00  0.00           C",
        "ATOM      4  N   ARG A  11       4.000   0.000   0.000  1.00  0.00           N",
        "ATOM      5  CA  ARG A  11       5.200   0.000   0.000  1.00  0.00           C",
        "ATOM      6  CB  ARG A  11       5.800   1.100   0.400  1.00  0.00           C",
        "HETATM    7  C1  LIG L   1       6.000   1.500   0.600  1.00  0.00           C",
        "END",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _write_minimal_sdf(path: Path) -> Path:
    block1 = (
        "ligA\n"
        "  RDKit\n\n"
        "  1  0  0  0  0  0  0  0  0  0999 V2000\n"
        "    0.0000    0.0000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0\n"
        "M  END\n"
        "> <r_exp_dg>\n"
        "-8.50\n\n"
        "$$$$\n"
    )
    block2 = (
        "ligB\n"
        "  RDKit\n\n"
        "  1  0  0  0  0  0  0  0  0  0999 V2000\n"
        "    1.0000    0.0000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0\n"
        "M  END\n"
        "> <r_exp_dg>\n"
        "-9.70\n\n"
        "$$$$\n"
    )
    path.write_text(block1 + block2, encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# 1. Architectural & OpenFF FF-01 compatibility invariants
# ---------------------------------------------------------------------------


def test_zero_top_level_dash_imports_in_services(monkeypatch):
    for py_file in sorted((GUI_DIR / "services").glob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in tree.body:
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
                assert not any(n == "dash" or n.startswith("dash.") for n in names), py_file
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert not (node.module == "dash" or node.module.startswith("dash.")), py_file

    monkeypatch.setitem(sys.modules, "dash", None)
    assert membrane_service.MEMBRANE_WATER_MODELS == ("TIP3P", "OPC3")
    assert qresfep_service.QRESFEP_FORCE_FIELDS
    assert qligfep_service.QLIGFEP_FORCE_FIELDS
    assert qabfe_service.QABFE_FORCE_FIELDS


def test_tabs_do_not_hardcode_ff_dropdown_lists():
    for tab_name in ("qligfep_tab.py", "qresfep_tab.py", "qabfe_tab.py"):
        src = (GUI_DIR / "tabs" / tab_name).read_text(encoding="utf-8")
        assert '("OPLS2015"' not in src, f"Hardcoded FF tuple found in {tab_name}"
        assert '("AMBER14sb"' not in src, f"Hardcoded FF tuple found in {tab_name}"


# ---------------------------------------------------------------------------
# 2. Membrane service + modal + 3-tab receptor population
# ---------------------------------------------------------------------------


def test_membrane_service_plan_dryrun_and_duck_typed_f1(tmp_path, monkeypatch):
    pdb = _write_minimal_pdb(tmp_path / "rec.pdb")
    out_dir = tmp_path / "mem_out"

    dry = membrane_service.run_membrane_prep_service(
        {
            "backend": "openmm",
            "input_path": str(pdb),
            "out_dir": str(out_dir),
            "water_model": "OPC3",
            "ionic_strength": 0.15,
            "equil_ns": 2.5,
            "write_slurm": True,
        },
        dry_run=True,
    )
    assert dry["ok"] is True
    assert "--water-model OPC3" in dry["cli_command"]
    assert "--write-slurm" in dry["cli_command"]
    assert Path(dry["metadata_json"]).is_file()
    assert Path(dry["slurm_script"]).is_file()

    # Duck-typed delegation when QligFEP.pipeline.membrane_prep exists
    calls = []
    fake_mod = types.ModuleType("QligFEP.pipeline.membrane_prep")
    fake_mod.SUPPORTED_WATER_MODELS = ("TIP3P", "OPC3")

    def _fake_run(protein_pdb=None, out_dir=None, water_model=None, ionic_strength=None, equil_ns=None):
        calls.append((str(protein_pdb), str(out_dir), water_model, ionic_strength, equil_ns))
        ready = Path(out_dir) / "system_membrane.pdb"
        ready.write_text("END\n", encoding="utf-8")
        return {"pdb_path": str(ready), "metadata_json": str(Path(out_dir) / "membrane_prep_metadata.json")}

    fake_mod.run_membrane_prep = _fake_run
    monkeypatch.setitem(sys.modules, "QligFEP.pipeline.membrane_prep", fake_mod)

    live = membrane_service.run_membrane_prep_service(
        {"backend": "openmm", "input_path": str(pdb), "out_dir": str(tmp_path / "live_mem"), "water_model": "TIP3P"},
        dry_run=False,
    )
    assert live["executed"] is True
    assert Path(live["ready_pdb"]).is_file()
    assert len(calls) == 1 and calls[0][2] == "TIP3P"


@pytest.mark.skipif(not has_dash(), reason="Dash not installed")
def test_membrane_modal_and_tab_triggers(tmp_path):
    from QligFEP.gui.app import create_app
    from QligFEP.gui.tabs.qabfe_tab import build_qabfe_tab
    from QligFEP.gui.tabs.qligfep_tab import build_qligfep_tab
    from QligFEP.gui.tabs.qresfep_tab import build_qresfep_tab

    app = create_app(theme="light")
    assert _find_id(app.layout, MEMBRANE_MODAL_ID) is not None
    assert _find_id(app.layout, "md3-membrane-result-store") is not None

    modal = build_membrane_prep_modal()
    assert _find_id(modal, "md3-mem-water-model") is not None

    for tab_id, builder in (
        ("qligfep", lambda: build_qligfep_tab(theme="light", mode="setup")),
        ("qresfep", lambda: build_qresfep_tab(theme="light", mode="setup")),
        ("qabfe", lambda: build_qabfe_tab(theme="light", mode="setup")),
    ):
        root = type("_W", (), {"children": builder(), "id": "w"})()
        btn = _find_id(root, {"type": MEMBRANE_OPEN_TYPE, "index": tab_id})
        assert btn is not None, f"Missing Prepare Membrane button in {tab_id}"
        assert btn.children == "Prepare Membrane"


# ---------------------------------------------------------------------------
# 3. Plan 2 controls: 4.0 fs HMR + CSVR + QligFEP Mode A/B + IMERGE bridge
# ---------------------------------------------------------------------------


def test_qligfep_plan2_controls_and_4fs_csvr(tmp_path):
    from QligFEP.gui.tabs.qligfep_tab import resolve_md_settings

    md_4fs = resolve_md_settings(
        hmr=[],
        timestep_override="4fs",
        water_radius=20.0,
        parallel_chains=["on"],
        lambda_file="custom_lam.txt",
        hrex=["on"],
        softcore_method="gapsys",
        include_intermediates=["on"],
    )
    assert md_4fs["timestep"] == "4fs"
    assert md_4fs["hmr_mass"] == pytest.approx(3.024)
    assert md_4fs["thermostat"] == "csvr"
    assert md_4fs["tau_t"] == pytest.approx(100.0)
    assert md_4fs["water_radius"] == pytest.approx(20.0)
    assert md_4fs["parallel_chains"] is True
    assert md_4fs["hrex"] is True
    assert md_4fs["softcore_method"] == "gapsys"

    net = {
        "nodes": [
            {"id": "L1", "smiles": "c1ccccc1C"},
            {"id": "int_L1_L2_1", "smiles": "c1ccccc1CC", "is_intermediate": True, "parents": ["L1", "L2"]},
            {"id": "L2", "smiles": "c1ccccc1CCC"},
        ],
        "edges": [{"from": "L1", "to": "int_L1_L2_1"}, {"from": "int_L1_L2_1", "to": "L2"}],
    }
    # The qligfep CLI has no --hrex option: the validated configuration rejects it (review P0).
    with pytest.raises(ValueError, match="HREX"):
        qligfep_service.export_qligfep_bundle(
            tmp_path / "qlig_4fs_hrex",
            net,
            {**md_4fs, "sampling": "custom", "protocol": "neq"},
            dry_run=True,
        )
    exported = qligfep_service.export_qligfep_bundle(
        tmp_path / "qlig_4fs",
        net,
        {**md_4fs, "hrex": False, "sampling": "custom", "protocol": "neq"},
        dry_run=True,
    )
    setup_sh = Path(exported["setup_script"]).read_text(encoding="utf-8")
    assert "--thermostat csvr" in setup_sh
    assert "--tau-t 100" in setup_sh
    assert "--hmr-qatoms" in setup_sh
    with pytest.raises(ValueError, match="hmr_qatoms"):
        qligfep_service.build_qligfep_setup_plan(
            tmp_path / "qlig_bad_4fs",
            net,
            timestep="4fs",
            hmr_mass=3.024,
            hmr_qatoms=False,
        )
    assert "--water-radius 20" in setup_sh
    assert "--parallel-chains" in setup_sh
    assert "--lambda-file custom_lam.txt" in setup_sh
    assert "--hrex" not in setup_sh
    assert "-sc gapsys" in setup_sh
    # Intermediates are ordinary map edges; intermediates.smi is for parametrization, not a qligfep flag.
    assert "--intermediates-smi" not in setup_sh
    assert "intermediates.smi" in setup_sh


def test_imerge_bridge_delegation_and_cards(monkeypatch):
    cands_fb = qligfep_service.design_intermediate_compounds(
        "c1ccc(C)cc1", "c1ccc(CCC)cc1", name_a="tol", name_b="prop", max_candidates=3
    )
    if cands_fb:
        assert "harmonic_score" in cands_fb[0]
        assert "chiral_preserved" in cands_fb[0]

    fake_mod = types.ModuleType("QligFEP.restraints.intermediates")
    fake_mod.design_imerge_intermediates = lambda a, b, name_a="A", name_b="B", max_candidates=4: [
        {
            "name": f"int_{name_a}_{name_b}_1",
            "smiles": "c1ccc(CC)cc1",
            "sim_to_a": 0.85,
            "sim_to_b": 0.80,
            "chiral_preserved": True,
            "formal_charge": 0,
            "n_heavy_atoms": 8,
            "rationale": "IMERGE-FEP bridge",
        }
    ]
    monkeypatch.setitem(sys.modules, "QligFEP.restraints.intermediates", fake_mod)
    cands = qligfep_service.design_intermediate_compounds("c1ccc(C)cc1", "c1ccc(CCC)cc1", name_a="A", name_b="B")
    assert len(cands) == 1
    assert cands[0]["source"] == "imerge_fep"
    assert cands[0]["harmonic_score"] == pytest.approx(2 * 0.85 * 0.80 / 1.65, rel=1e-3)
    assert cands[0]["chiral_preserved"] is True

    if has_dash():
        from QligFEP.gui.tabs.qligfep_tab import build_intermediate_cards

        cards = build_intermediate_cards(cands)
        txt = json.dumps([c.to_plotly_json() for c in cards], default=str)
        assert "harmonic" in txt
        assert "Stereo preserved" in txt


def test_qligfep_mode_b_allocation_buried_water_and_sfc(tmp_path, monkeypatch):
    payload = {
        "project_root": str(tmp_path),
        "nodes_meta": {
            "A": {"dg_exp": -8.0},
            "B": {"dg_exp": -9.0},
            "C": {"dg_exp": -8.5},
        },
        "raw_edges": {
            "FEP_A_B": {
                "edge_id": "FEP_A_B",
                "from": "A",
                "to": "B",
                "ddg_exp": -1.0,
                "protocol": "eq",
                "1.water": {
                    "exists": True,
                    "fep_stage": None,
                    "temperature": "298",
                    "n_expected": 3,
                    "FEP_result": {m: {"energies": [1.0, 1.1, 0.9]} for m in ("dG", "dGf", "dGr", "dGos", "dGbar")},
                },
                "2.protein": {
                    "exists": True,
                    "fep_stage": None,
                    "temperature": "298",
                    "n_expected": 3,
                    "FEP_result": {m: {"energies": [0.0, 0.1, -0.1]} for m in ("dG", "dGf", "dGr", "dGos", "dGbar")},
                },
            },
            "FEP_B_C": {
                "edge_id": "FEP_B_C",
                "from": "B",
                "to": "C",
                "ddg_exp": 0.5,
                "protocol": "eq",
                "1.water": {
                    "exists": True,
                    "fep_stage": None,
                    "temperature": "298",
                    "n_expected": 3,
                    "FEP_result": {m: {"energies": [0.5, 0.7, 0.3]} for m in ("dG", "dGf", "dGr", "dGos", "dGbar")},
                },
                "2.protein": {
                    "exists": True,
                    "fep_stage": None,
                    "temperature": "298",
                    "n_expected": 3,
                    "FEP_result": {m: {"energies": [1.0, 1.2, 0.8]} for m in ("dG", "dGf", "dGr", "dGos", "dGbar")},
                },
            },
        },
    }
    sfc_res = qligfep_service.recompute_with_exclusions(
        payload, estimator="bar_qfep", auto_equil=False, cycle_closure="sfc"
    )
    assert sfc_res["ccc_summary"]["cycle_closure_method"] == "sfc"

    advice = qligfep_service.compute_replicate_allocation_advisor(sfc_res, budget=4)
    assert len(advice["ranked"]) == 2
    assert len(advice["allocations"]) == 4

    # Buried-water QC CSV fallback + drawer section
    bw_dir = tmp_path / "buried_water"
    bw_dir.mkdir()
    (bw_dir / "buried_water_replicates.csv").write_text(
        "name,leg,replicate,mean_waters,max_waters,total_exchange_events\n"
        "FEP_A_B,2.protein,1,3.25,5.0,4\n",
        encoding="utf-8",
    )
    bw = qligfep_service.compute_edge_buried_water_qc(tmp_path, {"edge_id": "FEP_A_B"})
    assert bw["available"] is True
    assert bw["summary"]["mean_waters"] == pytest.approx(3.25)

    if has_dash():
        drawer = build_edge_drawer_component(
            {
                "edge_id": "FEP_A_B",
                "from": "A",
                "to": "B",
                "1.water": {"replicates": []},
                "2.protein": {"replicates": []},
            },
            buried_water_qc=bw,
        )
        assert _find_id(drawer, "qlig-buried-water-qc-section") is not None


# ---------------------------------------------------------------------------
# 4. QresFEP-2 Presets, P1.1 Charge-Changing Nonlinear Softcore, & qalascan
# ---------------------------------------------------------------------------


def test_qresfep2_p11_and_alascan_delegation(tmp_path, monkeypatch):
    pdb = _write_minimal_pdb(tmp_path / "prot.pdb")

    plan = qresfep_service.validate_qresfep_setup_plan(
        structure_path=pdb,
        mutations="ARG11ALA",
        chain="A",
        protocol_preset="qresfep2",
        softcore_method="beutler",
        timestep="4fs",
        hmr_mass=3.024,
        hmr_qatoms=True,
        workdir=tmp_path / "qres_out",
    )
    assert plan["ok"] is True
    assert plan["protocol_preset"] == "qresfep2"
    assert "-w 50" in plan["cli_command"]
    assert "-s sigmoidal" in plan["cli_command"]
    assert "-t Z" in plan["cli_command"]
    assert "--thermostat csvr" in plan["cli_command"]
    assert "--tau-t 100" in plan["cli_command"]
    assert "--hmr-qatoms" in plan["cli_command"]
    assert any("P1.1" in w for w in plan["warnings"])

    bad_4fs = qresfep_service.validate_qresfep_setup_plan(
        structure_path=pdb,
        mutations="ARG11ALA",
        chain="A",
        timestep="4fs",
        hmr_mass=3.024,
        hmr_qatoms=False,
        workdir=tmp_path / "qres_bad_4fs",
    )
    assert bad_4fs["ok"] is False
    assert any("hmr_qatoms" in e for e in bad_4fs["errors"])

    fake_alascan = types.ModuleType("QligFEP.CLI.alascan_cli")
    fake_alascan.plan_alanine_scan = lambda pdb_path, chain="A", cutoff=5.0: {
        "mutations": ["ARG11ALA"],
        "chain": chain,
        "distance_cutoff_A": cutoff,
    }
    monkeypatch.setitem(sys.modules, "QligFEP.CLI.alascan_cli", fake_alascan)
    scan = qresfep_service.generate_alanine_scan(pdb, chain="A", distance_cutoff=5.0)
    assert scan["source"] == "alascan_cli"
    assert scan["mutations"] == ["ARG11ALA"]


# ---------------------------------------------------------------------------
# 5. Q-ABFE Multi-Ligand Batch & Compare vs QligFEP
# ---------------------------------------------------------------------------


def test_qabfe_batch_and_compare_vs_qligfep(tmp_path):
    pdb = _write_minimal_pdb(tmp_path / "prot.pdb")
    sdf = _write_minimal_sdf(tmp_path / "ligs.sdf")
    out_dir = tmp_path / "abfe_batch"

    res = qabfe_service.export_qabfe_batch_bundle(
        {
            "batch_sdf": str(sdf),
            "protein_pdb": str(pdb),
            "out_dir": str(out_dir),
            "exp_key": "r_exp_dg",
            "workers": 4,
            "timestep": "4fs",
            "hmr_qatoms": True,
            "dry_run": True,
        }
    )
    assert res["n_ligands"] == 2
    assert Path(res["batch_manifest"]).is_file()
    assert Path(res["submit_batch"]).is_file()
    assert "--thermostat csvr" in res["cli_command"]
    assert "--tau-t 100" in res["cli_command"]
    assert "--hmr-qatoms" in res["cli_command"]

    with pytest.raises(ValueError, match="hmr_qatoms"):
        qabfe_service.export_qabfe_batch_bundle(
            {
                "batch_sdf": str(sdf),
                "protein_pdb": str(pdb),
                "out_dir": str(tmp_path / "abfe_batch_bad4fs"),
                "timestep": "4fs",
                "hmr_qatoms": False,
                "dry_run": True,
            }
        )

    batch_data = {
        "targets": [
            {"name": "ligA", "dg_calc_kcal": -8.2, "sem_kcal": 0.2, "dg_exp_kcal": -8.5, "status": "complete"},
            {"name": "ligB", "dg_calc_kcal": -9.5, "sem_kcal": 0.3, "dg_exp_kcal": -9.7, "status": "complete"},
        ]
    }
    rbfe_payload = {
        "edges": [
            {"from": "ligA", "to": "ligB", "ddg_ccc": -1.25, "ddg_bar": -1.20, "active": True},
        ]
    }
    cmp_res = qabfe_service.compare_qabfe_vs_qligfep(batch_data, rbfe_payload)
    assert cmp_res["n_edges"] == 1
    assert cmp_res["pairs"][0]["ddg_abfe_implied_kcal"] == pytest.approx(-1.3)
    fig = qabfe_service.build_abfe_vs_rbfe_figure(cmp_res, theme="light")
    assert len(fig.data) >= 3


# ---------------------------------------------------------------------------
# 6. Benchmark Metrics (1,000-bootstrap) + HTML & CSV Reporting + Layout/Callbacks
# ---------------------------------------------------------------------------


def test_benchmark_metrics_1000_bootstrap_and_reports(tmp_path):
    yt = np.array([-1.5, -0.8, 0.4, 1.2, -0.3])
    yp = np.array([-1.2, -0.9, 0.2, 1.4, -0.1])
    kpis = compute_correlation_kpis(yt, yp)
    for key in ("MUE", "RMSE", "R2", "PEARSON_R", "KTAU", "SPEARMAN", "MCC", "WITHIN_1KCAL", "WITHIN_2KCAL"):
        assert key in kpis and kpis[key]["mle"] is not None

    if has_dash():
        cards = format_kpi_cards(kpis)
        assert len(cards) == 9

    qlig_payload = {
        "project_root": str(tmp_path),
        "edges": [
            {"edge_id": f"E{i}", "from": "A", "to": f"B{i}", "ddg_ccc": float(p), "ddg_exp": float(e), "grade": "GOOD"}
            for i, (e, p) in enumerate(zip(yt, yp))
        ],
        "cycles": [],
    }
    html_out = tmp_path / "qlig.html"
    csv_out = tmp_path / "qlig.csv"
    doc = generate_qligfep_report(qlig_payload, output_path=html_out)
    csv_txt = export_benchmark_csv("qligfep", qlig_payload, output_path=csv_out)
    assert "Benchmark Statistics (1,000-Bootstrap 95% CI)" in doc
    assert "WITHIN_1KCAL" in csv_txt
    assert html_out.is_file() and csv_out.is_file()

    qres_payload = {
        "project_root": str(tmp_path),
        "triage": [{"mutation": f"M{i}", "ddg": float(p), "exp_ddg": float(e), "status": "GOOD"} for i, (e, p) in enumerate(zip(yt, yp))],
    }
    assert "Benchmark Statistics" in generate_qresfep_report(qres_payload)
    assert "WITHIN_2KCAL" in export_benchmark_csv("qresfep", qres_payload)

    qabfe_payload = {
        "batch_root": str(tmp_path),
        "targets": [{"name": f"L{i}", "dg_calc_kcal": float(p), "dg_exp_kcal": float(e), "grade": "good"} for i, (e, p) in enumerate(zip(yt, yp))],
    }
    assert "Benchmark Statistics" in generate_qabfe_report(qabfe_payload)
    assert "MCC" in export_benchmark_csv("qabfe", qabfe_payload)


@pytest.mark.skipif(not has_dash(), reason="Dash not installed")
def test_all_three_tabs_build_and_register_callbacks(tmp_path):
    import dash

    from QligFEP.gui.tabs.qabfe_tab import build_qabfe_tab, register_qabfe_callbacks
    from QligFEP.gui.tabs.qligfep_tab import build_qligfep_tab, register_qligfep_callbacks
    from QligFEP.gui.tabs.qresfep_tab import build_qresfep_tab, register_qresfep_callbacks

    for name, builder, reg in (
        ("qligfep", build_qligfep_tab, register_qligfep_callbacks),
        ("qresfep", build_qresfep_tab, register_qresfep_callbacks),
        ("qabfe", build_qabfe_tab, register_qabfe_callbacks),
    ):
        app = dash.Dash(__name__, suppress_callback_exceptions=True)
        setup_tree = builder(theme="light", mode="setup")
        analyze_tree = builder(theme="light", mode="analyze")
        app.layout = dash.html.Div(children=[*setup_tree, *analyze_tree])
        reg(app)
        assert len(app.callback_map) >= 4, f"Unexpected callback count for {name}"


def test_qligfep_mbar_and_auto_equil_from_energies_npz(tmp_path):
    rep_w = tmp_path / "1.water" / "FEP_A_B" / "298" / "1"
    rep_p = tmp_path / "2.protein" / "FEP_A_B" / "298" / "1"
    for rdir, shift in ((rep_w, 0.5), (rep_p, -0.5)):
        rdir.mkdir(parents=True)
        lams = np.array([[1.0, 0.0], [0.5, 0.5], [0.0, 1.0]], dtype=np.float64)
        rng = np.random.default_rng(7)
        e = np.zeros((3, 40, 2), dtype=np.float64)
        for k in range(3):
            e[k, :, 0] = rng.normal(0.0, 0.2, size=40)
            e[k, :, 1] = shift + rng.normal(0.0, 0.2, size=40)
        np.savez(
            rdir / "energies.npz",
            lambdas=lams,
            EQtot=e,
            N_k=np.array([40, 40, 40], dtype=np.int64),
            kT=np.float64(0.592),
            skip=np.int64(5),
        )

    payload = {
        "project_root": str(tmp_path),
        "nodes_meta": {"A": {}, "B": {}},
        "raw_edges": {
            "FEP_A_B": {
                "edge_id": "FEP_A_B",
                "from": "A",
                "to": "B",
                "protocol": "eq",
                "1.water": {
                    "exists": True,
                    "fep_stage": None,
                    "temperature": "298",
                    "n_expected": 1,
                    "replicates": [{"replicate": 1, "rep_dir": str(rep_w)}],
                    "FEP_result": {m: {"energies": [0.0]} for m in ("dG", "dGf", "dGr", "dGos", "dGbar")},
                },
                "2.protein": {
                    "exists": True,
                    "fep_stage": None,
                    "temperature": "298",
                    "n_expected": 1,
                    "replicates": [{"replicate": 1, "rep_dir": str(rep_p)}],
                    "FEP_result": {m: {"energies": [0.0]} for m in ("dG", "dGf", "dGr", "dGos", "dGbar")},
                },
            }
        },
    }
    mbar_res = qligfep_service.recompute_with_exclusions(payload, estimator="mbar", auto_equil=True)
    pybar_res = qligfep_service.recompute_with_exclusions(payload, estimator="bar_python", auto_equil=False)
    assert mbar_res["edges"][0]["ddg_bar"] is not None
    assert pybar_res["edges"][0]["ddg_bar"] is not None
    assert mbar_res["analysis_options"] == {"estimator": "mbar", "auto_equil": True, "cycle_closure": "mle"}


@pytest.mark.skipif(not has_dash(), reason="Dash not installed")
def test_qligfep_4fs_thermostat_sync_callback():
    import dash

    from QligFEP.gui.tabs.qligfep_tab import build_qligfep_tab, register_qligfep_callbacks

    app = dash.Dash(__name__, suppress_callback_exceptions=True)
    app.layout = dash.html.Div(children=build_qligfep_tab(theme="light", mode="setup"))
    register_qligfep_callbacks(app)
    key = next(k for k in app.callback_map if "qlig-thermostat.value" in k)
    cb = app.callback_map[key]["callback"].__wrapped__
    assert cb("4fs") == ("csvr", 100.0)


def test_live_f1_to_f4_signature_contracts(tmp_path, monkeypatch):
    # F1: MembranePrepConfig dataclass path
    pdb = tmp_path / "rec.pdb"
    pdb.write_text("ATOM      1  CA  ALA A   1       0.000   0.000   0.000\nEND\n", encoding="utf-8")
    f1_mod = types.ModuleType("QligFEP.pipeline.membrane_prep")
    seen_cfg = []

    class _Cfg:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    def _run_cfg(cfg):
        seen_cfg.append(cfg.kwargs)
        out = Path(cfg.kwargs["out_dir"]) / "system_membrane.pdb"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text("END\n", encoding="utf-8")
        return {"pdb_path": str(out)}

    f1_mod.MembranePrepConfig = _Cfg
    f1_mod.run_membrane_prep = _run_cfg
    monkeypatch.setitem(sys.modules, "QligFEP.pipeline.membrane_prep", f1_mod)
    res_f1 = membrane_service.run_membrane_prep_service(
        {"backend": "openmm", "input_path": str(pdb), "out_dir": str(tmp_path / "f1_out"), "water_model": "OPC3"},
        dry_run=False,
    )
    assert res_f1["executed"] is True and seen_cfg[0]["water_model"] == "OPC3"

    # F2: Nested {"metrics": ...} schema from QligFEP.benchmark_metrics
    f2_mod = types.ModuleType("QligFEP.benchmark_metrics")

    def _fake_bm(y_true, y_pred, **kwargs):
        return {
            "n": len(y_true),
            "metrics": {
                "mue": {"value": 0.42, "ci_low": 0.21, "ci_high": 0.65},
                "rmse": {"value": 0.55, "ci_low": 0.30, "ci_high": 0.80},
                "r2": {"value": 0.81, "ci_low": 0.60, "ci_high": 0.95},
                "pearson_r": {"value": 0.90, "ci_low": 0.75, "ci_high": 0.98},
                "kendall_tau": {"value": 0.71, "ci_low": 0.50, "ci_high": 0.92},
                "spearman_rho": {"value": 0.85, "ci_low": 0.65, "ci_high": 0.96},
                "mcc": {"value": 0.78, "ci_low": 0.55, "ci_high": 0.95},
                "within_1kcal": {"value": 0.80, "ci_low": 0.60, "ci_high": 1.00},
                "within_2kcal": {"value": 1.00, "ci_low": 0.90, "ci_high": 1.00},
            },
        }

    f2_mod.compute_benchmark_metrics = _fake_bm
    monkeypatch.setitem(sys.modules, "QligFEP.benchmark_metrics", f2_mod)
    kpis = compute_correlation_kpis(np.array([-1.0, 0.5, 1.2]), np.array([-0.8, 0.4, 1.0]))
    assert kpis["source"] == "QligFEP.benchmark_metrics"
    assert kpis["MUE"]["mle"] == pytest.approx(0.42)
    assert kpis["WITHIN_1KCAL"]["mle"] == pytest.approx(80.0)

    # F3: alascan_cli.plan_alanine_scan keyword alignment
    f3_mod = types.ModuleType("QligFEP.CLI.alascan_cli")
    seen_ala = []

    def _plan_ala(pdb_path, **kwargs):
        seen_ala.append((str(pdb_path), kwargs))
        return {"selected_residues": [10, 12], "mutations": ["TYR10ALA", "ASP12ALA"]}

    f3_mod.plan_alanine_scan = _plan_ala
    monkeypatch.setitem(sys.modules, "QligFEP.CLI.alascan_cli", f3_mod)
    ala = qresfep_service.generate_alanine_scan(
        pdb_path=str(pdb),
        chain="A",
        distance_cutoff=6.0,
        anchor_resname="LIG",
    )
    assert ala["source"] == "alascan_cli"
    assert seen_ala[0][1]["ligand_resname"] == "LIG"
    assert seen_ala[0][1]["skip_residues"] == ("ALA", "CYX", "GLY", "PRO")

    # F4: qabfe_batch.run_qabfe_batch keyword alignment (ligands=...)
    f4_mod = types.ModuleType("QligFEP.pipeline.qabfe_batch")
    seen_batch = []

    def _run_batch(ligands=None, **kwargs):
        seen_batch.append((str(ligands), kwargs))
        return {"ok": True}

    f4_mod.run_qabfe_batch = _run_batch
    monkeypatch.setitem(sys.modules, "QligFEP.pipeline.qabfe_batch", f4_mod)
    sdf = tmp_path / "ligs.sdf"
    sdf.write_text("M1\n\n\n  0  0  0  0  0  0  0  0  0  0999 V2000\nM  END\n$$$$\n", encoding="utf-8")
    b_res = qabfe_service.export_qabfe_batch_bundle(
        {
            "batch_sdf": str(sdf),
            "protein_pdb": str(pdb),
            "out_dir": str(tmp_path / "f4_out"),
            "forcefield": "AMBER14sb",
            "dry_run": False,
        }
    )
    assert b_res["source"] == "qabfe_batch"
    assert seen_batch[0][0] == str(sdf)


