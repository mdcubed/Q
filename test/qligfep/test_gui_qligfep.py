"""Comprehensive tests for QligFEP GUI Phase 2 & Phase 3 service, components, and tab."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from QligFEP.gui.components.corr_plot import (
    build_correlation_figure,
    build_publication_figure,
    classify_quadrants,
    compute_correlation_kpis,
)
from QligFEP.gui.components.edge_drawer import (
    build_edge_3d_payload,
    build_neq_work_kde_figure,
    build_replicate_strip_figure,
    build_side_by_side_profiles_figure,
    build_window_energy_breakdown_figure,
)
from QligFEP.gui.components.graph_view import (
    build_cytoscape_elements,
    build_cytoscape_stylesheet,
    build_network_fallback_figure,
)
from QligFEP.gui.services.qligfep_service import (
    affinity_to_dg_kcal,
    build_perturbation_network,
    compute_ligand_overview,
    export_qligfep_bundle,
    generate_qligfep_resubmit,
    load_qligfep_project,
    mutate_network_edge,
    preview_restraint_mapping_3d,
    recompute_with_exclusions,
)
from QligFEP.gui.tabs.qligfep_tab import (
    build_ag_grid_column_defs,
    filter_edge_triage_rows,
    format_edge_triage_rows,
)


def _write_qfep_out(
    path: Path,
    *,
    bar_total: float,
    hysteresis: float = 0.2,
    error_text: str | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if error_text:
        path.write_text(error_text + "\n", encoding="utf-8")
        return

    half_bar = 0.5 * bar_total
    half_fwd = 0.5 * (bar_total + 0.5 * hysteresis)
    half_rev = -0.5 * (bar_total - 0.5 * hysteresis)
    d_mid = 0.5 * (half_fwd - half_rev)
    lines = [
        "# Part 0: Average energies for all states in all files",
        f"md_1.en  1  1000  1.000000  -10.0  1.0  2.0  3.0  0.5  -5.0  -2.0  -1.0  -0.5  -2.0  -0.4  -3.0  -1.0  0.10",
        f"md_2.en  1  1000  0.500000  -11.0  1.1  2.0  3.0  0.5  -5.5  -2.2  -1.1  -0.5  -2.0  -0.4  -3.0  -1.0  0.12",
        f"md_3.en  1  1000  0.000000  -12.0  1.2  2.0  3.0  0.5  -6.0  -2.4  -1.2  -0.5  -2.0  -0.4  -3.0  -1.0  0.15",
        "",
        "# Part 1: Free energy perturbation summary:",
        "# lambda(1)      dGf sum(dGf)      dGr sum(dGr)     <dG>",
        f"   1.000000     0.000     0.000  {half_rev:8.3f}  {2 * half_rev:8.3f}     0.000",
        f"   0.500000  {half_fwd:8.3f}  {half_fwd:8.3f}  {half_rev:8.3f}  {half_rev:8.3f}  {d_mid:8.3f}",
        f"   0.000000  {half_fwd:8.3f}  {2 * half_fwd:8.3f}     0.000     0.000  {2 * d_mid:8.3f}",
        "",
        "# Part 5: Overlap sampling Lu et al:",
        "# lambda(1)      dG    sum(dG)",
        "   1.000000     0.000     0.000",
        f"   0.500000  {half_bar:8.3f}  {half_bar:8.3f}",
        f"   0.000000  {half_bar:8.3f}  {bar_total:8.3f}",
        "",
        "# Part 6: BAR Bennet:",
        "# lambda(1)      dG    sum(dG)",
        "   1.000000     0.000     0.000",
        f"   0.500000  {half_bar:8.3f}  {half_bar:8.3f}",
        f"   0.000000  {half_bar:8.3f}  {bar_total:8.3f}",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _make_qligfep_eq_project(root: Path) -> Path:
    mapping = {
        "nodes": [
            {"id": "lig1", "dGexpt": -9.0, "smiles": "c1ccccc1C"},
            {"id": "lig2", "dGexpt": -8.0, "smiles": "c1ccccc1CC"},
            {"id": "lig3", "dGexpt": -7.2, "smiles": "c1ccccc1O"},
        ],
        "edges": [
            {"from": "lig1", "to": "lig2", "ddGexpt": 1.0, "same_charge": True},
            {"from": "lig2", "to": "lig3", "ddGexpt": 0.8, "same_charge": True},
            {"from": "lig1", "to": "lig3", "ddGexpt": 1.8, "same_charge": True},
        ],
    }
    root.mkdir(parents=True, exist_ok=True)
    (root / "mapping.json").write_text(json.dumps(mapping, indent=2), encoding="utf-8")

    # Edge 1 (GOOD): water ~ 2.0, protein ~ 3.0 -> ddG ~ +1.0, low hyst
    for leg, val in (("1.water", 2.0), ("2.protein", 3.0)):
        edir = root / leg / "FEP_lig1_lig2"
        (edir / "inputfiles").mkdir(parents=True, exist_ok=True)
        (edir / "inputfiles" / "runILF.sh").write_text(
            "#!/bin/bash\n#SBATCH --array=1-3\ntemperatures=(298)\nseeds=(11 22 33)\n",
            encoding="utf-8",
        )
        for rep in (1, 2, 3):
            (edir / "inputfiles" / f"md_{rep}.inp").write_text("steps 100\n", encoding="utf-8")
            _write_qfep_out(edir / "FEP1" / "298" / str(rep) / "qfep.out", bar_total=val + 0.05 * (rep - 2), hysteresis=0.15)
            (edir / f"slurm.run{rep}.100.out").write_text(
                f"#    Runtime: 0h:1m:0s\n#    Random seed: {rep * 11}\n#    Replicate Number: {rep}\n#    Exit status: 0\n",
                encoding="utf-8",
            )

    # Edge 2 (FAIR): 3 reps in water (rep 3 crashed), 3 reps in protein with moderate hysteresis (0.75)
    for leg, val, hyst in (("1.water", 1.0, 0.25), ("2.protein", 1.9, 0.75)):
        edir = root / leg / "FEP_lig2_lig3"
        (edir / "inputfiles").mkdir(parents=True, exist_ok=True)
        (edir / "inputfiles" / "runILF.sh").write_text(
            "#!/bin/bash\n#SBATCH --array=1-3\ntemperatures=(298)\nseeds=(41 42 43)\n",
            encoding="utf-8",
        )
        for rep in (1, 2, 3):
            (edir / "inputfiles" / f"md_{rep}.inp").write_text("steps 100\n", encoding="utf-8")
            _write_qfep_out(edir / "FEP1" / "298" / str(rep) / "qfep.out", bar_total=val, hysteresis=hyst)
            if leg == "1.water" and rep == 3:
                (edir / f"slurm.run{rep}.200.out").write_text(
                    "qdyn ended abnormally\n#    Replicate Number: 3\n#    Exit status: 1\n",
                    encoding="utf-8",
                )
            else:
                (edir / f"slurm.run{rep}.200.out").write_text(
                    f"#    Runtime: 0h:2m:0s\n#    Random seed: {40 + rep}\n#    Replicate Number: {rep}\n#    Exit status: 0\n",
                    encoding="utf-8",
                )

    # Edge 3 (FAILED): protein has only 1 valid rep (rep 2 errored, rep 3 missing)
    for leg, val in (("1.water", 1.5), ("2.protein", 3.1)):
        edir = root / leg / "FEP_lig1_lig3"
        (edir / "inputfiles").mkdir(parents=True, exist_ok=True)
        (edir / "inputfiles" / "runILF.sh").write_text(
            "#!/bin/bash\n#SBATCH --array=1-3\ntemperatures=(298)\nseeds=(51 52 53)\n",
            encoding="utf-8",
        )
        for rep in (1, 2, 3):
            (edir / "inputfiles" / f"md_{rep}.inp").write_text("steps 100\n", encoding="utf-8")
        _write_qfep_out(edir / "FEP1" / "298" / "1" / "qfep.out", bar_total=val, hysteresis=0.2)
        if leg == "1.water":
            _write_qfep_out(edir / "FEP1" / "298" / "2" / "qfep.out", bar_total=val, hysteresis=0.2)
            _write_qfep_out(edir / "FEP1" / "298" / "3" / "qfep.out", bar_total=val, hysteresis=0.2)
        else:
            _write_qfep_out(edir / "FEP1" / "298" / "2" / "qfep.out", bar_total=val, error_text="ERROR: fatal")
            (edir / "FEP1" / "298" / "3").mkdir(parents=True, exist_ok=True)
    return root


def test_qligfep_eq_loader_cache_exclusions_and_resubmit(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "dash", None)
    proj = _make_qligfep_eq_project(tmp_path / "eq_proj")

    data = load_qligfep_project(proj, use_cache=True)
    assert data["ccc_summary"]["n_active_edges"] == 3
    assert (proj / ".qfep_gui_cache").is_dir()

    by_edge = {e["edge_id"]: e for e in data["edges"]}
    assert by_edge["FEP_lig1_lig2"]["grade"] == "GOOD"
    assert by_edge["FEP_lig1_lig2"]["color"] == "#028E99"
    assert by_edge["FEP_lig2_lig3"]["grade"] == "FAIR"
    assert by_edge["FEP_lig2_lig3"]["color"] == "#EA6302"
    assert by_edge["FEP_lig2_lig3"]["water_n_failed"] == 1
    assert by_edge["FEP_lig1_lig3"]["grade"] == "FAILED"
    assert by_edge["FEP_lig1_lig3"]["color"] == "#C13536"
    assert len(data["cycles"]) == 1

    # 2D depictions populated via RDKit
    assert data["depictions"]["lig1"].startswith("data:image/svg+xml;base64,")

    # Quick triage filters
    assert {e["edge_id"] for e in filter_edge_triage_rows(data["edges"], "needs_resubmit")} == {
        "FEP_lig2_lig3",
        "FEP_lig1_lig3",
    }
    assert {e["edge_id"] for e in filter_edge_triage_rows(data["edges"], "high_hysteresis")} == {
        "FEP_lig2_lig3"
    }
    assert len(format_edge_triage_rows(data["edges"])) == 3
    col_defs = build_ag_grid_column_defs()
    assert len(col_defs) == 8
    assert [c["headerName"] for c in col_defs] == [
        "Edge",
        "ΔΔG calc (kcal/mol)",
        "Exp",
        "Error",
        "Hyst. (kcal/mol)",
        "Cycle err. (kcal/mol)",
        "Reps (W · P)",
        "Status",
    ]

    # Non-destructive edge exclusion removes cycle & recomputes CCC cleanly
    excl = recompute_with_exclusions(data, excluded_edges={"FEP_lig1_lig3"})
    assert excl["ccc_summary"]["n_active_edges"] == 2
    assert excl["ccc_summary"]["n_excluded_edges"] == 1
    assert excl["cycles"] == []

    # Targeted resubmission script for failed edge
    resub = generate_qligfep_resubmit(data, ["FEP_lig1_lig3"], strategy="failed", mode="slurm")
    assert (proj / "resubmit_selected.sh").is_file()
    assert "--array=2-3" in resub["script_text"]

    # Cache reload works transparently
    reloaded = load_qligfep_project(proj, use_cache=True)
    assert len(reloaded["edges"]) == 3


def test_qligfep_neq_loader_and_plots(tmp_path):
    proj = tmp_path / "neq_proj"
    proj.mkdir(parents=True, exist_ok=True)
    (proj / "mapping.json").write_text(
        json.dumps({"nodes": [{"id": "a"}, {"id": "b"}], "edges": [{"from": "a", "to": "b", "ddGexpt": 0.5}]}),
        encoding="utf-8",
    )
    for leg, fwd_works, rev_works in (
        ("1.water", [1.1, 1.2, 1.0, 1.3], [-1.0, -1.1, -0.95, -1.2]),
        ("2.protein", [1.7, 1.8, 1.6, 1.9], [-1.55, -1.6, -1.5, -1.7]),
    ):
        edir = proj / leg / "FEP_a_b"
        (edir / "inputfiles").mkdir(parents=True, exist_ok=True)
        (edir / "inputfiles" / "run_neq.sh").write_text("#!/bin/bash\n", encoding="utf-8")
        for rep in (1, 2):
            rdir = edir / "FEP1" / "298" / str(rep)
            rdir.mkdir(parents=True, exist_ok=True)
            for idx, w in enumerate(fwd_works, start=1):
                (rdir / f"neq_1_{idx}.log").write_text(
                    f"At step 100, work accumulated was {w:.3f} kcal/mol\nQdun terminated normally.\n",
                    encoding="utf-8",
                )
            for idx, w in enumerate(rev_works, start=1):
                (rdir / f"neq_0_{idx}.log").write_text(
                    f"At step 100, work accumulated was {w:.3f} kcal/mol\nQdun terminated normally.\n",
                    encoding="utf-8",
                )
        # Add 1 crashed/incomplete NEQ switch in water rep 1
        if leg == "1.water":
            (edir / "FEP1" / "298" / "1" / "neq_1_99.log").write_text("SHAKE failure\n", encoding="utf-8")

    data = load_qligfep_project(proj, use_cache=False)
    edge = data["edges"][0]
    assert edge["protocol"] == "neq"
    assert edge["ddg_neq"] is not None
    raw_edge = data["raw_edges"]["FEP_a_b"]
    assert raw_edge["1.water"]["neq_works"]["counts"]["failed"] == 1
    fig_kde = build_neq_work_kde_figure(raw_edge, leg="2.protein")
    assert len(fig_kde.data) >= 4


def test_graph_edge_drawer_and_corr_publication_figures(tmp_path):
    proj = _make_qligfep_eq_project(tmp_path / "viz_proj")
    data = load_qligfep_project(proj, use_cache=False)

    # Cytoscape elements & cycle highlighter across label modes
    cyc = data["cycles"][0]["cycle"]
    for mode in ("bar", "ccc", "exp", "hysteresis", "reps", "summary"):
        elems = build_cytoscape_elements(data, label_mode=mode, highlighted_cycle=cyc)
        edge_elems = [e for e in elems if "source" in e["data"]]
        assert all(e["data"]["label"] for e in edge_elems)
        assert any("cycle-highlight" in e["classes"] for e in edge_elems)

    stylesheet = build_cytoscape_stylesheet(theme="dark")
    assert any(rule["selector"] == "edge.cycle-highlight" for rule in stylesheet)
    fig_net = build_network_fallback_figure(data, label_mode="ccc", highlighted_cycle=cyc)
    assert len(fig_net.data) >= 4

    # Edge Deep-Dive Plotly figures
    raw_edge = data["raw_edges"]["FEP_lig1_lig2"]
    nodes_lookup = {n["node_id"]: n for n in data["nodes"]}
    fig_prof = build_side_by_side_profiles_figure(raw_edge, show_replicates=True)
    fig_energy = build_window_energy_breakdown_figure(raw_edge, leg="2.protein")
    fig_strip = build_replicate_strip_figure(raw_edge)
    scene_3d = build_edge_3d_payload(raw_edge, nodes_lookup)
    assert len(fig_prof.data) >= 6
    assert len(fig_energy.data) >= 4
    assert len(fig_strip.data) >= 1
    assert scene_3d["n_restrained_atoms"] >= 6

    # Correlation plots + bootstrap KPIs + quadrants + publication mode
    kpis = compute_correlation_kpis([-9.0, -8.0, -7.2], [-8.9, -7.9, -7.3], nbootstrap=100)
    assert set(("RMSE", "MUE", "KTAU", "SPEARMAN", "R2")).issubset(kpis.keys())
    assert classify_quadrants([-9.0, -6.0], [-8.5, -5.5], -7.5, -7.5) == {"TP": 1, "FP": 0, "TN": 1, "FN": 0}

    fig_ddg, _ = build_correlation_figure(data, kind="ddg", estimator="CCC-BAR", show_ols=True, show_quadrants=True)
    fig_dg, _ = build_correlation_figure(data, kind="dg", theme="dark")
    assert len(fig_ddg.data) >= 4
    assert len(fig_dg.data) >= 4

    pub = build_publication_figure(fig_dg)
    assert pub.layout.paper_bgcolor == "#FFFFFF"
    assert pub.layout.plot_bgcolor == "#FFFFFF"
    assert "Arial" in pub.layout.font.family


def test_mode_a_overview_network_restraint_and_bundle_export(tmp_path):
    pdir = tmp_path / "params"
    pdir.mkdir()
    (pdir / "tol.lib").write_text("{tol}\n", encoding="utf-8")
    (pdir / "tol.prm").write_text("* tol\n", encoding="utf-8")

    ligs = [
        {"name": "tol", "smiles": "Cc1ccccc1"},
        {"name": "pho", "smiles": "Oc1ccccc1"},
        {"name": "chl", "smiles": "Clc1ccccc1"},
    ]
    dg_10nm = affinity_to_dg_kcal(10.0, "nM")
    assert pytest.approx(dg_10nm, abs=0.2) == -10.9

    overview = compute_ligand_overview(ligs, param_dir=pdir, exp_affinities={"tol": (10.0, "nM")})
    by_name = {r["name"]: r for r in overview}
    assert by_name["tol"]["param_ready"] is True
    assert by_name["tol"]["param_badge"] == "✓ Ready"
    assert by_name["pho"]["param_ready"] is False
    assert by_name["pho"]["param_badge"] == "▲ Missing .lib/.prm"
    assert by_name["tol"]["depiction_uri"].startswith("data:image/svg+xml;base64,")

    net = build_perturbation_network(overview, method="mcs", cycle_closure=True)
    assert len(net["edges"]) >= 2
    net_del = mutate_network_edge(net, "delete", net["edges"][0]["from"], net["edges"][0]["to"])
    assert len(net_del["edges"]) == len(net["edges"]) - 1
    net_add = mutate_network_edge(net_del, "add", net["edges"][0]["from"], net["edges"][0]["to"])
    assert len(net_add["edges"]) == len(net["edges"])

    restraint = preview_restraint_mapping_3d(ligs[0], ligs[1], sphere_center=(1.0, 2.0, 3.0), sphere_radius=25.0)
    assert restraint["n_restrained_atoms"] == 6
    assert restraint["viewer_spec"]["sphere_radius"] == 25.0

    bundle_dir = tmp_path / "exported_bundle"
    out = export_qligfep_bundle(
        bundle_dir,
        net_add,
        {"cluster": "ILF_SERIAL", "timestep": "3fs", "replicates": 5, "windows": 11},
        dry_run=True,
    )
    assert Path(out["mapping_json"]).is_file()
    assert Path(out["submit_all"]).is_file()
    assert Path(out["qfep_project_json"]).is_file()
    loaded = load_qligfep_project(bundle_dir, use_cache=False)
    assert loaded["discovery"]["workflow"] == "qligfep"


def _walk_components(node):
    if node is None or isinstance(node, (str, int, float, bool)):
        return
    yield node
    children = getattr(node, "children", None)
    if isinstance(children, (list, tuple)):
        for ch in children:
            for sub in _walk_components(ch):
                yield sub
    elif children is not None:
        for sub in _walk_components(children):
            yield sub


def _find_comp(root, comp_id):
    for comp in _walk_components(root):
        if getattr(comp, "id", None) == comp_id:
            return comp
    return None


def test_phase3_status_reason_and_results_template(tmp_path):
    from QligFEP.gui.services.qligfep_service import status_reason
    from QligFEP.gui.tabs.qligfep_tab import (
        EQ_ESTIMATORS,
        NEQ_ESTIMATORS,
        build_qligfep_tab,
    )

    assert status_reason({"reasons": ["high_hysteresis(2.29>1.00)"]}) == "hysteresis 2.29 kcal/mol (limit 1.00)"
    assert status_reason({"reasons": ["water_partial_failures(2/3)"]}) == "1 failed replicate (water)"
    assert status_reason({"reasons": ["input_mismatch"]}) == "input mismatch between legs"
    assert status_reason({"reasons": ["missing_outputs"]}) == "missing outputs"

    proj = _make_qligfep_eq_project(tmp_path / "eq_tpl")
    root = build_qligfep_tab(theme="light", mode="analyze", project_state={"workflow": "qligfep", "path": str(proj)})
    rendered = repr(root)

    # Uses results_layout.py builders & removes old v2 furniture
    for expected in (
        "qlig-summary-strip",
        "qlig-estimator-select",
        "qlig-results-split",
        "qlig-analyze-graph",
        "qlig-triage-grid",
        "qlig-status-filter",
        "qlig-bulk-bar",
        "qlig-correlation-card",
        "qlig-corr-ddg-plot",
        "qlig-corr-dg-plot",
        "qlig-detail-drawer",
        "qlig-resub-modal",
    ):
        assert _find_comp(root, expected) is not None, expected

    for removed in (
        "md3-section-index",
        "md3-sticky-inspector",
        "qlig-exclude-edges",
        "qlig-exclude-nodes",
        "qlig-inspect-edge-select",
        "qlig-kpi-strip",
        "qlig-pub-export-btn",
        "qlig-write-resubmit-btn",
        "qlig-footer-readout",
    ):
        assert removed not in rendered, removed

    # Protocol-aware estimators + zero-count status chips hidden + nonzero flags only
    est_dd = _find_comp(root, "qlig-estimator-select")
    assert est_dd.options == EQ_ESTIMATORS
    assert est_dd.value == "CCC-BAR"
    status_radio = _find_comp(root, "qlig-status-filter")
    assert [o["value"] for o in status_radio.options] == ["all", "bad", "fair", "good"]

    # Cytoscape analyze node labels show node ID only (no ΔG/Exp text crammed in canvas) & >= 12px font
    data = load_qligfep_project(proj, use_cache=False)
    elems = build_cytoscape_elements(data, label_mode="calc", mode="analyze")
    node_elems = [e for e in elems if "source" not in e["data"]]
    assert all("\n" not in e["data"]["label"] for e in node_elems)
    assert all("ΔG" not in e["data"]["label"] for e in node_elems)
    sheet = build_cytoscape_stylesheet(mode="analyze")
    node_rule = next(r for r in sheet if r["selector"] == "node")
    assert int(node_rule["style"]["font-size"].replace("px", "")) >= 12

    # Empty experimental data moves CTA to summary strip cleanly, zero empty correlation card or axes
    empty_root = build_qligfep_tab(theme="light", mode="analyze")
    assert _find_comp(empty_root, "qlig-corr-empty") is not None
    assert _find_comp(empty_root, "qlig-corr-ddg-plot") is None
    assert _find_comp(empty_root, "qlig-add-exp-csv-btn") is not None
    assert "No experimental data" in repr(_find_comp(empty_root, "qlig-summary-strip"))

    # NEQ protocol uses NEQ-BAR estimator
    neq_proj = tmp_path / "neq_tpl"
    neq_proj.mkdir()
    (neq_proj / "mapping.json").write_text(
        json.dumps({"nodes": [{"id": "a"}, {"id": "b"}], "edges": [{"from": "a", "to": "b"}]}),
        encoding="utf-8",
    )
    for leg in ("1.water", "2.protein"):
        rdir = neq_proj / leg / "FEP_a_b" / "FEP1" / "298" / "1"
        rdir.mkdir(parents=True)
        (rdir / "neq_1_1.log").write_text("At step 10, work accumulated was 1.0 kcal/mol\nQdun terminated normally.\n", encoding="utf-8")
        (rdir / "neq_0_1.log").write_text("At step 10, work accumulated was -0.9 kcal/mol\nQdun terminated normally.\n", encoding="utf-8")
    neq_root = build_qligfep_tab(theme="light", mode="analyze", project_state={"workflow": "qligfep", "path": str(neq_proj)})
    neq_est = _find_comp(neq_root, "qlig-estimator-select")
    assert neq_est.options == NEQ_ESTIMATORS
    assert neq_est.value == "NEQ-BAR"


def test_phase3_lazy_drawer_tabs_and_callbacks(tmp_path, monkeypatch):
    dash = pytest.importorskip("dash")
    from QligFEP.gui.components.edge_drawer import build_qlig_drawer_tab_body
    from QligFEP.gui.tabs import qligfep_tab as tab_mod

    proj = _make_qligfep_eq_project(tmp_path / "cb_proj")
    data = load_qligfep_project(proj, use_cache=False)
    raw_edge = data["raw_edges"]["FEP_lig1_lig2"]
    nodes_lookup = {n["node_id"]: n for n in data["nodes"]}

    # Lazy drawer tabs render only the requested tab and label leg badges as "Leg status"
    conv_body = build_qlig_drawer_tab_body(raw_edge, nodes_lookup, active_tab="convergence")
    assert "Leg status" in repr(conv_body)
    assert "qlig-drawer-profile-graph" in repr(conv_body)
    assert "qlig-drawer-energy-graph" not in repr(conv_body)

    win_body = build_qlig_drawer_tab_body(raw_edge, nodes_lookup, active_tab="windows")
    assert "qlig-drawer-energy-graph" in repr(win_body)

    rep_body = build_qlig_drawer_tab_body(raw_edge, nodes_lookup, active_tab="replicates")
    assert "qlig-drawer-rep-graph" in repr(rep_body)

    # WebGL fallback when dash_molstar is unavailable
    import QligFEP.gui as gui_pkg

    orig_get = gui_pkg.get_dash_modules
    def _no_molstar():
        mods = dict(orig_get())
        mods["dash_molstar"] = None
        return mods

    monkeypatch.setattr("QligFEP.gui.components.edge_drawer.get_dash_modules", _no_molstar)
    struct_body = build_qlig_drawer_tab_body(raw_edge, nodes_lookup, active_tab="structure")
    assert "3D view needs WebGL" in repr(struct_body)

    # Linked selection & drawer stepping callbacks
    assert tab_mod.resolve_selected_edge_from_trigger("qlig-analyze-graph", {"data": {"edge_id": "FEP_lig1_lig2"}}, data) == "FEP_lig1_lig2"
    assert tab_mod.resolve_selected_edge_from_trigger("qlig-corr-ddg-plot", {"points": [{"customdata": "FEP_lig2_lig3"}]}, data) == "FEP_lig2_lig3"
    assert tab_mod.resolve_selected_edge_from_trigger("qlig-corr-dg-plot", {"points": [{"customdata": "lig1"}]}, data) in {
        "FEP_lig1_lig2",
        "FEP_lig1_lig3",
    }

    app = dash.Dash(__name__, suppress_callback_exceptions=True)
    tab_mod.register_qligfep_callbacks(app)
    sel_key = next(k for k in app.callback_map if k.startswith("md3-selected-edge-store."))
    sel_cb = app.callback_map[sel_key]["callback"].__wrapped__
    mods = next(c.cell_contents for c in sel_cb.__closure__ if isinstance(c.cell_contents, dict) and "callback_context" in c.cell_contents)
    real_ctx = mods["callback_context"]
    order = ["FEP_lig1_lig2", "FEP_lig2_lig3", "FEP_lig1_lig3"]
    try:
        mods["callback_context"] = type("Ctx", (), {"triggered": [{"prop_id": "qlig-drawer-next-btn.n_clicks", "value": 1}]})()
        # args: map, table, corr, prev, next, close, project_trig, state_payload, state_current, state_order, [virtualRowData]
        n_inputs = 7
        dummy_inputs = [None] * n_inputs
        dummy_inputs[4] = 1
        states = [data, "FEP_lig1_lig2", order] + ([None] if tab_mod.dag is not None else [])
        assert sel_cb(*(dummy_inputs + states)) == "FEP_lig2_lig3"

        mods["callback_context"] = type("Ctx", (), {"triggered": [{"prop_id": "qlig-drawer-prev-btn.n_clicks", "value": 1}]})()
        dummy_inputs = [None] * n_inputs
        dummy_inputs[3] = 1
        assert sel_cb(*(dummy_inputs + states)) == "FEP_lig1_lig3"

        mods["callback_context"] = type("Ctx", (), {"triggered": [{"prop_id": "qlig-drawer-close-btn.n_clicks", "value": 1}]})()
        dummy_inputs = [None] * n_inputs
        dummy_inputs[5] = 1
        assert sel_cb(*(dummy_inputs + states)) is None
    finally:
        mods["callback_context"] = real_ctx
