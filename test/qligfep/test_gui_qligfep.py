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
    assert len(build_ag_grid_column_defs()) >= 10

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
