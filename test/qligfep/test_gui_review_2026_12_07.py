"""Regression and CLI-parser tests for CODE_REVIEW_2026-12-07 items C1-C7."""

from __future__ import annotations

import json
import shlex
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import pytest

SRC_DIR = Path(__file__).resolve().parents[2] / "src"
REPO_ROOT = Path(__file__).resolve().parents[2]
DEMO_BATCH_DIR = REPO_ROOT.parent / "gui_demo_data" / "05_qabfe_eq_batch"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


def _walk_components(node: Any):
    if node is None:
        return
    if isinstance(node, (list, tuple)):
        for item in node:
            yield from _walk_components(item)
        return
    yield node
    ch = getattr(node, "children", None)
    if ch is not None:
        yield from _walk_components(ch)


def _collect_text(node: Any) -> str:
    parts: List[str] = []
    for item in _walk_components(node):
        if isinstance(item, str):
            parts.append(item)
        elif hasattr(item, "children") and isinstance(getattr(item, "children", None), str):
            parts.append(item.children)
    return " ".join(parts)


def _find_by_id(node: Any, comp_id: str) -> Any:
    for item in _walk_components(node):
        if getattr(item, "id", None) == comp_id:
            return item
    return None


def _has_dash() -> bool:
    try:
        import dash  # noqa: F401

        return True
    except ImportError:
        return False


def _write_minimal_pdb(path: Path, resname: str = "LIG") -> None:
    path.write_text(
        f"ATOM      1  CA  ALA A   1       1.000   2.000   3.000  1.00  0.00           C\n"
        f"HETATM    2  C1  {resname:<3s} L   1       0.000   0.000   0.000  1.00  0.00           C\n"
        f"HETATM    3  C2  {resname:<3s} L   1       1.400   0.000   0.000  1.00  0.00           C\n"
        "END\n",
        encoding="utf-8",
    )


def _write_minimal_sdf(path: Path, names: Optional[List[str]] = None) -> None:
    names = names or ["lig_a", "lig_b"]
    blocks: List[str] = []
    for nm in names:
        blocks.append(
            f"{nm}\n"
            "  QFEPTest\n\n"
            "  2  1  0  0  0  0  0  0  0  0999 V2000\n"
            "    0.0000    0.0000    0.0000 C   0  0  0  0  0  0\n"
            "    1.4000    0.0000    0.0000 C   0  0  0  0  0  0\n"
            "  1  2  1  0\n"
            "M  END\n"
            "> <r_exp_dg>\n"
            "-7.50\n\n"
            "$$$$\n"
        )
    path.write_text("".join(blocks), encoding="utf-8")


# ---------------------------------------------------------------------------
# C1 + CLI argparse round-trip tests
# ---------------------------------------------------------------------------


def test_c1_qabfe_batch_cli_forwards_flags_and_parses(tmp_path: Path, monkeypatch):
    from QligFEP.CLI import qabfe_cli
    from QligFEP.gui.services import qabfe_service as svc

    sdf = tmp_path / "batch.sdf"
    prot = tmp_path / "prot.pdb"
    water = tmp_path / "water.pdb"
    _write_minimal_sdf(sdf, ["benz", "tol"])
    _write_minimal_pdb(prot)
    _write_minimal_pdb(water, "HOH")

    # 4fs without hmr_qatoms=True must raise cleanly
    with pytest.raises(ValueError, match="hmr_qatoms"):
        svc.export_qabfe_batch_bundle(
            {
                "batch_sdf": str(sdf),
                "protein_pdb": str(prot),
                "out_dir": str(tmp_path / "bad_4fs"),
                "timestep": "4fs",
                "hmr_qatoms": False,
                "dry_run": True,
            }
        )

    with pytest.raises(ValueError, match="hmr_qatoms"):
        svc.build_qabfe_config(
            {
                "ligand_path": str(sdf),
                "protein_pdb": str(prot),
                "out_dir": str(tmp_path / "bad_cfg_4fs"),
                "timestep": "4fs",
                "hmr_qatoms": False,
                "dry_run": True,
            }
        )

    res = svc.export_qabfe_batch_bundle(
        {
            "batch_sdf": str(sdf),
            "protein_pdb": str(prot),
            "water_pdb": str(water),
            "center": "-1.5, 2.25, -3.5",
            "prod_steps": 45000,
            "out_dir": str(tmp_path / "ok_4fs"),
            "timestep": "4fs",
            "hmr_qatoms": True,
            "dry_run": True,
        }
    )
    toks = shlex.split(res["cli_command"])
    assert toks[0] == "qabfe_batch"
    assert "--hmr-qatoms" in toks
    assert "--water" in toks
    assert "--sphere-center" in toks
    assert "--prod-steps" in toks

    parser = qabfe_cli.build_batch_parser()
    parsed = parser.parse_args(qabfe_cli._normalize_negative_csv_argv(toks[1:]))
    assert parsed.hmr_qatoms is True
    assert parsed.timestep == "4fs"
    assert parsed.prod_steps == 45000
    assert Path(parsed.water) == water
    assert parsed.sphere_center == "-1.5,2.25,-3.5"

    # Also verify non-dry-run delegation forwards water_pdb, center, prod_steps, hmr_qatoms
    import QligFEP.pipeline.qabfe_batch as qb

    captured: Dict[str, Any] = {}

    def _fake_run_batch(**kwargs):
        captured.update(kwargs)
        return {"targets": [{"name": "benz", "status": "prepared"}]}

    monkeypatch.setattr(qb, "run_qabfe_batch", _fake_run_batch)
    svc.export_qabfe_batch_bundle(
        {
            "batch_sdf": str(sdf),
            "protein_pdb": str(prot),
            "water_pdb": str(water),
            "sphere_center": "-1.5, 2.25, -3.5",
            "prod_steps": 50000,
            "out_dir": str(tmp_path / "live_4fs"),
            "timestep": "4fs",
            "hmr_qatoms": True,
            "dry_run": False,
        }
    )
    assert captured["hmr_qatoms"] is True
    assert captured["prod_steps"] == 50000
    assert captured["water_pdb"] == water
    assert captured["center"] == pytest.approx((-1.5, 2.25, -3.5))


def test_c1_qabfe_single_cli_parses_with_real_argparse(tmp_path: Path):
    from QligFEP.CLI import qabfe_cli
    from QligFEP.gui.tabs import qabfe_tab

    lig = tmp_path / "lig.pdb"
    prot = tmp_path / "prot.pdb"
    _write_minimal_pdb(lig)
    _write_minimal_pdb(prot)

    bad_rev = qabfe_tab._compute_qabfe_review_and_steps(
        ligand_path=str(lig),
        protein_pdb=str(prot),
        out_dir=str(tmp_path / "out_bad"),
        lig_resname="LIG",
        center_str="",
        sphere_radius=25.0,
        mode_val="abfe",
        protocol_val="eq",
        charge_mode="auto",
        softcore="beutler",
        ff_val="AMBER14sb",
        timestep="4fs",
        hmr_mass="",
        fast_nonbond_toggle=[],
        nb_precision="double",
        cluster_val="ILF",
        replicates=5,
        temperature=298.15,
        n_restr="",
        n_elec="",
        n_vdw="",
        prod_steps=33333,
        n_switches=100,
        switch_steps=250000,
        setup_flags=[],
        scratch_dir="",
        hmr_toggle=["on"],
        hmr_qatoms_toggle=[],
        boresch_state={},
    )
    assert any("hmr-qatoms" in iss["message"].lower() for iss in bad_rev["issues"])

    parser = qabfe_cli.build_setup_parser()
    for kwargs in (
        dict(
            mode_val="abfe",
            protocol_val="eq",
            timestep="4fs",
            hmr_toggle=["on"],
            hmr_qatoms_toggle=["on"],
            gcmc_toggle=["on"],
            gcmc_radius=7.0,
            gcmc_ghost_waters=48,
            center_str="-1.2 3.4 -5.6",
        ),
        dict(
            mode_val="hydration",
            protocol_val="neq",
            timestep="3fs",
            hmr_toggle=["on"],
            hmr_qatoms_toggle=[],
            gcmc_toggle=[],
            gcmc_radius="",
            gcmc_ghost_waters="",
            center_str="",
        ),
    ):
        rev = qabfe_tab._compute_qabfe_review_and_steps(
            ligand_path=str(lig),
            protein_pdb=str(prot),
            out_dir=str(tmp_path / "out_ok"),
            lig_resname="LIG",
            sphere_radius=25.0,
            charge_mode="auto",
            softcore="beutler",
            ff_val="AMBER14sb",
            hmr_mass="",
            fast_nonbond_toggle=[],
            nb_precision="double",
            cluster_val="ILF",
            replicates=5,
            temperature=298.15,
            n_restr="",
            n_elec="",
            n_vdw="",
            prod_steps=33333,
            n_switches=100,
            switch_steps=250000,
            setup_flags=[],
            scratch_dir="",
            boresch_state={},
            **kwargs,
        )
        toks = shlex.split(rev["cli_command"])
        assert toks[0] == "qabfe"
        parsed = parser.parse_args(toks[1:])
        assert parsed.timestep == kwargs["timestep"]


def test_c1_qligfep_cli_parses_with_real_argparse(tmp_path: Path):
    from QligFEP.CLI import parser_base
    from QligFEP.gui.services.qligfep_service import build_qligfep_setup_plan

    net = {"nodes": [{"id": "ligA"}, {"id": "ligB"}], "edges": [{"from": "ligA", "to": "ligB"}]}

    with pytest.raises(ValueError, match="hmr_qatoms"):
        build_qligfep_setup_plan(
            tmp_path / "bad_qlig_4fs",
            net,
            protocol="eq",
            timestep="4fs",
            hmr_qatoms=False,
        )

    for proto, ts, hq in [("eq", "4fs", True), ("eq", "3fs", True), ("neq", "2fs", False)]:
        plan = build_qligfep_setup_plan(
            tmp_path / f"ok_{proto}_{ts}",
            net,
            protocol=proto,
            timestep=ts,
            hmr_mass=(3.024 if ts == "4fs" else (2.5 if ts == "3fs" else 0.0)),
            hmr_qatoms=hq,
            sphere_center=(-1.0, 2.0, -3.0),
        )
        assert plan["cluster"] == "ILF"
        assert plan["cli_commands"]
        for cmd in plan["cli_commands"]:
            toks = shlex.split(cmd)
            assert toks[0] == "qligfep"
            if ts in ("3fs", "4fs") and hq:
                assert "--hmr-qatoms" in toks
            args = parser_base.parse_arguments("QligFEP", toks[1:])
            assert args.timestep == ts


def test_c1_qresfep_cli_and_options_parse_with_real_argparse(tmp_path: Path, monkeypatch):
    from QligFEP.CLI import qresfep_cli, setup_resfep_cli
    from QligFEP.gui.services.qresfep_service import validate_qresfep_setup_plan

    pdb = tmp_path / "prot.pdb"
    _write_minimal_pdb(pdb)

    bad = validate_qresfep_setup_plan(
        structure_path=str(pdb),
        mutations="ALA1GLY",
        chain="A",
        timestep="4fs",
        hmr_qatoms=False,
        workdir=str(tmp_path / "bad_qres"),
    )
    assert not bad["ok"]
    assert any("hmr_qatoms" in err.lower() or "hmr-qatoms" in err.lower() for err in bad["errors"])

    for ts, mass, hq, cog in [("4fs", 3.024, True, None), ("3fs", 2.5, True, (-2.0, 4.0, -1.0)), ("2fs", 0.0, False, None)]:
        plan = validate_qresfep_setup_plan(
            structure_path=str(pdb),
            mutations="ALA1GLY",
            chain="A",
            timestep=ts,
            hmr_mass=mass,
            hmr_qatoms=hq,
            center=cog,
            workdir=str(tmp_path / f"ok_{ts}"),
        )
        assert plan["ok"], plan["errors"]
        assert plan["setup_params"]["cluster"] == "ILF"
        toks = shlex.split(plan["cli_command"])
        assert toks[0] == "setup_resFEP"
        qres_opts = plan["series_kwargs"]["qresfep_options"]
        if hq:
            assert "--hmr-qatoms" in toks
            assert "--hmr-qatoms" in qres_opts

        monkeypatch.setattr(sys, "argv", toks)
        setup_args = setup_resfep_cli.parse_arguments()
        assert setup_args.timestep == ts
        assert setup_args.hmr_qatoms is hq

        qres_argv = [
            "qresfep",
            "-m",
            "ALA1GLY",
            "-mc",
            "A",
            "-S",
            "protein",
            "-c",
            "ILF",
            *qres_opts,
        ]
        monkeypatch.setattr(sys, "argv", qres_argv)
        qres_args = qresfep_cli.parse_arguments()
        assert qres_args.timestep == ts
        assert qres_args.hmr_qatoms is hq


# ---------------------------------------------------------------------------
# C2: Mixed binding vs hydration separation + |dG_bind| > 20 implausible flag
# ---------------------------------------------------------------------------


def test_c2_separates_hydration_and_binding_and_flags_implausible_dg_bind():
    from QligFEP.gui.services import qabfe_service as svc
    from QligFEP.gui.tabs import qabfe_tab

    targets = [
        {
            "name": "t4l_benz",
            "mode": "abfe",
            "protocol": "eq",
            "dg_total_kcal": -5.2,
            "dg_calc_kcal": -5.2,
            "sem_total_kcal": 0.3,
            "sem_kcal": 0.3,
            "dg_exp_kcal": -5.19,
            "error_kcal": -0.01,
            "dg_restr_kcal": 0.8,
            "max_hyst_kcal": 0.2,
            "min_overlap": 0.5,
            "n_windows": 28,
            "n_reps": 5,
            "flags": [],
        },
        {
            "name": "outlandish_bind",
            "mode": "abfe",
            "protocol": "eq",
            "dg_total_kcal": -24.5,
            "dg_calc_kcal": -24.5,
            "sem_total_kcal": 0.4,
            "sem_kcal": 0.4,
            "dg_exp_kcal": -7.0,
            "error_kcal": -17.5,
            "dg_restr_kcal": 0.9,
            "max_hyst_kcal": 0.3,
            "min_overlap": 0.5,
            "n_windows": 28,
            "n_reps": 5,
            "flags": ["IMPLAUSIBLE_DG_BIND"],
            "qc_flags": ["IMPLAUSIBLE_DG_BIND"],
        },
        {
            "name": "methanol_hyd",
            "mode": "hydration",
            "protocol": "eq",
            "dg_total_kcal": -4.9,
            "dg_calc_kcal": -4.9,
            "sem_total_kcal": 0.1,
            "sem_kcal": 0.1,
            "dg_exp_kcal": -5.1,
            "error_kcal": 0.2,
            "dg_restr_kcal": 0.0,
            "max_hyst_kcal": 0.1,
            "min_overlap": 0.6,
            "n_windows": 16,
            "n_reps": 5,
            "flags": [],
        },
    ]

    flags = svc.qabfe_target_flags(
        {"mode": "abfe", "dg_calc_kcal": -24.5, "sem_kcal": 0.4, "min_overlap": 0.5, "max_hyst_kcal": 0.2, "n_stages_present": 5, "n_stages_expected": 5},
    )
    assert "implausible_dg" in flags
    assert svc._grade_from_flags(["IMPLAUSIBLE_DG_BIND"]) == "bad"

    stats = svc.compute_qabfe_batch_summary_stats({"targets": targets})
    assert stats["mode_counts"]["binding"] == 2
    assert stats["mode_counts"]["hydration"] == 1
    assert stats["by_mode"]["binding"]["n_with_exp"] == 2
    assert stats["by_mode"]["hydration"]["n_with_exp"] == 1
    # Global metrics must follow binding targets when binding targets are present
    assert stats["metrics"]["n_with_exp"] == 2

    rows = qabfe_tab.format_qabfe_batch_table_rows({"targets": targets})
    hyd_row = next(r for r in rows if r["name"] == "methanol_hyd")
    bind_row = next(r for r in rows if r["name"] == "t4l_benz")
    bad_row = next(r for r in rows if r["name"] == "outlandish_bind")
    assert hyd_row["dg_bind_sem"] == "—"
    assert "4.90" in hyd_row["dg_hyd_sem"]
    assert bind_row["dg_hyd_sem"] == "—"
    assert "Implausible" in bad_row["status_display"] or "[!]" in bad_row["dg_bind_sem"]

    cols = qabfe_tab.build_qabfe_ag_grid_columns(mode="mixed")
    fields = [c["field"] for c in cols]
    assert "dg_bind_sem" in fields
    assert "dg_hyd_sem" in fields

    bar_fig = svc.build_batch_dg_bar_figure({"targets": targets}, theme="light")
    trace_names = [getattr(tr, "name", "") for tr in bar_fig.data]
    assert any("bind" in nm.lower() for nm in trace_names)
    assert any("hyd" in nm.lower() for nm in trace_names)
    # Hydration point must not sit in binding trace
    bind_trace = next(tr for tr in bar_fig.data if "bind" in getattr(tr, "name", "").lower())
    hyd_trace = next(tr for tr in bar_fig.data if "hyd" in getattr(tr, "name", "").lower())
    assert "methanol_hyd" not in list(bind_trace.y)
    assert "methanol_hyd" in list(hyd_trace.y)
    assert getattr(bind_trace, "xaxis", "x") != getattr(hyd_trace, "xaxis", "x")

    corr_fig = svc.build_batch_correlation_figure({"targets": targets}, theme="light")
    corr_names = [getattr(tr, "name", "") for tr in corr_fig.data]
    assert any("Binding" in nm for nm in corr_names)
    assert any("Hydration" in nm for nm in corr_names)

    # compare_qabfe_vs_qligfep ignores hydration entries
    cmp_res = svc.compare_qabfe_vs_qligfep(
        {"targets": targets},
        {"edges": [{"from": "t4l_benz", "to": "methanol_hyd", "ddg_bar": 1.0, "active": True}]},
    )
    assert cmp_res["n_edges"] == 0


@pytest.mark.skipif(not DEMO_BATCH_DIR.is_dir(), reason="gui_demo_data/05_qabfe_eq_batch not present")
def test_c2_and_c5_c6_demo_qabfe_eq_batch():
    from QligFEP.CLI import qabfe_cli
    from QligFEP.gui.services import provenance as prov_svc
    from QligFEP.gui.services import qabfe_service as svc

    batch = svc.load_qabfe_batch(DEMO_BATCH_DIR)
    target_modes = {t["name"]: t.get("mode") for t in batch.get("targets") or []}
    if "hydration" in target_modes.values():
        stats = svc.compute_qabfe_batch_summary_stats(batch)
        assert stats["mode_counts"]["hydration"] >= 1
        assert stats["mode_counts"]["binding"] >= 1

    single_dir = DEMO_BATCH_DIR / "t4l_benzene_eq"
    if (single_dir / "run_manifest.json").is_file():
        prov = prov_svc.load_setup_provenance(single_dir, "qabfe")
        fields = prov["fields"]
        assert fields["ligand_path"]["source"] != "unknown"
        assert fields["protein_pdb"]["source"] != "unknown"
        assert fields["lig_resname"]["value"] is not None
        assert fields["timestep"]["source"] != "unknown"
        cmds = prov["_meta"]["cli_commands"]
        assert cmds
        toks = shlex.split(cmds[0])
        assert "--forcefield" not in toks
        assert "--ff" in toks
        assert "--out" in toks
        parsed = qabfe_cli.build_setup_parser().parse_args(toks[1:])
        assert parsed.out == single_dir


# ---------------------------------------------------------------------------
# C3: Cytoscape unmount / getFitViewport guard
# ---------------------------------------------------------------------------


def test_c3_cytoscape_unmount_guard_and_graph_component():
    from QligFEP.gui.components.graph_view import build_perturbation_graph_component

    guard_js = SRC_DIR / "QligFEP" / "gui" / "assets" / "cytoscape_guard.js"
    assert guard_js.is_file()
    txt = guard_js.read_text(encoding="utf-8")
    for required in ("getFitViewport", "headless", "destroy", "MutationObserver", "cancelAnimationFrame"):
        assert required in txt

    app_py = (SRC_DIR / "QligFEP" / "gui" / "app.py").read_text(encoding="utf-8")
    assert "getFitViewport" in app_py
    assert "origDestroy" in app_py

    if _has_dash():
        comp = build_perturbation_graph_component(
            {"nodes": [{"id": "A"}, {"id": "B"}], "edges": [{"from": "A", "to": "B"}]},
            theme="light",
        )
        assert getattr(comp, "className", "") == "md3-graph-canvas"


# ---------------------------------------------------------------------------
# C4: Layout, table sizing, hidden empty Compare plot, labels, version
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not _has_dash(), reason="Dash not installed")
def test_c4_layout_tables_labels_compare_hide_and_version():
    import QligFEP
    from QligFEP.gui.components.home_views import build_help_modals, build_home_view
    from QligFEP.gui.tabs import qabfe_tab, qligfep_tab, qresfep_tab

    # Version unification across Home and Help Guide
    ver = str(getattr(QligFEP, "__version__", "") or "2.1.0")
    home = build_home_view(version=ver)
    modals = build_help_modals(version=ver)
    assert f"Q-FEP v{ver}" in _collect_text(home)
    modals_txt = _collect_text(modals)
    assert f"Q-FEP v{ver}" in modals_txt
    assert "v3.0" not in modals_txt

    # Compact AG Grid columns stay visible without sideways scroll at 1440 px
    for col_defs in (
        qligfep_tab.build_ag_grid_column_defs(),
        qresfep_tab.build_qresfep_ag_grid_columns(),
        qabfe_tab.build_qabfe_ag_grid_columns(),
    ):
        vis_min = sum(int(c.get("minWidth") or 80) for c in col_defs if not c.get("hide"))
        assert vis_min <= 560, f"Visible columns minWidth sum {vis_min} exceeds 45% of 1440px"

    # Mode B QligFEP: no (WP-08), explicit labels above estimator dropdowns
    payload = {
        "project_root": "/tmp/fake_proj",
        "edges": [
            {
                "edge_id": "A_B",
                "from": "A",
                "to": "B",
                "ddg_bar": -1.0,
                "ddg_ccc": -1.05,
                "active": True,
                "status": "good",
            }
        ],
        "nodes": [{"id": "A"}, {"id": "B"}],
        "cycles": [],
        "ccc_summary": {},
    }
    qlig_res = qligfep_tab._render_mode_b(payload, theme="light", html=sys.modules["dash"].html, dcc=sys.modules["dash"].dcc)
    assert "WP-08" not in _collect_text(qlig_res)

    labels_for = {
        getattr(c, "htmlFor", None)
        for c in _walk_components(qlig_res)
        if getattr(c, "htmlFor", None)
    }
    assert "qlig-estimator-select" in labels_for
    assert "qlig-modeb-estimator" in labels_for

    # Compare vs QligFEP plot starts collapsed until comparison data arrives (use batch project)
    import tempfile

    with tempfile.TemporaryDirectory() as td:
        bdir = Path(td) / "cmp_batch"
        for nm in ("t1", "t2"):
            sub = bdir / nm
            sub.mkdir(parents=True)
            (sub / "abfe_results.json").write_text(
                json.dumps({"mode": "abfe", "protocol": "eq", "dg_total_kcal": -6.0, "sem_total_kcal": 0.2}),
                encoding="utf-8",
            )
        analyze_qabfe = qabfe_tab.build_qabfe_tab(
            theme="light",
            mode="analyze",
            project_state={"exists": True, "path": str(bdir), "workflow": "qabfe_batch"},
        )
        cmp_wrap = _find_by_id(analyze_qabfe, "md3-qabfe-compare-graph-wrap")
        assert cmp_wrap is not None
        assert (getattr(cmp_wrap, "style", None) or {}).get("display") == "none"


# ---------------------------------------------------------------------------
# C5 & C6: Provenance run_manifest["config"] + reconstructed CLI argparse
# ---------------------------------------------------------------------------


def test_c5_c6_provenance_reads_config_and_reconstructs_valid_cli(tmp_path: Path):
    from QligFEP.CLI import parser_base, qabfe_cli, setup_resfep_cli
    from QligFEP.gui.services import provenance as prov_svc

    # 1) Q-ABFE single target with run_manifest.json["config"] and no qfep_project.json
    qabfe_dir = tmp_path / "qabfe_single"
    qabfe_dir.mkdir()
    lig_sdf = tmp_path / "lig.sdf"
    prot_pdb = tmp_path / "prot.pdb"
    _write_minimal_sdf(lig_sdf, ["benz"])
    _write_minimal_pdb(prot_pdb)
    (qabfe_dir / "run_manifest.json").write_text(
        json.dumps(
            {
                "protocol": "eq",
                "mode": "abfe",
                "forcefield": "AMBER14sb",
                "cluster": "ILF",
                "temperature_K": 298.15,
                "sphere_radius_A": 25.0,
                "config": {
                    "ligand_sdf": str(lig_sdf),
                    "protein_pdb": str(prot_pdb),
                    "lig_resname": "BEN",
                    "timestep": "4fs",
                    "hmr_mass": 3.024,
                    "hmr_qatoms": True,
                    "cysbond": "none",
                    "prod_steps": 50000,
                    "replicates": 5,
                    "center": [1.0, -2.0, 3.0],
                },
            }
        ),
        encoding="utf-8",
    )

    q_prov = prov_svc.load_setup_provenance(qabfe_dir, "qabfe")
    qf = q_prov["fields"]
    assert qf["ligand_path"]["value"] == str(lig_sdf)
    assert qf["protein_pdb"]["value"] == str(prot_pdb)
    assert qf["lig_resname"]["value"] == "BEN"
    assert qf["timestep"]["value"] == "4fs"
    assert qf["prod_steps"]["value"] == 50000
    assert qf["replicates"]["value"] == 5

    q_cmd = q_prov["_meta"]["cli_commands"][0]
    q_toks = shlex.split(q_cmd)
    assert "--forcefield" not in q_toks
    assert "--ff" in q_toks
    assert "--out" in q_toks
    assert "--hmr-qatoms" in q_toks
    parsed_q = qabfe_cli.build_setup_parser().parse_args(q_toks[1:])
    assert parsed_q.ff == "AMBER14sb"
    assert parsed_q.out == qabfe_dir
    assert parsed_q.lig_resname == "BEN"
    assert parsed_q.timestep == "4fs"
    assert parsed_q.hmr_qatoms is True

    # 2) Q-ABFE batch with 2 targets
    batch_dir = tmp_path / "qabfe_batch"
    for nm in ("t1", "t2"):
        sub = batch_dir / nm
        sub.mkdir(parents=True)
        (sub / "run_manifest.json").write_text(
            json.dumps(
                {
                    "protocol": "eq",
                    "mode": "abfe",
                    "forcefield": "AMBER14sb",
                    "cluster": "ILF",
                    "temperature_K": 298.15,
                    "sphere_radius_A": 25.0,
                }
            ),
            encoding="utf-8",
        )
    b_prov = prov_svc.load_setup_provenance(batch_dir, "qabfe_batch")
    b_toks = shlex.split(b_prov["_meta"]["cli_commands"][0])
    assert "--forcefield" not in b_toks
    assert "--ff" in b_toks
    assert "--out" in b_toks
    parsed_b = qabfe_cli.build_setup_parser().parse_args(b_toks[1:])
    assert parsed_b.out == batch_dir

    # 3) QligFEP reconstructed CLI parses cleanly
    qlig_dir = tmp_path / "qlig_proj"
    edge_dir = qlig_dir / "1.water" / "FEP_lig1_lig2" / "inputfiles"
    edge_dir.mkdir(parents=True)
    (edge_dir / "runILF.sh").write_text("#!/bin/bash\n#SBATCH -p main\n", encoding="utf-8")
    (edge_dir / "md_0000_1000.inp").write_text(
        "[MD]\nsteps 10000\nstepsize 2.0\n[files]\ntopology AMBER14sb/AMBER14sb.lib\n",
        encoding="utf-8",
    )
    l_prov = prov_svc.load_setup_provenance(qlig_dir, "qligfep")
    l_toks = shlex.split(l_prov["_meta"]["cli_commands"][0])
    parsed_l = parser_base.parse_arguments("QligFEP", l_toks[1:])
    assert parsed_l.lig1 == "lig1"
    assert parsed_l.lig2 == "lig2"
    assert parsed_l.system == "water"

    # 4) QresFEP reconstructed CLI parses cleanly
    qres_dir = tmp_path / "qres_proj"
    mut_dir = qres_dir / "protein" / "FEP_ALA1GLY" / "inputfiles"
    mut_dir.mkdir(parents=True)
    _write_minimal_pdb(qres_dir / "prot.pdb")
    (mut_dir / "runILF.sh").write_text("#!/bin/bash\n#SBATCH -p main\n", encoding="utf-8")
    (qres_dir / "qfep_project.json").write_text(
        json.dumps({"workflow": "qresfep", "setup_params": {"chain": "A", "force_field": "OPLSAAM"}}),
        encoding="utf-8",
    )
    r_prov = prov_svc.load_setup_provenance(qres_dir, "qresfep")
    r_toks = shlex.split(r_prov["_meta"]["cli_commands"][0])
    old_argv = sys.argv
    try:
        sys.argv = r_toks
        parsed_r = setup_resfep_cli.parse_arguments()
        assert parsed_r.mutations == ["ALA1GLY"]
    finally:
        sys.argv = old_argv


# ---------------------------------------------------------------------------
# C7: Accessibility labels, dynamic conditional controls, unified HMR, ILF default
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not _has_dash(), reason="Dash not installed")
def test_c7_a11y_labels_conditional_controls_hmr_and_ilf_default(monkeypatch):
    import dash

    from QligFEP.gui.tabs import qabfe_tab, qligfep_tab, qresfep_tab

    for mod_build in (qligfep_tab.build_qligfep_tab, qresfep_tab.build_qresfep_tab, qabfe_tab.build_qabfe_tab):
        layout = mod_build(theme="light", mode="setup")
        labels_for = {
            getattr(c, "htmlFor", None)
            for c in _walk_components(layout)
            if getattr(c, "htmlFor", None)
        }
        num_inputs = [
            c
            for c in _walk_components(layout)
            if getattr(c, "type", None) == "number" and getattr(c, "id", None)
        ]
        assert num_inputs, f"Expected numeric inputs in {mod_build.__name__}"
        for inp in num_inputs:
            assert inp.id in labels_for, f"Numeric input {inp.id!r} lacks <label htmlFor>"

    a11y_js = (SRC_DIR / "QligFEP" / "gui" / "assets" / "hints_a11y.js").read_text(encoding="utf-8")
    assert "_syncAccessibleNames" in a11y_js
    assert "aria-label" in a11y_js

    # Default cluster profile is multi-thread ILF, not 1-thread ILF_SERIAL
    qlig_layout = qligfep_tab.build_qligfep_tab(theme="light", mode="setup")
    qres_layout = qresfep_tab.build_qresfep_tab(theme="light", mode="setup")
    qabfe_layout = qabfe_tab.build_qabfe_tab(theme="light", mode="setup")

    assert _find_by_id(qlig_layout, "qlig-cluster").value == "ILF"
    assert _find_by_id(qres_layout, "qresfep-cluster").value == "ILF"
    assert _find_by_id(qabfe_layout, "md3-qabfe-cluster").value == "ILF"

    # Conflicting fields hidden/disabled by default (GCMC off + EQ)
    assert _find_by_id(qabfe_layout, "md3-qabfe-gcmc-radius").disabled is True
    assert (_find_by_id(qabfe_layout, "md3-qabfe-wrap-gcmc-radius").style or {}).get("display") == "none"
    assert _find_by_id(qabfe_layout, "md3-qabfe-n-switches").disabled is True
    assert (_find_by_id(qabfe_layout, "md3-qabfe-wrap-n-switches").style or {}).get("display") == "none"

    # Verify _export_setup returns dynamic visibility/disable tuple cleanly when triggered
    class _Ctx:
        triggered = [{"prop_id": "md3-qabfe-gcmc-toggle.value", "value": ["on"]}]

    monkeypatch.setattr(dash, "callback_context", _Ctx())
    app = dash.Dash(__name__, suppress_callback_exceptions=True)
    qabfe_tab.register_qabfe_callbacks(app)
    cb_key = next(k for k in app.callback_map if "md3-qabfe-setup-status.children" in k)
    cb_fn = app.callback_map[cb_key]["callback"].__wrapped__
    out = cb_fn(None, None, "2fs", None, "single", ["on"], "neq")
    # Returns 17 outputs; indices 7..16 control wrap styles & disabled flags
    # gcmc_style={}, not is_gcmc=False, eq_style={"display": "none"}, is_neq=True, neq_style={}, not is_neq=False
    assert out[7] == {}
    assert out[8] is False
    assert out[11] == {"display": "none"}
    assert out[12] is True
    assert out[13] == {}
    assert out[14] is False
