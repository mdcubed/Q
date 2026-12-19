"""Tests for GUI Package 10: unified option schema, split tab shims, presets, 5-stage & diagnostic views."""

from __future__ import annotations

import json
from pathlib import Path

import pytest


def test_option_schema_workflows_and_argparse_parity(tmp_path: Path, monkeypatch):
    import sys

    from QligFEP.CLI import parser_base, qabfe_cli, setup_resfep_cli
    from QligFEP.gui.services.option_schema import (
        DEFAULT_CLUSTER,
        PROTOCOL_PRESETS,
        WORKFLOW_OPTION_SCHEMAS,
        apply_protocol_preset,
        build_cli_tokens_from_schema,
        get_protocol_preset_options,
        resolve_manifest_config_field,
        validate_schema_options,
    )

    assert DEFAULT_CLUSTER != "ILF_SERIAL"
    assert set(WORKFLOW_OPTION_SCHEMAS) == {"qligfep", "qresfep", "qabfe", "qabfe_batch"}
    assert len(PROTOCOL_PRESETS) == 4
    labels = [o["label"] for o in get_protocol_preset_options("qabfe")]
    assert any("[validated]" in lbl for lbl in labels)
    assert any("[experimental]" in lbl for lbl in labels)

    # Validation enforces 4fs -> hmr_qatoms
    errs_4fs, _ = validate_schema_options("qabfe", {"out_dir": "out", "timestep": "4fs", "hmr_qatoms": False})
    assert any("4fs" in e for e in errs_4fs)

    # Experimental 4fs preset merges cleanly and passes validation
    merged_4fs = apply_protocol_preset("experimental_4fs", "qabfe", {"out_dir": str(tmp_path / "run")})
    errs_ok, warns_34 = validate_schema_options("qabfe", merged_4fs)
    assert errs_ok == []
    assert warns_34

    # Real argparse parsing for all 4 workflows
    q_toks = build_cli_tokens_from_schema(
        "qabfe",
        {
            "ligand_path": "lig.sdf",
            "protein_pdb": "prot.pdb",
            "out_dir": str(tmp_path / "qabfe"),
            **apply_protocol_preset("membrane_gpcr", "qabfe"),
        },
    )
    q_ns = qabfe_cli.build_setup_parser().parse_args(q_toks[1:])
    assert q_ns.sphere_radius == pytest.approx(28.0)
    assert q_ns.membrane == "on"

    qb_toks = build_cli_tokens_from_schema(
        "qabfe_batch",
        {
            "batch_sdf": "ligs.sdf",
            "out_dir": str(tmp_path / "batch"),
            **apply_protocol_preset("experimental_4fs", "qabfe_batch"),
        },
    )
    qb_ns = qabfe_cli.build_batch_parser().parse_args(qb_toks[1:])
    assert qb_ns.timestep == "4fs"
    assert qb_ns.hmr_qatoms is True

    ql_toks = build_cli_tokens_from_schema(
        "qligfep",
        {
            "lig1": "L1",
            "lig2": "L2",
            "force_field": "OPLSAAM",
            "system": "protein",
            "cluster": DEFAULT_CLUSTER,
            **apply_protocol_preset("fast_4fs_hmr", "qligfep"),
        },
    )
    ql_ns = parser_base.parse_arguments("QligFEP", ql_toks[1:])
    assert ql_ns.timestep == "4fs"
    assert ql_ns.hmr_mass == pytest.approx(3.024)

    qr_toks = build_cli_tokens_from_schema(
        "qresfep",
        {
            "structure": "complex.pdb",
            "mutations": ["LEU39ALA"],
            "chain": "A",
            "cluster": DEFAULT_CLUSTER,
            "workdir": str(tmp_path / "qres"),
            **apply_protocol_preset("fast_4fs_hmr", "qresfep"),
        },
    )
    monkeypatch.setattr(sys, "argv", qr_toks)
    qr_ns = setup_resfep_cli.parse_arguments()
    assert qr_ns.timestep == "4fs"
    assert qr_ns.hmr_mass == pytest.approx(3.024)

    # Manifest config precedes top-level keys
    resolved = resolve_manifest_config_field(
        "qabfe",
        "timestep",
        {"timestep": "1fs", "config": {"timestep": "3fs"}},
        {"timestep": "3fs"},
    )
    assert resolved == "3fs"


def test_split_tab_shims_and_symbol_parity():
    from QligFEP.gui.tabs import (
        qabfe_callbacks,
        qabfe_results,
        qabfe_setup,
        qabfe_tab,
        qligfep_callbacks,
        qligfep_results,
        qligfep_setup,
        qligfep_tab,
    )

    tabs_dir = Path(qabfe_tab.__file__).resolve().parent
    assert len((tabs_dir / "qabfe_tab.py").read_text(encoding="utf-8").splitlines()) < 150
    assert len((tabs_dir / "qligfep_tab.py").read_text(encoding="utf-8").splitlines()) < 150

    for attr in (
        "build_qabfe_tab",
        "register_qabfe_callbacks",
        "_compute_qabfe_review_and_steps",
        "_build_qabfe_asrun",
        "_render_qabfe_diagnostic_tab",
        "format_qabfe_batch_table_rows",
    ):
        assert hasattr(qabfe_tab, attr)
    assert hasattr(qabfe_setup, "_build_qabfe_setup_children")
    assert hasattr(qabfe_results, "_build_qabfe_analyze_children")
    assert hasattr(qabfe_callbacks, "register_qabfe_callbacks")

    for attr in (
        "SIM_TOGGLES",
        "build_qligfep_tab",
        "register_qligfep_callbacks",
        "_modeb_estimator_controls",
        "_render_mode_b",
        "_recompute",
        "_recompute_cache_key",
        "clear_recomputed_results_cache",
        "resolve_md_settings",
    ):
        assert hasattr(qligfep_tab, attr)
    assert hasattr(qligfep_setup, "_render_mode_a")
    assert hasattr(qligfep_results, "_render_mode_b")
    assert hasattr(qligfep_callbacks, "register_qligfep_callbacks")


def test_convergence_plots_sampling_buried_water_prepare_and_run_views(tmp_path: Path):
    import dash
    from QligFEP.gui.components.convergence_plots import (
        build_buried_water_figure,
        build_eq_windowed_convergence_figure,
        build_neq_switching_work_figure,
        build_sampling_figure,
        evaluate_prepare_checklist,
        render_buried_water_view,
        render_prepare_checklist,
        render_run_status_table,
        render_sampling_view,
    )

    eq_fig = build_eq_windowed_convergence_figure(
        [0.0, 0.5, 1.0],
        [[0.0, -1.2, -2.5], [0.0, -1.3, -2.6]],
        stage_label="complex/3.vdw",
    )
    assert len(eq_fig.data) >= 3

    neq_fig = build_neq_switching_work_figure(
        [-3.0, -2.5, -2.1, -1.8],
        [2.2, 2.6, 2.9, 3.1],
        label="complex",
        dg_bar=-2.4,
    )
    assert len(neq_fig.data) >= 4

    sampling_payload = {
        "hrex_stages": [{"label": "complex/3.vdw", "stage": "complex/3.vdw", "mean_acceptance": 0.31, "round_trips": 6}],
        "hrex_mean_acceptance": 0.31,
        "hrex_min_round_trips": 6,
        "gcmc": {
            "insertion_acceptance_rate": 0.09,
            "deletion_acceptance_rate": 0.11,
            "mean_active_waters": 3.4,
        },
        "gcmc_windows": [{"lambda": 0.0, "mean_active_waters": 2.0}, {"lambda": 1.0, "mean_active_waters": 4.8}],
    }
    s_fig = build_sampling_figure(sampling_payload)
    assert len(s_fig.data) >= 3
    s_view = render_sampling_view(sampling_payload, html=dash.html, dcc=dash.dcc)
    assert "31.0%" in repr(s_view)

    bw_payload = {
        "entries": [
            {
                "stage": "complex/3.vdw",
                "cutoff_a": 6.0,
                "lambda_0": {"mean_n_wat": 2.5, "sd_n_wat": 0.5},
                "lambda_1": {"mean_n_wat": 0.2, "sd_n_wat": 0.4},
                "delta_n_wat": -2.3,
                "cavitation_warning": True,
            }
        ],
        "cavitation_warning": True,
    }
    bw_fig = build_buried_water_figure(bw_payload)
    assert len(bw_fig.data) == 2
    bw_view = render_buried_water_view(bw_payload, html=dash.html, dcc=dash.dcc)
    assert "Cavitation warning" in repr(bw_view)

    # Prepare checklist: FAIL on missing files + 4fs without hmr_qatoms, PASS when valid
    lig = tmp_path / "lig.sdf"
    prot = tmp_path / "prot.pdb"
    lig.write_text("lig\n", encoding="utf-8")
    prot.write_text("END\n", encoding="utf-8")
    bad_items = evaluate_prepare_checklist(
        "qabfe",
        {"ligand_path": str(tmp_path / "missing.sdf"), "protein_pdb": "", "timestep": "4fs", "hmr_qatoms": False},
    )
    assert any(it["status"] == "FAIL" for it in bad_items)
    good_items = evaluate_prepare_checklist(
        "qabfe",
        {
            "ligand_path": str(lig),
            "protein_pdb": str(prot),
            "lig_resname": "LIG",
            "mode": "abfe",
            "boundary_mode": "sphere",
            "timestep": "2fs",
            "hmr_qatoms": False,
            "cluster": "ILF",
        },
    )
    assert all(it["status"] == "PASS" for it in good_items)
    assert "PASS" in repr(render_prepare_checklist(good_items, html=dash.html))

    run_tbl = render_run_status_table(
        [{"stage": "complex/3.vdw", "reps": "3/5", "status": "Partial", "ns_per_day": 14.2, "failures": "rep 4 crash"}],
        html=dash.html,
        dash_table=dash.dash_table,
    )
    assert "14.2" in repr(run_tbl)


def test_qabfe_run_loads_diagnostics_and_tabs_work(tmp_path: Path):
    import dash
    from QligFEP.gui.services.qabfe_service import load_qabfe_run
    from QligFEP.gui.tabs.qabfe_tab import (
        _render_qabfe_diagnostic_tab,
        build_qabfe_tab,
        register_qabfe_callbacks,
    )

    run_dir = tmp_path / "qabfe_diag_run"
    stage_dir = run_dir / "complex" / "3.vdw"
    stage_dir.mkdir(parents=True)
    (run_dir / "run_manifest.json").write_text(
        json.dumps({"mode": "abfe", "protocol": "eq", "temperature_K": 298.15, "config": {"timestep": "3fs"}}),
        encoding="utf-8",
    )
    (stage_dir / "hrex_summary.json").write_text(
        json.dumps(
            {
                "mean_acceptance": 0.28,
                "round_trips": 4,
                "gcmc_diagnostics": {
                    "insertion_trials": 100,
                    "insertion_accepts": 12,
                    "deletion_trials": 100,
                    "deletion_accepts": 10,
                    "mean_active_waters": 4.2,
                    "windows": [{"lambda": 0.0, "mean_active_waters": 3.0}, {"lambda": 1.0, "mean_active_waters": 5.4}],
                },
            }
        ),
        encoding="utf-8",
    )
    (stage_dir / "buried_water_diagnostics.json").write_text(
        json.dumps(
            {
                "cutoff_a": 6.0,
                "stage": "complex/3.vdw",
                "lambda_0": {"mean_n_wat": 2.0, "sd_n_wat": 0.3},
                "lambda_1": {"mean_n_wat": 4.1, "sd_n_wat": 0.5},
                "delta_n_wat": 2.1,
                "cavitation_warning": False,
            }
        ),
        encoding="utf-8",
    )
    (stage_dir / "qdyn.log").write_text("INFO speed: 12.4 ns/day\n", encoding="utf-8")

    loaded = load_qabfe_run(run_dir, cache=False)
    assert loaded["sampling"]["hrex_mean_acceptance"] == pytest.approx(0.28)
    assert loaded["buried_water"]["cavitation_warning"] is False
    vdw_row = next(r for r in loaded["run_status"] if r["stage"] == "complex/3.vdw")
    assert vdw_row["ns_per_day"] == pytest.approx(12.4)

    for tab_key, expected_id in (
        ("sampling", "md3-qabfe-sampling-graph"),
        ("buried_water", "md3-qabfe-buried-water-graph"),
        ("run", "md3-qabfe-run-status-table"),
    ):
        node = _render_qabfe_diagnostic_tab(dash.html, dash.dcc, tab_key, loaded)
        assert expected_id in repr(node)

    app = dash.Dash(__name__, suppress_callback_exceptions=True)
    setup_layout = dash.html.Div(children=build_qabfe_tab(theme="light", mode="setup"))
    assert "md3-qabfe-preset" in repr(setup_layout)
    assert "md3-qabfe-prepare-checklist" in repr(setup_layout)
    app.layout = setup_layout
    register_qabfe_callbacks(app)
    assert len(app.callback_map) == 16


def test_qligfep_preset_checklist_and_drawer_tabs():
    import dash
    from QligFEP.gui.components.edge_drawer import QLIG_DRAWER_TABS, build_qlig_drawer_tab_body
    from QligFEP.gui.tabs.qligfep_tab import build_qligfep_tab, register_qligfep_callbacks

    tab_ids = [t["id"] for t in QLIG_DRAWER_TABS]
    assert "sampling" in tab_ids
    assert "run" in tab_ids

    fake_bundle = {
        "edge_id": "L1~L2",
        "1.water": {
            "replicates": [{"status": "SUCCESS"}, {"status": "FAILED", "error": "timeout"}],
            "ns_per_day": 21.5,
            "hrex_summary": {"mean_acceptance": 0.35, "round_trips": 5},
        },
        "2.protein": {"replicates": [{"status": "SUCCESS"}]},
    }
    sampling_body = build_qlig_drawer_tab_body(fake_bundle, active_tab="sampling")
    assert "qlig-drawer-sampling-graph" in repr(sampling_body)
    run_body = build_qlig_drawer_tab_body(fake_bundle, active_tab="run")
    assert "qlig-drawer-run-status-table" in repr(run_body)
    assert "21.5" in repr(run_body)

    app = dash.Dash(__name__, suppress_callback_exceptions=True)
    setup_layout = build_qligfep_tab(theme="light", mode="setup")
    assert "qlig-preset" in repr(setup_layout)
    assert "qlig-prepare-checklist" in repr(setup_layout)
    app.layout = setup_layout
    register_qligfep_callbacks(app)
    preset_keys = [k for k, v in app.callback_map.items() if "qlig-preset" in str(v.get("inputs"))]
    assert len(preset_keys) >= 1
    apply_key = next(k for k in preset_keys if "qlig-timestep.value" in k)
    assert app.callback_map[apply_key]["callback"].__wrapped__("experimental_4fs") == ("4fs", ["on"])
