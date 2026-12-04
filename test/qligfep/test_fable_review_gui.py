"""Regression tests for Fable review GUI findings in Fortran Q (WP-Q4)."""

from __future__ import annotations

import json
import os
import shlex
import struct
import subprocess
import sys
from pathlib import Path

import pytest

SRC_ROOT = Path(__file__).resolve().parents[2] / "src"


def _has_dash() -> bool:
    try:
        import dash  # noqa: F401

        return True
    except ImportError:
        return False


# ---------------------------------------------------------------------------
# C22: Optional plotly / dash decoupling in gui.services & gui.tabs
# ---------------------------------------------------------------------------


def test_c22_gui_services_and_tabs_import_without_plotly_or_dash() -> None:
    """Non-GUI callers importing gui.services (and tabs) must succeed when plotly/dash are absent."""
    script = """
import sys
for pkg in (
    "plotly",
    "plotly.graph_objects",
    "plotly.io",
    "plotly.subplots",
    "dash",
    "dash_core_components",
    "dash_html_components",
    "dash_bootstrap_components",
    "dash_cytoscape",
    "dash_ag_grid",
    "dash_molstar",
):
    sys.modules[pkg] = None

import QligFEP.gui.services as svc_pkg
from QligFEP.gui.services import (
    build_membrane_prep_plan,
    load_qabfe_run,
    load_qligfep_project,
    load_qresfep_project,
)
from QligFEP.gui.services import membrane_service, qabfe_service, qligfep_service, qresfep_service
from QligFEP.gui.tabs import qabfe_tab, qligfep_tab, qresfep_tab

plan = build_membrane_prep_plan({"backend": "pymemdyn", "input_path": "MDoutput.tgz"})
assert "--pymemdyn-input" in plan["cli_tokens"]

try:
    qabfe_service.build_cycle_waterfall_figure({"mode": "hydration", "protocol": "eq", "status": "empty"})
except ImportError:
    pass
else:
    raise AssertionError("Expected ImportError when plotting without plotly")

try:
    qresfep_service.build_ddg_bar_figure([])
except ImportError:
    pass
else:
    raise AssertionError("Expected ImportError when plotting without plotly")

assert callable(load_qligfep_project)
assert callable(load_qabfe_run)
assert callable(load_qresfep_project)
assert hasattr(qligfep_tab, "resolve_md_settings")
assert hasattr(qabfe_tab, "build_qabfe_tab")
assert hasattr(qresfep_tab, "build_qresfep_tab")
print("C22_OK")
"""
    env = dict(os.environ)
    env["PYTHONPATH"] = str(SRC_ROOT) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    res = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True)
    assert res.returncode == 0, f"Subprocess failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
    assert "C22_OK" in res.stdout


# ---------------------------------------------------------------------------
# C11: Results cache key raw-file invalidation
# ---------------------------------------------------------------------------


def _write_mock_en(path: Path, lambdas: list[float], eqtot_rows: list[list[float]]) -> None:
    buf = bytearray()
    for row in eqtot_rows:
        for state_idx, (lm, val) in enumerate(zip(lambdas, row), start=1):
            payload = struct.pack("<i15d", state_idx, float(lm), float(val), *([0.0] * 13))
            marker = struct.pack("<i", len(payload))
            buf.extend(marker)
            buf.extend(payload)
            buf.extend(marker)
    path.write_bytes(bytes(buf))


def _write_rep_en_files(rep_dir: Path, shift: float) -> None:
    rep_dir.mkdir(parents=True, exist_ok=True)
    (rep_dir / "qfep.inp").write_text(
        "3\n2\n0.592187 0\nmd_1000_0000.en\nmd_0500_0500.en\nmd_0000_1000.en\n",
        encoding="utf-8",
    )
    rows_w0 = [[-10.0 + 0.05 * (s % 5), -10.0 + shift + 0.08 * ((s + 2) % 5)] for s in range(25)]
    rows_w1 = [[-10.0 - 0.5 * shift + 0.06 * (s % 5), -10.0 + 0.5 * shift + 0.07 * ((s + 1) % 5)] for s in range(25)]
    rows_w2 = [[-10.0 - shift + 0.07 * ((s + 3) % 5), -10.0 + 0.04 * (s % 5)] for s in range(25)]
    _write_mock_en(rep_dir / "md_1000_0000.en", [1.0, 0.0], rows_w0)
    _write_mock_en(rep_dir / "md_0500_0500.en", [0.5, 0.5], rows_w1)
    _write_mock_en(rep_dir / "md_0000_1000.en", [0.0, 1.0], rows_w2)


def test_c11_recompute_cache_key_invalidates_on_raw_energy_file_change(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from QligFEP.gui.services import qligfep_service
    from QligFEP.gui.tabs import qligfep_tab

    proj = tmp_path / "c11_proj"
    proj.mkdir(parents=True, exist_ok=True)
    (proj / "mapping.json").write_text(
        json.dumps({"nodes": [{"id": "A"}, {"id": "B"}], "edges": [{"from": "A", "to": "B"}]}),
        encoding="utf-8",
    )
    _write_rep_en_files(proj / "1.water" / "FEP_A_B" / "FEP1" / "298" / "1", shift=1.0)
    _write_rep_en_files(proj / "2.protein" / "FEP_A_B" / "FEP1" / "298" / "1", shift=2.0)

    payload = qligfep_service.load_qligfep_project(proj, use_cache=False)
    qligfep_tab.clear_recomputed_results_cache()

    calls = {"count": 0}
    real_recompute = qligfep_tab.recompute_with_exclusions

    def counted_recompute(*args, **kwargs):
        calls["count"] += 1
        return real_recompute(*args, **kwargs)

    monkeypatch.setattr(qligfep_tab, "recompute_with_exclusions", counted_recompute)

    k1, res1 = qligfep_tab._compute_or_get_recomputed(payload, {}, estimator="bar_python")
    assert calls["count"] == 1
    k1_repeat, _ = qligfep_tab._compute_or_get_recomputed(payload, {}, estimator="bar_python")
    assert k1_repeat == k1
    assert calls["count"] == 1

    # Modify raw .en file on disk without touching payload dict in browser store
    prot_rep = proj / "2.protein" / "FEP_A_B" / "FEP1" / "298" / "1"
    _write_rep_en_files(prot_rep, shift=5.5)
    for en_file in prot_rep.glob("*.en"):
        st = en_file.stat()
        os.utime(en_file, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000_000))

    k2, res2 = qligfep_tab._compute_or_get_recomputed(payload, {}, estimator="bar_python")
    assert k2 != k1
    assert calls["count"] == 2
    ddg1 = res1["edges"][0]["ddg_bar"]
    ddg2 = res2["edges"][0]["ddg_bar"]
    assert ddg1 is not None and ddg2 is not None
    assert ddg1 != pytest.approx(ddg2, abs=1e-3)

    # Also verify .fhe / energies.npz / qfep.out / foreign_bar.json / FAILED.log alter key
    for fname in ("md_0000_1000.fhe", "energies.npz", "qfep.out", "foreign_bar.json", "FAILED.log"):
        fpath = proj / "1.water" / "FEP_A_B" / "FEP1" / "298" / "1" / fname
        k_before = qligfep_tab._recompute_cache_key(payload, {}, estimator="bar_python")
        fpath.write_bytes(b"initial-data")
        k_after_create = qligfep_tab._recompute_cache_key(payload, {}, estimator="bar_python")
        assert k_after_create != k_before
        fpath.write_bytes(b"updated-longer-data")
        k_after_update = qligfep_tab._recompute_cache_key(payload, {}, estimator="bar_python")
        assert k_after_update != k_after_create


# ---------------------------------------------------------------------------
# Defect 1: membrane_service --pymemdyn-input
# ---------------------------------------------------------------------------


def test_membrane_service_uses_pymemdyn_input_flag() -> None:
    from QligFEP.gui.services.membrane_service import build_membrane_prep_plan

    plan = build_membrane_prep_plan({"backend": "pymemdyn", "input_path": "/tmp/MDoutput.tgz", "out_dir": "/tmp/m"})
    assert "--pymemdyn-input" in plan["cli_tokens"]
    assert "--pymemdyn" not in plan["cli_tokens"]


# ---------------------------------------------------------------------------
# Q6 adaptation: fast_nonbond stays active Q6 SIMD, untouched plan omits redundant flag
# ---------------------------------------------------------------------------


def test_q6_fast_nonbond_keeps_simd_wording_and_optional_default(tmp_path: Path) -> None:
    from QligFEP.gui.help_text import HINTS
    from QligFEP.gui.services import qligfep_service
    from QligFEP.gui.tabs import qligfep_tab

    fast_nb_row = next(row for row in qligfep_tab.SIM_TOGGLES if row[0] == "qlig-fast-nonbond")
    assert "SIMD" in fast_nb_row[1]
    assert "ignored by rustfep" not in fast_nb_row[2].lower()
    assert "legacy" not in fast_nb_row[1].lower()
    assert fast_nb_row[3] is True
    for k in ("qlig.setup.fast_nonbond", "qres.setup.fast_nonbond", "qabfe.setup.fast_nonbond"):
        assert "ignored by rustfep" not in HINTS[k].lower()

    net = {"nodes": [{"name": "A"}, {"name": "B"}], "edges": [{"from": "A", "to": "B"}]}
    plan_default = qligfep_service.build_qligfep_setup_plan(tmp_path / "p_default", net, cluster="ILF_SERIAL")
    assert "--fast-nonbond" not in plan_default["cli_commands"][0]
    plan_on = qligfep_service.build_qligfep_setup_plan(
        tmp_path / "p_on", net, cluster="ILF_SERIAL", fast_nonbond=True
    )
    assert "--fast-nonbond on" in plan_on["cli_commands"][0]


# ---------------------------------------------------------------------------
# Defect 3: Dead HREX (--hrex) toggle removed cleanly without broken callback IDs
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not _has_dash(), reason="Dash not installed in test environment")
def test_dead_hrex_toggle_removed_and_no_broken_callback_ids() -> None:
    import dash
    from QligFEP.gui.tabs import qligfep_tab

    setup_layout = qligfep_tab.build_qligfep_tab(mode="setup")
    layout_repr = repr(setup_layout)
    assert "qlig-hrex" not in layout_repr
    assert "HREX (--hrex)" not in layout_repr

    app = dash.Dash(__name__, suppress_callback_exceptions=True)
    qligfep_tab.register_qligfep_callbacks(app)
    for key, spec in app.callback_map.items():
        assert "qlig-hrex" not in key
        for dep in list(spec.get("inputs") or []) + list(spec.get("state") or []):
            assert dep.get("id") != "qlig-hrex"


# ---------------------------------------------------------------------------
# Defect 4: qfep_resubmit previews aligned across all 3 tabs
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not _has_dash(), reason="Dash not installed in test environment")
def test_qfep_resubmit_previews_match_valid_cli_flags(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import dash
    import QligFEP.resubmit as resubmit_mod
    from QligFEP.gui.tabs import qabfe_tab, qligfep_tab, qresfep_tab

    resubmit_parser = resubmit_mod.build_parser() if hasattr(resubmit_mod, "build_parser") else None
    fake_ctx = type("Ctx", (), {"triggered": []})()
    monkeypatch.setattr(dash, "callback_context", fake_ctx)

    # 1. QligFEP resubmit preview
    app_qlig = dash.Dash(__name__, suppress_callback_exceptions=True)
    qligfep_tab.register_qligfep_callbacks(app_qlig)
    qlig_key = next(k for k in app_qlig.callback_map if "qlig-resub-cli-preview.children" in k)
    qlig_cb = app_qlig.callback_map[qlig_key]["callback"].__wrapped__
    fake_ctx.triggered = [{"prop_id": "qlig-resub-strategy.value"}]
    qlig_cmd, _ = qlig_cb(
        {"edges": ["FEP_A_B"]},
        "extend_reps",
        "slurm",
        ["1.water", "2.protein"],
        2,
        "",
        "04:00:00",
        str(tmp_path / "qlig_resub.sh"),
        0,
        {"project_root": str(tmp_path)},
    )
    assert qlig_cmd.startswith("qfep_resubmit ")
    assert "--workflow qligfep" in qlig_cmd
    assert f"--project {shlex.quote(str(tmp_path))}" in qlig_cmd
    assert f"--output {shlex.quote(str(tmp_path / 'qlig_resub.sh'))}" in qlig_cmd
    assert "--extra-reps 2" in qlig_cmd
    assert "--walltime 04:00:00" in qlig_cmd
    if resubmit_parser is not None:
        parsed_qlig = resubmit_parser.parse_args(shlex.split(qlig_cmd)[1:])
        assert parsed_qlig.workflow == "qligfep"
        assert parsed_qlig.project == tmp_path
        assert parsed_qlig.output == tmp_path / "qlig_resub.sh"

    # 2. QresFEP resubmit preview
    app_qres = dash.Dash(__name__, suppress_callback_exceptions=True)
    qresfep_tab.register_qresfep_callbacks(app_qres)
    qres_key = next(k for k in app_qres.callback_map if "qresfep-resub-cli-preview.children" in k)
    qres_cb = app_qres.callback_map[qres_key]["callback"].__wrapped__
    fake_ctx.triggered = [{"prop_id": "qresfep-bulk-resubmit-btn.n_clicks"}]
    qres_res = qres_cb(
        1, 0, 0, 0, 0,
        "extend_md",
        "slurm",
        ["protein", "tripeptide"],
        2,
        "50000",
        "02:00:00",
        str(tmp_path / "qres_resub.sh"),
        False,
        [],
        {"project_dir": str(tmp_path), "triage_rows": []},
        [{"mutation": "LEU39ALA", "needs_resubmit": True, "mut_dir": str(tmp_path / "FEP_LEU39ALA")}],
        "LEU39ALA",
    )
    qres_cmd = qres_res[3]
    assert qres_cmd.startswith("qfep_resubmit ")
    assert "--workflow qresfep" in qres_cmd
    assert f"--project {shlex.quote(str(tmp_path))}" in qres_cmd
    assert "--legs protein,tripeptide" in qres_cmd
    assert "--targets LEU39ALA" in qres_cmd
    assert f"--output {shlex.quote(str(tmp_path / 'qres_resub.sh'))}" in qres_cmd
    assert "--steps 50000" in qres_cmd
    if resubmit_parser is not None:
        parsed_qres = resubmit_parser.parse_args(shlex.split(qres_cmd)[1:])
        assert parsed_qres.workflow == "qresfep"
        assert parsed_qres.project == tmp_path
        assert parsed_qres.steps == 50000
        assert parsed_qres.output == tmp_path / "qres_resub.sh"

    # 3. Q-ABFE resubmit preview
    app_qabfe = dash.Dash(__name__, suppress_callback_exceptions=True)
    qabfe_tab.register_qabfe_callbacks(app_qabfe)
    qabfe_key = next(k for k in app_qabfe.callback_map if "qabfe-resub-cli-preview.children" in k)
    qabfe_cb = app_qabfe.callback_map[qabfe_key]["callback"].__wrapped__
    fake_ctx.triggered = [{"prop_id": "qabfe-bulk-resubmit-btn.n_clicks"}]
    qabfe_res = qabfe_cb(
        1, 0, 0, 0, 0, 0,
        "extend_md",
        "slurm",
        ["water/1.elec"],
        2,
        "2.0",
        "06:00:00",
        str(tmp_path / "qabfe_resub.sh"),
        False,
        [],
        {"batch_dir": str(tmp_path), "targets": [{"name": "lig1", "project_dir": str(tmp_path / "lig1")}]},
        {"project_dir": str(tmp_path), "stages": {"water/1.elec": {}}},
        [{"name": "lig1"}],
        "lig1",
    )
    qabfe_cmd = qabfe_res[5]
    assert qabfe_cmd.startswith("qfep_resubmit ")
    assert "--workflow qabfe" in qabfe_cmd
    assert f"--project {shlex.quote(str(tmp_path))}" in qabfe_cmd
    assert "--stages water/1.elec" in qabfe_cmd
    assert "--targets lig1" in qabfe_cmd
    assert f"--output {shlex.quote(str(tmp_path / 'qabfe_resub.sh'))}" in qabfe_cmd
    assert "--step-multiplier 2" in qabfe_cmd
    if resubmit_parser is not None:
        parsed_qabfe = resubmit_parser.parse_args(shlex.split(qabfe_cmd)[1:])
        assert parsed_qabfe.workflow == "qabfe"
        assert parsed_qabfe.project == tmp_path
        assert parsed_qabfe.step_multiplier == pytest.approx(2.0)
        assert parsed_qabfe.output == tmp_path / "qabfe_resub.sh"


# ---------------------------------------------------------------------------
# C13 & C19: GUI fast preset (2fs default) & CPUS_PER_TASK profile field
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not _has_dash(), reason="Dash not installed in test environment")
def test_c13_gui_presets_keep_2fs_qualified_default_and_mark_3fs_4fs_experimental() -> None:
    from QligFEP.gui.tabs import qabfe_tab, qligfep_tab, qresfep_tab

    for builder, kw in (
        (qligfep_tab.build_qligfep_tab, {"mode": "setup"}),
        (qresfep_tab.build_qresfep_tab, {"mode": "setup"}),
        (qabfe_tab.build_qabfe_tab, {"mode": "setup"}),
    ):
        rendered = repr(builder(**kw))
        assert "recommended fast" not in rendered.lower()
        assert "2.0 fs (qualified default)" in rendered
        assert "3.0 fs HMR (experimental / unqualified)" in rendered
        assert "4.0 fs HMR (experimental / unqualified" in rendered

    hmr_row = next(row for row in qligfep_tab.SIM_TOGGLES if row[0] == "qlig-hmr")
    assert hmr_row[3] is False
    defaults = qligfep_tab.resolve_md_settings()
    assert defaults["timestep"] == "2fs"
    assert defaults["hmr_mass"] == pytest.approx(0.0)


@pytest.mark.skipif(not _has_dash(), reason="Dash not installed in test environment")
def test_c19_cluster_tab_preserves_cpus_per_task_alongside_time(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import dash
    from QligFEP.gui.app import create_app
    from QligFEP.gui.tabs.cluster_tab import PROFILE_FIELDS, load_user_profiles, save_user_profile

    assert "CPUS_PER_TASK" in PROFILE_FIELDS

    clusters_json = tmp_path / "clusters.json"
    save_user_profile(
        "WITH_CPUS",
        {"NODES": "1", "NTASKS": "1", "CPUS_PER_TASK": "4", "TIME": "0-04:00:00"},
        path=clusters_json,
    )
    fake_ctx = type("Ctx", (), {"triggered": []})()
    monkeypatch.setattr(dash, "callback_context", fake_ctx)
    app = create_app(theme="light", user_clusters_path=clusters_json)
    cb_key = next(k for k in app.callback_map if "md3-cluster-save-status.children" in k)
    cluster_cb = app.callback_map[cb_key]["callback"].__wrapped__

    fake_ctx.triggered = [{"prop_id": "md3-cluster-save-btn.n_clicks"}]
    cluster_cb("WITH_CPUS", 1, "WITH_CPUS_EDITED", "1", "1", "acct", "0-12:00:00", "module purge", "/scratch", [])
    persisted = load_user_profiles(clusters_json)
    assert persisted["WITH_CPUS_EDITED"]["TIME"] == "0-12:00:00"
    assert persisted["WITH_CPUS_EDITED"]["CPUS_PER_TASK"] == "4"
