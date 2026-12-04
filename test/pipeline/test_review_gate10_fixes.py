"""Gate 10 regression tests for sphere-center validation, BAR SEM propagation, GUI LRU, and CLI defaults."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path

import numpy as np
import pytest

from QligFEP.CLI import parser_base
from QligFEP.analyze_fhe import analyze_fhe, write_results as write_fhe_results
from QligFEP.gui.services.qligfep_service import _read_leg_directory, build_qligfep_setup_plan, recompute_with_exclusions
from QligFEP.gui.tabs import qligfep_tab
from QligFEP.qligfep import QligFEP
from QligFEP.templates.equilibration import get_equilibration_configs
from QligFEP.templates.neq import get_neq_endpoint_config
from QligFEP.templates.production import get_production_config


def _write_minimal_pdb(path: Path, coords: list[tuple[float, float, float]], resname: str = "LIG") -> None:
    lines = []
    for idx, (x, y, z) in enumerate(coords, start=1):
        lines.append(
            f"ATOM  {idx:5d} C{idx:<3d} {resname:<3s} A{idx:4d}    {x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00           C\n"
        )
    path.write_text("".join(lines) + "END\n", encoding="utf-8")


def _simple_network(proj: Path) -> dict:
    return {
        "nodes": [
            {"id": "ligA", "name": "ligA", "path": str(proj / "ligA.pdb")},
            {"id": "ligB", "name": "ligB", "path": str(proj / "ligB.pdb")},
        ],
        "edges": [{"from": "ligA", "to": "ligB"}],
    }


def test_b4_sphere_center_cli_plan_and_qprep_validation(tmp_path: Path):
    assert parser_base.parse_sphere_center(None) is None
    assert parser_base.parse_sphere_center("ligand") is None
    assert parser_base.parse_sphere_center("1.5, -2.0, 3.25") == pytest.approx((1.5, -2.0, 3.25))
    assert parser_base.parse_sphere_center("1.5 -2.0 3.25") == pytest.approx((1.5, -2.0, 3.25))
    with pytest.raises(ValueError):
        parser_base.parse_sphere_center("1.0, 2.0")
    with pytest.raises(ValueError):
        parser_base.parse_sphere_center("nan, 0, 0")

    proj = tmp_path / "proj_center"
    proj.mkdir()
    _write_minimal_pdb(proj / "ligA.pdb", [(1.0, 2.0, 3.0), (2.0, 2.0, 3.0)])
    _write_minimal_pdb(proj / "ligB.pdb", [(1.0, 2.0, 3.0), (1.0, 3.5, 3.0)])

    plan = build_qligfep_setup_plan(
        proj,
        _simple_network(proj),
        cluster="LOCAL",
        sphere_radius=25.0,
        sphere_center=[1.0, 2.0, 3.0],
        timestep="2fs",
    )
    assert plan["sphere_center"] == pytest.approx([1.0, 2.0, 3.0])
    for leg in plan["legs"]:
        assert "--sphere-center" in leg["argv"]
        idx = leg["argv"].index("--sphere-center")
        assert leg["argv"][idx + 1] == "1,2,3"

    with pytest.raises(ValueError, match="R - 3 A"):
        build_qligfep_setup_plan(
            proj,
            _simple_network(proj),
            cluster="LOCAL",
            sphere_radius=25.0,
            sphere_center=[30.0, 2.0, 3.0],
            timestep="2fs",
        )

    old_cwd = os.getcwd()
    try:
        os.chdir(proj)
        inp_dir = proj / "FEP_ligA_ligB" / "inputfiles"
        inp_dir.mkdir(parents=True)
        _write_minimal_pdb(inp_dir / "ligA_ligB.pdb", [(1.25, -2.5, 3.75), (2.0, -2.5, 3.75)], resname="LIG")
        ql = QligFEP(
            lig1="ligA",
            lig2="ligB",
            FF="AMBER14sb",
            system="water",
            cluster="LOCAL",
            sphereradius=25,
            sphere_center="1.25,-2.5,3.75",
        )
        ql.write_qprep(str(inp_dir))
        qprep_txt = (inp_dir / "qprep.inp").read_text()
        assert ql.cog == pytest.approx([1.25, -2.5, 3.75], abs=1e-6)
        assert "1.25 -2.5 3.75" in qprep_txt

        ql_bad = QligFEP(
            lig1="ligA",
            lig2="ligB",
            FF="AMBER14sb",
            system="water",
            cluster="LOCAL",
            sphereradius=25,
            sphere_center="25.0, -2.5, 3.75",
        )
        with pytest.raises(ValueError, match="R - 3 A"):
            ql_bad.write_qprep(str(inp_dir))
    finally:
        os.chdir(old_cwd)


def test_c1_c2_foreign_bar_sem_and_gui_propagation(tmp_path: Path):
    rng = np.random.default_rng(12345)
    n = 300
    phi = 0.7

    def ar1(mean: float, sd: float) -> np.ndarray:
        z = rng.normal(0.0, sd * math.sqrt(1.0 - phi * phi), size=n)
        x = np.empty(n, dtype=float)
        x[0] = mean + rng.normal(0.0, sd)
        for i in range(1, n):
            x[i] = mean + phi * (x[i - 1] - mean) + z[i]
        return x

    w01 = ar1(1.2, 0.7)
    w10 = ar1(-0.8, 0.7)
    w12 = ar1(1.4, 0.65)
    w21 = ar1(-1.0, 0.65)

    def _fhe(path: Path, src2: float, targets: list[float], cols: list[np.ndarray]) -> Path:
        lines = [
            "# Q_FOREIGN_WORKS_V2",
            "# method gapsys",
            "# softcore_parameters 0.85 6 0.5",
            "# target_state2_weights " + " ".join(f"{t:.17g}" for t in targets),
            "# units kcal/mol",
        ]
        for i in range(cols[0].shape[0]):
            vals = " ".join(f"{col[i]:.15e}" for col in cols)
            lines.append(f"{i + 1} {1.0 - src2:.17g} {src2:.17g} {vals}")
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return path

    half = n // 2
    lam_mid_b2 = 0.5 + 1e-15
    f_list = [
        _fhe(tmp_path / "md_1000_0000.fhe", 0.0, [0.0, 0.5], [np.zeros(n), w01]),
        _fhe(tmp_path / "md_0500_0500_a.fhe", 0.5, [0.0, 0.5, 1.0], [w10[:half], np.zeros(half), w12[:half]]),
        _fhe(tmp_path / "md_0500_0500_b.fhe", lam_mid_b2, [0.0, 0.5, 1.0], [w10[half:], np.zeros(n - half), w12[half:]]),
        _fhe(tmp_path / "md_0000_1000.fhe", 1.0, [0.5, 1.0], [w21, np.zeros(n)]),
    ]
    py_res = analyze_fhe(f_list, temperature=298.0, skip=0, stride=1)
    assert len(py_res["windows"]) == 3
    assert len(py_res["adjacent"]) == 2
    assert py_res["adjacent"][0]["g_forward"] > 1.5
    assert py_res["adjacent"][0]["g_reverse"] > 1.5

    leg_proj = tmp_path / "gui_leg_proj"
    for leg in ("1.water", "2.protein"):
        rep_dir = leg_proj / leg / "FEP_ligA_ligB" / "FEP1" / "298" / "1"
        rep_dir.mkdir(parents=True)
        write_fhe_results(py_res, rep_dir / "foreign_bar")
    w_leg = _read_leg_directory(leg_proj / "1.water" / "FEP_ligA_ligB", "1.water")
    p_leg = _read_leg_directory(leg_proj / "2.protein" / "FEP_ligA_ligB", "2.protein")
    expected_sem = py_res["total_delta_g_sem_kcal"]
    assert w_leg["replicates"][0]["bar_sem_kcal"] == pytest.approx(expected_sem, rel=1e-9)
    recomp = recompute_with_exclusions(
        {
            "project_root": str(leg_proj),
            "nodes": [{"node_id": "ligA"}, {"node_id": "ligB"}],
            "edges": [],
            "raw_edges": {
                "FEP_ligA_ligB": {
                    "edge_id": "FEP_ligA_ligB",
                    "from": "ligA",
                    "to": "ligB",
                    "protocol": "eq",
                    "1.water": w_leg,
                    "2.protein": p_leg,
                }
            },
            "nodes_meta": {"ligA": {}, "ligB": {}},
        }
    )
    edge_rec = recomp["edges"][0]
    assert edge_rec["ddg_bar_analytical_sem"] == pytest.approx(math.sqrt(2.0) * expected_sem, rel=1e-9)


def test_d3_gui_results_callbacks_recompute_once_per_action_and_zero_on_selection(monkeypatch):
    dash_pkg = pytest.importorskip("dash")
    app = dash_pkg.Dash(__name__)
    qligfep_tab.register_qligfep_callbacks(app)
    qligfep_tab.clear_recomputed_results_cache()

    calls = {"count": 0}
    real_recompute = recompute_with_exclusions

    def counted_recompute(*args, **kwargs):
        calls["count"] += 1
        return real_recompute(*args, **kwargs)

    monkeypatch.setattr(qligfep_tab, "recompute_with_exclusions", counted_recompute)

    payload = {
        "project_root": "/tmp/d3_mock",
        "nodes": [
            {"node_id": "ligA", "label": "ligA", "dg_pred": -1.0, "dg_exp": -1.2},
            {"node_id": "ligB", "label": "ligB", "dg_pred": 0.5, "dg_exp": 0.3},
        ],
        "edges": [
            {
                "edge_id": "FEP_ligA_ligB",
                "from": "ligA",
                "to": "ligB",
                "active": True,
                "grade": "GOOD",
                "ddg_bar": 1.5,
                "ddg_bar_sem": 0.1,
                "ddg_ccc": 1.5,
                "ddg_ccc_sem": 0.1,
                "ddg_exp": 1.5,
                "estimator_used": "bar_qfep",
                "estimator_status": "ok",
                "water_n_valid": 3,
                "water_n_expected": 3,
                "protein_n_valid": 3,
                "protein_n_expected": 3,
            }
        ],
        "cycles": [],
        "raw_edges": {
            "FEP_ligA_ligB": {
                "edge_id": "FEP_ligA_ligB",
                "from": "ligA",
                "to": "ligB",
                "protocol": "eq",
                "1.water": {
                    "exists": True,
                    "has_inputs": True,
                    "fep_stage": "lambda",
                    "temperature": 298,
                    "input_n_lambdas": 11,
                    "n_expected": 3,
                    "is_neq": False,
                    "FEP_result": {m: {"energies": [1.0, 1.1, 0.9]} for m in ("dG", "dGf", "dGr", "dGos", "dGbar")},
                    "replicates": [],
                },
                "2.protein": {
                    "exists": True,
                    "has_inputs": True,
                    "fep_stage": "lambda",
                    "temperature": 298,
                    "input_n_lambdas": 11,
                    "n_expected": 3,
                    "is_neq": False,
                    "FEP_result": {m: {"energies": [2.5, 2.6, 2.4]} for m in ("dG", "dGf", "dGr", "dGos", "dGbar")},
                    "replicates": [],
                },
            }
        },
        "nodes_meta": {"ligA": {"exp_dg": -1.2}, "ligB": {"exp_dg": 0.3}},
    }

    def _cb(out_id: str):
        key = next(k for k in app.callback_map if out_id in k)
        return app.callback_map[key]["callback"].__wrapped__

    compute_cb = _cb("qlig-result-key-store.data")
    badge_cb = _cb("qlig-estimator-status.children")
    map_cb = _cb("qlig-graph-container.children")
    adv_cb = _cb("qlig-allocation-advisor-wrap.children")
    strip_cb = _cb("qlig-strip-counts.children")
    table_cb = _cb("qlig-table-container.children")
    corr_cb = _cb("qlig-corr-ddg-plot.figure")
    drawer_cb = _cb("qlig-drawer-title.children")

    excl = {"edges": [], "nodes": [], "show_only_excluded": False}
    result_key = compute_cb(payload, excl, "bar_qfep", [], "mle")
    assert calls["count"] == 1

    badge_cb(result_key, payload)
    map_cb("CCC-BAR", "calc", None, result_key, "cose", payload, None) if qligfep_tab.cyto is not None else map_cb(
        "CCC-BAR", "calc", None, result_key, None, 0, "cose", payload
    )
    adv_cb(result_key, payload)
    strip_cb("CCC-BAR", "both", result_key, excl, payload)
    if qligfep_tab.dag is not None:
        table_cb("CCC-BAR", "all", [], "", result_key, 0, [], excl, payload, None)
    else:
        table_cb("CCC-BAR", "all", [], "", result_key, 0, [], excl, payload, None, [])
    corr_cb("CCC-BAR", "both", [], result_key, None, excl, payload)
    drawer_cb("FEP_ligA_ligB", result_key, "CCC-BAR", payload)
    assert calls["count"] == 1

    drawer_cb("FEP_ligA_ligB", result_key, "CCC-BAR", payload)
    corr_cb("CCC-BAR", "both", [], result_key, "FEP_ligA_ligB", excl, payload)
    assert calls["count"] == 1


def test_e1c_e2_production_defaults_csvr_and_gui_fast_preset_is_3fs():
    for ts, hmr in (("1fs", 0.0), ("2fs", 0.0), ("3fs", 2.5), ("4fs", 3.024)):
        cfg = get_production_config(ts, shell_radius=25, hmr_mass=hmr)
        assert cfg.params.thermostat == "csvr"
        assert cfg.params.bath_coupling == pytest.approx(100.0)

    cfg_ber = get_production_config("2fs", shell_radius=25, thermostat="berendsen")
    assert cfg_ber.params.thermostat == "berendsen"
    assert cfg_ber.params.bath_coupling == pytest.approx(10.0)

    neq_cfg = get_neq_endpoint_config("2fs", shell_radius=25, steps=1000)
    assert neq_cfg.thermostat == "csvr"
    assert neq_cfg.bath_coupling == pytest.approx(100.0)

    eq_cfgs = get_equilibration_configs("2fs", shell_radius=25)
    assert all(stage.params.thermostat is None for stage in eq_cfgs)

    fast_preset = qligfep_tab.resolve_md_settings(hmr=["on"], timestep_override="auto")
    assert fast_preset["timestep"] == "3fs"
    assert fast_preset["hmr_mass"] == pytest.approx(2.5)
