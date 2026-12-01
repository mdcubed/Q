"""Unit tests for Track F2: benchmark_metrics, SFC cycle closure, ABFE-vs-RBFE, and CLI."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from QligFEP.CLI import benchmark_eval_cli
from QligFEP.analysis_qc import solve_cycle_closure_mle, solve_cycle_closure_sfc
from QligFEP.benchmark_metrics import (
    METRIC_NAMES,
    compare_abfe_vs_rbfe,
    compare_arms,
    compute_benchmark_metrics,
    holm_bonferroni,
)


def test_compute_benchmark_metrics_exact_and_deterministic():
    y_true = np.array([-10.5, -9.5, -8.5, -7.5, -6.5, -5.5])
    # Exact constant +2.0 kcal/mol systematic offset -> MUE=2.0, MSE=+2.0, MUE_centered=0.0, R2=1.0
    y_pred = y_true + 2.0

    res1 = compute_benchmark_metrics(y_true, y_pred, n_bootstrap=1000, seed=42, mcc_cutoff=-8.0)
    res2 = compute_benchmark_metrics(y_true, y_pred, n_bootstrap=1000, seed=42, mcc_cutoff=-8.0)
    assert res1 == res2
    assert res1["n"] == 6
    assert res1["n_bootstrap"] == 1000
    assert res1["seed"] == 42

    m = res1["metrics"]
    assert set(m.keys()) == set(METRIC_NAMES)
    assert m["mue"]["value"] == pytest.approx(2.0)
    assert m["rmse"]["value"] == pytest.approx(2.0)
    assert m["mse"]["value"] == pytest.approx(2.0)
    assert m["mue_centered"]["value"] == pytest.approx(0.0, abs=1e-12)
    assert m["r2"]["value"] == pytest.approx(1.0)
    assert m["pearson_r"]["value"] == pytest.approx(1.0)
    assert m["kendall_tau"]["value"] == pytest.approx(1.0)
    assert m["spearman_rho"]["value"] == pytest.approx(1.0)
    assert m["within_1kcal"]["value"] == pytest.approx(0.0)
    assert m["within_2kcal"]["value"] == pytest.approx(1.0)
    # At cutoff -8.0: y_true active {-10.5,-9.5,-8.5} (3); y_pred active {-8.5} (1) -> TP=1, FN=2, TN=3, FP=0
    expected_mcc = (1 * 3 - 0 * 2) / math.sqrt(1 * 3 * 5 * 3)
    assert m["mcc"]["value"] == pytest.approx(expected_mcc)
    assert m["accuracy"]["value"] == pytest.approx(4 / 6)

    for entry in m.values():
        assert entry["ci_low"] - 1e-12 <= entry["value"] <= entry["ci_high"] + 1e-12


def test_compute_benchmark_metrics_edge_cases():
    # Constant predictions should return None for correlations without crashing
    res = compute_benchmark_metrics([-9.0, -8.0, -7.0], [-8.0, -8.0, -8.0], n_bootstrap=50, seed=7)
    assert res["metrics"]["r2"]["value"] is None
    assert res["metrics"]["pearson_r"]["value"] is None
    assert res["metrics"]["mue"]["value"] == pytest.approx(2.0 / 3.0)

    # Empty after NaN filtering
    res_empty = compute_benchmark_metrics([np.nan], [np.nan], n_bootstrap=50)
    assert res_empty["n"] == 0
    assert res_empty["metrics"]["mue"]["value"] is None


def test_holm_bonferroni_and_compare_arms():
    adj = holm_bonferroni([0.01, 0.04, 0.03, None])
    assert adj[0] == pytest.approx(0.03)
    assert adj[1] == pytest.approx(0.06)
    assert adj[2] == pytest.approx(0.06)
    assert adj[3] is None

    rng = np.random.default_rng(123)
    panel_data = {
        "fast_arm": {
            "Tyk2": {"y_true": np.zeros(15), "y_pred": rng.normal(0.0, 0.4, 15), "ids": [f"e{i}" for i in range(15)]},
            "BACE": {"y_true": np.zeros(15), "y_pred": rng.normal(0.0, 0.5, 15), "ids": [f"b{i}" for i in range(15)]},
        },
        "baseline_arm": {
            "Tyk2": {"y_true": np.zeros(15), "y_pred": rng.normal(0.0, 1.5, 15), "ids": [f"e{i}" for i in range(15)]},
            "BACE": {"y_true": np.zeros(15), "y_pred": rng.normal(0.0, 1.6, 15), "ids": [f"b{i}" for i in range(15)]},
        },
    }
    comp = compare_arms(panel_data, baseline="baseline_arm", metric="abs_error", alpha=0.05)
    assert len(comp["comparisons"]) == 2
    for row in comp["comparisons"]:
        assert row["n_paired"] == 15
        assert row["mwu_p"] is not None
        assert row["wilcoxon_p"] is not None
        assert row["mwu_p_adj"] >= row["mwu_p"]
        assert row["wilcoxon_p_adj"] >= row["wilcoxon_p"]
        assert row["diff_mean"] < 0.0

    # DataFrame input with unpaired lengths skips Wilcoxon cleanly while running MWU
    df_arms = pd.DataFrame(
        {
            "arm": ["a"] * 5 + ["b"] * 6,
            "panel": ["T4L"] * 11,
            "abs_error": [0.2, 0.3, 0.25, 0.15, 0.22, 1.1, 1.3, 1.2, 1.4, 1.0, 1.5],
        }
    )
    comp_df = compare_arms(df_arms)
    assert len(comp_df["comparisons"]) == 1
    assert comp_df["comparisons"][0]["n_paired"] == 0
    assert comp_df["comparisons"][0]["wilcoxon_p"] is None
    assert comp_df["comparisons"][0]["mwu_p"] < 0.02


def test_solve_cycle_closure_sfc_matches_mle_schema_and_cycle_closure():
    edges = [
        {"edge_id": "AB", "from": "A", "to": "B", "ddg": -1.2, "sem": 0.2},
        {"edge_id": "BC", "from": "B", "to": "C", "ddg": -0.7, "sem": 0.25},
        {"edge_id": "CA", "from": "C", "to": "A", "ddg": 1.6, "sem": 0.3},
        {"edge_id": "AD", "from": "A", "to": "D", "ddg": 0.8, "sem": 0.2},
        {"edge_id": "BD", "from": "B", "to": "D", "ddg": 1.9, "sem": 0.2},
        {"edge_id": "EF_iso", "from": "E", "to": "F", "ddg": -0.5, "sem": 0.15},
    ]
    anchors = {"A": -9.0}

    mle = solve_cycle_closure_mle(edges, anchors=anchors)
    sfc = solve_cycle_closure_sfc(edges, anchors=anchors, n_samples=1500, seed=42)

    assert sfc["method"] == "sfc"
    for key in ("nodes", "edges", "components", "node_covariance", "trace_cov", "total_chi2", "total_dof"):
        assert key in sfc

    assert sfc["nodes"]["A"]["dg"] == pytest.approx(-9.0)
    assert sfc["nodes"]["A"]["sem"] == pytest.approx(0.0)
    assert sfc["total_dof"] == mle["total_dof"]
    assert sfc["total_chi2"] == pytest.approx(mle["total_chi2"], abs=1e-8)

    for nid in mle["nodes"]:
        assert sfc["nodes"][nid]["dg"] == pytest.approx(mle["nodes"][nid]["dg"], abs=1e-6)
        assert sfc["nodes"][nid]["sem"] == pytest.approx(mle["nodes"][nid]["sem"], abs=0.05)

    # Exact cycle closure around A->B->C->A
    by_id = {e["edge_id"]: e for e in sfc["edges"]}
    assert by_id["AB"]["ddg_ccc"] + by_id["BC"]["ddg_ccc"] + by_id["CA"]["ddg_ccc"] == pytest.approx(0.0, abs=1e-10)
    for e in sfc["edges"]:
        assert e["ddg_ccc"] == pytest.approx(sfc["nodes"][e["to"]]["dg"] - sfc["nodes"][e["from"]]["dg"], abs=1e-10)


def test_compare_abfe_vs_rbfe_with_mle_and_sfc():
    abfe_df = pd.DataFrame(
        {
            "ligand": ["L1", "L2", "L3", "L4"],
            "dG_total": [-8.0, -9.5, -10.2, -7.4],
            "sem_total": [0.2, 0.25, 0.2, 0.3],
            "r_exp_dg": [-9.0, -10.4, -11.0, -8.3],
        }
    )
    rbfe_edges = pd.DataFrame(
        {
            "from": ["L1", "L2", "L3", "L1", "L2"],
            "to": ["L2", "L3", "L1", "L4", "L4"],
            "ddg": [-1.4, -0.8, 2.1, 0.5, 2.0],
            "sem": [0.15, 0.15, 0.2, 0.2, 0.2],
        }
    )

    res_mle = compare_abfe_vs_rbfe(abfe_df, rbfe_edges, closure_method="mle", n_bootstrap=200, seed=42)
    res_sfc = compare_abfe_vs_rbfe(abfe_df, rbfe_edges, closure_method="sfc", n_bootstrap=200, seed=42)

    assert res_mle["closure_method"] == "mle"
    assert res_sfc["closure_method"] == "sfc"
    assert len(res_mle["edge_comparison"]) == 5
    assert len(res_mle["node_comparison"]) == 4

    # L1->L2 implied ABFE ddG = -9.5 - (-8.0) = -1.5, raw RBFE = -1.4 -> residual_raw = -0.1
    l12 = next(r for r in res_mle["edge_comparison"] if r["from"] == "L1" and r["to"] == "L2")
    assert l12["ddg_abfe_implied"] == pytest.approx(-1.5)
    assert l12["residual_raw"] == pytest.approx(-0.1)

    for key in (
        "abfe_implied_vs_rbfe_raw",
        "abfe_implied_vs_rbfe_ccc",
        "abfe_vs_rbfe_nodes",
        "abfe_vs_exp",
        "rbfe_nodes_vs_exp",
    ):
        assert key in res_mle["stats"]
        assert key in res_sfc["stats"]
    assert res_mle["stats"]["abfe_vs_exp"]["metrics"]["mue_centered"]["value"] < 0.3


def test_qfep_benchmark_eval_cli_formats_and_outputs(tmp_path):
    # 1. QresFEP CSV evaluation
    resfep_csv = tmp_path / "resfep_results.csv"
    pd.DataFrame(
        {
            "mutation": ["S242A", "Y271F", "W246A"],
            "ddG_fold": [1.1, 0.4, 2.3],
            "ddG_fold_sem": [0.2, 0.15, 0.3],
            "ddG_exp": [1.0, 0.6, 2.0],
        }
    ).to_csv(resfep_csv, index=False)

    out1 = tmp_path / "out_resfep"
    args1 = benchmark_eval_cli.build_parser().parse_args(
        [str(resfep_csv), "--n-bootstrap", "100", "--seed", "42", "-o", str(out1), "--prefix", "resfep_eval"]
    )
    res1 = benchmark_eval_cli.main(args1)
    assert "resfep_results" in res1
    assert (out1 / "resfep_eval.json").is_file()
    assert (out1 / "resfep_eval.csv").is_file()
    assert (out1 / "resfep_eval.md").is_file()
    assert "mue" in (out1 / "resfep_eval.md").read_text()

    # 2. QABFE vs QligFEP FepReader JSON via --compare-abfe --closure sfc
    abfe_csv = tmp_path / "abfe_summary.csv"
    pd.DataFrame(
        {
            "ligand": ["L1", "L2", "L3"],
            "dG_total": [-8.2, -9.6, -10.5],
            "sem_total": [0.2, 0.2, 0.2],
            "r_exp_dg": [-9.1, -10.5, -11.3],
        }
    ).to_csv(abfe_csv, index=False)

    qligfep_json = tmp_path / "ddG.json"
    qligfep_json.write_text(
        json.dumps(
            {
                "result": {
                    "ddGbar": {
                        "FEP_L1_L2": {"from": "L1", "to": "L2", "ddGbar_avg": -1.35, "ddGbar_sem": 0.15},
                        "FEP_L2_L3": {"from": "L2", "to": "L3", "ddGbar_avg": -0.85, "ddGbar_sem": 0.15},
                        "FEP_L3_L1": {"from": "L3", "to": "L1", "ddGbar_avg": 2.25, "ddGbar_sem": 0.2},
                    },
                    "experimental": {
                        "FEP_L1_L2": {"from": "L1", "to": "L2", "value": -1.4},
                        "FEP_L2_L3": {"from": "L2", "to": "L3", "value": -0.8},
                        "FEP_L3_L1": {"from": "L3", "to": "L1", "value": 2.2},
                    },
                }
            }
        )
    )
    out2 = tmp_path / "out_abfe_vs_rbfe"
    args2 = benchmark_eval_cli.build_parser().parse_args(
        [
            "--compare-abfe", str(abfe_csv), str(qligfep_json),
            "--closure", "sfc",
            "--n-bootstrap", "100",
            "-o", str(out2),
            "--prefix", "comp",
        ]
    )
    res2 = benchmark_eval_cli.main(args2)
    assert res2["closure_method"] == "sfc"
    assert (out2 / "comp.json").is_file()
    assert (out2 / "comp_edges.csv").is_file()
    assert (out2 / "comp_nodes.csv").is_file()
    assert (out2 / "comp.md").is_file()

    # 3. --compare-arms across CSVs
    arm_a = tmp_path / "arm_a.csv"
    arm_b = tmp_path / "arm_b.csv"
    pd.DataFrame({"id": ["L1", "L2", "L3", "L4"], "y_true": [-9.0, -8.0, -7.0, -6.0], "y_pred": [-9.1, -8.2, -6.9, -6.1]}).to_csv(arm_a, index=False)
    pd.DataFrame({"id": ["L1", "L2", "L3", "L4"], "y_true": [-9.0, -8.0, -7.0, -6.0], "y_pred": [-7.5, -6.5, -5.0, -4.5]}).to_csv(arm_b, index=False)

    out3 = tmp_path / "out_arms"
    args3 = benchmark_eval_cli.build_parser().parse_args(
        [
            "--compare-arms", f"new:Tyk2={arm_a}", f"old:Tyk2={arm_b}",
            "--baseline", "old",
            "--n-bootstrap", "50",
            "-o", str(out3),
            "--prefix", "arms",
        ]
    )
    res3 = benchmark_eval_cli.main(args3)
    assert res3["arm_comparison"]["comparisons"][0]["n_paired"] == 4
    assert (out3 / "arms_pairwise.csv").is_file()
    assert (out3 / "arms.md").is_file()
