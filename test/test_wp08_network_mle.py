"""Unit tests for WP-08: network MLE covariance, replicate allocation, and CLI parity."""

from __future__ import annotations

import json
import math
import sys
from argparse import Namespace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from QligFEP import analyze_FEP
from QligFEP.analysis_qc import extract_mapping_anchors, solve_cycle_closure_mle
from QligFEP.gui.services.qligfep_service import load_qligfep_project
from QligFEP.pipeline.allocation import (
    allocate_replicates,
    score_next_replicate,
    select_next_edge,
)


def _brute_force_wls(
    edges: list[dict],
    *,
    anchors: dict[str, float] | None = None,
) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Solve WLS directly from normal / KKT / eliminated equations for reference."""
    nodes = sorted({e["from"] for e in edges} | {e["to"] for e in edges})
    idx = {n: i for i, n in enumerate(nodes)}
    n_v = len(nodes)
    m = len(edges)

    A = np.zeros((m, n_v), dtype=float)
    y = np.zeros(m, dtype=float)
    w = np.zeros(m, dtype=float)
    for r, e in enumerate(edges):
        A[r, idx[e["from"]]] = -1.0
        A[r, idx[e["to"]]] = 1.0
        y[r] = float(e["ddg"])
        w[r] = 1.0 / (float(e["sem"]) ** 2)

    W = np.diag(w)
    L = A.T @ W @ A
    rhs = A.T @ W @ y

    if anchors and len(anchors) == 1:
        anchor_node, anchor_val = next(iter(anchors.items()))
        a_idx = idx[anchor_node]
        free_idx = [i for i in range(n_v) if i != a_idx]
        A_free = A[:, free_idx]
        y_adj = y - A[:, a_idx] * anchor_val
        L_free = A_free.T @ W @ A_free
        cov_free = np.linalg.inv(L_free)
        g_free = cov_free @ (A_free.T @ W @ y_adj)
        g = np.zeros(n_v, dtype=float)
        g[a_idx] = anchor_val
        g[free_idx] = g_free
        cov = np.zeros((n_v, n_v), dtype=float)
        cov[np.ix_(free_idx, free_idx)] = cov_free
        return nodes, g, cov

    c = np.zeros(n_v, dtype=float)
    if anchors:
        for a in anchors:
            c[idx[a]] = 1.0 / len(anchors)
        target = float(np.mean(list(anchors.values())))
    else:
        c[:] = 1.0 / n_v
        target = 0.0

    # KKT system enforces c^T g = target while minimizing (A g - y)^T W (A g - y).
    kkt = np.zeros((n_v + 1, n_v + 1), dtype=float)
    kkt[:n_v, :n_v] = L
    kkt[:n_v, n_v] = c
    kkt[n_v, :n_v] = c
    kkt_inv = np.linalg.inv(kkt)
    sol = kkt_inv @ np.concatenate([rhs, [target]])
    g = sol[:n_v]
    cov = kkt_inv[:n_v, :n_v]
    return nodes, g, cov


def _write_synthetic_qfep_out(path: Path, bar_total: float) -> None:
    """Write a minimal valid qfep.out file whose BAR sum equals ``bar_total``."""
    lambdas = [1.0, 0.5, 0.0]
    half = 0.5 * bar_total
    lines = [
        "# Part 0: Average energies for all states in all files",
        "--> Name of file number 1: md_1.en",
    ]
    for idx, lam in enumerate(lambdas):
        lines.append(
            f"md_{idx + 1}.en  1  1000  {lam:.6f}  -10.0  1.0  2.0  3.0  0.5  -5.0  -2.0  "
            f"-1.0  -0.5  -2.0  -0.4  -3.0  -1.0  0.10"
        )
    lines.extend(
        [
            "",
            "# Part 1: Free energy perturbation summary:",
            "# lambda(1)      dGf sum(dGf)      dGr sum(dGr)     <dG>",
            f"   {lambdas[0]:.6f}     0.000     0.000  {-half:8.3f}  {-bar_total:8.3f}     0.000",
            f"   {lambdas[1]:.6f}  {half:8.3f}  {half:8.3f}  {-half:8.3f}  {-half:8.3f}  {half:8.3f}",
            f"   {lambdas[2]:.6f}  {half:8.3f}  {bar_total:8.3f}     0.000     0.000  {bar_total:8.3f}",
            "",
            "# Part 4: Termodynamic integration:",
            "# lambda(1)      dGti    sum(dGti)",
            f"   {lambdas[0]:.6f}     0.000     0.000",
            "",
            "# Part 5: Overlap sampling Lu et al:",
            "# lambda(1)      dG    sum(dG)",
            f"   {lambdas[0]:.6f}     0.000     0.000",
            f"   {lambdas[1]:.6f}  {half:8.3f}  {half:8.3f}",
            f"   {lambdas[2]:.6f}  {half:8.3f}  {bar_total:8.3f}",
            "",
            "# Part 6: BAR Bennet:",
            "# lambda(1)      dG    sum(dG)",
            f"   {lambdas[0]:.6f}     0.000     0.000",
            f"   {lambdas[1]:.6f}  {half:8.3f}  {half:8.3f}",
            f"   {lambdas[2]:.6f}  {half:8.3f}  {bar_total:8.3f}",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# 1. Node covariance in solve_cycle_closure_mle vs brute-force WLS
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "anchors",
    [
        None,
        {"A": -9.4},
        {"A": -9.4, "C": -7.1},
    ],
)
def test_solve_cycle_closure_mle_covariance_matches_brute_force_wls(anchors):
    edges = [
        {"edge_id": "eAB", "from": "A", "to": "B", "ddg": 1.25, "sem": 0.22},
        {"edge_id": "eBC", "from": "B", "to": "C", "ddg": 1.15, "sem": 0.35},
        {"edge_id": "eAC", "from": "A", "to": "C", "ddg": 2.10, "sem": 0.18},
        {"edge_id": "eAD", "from": "A", "to": "D", "ddg": -0.60, "sem": 0.40},
        {"edge_id": "eCD", "from": "C", "to": "D", "ddg": -2.85, "sem": 0.27},
    ]

    res = solve_cycle_closure_mle(edges, anchors=anchors)
    nodes, g_ref, cov_ref = _brute_force_wls(edges, anchors=anchors)

    comp = res["components"][0]
    assert comp["nodes"] == nodes
    cov_mle = np.asarray(comp["cov_nodes"], dtype=float)
    assert cov_mle.shape == (len(nodes), len(nodes))
    np.testing.assert_allclose(cov_mle, cov_ref, atol=1e-12, rtol=1e-12)
    assert comp["trace_cov"] == pytest.approx(float(np.trace(cov_ref)), abs=1e-12)
    assert res["trace_cov"] == pytest.approx(float(np.trace(cov_ref)), abs=1e-12)

    if anchors is None:
        # Zero-mean gauge covariance is exactly the Moore-Penrose pseudoinverse of L.
        idx = {n: i for i, n in enumerate(nodes)}
        A = np.zeros((len(edges), len(nodes)), dtype=float)
        w = np.zeros(len(edges), dtype=float)
        for r, e in enumerate(edges):
            A[r, idx[e["from"]]] = -1.0
            A[r, idx[e["to"]]] = 1.0
            w[r] = 1.0 / (e["sem"] ** 2)
        L_pinv = np.linalg.pinv(A.T @ (w[:, None] * A), rcond=1e-12)
        np.testing.assert_allclose(cov_mle, L_pinv, atol=1e-12, rtol=1e-12)

    for i, node in enumerate(nodes):
        assert res["nodes"][node]["dg"] == pytest.approx(g_ref[i], abs=1e-12)
        assert res["nodes"][node]["sem"] == pytest.approx(math.sqrt(cov_ref[i, i]), abs=1e-12)
        for j, other in enumerate(nodes):
            assert res["node_covariance"][node][other] == pytest.approx(cov_ref[i, j], abs=1e-12)

    for edge in res["edges"]:
        u, v = edge["from"], edge["to"]
        iu, iv = nodes.index(u), nodes.index(v)
        var_e = cov_ref[iv, iv] + cov_ref[iu, iu] - 2.0 * cov_ref[iu, iv]
        assert edge["sem_ccc"] == pytest.approx(math.sqrt(var_e), abs=1e-12)


def test_solve_cycle_closure_mle_covariance_disconnected_and_isolated():
    edges = [
        {"edge_id": "eAB", "from": "A", "to": "B", "ddg": 1.0, "sem": 0.2},
        {"edge_id": "eCD", "from": "C", "to": "D", "ddg": -0.5, "sem": 0.3},
    ]
    res = solve_cycle_closure_mle(edges, anchors={"A": -8.0, "Z": -10.0})
    assert len(res["components"]) == 3
    by_nodes = {tuple(c["nodes"]): c for c in res["components"]}

    # Anchored 2-node component: A has 0 variance, B has 0.2^2 = 0.04
    np.testing.assert_allclose(by_nodes[("A", "B")]["cov_nodes"], [[0.0, 0.0], [0.0, 0.04]], atol=1e-12)
    # Unanchored 2-node component: L = [[1/0.09, -1/0.09], [-1/0.09, 1/0.09]], L^+ = 0.0225 * [[1, -1], [-1, 1]]
    np.testing.assert_allclose(
        by_nodes[("C", "D")]["cov_nodes"],
        [[0.0225, -0.0225], [-0.0225, 0.0225]],
        atol=1e-12,
    )
    # Isolated anchored node Z
    np.testing.assert_allclose(by_nodes[("Z",)]["cov_nodes"], [[0.0]], atol=1e-12)
    assert res["trace_cov"] == pytest.approx(0.04 + 0.045, abs=1e-12)
    assert "C" not in res["node_covariance"]["A"]


# ---------------------------------------------------------------------------
# 2. Greedy replicate allocation (pipeline/allocation.py)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("anchors", [None, {"A": -8.5}, {"A": -8.5, "D": -9.1}])
def test_score_next_replicate_matches_exact_recomputation(anchors):
    edges = [
        {"edge_id": "eAB", "from": "A", "to": "B"},
        {"edge_id": "eBC", "from": "B", "to": "C"},
        {"edge_id": "eAC", "from": "A", "to": "C"},
        {"edge_id": "eCD", "from": "C", "to": "D"},
    ]
    sigmas = {"eAB": 0.45, "eBC": 0.20, "eAC": 0.70, "eCD": 0.35}
    counts = {"eAB": 3, "eBC": 4, "eAC": 3, "eCD": 2}

    base_edges = [
        {**e, "ddg": 0.0, "sem": sigmas[e["edge_id"]] / math.sqrt(counts[e["edge_id"]])}
        for e in edges
    ]
    base_trace = solve_cycle_closure_mle(base_edges, anchors=anchors, min_sem=1e-12)["trace_cov"]

    ranked = score_next_replicate(edges, sigmas, counts, anchors=anchors)
    assert len(ranked) == len(edges)
    for cand in ranked:
        eid = cand["edge_id"]
        next_edges = [
            {
                **e,
                "ddg": 0.0,
                "sem": sigmas[e["edge_id"]]
                / math.sqrt(counts[e["edge_id"]] + (1 if e["edge_id"] == eid else 0)),
            }
            for e in edges
        ]
        next_trace = solve_cycle_closure_mle(next_edges, anchors=anchors, min_sem=1e-12)["trace_cov"]
        expected_delta = base_trace - next_trace
        assert cand["delta_trace"] == pytest.approx(expected_delta, abs=1e-12)
        assert cand["score"] == pytest.approx(expected_delta, abs=1e-12)

    assert select_next_edge(edges, sigmas, counts, anchors=anchors) == ranked[0]["edge_id"]


def test_select_next_edge_prioritizes_upstream_bridge_and_noisy_cycle_edge():
    # On anchored tree A -> B -> C with equal sigma and counts, A->B reduces variance of both B and C.
    tree_edges = [
        {"edge_id": "eAB", "from": "A", "to": "B"},
        {"edge_id": "eBC", "from": "B", "to": "C"},
    ]
    assert (
        select_next_edge(
            tree_edges,
            sigmas={"eAB": 0.5, "eBC": 0.5},
            counts={"eAB": 3, "eBC": 3},
            anchors={"A": -8.0},
        )
        == "eAB"
    )

    # On symmetric cycle with one noisier bottleneck edge, greedy picks highest reduction edge
    # (in a triangle, strengthening a noisy edge helps less than strengthening two tight edges ONLY
    # when the noisy edge is extreme; for moderate sigma differences, check ranking consistency).
    cyc_edges = [
        {"edge_id": "eAB", "from": "A", "to": "B"},
        {"edge_id": "eBC", "from": "B", "to": "C"},
        {"edge_id": "eCA", "from": "C", "to": "A"},
    ]
    # Star-like asymmetric noise on 4-node cycle where two edges to hub A are tight and one leaf edge is noisy
    star_cyc = cyc_edges + [{"edge_id": "eAD", "from": "A", "to": "D"}]
    chosen = select_next_edge(
        star_cyc,
        sigmas={"eAB": 0.2, "eBC": 0.2, "eCA": 0.2, "eAD": 1.2},
        counts={"eAB": 3, "eBC": 3, "eCA": 3, "eAD": 3},
    )
    assert chosen == "eAD"


def test_allocate_replicates_monotonic_budget_costs_and_caps():
    edges = [
        {"edge_id": "eAB", "from": "A", "to": "B"},
        {"edge_id": "eBC", "from": "B", "to": "C"},
        {"edge_id": "eAC", "from": "A", "to": "C"},
    ]
    sigmas = {"eAB": 0.8, "eBC": 0.3, "eAC": 0.3}
    init_counts = {"eAB": 3, "eBC": 3, "eAC": 3}

    plan = allocate_replicates(edges, sigmas, init_counts, budget=5, anchors={"A": -9.0})
    assert sum(plan["counts"].values()) == sum(init_counts.values()) + 5
    assert plan["budget_used"] == pytest.approx(5.0)
    assert plan["budget_remaining"] == pytest.approx(0.0)
    assert len(plan["allocations"]) == 5

    traces = [plan["initial_trace_cov"]] + [a["trace_cov_after"] for a in plan["allocations"]]
    assert all(traces[i + 1] < traces[i] for i in range(len(traces) - 1))
    assert plan["final_trace_cov"] == pytest.approx(traces[-1], abs=1e-12)

    # Cap eBC and eAC at 3 so all extra replicates must go to eAB
    capped = allocate_replicates(
        edges,
        sigmas,
        init_counts,
        budget=4,
        anchors={"A": -9.0},
        max_counts={"eBC": 3, "eAC": 3},
    )
    assert capped["counts"] == {"eAB": 7, "eBC": 3, "eAC": 3}

    # Costs respected when selecting & stopping
    costly = allocate_replicates(
        edges,
        sigmas,
        init_counts,
        budget=2.5,
        edge_costs={"eAB": 2.0, "eBC": 1.0, "eAC": 1.0},
    )
    assert costly["budget_used"] <= 2.5 + 1e-12


def test_allocation_validation_errors():
    edges = [{"edge_id": "eAB", "from": "A", "to": "B"}]
    with pytest.raises(ValueError, match="count >= 1"):
        score_next_replicate(edges, {"eAB": 0.3}, {"eAB": 0})
    with pytest.raises(ValueError, match="Missing or non-finite sigma"):
        score_next_replicate(edges, {}, {"eAB": 3})
    with pytest.raises(ValueError, match="budget must be >= 0"):
        allocate_replicates(edges, {"eAB": 0.3}, {"eAB": 3}, budget=-1)
    with pytest.raises(ValueError, match="cost must be finite and > 0"):
        score_next_replicate(edges, {"eAB": 0.3}, {"eAB": 3}, edge_costs={"eAB": 0.0})


# ---------------------------------------------------------------------------
# 3. analyze_FEP.py --network-mle CLI & exact GUI parity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("with_anchors", [True, False])
def test_analyze_fep_network_mle_matches_gui_node_dg_exactly(monkeypatch, tmp_path, with_anchors):
    edges_spec = [
        {"from": "L1", "to": "L2", "same_charge": True},
        {"from": "L2", "to": "L3", "same_charge": True},
        {"from": "L1", "to": "L3", "same_charge": True},
        {"from": "L3", "to": "L4", "same_charge": True},
        {"from": "L1", "to": "L4", "same_charge": True},
    ]
    nodes_spec = {
        "L1": {"smiles": "c1ccccc1", "formal_charge": 0},
        "L2": {"smiles": "Cc1ccccc1", "formal_charge": 0},
        "L3": {"smiles": "CCc1ccccc1", "formal_charge": 0},
        "L4": {"smiles": "Fc1ccccc1", "formal_charge": 0},
    }
    if with_anchors:
        nodes_spec["L1"]["dg_value"] = -9.20
        nodes_spec["L3"]["dg_value"] = -7.85

    mapping_path = tmp_path / "mapping.json"
    mapping_path.write_text(
        json.dumps({"nodes": nodes_spec, "edges": edges_spec}, indent=2),
        encoding="utf-8",
    )

    # Distinct per-replicate water and protein BAR energies with realistic noise and closure mismatch
    rep_values = {
        ("L1", "L2"): {"w": [1.10, 1.25, 1.05], "p": [0.10, 0.35, 0.25]},
        ("L2", "L3"): {"w": [0.80, 0.70, 0.95], "p": [2.25, 2.00, 2.30]},
        ("L1", "L3"): {"w": [1.85, 1.90, 1.75], "p": [2.15, 2.40, 2.20]},
        ("L3", "L4"): {"w": [-0.50, -0.40, -0.60], "p": [-1.20, -1.00, -1.35]},
        ("L1", "L4"): {"w": [1.30, 1.45, 1.20], "p": [1.05, 1.25, 0.90]},
    }

    for edge in edges_spec:
        src, dst = edge["from"], edge["to"]
        fep_name = f"FEP_{src}_{dst}"
        vals = rep_values[(src, dst)]
        for sys_name, leg_key in (("1.water", "w"), ("2.protein", "p")):
            edge_dir = tmp_path / sys_name / fep_name
            (edge_dir / "inputfiles").mkdir(parents=True, exist_ok=True)
            for idx in range(3):
                (edge_dir / "inputfiles" / f"md_{idx:04d}.inp").touch()
            for rep_idx, val in enumerate(vals[leg_key], start=1):
                _write_synthetic_qfep_out(
                    edge_dir / "FEP1" / "298" / str(rep_idx) / "qfep.out",
                    bar_total=val,
                )

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "qligfep_analyze",
            "-t",
            "tyk2_test",
            "-j",
            str(mapping_path),
            "-norun",
            "--network-mle",
        ],
    )
    args = analyze_FEP.parse_arguments()
    assert args.network_mle is True
    analyze_FEP.main(args)

    mle_json_path = tmp_path / "tyk2_test_network_mle.json"
    nodes_csv_path = tmp_path / "tyk2_test_network_mle_nodes.csv"
    edges_csv_path = tmp_path / "tyk2_test_network_mle_edges.csv"
    assert mle_json_path.exists()
    assert nodes_csv_path.exists()
    assert edges_csv_path.exists()

    cli_payload = json.loads(mle_json_path.read_text(encoding="utf-8"))
    nodes_df = pd.read_csv(nodes_csv_path).set_index("node_id")
    edges_df = pd.read_csv(edges_csv_path).set_index("edge_id")

    gui_payload = load_qligfep_project(tmp_path, mapping_json=mapping_path, use_cache=False)
    gui_nodes = {row["node_id"]: row for row in gui_payload["nodes"]}
    gui_edges = {row["edge_id"]: row for row in gui_payload["edges"]}

    for nid, gui_node in gui_nodes.items():
        assert cli_payload["nodes"][nid]["dg"] == pytest.approx(gui_node["dg_ccc"], abs=1e-12)
        assert cli_payload["nodes"][nid]["sem"] == pytest.approx(gui_node["dg_sem"], abs=1e-12)
        assert nodes_df.loc[nid, "dg"] == pytest.approx(gui_node["dg_ccc"], abs=1e-12)
        assert nodes_df.loc[nid, "sem"] == pytest.approx(gui_node["dg_sem"], abs=1e-12)

    for eid, gui_edge in gui_edges.items():
        assert edges_df.loc[eid, "ddg_ccc"] == pytest.approx(gui_edge["ddg_ccc"], abs=1e-12)
        assert edges_df.loc[eid, "sem_ccc"] == pytest.approx(gui_edge["ddg_ccc_sem"], abs=1e-12)

    assert extract_mapping_anchors(json.loads(mapping_path.read_text())) == (
        {"L1": -9.20, "L3": -7.85} if with_anchors else {}
    )
