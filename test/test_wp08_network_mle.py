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
from QligFEP.analysis_qc import (
    extract_mapping_anchors,
    solve_cycle_closure_mle,
    solve_cycle_closure_sfc,
)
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


# ---------------------------------------------------------------------------
# 4. PERF-C: Fast direct pinned-Laplacian SFC solver vs reference sweep mode
# ---------------------------------------------------------------------------


def _assert_sfc_parity(direct: dict, sweep: dict, *, atol: float = 1e-8) -> dict[str, float]:
    assert direct["method"] == "sfc"
    assert sweep["method"] == "sfc"
    assert direct["total_dof"] == sweep["total_dof"]
    assert direct["total_chi2"] == pytest.approx(sweep["total_chi2"], abs=atol)
    if direct["trace_cov"] is None:
        assert sweep["trace_cov"] is None
    else:
        assert direct["trace_cov"] == pytest.approx(sweep["trace_cov"], abs=atol)

    max_dg_diff = 0.0
    max_sem_diff = 0.0
    for nid, n_dir in direct["nodes"].items():
        n_swp = sweep["nodes"][nid]
        dg_diff = abs(n_dir["dg"] - n_swp["dg"])
        max_dg_diff = max(max_dg_diff, dg_diff)
        assert dg_diff <= atol, f"node {nid} dg diff {dg_diff}"
        if n_dir["sem"] is None:
            assert n_swp["sem"] is None
        else:
            sem_diff = abs(n_dir["sem"] - n_swp["sem"])
            max_sem_diff = max(max_sem_diff, sem_diff)
            assert sem_diff <= atol, f"node {nid} sem diff {sem_diff}"

    max_cov_diff = 0.0
    for c_dir, c_swp in zip(direct["components"], sweep["components"]):
        assert c_dir["nodes"] == c_swp["nodes"]
        if c_dir["cov_nodes"] is None:
            assert c_swp["cov_nodes"] is None
        else:
            cov_d = np.asarray(c_dir["cov_nodes"], dtype=float)
            cov_s = np.asarray(c_swp["cov_nodes"], dtype=float)
            cov_diff = float(np.max(np.abs(cov_d - cov_s)))
            max_cov_diff = max(max_cov_diff, cov_diff)
            assert cov_diff <= atol, f"component {c_dir['component']} cov diff {cov_diff}"

    max_edge_ddg_diff = 0.0
    max_edge_sem_diff = 0.0
    for e_dir, e_swp in zip(direct["edges"], sweep["edges"]):
        assert e_dir["edge_id"] == e_swp["edge_id"]
        if e_dir["ddg_ccc"] is None:
            assert e_swp["ddg_ccc"] is None
            continue
        ddg_diff = abs(e_dir["ddg_ccc"] - e_swp["ddg_ccc"])
        sem_diff = abs(e_dir["sem_ccc"] - e_swp["sem_ccc"])
        max_edge_ddg_diff = max(max_edge_ddg_diff, ddg_diff)
        max_edge_sem_diff = max(max_edge_sem_diff, sem_diff)
        assert ddg_diff <= atol
        assert sem_diff <= atol
        assert abs(e_dir["residual"] - e_swp["residual"]) <= atol

    return {
        "max_dg_diff": max_dg_diff,
        "max_sem_diff": max_sem_diff,
        "max_cov_diff": max_cov_diff,
        "max_edge_ddg_diff": max_edge_ddg_diff,
        "max_edge_sem_diff": max_edge_sem_diff,
    }


@pytest.mark.parametrize(
    "anchors",
    [
        None,
        {"A": -9.4},
        {"D": -11.2},  # pin_node != 0
        {"B": -8.1, "D": -11.2},  # multi-anchor gauge
    ],
)
def test_solve_cycle_closure_sfc_direct_matches_sweep_and_mle(anchors):
    # Includes cycles and parallel edges (same and opposite directions)
    edges = [
        {"edge_id": "eAB_1", "from": "A", "to": "B", "ddg": 1.25, "sem": 0.22},
        {"edge_id": "eAB_2", "from": "B", "to": "A", "ddg": -1.10, "sem": 0.30},
        {"edge_id": "eBC", "from": "B", "to": "C", "ddg": 1.15, "sem": 0.35},
        {"edge_id": "eAC", "from": "A", "to": "C", "ddg": 2.10, "sem": 0.18},
        {"edge_id": "eAD", "from": "A", "to": "D", "ddg": -0.60, "sem": 0.40},
        {"edge_id": "eCD", "from": "C", "to": "D", "ddg": -2.85, "sem": 0.27},
    ]

    res_auto = solve_cycle_closure_sfc(edges, anchors=anchors, n_samples=500, seed=7)
    res_direct = solve_cycle_closure_sfc(edges, anchors=anchors, n_samples=500, seed=7, solver="direct")
    res_sweep = solve_cycle_closure_sfc(
        edges, anchors=anchors, n_samples=500, seed=7, solver="sweep", tol=1e-12
    )
    res_mle = solve_cycle_closure_mle(edges, anchors=anchors)

    _assert_sfc_parity(res_auto, res_direct, atol=1e-15)
    _assert_sfc_parity(res_direct, res_sweep, atol=1e-8)

    for nid, n_mle in res_mle["nodes"].items():
        assert res_direct["nodes"][nid]["dg"] == pytest.approx(n_mle["dg"], abs=1e-12)


def test_solve_cycle_closure_sfc_edge_cases():
    # Disconnected: 2-node anchored, 2-node unanchored, 4-node cycle, isolated anchored, isolated unanchored
    edges = [
        {"edge_id": "eAB", "from": "A", "to": "B", "ddg": 1.0, "sem": 0.2},
        {"edge_id": "eCD", "from": "C", "to": "D", "ddg": -0.5, "sem": 0.3},
        {"edge_id": "eEF", "from": "E", "to": "F", "ddg": 0.7, "sem": 0.25},
        {"edge_id": "eFG", "from": "F", "to": "G", "ddg": -0.4, "sem": 0.15},
        {"edge_id": "eGH", "from": "G", "to": "H", "ddg": 0.9, "sem": 0.35},
        {"edge_id": "eHE", "from": "H", "to": "E", "ddg": -1.1, "sem": 0.2},
        {"edge_id": "eIsoInactive", "from": "X", "to": "Y", "ddg": None, "sem": 0.2},
    ]
    anchors = {"B": -8.0, "Z": -10.0}

    res_direct = solve_cycle_closure_sfc(edges, anchors=anchors, n_samples=400, seed=11, solver="direct")
    res_sweep = solve_cycle_closure_sfc(
        edges, anchors=anchors, n_samples=400, seed=11, solver="sweep", tol=1e-12
    )
    _assert_sfc_parity(res_direct, res_sweep, atol=1e-8)

    # Single-anchor 2-node component pinned at B has exact zero variance on B
    assert res_direct["nodes"]["B"]["dg"] == pytest.approx(-8.0, abs=1e-12)
    assert res_direct["nodes"]["B"]["sem"] == pytest.approx(0.0, abs=1e-12)
    assert res_direct["nodes"]["A"]["dg"] == pytest.approx(-9.0, abs=1e-12)

    # Threshold fallback: direct_max_nodes=3 routes 4-node component to sweep while 2-node uses direct
    res_mixed = solve_cycle_closure_sfc(
        edges, anchors=anchors, n_samples=400, seed=11, solver="auto", direct_max_nodes=3, tol=1e-12
    )
    _assert_sfc_parity(res_direct, res_mixed, atol=1e-8)

    # Deterministic fallback when n_samples=0 matches sweep and MLE
    res_det_dir = solve_cycle_closure_sfc(edges, anchors=anchors, n_samples=0, seed=11, solver="direct")
    res_det_swp = solve_cycle_closure_sfc(
        edges, anchors=anchors, n_samples=0, seed=11, solver="sweep", tol=1e-12
    )
    _assert_sfc_parity(res_det_dir, res_det_swp, atol=1e-8)

    with pytest.raises(ValueError, match="Unsupported SFC solver"):
        solve_cycle_closure_sfc(edges, solver="unknown")


def test_solve_cycle_closure_sfc_100_node_parity_and_speedup():
    import time

    rng = np.random.default_rng(20261201)
    n_nodes = 100
    nodes = [f"L{i:03d}" for i in range(n_nodes)]
    true_dg = rng.normal(-8.5, 1.5, size=n_nodes)

    edges: list[dict] = []
    seen_pairs: set[tuple[int, int]] = set()
    # Random spanning tree guarantees connectivity
    for i in range(1, n_nodes):
        j = int(rng.integers(0, i))
        sem = float(rng.uniform(0.15, 0.75))
        ddg = float(true_dg[i] - true_dg[j] + rng.normal(0.0, sem))
        edges.append({"edge_id": f"e_{j}_{i}", "from": nodes[j], "to": nodes[i], "ddg": ddg, "sem": sem})
        seen_pairs.add((min(i, j), max(i, j)))

    # Add 200 random cycle edges (total 299 edges, mean degree ~6)
    while len(edges) < 299:
        u = int(rng.integers(0, n_nodes))
        v = int(rng.integers(0, n_nodes))
        if u == v or (min(u, v), max(u, v)) in seen_pairs:
            continue
        seen_pairs.add((min(u, v), max(u, v)))
        sem = float(rng.uniform(0.15, 0.75))
        ddg = float(true_dg[v] - true_dg[u] + rng.normal(0.0, sem))
        edges.append({"edge_id": f"e_{u}_{v}", "from": nodes[u], "to": nodes[v], "ddg": ddg, "sem": sem})

    anchors = {nodes[0]: float(true_dg[0]), nodes[50]: float(true_dg[50])}

    t0 = time.perf_counter()
    res_direct = solve_cycle_closure_sfc(edges, anchors=anchors, n_samples=1000, seed=42)
    t_direct = time.perf_counter() - t0

    t1 = time.perf_counter()
    res_sweep = solve_cycle_closure_sfc(edges, anchors=anchors, n_samples=1000, seed=42, solver="sweep")
    t_sweep = time.perf_counter() - t1

    diffs = _assert_sfc_parity(res_direct, res_sweep, atol=1e-8)
    assert max(diffs.values()) <= 1e-8
    assert t_direct < t_sweep / 5.0, (
        f"Expected direct solver to be >=5x faster on 100-node network "
        f"(direct={t_direct:.4f}s, sweep={t_sweep:.4f}s)"
    )
