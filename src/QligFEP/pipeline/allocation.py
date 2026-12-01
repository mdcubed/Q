"""Greedy replicate allocation for FEP perturbation networks.

Selects the next replicate edge to run by maximizing the reduction in
``trace(Cov_nodes)`` of the gauge-fixed network MLE covariance matrix.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from QligFEP.analysis_qc import solve_cycle_closure_mle


def _normalize_allocation_edges(
    edges: Sequence[Mapping[str, Any]],
    sigmas: Mapping[str, float] | None,
    counts: Mapping[str, int] | None,
    *,
    min_sigma: float,
) -> list[dict[str, Any]]:
    normalized: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for idx, rec in enumerate(edges):
        src = str(rec["from"])
        dst = str(rec["to"])
        edge_id = str(rec.get("edge_id") or rec.get("fep") or f"FEP_{src}_{dst}_{idx}")
        if edge_id in seen_ids:
            raise ValueError(f"Duplicate edge_id '{edge_id}' in allocation edges.")
        seen_ids.add(edge_id)

        is_active = bool(rec.get("active", True)) and src != dst
        if not is_active:
            continue

        raw_sigma = sigmas.get(edge_id) if sigmas is not None else rec.get("sigma", rec.get("std"))
        if raw_sigma is None or not np.isfinite(float(raw_sigma)):
            raise ValueError(f"Missing or non-finite sigma for active edge '{edge_id}'.")
        sigma_val = max(float(raw_sigma), float(min_sigma))

        raw_count = counts.get(edge_id) if counts is not None else rec.get("n_reps", rec.get("count"))
        if raw_count is None:
            raise ValueError(f"Missing replicate count for active edge '{edge_id}'.")
        count_val = int(raw_count)
        if count_val < 1:
            raise ValueError(f"Active edge '{edge_id}' must have count >= 1 (got {count_val}).")

        normalized.append(
            {
                "edge_id": edge_id,
                "from": src,
                "to": dst,
                "sigma": sigma_val,
                "count": count_val,
                "sem": sigma_val / math.sqrt(float(count_val)),
            }
        )
    return normalized


def _solve_covariance(
    norm_edges: Sequence[Mapping[str, Any]],
    *,
    anchors: Mapping[str, float] | None,
    min_sigma: float,
) -> dict[str, Any]:
    mle_edges = [
        {
            "edge_id": e["edge_id"],
            "from": e["from"],
            "to": e["to"],
            "ddg": 0.0,
            "sem": e["sem"],
            "active": True,
        }
        for e in norm_edges
    ]
    internal_min_sem = min(1e-12, float(min_sigma) * 1e-6)
    return solve_cycle_closure_mle(
        mle_edges,
        anchors=anchors,
        min_sem=internal_min_sem,
    )


def score_next_replicate(
    edges: Sequence[Mapping[str, Any]],
    sigmas: Mapping[str, float] | None = None,
    counts: Mapping[str, int] | None = None,
    *,
    anchors: Mapping[str, float] | None = None,
    min_sigma: float = 1e-3,
    edge_costs: Mapping[str, float] | None = None,
    max_counts: Mapping[str, int] | None = None,
) -> list[dict[str, Any]]:
    """Rank active edges by the reduction in ``trace(Cov_nodes)`` from adding one replicate.

    Uses the exact rank-1 Sherman-Morrison update on the gauge-fixed node
    covariance matrix ``C``:

        ``delta_trace = (dw * ||C @ a_e||^2) / (1 + dw * a_e^T @ C @ a_e)``

    where ``dw = 1 / sigma_e^2`` is the precision gain from increasing ``n_e`` to
    ``n_e + 1`` (so ``w_e = n_e / sigma_e^2 -> (n_e + 1) / sigma_e^2``) and
    ``a_e = e_{to} - e_{from}``.

    Args:
        edges: Edge records containing ``from``, ``to``, and optionally ``edge_id``/``fep``.
        sigmas: Mapping ``edge_id -> sigma_e`` (per-replicate SD of edge ``ddG``).
        counts: Mapping ``edge_id -> n_e`` (current completed replicate count >= 1).
        anchors: Optional node anchor map ``{node_id: dG_exp}``.
        min_sigma: Lower floor applied to per-edge ``sigma_e``.
        edge_costs: Optional per-edge replicate cost (defaults to ``1.0``).
        max_counts: Optional per-edge maximum replicate cap.

    Returns:
        Candidates sorted descending by ``score = delta_trace / cost``.
    """
    norm_edges = _normalize_allocation_edges(edges, sigmas, counts, min_sigma=min_sigma)
    if not norm_edges:
        return []

    sol = _solve_covariance(norm_edges, anchors=anchors, min_sigma=min_sigma)
    comp_by_node: dict[str, tuple[int, int]] = {}
    cov_mats: dict[int, np.ndarray] = {}
    for comp in sol["components"]:
        cid = int(comp["component"])
        cov_raw = comp.get("cov_nodes")
        if cov_raw is None:
            continue
        cov_mats[cid] = np.asarray(cov_raw, dtype=float)
        for local_idx, node_id in enumerate(comp["nodes"]):
            comp_by_node[node_id] = (cid, local_idx)

    candidates: list[dict[str, Any]] = []
    for e in norm_edges:
        eid = e["edge_id"]
        n_e = e["count"]
        if max_counts is not None and eid in max_counts and n_e >= int(max_counts[eid]):
            continue

        cost = float(edge_costs.get(eid, 1.0)) if edge_costs is not None else 1.0
        if not np.isfinite(cost) or cost <= 0.0:
            raise ValueError(f"Edge '{eid}' cost must be finite and > 0 (got {cost}).")

        cid_u, idx_u = comp_by_node[e["from"]]
        cid_v, idx_v = comp_by_node[e["to"]]
        if cid_u != cid_v:
            continue  # pragma: no cover - active edge endpoints share a component

        cov = cov_mats[cid_u]
        c_diff = cov[:, idx_v] - cov[:, idx_u]
        quad = max(0.0, float(c_diff[idx_v] - c_diff[idx_u]))
        norm_sq = max(0.0, float(np.dot(c_diff, c_diff)))
        sigma_e = e["sigma"]
        delta_w = 1.0 / (sigma_e * sigma_e)
        delta_trace = (delta_w * norm_sq) / (1.0 + delta_w * quad)

        candidates.append(
            {
                "edge_id": eid,
                "from": e["from"],
                "to": e["to"],
                "sigma": sigma_e,
                "count": n_e,
                "cost": cost,
                "delta_trace": float(delta_trace),
                "score": float(delta_trace / cost),
                "sem_before": float(e["sem"]),
                "sem_after": float(sigma_e / math.sqrt(float(n_e + 1))),
            }
        )

    candidates.sort(key=lambda c: (-c["score"], -c["delta_trace"], c["edge_id"]))
    return candidates


def select_next_edge(
    edges: Sequence[Mapping[str, Any]],
    sigmas: Mapping[str, float] | None = None,
    counts: Mapping[str, int] | None = None,
    *,
    anchors: Mapping[str, float] | None = None,
    min_sigma: float = 1e-3,
    edge_costs: Mapping[str, float] | None = None,
    max_counts: Mapping[str, int] | None = None,
) -> str | None:
    """Return the ``edge_id`` whose next replicate maximizes ``trace(Cov_nodes)`` reduction per unit cost."""
    ranked = score_next_replicate(
        edges,
        sigmas,
        counts,
        anchors=anchors,
        min_sigma=min_sigma,
        edge_costs=edge_costs,
        max_counts=max_counts,
    )
    return ranked[0]["edge_id"] if ranked else None


def allocate_replicates(
    edges: Sequence[Mapping[str, Any]],
    sigmas: Mapping[str, float],
    initial_counts: Mapping[str, int],
    budget: float,
    *,
    anchors: Mapping[str, float] | None = None,
    min_sigma: float = 1e-3,
    edge_costs: Mapping[str, float] | None = None,
    max_counts: Mapping[str, int] | None = None,
) -> dict[str, Any]:
    """Greedily allocate ``budget`` additional replicates to minimize ``trace(Cov_nodes)``.

    Args:
        edges: Perturbation graph edges.
        sigmas: Per-edge replicate SD ``sigma_e``.
        initial_counts: Initial completed replicate counts ``{edge_id: n_e}``.
        budget: Total additional replicate budget (number of replicates when costs are 1.0).
        anchors: Optional node anchors ``{node_id: dG_exp}``.
        min_sigma: Floor on ``sigma_e``.
        edge_costs: Optional per-edge cost per replicate (defaults to 1.0).
        max_counts: Optional per-edge maximum replicate cap.

    Returns:
        Dictionary with updated ``counts``, step-by-step ``allocations``,
        ``initial_trace_cov``, ``final_trace_cov``, and budget accounting.
    """
    if budget < 0:
        raise ValueError(f"Allocation budget must be >= 0 (got {budget}).")

    norm_edges = _normalize_allocation_edges(edges, sigmas, initial_counts, min_sigma=min_sigma)
    working_counts: dict[str, int] = {e["edge_id"]: e["count"] for e in norm_edges}
    start_counts = dict(working_counts)

    initial_sol = _solve_covariance(norm_edges, anchors=anchors, min_sigma=min_sigma)
    initial_trace = initial_sol["trace_cov"]
    current_trace = float(initial_trace) if initial_trace is not None else 0.0

    remaining = float(budget)
    allocations: list[dict[str, Any]] = []
    step = 0

    while remaining > 1e-12:
        ranked = score_next_replicate(
            edges,
            sigmas,
            working_counts,
            anchors=anchors,
            min_sigma=min_sigma,
            edge_costs=edge_costs,
            max_counts=max_counts,
        )
        affordable = [cand for cand in ranked if cand["cost"] <= remaining + 1e-12]
        if not affordable:
            break

        best = affordable[0]
        step += 1
        eid = best["edge_id"]
        trace_before = current_trace
        working_counts[eid] += 1
        remaining = max(0.0, remaining - best["cost"])
        current_trace = max(0.0, trace_before - best["delta_trace"])

        allocations.append(
            {
                "step": step,
                "edge_id": eid,
                "from": best["from"],
                "to": best["to"],
                "new_count": working_counts[eid],
                "cost": best["cost"],
                "delta_trace": best["delta_trace"],
                "trace_cov_before": trace_before,
                "trace_cov_after": current_trace,
            }
        )

    final_norm = _normalize_allocation_edges(edges, sigmas, working_counts, min_sigma=min_sigma)
    final_sol = _solve_covariance(final_norm, anchors=anchors, min_sigma=min_sigma)
    final_trace = final_sol["trace_cov"]

    return {
        "counts": working_counts,
        "initial_counts": start_counts,
        "allocations": allocations,
        "initial_trace_cov": initial_trace,
        "final_trace_cov": final_trace,
        "budget_requested": float(budget),
        "budget_used": float(budget) - remaining,
        "budget_remaining": remaining,
    }


__all__ = [
    "allocate_replicates",
    "score_next_replicate",
    "select_next_edge",
]
