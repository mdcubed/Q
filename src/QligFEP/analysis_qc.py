"""Quality-control utilities, convergence grading, and WLS/MLE cycle-closure solver."""

from __future__ import annotations

from collections import deque
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np


def replicate_statistics(energies: Sequence[float]) -> dict:
    """Calculate descriptive statistics for replicate FEP energies.

    Non-finite values are treated as failed or unavailable replicate results and are
    excluded from the descriptive statistics.

    Args:
        energies: Energy values from individual FEP replicates.

    Returns:
        Dictionary containing replicate counts and descriptive statistics.
    """
    values = np.asarray(energies, dtype=float)
    valid_values = values[np.isfinite(values)]

    n_replicates = len(values)
    n_valid = len(valid_values)
    n_failed = n_replicates - n_valid

    if n_valid == 0:
        return {
            "n_replicates": n_replicates,
            "n_valid": 0,
            "n_failed": n_failed,
            "mean": None,
            "std": None,
            "sem": None,
            "range": None,
        }

    if n_valid >= 2:
        std: float | None = float(np.std(valid_values, ddof=1))
        sem: float | None = float(std / np.sqrt(n_valid))
    else:
        std = None
        sem = None

    return {
        "n_replicates": n_replicates,
        "n_valid": n_valid,
        "n_failed": n_failed,
        "mean": float(np.mean(valid_values)),
        "std": std,
        "sem": sem,
        "range": float(np.ptp(valid_values)),
    }


def analyze_fep_edge(
    data: dict,
    system: str,
    fep: str,
    method: str = "dGbar",
) -> dict:
    """Calculate replicate QC statistics for a single FEP edge.

    Args:
        data: FepReader data dictionary.
        system: System containing the FEP edge, e.g. ``2.protein``.
        fep: Name of the FEP edge, e.g. ``FEP_lig1_lig2``.
        method: Energy estimator to analyze. Defaults to ``dGbar``.

    Returns:
        Dictionary containing edge metadata and replicate statistics.
    """
    energies = data[system][fep]["FEP_result"][method]["energies"]
    statistics = replicate_statistics(energies)

    return {
        "system": system,
        "fep": fep,
        "method": method,
        **statistics,
    }


def analyze_fep_system(
    data: dict,
    system: str,
    method: str = "dGbar",
) -> list[dict]:
    """Calculate replicate QC statistics for all FEP edges in a system.

    Args:
        data: FepReader data dictionary.
        system: System containing the FEP edges, e.g. ``2.protein``.
        method: Energy estimator to analyze. Defaults to ``dGbar``.

    Returns:
        List of QC dictionaries, one for each FEP edge.
    """
    results = []

    for fep in sorted(data[system]):
        if "FEP_result" not in data[system][fep]:
            continue

        results.append(
            analyze_fep_edge(
                data=data,
                system=system,
                fep=fep,
                method=method,
            )
        )

    return results


def check_fep_pair_consistency(
    data: dict,
    fep: str,
    water_sys: str = "1.water",
    protein_sys: str = "2.protein",
) -> dict:
    """Compare stage, temperature, and independently observed window counts.

    Missing input files leave the window-count check unverified. The legacy
    ``lambda_sum`` field may reflect a user override or a cached count in older
    result files, so it is not evidence of matching inputs.
    """
    water = data[water_sys][fep]
    protein = data[protein_sys][fep]

    water_count = water.get("input_n_lambdas")
    protein_count = protein.get("input_n_lambdas")
    checks = {
        "fep_stage_match": water["fep_stage"] == protein["fep_stage"],
        "temperature_match": water["temperature"] == protein["temperature"],
        "lambda_sum_match": (
            water_count == protein_count if water_count is not None and protein_count is not None else None
        ),
    }

    if False in checks.values():
        consistent = False
        status = "mismatch"
    elif None in checks.values():
        consistent = None
        status = "unverified"
    else:
        consistent = True
        status = "consistent"

    return {
        "fep": fep,
        **checks,
        "protein_input_n_lambdas": protein_count,
        "water_input_n_lambdas": water_count,
        "consistent": consistent,
        "consistency_status": status,
    }


def analyze_ddg_edge(
    data: dict,
    fep: str,
    method: str = "ddGbar",
) -> dict:
    """Extract QC-relevant statistics for a calculated ddG edge."""
    result = data["result"][method][fep]

    statistics = {}
    for name in ("avg", "sem", "std"):
        value = result[f"{method}_{name}"]
        statistics[name] = value if value is not None and np.isfinite(value) else None

    return {
        "fep": fep,
        "method": method,
        "from": result["from"],
        "to": result["to"],
        **statistics,
    }


def summarize_fep_edge_qc(
    data: dict,
    fep: str,
    method: str = "dGbar",
    water_sys: str = "1.water",
    protein_sys: str = "2.protein",
) -> dict:
    """Summarize QC information for one complete FEP edge."""
    protein_qc = analyze_fep_edge(
        data,
        system=protein_sys,
        fep=fep,
        method=method,
    )

    water_qc = analyze_fep_edge(
        data,
        system=water_sys,
        fep=fep,
        method=method,
    )

    consistency = check_fep_pair_consistency(
        data,
        fep=fep,
        water_sys=water_sys,
        protein_sys=protein_sys,
    )

    ddg_method = f"d{method}"
    ddg_qc = analyze_ddg_edge(
        data,
        fep=fep,
        method=ddg_method,
    )

    return {
        "fep": fep,
        "from": ddg_qc["from"],
        "to": ddg_qc["to"],
        "ddg": ddg_qc["avg"],
        "ddg_sem": ddg_qc["sem"],
        "ddg_std": ddg_qc["std"],
        "protein_n_valid": protein_qc["n_valid"],
        "protein_n_failed": protein_qc["n_failed"],
        "protein_std": protein_qc["std"],
        "protein_range": protein_qc["range"],
        "water_n_valid": water_qc["n_valid"],
        "water_n_failed": water_qc["n_failed"],
        "water_std": water_qc["std"],
        "water_range": water_qc["range"],
        **{key: value for key, value in consistency.items() if key != "fep"},
    }


def summarize_fep_system_qc(
    data: dict,
    method: str = "dGbar",
    water_sys: str = "1.water",
    protein_sys: str = "2.protein",
) -> list[dict]:
    """Summarize QC information for all FEP edges in a calculation."""
    protein_feps = sorted(data[protein_sys])
    water_feps = sorted(data[water_sys])

    if protein_feps != water_feps:
        raise ValueError("FEPs do not match between protein and water systems.")

    return [
        summarize_fep_edge_qc(
            data=data,
            fep=fep,
            method=method,
            water_sys=water_sys,
            protein_sys=protein_sys,
        )
        for fep in protein_feps
    ]


def cycle_closure_error(
    data: dict,
    cycle: list[str],
    method: str = "ddGbar",
) -> float:
    """Calculate the thermodynamic closure error for a ligand cycle.

    Args:
        data: FepReader data dictionary containing calculated ddG results.
        cycle: Ordered ligand names forming a closed cycle, e.g.
            ["lig1", "lig2", "lig3", "lig1"].
        method: Calculated ddG method. Defaults to ``ddGbar``.

    Returns:
        Sum of the directed ddG values around the cycle.

    Raises:
        ValueError: If the cycle is not closed or an edge cannot be found.
    """
    if len(cycle) < 4 or cycle[0] != cycle[-1]:
        raise ValueError("Cycle must contain at least three ligands and be closed.")

    edges = data["result"][method]

    edge_lookup = {}

    for edge in edges.values():
        source = edge["from"]
        target = edge["to"]
        value = edge[f"{method}_avg"]
        if value is None or not np.isfinite(value):
            continue
        edge_lookup[(source, target)] = value
        edge_lookup[(target, source)] = -value

    closure_error = 0.0

    for source, target in zip(cycle[:-1], cycle[1:]):
        try:
            closure_error += edge_lookup[(source, target)]
        except KeyError as exc:
            raise ValueError(f"Missing FEP edge: {source} -> {target}") from exc

    return float(closure_error)


def summarize_cycle_closure_qc(
    data: dict,
    method: str = "ddGbar",
) -> list[dict]:
    """Report basis cycles, marking unavailable closures without aborting QC."""
    cycles = find_cycle_basis(data, method=method)
    results = []

    for cycle in cycles:
        try:
            closure_error = cycle_closure_error(data, cycle=cycle, method=method)
        except ValueError as exc:
            closure_error = None
            status = "unavailable"
            reason = str(exc)
        else:
            status = "ok"
            reason = ""

        results.append(
            {
                "cycle": cycle,
                "n_edges": len(cycle) - 1,
                "closure_error": closure_error,
                "abs_closure_error": abs(closure_error) if closure_error is not None else None,
                "status": status,
                "reason": reason,
            }
        )

    return results


def _canonicalize_cycle(cycle: list[str]) -> list[str]:
    """Return a deterministic representation of a closed cycle."""
    nodes = cycle[:-1]

    rotations = []

    for sequence in (nodes, list(reversed(nodes))):
        for index in range(len(sequence)):
            rotated = sequence[index:] + sequence[:index]
            rotations.append(tuple(rotated))

    canonical = min(rotations)

    return list(canonical) + [canonical[0]]


def find_cycle_basis(
    data: dict,
    method: str = "ddGbar",
) -> list[list[str]]:
    """Find an independent cycle basis for the FEP network."""
    edges = data["result"][method]

    adjacency: dict[str, set[str]] = {}

    for edge in edges.values():
        source = edge["from"]
        target = edge["to"]

        adjacency.setdefault(source, set()).add(target)
        adjacency.setdefault(target, set()).add(source)

    visited = set()
    parent = {}
    depth = {}
    tree_edges = set()
    back_edges = []

    def edge_key(a: str, b: str) -> tuple[str, str]:
        return tuple(sorted((a, b)))

    def dfs(node: str, node_parent: str | None, node_depth: int) -> None:
        visited.add(node)
        parent[node] = node_parent
        depth[node] = node_depth

        for neighbor in sorted(adjacency[node]):
            if neighbor == node_parent:
                continue

            key = edge_key(node, neighbor)

            if neighbor not in visited:
                tree_edges.add(key)
                dfs(neighbor, node, node_depth + 1)
            elif key not in tree_edges and depth[neighbor] < depth[node]:
                back_edges.append((node, neighbor))

    for start in sorted(adjacency):
        if start not in visited:
            dfs(start, None, 0)

    cycles = []

    for source, target in back_edges:
        path_source = []
        node = source

        while node is not None:
            path_source.append(node)
            node = parent[node]

        path_target = []
        node = target

        while node is not None:
            path_target.append(node)
            node = parent[node]

        source_ancestors = set(path_source)
        common = next(node for node in path_target if node in source_ancestors)

        left = path_source[: path_source.index(common) + 1]
        right = path_target[: path_target.index(common)]

        cycle = left + list(reversed(right)) + [source]
        cycles.append(_canonicalize_cycle(cycle))

    return cycles


# ---------------------------------------------------------------------------
# Colorblind-safe MD³ convergence encoding (§4.4 of Q_FEP_GUI_PLAN.md)
# ---------------------------------------------------------------------------

CONVERGENCE_STYLES: dict[str, dict[str, Any]] = {
    "GOOD": {
        "color": "#028E99",
        "line_style": "solid",
        "line_width": 2.5,
        "symbol": "✓",
        "badge": "✓ Good",
    },
    "FAIR": {
        "color": "#EA6302",
        "line_style": "dashed",
        "line_width": 2.5,
        "symbol": "▲",
        "badge": "▲ Fair",
    },
    "BAD": {
        "color": "#C13536",
        "line_style": "dotted",
        "line_width": 3.5,
        "symbol": "✕",
        "badge": "✕ Bad",
    },
    "FAILED": {
        "color": "#C13536",
        "line_style": "dotted",
        "line_width": 3.5,
        "symbol": "✕",
        "badge": "✕ Failed",
    },
    "MISSING": {
        "color": "#8C97A9",
        "line_style": "thin-dashed",
        "line_width": 1.5,
        "symbol": "○",
        "badge": "○ Missing",
    },
}


@dataclass(frozen=True)
class QCThresholds:
    """Configurable thresholds for colorblind-safe convergence grading."""

    min_valid_replicates: int = 2
    fair_hysteresis_kcal: float = 0.5
    bad_hysteresis_kcal: float = 1.0
    fair_sem_kcal: float = 0.5
    bad_sem_kcal: float = 1.0
    fair_cycle_error_kcal: float = 1.0
    bad_cycle_error_kcal: float = 2.0
    require_consistency: bool = True


def _finite_array(values: Sequence[float] | float | None) -> np.ndarray:
    if values is None:
        return np.empty(0, dtype=float)
    arr = np.atleast_1d(np.asarray(values, dtype=float)).ravel()
    return arr[np.isfinite(arr)]


def compute_leg_hysteresis(
    dg_forward: Sequence[float] | float | None,
    dg_reverse: Sequence[float] | float | None,
) -> dict[str, float | int | None]:
    """Compute signed and absolute forward–reverse Zwanzig hysteresis for one leg.

    In Q's ``qfep`` output convention ``dGr`` has the opposite sign of ``dGf``, so the
    signed hysteresis per replicate is ``dGf + dGr`` (= ``dGf - (-dGr)``).
    """
    if dg_forward is None or dg_reverse is None:
        return {"n_pairs": 0, "signed_mean": None, "abs_mean": None, "max_abs": None}

    fwd = np.atleast_1d(np.asarray(dg_forward, dtype=float)).ravel()
    rev = np.atleast_1d(np.asarray(dg_reverse, dtype=float)).ravel()
    n = min(fwd.size, rev.size)
    if n == 0:
        return {"n_pairs": 0, "signed_mean": None, "abs_mean": None, "max_abs": None}

    signed = fwd[:n] + rev[:n]
    finite = signed[np.isfinite(signed)]
    if finite.size == 0:
        return {"n_pairs": 0, "signed_mean": None, "abs_mean": None, "max_abs": None}

    return {
        "n_pairs": int(finite.size),
        "signed_mean": float(np.mean(finite)),
        "abs_mean": float(abs(np.mean(finite))),
        "max_abs": float(np.max(np.abs(finite))),
    }


def _extract_leg_energies(data: Mapping[str, Any], system: str, fep: str, key: str) -> list[float] | None:
    try:
        return data[system][fep]["FEP_result"][key]["energies"]
    except KeyError:
        return None


def compute_edge_hysteresis(
    data: Mapping[str, Any],
    fep: str,
    water_sys: str = "1.water",
    protein_sys: str = "2.protein",
) -> dict[str, float | None]:
    """Compute water, protein, and combined hysteresis metrics for one RBFE edge."""
    water_h = compute_leg_hysteresis(
        _extract_leg_energies(data, water_sys, fep, "dGf"),
        _extract_leg_energies(data, water_sys, fep, "dGr"),
    )
    prot_h = compute_leg_hysteresis(
        _extract_leg_energies(data, protein_sys, fep, "dGf"),
        _extract_leg_energies(data, protein_sys, fep, "dGr"),
    )

    candidates = [v for v in (water_h["abs_mean"], prot_h["abs_mean"]) if v is not None]
    max_hyst = float(max(candidates)) if candidates else None

    ddg_hyst = None
    if water_h["signed_mean"] is not None and prot_h["signed_mean"] is not None:
        ddg_hyst = float(abs(prot_h["signed_mean"] - water_h["signed_mean"]))

    return {
        "water_hysteresis": water_h["abs_mean"],
        "water_hysteresis_signed": water_h["signed_mean"],
        "protein_hysteresis": prot_h["abs_mean"],
        "protein_hysteresis_signed": prot_h["signed_mean"],
        "max_hysteresis": max_hyst,
        "ddg_hysteresis": ddg_hyst,
    }


def grade_convergence(
    *,
    has_outputs: bool = True,
    n_valid_water: int | None = None,
    n_expected_water: int | None = None,
    n_valid_protein: int | None = None,
    n_expected_protein: int | None = None,
    water_hysteresis: float | None = None,
    protein_hysteresis: float | None = None,
    max_hysteresis: float | None = None,
    sem: float | None = None,
    abs_cycle_error: float | None = None,
    consistent: bool | None = True,
    thresholds: QCThresholds | None = None,
) -> dict[str, Any]:
    """Classify convergence into ``GOOD``, ``FAIR``, ``BAD``, ``FAILED``, or ``MISSING``.

    Uses MD³ colorblind-safe working-palette tokens paired with symbols and line styles.
    """
    cfg = thresholds or QCThresholds()
    reasons: list[str] = []

    leg_counts = [
        ("water", n_valid_water, n_expected_water),
        ("protein", n_valid_protein, n_expected_protein),
    ]
    provided_legs = [(name, nv, ne) for name, nv, ne in leg_counts if nv is not None]

    if not has_outputs:
        reasons.append("missing_outputs")
        grade = "MISSING"
    elif any(nv < cfg.min_valid_replicates for _, nv, _ in provided_legs):
        for name, nv, _ in provided_legs:
            if nv < cfg.min_valid_replicates:
                reasons.append(f"{name}_insufficient_replicates({nv}<{cfg.min_valid_replicates})")
        grade = "FAILED"
    else:
        hyst_values = [
            float(v)
            for v in (max_hysteresis, water_hysteresis, protein_hysteresis)
            if v is not None and np.isfinite(v)
        ]
        peak_hyst = max(hyst_values) if hyst_values else None
        sem_val = float(sem) if sem is not None and np.isfinite(sem) else None
        ccc_val = (
            float(abs_cycle_error)
            if abs_cycle_error is not None and np.isfinite(abs_cycle_error)
            else None
        )

        is_bad = False
        is_fair = False

        if cfg.require_consistency and consistent is False:
            reasons.append("input_mismatch")
            is_bad = True

        if peak_hyst is not None:
            if peak_hyst > cfg.bad_hysteresis_kcal:
                reasons.append(f"high_hysteresis({peak_hyst:.2f}>{cfg.bad_hysteresis_kcal:.2f})")
                is_bad = True
            elif peak_hyst > cfg.fair_hysteresis_kcal:
                reasons.append(f"moderate_hysteresis({peak_hyst:.2f}>{cfg.fair_hysteresis_kcal:.2f})")
                is_fair = True

        if sem_val is not None:
            if sem_val > cfg.bad_sem_kcal:
                reasons.append(f"high_sem({sem_val:.2f}>{cfg.bad_sem_kcal:.2f})")
                is_bad = True
            elif sem_val > cfg.fair_sem_kcal:
                reasons.append(f"elevated_sem({sem_val:.2f}>{cfg.fair_sem_kcal:.2f})")
                is_fair = True

        if ccc_val is not None:
            if ccc_val > cfg.bad_cycle_error_kcal:
                reasons.append(f"high_cycle_error({ccc_val:.2f}>{cfg.bad_cycle_error_kcal:.2f})")
                is_bad = True
            elif ccc_val > cfg.fair_cycle_error_kcal:
                reasons.append(f"moderate_cycle_error({ccc_val:.2f}>{cfg.fair_cycle_error_kcal:.2f})")
                is_fair = True

        for name, nv, ne in provided_legs:
            if ne is not None and nv < ne:
                reasons.append(f"{name}_partial_failures({nv}/{ne})")
                is_fair = True

        if is_bad:
            grade = "BAD"
        elif is_fair:
            grade = "FAIR"
        else:
            grade = "GOOD"

    style = CONVERGENCE_STYLES[grade]
    return {
        "grade": grade,
        "needs_resubmit": grade in {"MISSING", "FAILED", "BAD"} or bool(reasons),
        "reasons": reasons,
        **style,
    }


def grade_fep_edge(
    data: Mapping[str, Any],
    fep: str,
    *,
    method: str = "dGbar",
    water_sys: str = "1.water",
    protein_sys: str = "2.protein",
    abs_cycle_error: float | None = None,
    thresholds: QCThresholds | None = None,
) -> dict[str, Any]:
    """Compute hysteresis + QC summary + convergence grade for one ``FepReader`` edge."""
    qc = summarize_fep_edge_qc(
        data=dict(data),
        fep=fep,
        method=method,
        water_sys=water_sys,
        protein_sys=protein_sys,
    )
    hyst = compute_edge_hysteresis(data, fep, water_sys=water_sys, protein_sys=protein_sys)

    n_exp_w = int(qc["water_n_valid"]) + int(qc["water_n_failed"])
    n_exp_p = int(qc["protein_n_valid"]) + int(qc["protein_n_failed"])
    has_outputs = (n_exp_w > 0 or n_exp_p > 0) and (
        qc["water_n_valid"] > 0 or qc["protein_n_valid"] > 0 or qc["water_n_failed"] > 0 or qc["protein_n_failed"] > 0
    )

    grading = grade_convergence(
        has_outputs=has_outputs,
        n_valid_water=qc["water_n_valid"],
        n_expected_water=n_exp_w if n_exp_w > 0 else None,
        n_valid_protein=qc["protein_n_valid"],
        n_expected_protein=n_exp_p if n_exp_p > 0 else None,
        water_hysteresis=hyst["water_hysteresis"],
        protein_hysteresis=hyst["protein_hysteresis"],
        max_hysteresis=hyst["max_hysteresis"],
        sem=qc["ddg_sem"],
        abs_cycle_error=abs_cycle_error,
        consistent=qc["consistent"],
        thresholds=thresholds,
    )

    return {
        **qc,
        **hyst,
        "abs_cycle_error": abs_cycle_error,
        **grading,
    }


# ---------------------------------------------------------------------------
# General WLS / MLE Cycle-Closure Correction (CCC) & Absolute ΔG Solver
# ---------------------------------------------------------------------------


def extract_mapping_anchors(mapping: Mapping[str, Any]) -> dict[str, float]:
    """Extract experimental node ``dG`` anchors from a mapping JSON payload."""
    anchors: dict[str, float] = {}
    raw_nodes = mapping.get("nodes")
    items: list[tuple[str, Mapping[str, Any]]] = []
    if isinstance(raw_nodes, Mapping):
        for key, val in raw_nodes.items():
            if isinstance(val, Mapping):
                node_id = str(val.get("id") or val.get("name") or key or "").strip()
                if node_id:
                    items.append((node_id, val))
    elif isinstance(raw_nodes, Iterable) and not isinstance(raw_nodes, (str, bytes)):
        for raw in raw_nodes:
            if not isinstance(raw, Mapping):
                continue
            node_id = str(raw.get("id") or raw.get("name") or "").strip()
            if node_id:
                items.append((node_id, raw))

    for node_id, raw in items:
        payload = raw.get("payload", {}) if isinstance(raw.get("payload"), Mapping) else {}
        exp_val = None
        for candidate in (
            raw.get("dg_value"),
            raw.get("dGexpt"),
            raw.get("dg_exp"),
            payload.get("dg_value"),
            payload.get("dGexpt"),
            payload.get("dg_exp"),
        ):
            if candidate is not None:
                exp_val = candidate
                break
        try:
            if exp_val is not None and np.isfinite(float(exp_val)):
                anchors[node_id] = float(exp_val)
        except (ValueError, TypeError):
            continue
    return anchors


def _normalize_ccc_edges(
    edges_or_data: Sequence[Mapping[str, Any]] | Mapping[str, Any],
    *,
    method: str = "ddGbar",
    active_edges: Iterable[str] | None = None,
    active_nodes: Iterable[str] | None = None,
) -> list[dict[str, Any]]:
    """Coerce either edge records or a ``FepReader.data`` dict into normalized edge dicts."""
    active_edge_set = set(active_edges) if active_edges is not None else None
    active_node_set = set(active_nodes) if active_nodes is not None else None

    if isinstance(edges_or_data, Mapping) and "result" in edges_or_data:
        raw_records = []
        for fep_name, payload in edges_or_data["result"][method].items():
            raw_records.append(
                {
                    "edge_id": fep_name,
                    "from": payload["from"],
                    "to": payload["to"],
                    "ddg": payload.get(f"{method}_avg"),
                    "sem": payload.get(f"{method}_sem"),
                    "active": True,
                }
            )
    else:
        raw_records = [dict(rec) for rec in edges_or_data]  # type: ignore[arg-type]

    normalized: list[dict[str, Any]] = []
    for idx, rec in enumerate(raw_records):
        src = str(rec["from"])
        dst = str(rec["to"])
        edge_id = str(rec.get("edge_id") or rec.get("fep") or f"FEP_{src}_{dst}_{idx}")
        ddg = rec.get("ddg")
        sem = rec.get("sem")
        ddg_val = float(ddg) if ddg is not None and np.isfinite(ddg) else None
        sem_val = float(sem) if sem is not None and np.isfinite(sem) and float(sem) > 0.0 else None

        is_active = bool(rec.get("active", True))
        if active_edge_set is not None and edge_id not in active_edge_set:
            is_active = False
        if active_node_set is not None and (src not in active_node_set or dst not in active_node_set):
            is_active = False
        if ddg_val is None or src == dst:
            is_active = False

        normalized.append(
            {
                "edge_id": edge_id,
                "from": src,
                "to": dst,
                "ddg": ddg_val,
                "sem": sem_val,
                "active": is_active,
            }
        )
    return normalized


def solve_cycle_closure_mle(
    edges_or_data: Sequence[Mapping[str, Any]] | Mapping[str, Any],
    *,
    anchors: Mapping[str, float] | None = None,
    active_edges: Iterable[str] | None = None,
    active_nodes: Iterable[str] | None = None,
    method: str = "ddGbar",
    default_sem: float = 0.5,
    min_sem: float = 1e-3,
) -> dict[str, Any]:
    """Solve weighted least-squares / MLE Cycle-Closure Correction & node ``ΔG``.

    Solves per connected component of the active graph:
        ``min_g sum_e ((g[to_e] - g[from_e] - ddG_e) / sigma_e)^2``

    Supports arbitrary active-edge/node subsets (for non-destructive triage exclusion),
    disconnected components (each solved independently without singular matrix errors),
    and optional experimental anchor reference(s) ``{node_id: dG_exp}``. When multiple
    anchors exist in a component, relative free energies stay purely simulation-driven
    while the component gauge offset aligns the mean anchor prediction to ``mean(dG_exp)``;
    with a single anchor, ``dG[anchor] == dG_exp[anchor]`` and anchor SEM is ``0.0``.
    """
    edge_records = _normalize_ccc_edges(
        edges_or_data,
        method=method,
        active_edges=active_edges,
        active_nodes=active_nodes,
    )
    anchor_map: dict[str, float] = (
        {str(k): float(v) for k, v in anchors.items() if v is not None and np.isfinite(v)}
        if anchors
        else {}
    )

    active_records = [e for e in edge_records if e["active"]]
    adj: dict[str, list[dict[str, Any]]] = {}
    for e in active_records:
        adj.setdefault(e["from"], []).append(e)
        adj.setdefault(e["to"], []).append(e)

    # Include anchored or inactive-referenced nodes cleanly as isolated components if needed.
    all_nodes: set[str] = set(anchor_map)
    for e in edge_records:
        if active_nodes is None or e["from"] in active_nodes:
            all_nodes.add(e["from"])
        if active_nodes is None or e["to"] in active_nodes:
            all_nodes.add(e["to"])

    visited: set[str] = set()
    components: list[dict[str, Any]] = []
    node_results: dict[str, dict[str, Any]] = {}
    node_covariance: dict[str, dict[str, float]] = {}
    corrected_edge_map: dict[int, tuple[float | None, float | None, float | None]] = {}

    # Map edge object index back cleanly for both active and inactive rows
    active_index_by_id = {id(e): i for i, e in enumerate(edge_records)}

    for seed in sorted(all_nodes):
        if seed in visited:
            continue
        comp_nodes: list[str] = []
        queue = deque([seed])
        visited.add(seed)
        while queue:
            u = queue.popleft()
            comp_nodes.append(u)
            for e in adj.get(u, []):
                nbr = e["to"] if e["from"] == u else e["from"]
                if nbr not in visited:
                    visited.add(nbr)
                    queue.append(nbr)
        comp_nodes.sort()
        node_idx = {n: i for i, n in enumerate(comp_nodes)}
        comp_edges = [e for e in active_records if e["from"] in node_idx and e["to"] in node_idx]
        comp_anchors = [n for n in comp_nodes if n in anchor_map]
        comp_id = len(components)

        if not comp_edges:
            n0 = comp_nodes[0]
            is_anc = n0 in anchor_map
            dg0 = anchor_map[n0] if is_anc else 0.0
            node_results[n0] = {
                "dg": float(dg0),
                "sem": 0.0 if is_anc else None,
                "component": comp_id,
                "anchored": is_anc,
                "n_edges": 0,
            }
            if is_anc:
                node_covariance[n0] = {n0: 0.0}
            components.append(
                {
                    "component": comp_id,
                    "nodes": comp_nodes,
                    "n_edges": 0,
                    "anchors": comp_anchors,
                    "anchored": is_anc,
                    "chi2": 0.0,
                    "dof": 0,
                    "cov_nodes": [[0.0]] if is_anc else None,
                    "trace_cov": 0.0 if is_anc else None,
                }
            )
            continue

        m = len(comp_edges)
        n_v = len(comp_nodes)
        A = np.zeros((m, n_v), dtype=float)
        y = np.zeros(m, dtype=float)
        sigmas = np.zeros(m, dtype=float)

        for row, e in enumerate(comp_edges):
            A[row, node_idx[e["from"]]] = -1.0
            A[row, node_idx[e["to"]]] = +1.0
            y[row] = float(e["ddg"])
            sigma = e["sem"] if e["sem"] is not None else default_sem
            sigmas[row] = max(float(sigma), float(min_sem))

        weights = 1.0 / (sigmas**2)
        W = weights[:, None]
        laplacian = A.T @ (W * A)
        rhs = A.T @ (weights * y)

        # Pseudoinverse solves the weighted Laplacian system cleanly in zero-mean gauge,
        # and gives exact gauge-invariant variance (v^T L^+ v) for contrasts & anchored nodes.
        lap_pinv = np.linalg.pinv(laplacian, rcond=1e-12)
        g_raw = lap_pinv @ rhs

        if comp_anchors:
            shift = float(np.mean([anchor_map[a] - g_raw[node_idx[a]] for a in comp_anchors]))
            gauge_vec = np.zeros(n_v, dtype=float)
            for a in comp_anchors:
                gauge_vec[node_idx[a]] = 1.0 / float(len(comp_anchors))
            anchored = True
        else:
            shift = -float(np.mean(g_raw))
            gauge_vec = np.full(n_v, 1.0 / float(n_v), dtype=float)
            anchored = False

        # Gauge-fixed node covariance: (I - 1 c^T) L^+ (I - c 1^T).
        # Reduces to L^+ for zero-mean gauge and (L_{-a,-a})^-1 for a single anchor a.
        proj = np.eye(n_v, dtype=float) - np.outer(np.ones(n_v, dtype=float), gauge_vec)
        cov_nodes = proj @ lap_pinv @ proj.T
        cov_nodes = 0.5 * (cov_nodes + cov_nodes.T)
        trace_cov = float(np.trace(cov_nodes))
        for i_u, u_name in enumerate(comp_nodes):
            node_covariance[u_name] = {
                v_name: float(cov_nodes[i_u, i_v])
                for i_v, v_name in enumerate(comp_nodes)
            }

        g_hat = g_raw + shift
        residuals = (A @ g_hat) - y
        chi2 = float(np.sum(weights * (residuals**2)))
        dof = max(0, m - (n_v - 1))

        for n in comp_nodes:
            i = node_idx[n]
            var_i = max(0.0, float(cov_nodes[i, i]))
            node_results[n] = {
                "dg": float(g_hat[i]),
                "sem": float(np.sqrt(var_i)),
                "component": comp_id,
                "anchored": anchored,
                "n_edges": len(adj.get(n, [])),
            }

        for row, e in enumerate(comp_edges):
            i_u = node_idx[e["from"]]
            i_v = node_idx[e["to"]]
            ddg_ccc = float(g_hat[i_v] - g_hat[i_u])
            diff = np.zeros(n_v, dtype=float)
            diff[i_v] = 1.0
            diff[i_u] = -1.0
            var_e = max(0.0, float(diff @ lap_pinv @ diff))
            sem_ccc = float(np.sqrt(var_e))
            residual = ddg_ccc - float(e["ddg"])
            corrected_edge_map[active_index_by_id[id(e)]] = (ddg_ccc, sem_ccc, residual)

        components.append(
            {
                "component": comp_id,
                "nodes": comp_nodes,
                "n_edges": m,
                "anchors": comp_anchors,
                "anchored": anchored,
                "chi2": chi2,
                "dof": dof,
                "cov_nodes": cov_nodes.tolist(),
                "trace_cov": trace_cov,
            }
        )

    out_edges: list[dict[str, Any]] = []
    for idx, e in enumerate(edge_records):
        ddg_ccc, sem_ccc, residual = corrected_edge_map.get(idx, (None, None, None))
        out_edges.append(
            {
                **e,
                "ddg_ccc": ddg_ccc,
                "sem_ccc": sem_ccc,
                "residual": residual,
            }
        )

    trace_vals = [c["trace_cov"] for c in components if c["trace_cov"] is not None]
    return {
        "nodes": node_results,
        "edges": out_edges,
        "components": components,
        "node_covariance": node_covariance,
        "trace_cov": float(sum(trace_vals)) if trace_vals else None,
        "total_chi2": float(sum(c["chi2"] for c in components)),
        "total_dof": int(sum(c["dof"] for c in components)),
    }


def _sfc_spanning_tree_init(
    n_v: int,
    comp_edges: Sequence[Mapping[str, Any]],
    node_idx: Mapping[str, int],
    y: np.ndarray,
    sigmas: np.ndarray,
    root: int = 0,
) -> np.ndarray:
    """Initialize node free energies along a minimum-variance spanning tree."""
    parent = list(range(n_v))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    tree_adj: list[list[tuple[int, float]]] = [[] for _ in range(n_v)]
    for e_idx in np.argsort(sigmas):
        e = comp_edges[int(e_idx)]
        u = node_idx[e["from"]]
        v = node_idx[e["to"]]
        ru, rv = find(u), find(v)
        if ru != rv:
            parent[ru] = rv
            dy = float(y[int(e_idx)])
            tree_adj[u].append((v, dy))
            tree_adj[v].append((u, -dy))

    g0 = np.zeros(n_v, dtype=float)
    seen = {root}
    queue = deque([root])
    while queue:
        u = queue.popleft()
        for v, dy in tree_adj[u]:
            if v not in seen:
                seen.add(v)
                g0[v] = g0[u] + dy
                queue.append(v)
    return g0


_SFC_DIRECT_MAX_NODES_DEFAULT = 500


def _sfc_direct_solve(
    n_v: int,
    u_idx: np.ndarray,
    v_idx: np.ndarray,
    weights: np.ndarray,
    Y: np.ndarray,
    pin_node: int,
) -> np.ndarray:
    """Solve the pinned weighted Laplacian directly for all right-hand sides at once.

    Solves ``L_free @ G_free.T = A_free.T @ W @ Y.T`` with ``G[:, pin_node] = 0``
    via a single dense factorization (``np.linalg.solve``) across the batch ``Y``
    of shape ``(n_batch, m)``.
    """
    n_batch = Y.shape[0]
    G = np.zeros((n_batch, n_v), dtype=float)
    free_nodes = np.array([u for u in range(n_v) if u != pin_node], dtype=np.intp)
    if free_nodes.size == 0:
        return G

    m = weights.size
    L_full = np.zeros((n_v, n_v), dtype=float)
    np.add.at(L_full, (u_idx, u_idx), weights)
    np.add.at(L_full, (v_idx, v_idx), weights)
    np.add.at(L_full, (u_idx, v_idx), -weights)
    np.add.at(L_full, (v_idx, u_idx), -weights)
    L_free = L_full[np.ix_(free_nodes, free_nodes)]

    # Edge row r: u -> v enforces g[v] - g[u] = Y[:, r]
    # Weighted normal RHS: -w_r * Y[:, r] at u, +w_r * Y[:, r] at v
    AW_T = np.zeros((n_v, m), dtype=float)
    edge_cols = np.arange(m, dtype=np.intp)
    AW_T[u_idx, edge_cols] = -weights
    AW_T[v_idx, edge_cols] = weights
    rhs_free = AW_T[free_nodes, :] @ Y.T

    G_free_T = np.linalg.solve(L_free, rhs_free)
    G[:, free_nodes] = G_free_T.T
    return G


def _sfc_sequential_solve(
    n_v: int,
    incident: Sequence[Sequence[tuple[int, float, int, float]]],
    sum_w: np.ndarray,
    Y: np.ndarray,
    g_init: np.ndarray,
    pin_node: int,
    rng: np.random.Generator,
    *,
    max_sweeps: int = 2000,
    tol: float = 1e-10,
    omega: float = 1.25,
) -> np.ndarray:
    """Solve weighted cycle-closure via stochastic-order sequential relaxation (SFC)."""
    n_batch = Y.shape[0]
    G = np.broadcast_to(g_init[None, :], (n_batch, n_v)).copy()
    G[:, pin_node] = 0.0
    free_nodes = [u for u in range(n_v) if u != pin_node]
    if not free_nodes:
        return G

    for sweep in range(max_sweeps):
        max_delta = 0.0
        # Sequential random-order coordinate updates across free nodes
        perm = free_nodes if len(free_nodes) == 1 else list(rng.permutation(free_nodes))
        # Decay SOR relaxation gently if close, otherwise fast sweep
        w_rel = omega if sweep < max_sweeps // 2 else 1.0
        for u in perm:
            acc = np.zeros(n_batch, dtype=float)
            for nbr, sign, e_idx, w_e in incident[u]:
                acc += w_e * (G[:, nbr] - sign * Y[:, e_idx])
            target = acc / sum_w[u]
            new_val = (1.0 - w_rel) * G[:, u] + w_rel * target
            diff = float(np.max(np.abs(new_val - G[:, u])))
            if diff > max_delta:
                max_delta = diff
            G[:, u] = new_val
        if max_delta < tol:
            break
    return G


def solve_cycle_closure_sfc(
    edges_or_data: Sequence[Mapping[str, Any]] | Mapping[str, Any],
    *,
    anchors: Mapping[str, float] | None = None,
    active_edges: Iterable[str] | None = None,
    active_nodes: Iterable[str] | None = None,
    method: str = "ddGbar",
    default_sem: float = 0.5,
    min_sem: float = 1e-3,
    n_samples: int = 1000,
    seed: int = 42,
    max_sweeps: int = 2000,
    tol: float = 1e-10,
    solver: str = "auto",
    direct_max_nodes: int = _SFC_DIRECT_MAX_NODES_DEFAULT,
) -> dict[str, Any]:
    """Solve Sequential/Stochastic Free-energy Cycle-closure (SFC; Liu 2025).

    For connected components with fewer than ``direct_max_nodes`` (default 500)
    nodes in ``solver="auto"`` mode (or whenever ``solver="direct"``), solves the
    pinned weighted reduced Laplacian directly with ``np.linalg.solve`` across the
    nominal vector and all Monte Carlo edge-perturbation samples in a single
    factorization. For larger components (or ``solver="sweep"``), uses the
    reference minimum-variance spanning-tree initialization followed by
    randomized-order Gauss-Seidel/SOR sequential relaxation.

    Returns the exact same schema as :func:`solve_cycle_closure_mle`, plus
    ``"method": "sfc"``.
    """
    solver_mode = str(solver).strip().lower()
    if solver_mode not in {"auto", "direct", "sweep"}:
        raise ValueError(
            f"Unsupported SFC solver {solver!r}; expected 'auto', 'direct', or 'sweep'."
        )

    edge_records = _normalize_ccc_edges(
        edges_or_data,
        method=method,
        active_edges=active_edges,
        active_nodes=active_nodes,
    )
    anchor_map: dict[str, float] = (
        {str(k): float(v) for k, v in anchors.items() if v is not None and np.isfinite(v)}
        if anchors
        else {}
    )

    active_records = [e for e in edge_records if e["active"]]
    adj: dict[str, list[dict[str, Any]]] = {}
    for e in active_records:
        adj.setdefault(e["from"], []).append(e)
        adj.setdefault(e["to"], []).append(e)

    all_nodes: set[str] = set(anchor_map)
    for e in edge_records:
        if active_nodes is None or e["from"] in active_nodes:
            all_nodes.add(e["from"])
        if active_nodes is None or e["to"] in active_nodes:
            all_nodes.add(e["to"])

    if isinstance(seed, np.random.Generator):
        mc_rng = seed
        sweep_rng = np.random.default_rng(int(seed.integers(0, 2**63 - 1)))
    else:
        mc_seed, sweep_seed = np.random.SeedSequence(seed).spawn(2)
        mc_rng = np.random.default_rng(mc_seed)
        sweep_rng = np.random.default_rng(sweep_seed)
    visited: set[str] = set()
    components: list[dict[str, Any]] = []
    node_results: dict[str, dict[str, Any]] = {}
    node_covariance: dict[str, dict[str, float]] = {}
    corrected_edge_map: dict[int, tuple[float | None, float | None, float | None]] = {}
    active_index_by_id = {id(e): i for i, e in enumerate(edge_records)}

    for seed_node in sorted(all_nodes):
        if seed_node in visited:
            continue
        comp_nodes: list[str] = []
        queue = deque([seed_node])
        visited.add(seed_node)
        while queue:
            u = queue.popleft()
            comp_nodes.append(u)
            for e in adj.get(u, []):
                nbr = e["to"] if e["from"] == u else e["from"]
                if nbr not in visited:
                    visited.add(nbr)
                    queue.append(nbr)
        comp_nodes.sort()
        node_idx = {n: i for i, n in enumerate(comp_nodes)}
        comp_edges = [e for e in active_records if e["from"] in node_idx and e["to"] in node_idx]
        comp_anchors = [n for n in comp_nodes if n in anchor_map]
        comp_id = len(components)

        if not comp_edges:
            n0 = comp_nodes[0]
            is_anc = n0 in anchor_map
            dg0 = anchor_map[n0] if is_anc else 0.0
            node_results[n0] = {
                "dg": float(dg0),
                "sem": 0.0 if is_anc else None,
                "component": comp_id,
                "anchored": is_anc,
                "n_edges": 0,
            }
            if is_anc:
                node_covariance[n0] = {n0: 0.0}
            components.append(
                {
                    "component": comp_id,
                    "nodes": comp_nodes,
                    "n_edges": 0,
                    "anchors": comp_anchors,
                    "anchored": is_anc,
                    "chi2": 0.0,
                    "dof": 0,
                    "cov_nodes": [[0.0]] if is_anc else None,
                    "trace_cov": 0.0 if is_anc else None,
                }
            )
            continue

        m = len(comp_edges)
        n_v = len(comp_nodes)
        use_direct = solver_mode == "direct" or (
            solver_mode == "auto" and n_v < int(direct_max_nodes)
        )
        y = np.zeros(m, dtype=float)
        sigmas = np.zeros(m, dtype=float)
        u_idx = np.empty(m, dtype=np.intp)
        v_idx = np.empty(m, dtype=np.intp)

        for row, e in enumerate(comp_edges):
            u_idx[row] = node_idx[e["from"]]
            v_idx[row] = node_idx[e["to"]]
            y[row] = float(e["ddg"])
            sigma = e["sem"] if e["sem"] is not None else default_sem
            sigmas[row] = max(float(sigma), float(min_sem))

        weights = 1.0 / (sigmas**2)
        pin_node = node_idx[comp_anchors[0]] if comp_anchors else 0
        Y_mc = (
            y[None, :] + mc_rng.normal(0.0, 1.0, size=(int(n_samples), m)) * sigmas[None, :]
            if int(n_samples) >= 2
            else None
        )

        if use_direct:
            if Y_mc is not None:
                Y_all = np.vstack([y[None, :], Y_mc])
                G_all = _sfc_direct_solve(n_v, u_idx, v_idx, weights, Y_all, pin_node)
                g_raw = G_all[0]
                G_mc_raw = G_all[1:]
            else:
                g_raw = _sfc_direct_solve(n_v, u_idx, v_idx, weights, y[None, :], pin_node)[0]
                G_mc_raw = None
        else:
            incident: list[list[tuple[int, float, int, float]]] = [[] for _ in range(n_v)]
            sum_w = np.zeros(n_v, dtype=float)
            for row in range(m):
                u = int(u_idx[row])
                v = int(v_idx[row])
                w_e = float(weights[row])
                # Edge u -> v enforces g[v] - g[u] = y_e
                incident[u].append((v, +1.0, row, w_e))
                incident[v].append((u, -1.0, row, w_e))
                sum_w[u] += w_e
                sum_w[v] += w_e

            g_init = _sfc_spanning_tree_init(n_v, comp_edges, node_idx, y, sigmas, root=pin_node)
            g_raw = _sfc_sequential_solve(
                n_v,
                incident,
                sum_w,
                y[None, :],
                g_init,
                pin_node,
                sweep_rng,
                max_sweeps=max_sweeps,
                tol=tol,
            )[0]
            G_mc_raw = (
                _sfc_sequential_solve(
                    n_v,
                    incident,
                    sum_w,
                    Y_mc,
                    g_raw,
                    pin_node,
                    sweep_rng,
                    max_sweeps=max_sweeps,
                    tol=tol,
                )
                if Y_mc is not None
                else None
            )

        if comp_anchors:
            anchor_target = float(np.mean([anchor_map[a] for a in comp_anchors]))
            gauge_vec = np.zeros(n_v, dtype=float)
            for a in comp_anchors:
                gauge_vec[node_idx[a]] = 1.0 / float(len(comp_anchors))
            shift = anchor_target - float(gauge_vec @ g_raw)
            anchored = True
        else:
            anchor_target = 0.0
            gauge_vec = np.full(n_v, 1.0 / float(n_v), dtype=float)
            shift = -float(gauge_vec @ g_raw)
            anchored = False

        g_hat = g_raw + shift

        if G_mc_raw is not None:
            mc_shifts = anchor_target - (G_mc_raw @ gauge_vec)
            G_mc = G_mc_raw + mc_shifts[:, None]
            cov_nodes = np.cov(G_mc, rowvar=False, ddof=1)
            cov_nodes = np.atleast_2d(np.asarray(cov_nodes, dtype=float))
            cov_nodes = 0.5 * (cov_nodes + cov_nodes.T)
        else:
            # Deterministic Laplacian-pseudoinverse covariance fallback when n_samples == 0
            A = np.zeros((m, n_v), dtype=float)
            for row, e in enumerate(comp_edges):
                A[row, node_idx[e["from"]]] = -1.0
                A[row, node_idx[e["to"]]] = +1.0
            lap_pinv = np.linalg.pinv(A.T @ (weights[:, None] * A), rcond=1e-12)
            proj = np.eye(n_v, dtype=float) - np.outer(np.ones(n_v, dtype=float), gauge_vec)
            cov_nodes = 0.5 * ((proj @ lap_pinv @ proj.T) + (proj @ lap_pinv @ proj.T).T)

        if len(comp_anchors) == 1:
            a_i = node_idx[comp_anchors[0]]
            cov_nodes[a_i, :] = 0.0
            cov_nodes[:, a_i] = 0.0

        trace_cov = float(np.trace(cov_nodes))
        for i_u, u_name in enumerate(comp_nodes):
            node_covariance[u_name] = {
                v_name: float(cov_nodes[i_u, i_v])
                for i_v, v_name in enumerate(comp_nodes)
            }

        pred_edges = np.array(
            [g_hat[node_idx[e["to"]]] - g_hat[node_idx[e["from"]]] for e in comp_edges],
            dtype=float,
        )
        residuals = pred_edges - y
        chi2 = float(np.sum(weights * (residuals**2)))
        dof = max(0, m - (n_v - 1))

        for n in comp_nodes:
            i = node_idx[n]
            var_i = max(0.0, float(cov_nodes[i, i]))
            node_results[n] = {
                "dg": float(g_hat[i]),
                "sem": float(np.sqrt(var_i)),
                "component": comp_id,
                "anchored": anchored,
                "n_edges": len(adj.get(n, [])),
            }

        for row, e in enumerate(comp_edges):
            i_u = node_idx[e["from"]]
            i_v = node_idx[e["to"]]
            ddg_ccc = float(g_hat[i_v] - g_hat[i_u])
            var_e = max(0.0, float(cov_nodes[i_v, i_v] + cov_nodes[i_u, i_u] - 2.0 * cov_nodes[i_u, i_v]))
            sem_ccc = float(np.sqrt(var_e))
            residual = ddg_ccc - float(e["ddg"])
            corrected_edge_map[active_index_by_id[id(e)]] = (ddg_ccc, sem_ccc, residual)

        components.append(
            {
                "component": comp_id,
                "nodes": comp_nodes,
                "n_edges": m,
                "anchors": comp_anchors,
                "anchored": anchored,
                "chi2": chi2,
                "dof": dof,
                "cov_nodes": cov_nodes.tolist(),
                "trace_cov": trace_cov,
            }
        )

    out_edges: list[dict[str, Any]] = []
    for idx, e in enumerate(edge_records):
        ddg_ccc, sem_ccc, residual = corrected_edge_map.get(idx, (None, None, None))
        out_edges.append(
            {
                **e,
                "ddg_ccc": ddg_ccc,
                "sem_ccc": sem_ccc,
                "residual": residual,
            }
        )

    trace_vals = [c["trace_cov"] for c in components if c["trace_cov"] is not None]
    return {
        "method": "sfc",
        "nodes": node_results,
        "edges": out_edges,
        "components": components,
        "node_covariance": node_covariance,
        "trace_cov": float(sum(trace_vals)) if trace_vals else None,
        "total_chi2": float(sum(c["chi2"] for c in components)),
        "total_dof": int(sum(c["dof"] for c in components)),
    }
