"""Unified FEP benchmark statistics, pairwise arm tests, and ABFE-vs-RBFE comparator."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from itertools import combinations
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import kendalltau, mannwhitneyu, pearsonr, spearmanr, wilcoxon

from .analysis_qc import solve_cycle_closure_mle, solve_cycle_closure_sfc

METRIC_NAMES: tuple[str, ...] = (
    "mue",
    "mue_centered",
    "rmse",
    "mse",
    "r2",
    "pearson_r",
    "kendall_tau",
    "spearman_rho",
    "mcc",
    "accuracy",
    "within_1kcal",
    "within_2kcal",
)


def _default_mcc_cutoff(y_true: np.ndarray, mcc_cutoff: float | None) -> float:
    """Resolve classification cutoff (explicit value, median for all-negative dG, or 0.0)."""
    if mcc_cutoff is not None:
        return float(mcc_cutoff)
    if y_true.size > 0 and np.all(y_true <= 0.0) and np.any(y_true < -2.0):
        return float(np.median(y_true))
    return 0.0


def _binary_classification_stats(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    cutoff: float,
    *,
    positive_below: bool = True,
) -> tuple[float, float]:
    """Compute (MCC, accuracy) for binary active/inactive classification at ``cutoff``."""
    n = y_true.size
    if n == 0:
        return float("nan"), float("nan")
    if positive_below:
        pos_true = y_true <= cutoff
        pos_pred = y_pred <= cutoff
    else:
        pos_true = y_true >= cutoff
        pos_pred = y_pred >= cutoff

    tp = int(np.sum(pos_true & pos_pred))
    tn = int(np.sum((~pos_true) & (~pos_pred)))
    fp = int(np.sum((~pos_true) & pos_pred))
    fn = int(np.sum(pos_true & (~pos_pred)))
    accuracy = float((tp + tn) / n)
    if n < 2:
        return float("nan"), accuracy

    denom = math.sqrt(float((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)))
    if denom == 0.0:
        return 0.0, accuracy
    mcc = float((tp * tn - fp * fn) / denom)
    return mcc, accuracy


def _safe_corr(func, y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Evaluate a scipy two-sample correlation statistic without failing on constant inputs."""
    if y_true.size < 2 or np.std(y_true) < 1e-12 or np.std(y_pred) < 1e-12:
        return float("nan")
    val = func(y_true, y_pred)[0]
    return float(val) if np.isfinite(val) else float("nan")


def compute_point_metrics(
    y_true: Sequence[float] | np.ndarray,
    y_pred: Sequence[float] | np.ndarray,
    *,
    mcc_cutoff: float | None = None,
    positive_below: bool = True,
) -> dict[str, float]:
    """Compute point estimates for all benchmark metrics on paired arrays."""
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    mask = np.isfinite(yt) & np.isfinite(yp)
    yt = yt[mask]
    yp = yp[mask]
    n = yt.size
    if n == 0:
        return {name: float("nan") for name in METRIC_NAMES}

    diff = yp - yt
    abs_err = np.abs(diff)
    cutoff = _default_mcc_cutoff(yt, mcc_cutoff)
    r_val = _safe_corr(pearsonr, yt, yp)
    tau_val = _safe_corr(kendalltau, yt, yp)
    rho_val = _safe_corr(spearmanr, yt, yp)
    mcc_val, acc_val = _binary_classification_stats(yt, yp, cutoff, positive_below=positive_below)
    centered_err = np.abs((yp - float(np.mean(yp))) - (yt - float(np.mean(yt))))

    return {
        "mue": float(np.mean(abs_err)),
        "mue_centered": float(np.mean(centered_err)),
        "rmse": float(np.sqrt(np.mean(diff**2))),
        "mse": float(np.mean(diff)),
        "r2": float(r_val * r_val) if math.isfinite(r_val) else float("nan"),
        "pearson_r": r_val,
        "kendall_tau": tau_val,
        "spearman_rho": rho_val,
        "mcc": mcc_val,
        "accuracy": acc_val,
        "within_1kcal": float(np.mean(abs_err <= 1.0)),
        "within_2kcal": float(np.mean(abs_err <= 2.0)),
    }


def compute_benchmark_metrics(
    y_true: Sequence[float] | np.ndarray,
    y_pred: Sequence[float] | np.ndarray,
    *,
    n_bootstrap: int = 1000,
    seed: int = 42,
    ci: float = 0.95,
    mcc_cutoff: float | None = None,
    positive_below: bool = True,
) -> dict[str, Any]:
    """Compute benchmark metrics with deterministic bootstrap confidence intervals."""
    if not (0.0 < float(ci) < 1.0):
        raise ValueError(f"ci must be in (0, 1), got {ci!r}")
    if int(n_bootstrap) < 0:
        raise ValueError(f"n_bootstrap must be >= 0, got {n_bootstrap!r}")

    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    if yt.shape != yp.shape:
        raise ValueError(f"Shape mismatch: y_true {yt.shape} vs y_pred {yp.shape}")
    mask = np.isfinite(yt) & np.isfinite(yp)
    yt = yt[mask]
    yp = yp[mask]
    n = int(yt.size)
    cutoff = _default_mcc_cutoff(yt, mcc_cutoff)

    if n == 0:
        return {
            "n": 0,
            "n_bootstrap": int(n_bootstrap),
            "seed": int(seed),
            "ci": float(ci),
            "mcc_cutoff": cutoff,
            "offset_mean": None,
            "metrics": {
                name: {"value": None, "ci_low": None, "ci_high": None, "sd": None}
                for name in METRIC_NAMES
            },
        }

    point = compute_point_metrics(yt, yp, mcc_cutoff=cutoff, positive_below=positive_below)
    boot_samples: dict[str, list[float]] = {name: [] for name in METRIC_NAMES}
    if int(n_bootstrap) > 0 and n >= 2:
        rng = np.random.default_rng(int(seed))
        idx_mat = rng.integers(0, n, size=(int(n_bootstrap), n))
        for row in idx_mat:
            sample = compute_point_metrics(
                yt[row], yp[row], mcc_cutoff=cutoff, positive_below=positive_below
            )
            for name in METRIC_NAMES:
                boot_samples[name].append(sample[name])

    low_q = (1.0 - float(ci)) / 2.0
    high_q = 1.0 - low_q
    metrics_out: dict[str, dict[str, float | None]] = {}
    for name in METRIC_NAMES:
        val = point[name]
        if not math.isfinite(val):
            metrics_out[name] = {"value": None, "ci_low": None, "ci_high": None, "sd": None}
            continue
        arr = np.asarray(boot_samples[name], dtype=float)
        finite = arr[np.isfinite(arr)]
        if finite.size > 0:
            ci_low = float(np.quantile(finite, low_q))
            ci_high = float(np.quantile(finite, high_q))
            sd = float(np.std(finite, ddof=1)) if finite.size >= 2 else 0.0
        else:
            ci_low, ci_high, sd = None, None, None
        metrics_out[name] = {
            "value": float(val),
            "ci_low": ci_low,
            "ci_high": ci_high,
            "sd": sd,
        }

    return {
        "n": n,
        "n_bootstrap": int(n_bootstrap),
        "seed": int(seed),
        "ci": float(ci),
        "mcc_cutoff": float(cutoff),
        "offset_mean": float(np.mean(yp - yt)),
        "metrics": metrics_out,
    }


def holm_bonferroni(p_values: Sequence[float | None]) -> list[float | None]:
    """Apply step-down Holm–Bonferroni correction, preserving ``None`` entries."""
    valid = [(idx, float(p)) for idx, p in enumerate(p_values) if p is not None and math.isfinite(float(p))]
    adjusted: list[float | None] = [None] * len(p_values)
    if not valid:
        return adjusted
    valid.sort(key=lambda item: item[1])
    m = len(valid)
    running_max = 0.0
    for rank, (orig_idx, p_val) in enumerate(valid):
        scaled = (m - rank) * min(max(p_val, 0.0), 1.0)
        running_max = min(1.0, max(running_max, scaled))
        adjusted[orig_idx] = float(running_max)
    return adjusted


def _extract_error_series(payload: Any, metric: str) -> tuple[np.ndarray, list[str] | None]:
    """Coerce a per-panel arm payload into ``(1D finite metric values, optional item ids)``."""
    if isinstance(payload, pd.DataFrame):
        df = payload.copy()
        ids = None
        for col in ("item_id", "id", "ligand", "node_id", "edge_id", "mutation"):
            if col in df.columns:
                ids = df[col].astype(str).tolist()
                break
        if metric in df.columns:
            vals = df[metric].to_numpy(dtype=float)
        elif "error" in df.columns and metric == "abs_error":
            vals = np.abs(df["error"].to_numpy(dtype=float))
        elif "error" in df.columns and metric == "signed_error":
            vals = df["error"].to_numpy(dtype=float)
        elif "error" in df.columns and metric == "sq_error":
            vals = df["error"].to_numpy(dtype=float) ** 2
        else:
            yt = _resolve_numeric_col(df, ("y_true", "dg_exp", "ddg_exp", "r_exp_dg", "exp"))
            yp = _resolve_numeric_col(df, ("y_pred", "dg", "ddg", "ddG_fold", "ddg_ccc", "ddg_bar", "pred"))
            vals = _metric_transform(yt, yp, metric)
        return vals, ids

    if isinstance(payload, Mapping):
        ids = [str(x) for x in payload["ids"]] if "ids" in payload and payload["ids"] is not None else None
        if metric in payload:
            return np.asarray(payload[metric], dtype=float), ids
        if "values" in payload:
            return np.asarray(payload["values"], dtype=float), ids
        if "y_true" in payload and "y_pred" in payload:
            yt = np.asarray(payload["y_true"], dtype=float)
            yp = np.asarray(payload["y_pred"], dtype=float)
            return _metric_transform(yt, yp, metric), ids
        raise ValueError(f"Unsupported mapping keys for arm panel: {sorted(payload.keys())}")

    arr = np.asarray(payload, dtype=float)
    return arr, None


def _metric_transform(y_true: np.ndarray, y_pred: np.ndarray, metric: str) -> np.ndarray:
    diff = y_pred - y_true
    if metric in ("abs_error", "mue"):
        return np.abs(diff)
    if metric in ("sq_error", "rmse"):
        return diff**2
    if metric in ("signed_error", "mse"):
        return diff
    raise ValueError(f"Unsupported arm-comparison metric: {metric!r}")


def _resolve_numeric_col(df: pd.DataFrame, candidates: Sequence[str]) -> np.ndarray:
    for col in candidates:
        if col in df.columns:
            return pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=float)
    raise ValueError(f"Missing any of columns {candidates} in DataFrame with columns {list(df.columns)}")


def _resolve_col_name(df: pd.DataFrame, candidates: Sequence[str], required: bool = True) -> str | None:
    for col in candidates:
        if col in df.columns:
            return col
    if required:
        raise ValueError(f"Missing any of columns {candidates} in DataFrame with columns {list(df.columns)}")
    return None


def _normalize_arms_input(
    panels_or_df: Mapping[str, Any] | pd.DataFrame,
    metric: str,
) -> dict[str, dict[str, tuple[np.ndarray, list[str] | None]]]:
    """Normalize DataFrame or nested mapping to ``{arm: {panel: (values, ids)}}``."""
    out: dict[str, dict[str, tuple[np.ndarray, list[str] | None]]] = {}
    if isinstance(panels_or_df, pd.DataFrame):
        df = panels_or_df.copy()
        arm_col = _resolve_col_name(df, ("arm", "method", "model", "protocol"))
        panel_col = _resolve_col_name(df, ("panel", "target", "system"), required=False)
        if panel_col is None:
            df["_panel"] = "overall"
            panel_col = "_panel"
        for (arm_val, panel_val), sub in df.groupby([arm_col, panel_col], sort=False):
            vals, ids = _extract_error_series(sub, metric)
            out.setdefault(str(arm_val), {})[str(panel_val)] = (vals, ids)
        return out

    if not isinstance(panels_or_df, Mapping) or not panels_or_df:
        raise ValueError("panels_or_df must be a non-empty DataFrame or mapping")

    for arm_name, payload in panels_or_df.items():
        arm = str(arm_name)
        if isinstance(payload, Mapping) and not (
            {"y_true", "y_pred"}.issubset(payload.keys()) or metric in payload or "values" in payload
        ):
            out[arm] = {}
            for panel_name, sub_payload in payload.items():
                out[arm][str(panel_name)] = _extract_error_series(sub_payload, metric)
        else:
            out[arm] = {"overall": _extract_error_series(payload, metric)}
    return out


def _paired_vectors(
    vals_a: np.ndarray,
    ids_a: list[str] | None,
    vals_b: np.ndarray,
    ids_b: list[str] | None,
) -> tuple[np.ndarray, np.ndarray] | None:
    if ids_a is not None and ids_b is not None:
        map_a = {k: v for k, v in zip(ids_a, vals_a) if math.isfinite(float(v))}
        map_b = {k: v for k, v in zip(ids_b, vals_b) if math.isfinite(float(v))}
        shared = [k for k in ids_a if k in map_a and k in map_b]
        if len(shared) < 1:
            return None
        return np.array([map_a[k] for k in shared], dtype=float), np.array([map_b[k] for k in shared], dtype=float)
    if vals_a.shape == vals_b.shape:
        mask = np.isfinite(vals_a) & np.isfinite(vals_b)
        if int(np.sum(mask)) < 1:
            return None
        return vals_a[mask], vals_b[mask]
    return None


def compare_arms(
    panels_or_df: Mapping[str, Any] | pd.DataFrame,
    *,
    baseline: str | None = None,
    metric: str = "abs_error",
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Compare arms across target panels using Mann–Whitney U, Wilcoxon, and Holm–Bonferroni.

    Args:
        panels_or_df: Either a DataFrame (with ``arm`` and optional ``panel``/``target``
            and error/prediction columns) or a nested mapping ``{arm: {panel: values}}``
            (or ``{arm: values}`` for a single panel).
        baseline: Optional baseline arm name; when provided, only ``(arm, baseline)``
            pairs are tested; otherwise all pairwise combinations are tested.
        metric: Per-item quantity extracted when ``y_true``/``y_pred`` are provided
            (``"abs_error"``, ``"sq_error"``, or ``"signed_error"``).
        alpha: Family-wise error rate threshold after Holm–Bonferroni adjustment.

    Returns:
        Dictionary containing ``arms``, ``panels``, ``alpha``, ``summary``, and
        ``comparisons`` with raw and Holm–Bonferroni adjusted p-values.
    """
    normalized = _normalize_arms_input(panels_or_df, metric=metric)
    arms = list(normalized.keys())
    if len(arms) < 2:
        raise ValueError(f"compare_arms requires at least 2 arms, got {arms}")
    if baseline is not None and baseline not in normalized:
        raise ValueError(f"Baseline arm {baseline!r} not found in {arms}")

    panels = sorted({p for panel_map in normalized.values() for p in panel_map})
    pairs = (
        [(arm, baseline) for arm in arms if arm != baseline]
        if baseline is not None
        else list(combinations(arms, 2))
    )

    summary_rows: list[dict[str, Any]] = []
    for panel in panels:
        for arm in arms:
            if panel not in normalized[arm]:
                continue
            vals = normalized[arm][panel][0]
            finite = vals[np.isfinite(vals)]
            if finite.size == 0:
                continue
            summary_rows.append(
                {
                    "panel": panel,
                    "arm": arm,
                    "n": int(finite.size),
                    "mean": float(np.mean(finite)),
                    "median": float(np.median(finite)),
                    "std": float(np.std(finite, ddof=1)) if finite.size >= 2 else None,
                }
            )

    comparisons: list[dict[str, Any]] = []
    for panel in panels:
        for arm_a, arm_b in pairs:
            if panel not in normalized[arm_a] or panel not in normalized[arm_b]:
                continue
            vals_a_raw, ids_a = normalized[arm_a][panel]
            vals_b_raw, ids_b = normalized[arm_b][panel]
            vals_a = vals_a_raw[np.isfinite(vals_a_raw)]
            vals_b = vals_b_raw[np.isfinite(vals_b_raw)]
            if vals_a.size == 0 or vals_b.size == 0:
                continue

            if np.all(vals_a == vals_a[0]) and np.all(vals_b == vals_a[0]):
                mwu_stat, mwu_p = 0.5 * float(vals_a.size * vals_b.size), 1.0
            else:
                mwu_res = mannwhitneyu(vals_a, vals_b, alternative="two-sided")
                mwu_stat, mwu_p = float(mwu_res.statistic), float(mwu_res.pvalue)

            paired = _paired_vectors(vals_a_raw, ids_a, vals_b_raw, ids_b)
            n_paired = 0
            wilcox_stat: float | None = None
            wilcox_p: float | None = None
            if paired is not None:
                pa, pb = paired
                n_paired = int(pa.size)
                diffs = pa - pb
                if np.all(np.abs(diffs) <= 1e-15):
                    wilcox_stat, wilcox_p = 0.0, 1.0
                else:
                    w_res = wilcoxon(pa, pb, alternative="two-sided", zero_method="wilcox")
                    wilcox_stat, wilcox_p = float(w_res.statistic), float(w_res.pvalue)

            comparisons.append(
                {
                    "panel": panel,
                    "arm_a": arm_a,
                    "arm_b": arm_b,
                    "n_a": int(vals_a.size),
                    "n_b": int(vals_b.size),
                    "n_paired": n_paired,
                    "mean_a": float(np.mean(vals_a)),
                    "mean_b": float(np.mean(vals_b)),
                    "diff_mean": float(np.mean(vals_a) - np.mean(vals_b)),
                    "diff_median": float(np.median(vals_a) - np.median(vals_b)),
                    "mwu_stat": mwu_stat,
                    "mwu_p": mwu_p,
                    "wilcoxon_stat": wilcox_stat,
                    "wilcoxon_p": wilcox_p,
                }
            )

    mwu_adj = holm_bonferroni([row["mwu_p"] for row in comparisons])
    wilcox_adj = holm_bonferroni([row["wilcoxon_p"] for row in comparisons])
    for row, ma, wa in zip(comparisons, mwu_adj, wilcox_adj):
        row["mwu_p_adj"] = ma
        row["wilcoxon_p_adj"] = wa
        row["significant_mwu"] = bool(ma is not None and ma < alpha)
        row["significant_wilcoxon"] = bool(wa is not None and wa < alpha)

    return {
        "arms": arms,
        "baseline": baseline,
        "panels": panels,
        "metric": metric,
        "alpha": float(alpha),
        "summary": summary_rows,
        "comparisons": comparisons,
    }


def _coerce_abfe_table(abfe_df: pd.DataFrame | Sequence[Mapping[str, Any]]) -> pd.DataFrame:
    df = pd.DataFrame(abfe_df) if not isinstance(abfe_df, pd.DataFrame) else abfe_df.copy()
    if df.empty:
        raise ValueError("abfe_df is empty")
    id_col = _resolve_col_name(df, ("node_id", "ligand", "name", "id"))
    dg_col = _resolve_col_name(df, ("dg", "dg_abfe", "dG", "dG_total", "dG_bind", "dg_bind"))
    sem_col = _resolve_col_name(df, ("sem", "dg_sem", "sem_total", "SEM"), required=False)
    exp_col = _resolve_col_name(df, ("dg_exp", "exp_dg", "r_exp_dg", "dG_exp", "exp"), required=False)

    out = pd.DataFrame(
        {
            "node_id": df[id_col].astype(str),
            "dg": pd.to_numeric(df[dg_col], errors="coerce"),
            "sem": pd.to_numeric(df[sem_col], errors="coerce") if sem_col else np.nan,
            "dg_exp": pd.to_numeric(df[exp_col], errors="coerce") if exp_col else np.nan,
        }
    )
    out = out.dropna(subset=["dg"]).reset_index(drop=True)
    if out.empty:
        raise ValueError("No valid numeric ABFE dG rows found")
    return out


def _coerce_rbfe_edges(
    rbfe_edges_df: pd.DataFrame | Sequence[Mapping[str, Any]] | Mapping[str, Any],
) -> list[dict[str, Any]]:
    if isinstance(rbfe_edges_df, Mapping) and "result" in rbfe_edges_df:
        out = []
        exp_map = rbfe_edges_df["result"].get("experimental", {})
        for edge_id, payload in rbfe_edges_df["result"].get("ddGbar", {}).items():
            out.append(
                {
                    "edge_id": edge_id,
                    "from": str(payload["from"]),
                    "to": str(payload["to"]),
                    "ddg": payload.get("ddGbar_avg"),
                    "sem": payload.get("ddGbar_sem"),
                    "ddg_exp": exp_map.get(edge_id, {}).get("value"),
                    "active": True,
                }
            )
        return out

    df = pd.DataFrame(rbfe_edges_df) if not isinstance(rbfe_edges_df, pd.DataFrame) else rbfe_edges_df.copy()
    if df.empty:
        raise ValueError("rbfe_edges_df is empty")
    src_col = _resolve_col_name(df, ("from", "src", "lig1", "from_node"))
    dst_col = _resolve_col_name(df, ("to", "dst", "lig2", "to_node"))
    ddg_col = _resolve_col_name(df, ("ddg", "ddg_bar", "ddGbar", "ddg_raw", "dGbar", "Q_ddG_avg"))
    sem_col = _resolve_col_name(df, ("sem", "ddg_sem", "ddGbar_sem", "ddg_bar_sem", "Q_ddG_sem"), required=False)
    exp_col = _resolve_col_name(df, ("ddg_exp", "ddg_value", "exp_ddg", "exp"), required=False)
    id_col = _resolve_col_name(df, ("edge_id", "fep", "id"), required=False)
    act_col = _resolve_col_name(df, ("active",), required=False)

    records: list[dict[str, Any]] = []
    for idx, row in df.iterrows():
        src = str(row[src_col])
        dst = str(row[dst_col])
        ddg_val = float(row[ddg_col]) if pd.notna(row[ddg_col]) else None
        sem_val = float(row[sem_col]) if sem_col and pd.notna(row[sem_col]) else None
        exp_val = float(row[exp_col]) if exp_col and pd.notna(row[exp_col]) else None
        records.append(
            {
                "edge_id": str(row[id_col]) if id_col and pd.notna(row[id_col]) else f"FEP_{src}_{dst}_{idx}",
                "from": src,
                "to": dst,
                "ddg": ddg_val,
                "sem": sem_val,
                "ddg_exp": exp_val,
                "active": bool(row[act_col]) if act_col and pd.notna(row[act_col]) else True,
            }
        )
    return records


def compare_abfe_vs_rbfe(
    abfe_df: pd.DataFrame | Sequence[Mapping[str, Any]],
    rbfe_edges_df: pd.DataFrame | Sequence[Mapping[str, Any]] | Mapping[str, Any],
    *,
    closure_method: str = "mle",
    anchors: Mapping[str, float] | None = None,
    n_bootstrap: int = 1000,
    seed: int = 42,
    ci: float = 0.95,
    mcc_cutoff: float | None = None,
) -> dict[str, Any]:
    """Compare per-ligand ABFE predictions against RBFE edge & cycle-closed node dG.

    Computes implied ABFE edge differences ``ddG_ABFE(A->B) = dG_B - dG_A`` across RBFE
    edges, runs cycle closure (``mle`` or ``sfc``) on the RBFE network, compares node-level
    ``dG`` values (aligned by experimental anchors if present, or mean offset), and reports
    per-edge residuals plus full bootstrap statistics.
    """
    method_key = closure_method.strip().lower()
    if method_key not in {"mle", "sfc"}:
        raise ValueError(f"Unsupported closure_method {closure_method!r}; expected 'mle' or 'sfc'")

    abfe = _coerce_abfe_table(abfe_df)
    abfe_by_node = abfe.set_index("node_id").to_dict(orient="index")
    rbfe_records = _coerce_rbfe_edges(rbfe_edges_df)

    anchor_map: dict[str, float] = {}
    if anchors is not None:
        anchor_map = {str(k): float(v) for k, v in anchors.items() if v is not None and math.isfinite(float(v))}
    else:
        for row in abfe.itertuples(index=False):
            if pd.notna(row.dg_exp):
                anchor_map[str(row.node_id)] = float(row.dg_exp)

    solver = solve_cycle_closure_mle if method_key == "mle" else solve_cycle_closure_sfc
    closure = solver(rbfe_records, anchors=anchor_map or None)
    closure_nodes = closure["nodes"]

    exp_by_edge = {e["edge_id"]: e.get("ddg_exp") for e in rbfe_records}
    edge_rows: list[dict[str, Any]] = []
    for e in closure["edges"]:
        if not e.get("active", True):
            continue
        src, dst = str(e["from"]), str(e["to"])
        if src not in abfe_by_node or dst not in abfe_by_node:
            continue
        rec_a = abfe_by_node[src]
        rec_b = abfe_by_node[dst]
        ddg_abfe = float(rec_b["dg"] - rec_a["dg"])
        sem_a, sem_b = rec_a.get("sem"), rec_b.get("sem")
        if sem_a is not None and sem_b is not None and math.isfinite(sem_a) and math.isfinite(sem_b):
            sem_abfe = float(math.sqrt(float(sem_a) ** 2 + float(sem_b) ** 2))
        else:
            sem_abfe = None

        ddg_raw = float(e["ddg"]) if e.get("ddg") is not None else None
        ddg_ccc = float(e["ddg_ccc"]) if e.get("ddg_ccc") is not None else None
        ddg_exp = exp_by_edge.get(e["edge_id"])
        if ddg_exp is None and pd.notna(rec_a.get("dg_exp")) and pd.notna(rec_b.get("dg_exp")):
            ddg_exp = float(rec_b["dg_exp"] - rec_a["dg_exp"])

        edge_rows.append(
            {
                "edge_id": e["edge_id"],
                "from": src,
                "to": dst,
                "ddg_abfe_implied": ddg_abfe,
                "sem_abfe_implied": sem_abfe,
                "ddg_rbfe_raw": ddg_raw,
                "ddg_rbfe_ccc": ddg_ccc,
                "sem_rbfe": float(e["sem"]) if e.get("sem") is not None else None,
                "sem_rbfe_ccc": float(e["sem_ccc"]) if e.get("sem_ccc") is not None else None,
                "residual_raw": (ddg_abfe - ddg_raw) if ddg_raw is not None else None,
                "residual_ccc": (ddg_abfe - ddg_ccc) if ddg_ccc is not None else None,
                "ddg_exp": float(ddg_exp) if ddg_exp is not None and math.isfinite(float(ddg_exp)) else None,
            }
        )

    shared_nodes = sorted(set(abfe_by_node) & set(closure_nodes))
    unanchored_shared = [n for n in shared_nodes if not closure_nodes[n]["anchored"]]
    node_offset = 0.0
    if shared_nodes and len(unanchored_shared) == len(shared_nodes):
        node_offset = float(
            np.mean([abfe_by_node[n]["dg"] - closure_nodes[n]["dg"] for n in shared_nodes])
        )

    node_rows: list[dict[str, Any]] = []
    for nid in shared_nodes:
        rec_abfe = abfe_by_node[nid]
        rec_rbfe = closure_nodes[nid]
        dg_abfe = float(rec_abfe["dg"])
        dg_rbfe = float(rec_rbfe["dg"])
        dg_rbfe_aligned = dg_rbfe + (node_offset if not rec_rbfe["anchored"] else 0.0)
        dg_exp = float(rec_abfe["dg_exp"]) if pd.notna(rec_abfe.get("dg_exp")) else anchor_map.get(nid)
        node_rows.append(
            {
                "node_id": nid,
                "dg_abfe": dg_abfe,
                "sem_abfe": float(rec_abfe["sem"]) if pd.notna(rec_abfe.get("sem")) else None,
                "dg_rbfe": dg_rbfe,
                "dg_rbfe_aligned": dg_rbfe_aligned,
                "sem_rbfe": float(rec_rbfe["sem"]) if rec_rbfe.get("sem") is not None else None,
                "residual_raw": dg_abfe - dg_rbfe,
                "residual_aligned": dg_abfe - dg_rbfe_aligned,
                "anchored": bool(rec_rbfe["anchored"]),
                "dg_exp": float(dg_exp) if dg_exp is not None and math.isfinite(float(dg_exp)) else None,
            }
        )

    stats: dict[str, Any] = {}
    if edge_rows:
        e_df = pd.DataFrame(edge_rows)
        if e_df["ddg_rbfe_raw"].notna().any():
            stats["abfe_implied_vs_rbfe_raw"] = compute_benchmark_metrics(
                e_df["ddg_rbfe_raw"],
                e_df["ddg_abfe_implied"],
                n_bootstrap=n_bootstrap,
                seed=seed,
                ci=ci,
                mcc_cutoff=mcc_cutoff,
            )
        if e_df["ddg_rbfe_ccc"].notna().any():
            stats["abfe_implied_vs_rbfe_ccc"] = compute_benchmark_metrics(
                e_df["ddg_rbfe_ccc"],
                e_df["ddg_abfe_implied"],
                n_bootstrap=n_bootstrap,
                seed=seed,
                ci=ci,
                mcc_cutoff=mcc_cutoff,
            )
        if e_df["ddg_exp"].notna().sum() >= 2:
            stats["rbfe_edges_vs_exp"] = compute_benchmark_metrics(
                e_df["ddg_exp"],
                e_df["ddg_rbfe_ccc"].fillna(e_df["ddg_rbfe_raw"]),
                n_bootstrap=n_bootstrap,
                seed=seed,
                ci=ci,
                mcc_cutoff=mcc_cutoff,
            )
            stats["abfe_implied_edges_vs_exp"] = compute_benchmark_metrics(
                e_df["ddg_exp"],
                e_df["ddg_abfe_implied"],
                n_bootstrap=n_bootstrap,
                seed=seed,
                ci=ci,
                mcc_cutoff=mcc_cutoff,
            )

    if node_rows:
        n_df = pd.DataFrame(node_rows)
        stats["abfe_vs_rbfe_nodes"] = compute_benchmark_metrics(
            n_df["dg_rbfe_aligned"],
            n_df["dg_abfe"],
            n_bootstrap=n_bootstrap,
            seed=seed,
            ci=ci,
            mcc_cutoff=mcc_cutoff,
        )
        if n_df["dg_exp"].notna().sum() >= 2:
            stats["abfe_vs_exp"] = compute_benchmark_metrics(
                n_df["dg_exp"],
                n_df["dg_abfe"],
                n_bootstrap=n_bootstrap,
                seed=seed,
                ci=ci,
                mcc_cutoff=mcc_cutoff,
            )
            stats["rbfe_nodes_vs_exp"] = compute_benchmark_metrics(
                n_df["dg_exp"],
                n_df["dg_rbfe_aligned"],
                n_bootstrap=n_bootstrap,
                seed=seed,
                ci=ci,
                mcc_cutoff=mcc_cutoff,
            )
    elif abfe["dg_exp"].notna().sum() >= 2:
        stats["abfe_vs_exp"] = compute_benchmark_metrics(
            abfe["dg_exp"],
            abfe["dg"],
            n_bootstrap=n_bootstrap,
            seed=seed,
            ci=ci,
            mcc_cutoff=mcc_cutoff,
        )

    return {
        "closure_method": method_key,
        "node_alignment_offset": node_offset,
        "closure_solution": closure,
        "edge_comparison": edge_rows,
        "node_comparison": node_rows,
        "stats": stats,
    }


def metrics_to_dataframe(metrics_payload: Mapping[str, Any], *, label: str | None = None) -> pd.DataFrame:
    """Convert output of :func:`compute_benchmark_metrics` to a tidy DataFrame."""
    rows = []
    n_val = metrics_payload.get("n")
    for metric_name in METRIC_NAMES:
        entry = metrics_payload.get("metrics", {}).get(metric_name, {})
        row = {
            "metric": metric_name,
            "n": n_val,
            "value": entry.get("value"),
            "ci_low": entry.get("ci_low"),
            "ci_high": entry.get("ci_high"),
            "sd": entry.get("sd"),
        }
        if label is not None:
            row = {"benchmark": label, **row}
        rows.append(row)
    return pd.DataFrame(rows)


def format_metrics_markdown(metrics_payload: Mapping[str, Any], *, title: str = "Benchmark Metrics") -> str:
    """Render a :func:`compute_benchmark_metrics` payload as a GitHub-flavored Markdown table."""
    n_val = metrics_payload.get("n", 0)
    n_boot = metrics_payload.get("n_bootstrap", 0)
    ci_pct = int(round(100.0 * float(metrics_payload.get("ci", 0.95))))
    lines = [
        f"## {title} (n={n_val}, bootstrap={n_boot}, {ci_pct}% CI)",
        "",
        "| Metric | Value | CI Low | CI High | SD |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for metric_name in METRIC_NAMES:
        entry = metrics_payload.get("metrics", {}).get(metric_name, {})
        val = entry.get("value")
        lo = entry.get("ci_low")
        hi = entry.get("ci_high")
        sd = entry.get("sd")
        fmt = lambda x: f"{x:.3f}" if x is not None and math.isfinite(float(x)) else "NA"
        lines.append(f"| {metric_name} | {fmt(val)} | {fmt(lo)} | {fmt(hi)} | {fmt(sd)} |")
    return "\n".join(lines) + "\n"
