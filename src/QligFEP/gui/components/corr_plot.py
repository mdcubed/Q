"""Correlation scatter plots (pairwise ΔΔG & node ΔG), bootstrap KPIs, and MD³ pub export."""

from __future__ import annotations

import math
from copy import deepcopy
from typing import TYPE_CHECKING, Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from scipy.stats import kendalltau, pearsonr, spearmanr

if TYPE_CHECKING:
    import plotly.graph_objects as go

from .. import get_dash_modules
from .hints import with_hint
from .graph_view import (
    PUBLICATION_PALETTE,
    QFEP_DIVERGING_SCALE,
    QFEP_FONT_FAMILY,
    apply_md3_figure_theme,
    format_signed_kcal,
    get_md3_plot_tokens,
)

ESTIMATOR_FIELD_MAP = {
    "BAR": ("ddg_bar", "ddg_bar_sem"),
    "MBAR": ("ddg_bar", "ddg_bar_sem"),
    "BAR (Python)": ("ddg_bar", "ddg_bar_sem"),
    "CCC-BAR": ("ddg_ccc", "ddg_ccc_sem"),
    "OS": ("ddg_os", "ddg_bar_sem"),
    "Zwanzig": ("ddg_zwanzig", "ddg_bar_sem"),
    "NEQ-BAR": ("ddg_neq", "ddg_bar_sem"),
    "dGbar": ("ddg_bar", "ddg_bar_sem"),
    "bar_qfep": ("ddg_bar", "ddg_bar_sem"),
    "mbar": ("ddg_bar", "ddg_bar_sem"),
    "bar_python": ("ddg_bar", "ddg_bar_sem"),
    "ccc_bar": ("ddg_ccc", "ddg_ccc_sem"),
    "dGos": ("ddg_os", "ddg_bar_sem"),
    "dG": ("ddg_zwanzig", "ddg_bar_sem"),
    "neq_bar": ("ddg_neq", "ddg_bar_sem"),
}


def _mcc_metric(y_true: np.ndarray, y_pred: np.ndarray, cutoff: float = 0.0) -> float:
    """Matthews correlation coefficient using ``val <= cutoff`` as positive class."""
    if len(y_true) < 2:
        return float("nan")
    t_pos = y_true <= cutoff
    p_pos = y_pred <= cutoff
    tp = int(np.sum(t_pos & p_pos))
    tn = int(np.sum((~t_pos) & (~p_pos)))
    fp = int(np.sum((~t_pos) & p_pos))
    fn = int(np.sum(t_pos & (~p_pos)))
    denom = math.sqrt(float((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)))
    if denom <= 0.0:
        return float("nan")
    return float((tp * tn - fp * fn) / denom)


def _stat_metric(name: str, y_true: np.ndarray, y_pred: np.ndarray, *, mcc_cutoff: float = 0.0) -> float:
    if name == "RMSE":
        return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
    if name == "MUE":
        return float(np.mean(np.abs(y_true - y_pred)))
    if name == "MUE_CENTERED":
        offset = float(np.mean(y_pred - y_true))
        return float(np.mean(np.abs((y_pred - offset) - y_true)))
    if name == "PEARSON_R":
        if len(y_true) < 2 or np.std(y_true) < 1e-12 or np.std(y_pred) < 1e-12:
            return float("nan")
        res = pearsonr(y_true, y_pred)[0]
        return float(res) if np.isfinite(res) else float("nan")
    if name == "KTAU":
        res = kendalltau(y_true, y_pred)[0]
        return float(res) if np.isfinite(res) else float("nan")
    if name == "SPEARMAN":
        res = spearmanr(y_true, y_pred)[0]
        return float(res) if np.isfinite(res) else float("nan")
    if name == "R2":
        if len(y_true) < 2 or np.std(y_true) < 1e-12 or np.std(y_pred) < 1e-12:
            return float("nan")
        r = pearsonr(y_true, y_pred)[0]
        return float(r * r) if np.isfinite(r) else float("nan")
    if name == "MCC":
        return _mcc_metric(y_true, y_pred, cutoff=mcc_cutoff)
    if name == "WITHIN_1KCAL":
        return float(100.0 * np.mean(np.abs(y_true - y_pred) <= 1.0))
    if name == "WITHIN_2KCAL":
        return float(100.0 * np.mean(np.abs(y_true - y_pred) <= 2.0))
    raise ValueError("Unsupported correlation statistic: " + repr(name))


def _try_upstream_benchmark_metrics(
    yt: np.ndarray,
    yp: np.ndarray,
    *,
    nbootstrap: int,
    ci: float,
    rng_seed: int,
    mcc_cutoff: float,
) -> Optional[Dict[str, Any]]:
    """Delegate to ``QligFEP.benchmark_metrics`` (Track F2) when available."""
    try:
        import importlib

        bm = importlib.import_module("QligFEP.benchmark_metrics")
    except ImportError:
        return None

    fn = (
        getattr(bm, "compute_benchmark_metrics", None)
        or getattr(bm, "benchmark_metrics", None)
        or getattr(bm, "evaluate_metrics", None)
    )
    if fn is None:
        return None
    try:
        raw = fn(yt, yp, n_bootstrap=int(nbootstrap), seed=int(rng_seed), ci=float(ci), mcc_cutoff=float(mcc_cutoff))
    except TypeError:
        try:
            raw = fn(yt, yp, n_bootstrap=int(nbootstrap), seed=int(rng_seed))
        except Exception:
            return None
    except Exception:
        return None
    if not isinstance(raw, dict):
        return None

    alias_map = {
        "RMSE": ("rmse", "RMSE"),
        "MUE": ("mue", "MUE"),
        "MUE_CENTERED": ("mue_centered", "MUE_CENTERED"),
        "R2": ("r2", "R2"),
        "PEARSON_R": ("pearson_r", "r", "PEARSON_R"),
        "KTAU": ("kendall_tau", "tau", "KTAU"),
        "SPEARMAN": ("spearman_rho", "rho", "SPEARMAN"),
        "MCC": ("mcc", "MCC"),
        "WITHIN_1KCAL": ("within_1kcal", "pct_within_1kcal", "WITHIN_1KCAL"),
        "WITHIN_2KCAL": ("within_2kcal", "pct_within_2kcal", "WITHIN_2KCAL"),
    }
    metrics_dict = raw.get("metrics") if isinstance(raw.get("metrics"), dict) else raw
    out: Dict[str, Any] = {"n": int(len(yt)), "source": "QligFEP.benchmark_metrics"}
    for dest_key, candidates in alias_map.items():
        matched_key = None
        val = None
        for ckey in candidates:
            if ckey in metrics_dict:
                matched_key = ckey
                val = metrics_dict[ckey]
                break
        if isinstance(val, dict):
            est = val.get("value", val.get("mle", val.get("point")))
            lo = val.get("ci_low", val.get("low", val.get("ci_lower")))
            hi = val.get("ci_high", val.get("high", val.get("ci_upper")))
            if (
                dest_key in ("WITHIN_1KCAL", "WITHIN_2KCAL")
                and est is not None
                and float(est) <= 1.0
                and (matched_key in ("within_1kcal", "within_2kcal") or (hi is not None and float(hi) <= 1.0))
            ):
                # Normalize fraction [0, 1] -> percentage [0, 100] when F2 emits fractional proportions
                est = float(est) * 100.0
                lo = float(lo) * 100.0 if lo is not None else None
                hi = float(hi) * 100.0 if hi is not None else None
            out[dest_key] = {
                "mle": float(est) if est is not None and math.isfinite(float(est)) else None,
                "low": float(lo) if lo is not None and math.isfinite(float(lo)) else None,
                "high": float(hi) if hi is not None and math.isfinite(float(hi)) else None,
            }
    if all(k in out for k in ("RMSE", "MUE", "KTAU", "SPEARMAN", "R2")):
        return out
    return None


def compute_correlation_kpis(
    y_true: Sequence[float],
    y_pred: Sequence[float],
    *,
    nbootstrap: int = 1000,
    ci: float = 0.95,
    rng_seed: int = 42,
    mcc_cutoff: float = 0.0,
) -> Dict[str, Any]:
    """Compute RMSE, MUE, R², r, Kendall τ, Spearman ρ, MCC, and %<=1/2 kcal/mol with bootstrap 95% CIs."""
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    mask = np.isfinite(yt) & np.isfinite(yp)
    yt = yt[mask]
    yp = yp[mask]
    n = len(yt)

    metric_names = (
        "RMSE",
        "MUE",
        "MUE_CENTERED",
        "R2",
        "PEARSON_R",
        "KTAU",
        "SPEARMAN",
        "MCC",
        "WITHIN_1KCAL",
        "WITHIN_2KCAL",
    )
    if n < 2:
        return {
            "n": n,
            **{m: {"mle": None, "low": None, "high": None} for m in metric_names},
        }

    upstream = _try_upstream_benchmark_metrics(
        yt, yp, nbootstrap=nbootstrap, ci=ci, rng_seed=rng_seed, mcc_cutoff=mcc_cutoff
    )
    if upstream is not None:
        for m in metric_names:
            if m not in upstream:
                mle = _stat_metric(m, yt, yp, mcc_cutoff=mcc_cutoff)
                upstream[m] = {"mle": float(mle) if math.isfinite(mle) else None, "low": None, "high": None}
        return upstream

    rng = np.random.default_rng(rng_seed)
    low_q = (1.0 - ci) / 2.0
    high_q = 1.0 - low_q
    out = {"n": int(n), "source": "fallback"}  # type: Dict[str, Any]

    indices = rng.integers(0, n, size=(int(nbootstrap), n))
    for m in metric_names:
        mle = _stat_metric(m, yt, yp, mcc_cutoff=mcc_cutoff)
        samples = np.array(
            [_stat_metric(m, yt[row], yp[row], mcc_cutoff=mcc_cutoff) for row in indices],
            dtype=float,
        )
        finite = samples[np.isfinite(samples)]
        if finite.size == 0 or not math.isfinite(mle):
            out[m] = {"mle": None, "low": None, "high": None}
        else:
            out[m] = {
                "mle": float(mle),
                "low": float(np.quantile(finite, low_q)),
                "high": float(np.quantile(finite, high_q)),
            }
    return out


def classify_quadrants(
    x_exp: Sequence[float],
    y_pred: Sequence[float],
    cutoff_x: float,
    cutoff_y: float,
) -> Dict[str, int]:
    """Count ``TP``, ``FP``, ``TN``, ``FN`` assuming active binders satisfy ``val <= cutoff``."""
    counts = {"TP": 0, "FP": 0, "TN": 0, "FN": 0}
    for xv, yv in zip(x_exp, y_pred):
        if not (math.isfinite(float(xv)) and math.isfinite(float(yv))):
            continue
        exp_active = float(xv) <= float(cutoff_x)
        pred_active = float(yv) <= float(cutoff_y)
        if exp_active and pred_active:
            counts["TP"] += 1
        elif (not exp_active) and pred_active:
            counts["FP"] += 1
        elif (not exp_active) and (not pred_active):
            counts["TN"] += 1
        else:
            counts["FN"] += 1
    return counts


def extract_correlation_points(
    project_payload: Dict[str, Any],
    *,
    kind: str = "ddg",
    estimator: str = "CCC-BAR",
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Extract plottable ``(id, x_exp, y_pred, sem, residual)`` points + bootstrap KPIs."""
    depictions = project_payload.get("depictions", {})
    points = []  # type: List[Dict[str, Any]]

    if kind == "dg":
        for node in project_payload.get("nodes", []):
            if not node.get("active", True):
                continue
            x = node.get("dg_exp")
            y = node.get("dg_ccc")
            if x is None or y is None or not (math.isfinite(float(x)) and math.isfinite(float(y))):
                continue
            points.append(
                {
                    "id": str(node["node_id"]),
                    "label": str(node["node_id"]),
                    "x_exp": float(x),
                    "y_pred": float(y),
                    "sem": float(node["dg_sem"]) if node.get("dg_sem") is not None else 0.0,
                    "abs_residual": abs(float(y) - float(x)),
                    "depiction_uri": depictions.get(node["node_id"], ""),
                }
            )
    else:
        y_key, sem_key = ESTIMATOR_FIELD_MAP.get(estimator, ("ddg_ccc", "ddg_ccc_sem"))
        for edge in project_payload.get("edges", []):
            if not edge.get("active", True):
                continue
            x = edge.get("ddg_exp")
            y = edge.get(y_key)
            if x is None or y is None or not (math.isfinite(float(x)) and math.isfinite(float(y))):
                continue
            sem = edge.get(sem_key)
            points.append(
                {
                    "id": str(edge["edge_id"]),
                    "label": "{0} → {1}".format(edge["from"], edge["to"]),
                    "x_exp": float(x),
                    "y_pred": float(y),
                    "sem": float(sem) if sem is not None and math.isfinite(float(sem)) else 0.0,
                    "abs_residual": abs(float(y) - float(x)),
                    "grade": edge.get("grade"),
                }
            )

    kpis = compute_correlation_kpis(
        [p["x_exp"] for p in points],
        [p["y_pred"] for p in points],
    )
    return points, kpis


MINUS = "\u2212"

# Status tiers always carry a glyph and a word (never colour alone).
GRADE_LABELS = {
    "GOOD": "\u25cf Good",
    "FAIR": "\u25b2 Fair",
    "BAD": "\u2715 Bad",
    "MISSING": "\u25cb Missing",
}

# Reference furniture: tints of ONE neutral grey (MD³ palette slot 8) so colour stays free for data.
_NEUTRAL_RGB = "140, 151, 169"
BAND_2_FILL = "rgba(" + _NEUTRAL_RGB + ", 0.12)"
BAND_1_FILL = "rgba(" + _NEUTRAL_RGB + ", 0.22)"
IDENTITY_LINE_COLOR = "rgba(" + _NEUTRAL_RGB + ", 0.95)"
EXCLUDED_MARKER_COLOR = PUBLICATION_PALETTE[7]
SELECTED_RING_COLOR = PUBLICATION_PALETTE[0]
POINT_OUTLINE_COLOR = PUBLICATION_PALETTE[0]
OLS_LINE_COLOR = PUBLICATION_PALETTE[1]
QUADRANT_LINE_COLOR = PUBLICATION_PALETTE[5]
RESIDUAL_COLORBAR_TITLE = "Residual (kcal/mol)"


def _fmt_plain(value: Optional[float], decimals: int = 2) -> str:
    """Format a number with a true minus sign (U+2212) and no leading plus."""
    if value is None:
        return "\u2014"
    try:
        v = float(value)
    except (TypeError, ValueError):
        return "\u2014"
    if not math.isfinite(v):
        return "\u2014"
    txt = ("{0:." + str(int(decimals)) + "f}").format(abs(v))
    if v < 0 and float(txt) != 0.0:
        return MINUS + txt
    return txt


def _grade_label(grade: Any) -> str:
    if grade is None:
        return ""
    return GRADE_LABELS.get(str(grade).upper(), "")


def _replicate_text(edge: Dict[str, Any]) -> str:
    """``"3/3 replicates"`` from the weakest leg (valid) over the largest expected count."""
    valid = [edge.get("water_n_valid"), edge.get("protein_n_valid")]
    expected = [edge.get("water_n_expected"), edge.get("protein_n_expected")]
    valid = [int(v) for v in valid if v is not None]
    expected = [int(v) for v in expected if v is not None]
    if not valid or not expected or max(expected) <= 0:
        return ""
    return "{0}/{1} replicates".format(min(valid), max(expected))


def _point_hover(point: Dict[str, Any], record: Dict[str, Any], kind: str, excluded: bool = False) -> str:
    """Rich hover: ``ejm_31 → ejm_42 · ΔΔG +0.49 ± 0.16 kcal/mol · Exp −0.24 · Residual +0.73 · 3/3 replicates · ● Good``."""
    var = "\u0394G" if kind == "dg" else "\u0394\u0394G"
    residual = float(point["y_pred"]) - float(point["x_exp"])
    parts = [
        str(point.get("label", point.get("id", ""))),
        "{0} {1} \u00b1 {2} kcal/mol".format(
            var, format_signed_kcal(point["y_pred"]), _fmt_plain(point.get("sem") or 0.0)
        ),
        "Exp " + _fmt_plain(point["x_exp"]),
        "Residual " + format_signed_kcal(residual),
    ]
    if kind != "dg":
        reps = _replicate_text(record)
        if reps:
            parts.append(reps)
        grade = _grade_label(record.get("grade", point.get("grade")))
        if grade:
            parts.append(grade)
    if excluded:
        parts.append("Excluded from statistics")
    return " \u00b7 ".join(parts)


def _extract_inactive_points(
    project_payload: Dict[str, Any],
    *,
    kind: str = "ddg",
    estimator: str = "CCC-BAR",
) -> List[Dict[str, Any]]:
    """Plottable points for ``active: False`` nodes/edges (drawn hollow grey; never part of KPIs)."""
    out = []  # type: List[Dict[str, Any]]
    if kind == "dg":
        for node in project_payload.get("nodes", []):
            if node.get("active", True):
                continue
            x = node.get("dg_exp")
            y = node.get("dg_ccc")
            try:
                if x is None or y is None or not (math.isfinite(float(x)) and math.isfinite(float(y))):
                    continue
            except (TypeError, ValueError):
                continue
            sem = node.get("dg_sem")
            out.append(
                {
                    "id": str(node.get("node_id", "")),
                    "label": str(node.get("node_id", "")),
                    "x_exp": float(x),
                    "y_pred": float(y),
                    "sem": float(sem) if sem is not None else 0.0,
                    "abs_residual": abs(float(y) - float(x)),
                }
            )
        return out

    y_key, sem_key = ESTIMATOR_FIELD_MAP.get(estimator, ("ddg_ccc", "ddg_ccc_sem"))
    for edge in project_payload.get("edges", []):
        if edge.get("active", True):
            continue
        x = edge.get("ddg_exp")
        y = edge.get(y_key)
        try:
            if x is None or y is None or not (math.isfinite(float(x)) and math.isfinite(float(y))):
                continue
        except (TypeError, ValueError):
            continue
        sem = edge.get(sem_key)
        out.append(
            {
                "id": str(edge.get("edge_id", "")),
                "label": "{0} \u2192 {1}".format(edge.get("from", ""), edge.get("to", "")),
                "x_exp": float(x),
                "y_pred": float(y),
                "sem": float(sem) if sem is not None and math.isfinite(float(sem)) else 0.0,
                "abs_residual": abs(float(y) - float(x)),
                "grade": edge.get("grade"),
            }
        )
    return out


def _correlation_layout(tok: Dict[str, str]) -> Dict[str, Any]:
    """Legend horizontal ABOVE the plot (y > 1); colourbar sits vertically OUTSIDE right (x = 1.02)."""
    return {
        "legend": {
            "orientation": "h",
            "x": 0.0,
            "xanchor": "left",
            "y": 1.02,
            "yanchor": "bottom",
            "bgcolor": "rgba(0,0,0,0)",
            "font": {"family": QFEP_FONT_FAMILY, "size": 12, "color": tok["body"]},
        },
        "margin": {"l": 64, "r": 104, "t": 96, "b": 56},
        "title": {"x": 0.0, "xanchor": "left", "y": 0.98, "yanchor": "top"},
    }


def build_correlation_figure(
    project_payload: Dict[str, Any],
    *,
    kind: str = "ddg",
    estimator: str = "CCC-BAR",
    show_ols: bool = True,
    show_quadrants: bool = False,
    cutoff_x: Optional[float] = None,
    cutoff_y: Optional[float] = None,
    theme: str = "light",
    selected_edge: Optional[str] = None,
    excluded_ids: Optional[Iterable[str]] = None,
    show_title: bool = True,
    height: int = 440,
) -> Tuple[go.Figure, Dict[str, Any]]:
    """Build interactive ΔΔG or Node ΔG correlation plot with ±1/±2 kcal/mol bands & KPIs.

    ``selected_edge`` rings the matching point (linked selection) and ``excluded_ids`` /
    ``active: False`` records are drawn hollow grey. Statistics (KPIs, OLS) are computed
    exactly as before from :func:`extract_correlation_points`.
    """
    import plotly.graph_objects as go

    points, kpis = extract_correlation_points(project_payload, kind=kind, estimator=estimator)
    inactive_points = _extract_inactive_points(project_payload, kind=kind, estimator=estimator)
    tok = get_md3_plot_tokens(theme)
    fig = go.Figure()

    axis_var = "\u0394G" if kind == "dg" else "\u0394\u0394G"
    title_prefix = "Node \u0394G" if kind == "dg" else "Pairwise \u0394\u0394G ({0})".format(estimator)
    x_title = "{0} exp (kcal/mol)".format(axis_var)
    y_title = "{0} calc (kcal/mol)".format(axis_var)
    layout_extra = _correlation_layout(tok)

    if not points and not inactive_points:
        fig.add_annotation(
            x=0.5,
            y=0.5,
            xref="paper",
            yref="paper",
            text="No paired experimental & predicted values for " + title_prefix,
            showarrow=False,
            font={"color": tok["in_plot_text"]},
        )
        apply_md3_figure_theme(fig, theme=theme)
        empty_layout = {
            "xaxis_title": x_title,
            "yaxis_title": y_title,
            "height": int(height),
            "legend": layout_extra["legend"],
            "margin": layout_extra["margin"],
        }
        if show_title:
            empty_layout["title"] = dict(layout_extra["title"], text=title_prefix + " Correlation")
        fig.update_layout(**empty_layout)
        return fig, kpis

    id_key = "node_id" if kind == "dg" else "edge_id"
    records = project_payload.get("nodes" if kind == "dg" else "edges", []) or []
    record_by_id = {str(r.get(id_key)): r for r in records if isinstance(r, dict)}
    excluded_set = set(str(x) for x in (excluded_ids or ()))

    main_points = [p for p in points if p["id"] not in excluded_set]
    hollow_points = [p for p in points if p["id"] in excluded_set] + list(inactive_points)

    x_vals = np.array([p["x_exp"] for p in points], dtype=float)
    y_vals = np.array([p["y_pred"] for p in points], dtype=float)

    all_drawn = points + list(inactive_points)
    inactive_ids = set(p["id"] for p in inactive_points)
    x_all = np.array([p["x_exp"] for p in all_drawn], dtype=float)
    y_all = np.array([p["y_pred"] for p in all_drawn], dtype=float)
    lo = float(min(x_all.min(), y_all.min()) - 1.5)
    hi = float(max(x_all.max(), y_all.max()) + 1.5)
    span = hi - lo
    diag = np.array([lo, hi], dtype=float)

    # ±2 and ±1 kcal/mol tolerance bands + identity: tints of one neutral grey, labelled in-plot.
    fig.add_trace(
        go.Scatter(
            x=list(diag) + list(reversed(diag)),
            y=list(diag + 2.0) + list(reversed(diag - 2.0)),
            fill="toself",
            fillcolor=BAND_2_FILL,
            line={"width": 0},
            name="\u00b12 kcal/mol",
            showlegend=False,
            hoverinfo="skip",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=list(diag) + list(reversed(diag)),
            y=list(diag + 1.0) + list(reversed(diag - 1.0)),
            fill="toself",
            fillcolor=BAND_1_FILL,
            line={"width": 0},
            name="\u00b11 kcal/mol",
            showlegend=False,
            hoverinfo="skip",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=diag,
            y=diag,
            mode="lines",
            line={"color": IDENTITY_LINE_COLOR, "width": 1.2},
            name="Identity (y = x)",
            showlegend=False,
            hoverinfo="skip",
        )
    )
    label_font = {"family": QFEP_FONT_FAMILY, "size": 12, "color": tok["in_plot_text"]}
    fig.add_annotation(
        x=hi - 0.04 * span,
        y=hi - 0.04 * span,
        xref="x",
        yref="y",
        text="y = x",
        showarrow=False,
        xanchor="left",
        yanchor="top",
        font=label_font,
        opacity=0.85,
    )

    if show_ols and len(x_vals) >= 2 and np.std(x_vals) > 1e-12:
        slope, intercept = np.polyfit(x_vals, y_vals, 1)
        fig.add_trace(
            go.Scatter(
                x=diag,
                y=slope * diag + intercept,
                mode="lines",
                line={"color": OLS_LINE_COLOR, "width": 1.8, "dash": "dash"},
                name="OLS fit (m = {0})".format(_fmt_plain(slope)),
                hoverinfo="skip",
            )
        )

    if show_quadrants and len(x_vals):
        cx = float(cutoff_x if cutoff_x is not None else np.median(x_vals))
        cy = float(cutoff_y if cutoff_y is not None else np.median(y_vals))
        quad = classify_quadrants(x_vals, y_vals, cx, cy)
        fig.add_shape(
            type="line",
            x0=cx,
            x1=cx,
            y0=lo,
            y1=hi,
            line={"color": QUADRANT_LINE_COLOR, "width": 1.4, "dash": "dot"},
        )
        fig.add_shape(
            type="line",
            x0=lo,
            x1=hi,
            y0=cy,
            y1=cy,
            line={"color": QUADRANT_LINE_COLOR, "width": 1.4, "dash": "dot"},
        )
        fig.add_annotation(
            x=0.02,
            y=0.98,
            xref="paper",
            yref="paper",
            text="TP {TP} \u00b7 FP {FP} \u00b7 TN {TN} \u00b7 FN {FN}".format(**quad),
            showarrow=False,
            xanchor="left",
            yanchor="top",
            font={"family": QFEP_FONT_FAMILY, "size": 12, "color": tok["in_plot_text"]},
        )

    series_name = "Molecules" if kind == "dg" else "Edges"
    if main_points:
        fig.add_trace(
            go.Scatter(
                x=[p["x_exp"] for p in main_points],
                y=[p["y_pred"] for p in main_points],
                mode="markers",
                name=series_name,
                error_y={
                    "type": "data",
                    "array": [p["sem"] for p in main_points],
                    "visible": True,
                    "color": tok["in_plot_text"],
                    "thickness": 1,
                },
                marker={
                    "size": 10,
                    "color": [float(p["y_pred"]) - float(p["x_exp"]) for p in main_points],
                    "colorscale": QFEP_DIVERGING_SCALE,
                    "cmid": 0.0,
                    "showscale": False,
                    "line": {"width": 1, "color": POINT_OUTLINE_COLOR},
                },
                customdata=[p["id"] for p in main_points],
                hovertext=[_point_hover(p, record_by_id.get(p["id"], {}), kind) for p in main_points],
                hoverinfo="text",
            )
        )

    if hollow_points:
        fig.add_trace(
            go.Scatter(
                x=[p["x_exp"] for p in hollow_points],
                y=[p["y_pred"] for p in hollow_points],
                mode="markers",
                name="Excluded",
                marker={
                    "size": 10,
                    "symbol": "circle-open",
                    "color": EXCLUDED_MARKER_COLOR,
                    "line": {"width": 1.6, "color": EXCLUDED_MARKER_COLOR},
                },
                customdata=[p["id"] for p in hollow_points],
                hovertext=[
                    _point_hover(p, record_by_id.get(p["id"], {}), kind, excluded=True) for p in hollow_points
                ],
                hoverinfo="text",
            )
        )

    if selected_edge is not None:
        sel = [p for p in all_drawn if p["id"] == str(selected_edge)]
        if sel:
            p = sel[0]
            fig.add_trace(
                go.Scatter(
                    x=[p["x_exp"]],
                    y=[p["y_pred"]],
                    mode="markers+text",
                    text=[str(p.get("label") or p["id"])],
                    textposition="top center",
                    textfont={"family": QFEP_FONT_FAMILY, "size": 12, "color": SELECTED_RING_COLOR},
                    name="Selected",
                    marker={
                        "size": 20,
                        "symbol": "circle-open",
                        "color": SELECTED_RING_COLOR,
                        "line": {"width": 2.5, "color": SELECTED_RING_COLOR},
                    },
                    customdata=[p["id"]],
                    hovertext=[
                        _point_hover(
                            p, record_by_id.get(p["id"], {}), kind, excluded=p["id"] in excluded_set or p["id"] in inactive_ids
                        )
                    ],
                    hoverinfo="text",
                )
            )

    apply_md3_figure_theme(fig, theme=theme)
    legend_cfg = (
        layout_extra["legend"]
        if show_title
        else {
            "orientation": "h",
            "x": 0.0,
            "xanchor": "left",
            "y": -0.22,
            "yanchor": "top",
            "bgcolor": "rgba(0,0,0,0)",
            "font": {"family": QFEP_FONT_FAMILY, "size": 12, "color": tok["body"]},
        }
    )
    fig_layout = {
        "xaxis": {"title": {"text": x_title}, "range": [lo, hi], "constrain": "domain"},
        "yaxis": {
            "title": {"text": y_title},
            "range": [lo, hi],
            "scaleanchor": "x",
            "scaleratio": 1,
            "constrain": "domain",
        },
        "hovermode": "closest",
        "height": int(height),
        "legend": legend_cfg,
        "margin": layout_extra["margin"] if show_title else {"l": 64, "r": 24, "t": 8, "b": 72},
    }
    if show_title:
        fig_layout["title"] = dict(layout_extra["title"], text=title_prefix + " Correlation")
    fig.update_layout(**fig_layout)
    return fig, kpis


def build_publication_figure(
    fig: go.Figure,
    *,
    width_px: int = 900,
    height_px: int = 650,
    font_size_pt: int = 7,
) -> go.Figure:
    """Reformat any Plotly figure per the MD³ Publication Figure Guide.

    Enforces crisp white ``#FFFFFF`` background, Arial 5–7 pt typography, and the
    MD³ publication working palette (never navy/gold background tokens).
    """
    import plotly.graph_objects as go

    pub = go.Figure(deepcopy(fig.to_plotly_json()))
    font_px = max(8, min(14, int(round(font_size_pt * 1.333))))

    pub.update_layout(
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        width=int(width_px),
        height=int(height_px),
        font={"family": "Arial, Helvetica, sans-serif", "size": font_px, "color": "#202B3E"},
        xaxis={
            "showline": True,
            "linewidth": 1.0,
            "linecolor": "#202B3E",
            "mirror": False,
            "ticks": "outside",
            "gridcolor": "rgba(32, 43, 62, 0.10)",
            "tickfont": {"family": "Arial, Helvetica, sans-serif", "size": font_px, "color": "#202B3E"},
        },
        yaxis={
            "showline": True,
            "linewidth": 1.0,
            "linecolor": "#202B3E",
            "mirror": False,
            "ticks": "outside",
            "gridcolor": "rgba(32, 43, 62, 0.10)",
            "tickfont": {"family": "Arial, Helvetica, sans-serif", "size": font_px, "color": "#202B3E"},
        },
        legend={"bgcolor": "rgba(255,255,255,0.9)", "font": {"size": font_px, "color": "#202B3E"}},
    )

    color_idx = 0
    for trace in pub.data:
        if getattr(trace, "fill", None):
            continue
        pal_color = PUBLICATION_PALETTE[color_idx % len(PUBLICATION_PALETTE)]
        if hasattr(trace, "line") and trace.line is not None and getattr(trace.line, "color", None) in {"#D4AF5A", "#F3EEDF", "#0B1A33"}:
            trace.line.color = pal_color
        color_idx += 1
    return pub


def format_kpi_cards(kpis: Dict[str, Any], *, html: Any = None) -> List[Any]:
    """Render MD³ KPI chips (RMSE, MUE, Kendall τ, Spearman ρ, R²) with 95% CIs (classes only, no inline colour)."""
    if html is None:
        html = get_dash_modules()["html"]

    specs = [
        ("RMSE", "RMSE", "kcal/mol"),
        ("MUE", "MUE", "kcal/mol"),
        ("KTAU", "Kendall \u03c4", ""),
        ("SPEARMAN", "Spearman \u03c1", ""),
        ("R2", "R\u00b2", ""),
    ]
    extended_specs = [
        ("PEARSON_R", "Pearson r", ""),
        ("MCC", "MCC", ""),
        ("WITHIN_1KCAL", "\u2264 1 kcal/mol", "%"),
        ("WITHIN_2KCAL", "\u2264 2 kcal/mol", "%"),
    ]
    for ext in extended_specs:
        if ext[0] in kpis:
            specs.append(ext)
    n_txt = "N = {0}".format(kpis.get("n", 0))
    cards = []
    for key, label, unit in specs:
        entry = kpis.get(key) or {}
        mle = entry.get("mle")
        lo = entry.get("low")
        hi = entry.get("high")
        if mle is None:
            val_str = "\u2014"
            ci_str = n_txt
        else:
            val_str = _fmt_plain(mle)
            ci_str = "95% CI [{0}, {1}] \u00b7 {2}".format(_fmt_plain(lo), _fmt_plain(hi), n_txt)
        value_children = [html.Strong(val_str, className="md3-num")]
        if unit and mle is not None:
            value_children.append(html.Small(" " + unit, className="md3-caption md3-unit"))
        cards.append(
            with_hint(
                html.Div(
                    id="md3-kpi-" + "".join(c if c.isalnum() else "-" for c in label.lower()).strip("-"),
                    className="md3-stat-chip md3-kpi-chip",
                    children=[
                        html.Div(label, className="md3-caption md3-greek md3-kpi-label"),
                        html.Div(value_children, className="md3-kpi-value"),
                        html.Div(ci_str, className="md3-caption md3-num md3-kpi-ci"),
                    ],
                ),
                text="{0}: maximum-likelihood estimate with bootstrap 95% confidence interval".format(label),
            )
        )
    return cards
