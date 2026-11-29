"""Correlation scatter plots (pairwise ΔΔG & node ΔG), bootstrap KPIs, and MD³ pub export."""

import math
from copy import deepcopy
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import plotly.graph_objects as go
from scipy.stats import kendalltau, pearsonr, spearmanr

from .. import get_dash_modules
from .graph_view import PUBLICATION_PALETTE, apply_md3_figure_theme, get_md3_plot_tokens

ESTIMATOR_FIELD_MAP = {
    "BAR": ("ddg_bar", "ddg_bar_sem"),
    "CCC-BAR": ("ddg_ccc", "ddg_ccc_sem"),
    "OS": ("ddg_os", "ddg_bar_sem"),
    "Zwanzig": ("ddg_zwanzig", "ddg_bar_sem"),
    "NEQ-BAR": ("ddg_neq", "ddg_bar_sem"),
    "dGbar": ("ddg_bar", "ddg_bar_sem"),
    "ccc_bar": ("ddg_ccc", "ddg_ccc_sem"),
    "dGos": ("ddg_os", "ddg_bar_sem"),
    "dG": ("ddg_zwanzig", "ddg_bar_sem"),
    "neq_bar": ("ddg_neq", "ddg_bar_sem"),
}


def _stat_metric(name: str, y_true: np.ndarray, y_pred: np.ndarray) -> float:
    if name == "RMSE":
        return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
    if name == "MUE":
        return float(np.mean(np.abs(y_true - y_pred)))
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
    raise ValueError("Unsupported correlation statistic: " + repr(name))


def compute_correlation_kpis(
    y_true: Sequence[float],
    y_pred: Sequence[float],
    *,
    nbootstrap: int = 500,
    ci: float = 0.95,
    rng_seed: int = 12345,
) -> Dict[str, Any]:
    """Compute RMSE, MUE, Kendall τ, Spearman ρ, and R² with bootstrap 95% CIs."""
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    mask = np.isfinite(yt) & np.isfinite(yp)
    yt = yt[mask]
    yp = yp[mask]
    n = len(yt)

    metric_names = ("RMSE", "MUE", "KTAU", "SPEARMAN", "R2")
    if n < 2:
        return {
            "n": n,
            **{m: {"mle": None, "low": None, "high": None} for m in metric_names},
        }

    rng = np.random.default_rng(rng_seed)
    low_q = (1.0 - ci) / 2.0
    high_q = 1.0 - low_q
    out = {"n": int(n)}  # type: Dict[str, Any]

    indices = rng.integers(0, n, size=(int(nbootstrap), n))
    for m in metric_names:
        mle = _stat_metric(m, yt, yp)
        samples = np.array([_stat_metric(m, yt[row], yp[row]) for row in indices], dtype=float)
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
) -> Tuple[go.Figure, Dict[str, Any]]:
    """Build interactive ΔΔG or Node ΔG correlation plot with ±1/±2 kcal/mol bands & KPIs."""
    points, kpis = extract_correlation_points(project_payload, kind=kind, estimator=estimator)
    tok = get_md3_plot_tokens(theme)
    fig = go.Figure()

    axis_var = "ΔG" if kind == "dg" else "ΔΔG"
    title_prefix = "Node ΔG" if kind == "dg" else "Pairwise ΔΔG ({0})".format(estimator)

    if not points:
        fig.add_annotation(
            x=0.5,
            y=0.5,
            xref="paper",
            yref="paper",
            text="No paired experimental & predicted values for " + title_prefix,
            showarrow=False,
            font={"color": tok["caption"]},
        )
        apply_md3_figure_theme(fig, theme=theme)
        fig.update_layout(
            title=title_prefix + " Correlation",
            xaxis_title="Experimental {0} (kcal/mol)".format(axis_var),
            yaxis_title="Calculated {0} (kcal/mol)".format(axis_var),
            height=430,
        )
        return fig, kpis

    x_vals = np.array([p["x_exp"] for p in points], dtype=float)
    y_vals = np.array([p["y_pred"] for p in points], dtype=float)
    s_vals = np.array([p["sem"] for p in points], dtype=float)
    r_vals = np.array([p["abs_residual"] for p in points], dtype=float)

    lo = float(min(x_vals.min(), y_vals.min()) - 1.5)
    hi = float(max(x_vals.max(), y_vals.max()) + 1.5)
    diag = np.array([lo, hi], dtype=float)

    # ±2 and ±1 kcal/mol shaded tolerance bands (using polygons so Plotly 4.9 & 5.9 match cleanly)
    fig.add_trace(
        go.Scatter(
            x=list(diag) + list(reversed(diag)),
            y=list(diag + 2.0) + list(reversed(diag - 2.0)),
            fill="toself",
            fillcolor="rgba(42, 90, 153, 0.08)",
            line={"width": 0},
            name="±2 kcal/mol",
            hoverinfo="skip",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=list(diag) + list(reversed(diag)),
            y=list(diag + 1.0) + list(reversed(diag - 1.0)),
            fill="toself",
            fillcolor="rgba(2, 142, 153, 0.14)",
            line={"width": 0},
            name="±1 kcal/mol",
            hoverinfo="skip",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=diag,
            y=diag,
            mode="lines",
            line={"color": tok["axis"], "width": 1.8},
            name="Identity (y = x)",
            hoverinfo="skip",
        )
    )

    if show_ols and len(x_vals) >= 2 and np.std(x_vals) > 1e-12:
        slope, intercept = np.polyfit(x_vals, y_vals, 1)
        fig.add_trace(
            go.Scatter(
                x=diag,
                y=slope * diag + intercept,
                mode="lines",
                line={"color": "#0167A8", "width": 1.8, "dash": "dash"},
                name="OLS fit (m={0:.2f})".format(slope),
                hoverinfo="skip",
            )
        )

    if show_quadrants:
        cx = float(cutoff_x if cutoff_x is not None else np.median(x_vals))
        cy = float(cutoff_y if cutoff_y is not None else np.median(y_vals))
        quad = classify_quadrants(x_vals, y_vals, cx, cy)
        fig.add_shape(
            type="line",
            x0=cx,
            x1=cx,
            y0=lo,
            y1=hi,
            line={"color": "#9D4489", "width": 1.4, "dash": "dot"},
        )
        fig.add_shape(
            type="line",
            x0=lo,
            x1=hi,
            y0=cy,
            y1=cy,
            line={"color": "#9D4489", "width": 1.4, "dash": "dot"},
        )
        fig.add_annotation(
            x=0.02,
            y=0.98,
            xref="paper",
            yref="paper",
            text="TP:{TP} FP:{FP} TN:{TN} FN:{FN}".format(**quad),
            showarrow=False,
            font={"size": 11, "color": tok["text"]},
        )

    # Colorblind-safe sequential scale (Teal -> Amber -> Crimson, never red-vs-green)
    colorscale = [[0.0, "#028E99"], [0.5, "#EA6302"], [1.0, "#C13536"]]
    fig.add_trace(
        go.Scatter(
            x=x_vals,
            y=y_vals,
            mode="markers",
            name="Molecules" if kind == "dg" else "Edges",
            error_y={"type": "data", "array": s_vals, "visible": True, "color": tok["caption"]},
            marker={
                "size": 10,
                "color": r_vals,
                "colorscale": colorscale,
                "cmin": 0.0,
                "cmax": 3.0,
                "colorbar": {"title": "|Residual|", "len": 0.75},
                "line": {"width": 1.2, "color": tok["text"]},
            },
            customdata=[p["id"] for p in points],
            hovertext=[
                "{0}<br>Exp: {1:.2f} | Pred: {2:.2f} ± {3:.2f} | |res|={4:.2f}".format(
                    p["label"], p["x_exp"], p["y_pred"], p["sem"], p["abs_residual"]
                )
                for p in points
            ],
            hoverinfo="text",
        )
    )

    apply_md3_figure_theme(fig, theme=theme)
    fig.update_layout(
        title=title_prefix + " Correlation",
        xaxis={"title": "Experimental {0} (kcal/mol)".format(axis_var), "range": [lo, hi]},
        yaxis={"title": "Calculated {0} (kcal/mol)".format(axis_var), "range": [lo, hi]},
        hovermode="closest",
        height=440,
    )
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
    """Render MD³ KPI cards (RMSE, MUE, Kendall τ, Spearman ρ, R²) with 95% CIs."""
    if html is None:
        html = get_dash_modules()["html"]

    specs = [
        ("RMSE", "RMSE", "kcal/mol"),
        ("MUE", "MUE", "kcal/mol"),
        ("KTAU", "Kendall τ", ""),
        ("SPEARMAN", "Spearman ρ", ""),
        ("R2", "R²", ""),
    ]
    cards = []
    for key, label, unit in specs:
        entry = kpis.get(key) or {}
        mle = entry.get("mle")
        lo = entry.get("low")
        hi = entry.get("high")
        if mle is None:
            val_str = "—"
            ci_str = "N = {0}".format(kpis.get("n", 0))
        else:
            val_str = "{0:.2f}{1}".format(mle, (" " + unit) if unit else "")
            ci_str = "95% CI [{0:.2f}, {1:.2f}] · N={2}".format(lo, hi, kpis.get("n", 0))
        cards.append(
            html.Div(
                className="md3-card",
                style={"minWidth": "145px", "flex": "1 1 145px", "padding": "10px 14px"},
                children=[
                    html.Div(label, className="md3-caption md3-greek"),
                    html.Div(val_str, className="md3-heading", style={"fontSize": "1.2rem"}),
                    html.Div(ci_str, className="md3-caption", style={"fontSize": "0.75rem"}),
                ],
            )
        )
    return cards
