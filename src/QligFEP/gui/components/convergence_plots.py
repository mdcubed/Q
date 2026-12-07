"""Shared GUI Package 10 convergence plots, sampling diagnostics, buried water & 5-stage views.

Consolidates reusable Plotly figures and Dash view builders shared across Q-ABFE,
QligFEP, and QresFEP:
- Equilibrium cumulative ``dG(lambda)`` + adjacent ``delta dG`` convergence plots
- Nonequilibrium switching work ``P_f(W)`` vs ``P_r(-W)`` KDE + overlap plots
- HREX replica-exchange acceptance/round-trip & GCMC water occupancy plots/views
- Buried water diagnostics (``N_wat(r < cutoff)`` at lambda=0 vs lambda=1 + cavitation alert)
- Stage 1 Prepare pass/fail input checklist and Stage 3 Run status table
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from scipy.stats import gaussian_kde

from .graph_view import PUBLICATION_PALETTE, apply_md3_figure_theme, get_md3_plot_tokens

GRADE_COLORS: Dict[str, str] = {
    "good": "#028E99",
    "fair": "#EA6302",
    "bad": "#C13536",
    "missing": "#8C97A9",
}


def _import_plotly():
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    return go, make_subplots


def _rgba(hex_color: str, alpha: float) -> str:
    h = hex_color.lstrip("#")
    if len(h) != 6:
        return f"rgba(2,142,153,{alpha})"
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return f"rgba({r},{g},{b},{alpha})"


def _fmt_minus_kcal(value: Optional[float], digits: int = 2) -> str:
    if value is None or not np.isfinite(float(value)):
        return "—"
    v = float(value)
    if v < 0:
        return f"\u2212{abs(v):.{digits}f} kcal/mol"
    return f"{v:+.{digits}f} kcal/mol"


def build_eq_windowed_convergence_figure(
    windows: Sequence[float],
    rep_profiles: Sequence[Sequence[float]],
    *,
    stage_label: str = "stage",
    rep_df_k: Optional[Sequence[float]] = None,
    theme: str = "light",
    title: Optional[str] = None,
    show_title: bool = True,
    height: int = 490,
) -> Any:
    """Plot cumulative ``DeltaG(lambda)`` (top) and adjacent ``deltaDeltaG`` bar profile (bottom)."""
    go, make_subplots = _import_plotly()
    tok = get_md3_plot_tokens(theme)

    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.16,
        row_heights=[0.62, 0.38],
        subplot_titles=(
            f"Cumulative \u0394G(\u03bb) \u2014 {stage_label}",
            "Adjacent Window \u03b4\u0394G(\u03bb_i \u2192 \u03bb_{i+1})",
        ),
    )

    win_arr = np.asarray(windows or [], dtype=float)
    valid_reps = [np.asarray(p, dtype=float) for p in (rep_profiles or []) if len(p) == win_arr.size and win_arr.size > 0]
    if not valid_reps or win_arr.size == 0:
        fig.add_annotation(
            text=f"No cumulative \u0394G(\u03bb) profile available for {stage_label}",
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.5,
            showarrow=False,
            font={"size": 13, "color": tok["in_plot_text"]},
        )
        apply_md3_figure_theme(fig, theme=theme)
        fig.update_layout(
            title=title if title is not None else (f"Stage Convergence \u2014 {stage_label}" if show_title else ""),
            height=440,
        )
        return fig

    f_arr = np.vstack(valid_reps)
    for idx, rep_fk in enumerate(f_arr, start=1):
        fig.add_trace(
            go.Scatter(
                x=win_arr,
                y=rep_fk,
                mode="lines+markers",
                name="Replicates" if idx == 1 else f"Rep {idx}",
                legendgroup="replicates",
                showlegend=(idx == 1),
                opacity=0.45,
                line={"width": 1.2, "color": tok["caption"]},
                marker={"size": 4},
            ),
            row=1,
            col=1,
        )

    mean_fk = np.mean(f_arr, axis=0)
    if f_arr.shape[0] > 1:
        sem_fk = np.std(f_arr, axis=0, ddof=1) / np.sqrt(f_arr.shape[0])
    elif rep_df_k is not None and len(rep_df_k) == win_arr.size:
        sem_fk = np.asarray(rep_df_k, dtype=float)
    else:
        sem_fk = np.zeros_like(mean_fk)

    fig.add_trace(
        go.Scatter(
            x=win_arr,
            y=mean_fk,
            error_y={"type": "data", "array": sem_fk.tolist(), "visible": True},
            mode="lines+markers",
            name="Mean \u0394G(\u03bb) \u00b1 SEM",
            line={"color": tok["accent"], "width": 3},
            marker={"size": 7, "color": tok["accent"]},
        ),
        row=1,
        col=1,
    )

    if win_arr.size >= 2:
        step_dgs = np.diff(mean_fk)
        mid_lams = 0.5 * (win_arr[:-1] + win_arr[1:])
        fig.add_trace(
            go.Bar(
                x=mid_lams,
                y=step_dgs,
                name="Mean \u03b4\u0394G",
                marker_color=GRADE_COLORS["good"],
                opacity=0.80,
            ),
            row=2,
            col=1,
        )

    fig.update_yaxes(title_text="\u0394G(\u03bb) (kcal/mol)", row=1, col=1)
    fig.update_yaxes(title_text="\u03b4\u0394G (kcal/mol)", row=2, col=1)
    fig.update_xaxes(title_text="\u03bb", row=2, col=1)
    apply_md3_figure_theme(fig, theme=theme)
    fig.update_layout(
        title=title if title is not None else (f"Stage Convergence \u0394G(\u03bb) \u2014 {stage_label}" if show_title else ""),
        height=height,
        legend={
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.13,
            "xanchor": "left",
            "x": 0.0,
            "bgcolor": "rgba(0,0,0,0)",
            "borderwidth": 0,
        },
        margin={"l": 60, "r": 24, "t": 88 if show_title else 82, "b": 52},
    )
    return fig


def build_neq_switching_work_figure(
    w_fwd: Sequence[float],
    w_rev: Sequence[float],
    *,
    label: str = "leg",
    dg_bar: Optional[float] = None,
    overlap_text: str = "",
    empty_text: Optional[str] = None,
    fwd_name: str = "P_f(W) Forward",
    rev_name: str = "P_r(\u2212W) Reverse",
    fwd_color: str = GRADE_COLORS["good"],
    rev_color: str = GRADE_COLORS["fair"],
    shade_overlap: bool = True,
    nbinsx: Optional[int] = None,
    theme: str = "light",
    title: Optional[str] = None,
    show_title: bool = True,
    height: int = 410,
) -> Any:
    """Shared NEQ switching work distribution plot ``P_f(W)`` vs ``P_r(-W)`` with KDE overlap."""
    go, _ = _import_plotly()
    tok = get_md3_plot_tokens(theme)
    fwd = np.asarray(w_fwd or [], dtype=float)
    rev_neg = -np.asarray(w_rev or [], dtype=float)

    fig = go.Figure()
    if fwd.size == 0 or rev_neg.size == 0:
        if fwd.size == 0 and rev_neg.size == 0:
            msg = empty_text or f"No NEQ switching work distributions available for '{label}'"
            fig.add_annotation(
                text=msg,
                xref="paper",
                yref="paper",
                x=0.5,
                y=0.5,
                showarrow=False,
                font={"size": 13, "color": tok["in_plot_text"]},
            )
            apply_md3_figure_theme(fig, theme=theme)
            fig.update_layout(
                title=title if title is not None else (f"NEQ Switching Work Distributions \u2014 {label}" if show_title else ""),
                height=height,
            )
            return fig

    hist_kw: Dict[str, Any] = {"histnorm": "probability density", "opacity": 0.45}
    if nbinsx is not None:
        hist_kw["nbinsx"] = int(nbinsx)

    if fwd.size > 0:
        fig.add_trace(go.Histogram(x=fwd, name=fwd_name, marker_color=fwd_color, **hist_kw))
    if rev_neg.size > 0:
        fig.add_trace(go.Histogram(x=rev_neg, name=rev_name, marker_color=rev_color, **hist_kw))

    non_empty = [arr for arr in (fwd, rev_neg) if arr.size > 0]
    lo = float(min(a.min() for a in non_empty))
    hi = float(max(a.max() for a in non_empty))
    if hi > lo or len(non_empty) > 0:
        span = max(hi - lo, 1.0)
        grid = np.linspace(lo - 0.1 * span, hi + 0.1 * span, 180)
        y_kde_f = None
        y_kde_r = None
        if fwd.size >= 3 and np.std(fwd) > 1e-8:
            y_kde_f = gaussian_kde(fwd)(grid)
            fig.add_trace(
                go.Scatter(
                    x=grid,
                    y=y_kde_f,
                    mode="lines",
                    name="KDE Forward",
                    line={"color": fwd_color, "width": 2.5},
                )
            )
        if rev_neg.size >= 3 and np.std(rev_neg) > 1e-8:
            y_kde_r = gaussian_kde(rev_neg)(grid)
            fig.add_trace(
                go.Scatter(
                    x=grid,
                    y=y_kde_r,
                    mode="lines",
                    name="KDE Reverse",
                    line={"color": rev_color, "width": 2.5, "dash": "dash"},
                )
            )
        if shade_overlap and y_kde_f is not None and y_kde_r is not None:
            overlap = np.minimum(y_kde_f, y_kde_r)
            fig.add_trace(
                go.Scatter(
                    x=grid,
                    y=overlap,
                    fill="tozeroy",
                    fillcolor=_rgba(PUBLICATION_PALETTE[5], 0.22),
                    line={"width": 0},
                    name="Work overlap",
                )
            )

    if dg_bar is not None and np.isfinite(float(dg_bar)):
        dg_x = float(dg_bar)
        fig.add_shape(
            type="line",
            xref="x",
            yref="paper",
            x0=dg_x,
            x1=dg_x,
            y0=0.0,
            y1=1.0,
            line={"color": tok["in_plot_text"], "width": 2, "dash": "dot"},
        )
        fig.add_annotation(
            x=dg_x,
            y=0.98,
            xref="x",
            yref="paper",
            text=f"\u0394G_BAR = {_fmt_minus_kcal(dg_x)}",
            showarrow=False,
            xanchor="left",
            yanchor="top",
            font={"size": 11, "color": tok["in_plot_text"]},
        )

    suffix = f" ({overlap_text})" if overlap_text else ""
    default_title = f"NEQ Switching Work Curves \u2014 {label}{suffix}" if show_title else ""
    apply_md3_figure_theme(fig, theme=theme)
    has_title = bool(title if title is not None else default_title)
    fig.update_layout(
        title=title if title is not None else default_title,
        barmode="overlay",
        xaxis_title="Work W / \u2212W (kcal/mol)",
        yaxis_title="Probability Density",
        height=height,
        legend={
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.02 if has_title else -0.22,
            "xanchor": "left",
            "x": 0.0,
            "bgcolor": "rgba(0,0,0,0)",
            "borderwidth": 0,
        },
    )
    return fig


def build_sampling_figure(
    sampling_data: Optional[Mapping[str, Any]],
    *,
    theme: str = "light",
    title: str = "HREX Exchange & GCMC Water Occupancy",
    height: int = 440,
) -> Any:
    """Build two-panel HREX (acceptance & round trips) + GCMC (<N_wat> vs lambda) figure."""
    go, make_subplots = _import_plotly()
    tok = get_md3_plot_tokens(theme)
    data = sampling_data if isinstance(sampling_data, Mapping) else {}
    hrex_rows = list(data.get("hrex_stages") or [])
    gcmc_windows = list(data.get("gcmc_windows") or [])

    if not hrex_rows and not gcmc_windows:
        fig = go.Figure()
        fig.add_annotation(
            text="No HREX (hrex_summary.json) or GCMC sampling diagnostics found in this project.",
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.5,
            showarrow=False,
            font={"size": 13, "color": tok["in_plot_text"]},
        )
        apply_md3_figure_theme(fig, theme=theme)
        fig.update_layout(title=title, height=340)
        return fig

    fig = make_subplots(
        rows=2,
        cols=1,
        vertical_spacing=0.22,
        subplot_titles=(
            "HREX Neighbor Exchange Rate & Round Trips",
            "GCMC Mean Active Waters <N_wat> Across \u03bb Windows",
        ),
    )

    if hrex_rows:
        labels = [str(r.get("label") or r.get("stage") or f"run_{i+1}") for i, r in enumerate(hrex_rows)]
        rates = [
            float(r["mean_acceptance"]) * 100.0
            if r.get("mean_acceptance") is not None
            else 0.0
            for r in hrex_rows
        ]
        rts = [int(r.get("round_trips") or 0) for r in hrex_rows]
        fig.add_trace(
            go.Bar(
                x=labels,
                y=rates,
                name="Exchange rate (%)",
                marker_color=GRADE_COLORS["good"],
                text=[f"{v:.1f}%" for v in rates],
                textposition="auto",
            ),
            row=1,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=labels,
                y=rts,
                mode="lines+markers",
                name="Round trips",
                line={"color": GRADE_COLORS["fair"], "width": 2},
                marker={"size": 8, "color": GRADE_COLORS["fair"]},
            ),
            row=1,
            col=1,
        )
    else:
        fig.add_annotation(
            text="HREX not enabled / no hrex_summary.json present",
            xref="x domain",
            yref="y domain",
            x=0.5,
            y=0.5,
            showarrow=False,
            font={"size": 12, "color": tok["caption"]},
            row=1,
            col=1,
        )

    if gcmc_windows:
        lams = [w.get("lambda") if w.get("lambda") is not None else idx for idx, w in enumerate(gcmc_windows)]
        n_active = [w.get("mean_active_waters") for w in gcmc_windows]
        fig.add_trace(
            go.Scatter(
                x=lams,
                y=n_active,
                mode="lines+markers",
                name="<N_wat> GCMC",
                line={"color": tok["accent"], "width": 2.5},
                marker={"size": 7, "color": tok["accent"]},
            ),
            row=2,
            col=1,
        )
    else:
        fig.add_annotation(
            text="GCMC not enabled / no per-window gcmc_diagnostics present",
            xref="x2 domain",
            yref="y2 domain",
            x=0.5,
            y=0.5,
            showarrow=False,
            font={"size": 12, "color": tok["caption"]},
            row=2,
            col=1,
        )

    fig.update_yaxes(title_text="% / Count", row=1, col=1)
    fig.update_yaxes(title_text="<N_wat>", row=2, col=1)
    fig.update_xaxes(title_text="\u03bb window", row=2, col=1)
    apply_md3_figure_theme(fig, theme=theme)
    fig.update_layout(title=title, height=height)
    return fig


def render_sampling_view(
    sampling_data: Optional[Mapping[str, Any]],
    *,
    theme: str = "light",
    graph_id: Optional[str] = None,
    html: Any = None,
    dcc: Any = None,
) -> Any:
    """Render Sampling diagnostics view (HREX acceptance/round trips + GCMC occupancy vs lambda)."""
    if html is None or dcc is None:
        from .. import get_dash_modules

        mods = get_dash_modules()
        html = mods["html"]
        dcc = mods["dcc"]

    data = sampling_data if isinstance(sampling_data, Mapping) else {}
    hrex_rows = list(data.get("hrex_stages") or [])
    gcmc = data.get("gcmc") if isinstance(data.get("gcmc"), Mapping) else {}

    mean_acc = data.get("hrex_mean_acceptance")
    min_rt = data.get("hrex_min_round_trips")
    ins_rate = gcmc.get("insertion_acceptance_rate")
    del_rate = gcmc.get("deletion_acceptance_rate")
    mean_wat = gcmc.get("mean_active_waters")

    cards = html.Div(
        className="md3-stat-cards",
        children=[
            html.Div(
                className="md3-stat-card",
                children=[
                    html.Div("HREX Exchange Rate", className="md3-stat-label"),
                    html.Div(
                        f"{float(mean_acc) * 100.0:.1f}%" if mean_acc is not None else "—",
                        className="md3-stat-value",
                    ),
                ],
            ),
            html.Div(
                className="md3-stat-card",
                children=[
                    html.Div("Min Round Trips", className="md3-stat-label"),
                    html.Div(str(min_rt) if min_rt is not None else "—", className="md3-stat-value"),
                ],
            ),
            html.Div(
                className="md3-stat-card",
                children=[
                    html.Div("GCMC <N_wat>", className="md3-stat-label"),
                    html.Div(
                        f"{float(mean_wat):.2f}" if mean_wat is not None else "—",
                        className="md3-stat-value",
                    ),
                ],
            ),
            html.Div(
                className="md3-stat-card",
                children=[
                    html.Div("GCMC Ins / Del Accept", className="md3-stat-label"),
                    html.Div(
                        f"{float(ins_rate) * 100.0:.1f}% / {float(del_rate) * 100.0:.1f}%"
                        if ins_rate is not None and del_rate is not None
                        else "—",
                        className="md3-stat-value",
                    ),
                ],
            ),
        ],
    )

    fig = build_sampling_figure(data, theme=theme)
    graph_kw: Dict[str, Any] = {
        "figure": fig,
        "config": {"displaylogo": False, "responsive": True},
    }
    if graph_id:
        graph_kw["id"] = graph_id

    note = ""
    if not hrex_rows and not (data.get("gcmc_windows") or []):
        note = "Enable --hrex or --gcmc during setup to populate HREX exchange and GCMC hydration diagnostics."

    children: List[Any] = [cards]
    if note:
        children.append(html.Div(note, className="md3-hint", style={"marginTop": "8px"}))
    children.append(dcc.Graph(**graph_kw))
    return html.Div(className="md3-stack", children=children)


def build_buried_water_figure(
    bw_data: Optional[Mapping[str, Any]],
    *,
    theme: str = "light",
    title: str = "Buried Water Rehydration (lambda=0 vs lambda=1)",
    height: int = 340,
) -> Any:
    """Build endpoint ``N_wat(r < cutoff)`` bar comparison chart from ``buried_water_diagnostics.json``."""
    go, _ = _import_plotly()
    tok = get_md3_plot_tokens(theme)
    data = bw_data if isinstance(bw_data, Mapping) else {}
    entries = list(data.get("entries") or [])
    if not entries and ("lambda_0" in data and "lambda_1" in data):
        entries = [data]

    fig = go.Figure()
    if not entries:
        fig.add_annotation(
            text="No buried_water_diagnostics.json found (run buried water endpoint check after complex/3.vdw).",
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.5,
            showarrow=False,
            font={"size": 12, "color": tok["in_plot_text"]},
        )
        apply_md3_figure_theme(fig, theme=theme)
        fig.update_layout(title=title, height=300)
        return fig

    labels = [str(e.get("stage") or f"endpoint_{i+1}") for i, e in enumerate(entries)]
    lam0_means = [float((e.get("lambda_0") or {}).get("mean_n_wat") or 0.0) for e in entries]
    lam0_sds = [float((e.get("lambda_0") or {}).get("sd_n_wat") or 0.0) for e in entries]
    lam1_means = [float((e.get("lambda_1") or {}).get("mean_n_wat") or 0.0) for e in entries]
    lam1_sds = [float((e.get("lambda_1") or {}).get("sd_n_wat") or 0.0) for e in entries]
    cutoff = float(entries[0].get("cutoff_a") or 6.0)

    fig.add_trace(
        go.Bar(
            x=labels,
            y=lam0_means,
            error_y={"type": "data", "array": lam0_sds, "visible": True},
            name=f"\u03bb = 0 (Coupled, r < {cutoff:.1f} \u00c5)",
            marker_color=GRADE_COLORS["fair"],
        )
    )
    fig.add_trace(
        go.Bar(
            x=labels,
            y=lam1_means,
            error_y={"type": "data", "array": lam1_sds, "visible": True},
            name=f"\u03bb = 1 (Decoupled, r < {cutoff:.1f} \u00c5)",
            marker_color=GRADE_COLORS["good"],
        )
    )

    apply_md3_figure_theme(fig, theme=theme)
    fig.update_layout(
        title=title,
        barmode="group",
        yaxis_title=f"Mean N_wat (r < {cutoff:.1f} \u00c5)",
        height=height,
    )
    return fig


def render_buried_water_view(
    bw_data: Optional[Mapping[str, Any]],
    *,
    theme: str = "light",
    graph_id: Optional[str] = None,
    html: Any = None,
    dcc: Any = None,
) -> Any:
    """Render Q-ABFE Buried Water diagnostics view (N_wat at lam=0 vs lam=1, delta, cavitation alert)."""
    if html is None or dcc is None:
        from .. import get_dash_modules

        mods = get_dash_modules()
        html = mods["html"]
        dcc = mods["dcc"]

    data = bw_data if isinstance(bw_data, Mapping) else {}
    entries = list(data.get("entries") or [])
    if not entries and ("lambda_0" in data and "lambda_1" in data):
        entries = [data]

    if not entries:
        return html.Div(
            className="md3-stack",
            children=[
                html.Div(
                    [
                        html.Span("\u25cb No buried water report", className="md3-status-pill is-missing"),
                        html.Span(
                            " Run analyze_endpoint_buried_waters or complex/3.vdw analysis to produce buried_water_diagnostics.json.",
                            className="md3-hint",
                            style={"marginLeft": "8px"},
                        ),
                    ]
                ),
                dcc.Graph(
                    figure=build_buried_water_figure(data, theme=theme),
                    config={"displaylogo": False, "responsive": True},
                    **({"id": graph_id} if graph_id else {}),
                ),
            ],
        )

    primary = entries[0]
    lam0 = primary.get("lambda_0") or {}
    lam1 = primary.get("lambda_1") or {}
    cutoff = float(primary.get("cutoff_a") or 6.0)
    delta = primary.get("delta_n_wat")
    cav = any(bool(e.get("cavitation_warning")) for e in entries)

    pill_cls = "md3-status-pill is-bad" if cav else "md3-status-pill is-good"
    pill_txt = "\u2715 Cavitation warning (dry decoupled cavity)" if cav else "\u25cf Rehydration healthy"

    cards = html.Div(
        className="md3-stat-cards",
        children=[
            html.Div(
                className="md3-stat-card",
                children=[
                    html.Div(f"N_wat (\u03bb=0, r < {cutoff:.1f} \u00c5)", className="md3-stat-label"),
                    html.Div(
                        f"{float(lam0.get('mean_n_wat', 0.0)):.2f} \u00b1 {float(lam0.get('sd_n_wat', 0.0)):.2f}",
                        className="md3-stat-value",
                    ),
                ],
            ),
            html.Div(
                className="md3-stat-card",
                children=[
                    html.Div(f"N_wat (\u03bb=1, r < {cutoff:.1f} \u00c5)", className="md3-stat-label"),
                    html.Div(
                        f"{float(lam1.get('mean_n_wat', 0.0)):.2f} \u00b1 {float(lam1.get('sd_n_wat', 0.0)):.2f}",
                        className="md3-stat-value",
                    ),
                ],
            ),
            html.Div(
                className="md3-stat-card",
                children=[
                    html.Div("\u0394N_wat (\u03bb=1 \u2212 \u03bb=0)", className="md3-stat-label"),
                    html.Div(
                        f"{float(delta):+.2f}" if delta is not None else "—",
                        className="md3-stat-value",
                    ),
                ],
            ),
        ],
    )

    graph_kw: Dict[str, Any] = {
        "figure": build_buried_water_figure(data, theme=theme),
        "config": {"displaylogo": False, "responsive": True},
    }
    if graph_id:
        graph_kw["id"] = graph_id

    return html.Div(
        className="md3-stack",
        children=[
            html.Div(
                style={"display": "flex", "alignItems": "center", "gap": "10px", "flexWrap": "wrap"},
                children=[
                    html.Span(pill_txt, className=pill_cls),
                    html.Span(
                        f"Cutoff: {cutoff:.1f} \u00c5 | Reports loaded: {len(entries)}",
                        className="md3-hint",
                    ),
                ],
            ),
            cards,
            dcc.Graph(**graph_kw),
        ],
    )


def evaluate_prepare_checklist(workflow: str, inputs: Mapping[str, Any]) -> List[Dict[str, str]]:
    """Evaluate Stage 1 Prepare pass/fail checks for ``qabfe`` or ``qligfep`` setup inputs."""
    wf = str(workflow or "qabfe").strip().lower()
    items: List[Dict[str, str]] = []

    def _check_path(raw: Any, label: str, *, required: bool = True) -> None:
        s = str(raw or "").strip()
        if not s:
            items.append(
                {
                    "item": label,
                    "status": "FAIL" if required else "WARN",
                    "detail": "Path not specified" if required else "Optional path empty",
                }
            )
            return
        p = Path(s)
        if p.exists():
            items.append({"item": label, "status": "PASS", "detail": p.name})
        else:
            items.append({"item": label, "status": "FAIL", "detail": f"Not found: {s}"})

    if wf in ("qabfe", "qabfe_batch"):
        is_batch = bool(inputs.get("setup_mode") == "batch")
        if is_batch:
            _check_path(inputs.get("batch_sdf"), "Batch SDF", required=True)
        else:
            _check_path(inputs.get("ligand_path"), "Ligand structure", required=True)
        mode = str(inputs.get("mode") or "abfe").lower()
        _check_path(inputs.get("protein_pdb"), "Receptor PDB", required=(mode != "hydration"))
        lig_res = str(inputs.get("lig_resname") or "").strip()
        items.append(
            {
                "item": "Ligand resname",
                "status": "PASS" if len(lig_res) >= 1 else "FAIL",
                "detail": lig_res or "Missing resname",
            }
        )
    else:
        has_lig_input = bool(str(inputs.get("ligands") or "").strip() or str(inputs.get("proj_dir") or "").strip())
        items.append(
            {
                "item": "Ligand inputs / SMILES / Dir",
                "status": "PASS" if has_lig_input else "FAIL",
                "detail": "Provided" if has_lig_input else "Enter ligands SDF/SMILES or project directory",
            }
        )
        _check_path(inputs.get("receptor_pdb"), "Receptor PDB", required=False)

    items.append(
        {
            "item": "Boundary geometry",
            "status": "PASS",
            "detail": f"sphere ({inputs.get('sphere_radius', 25.0)} A)",
        }
    )

    ts = str(inputs.get("timestep") or "2fs").lower()
    hmr_q = bool(inputs.get("hmr_qatoms"))
    if ts == "4fs" and not hmr_q:
        items.append({"item": "Timestep / HMR Q-atoms", "status": "FAIL", "detail": "4fs requires hmr_qatoms=True"})
    else:
        items.append({"item": "Timestep / HMR", "status": "PASS", "detail": f"{ts} (hmr_qatoms={'on' if hmr_q else 'off'})"})

    cluster = str(inputs.get("cluster") or "").strip()
    items.append(
        {
            "item": "Cluster profile",
            "status": "PASS" if cluster else "FAIL",
            "detail": cluster or "Select a cluster profile",
        }
    )
    return items


def render_prepare_checklist(
    items: Sequence[Mapping[str, str]],
    *,
    comp_id: Optional[str] = None,
    html: Any = None,
) -> Any:
    """Render Stage 1 Prepare pass/fail checklist badges cleanly inside Setup Review."""
    if html is None:
        from .. import get_dash_modules

        html = get_dash_modules()["html"]

    rows: List[Any] = []
    for entry in items:
        st = str(entry.get("status") or "FAIL").upper()
        cls = "md3-status-pill is-good" if st == "PASS" else ("md3-status-pill is-fair" if st == "WARN" else "md3-status-pill is-bad")
        glyph = "\u25cf " if st == "PASS" else ("\u25b2 " if st == "WARN" else "\u2715 ")
        rows.append(
            html.Div(
                style={"display": "flex", "justifyContent": "space-between", "alignItems": "center", "gap": "8px", "padding": "3px 0"},
                children=[
                    html.Span(f"{entry.get('item', '')}: {entry.get('detail', '')}", className="md3-hint"),
                    html.Span(glyph + st, className=cls),
                ],
            )
        )
    kw: Dict[str, Any] = {"className": "md3-stack"}
    if comp_id:
        kw["id"] = comp_id
    return html.Div(children=rows, **kw)


def render_run_status_table(
    rows: Sequence[Mapping[str, Any]],
    *,
    table_id: Optional[str] = None,
    resubmit_btn_id: Optional[str] = None,
    html: Any = None,
    dash_table: Any = None,
) -> Any:
    """Render Stage 3 Run status table (Stage/Leg x Reps, ns/day, failures, resubmit action)."""
    if html is None:
        from .. import get_dash_modules

        mods = get_dash_modules()
        html = mods["html"]
    if dash_table is None:
        try:
            from dash import dash_table as _dash_table

            dash_table = _dash_table
        except Exception:
            dash_table = None

    table_rows = [
        {
            "stage": str(r.get("stage") or ""),
            "reps": str(r.get("reps") or "0/0"),
            "status": str(r.get("status") or "Missing"),
            "ns_per_day": (f"{float(r['ns_per_day']):.1f}" if r.get("ns_per_day") is not None else "—"),
            "failures": str(r.get("failures") or "—"),
        }
        for r in (rows or [])
    ]
    cols = [
        {"name": "Stage / Leg", "id": "stage"},
        {"name": "Reps (Done/Total)", "id": "reps"},
        {"name": "State", "id": "status"},
        {"name": "ns/day", "id": "ns_per_day"},
        {"name": "Failure Notes", "id": "failures"},
    ]
    tbl_kw: Dict[str, Any] = {
        "data": table_rows,
        "columns": cols,
        "style_as_list_view": True,
        "style_table": {"overflowX": "auto", "width": "100%"},
        "style_cell": {"padding": "6px 10px", "textAlign": "left", "fontSize": "12px"},
        "style_header": {"fontWeight": "600"},
    }
    if table_id:
        tbl_kw["id"] = table_id

    n_fail = sum(1 for r in (rows or []) if str(r.get("status") or "").lower() in ("failed", "partial"))
    children: List[Any] = [
        html.Div(
            style={"display": "flex", "justifyContent": "space-between", "alignItems": "center", "gap": "8px"},
            children=[
                html.Span(
                    f"Run progress across {len(table_rows)} leg(s)/stage(s) ({n_fail} needing attention).",
                    className="md3-hint",
                ),
            ]
            + (
                [
                    html.Button(
                        "Stage Resubmit for Failed/Incomplete",
                        id=resubmit_btn_id,
                        n_clicks=0,
                        className="md3-btn-outline",
                    )
                ]
                if resubmit_btn_id
                else []
            ),
        ),
    ]
    if dash_table is not None:
        tbl_node = dash_table.DataTable(**tbl_kw)
    else:
        hdr = html.Tr([html.Th(c["name"]) for c in cols])
        body_trs = [html.Tr([html.Td(r[c["id"]]) for c in cols]) for r in table_rows]
        tbl_node = html.Table(
            [html.Thead(hdr), html.Tbody(body_trs)],
            className="md3-cycle-table",
            **({"id": table_id} if table_id else {}),
        )
    children.append(tbl_node)
    return html.Div(className="md3-stack", children=children)


__all__ = [
    "GRADE_COLORS",
    "build_buried_water_figure",
    "build_eq_windowed_convergence_figure",
    "build_neq_switching_work_figure",
    "build_sampling_figure",
    "evaluate_prepare_checklist",
    "render_buried_water_view",
    "render_prepare_checklist",
    "render_run_status_table",
    "render_sampling_view",
]
