"""Edge deep-dive Plotly figure builders and Dash drawer for QligFEP."""

import math
from typing import Any, Dict, List, Optional

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy.stats import gaussian_kde

from .. import get_dash_modules
from ..services.qligfep_service import preview_restraint_mapping_3d
from .graph_view import (
    PUBLICATION_PALETTE,
    QFEP_FONT_FAMILY,
    QFEP_GRAPH_CONFIG,
    apply_md3_figure_theme,
    format_signed_kcal,
    get_md3_plot_tokens,
)
from .mol_viewer import build_mol_viewer_component

STATUS_SYMBOLS = {
    "SUCCESS": "circle",
    "CRASHED": "x",
    "FAILED": "x",
    "TIMEOUT": "triangle-up",
    "OOM": "diamond",
    "CANCELLED": "square",
    "MPI_LAUNCH_FAILED": "star",
    "MISSING": "circle-open",
    "UNKNOWN": "circle-open",
}

# Chart colours live only in these palette dicts (MD³ publication palette slots).
FORWARD_COLOR = PUBLICATION_PALETTE[2]
REVERSE_COLOR = PUBLICATION_PALETTE[4]
HYSTERESIS_COLOR = PUBLICATION_PALETTE[3]
WINDOW_BAR_COLOR = PUBLICATION_PALETTE[1]
OVERLAP_COLOR = PUBLICATION_PALETTE[1]
OUTLINE_COLOR = PUBLICATION_PALETTE[0]
NEUTRAL_COLOR = PUBLICATION_PALETTE[7]

STATUS_COLORS = {
    "SUCCESS": PUBLICATION_PALETTE[2],
    "CRASHED": PUBLICATION_PALETTE[3],
    "FAILED": PUBLICATION_PALETTE[3],
    "TIMEOUT": PUBLICATION_PALETTE[4],
    "OOM": PUBLICATION_PALETTE[3],
    "CANCELLED": PUBLICATION_PALETTE[5],
    "MPI_LAUNCH_FAILED": PUBLICATION_PALETTE[3],
    "MISSING": PUBLICATION_PALETTE[7],
    "UNKNOWN": PUBLICATION_PALETTE[7],
}

ENERGY_TERM_COLORS = {
    "EQel": PUBLICATION_PALETTE[1],
    "EQvdW": PUBLICATION_PALETTE[2],
    "EQbond": PUBLICATION_PALETTE[4],
    "Eqrstr": PUBLICATION_PALETTE[5],
}

# Status pills: glyph + word, never colour alone.
STATUS_PILLS = {
    "GOOD": ("is-good", "\u25cf Good"),
    "FAIR": ("is-fair", "\u25b2 Fair"),
    "BAD": ("is-bad", "\u2715 Bad"),
    "MISSING": ("is-missing", "\u25cb Missing"),
}

LAMBDA_AXIS_TITLE = "\u03bb (state 1)"
DG_AXIS_TITLE = "\u0394G (kcal/mol)"


def _rgba(hex_color: str, alpha: float) -> str:
    """``#RRGGBB`` palette colour → ``rgba(r, g, b, a)`` tint."""
    h = hex_color.lstrip("#")
    return "rgba({0}, {1}, {2}, {3})".format(int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16), alpha)


def _legend_outside_right(tok: Dict[str, str]) -> Dict[str, Any]:
    """Vertical legend outside the plot area on the right (never overlaps data)."""
    return {
        "orientation": "v",
        "x": 1.02,
        "xanchor": "left",
        "y": 1.0,
        "yanchor": "top",
        "bgcolor": "rgba(0,0,0,0)",
        "font": {"family": QFEP_FONT_FAMILY, "size": 12, "color": tok["body"]},
    }


def _add_leg_profile_traces(
    fig: go.Figure,
    leg_data: Dict[str, Any],
    *,
    col: int,
    row: int,
    show_replicates: bool,
    theme: str,
    show_legend: bool,
) -> None:
    """Populate one subplot panel with forward/reverse/BAR ΔG(λ) mean ± SD & hysteresis fill."""
    tok = get_md3_plot_tokens(theme)
    profiles = leg_data.get("profiles")
    rep_profiles = leg_data.get("rep_profiles") or []

    if not profiles:
        fig.add_annotation(
            x=0.5,
            y=0.0,
            text="No Part 1/6 profile available",
            showarrow=False,
            row=row,
            col=col,
            font={"color": tok["in_plot_text"]},
        )
        return

    lam = profiles["lambda_val"]
    fwd_mean = profiles["fwd_dG_mean"]
    rev_mean = profiles["rev_dG_mean"]
    bar_mean = profiles["bar_dG_mean"]
    fwd_sd = profiles.get("fwd_dG_std") or [0.0] * len(lam)
    rev_sd = profiles.get("rev_dG_std") or [0.0] * len(lam)

    if show_replicates:
        for idx, rp in enumerate(rep_profiles):
            fig.add_trace(
                go.Scatter(
                    x=rp["lambda_val"],
                    y=rp["fwd_dG"],
                    mode="lines",
                    line={"color": _rgba(FORWARD_COLOR, 0.25), "width": 1},
                    name="Fwd rep" if (show_legend and idx == 0) else None,
                    showlegend=False,
                    hoverinfo="skip",
                ),
                row=row,
                col=col,
            )
            fig.add_trace(
                go.Scatter(
                    x=rp["lambda_val"],
                    y=rp["rev_dG"],
                    mode="lines",
                    line={"color": _rgba(REVERSE_COLOR, 0.25), "width": 1, "dash": "dash"},
                    showlegend=False,
                    hoverinfo="skip",
                ),
                row=row,
                col=col,
            )

    # Shaded hysteresis gap between Forward mean and Reverse mean
    valid_idx = [
        i for i in range(len(lam)) if fwd_mean[i] is not None and rev_mean[i] is not None
    ]
    if valid_idx:
        x_poly = [lam[i] for i in valid_idx] + [lam[i] for i in reversed(valid_idx)]
        y_poly = [fwd_mean[i] for i in valid_idx] + [rev_mean[i] for i in reversed(valid_idx)]
        fig.add_trace(
            go.Scatter(
                x=x_poly,
                y=y_poly,
                fill="toself",
                fillcolor=_rgba(HYSTERESIS_COLOR, 0.14),
                line={"width": 0},
                name="Hysteresis gap |ΔG_f − ΔG_r|" if show_legend else None,
                showlegend=show_legend,
                hoverinfo="skip",
            ),
            row=row,
            col=col,
        )

    # ±SD envelope around Forward mean
    if valid_idx:
        upper = [fwd_mean[i] + (fwd_sd[i] or 0.0) for i in valid_idx]
        lower = [fwd_mean[i] - (fwd_sd[i] or 0.0) for i in valid_idx]
        fig.add_trace(
            go.Scatter(
                x=[lam[i] for i in valid_idx] + [lam[i] for i in reversed(valid_idx)],
                y=upper + list(reversed(lower)),
                fill="toself",
                fillcolor=_rgba(FORWARD_COLOR, 0.14),
                line={"width": 0},
                name="Mean ± SD" if show_legend else None,
                showlegend=show_legend,
                hoverinfo="skip",
            ),
            row=row,
            col=col,
        )

    fig.add_trace(
        go.Scatter(
            x=lam,
            y=fwd_mean,
            mode="lines+markers",
            line={"color": FORWARD_COLOR, "width": 2.5},
            marker={"size": 5, "symbol": "triangle-up"},
            name="Forward Σ dG_f" if show_legend else None,
            showlegend=show_legend,
        ),
        row=row,
        col=col,
    )
    fig.add_trace(
        go.Scatter(
            x=lam,
            y=rev_mean,
            mode="lines+markers",
            line={"color": REVERSE_COLOR, "width": 2.5, "dash": "dash"},
            marker={"size": 5, "symbol": "triangle-down"},
            name="Reverse Σ dG_r (aligned)" if show_legend else None,
            showlegend=show_legend,
        ),
        row=row,
        col=col,
    )
    if any(v is not None for v in bar_mean):
        fig.add_trace(
            go.Scatter(
                x=lam,
                y=bar_mean,
                mode="lines",
                line={"color": tok["primary"], "width": 2.0, "dash": "dot"},
                name="BAR Σ dG" if show_legend else None,
                showlegend=show_legend,
            ),
            row=row,
            col=col,
        )


def build_side_by_side_profiles_figure(
    edge_bundle: Dict[str, Any],
    *,
    show_replicates: bool = True,
    theme: str = "light",
) -> go.Figure:
    """Create side-by-side Water & Protein forward vs reverse ``ΔG(λ)`` profiles."""
    edge_id = edge_bundle.get("edge_id", "Edge")
    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=(
            "1.water: Forward vs Reverse ΔG(λ)",
            "2.protein: Forward vs Reverse ΔG(λ)",
        ),
        horizontal_spacing=0.10,
    )
    _add_leg_profile_traces(
        fig,
        edge_bundle.get("1.water", {}),
        col=1,
        row=1,
        show_replicates=show_replicates,
        theme=theme,
        show_legend=True,
    )
    _add_leg_profile_traces(
        fig,
        edge_bundle.get("2.protein", {}),
        col=2,
        row=1,
        show_replicates=show_replicates,
        theme=theme,
        show_legend=False,
    )

    apply_md3_figure_theme(fig, theme=theme)
    fig.update_layout(
        title="{0} — Cumulative Forward / Reverse ΔG(λ)".format(edge_id),
        height=390,
        legend=_legend_outside_right(get_md3_plot_tokens(theme)),
        margin={"l": 64, "r": 24, "t": 72, "b": 56},
    )
    fig.update_xaxes(title_text=LAMBDA_AXIS_TITLE, autorange="reversed")
    fig.update_yaxes(title_text=DG_AXIS_TITLE)
    return fig


def build_window_energy_breakdown_figure(
    edge_bundle: Dict[str, Any],
    *,
    leg: str = "2.protein",
    theme: str = "light",
) -> go.Figure:
    """Plot per-window ``δΔG(λ_i)`` and ``qfep.out`` Part 0 energy terms."""
    leg_data = edge_bundle.get(leg, {})
    profiles = leg_data.get("profiles")
    part0_rows = leg_data.get("energy_terms") or []
    tok = get_md3_plot_tokens(theme)

    fig = make_subplots(
        rows=2,
        cols=1,
        subplot_titles=(
            "{0}: Per-Window δΔG(λ_i)".format(leg),
            "{0}: Part 0 Energy Components (E_el, E_vdW, E_bond, E_restr)".format(leg),
        ),
        vertical_spacing=0.16,
    )

    if profiles and profiles.get("window_dG"):
        fig.add_trace(
            go.Bar(
                x=[round(x, 3) for x in profiles["lambda_val"]],
                y=profiles["window_dG"],
                marker_color=WINDOW_BAR_COLOR,
                name="δΔG(λ_i)",
            ),
            row=1,
            col=1,
        )
    else:
        fig.add_annotation(
            x=0.5, y=0.0, text="No per-window ΔG data", showarrow=False, row=1, col=1, font={"color": tok["in_plot_text"]}
        )

    if part0_rows:
        x_lam = [r.get("lambda_val") for r in part0_rows]
        term_specs = [
            ("EQel", "E_el", ENERGY_TERM_COLORS["EQel"], "solid"),
            ("EQvdW", "E_vdW", ENERGY_TERM_COLORS["EQvdW"], "solid"),
            ("EQbond", "E_bonded", ENERGY_TERM_COLORS["EQbond"], "dash"),
            ("Eqrstr", "E_restr", ENERGY_TERM_COLORS["Eqrstr"], "dot"),
        ]
        for key, label, color, dash in term_specs:
            y_vals = [r.get(key) for r in part0_rows]
            if any(v is not None and math.isfinite(float(v)) for v in y_vals):
                fig.add_trace(
                    go.Scatter(
                        x=x_lam,
                        y=y_vals,
                        mode="lines+markers",
                        name=label,
                        line={"color": color, "width": 2, "dash": dash},
                        marker={"size": 5},
                    ),
                    row=2,
                    col=1,
                )
    else:
        fig.add_annotation(
            x=0.5, y=0.0, text="No Part 0 energy table", showarrow=False, row=2, col=1, font={"color": tok["in_plot_text"]}
        )

    apply_md3_figure_theme(fig, theme=theme)
    fig.update_layout(
        height=470,
        title="{0} — Window & Energy Term Diagnostics".format(edge_bundle.get("edge_id", "Edge")),
        legend=_legend_outside_right(tok),
        margin={"l": 64, "r": 24, "t": 72, "b": 56},
    )
    fig.update_xaxes(title_text=LAMBDA_AXIS_TITLE, row=2, col=1, autorange="reversed")
    fig.update_xaxes(title_text=LAMBDA_AXIS_TITLE, autorange="reversed", row=1, col=1)
    fig.update_yaxes(title_text="δΔG (kcal/mol)", row=1, col=1)
    fig.update_yaxes(title_text="⟨E⟩ (kcal/mol)", row=2, col=1)
    return fig


def build_replicate_strip_figure(
    edge_bundle: Dict[str, Any],
    *,
    theme: str = "light",
) -> go.Figure:
    """Plot per-replicate values across estimators (BAR, OS, Fwd, Rev, Zwanzig) + SlurmRunInfo."""
    fig = go.Figure()
    estimators = [("dGbar", "BAR"), ("dGos", "OS"), ("dGf", "Fwd"), ("dGr", "Rev (−)"), ("dG", "Zwanzig")]
    legend_statuses = set()

    for leg_name, x_offset in (("1.water", -0.15), ("2.protein", +0.15)):
        leg_data = edge_bundle.get(leg_name, {})
        for rep in leg_data.get("replicates", []):
            status = str(rep.get("status") or "UNKNOWN")
            color = STATUS_COLORS.get(status, NEUTRAL_COLOR)
            symbol = STATUS_SYMBOLS.get(status, "circle")
            show_leg = status not in legend_statuses
            legend_statuses.add(status)

            xs = []
            ys = []
            hovers = []
            for idx, (m_key, m_label) in enumerate(estimators):
                val = rep.get(m_key)
                if val is None or not math.isfinite(float(val)):
                    continue
                xs.append(idx + x_offset)
                ys.append(-float(val) if m_key == "dGr" else float(val))
                hovers.append(
                    "{0} · Replicate {1} ({2}) · {3} {4} kcal/mol · Runtime {5} · Seed {6}".format(
                        leg_name,
                        rep.get("replicate"),
                        status,
                        m_label,
                        format_signed_kcal(float(val)),
                        rep.get("runtime") or "—",
                        rep.get("seed") or "—",
                    )
                )

            if xs:
                fig.add_trace(
                    go.Scatter(
                        x=xs,
                        y=ys,
                        mode="markers",
                        name=status if show_leg else None,
                        showlegend=show_leg,
                        marker={
                            "color": color,
                            "symbol": symbol,
                            "size": 10 if leg_name == "2.protein" else 8,
                            "line": {"width": 1.2, "color": OUTLINE_COLOR if leg_name == "2.protein" else color},
                        },
                        hovertext=hovers,
                        hoverinfo="text",
                    )
                )

    apply_md3_figure_theme(fig, theme=theme)
    fig.update_layout(
        title="{0} — Replicate Estimator & SLURM Strip Plot".format(edge_bundle.get("edge_id", "Edge")),
        xaxis={
            "tickvals": list(range(len(estimators))),
            "ticktext": [lbl for _, lbl in estimators],
            "title": {"text": "Estimator (left: 1.water, right: 2.protein)"},
        },
        yaxis={"title": {"text": "\u0394G leg (kcal/mol)"}},
        height=360,
        legend=_legend_outside_right(get_md3_plot_tokens(theme)),
        margin={"l": 64, "r": 24, "t": 56, "b": 56},
    )
    return fig


def build_neq_work_kde_figure(
    edge_bundle: Dict[str, Any],
    *,
    leg: str = "2.protein",
    theme: str = "light",
) -> go.Figure:
    """Plot NEQ switching work distributions ``P_f(W)`` vs ``P_r(−W)`` with KDE overlap."""
    leg_data = edge_bundle.get(leg, {})
    neq = leg_data.get("neq_works") or {}
    fwd = np.asarray(neq.get("forward") or [], dtype=float)
    rev_neg = -np.asarray(neq.get("reverse") or [], dtype=float)
    tok = get_md3_plot_tokens(theme)

    fig = go.Figure()
    if fwd.size == 0 and rev_neg.size == 0:
        fig.add_annotation(
            x=0.5,
            y=0.5,
            xref="paper",
            yref="paper",
            text="No NEQ switching work logs (neq_1_*.log / neq_0_*.log) in " + leg,
            showarrow=False,
            font={"color": tok["in_plot_text"]},
        )
        apply_md3_figure_theme(fig, theme=theme)
        fig.update_layout(height=340, title="NEQ Switching Work Overlap (" + leg + ")")
        return fig

    if fwd.size > 0:
        fig.add_trace(
            go.Histogram(
                x=fwd,
                histnorm="probability density",
                name="Forward W (1→0)",
                marker_color=FORWARD_COLOR,
                opacity=0.45,
                nbinsx=25,
            )
        )
    if rev_neg.size > 0:
        fig.add_trace(
            go.Histogram(
                x=rev_neg,
                histnorm="probability density",
                name="Reverse −W (0→1)",
                marker_color=REVERSE_COLOR,
                opacity=0.45,
                nbinsx=25,
            )
        )

    combined = np.concatenate([a for a in (fwd, rev_neg) if a.size > 0])
    x_grid = np.linspace(float(combined.min()) - 2.0, float(combined.max()) + 2.0, 200)
    y_kde_f = None
    y_kde_r = None
    if fwd.size >= 3 and np.std(fwd) > 1e-8:
        y_kde_f = gaussian_kde(fwd)(x_grid)
        fig.add_trace(
            go.Scatter(
                x=x_grid, y=y_kde_f, mode="lines", line={"color": FORWARD_COLOR, "width": 2.5}, name="KDE P_f(W)"
            )
        )
    if rev_neg.size >= 3 and np.std(rev_neg) > 1e-8:
        y_kde_r = gaussian_kde(rev_neg)(x_grid)
        fig.add_trace(
            go.Scatter(
                x=x_grid,
                y=y_kde_r,
                mode="lines",
                line={"color": REVERSE_COLOR, "width": 2.5, "dash": "dash"},
                name="KDE P_r(−W)",
            )
        )
    if y_kde_f is not None and y_kde_r is not None:
        overlap = np.minimum(y_kde_f, y_kde_r)
        fig.add_trace(
            go.Scatter(
                x=x_grid,
                y=overlap,
                fill="tozeroy",
                fillcolor=_rgba(OVERLAP_COLOR, 0.22),
                line={"width": 0},
                name="Work overlap",
            )
        )

    apply_md3_figure_theme(fig, theme=theme)
    fig.update_layout(
        title="{0} ({1}) — NEQ Switching Work Distributions".format(
            edge_bundle.get("edge_id", "Edge"), leg
        ),
        barmode="overlay",
        xaxis_title="Work W / −W (kcal/mol)",
        yaxis_title="Probability density",
        height=350,
        legend=_legend_outside_right(tok),
        margin={"l": 64, "r": 24, "t": 56, "b": 56},
    )
    return fig


def build_edge_3d_payload(
    edge_bundle: Dict[str, Any],
    nodes_lookup: Dict[str, Dict[str, Any]],
    *,
    receptor_path: Optional[str] = None,
    theme: str = "light",
) -> Dict[str, Any]:
    """Build 3D ligand pair + restraint mapping scene spec for the inspected edge."""
    src = edge_bundle.get("from", "")
    dst = edge_bundle.get("to", "")
    n1 = nodes_lookup.get(src, {"name": src})
    n2 = nodes_lookup.get(dst, {"name": dst})
    return preview_restraint_mapping_3d(
        {"name": src, "smiles": n1.get("smiles")},
        {"name": dst, "smiles": n2.get("smiles")},
        receptor_path=receptor_path,
        theme=theme,
    )


def leg_replicate_grade(leg_data: Optional[Dict[str, Any]]) -> str:
    """Replicate-completion tier of one leg: all succeeded → GOOD, some → FAIR, none → BAD, no runs → MISSING."""
    reps = (leg_data or {}).get("replicates") or []
    if not reps:
        return "MISSING"
    n_ok = sum(1 for r in reps if str(r.get("status") or "").upper() == "SUCCESS")
    if n_ok == len(reps):
        return "GOOD"
    if n_ok > 0:
        return "FAIR"
    return "BAD"


def build_status_pill(grade: Any, *, html: Any = None) -> Any:
    """``html.Span(className="md3-status-pill is-good")`` carrying glyph + word (● Good / ▲ Fair / ✕ Bad / ○ Missing)."""
    if html is None:
        html = get_dash_modules()["html"]
    key = str(grade or "MISSING").upper()
    cls, text = STATUS_PILLS.get(key, STATUS_PILLS["MISSING"])
    return html.Span(text, className="md3-status-pill " + cls)


def _export_button(graph_id: str, *, html: Any) -> Any:
    return html.Button(
        "Export Figure",
        id={"type": "md3-export-fig-open", "index": graph_id},
        className="md3-ghost-btn",
        title="Export figure as SVG, PDF or PNG",
        n_clicks=0,
        **{"aria-label": "Export figure"}
    )


def _plot_section(title: str, graph_id: str, fig: go.Figure, *, html: Any, dcc: Any) -> Any:
    """One ``.md3-card-section``: bold heading + ghost Export Figure button, then the plot (title lives in HTML)."""
    fig.update_layout(title={"text": ""})
    return html.Div(
        className="md3-card-section md3-plot-section",
        children=[
            html.Div(
                className="md3-section-header",
                children=[
                    html.H4(title, className="md3-section-title md3-greek"),
                    _export_button(graph_id, html=html),
                ],
            ),
            dcc.Graph(id=graph_id, figure=fig, config=dict(QFEP_GRAPH_CONFIG)),
        ],
    )


def _edge_summary_section(edge_bundle: Dict[str, Any], *, html: Any) -> Any:
    """Header group: edge label, overall grade (if known), per-leg replicate pills and ΔΔG exp readout."""
    src = edge_bundle.get("from")
    dst = edge_bundle.get("to")
    label = "{0} \u2192 {1}".format(src, dst) if src and dst else str(edge_bundle.get("edge_id", "Edge"))
    items = []  # type: List[Any]
    if edge_bundle.get("grade"):
        items.append(
            html.Div(
                className="md3-summary-item",
                children=[html.Span("Edge", className="md3-caption"), build_status_pill(edge_bundle.get("grade"), html=html)],
            )
        )
    for leg in ("1.water", "2.protein"):
        leg_data = edge_bundle.get(leg) or {}
        reps = leg_data.get("replicates") or []
        n_ok = sum(1 for r in reps if str(r.get("status") or "").upper() == "SUCCESS")
        items.append(
            html.Div(
                className="md3-summary-item",
                children=[
                    html.Span(leg, className="md3-caption"),
                    build_status_pill(leg_replicate_grade(leg_data), html=html),
                    html.Span("{0}/{1}".format(n_ok, len(reps)), className="md3-num"),
                    html.Span(" replicates", className="md3-caption"),
                ],
            )
        )
    ddg_exp = edge_bundle.get("ddg_exp")
    if ddg_exp is not None:
        items.append(
            html.Div(
                className="md3-summary-item",
                children=[
                    html.Span("\u0394\u0394G exp", className="md3-caption md3-greek"),
                    html.Span(format_signed_kcal(ddg_exp), className="md3-num"),
                    html.Span(" kcal/mol", className="md3-caption"),
                ],
            )
        )
    return html.Div(
        className="md3-card-section md3-edge-summary",
        children=[
            html.H4(label, className="md3-section-title"),
            html.Div(className="md3-summary-row", children=items),
        ],
    )


def _buried_water_qc_section(
    buried_water_qc: Optional[Dict[str, Any]],
    *,
    html: Any,
) -> Any:
    """Render a flat ``.md3-card-section`` for WP-13 Buried-Water QC."""
    qc = buried_water_qc or {}
    summary = qc.get("summary") or {}
    reps = list(qc.get("replicates") or [])
    if not qc.get("available"):
        note = str(qc.get("note") or "No kept md_*.dcd trajectories or buried_water CSV found for this edge.")
        return html.Div(
            className="md3-card-section",
            id="qlig-buried-water-qc-section",
            children=[
                html.Div(
                    className="md3-section-header",
                    children=[html.H4("Buried-Water QC", className="md3-section-title")],
                ),
                html.P(note, className="md3-caption"),
            ],
        )

    mean_w = summary.get("mean_waters")
    max_w = summary.get("max_waters")
    exch = summary.get("total_exchange_events")
    chips = html.Div(
        className="md3-summary-row",
        children=[
            html.Div(
                className="md3-summary-item",
                children=[
                    html.Span("Mean Waters ", className="md3-caption"),
                    html.Span(f"{float(mean_w):.2f}" if mean_w is not None else "\u2014", className="md3-num"),
                ],
            ),
            html.Div(
                className="md3-summary-item",
                children=[
                    html.Span("Max Waters ", className="md3-caption"),
                    html.Span(f"{float(max_w):.1f}" if max_w is not None else "\u2014", className="md3-num"),
                ],
            ),
            html.Div(
                className="md3-summary-item",
                children=[
                    html.Span("Exchange Events ", className="md3-caption"),
                    html.Span(str(exch if exch is not None else "\u2014"), className="md3-num"),
                ],
            ),
        ],
    )
    rows_html = [
        html.Tr(
            [
                html.Td(str(r.get("leg", ""))),
                html.Td(str(r.get("replicate", "")), className="md3-num"),
                html.Td(f"{float(r['mean_waters']):.2f}" if r.get("mean_waters") not in (None, "") else "\u2014", className="md3-num"),
                html.Td(str(r.get("total_exchange_events", "\u2014")), className="md3-num"),
            ]
        )
        for r in reps[:12]
    ]
    table = html.Table(
        className="md3-report-table",
        children=[
            html.Thead(
                html.Tr([html.Th("Leg"), html.Th("Rep"), html.Th("Mean Waters"), html.Th("Exchanges")])
            ),
            html.Tbody(rows_html),
        ],
    )
    return html.Div(
        className="md3-card-section",
        id="qlig-buried-water-qc-section",
        children=[
            html.Div(
                className="md3-section-header",
                children=[html.H4("Buried-Water QC", className="md3-section-title")],
            ),
            html.P(str(qc.get("note") or ""), className="md3-caption"),
            chips,
            table,
        ],
    )


def build_edge_drawer_component(
    edge_bundle: Optional[Dict[str, Any]] = None,
    nodes_lookup: Optional[Dict[str, Dict[str, Any]]] = None,
    *,
    show_replicates: bool = True,
    theme: str = "light",
    drawer_id: str = "qlig-edge-drawer",
    buried_water_qc: Optional[Dict[str, Any]] = None,
    project_root: Optional[str] = None,
) -> Any:
    """Build Dash Edge Deep-Dive drawer: exactly one ``.md3-card`` root with flat ``.md3-card-section`` groups."""
    dash_mods = get_dash_modules()
    dcc = dash_mods["dcc"]
    html = dash_mods["html"]

    if not edge_bundle:
        return html.Div(
            id=drawer_id,
            className="md3-card",
            children=[
                html.Div(
                    className="md3-eyebrow",
                    children=[html.Span(className="md3-eyebrow-rule"), html.Span("Edge Deep-Dive")],
                ),
                html.P(
                    "Select an edge on the perturbation map, a point in a correlation plot or a row in the triage table.",
                    className="md3-caption",
                ),
            ],
        )

    fig_profiles = build_side_by_side_profiles_figure(
        edge_bundle, show_replicates=show_replicates, theme=theme
    )
    fig_energy = build_window_energy_breakdown_figure(edge_bundle, leg="2.protein", theme=theme)
    fig_strip = build_replicate_strip_figure(edge_bundle, theme=theme)
    children = [
        html.Div(
            className="md3-eyebrow",
            children=[
                html.Span(className="md3-eyebrow-rule"),
                html.Span("Edge Deep-Dive \u00b7 " + str(edge_bundle.get("edge_id"))),
            ],
        ),
        _edge_summary_section(edge_bundle, html=html),
        _plot_section(
            "Cumulative Forward / Reverse \u0394G(\u03bb)", drawer_id + "-profiles", fig_profiles, html=html, dcc=dcc
        ),
        _plot_section("Window & Energy Term Diagnostics", drawer_id + "-energy", fig_energy, html=html, dcc=dcc),
        _plot_section("Replicate Estimators & SLURM Status", drawer_id + "-strip", fig_strip, html=html, dcc=dcc),
    ]

    if edge_bundle.get("protocol") == "neq":
        fig_neq = build_neq_work_kde_figure(edge_bundle, leg="2.protein", theme=theme)
        children.append(
            _plot_section("NEQ Switching Work Distributions", drawer_id + "-neq-kde", fig_neq, html=html, dcc=dcc)
        )

    bw_qc = buried_water_qc
    if bw_qc is None and project_root:
        from ..services.qligfep_service import compute_edge_buried_water_qc

        bw_qc = compute_edge_buried_water_qc(project_root, edge_bundle)
    if bw_qc is not None:
        children.append(_buried_water_qc_section(bw_qc, html=html))

    if nodes_lookup is not None:
        scene = build_edge_3d_payload(edge_bundle, nodes_lookup, theme=theme)
        children.append(
            html.Div(
                className="md3-card-section md3-plot-section",
                children=[
                    html.Div(
                        className="md3-section-header",
                        children=[html.H4("Ligand Pair & Restraint Mapping", className="md3-section-title")],
                    ),
                    build_mol_viewer_component(
                        scene["viewer_spec"],
                        theme=theme,
                        component_id=drawer_id + "-3d",
                        height="280px",
                    ),
                ],
            )
        )

    return html.Div(id=drawer_id, className="md3-card", children=children)
