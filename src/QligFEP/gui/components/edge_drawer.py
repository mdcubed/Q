"""Edge deep-dive Plotly figure builders and Dash drawer for QligFEP."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any, Dict, List, Optional

import numpy as np
from scipy.stats import gaussian_kde

if TYPE_CHECKING:
    import plotly.graph_objects as go


def _import_plotly():
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    return go, make_subplots

from .. import get_dash_modules
from ..services.qligfep_service import preview_restraint_mapping_3d
from .hints import with_hint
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
    go, _ = _import_plotly()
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
                name="Hysteresis" if show_legend else None,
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
                name="\u00b1SD" if show_legend else None,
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
            name="Forward" if show_legend else None,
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
            name="Reverse" if show_legend else None,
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
                name="BAR" if show_legend else None,
                showlegend=show_legend,
            ),
            row=row,
            col=col,
        )


def _legend_above(tok: Dict[str, str], y: float = 1.12) -> Dict[str, Any]:
    """Horizontal legend above the plot area for narrow 520 px drawer containers."""
    return {
        "orientation": "h",
        "x": 0.0,
        "xanchor": "left",
        "y": float(y),
        "yanchor": "bottom",
        "bgcolor": "rgba(0,0,0,0)",
        "font": {"family": QFEP_FONT_FAMILY, "size": 12, "color": tok["body"]},
    }


def build_side_by_side_profiles_figure(
    edge_bundle: Dict[str, Any],
    *,
    show_replicates: bool = True,
    theme: str = "light",
    compact: bool = False,
    show_title: bool = True,
) -> go.Figure:
    """Create side-by-side Water & Protein forward vs reverse ``ΔG(λ)`` profiles."""
    _, make_subplots = _import_plotly()
    edge_id = edge_bundle.get("edge_id", "Edge")
    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=(
            "1.water \u0394G(\u03bb)",
            "2.protein \u0394G(\u03bb)",
        ),
        horizontal_spacing=0.16 if compact else 0.14,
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

    tok = get_md3_plot_tokens(theme)
    apply_md3_figure_theme(fig, theme=theme)
    layout_kwargs = {
        "height": 370 if compact else 390,
        "legend": _legend_above(tok, y=1.14) if compact else _legend_outside_right(tok),
        "margin": {"l": 56, "r": 16, "t": 96, "b": 48} if compact else {"l": 64, "r": 24, "t": 72, "b": 56},
    }
    if show_title:
        layout_kwargs["title"] = "{0} — Cumulative Forward / Reverse ΔG(λ)".format(edge_id)
    fig.update_layout(**layout_kwargs)
    fig.update_xaxes(title_text=LAMBDA_AXIS_TITLE, autorange="reversed")
    fig.update_yaxes(title_text=DG_AXIS_TITLE, row=1, col=1)
    if not compact:
        fig.update_yaxes(title_text=DG_AXIS_TITLE, row=1, col=2)
    return fig


def build_window_energy_breakdown_figure(
    edge_bundle: Dict[str, Any],
    *,
    leg: str = "2.protein",
    theme: str = "light",
    show_title: bool = True,
) -> go.Figure:
    """Plot per-window ``δΔG(λ_i)`` and ``qfep.out`` Part 0 energy terms."""
    go, make_subplots = _import_plotly()
    leg_data = edge_bundle.get(leg, {})
    profiles = leg_data.get("profiles")
    part0_rows = leg_data.get("energy_terms") or []
    tok = get_md3_plot_tokens(theme)

    fig = make_subplots(
        rows=2,
        cols=1,
        subplot_titles=(
            "{0}: Per-Window \u03b4\u0394G(\u03bb_i)".format(leg),
            "{0}: Part 0 Energy Components".format(leg),
        ),
        vertical_spacing=0.22,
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
    win_layout = {
        "height": 470,
        "legend": _legend_outside_right(tok),
        "margin": {"l": 64, "r": 24, "t": 72, "b": 56},
    }
    if show_title:
        win_layout["title"] = "{0} — Window & Energy Term Diagnostics".format(edge_bundle.get("edge_id", "Edge"))
    fig.update_layout(**win_layout)
    fig.update_xaxes(title_text=LAMBDA_AXIS_TITLE, row=2, col=1, autorange="reversed")
    fig.update_xaxes(autorange="reversed", row=1, col=1)
    fig.update_yaxes(title_text="δΔG (kcal/mol)", row=1, col=1)
    fig.update_yaxes(title_text="⟨E⟩ (kcal/mol)", row=2, col=1)
    return fig


def build_replicate_strip_figure(
    edge_bundle: Dict[str, Any],
    *,
    theme: str = "light",
) -> go.Figure:
    """Plot per-replicate values across estimators (BAR, OS, Fwd, Rev, Zwanzig) + SlurmRunInfo."""
    go, _ = _import_plotly()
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
    from .convergence_plots import build_neq_switching_work_figure

    leg_data = edge_bundle.get(leg, {})
    neq = leg_data.get("neq_works") or {}
    fig = build_neq_switching_work_figure(
        neq.get("forward") or [],
        neq.get("reverse") or [],
        label=leg,
        empty_text="No NEQ switching work logs (neq_1_*.log / neq_0_*.log) in " + leg,
        fwd_name="Forward W (1→0)",
        rev_name="Reverse −W (0→1)",
        fwd_color=FORWARD_COLOR,
        rev_color=REVERSE_COLOR,
        shade_overlap=True,
        nbinsx=25,
        theme=theme,
        title="{0} ({1}) — NEQ Switching Work Distributions".format(
            edge_bundle.get("edge_id", "Edge"), leg
        ),
        height=350,
    )
    fig.update_layout(
        legend=_legend_outside_right(get_md3_plot_tokens(theme)),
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
    return with_hint(
        html.Button(
            "Export Figure",
            id={"type": "md3-export-fig-open", "index": graph_id},
            className="md3-ghost-btn",
            n_clicks=0,
            **{"aria-label": "Export figure"},
        ),
        "results.export_fig",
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


QLIG_DRAWER_TABS = [
    {"id": "convergence", "label": "Convergence"},
    {"id": "windows", "label": "Windows"},
    {"id": "replicates", "label": "Replicates"},
    {"id": "structure", "label": "Structure"},
    {"id": "sampling", "label": "Sampling"},
    {"id": "run", "label": "Run Status"},
]


def _add_neq_traces(
    fig: go.Figure,
    leg_data: Dict[str, Any],
    *,
    leg: str,
    row: int,
    col: int,
    tok: Dict[str, str],
    show_legend: bool,
) -> None:
    go, _ = _import_plotly()
    neq = leg_data.get("neq_works") or {}
    fwd = np.asarray(neq.get("forward") or [], dtype=float)
    rev_neg = -np.asarray(neq.get("reverse") or [], dtype=float)
    if fwd.size == 0 and rev_neg.size == 0:
        fig.add_annotation(
            x=0.5,
            y=0.5,
            xref="x domain" if row == 1 else "x2 domain",
            yref="y domain" if row == 1 else "y2 domain",
            text="No NEQ switching work logs in " + leg,
            showarrow=False,
            row=row,
            col=col,
            font={"color": tok["in_plot_text"]},
        )
        return
    if fwd.size > 0:
        fig.add_trace(
            go.Histogram(
                x=fwd,
                histnorm="probability density",
                name="Forward W (1→0)" if show_legend else None,
                showlegend=show_legend,
                marker_color=FORWARD_COLOR,
                opacity=0.45,
                nbinsx=22,
            ),
            row=row,
            col=col,
        )
    if rev_neg.size > 0:
        fig.add_trace(
            go.Histogram(
                x=rev_neg,
                histnorm="probability density",
                name="Reverse −W (0→1)" if show_legend else None,
                showlegend=show_legend,
                marker_color=REVERSE_COLOR,
                opacity=0.45,
                nbinsx=22,
            ),
            row=row,
            col=col,
        )
    combined = np.concatenate([a for a in (fwd, rev_neg) if a.size > 0])
    x_grid = np.linspace(float(combined.min()) - 2.0, float(combined.max()) + 2.0, 160)
    y_kde_f = None
    y_kde_r = None
    if fwd.size >= 3 and np.std(fwd) > 1e-8:
        y_kde_f = gaussian_kde(fwd)(x_grid)
        fig.add_trace(
            go.Scatter(
                x=x_grid,
                y=y_kde_f,
                mode="lines",
                line={"color": FORWARD_COLOR, "width": 2.2},
                name="KDE P_f(W)" if show_legend else None,
                showlegend=show_legend,
            ),
            row=row,
            col=col,
        )
    if rev_neg.size >= 3 and np.std(rev_neg) > 1e-8:
        y_kde_r = gaussian_kde(rev_neg)(x_grid)
        fig.add_trace(
            go.Scatter(
                x=x_grid,
                y=y_kde_r,
                mode="lines",
                line={"color": REVERSE_COLOR, "width": 2.2, "dash": "dash"},
                name="KDE P_r(−W)" if show_legend else None,
                showlegend=show_legend,
            ),
            row=row,
            col=col,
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
                name="Work overlap" if show_legend else None,
                showlegend=show_legend,
            ),
            row=row,
            col=col,
        )


def build_neq_work_pair_figure(
    edge_bundle: Dict[str, Any],
    *,
    theme: str = "light",
) -> go.Figure:
    """Stacked 1.water + 2.protein NEQ switching work distributions for the 520 px drawer."""
    _, make_subplots = _import_plotly()
    tok = get_md3_plot_tokens(theme)
    fig = make_subplots(
        rows=2,
        cols=1,
        subplot_titles=("1.water switching work", "2.protein switching work"),
        vertical_spacing=0.22,
    )
    _add_neq_traces(fig, edge_bundle.get("1.water") or {}, leg="1.water", row=1, col=1, tok=tok, show_legend=True)
    _add_neq_traces(fig, edge_bundle.get("2.protein") or {}, leg="2.protein", row=2, col=1, tok=tok, show_legend=False)
    apply_md3_figure_theme(fig, theme=theme)
    fig.update_layout(
        barmode="overlay",
        height=490,
        legend=_legend_above(tok, y=1.14),
        margin={"l": 56, "r": 16, "t": 96, "b": 48},
    )
    fig.update_xaxes(title_text="Work W / −W (kcal/mol)", row=2, col=1)
    fig.update_yaxes(title_text="Density", row=1, col=1)
    fig.update_yaxes(title_text="Density", row=2, col=1)
    return fig


def build_qlig_leg_status_row(edge_bundle: Dict[str, Any], *, html: Any = None) -> Any:
    """Compact leg status chips (``water ● 3/3``, ``protein ● 3/3``) with ``Leg status`` hover hint."""
    if html is None:
        html = get_dash_modules()["html"]
    chips = []  # type: List[Any]
    for leg in ("1.water", "2.protein"):
        leg_data = edge_bundle.get(leg) or {}
        reps = leg_data.get("replicates") or []
        n_ok = sum(1 for r in reps if str(r.get("status") or "").upper() == "SUCCESS")
        short_leg = leg.split(".", 1)[-1] if "." in leg else leg
        grade = leg_replicate_grade(leg_data)
        chips.append(
            with_hint(
                html.Div(
                    id=f"qlig-drawer-leg-{short_leg}",
                    className="md3-stat-readout",
                    children=[
                        html.Span(short_leg, className="md3-caption"),
                        build_status_pill(grade, html=html),
                        html.Span(f"{n_ok}/{len(reps)}", className="md3-caption md3-num"),
                    ],
                ),
                "drawer.leg_status",
            )
        )
    return html.Div(
        style={"display": "flex", "alignItems": "center", "gap": "12px", "flexWrap": "wrap", "marginBottom": "10px"},
        children=chips,
    )


def build_qlig_convergence_tab(edge_bundle: Dict[str, Any], *, theme: str = "light") -> List[Any]:
    """Lazy Convergence tab: Leg status badges + EQ ΔG(λ) or NEQ switching work distributions."""
    mods = get_dash_modules()
    dcc, html = mods["dcc"], mods["html"]
    leg_row = build_qlig_leg_status_row(edge_bundle, html=html)
    if edge_bundle.get("protocol") == "neq":
        fig = build_neq_work_pair_figure(edge_bundle, theme=theme)
        return [leg_row, dcc.Graph(id="qlig-drawer-work-graph", figure=fig, config=dict(QFEP_GRAPH_CONFIG))]
    fig = build_side_by_side_profiles_figure(
        edge_bundle,
        show_replicates=True,
        theme=theme,
        compact=True,
        show_title=False,
    )
    return [leg_row, dcc.Graph(id="qlig-drawer-profile-graph", figure=fig, config=dict(QFEP_GRAPH_CONFIG))]


def build_qlig_windows_tab(
    edge_bundle: Dict[str, Any],
    *,
    leg: str = "1.water",
    theme: str = "light",
) -> List[Any]:
    """Lazy Windows tab: per-window δΔG & energy terms (or 1-line empty state for NEQ)."""
    mods = get_dash_modules()
    dcc, html = mods["dcc"], mods["html"]
    if edge_bundle.get("protocol") == "neq":
        return [
            html.Div(
                "Per-window \u0394G(\u03bb) applies to Equilibrium runs (this edge uses NEQ switching).",
                className="md3-empty-state",
            )
        ]
    chosen_leg = leg if leg in ("1.water", "2.protein") else "1.water"
    fig = build_window_energy_breakdown_figure(edge_bundle, leg=chosen_leg, theme=theme, show_title=False)
    tok = get_md3_plot_tokens(theme)
    fig.update_layout(
        height=470,
        legend=_legend_above(tok, y=1.12),
        margin={"l": 56, "r": 16, "t": 64, "b": 48},
    )
    leg_picker = html.Div(
        style={"display": "flex", "alignItems": "center", "justifyContent": "space-between", "marginBottom": "8px"},
        children=[
            html.Span("Leg", className="md3-caption"),
            dcc.RadioItems(
                id="qlig-drawer-windows-leg",
                className="md3-segmented",
                options=[
                    {"label": "1.water", "value": "1.water"},
                    {"label": "2.protein", "value": "2.protein"},
                ],
                value=chosen_leg,
            ),
        ],
    )
    return [
        leg_picker,
        html.Div(
            id="qlig-drawer-windows-graph-wrap",
            children=[dcc.Graph(id="qlig-drawer-energy-graph", figure=fig, config=dict(QFEP_GRAPH_CONFIG))],
        ),
    ]


def build_qlig_replicates_tab(
    edge_bundle: Dict[str, Any],
    *,
    theme: str = "light",
    buried_water_qc: Optional[Dict[str, Any]] = None,
    project_root: Optional[str] = None,
) -> List[Any]:
    """Lazy Replicates tab: estimator/SLURM strip plot + compact per-replicate table."""
    mods = get_dash_modules()
    dcc, html = mods["dcc"], mods["html"]
    fig = build_replicate_strip_figure(edge_bundle, theme=theme)
    tok = get_md3_plot_tokens(theme)
    fig.update_layout(
        title={"text": ""},
        height=320,
        legend=_legend_above(tok, y=1.04),
        margin={"l": 56, "r": 16, "t": 64, "b": 48},
    )
    rep_rows = []  # type: List[Any]
    for leg_name in ("1.water", "2.protein"):
        for rep in (edge_bundle.get(leg_name) or {}).get("replicates") or []:
            dg_val = rep.get("dGbar")
            bar_sem = rep.get("bar_sem_kcal")
            if dg_val is not None and math.isfinite(float(dg_val)):
                dg_txt = format_signed_kcal(float(dg_val))
                if bar_sem is not None and math.isfinite(float(bar_sem)):
                    dg_txt = "{0} \u00b1 {1:.2f}".format(dg_txt, float(bar_sem))
            else:
                dg_txt = "\u2014"
            status_raw = str(rep.get("status") or "UNKNOWN").upper()
            grade = "GOOD" if status_raw == "SUCCESS" else ("MISSING" if status_raw in ("MISSING", "UNKNOWN") else "BAD")
            rep_rows.append(
                html.Tr(
                    [
                        html.Td(leg_name),
                        html.Td(str(rep.get("replicate", "")), className="md3-num"),
                        html.Td(build_status_pill(grade, html=html)),
                        html.Td(dg_txt, className="md3-num"),
                        html.Td(str(rep.get("runtime") or "\u2014"), className="md3-num"),
                        html.Td(str(rep.get("seed") or "\u2014"), className="md3-num"),
                    ]
                )
            )
    table = html.Table(
        className="md3-compact-table",
        children=[
            html.Thead(
                html.Tr(
                    [
                        html.Th("Leg"),
                        html.Th("Rep", className="md3-num"),
                        html.Th("Status"),
                        html.Th("\u0394G (kcal/mol)", className="md3-num"),
                        html.Th("Runtime", className="md3-num"),
                        html.Th("Seed", className="md3-num"),
                    ]
                )
            ),
            html.Tbody(rep_rows),
        ],
    )
    out: List[Any] = [
        dcc.Graph(id="qlig-drawer-rep-graph", figure=fig, config=dict(QFEP_GRAPH_CONFIG)),
        html.Div(className="md3-table-scroll", style={"marginTop": "10px"}, children=[table]),
    ]
    bw_qc = buried_water_qc
    if bw_qc is None and project_root:
        from ..services.qligfep_service import compute_edge_buried_water_qc

        bw_qc = compute_edge_buried_water_qc(project_root, edge_bundle)
    if bw_qc is not None:
        out.append(_buried_water_qc_section(bw_qc, html=html))
    return out


def build_qlig_structure_tab(
    edge_bundle: Dict[str, Any],
    nodes_lookup: Optional[Dict[str, Dict[str, Any]]],
    *,
    receptor_path: Optional[str] = None,
    theme: str = "light",
) -> List[Any]:
    """Lazy Structure tab: 2D ligand pair + Mol* 3D viewer (or 1-line WebGL fallback)."""
    mods = get_dash_modules()
    html = mods["html"]
    dash_molstar = mods.get("dash_molstar")
    lookup = nodes_lookup or {}
    src = str(edge_bundle.get("from") or "")
    dst = str(edge_bundle.get("to") or "")
    n1 = lookup.get(src, {})
    n2 = lookup.get(dst, {})

    pair_cards = []  # type: List[Any]
    for nid, nmeta in ((src, n1), (dst, n2)):
        uri = nmeta.get("depiction_uri")
        img = html.Img(src=uri, alt=nid, style={"height": "96px", "objectFit": "contain"}) if uri else html.Span(nid)
        pair_cards.append(
            html.Div(
                className="md3-intermediate-card",
                style={"flex": "1 1 0", "minWidth": "0"},
                children=[img, html.Strong(nid)],
            )
        )

    scene = build_edge_3d_payload(edge_bundle, lookup, receptor_path=receptor_path, theme=theme)
    n_restr = int(scene.get("n_restrained_atoms") or 0)
    caption = html.Div(
        f"MCS restraint mapping: {n_restr} atom pair(s)" if n_restr else "MCS restraint mapping",
        className="md3-caption",
        style={"marginBottom": "8px"},
    )

    if dash_molstar is not None and hasattr(dash_molstar, "MolstarViewer"):
        viewer_node = build_mol_viewer_component(
            scene["viewer_spec"],
            theme=theme,
            component_id="qlig-drawer-3d",
            height="260px",
        )
    else:
        viewer_node = html.Div("3D view needs WebGL", className="md3-empty-state")

    return [
        html.Div(style={"display": "flex", "gap": "12px", "marginBottom": "10px"}, children=pair_cards),
        caption,
        viewer_node,
    ]


def build_qlig_drawer_tab_body(
    edge_bundle: Optional[Dict[str, Any]],
    nodes_lookup: Optional[Dict[str, Dict[str, Any]]] = None,
    *,
    active_tab: str = "convergence",
    leg: str = "1.water",
    receptor_path: Optional[str] = None,
    project_root: Optional[str] = None,
    buried_water_qc: Optional[Dict[str, Any]] = None,
    theme: str = "light",
) -> List[Any]:
    """Dispatch lazily to only the currently selected QligFEP detail drawer tab."""
    if not edge_bundle:
        return []
    tab = str(active_tab or "convergence").lower()
    if tab == "windows":
        return build_qlig_windows_tab(edge_bundle, leg=leg, theme=theme)
    if tab == "replicates":
        return build_qlig_replicates_tab(
            edge_bundle,
            theme=theme,
            buried_water_qc=buried_water_qc,
            project_root=project_root,
        )
    if tab == "structure":
        return build_qlig_structure_tab(edge_bundle, nodes_lookup, receptor_path=receptor_path, theme=theme)
    if tab == "sampling":
        from .convergence_plots import render_sampling_view

        mods = get_dash_modules()
        hrex_rows = []
        gcmc_windows = []
        for lname in ("1.water", "2.protein"):
            ldata = edge_bundle.get(lname) or {}
            if isinstance(ldata.get("hrex_summary"), dict):
                hs = ldata["hrex_summary"]
                hrex_rows.append(
                    {
                        "label": lname,
                        "stage": lname,
                        "mean_acceptance": hs.get("mean_acceptance"),
                        "round_trips": hs.get("round_trips") or 0,
                    }
                )
            if isinstance(ldata.get("gcmc_diagnostics"), dict):
                for win in ldata["gcmc_diagnostics"].get("windows") or []:
                    if isinstance(win, dict):
                        gcmc_windows.append(dict(win))
        sampling_payload = {
            "hrex_stages": hrex_rows,
            "gcmc_windows": gcmc_windows,
            "gcmc": (edge_bundle.get(leg) or {}).get("gcmc_diagnostics") or {},
        }
        return [
            render_sampling_view(
                sampling_payload,
                theme=theme,
                graph_id="qlig-drawer-sampling-graph",
                html=mods["html"],
                dcc=mods["dcc"],
            )
        ]
    if tab == "run":
        from .convergence_plots import render_run_status_table

        mods = get_dash_modules()
        run_rows = []
        for lname in ("1.water", "2.protein"):
            ldata = edge_bundle.get(lname) or {}
            reps = list(ldata.get("replicates") or [])
            ok = sum(1 for r in reps if str(r.get("status") or "").upper() == "SUCCESS")
            tot = len(reps)
            fail_errs = [str(r.get("error") or r.get("status")) for r in reps if str(r.get("status") or "").upper() != "SUCCESS"]
            st = "Complete" if (tot > 0 and ok == tot) else ("Partial" if ok > 0 else ("Set up" if tot > 0 else "Missing"))
            run_rows.append(
                {
                    "stage": f"{edge_bundle.get('edge_id', 'edge')}/{lname}",
                    "reps": f"{ok}/{tot}",
                    "status": st,
                    "ns_per_day": ldata.get("ns_per_day"),
                    "failures": ", ".join(fail_errs[:3]) or "—",
                }
            )
        return [
            render_run_status_table(
                run_rows,
                table_id="qlig-drawer-run-status-table",
                html=mods["html"],
            )
        ]
    return build_qlig_convergence_tab(edge_bundle, theme=theme)
