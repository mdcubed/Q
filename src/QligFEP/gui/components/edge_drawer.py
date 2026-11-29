"""Edge deep-dive Plotly figure builders and Dash drawer for QligFEP."""

import math
from typing import Any, Dict, List, Optional

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy.stats import gaussian_kde

from .. import get_dash_modules
from ..services.qligfep_service import preview_restraint_mapping_3d
from .graph_view import apply_md3_figure_theme, get_md3_plot_tokens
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

STATUS_COLORS = {
    "SUCCESS": "#028E99",
    "CRASHED": "#C13536",
    "FAILED": "#C13536",
    "TIMEOUT": "#EA6302",
    "OOM": "#C13536",
    "CANCELLED": "#9D4489",
    "MPI_LAUNCH_FAILED": "#C13536",
    "MISSING": "#8C97A9",
    "UNKNOWN": "#8C97A9",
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
            font={"color": tok["caption"]},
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
                    line={"color": "rgba(2, 142, 153, 0.25)", "width": 1},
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
                    line={"color": "rgba(234, 99, 2, 0.25)", "width": 1, "dash": "dash"},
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
                fillcolor="rgba(193, 53, 54, 0.14)",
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
                fillcolor="rgba(2, 142, 153, 0.14)",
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
            line={"color": "#028E99", "width": 2.5},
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
            line={"color": "#EA6302", "width": 2.5, "dash": "dash"},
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
        legend={"orientation": "h", "y": -0.20, "x": 0.0},
    )
    fig.update_xaxes(title_text="λ (state 1)", autorange="reversed")
    fig.update_yaxes(title_text="ΔG(λ) (kcal/mol)", col=1, row=1)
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
                marker_color="#0167A8",
                name="δΔG(λ_i)",
            ),
            row=1,
            col=1,
        )
    else:
        fig.add_annotation(
            x=0.5, y=0.0, text="No per-window ΔG data", showarrow=False, row=1, col=1, font={"color": tok["caption"]}
        )

    if part0_rows:
        x_lam = [r.get("lambda_val") for r in part0_rows]
        term_specs = [
            ("EQel", "E_el", "#0167A8", "solid"),
            ("EQvdW", "E_vdW", "#028E99", "solid"),
            ("EQbond", "E_bonded", "#EA6302", "dash"),
            ("Eqrstr", "E_restr", "#9D4489", "dot"),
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
            x=0.5, y=0.0, text="No Part 0 energy table", showarrow=False, row=2, col=1, font={"color": tok["caption"]}
        )

    apply_md3_figure_theme(fig, theme=theme)
    fig.update_layout(height=470, title="{0} — Window & Energy Term Diagnostics".format(edge_bundle.get("edge_id", "Edge")))
    fig.update_xaxes(title_text="λ (state 1)", row=2, col=1, autorange="reversed")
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
    fig = go.Figure()
    estimators = [("dGbar", "BAR"), ("dGos", "OS"), ("dGf", "Fwd"), ("dGr", "Rev (−)"), ("dG", "Zwanzig")]
    legend_statuses = set()

    for leg_name, x_offset in (("1.water", -0.15), ("2.protein", +0.15)):
        leg_data = edge_bundle.get(leg_name, {})
        for rep in leg_data.get("replicates", []):
            status = str(rep.get("status") or "UNKNOWN")
            color = STATUS_COLORS.get(status, "#8C97A9")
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
                    "{0} | Rep {1} ({2}) | {3}: {4:.2f} kcal/mol | runtime={5} | seed={6}".format(
                        leg_name,
                        rep.get("replicate"),
                        status,
                        m_label,
                        float(val),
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
                            "line": {"width": 1.2, "color": "#202B3E" if leg_name == "2.protein" else color},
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
            "title": "Estimator (left = 1.water, right = 2.protein)",
        },
        yaxis={"title": "ΔG_leg (kcal/mol)"},
        height=360,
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
            font={"color": tok["caption"]},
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
                marker_color="#028E99",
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
                marker_color="#EA6302",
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
                x=x_grid, y=y_kde_f, mode="lines", line={"color": "#028E99", "width": 2.5}, name="KDE P_f(W)"
            )
        )
    if rev_neg.size >= 3 and np.std(rev_neg) > 1e-8:
        y_kde_r = gaussian_kde(rev_neg)(x_grid)
        fig.add_trace(
            go.Scatter(
                x=x_grid,
                y=y_kde_r,
                mode="lines",
                line={"color": "#EA6302", "width": 2.5, "dash": "dash"},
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
                fillcolor="rgba(1, 103, 168, 0.22)",
                line={"width": 0},
                name="Work Overlap",
            )
        )

    apply_md3_figure_theme(fig, theme=theme)
    fig.update_layout(
        title="{0} ({1}) — NEQ Switching Work Distributions".format(
            edge_bundle.get("edge_id", "Edge"), leg
        ),
        barmode="overlay",
        xaxis_title="Work W / −W (kcal/mol)",
        yaxis_title="Probability Density",
        height=350,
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


def build_edge_drawer_component(
    edge_bundle: Optional[Dict[str, Any]] = None,
    nodes_lookup: Optional[Dict[str, Dict[str, Any]]] = None,
    *,
    show_replicates: bool = True,
    theme: str = "light",
    drawer_id: str = "qlig-edge-drawer",
) -> Any:
    """Build Dash Edge Deep-Dive drawer component (profiles, energy breakdown, strip, NEQ, 3D)."""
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
                    "Click an edge on the perturbation map, an outlier point, or `Inspect` in the table.",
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
                html.Span("Edge Deep-Dive · " + str(edge_bundle.get("edge_id"))),
            ],
        ),
        dcc.Graph(id=drawer_id + "-profiles", figure=fig_profiles),
        dcc.Graph(id=drawer_id + "-energy", figure=fig_energy),
        dcc.Graph(id=drawer_id + "-strip", figure=fig_strip),
    ]

    if edge_bundle.get("protocol") == "neq":
        fig_neq = build_neq_work_kde_figure(edge_bundle, leg="2.protein", theme=theme)
        children.append(dcc.Graph(id=drawer_id + "-neq-kde", figure=fig_neq))

    if nodes_lookup is not None:
        scene = build_edge_3d_payload(edge_bundle, nodes_lookup, theme=theme)
        children.append(
            build_mol_viewer_component(
                scene["viewer_spec"],
                theme=theme,
                component_id=drawer_id + "-3d",
                height="280px",
            )
        )

    return html.Div(id=drawer_id, className="md3-card", children=children)
