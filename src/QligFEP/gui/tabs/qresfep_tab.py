"""QresFEP Dash tab — Protein Residue Mutation FEP setup (Mode A) & diagnostics (Mode B).

Supports PDB parsing, Alanine Scan generation, `-cog` vs per-mutation sphere boundary
validation, offline cluster bundle export, mutation triage table, 3D protein ΔΔG heatmap,
4-panel Protein/Tripeptide FEP1/FEP2 convergence curves, ΔΔG bar & correlation plots,
and targeted stage resubmission (`resubmit_selected.sh`).

All Dash imports occur dynamically inside builder/callback functions via ``get_dash_modules``
and callbacks avoid Dash 2-only features so both Dash 1.14.0 and Dash 2.x work seamlessly.
"""

from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

from QligFEP.resfep_protocols import DEFAULT_PRODUCTION_STEPS

from .. import get_dash_modules
from ..components.mol_viewer import build_mol_viewer_component, build_mol_viewer_spec
from ..services.qresfep_service import (
    QRESFEP_FORCE_FIELD,
    QRESFEP_FORCE_FIELDS,
    build_ddg_bar_figure,
    build_exp_scatter_figure,
    build_heatmap_strip_figure,
    build_qresfep_resubmit_plan,
    build_stage_convergence_figure,
    compute_3d_heatmap_colors,
    export_or_run_qresfep_setup,
    generate_alanine_scan,
    load_qresfep_project,
    parse_pdb_residues,
    validate_qresfep_setup_plan,
)
from .cluster_tab import get_all_profiles


def _fmt_val(val: Optional[float], *, signed: bool = False) -> str:
    if val is None:
        return "—"
    if signed:
        if val < 0:
            return f"\u2212{abs(val):.2f}"
        if val > 0:
            return f"+{val:.2f}"
        return "0.00"
    return f"{val:.2f}"


def _badge_class(status: str) -> str:
    return {
        "GOOD": "md3-grade-badge md3-badge-good",
        "FAIR": "md3-grade-badge md3-badge-fair",
        "BAD": "md3-grade-badge md3-badge-bad",
        "FAILED": "md3-grade-badge md3-badge-bad",
    }.get(status, "md3-grade-badge md3-badge-missing")


def _render_triage_table(html: Any, triage_rows: Sequence[Mapping[str, Any]]) -> Any:
    if not triage_rows:
        return html.Div(
            className="md3-note-rule",
            children=[
                html.P(
                    "No QresFEP mutations found yet. Load a project directory containing protein/ and tripeptide/ legs.",
                    className="md3-body-text",
                )
            ],
        )

    headers = [
        "Mutation",
        "\u0394\u0394G (BAR \u00b1 SEM)",
        "Exp \u0394\u0394G",
        "Protein FEP1",
        "Protein FEP2",
        "Tripeptide FEP1",
        "Tripeptide FEP2",
        "Max Hysteresis",
        "Status",
    ]
    cell_style = {"padding": "8px 10px", "borderBottom": "1px solid var(--md3-hairline)", "textAlign": "left", "fontSize": "0.86rem"}
    num_style = {**cell_style, "textAlign": "right", "fontVariantNumeric": "tabular-nums"}

    body_rows = []
    for row in triage_rows:
        ddg_txt = (
            f"{_fmt_val(row.get('ddg'), signed=True)} \u00b1 {_fmt_val(row.get('ddg_sem'))}"
            if row.get("ddg") is not None
            else "\u2014"
        )
        exp_txt = _fmt_val(row.get("exp_ddg"), signed=True)
        hyst_txt = f"{row['max_hysteresis']:.2f} kcal/mol" if row.get("max_hysteresis") is not None else "\u2014"
        status = str(row.get("status", "MISSING"))
        symbol = str(row.get("symbol", "\u25cb"))
        reason_hint = "; ".join(row.get("reasons") or [])
        body_rows.append(
            html.Tr(
                children=[
                    html.Td(html.Strong(row["mutation"]), style=cell_style),
                    html.Td(ddg_txt, style=num_style, className="md3-greek"),
                    html.Td(exp_txt, style=num_style, className="md3-greek"),
                    html.Td(row.get("protein_fep1_str", "0/0"), style=num_style),
                    html.Td(row.get("protein_fep2_str", "0/0"), style=num_style),
                    html.Td(row.get("tripeptide_fep1_str", "0/0"), style=num_style),
                    html.Td(row.get("tripeptide_fep2_str", "0/0"), style=num_style),
                    html.Td(hyst_txt, style=num_style),
                    html.Td(
                        html.Span(f"{symbol} {status}", className=_badge_class(status), title=reason_hint),
                        style=cell_style,
                    ),
                ]
            )
        )

    return html.Div(
        style={"overflowX": "auto"},
        children=[
            html.Table(
                style={"width": "100%", "borderCollapse": "collapse"},
                children=[
                    html.Thead(
                        html.Tr(
                            [
                                html.Th(
                                    h,
                                    style={
                                        **cell_style,
                                        "borderBottom": "2px solid var(--md3-rule)",
                                        "fontWeight": "700",
                                        "color": "var(--md3-heading)",
                                    },
                                )
                                for h in headers
                            ]
                        )
                    ),
                    html.Tbody(body_rows),
                ],
            )
        ],
    )


def _render_kpis(html: Any, summary: Mapping[str, Any]) -> Any:
    exp_metrics = summary.get("experimental_metrics") or {}
    rmse_txt = f"{exp_metrics['rmse']:.2f}" if exp_metrics.get("rmse") is not None else "\u2014"
    r_txt = f"{exp_metrics['r']:.2f}" if exp_metrics.get("r") is not None else "\u2014"
    items = [
        ("Mutations", str(summary.get("n_mutations", 0)), "var(--md3-heading)"),
        ("GOOD (\u25cf)", str(summary.get("n_good", 0)), "#028E99"),
        ("FAIR (\u25c6)", str(summary.get("n_fair", 0)), "#EA6302"),
        ("BAD/FAILED (\u2715)", str(summary.get("n_bad_or_failed", 0)), "#C13536"),
        ("MISSING (\u25cb)", str(summary.get("n_missing", 0)), "#8C97A9"),
        ("RMSE / R", f"{rmse_txt} / {r_txt}", "var(--md3-accent)"),
    ]
    return html.Div(
        style={"display": "grid", "gridTemplateColumns": "repeat(auto-fit, minmax(150px, 1fr))", "gap": "10px", "marginBottom": "12px"},
        children=[
            html.Div(
                className="md3-card",
                style={"padding": "10px 14px", "marginBottom": "0"},
                children=[
                    html.Div(label, className="md3-caption"),
                    html.Div(val, style={"fontSize": "1.35rem", "fontWeight": "700", "color": color}),
                ],
            )
            for label, val, color in items
        ],
    )


def _render_setup_validation_box(html: Any, plan: Mapping[str, Any]) -> Any:
    ok = bool(plan.get("ok"))
    errors = list(plan.get("errors") or [])
    warnings = list(plan.get("warnings") or [])
    checks = list(plan.get("per_mutation_checks") or [])

    status_badge = (
        html.Span("\u25cf VALID SERIES", className="md3-grade-badge md3-badge-good")
        if ok
        else html.Span("\u2715 VALIDATION ISSUES", className="md3-grade-badge md3-badge-bad")
    )

    rows = []
    for chk in checks:
        st = chk.get("status", "ok")
        badge_cls = "md3-badge-good" if st == "ok" else ("md3-badge-fair" if st == "in_restrained_shell" else "md3-badge-bad")
        reach_str = f"{chk['reach_A']:.1f} \u00c5" if chk.get("reach_A") is not None else "\u2014"
        ctr_str = (
            f"({chk['sphere_center'][0]:.1f}, {chk['sphere_center'][1]:.1f}, {chk['sphere_center'][2]:.1f})"
            if chk.get("sphere_center")
            else "\u2014"
        )
        rows.append(
            html.Tr(
                [
                    html.Td(html.Strong(chk.get("mutation", "")), style={"padding": "5px 8px"}),
                    html.Td(ctr_str, style={"padding": "5px 8px"}),
                    html.Td(reach_str, style={"padding": "5px 8px"}),
                    html.Td(html.Span(st, className=f"md3-grade-badge {badge_cls}"), style={"padding": "5px 8px"}),
                    html.Td(chk.get("reason", ""), style={"padding": "5px 8px"}),
                ]
            )
        )

    children: List[Any] = [
        html.Div(
            style={"display": "flex", "alignItems": "center", "gap": "12px", "marginBottom": "8px"},
            children=[
                status_badge,
                html.Span(
                    f"Sphere: {plan.get('sphere_mode')} | R={plan.get('radius_A', 25.0):.1f} \u00c5 | Inner boundary={plan.get('boundary_A', 22.0):.1f} \u00c5",
                    className="md3-caption",
                ),
            ],
        )
    ]
    if errors:
        children.append(
            html.Ul([html.Li(e, style={"color": "#C13536", "fontSize": "0.86rem"}) for e in errors])
        )
    if warnings:
        children.append(
            html.Ul([html.Li(w, style={"color": "#EA6302", "fontSize": "0.86rem"}) for w in warnings])
        )
    if rows:
        children.append(
            html.Table(
                style={"width": "100%", "borderCollapse": "collapse", "fontSize": "0.84rem", "marginTop": "8px"},
                children=[
                    html.Thead(
                        html.Tr(
                            [html.Th(c, style={"textAlign": "left", "padding": "5px 8px", "borderBottom": "1px solid var(--md3-rule)"}) for c in ("Mutation", "Sphere Center", "Max Reach", "Boundary", "Notes")]
                        )
                    ),
                    html.Tbody(rows),
                ],
            )
        )
    return html.Div(children=children)


def _render_heatmap_mol_card(html: Any, heatmap_data: Mapping[str, Any], *, theme: str) -> Any:
    mol_spec = heatmap_data.get("mol_viewer_spec") or build_mol_viewer_spec(theme=theme)
    res_map = heatmap_data.get("residue_colors") or {}
    chips = []
    for pos in sorted(res_map):
        info = res_map[pos]
        chips.append(
            html.Span(
                info["label"],
                className="md3-grade-badge md3-greek",
                style={
                    "border": f"2px solid {info['color']}",
                    "color": "var(--md3-heading)",
                    "backgroundColor": info["color"] if info.get("ddg") is not None else "transparent",
                    "marginRight": "6px",
                    "marginBottom": "6px",
                },
            )
        )
    return html.Div(
        children=[
            build_mol_viewer_component(
                mol_spec,
                theme=theme,
                component_id="qresfep-heatmap-mol-viewer",
                height="340px",
            ),
            html.Div(
                className="md3-note-rule",
                style={"marginTop": "8px"},
                children=[
                    html.Strong("Residue \u0394\u0394G Color Mapping (Teal=Stabilizing \u2212, Cream=0, Crimson=Destabilizing +): "),
                    html.Div(chips if chips else [html.Span("No finite residue \u0394\u0394G values mapped.", className="md3-caption")], style={"marginTop": "6px", "display": "flex", "flexWrap": "wrap"}),
                ],
            ),
        ]
    )


def build_qresfep_tab(
    *,
    theme: str = "light",
    project_state: Optional[Mapping[str, Any]] = None,
    default_mode: str = "analyze",
    user_path: Optional[Union[Path, str]] = None,
) -> Any:
    """Build the QresFEP Dash workbench tab (Mode A Setup & Mode B Diagnostics)."""
    dash_mods = get_dash_modules()
    dcc = dash_mods["dcc"]
    html = dash_mods["html"]

    proj_dir = str((project_state or {}).get("path") or "")
    initial_summary = (
        load_qresfep_project(proj_dir, use_cache=True)
        if proj_dir and Path(proj_dir).is_dir()
        else load_qresfep_project("")
    )
    initial_rows = initial_summary["triage_rows"]
    initial_mut = initial_rows[0]["mutation"] if initial_rows else None
    initial_mut_rec = initial_summary["mutations"].get(initial_mut) if initial_mut else None
    initial_heatmap = compute_3d_heatmap_colors(
        initial_rows, pdb_path=initial_summary.get("pdb_path"), theme=theme
    )

    clusters = get_all_profiles(user_path=user_path)
    cluster_options = [{"label": f"{name} ({cfg.get('_source', 'builtin')})", "value": name} for name, cfg in clusters.items()]
    default_cluster = "ILF_SERIAL" if "ILF_SERIAL" in clusters else next(iter(clusters), "LOCAL")

    setup_style = {"display": "block"} if default_mode == "setup" else {"display": "none"}
    analyze_style = {"display": "block"} if default_mode != "setup" else {"display": "none"}

    grid_style = {
        "display": "grid",
        "gridTemplateColumns": "repeat(auto-fit, minmax(195px, 1fr))",
        "gap": "10px",
        "marginTop": "8px",
    }

    mode_a_panel = html.Div(
        id="qresfep-mode-a-panel",
        style=setup_style,
        children=[
            html.Div(
                className="md3-eyebrow",
                children=[html.Span(className="md3-eyebrow-rule"), html.Span("Mode A \u00b7 QresFEP Series Setup & Alanine Scan")],
            ),
            html.Div(
                className="md3-card",
                children=[
                    html.H3("Structure, Chains & Alanine Scan Generator"),
                    html.Div(
                        style={"display": "flex", "gap": "10px", "flexWrap": "wrap", "alignItems": "flex-end"},
                        children=[
                            html.Div(
                                style={"flex": "2 1 320px"},
                                children=[
                                    html.Label("Prepared Protein PDB"),
                                    dcc.Input(
                                        id="qresfep-setup-pdb-input",
                                        type="text",
                                        value="",
                                        placeholder="/path/to/protein_prepared.pdb",
                                        className="md3-input",
                                        style={"width": "100%"},
                                    ),
                                ],
                            ),
                            html.Div(
                                style={"flex": "0 1 130px"},
                                children=[
                                    html.Label("Mutation Chain"),
                                    dcc.Dropdown(
                                        id="qresfep-chain-select",
                                        options=[{"label": "Chain A", "value": "A"}],
                                        value="A",
                                        clearable=False,
                                    ),
                                ],
                            ),
                            html.Button("Parse PDB", id="qresfep-parse-pdb-btn", n_clicks=0, className="md3-btn-secondary"),
                        ],
                    ),
                    html.Div(id="qresfep-pdb-parse-status", className="md3-caption", style={"marginTop": "6px"}, children="Load a prepared PDB to inspect chains and anchor ligands."),
                    html.Hr(style={"borderColor": "var(--md3-hairline)", "margin": "14px 0"}),
                    html.Div(
                        style={"display": "grid", "gridTemplateColumns": "repeat(auto-fit, minmax(175px, 1fr))", "gap": "10px", "alignItems": "end"},
                        children=[
                            html.Div([
                                html.Label("Alanine Scan Anchor"),
                                dcc.Dropdown(
                                    id="qresfep-alascan-anchor-mode",
                                    options=[
                                        {"label": "Bound Ligand (HETATM)", "value": "ligand"},
                                        {"label": "Specific Residue Position", "value": "residue"},
                                        {"label": "Shared -cog Coordinates", "value": "coords"},
                                    ],
                                    value="ligand",
                                    clearable=False,
                                ),
                            ]),
                            html.Div([
                                html.Label("Anchor Resname / Position"),
                                dcc.Input(
                                    id="qresfep-alascan-anchor-target",
                                    type="text",
                                    value="",
                                    placeholder="e.g. LIG or 150",
                                    className="md3-input",
                                    style={"width": "100%"},
                                ),
                            ]),
                            html.Div([
                                html.Label("Distance Cutoff (\u00c5)"),
                                dcc.Input(
                                    id="qresfep-alascan-cutoff",
                                    type="number",
                                    value=5.0,
                                    min=1.0,
                                    max=30.0,
                                    step=0.5,
                                    className="md3-input",
                                    style={"width": "100%"},
                                ),
                            ]),
                            html.Div([
                                dcc.Checklist(
                                    id="qresfep-alascan-options",
                                    options=[
                                        {"label": " Include GLY", "value": "gly"},
                                        {"label": " Include PRO", "value": "pro"},
                                    ],
                                    value=[],
                                    labelStyle={"display": "block", "fontSize": "0.84rem"},
                                )
                            ]),
                            html.Button("Run Alanine Scan", id="qresfep-alascan-btn", n_clicks=0, className="md3-btn"),
                        ],
                    ),
                    html.Div(id="qresfep-alascan-status", className="md3-note-rule", children="Alanine Scan finds all residues within X \u00c5 of the ligand/site."),
                ],
            ),
            html.Div(
                className="md3-card",
                children=[
                    html.H3("Mutations, Sphere Boundary (-cog) & Protocol Settings"),
                    html.Div(
                        style={"display": "grid", "gridTemplateColumns": "1.2fr 1fr", "gap": "14px"},
                        children=[
                            html.Div([
                                html.Label("Mutations List (one per line or space-separated, e.g. LEU39ALA, SER44ALA)"),
                                dcc.Textarea(
                                    id="qresfep-mutations-text",
                                    value="LEU39ALA\nSER44ALA",
                                    className="md3-input",
                                    style={"width": "100%", "minHeight": "105px", "fontFamily": "var(--md3-font-mono)"},
                                ),
                            ]),
                            html.Div([
                                html.Label("Sphere Mode"),
                                dcc.RadioItems(
                                    id="qresfep-sphere-mode",
                                    options=[
                                        {"label": " Per-mutation CB/HA3 sphere", "value": "per_mutation"},
                                        {"label": " Shared -cog sphere (binding site)", "value": "shared_cog"},
                                    ],
                                    value="per_mutation",
                                    labelStyle={"display": "block", "fontSize": "0.86rem", "marginBottom": "4px"},
                                ),
                                html.Div(
                                    style={"display": "grid", "gridTemplateColumns": "1fr 1fr 1fr", "gap": "6px", "marginTop": "6px"},
                                    children=[
                                        dcc.Input(id="qresfep-cog-x", type="number", placeholder="X", className="md3-input"),
                                        dcc.Input(id="qresfep-cog-y", type="number", placeholder="Y", className="md3-input"),
                                        dcc.Input(id="qresfep-cog-z", type="number", placeholder="Z", className="md3-input"),
                                    ],
                                ),
                                html.Div(
                                    style={"display": "grid", "gridTemplateColumns": "1fr 1fr", "gap": "6px", "marginTop": "6px"},
                                    children=[
                                        html.Div([
                                            html.Label("Radius (\u00c5)", style={"fontSize": "0.8rem"}),
                                            dcc.Input(id="qresfep-radius", type="number", value=25.0, min=10.0, max=60.0, step=1.0, className="md3-input", style={"width": "100%"}),
                                        ]),
                                        html.Div([
                                            html.Label("Neutralization Offset (\u00c5)", style={"fontSize": "0.8rem"}),
                                            dcc.Input(id="qresfep-nbo", type="number", value=3.0, min=0.0, max=10.0, step=0.5, className="md3-input", style={"width": "100%"}),
                                        ]),
                                    ],
                                ),
                            ]),
                        ],
                    ),
                    html.Div(
                        style=grid_style,
                        children=[
                            html.Div([html.Label("Force Field"), dcc.Dropdown(id="qresfep-ff", options=[{"label": f, "value": f} for f in QRESFEP_FORCE_FIELDS], value=QRESFEP_FORCE_FIELD, clearable=False)]),
                            html.Div([html.Label("Cluster Profile"), dcc.Dropdown(id="qresfep-cluster", options=cluster_options, value=default_cluster, clearable=False)]),
                            html.Div([html.Label("Tripeptide Flanks"), dcc.Dropdown(id="qresfep-flanks", options=[{"label": x, "value": x} for x in ("A", "G", "X", "Z")], value="A", clearable=False)]),
                            html.Div([html.Label("Windows / Stage"), dcc.Input(id="qresfep-windows", type="number", value=25, min=2, className="md3-input", style={"width": "100%"})]),
                            html.Div([html.Label("Sampling"), dcc.Dropdown(id="qresfep-sampling", options=[{"label": s, "value": s} for s in ("exponential", "linear", "sigmoidal", "reverse_exponential")], value="exponential", clearable=False)]),
                            html.Div([html.Label("Start \u03bb"), dcc.Dropdown(id="qresfep-start-lambda", options=[{"label": x, "value": x} for x in ("1", "0.5", "0")], value="1", clearable=False)]),
                            html.Div([html.Label("Timestep"), dcc.Dropdown(id="qresfep-timestep", options=[{"label": t, "value": t} for t in ("1fs", "2fs", "3fs", "4fs")], value="2fs", clearable=False)]),
                            html.Div([html.Label("HMR Mass (amu)"), dcc.Input(id="qresfep-hmr-mass", type="number", value=0.0, min=0.0, step=0.1, className="md3-input", style={"width": "100%"})]),
                            html.Div([html.Label("Fast Nonbond"), dcc.Dropdown(id="qresfep-fast-nonbond", options=[{"label": "Engine Default", "value": "default"}, {"label": "on", "value": "on"}, {"label": "off", "value": "off"}], value="default", clearable=False)]),
                            html.Div([html.Label("NB Precision"), dcc.Dropdown(id="qresfep-nb-precision", options=[{"label": "Engine Default", "value": "default"}, {"label": "double", "value": "double"}, {"label": "mixed", "value": "mixed"}], value="default", clearable=False)]),
                            html.Div([html.Label("Temperature (K)"), dcc.Input(id="qresfep-setup-temp", type="text", value="298", className="md3-input", style={"width": "100%"})]),
                            html.Div([html.Label("Replicates"), dcc.Input(id="qresfep-replicates", type="number", value=10, min=1, className="md3-input", style={"width": "100%"})]),
                            html.Div([html.Label("Production Steps"), dcc.Input(id="qresfep-prod-steps", type="number", value=DEFAULT_PRODUCTION_STEPS, min=100, className="md3-input", style={"width": "100%"})]),
                            html.Div([html.Label("Softcore Method"), dcc.Dropdown(id="qresfep-softcore", options=[{"label": s, "value": s} for s in ("standard", "gapsys", "beutler")], value="standard", clearable=False)]),
                            html.Div([html.Label("Output / Workdir"), dcc.Input(id="qresfep-setup-workdir", type="text", value="./qresfep_run", className="md3-input", style={"width": "100%"})]),
                            html.Div([
                                html.Label("Output Compaction & Logs"),
                                dcc.Dropdown(
                                    id="qresfep-compact-outputs",
                                    options=[
                                        {"label": "Cluster default", "value": "default"},
                                        {"label": "Compact outputs & zip logs (--compact-outputs)", "value": "compact"},
                                        {"label": "Keep all raw files (--no-compact-outputs)", "value": "raw"},
                                    ],
                                    value="default",
                                    clearable=False,
                                ),
                            ]),
                            html.Div([
                                html.Label("Node-Local Scratch Dir"),
                                dcc.Input(
                                    id="qresfep-scratch-dir",
                                    type="text",
                                    value="",
                                    placeholder="Cluster default (e.g. /scratch or $TMPDIR)",
                                    className="md3-input",
                                    style={"width": "100%"},
                                ),
                            ]),
                        ],
                    ),
                    html.Div(
                        style={"display": "flex", "gap": "10px", "marginTop": "14px", "flexWrap": "wrap"},
                        children=[
                            html.Button("Validate Series & Boundary", id="qresfep-validate-btn", n_clicks=0, className="md3-btn-secondary"),
                            html.Button("Export Cluster Bundle", id="qresfep-export-btn", n_clicks=0, className="md3-btn"),
                        ],
                    ),
                    html.Div(id="qresfep-setup-validation-output", style={"marginTop": "12px"}),
                    html.Pre(id="qresfep-setup-cli-preview", className="md3-log-pre", children="# Click Validate or Export Cluster Bundle to preview CLI & bundle."),
                    html.Div(
                        id="qresfep-setup-mol-container",
                        style={"marginTop": "12px"},
                        children=[build_mol_viewer_component(theme=theme, component_id="qresfep-setup-mol-viewer", height="300px")],
                    ),
                ],
            ),
        ],
    )

    mode_b_panel = html.Div(
        id="qresfep-mode-b-panel",
        style=analyze_style,
        children=[
            dcc.Store(id="qresfep-triage-store", data=initial_summary),
            html.Div(
                className="md3-eyebrow",
                children=[html.Span(className="md3-eyebrow-rule"), html.Span("Mode B \u00b7 QresFEP Mutation Triage, 3D Heatmap & Stage Convergence")],
            ),
            html.Div(
                className="md3-card",
                children=[
                    html.Div(
                        style={"display": "grid", "gridTemplateColumns": "repeat(auto-fit, minmax(175px, 1fr))", "gap": "10px", "alignItems": "end"},
                        children=[
                            html.Div([
                                html.Label("Temperature Subdir"),
                                dcc.Input(id="qresfep-temperature-input", type="text", value="298", className="md3-input", style={"width": "100%"}),
                            ]),
                            html.Div([
                                html.Label("Estimator"),
                                dcc.Dropdown(
                                    id="qresfep-estimator-select",
                                    options=[
                                        {"label": "dG_bar (BAR)", "value": "dG_bar"},
                                        {"label": "dG (Zwanzig Avg)", "value": "dG"},
                                        {"label": "dG_forward", "value": "dG_forward"},
                                        {"label": "dG_reverse", "value": "dG_reverse"},
                                    ],
                                    value="dG_bar",
                                    clearable=False,
                                ),
                            ]),
                            html.Div([
                                html.Label("Experimental CSV (optional)"),
                                dcc.Input(id="qresfep-exp-csv-input", type="text", value="", placeholder="/path/to/experimental.csv", className="md3-input", style={"width": "100%"}),
                            ]),
                            html.Div([
                                html.Label("Heatmap Cap \u00b1Vmax"),
                                dcc.Input(id="qresfep-vmax-input", type="number", value=3.0, min=0.5, step=0.5, className="md3-input", style={"width": "100%"}),
                            ]),
                            html.Button("Refresh QresFEP Results", id="qresfep-refresh-btn", n_clicks=0, className="md3-btn"),
                        ],
                    ),
                ],
            ),
            html.Div(id="qresfep-kpis-container", children=_render_kpis(html, initial_summary)),
            html.Div(
                className="md3-card",
                children=[
                    html.H3("Mutation Triage Table (Colorblind-Safe Convergence Grading)"),
                    html.Div(id="qresfep-triage-table-container", children=_render_triage_table(html, initial_rows)),
                ],
            ),
            html.Div(
                className="md3-card",
                children=[
                    html.H3("3D Protein \u0394\u0394G Heatmap"),
                    html.Div(id="qresfep-heatmap-mol-container", children=_render_heatmap_mol_card(html, initial_heatmap, theme=theme)),
                    dcc.Graph(
                        id="qresfep-heatmap-strip-graph",
                        figure=build_heatmap_strip_figure(initial_heatmap, theme=theme),
                        style={"marginTop": "10px"},
                    ),
                ],
            ),
            html.Div(
                className="md3-card",
                children=[
                    html.Div(
                        style={"display": "flex", "justifyContent": "space-between", "alignItems": "center", "flexWrap": "wrap", "gap": "10px", "marginBottom": "8px"},
                        children=[
                            html.H3("4-Panel Stage-Split Forward/Reverse \u0394G(\u03bb) Convergence", style={"margin": "0"}),
                            html.Div(
                                style={"display": "flex", "gap": "12px", "alignItems": "center"},
                                children=[
                                    dcc.Dropdown(
                                        id="qresfep-mutation-dropdown",
                                        options=[{"label": r["mutation"], "value": r["mutation"]} for r in initial_rows],
                                        value=initial_mut,
                                        placeholder="Select mutation...",
                                        clearable=False,
                                        style={"minWidth": "200px"},
                                    ),
                                    dcc.Checklist(
                                        id="qresfep-show-reps-check",
                                        options=[{"label": " Show Replicates", "value": "reps"}],
                                        value=["reps"],
                                        labelStyle={"fontSize": "0.86rem"},
                                    ),
                                ],
                            ),
                        ],
                    ),
                    dcc.Graph(
                        id="qresfep-stage-conv-graph",
                        figure=build_stage_convergence_figure(initial_mut_rec, theme=theme, show_replicates=True),
                    ),
                ],
            ),
            html.Div(
                style={"display": "grid", "gridTemplateColumns": "repeat(auto-fit, minmax(430px, 1fr))", "gap": "16px"},
                children=[
                    html.Div(
                        className="md3-card",
                        children=[
                            dcc.Graph(
                                id="qresfep-ddg-bar-graph",
                                figure=build_ddg_bar_figure(initial_rows, theme=theme, selected_mutation=initial_mut),
                            )
                        ],
                    ),
                    html.Div(
                        className="md3-card",
                        children=[
                            dcc.Graph(
                                id="qresfep-exp-scatter-graph",
                                figure=build_exp_scatter_figure(initial_rows, theme=theme),
                            )
                        ],
                    ),
                ],
            ),
            html.Div(
                className="md3-card",
                children=[
                    html.H3("Targeted Stage Resubmission (resubmit_selected.sh)"),
                    html.Div(
                        style={"display": "grid", "gridTemplateColumns": "repeat(auto-fit, minmax(170px, 1fr))", "gap": "10px", "alignItems": "end"},
                        children=[
                            html.Div([
                                html.Label("Strategy"),
                                dcc.Dropdown(
                                    id="qresfep-resubmit-strategy",
                                    options=[
                                        {"label": "Resubmit Failed Only", "value": "failed"},
                                        {"label": "Extend Replicates (+N seeds)", "value": "extend_reps"},
                                        {"label": "Extend MD Steps", "value": "extend_md"},
                                    ],
                                    value="failed",
                                    clearable=False,
                                ),
                            ]),
                            html.Div([
                                html.Label("Execution Mode"),
                                dcc.Dropdown(
                                    id="qresfep-resubmit-mode",
                                    options=[
                                        {"label": "SLURM (sbatch --array=...)", "value": "slurm"},
                                        {"label": "Local Bash Loop", "value": "local"},
                                    ],
                                    value="slurm",
                                    clearable=False,
                                ),
                            ]),
                            html.Div([
                                html.Label("Legs"),
                                dcc.Checklist(
                                    id="qresfep-resubmit-legs",
                                    options=[{"label": " protein", "value": "protein"}, {"label": " tripeptide", "value": "tripeptide"}],
                                    value=["protein", "tripeptide"],
                                    labelStyle={"display": "inline-block", "marginRight": "10px", "fontSize": "0.86rem"},
                                ),
                            ]),
                            html.Div([
                                html.Label("Extra Reps / Steps"),
                                dcc.Input(id="qresfep-resubmit-param", type="number", value=2, min=1, className="md3-input", style={"width": "100%"}),
                            ]),
                            html.Div([
                                html.Label("Walltime (optional)"),
                                dcc.Input(id="qresfep-resubmit-walltime", type="text", value="", placeholder="e.g. 0-12:00:00", className="md3-input", style={"width": "100%"}),
                            ]),
                            html.Div([
                                html.Label("Output Script Path"),
                                dcc.Input(id="qresfep-resubmit-outpath", type="text", value="", placeholder="blank=preview only", className="md3-input", style={"width": "100%"}),
                            ]),
                        ],
                    ),
                    html.Div(
                        style={"marginTop": "10px"},
                        children=[
                            html.Label("Target Mutations:"),
                            dcc.Checklist(
                                id="qresfep-resubmit-targets-checklist",
                                options=[{"label": f" {r['mutation']} ({r['status']})", "value": r["mutation"]} for r in initial_rows],
                                value=[r["mutation"] for r in initial_rows if r.get("needs_resubmit")],
                                labelStyle={"display": "inline-block", "marginRight": "12px", "fontSize": "0.86rem"},
                            ),
                        ],
                    ),
                    html.Div(
                        style={"display": "flex", "gap": "10px", "marginTop": "10px"},
                        children=[
                            html.Button("Build resubmit_selected.sh", id="qresfep-build-resubmit-btn", n_clicks=0, className="md3-btn"),
                        ],
                    ),
                    html.Pre(
                        id="qresfep-resubmit-preview",
                        className="md3-log-pre",
                        children="# Select mutations and click Build resubmit_selected.sh.",
                    ),
                ],
            ),
        ],
    )

    return html.Div(id="qresfep-tab-root", children=[mode_a_panel, mode_b_panel])


def register_qresfep_callbacks(
    app: Any,
    *,
    user_clusters_path: Optional[Union[Path, str]] = None,
) -> None:
    """Register interactive QresFEP Mode A & Mode B callbacks on ``app`` cleanly."""
    dash_mods = get_dash_modules()
    html = dash_mods["html"]
    Input = dash_mods["Input"]
    Output = dash_mods["Output"]
    State = dash_mods["State"]
    callback_context = dash_mods["callback_context"]

    @app.callback(
        [Output("qresfep-mode-a-panel", "style"), Output("qresfep-mode-b-panel", "style")],
        [Input("md3-mode-switch", "value")],
    )
    def _toggle_qresfep_mode(mode_val: Optional[str]) -> Tuple[Dict[str, str], Dict[str, str]]:
        if mode_val == "setup":
            return {"display": "block"}, {"display": "none"}
        return {"display": "none"}, {"display": "block"}

    @app.callback(
        [
            Output("qresfep-chain-select", "options"),
            Output("qresfep-chain-select", "value"),
            Output("qresfep-pdb-parse-status", "children"),
            Output("qresfep-mutations-text", "value"),
            Output("qresfep-alascan-status", "children"),
            Output("qresfep-setup-validation-output", "children"),
            Output("qresfep-setup-cli-preview", "children"),
            Output("qresfep-setup-mol-container", "children"),
        ],
        [
            Input("qresfep-parse-pdb-btn", "n_clicks"),
            Input("qresfep-alascan-btn", "n_clicks"),
            Input("qresfep-validate-btn", "n_clicks"),
            Input("qresfep-export-btn", "n_clicks"),
        ],
        [
            State("qresfep-setup-pdb-input", "value"),
            State("qresfep-chain-select", "options"),
            State("qresfep-chain-select", "value"),
            State("qresfep-pdb-parse-status", "children"),
            State("qresfep-mutations-text", "value"),
            State("qresfep-alascan-status", "children"),
            State("qresfep-alascan-anchor-mode", "value"),
            State("qresfep-alascan-anchor-target", "value"),
            State("qresfep-alascan-cutoff", "value"),
            State("qresfep-alascan-options", "value"),
            State("qresfep-sphere-mode", "value"),
            State("qresfep-cog-x", "value"),
            State("qresfep-cog-y", "value"),
            State("qresfep-cog-z", "value"),
            State("qresfep-radius", "value"),
            State("qresfep-nbo", "value"),
            State("qresfep-ff", "value"),
            State("qresfep-cluster", "value"),
            State("qresfep-flanks", "value"),
            State("qresfep-windows", "value"),
            State("qresfep-sampling", "value"),
            State("qresfep-start-lambda", "value"),
            State("qresfep-timestep", "value"),
            State("qresfep-hmr-mass", "value"),
            State("qresfep-fast-nonbond", "value"),
            State("qresfep-nb-precision", "value"),
            State("qresfep-setup-temp", "value"),
            State("qresfep-replicates", "value"),
            State("qresfep-prod-steps", "value"),
            State("qresfep-softcore", "value"),
            State("qresfep-setup-workdir", "value"),
            State("md3-theme-store", "data"),
            State("qresfep-compact-outputs", "value"),
            State("qresfep-scratch-dir", "value"),
        ],
    )
    def _handle_mode_a(
        parse_clicks: Optional[int],
        alascan_clicks: Optional[int],
        val_clicks: Optional[int],
        exp_clicks: Optional[int],
        pdb_path: Optional[str],
        chain_options: Optional[List[Dict[str, str]]],
        chain_val: Optional[str],
        parse_status: Any,
        mutations_text: Optional[str],
        alascan_status: Any,
        anchor_mode: Optional[str],
        anchor_target: Optional[str],
        cutoff: Optional[float],
        alascan_opts: Optional[List[str]],
        sphere_mode: Optional[str],
        cog_x: Optional[float],
        cog_y: Optional[float],
        cog_z: Optional[float],
        radius: Optional[float],
        nbo: Optional[float],
        ff: Optional[str],
        cluster: Optional[str],
        flanks: Optional[str],
        windows: Optional[int],
        sampling: Optional[str],
        start_lambda: Optional[str],
        timestep: Optional[str],
        hmr_mass: Optional[float],
        fast_nonbond: Optional[str],
        nb_precision: Optional[str],
        setup_temp: Optional[str],
        replicates: Optional[int],
        prod_steps: Optional[int],
        softcore: Optional[str],
        workdir: Optional[str],
        theme: Optional[str],
        compact_mode: Optional[str] = None,
        scratch_dir: Optional[str] = None,
    ) -> Tuple[Any, ...]:
        cur_theme = theme or "light"
        cur_chain_opts = list(chain_options or [{"label": "Chain A", "value": "A"}])
        cur_chain = chain_val or "A"
        cur_muts = mutations_text or ""
        cur_parse_status = parse_status or ""
        cur_alascan_status = alascan_status or ""

        triggered = getattr(callback_context, "triggered", None) or []
        trigger_id = triggered[0].get("prop_id", "").split(".", 1)[0] if triggered else ""

        if trigger_id == "qresfep-parse-pdb-btn":
            try:
                parsed = parse_pdb_residues(pdb_path or "")
                cur_chain_opts = [{"label": f"Chain {c}", "value": c} for c in parsed["chains"]]
                if cur_chain not in parsed["chains"]:
                    cur_chain = parsed["chains"][0]
                lig_names = ", ".join(lig["resname"] for lig in parsed["ligands"]) or "none detected"
                cur_parse_status = (
                    f"Parsed {len(parsed['residues'])} protein residues across chains "
                    f"{', '.join(parsed['chains'])} (ligands/heteroatoms: {lig_names})."
                )
            except Exception as exc:
                cur_parse_status = f"PDB parse error: {exc}"
            return (
                cur_chain_opts,
                cur_chain,
                cur_parse_status,
                cur_muts,
                cur_alascan_status,
                html.Div(),
                "# PDB parsed cleanly.",
                [build_mol_viewer_component(theme=cur_theme, component_id="qresfep-setup-mol-viewer", height="300px")],
            )

        if trigger_id == "qresfep-alascan-btn":
            try:
                opts_set = set(alascan_opts or [])
                anchor_xyz = (
                    [float(cog_x), float(cog_y), float(cog_z)]
                    if anchor_mode == "coords" and None not in (cog_x, cog_y, cog_z)
                    else None
                )
                anchor_pos = int(anchor_target) if anchor_mode == "residue" and anchor_target and anchor_target.strip().isdigit() else None
                anchor_res = anchor_target.strip() if anchor_mode == "ligand" and anchor_target and anchor_target.strip() else None
                scan = generate_alanine_scan(
                    pdb_path or "",
                    chain=cur_chain,
                    distance_cutoff=float(cutoff or 5.0),
                    anchor_mode=anchor_mode or "ligand",
                    anchor_resname=anchor_res,
                    anchor_xyz=anchor_xyz,
                    anchor_position=anchor_pos,
                    include_gly="gly" in opts_set,
                    include_pro="pro" in opts_set,
                )
                cur_muts = "\n".join(scan["mutations"])
                cur_alascan_status = (
                    f"Found {len(scan['mutations'])} Ala-scan mutation(s) within "
                    f"{scan['distance_cutoff_A']:.1f} \u00c5 of {scan['anchor_label']}."
                )
            except Exception as exc:
                cur_alascan_status = f"Alanine scan failed: {exc}"
            return (
                cur_chain_opts,
                cur_chain,
                cur_parse_status,
                cur_muts,
                cur_alascan_status,
                html.Div(),
                "# Alanine scan complete — validate series next.",
                [build_mol_viewer_component(theme=cur_theme, component_id="qresfep-setup-mol-viewer", height="300px")],
            )

        if trigger_id in {"qresfep-validate-btn", "qresfep-export-btn"}:
            center_arg = (
                [float(cog_x), float(cog_y), float(cog_z)]
                if sphere_mode == "shared_cog" and None not in (cog_x, cog_y, cog_z)
                else None
            )
            compact_opt = True if compact_mode == "compact" else (False if compact_mode == "raw" else None)
            cleaned_scratch = (scratch_dir or "").strip() or None
            plan = validate_qresfep_setup_plan(
                structure_path=pdb_path or "",
                mutations=cur_muts,
                chain=cur_chain,
                force_field=ff or QRESFEP_FORCE_FIELD,
                cluster=cluster or "ILF_SERIAL",
                sphere_mode=sphere_mode or "per_mutation",
                radius=float(radius or 25.0),
                center=center_arg,
                neutralization_offset=float(nbo if nbo is not None else 3.0),
                tripeptide_flanks=flanks or "A",
                windows=int(windows or 25),
                sampling=sampling or "exponential",
                start=start_lambda or "1",
                timestep=timestep or "2fs",
                hmr_mass=float(hmr_mass or 0.0),
                fast_nonbond=None if fast_nonbond in (None, "default") else fast_nonbond,
                nb_precision=None if nb_precision in (None, "default") else nb_precision,
                temperature=setup_temp or "298",
                replicates=int(replicates or 10),
                production_steps=int(prod_steps or DEFAULT_PRODUCTION_STEPS),
                softcore_method=softcore or "standard",
                workdir=workdir or "./qresfep_run",
                compact_outputs=compact_opt,
                scratch_dir=cleaned_scratch,
                theme=cur_theme,
                user_clusters_path=user_clusters_path,
            )
            val_card = _render_setup_validation_box(html, plan)
            cli_txt = plan["cli_command"]
            if trigger_id == "qresfep-export-btn" and plan["ok"]:
                bundle = export_or_run_qresfep_setup(plan, action="export")
                cli_txt = (
                    f"# Exported cluster bundle -> {bundle['workdir']}\n"
                    f"# Files: mutations.txt, setup_resfep.sh, submit_all_qresfep.sh, qfep_project.json\n"
                    + cli_txt
                )
            mol_comp = build_mol_viewer_component(
                plan.get("mol_viewer_spec"),
                theme=cur_theme,
                component_id="qresfep-setup-mol-viewer",
                height="300px",
            )
            return (
                cur_chain_opts,
                cur_chain,
                cur_parse_status,
                cur_muts,
                cur_alascan_status,
                val_card,
                cli_txt,
                [mol_comp],
            )

        return (
            cur_chain_opts,
            cur_chain,
            cur_parse_status,
            cur_muts,
            cur_alascan_status,
            html.Div(),
            "# Ready.",
            [build_mol_viewer_component(theme=cur_theme, component_id="qresfep-setup-mol-viewer", height="300px")],
        )

    @app.callback(
        [
            Output("qresfep-triage-store", "data"),
            Output("qresfep-kpis-container", "children"),
            Output("qresfep-triage-table-container", "children"),
            Output("qresfep-mutation-dropdown", "options"),
            Output("qresfep-mutation-dropdown", "value"),
            Output("qresfep-heatmap-mol-container", "children"),
            Output("qresfep-heatmap-strip-graph", "figure"),
            Output("qresfep-stage-conv-graph", "figure"),
            Output("qresfep-ddg-bar-graph", "figure"),
            Output("qresfep-exp-scatter-graph", "figure"),
            Output("qresfep-resubmit-targets-checklist", "options"),
        ],
        [
            Input("md3-project-store", "data"),
            Input("qresfep-refresh-btn", "n_clicks"),
            Input("qresfep-mutation-dropdown", "value"),
            Input("qresfep-estimator-select", "value"),
            Input("qresfep-show-reps-check", "value"),
            Input("md3-theme-store", "data"),
        ],
        [
            State("qresfep-temperature-input", "value"),
            State("qresfep-exp-csv-input", "value"),
            State("qresfep-vmax-input", "value"),
            State("qresfep-triage-store", "data"),
        ],
    )
    def _update_mode_b(
        project_state: Optional[Mapping[str, Any]],
        refresh_clicks: Optional[int],
        selected_mut: Optional[str],
        estimator: Optional[str],
        show_reps_val: Optional[List[str]],
        theme: Optional[str],
        temperature: Optional[str],
        exp_csv: Optional[str],
        vmax_val: Optional[float],
        cached_summary: Optional[Mapping[str, Any]],
    ) -> Tuple[Any, ...]:
        cur_theme = theme or "light"
        triggered = getattr(callback_context, "triggered", None) or []
        trigger_id = triggered[0].get("prop_id", "").split(".", 1)[0] if triggered else ""

        need_reload = (
            not cached_summary
            or trigger_id in {"", "md3-project-store", "qresfep-refresh-btn", "qresfep-estimator-select"}
        )
        proj_path = str((project_state or {}).get("path") or (cached_summary or {}).get("project_dir") or "")

        if need_reload:
            summary = load_qresfep_project(
                proj_path,
                temperature=str(temperature or "298"),
                estimator=str(estimator or "dG_bar"),
                experimental_csv=exp_csv or None,
                use_cache=True,
            )
        else:
            summary = dict(cached_summary)

        rows = list(summary.get("triage_rows") or [])
        mut_options = [{"label": r["mutation"], "value": r["mutation"]} for r in rows]
        mut_names = [r["mutation"] for r in rows]
        active_mut = selected_mut if selected_mut in mut_names else (mut_names[0] if mut_names else None)
        mut_rec = (summary.get("mutations") or {}).get(active_mut) if active_mut else None

        heatmap = compute_3d_heatmap_colors(
            rows,
            pdb_path=summary.get("pdb_path"),
            vmax=float(vmax_val) if vmax_val else None,
            theme=cur_theme,
        )
        show_reps = bool(show_reps_val and "reps" in show_reps_val)
        resubmit_opts = [
            {"label": f" {r['mutation']} ({r['status']})", "value": r["mutation"]} for r in rows
        ]

        return (
            summary,
            _render_kpis(html, summary),
            _render_triage_table(html, rows),
            mut_options,
            active_mut,
            [_render_heatmap_mol_card(html, heatmap, theme=cur_theme)],
            build_heatmap_strip_figure(heatmap, theme=cur_theme),
            build_stage_convergence_figure(mut_rec, theme=cur_theme, show_replicates=show_reps),
            build_ddg_bar_figure(rows, theme=cur_theme, selected_mutation=active_mut),
            build_exp_scatter_figure(rows, theme=cur_theme),
            resubmit_opts,
        )

    @app.callback(
        Output("qresfep-resubmit-preview", "children"),
        [Input("qresfep-build-resubmit-btn", "n_clicks")],
        [
            State("qresfep-triage-store", "data"),
            State("qresfep-resubmit-targets-checklist", "value"),
            State("qresfep-resubmit-legs", "value"),
            State("qresfep-resubmit-strategy", "value"),
            State("qresfep-resubmit-mode", "value"),
            State("qresfep-resubmit-param", "value"),
            State("qresfep-resubmit-walltime", "value"),
            State("qresfep-resubmit-outpath", "value"),
        ],
    )
    def _build_resubmit_preview(
        n_clicks: Optional[int],
        summary: Optional[Mapping[str, Any]],
        selected_muts: Optional[List[str]],
        legs: Optional[List[str]],
        strategy: Optional[str],
        mode: Optional[str],
        param_val: Optional[float],
        walltime: Optional[str],
        out_path: Optional[str],
    ) -> str:
        if not n_clicks:
            return "# Select mutations and click Build resubmit_selected.sh."
        rows = list((summary or {}).get("triage_rows") or [])
        strat = str(strategy or "failed")
        extra_reps = int(param_val or 2) if strat == "extend_reps" else 2
        steps_val = int(param_val) if (strat == "extend_md" and param_val) else None
        out_clean = str(out_path).strip() if out_path and str(out_path).strip() else None
        plan = build_qresfep_resubmit_plan(
            rows,
            selected_mutations=selected_muts,
            legs=legs or ["protein", "tripeptide"],
            strategy=strat,
            mode=str(mode or "slurm"),
            extra_replicates=extra_reps,
            steps=steps_val,
            walltime=walltime or None,
            output_path=out_clean,
            apply_changes=bool(out_clean),
        )
        return str(plan.get("script_text") or "")


__all__ = ["build_qresfep_tab", "register_qresfep_callbacks"]
