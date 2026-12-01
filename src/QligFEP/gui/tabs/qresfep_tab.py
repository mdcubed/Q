"""QresFEP Dash tab — Protein Residue Mutation FEP setup (Mode A) & diagnostics (Mode B).

Q-FEP GUI v2.0: only the active mode is rendered. Mode A uses labeled setting rows
with ON/OFF pill toggles (HMR 3.0 fs / 2.5 amu, Fast Nonbonded SIMD, Compact Outputs),
an "Advanced Overrides" ``<details>`` block, a ``↺ Reset 3D View`` preview card, and
the Smart HPC-vs-Local submit panel (direct ``sbatch`` on HPC, rsync guide locally).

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
from ..components.corr_plot import format_kpi_cards
from ..components.graph_view import QFEP_GRAPH_CONFIG
from ..components.home_views import (
    build_advanced_details,
    build_analysis_shell,
    build_export_fig_button,
    build_inspector_rows,
    build_membrane_prep_button,
    build_setting_row,
    build_submit_panel,
    build_toggle_switch,
    dispatch_submission,
    get_execution_environment,
    normalize_mode,
    render_dispatch_result,
    toggle_is_on,
)
from ..components.mol_viewer import build_mol_viewer_component, build_mol_viewer_spec
from ..reports import export_benchmark_csv, generate_qresfep_report
from ..services.qresfep_service import (
    QRESFEP_FORCE_FIELD,
    QRESFEP_FORCE_FIELDS,
    QRESFEP_PROTOCOLS,
    build_ddg_bar_figure,
    build_exp_scatter_figure,
    build_heatmap_strip_figure,
    build_qresfep_resubmit_plan,
    build_stage_convergence_figure,
    compute_3d_heatmap_colors,
    export_or_run_qresfep_setup,
    get_qresfep_protocol_defaults,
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
    cell_style = {
        "padding": "8px 10px",
        "borderBottom": "1px solid var(--md3-hairline)",
        "textAlign": "left",
        "fontSize": "0.86rem",
    }
    num_style = {**cell_style, "textAlign": "right", "fontVariantNumeric": "tabular-nums"}

    body_rows = []
    for row in triage_rows:
        ddg_txt = (
            f"{_fmt_val(row.get('ddg'), signed=True)} \u00b1 {_fmt_val(row.get('ddg_sem'))}"
            if row.get("ddg") is not None
            else "\u2014"
        )
        exp_txt = _fmt_val(row.get("exp_ddg"), signed=True)
        hyst_txt = (
            f"{row['max_hysteresis']:.2f} kcal/mol" if row.get("max_hysteresis") is not None else "\u2014"
        )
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
        ("Mutations", str(summary.get("n_mutations", 0)), "var(--text-heading)"),
        ("\u25cf Good", str(summary.get("n_good", 0)), "var(--good)"),
        ("\u25b2 Fair", str(summary.get("n_fair", 0)), "var(--warn)"),
        ("\u2715 Bad", str(summary.get("n_bad_or_failed", 0)), "var(--bad)"),
        ("\u25cb Missing", str(summary.get("n_missing", 0)), "var(--missing)"),
        ("RMSE / R (kcal/mol)", f"{rmse_txt} / {r_txt}", "var(--accent)"),
    ]
    children = [
        html.Div(
            style={
                "display": "grid",
                "gridTemplateColumns": "repeat(auto-fit, minmax(150px, 1fr))",
                "gap": "8px",
            },
            children=[
                html.Div(
                    className="md3-stat-chip",
                    style={"padding": "8px 12px"},
                    children=[
                        html.Div(label, className="md3-caption"),
                        html.Div(
                            val,
                            className="md3-num",
                            style={"fontSize": "var(--fs-title)", "fontWeight": "700", "color": color},
                        ),
                    ],
                )
                for label, val, color in items
            ],
        )
    ]
    boot = exp_metrics.get("bootstrap") or {}
    if int(boot.get("n") or 0) >= 2:
        children.append(
            html.Div(
                className="md3-kpi-strip",
                style={"marginTop": "10px"},
                children=format_kpi_cards(boot, html=html),
            )
        )
    return html.Div(children)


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
        badge_cls = (
            "md3-badge-good"
            if st == "ok"
            else ("md3-badge-fair" if st == "in_restrained_shell" else "md3-badge-bad")
        )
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
                    html.Td(
                        html.Span(st, className=f"md3-grade-badge {badge_cls}"), style={"padding": "5px 8px"}
                    ),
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
            html.Ul([html.Li(e, style={"color": "var(--bad)", "fontSize": "var(--fs-small)"}) for e in errors])
        )
    if warnings:
        children.append(
            html.Ul([html.Li(w, style={"color": "var(--warn)", "fontSize": "var(--fs-small)"}) for w in warnings])
        )
    if rows:
        children.append(
            html.Table(
                style={
                    "width": "100%",
                    "borderCollapse": "collapse",
                    "fontSize": "0.84rem",
                    "marginTop": "8px",
                },
                children=[
                    html.Thead(
                        html.Tr(
                            [
                                html.Th(
                                    c,
                                    style={
                                        "textAlign": "left",
                                        "padding": "5px 8px",
                                        "borderBottom": "1px solid var(--md3-rule)",
                                    },
                                )
                                for c in ("Mutation", "Sphere Center", "Max Reach", "Boundary", "Notes")
                            ]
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
                    html.Strong(
                        "Residue \u0394\u0394G Color Mapping (Teal=Stabilizing \u2212, Cream=0, Crimson=Destabilizing +): "
                    ),
                    html.Div(
                        chips
                        if chips
                        else [
                            html.Span(
                                "No finite residue \u0394\u0394G values mapped.", className="md3-caption"
                            )
                        ],
                        style={"marginTop": "6px", "display": "flex", "flexWrap": "wrap"},
                    ),
                ],
            ),
        ]
    )


def _qresfep_field(html: Any, label: str, control: Any, help_text: str = "") -> Any:
    children = [html.Div(label, className="md3-field-label"), control]
    if help_text:
        children.append(html.Span(help_text, className="md3-field-help"))
    return html.Div(className="md3-field", children=children)


def _default_compact_for_cluster(clusters: Mapping[str, Any], cluster_name: str) -> bool:
    return bool((clusters.get(cluster_name) or {}).get("COMPACT_OUTPUTS", False))


def _resolve_hmr_protocol(
    hmr_on: bool,
    timestep_override: Optional[str],
    hmr_mass_override: Optional[float],
) -> Tuple[str, float]:
    """Map the HMR toggle + Advanced Overrides onto ``(timestep, hmr_mass)``."""
    ts = str(timestep_override or "auto")
    if ts == "auto":
        ts = "3fs" if hmr_on else "2fs"
    if ts == "4fs":
        mass = float(hmr_mass_override) if hmr_mass_override not in (None, "") else 3.024
    elif hmr_on or ts == "3fs":
        mass = float(hmr_mass_override) if hmr_mass_override not in (None, "") else 2.5
    else:
        mass = 0.0
    return ts, mass


def _build_qresfep_mode_a(
    html: Any,
    dcc: Any,
    *,
    theme: str,
    user_path: Optional[Union[Path, str]],
    env: Mapping[str, Any],
) -> List[Any]:
    clusters = get_all_profiles(user_path=user_path)
    cluster_options = [
        {"label": f"{name} ({cfg.get('_source', 'builtin')})", "value": name}
        for name, cfg in clusters.items()
    ]
    default_cluster = "ILF_SERIAL" if "ILF_SERIAL" in clusters else next(iter(clusters), "LOCAL")
    full = {"width": "100%"}

    structure_card = html.Div(
        className="md3-card",
        children=[
            html.H3("1 \u00b7 Structure & Chain"),
            html.Div(
                style={"display": "flex", "gap": "10px", "flexWrap": "wrap", "alignItems": "flex-end"},
                children=[
                    html.Div(
                        style={"flex": "2 1 300px"},
                        children=[
                            _qresfep_field(
                                html,
                                "Prepared Protein PDB",
                                dcc.Input(
                                    id="qresfep-setup-pdb-input",
                                    type="text",
                                    value="",
                                    placeholder="/path/to/protein_prepared.pdb",
                                    className="md3-input",
                                    style=full,
                                ),
                            )
                        ],
                    ),
                    html.Div(
                        style={"flex": "0 1 130px"},
                        children=[
                            _qresfep_field(
                                html,
                                "Mutation Chain",
                                dcc.Dropdown(
                                    id="qresfep-chain-select",
                                    options=[{"label": "Chain A", "value": "A"}],
                                    value="A",
                                    clearable=False,
                                ),
                            )
                        ],
                    ),
                    html.Button(
                        "Parse PDB", id="qresfep-parse-pdb-btn", n_clicks=0, className="md3-btn-secondary"
                    ),
                    build_membrane_prep_button("qresfep"),
                ],
            ),
            html.Div(
                id="qresfep-pdb-parse-status",
                className="md3-caption",
                style={"marginTop": "6px"},
                children="Load a prepared PDB to inspect chains and anchor ligands.",
            ),
        ],
    )

    mutations_card = html.Div(
        className="md3-card",
        children=[
            html.H3("2 \u00b7 Mutations & Alanine Scan"),
            html.Div(
                className="md3-form-grid",
                style={"alignItems": "end"},
                children=[
                    _qresfep_field(
                        html,
                        "Scan Anchor",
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
                    ),
                    _qresfep_field(
                        html,
                        "Anchor Resname / Position",
                        dcc.Input(
                            id="qresfep-alascan-anchor-target",
                            type="text",
                            value="",
                            placeholder="e.g. LIG or 150",
                            className="md3-input",
                            style=full,
                        ),
                    ),
                    _qresfep_field(
                        html,
                        "Distance Cutoff (\u00c5)",
                        dcc.Input(
                            id="qresfep-alascan-cutoff",
                            type="number",
                            value=5.0,
                            min=1.0,
                            max=30.0,
                            step=0.5,
                            className="md3-input",
                            style=full,
                        ),
                    ),
                    _qresfep_field(
                        html,
                        "Also Scan",
                        dcc.Checklist(
                            id="qresfep-alascan-options",
                            options=[
                                {"label": " GLY", "value": "gly"},
                                {"label": " PRO", "value": "pro"},
                            ],
                            value=[],
                            labelStyle={
                                "display": "inline-block",
                                "marginRight": "12px",
                                "fontSize": "0.86rem",
                            },
                        ),
                    ),
                ],
            ),
            html.Div(
                style={"display": "flex", "gap": "10px", "alignItems": "center", "marginTop": "10px"},
                children=[
                    html.Button(
                        "Run Alanine Scan",
                        id="qresfep-alascan-btn",
                        n_clicks=0,
                        className="md3-btn-secondary",
                    ),
                    html.Div(
                        id="qresfep-alascan-status",
                        className="md3-caption",
                        children="Finds every residue within the cutoff of the ligand/site.",
                    ),
                ],
            ),
            html.Div(
                style={"marginTop": "12px"},
                children=[
                    _qresfep_field(
                        html,
                        "Mutations",
                        dcc.Textarea(
                            id="qresfep-mutations-text",
                            value="LEU39ALA\nSER44ALA",
                            className="md3-input",
                            style={
                                "width": "100%",
                                "minHeight": "96px",
                                "fontFamily": "var(--md3-font-mono)",
                            },
                        ),
                        "One per line or space-separated, e.g. LEU39ALA SER44ALA.",
                    )
                ],
            ),
        ],
    )

    sphere_card = html.Div(
        className="md3-card",
        children=[
            html.H3("3 \u00b7 Sphere Boundary"),
            dcc.RadioItems(
                id="qresfep-sphere-mode",
                options=[
                    {"label": " Per-mutation CB/HA3 sphere", "value": "per_mutation"},
                    {"label": " Shared -cog sphere (binding site)", "value": "shared_cog"},
                ],
                value="per_mutation",
                labelStyle={"display": "inline-block", "marginRight": "16px", "fontSize": "0.88rem"},
            ),
            html.Div(
                className="md3-form-grid",
                style={"marginTop": "10px", "gridTemplateColumns": "repeat(auto-fit, minmax(110px, 1fr))"},
                children=[
                    _qresfep_field(
                        html,
                        "Center X",
                        dcc.Input(
                            id="qresfep-cog-x",
                            type="number",
                            placeholder="X",
                            className="md3-input",
                            style=full,
                        ),
                    ),
                    _qresfep_field(
                        html,
                        "Center Y",
                        dcc.Input(
                            id="qresfep-cog-y",
                            type="number",
                            placeholder="Y",
                            className="md3-input",
                            style=full,
                        ),
                    ),
                    _qresfep_field(
                        html,
                        "Center Z",
                        dcc.Input(
                            id="qresfep-cog-z",
                            type="number",
                            placeholder="Z",
                            className="md3-input",
                            style=full,
                        ),
                    ),
                    _qresfep_field(
                        html,
                        "Radius (\u00c5)",
                        dcc.Input(
                            id="qresfep-radius",
                            type="number",
                            value=25.0,
                            min=10.0,
                            max=60.0,
                            step=1.0,
                            className="md3-input",
                            style=full,
                        ),
                    ),
                    _qresfep_field(
                        html,
                        "Neutralization Offset (\u00c5)",
                        dcc.Input(
                            id="qresfep-nbo",
                            type="number",
                            value=3.0,
                            min=0.0,
                            max=10.0,
                            step=0.5,
                            className="md3-input",
                            style=full,
                        ),
                    ),
                ],
            ),
        ],
    )

    preview_card = html.Div(
        className="md3-card",
        children=[
            html.Div(
                className="md3-viewer-header",
                children=[
                    html.H4("3D Mutation-Site Preview"),
                    html.Button(
                        "\u21ba Reset 3D View",
                        id="qresfep-setup-mol-reset-btn",
                        n_clicks=0,
                        className="md3-reset-btn",
                        title="Re-centre and re-fit the 3D camera",
                    ),
                ],
            ),
            html.Div(
                id="qresfep-setup-mol-container",
                children=[
                    html.Div(
                        key="qresfep-setup-mol-0",
                        children=[
                            build_mol_viewer_component(
                                theme=theme, component_id="qresfep-setup-mol-viewer", height="300px"
                            )
                        ],
                    )
                ],
            ),
        ],
    )

    validation_card = html.Div(
        className="md3-card",
        children=[
            html.H4("Validation & CLI Preview"),
            html.Div(id="qresfep-setup-validation-output"),
            html.Pre(
                id="qresfep-setup-cli-preview",
                className="md3-log-pre",
                children="# Click Validate or Generate to preview the setup_resFEP command & bundle.",
            ),
        ],
    )

    settings_card = html.Div(
        className="md3-card",
        children=[
            html.H3("Simulation Settings"),
            build_setting_row(
                "Force Field",
                "Protein force field used for both legs.",
                dcc.Dropdown(
                    id="qresfep-ff",
                    options=[{"label": f, "value": f} for f in QRESFEP_FORCE_FIELDS],
                    value=QRESFEP_FORCE_FIELD,
                    clearable=False,
                ),
                wide=True,
            ),
            build_setting_row(
                "Protocol Preset",
                "QresFEP-2 (-w 50 -s sigmoidal -t Z), Manuscript, or Custom.",
                dcc.Dropdown(
                    id="qresfep-protocol-preset",
                    options=[
                        {"label": meta["label"], "value": key}
                        for key, meta in QRESFEP_PROTOCOLS.items()
                    ],
                    value="custom",
                    clearable=False,
                ),
                wide=True,
            ),
            build_setting_row(
                "Timestep / HMR",
                "4.0 fs HMR auto-defaults CSVR thermostat + 100 fs.",
                dcc.Dropdown(
                    id="qresfep-timestep",
                    options=[
                        {"label": "Auto (from HMR)", "value": "auto"},
                        {"label": "1.0 fs", "value": "1fs"},
                        {"label": "2.0 fs", "value": "2fs"},
                        {"label": "3.0 fs HMR", "value": "3fs"},
                        {"label": "4.0 fs HMR (CSVR + skin 1.5 A)", "value": "4fs"},
                    ],
                    value="auto",
                    clearable=False,
                ),
                wide=True,
            ),
            build_setting_row(
                "Thermostat",
                "Temperature coupling algorithm (auto CSVR for 4.0 fs HMR).",
                dcc.Dropdown(
                    id="qresfep-thermostat",
                    options=[
                        {"label": "berendsen", "value": "berendsen"},
                        {"label": "csvr", "value": "csvr"},
                    ],
                    value="berendsen",
                    clearable=False,
                ),
                wide=True,
            ),
            build_setting_row(
                "tau_t (fs)",
                "Thermostat relaxation time (default 100 fs for CSVR).",
                dcc.Input(
                    id="qresfep-tau-t",
                    type="number",
                    value=None,
                    min=1.0,
                    placeholder="auto",
                    className="md3-input",
                    style={"width": "100px"},
                ),
            ),
            build_setting_row(
                "Cluster Profile",
                "Slurm preset (Settings \u2192 Cluster Profiles to edit).",
                dcc.Dropdown(
                    id="qresfep-cluster", options=cluster_options, value=default_cluster, clearable=False
                ),
                wide=True,
            ),
            build_setting_row(
                "HMR (3.0 fs / 2.5 amu)",
                "Hydrogen mass repartitioning for a 3 fs timestep.",
                build_toggle_switch("qresfep-hmr-toggle", value=False),
            ),
            build_setting_row(
                "Fast Nonbonded SIMD",
                "Q6 vectorised nonbonded kernel (off = engine default).",
                build_toggle_switch("qresfep-fast-nonbond-toggle", value=False),
            ),
            build_setting_row(
                "Compact Outputs & Archive Logs",
                "Prune intermediate files and zip logs after each run.",
                build_toggle_switch(
                    "qresfep-compact-toggle", value=_default_compact_for_cluster(clusters, default_cluster)
                ),
            ),
            build_setting_row(
                "Replicates",
                "Independent seeds per mutation leg.",
                dcc.Input(
                    id="qresfep-replicates",
                    type="number",
                    value=10,
                    min=1,
                    className="md3-input",
                    style={"width": "90px"},
                ),
            ),
            build_setting_row(
                "\u03bb-Windows / Stage",
                "FEP windows for each of the two stages.",
                dcc.Input(
                    id="qresfep-windows",
                    type="number",
                    value=25,
                    min=2,
                    className="md3-input",
                    style={"width": "90px"},
                ),
            ),
            build_setting_row(
                "Temperature (K)",
                "Simulation temperature(s), space-separated.",
                dcc.Input(
                    id="qresfep-setup-temp",
                    type="text",
                    value="298",
                    className="md3-input",
                    style={"width": "90px"},
                ),
            ),
            build_setting_row(
                "Output Directory",
                "Where the bundle & FEP folders are written.",
                dcc.Input(
                    id="qresfep-setup-workdir",
                    type="text",
                    value="./qresfep_run",
                    className="md3-input",
                    style=full,
                ),
                wide=True,
            ),
            build_advanced_details(
                "Advanced Overrides",
                [
                    html.Div(
                        className="md3-form-grid",
                        style={"gridTemplateColumns": "repeat(auto-fit, minmax(140px, 1fr))"},
                        children=[
                            _qresfep_field(
                                html,
                                "HMR Mass (amu)",
                                dcc.Input(
                                    id="qresfep-hmr-mass",
                                    type="number",
                                    value=None,
                                    placeholder="2.5",
                                    min=0.0,
                                    step=0.1,
                                    className="md3-input",
                                    style=full,
                                ),
                            ),
                            _qresfep_field(
                                html,
                                "NB Precision",
                                dcc.Dropdown(
                                    id="qresfep-nb-precision",
                                    options=[
                                        {"label": "Engine Default", "value": "default"},
                                        {"label": "double", "value": "double"},
                                        {"label": "mixed", "value": "mixed"},
                                    ],
                                    value="default",
                                    clearable=False,
                                ),
                            ),
                            _qresfep_field(
                                html,
                                "Tripeptide Flanks",
                                dcc.Dropdown(
                                    id="qresfep-flanks",
                                    options=[{"label": x, "value": x} for x in ("A", "G", "X", "Z")],
                                    value="A",
                                    clearable=False,
                                ),
                            ),
                            _qresfep_field(
                                html,
                                "Sampling",
                                dcc.Dropdown(
                                    id="qresfep-sampling",
                                    options=[
                                        {"label": s, "value": s}
                                        for s in ("exponential", "linear", "sigmoidal", "reverse_exponential")
                                    ],
                                    value="exponential",
                                    clearable=False,
                                ),
                            ),
                            _qresfep_field(
                                html,
                                "Start \u03bb",
                                dcc.Dropdown(
                                    id="qresfep-start-lambda",
                                    options=[{"label": x, "value": x} for x in ("1", "0.5", "0")],
                                    value="1",
                                    clearable=False,
                                ),
                            ),
                            _qresfep_field(
                                html,
                                "Softcore",
                                dcc.Dropdown(
                                    id="qresfep-softcore",
                                    options=[
                                        {"label": s, "value": s} for s in ("standard", "gapsys", "beutler")
                                    ],
                                    value="standard",
                                    clearable=False,
                                ),
                            ),
                            _qresfep_field(
                                html,
                                "Production Steps",
                                dcc.Input(
                                    id="qresfep-prod-steps",
                                    type="number",
                                    value=DEFAULT_PRODUCTION_STEPS,
                                    min=100,
                                    className="md3-input",
                                    style=full,
                                ),
                            ),
                            _qresfep_field(
                                html,
                                "Node-Local Scratch",
                                dcc.Input(
                                    id="qresfep-scratch-dir",
                                    type="text",
                                    value="",
                                    placeholder="cluster default",
                                    className="md3-input",
                                    style=full,
                                ),
                            ),
                        ],
                    )
                ],
            ),
        ],
    )

    submit_card = html.Div(
        className="md3-card",
        children=[
            html.Div(
                className="md3-card-title-row",
                children=[
                    html.H3("Generate & Submit"),
                    html.Button(
                        "Validate Series & Boundary",
                        id="qresfep-validate-btn",
                        n_clicks=0,
                        className="md3-btn-secondary",
                    ),
                ],
            ),
            build_submit_panel(
                "qresfep",
                dict(env),
                primary_id="qresfep-export-btn",
                write_only_id="qresfep-write-only-btn",
                guide_id="qresfep-submit-guide",
                bundle_hint="./qresfep_run",
            ),
        ],
    )

    return [
        html.Div(
            className="md3-panel-header",
            children=[
                html.H2("QresFEP \u00b7 Mutation Series Setup"),
                html.Span(
                    "Mode A \u2014 structure, mutations, protocol & Slurm bundle", className="md3-caption"
                ),
            ],
        ),
        html.Div(
            className="md3-two-col",
            children=[
                html.Div(
                    className="md3-col-main",
                    children=[structure_card, mutations_card, sphere_card, preview_card, validation_card],
                ),
                html.Div(className="md3-col-side", children=[settings_card, submit_card]),
            ],
        ),
    ]


def _build_qresfep_mode_b(
    html: Any,
    dcc: Any,
    *,
    theme: str,
    project_state: Optional[Mapping[str, Any]],
) -> List[Any]:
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
    full = {"width": "100%"}

    exp_metrics = initial_summary.get("experimental_metrics") or {}
    inspector_rows = [
        ("Project", Path(proj_dir).name if proj_dir else "Unloaded"),
        ("Mutations", str(initial_summary.get("n_mutations", 0))),
        ("● Good", str(initial_summary.get("n_good", 0))),
        ("▲ Fair", str(initial_summary.get("n_fair", 0))),
        ("✕ Bad", str(initial_summary.get("n_bad_or_failed", 0))),
        ("Selected", str(initial_mut or "\u2014")),
        (
            "RMSE (kcal/mol)",
            f"{exp_metrics['rmse']:.2f}" if exp_metrics.get("rmse") is not None else "\u2014",
        ),
    ]

    main_sections = [
        html.Section(
            id="qresfep-sec-overview",
            className="md3-card",
            children=[
                html.Div(
                    className="md3-form-grid",
                    style={
                        "alignItems": "end",
                        "gridTemplateColumns": "repeat(auto-fit, minmax(170px, 1fr))",
                    },
                    children=[
                        _qresfep_field(
                            html,
                            "Temperature Subdir",
                            dcc.Input(
                                id="qresfep-temperature-input",
                                type="text",
                                value="298",
                                className="md3-input",
                                style=full,
                            ),
                        ),
                        _qresfep_field(
                            html,
                            "Estimator",
                            dcc.Dropdown(
                                id="qresfep-estimator-select",
                                options=[
                                    {"label": "dG_bar (BAR)", "value": "dG_bar"},
                                    {"label": "MBAR", "value": "mbar"},
                                    {"label": "dG (Zwanzig Avg)", "value": "dG"},
                                    {"label": "dG_forward", "value": "dG_forward"},
                                    {"label": "dG_reverse", "value": "dG_reverse"},
                                ],
                                value="dG_bar",
                                clearable=False,
                            ),
                        ),
                        _qresfep_field(
                            html,
                            "Experimental CSV (optional)",
                            dcc.Input(
                                id="qresfep-exp-csv-input",
                                type="text",
                                value="",
                                placeholder="/path/to/experimental.csv",
                                className="md3-input",
                                style=full,
                            ),
                        ),
                        _qresfep_field(
                            html,
                            "Heatmap Cap \u00b1Vmax",
                            dcc.Input(
                                id="qresfep-vmax-input",
                                type="number",
                                value=3.0,
                                min=0.5,
                                step=0.5,
                                className="md3-input",
                                style=full,
                            ),
                        ),
                        html.Button(
                            "Refresh Results", id="qresfep-refresh-btn", n_clicks=0, className="md3-btn"
                        ),
                    ],
                ),
                html.Div(
                    id="qresfep-kpis-container",
                    className="md3-card-section",
                    children=_render_kpis(html, initial_summary),
                ),
            ],
        ),
        html.Section(
            id="qresfep-sec-triage",
            className="md3-card",
            children=[
                html.H3("Mutation Triage"),
                html.Div(
                    id="qresfep-triage-table-container", children=_render_triage_table(html, initial_rows)
                ),
            ],
        ),
        html.Section(
            id="qresfep-sec-heatmap",
            className="md3-card",
            children=[
                html.Div(
                    className="md3-card-title-row",
                    children=[
                        html.H3("3D Protein \u0394\u0394G Heatmap"),
                        build_export_fig_button("qresfep-heatmap-strip-graph"),
                    ],
                ),
                html.Div(
                    id="qresfep-heatmap-mol-container",
                    children=_render_heatmap_mol_card(html, initial_heatmap, theme=theme),
                ),
                dcc.Graph(
                    id="qresfep-heatmap-strip-graph",
                    figure=build_heatmap_strip_figure(initial_heatmap, theme=theme),
                    config=QFEP_GRAPH_CONFIG,
                    style={"marginTop": "10px"},
                ),
            ],
        ),
        html.Section(
            id="qresfep-sec-convergence",
            className="md3-card",
            children=[
                html.Div(
                    className="md3-card-title-row",
                    children=[
                        html.H3("Stage-Split Forward/Reverse \u0394G(\u03bb) Convergence"),
                        html.Div(
                            style={"display": "flex", "gap": "12px", "alignItems": "center", "flexWrap": "wrap"},
                            children=[
                                dcc.Dropdown(
                                    id="qresfep-mutation-dropdown",
                                    options=[
                                        {"label": r["mutation"], "value": r["mutation"]} for r in initial_rows
                                    ],
                                    value=initial_mut,
                                    placeholder="Select mutation",
                                    clearable=False,
                                    style={"minWidth": "200px"},
                                ),
                                dcc.Checklist(
                                    id="qresfep-show-reps-check",
                                    options=[{"label": " Show replicates", "value": "reps"}],
                                    value=["reps"],
                                    labelStyle={"fontSize": "var(--fs-small)"},
                                ),
                                build_export_fig_button("qresfep-stage-conv-graph"),
                            ],
                        ),
                    ],
                ),
                dcc.Graph(
                    id="qresfep-stage-conv-graph",
                    figure=build_stage_convergence_figure(initial_mut_rec, theme=theme, show_replicates=True),
                    config=QFEP_GRAPH_CONFIG,
                ),
            ],
        ),
        html.Section(
            id="qresfep-sec-correlation",
            className="md3-card",
            children=[
                html.Div(
                    className="md3-card-title-row",
                    children=[
                        html.H3("\u0394\u0394G Comparison & Experimental Fit"),
                        html.Div(
                            style={"display": "flex", "gap": "8px", "flexWrap": "wrap"},
                            children=[
                                build_export_fig_button("qresfep-ddg-bar-graph", label="Export Bar"),
                                build_export_fig_button("qresfep-exp-scatter-graph", label="Export Fit"),
                                html.Button(
                                    "Export HTML Report",
                                    id="qresfep-export-html-btn",
                                    n_clicks=0,
                                    className="md3-btn-secondary",
                                ),
                                html.Button(
                                    "Export Benchmark CSV",
                                    id="qresfep-export-csv-btn",
                                    n_clicks=0,
                                    className="md3-btn-secondary",
                                ),
                            ],
                        ),
                    ],
                ),
                html.Div(id="qresfep-report-status", className="md3-caption"),
                html.Div(
                    style={
                        "display": "grid",
                        "gridTemplateColumns": "repeat(auto-fit, minmax(300px, 1fr))",
                        "gap": "16px",
                    },
                    children=[
                        html.Div(
                            className="md3-card-section",
                            children=[
                                dcc.Graph(
                                    id="qresfep-ddg-bar-graph",
                                    figure=build_ddg_bar_figure(
                                        initial_rows, theme=theme, selected_mutation=initial_mut
                                    ),
                                    config=QFEP_GRAPH_CONFIG,
                                )
                            ],
                        ),
                        html.Div(
                            className="md3-card-section",
                            children=[
                                dcc.Graph(
                                    id="qresfep-exp-scatter-graph",
                                    figure=build_exp_scatter_figure(initial_rows, theme=theme),
                                    config=QFEP_GRAPH_CONFIG,
                                )
                            ],
                        ),
                    ],
                ),
            ],
        ),
        html.Section(
            id="qresfep-sec-resubmit",
            className="md3-card",
            children=[
                html.H3("Targeted Stage Resubmission (resubmit_selected.sh)"),
                html.Div(
                    className="md3-form-grid",
                    style={
                        "alignItems": "end",
                        "gridTemplateColumns": "repeat(auto-fit, minmax(170px, 1fr))",
                    },
                    children=[
                        _qresfep_field(
                            html,
                            "Strategy",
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
                        ),
                        _qresfep_field(
                            html,
                            "Execution Mode",
                            dcc.Dropdown(
                                id="qresfep-resubmit-mode",
                                options=[
                                    {"label": "SLURM (sbatch --array=...)", "value": "slurm"},
                                    {"label": "Local Bash Loop", "value": "local"},
                                ],
                                value="slurm",
                                clearable=False,
                            ),
                        ),
                        _qresfep_field(
                            html,
                            "Legs",
                            dcc.Checklist(
                                id="qresfep-resubmit-legs",
                                options=[
                                    {"label": " protein", "value": "protein"},
                                    {"label": " tripeptide", "value": "tripeptide"},
                                ],
                                value=["protein", "tripeptide"],
                                labelStyle={
                                    "display": "inline-block",
                                    "marginRight": "10px",
                                    "fontSize": "0.86rem",
                                },
                            ),
                        ),
                        _qresfep_field(
                            html,
                            "Extra Reps / Steps",
                            dcc.Input(
                                id="qresfep-resubmit-param",
                                type="number",
                                value=2,
                                min=1,
                                className="md3-input",
                                style=full,
                            ),
                        ),
                        _qresfep_field(
                            html,
                            "Walltime (optional)",
                            dcc.Input(
                                id="qresfep-resubmit-walltime",
                                type="text",
                                value="",
                                placeholder="e.g. 0-12:00:00",
                                className="md3-input",
                                style=full,
                            ),
                        ),
                        _qresfep_field(
                            html,
                            "Output Script Path",
                            dcc.Input(
                                id="qresfep-resubmit-outpath",
                                type="text",
                                value="",
                                placeholder="blank = preview only",
                                className="md3-input",
                                style=full,
                            ),
                        ),
                    ],
                ),
                html.Div(
                    style={"marginTop": "10px"},
                    children=[
                        html.Div("Target Mutations", className="md3-field-label"),
                        dcc.Checklist(
                            id="qresfep-resubmit-targets-checklist",
                            options=[
                                {"label": f" {r['mutation']} ({r['status']})", "value": r["mutation"]}
                                for r in initial_rows
                            ],
                            value=[r["mutation"] for r in initial_rows if r.get("needs_resubmit")],
                            labelStyle={
                                "display": "inline-block",
                                "marginRight": "12px",
                                "fontSize": "0.86rem",
                            },
                        ),
                    ],
                ),
                html.Div(
                    style={"display": "flex", "gap": "10px", "marginTop": "10px"},
                    children=[
                        html.Button(
                            "Build resubmit_selected.sh",
                            id="qresfep-build-resubmit-btn",
                            n_clicks=0,
                            className="md3-btn",
                        )
                    ],
                ),
                html.Pre(
                    id="qresfep-resubmit-preview",
                    className="md3-log-pre",
                    children="# Select mutations and click Build resubmit_selected.sh.",
                ),
            ],
        ),
    ]
    sections = [
        {"id": "qresfep-sec-overview", "label": "Controls & KPIs"},
        {"id": "qresfep-sec-triage", "label": "Mutation Triage", "count": len(initial_rows)},
        {"id": "qresfep-sec-heatmap", "label": "3D Protein Heatmap"},
        {"id": "qresfep-sec-convergence", "label": "Stage Convergence"},
        {"id": "qresfep-sec-correlation", "label": "ddG Correlation"},
        {"id": "qresfep-sec-resubmit", "label": "Resubmission"},
    ]
    shell = build_analysis_shell(
        sections,
        main_sections,
        [build_inspector_rows(inspector_rows)],
        inspector_title="Mutation Inspector",
        shell_id="qresfep-analysis-shell",
    )
    return [
        dcc.Store(id="qresfep-triage-store", data=initial_summary),
        html.Div(
            className="md3-panel-header",
            children=[
                html.H2("QresFEP \u00b7 Mutation Triage & Diagnostics"),
                html.Span(
                    "Mode B \u2014 \u0394\u0394G heatmap, stage convergence & resubmission",
                    className="md3-caption",
                ),
            ],
        ),
        shell,
    ]


def build_qresfep_tab(
    *,
    theme: str = "light",
    project_state: Optional[Mapping[str, Any]] = None,
    default_mode: str = "analyze",
    user_path: Optional[Union[Path, str]] = None,
    mode: Optional[str] = None,
    hpc_backend: Any = None,
    **_: Any,
) -> Any:
    """Build the QresFEP workbench panel, rendering ONLY the active mode.

    ``mode`` (or legacy ``default_mode``) selects ``"setup"`` (Mode A: structure,
    mutations, labeled settings with ON/OFF toggles, Smart HPC-vs-Local submit) or
    ``"analyze"`` (Mode B: triage, 3D ΔΔG heatmap, convergence, resubmission). The
    inactive panel container is kept empty (and hidden) so stable IDs remain.
    """
    dash_mods = get_dash_modules()
    dcc = dash_mods["dcc"]
    html = dash_mods["html"]

    active_mode = normalize_mode(mode if mode is not None else default_mode)
    if active_mode == "setup":
        mode_a_children = _build_qresfep_mode_a(
            html, dcc, theme=theme, user_path=user_path, env=get_execution_environment(hpc_backend)
        )
        mode_b_children = []  # type: List[Any]
    else:
        mode_a_children = []
        mode_b_children = _build_qresfep_mode_b(html, dcc, theme=theme, project_state=project_state)

    return html.Div(
        id="qresfep-tab-root",
        children=[
            html.Div(
                id="qresfep-mode-a-panel",
                style={"display": "block"} if active_mode == "setup" else {"display": "none"},
                children=mode_a_children,
            ),
            html.Div(
                id="qresfep-mode-b-panel",
                style={"display": "block"} if active_mode != "setup" else {"display": "none"},
                children=mode_b_children,
            ),
        ],
    )


def _write_qresfep_submit_all(workdir: Union[str, Path]) -> Path:
    """Write ``submit_all.sh`` chaining ``setup_resfep.sh`` → ``submit_all_qresfep.sh``."""
    root = Path(workdir)
    path = root / "submit_all.sh"
    path.write_text(
        "#!/bin/bash\n"
        "# Generated by Q-FEP GUI: build every QresFEP mutation leg, then sbatch them all.\n"
        "set -euo pipefail\n"
        'cd "$(dirname "$0")"\n'
        "bash setup_resfep.sh\n"
        "bash submit_all_qresfep.sh\n",
        encoding="utf-8",
    )
    try:
        path.chmod(path.stat().st_mode | 0o111)
    except OSError:
        pass
    return path


def register_qresfep_callbacks(
    app: Any,
    *,
    user_clusters_path: Optional[Union[Path, str]] = None,
    hpc_backend: Any = None,
    job_runner: Any = None,
) -> None:
    """Register interactive QresFEP Mode A & Mode B callbacks on ``app`` (exactly 4 callbacks)."""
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
            Output("qresfep-submit-guide", "children"),
            Output("qresfep-setup-pdb-input", "value"),
            Output("qresfep-windows", "value"),
            Output("qresfep-sampling", "value"),
            Output("qresfep-flanks", "value"),
            Output("qresfep-prod-steps", "value"),
            Output("qresfep-thermostat", "value"),
            Output("qresfep-tau-t", "value"),
        ],
        [
            Input("qresfep-parse-pdb-btn", "n_clicks"),
            Input("qresfep-alascan-btn", "n_clicks"),
            Input("qresfep-validate-btn", "n_clicks"),
            Input("qresfep-export-btn", "n_clicks"),
            Input("qresfep-write-only-btn", "n_clicks"),
            Input("qresfep-setup-mol-reset-btn", "n_clicks"),
            Input("qresfep-protocol-preset", "value"),
            Input("qresfep-timestep", "value"),
            Input("md3-membrane-result-store", "data"),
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
            State("qresfep-hmr-mass", "value"),
            State("qresfep-fast-nonbond-toggle", "value"),
            State("qresfep-nb-precision", "value"),
            State("qresfep-setup-temp", "value"),
            State("qresfep-replicates", "value"),
            State("qresfep-prod-steps", "value"),
            State("qresfep-softcore", "value"),
            State("qresfep-setup-workdir", "value"),
            State("md3-theme-store", "data"),
            State("qresfep-compact-toggle", "value"),
            State("qresfep-scratch-dir", "value"),
            State("qresfep-hmr-toggle", "value"),
            State("qresfep-setup-mol-viewer-spec", "data"),
            State("qresfep-thermostat", "value"),
            State("qresfep-tau-t", "value"),
        ],
    )
    def _handle_mode_a(
        parse_clicks: Optional[int],
        alascan_clicks: Optional[int],
        val_clicks: Optional[int],
        exp_clicks: Optional[int],
        write_clicks: Optional[int],
        reset_clicks: Optional[int],
        protocol_preset: Optional[str] = None,
        timestep: Optional[str] = None,
        mem_result: Optional[Dict[str, Any]] = None,
        pdb_path: Optional[str] = None,
        chain_options: Optional[List[Dict[str, str]]] = None,
        chain_val: Optional[str] = None,
        parse_status: Any = None,
        mutations_text: Optional[str] = None,
        alascan_status: Any = None,
        anchor_mode: Optional[str] = None,
        anchor_target: Optional[str] = None,
        cutoff: Optional[float] = None,
        alascan_opts: Optional[List[str]] = None,
        sphere_mode: Optional[str] = None,
        cog_x: Optional[float] = None,
        cog_y: Optional[float] = None,
        cog_z: Optional[float] = None,
        radius: Optional[float] = None,
        nbo: Optional[float] = None,
        ff: Optional[str] = None,
        cluster: Optional[str] = None,
        flanks: Optional[str] = None,
        windows: Optional[int] = None,
        sampling: Optional[str] = None,
        start_lambda: Optional[str] = None,
        hmr_mass: Optional[float] = None,
        fast_nonbond_toggle: Any = None,
        nb_precision: Optional[str] = None,
        setup_temp: Optional[str] = None,
        replicates: Optional[int] = None,
        prod_steps: Optional[int] = None,
        softcore: Optional[str] = None,
        workdir: Optional[str] = None,
        theme: Optional[str] = None,
        compact_toggle: Any = None,
        scratch_dir: Optional[str] = None,
        hmr_toggle: Any = None,
        viewer_spec: Optional[Dict[str, Any]] = None,
        thermostat: Optional[str] = None,
        tau_t: Optional[float] = None,
    ) -> Tuple[Any, ...]:
        no_update = dash_mods["no_update"]
        cur_theme = theme or "light"
        cur_chain_opts = list(chain_options or [{"label": "Chain A", "value": "A"}])
        cur_chain = chain_val or "A"
        cur_muts = mutations_text or ""
        cur_parse_status = parse_status or ""
        cur_alascan_status = alascan_status or ""

        triggered = getattr(callback_context, "triggered", None) or []
        trigger_id = triggered[0].get("prop_id", "").split(".", 1)[0] if triggered else ""

        def _viewer(spec: Optional[Dict[str, Any]], nonce: Any = 0) -> List[Any]:
            return [
                html.Div(
                    key=f"qresfep-setup-mol-{nonce or 0}",
                    children=[
                        build_mol_viewer_component(
                            spec, theme=cur_theme, component_id="qresfep-setup-mol-viewer", height="300px"
                        )
                    ],
                )
            ]

        if trigger_id == "qresfep-protocol-preset":
            defaults = get_qresfep_protocol_defaults(protocol_preset or "custom")
            if defaults and protocol_preset in ("qresfep2", "manuscript"):
                return (no_update,) * 10 + (
                    defaults.get("windows", no_update),
                    defaults.get("sampling", no_update),
                    defaults.get("tripeptide_flanks", no_update),
                    defaults.get("production_steps", no_update),
                    no_update,
                    no_update,
                )
            return (no_update,) * 16

        if trigger_id == "qresfep-timestep":
            if timestep == "4fs":
                return (no_update,) * 14 + ("csvr", 100.0)
            return (no_update,) * 16

        if trigger_id == "md3-membrane-result-store":
            if isinstance(mem_result, dict) and mem_result.get("pdb_path") and mem_result.get("target_tab") == "qresfep":
                return (no_update,) * 9 + (str(mem_result["pdb_path"]),) + (no_update,) * 6
            return (no_update,) * 16

        if trigger_id == "qresfep-setup-mol-reset-btn":
            if not reset_clicks:
                return (no_update,) * 16
            return (no_update,) * 7 + (_viewer(viewer_spec, reset_clicks),) + (no_update,) * 8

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
                _viewer(None),
                no_update,
            ) + (no_update,) * 7

        if trigger_id == "qresfep-alascan-btn":
            try:
                opts_set = set(alascan_opts or [])
                anchor_xyz = (
                    [float(cog_x), float(cog_y), float(cog_z)]
                    if anchor_mode == "coords" and None not in (cog_x, cog_y, cog_z)
                    else None
                )
                anchor_pos = (
                    int(anchor_target)
                    if anchor_mode == "residue" and anchor_target and anchor_target.strip().isdigit()
                    else None
                )
                anchor_res = (
                    anchor_target.strip()
                    if anchor_mode == "ligand" and anchor_target and anchor_target.strip()
                    else None
                )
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
                "# Alanine scan complete \u2014 validate series next.",
                _viewer(None),
                no_update,
            ) + (no_update,) * 7

        if trigger_id in {"qresfep-validate-btn", "qresfep-export-btn", "qresfep-write-only-btn"}:
            center_arg = (
                [float(cog_x), float(cog_y), float(cog_z)]
                if sphere_mode == "shared_cog" and None not in (cog_x, cog_y, cog_z)
                else None
            )
            hmr_on = toggle_is_on(hmr_toggle)
            ts_val, mass_val = _resolve_hmr_protocol(hmr_on, timestep, hmr_mass)
            cleaned_scratch = (scratch_dir or "").strip() or None
            eff_thermostat = "csvr" if (ts_val == "4fs" and not thermostat) else (thermostat or None)
            eff_tau_t = float(tau_t) if tau_t not in (None, "") else (100.0 if eff_thermostat == "csvr" else None)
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
                protocol_preset=protocol_preset or "custom",
                tripeptide_flanks=flanks or "A",
                windows=int(windows or 25),
                sampling=sampling or "exponential",
                start=start_lambda or "1",
                timestep=ts_val,
                hmr_mass=mass_val,
                fast_nonbond="on" if toggle_is_on(fast_nonbond_toggle) else None,
                nb_precision=None if nb_precision in (None, "default") else nb_precision,
                thermostat=eff_thermostat,
                tau_t=eff_tau_t,
                temperature=setup_temp or "298",
                replicates=int(replicates or 10),
                production_steps=int(prod_steps or DEFAULT_PRODUCTION_STEPS),
                softcore_method=softcore or "standard",
                workdir=workdir or "./qresfep_run",
                compact_outputs=toggle_is_on(compact_toggle),
                scratch_dir=cleaned_scratch,
                theme=cur_theme,
                user_clusters_path=user_clusters_path,
            )
            val_card = _render_setup_validation_box(html, plan)
            cli_txt = plan["cli_command"]
            guide = no_update
            if trigger_id in {"qresfep-export-btn", "qresfep-write-only-btn"}:
                if plan["ok"]:
                    try:
                        bundle = export_or_run_qresfep_setup(plan, action="export")
                        _write_qresfep_submit_all(bundle["workdir"])
                        env = get_execution_environment(hpc_backend)
                        submit_now = trigger_id == "qresfep-export-btn" and bool(env.get("can_submit_now"))
                        result = dispatch_submission(
                            bundle["workdir"], backend=hpc_backend, runner=job_runner, submit_now=submit_now
                        )
                        guide = render_dispatch_result(result, bundle_dir=str(bundle["workdir"]))
                        cli_txt = (
                            f"# Bundle written -> {bundle['workdir']}\n"
                            "# Files: mutations.txt, setup_resfep.sh, submit_all_qresfep.sh, submit_all.sh, "
                            "qfep_project.json\n" + cli_txt
                        )
                    except Exception as exc:
                        guide = html.Span(
                            f"Bundle export failed: {exc}", className="md3-grade-badge md3-badge-bad"
                        )
                else:
                    guide = html.Span(
                        "\u2715 Fix the validation issues above before writing the bundle.",
                        className="md3-grade-badge md3-badge-bad",
                    )
            return (
                cur_chain_opts,
                cur_chain,
                cur_parse_status,
                cur_muts,
                cur_alascan_status,
                val_card,
                cli_txt,
                _viewer(plan.get("mol_viewer_spec")),
                guide,
            ) + (no_update,) * 7

        return (
            cur_chain_opts,
            cur_chain,
            cur_parse_status,
            cur_muts,
            cur_alascan_status,
            html.Div(),
            "# Ready.",
            _viewer(None),
            no_update,
        ) + (no_update,) * 7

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
            Output("qresfep-report-status", "children"),
        ],
        [
            Input("md3-project-store", "data"),
            Input("qresfep-refresh-btn", "n_clicks"),
            Input("qresfep-mutation-dropdown", "value"),
            Input("qresfep-estimator-select", "value"),
            Input("qresfep-show-reps-check", "value"),
            Input("md3-theme-store", "data"),
            Input("qresfep-export-html-btn", "n_clicks"),
            Input("qresfep-export-csv-btn", "n_clicks"),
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
        temperature: Optional[str] = None,
        exp_csv: Optional[str] = None,
        vmax_val: Optional[float] = None,
        cached_summary: Optional[Mapping[str, Any]] = None,
        export_html_clicks: Optional[int] = None,
        export_csv_clicks: Optional[int] = None,
    ) -> Tuple[Any, ...]:
        cur_theme = theme or "light"
        triggered = getattr(callback_context, "triggered", None) or []
        trigger_id = triggered[0].get("prop_id", "").split(".", 1)[0] if triggered else ""

        need_reload = not cached_summary or trigger_id in {
            "",
            "md3-project-store",
            "qresfep-refresh-btn",
            "qresfep-estimator-select",
        }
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

        report_status: Any = ""
        if trigger_id in ("qresfep-export-html-btn", "qresfep-export-csv-btn") and (export_html_clicks or export_csv_clicks):
            out_dir = Path(str(summary.get("project_dir") or Path.cwd())) / "reports"
            if trigger_id == "qresfep-export-html-btn":
                out_path = out_dir / "qresfep_benchmark_report.html"
                generate_qresfep_report(summary, theme=cur_theme, output_path=out_path)
                report_status = f"Exported offline HTML report to {out_path}"
            else:
                out_path = out_dir / "qresfep_benchmark_metrics.csv"
                export_benchmark_csv("qresfep", summary, output_path=out_path)
                report_status = f"Exported benchmark CSV to {out_path}"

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
        resubmit_opts = [{"label": f" {r['mutation']} ({r['status']})", "value": r["mutation"]} for r in rows]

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
            report_status,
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
