"""QligFEP workbench tab (Mode A: Setup & Cluster Export | Mode B: Triage, CCC & Plots)."""

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from QligFEP.settings.settings import CLUSTER_DICT

from .. import get_dash_modules
from ..components.corr_plot import (
    build_correlation_figure,
    build_publication_figure,
    format_kpi_cards,
)
from ..components.edge_drawer import build_edge_drawer_component
from ..components.graph_view import build_perturbation_graph_component, format_signed_kcal
from ..components.mol_viewer import build_mol_viewer_component, build_mol_viewer_spec
from ..services.qligfep_service import (
    build_perturbation_network,
    compute_ligand_overview,
    export_qligfep_bundle,
    generate_qligfep_resubmit,
    load_qligfep_project,
    mutate_network_edge,
    preview_restraint_mapping_3d,
    recompute_with_exclusions,
)

try:
    import dash_ag_grid as dag
except ImportError:
    dag = None

TRIAGE_FILTERS = (
    ("all", "All"),
    ("needs_resubmit", "Needs Resubmission"),
    ("failed_reps", "Failed Replicates"),
    ("high_hysteresis", "High Hysteresis"),
    ("high_cycle_error", "High Cycle Error"),
    ("input_mismatch", "Input Mismatch"),
)


def filter_edge_triage_rows(edges: Sequence[Dict[str, Any]], filter_key: str = "all") -> List[Dict[str, Any]]:
    """Filter triage edge rows according to FEP+-style quick filter pills."""
    key = (filter_key or "all").lower()
    if key == "all":
        return list(edges)
    if key == "needs_resubmit":
        return [e for e in edges if e.get("needs_resubmit")]
    if key == "failed_reps":
        return [
            e
            for e in edges
            if (e.get("water_n_failed") or 0) > 0
            or (e.get("protein_n_failed") or 0) > 0
            or e.get("grade") in {"FAILED", "MISSING"}
        ]
    if key == "high_hysteresis":
        return [
            e
            for e in edges
            if e.get("max_hysteresis") is not None and float(e["max_hysteresis"]) > 0.5
        ]
    if key == "high_cycle_error":
        return [
            e
            for e in edges
            if e.get("worst_ccc") is not None and float(e["worst_ccc"]) > 1.0
        ]
    if key == "input_mismatch":
        return [e for e in edges if e.get("consistent") is False]
    return list(edges)


def format_edge_triage_rows(edges: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Format edge metrics for AG Grid / fallback triage table display."""
    rows = []  # type: List[Dict[str, Any]]
    for e in edges:
        rows.append(
            {
                "edge_id": e["edge_id"],
                "from": e["from"],
                "to": e["to"],
                "ddg_bar": "{0} ± {1:.2f}".format(
                    format_signed_kcal(e.get("ddg_bar")), e.get("ddg_bar_sem") or 0.0
                ),
                "ddg_ccc": "{0} ± {1:.2f}".format(
                    format_signed_kcal(e.get("ddg_ccc")), e.get("ddg_ccc_sem") or 0.0
                ),
                "ddg_exp": format_signed_kcal(e.get("ddg_exp")),
                "water_reps": "{0}/{1}".format(e.get("water_n_valid", 0), e.get("water_n_expected", 0)),
                "prot_reps": "{0}/{1}".format(e.get("protein_n_valid", 0), e.get("protein_n_expected", 0)),
                "water_hyst": "{0:.2f}".format(e["water_hysteresis"]) if e.get("water_hysteresis") is not None else "—",
                "prot_hyst": "{0:.2f}".format(e["protein_hysteresis"]) if e.get("protein_hysteresis") is not None else "—",
                "worst_ccc": "{0:.2f}".format(e["worst_ccc"]) if e.get("worst_ccc") is not None else "—",
                "consistent": e.get("consistency_status", "unverified"),
                "badge": e.get("badge", "○ Missing"),
                "color": e.get("color", "#8C97A9"),
                "grade": e.get("grade", "MISSING"),
                "needs_resubmit": bool(e.get("needs_resubmit")),
                "active": bool(e.get("active", True)),
            }
        )
    return rows


def build_ag_grid_column_defs() -> List[Dict[str, Any]]:
    """Return ``dash-ag-grid`` column definitions for the QligFEP triage table."""
    return [
        {"field": "from", "headerName": "From", "checkboxSelection": True, "headerCheckboxSelection": True, "sortable": True},
        {"field": "to", "headerName": "To", "sortable": True},
        {"field": "ddg_bar", "headerName": "ΔΔG (BAR ± SEM)", "sortable": True},
        {"field": "ddg_ccc", "headerName": "ΔΔG (CCC ± SEM)", "sortable": True},
        {"field": "ddg_exp", "headerName": "Exp ΔΔG", "sortable": True},
        {"field": "water_reps", "headerName": "Water Reps", "sortable": True},
        {"field": "prot_reps", "headerName": "Prot Reps", "sortable": True},
        {"field": "water_hyst", "headerName": "Water Hyst.", "sortable": True},
        {"field": "prot_hyst", "headerName": "Prot Hyst.", "sortable": True},
        {"field": "worst_ccc", "headerName": "Worst CCC", "sortable": True},
        {"field": "consistent", "headerName": "Input Match", "sortable": True},
        {"field": "badge", "headerName": "Status", "sortable": True},
    ]


def _render_triage_table(rows: Sequence[Dict[str, Any]], *, html: Any, dcc: Any) -> Any:
    """Render ``dash-ag-grid`` when installed or accessible MD³ HTML table fallback."""
    if dag is not None:
        return dag.AgGrid(
            id="qlig-triage-grid",
            rowData=list(rows),
            columnDefs=build_ag_grid_column_defs(),
            dashGridOptions={"rowSelection": "multiple"},
            style={"height": "360px", "width": "100%"},
        )

    header = html.Tr(
        [
            html.Th("Select"),
            html.Th("Edge"),
            html.Th("ΔΔG (BAR ± SEM)", className="md3-greek"),
            html.Th("ΔΔG (CCC ± SEM)", className="md3-greek"),
            html.Th("Exp ΔΔG", className="md3-greek"),
            html.Th("Water"),
            html.Th("Protein"),
            html.Th("Hyst. (W/P)"),
            html.Th("Worst CCC"),
            html.Th("Inputs"),
            html.Th("Status"),
        ]
    )
    body_rows = []
    for r in rows:
        body_rows.append(
            html.Tr(
                [
                    html.Td("☑" if r["needs_resubmit"] else "☐"),
                    html.Td("{0} → {1}".format(r["from"], r["to"])),
                    html.Td(r["ddg_bar"]),
                    html.Td(r["ddg_ccc"]),
                    html.Td(r["ddg_exp"]),
                    html.Td(r["water_reps"]),
                    html.Td(r["prot_reps"]),
                    html.Td("{0} / {1}".format(r["water_hyst"], r["prot_hyst"])),
                    html.Td(r["worst_ccc"]),
                    html.Td(r["consistent"]),
                    html.Td(
                        html.Span(
                            r["badge"],
                            style={
                                "color": r["color"],
                                "fontWeight": "700",
                            },
                        )
                    ),
                ]
            )
        )
    return html.Div(
        id="qlig-triage-grid",
        style={"overflowX": "auto"},
        children=[
            html.Table(
                style={"width": "100%", "borderCollapse": "collapse", "fontSize": "0.85rem"},
                children=[html.Thead(header), html.Tbody(body_rows)],
            )
        ],
    )


def _render_mode_a(
    *,
    theme: str,
    html: Any,
    dcc: Any,
) -> Any:
    """Build Mode A (Setup & Cluster Export) view for QligFEP."""
    cluster_opts = [{"label": c, "value": c} for c in CLUSTER_DICT]
    viewer_spec = build_mol_viewer_spec(theme=theme, sphere_radius=25.0)

    return html.Div(
        id="qlig-mode-a-panel",
        children=[
            html.Div(
                className="md3-card",
                children=[
                    html.Div(
                        className="md3-eyebrow",
                        children=[html.Span(className="md3-eyebrow-rule"), html.Span("1 · Protein & Sphere Prep")],
                    ),
                    html.Div(
                        style={"display": "flex", "gap": "10px", "flexWrap": "wrap", "marginBottom": "10px"},
                        children=[
                            dcc.Input(id="qlig-receptor-pdb", type="text", placeholder="receptor.pdb", className="md3-input"),
                            dcc.Input(id="qlig-sphere-center", type="text", placeholder="Center X,Y,Z or ref ligand", className="md3-input"),
                            dcc.Input(id="qlig-sphere-radius", type="number", value=25.0, className="md3-input", style={"width": "90px"}),
                            dcc.Input(id="qlig-cysbonds", type="text", placeholder="Cysbonds (-b)", className="md3-input", style={"width": "140px"}),
                            dcc.Input(id="qlig-wath", type="number", value=1.4, className="md3-input", style={"width": "90px"}),
                        ],
                    ),
                    build_mol_viewer_component(viewer_spec, theme=theme, component_id="qlig-setup-3d", height="240px"),
                ],
            ),
            html.Div(
                className="md3-card",
                children=[
                    html.Div(
                        className="md3-eyebrow",
                        children=[html.Span(className="md3-eyebrow-rule"), html.Span("2 · Ligand Overview & Map Builder")],
                    ),
                    html.Div(
                        style={"display": "flex", "gap": "10px", "flexWrap": "wrap", "marginBottom": "10px"},
                        children=[
                            dcc.Input(id="qlig-ligands-sdf", type="text", placeholder="ligands.sdf or SMILES list", className="md3-input", style={"minWidth": "240px"}),
                            dcc.Input(id="qlig-param-dir", type="text", placeholder=".lib/.prm folder", className="md3-input"),
                            dcc.Dropdown(
                                id="qlig-map-method",
                                options=[
                                    {"label": "MCS / RDKit", "value": "mcs"},
                                    {"label": "qlomap", "value": "qlomap"},
                                    {"label": "qkonnektor", "value": "qkonnektor"},
                                    {"label": "qmapfep", "value": "qmapfep"},
                                ],
                                value="mcs",
                                clearable=False,
                                style={"width": "180px"},
                            ),
                            html.Button("Build Overview & Map", id="qlig-build-map-btn", n_clicks=0, className="md3-btn"),
                        ],
                    ),
                    html.Div(
                        style={"display": "flex", "gap": "8px", "flexWrap": "wrap", "marginBottom": "8px"},
                        children=[
                            dcc.Input(id="qlig-edge-from", type="text", placeholder="Edge from", className="md3-input", style={"width": "120px"}),
                            dcc.Input(id="qlig-edge-to", type="text", placeholder="Edge to", className="md3-input", style={"width": "120px"}),
                            html.Button("Add Edge", id="qlig-add-edge-btn", n_clicks=0, className="md3-btn-secondary"),
                            html.Button("Delete Edge", id="qlig-del-edge-btn", n_clicks=0, className="md3-btn-secondary"),
                        ],
                    ),
                    html.Div(id="qlig-overview-container", children=[html.P("Load ligands to view 2D structures & FF readiness.", className="md3-caption")]),
                ],
            ),
            html.Div(
                className="md3-card",
                children=[
                    html.Div(
                        className="md3-eyebrow",
                        children=[html.Span(className="md3-eyebrow-rule"), html.Span("3 · Protocol & Cluster Bundle Export")],
                    ),
                    html.Div(
                        style={"display": "flex", "gap": "10px", "flexWrap": "wrap", "marginBottom": "10px"},
                        children=[
                            dcc.Dropdown(
                                id="qlig-ff",
                                options=[{"label": x, "value": x} for x in ("OPLS2015", "OPLS2005", "AMBER14sb")],
                                value="OPLS2015",
                                clearable=False,
                                style={"width": "150px"},
                            ),
                            dcc.Dropdown(
                                id="qlig-protocol",
                                options=[{"label": "Equilibrium", "value": "eq"}, {"label": "NEQ Switching", "value": "neq"}],
                                value="eq",
                                clearable=False,
                                style={"width": "160px"},
                            ),
                            dcc.Input(id="qlig-replicates", type="number", value=5, className="md3-input", style={"width": "80px"}),
                            dcc.Input(id="qlig-windows", type="number", value=11, className="md3-input", style={"width": "80px"}),
                            dcc.Dropdown(
                                id="qlig-timestep",
                                options=[{"label": x, "value": x} for x in ("1fs", "2fs", "3fs", "4fs")],
                                value="3fs",
                                clearable=False,
                                style={"width": "95px"},
                            ),
                            dcc.Dropdown(
                                id="qlig-cluster",
                                options=cluster_opts,
                                value="ILF_SERIAL" if "ILF_SERIAL" in CLUSTER_DICT else next(iter(CLUSTER_DICT)),
                                clearable=False,
                                style={"width": "170px"},
                            ),
                            dcc.Dropdown(
                                id="qlig-compact-outputs",
                                options=[
                                    {"label": "Cluster default", "value": "default"},
                                    {"label": "Compact outputs & zip logs (--compact-outputs)", "value": "compact"},
                                    {"label": "Keep all raw files (--no-compact-outputs)", "value": "raw"},
                                ],
                                value="default",
                                clearable=False,
                                style={"minWidth": "240px"},
                            ),
                            dcc.Input(
                                id="qlig-scratch-dir",
                                type="text",
                                value="",
                                placeholder="Cluster default (e.g. /scratch or $TMPDIR)",
                                className="md3-input",
                                style={"minWidth": "240px"},
                            ),
                            html.Button("Write Cluster Bundle", id="qlig-export-bundle-btn", n_clicks=0, className="md3-btn"),
                        ],
                    ),
                    html.Div(id="qlig-export-status", className="md3-note-rule", children=[html.P("Ready to generate 1.water/, 2.protein/, submit_all.sh, and qfep_project.json.")]),
                ],
            ),
        ],
    )


def _render_mode_b(
    project_payload: Dict[str, Any],
    *,
    theme: str,
    html: Any,
    dcc: Any,
) -> Any:
    """Build Mode B (Map, Triage Table, Edge Deep-Dive Drawer, Correlation Plots) view."""
    edges = project_payload.get("edges", [])
    nodes = project_payload.get("nodes", [])
    cycles = project_payload.get("cycles", [])

    edge_options = [
        {"label": "{0} ({1})".format(e["edge_id"], e["badge"]), "value": e["edge_id"]}
        for e in edges
    ]
    node_options = [{"label": n["node_id"], "value": n["node_id"]} for n in nodes]
    cycle_options = [
        {"label": "{0} | err={1}".format(c["cycle_label"], format_signed_kcal(c.get("closure_error"))), "value": idx}
        for idx, c in enumerate(cycles)
    ]

    default_edge_id = edges[0]["edge_id"] if edges else None
    default_edge_bundle = project_payload.get("raw_edges", {}).get(default_edge_id) if default_edge_id else None
    nodes_lookup = {n["node_id"]: n for n in nodes}

    fig_ddg, kpis_ddg = build_correlation_figure(project_payload, kind="ddg", estimator="CCC-BAR", theme=theme)
    fig_dg, kpis_dg = build_correlation_figure(project_payload, kind="dg", estimator="CCC-BAR", theme=theme)
    triage_rows = format_edge_triage_rows(edges)

    return html.Div(
        id="qlig-mode-b-panel",
        children=[
            # Top controls: edge/node exclusion + cycle selector + label toggle
            html.Div(
                className="md3-card",
                children=[
                    html.Div(
                        className="md3-eyebrow",
                        children=[html.Span(className="md3-eyebrow-rule"), html.Span("1 · Perturbation Map & Cycle Closure")],
                    ),
                    html.Div(
                        style={"display": "flex", "gap": "12px", "flexWrap": "wrap", "marginBottom": "10px", "alignItems": "center"},
                        children=[
                            dcc.Dropdown(
                                id="qlig-label-mode",
                                options=[
                                    {"label": "Label: Raw BAR ΔΔG", "value": "bar"},
                                    {"label": "Label: CCC ΔΔG", "value": "ccc"},
                                    {"label": "Label: Exp ΔΔG", "value": "exp"},
                                    {"label": "Label: Max Hysteresis", "value": "hysteresis"},
                                    {"label": "Label: Reps (ok/N)", "value": "reps"},
                                ],
                                value="bar",
                                clearable=False,
                                style={"width": "210px"},
                            ),
                            dcc.Dropdown(
                                id="qlig-cycle-select",
                                options=cycle_options,
                                value=None,
                                placeholder="Highlight basis cycle...",
                                style={"minWidth": "280px"},
                            ),
                            dcc.Dropdown(
                                id="qlig-exclude-edges",
                                options=edge_options,
                                value=[],
                                multi=True,
                                placeholder="Exclude edges (non-destructive)...",
                                style={"minWidth": "240px"},
                            ),
                            dcc.Dropdown(
                                id="qlig-exclude-nodes",
                                options=node_options,
                                value=[],
                                multi=True,
                                placeholder="Exclude nodes...",
                                style={"minWidth": "200px"},
                            ),
                        ],
                    ),
                    html.Div(
                        id="qlig-graph-container",
                        children=[
                            build_perturbation_graph_component(project_payload, label_mode="bar", theme=theme)
                        ],
                    ),
                ],
            ),
            # Triage Table & Batch Resubmission
            html.Div(
                className="md3-card",
                children=[
                    html.Div(
                        className="md3-eyebrow",
                        children=[html.Span(className="md3-eyebrow-rule"), html.Span("2 · Convergence Triage & Resubmission")],
                    ),
                    html.Div(
                        style={"display": "flex", "gap": "8px", "flexWrap": "wrap", "marginBottom": "10px", "alignItems": "center"},
                        children=[
                            dcc.RadioItems(
                                id="qlig-triage-filter",
                                options=[{"label": " " + lbl, "value": key} for key, lbl in TRIAGE_FILTERS],
                                value="all",
                                labelStyle={"display": "inline-block", "marginRight": "12px", "fontSize": "0.85rem"},
                            ),
                            dcc.Dropdown(
                                id="qlig-inspect-edge-select",
                                options=edge_options,
                                value=default_edge_id,
                                clearable=False,
                                style={"minWidth": "240px"},
                            ),
                        ],
                    ),
                    html.Div(id="qlig-triage-table-wrap", children=[_render_triage_table(triage_rows, html=html, dcc=dcc)]),
                    html.Div(
                        style={"display": "flex", "gap": "10px", "flexWrap": "wrap", "marginTop": "12px", "alignItems": "center"},
                        children=[
                            dcc.Dropdown(
                                id="qlig-resubmit-edges",
                                options=edge_options,
                                value=[e["edge_id"] for e in edges if e.get("needs_resubmit")],
                                multi=True,
                                placeholder="Select edges to resubmit...",
                                style={"minWidth": "260px"},
                            ),
                            dcc.Dropdown(
                                id="qlig-resubmit-strategy",
                                options=[
                                    {"label": "Re-run failed/missing replicates", "value": "failed"},
                                    {"label": "Add N extra replicates", "value": "extend_reps"},
                                    {"label": "Extend MD steps / adjust λ-windows", "value": "extend_md"},
                                ],
                                value="failed",
                                clearable=False,
                                style={"width": "260px"},
                            ),
                            dcc.Dropdown(
                                id="qlig-resubmit-mode",
                                options=[{"label": "SLURM sbatch", "value": "slurm"}, {"label": "Local bash", "value": "local"}],
                                value="slurm",
                                clearable=False,
                                style={"width": "140px"},
                            ),
                            dcc.Input(id="qlig-resubmit-extra-reps", type="number", value=2, className="md3-input", style={"width": "80px"}),
                            dcc.Input(id="qlig-resubmit-steps", type="number", placeholder="MD steps", className="md3-input", style={"width": "110px"}),
                            html.Button("Write resubmit_selected.sh", id="qlig-write-resubmit-btn", n_clicks=0, className="md3-btn"),
                        ],
                    ),
                    html.Pre(id="qlig-resubmit-preview", className="md3-log-pre", style={"marginTop": "10px"}, children="Select edges & click Write resubmit_selected.sh."),
                ],
            ),
            # Edge Deep-Dive Drawer
            build_edge_drawer_component(default_edge_bundle, nodes_lookup=nodes_lookup, theme=theme),
            # Correlation Plots & Publication Export
            html.Div(
                className="md3-card",
                children=[
                    html.Div(
                        className="md3-eyebrow",
                        children=[html.Span(className="md3-eyebrow-rule"), html.Span("4 · ΔΔG & ΔG Correlation Plots")],
                    ),
                    html.Div(
                        style={"display": "flex", "gap": "12px", "flexWrap": "wrap", "marginBottom": "10px", "alignItems": "center"},
                        children=[
                            dcc.Dropdown(
                                id="qlig-corr-estimator",
                                options=[{"label": x, "value": x} for x in ("CCC-BAR", "BAR", "OS", "Zwanzig", "NEQ-BAR")],
                                value="CCC-BAR",
                                clearable=False,
                                style={"width": "160px"},
                            ),
                            dcc.Checklist(
                                id="qlig-corr-options",
                                options=[
                                    {"label": " OLS fit", "value": "ols"},
                                    {"label": " Classification quadrants", "value": "quad"},
                                ],
                                value=["ols"],
                                labelStyle={"display": "inline-block", "marginRight": "12px", "fontSize": "0.85rem"},
                            ),
                            html.Button("Export Publication Figure (SVG / 300 DPI PNG)", id="qlig-pub-export-btn", n_clicks=0, className="md3-btn-secondary"),
                        ],
                    ),
                    html.Div(
                        id="qlig-kpi-strip",
                        style={"display": "flex", "gap": "10px", "flexWrap": "wrap", "marginBottom": "12px"},
                        children=format_kpi_cards(kpis_ddg, html=html),
                    ),
                    html.Div(
                        style={"display": "grid", "gridTemplateColumns": "repeat(auto-fit, minmax(420px, 1fr))", "gap": "12px"},
                        children=[
                            dcc.Graph(id="qlig-corr-ddg-plot", figure=fig_ddg),
                            dcc.Graph(id="qlig-corr-dg-plot", figure=fig_dg),
                        ],
                    ),
                    html.Div(id="qlig-pub-export-status", className="md3-caption"),
                ],
            ),
        ],
    )


def build_qligfep_tab(
    *,
    theme: str = "light",
    project_state: Optional[Dict[str, Any]] = None,
    mode: str = "analyze",
    **_: Any,
) -> Any:
    """Build the QligFEP tab (Mode A: Setup | Mode B: Analysis) matching shell registry contract."""
    dash_mods = get_dash_modules()
    dcc = dash_mods["dcc"]
    html = dash_mods["html"]

    wf = str((project_state or {}).get("workflow") or "qligfep")
    proj_path = (project_state or {}).get("resolved_root") or (project_state or {}).get("path") or ""
    if proj_path and Path(proj_path).is_dir() and wf in ("", "qligfep"):
        project_payload = load_qligfep_project(proj_path, use_cache=True)
    else:
        project_payload = {
            "project_root": proj_path,
            "nodes_meta": {},
            "depictions": {},
            "raw_edges": {},
            "edges": [],
            "nodes": [],
            "cycles": [],
            "ccc_summary": {},
        }

    # Slim JSON-serializable summary for dcc.Store (omit heavy raw_edges arrays from client store if needed)
    initial_network = {"method": "mcs", "nodes": [], "edges": []}

    return html.Div(
        id="qlig-tab-root",
        children=[
            dcc.Store(id="qlig-project-data-store", data=project_payload),
            dcc.Store(id="qlig-setup-network-store", data=initial_network),
            dcc.Store(id="qlig-active-mode-store", data=mode),
            html.Div(
                className="md3-card",
                style={"padding": "10px 16px"},
                children=[
                    dcc.RadioItems(
                        id="qlig-mode-tabs",
                        options=[
                            {"label": " Mode A: Setup & Cluster Export", "value": "setup"},
                            {"label": " Mode B: Load Results & Triage", "value": "analyze"},
                        ],
                        value=mode,
                        labelStyle={"display": "inline-block", "marginRight": "16px", "fontWeight": "700"},
                    )
                ],
            ),
            html.Div(
                id="qlig-mode-a-wrapper",
                style={"display": "block" if mode == "setup" else "none"},
                children=[_render_mode_a(theme=theme, html=html, dcc=dcc)],
            ),
            html.Div(
                id="qlig-mode-b-wrapper",
                style={"display": "block" if mode != "setup" else "none"},
                children=[_render_mode_b(project_payload, theme=theme, html=html, dcc=dcc)],
            ),
        ],
    )


def register_qligfep_callbacks(app: Any) -> None:
    """Register interactive Dash callbacks for QligFEP Mode A & Mode B."""
    dash_mods = get_dash_modules()
    Input = dash_mods["Input"]
    Output = dash_mods["Output"]
    State = dash_mods["State"]
    html = dash_mods["html"]
    dcc = dash_mods["dcc"]
    no_update = dash_mods["no_update"]

    @app.callback(
        [
            Output("qlig-project-data-store", "data"),
            Output("qlig-cycle-select", "options"),
            Output("qlig-exclude-edges", "options"),
            Output("qlig-exclude-nodes", "options"),
            Output("qlig-inspect-edge-select", "options"),
            Output("qlig-inspect-edge-select", "value"),
            Output("qlig-resubmit-edges", "options"),
            Output("qlig-resubmit-edges", "value"),
        ],
        [Input("md3-project-store", "data")],
    )
    def _sync_qligfep_from_project_store(project_state: Optional[Dict[str, Any]]) -> Tuple[Any, ...]:
        wf = str((project_state or {}).get("workflow") or "")
        proj_path = str((project_state or {}).get("resolved_root") or (project_state or {}).get("path") or "")
        if wf not in ("", "qligfep", "unknown") or not proj_path or not Path(proj_path).is_dir():
            return (no_update,) * 8

        payload = load_qligfep_project(proj_path, use_cache=True)
        edges = payload.get("edges", [])
        nodes = payload.get("nodes", [])
        cycles = payload.get("cycles", [])
        edge_options = [
            {"label": "{0} ({1})".format(e["edge_id"], e["badge"]), "value": e["edge_id"]}
            for e in edges
        ]
        node_options = [{"label": n["node_id"], "value": n["node_id"]} for n in nodes]
        cycle_options = [
            {"label": "{0} | err={1}".format(c["cycle_label"], format_signed_kcal(c.get("closure_error"))), "value": idx}
            for idx, c in enumerate(cycles)
        ]
        default_edge_id = edges[0]["edge_id"] if edges else None
        resubmit_vals = [e["edge_id"] for e in edges if e.get("needs_resubmit")]
        return (
            payload,
            cycle_options,
            edge_options,
            node_options,
            edge_options,
            default_edge_id,
            edge_options,
            resubmit_vals,
        )

    @app.callback(
        [Output("qlig-mode-a-wrapper", "style"), Output("qlig-mode-b-wrapper", "style")],
        [Input("qlig-mode-tabs", "value")],
    )
    def _switch_qlig_mode(selected_mode: Optional[str]) -> Tuple[Dict[str, str], Dict[str, str]]:
        if selected_mode == "setup":
            return {"display": "block"}, {"display": "none"}
        return {"display": "none"}, {"display": "block"}

    @app.callback(
        [
            Output("qlig-graph-container", "children"),
            Output("qlig-triage-table-wrap", "children"),
            Output("qlig-corr-ddg-plot", "figure"),
            Output("qlig-corr-dg-plot", "figure"),
            Output("qlig-kpi-strip", "children"),
        ],
        [
            Input("qlig-label-mode", "value"),
            Input("qlig-cycle-select", "value"),
            Input("qlig-exclude-edges", "value"),
            Input("qlig-exclude-nodes", "value"),
            Input("qlig-triage-filter", "value"),
            Input("qlig-corr-estimator", "value"),
            Input("qlig-corr-options", "value"),
            Input("qlig-project-data-store", "data"),
        ],
        [State("md3-theme-store", "data")],
    )
    def _update_mode_b_views(
        label_mode: Optional[str],
        cycle_idx: Optional[int],
        excl_edges: Optional[List[str]],
        excl_nodes: Optional[List[str]],
        triage_filter: Optional[str],
        estimator: Optional[str],
        corr_options: Optional[List[str]],
        project_payload: Optional[Dict[str, Any]],
        theme: Optional[str],
    ) -> Tuple[Any, Any, Any, Any, Any]:
        resolved_theme = theme or "light"
        payload = project_payload or {"nodes_meta": {}, "depictions": {}, "raw_edges": {}, "edges": [], "nodes": [], "cycles": []}
        recomputed = recompute_with_exclusions(
            payload,
            excluded_edges=excl_edges or (),
            excluded_nodes=excl_nodes or (),
        )
        cycles = recomputed.get("cycles", [])
        highlighted_cycle = (
            cycles[int(cycle_idx)]["cycle"]
            if cycle_idx is not None and 0 <= int(cycle_idx) < len(cycles)
            else None
        )
        graph_comp = build_perturbation_graph_component(
            recomputed,
            label_mode=label_mode or "bar",
            highlighted_cycle=highlighted_cycle,
            theme=resolved_theme,
        )
        filtered = filter_edge_triage_rows(recomputed.get("edges", []), triage_filter or "all")
        table_comp = _render_triage_table(format_edge_triage_rows(filtered), html=html, dcc=dcc)

        opts = set(corr_options or ())
        est = estimator or "CCC-BAR"
        fig_ddg, kpis_ddg = build_correlation_figure(
            recomputed,
            kind="ddg",
            estimator=est,
            show_ols="ols" in opts,
            show_quadrants="quad" in opts,
            theme=resolved_theme,
        )
        fig_dg, _ = build_correlation_figure(
            recomputed,
            kind="dg",
            estimator=est,
            show_ols="ols" in opts,
            show_quadrants="quad" in opts,
            theme=resolved_theme,
        )
        return graph_comp, table_comp, fig_ddg, fig_dg, format_kpi_cards(kpis_ddg, html=html)

    @app.callback(
        Output("qlig-edge-drawer", "children"),
        [Input("qlig-inspect-edge-select", "value"), Input("qlig-project-data-store", "data")],
        [State("md3-theme-store", "data")],
    )
    def _update_edge_drawer(
        edge_id: Optional[str],
        project_payload: Optional[Dict[str, Any]],
        theme: Optional[str],
    ) -> Any:
        payload = project_payload or {}
        edge_bundle = payload.get("raw_edges", {}).get(edge_id) if edge_id else None
        nodes_lookup = {n["node_id"]: n for n in payload.get("nodes", [])}
        comp = build_edge_drawer_component(edge_bundle, nodes_lookup=nodes_lookup, theme=theme or "light")
        return getattr(comp, "children", comp)

    @app.callback(
        Output("qlig-resubmit-preview", "children"),
        [Input("qlig-write-resubmit-btn", "n_clicks")],
        [
            State("qlig-project-data-store", "data"),
            State("qlig-resubmit-edges", "value"),
            State("qlig-resubmit-strategy", "value"),
            State("qlig-resubmit-mode", "value"),
            State("qlig-resubmit-extra-reps", "value"),
            State("qlig-resubmit-steps", "value"),
        ],
    )
    def _write_resubmit_callback(
        n_clicks: Optional[int],
        project_payload: Optional[Dict[str, Any]],
        selected_edges: Optional[List[str]],
        strategy: Optional[str],
        mode: Optional[str],
        extra_reps: Optional[int],
        steps: Optional[int],
    ) -> str:
        if not n_clicks:
            return "Select edges & click Write resubmit_selected.sh."
        if not project_payload or not project_payload.get("project_root"):
            return "No loaded QligFEP project directory."
        edges_to_run = selected_edges or [
            e["edge_id"] for e in project_payload.get("edges", []) if e.get("needs_resubmit")
        ]
        res = generate_qligfep_resubmit(
            project_payload,
            edges_to_run,
            strategy=strategy or "failed",
            mode=mode or "slurm",
            extra_replicates=int(extra_reps or 2),
            steps=int(steps) if steps else None,
        )
        return res["script_text"]

    @app.callback(
        Output("qlig-pub-export-status", "children"),
        [Input("qlig-pub-export-btn", "n_clicks")],
        [State("qlig-corr-ddg-plot", "figure")],
    )
    def _export_pub_figure(n_clicks: Optional[int], fig_dict: Optional[Dict[str, Any]]) -> str:
        if not n_clicks or not fig_dict:
            return ""
        import plotly.graph_objects as go

        pub = build_publication_figure(go.Figure(fig_dict))
        return "Prepared MD³ Publication Figure (white #FFFFFF, Arial, {0} traces).".format(len(pub.data))

    @app.callback(
        [Output("qlig-setup-network-store", "data"), Output("qlig-overview-container", "children")],
        [
            Input("qlig-build-map-btn", "n_clicks"),
            Input("qlig-add-edge-btn", "n_clicks"),
            Input("qlig-del-edge-btn", "n_clicks"),
        ],
        [
            State("qlig-ligands-sdf", "value"),
            State("qlig-param-dir", "value"),
            State("qlig-map-method", "value"),
            State("qlig-edge-from", "value"),
            State("qlig-edge-to", "value"),
            State("qlig-setup-network-store", "data"),
        ],
    )
    def _update_setup_map(
        n_build: Optional[int],
        n_add: Optional[int],
        n_del: Optional[int],
        lig_input: Optional[str],
        param_dir: Optional[str],
        method: Optional[str],
        edge_from: Optional[str],
        edge_to: Optional[str],
        current_network: Optional[Dict[str, Any]],
    ) -> Tuple[Dict[str, Any], Any]:
        net = current_network or {"method": method or "mcs", "nodes": [], "edges": []}
        ctx = dash_mods["callback_context"]
        trig = getattr(ctx, "triggered", None) or []
        trig_id = trig[0].get("prop_id", "").split(".")[0] if trig else ""

        if trig_id == "qlig-build-map-btn" and lig_input:
            if Path(lig_input).is_file():
                ov = compute_ligand_overview(lig_input, param_dir=param_dir or None)
            else:
                lig_items = [
                    {"name": "lig_{0}".format(i + 1), "smiles": s.strip()}
                    for i, s in enumerate(lig_input.split(","))
                    if s.strip()
                ]
                ov = compute_ligand_overview(lig_items, param_dir=param_dir or None)
            net = build_perturbation_network(ov, method=method or "mcs")
            summary = html.P("Overview ready: {0} ligand(s), {1} edge(s).".format(len(ov), len(net["edges"])))
            return net, summary

        if trig_id in {"qlig-add-edge-btn", "qlig-del-edge-btn"} and edge_from and edge_to:
            action = "add" if trig_id == "qlig-add-edge-btn" else "delete"
            net = mutate_network_edge(net, action, edge_from, edge_to)
            return net, html.P("Map updated: {0} edge(s).".format(len(net.get("edges", []))))

        return net, html.P("Load ligands to view 2D structures & FF readiness.", className="md3-caption")

    @app.callback(
        Output("qlig-export-status", "children"),
        [Input("qlig-export-bundle-btn", "n_clicks")],
        [
            State("md3-project-input", "value"),
            State("qlig-setup-network-store", "data"),
            State("qlig-ff", "value"),
            State("qlig-protocol", "value"),
            State("qlig-replicates", "value"),
            State("qlig-windows", "value"),
            State("qlig-timestep", "value"),
            State("qlig-cluster", "value"),
            State("qlig-compact-outputs", "value"),
            State("qlig-scratch-dir", "value"),
        ],
    )
    def _export_bundle_callback(
        n_clicks: Optional[int],
        project_dir: Optional[str],
        network: Optional[Dict[str, Any]],
        ff: Optional[str],
        protocol: Optional[str],
        replicates: Optional[int],
        windows: Optional[int],
        timestep: Optional[str],
        cluster: Optional[str],
        compact_mode: Optional[str] = None,
        scratch_dir: Optional[str] = None,
    ) -> Any:
        if not n_clicks:
            return [html.P("Ready to generate 1.water/, 2.protein/, submit_all.sh, and qfep_project.json.")]
        if not project_dir:
            return [html.P("Specify a Project Root path in the project bar first.")]
        compact_opt = True if compact_mode == "compact" else (False if compact_mode == "raw" else None)
        cleaned_scratch = (scratch_dir or "").strip() or None
        out = export_qligfep_bundle(
            project_dir,
            network or {"nodes": [], "edges": []},
            {
                "force_field": ff or "OPLS2015",
                "protocol": protocol or "eq",
                "replicates": int(replicates or 5),
                "windows": int(windows or 11),
                "timestep": timestep or "3fs",
                "cluster": cluster or "ILF_SERIAL",
                "compact_outputs": compact_opt,
                "scratch_dir": cleaned_scratch,
            },
            dry_run=True,
        )
        return [html.P("Exported QligFEP bundle to " + out["qfep_project_json"])]


__all__ = [
    "TRIAGE_FILTERS",
    "build_ag_grid_column_defs",
    "build_qligfep_tab",
    "filter_edge_triage_rows",
    "format_edge_triage_rows",
    "register_qligfep_callbacks",
]
