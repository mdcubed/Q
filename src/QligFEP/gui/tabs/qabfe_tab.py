"""QABFE Dash tab — Mode A (setup & 3D Boresch preview) and Mode B (cycle diagnostics & batch)."""

import json
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

from .. import get_dash_modules
from ..components.mol_viewer import build_mol_viewer_component, build_mol_viewer_spec
from ..services.qabfe_service import (
    GRADE_COLORS,
    GRADE_SYMBOLS,
    build_batch_correlation_figure,
    build_boresch_diagnostics_figure,
    build_cycle_component_table,
    build_cycle_waterfall_figure,
    build_mbar_overlap_figure,
    build_qabfe_resubmit_plan,
    build_stage_convergence_figure,
    export_qabfe_cluster_bundle,
    load_qabfe_batch,
    load_qabfe_run,
    preview_boresch_anchors,
)
from ..tabs.cluster_tab import get_all_profiles


def _badge_class(grade: str) -> str:
    return {
        "good": "md3-grade-badge md3-badge-good",
        "fair": "md3-grade-badge md3-badge-fair",
        "bad": "md3-grade-badge md3-badge-bad",
    }.get(grade, "md3-grade-badge md3-badge-missing")


def _render_qc_badge(html: Any, text: str, grade: str) -> Any:
    sym = GRADE_SYMBOLS.get(grade, "\u25cb")
    return html.Span(f"{sym} {text}", className=_badge_class(grade))


def _render_cycle_table(html: Any, rows: Sequence[Mapping[str, Any]]) -> Any:
    if not rows:
        return html.P("Load a QABFE run to inspect cycle components.", className="md3-caption")
    header = html.Tr(
        [
            html.Th("Component"),
            html.Th("Cycle Term"),
            html.Th("Raw \u0394G (kcal/mol)"),
            html.Th("Signed (kcal/mol)"),
            html.Th("SEM"),
            html.Th("Min O_adj"),
            html.Th("QC Status"),
        ]
    )
    body_rows = []
    for row in rows:
        raw_val = row.get("raw_dg_kcal")
        raw_str = "\u2014" if raw_val is None else f"{float(raw_val):+.3f}"
        signed_str = f"{float(row.get('signed_dg_kcal', 0.0)):+.3f}"
        sem_str = f"{float(row.get('sem_kcal', 0.0)):.3f}"
        ov_val = row.get("min_adjacent_overlap")
        ov_str = "\u2014" if ov_val is None else f"{float(ov_val):.4f}"
        grade = str(row.get("grade", "missing"))
        body_rows.append(
            html.Tr(
                [
                    html.Td(html.Code(str(row.get("component", "")))),
                    html.Td(str(row.get("cycle_label", "")), className="md3-greek"),
                    html.Td(raw_str),
                    html.Td(signed_str),
                    html.Td(sem_str),
                    html.Td(ov_str),
                    html.Td(_render_qc_badge(html, str(row.get("qc_badge", "PASS")), grade)),
                ]
            )
        )
    return html.Table(
        className="md3-table",
        style={"width": "100%", "borderCollapse": "collapse", "fontSize": "0.86rem"},
        children=[html.Thead(header), html.Tbody(body_rows)],
    )


def _render_batch_table(html: Any, batch_data: Mapping[str, Any]) -> Any:
    targets = batch_data.get("targets", []) or []
    if not targets:
        return html.P("No multi-ligand batch targets loaded.", className="md3-caption")
    header = html.Tr(
        [
            html.Th("Ligand / Dir"),
            html.Th("Protocol"),
            html.Th("Status"),
            html.Th("\u0394G_calc (kcal/mol)"),
            html.Th("SEM"),
            html.Th("\u0394G_exp"),
            html.Th("Residual"),
            html.Th("Stages"),
            html.Th("QC"),
        ]
    )
    body = []
    for row in targets:
        dg_c = row.get("dg_calc_kcal")
        sem = row.get("sem_kcal")
        dg_e = row.get("dg_exp_kcal")
        res = row.get("residual_kcal")
        grade = str(row.get("grade", "missing"))
        qc_txt = ", ".join(row.get("qc_flags", [])) or "PASS"
        body.append(
            html.Tr(
                [
                    html.Td(html.Strong(str(row.get("name", "")))),
                    html.Td(f"{row.get('protocol', 'eq')} / {row.get('mode', 'abfe')}"),
                    html.Td(str(row.get("status", ""))),
                    html.Td("\u2014" if dg_c is None else f"{float(dg_c):+.3f}"),
                    html.Td("\u2014" if sem is None else f"{float(sem):.3f}"),
                    html.Td("\u2014" if dg_e is None else f"{float(dg_e):+.3f}"),
                    html.Td("\u2014" if res is None else f"{float(res):+.3f}"),
                    html.Td(f"{row.get('n_stages_present', 0)} / {row.get('n_stages_expected', 0)}"),
                    html.Td(_render_qc_badge(html, qc_txt, grade)),
                ]
            )
        )
    return html.Table(
        className="md3-table",
        style={"width": "100%", "borderCollapse": "collapse", "fontSize": "0.85rem"},
        children=[html.Thead(header), html.Tbody(body)],
    )


def _render_boresch_preview_summary(html: Any, preview: Mapping[str, Any]) -> Any:
    eq = preview["boresch_params"]
    col = preview["collinearity_check"]
    grade = "good" if col["ok"] else "bad"
    badge_txt = (
        f"PASS (min margin {col['min_angle_margin_deg']:.1f}\u00b0)"
        if col["ok"]
        else f"COLLINEAR_RISK ({col['min_angle_margin_deg']:.1f}\u00b0)"
    )
    anchor_rows = []
    for item in [*preview["protein_anchors"], *preview["ligand_anchors"]]:
        anchor_rows.append(
            html.Li(
                f"{item['role']}: {item['resname']} {item['resseq']} {item['name']} (serial {item['serial']})"
            )
        )
    return html.Div(
        className="md3-note-rule",
        children=[
            html.Div(
                style={"display": "flex", "gap": "10px", "alignItems": "center", "flexWrap": "wrap"},
                children=[
                    _render_qc_badge(html, badge_txt, grade),
                    html.Span(
                        f"\u0394G_restr_bulk = {preview['dg_restr_on_bulk_kcal']:+.3f} kcal/mol "
                        f"(quadrature diff = {preview['numerical_abs_diff_kcal']:.4f} kcal/mol)",
                        className="md3-greek",
                    ),
                ],
            ),
            html.P(
                f"r0={eq['r0']:.2f} \u00c5 | \u03b8_A={eq['thA0_deg']:.1f}\u00b0 | "
                f"\u03b8_B={eq['thB0_deg']:.1f}\u00b0 | \u03c6=({eq['phA0_deg']:.1f}\u00b0, "
                f"{eq['phB0_deg']:.1f}\u00b0, {eq['phC0_deg']:.1f}\u00b0)",
                className="md3-caption",
            ),
            html.Ul(anchor_rows, style={"margin": "6px 0", "paddingLeft": "18px", "fontSize": "0.84rem"}),
            html.Pre(preview["q_line"], className="md3-log-pre"),
        ],
    )


def _stage_options_for_run(run_data: Mapping[str, Any]) -> Tuple[List[Dict[str, str]], Optional[str]]:
    protocol = str(run_data.get("protocol", "eq"))
    if protocol == "neq":
        legs = list((run_data.get("legs") or {}).keys())
        opts = [{"label": f"Leg: {leg}", "value": leg} for leg in legs]
        return opts, (legs[0] if legs else None)
    stages = list((run_data.get("stages") or {}).keys())
    opts = [{"label": st, "value": st} for st in stages]
    return opts, (stages[0] if stages else None)


def _resubmit_stage_choices(run_data: Mapping[str, Any]) -> List[Dict[str, str]]:
    protocol = str(run_data.get("protocol", "eq"))
    mode = str(run_data.get("mode", "abfe"))
    if protocol == "neq":
        candidates = ["water/water_coupled_eq", "water/forward", "water/reverse"]
        if mode != "hydration":
            candidates.extend(["complex/holo_eq", "complex/forward", "complex/reverse"])
    else:
        candidates = ["water/1.elec", "water/2.vdw"]
        if mode != "hydration":
            candidates.extend(["complex/1.restr", "complex/2.elec", "complex/3.vdw"])
    return [{"label": c, "value": c} for c in candidates]


def _labeled_input(
    html: Any,
    dcc: Any,
    label: str,
    comp_id: str,
    *,
    value: Any = "",
    input_type: str = "text",
    placeholder: str = "",
) -> Any:
    return html.Div(
        children=[
            html.Label(label, htmlFor=comp_id, style={"fontSize": "0.82rem", "fontWeight": "700"}),
            dcc.Input(
                id=comp_id,
                type=input_type,
                value=value,
                placeholder=placeholder,
                className="md3-input",
                style={"width": "100%", "boxSizing": "border-box"},
            ),
        ]
    )


def _labeled_dropdown(
    html: Any,
    dcc: Any,
    label: str,
    comp_id: str,
    options: Sequence[Mapping[str, Any]],
    *,
    value: Any,
    clearable: bool = False,
) -> Any:
    return html.Div(
        children=[
            html.Label(label, style={"fontSize": "0.82rem", "fontWeight": "700"}),
            dcc.Dropdown(
                id=comp_id,
                options=list(options),
                value=value,
                clearable=clearable,
            ),
        ]
    )


def build_qabfe_tab(
    *,
    theme: str = "light",
    project_state: Optional[Mapping[str, Any]] = None,
    mode: str = "analyze",
    user_path: Optional[Union[Path, str]] = None,
    **_: Any,
) -> Any:
    """Build the QABFE Dash tab covering Mode A (setup/3D preview) and Mode B (diagnostics)."""
    dash_mods = get_dash_modules()
    dcc = dash_mods["dcc"]
    html = dash_mods["html"]

    proj_path = str((project_state or {}).get("resolved_root") or (project_state or {}).get("path") or "")
    wf = str((project_state or {}).get("workflow") or "")
    profiles = get_all_profiles(user_path=user_path)
    cluster_options = [{"label": name, "value": name} for name in sorted(profiles)]
    default_cluster = "ILF_SERIAL" if "ILF_SERIAL" in profiles else next(iter(profiles), "ILF")

    initial_run: Dict[str, Any] = {}
    initial_batch: Dict[str, Any] = {}
    if proj_path and Path(proj_path).exists():
        if wf == "qabfe_batch":
            initial_batch = load_qabfe_batch(proj_path)
            first_name = next(iter(initial_batch.get("runs", {})), None)
            if first_name:
                initial_run = initial_batch["runs"][first_name]
        elif wf == "qabfe":
            initial_run = load_qabfe_run(proj_path)

    initial_view_mode = "setup" if mode == "setup" else "analyze"
    setup_style = {"display": "block"} if initial_view_mode == "setup" else {"display": "none"}
    analyze_style = {"display": "block"} if initial_view_mode == "analyze" else {"display": "none"}

    stage_opts, first_stage = _stage_options_for_run(initial_run)
    batch_opts = [
        {"label": f"{r['name']} ({r['status']})", "value": r["name"]}
        for r in (initial_batch.get("targets") or [])
    ]
    resubmit_opts = _resubmit_stage_choices(initial_run)

    waterfall_fig = (
        build_cycle_waterfall_figure(initial_run, theme=theme)
        if initial_run
        else build_cycle_waterfall_figure({"mode": "abfe", "protocol": "eq", "status": "empty"}, theme=theme)
    )
    overlap_fig = build_mbar_overlap_figure(initial_run, stage_key=first_stage, theme=theme)
    conv_fig = build_stage_convergence_figure(initial_run, stage_key=first_stage, leg=first_stage or "water", theme=theme)
    boresch_fig = build_boresch_diagnostics_figure(
        initial_run.get("boresch_logs", {}),
        boresch_params=initial_run.get("boresch_params"),
        theme=theme,
    )
    batch_fig = build_batch_correlation_figure(initial_batch, theme=theme)
    cycle_rows = build_cycle_component_table(initial_run) if initial_run else []

    viewer_spec = build_mol_viewer_spec(theme=theme, sphere_radius=25.0)
    mol_viewer = build_mol_viewer_component(viewer_spec, theme=theme, component_id="md3-qabfe-mol-viewer", height="340px")

    setup_panel = html.Div(
        id="md3-qabfe-setup-panel",
        style=setup_style,
        children=[
            html.Div(
                className="md3-card",
                children=[
                    html.H3("Mode A \u2014 ABFE & Hydration Setup"),
                    html.P(
                        "Configure equilibrium (MBAR/BAR) or non-equilibrium (NEQ-TI) QABFE jobs, "
                        "3D Boresch restraint anchors, HMR (3fs/4fs), and CPU-optimized Q6 inputs.",
                        className="md3-caption",
                    ),
                    html.Div(
                        style={
                            "display": "grid",
                            "gridTemplateColumns": "repeat(auto-fit, minmax(220px, 1fr))",
                            "gap": "10px",
                        },
                        children=[
                            _labeled_input(html, dcc, "Ligand Structure (.sdf / .pdb)", "md3-qabfe-ligand-path", placeholder="/path/to/ligand.sdf"),
                            _labeled_input(html, dcc, "Ligand PDB (optional)", "md3-qabfe-ligand-pdb", placeholder="auto <ligand>.pdb"),
                            _labeled_input(html, dcc, "Ligand .lib (optional)", "md3-qabfe-ligand-lib", placeholder="auto <ligand>.lib"),
                            _labeled_input(html, dcc, "Ligand .prm (optional)", "md3-qabfe-ligand-prm", placeholder="auto <ligand>.prm"),
                            _labeled_input(html, dcc, "Protein Complex PDB (for abfe)", "md3-qabfe-protein-pdb", placeholder="/path/to/protein.pdb"),
                            _labeled_input(html, dcc, "Water Sphere PDB (optional)", "md3-qabfe-water-pdb", placeholder="optional pre-solvated water.pdb"),
                            _labeled_input(html, dcc, "Trajectory (.dcd/.pdb, optional)", "md3-qabfe-trajectory-path", placeholder="optional anchor refinement traj"),
                            _labeled_input(html, dcc, "Output Bundle Directory", "md3-qabfe-out-dir", value="qabfe_run"),
                            _labeled_input(html, dcc, "Ligand Resname", "md3-qabfe-lig-resname", value="LIG"),
                            _labeled_input(html, dcc, "Cysbond Spec", "md3-qabfe-cysbond", value="auto"),
                            _labeled_input(html, dcc, "Sphere Center X Y Z (optional)", "md3-qabfe-center", placeholder="auto from ligand COM"),
                            _labeled_input(html, dcc, "Sphere Radius (\u00c5)", "md3-qabfe-sphere-radius", value=25.0, input_type="number"),
                        ],
                    ),
                    html.Hr(style={"borderColor": "var(--md3-hairline)", "margin": "14px 0"}),
                    html.Div(
                        style={
                            "display": "grid",
                            "gridTemplateColumns": "repeat(auto-fit, minmax(180px, 1fr))",
                            "gap": "10px",
                        },
                        children=[
                            _labeled_dropdown(
                                html, dcc, "Mode", "md3-qabfe-mode",
                                [{"label": "abfe (complex + water)", "value": "abfe"}, {"label": "hydration (water only)", "value": "hydration"}],
                                value="abfe",
                            ),
                            _labeled_dropdown(
                                html, dcc, "Protocol", "md3-qabfe-protocol",
                                [{"label": "eq (MBAR/BAR)", "value": "eq"}, {"label": "neq (NEQ-TI Crooks)", "value": "neq"}],
                                value="eq",
                            ),
                            _labeled_dropdown(
                                html, dcc, "Charge Mode", "md3-qabfe-charge-mode",
                                [{"label": m, "value": m} for m in ("auto", "coion", "pb", "none")],
                                value="auto",
                            ),
                            _labeled_dropdown(
                                html, dcc, "Softcore Method", "md3-qabfe-softcore",
                                [{"label": m, "value": m} for m in ("beutler", "gapsys")],
                                value="beutler",
                            ),
                            _labeled_dropdown(
                                html, dcc, "Force Field", "md3-qabfe-ff",
                                [{"label": ff, "value": ff} for ff in ("AMBER14sb", "OPLS2015", "OPLS2005", "OPLSAAM", "CHARMM36")],
                                value="AMBER14sb",
                            ),
                            _labeled_dropdown(
                                html, dcc, "Timestep", "md3-qabfe-timestep",
                                [
                                    {"label": "1fs", "value": "1fs"},
                                    {"label": "2fs (standard)", "value": "2fs"},
                                    {"label": "3fs (HMR Arm 2)", "value": "3fs"},
                                    {"label": "4fs (HMR)", "value": "4fs"},
                                ],
                                value="3fs",
                            ),
                            _labeled_input(html, dcc, "HMR Target Mass (amu)", "md3-qabfe-hmr-mass", value=2.5, input_type="number"),
                            _labeled_dropdown(
                                html, dcc, "Fast Nonbond", "md3-qabfe-fast-nonbond",
                                [{"label": "on", "value": "on"}, {"label": "off", "value": "off"}, {"label": "engine default", "value": ""}],
                                value="on",
                            ),
                            _labeled_dropdown(
                                html, dcc, "NB Precision", "md3-qabfe-nb-precision",
                                [{"label": "double", "value": "double"}, {"label": "mixed", "value": "mixed"}],
                                value="double",
                            ),
                            _labeled_dropdown(
                                html, dcc, "Cluster Profile", "md3-qabfe-cluster",
                                cluster_options, value=default_cluster,
                            ),
                            _labeled_input(html, dcc, "Replicates", "md3-qabfe-replicates", value=5, input_type="number"),
                            _labeled_input(html, dcc, "Temperature (K)", "md3-qabfe-temperature", value=298.15, input_type="number"),
                            _labeled_input(html, dcc, "Restr Windows (opt)", "md3-qabfe-n-restr", value="", input_type="number", placeholder="7 default"),
                            _labeled_input(html, dcc, "Elec Windows (opt)", "md3-qabfe-n-elec", value="", input_type="number", placeholder="11 default"),
                            _labeled_input(html, dcc, "vdW Windows (opt)", "md3-qabfe-n-vdw", value="", input_type="number", placeholder="21 tail-dense"),
                            _labeled_input(html, dcc, "Prod Steps (Eq)", "md3-qabfe-prod-steps", value=33333, input_type="number"),
                            _labeled_input(html, dcc, "NEQ Switches / Rep", "md3-qabfe-n-switches", value=100, input_type="number"),
                            _labeled_input(html, dcc, "NEQ Switch Steps", "md3-qabfe-switch-steps", value=250000, input_type="number"),
                            _labeled_input(
                                html,
                                dcc,
                                "Node-Local Scratch Dir",
                                "md3-qabfe-scratch-dir",
                                value="",
                                placeholder="Cluster default (e.g. /scratch or $TMPDIR)",
                            ),
                        ],
                    ),
                    html.Div(
                        style={"marginTop": "12px", "display": "flex", "gap": "18px", "flexWrap": "wrap", "alignItems": "center"},
                        children=[
                            dcc.Checklist(
                                id="md3-qabfe-setup-flags",
                                options=[
                                    {"label": " hmr_qatoms (HMR on Q-atoms)", "value": "hmr_qatoms"},
                                    {"label": " Compact outputs & archive logs (--compact-outputs)", "value": "compact_outputs"},
                                    {"label": " Dry-run (skip qprep)", "value": "dry_run"},
                                    {"label": " Skip APBS PB solver", "value": "skip_pb"},
                                    {"label": " Smoke schedule", "value": "smoke"},
                                ],
                                value=["hmr_qatoms", "compact_outputs"],
                                labelStyle={"display": "inline-block", "marginRight": "14px", "fontSize": "0.86rem"},
                            ),
                            html.Button("Preview 3D Boresch Anchors", id="md3-qabfe-preview-anchors-btn", n_clicks=0, className="md3-btn-secondary"),
                            html.Button("Generate & Export Cluster Bundle", id="md3-qabfe-export-btn", n_clicks=0, className="md3-btn"),
                        ],
                    ),
                    html.Div(id="md3-qabfe-setup-status", className="md3-note-rule", children=[html.Span("Ready to configure QABFE.")]),
                ],
            ),
            html.Div(
                style={"display": "grid", "gridTemplateColumns": "repeat(auto-fit, minmax(360px, 1fr))", "gap": "16px"},
                children=[
                    html.Div(className="md3-card", children=[html.H4("3D Boresch Anchor Selection Preview"), mol_viewer]),
                    html.Div(
                        className="md3-card",
                        children=[
                            html.H4("Selected Anchors (p1\u2013p3, l1\u2013l3) & Collinearity Check"),
                            html.Div(id="md3-qabfe-boresch-preview-summary", children=[html.P("Click 'Preview 3D Boresch Anchors' to compute optimal anchors.", className="md3-caption")]),
                        ],
                    ),
                ],
            ),
        ],
    )

    analyze_panel = html.Div(
        id="md3-qabfe-analyze-panel",
        style=analyze_style,
        children=[
            html.Div(
                className="md3-card",
                children=[
                    html.H3("Mode B \u2014 ABFE Diagnostics, Overlap & Batch Analysis"),
                    html.Div(
                        style={"display": "flex", "gap": "10px", "flexWrap": "wrap", "alignItems": "flex-end"},
                        children=[
                            html.Div(style={"flex": "2 1 300px"}, children=[_labeled_input(html, dcc, "QABFE Run or Batch Parent Directory", "md3-qabfe-project-dir", value=proj_path, placeholder="/path/to/qabfe_run_or_batch")]),
                            html.Div(style={"flex": "1 1 220px"}, children=[_labeled_input(html, dcc, "Experimental \u0394G CSV/JSON (optional)", "md3-qabfe-exp-path", value="", placeholder="/path/to/exp_dg.csv")]),
                            html.Button("Load QABFE Run / Batch", id="md3-qabfe-load-btn", n_clicks=0, className="md3-btn"),
                            html.Button("Recompute MBAR/BAR", id="md3-qabfe-recompute-btn", n_clicks=0, className="md3-btn-secondary"),
                        ],
                    ),
                    html.Div(
                        style={"display": "flex", "gap": "12px", "flexWrap": "wrap", "marginTop": "10px", "alignItems": "center"},
                        children=[
                            html.Div(style={"minWidth": "240px"}, children=[_labeled_dropdown(html, dcc, "Batch Target Selector", "md3-qabfe-batch-target-select", batch_opts, value=batch_opts[0]["value"] if batch_opts else None, clearable=True)]),
                            html.Div(style={"minWidth": "220px"}, children=[_labeled_dropdown(html, dcc, "Stage / Leg for Overlap & Curve", "md3-qabfe-stage-select", stage_opts, value=first_stage, clearable=True)]),
                            html.Div(style={"minWidth": "140px"}, children=[_labeled_input(html, dcc, "Replicate Index (0-based)", "md3-qabfe-rep-select", value=0, input_type="number")]),
                            html.Div(id="md3-qabfe-run-summary-badges", className="md3-note-rule", style={"flex": "1 1 260px"}, children=[html.Span("Ready to inspect QABFE results.")]),
                        ],
                    ),
                ],
            ),
            html.Div(
                style={"display": "grid", "gridTemplateColumns": "repeat(auto-fit, minmax(460px, 1fr))", "gap": "16px"},
                children=[
                    html.Div(className="md3-card", children=[dcc.Graph(id="md3-qabfe-waterfall-graph", figure=waterfall_fig)]),
                    html.Div(
                        className="md3-card",
                        children=[
                            html.H4("Thermodynamic Cycle Component Table"),
                            html.Div(id="md3-qabfe-cycle-table", children=_render_cycle_table(html, cycle_rows)),
                        ],
                    ),
                ],
            ),
            html.Div(
                style={"display": "grid", "gridTemplateColumns": "repeat(auto-fit, minmax(460px, 1fr))", "gap": "16px"},
                children=[
                    html.Div(className="md3-card", children=[dcc.Graph(id="md3-qabfe-overlap-graph", figure=overlap_fig)]),
                    html.Div(className="md3-card", children=[dcc.Graph(id="md3-qabfe-convergence-graph", figure=conv_fig)]),
                ],
            ),
            html.Div(
                className="md3-card",
                children=[dcc.Graph(id="md3-qabfe-boresch-graph", figure=boresch_fig)],
            ),
            html.Div(
                style={"display": "grid", "gridTemplateColumns": "repeat(auto-fit, minmax(460px, 1fr))", "gap": "16px"},
                children=[
                    html.Div(className="md3-card", children=[dcc.Graph(id="md3-qabfe-batch-corr-graph", figure=batch_fig)]),
                    html.Div(
                        className="md3-card",
                        children=[
                            html.H4("Multi-Ligand Batch Summary"),
                            html.Div(id="md3-qabfe-batch-table", children=_render_batch_table(html, initial_batch)),
                        ],
                    ),
                ],
            ),
            html.Div(
                className="md3-card",
                children=[
                    html.H4("Targeted Stage / Replicate Resubmission (resubmit_selected.sh)"),
                    html.Div(
                        style={"display": "grid", "gridTemplateColumns": "repeat(auto-fit, minmax(180px, 1fr))", "gap": "10px", "alignItems": "end"},
                        children=[
                            html.Div(
                                style={"gridColumn": "span 2"},
                                children=[
                                    html.Label("Target Stages / Legs", style={"fontSize": "0.82rem", "fontWeight": "700"}),
                                    dcc.Checklist(
                                        id="md3-qabfe-resubmit-stages",
                                        options=resubmit_opts,
                                        value=[resubmit_opts[0]["value"]] if resubmit_opts else [],
                                        labelStyle={"display": "inline-block", "marginRight": "12px", "fontSize": "0.85rem"},
                                    ),
                                ],
                            ),
                            _labeled_dropdown(
                                html, dcc, "Strategy", "md3-qabfe-resubmit-strategy",
                                [
                                    {"label": "failed (missing/crashed reps)", "value": "failed"},
                                    {"label": "extend_reps (append seeds)", "value": "extend_reps"},
                                    {"label": "extend_md (extend steps)", "value": "extend_md"},
                                ],
                                value="failed",
                            ),
                            _labeled_dropdown(
                                html, dcc, "Runner Mode", "md3-qabfe-resubmit-mode",
                                [{"label": "slurm (sbatch)", "value": "slurm"}, {"label": "local (bash)", "value": "local"}],
                                value="slurm",
                            ),
                            _labeled_input(html, dcc, "Extra Replicates", "md3-qabfe-resubmit-extra-reps", value=2, input_type="number"),
                            _labeled_input(html, dcc, "Step Multiplier (extend_md)", "md3-qabfe-resubmit-mult", value=2.0, input_type="number"),
                            html.Button("Generate resubmit_selected.sh", id="md3-qabfe-resubmit-btn", n_clicks=0, className="md3-btn"),
                        ],
                    ),
                    html.Pre(id="md3-qabfe-resubmit-output", className="md3-log-pre", children="Select stages and generate targeted resubmission plan."),
                ],
            ),
        ],
    )

    return html.Div(
        id="md3-qabfe-tab",
        children=[
            dcc.Store(id="md3-qabfe-run-store", data=initial_run),
            dcc.Store(id="md3-qabfe-batch-store", data=initial_batch),
            dcc.Store(id="md3-qabfe-boresch-store", data={}),
            html.Div(
                className="md3-eyebrow",
                children=[
                    html.Span(className="md3-eyebrow-rule"),
                    html.Span("QABFE \u00b7 Absolute Binding & Hydration Free Energy"),
                ],
            ),
            html.Div(
                style={"display": "flex", "justifyContent": "space-between", "alignItems": "center", "marginBottom": "12px", "flexWrap": "wrap", "gap": "10px"},
                children=[
                    dcc.RadioItems(
                        id="md3-qabfe-view-mode",
                        options=[
                            {"label": " Mode A: Setup & 3D Boresch Preview", "value": "setup"},
                            {"label": " Mode B: Load, Cycle Waterfall & Diagnostics", "value": "analyze"},
                        ],
                        value=initial_view_mode,
                        labelStyle={"display": "inline-block", "marginRight": "14px", "fontWeight": "700", "fontSize": "0.9rem"},
                    ),
                    html.Span(f"Active MD\u00b3 Theme: {theme}", className="md3-caption"),
                ],
            ),
            setup_panel,
            analyze_panel,
        ],
    )


def register_qabfe_callbacks(
    app: Any,
    *,
    hpc_backend: Any = None,
    job_runner: Any = None,
    user_path: Optional[Union[Path, str]] = None,
) -> None:
    """Register interactive Mode A and Mode B Dash callbacks for the QABFE tab."""
    dash_mods = get_dash_modules()
    html = dash_mods["html"]
    Input = dash_mods["Input"]
    Output = dash_mods["Output"]
    State = dash_mods["State"]
    callback_context = dash_mods["callback_context"]
    no_update = dash_mods["no_update"]

    @app.callback(
        [Output("md3-qabfe-setup-panel", "style"), Output("md3-qabfe-analyze-panel", "style")],
        [Input("md3-qabfe-view-mode", "value")],
    )
    def _switch_qabfe_submode(view_mode: Optional[str]):
        if view_mode == "setup":
            return {"display": "block"}, {"display": "none"}
        return {"display": "none"}, {"display": "block"}

    @app.callback(
        [
            Output("md3-qabfe-boresch-store", "data"),
            Output("md3-qabfe-mol-viewer-spec", "data"),
            Output("md3-qabfe-boresch-preview-summary", "children"),
        ],
        [Input("md3-qabfe-preview-anchors-btn", "n_clicks")],
        [
            State("md3-qabfe-protein-pdb", "value"),
            State("md3-qabfe-ligand-pdb", "value"),
            State("md3-qabfe-ligand-path", "value"),
            State("md3-qabfe-trajectory-path", "value"),
            State("md3-qabfe-lig-resname", "value"),
            State("md3-qabfe-sphere-radius", "value"),
            State("md3-qabfe-center", "value"),
            State("md3-qabfe-temperature", "value"),
        ],
    )
    def _preview_anchors(
        n_clicks: Optional[int],
        protein_pdb: Optional[str],
        ligand_pdb: Optional[str],
        ligand_path: Optional[str],
        trajectory_path: Optional[str],
        lig_resname: Optional[str],
        sphere_radius: Optional[float],
        center_str: Optional[str],
        temperature: Optional[float],
    ):
        if not n_clicks:
            return {}, build_mol_viewer_spec(sphere_radius=float(sphere_radius or 25.0)), html.P(
                "Click 'Preview 3D Boresch Anchors' to compute optimal anchors.", className="md3-caption"
            )
        if not protein_pdb:
            return {}, build_mol_viewer_spec(sphere_radius=float(sphere_radius or 25.0)), html.P(
                "Enter a Protein Complex PDB path first.", style={"color": GRADE_COLORS["fair"]}
            )
        center = None
        if center_str and str(center_str).strip():
            parts = [float(x) for x in str(center_str).replace(",", " ").split()]
            if len(parts) == 3:
                center = parts
        try:
            sdf_arg = ligand_path if (ligand_path and str(ligand_path).lower().endswith((".sdf", ".mol"))) else None
            pdb_arg = ligand_pdb or (ligand_path if (ligand_path and str(ligand_path).lower().endswith(".pdb")) else None)
            prev = preview_boresch_anchors(
                protein_pdb,
                ligand_pdb=pdb_arg,
                ligand_sdf=sdf_arg,
                trajectory_path=trajectory_path or None,
                lig_resname=lig_resname or "LIG",
                sphere_radius=float(sphere_radius or 25.0),
                center=center,
                temperature=float(temperature or 298.15),
            )
            return prev, prev["viewer_spec"], _render_boresch_preview_summary(html, prev)
        except Exception as exc:
            return {}, build_mol_viewer_spec(sphere_radius=float(sphere_radius or 25.0)), html.P(
                f"Anchor preview error: {exc}", style={"color": GRADE_COLORS["bad"]}
            )

    @app.callback(
        Output("md3-qabfe-setup-status", "children"),
        [Input("md3-qabfe-export-btn", "n_clicks")],
        [
            State("md3-qabfe-ligand-path", "value"),
            State("md3-qabfe-ligand-pdb", "value"),
            State("md3-qabfe-ligand-lib", "value"),
            State("md3-qabfe-ligand-prm", "value"),
            State("md3-qabfe-protein-pdb", "value"),
            State("md3-qabfe-water-pdb", "value"),
            State("md3-qabfe-trajectory-path", "value"),
            State("md3-qabfe-out-dir", "value"),
            State("md3-qabfe-lig-resname", "value"),
            State("md3-qabfe-cysbond", "value"),
            State("md3-qabfe-center", "value"),
            State("md3-qabfe-sphere-radius", "value"),
            State("md3-qabfe-mode", "value"),
            State("md3-qabfe-protocol", "value"),
            State("md3-qabfe-charge-mode", "value"),
            State("md3-qabfe-softcore", "value"),
            State("md3-qabfe-ff", "value"),
            State("md3-qabfe-timestep", "value"),
            State("md3-qabfe-hmr-mass", "value"),
            State("md3-qabfe-fast-nonbond", "value"),
            State("md3-qabfe-nb-precision", "value"),
            State("md3-qabfe-cluster", "value"),
            State("md3-qabfe-replicates", "value"),
            State("md3-qabfe-temperature", "value"),
            State("md3-qabfe-n-restr", "value"),
            State("md3-qabfe-n-elec", "value"),
            State("md3-qabfe-n-vdw", "value"),
            State("md3-qabfe-prod-steps", "value"),
            State("md3-qabfe-n-switches", "value"),
            State("md3-qabfe-switch-steps", "value"),
            State("md3-qabfe-setup-flags", "value"),
            State("md3-qabfe-scratch-dir", "value"),
        ],
    )
    def _export_setup(
        n_clicks: Optional[int],
        ligand_path,
        ligand_pdb,
        ligand_lib,
        ligand_prm,
        protein_pdb,
        water_pdb,
        trajectory_path,
        out_dir,
        lig_resname,
        cysbond,
        center_str,
        sphere_radius,
        mode_val,
        protocol_val,
        charge_mode,
        softcore,
        ff_val,
        timestep,
        hmr_mass,
        fast_nonbond,
        nb_precision,
        cluster_val,
        replicates,
        temperature,
        n_restr,
        n_elec,
        n_vdw,
        prod_steps,
        n_switches,
        switch_steps,
        setup_flags,
        scratch_dir=None,
    ):
        if not n_clicks:
            return html.Span("Ready to configure QABFE.")
        flags = set(setup_flags or [])
        cleaned_scratch = str(scratch_dir or "").strip() or None
        params = {
            "ligand_path": ligand_path,
            "ligand_pdb": ligand_pdb or None,
            "ligand_lib": ligand_lib or None,
            "ligand_prm": ligand_prm or None,
            "protein_pdb": protein_pdb or None,
            "water_pdb": water_pdb or None,
            "trajectory_path": trajectory_path or None,
            "out_dir": out_dir or "qabfe_run",
            "lig_resname": lig_resname or "LIG",
            "cysbond": cysbond or "auto",
            "center": center_str or None,
            "sphere_radius": sphere_radius,
            "mode": mode_val,
            "protocol": protocol_val,
            "charge_mode": charge_mode,
            "softcore_method": softcore,
            "forcefield": ff_val,
            "timestep": timestep,
            "hmr_mass": hmr_mass,
            "hmr_qatoms": ("hmr_qatoms" in flags),
            "compact_outputs": ("compact_outputs" in flags),
            "scratch_dir": cleaned_scratch,
            "fast_nonbond": fast_nonbond or None,
            "nb_precision": nb_precision or None,
            "cluster": cluster_val,
            "replicates": replicates,
            "temperature": temperature,
            "n_restr_windows": n_restr,
            "n_elec_windows": n_elec,
            "n_vdw_windows": n_vdw,
            "prod_steps": prod_steps,
            "n_switches": n_switches,
            "switch_steps": switch_steps,
            "dry_run": ("dry_run" in flags),
            "run_pb": ("skip_pb" not in flags),
            "smoke": ("smoke" in flags),
        }
        try:
            res = export_qabfe_cluster_bundle(
                params,
                hpc_backend=hpc_backend,
                user_clusters_path=user_path,
            )
            if job_runner is not None:
                job_runner.submit_callable("qabfe_export_log", lambda: res["out_dir"])
            return html.Span(
                f"Exported {res['protocol'].upper()} ({res['mode']}) bundle to {res['out_dir']} | "
                f"timestep={res['timestep']}, hmr_mass={res['hmr_mass']}, non_bond={res['interval_non_bond']}, "
                f"charge_mode={res['charge_mode']}"
            )
        except Exception as exc:
            return html.Span(f"Setup export failed: {exc}", style={"color": GRADE_COLORS["bad"]})

    @app.callback(
        [
            Output("md3-qabfe-run-store", "data"),
            Output("md3-qabfe-batch-store", "data"),
            Output("md3-qabfe-batch-target-select", "options"),
            Output("md3-qabfe-batch-target-select", "value"),
            Output("md3-qabfe-stage-select", "options"),
            Output("md3-qabfe-stage-select", "value"),
            Output("md3-qabfe-resubmit-stages", "options"),
            Output("md3-qabfe-batch-table", "children"),
            Output("md3-qabfe-batch-corr-graph", "figure"),
            Output("md3-qabfe-project-dir", "value"),
        ],
        [
            Input("md3-qabfe-load-btn", "n_clicks"),
            Input("md3-qabfe-recompute-btn", "n_clicks"),
            Input("md3-qabfe-batch-target-select", "value"),
            Input("md3-project-store", "data"),
        ],
        [
            State("md3-qabfe-project-dir", "value"),
            State("md3-qabfe-exp-path", "value"),
            State("md3-qabfe-batch-store", "data"),
        ],
    )
    def _load_or_select_qabfe(
        load_clicks: Optional[int],
        recompute_clicks: Optional[int],
        selected_target: Optional[str],
        project_state: Optional[Mapping[str, Any]],
        project_dir: Optional[str],
        exp_path: Optional[str],
        current_batch: Optional[Dict[str, Any]],
    ):
        triggered = getattr(callback_context, "triggered", None) or []
        trig_id = triggered[0].get("prop_id", "").split(".", 1)[0] if triggered else ""
        if trig_id == "md3-project-store":
            wf = str((project_state or {}).get("workflow") or "")
            state_dir = str((project_state or {}).get("resolved_root") or (project_state or {}).get("path") or "")
            if wf not in ("qabfe", "qabfe_batch") or not state_dir or not Path(state_dir).exists():
                return (no_update,) * 10
            target_dir = state_dir
            sync_dir_val: Any = state_dir
        elif trig_id == "md3-qabfe-batch-target-select" and current_batch and selected_target:
            target_dir = str(project_dir or "")
            sync_dir_val = no_update
        elif load_clicks or recompute_clicks:
            target_dir = str(project_dir or (project_state or {}).get("resolved_root") or (project_state or {}).get("path") or "")
            sync_dir_val = no_update
        else:
            return {}, {}, [], None, [], None, [], _render_batch_table(html, {}), build_batch_correlation_figure({}), no_update

        if trig_id == "md3-qabfe-batch-target-select" and current_batch and selected_target:
            runs = current_batch.get("runs") or {}
            run_data = runs.get(selected_target, {})
            batch_data = current_batch
        else:
            if not target_dir:
                return {}, {}, [], None, [], None, [], _render_batch_table(html, {}), build_batch_correlation_figure({}), no_update
            recompute = (trig_id == "md3-qabfe-recompute-btn")
            p = Path(target_dir)
            if not recompute:
                batch_probe = load_qabfe_batch(p, exp_data=exp_path or None)
                if len(batch_probe.get("targets", [])) > 1 or (
                    len(batch_probe.get("targets", [])) == 1 and Path(batch_probe["targets"][0]["project_dir"]) != p
                ):
                    batch_data = batch_probe
                    first_name = batch_data["targets"][0]["name"]
                    run_data = batch_data["runs"][first_name]
                    selected_target = first_name
                else:
                    batch_data = {}
                    run_data = load_qabfe_run(p, recompute=False)
                    selected_target = None
            else:
                batch_data = {}
                run_data = load_qabfe_run(p, recompute=True)
                selected_target = None

        batch_opts = [
            {"label": f"{r['name']} ({r['status']})", "value": r["name"]}
            for r in (batch_data.get("targets") or [])
        ]
        stage_opts, first_stage = _stage_options_for_run(run_data)
        resubmit_opts = _resubmit_stage_choices(run_data)
        return (
            run_data,
            batch_data,
            batch_opts,
            selected_target,
            stage_opts,
            first_stage,
            resubmit_opts,
            _render_batch_table(html, batch_data),
            build_batch_correlation_figure(batch_data),
            sync_dir_val,
        )

    @app.callback(
        [
            Output("md3-qabfe-run-summary-badges", "children"),
            Output("md3-qabfe-waterfall-graph", "figure"),
            Output("md3-qabfe-cycle-table", "children"),
            Output("md3-qabfe-overlap-graph", "figure"),
            Output("md3-qabfe-convergence-graph", "figure"),
            Output("md3-qabfe-boresch-graph", "figure"),
        ],
        [
            Input("md3-qabfe-run-store", "data"),
            Input("md3-qabfe-stage-select", "value"),
            Input("md3-qabfe-rep-select", "value"),
        ],
    )
    def _refresh_run_visuals(
        run_data: Optional[Dict[str, Any]],
        stage_key: Optional[str],
        rep_idx: Optional[int],
    ):
        data = run_data or {"mode": "abfe", "protocol": "eq", "status": "empty"}
        grade = str(data.get("grade", "missing"))
        flags_txt = ", ".join(data.get("qc_flags") or []) or "PASS"
        dg_val = data.get("dg_total_kcal")
        sem_val = data.get("sem_kcal")
        summary = [
            _render_qc_badge(html, flags_txt, grade),
            html.Span(
                f" | {data.get('name', 'Run')} ({data.get('protocol', 'eq')}/{data.get('mode', 'abfe')}, {data.get('status', 'empty')}) "
                + (f"| {data.get('result_label', 'dG')} = {float(dg_val):+.3f} \u00b1 {float(sem_val or 0.0):.3f} kcal/mol" if dg_val is not None else ""),
                className="md3-caption",
            ),
        ]
        rep_i = int(rep_idx or 0)
        return (
            summary,
            build_cycle_waterfall_figure(data),
            _render_cycle_table(html, build_cycle_component_table(data)),
            build_mbar_overlap_figure(data, stage_key=stage_key, replicate_idx=rep_i),
            build_stage_convergence_figure(data, stage_key=stage_key, leg=stage_key or "water"),
            build_boresch_diagnostics_figure(data.get("boresch_logs", {}), boresch_params=data.get("boresch_params")),
        )

    @app.callback(
        Output("md3-qabfe-resubmit-output", "children"),
        [Input("md3-qabfe-resubmit-btn", "n_clicks")],
        [
            State("md3-qabfe-run-store", "data"),
            State("md3-qabfe-project-dir", "value"),
            State("md3-qabfe-resubmit-stages", "value"),
            State("md3-qabfe-resubmit-strategy", "value"),
            State("md3-qabfe-resubmit-mode", "value"),
            State("md3-qabfe-resubmit-extra-reps", "value"),
            State("md3-qabfe-resubmit-mult", "value"),
        ],
    )
    def _generate_resubmit_script(
        n_clicks: Optional[int],
        run_data: Optional[Dict[str, Any]],
        project_dir: Optional[str],
        stages: Optional[List[str]],
        strategy: Optional[str],
        run_mode: Optional[str],
        extra_reps: Optional[int],
        step_mult: Optional[float],
    ):
        if not n_clicks:
            return "Select stages and generate targeted resubmission plan."
        target_root = (run_data or {}).get("project_dir") or project_dir
        if not target_root:
            return "Enter or load a QABFE project directory first."
        try:
            plan = build_qabfe_resubmit_plan(
                target_root,
                stages or [],
                strategy=strategy or "failed",
                mode=run_mode or "slurm",
                extra_replicates=int(extra_reps or 2),
                step_multiplier=float(step_mult) if step_mult else None,
                apply_changes=True,
            )
            return f"# Written to {plan['output_path']}\n\n{plan['script_text']}"
        except Exception as exc:
            return f"Resubmission generation error: {exc}"


__all__ = ["build_qabfe_tab", "register_qabfe_callbacks"]
