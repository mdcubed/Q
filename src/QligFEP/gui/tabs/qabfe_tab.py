"""QABFE Dash tab — Mode A (setup & 3D Boresch preview) and Mode B (cycle diagnostics & batch).

Q-FEP GUI v2.0: only the active mode is rendered (driven by the global ``md3-mode-switch``).
Mode A uses labeled setting rows with ON/OFF pill toggles (HMR 3.0 fs / 2.5 amu,
hmr_qatoms, Fast Nonbonded SIMD, Compact Outputs), an "Advanced Overrides" block,
``↺ Reset 3D View`` on the Boresch preview, and the Smart HPC-vs-Local submit panel.
"""

import json
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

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
from ..reports import export_benchmark_csv, generate_qabfe_report
from ..services.qabfe_service import (
    GRADE_COLORS,
    GRADE_SYMBOLS,
    QABFE_FORCE_FIELD,
    QABFE_FORCE_FIELDS,
    build_abfe_vs_rbfe_figure,
    build_batch_correlation_figure,
    build_boresch_diagnostics_figure,
    build_cycle_component_table,
    build_cycle_waterfall_figure,
    build_mbar_overlap_figure,
    build_qabfe_resubmit_plan,
    build_stage_convergence_figure,
    compare_qabfe_vs_qligfep,
    export_qabfe_batch_bundle,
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
        return html.P("Load a Q-ABFE run to inspect cycle components.", className="md3-caption")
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


def _resolve_qabfe_hmr(
    hmr_on: bool, timestep_override: Optional[str], hmr_mass_override: Any
) -> Tuple[str, float]:
    """HMR ON → ``3fs`` / ``2.5 amu`` (overridable); ``4fs`` → ``3.024 amu``; HMR OFF → ``2fs`` / ``0.0``."""
    ts = str(timestep_override or "auto")
    if ts == "auto":
        ts = "3fs" if hmr_on else "2fs"
    if ts == "4fs":
        try:
            mass = float(hmr_mass_override) if hmr_mass_override not in (None, "") else 3.024
        except (TypeError, ValueError):
            mass = 3.024
        return ts, mass
    if not hmr_on and ts != "3fs":
        return ts, 0.0
    try:
        mass = float(hmr_mass_override) if hmr_mass_override not in (None, "") else 2.5
    except (TypeError, ValueError):
        mass = 2.5
    return ts, mass


def _qabfe_viewer(spec: Optional[Mapping[str, Any]], *, theme: str, nonce: Any = 0) -> List[Any]:
    """3D Boresch viewer wrapped in a keyed Div so ``↺ Reset 3D View`` remounts (re-fits) it."""
    html = get_dash_modules()["html"]
    resolved = dict(spec) if spec else build_mol_viewer_spec(theme=theme, sphere_radius=25.0)
    return [
        html.Div(
            key=f"md3-qabfe-mol-{nonce or 0}",
            children=[
                build_mol_viewer_component(
                    resolved, theme=theme, component_id="md3-qabfe-mol-viewer", height="340px"
                )
            ],
        )
    ]


def _build_qabfe_setup_children(
    html: Any,
    dcc: Any,
    *,
    theme: str,
    user_path: Optional[Union[Path, str]],
    env: Mapping[str, Any],
) -> List[Any]:
    profiles = get_all_profiles(user_path=user_path)
    cluster_options = [{"label": name, "value": name} for name in sorted(profiles)]
    default_cluster = "ILF_SERIAL" if "ILF_SERIAL" in profiles else next(iter(profiles), "ILF")
    default_compact = bool((profiles.get(default_cluster) or {}).get("COMPACT_OUTPUTS", True))

    inputs_card = html.Div(
        className="md3-card",
        children=[
            html.Div(
                className="md3-card-title-row",
                children=[
                    html.H3("1 \u00b7 Ligand, Protein & Sphere"),
                    build_membrane_prep_button("qabfe"),
                ],
            ),
            html.Div(
                style={"marginBottom": "10px"},
                children=[
                    dcc.RadioItems(
                        id="md3-qabfe-setup-mode",
                        className="md3-segmented",
                        options=[
                            {"label": "Single Ligand", "value": "single"},
                            {"label": "Multi-Ligand Batch (SDF)", "value": "batch"},
                        ],
                        value="single",
                    ),
                ],
            ),
            html.Div(
                id="md3-qabfe-batch-panel",
                className="md3-card-section",
                style={"display": "none", "marginBottom": "12px"},
                children=[
                    html.Div(
                        className="md3-form-grid",
                        children=[
                            _labeled_input(
                                html,
                                dcc,
                                "Multi-Ligand SDF / Directory",
                                "md3-qabfe-batch-sdf",
                                placeholder="/path/to/ligands.sdf",
                            ),
                            _labeled_input(
                                html,
                                dcc,
                                "Experimental dG Property Key",
                                "md3-qabfe-exp-key",
                                value="r_exp_dg",
                            ),
                            _labeled_input(
                                html,
                                dcc,
                                "Parallel qparams Workers",
                                "md3-qabfe-batch-workers",
                                value=4,
                                input_type="number",
                            ),
                        ],
                    ),
                ],
            ),
            html.Div(
                className="md3-form-grid",
                children=[
                    _labeled_input(
                        html,
                        dcc,
                        "Ligand Structure (.sdf / .pdb)",
                        "md3-qabfe-ligand-path",
                        placeholder="/path/to/ligand.sdf",
                    ),
                    _labeled_input(
                        html,
                        dcc,
                        "Protein Complex PDB (abfe)",
                        "md3-qabfe-protein-pdb",
                        placeholder="/path/to/protein.pdb",
                    ),
                    _labeled_input(
                        html, dcc, "Output Bundle Directory", "md3-qabfe-out-dir", value="qabfe_run"
                    ),
                    _labeled_input(html, dcc, "Ligand Resname", "md3-qabfe-lig-resname", value="LIG"),
                    _labeled_input(
                        html,
                        dcc,
                        "Sphere Center X Y Z (optional)",
                        "md3-qabfe-center",
                        placeholder="auto from ligand COM",
                    ),
                    _labeled_input(
                        html,
                        dcc,
                        "Sphere Radius (\u00c5)",
                        "md3-qabfe-sphere-radius",
                        value=25.0,
                        input_type="number",
                    ),
                ],
            ),
            build_advanced_details(
                "Optional input files",
                [
                    html.Div(
                        className="md3-form-grid",
                        children=[
                            _labeled_input(
                                html,
                                dcc,
                                "Ligand PDB",
                                "md3-qabfe-ligand-pdb",
                                placeholder="auto <ligand>.pdb",
                            ),
                            _labeled_input(
                                html,
                                dcc,
                                "Ligand .lib",
                                "md3-qabfe-ligand-lib",
                                placeholder="auto <ligand>.lib",
                            ),
                            _labeled_input(
                                html,
                                dcc,
                                "Ligand .prm",
                                "md3-qabfe-ligand-prm",
                                placeholder="auto <ligand>.prm",
                            ),
                            _labeled_input(
                                html,
                                dcc,
                                "Water Sphere PDB",
                                "md3-qabfe-water-pdb",
                                placeholder="optional pre-solvated water.pdb",
                            ),
                            _labeled_input(
                                html,
                                dcc,
                                "Trajectory (.dcd/.pdb)",
                                "md3-qabfe-trajectory-path",
                                placeholder="optional anchor refinement traj",
                            ),
                            _labeled_input(html, dcc, "Cysbond Spec", "md3-qabfe-cysbond", value="auto"),
                        ],
                    )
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
                    html.H4("3D Boresch Anchor Preview"),
                    html.Div(
                        style={"display": "flex", "gap": "8px", "alignItems": "center"},
                        children=[
                            html.Button(
                                "Preview Anchors",
                                id="md3-qabfe-preview-anchors-btn",
                                n_clicks=0,
                                className="md3-btn-secondary",
                            ),
                            html.Button(
                                "\u21ba Reset 3D View",
                                id="md3-qabfe-mol-reset-btn",
                                n_clicks=0,
                                className="md3-reset-btn",
                                title="Re-centre and re-fit the 3D camera",
                            ),
                        ],
                    ),
                ],
            ),
            html.Div(id="md3-qabfe-mol-container", children=_qabfe_viewer(None, theme=theme)),
            html.Div(
                id="md3-qabfe-boresch-preview-summary",
                style={"marginTop": "10px"},
                children=[
                    html.P(
                        "Selected anchors (p1\u2013p3, l1\u2013l3) and the collinearity check appear here.",
                        className="md3-caption",
                    )
                ],
            ),
        ],
    )

    settings_card = html.Div(
        className="md3-card",
        children=[
            html.H3("Simulation Settings"),
            build_setting_row(
                "Calculation",
                "Absolute binding (complex + water) or hydration only.",
                dcc.Dropdown(
                    id="md3-qabfe-mode",
                    options=[
                        {"label": "ABFE (complex + water)", "value": "abfe"},
                        {"label": "Hydration (water)", "value": "hydration"},
                    ],
                    value="abfe",
                    clearable=False,
                ),
                wide=True,
            ),
            build_setting_row(
                "Protocol",
                "Equilibrium windows (MBAR/BAR) or NEQ switching (Crooks).",
                dcc.Dropdown(
                    id="md3-qabfe-protocol",
                    options=[
                        {"label": "EQ \u2014 MBAR/BAR", "value": "eq"},
                        {"label": "NEQ \u2014 TI Crooks", "value": "neq"},
                    ],
                    value="eq",
                    clearable=False,
                ),
                wide=True,
            ),
            build_setting_row(
                "Force Field",
                "Protein/ligand force field family.",
                dcc.Dropdown(
                    id="md3-qabfe-ff",
                    options=[{"label": ff, "value": ff} for ff in QABFE_FORCE_FIELDS],
                    value=QABFE_FORCE_FIELD,
                    clearable=False,
                ),
                wide=True,
            ),
            build_setting_row(
                "Timestep / HMR",
                "4.0 fs HMR auto-defaults CSVR thermostat + 100 fs.",
                dcc.Dropdown(
                    id="md3-qabfe-timestep",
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
                    id="md3-qabfe-thermostat",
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
                    id="md3-qabfe-tau-t",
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
                    id="md3-qabfe-cluster", options=cluster_options, value=default_cluster, clearable=False
                ),
                wide=True,
            ),
            build_setting_row(
                "HMR (3.0 fs / 2.5 amu)",
                "Hydrogen mass repartitioning for a 3 fs timestep.",
                build_toggle_switch("md3-qabfe-hmr-toggle", value=True),
            ),
            build_setting_row(
                "HMR on Q-atoms (hmr_qatoms)",
                "Also repartition the perturbed ligand's hydrogens.",
                build_toggle_switch("md3-qabfe-hmr-qatoms-toggle", value=True),
            ),
            build_setting_row(
                "Fast Nonbonded SIMD",
                "Q6 vectorised nonbonded kernel for CPU throughput.",
                build_toggle_switch("md3-qabfe-fast-nonbond-toggle", value=True),
            ),
            build_setting_row(
                "Compact Outputs & Archive Logs",
                "Prune intermediate files and zip logs after each run.",
                build_toggle_switch("md3-qabfe-compact-toggle", value=default_compact),
            ),
            build_setting_row(
                "Replicates",
                "Independent seeds per stage.",
                dcc.Input(
                    id="md3-qabfe-replicates",
                    type="number",
                    value=5,
                    min=1,
                    className="md3-input",
                    style={"width": "90px"},
                ),
            ),
            build_setting_row(
                "Temperature (K)",
                "Simulation temperature.",
                dcc.Input(
                    id="md3-qabfe-temperature",
                    type="number",
                    value=298.15,
                    className="md3-input",
                    style={"width": "90px"},
                ),
            ),
            build_advanced_details(
                "Advanced Overrides",
                [
                    html.Div(
                        className="md3-form-grid",
                        style={"gridTemplateColumns": "repeat(auto-fit, minmax(140px, 1fr))"},
                        children=[
                            _labeled_input(
                                html,
                                dcc,
                                "HMR Mass (amu)",
                                "md3-qabfe-hmr-mass",
                                value="",
                                input_type="number",
                                placeholder="2.5",
                            ),
                            _labeled_dropdown(
                                html,
                                dcc,
                                "NB Precision",
                                "md3-qabfe-nb-precision",
                                [
                                    {"label": "double", "value": "double"},
                                    {"label": "mixed", "value": "mixed"},
                                ],
                                value="double",
                            ),
                            _labeled_dropdown(
                                html,
                                dcc,
                                "Charge Mode",
                                "md3-qabfe-charge-mode",
                                [{"label": m, "value": m} for m in ("auto", "coion", "pb", "none")],
                                value="auto",
                            ),
                            _labeled_dropdown(
                                html,
                                dcc,
                                "Softcore",
                                "md3-qabfe-softcore",
                                [{"label": m, "value": m} for m in ("beutler", "gapsys")],
                                value="beutler",
                            ),
                            _labeled_input(
                                html,
                                dcc,
                                "Restr Windows",
                                "md3-qabfe-n-restr",
                                value="",
                                input_type="number",
                                placeholder="7",
                            ),
                            _labeled_input(
                                html,
                                dcc,
                                "Elec Windows",
                                "md3-qabfe-n-elec",
                                value="",
                                input_type="number",
                                placeholder="11",
                            ),
                            _labeled_input(
                                html,
                                dcc,
                                "vdW Windows",
                                "md3-qabfe-n-vdw",
                                value="",
                                input_type="number",
                                placeholder="21",
                            ),
                            _labeled_input(
                                html,
                                dcc,
                                "Prod Steps (EQ)",
                                "md3-qabfe-prod-steps",
                                value=33333,
                                input_type="number",
                            ),
                            _labeled_input(
                                html,
                                dcc,
                                "NEQ Switches / Rep",
                                "md3-qabfe-n-switches",
                                value=100,
                                input_type="number",
                            ),
                            _labeled_input(
                                html,
                                dcc,
                                "NEQ Switch Steps",
                                "md3-qabfe-switch-steps",
                                value=250000,
                                input_type="number",
                            ),
                            _labeled_input(
                                html,
                                dcc,
                                "Node-Local Scratch",
                                "md3-qabfe-scratch-dir",
                                value="",
                                placeholder="cluster default",
                            ),
                        ],
                    ),
                    html.Div(
                        style={"marginTop": "10px"},
                        children=[
                            html.Div("Run options", className="md3-field-label"),
                            dcc.Checklist(
                                id="md3-qabfe-setup-flags",
                                options=[
                                    {"label": " Dry-run (skip qprep)", "value": "dry_run"},
                                    {"label": " Skip APBS PB solver", "value": "skip_pb"},
                                    {"label": " Smoke schedule", "value": "smoke"},
                                ],
                                value=[],
                                labelStyle={
                                    "display": "inline-block",
                                    "marginRight": "14px",
                                    "fontSize": "0.85rem",
                                },
                            ),
                        ],
                    ),
                ],
            ),
        ],
    )

    submit_card = html.Div(
        className="md3-card",
        children=[
            html.H3("Generate & Submit"),
            build_submit_panel(
                "md3-qabfe",
                dict(env),
                primary_id="md3-qabfe-export-btn",
                write_only_id="md3-qabfe-write-only-btn",
                guide_id="md3-qabfe-submit-guide",
                bundle_hint="./qabfe_run",
            ),
            html.Div(
                id="md3-qabfe-setup-status",
                className="md3-note-rule",
                children=[html.Span("Ready to configure Q-ABFE.")],
            ),
        ],
    )

    return [
        html.Div(
            className="md3-panel-header",
            children=[
                html.H2("Q-ABFE \u00b7 Absolute Free Energy Setup"),
                html.Span(
                    "Mode A \u2014 inputs, Boresch anchors, protocol & Slurm bundle", className="md3-caption"
                ),
            ],
        ),
        html.Div(
            className="md3-two-col",
            children=[
                html.Div(className="md3-col-main", children=[inputs_card, preview_card]),
                html.Div(className="md3-col-side", children=[settings_card, submit_card]),
            ],
        ),
    ]


def _build_qabfe_analyze_children(
    html: Any,
    dcc: Any,
    *,
    theme: str,
    proj_path: str,
    initial_run: Mapping[str, Any],
    initial_batch: Mapping[str, Any],
) -> List[Any]:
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
    conv_fig = build_stage_convergence_figure(
        initial_run, stage_key=first_stage, leg=first_stage or "water", theme=theme
    )
    boresch_fig = build_boresch_diagnostics_figure(
        initial_run.get("boresch_logs", {}),
        boresch_params=initial_run.get("boresch_params"),
        theme=theme,
    )
    batch_fig = build_batch_correlation_figure(initial_batch, theme=theme)
    cycle_rows = build_cycle_component_table(initial_run) if initial_run else []
    two_up = {"display": "grid", "gridTemplateColumns": "repeat(auto-fit, minmax(300px, 1fr))", "gap": "16px"}
    dg_val = initial_run.get("dg_bind_kcal") if initial_run else None
    dg_sem = initial_run.get("sem_kcal") if initial_run else None
    inspector_rows = [
        ("Run / Batch", Path(proj_path).name if proj_path else "Unloaded"),
        ("Targets", str(len(batch_opts))),
        ("Stages", str(len(stage_opts))),
        (
            "\u0394G_bind (kcal/mol)",
            f"{float(dg_val):+.2f} \u00b1 {float(dg_sem or 0.0):.2f}" if dg_val is not None else "\u2014",
        ),
    ]

    main_sections = [
        html.Section(
            id="md3-qabfe-sec-controls",
            className="md3-card",
            children=[
                html.Div(
                    style={"display": "flex", "gap": "10px", "flexWrap": "wrap", "alignItems": "flex-end"},
                    children=[
                        html.Div(
                            style={"flex": "2 1 300px"},
                            children=[
                                _labeled_input(
                                    html,
                                    dcc,
                                    "Q-ABFE Run or Batch Parent Directory",
                                    "md3-qabfe-project-dir",
                                    value=proj_path,
                                    placeholder="/path/to/qabfe_run_or_batch",
                                )
                            ],
                        ),
                        html.Div(
                            style={"flex": "1 1 220px"},
                            children=[
                                _labeled_input(
                                    html,
                                    dcc,
                                    "Experimental \u0394G CSV/JSON (optional)",
                                    "md3-qabfe-exp-path",
                                    value="",
                                    placeholder="/path/to/exp_dg.csv",
                                )
                            ],
                        ),
                        html.Button(
                            "Load Run / Batch", id="md3-qabfe-load-btn", n_clicks=0, className="md3-btn"
                        ),
                        html.Button(
                            "Recompute MBAR/BAR",
                            id="md3-qabfe-recompute-btn",
                            n_clicks=0,
                            className="md3-btn-secondary",
                        ),
                    ],
                ),
                html.Div(
                    style={
                        "display": "flex",
                        "gap": "12px",
                        "flexWrap": "wrap",
                        "marginTop": "10px",
                        "alignItems": "center",
                    },
                    children=[
                        html.Div(
                            style={"minWidth": "230px"},
                            children=[
                                _labeled_dropdown(
                                    html,
                                    dcc,
                                    "Batch Target",
                                    "md3-qabfe-batch-target-select",
                                    batch_opts,
                                    value=batch_opts[0]["value"] if batch_opts else None,
                                    clearable=True,
                                )
                            ],
                        ),
                        html.Div(
                            style={"minWidth": "210px"},
                            children=[
                                _labeled_dropdown(
                                    html,
                                    dcc,
                                    "Stage / Leg",
                                    "md3-qabfe-stage-select",
                                    stage_opts,
                                    value=first_stage,
                                    clearable=True,
                                )
                            ],
                        ),
                        html.Div(
                            style={"minWidth": "130px"},
                            children=[
                                _labeled_input(
                                    html,
                                    dcc,
                                    "Replicate (0-based)",
                                    "md3-qabfe-rep-select",
                                    value=0,
                                    input_type="number",
                                )
                            ],
                        ),
                        html.Div(
                            id="md3-qabfe-run-summary-badges",
                            className="md3-note-rule",
                            style={"flex": "1 1 240px"},
                            children=[html.Span("Ready to inspect Q-ABFE results.")],
                        ),
                    ],
                ),
            ],
        ),
        html.Section(
            id="md3-qabfe-sec-cycle",
            className="md3-card",
            children=[
                html.Div(
                    className="md3-card-title-row",
                    children=[
                        html.H3("Thermodynamic Cycle Waterfall & Components"),
                        build_export_fig_button("md3-qabfe-waterfall-graph"),
                    ],
                ),
                html.Div(
                    style=two_up,
                    children=[
                        html.Div(
                            className="md3-card-section",
                            children=[
                                dcc.Graph(
                                    id="md3-qabfe-waterfall-graph",
                                    figure=waterfall_fig,
                                    config=QFEP_GRAPH_CONFIG,
                                )
                            ],
                        ),
                        html.Div(
                            className="md3-card-section",
                            children=[
                                html.H4("Cycle Components"),
                                html.Div(
                                    id="md3-qabfe-cycle-table",
                                    children=_render_cycle_table(html, cycle_rows),
                                ),
                            ],
                        ),
                    ],
                ),
            ],
        ),
        html.Section(
            id="md3-qabfe-sec-diagnostics",
            className="md3-card",
            children=[
                html.Div(
                    className="md3-card-title-row",
                    children=[
                        html.H3("MBAR Overlap & Replicate Convergence"),
                        html.Div(
                            style={"display": "flex", "gap": "8px"},
                            children=[
                                build_export_fig_button("md3-qabfe-overlap-graph", label="Export Overlap"),
                                build_export_fig_button(
                                    "md3-qabfe-convergence-graph", label="Export Convergence"
                                ),
                            ],
                        ),
                    ],
                ),
                html.Div(
                    style=two_up,
                    children=[
                        html.Div(
                            className="md3-card-section",
                            children=[
                                dcc.Graph(
                                    id="md3-qabfe-overlap-graph",
                                    figure=overlap_fig,
                                    config=QFEP_GRAPH_CONFIG,
                                )
                            ],
                        ),
                        html.Div(
                            className="md3-card-section",
                            children=[
                                dcc.Graph(
                                    id="md3-qabfe-convergence-graph",
                                    figure=conv_fig,
                                    config=QFEP_GRAPH_CONFIG,
                                )
                            ],
                        ),
                    ],
                ),
            ],
        ),
        html.Section(
            id="md3-qabfe-sec-boresch",
            className="md3-card",
            children=[
                html.Div(
                    className="md3-card-title-row",
                    children=[
                        html.H3("Boresch Restraint Diagnostics"),
                        build_export_fig_button("md3-qabfe-boresch-graph"),
                    ],
                ),
                dcc.Graph(
                    id="md3-qabfe-boresch-graph",
                    figure=boresch_fig,
                    config=QFEP_GRAPH_CONFIG,
                ),
            ],
        ),
        html.Section(
            id="md3-qabfe-sec-batch",
            className="md3-card",
            children=[
                html.Div(
                    className="md3-card-title-row",
                    children=[
                        html.H3("Multi-Ligand Batch Summary & Correlation"),
                        html.Div(
                            style={"display": "flex", "gap": "8px", "flexWrap": "wrap"},
                            children=[
                                build_export_fig_button("md3-qabfe-batch-corr-graph"),
                                html.Button(
                                    "Export HTML Report",
                                    id="md3-qabfe-export-html-btn",
                                    n_clicks=0,
                                    className="md3-btn-secondary",
                                ),
                                html.Button(
                                    "Export Benchmark CSV",
                                    id="md3-qabfe-export-csv-btn",
                                    n_clicks=0,
                                    className="md3-btn-secondary",
                                ),
                            ],
                        ),
                    ],
                ),
                html.Div(id="md3-qabfe-report-status", className="md3-caption"),
                html.Div(
                    id="md3-qabfe-batch-kpis",
                    className="md3-kpi-strip",
                    children=format_kpi_cards((initial_batch.get("metrics") or {}).get("bootstrap") or {"n": 0}, html=html),
                ),
                html.Div(
                    style=two_up,
                    children=[
                        html.Div(
                            className="md3-card-section",
                            children=[
                                dcc.Graph(
                                    id="md3-qabfe-batch-corr-graph",
                                    figure=batch_fig,
                                    config=QFEP_GRAPH_CONFIG,
                                )
                            ],
                        ),
                        html.Div(
                            className="md3-card-section",
                            children=[
                                html.Div(
                                    id="md3-qabfe-batch-table",
                                    children=_render_batch_table(html, initial_batch),
                                ),
                            ],
                        ),
                    ],
                ),
            ],
        ),
        html.Section(
            id="md3-qabfe-sec-compare",
            className="md3-card",
            children=[
                html.Div(
                    className="md3-card-title-row",
                    children=[
                        html.H3("Compare vs QligFEP"),
                        build_export_fig_button("md3-qabfe-compare-graph"),
                    ],
                ),
                html.Div(
                    className="md3-form-grid",
                    style={"alignItems": "end", "marginBottom": "10px"},
                    children=[
                        _labeled_input(
                            html,
                            dcc,
                            "Companion QligFEP Project Directory",
                            "md3-qabfe-compare-qligfep-dir",
                            placeholder="/path/to/qligfep_run",
                        ),
                        html.Button(
                            "Compare vs QligFEP",
                            id="md3-qabfe-compare-btn",
                            n_clicks=0,
                            className="md3-btn",
                        ),
                    ],
                ),
                html.Div(id="md3-qabfe-compare-metrics", className="md3-kpi-strip"),
                dcc.Graph(
                    id="md3-qabfe-compare-graph",
                    figure=build_abfe_vs_rbfe_figure(None, theme=theme),
                    config=QFEP_GRAPH_CONFIG,
                ),
            ],
        ),
        html.Section(
            id="md3-qabfe-sec-resubmit",
            className="md3-card",
            children=[
                html.H3("Targeted Stage / Replicate Resubmission (resubmit_selected.sh)"),
                html.Div(
                    className="md3-form-grid",
                    style={
                        "alignItems": "end",
                        "gridTemplateColumns": "repeat(auto-fit, minmax(170px, 1fr))",
                    },
                    children=[
                        html.Div(
                            style={"gridColumn": "1 / -1"},
                            children=[
                                html.Div("Target Stages / Legs", className="md3-field-label"),
                                dcc.Checklist(
                                    id="md3-qabfe-resubmit-stages",
                                    options=resubmit_opts,
                                    value=[resubmit_opts[0]["value"]] if resubmit_opts else [],
                                    labelStyle={
                                        "display": "inline-block",
                                        "marginRight": "12px",
                                        "fontSize": "var(--fs-small)",
                                    },
                                ),
                            ],
                        ),
                        _labeled_dropdown(
                            html,
                            dcc,
                            "Strategy",
                            "md3-qabfe-resubmit-strategy",
                            [
                                {"label": "failed (missing/crashed reps)", "value": "failed"},
                                {"label": "extend_reps (append seeds)", "value": "extend_reps"},
                                {"label": "extend_md (extend steps)", "value": "extend_md"},
                            ],
                            value="failed",
                        ),
                        _labeled_dropdown(
                            html,
                            dcc,
                            "Runner Mode",
                            "md3-qabfe-resubmit-mode",
                            [
                                {"label": "slurm (sbatch)", "value": "slurm"},
                                {"label": "local (bash)", "value": "local"},
                            ],
                            value="slurm",
                        ),
                        _labeled_input(
                            html,
                            dcc,
                            "Extra Replicates",
                            "md3-qabfe-resubmit-extra-reps",
                            value=2,
                            input_type="number",
                        ),
                        _labeled_input(
                            html,
                            dcc,
                            "Step Multiplier",
                            "md3-qabfe-resubmit-mult",
                            value=2.0,
                            input_type="number",
                        ),
                        html.Button(
                            "Generate resubmit_selected.sh",
                            id="md3-qabfe-resubmit-btn",
                            n_clicks=0,
                            className="md3-btn",
                        ),
                    ],
                ),
                html.Pre(
                    id="md3-qabfe-resubmit-output",
                    className="md3-log-pre",
                    children="Select stages and generate targeted resubmission plan.",
                ),
            ],
        ),
    ]
    sections = [
        {"id": "md3-qabfe-sec-controls", "label": "Run & Batch"},
        {"id": "md3-qabfe-sec-cycle", "label": "Cycle Waterfall", "count": len(cycle_rows)},
        {"id": "md3-qabfe-sec-diagnostics", "label": "Overlap & Convergence"},
        {"id": "md3-qabfe-sec-boresch", "label": "Boresch Anchors"},
        {"id": "md3-qabfe-sec-batch", "label": "Batch Summary", "count": len(batch_opts)},
        {"id": "md3-qabfe-sec-compare", "label": "Compare vs QligFEP"},
        {"id": "md3-qabfe-sec-resubmit", "label": "Resubmission"},
    ]
    return [
        html.Div(
            className="md3-panel-header",
            children=[
                html.H2("Q-ABFE \u00b7 Cycle Diagnostics & Batch Analysis"),
                html.Span(
                    "Mode B \u2014 waterfall, MBAR overlap, Boresch & resubmission", className="md3-caption"
                ),
            ],
        ),
        build_analysis_shell(
            sections,
            main_sections,
            [build_inspector_rows(inspector_rows)],
            inspector_title="Cycle Inspector",
            shell_id="md3-qabfe-analysis-shell",
        ),
    ]


def build_qabfe_tab(
    *,
    theme: str = "light",
    project_state: Optional[Mapping[str, Any]] = None,
    mode: str = "analyze",
    user_path: Optional[Union[Path, str]] = None,
    hpc_backend: Any = None,
    **_: Any,
) -> Any:
    """Build the QABFE panel, rendering ONLY Mode A (``mode="setup"``) or Mode B (``"analyze"``)."""
    dash_mods = get_dash_modules()
    dcc = dash_mods["dcc"]
    html = dash_mods["html"]

    proj_path = str((project_state or {}).get("resolved_root") or (project_state or {}).get("path") or "")
    wf = str((project_state or {}).get("workflow") or "")
    active_mode = normalize_mode(mode)

    initial_run = {}  # type: Dict[str, Any]
    initial_batch = {}  # type: Dict[str, Any]
    if active_mode == "analyze" and proj_path and Path(proj_path).exists():
        if wf == "qabfe_batch":
            initial_batch = load_qabfe_batch(proj_path)
            first_name = next(iter(initial_batch.get("runs", {})), None)
            if first_name:
                initial_run = initial_batch["runs"][first_name]
        elif wf == "qabfe":
            initial_run = load_qabfe_run(proj_path)

    if active_mode == "setup":
        setup_children = _build_qabfe_setup_children(
            html, dcc, theme=theme, user_path=user_path, env=get_execution_environment(hpc_backend)
        )
        analyze_children = []  # type: List[Any]
    else:
        setup_children = []
        analyze_children = _build_qabfe_analyze_children(
            html,
            dcc,
            theme=theme,
            proj_path=proj_path,
            initial_run=initial_run,
            initial_batch=initial_batch,
        )

    return html.Div(
        id="md3-qabfe-tab",
        children=[
            dcc.Store(id="md3-qabfe-run-store", data=initial_run),
            dcc.Store(id="md3-qabfe-batch-store", data=initial_batch),
            dcc.Store(id="md3-qabfe-boresch-store", data={}),
            html.Div(
                id="md3-qabfe-setup-panel",
                style={"display": "block"} if active_mode == "setup" else {"display": "none"},
                children=setup_children,
            ),
            html.Div(
                id="md3-qabfe-analyze-panel",
                style={"display": "block"} if active_mode != "setup" else {"display": "none"},
                children=analyze_children,
            ),
        ],
    )


def register_qabfe_callbacks(
    app: Any,
    *,
    hpc_backend: Any = None,
    job_runner: Any = None,
    user_path: Optional[Union[Path, str]] = None,
) -> None:
    """Register interactive Mode A and Mode B Dash callbacks for the QABFE tab (6 callbacks)."""
    dash_mods = get_dash_modules()
    html = dash_mods["html"]
    Input = dash_mods["Input"]
    Output = dash_mods["Output"]
    State = dash_mods["State"]
    callback_context = dash_mods["callback_context"]
    no_update = dash_mods["no_update"]

    @app.callback(
        [Output("md3-qabfe-setup-panel", "style"), Output("md3-qabfe-analyze-panel", "style")],
        [Input("md3-mode-switch", "value")],
    )
    def _switch_qabfe_submode(view_mode: Optional[str]):
        if view_mode == "setup":
            return {"display": "block"}, {"display": "none"}
        return {"display": "none"}, {"display": "block"}

    @app.callback(
        [
            Output("md3-qabfe-boresch-store", "data"),
            Output("md3-qabfe-mol-container", "children"),
            Output("md3-qabfe-boresch-preview-summary", "children"),
        ],
        [Input("md3-qabfe-preview-anchors-btn", "n_clicks"), Input("md3-qabfe-mol-reset-btn", "n_clicks")],
        [
            State("md3-qabfe-protein-pdb", "value"),
            State("md3-qabfe-ligand-pdb", "value"),
            State("md3-qabfe-ligand-path", "value"),
            State("md3-qabfe-trajectory-path", "value"),
            State("md3-qabfe-lig-resname", "value"),
            State("md3-qabfe-sphere-radius", "value"),
            State("md3-qabfe-center", "value"),
            State("md3-qabfe-temperature", "value"),
            State("md3-qabfe-boresch-store", "data"),
            State("md3-theme-store", "data"),
        ],
    )
    def _preview_anchors(
        n_clicks: Optional[int],
        reset_clicks: Optional[int],
        protein_pdb: Optional[str],
        ligand_pdb: Optional[str],
        ligand_path: Optional[str],
        trajectory_path: Optional[str],
        lig_resname: Optional[str],
        sphere_radius: Optional[float],
        center_str: Optional[str],
        temperature: Optional[float],
        boresch_state: Optional[Dict[str, Any]] = None,
        theme_val: Optional[str] = None,
    ):
        cur_theme = theme_val or "light"
        triggered = getattr(callback_context, "triggered", None) or []
        trig_id = triggered[0].get("prop_id", "").split(".", 1)[0] if triggered else ""
        default_spec = build_mol_viewer_spec(theme=cur_theme, sphere_radius=float(sphere_radius or 25.0))

        if trig_id == "md3-qabfe-mol-reset-btn":
            if not reset_clicks:
                return no_update, no_update, no_update
            spec = (boresch_state or {}).get("viewer_spec") or default_spec
            return no_update, _qabfe_viewer(spec, theme=cur_theme, nonce=reset_clicks), no_update

        if not n_clicks:
            return (
                {},
                _qabfe_viewer(default_spec, theme=cur_theme),
                html.P(
                    "Click 'Preview Anchors' to compute optimal Boresch anchors.", className="md3-caption"
                ),
            )
        if not protein_pdb:
            return (
                {},
                _qabfe_viewer(default_spec, theme=cur_theme),
                html.P("Enter a Protein Complex PDB path first.", style={"color": GRADE_COLORS["fair"]}),
            )
        center = None
        if center_str and str(center_str).strip():
            try:
                parts = [float(x) for x in str(center_str).replace(",", " ").split()]
            except ValueError:
                parts = []
            if len(parts) == 3:
                center = parts
        try:
            sdf_arg = (
                ligand_path if (ligand_path and str(ligand_path).lower().endswith((".sdf", ".mol"))) else None
            )
            pdb_arg = ligand_pdb or (
                ligand_path if (ligand_path and str(ligand_path).lower().endswith(".pdb")) else None
            )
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
            return (
                prev,
                _qabfe_viewer(prev["viewer_spec"], theme=cur_theme, nonce=n_clicks),
                _render_boresch_preview_summary(html, prev),
            )
        except Exception as exc:
            return (
                {},
                _qabfe_viewer(default_spec, theme=cur_theme),
                html.P(f"Anchor preview error: {exc}", style={"color": GRADE_COLORS["bad"]}),
            )

    @app.callback(
        [
            Output("md3-qabfe-setup-status", "children"),
            Output("md3-qabfe-submit-guide", "children"),
            Output("md3-qabfe-thermostat", "value"),
            Output("md3-qabfe-tau-t", "value"),
            Output("md3-qabfe-protein-pdb", "value"),
            Output("md3-qabfe-batch-panel", "style"),
        ],
        [
            Input("md3-qabfe-export-btn", "n_clicks"),
            Input("md3-qabfe-write-only-btn", "n_clicks"),
            Input("md3-qabfe-timestep", "value"),
            Input("md3-membrane-result-store", "data"),
            Input("md3-qabfe-setup-mode", "value"),
        ],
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
            State("md3-qabfe-hmr-mass", "value"),
            State("md3-qabfe-fast-nonbond-toggle", "value"),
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
            State("md3-qabfe-hmr-toggle", "value"),
            State("md3-qabfe-hmr-qatoms-toggle", "value"),
            State("md3-qabfe-compact-toggle", "value"),
            State("md3-qabfe-thermostat", "value"),
            State("md3-qabfe-tau-t", "value"),
            State("md3-qabfe-batch-sdf", "value"),
            State("md3-qabfe-exp-key", "value"),
            State("md3-qabfe-batch-workers", "value"),
        ],
    )
    def _export_setup(
        n_clicks: Optional[int],
        write_clicks: Optional[int],
        timestep: Optional[str] = None,
        mem_result: Optional[Dict[str, Any]] = None,
        setup_mode: Optional[str] = None,
        ligand_path: Optional[str] = None,
        ligand_pdb: Optional[str] = None,
        ligand_lib: Optional[str] = None,
        ligand_prm: Optional[str] = None,
        protein_pdb: Optional[str] = None,
        water_pdb: Optional[str] = None,
        trajectory_path: Optional[str] = None,
        out_dir: Optional[str] = None,
        lig_resname: Optional[str] = None,
        cysbond: Optional[str] = None,
        center_str: Optional[str] = None,
        sphere_radius: Optional[float] = None,
        mode_val: Optional[str] = None,
        protocol_val: Optional[str] = None,
        charge_mode: Optional[str] = None,
        softcore: Optional[str] = None,
        ff_val: Optional[str] = None,
        hmr_mass: Any = None,
        fast_nonbond_toggle: Any = None,
        nb_precision: Optional[str] = None,
        cluster_val: Optional[str] = None,
        replicates: Optional[int] = None,
        temperature: Optional[float] = None,
        n_restr: Optional[int] = None,
        n_elec: Optional[int] = None,
        n_vdw: Optional[int] = None,
        prod_steps: Optional[int] = None,
        n_switches: Optional[int] = None,
        switch_steps: Optional[int] = None,
        setup_flags: Optional[List[str]] = None,
        scratch_dir: Optional[str] = None,
        hmr_toggle: Any = None,
        hmr_qatoms_toggle: Any = None,
        compact_toggle: Any = None,
        thermostat: Optional[str] = None,
        tau_t: Optional[float] = None,
        batch_sdf: Optional[str] = None,
        exp_key: Optional[str] = None,
        batch_workers: Optional[int] = None,
    ):
        triggered = getattr(callback_context, "triggered", None) or []
        trig_id = triggered[0].get("prop_id", "").split(".", 1)[0] if triggered else ""
        if trig_id == "md3-qabfe-timestep":
            if timestep == "4fs":
                return no_update, no_update, "csvr", 100.0, no_update, no_update
            return no_update, no_update, no_update, no_update, no_update, no_update
        if trig_id == "md3-membrane-result-store":
            if isinstance(mem_result, dict) and mem_result.get("pdb_path") and mem_result.get("target_tab") == "qabfe":
                return no_update, no_update, no_update, no_update, str(mem_result["pdb_path"]), no_update
            return no_update, no_update, no_update, no_update, no_update, no_update
        if trig_id == "md3-qabfe-setup-mode":
            panel_style = (
                {"display": "block", "marginBottom": "12px"}
                if setup_mode == "batch"
                else {"display": "none", "marginBottom": "12px"}
            )
            return no_update, no_update, no_update, no_update, no_update, panel_style
        if not (n_clicks or write_clicks) or trig_id not in (
            "md3-qabfe-export-btn",
            "md3-qabfe-write-only-btn",
        ):
            return html.Span("Ready to configure Q-ABFE."), no_update, no_update, no_update, no_update, no_update
        flags = set(setup_flags or [])
        hmr_on = toggle_is_on(hmr_toggle)
        ts_val, mass_val = _resolve_qabfe_hmr(hmr_on, timestep, hmr_mass)
        eff_thermostat = "csvr" if (ts_val == "4fs" and not thermostat) else (thermostat or None)
        eff_tau_t = float(tau_t) if tau_t not in (None, "") else (100.0 if eff_thermostat == "csvr" else None)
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
            "forcefield": ff_val or QABFE_FORCE_FIELD,
            "timestep": ts_val,
            "hmr_mass": mass_val,
            "hmr_qatoms": bool((hmr_on or ts_val == "4fs") and toggle_is_on(hmr_qatoms_toggle)),
            "thermostat": eff_thermostat,
            "tau_t": eff_tau_t,
            "compact_outputs": toggle_is_on(compact_toggle),
            "scratch_dir": cleaned_scratch,
            "fast_nonbond": "on" if toggle_is_on(fast_nonbond_toggle) else "off",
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
            "batch_sdf": batch_sdf or ligand_path,
            "exp_key": exp_key or "r_exp_dg",
            "workers": int(batch_workers or 4),
        }
        if setup_mode == "batch":
            try:
                bres = export_qabfe_batch_bundle(params, user_clusters_path=user_path)
            except Exception as exc:
                return (
                    html.Span(f"Batch setup failed: {exc}", style={"color": GRADE_COLORS["bad"]}),
                    no_update,
                    no_update,
                    no_update,
                    no_update,
                    no_update,
                )
            status = html.Span(
                f"Wrote Q-ABFE Batch ({bres['n_ligands']} ligands) to {bres['out_dir']} | "
                f"timestep={bres['timestep']}, thermostat={bres.get('thermostat') or 'default'}"
            )
            guide = html.Pre(
                f"# Batch manifest: {bres['batch_manifest']}\n# Submit script: {bres['submit_batch']}\n{bres['cli_command']}",
                className="md3-log-pre",
            )
            return status, guide, no_update, no_update, no_update, no_update
        try:
            res = export_qabfe_cluster_bundle(
                params,
                hpc_backend=None,
                user_clusters_path=user_path,
            )
        except Exception as exc:
            return (
                html.Span(f"Setup export failed: {exc}", style={"color": GRADE_COLORS["bad"]}),
                no_update,
                no_update,
                no_update,
                no_update,
                no_update,
            )
        env = get_execution_environment(hpc_backend)
        submit_now = trig_id == "md3-qabfe-export-btn" and bool(env.get("can_submit_now"))
        result = dispatch_submission(
            res["out_dir"], backend=hpc_backend, runner=job_runner, submit_now=submit_now
        )
        status = html.Span(
            f"Wrote {res['protocol'].upper()} ({res['mode']}) bundle to {res['out_dir']} | "
            f"timestep={res['timestep']}, hmr_mass={res['hmr_mass']}, non_bond={res['interval_non_bond']}, "
            f"charge_mode={res['charge_mode']}"
        )
        return status, render_dispatch_result(result, bundle_dir=str(res["out_dir"])), no_update, no_update, no_update, no_update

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
            state_dir = str(
                (project_state or {}).get("resolved_root") or (project_state or {}).get("path") or ""
            )
            if wf not in ("qabfe", "qabfe_batch") or not state_dir or not Path(state_dir).exists():
                return (no_update,) * 10
            target_dir = state_dir
            sync_dir_val: Any = state_dir
        elif trig_id == "md3-qabfe-batch-target-select" and current_batch and selected_target:
            target_dir = str(project_dir or "")
            sync_dir_val = no_update
        elif load_clicks or recompute_clicks:
            target_dir = str(
                project_dir
                or (project_state or {}).get("resolved_root")
                or (project_state or {}).get("path")
                or ""
            )
            sync_dir_val = no_update
        else:
            return (
                {},
                {},
                [],
                None,
                [],
                None,
                [],
                _render_batch_table(html, {}),
                build_batch_correlation_figure({}),
                no_update,
            )

        if trig_id == "md3-qabfe-batch-target-select" and current_batch and selected_target:
            runs = current_batch.get("runs") or {}
            run_data = runs.get(selected_target, {})
            batch_data = current_batch
        else:
            if not target_dir:
                return (
                    {},
                    {},
                    [],
                    None,
                    [],
                    None,
                    [],
                    _render_batch_table(html, {}),
                    build_batch_correlation_figure({}),
                    no_update,
                )
            recompute = trig_id == "md3-qabfe-recompute-btn"
            p = Path(target_dir)
            if not recompute:
                batch_probe = load_qabfe_batch(p, exp_data=exp_path or None)
                if len(batch_probe.get("targets", [])) > 1 or (
                    len(batch_probe.get("targets", [])) == 1
                    and Path(batch_probe["targets"][0]["project_dir"]) != p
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
            Output("md3-qabfe-batch-kpis", "children"),
            Output("md3-qabfe-compare-metrics", "children"),
            Output("md3-qabfe-compare-graph", "figure"),
            Output("md3-qabfe-report-status", "children"),
        ],
        [
            Input("md3-qabfe-run-store", "data"),
            Input("md3-qabfe-stage-select", "value"),
            Input("md3-qabfe-rep-select", "value"),
            Input("md3-qabfe-batch-store", "data"),
            Input("md3-qabfe-compare-btn", "n_clicks"),
            Input("md3-qabfe-export-html-btn", "n_clicks"),
            Input("md3-qabfe-export-csv-btn", "n_clicks"),
        ],
        [
            State("md3-qabfe-compare-qligfep-dir", "value"),
            State("md3-theme-store", "data"),
            State("md3-qabfe-project-dir", "value"),
        ],
    )
    def _refresh_run_visuals(
        run_data: Optional[Dict[str, Any]],
        stage_key: Optional[str],
        rep_idx: Optional[int],
        batch_data: Optional[Dict[str, Any]] = None,
        compare_clicks: Optional[int] = None,
        export_html_clicks: Optional[int] = None,
        export_csv_clicks: Optional[int] = None,
        qligfep_dir: Optional[str] = None,
        theme_val: Optional[str] = None,
        proj_dir: Optional[str] = None,
    ):
        cur_theme = theme_val or "light"
        triggered = getattr(callback_context, "triggered", None) or []
        trig_id = triggered[0].get("prop_id", "").split(".", 1)[0] if triggered else ""

        data = run_data or {"mode": "abfe", "protocol": "eq", "status": "empty"}
        grade = str(data.get("grade", "missing"))
        flags_txt = ", ".join(data.get("qc_flags") or []) or "PASS"
        dg_val = data.get("dg_total_kcal")
        sem_val = data.get("sem_kcal")
        summary = [
            _render_qc_badge(html, flags_txt, grade),
            html.Span(
                f" | {data.get('name', 'Run')} ({data.get('protocol', 'eq')}/{data.get('mode', 'abfe')}, {data.get('status', 'empty')}) "
                + (
                    f"| {data.get('result_label', 'dG')} = {float(dg_val):+.3f} \u00b1 {float(sem_val or 0.0):.3f} kcal/mol"
                    if dg_val is not None
                    else ""
                ),
                className="md3-caption",
            ),
        ]
        rep_i = int(rep_idx or 0)
        batch_boot = ((batch_data or {}).get("metrics") or {}).get("bootstrap") or {"n": 0}
        batch_kpis = format_kpi_cards(batch_boot, html=html)

        cmp_metrics: Any = no_update
        cmp_fig: Any = no_update
        if trig_id == "md3-qabfe-compare-btn" and compare_clicks:
            if batch_data and qligfep_dir and str(qligfep_dir).strip():
                try:
                    cmp_res = compare_qabfe_vs_qligfep(batch_data, str(qligfep_dir).strip())
                    cmp_metrics = format_kpi_cards(cmp_res.get("kpis") or {"n": 0}, html=html)
                    cmp_fig = build_abfe_vs_rbfe_figure(cmp_res, theme=cur_theme)
                except Exception as exc:
                    cmp_metrics = html.Span(f"Comparison error: {exc}", className="md3-caption")
                    cmp_fig = build_abfe_vs_rbfe_figure(None, theme=cur_theme)
            else:
                cmp_metrics = html.Span("Load a Q-ABFE batch and specify a companion QligFEP directory.", className="md3-caption")
                cmp_fig = build_abfe_vs_rbfe_figure(None, theme=cur_theme)
        elif trig_id in ("", "md3-qabfe-batch-store"):
            cmp_metrics = []
            cmp_fig = build_abfe_vs_rbfe_figure(None, theme=cur_theme)

        report_status: Any = no_update
        if trig_id in ("md3-qabfe-export-html-btn", "md3-qabfe-export-csv-btn") and (export_html_clicks or export_csv_clicks):
            payload = dict(batch_data) if (batch_data and batch_data.get("targets")) else dict(data)
            root = Path(str(payload.get("batch_dir") or payload.get("project_dir") or proj_dir or Path.cwd()))
            out_dir = root / "reports"
            if trig_id == "md3-qabfe-export-html-btn":
                out_path = out_dir / "qabfe_benchmark_report.html"
                generate_qabfe_report(payload, theme=cur_theme, output_path=out_path)
                report_status = f"Exported offline HTML report to {out_path}"
            else:
                out_path = out_dir / "qabfe_benchmark_metrics.csv"
                export_benchmark_csv("qabfe", payload, output_path=out_path)
                report_status = f"Exported benchmark CSV to {out_path}"

        return (
            summary,
            build_cycle_waterfall_figure(data),
            _render_cycle_table(html, build_cycle_component_table(data)),
            build_mbar_overlap_figure(data, stage_key=stage_key, replicate_idx=rep_i),
            build_stage_convergence_figure(data, stage_key=stage_key, leg=stage_key or "water"),
            build_boresch_diagnostics_figure(
                data.get("boresch_logs", {}), boresch_params=data.get("boresch_params")
            ),
            batch_kpis,
            cmp_metrics,
            cmp_fig,
            report_status,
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
            return "Enter or load a Q-ABFE project directory first."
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
