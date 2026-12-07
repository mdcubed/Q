"""QresFEP Dash tab — Protein Residue Mutation FEP Setup & Results on shared v3 template.

Results view uses the shared method-agnostic ``results_layout.py`` builders:
summary strip (Temperature + Estimator + status counts + stats + conditional exclusions + actions),
55%/45% split primary ΔΔG bar chart + AG Grid collection table, experimental correlation card,
slide-over Detail Drawer (lazy Convergence & Structure tabs), and Resubmission dialog.

Setup mode (``mode="setup"``) stays cleanly intact pending Phase 5.
All Dash imports occur dynamically via ``get_dash_modules`` (Python 3.6 / Dash 1.14.0 safe).
"""

import json
import math
import shlex
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

from QligFEP.resfep_protocols import DEFAULT_PRODUCTION_STEPS

from .. import get_dash_modules
from ..components.corr_plot import format_kpi_cards
from ..components.graph_view import QFEP_GRAPH_CONFIG
from ..components.home_views import (
    EXPORT_FIG_OPEN_TYPE,
    build_membrane_prep_button,
    build_setting_row,
    build_toggle_switch,
    dispatch_submission,
    get_execution_environment,
    manual_submit_commands,
    normalize_mode,
    render_dispatch_result,
    status_pill,
    toggle_is_on,
)
from ..components.hints import with_hint
from ..components.icons import ICON_COLOR_HEADING, icon_button
from ..help_text import hint_text
from ..components.mol_viewer import build_mol_viewer_component, build_mol_viewer_spec
from ..components.results_layout import (
    build_correlation_card,
    build_detail_drawer,
    build_empty_state,
    build_resubmission_dialog,
    build_split_primary_table,
    build_status_filter_options,
    build_summary_count_children,
    build_summary_stat_nodes,
    build_summary_strip,
)
from ..components.setup_layout import (
    build_asrun_header,
    build_folded_group,
    build_provenance_row,
    build_review_write_card,
    build_run_record_card,
    build_setup_shell,
    build_setup_step,
    build_viewer_placeholder,
)
from ..reports import export_benchmark_csv, generate_qresfep_report
from ..services.provenance import has_existing_run_or_manifest, load_setup_provenance
from ..services.qresfep_service import (
    QRESFEP_FORCE_FIELD,
    QRESFEP_FORCE_FIELDS,
    QRESFEP_PROTOCOLS,
    build_ddg_bar_figure,
    build_exp_scatter_figure,
    build_qresfep_resubmit_plan,
    build_stage_convergence_figure,
    compute_3d_heatmap_colors,
    compute_qresfep_summary_stats,
    discover_qresfep_temperatures,
    export_or_run_qresfep_setup,
    format_qresfep_status_reason,
    generate_alanine_scan,
    get_qresfep_protocol_defaults,
    load_qresfep_project,
    parse_pdb_residues,
    qresfep_forcefield_options,
    qresfep_row_flags,
    qresfep_submit_all_text,
    validate_qresfep_setup_plan,
)
from .cluster_tab import get_all_profiles

try:
    import dash_ag_grid as dag
except ImportError:
    dag = None

SELECTED_MUTATION_STORE = "md3-selected-mutation-store"

QRESFEP_ESTIMATOR_OPTIONS = [
    {"label": "BAR", "value": "dG_bar"},
    {"label": "MBAR", "value": "mbar"},
    {"label": "Zwanzig Avg", "value": "dG"},
    {"label": "Forward", "value": "dG_forward"},
    {"label": "Reverse", "value": "dG_reverse"},
]

QRESFEP_FLAG_DEFS = (
    ("failed_reps", "Failed replicates"),
    ("high_hyst", "High hysteresis"),
    ("high_sem", "High SEM"),
    ("needs_resubmit", "Needs resubmit"),
    ("excluded", "Excluded"),
)


def _fmt_val(val: Optional[float], *, signed: bool = False) -> str:
    if val is None:
        return "\u2014"
    v = float(val)
    if not math.isfinite(v):
        return "\u2014"
    if signed:
        if v < 0:
            return f"\u2212{abs(v):.2f}"
        if v > 0:
            return f"+{v:.2f}"
        return "0.00"
    return f"{v:.2f}"


def _fmt_stat_val(val: Optional[float]) -> str:
    if val is None or not math.isfinite(float(val)):
        return "\u2014"
    return f"{float(val):.2f}"


def _qresfep_strip_stats(stats_payload: Mapping[str, Any]) -> List[Dict[str, Any]]:
    metrics = stats_payload.get("metrics") or {}
    n_exp = int(metrics.get("n_exp") or 0)
    r_val = metrics.get("pearson_r")
    r_note = f" \u00b7 Pearson R = {r_val:.2f}" if r_val is not None and math.isfinite(float(r_val)) else ""
    tip = (
        f"N = {n_exp} with experimental \u0394\u0394G{r_note}"
        if n_exp > 0
        else "Attach experimental CSV via Project menu to compute validation stats"
    )
    return [
        {"label": "RMSE", "value": _fmt_stat_val(metrics.get("rmse")), "tooltip": tip},
        {"label": "MUE", "value": _fmt_stat_val(metrics.get("mue")), "tooltip": tip},
        {"label": "\u03c1", "value": _fmt_stat_val(metrics.get("spearman_rho")), "tooltip": tip},
        {"label": "R\u00b2", "value": _fmt_stat_val(metrics.get("r2")), "tooltip": tip},
        {"label": "\u03c4", "value": _fmt_stat_val(metrics.get("kendall_tau")), "tooltip": tip},
    ]


def qresfep_status_and_flag_counts(
    triage_rows: Sequence[Mapping[str, Any]],
    excluded_mutations: Sequence[str] = (),
) -> Tuple[Dict[str, int], List[Dict[str, Any]]]:
    """Compute non-zero status chip counts and flag multi-select options."""
    excl_set = set(str(m) for m in (excluded_mutations or ()))
    bad_n = sum(1 for r in triage_rows if str(r.get("status") or "").upper() in ("BAD", "FAILED"))
    fair_n = sum(1 for r in triage_rows if str(r.get("status") or "").upper() == "FAIR")
    good_n = sum(1 for r in triage_rows if str(r.get("status") or "").upper() == "GOOD")
    status_counts = {"all": len(triage_rows), "bad": bad_n, "fair": fair_n, "good": good_n}

    flag_counts = {key: 0 for key, _ in QRESFEP_FLAG_DEFS}
    for r in triage_rows:
        mut = str(r.get("mutation") or "")
        for fkey in qresfep_row_flags(r, is_excluded=(mut in excl_set)):
            if fkey in flag_counts:
                flag_counts[fkey] += 1
    flag_opts = [
        {"label": lbl, "value": key, "count": flag_counts[key]}
        for key, lbl in QRESFEP_FLAG_DEFS
    ]
    return status_counts, flag_opts


def filter_qresfep_rows(
    triage_rows: Sequence[Mapping[str, Any]],
    *,
    status_filter: str = "all",
    selected_flags: Sequence[str] = (),
    search_query: str = "",
    excluded_mutations: Sequence[str] = (),
    show_excluded_only: bool = False,
) -> List[Dict[str, Any]]:
    """Filter QresFEP triage rows by status chip, Flags multi-select, search text, and exclusions."""
    excl_set = set(str(m) for m in (excluded_mutations or ()))
    st_key = str(status_filter or "all").lower()
    flag_set = set(str(f) for f in (selected_flags or ()) if str(f))
    q = str(search_query or "").strip().lower()

    out = []  # type: List[Dict[str, Any]]
    for r in triage_rows:
        mut = str(r.get("mutation") or "")
        is_excl = mut in excl_set
        if show_excluded_only and not is_excl:
            continue
        st = str(r.get("status") or "MISSING").upper()
        if st_key == "good" and st != "GOOD":
            continue
        if st_key == "fair" and st != "FAIR":
            continue
        if st_key == "bad" and st not in ("BAD", "FAILED"):
            continue
        if flag_set:
            rflags = set(qresfep_row_flags(r, is_excluded=is_excl))
            if not flag_set.issubset(rflags):
                continue
        if q and q not in mut.lower():
            continue
        out.append(dict(r))
    return out


def _replicates_pair_str(row: Mapping[str, Any]) -> str:
    p1_ok = int(row.get("protein_fep1_ok") or 0)
    p1_tot = int(row.get("protein_fep1_total") or 0)
    p2_ok = int(row.get("protein_fep2_ok") or 0)
    p2_tot = int(row.get("protein_fep2_total") or 0)
    p_tot = max(p1_tot, p2_tot)
    p_ok = min(p1_ok, p2_ok) if p2_tot > 0 else p1_ok

    t1_ok = int(row.get("tripeptide_fep1_ok") or 0)
    t1_tot = int(row.get("tripeptide_fep1_total") or 0)
    t2_ok = int(row.get("tripeptide_fep2_ok") or 0)
    t2_tot = int(row.get("tripeptide_fep2_total") or 0)
    t_tot = max(t1_tot, t2_tot)
    t_ok = min(t1_ok, t2_ok) if t2_tot > 0 else t1_ok
    return f"{p_ok}/{p_tot} \u00b7 {t_ok}/{t_tot}"


def _status_display_parts(row: Mapping[str, Any]) -> Tuple[str, str, str]:
    st = str(row.get("status") or "MISSING").upper()
    if st == "GOOD":
        return "\u25cf Good", "is-good", "good"
    if st == "FAIR":
        return "\u25b2 Fair", "is-fair", "fair"
    if st in ("BAD", "FAILED"):
        return "\u2715 Bad", "is-bad", "bad"
    return "\u25cb Missing", "is-missing", "missing"


def format_qresfep_table_rows(
    triage_rows: Sequence[Mapping[str, Any]],
    *,
    selected_mutation: Optional[str] = None,
    excluded_mutations: Sequence[str] = (),
) -> List[Dict[str, Any]]:
    """Format QresFEP triage rows for AG Grid and HTML fallback table (units in headers only)."""
    excl_set = set(str(m) for m in (excluded_mutations or ()))
    out = []  # type: List[Dict[str, Any]]
    for row in triage_rows:
        mut = str(row.get("mutation") or "")
        ddg = row.get("ddg")
        sem = row.get("ddg_sem")
        ddg_txt = (
            f"{_fmt_val(ddg, signed=True)} \u00b1 {_fmt_val(sem)}"
            if ddg is not None
            else "\u2014"
        )
        status_disp, status_cls, _ = _status_display_parts(row)
        out.append(
            {
                "mutation": mut,
                "ddg_calc_sem": ddg_txt,
                "ddg_exp": _fmt_val(row.get("exp_ddg"), signed=True),
                "error": _fmt_val(row.get("error"), signed=True),
                "max_hyst": _fmt_val(row.get("max_hysteresis")),
                "replicates": _replicates_pair_str(row),
                "status_display": status_disp,
                "status_reason_full": format_qresfep_status_reason(row, short=False),
                "status_class": status_cls,
                "excluded": mut in excl_set,
                "selected": selected_mutation is not None and mut == selected_mutation,
            }
        )
    return out


def build_qresfep_ag_grid_columns() -> List[Dict[str, Any]]:
    """Return AG Grid column definitions fitting 45% pane at 1440 px with zero horizontal scroll."""
    cell_pad = {"paddingLeft": "6px", "paddingRight": "6px", "fontSize": "12px"}
    num = {
        "sortable": True,
        "type": "rightAligned",
        "cellClass": "md3-num",
        "cellStyle": cell_pad,
    }
    return [
        {
            "field": "mutation",
            "headerName": "Mutation",
            "headerTooltip": hint_text("table.col.id"),
            "checkboxSelection": True,
            "headerCheckboxSelection": True,
            "sortable": True,
            "pinned": "left",
            "minWidth": 96,
            "cellStyle": {"paddingLeft": "4px", "paddingRight": "6px", "fontSize": "12px"},
        },
        dict(
            num,
            field="ddg_calc_sem",
            headerName="\u0394\u0394G calc (kcal/mol)",
            headerTooltip=hint_text("table.col.ddg"),
            minWidth=84,
            flex=1.15,
            wrapHeaderText=True,
        ),
        dict(
            num,
            field="ddg_exp",
            headerName="Exp",
            headerTooltip=hint_text("table.col.exp"),
            minWidth=46,
            flex=0.70,
            wrapHeaderText=True,
        ),
        dict(num, field="error", headerName="Error", headerTooltip=hint_text("table.col.error"), minWidth=46, flex=0.65),
        dict(
            num,
            field="max_hyst",
            headerName="Max hyst.",
            headerTooltip=hint_text("table.col.hyst"),
            minWidth=56,
            flex=0.80,
            wrapHeaderText=True,
        ),
        dict(
            num,
            field="replicates",
            headerName="Reps (P \u00b7 T)",
            headerTooltip=hint_text("table.col.reps_pt"),
            minWidth=64,
            flex=0.95,
            wrapHeaderText=True,
        ),
        {
            "field": "status_display",
            "headerName": "Status",
            "headerTooltip": hint_text("table.col.status"),
            "tooltipField": "status_reason_full",
            "sortable": True,
            "minWidth": 78,
            "flex": 1.15,
            "cellStyle": cell_pad,
        },
    ]


def _render_triage_table(
    html: Any,
    triage_rows: Sequence[Mapping[str, Any]],
    *,
    selected_mutation: Optional[str] = None,
    excluded_mutations: Sequence[str] = (),
) -> Any:
    if not triage_rows:
        empty = build_empty_state(
            "No QresFEP mutations match the current filters.",
            comp_id="qresfep-table-empty",
        )
        if dag is not None:
            return html.Div(
                children=[
                    empty,
                    html.Div(
                        style={"display": "none"},
                        children=[
                            dag.AgGrid(
                                id="qresfep-triage-grid",
                                rowData=[],
                                columnDefs=build_qresfep_ag_grid_columns(),
                            )
                        ],
                    ),
                ]
            )
        return empty

    formatted = format_qresfep_table_rows(
        triage_rows,
        selected_mutation=selected_mutation,
        excluded_mutations=excluded_mutations,
    )
    if dag is not None:
        is_short = len(formatted) <= 12
        grid_opts = {
            "rowSelection": "multiple",
            "suppressRowClickSelection": True,
            "rowHeight": 32,
            "headerHeight": 42,
            "wrapHeaderText": True,
            "autoHeaderHeight": True,
            "autoSizeStrategy": {"type": "fitGridWidth"},
            "tooltipShowDelay": 600,
            "tooltipHideDelay": 100,
        }
        if is_short:
            grid_opts["domLayout"] = "autoHeight"
        grid_kwargs = dict(
            id="qresfep-triage-grid",
            rowData=formatted,
            columnDefs=build_qresfep_ag_grid_columns(),
            columnSize="responsiveSizeToFit",
            defaultColDef={"resizable": True, "sortable": True, "suppressMenuHide": True, "wrapHeaderText": True, "autoHeaderHeight": True},
            getRowId="params.data.mutation",
            rowClassRules={
                "is-excluded": "params.data.excluded",
                "is-selected": "params.data.selected",
            },
            dashGridOptions=grid_opts,
            style={"width": "100%"} if is_short else {"height": "460px", "width": "100%"},
        )  # type: Dict[str, Any]
        try:
            return dag.AgGrid(**grid_kwargs)
        except TypeError:
            for key in ("columnSize", "getRowId", "rowClassRules"):
                grid_kwargs.pop(key, None)
            return dag.AgGrid(**grid_kwargs)

    headers = [
        ("Mutation", ""),
        ("\u0394\u0394G calc \u00b1 SEM (kcal/mol)", "md3-greek md3-num"),
        ("\u0394\u0394G exp (kcal/mol)", "md3-greek md3-num"),
        ("Error", "md3-num"),
        ("Max hysteresis", "md3-num"),
        ("Replicates (protein \u00b7 tripeptide)", "md3-num"),
        ("Status", ""),
    ]
    body_rows = []
    for row in formatted:
        cls = []
        if row.get("excluded"):
            cls.append("is-excluded")
        if row.get("selected"):
            cls.append("is-selected")
        body_rows.append(
            html.Tr(
                className=" ".join(cls),
                children=[
                    html.Td(
                        with_hint(
                            html.Button(
                                row["mutation"],
                                id={"type": "qresfep-row-btn", "index": row["mutation"]},
                                n_clicks=0,
                                type="button",
                                className="md3-btn-ghost",
                                **{"aria-label": f"Inspect mutation {row['mutation']}"},
                            ),
                            text="Inspect mutation diagnostics",
                        )
                    ),
                    html.Td(row["ddg_calc_sem"], className="md3-num md3-greek"),
                    html.Td(row["ddg_exp"], className="md3-num md3-greek"),
                    html.Td(row["error"], className="md3-num"),
                    html.Td(row["max_hyst"], className="md3-num"),
                    html.Td(row["replicates"], className="md3-num"),
                    html.Td(
                        with_hint(
                            html.Span(
                                row["status_display"],
                                className=f"md3-status-pill {row['status_class']}",
                            ),
                            text=row["status_reason_full"],
                        )
                    ),
                ],
            )
        )
    return html.Div(
        id="qresfep-triage-grid",
        className="md3-table-scroll",
        children=[
            html.Table(
                className="md3-table",
                children=[
                    html.Thead(html.Tr([html.Th(h, className=c) for h, c in headers])),
                    html.Tbody(body_rows),
                ],
            )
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


def _render_structure_tab_body(
    html: Any,
    dcc: Any,
    summary: Mapping[str, Any],
    selected_mut: Optional[str],
    *,
    vmax: float = 3.0,
    theme: str = "light",
) -> Any:
    rows = list(summary.get("triage_rows") or [])
    pdb_path = summary.get("pdb_path")
    heatmap_data = compute_3d_heatmap_colors(rows, pdb_path=pdb_path, vmax=vmax, theme=theme)
    mol_spec = dict(heatmap_data.get("mol_viewer_spec") or {})
    sel_row = next((r for r in rows if r.get("mutation") == selected_mut), None)
    sel_pos = int(sel_row["position"]) if sel_row and sel_row.get("position") is not None else None
    if sel_pos is not None:
        mol_spec["restraint_atoms"] = [sel_pos]

    vmax_popover = html.Div(
        className="md3-popover-wrap",
        children=[
            icon_button(
                "qresfep-vmax-btn",
                "settings",
                aria_label="Heatmap scale settings",
                hint_key="qres.results.vmax",
                color=ICON_COLOR_HEADING,
            ),
            html.Div(
                id="qresfep-vmax-popover",
                className="md3-popover-panel",
                children=[
                    html.Label(
                        "Heatmap cap \u00b1Vmax (kcal/mol)",
                        className="md3-field-label",
                    ),
                    dcc.Input(
                        id={"type": "qresfep-vmax-input", "index": "structure"},
                        type="number",
                        value=float(vmax),
                        min=0.5,
                        step=0.5,
                        debounce=True,
                        className="md3-input",
                        style={"width": "100%"},
                    ),
                ],
            ),
        ],
    )

    focus_txt = (
        f"Focused on {selected_mut}: \u0394\u0394G {_fmt_val(sel_row.get('ddg'), signed=True)} kcal/mol"
        if sel_row is not None
        else "Protein \u0394\u0394G heatmap"
    )
    header_row = html.Div(
        className="md3-card-title-row",
        children=[
            html.Span(focus_txt, className="md3-caption md3-greek"),
            vmax_popover,
        ],
    )

    dash_molstar = get_dash_modules().get("dash_molstar")
    if not pdb_path:
        viewer_node = build_empty_state(
            "No protein PDB structure found in project directory.",
            comp_id="qresfep-structure-empty",
        )
    elif dash_molstar is None:
        viewer_node = build_empty_state(
            "3D view needs WebGL",
            comp_id="qresfep-structure-empty",
        )
    else:
        viewer_node = html.Div(
            children=[
                build_mol_viewer_component(
                    mol_spec,
                    theme=theme,
                    component_id="qresfep-heatmap-mol-viewer",
                    height="320px",
                ),
                html.Div(
                    "3D view needs WebGL \u00b7 Teal stabilizing (\u2212) to crimson destabilizing (+)",
                    className="md3-caption",
                    style={"marginTop": "6px"},
                ),
            ]
        )
    return html.Div(children=[header_row, viewer_node])


def _extract_qres_control_id(control: Any) -> Optional[str]:
    cid = getattr(control, "id", None)
    if isinstance(cid, str) and cid:
        return cid
    children = getattr(control, "children", None)
    if isinstance(children, (list, tuple)):
        for ch in children:
            found = _extract_qres_control_id(ch)
            if found:
                return found
    elif children is not None:
        return _extract_qres_control_id(children)
    return None


def _qresfep_field(
    html: Any,
    label: str,
    control: Any,
    help_text: str = "",
    *,
    hint_key: Optional[str] = None,
) -> Any:
    ctrl_id = _extract_qres_control_id(control)
    lbl_inner = (
        html.Label(label, htmlFor=ctrl_id, className="md3-field-label")
        if ctrl_id
        else html.Span(label, className="md3-field-label")
    )
    lbl = with_hint(
        lbl_inner,
        hint_key,
        text=(None if hint_key else (help_text or label)),
    )
    return html.Div(className="md3-field", children=[lbl, control])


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


def _render_qresfep_viewer(
    html: Any,
    spec: Optional[Mapping[str, Any]],
    *,
    theme: str = "light",
    nonce: Any = 0,
    asrun: bool = False,
) -> List[Any]:
    """Render 160 px sphere placeholder until a PDB is loaded, or WebGL/Mol* (1-line fallback in As-run)."""
    has_pdb = bool(spec and (spec.get("pdb_path") or spec.get("pdb_text")))
    if not has_pdb:
        if asrun:
            return [html.P("Prepared PDB: unknown (no 3D scene recorded)", className="md3-caption")]
        return [
            build_viewer_placeholder(
                "Load a protein to preview the sphere",
                comp_id="qresfep-setup-mol-placeholder",
            )
        ]
    if get_dash_modules().get("dash_molstar") is None:
        if asrun:
            pdb_name = Path(str(spec.get("pdb_path") or "")).name if spec else "protein.pdb"
            return [html.P(f"3D structure: {pdb_name} (3D viewer requires WebGL)", className="md3-caption")]
        return [
            html.Div(
                id="qresfep-setup-mol-webgl-fallback",
                className="md3-viewer-placeholder",
                children=[html.Span("3D view needs WebGL", className="md3-caption")],
            )
        ]
    return [
        html.Div(
            key=f"qresfep-setup-mol-{nonce or 0}",
            children=[
                build_mol_viewer_component(
                    dict(spec or {}),
                    theme=theme,
                    component_id="qresfep-setup-mol-viewer",
                    height="260px",
                )
            ],
        )
    ]


def _qresfep_issue_target_id(msg: str) -> str:
    low = str(msg or "").lower()
    if "pdb" in low or "structure" in low or "chain" in low:
        return "qresfep-setup-pdb-input"
    if "mutation" in low or "residue" in low:
        return "qresfep-mutations-text"
    if "center" in low or "cog" in low or "sphere" in low or "boundary" in low:
        return "qresfep-cog-x"
    if "hmr" in low or "timestep" in low:
        return "qresfep-hmr-mass"
    if "cluster" in low:
        return "qresfep-cluster"
    return "qresfep-setup-workdir"


def _compute_qresfep_review_and_steps(
    *,
    pdb_path: Optional[str],
    chain: Optional[str],
    mutations_text: Optional[str],
    sphere_mode: Optional[str],
    cog_x: Any,
    cog_y: Any,
    cog_z: Any,
    radius: Any,
    nbo: Any,
    ff: Optional[str],
    cluster: Optional[str],
    flanks: Optional[str],
    windows: Any,
    sampling: Optional[str],
    start_lambda: Optional[str],
    timestep: Optional[str],
    hmr_mass: Any,
    fast_nonbond_toggle: Any,
    nb_precision: Optional[str],
    setup_temp: Optional[str],
    replicates: Any,
    prod_steps: Any,
    softcore: Optional[str],
    workdir: Optional[str],
    compact_toggle: Any,
    scratch_dir: Optional[str],
    hmr_toggle: Any,
    protocol_preset: Optional[str] = None,
    thermostat: Optional[str] = None,
    tau_t: Optional[float] = None,
    user_clusters_path: Optional[Union[Path, str]] = None,
    hmr_qatoms_toggle: Any = None,
) -> Dict[str, Any]:
    pdb_clean = str(pdb_path or "").strip()
    chain_clean = str(chain or "A").strip() or "A"
    mut_raw = str(mutations_text or "").strip()
    mut_tokens = [tok for tok in mut_raw.replace(",", " ").split() if tok.strip()]
    ff_clean = str(ff or QRESFEP_FORCE_FIELD)
    cluster_clean = str(cluster or "ILF")
    workdir_clean = str(workdir or "./qresfep_run").strip() or "./qresfep_run"
    sphere_clean = str(sphere_mode or "per_mutation")
    radius_val = float(radius or 25.0)
    nbo_val = float(nbo if nbo not in (None, "") else 3.0)
    win_val = int(windows or 25)
    rep_val = int(replicates or 10)
    temp_val = str(setup_temp or "298").strip() or "298"
    hmr_on = toggle_is_on(hmr_toggle)
    ts_val, mass_val = _resolve_hmr_protocol(hmr_on, timestep, hmr_mass)
    eff_thermostat = "csvr" if (ts_val == "4fs" and not thermostat) else (thermostat or None)
    eff_tau_t = float(tau_t) if tau_t not in (None, "") else (100.0 if eff_thermostat == "csvr" else None)
    center_arg = (
        [float(cog_x), float(cog_y), float(cog_z)]
        if sphere_clean == "shared_cog" and None not in (cog_x, cog_y, cog_z) and "" not in (cog_x, cog_y, cog_z)
        else None
    )

    try:
        plan = validate_qresfep_setup_plan(
            structure_path=pdb_clean,
            mutations=mut_raw,
            chain=chain_clean,
            force_field=ff_clean,
            cluster=cluster_clean,
            sphere_mode=sphere_clean,
            radius=radius_val,
            center=center_arg,
            neutralization_offset=nbo_val,
            protocol_preset=protocol_preset or "custom",
            tripeptide_flanks=flanks or "A",
            windows=win_val,
            sampling=sampling or "exponential",
            start=start_lambda or "1",
            timestep=ts_val,
            hmr_mass=mass_val,
            hmr_qatoms=toggle_is_on(hmr_qatoms_toggle),
            fast_nonbond="on" if toggle_is_on(fast_nonbond_toggle) else None,
            nb_precision=None if nb_precision in (None, "default") else nb_precision,
            thermostat=eff_thermostat,
            tau_t=eff_tau_t,
            temperature=temp_val,
            replicates=rep_val,
            production_steps=int(prod_steps or DEFAULT_PRODUCTION_STEPS),
            softcore_method=softcore or "standard",
            workdir=workdir_clean,
            compact_outputs=toggle_is_on(compact_toggle),
            scratch_dir=(str(scratch_dir or "").strip() or None),
            theme="light",
            user_clusters_path=user_clusters_path,
        )
    except Exception as exc:
        plan = {"ok": False, "errors": [str(exc)], "warnings": [], "cli_command": ""}

    issues = []  # type: List[Dict[str, str]]
    for err in plan.get("errors") or ():
        issues.append({"message": str(err), "target_id": _qresfep_issue_target_id(str(err))})
    for warn in plan.get("warnings") or ():
        issues.append({"message": str(warn), "target_id": _qresfep_issue_target_id(str(warn))})

    hmr_label = f"{ts_val} HMR" if (hmr_on or mass_val > 0.0) else ts_val
    sphere_lbl = "Shared -cog" if sphere_clean == "shared_cog" else "Per-mutation"
    pdb_name = Path(pdb_clean).name if pdb_clean else ""
    struct_sum = f"{pdb_name} \u00b7 Chain {chain_clean}" if pdb_clean else ""
    mut_sum = f"{len(mut_tokens)} mutation(s)" if mut_tokens else ""
    sphere_sum = f"{sphere_lbl} \u00b7 {radius_val:g} \u00c5"
    sim_sum = f"{ff_clean} \u00b7 {rep_val} reps \u00b7 {win_val} \u03bb \u00b7 {temp_val} K"
    cluster_sum = f"{cluster_clean} \u00b7 {workdir_clean}"

    review_rows = [
        ("Structure", struct_sum),
        ("Mutations", f"{len(mut_tokens)} ({ff_clean})"),
        ("Protocol", f"{win_val} \u03bb \u00b7 {rep_val} reps \u00b7 {hmr_label}"),
        ("Sphere", sphere_sum),
        ("Cluster", cluster_clean),
        ("Output", workdir_clean),
    ]
    return {
        "plan": plan,
        "step_summaries": {
            "structure": struct_sum,
            "mutations": mut_sum,
            "sphere": sphere_sum,
            "sim": sim_sum,
            "cluster": cluster_sum,
        },
        "review_rows": review_rows,
        "issues": issues,
        "cli_command": str(plan.get("cli_command") or ""),
    }


def _render_qresfep_postwrite(html: Any, files: Sequence[str], bundle_dir: str) -> List[Any]:
    cmds = manual_submit_commands(bundle_dir or "./qresfep_run")
    nodes = []  # type: List[Any]
    if files:
        nodes.append(
            html.Div(
                className="md3-review-files",
                children=[html.Code(str(f)) for f in files],
            )
        )
    nodes.append(
        html.Details(
            className="md3-folded-group",
            children=[
                html.Summary("Submit commands", className="md3-folded-summary"),
                html.Div(
                    style={"position": "relative", "marginTop": "6px"},
                    children=[
                        html.Pre(
                            "\n".join(str(c) for c in cmds),
                            id="qresfep-submit-cmds-pre",
                            className="md3-copy-block",
                        ),
                    ],
                ),
            ],
        )
    )
    return nodes


def _qresfep_prov_val(prov: Optional[Mapping[str, Any]], key: str, default: Any) -> Any:
    entry = (prov or {}).get(key)
    if not isinstance(entry, Mapping):
        return default
    if entry.get("mixed") or entry.get("source") == "unknown" or entry.get("value") in (None, ""):
        return default
    return entry.get("value")


def _build_qresfep_asrun(
    html: Any,
    dcc: Any,
    *,
    theme: str = "light",
    project_dir: str,
    provenance: Mapping[str, Any],
) -> List[Any]:
    """Build QresFEP As-run read-only Setup strictly from provenance (§2.1–2.3)."""
    fields = provenance.get("fields") or {}
    meta = provenance.get("_meta") or {}
    muts = list(meta.get("mutations") or [])
    struct_val = (fields.get("structure") or {}).get("value")
    s1_sum = Path(str(struct_val)).name if struct_val else ""
    s2_sum = "{0} mutation(s)".format(len(muts)) if muts else ""
    rad_v = (fields.get("sphere_radius") or {}).get("value")
    s3_sum = "{0} \u00c5".format(rad_v) if rad_v is not None else ""
    win_v = (fields.get("windows") or {}).get("value")
    rep_v = (fields.get("replicates") or {}).get("value")
    temp_v = (fields.get("temperature") or {}).get("value")
    s4_parts = [
        str(x)
        for x in (
            "{0} reps".format(rep_v) if rep_v is not None else None,
            "{0} \u03bb".format(win_v) if win_v is not None else None,
            "{0} K".format(temp_v) if temp_v is not None else None,
        )
        if x
    ]
    s4_sum = " \u00b7 ".join(s4_parts)
    cl_v = (fields.get("cluster") or {}).get("value")
    s5_sum = " \u00b7 ".join([str(x) for x in (cl_v, Path(project_dir).name if project_dir else None) if x])

    header_bar = build_asrun_header(
        "qresfep",
        setup_date=meta.get("setup_date"),
        duplicate_btn_id="qresfep-duplicate-new-btn",
    )

    step_structure = build_setup_step(
        "qresfep-step-structure",
        1,
        "Structure and chain",
        s1_sum,
        [
            html.Div(
                className="md3-sim-grid",
                children=[
                    build_provenance_row("Prepared Protein PDB", fields.get("structure"), hint_key="qres.setup.pdb"),
                    build_provenance_row("Mutation Chain", fields.get("chain"), hint_key="qres.setup.chain"),
                    build_provenance_row("Experimental CSV", fields.get("experimental_csv")),
                ],
            ),
            html.Div(
                style={"marginTop": "8px"},
                children=_render_qresfep_viewer(
                    html,
                    {"pdb_path": struct_val} if struct_val else None,
                    theme=theme,
                    asrun=True,
                ),
            ),
        ],
        open_=True,
        completed=bool(struct_val),
        summary_id="qresfep-step-structure-summary",
        hint_key="qres.setup.step_struct",
    )

    mut_chips = [html.Span(m, className="md3-file-chip") for m in muts]
    step_mutations = build_setup_step(
        "qresfep-step-mutations",
        2,
        "Mutations",
        s2_sum,
        [
            html.Div(
                className="md3-sim-grid",
                children=[
                    build_provenance_row("Mutations count", fields.get("n_mutations"), hint_key="qres.setup.mutations"),
                ],
            ),
            html.Div(className="md3-files-list", children=mut_chips or [html.Span("Unknown", className="md3-prov-val is-unknown")]),
        ],
        open_=True,
        completed=bool(muts),
        summary_id="qresfep-step-mutations-summary",
        hint_key="qres.setup.step_mut",
    )

    step_sphere = build_setup_step(
        "qresfep-step-sphere",
        3,
        "Sphere boundary",
        s3_sum,
        [
            html.Div(
                className="md3-sim-grid",
                children=[
                    build_provenance_row("Sphere Mode", fields.get("sphere_mode"), hint_key="qres.setup.sphere_mode"),
                    build_provenance_row("Radius", fields.get("sphere_radius"), unit="\u00c5", hint_key="qres.setup.radius"),
                    build_provenance_row("Neutralization Offset", fields.get("neutralization_offset"), unit="\u00c5", hint_key="qres.setup.nbo"),
                    build_provenance_row("Shared Center", fields.get("sphere_center"), hint_key="qres.setup.sphere_mode"),
                ],
            )
        ],
        open_=True,
        summary_id="qresfep-step-sphere-summary",
        hint_key="qres.setup.step_sphere",
    )

    step_sim = build_setup_step(
        "qresfep-step-sim",
        4,
        "Simulation",
        s4_sum,
        [
            html.Div(
                className="md3-sim-grid",
                children=[
                    build_provenance_row("Force Field", fields.get("force_field"), hint_key="qres.setup.forcefield"),
                    build_provenance_row("Replicates", fields.get("replicates"), hint_key="qres.setup.replicates"),
                    build_provenance_row("\u03bb-Windows / Stage", fields.get("windows"), hint_key="qres.setup.windows"),
                    build_provenance_row("Temperature", fields.get("temperature"), unit="K", hint_key="qres.setup.temperature"),
                    build_provenance_row("Timestep", fields.get("timestep"), hint_key="qres.setup.timestep"),
                    build_provenance_row("Sampling", fields.get("sampling"), hint_key="qres.setup.sampling"),
                    build_provenance_row("Start \u03bb", fields.get("start"), hint_key="qres.setup.start"),
                    build_provenance_row("Production Steps", fields.get("production_steps"), hint_key="qres.setup.pre_steps"),
                    build_provenance_row("Tripeptide Flanks", fields.get("tripeptide_flanks"), hint_key="qres.setup.flanks"),
                    build_provenance_row("Softcore", fields.get("softcore_method"), hint_key="qres.setup.softcore"),
                    build_provenance_row("HMR Mass", fields.get("hmr_mass"), unit="amu", hint_key="qres.setup.hmr"),
                    build_provenance_row("Fast Nonbonded", fields.get("fast_nonbond"), hint_key="qres.setup.fast_nonbond"),
                    build_provenance_row("Compact Outputs", fields.get("compact_outputs"), hint_key="qres.setup.compact"),
                    build_provenance_row("Scratch Dir", fields.get("scratch_dir"), hint_key="qres.setup.scratch"),
                ],
            )
        ],
        open_=True,
        summary_id="qresfep-step-sim-summary",
        hint_key="qres.setup.step_sim",
    )

    out_entry = {"value": project_dir, "source": "inferred", "origin": "workspace"}
    step_cluster = build_setup_step(
        "qresfep-step-cluster",
        5,
        "Cluster & output",
        s5_sum,
        [
            html.Div(
                className="md3-sim-grid",
                children=[
                    build_provenance_row("Cluster Profile", fields.get("cluster"), hint_key="qres.setup.cluster"),
                    build_provenance_row("Output Directory", out_entry, hint_key="qres.setup.workdir"),
                ],
            )
        ],
        open_=True,
        summary_id="qresfep-step-cluster-summary",
        hint_key="qres.setup.step_cluster",
    )

    ff_v = (fields.get("force_field") or {}).get("value") or "Unknown"
    review_rows = [
        ("Structure", str(struct_val or "Unknown")),
        ("Mutations", str(len(muts)) if muts else "Unknown"),
        ("Force Field", str(ff_v)),
        ("Protocol", s4_sum or "Unknown"),
        ("Cluster", str(cl_v or "Unknown")),
    ]
    cli_cmds = list(meta.get("cli_commands") or [])
    run_card = build_run_record_card(
        "qresfep",
        subtitle="QresFEP \u00b7 As run",
        summary_rows=review_rows,
        cli_command="\n".join(cli_cmds),
        cli_reconstructed=bool(meta.get("cli_reconstructed")),
        files_present=list(meta.get("files_present") or []),
        qfep_version=meta.get("qfep_version"),
        setup_date=meta.get("setup_date"),
    )
    return [
        header_bar,
        build_setup_shell(
            [step_structure, step_mutations, step_sphere, step_sim, step_cluster],
            run_card,
            shell_id="qresfep-setup-shell",
        ),
    ]


def _build_qresfep_mode_a(
    html: Any,
    dcc: Any,
    *,
    theme: str,
    user_path: Optional[Union[Path, str]],
    env: Mapping[str, Any],
    prefill: Optional[Mapping[str, Any]] = None,
    copy_dir: Optional[str] = None,
) -> List[Any]:
    clusters = get_all_profiles(user_path=user_path)
    cluster_options = [
        {"label": f"{name} ({cfg.get('_source', 'builtin')})", "value": name}
        for name, cfg in clusters.items()
    ]
    default_cluster = "ILF" if "ILF" in clusters else next(iter(clusters), "LOCAL")
    default_compact = _default_compact_for_cluster(clusters, default_cluster)
    full = {"width": "100%"}

    pf = prefill or {}
    pf_pdb = str(_qresfep_prov_val(pf, "structure", "") or "")
    if copy_dir and pf_pdb and not Path(pf_pdb).is_absolute():
        src_parent = str(Path(copy_dir).parent)
        # Resolve relative filename from original project when duplicating
        cand_src = Path(str((pf.get("_meta") or {}).get("project_dir") or "")) / pf_pdb
        if cand_src.exists():
            pf_pdb = str(cand_src)
    pf_chain = str(_qresfep_prov_val(pf, "chain", "A") or "A")
    pf_muts_list = _qresfep_prov_val(pf, "mutations", None)
    pf_muts = "\n".join(str(m) for m in pf_muts_list) if isinstance(pf_muts_list, (list, tuple)) and pf_muts_list else "LEU39ALA\nSER44ALA"
    pf_sphere_mode = str(_qresfep_prov_val(pf, "sphere_mode", "per_mutation") or "per_mutation")
    pf_rad = float(_qresfep_prov_val(pf, "sphere_radius", 25.0))
    pf_nbo = float(_qresfep_prov_val(pf, "neutralization_offset", 3.0))
    pf_ff = str(_qresfep_prov_val(pf, "force_field", QRESFEP_FORCE_FIELD))
    if pf_ff not in QRESFEP_FORCE_FIELDS:
        pf_ff = QRESFEP_FORCE_FIELD
    pf_cl = str(_qresfep_prov_val(pf, "cluster", default_cluster))
    if pf_cl not in clusters:
        pf_cl = default_cluster
    pf_flanks = str(_qresfep_prov_val(pf, "tripeptide_flanks", "A"))
    pf_win = int(_qresfep_prov_val(pf, "windows", 25))
    pf_samp = str(_qresfep_prov_val(pf, "sampling", "exponential"))
    pf_start = str(_qresfep_prov_val(pf, "start", "1"))
    pf_ts = str(_qresfep_prov_val(pf, "timestep", "auto"))
    if pf_ts not in ("auto", "1fs", "2fs", "3fs", "4fs"):
        pf_ts = "auto"
    pf_temp = str(_qresfep_prov_val(pf, "temperature", "298"))
    pf_rep = int(_qresfep_prov_val(pf, "replicates", 10))
    pf_steps = int(_qresfep_prov_val(pf, "production_steps", DEFAULT_PRODUCTION_STEPS))
    pf_sc = str(_qresfep_prov_val(pf, "softcore_method", "standard"))
    pf_workdir = str(copy_dir or "./qresfep_run")
    pf_hmr = _qresfep_prov_val(pf, "hmr_mass", None)
    pf_hmr_on = bool(pf_hmr and float(pf_hmr) > 0)
    pf_hmr_q = bool(_qresfep_prov_val(pf, "hmr_qatoms", pf_ts == "4fs"))
    if pf_ts == "auto":
        pf_ts = "3fs" if pf_hmr_on else "2fs"
    pf_comp = _qresfep_prov_val(pf, "compact_outputs", default_compact)
    pf_fast = str(_qresfep_prov_val(pf, "fast_nonbond", "") or "").lower() == "on"
    pf_scratch = str(_qresfep_prov_val(pf, "scratch_dir", "") or "")
    pf_preset = str(_qresfep_prov_val(pf, "protocol_preset", "custom") or "custom")
    if pf_preset not in QRESFEP_PROTOCOLS:
        pf_preset = "custom"
    pf_thermostat = str(_qresfep_prov_val(pf, "thermostat", "csvr") or "csvr")
    if pf_thermostat not in ("berendsen", "csvr"):
        pf_thermostat = "csvr"
    pf_tau_t = _qresfep_prov_val(pf, "tau_t", None)

    initial_review = _compute_qresfep_review_and_steps(
        pdb_path=pf_pdb,
        chain=pf_chain,
        mutations_text=pf_muts,
        sphere_mode=pf_sphere_mode,
        cog_x=None,
        cog_y=None,
        cog_z=None,
        radius=pf_rad,
        nbo=pf_nbo,
        ff=pf_ff,
        cluster=pf_cl,
        flanks=pf_flanks,
        windows=pf_win,
        sampling=pf_samp,
        start_lambda=pf_start,
        timestep=pf_ts,
        hmr_mass=pf_hmr,
        fast_nonbond_toggle=["on"] if pf_fast else [],
        nb_precision="default",
        setup_temp=pf_temp,
        replicates=pf_rep,
        prod_steps=pf_steps,
        softcore=pf_sc,
        workdir=pf_workdir,
        compact_toggle=["on"] if pf_comp else [],
        scratch_dir=pf_scratch,
        hmr_toggle=["on"] if pf_hmr_on else [],
        hmr_qatoms_toggle=["on"] if pf_hmr_q else [],
        protocol_preset=pf_preset,
        thermostat=pf_thermostat,
        tau_t=pf_tau_t,
        user_clusters_path=user_path,
    )
    sums = initial_review["step_summaries"]

    step_structure = build_setup_step(
        "qresfep-step-structure",
        1,
        "Structure and chain",
        sums["structure"],
        [
            html.Div(
                style={"display": "flex", "gap": "10px", "flexWrap": "wrap", "alignItems": "flex-end"},
                children=[
                    html.Div(
                        style={"flex": "2 1 280px"},
                        children=[
                            _qresfep_field(
                                html,
                                "Prepared Protein PDB",
                                dcc.Input(
                                    id="qresfep-setup-pdb-input",
                                    type="text",
                                    value=pf_pdb,
                                    placeholder="Protein PDB",
                                    className="md3-input",
                                    style=full,
                                ),
                                hint_key="qres.setup.pdb",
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
                                    value=pf_chain,
                                    clearable=False,
                                ),
                                hint_key="qres.setup.chain",
                            )
                        ],
                    ),
                    with_hint(
                        html.Button(
                            "Parse PDB", id="qresfep-parse-pdb-btn", n_clicks=0, className="md3-btn-secondary"
                        ),
                        "qres.setup.parse_pdb",
                    ),
                    build_membrane_prep_button("qresfep"),
                ],
            ),
            html.Div(
                id="qresfep-pdb-parse-status",
                className="md3-caption",
                style={"marginTop": "6px"},
                children="",
            ),
            html.Div(
                style={"marginTop": "12px"},
                children=[
                    html.Div(
                        className="md3-viewer-header",
                        children=[
                            html.Span("3D Sphere Preview", className="md3-field-label"),
                            with_hint(
                                html.Button(
                                    "\u21ba Reset 3D View",
                                    id="qresfep-setup-mol-reset-btn",
                                    n_clicks=0,
                                    className="md3-reset-btn",
                                ),
                                "qlig.setup.reset_3d",
                            ),
                        ],
                    ),
                    html.Div(
                        id="qresfep-setup-mol-container",
                        children=_render_qresfep_viewer(html, None, theme=theme),
                    ),
                ],
            ),
        ],
        open_=True,
        summary_id="qresfep-step-structure-summary",
        hint_key="qres.setup.step_struct",
    )

    step_mutations = build_setup_step(
        "qresfep-step-mutations",
        2,
        "Mutations",
        sums["mutations"],
        [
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
                    with_hint(
                        html.Button(
                            "Run Alanine Scan",
                            id="qresfep-alascan-btn",
                            n_clicks=0,
                            className="md3-btn-secondary",
                        ),
                        "qres.setup.ala_btn",
                    ),
                    html.Div(
                        id="qresfep-alascan-status",
                        className="md3-caption",
                        children="",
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
                            value=pf_muts,
                            className="md3-input",
                            style={
                                "width": "100%",
                                "minHeight": "96px",
                                "fontFamily": "var(--md3-font-mono)",
                            },
                        ),
                        hint_key="qres.setup.mutations",
                    )
                ],
            ),
        ],
        open_=False,
        summary_id="qresfep-step-mutations-summary",
        hint_key="qres.setup.step_mut",
    )

    step_sphere = build_setup_step(
        "qresfep-step-sphere",
        3,
        "Sphere boundary",
        sums["sphere"],
        [
            dcc.RadioItems(
                id="qresfep-sphere-mode",
                options=[
                    {"label": " Per-mutation CB/HA3 sphere", "value": "per_mutation"},
                    {"label": " Shared -cog sphere (binding site)", "value": "shared_cog"},
                ],
                value=pf_sphere_mode,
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
                            value=pf_rad,
                            min=10.0,
                            max=60.0,
                            step=1.0,
                            className="md3-input",
                            style=full,
                        ),
                        hint_key="qres.setup.radius",
                    ),
                    _qresfep_field(
                        html,
                        "Neutralization Offset (\u00c5)",
                        dcc.Input(
                            id="qresfep-nbo",
                            type="number",
                            value=pf_nbo,
                            min=0.0,
                            max=10.0,
                            step=0.5,
                            className="md3-input",
                            style=full,
                        ),
                        hint_key="qres.setup.nbo",
                    ),
                ],
            ),
        ],
        open_=False,
        summary_id="qresfep-step-sphere-summary",
        hint_key="qres.setup.step_sphere",
    )

    step_sim = build_setup_step(
        "qresfep-step-sim",
        4,
        "Simulation",
        sums["sim"],
        [
            html.Div(
                className="md3-sim-grid",
                children=[
                    build_setting_row(
                        "Force Field",
                        "Protein force field for both legs.",
                        dcc.Dropdown(
                            id="qresfep-ff",
                            options=qresfep_forcefield_options(),
                            value=pf_ff,
                            clearable=False,
                        ),
                        hint_key="qres.setup.forcefield",
                    ),
                    build_setting_row(
                        "Protocol Preset",
                        "QresFEP-2, Manuscript, or Custom.",
                        dcc.Dropdown(
                            id="qresfep-protocol-preset",
                            options=[
                                {"label": meta["label"], "value": key}
                                for key, meta in QRESFEP_PROTOCOLS.items()
                            ],
                            value=pf_preset,
                            clearable=False,
                        ),
                        hint_key="qres.setup.protocol_preset",
                    ),
                    build_setting_row(
                        "Replicates",
                        "Independent seeds per mutation leg.",
                        dcc.Input(
                            id="qresfep-replicates",
                            type="number",
                            value=pf_rep,
                            min=1,
                            className="md3-input",
                            style={"width": "90px"},
                        ),
                        hint_key="qres.setup.replicates",
                    ),
                    build_setting_row(
                        "\u03bb-Windows / Stage",
                        "FEP windows for each stage.",
                        dcc.Input(
                            id="qresfep-windows",
                            type="number",
                            value=pf_win,
                            min=2,
                            className="md3-input",
                            style={"width": "90px"},
                        ),
                        hint_key="qres.setup.windows",
                    ),
                    build_setting_row(
                        "Temperature (K)",
                        "Simulation temperature(s), space-separated.",
                        dcc.Input(
                            id="qresfep-setup-temp",
                            type="text",
                            value=pf_temp,
                            className="md3-input",
                            style={"width": "90px"},
                        ),
                        hint_key="qres.setup.temperature",
                    ),
                    build_setting_row(
                        "Timestep & HMR",
                        "Unified timestep and HMR preset (4 fs auto-enables Q-atom HMR + CSVR).",
                        dcc.Dropdown(
                            id="qresfep-timestep",
                            options=[
                                {"label": "1.0 fs", "value": "1fs"},
                                {"label": "2.0 fs (qualified default)", "value": "2fs"},
                                {"label": "3.0 fs HMR (experimental / unqualified)", "value": "3fs"},
                                {"label": "4.0 fs HMR (experimental / unqualified \u2014 CSVR)", "value": "4fs"},
                            ],
                            value=pf_ts,
                            clearable=False,
                        ),
                        hint_key="qres.setup.timestep",
                    ),
                    build_setting_row(
                        "HMR on Q-atoms",
                        "Also repartition perturbed Q-atom hydrogens (required for 4 fs).",
                        build_toggle_switch("qresfep-hmr-qatoms-toggle", value=pf_hmr_q),
                        hint_key="qres.setup.hmr",
                    ),
                ],
            ),
            html.Div(
                style={"display": "none"},
                children=[build_toggle_switch("qresfep-hmr-toggle", value=pf_hmr_on)],
            ),
            build_folded_group(
                "Performance & storage",
                [
                    html.Div(
                        className="md3-sim-grid",
                        children=[
                            build_setting_row(
                                "HMR (3.0 fs / 2.5 amu, experimental)",
                                "Unqualified 3 fs HMR; off = qualified 2 fs.",
                                build_toggle_switch("qresfep-hmr-toggle", value=pf_hmr_on),
                                hint_key="qres.setup.hmr",
                            ),
                            build_setting_row(
                                "Fast Nonbonded SIMD",
                                "Q6 vectorised nonbonded kernel.",
                                build_toggle_switch("qresfep-fast-nonbond-toggle", value=pf_fast),
                                hint_key="qres.setup.fast_nonbond",
                            ),
                            build_setting_row(
                                "Compact Outputs & Archive Logs",
                                "Prune intermediate files and zip logs.",
                                build_toggle_switch("qresfep-compact-toggle", value=bool(pf_comp)),
                                hint_key="qres.setup.compact",
                            ),
                            build_setting_row(
                                "Scratch Dir",
                                "Optional node-local scratch directory.",
                                dcc.Input(
                                    id="qresfep-scratch-dir",
                                    type="text",
                                    value=pf_scratch,
                                    placeholder="cluster default",
                                    className="md3-input",
                                    style=full,
                                ),
                                wide=True,
                                hint_key="qres.setup.scratch",
                            ),
                        ],
                    )
                ],
                open_=False,
                group_id="qresfep-perf-group",
            ),
            build_folded_group(
                "Advanced overrides",
                [
                    html.Div(
                        className="md3-form-grid",
                        style={"gridTemplateColumns": "repeat(auto-fit, minmax(140px, 1fr))"},
                        children=[
                            _qresfep_field(
                                html,
                                "Thermostat",
                                dcc.Dropdown(
                                    id="qresfep-thermostat",
                                    options=[
                                        {"label": "berendsen", "value": "berendsen"},
                                        {"label": "csvr", "value": "csvr"},
                                    ],
                                    value=pf_thermostat,
                                    clearable=False,
                                ),
                                hint_key="setup.thermostat",
                            ),
                            _qresfep_field(
                                html,
                                "tau_t (fs)",
                                dcc.Input(
                                    id="qresfep-tau-t",
                                    type="number",
                                    value=pf_tau_t,
                                    min=1.0,
                                    placeholder="auto",
                                    className="md3-input",
                                    style=full,
                                ),
                                hint_key="setup.tau_t",
                            ),
                            _qresfep_field(
                                html,
                                "HMR Mass (amu)",
                                dcc.Input(
                                    id="qresfep-hmr-mass",
                                    type="number",
                                    value=pf_hmr,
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
                                    value=pf_flanks,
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
                                    value=pf_samp,
                                    clearable=False,
                                ),
                            ),
                            _qresfep_field(
                                html,
                                "Start \u03bb",
                                dcc.Dropdown(
                                    id="qresfep-start-lambda",
                                    options=[{"label": x, "value": x} for x in ("1", "0.5", "0")],
                                    value=pf_start,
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
                                    value=pf_sc,
                                    clearable=False,
                                ),
                            ),
                            _qresfep_field(
                                html,
                                "Production Steps",
                                dcc.Input(
                                    id="qresfep-prod-steps",
                                    type="number",
                                    value=pf_steps,
                                    min=100,
                                    className="md3-input",
                                    style=full,
                                ),
                            ),
                        ],
                    )
                ],
                open_=False,
                group_id="qresfep-advanced-group",
            ),
        ],
        open_=False,
        summary_id="qresfep-step-sim-summary",
        hint_key="qres.setup.step_sim",
    )

    step_cluster = build_setup_step(
        "qresfep-step-cluster",
        5,
        "Cluster & output",
        sums["cluster"],
        [
            html.Div(
                className="md3-sim-grid",
                children=[
                    build_setting_row(
                        "Cluster Profile",
                        "Slurm preset (edit in Cluster Profiles).",
                        dcc.Dropdown(
                            id="qresfep-cluster", options=cluster_options, value=pf_cl, clearable=False
                        ),
                        hint_key="qres.setup.cluster",
                    ),
                    build_setting_row(
                        "Output Directory",
                        "Target directory for bundle & scripts.",
                        dcc.Input(
                            id="qresfep-setup-workdir",
                            type="text",
                            value=pf_workdir,
                            className="md3-input",
                            style=full,
                        ),
                        wide=True,
                        hint_key="qres.setup.workdir",
                    ),
                ],
            ),
        ],
        open_=False,
        summary_id="qresfep-step-cluster-summary",
        hint_key="qres.setup.step_cluster",
    )

    review_card = build_review_write_card(
        "qresfep",
        subtitle="QresFEP \u00b7 Equilibrium",
        summary_rows=initial_review["review_rows"],
        issues=initial_review["issues"],
        cli_command=initial_review["cli_command"],
        env=dict(env),
        primary_id="qresfep-export-btn",
        primary_label="Write Bundle",
        submit_id="qresfep-write-only-btn",
        bundle_dir=pf_workdir,
        status_id="qresfep-submit-guide",
    )

    return [
        dcc.Store(id="qresfep-setup-mol-spec-store", data=None),
        build_setup_shell(
            [step_structure, step_mutations, step_sphere, step_sim, step_cluster],
            review_card,
            shell_id="qresfep-setup-shell",
        ),
    ]


def _render_drawer_summary_metrics(row: Optional[Mapping[str, Any]]) -> List[Tuple[str, str]]:
    if not row:
        return []
    ddg_txt = (
        f"{_fmt_val(row.get('ddg'), signed=True)} \u00b1 {_fmt_val(row.get('ddg_sem'))} kcal/mol"
        if row.get("ddg") is not None
        else "\u2014"
    )
    return [
        ("\u0394\u0394G calc", ddg_txt),
        ("Exp", _fmt_val(row.get("exp_ddg"), signed=True)),
        ("Error", _fmt_val(row.get("error"), signed=True)),
        ("Max hyst.", _fmt_val(row.get("max_hysteresis"))),
        ("Replicates", _replicates_pair_str(row)),
    ]


def _render_convergence_tab_body(
    html: Any,
    dcc: Any,
    mut_rec: Optional[Mapping[str, Any]],
    *,
    show_replicates: bool = True,
    theme: str = "light",
) -> Any:
    if not mut_rec:
        return build_empty_state(
            "Select a mutation to inspect stage convergence curves.",
            comp_id="qresfep-conv-empty",
        )
    return html.Div(
        children=[
            html.Div(
                style={"display": "flex", "justifyContent": "flex-end", "marginBottom": "6px"},
                children=[
                    dcc.Checklist(
                        id={"type": "qresfep-show-reps-check", "index": "convergence"},
                        className="md3-inline-options",
                        options=[{"label": "Show replicates", "value": "reps"}],
                        value=["reps"] if show_replicates else [],
                    )
                ],
            ),
            dcc.Graph(
                id="qresfep-stage-conv-graph",
                figure=build_stage_convergence_figure(
                    mut_rec, theme=theme, show_replicates=show_replicates, show_title=False
                ),
                config=QFEP_GRAPH_CONFIG,
                style={"height": "480px"},
            ),
        ]
    )


def _build_qresfep_mode_b(
    html: Any,
    dcc: Any,
    *,
    theme: str,
    project_state: Optional[Mapping[str, Any]],
) -> List[Any]:
    proj_dir = str((project_state or {}).get("resolved_root") or (project_state or {}).get("path") or "")
    exp_csv = (project_state or {}).get("experimental_path") or None
    initial_summary = (
        load_qresfep_project(proj_dir, experimental_csv=exp_csv, use_cache=True)
        if proj_dir and Path(proj_dir).is_dir()
        else load_qresfep_project("")
    )
    initial_rows = list(initial_summary.get("triage_rows") or [])
    stats_payload = compute_qresfep_summary_stats(initial_rows)
    status_counts, flag_opts = qresfep_status_and_flag_counts(initial_rows)
    has_exp = int((stats_payload.get("metrics") or {}).get("n_exp") or 0) > 0

    disk_temps = discover_qresfep_temperatures(proj_dir) if proj_dir else ["298"]
    cur_temp = str(initial_summary.get("temperature") or disk_temps[0] or "298")
    if cur_temp not in disk_temps:
        disk_temps = sorted(set(list(disk_temps) + [cur_temp]), key=lambda t: int(t) if t.isdigit() else 9999)
    temp_opts = [{"label": f"{t} K", "value": t} for t in disk_temps]
    temp_ctrl = with_hint(
        html.Div(
            id="qresfep-temp-ctrl-wrap",
            style={"display": "inline-flex", "alignItems": "center", "gap": "6px"},
            children=[
                html.Label("T (K)", htmlFor="qresfep-temperature-input", className="md3-caption"),
                html.Div(
                    style={"minWidth": "96px"},
                    children=[
                        dcc.Dropdown(
                            id="qresfep-temperature-input",
                            options=temp_opts,
                            value=cur_temp,
                            clearable=False,
                            searchable=False,
                        )
                    ],
                ),
            ],
        ),
        "qres.results.temp",
    )

    summary_strip = build_summary_strip(
        "qresfep",
        estimators=QRESFEP_ESTIMATOR_OPTIONS,
        selected_estimator=str(initial_summary.get("estimator") or "dG_bar"),
        item_label="mutations",
        counts=stats_payload,
        stats=_qresfep_strip_stats(stats_payload),
        has_experimental=has_exp,
        excluded_count=0,
        extra_controls=[temp_ctrl],
        extra_actions=[{"id": "qresfep-export-csv-btn", "label": "Export Benchmark CSV"}],
        add_exp_action_id="qresfep-add-exp-csv-btn" if not has_exp else None,
    )

    bar_fig = build_ddg_bar_figure(initial_rows, theme=theme, show_title=False)
    primary_graph = dcc.Graph(
        id="qresfep-ddg-bar-graph",
        figure=bar_fig,
        config=QFEP_GRAPH_CONFIG,
        responsive=True,
        style={"height": "470px", "width": "100%"},
    )
    bar_export_btn = icon_button(
        {"type": EXPORT_FIG_OPEN_TYPE, "index": "qresfep-ddg-bar-graph"},
        "export",
        aria_label="Export bar figure",
        hint_key="results.export_fig",
    )

    split_view = build_split_primary_table(
        "qresfep",
        primary_title="\u0394\u0394G by Residue",
        primary_content=primary_graph,
        primary_toolbar_extra=[bar_export_btn],
        show_reset_btn=False,
        show_fullscreen_btn=False,
        table_title="Mutations",
        table_content=_render_triage_table(html, initial_rows),
        status_counts=status_counts,
        active_status="all",
        flag_options=flag_opts,
        selected_flags=[],
        search_placeholder="Filter mutations",
        selected_count=0,
    )

    corr_plots = []  # type: List[Any]
    if has_exp:
        corr_plots.append(
            html.Div(
                style={"gridColumn": "1 / -1", "minWidth": 0, "width": "100%"},
                children=[
                    dcc.Graph(
                        id="qresfep-exp-scatter-graph",
                        figure=build_exp_scatter_figure(
                            initial_rows,
                            theme=theme,
                            show_ols=True,
                            show_quadrants=False,
                            hover_only_labels=True,
                            show_title=False,
                            show_stats_annotation=False,
                        ),
                        config=QFEP_GRAPH_CONFIG,
                        responsive=True,
                        style={"height": "380px", "width": "100%"},
                    )
                ],
            )
        )

    corr_card = (
        build_correlation_card(
            "qresfep",
            title="Experimental Correlation",
            has_experimental=True,
            show_mode_toggle=False,
            show_ols=True,
            show_quadrants=False,
            export_graph_id="qresfep-exp-scatter-graph",
            plots=corr_plots,
        )
        if has_exp
        else None
    )

    detail_drawer = build_detail_drawer(
        "qresfep",
        title="Mutation Details",
        is_open=False,
        tabs=[
            {"id": "convergence", "label": "Convergence"},
            {"id": "structure", "label": "Structure"},
        ],
        active_tab="convergence",
        tab_body=[],
    )

    resub_dialog = build_resubmission_dialog(
        "qresfep",
        is_open=False,
        legs_options=[
            {"label": "Protein", "value": "protein"},
            {"label": "Tripeptide", "value": "tripeptide"},
        ],
        selected_legs=["protein", "tripeptide"],
        output_path=str(Path(proj_dir) / "resubmit_selected.sh") if proj_dir else "resubmit_selected.sh",
    )

    hidden_export_children = []  # type: List[Any]
    if not has_exp:
        # Keep scatter graph ID mounted with zero empty axes so clickData Input never drops callbacks.
        hidden_export_children.append(html.Div(id="qresfep-exp-scatter-graph"))

    hidden_export_triggers = html.Div(
        style={"display": "none"},
        children=hidden_export_children,
    )

    return [
        dcc.Store(id="qresfep-triage-store", data=initial_summary),
        dcc.Store(id=SELECTED_MUTATION_STORE, data=None),
        dcc.Store(id="qresfep-drawer-open-store", data=False),
        dcc.Store(id="qresfep-excluded-store", data=[]),
        dcc.Store(id="qresfep-show-excluded-store", data=False),
        dcc.Store(id="qresfep-vmax-store", data=3.0),
        dcc.Store(id="qresfep-show-reps-store", data=True),
        dcc.Store(id="qresfep-resub-open-store", data=False),
        dcc.Store(id="qresfep-resub-targets-store", data=[]),
        summary_strip,
        html.Div(id="qresfep-report-status", className="md3-caption"),
        split_view,
        *( [corr_card] if corr_card is not None else [] ),
        detail_drawer,
        resub_dialog,
        hidden_export_triggers,
    ]


def build_qresfep_tab(
    *,
    theme: str = "light",
    project_state: Optional[Mapping[str, Any]] = None,
    default_mode: str = "analyze",
    user_path: Optional[Union[Path, str]] = None,
    mode: Optional[str] = None,
    hpc_backend: Any = None,
    setup_intent: Optional[Mapping[str, Any]] = None,
    **_: Any,
) -> Any:
    """Build the QresFEP workbench panel, rendering ONLY the active mode."""
    dash_mods = get_dash_modules()
    dcc = dash_mods["dcc"]
    html = dash_mods["html"]

    proj_path = str((project_state or {}).get("resolved_root") or (project_state or {}).get("path") or "")
    wf = str((project_state or {}).get("workflow") or "qresfep")
    is_qres_project = bool(proj_path) and Path(proj_path).is_dir() and wf in ("", "qresfep", "unknown")
    intent_dict = dict(setup_intent or {})
    intent = str(intent_dict.get("intent") or "").lower()

    active_mode = normalize_mode(mode if mode is not None else default_mode)
    if active_mode == "setup":
        env_info = get_execution_environment(hpc_backend)
        if intent == "duplicate":
            src_dir = str(intent_dict.get("source_path") or proj_path or "")
            prov = load_setup_provenance(src_dir, "qresfep")
            copy_dir = "{0}_copy".format(src_dir.rstrip("/")) if src_dir else "./qresfep_run_copy"
            mode_a_children = _build_qresfep_mode_a(
                html,
                dcc,
                theme=theme,
                user_path=user_path,
                env=env_info,
                prefill=prov,
                copy_dir=copy_dir,
            )
        elif (
            is_qres_project
            and intent not in ("new", "duplicate")
            and has_existing_run_or_manifest(proj_path, "qresfep")
        ):
            prov = load_setup_provenance(proj_path, "qresfep")
            mode_a_children = _build_qresfep_asrun(
                html,
                dcc,
                theme=theme,
                project_dir=proj_path,
                provenance=prov,
            )
        else:
            mode_a_children = _build_qresfep_mode_a(
                html, dcc, theme=theme, user_path=user_path, env=env_info
            )
        mode_b_children = []  # type: List[Any]
    else:
        mode_a_children = []
        mode_b_children = _build_qresfep_mode_b(html, dcc, theme=theme, project_state=project_state)

    return html.Div(
        id="qresfep-tab-root",
        children=[
            dcc.Store(id="qresfep-project-dir-store", data=proj_path),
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
    """Write ``submit_all.sh`` chaining ``setup_resfep.sh`` → ``submit_all_qresfep.sh``.

    Both steps run under ``set -euo pipefail``; ``submit_all_qresfep.sh`` (rendered by
    ``render_submit_wrapper``) exits non-zero when any leg launcher is missing or fails.
    """
    root = Path(workdir)
    path = root / "submit_all.sh"
    path.write_text(qresfep_submit_all_text(), encoding="utf-8")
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
    """Register interactive QresFEP Setup & Results callbacks on ``app``."""
    dash_mods = get_dash_modules()
    html = dash_mods["html"]
    dcc = dash_mods["dcc"]
    ALL = dash_mods["ALL"]
    Input = dash_mods["Input"]
    Output = dash_mods["Output"]
    State = dash_mods["State"]
    callback_context = dash_mods["callback_context"]
    no_update = dash_mods["no_update"]

    @app.callback(
        [Output("qresfep-mode-a-panel", "style"), Output("qresfep-mode-b-panel", "style")],
        [Input("md3-mode-switch", "value")],
    )
    def _toggle_qresfep_mode(mode_val: Optional[str]) -> Tuple[Dict[str, str], Dict[str, str]]:
        if mode_val == "setup":
            return {"display": "block"}, {"display": "none"}
        return {"display": "none"}, {"display": "block"}

    can_submit_env = bool(get_execution_environment(hpc_backend).get("can_submit_now"))
    mode_a_inputs = [
        Input("qresfep-parse-pdb-btn", "n_clicks"),
        Input("qresfep-alascan-btn", "n_clicks"),
        Input("qresfep-export-btn", "n_clicks"),
        Input("qresfep-setup-mol-reset-btn", "n_clicks"),
    ]
    if can_submit_env:
        mode_a_inputs.append(Input("qresfep-write-only-btn", "n_clicks"))
    else:
        # Use pattern-matching ALL when local so Dash 4 never blocks on missing Slurm button
        mode_a_inputs.append(Input({"type": "qresfep-submit-extra", "index": ALL}, "n_clicks"))
    mode_a_inputs.extend(
        [
            Input("qresfep-protocol-preset", "value"),
            Input("qresfep-timestep", "value"),
            Input("md3-membrane-result-store", "data"),
        ]
    )

    @app.callback(
        [
            Output("qresfep-chain-select", "options"),
            Output("qresfep-chain-select", "value"),
            Output("qresfep-pdb-parse-status", "children"),
            Output("qresfep-mutations-text", "value"),
            Output("qresfep-alascan-status", "children"),
            Output("qresfep-setup-mol-container", "children"),
            Output("qresfep-setup-mol-spec-store", "data"),
            Output("qresfep-submit-guide", "children"),
            Output("qresfep-review-postwrite", "children"),
            Output("qresfep-setup-pdb-input", "value"),
            Output("qresfep-windows", "value"),
            Output("qresfep-sampling", "value"),
            Output("qresfep-flanks", "value"),
            Output("qresfep-prod-steps", "value"),
            Output("qresfep-thermostat", "value"),
            Output("qresfep-tau-t", "value"),
            Output("qresfep-hmr-qatoms-toggle", "value"),
        ],
        mode_a_inputs,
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
            State("qresfep-compact-toggle", "value"),
            State("qresfep-scratch-dir", "value"),
            State("qresfep-hmr-toggle", "value"),
            State("qresfep-setup-mol-spec-store", "data"),
            State("qresfep-thermostat", "value"),
            State("qresfep-tau-t", "value"),
            State("qresfep-hmr-qatoms-toggle", "value"),
        ],
    )
    def _handle_mode_a(
        parse_clicks: Optional[int],
        alascan_clicks: Optional[int],
        exp_clicks: Optional[int],
        reset_clicks: Optional[int],
        write_clicks: Any = None,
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
        compact_toggle: Any = None,
        scratch_dir: Optional[str] = None,
        hmr_toggle: Any = None,
        viewer_spec: Optional[Dict[str, Any]] = None,
        thermostat: Optional[str] = None,
        tau_t: Optional[float] = None,
        hmr_qatoms_toggle: Any = None,
    ) -> Tuple[Any, ...]:
        no_update = dash_mods["no_update"]
        cur_theme = "light"
        cur_chain_opts = list(chain_options or [{"label": "Chain A", "value": "A"}])
        cur_chain = chain_val or "A"
        cur_muts = mutations_text or ""
        cur_parse_status = parse_status or ""
        cur_alascan_status = alascan_status or ""

        triggered = getattr(callback_context, "triggered", None) or []
        trigger_id = triggered[0].get("prop_id", "").split(".", 1)[0] if triggered else ""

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
                    no_update,
                )
            return (no_update,) * 17

        if trigger_id == "qresfep-timestep":
            if timestep == "4fs":
                return (no_update,) * 14 + ("csvr", 100.0, ["on"])
            return (no_update,) * 17

        if trigger_id == "md3-membrane-result-store":
            if isinstance(mem_result, dict) and mem_result.get("pdb_path") and mem_result.get("target_tab") == "qresfep":
                return (no_update,) * 9 + (str(mem_result["pdb_path"]),) + (no_update,) * 7
            return (no_update,) * 17

        if trigger_id == "qresfep-setup-mol-reset-btn":
            if not reset_clicks:
                return (no_update,) * 17
            return (no_update,) * 5 + (
                _render_qresfep_viewer(html, viewer_spec, theme=cur_theme, nonce=reset_clicks),
            ) + (no_update,) * 11

        if trigger_id == "qresfep-parse-pdb-btn":
            new_spec = None  # type: Optional[Dict[str, Any]]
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
                center_arg = (
                    [float(cog_x), float(cog_y), float(cog_z)]
                    if None not in (cog_x, cog_y, cog_z) and "" not in (cog_x, cog_y, cog_z)
                    else None
                )
                new_spec = build_mol_viewer_spec(
                    pdb_path=str(pdb_path or "").strip() or None,
                    sphere_center=center_arg,
                    sphere_radius=float(radius or 25.0),
                    theme=cur_theme,
                )
            except Exception as exc:
                cur_parse_status = f"PDB parse error: {exc}"
            return (
                cur_chain_opts,
                cur_chain,
                cur_parse_status,
                cur_muts,
                cur_alascan_status,
                _render_qresfep_viewer(html, new_spec, theme=cur_theme, nonce=parse_clicks),
                new_spec,
                no_update,
                no_update,
            ) + (no_update,) * 8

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
                no_update,
                no_update,
                no_update,
                no_update,
            ) + (no_update,) * 8

        if trigger_id in {"qresfep-export-btn", "qresfep-write-only-btn"} and (exp_clicks or write_clicks):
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
                cluster=cluster or "ILF",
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
                hmr_qatoms=toggle_is_on(hmr_qatoms_toggle),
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
            cli_txt = str(plan.get("cli_command") or "")
            new_spec = plan.get("mol_viewer_spec")
            guide = no_update
            postwrite = no_update
            if plan["ok"]:
                try:
                    bundle = export_or_run_qresfep_setup(plan, action="export")
                    _write_qresfep_submit_all(bundle["workdir"])
                    if job_runner is not None and hasattr(job_runner, "append_log"):
                        try:
                            job_runner.append_log(f"[CLI] {cli_txt}")
                        except Exception:
                            pass
                    env_info = get_execution_environment(hpc_backend)
                    submit_now = trigger_id == "qresfep-write-only-btn" and bool(env_info.get("can_submit_now"))
                    result = dispatch_submission(
                        bundle["workdir"], backend=hpc_backend, runner=job_runner, submit_now=submit_now
                    )
                    guide = render_dispatch_result(result, bundle_dir=str(bundle["workdir"]))
                    files_written = [
                        "mutations.txt",
                        "setup_resfep.sh",
                        "submit_all_qresfep.sh",
                        "submit_all.sh",
                        "qfep_project.json",
                    ]
                    postwrite = _render_qresfep_postwrite(html, files_written, str(bundle["workdir"]))
                except Exception as exc:
                    guide = html.Span(
                        f"Bundle export failed: {exc}", className="md3-status-pill is-bad"
                    )
            else:
                guide = html.Span(
                    "\u2715 Fix validation issues above before writing the bundle.",
                    className="md3-status-pill is-bad",
                )
            return (
                cur_chain_opts,
                cur_chain,
                cur_parse_status,
                cur_muts,
                cur_alascan_status,
                _render_qresfep_viewer(html, new_spec, theme=cur_theme, nonce=exp_clicks or write_clicks),
                new_spec,
                guide,
                postwrite,
            ) + (no_update,) * 8

        return (no_update,) * 17

    @app.callback(
        Output("qresfep-triage-store", "data"),
        [
            Input("md3-project-store", "data"),
            Input("qresfep-temperature-input", "value"),
            Input("qresfep-estimator-select", "value"),
        ],
        [State("qresfep-triage-store", "data")],
    )
    def _reload_qresfep_data(
        project_state: Optional[Mapping[str, Any]],
        temperature: Optional[str],
        estimator: Optional[str],
        cached_summary: Optional[Mapping[str, Any]],
    ) -> Any:
        triggered = getattr(callback_context, "triggered", None) or []
        trigger_id = triggered[0].get("prop_id", "").split(".", 1)[0] if triggered else ""
        wf = str((project_state or {}).get("workflow") or "")
        if wf and wf not in ("qresfep", "unknown"):
            return no_update
        proj_path = str(
            (project_state or {}).get("resolved_root")
            or (project_state or {}).get("path")
            or (cached_summary or {}).get("project_dir")
            or ""
        )
        if not proj_path or not Path(proj_path).is_dir():
            return no_update
        temp_str = str(temperature or "298").strip() or "298"
        est_str = str(estimator or "dG_bar")
        if cached_summary:
            same_dir = str(cached_summary.get("project_dir") or "") == proj_path
            same_temp = str(cached_summary.get("temperature") or "") == temp_str
            same_est = str(cached_summary.get("estimator") or "") == est_str
            if trigger_id != "md3-project-store" and same_dir and same_temp and same_est:
                return no_update
        resolved_exp_csv = (project_state or {}).get("experimental_path") or None
        return load_qresfep_project(
            proj_path,
            temperature=temp_str,
            estimator=est_str,
            experimental_csv=resolved_exp_csv,
            use_cache=True,
        )

    @app.callback(
        [
            Output(SELECTED_MUTATION_STORE, "data"),
            Output("qresfep-drawer-open-store", "data"),
            Output("qresfep-excluded-store", "data"),
            Output("qresfep-show-excluded-store", "data"),
            Output("qresfep-triage-grid", "selectedRows"),
        ],
        [
            Input("qresfep-ddg-bar-graph", "clickData"),
            Input("qresfep-exp-scatter-graph", "clickData"),
            Input("qresfep-triage-grid", "cellClicked"),
            Input({"type": "qresfep-row-btn", "index": ALL}, "n_clicks"),
            Input("qresfep-drawer-close-btn", "n_clicks"),
            Input("qresfep-drawer-prev-btn", "n_clicks"),
            Input("qresfep-drawer-next-btn", "n_clicks"),
            Input("qresfep-drawer-exclude-btn", "n_clicks"),
            Input("qresfep-bulk-exclude-btn", "n_clicks"),
            Input("qresfep-bulk-restore-btn", "n_clicks"),
            Input("qresfep-bulk-clear-btn", "n_clicks"),
            Input("qresfep-restore-all-btn", "n_clicks"),
            Input("qresfep-show-excluded-btn", "n_clicks"),
        ],
        [
            State(SELECTED_MUTATION_STORE, "data"),
            State("qresfep-drawer-open-store", "data"),
            State("qresfep-excluded-store", "data"),
            State("qresfep-show-excluded-store", "data"),
            State("qresfep-triage-store", "data"),
            State("qresfep-status-filter", "value"),
            State("qresfep-flags-filter", "value"),
            State("qresfep-search-input", "value"),
            State("qresfep-triage-grid", "selectedRows"),
        ],
    )
    def _handle_qresfep_selection_and_exclusions(
        bar_click: Optional[Dict[str, Any]],
        scatter_click: Optional[Dict[str, Any]],
        grid_cell: Optional[Dict[str, Any]],
        _row_btn_clicks: Any,
        drawer_close_clicks: Optional[int],
        drawer_prev_clicks: Optional[int],
        drawer_next_clicks: Optional[int],
        drawer_excl_clicks: Optional[int],
        bulk_excl_clicks: Optional[int],
        bulk_rest_clicks: Optional[int],
        bulk_clear_clicks: Optional[int],
        restore_all_clicks: Optional[int],
        show_excl_clicks: Optional[int],
        cur_mut: Optional[str],
        cur_open: Optional[bool],
        cur_excluded: Optional[List[str]],
        cur_show_excl: Optional[bool],
        summary: Optional[Mapping[str, Any]],
        status_filter: Optional[str],
        flags_filter: Optional[List[str]],
        search_query: Optional[str],
        selected_rows: Optional[List[Dict[str, Any]]],
    ) -> Tuple[Any, ...]:
        triggered = getattr(callback_context, "triggered", None) or []
        if not triggered:
            return (no_update,) * 5
        prop_id = str(triggered[0].get("prop_id") or "")
        trig_val = triggered[0].get("value")
        trig_id = prop_id.rsplit(".", 1)[0]

        rows = list((summary or {}).get("triage_rows") or [])
        valid_muts = {str(r.get("mutation")) for r in rows}
        excl_list = [str(m) for m in (cur_excluded or []) if str(m) in valid_muts]
        show_excl = bool(cur_show_excl)

        def _extract_click_mut(cd: Optional[Dict[str, Any]]) -> Optional[str]:
            if not cd or not isinstance(cd, dict):
                return None
            pts = cd.get("points") or []
            if not pts:
                return None
            val = pts[0].get("customdata") or pts[0].get("x")
            if isinstance(val, (list, tuple)):
                val = val[0] if val else None
            return str(val) if val in valid_muts else None

        if trig_id in ("qresfep-ddg-bar-graph", "qresfep-exp-scatter-graph"):
            picked = _extract_click_mut(bar_click if trig_id == "qresfep-ddg-bar-graph" else scatter_click)
            if not picked:
                return (no_update,) * 5
            return picked, True, no_update, no_update, no_update

        if trig_id == "qresfep-triage-grid" and grid_cell:
            if str(grid_cell.get("colId") or "") == "0":
                return (no_update,) * 5
            picked = grid_cell.get("rowId") or (grid_cell.get("data") or {}).get("mutation")
            if not picked or str(picked) not in valid_muts:
                return (no_update,) * 5
            return str(picked), True, no_update, no_update, no_update

        if trig_id.startswith("{") and trig_val:
            try:
                picked = str(json.loads(trig_id).get("index") or "")
            except (TypeError, ValueError):
                picked = ""
            if picked in valid_muts:
                return picked, True, no_update, no_update, no_update
            return (no_update,) * 5

        if trig_id == "qresfep-drawer-close-btn" and drawer_close_clicks:
            return cur_mut, False, no_update, no_update, no_update

        if trig_id in ("qresfep-drawer-prev-btn", "qresfep-drawer-next-btn"):
            if not (drawer_prev_clicks or drawer_next_clicks):
                return (no_update,) * 5
            filtered = filter_qresfep_rows(
                rows,
                status_filter=status_filter or "all",
                selected_flags=flags_filter or [],
                search_query=search_query or "",
                excluded_mutations=excl_list,
                show_excluded_only=show_excl,
            )
            order = [str(r["mutation"]) for r in filtered] or [str(r["mutation"]) for r in rows]
            if not order:
                return (no_update,) * 5
            step = -1 if trig_id == "qresfep-drawer-prev-btn" else 1
            if cur_mut in order:
                nxt = order[(order.index(cur_mut) + step) % len(order)]
            else:
                nxt = order[0]
            return nxt, True, no_update, no_update, no_update

        if trig_id == "qresfep-drawer-exclude-btn" and drawer_excl_clicks and cur_mut in valid_muts:
            if cur_mut in excl_list:
                excl_list = [m for m in excl_list if m != cur_mut]
            else:
                excl_list.append(cur_mut)
            return no_update, no_update, excl_list, no_update, no_update

        checked_muts = [
            str(r.get("mutation"))
            for r in (selected_rows or [])
            if isinstance(r, dict) and r.get("mutation") in valid_muts
        ]
        if trig_id == "qresfep-bulk-exclude-btn" and bulk_excl_clicks:
            for m in checked_muts:
                if m not in excl_list:
                    excl_list.append(m)
            return no_update, no_update, excl_list, no_update, []

        if trig_id == "qresfep-bulk-restore-btn" and bulk_rest_clicks:
            rm = set(checked_muts)
            excl_list = [m for m in excl_list if m not in rm]
            if not excl_list:
                show_excl = False
            return no_update, no_update, excl_list, show_excl, []

        if trig_id == "qresfep-bulk-clear-btn" and bulk_clear_clicks:
            return no_update, no_update, no_update, no_update, []

        if trig_id == "qresfep-restore-all-btn" and restore_all_clicks:
            return no_update, no_update, [], False, no_update

        if trig_id == "qresfep-show-excluded-btn" and show_excl_clicks:
            return no_update, no_update, no_update, (not show_excl), no_update

        return (no_update,) * 5

    @app.callback(
        [
            Output("qresfep-strip-counts", "children"),
            Output("qresfep-strip-stats", "children"),
            Output("qresfep-exclusions-segment", "style"),
            Output("qresfep-exclusions-label", "children"),
            Output("qresfep-show-excluded-btn", "children"),
            Output("qresfep-ddg-bar-graph", "figure"),
            Output("qresfep-status-filter", "options"),
            Output("qresfep-flags-filter", "options"),
            Output("qresfep-table-container", "children"),
            Output("qresfep-bulk-bar", "style"),
            Output("qresfep-bulk-count", "children"),
            Output("qresfep-exp-scatter-graph", "figure"),
        ],
        [
            Input("qresfep-triage-store", "data"),
            Input(SELECTED_MUTATION_STORE, "data"),
            Input("qresfep-excluded-store", "data"),
            Input("qresfep-show-excluded-store", "data"),
            Input("qresfep-status-filter", "value"),
            Input("qresfep-flags-filter", "value"),
            Input("qresfep-search-input", "value"),
            Input("qresfep-triage-grid", "selectedRows"),
            Input("qresfep-corr-options", "value"),
        ],
    )
    def _update_qresfep_overview(
        summary: Optional[Mapping[str, Any]],
        selected_mut: Optional[str],
        excluded_muts: Optional[List[str]],
        show_excl_only: Optional[bool],
        status_filter: Optional[str],
        flags_filter: Optional[List[str]],
        search_query: Optional[str],
        selected_rows: Optional[List[Dict[str, Any]]],
        corr_options: Optional[List[str]],
    ) -> Tuple[Any, ...]:
        rows = list((summary or {}).get("triage_rows") or [])
        excl = [str(m) for m in (excluded_muts or [])]
        stats_payload = compute_qresfep_summary_stats(rows, excluded_mutations=excl)
        status_counts, flag_opts = qresfep_status_and_flag_counts(rows, excluded_mutations=excl)
        filtered = filter_qresfep_rows(
            rows,
            status_filter=status_filter or "all",
            selected_flags=flags_filter or [],
            search_query=search_query or "",
            excluded_mutations=excl,
            show_excluded_only=bool(show_excl_only),
        )

        has_exp_active = int((stats_payload.get("metrics") or {}).get("n_exp") or 0) > 0
        counts_children = build_summary_count_children(stats_payload, item_label="mutations", prefix="qresfep")
        stat_nodes = build_summary_stat_nodes(
            _qresfep_strip_stats(stats_payload),
            has_experimental=has_exp_active,
        )

        excl_n = int(stats_payload["excluded_count"])
        excl_style = {"display": "inline-flex" if excl_n > 0 else "none"}
        excl_label = f"\u25b2 {excl_n} excluded from statistics"
        show_btn_txt = "Show all" if show_excl_only else "Show"

        bar_fig = build_ddg_bar_figure(
            rows,
            theme="light",
            selected_mutation=selected_mut,
            excluded_mutations=excl,
            show_title=False,
        )

        chip_opts = build_status_filter_options(status_counts)
        nz_flag_opts = [
            {"label": f"{o['label']} ({o['count']})", "value": o["value"]}
            for o in flag_opts
            if int(o.get("count") or 0) > 0
        ]
        table_node = _render_triage_table(
            html,
            filtered,
            selected_mutation=selected_mut,
            excluded_mutations=excl,
        )

        sel_n = len(selected_rows or [])
        bulk_style = {"display": "flex" if sel_n > 0 else "none"}
        bulk_txt = f"{sel_n} selected"

        has_exp = int((stats_payload.get("metrics") or {}).get("n_exp") or 0) > 0
        opts_set = set(corr_options or [])
        scatter_fig = (
            build_exp_scatter_figure(
                rows,
                theme="light",
                selected_mutation=selected_mut,
                excluded_mutations=excl,
                show_ols=("ols" in opts_set),
                show_quadrants=("quad" in opts_set),
                hover_only_labels=True,
                show_title=False,
                show_stats_annotation=False,
            )
            if has_exp
            else no_update
        )

        return (
            counts_children,
            stat_nodes,
            excl_style,
            excl_label,
            show_btn_txt,
            bar_fig,
            chip_opts,
            nz_flag_opts,
            table_node,
            bulk_style,
            bulk_txt,
            scatter_fig,
        )

    @app.callback(
        [
            Output("qresfep-detail-drawer", "className"),
            Output("qresfep-drawer-title", "children"),
            Output("qresfep-drawer-status-pill", "children"),
            Output("qresfep-drawer-reason", "children"),
            Output("qresfep-drawer-summary", "children"),
            Output("qresfep-drawer-exclude-btn", "children"),
            Output("qresfep-drawer-tab-body", "children"),
            Output("qresfep-vmax-store", "data"),
            Output("qresfep-show-reps-store", "data"),
        ],
        [
            Input(SELECTED_MUTATION_STORE, "data"),
            Input("qresfep-drawer-open-store", "data"),
            Input("qresfep-drawer-tabs", "value"),
            Input("qresfep-triage-store", "data"),
            Input("qresfep-excluded-store", "data"),
            Input({"type": "qresfep-show-reps-check", "index": ALL}, "value"),
            Input({"type": "qresfep-vmax-input", "index": ALL}, "value"),
        ],
        [
            State("qresfep-vmax-store", "data"),
            State("qresfep-show-reps-store", "data"),
        ],
    )
    def _update_qresfep_drawer(
        selected_mut: Optional[str],
        is_open: Optional[bool],
        active_tab: Optional[str],
        summary: Optional[Mapping[str, Any]],
        excluded_muts: Optional[List[str]],
        show_reps_vals: Optional[List[Any]],
        vmax_vals: Optional[List[Any]],
        vmax_stored: Optional[float],
        show_reps_stored: Optional[bool],
    ) -> Tuple[Any, ...]:
        raw_vmax = vmax_vals[0] if (vmax_vals and len(vmax_vals) > 0) else None
        cur_vmax = float(raw_vmax) if (raw_vmax is not None and float(raw_vmax) > 0) else float(vmax_stored or 3.0)
        if show_reps_vals and len(show_reps_vals) > 0 and show_reps_vals[0] is not None:
            show_reps = "reps" in (show_reps_vals[0] or [])
        else:
            show_reps = True if show_reps_stored is None else bool(show_reps_stored)
        rows = list((summary or {}).get("triage_rows") or [])
        mut_rec = ((summary or {}).get("mutations") or {}).get(selected_mut) if selected_mut else None
        row = next((r for r in rows if r.get("mutation") == selected_mut), None)

        drawer_open = bool(is_open and selected_mut and row is not None)
        drawer_cls = "md3-drawer md3-detail-drawer" + (" is-open" if drawer_open else "")
        if not drawer_open:
            return drawer_cls, (selected_mut or "Mutation Details"), [], "", [], "Exclude", [], cur_vmax, show_reps

        _, _, pill_key = _status_display_parts(row)
        reason_txt = format_qresfep_status_reason(row, short=False)
        metrics_nodes = [
            html.Div(
                className="md3-stat-readout",
                children=[html.Span(lbl, className="md3-caption"), html.Strong(val)],
            )
            for lbl, val in _render_drawer_summary_metrics(row)
        ]
        is_excl = selected_mut in set(excluded_muts or [])
        excl_label = "Restore" if is_excl else "Exclude"

        tab_val = str(active_tab or "convergence")
        if tab_val == "structure":
            body = _render_structure_tab_body(
                html, dcc, summary or {}, selected_mut, vmax=cur_vmax, theme="light"
            )
        else:
            body = _render_convergence_tab_body(
                html, dcc, mut_rec, show_replicates=show_reps, theme="light"
            )

        return (
            drawer_cls,
            str(selected_mut),
            [status_pill(pill_key)],
            reason_txt,
            metrics_nodes,
            excl_label,
            body,
            cur_vmax,
            show_reps,
        )

    @app.callback(
        [
            Output("qresfep-resub-open-store", "data"),
            Output("qresfep-resub-targets-store", "data"),
            Output("qresfep-resub-modal", "style"),
            Output("qresfep-resub-cli-preview", "children"),
            Output("qresfep-resub-files-preview", "children"),
        ],
        [
            Input("qresfep-bulk-resubmit-btn", "n_clicks"),
            Input("qresfep-drawer-resubmit-btn", "n_clicks"),
            Input("qresfep-resub-close-btn", "n_clicks"),
            Input("qresfep-resub-cancel-btn", "n_clicks"),
            Input("qresfep-resub-write-btn", "n_clicks"),
            Input("qresfep-resub-strategy", "value"),
            Input("qresfep-resub-execution", "value"),
            Input("qresfep-resub-legs", "value"),
            Input("qresfep-resub-extra-reps", "value"),
            Input("qresfep-resub-steps", "value"),
            Input("qresfep-resub-walltime", "value"),
            Input("qresfep-resub-outpath", "value"),
        ],
        [
            State("qresfep-resub-open-store", "data"),
            State("qresfep-resub-targets-store", "data"),
            State("qresfep-triage-store", "data"),
            State("qresfep-triage-grid", "selectedRows"),
            State(SELECTED_MUTATION_STORE, "data"),
        ],
    )
    def _handle_qresfep_resubmission_dialog(
        bulk_clicks: Optional[int],
        drawer_clicks: Optional[int],
        close_clicks: Optional[int],
        cancel_clicks: Optional[int],
        write_clicks: Optional[int],
        strategy: Optional[str],
        execution: Optional[str],
        legs: Optional[List[str]],
        extra_reps: Optional[int],
        steps_str: Optional[str],
        walltime: Optional[str],
        out_path: Optional[str],
        cur_open: Optional[bool],
        cur_targets: Optional[List[str]],
        summary: Optional[Mapping[str, Any]],
        selected_rows: Optional[List[Dict[str, Any]]],
        selected_mut: Optional[str],
    ) -> Tuple[Any, ...]:
        triggered = getattr(callback_context, "triggered", None) or []
        trig_id = triggered[0].get("prop_id", "").split(".", 1)[0] if triggered else ""

        is_open = bool(cur_open)
        targets = list(cur_targets or [])
        if trig_id == "qresfep-bulk-resubmit-btn" and bulk_clicks:
            targets = [
                str(r["mutation"])
                for r in (selected_rows or [])
                if isinstance(r, dict) and r.get("mutation")
            ]
            is_open = True
        elif trig_id == "qresfep-drawer-resubmit-btn" and drawer_clicks and selected_mut:
            targets = [str(selected_mut)]
            is_open = True
        elif trig_id in ("qresfep-resub-close-btn", "qresfep-resub-cancel-btn") and (
            close_clicks or cancel_clicks
        ):
            is_open = False

        rows = list((summary or {}).get("triage_rows") or [])
        if not targets and is_open:
            targets = [str(r["mutation"]) for r in rows if r.get("needs_resubmit")]

        strat = str(strategy or "failed")
        exec_mode = str(execution or "slurm")
        legs_clean = list(legs or ["protein", "tripeptide"])
        reps_val = int(extra_reps or 2) if extra_reps is not None else 2
        steps_val = None
        if steps_str and str(steps_str).strip():
            try:
                steps_val = int(float(str(steps_str).strip()))
            except ValueError:
                steps_val = None
        proj_dir = str((summary or {}).get("project_dir") or "")
        out_clean = str(out_path or "").strip() or (
            str(Path(proj_dir) / "resubmit_selected.sh") if proj_dir else "resubmit_selected.sh"
        )
        do_write = trig_id == "qresfep-resub-write-btn" and bool(write_clicks)

        plan = build_qresfep_resubmit_plan(
            rows,
            selected_mutations=targets,
            legs=legs_clean,
            strategy=strat,
            mode=exec_mode,
            extra_replicates=reps_val,
            steps=steps_val,
            walltime=(str(walltime).strip() if walltime and str(walltime).strip() else None),
            output_path=out_clean,
            apply_changes=do_write,
        )
        cmd_parts = [
            "qfep_resubmit",
            "--workflow",
            "qresfep",
        ]
        if proj_dir:
            cmd_parts.extend(["--project", shlex.quote(proj_dir)])
        cmd_parts.extend(
            [
                "--strategy",
                shlex.quote(strat),
                "--mode",
                shlex.quote(exec_mode),
                "--legs",
                shlex.quote(",".join(legs_clean)),
                "--output",
                shlex.quote(out_clean),
            ]
        )
        if targets:
            cmd_parts.extend(["--targets", shlex.quote(",".join(targets))])
        if strat == "extend_reps" and reps_val:
            cmd_parts.extend(["--extra-reps", str(int(reps_val))])
        if strat == "extend_md" and steps_val is not None:
            cmd_parts.extend(["--steps", str(int(steps_val))])
        if walltime and str(walltime).strip():
            cmd_parts.extend(["--walltime", shlex.quote(str(walltime).strip())])
        cli_txt = " ".join(cmd_parts)
        files_txt = str(plan.get("script_text") or "")
        if do_write:
            files_txt = f"# Written to {out_clean}\n\n" + files_txt
            if job_runner is not None:
                try:
                    job_runner.append_log(f"[CLI] {cli_txt}")
                except Exception:
                    pass

        return (
            is_open,
            targets,
            {"display": "flex" if is_open else "none"},
            cli_txt,
            files_txt,
        )

    @app.callback(
        [
            Output("qresfep-step-structure-summary", "children"),
            Output("qresfep-step-mutations-summary", "children"),
            Output("qresfep-step-sphere-summary", "children"),
            Output("qresfep-step-sim-summary", "children"),
            Output("qresfep-step-cluster-summary", "children"),
            Output("qresfep-review-rows", "children"),
            Output("qresfep-review-issues", "children"),
            Output("qresfep-review-cli", "children"),
        ],
        [
            Input("qresfep-setup-pdb-input", "value"),
            Input("qresfep-chain-select", "value"),
            Input("qresfep-mutations-text", "value"),
            Input("qresfep-sphere-mode", "value"),
            Input("qresfep-cog-x", "value"),
            Input("qresfep-cog-y", "value"),
            Input("qresfep-cog-z", "value"),
            Input("qresfep-radius", "value"),
            Input("qresfep-nbo", "value"),
            Input("qresfep-ff", "value"),
            Input("qresfep-cluster", "value"),
            Input("qresfep-flanks", "value"),
            Input("qresfep-windows", "value"),
            Input("qresfep-sampling", "value"),
            Input("qresfep-start-lambda", "value"),
            Input("qresfep-timestep", "value"),
            Input("qresfep-hmr-mass", "value"),
            Input("qresfep-fast-nonbond-toggle", "value"),
            Input("qresfep-nb-precision", "value"),
            Input("qresfep-setup-temp", "value"),
            Input("qresfep-replicates", "value"),
            Input("qresfep-prod-steps", "value"),
            Input("qresfep-softcore", "value"),
            Input("qresfep-setup-workdir", "value"),
            Input("qresfep-compact-toggle", "value"),
            Input("qresfep-scratch-dir", "value"),
            Input("qresfep-hmr-toggle", "value"),
            Input("qresfep-protocol-preset", "value"),
            Input("qresfep-thermostat", "value"),
            Input("qresfep-tau-t", "value"),
            Input("qresfep-hmr-qatoms-toggle", "value"),
        ],
    )
    def _update_qresfep_review_and_steps(
        pdb_path: Optional[str],
        chain: Optional[str],
        mutations_text: Optional[str],
        sphere_mode: Optional[str],
        cog_x: Any,
        cog_y: Any,
        cog_z: Any,
        radius: Any,
        nbo: Any,
        ff: Optional[str],
        cluster: Optional[str],
        flanks: Optional[str],
        windows: Any,
        sampling: Optional[str],
        start_lambda: Optional[str],
        timestep: Optional[str],
        hmr_mass: Any,
        fast_nonbond_toggle: Any,
        nb_precision: Optional[str],
        setup_temp: Optional[str],
        replicates: Any,
        prod_steps: Any,
        softcore: Optional[str],
        workdir: Optional[str],
        compact_toggle: Any,
        scratch_dir: Optional[str],
        hmr_toggle: Any,
        protocol_preset: Optional[str] = None,
        thermostat: Optional[str] = None,
        tau_t: Optional[float] = None,
        hmr_qatoms_toggle: Any = None,
    ) -> Tuple[Any, ...]:
        info = _compute_qresfep_review_and_steps(
            pdb_path=pdb_path,
            chain=chain,
            mutations_text=mutations_text,
            sphere_mode=sphere_mode,
            cog_x=cog_x,
            cog_y=cog_y,
            cog_z=cog_z,
            radius=radius,
            nbo=nbo,
            ff=ff,
            cluster=cluster,
            flanks=flanks,
            windows=windows,
            sampling=sampling,
            start_lambda=start_lambda,
            timestep=timestep,
            hmr_mass=hmr_mass,
            fast_nonbond_toggle=fast_nonbond_toggle,
            nb_precision=nb_precision,
            setup_temp=setup_temp,
            replicates=replicates,
            prod_steps=prod_steps,
            softcore=softcore,
            workdir=workdir,
            compact_toggle=compact_toggle,
            scratch_dir=scratch_dir,
            hmr_toggle=hmr_toggle,
            hmr_qatoms_toggle=hmr_qatoms_toggle,
            protocol_preset=protocol_preset,
            thermostat=thermostat,
            tau_t=tau_t,
            user_clusters_path=user_clusters_path,
        )
        sums = info["step_summaries"]
        rows_el = [
            html.Div(
                className="md3-review-row",
                children=[html.Span(lbl, className="md3-caption"), html.Span(val, className="md3-num")],
            )
            for lbl, val in info["review_rows"]
        ]
        issue_nodes = [
            html.A(
                f"\u25b2 {iss['message']}",
                href=f"#{iss['target_id']}",
                className="md3-review-issue",
            )
            for iss in info["issues"]
        ]
        cli_txt = info["cli_command"] or "# Configure inputs to preview CLI command"
        return (
            sums["structure"],
            sums["mutations"],
            sums["sphere"],
            sums["sim"],
            sums["cluster"],
            rows_el,
            issue_nodes,
            cli_txt,
        )

    @app.callback(
        [Output({"type": "md3-hook-setup-intent", "index": "qresfep"}, "data")],
        [Input("qresfep-duplicate-new-btn", "n_clicks")],
        [State("qresfep-project-dir-store", "data")],
    )
    def _trigger_qresfep_duplicate(n_dup: Optional[int], proj_dir: Optional[str]) -> Tuple[Any]:
        if not n_dup:
            return (no_update,)
        return ({"intent": "duplicate", "source_path": proj_dir or "", "nonce": int(time.time() * 1000)},)

    @app.callback(
        [Output("qresfep-status-filter", "value")],
        [Input({"type": "qresfep-strip-chip", "index": ALL}, "n_clicks")],
        [State("qresfep-status-filter", "value")],
    )
    def _click_qresfep_strip_chip(clicks: Any, cur_status: Optional[str]) -> Tuple[Any]:
        trig = getattr(callback_context, "triggered", None) or []
        if not trig or not trig[0].get("value"):
            return (no_update,)
        try:
            key = str(json.loads(str(trig[0]["prop_id"]).rsplit(".", 1)[0]).get("index") or "")
        except (TypeError, ValueError):
            return (no_update,)
        if not key:
            return (no_update,)
        return ("all" if str(cur_status or "all") == key else key,)

    @app.callback(
        [Output("qresfep-report-status", "children")],
        [Input("qresfep-export-csv-btn", "n_clicks")],
        [State("qresfep-triage-store", "data")],
    )
    def _export_qresfep_benchmark_csv(
        n_clicks: Optional[int],
        summary: Optional[Mapping[str, Any]],
    ) -> Tuple[Any]:
        if not n_clicks or not summary:
            return (no_update,)
        out_dir = Path(str(summary.get("project_dir") or Path.cwd())) / "reports"
        out_path = out_dir / "qresfep_benchmark_metrics.csv"
        export_benchmark_csv("qresfep", summary, output_path=out_path)
        return (f"Exported benchmark CSV to {out_path}",)


__all__ = ["build_qresfep_tab", "register_qresfep_callbacks"]
