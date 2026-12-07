"""QligFEP Mode B (Results, Edge Triage, Correlation & Entry Tab Builder).

QligFEP workbench tab (Setup & Results on the shared v3 template).

``build_qligfep_tab(mode=...)`` renders exactly one mode: the shell re-renders the tab whenever the
global ``md3-mode-switch`` changes, so each mode's callbacks only ever reference IDs that coexist in
the same layout (plus the always-present ``md3-*`` shell stores).
"""

from collections import OrderedDict
import hashlib
import json
import math
import os
import re
import shlex
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from QligFEP.CLI.parser_base import parse_sphere_center
from QligFEP.settings.settings import CLUSTER_DICT

from .. import get_dash_modules
from ..components.corr_plot import (
    _fmt_plain,
    build_correlation_figure,
    extract_correlation_points,
)
from ..components.edge_drawer import (
    QLIG_DRAWER_TABS,
    build_qlig_drawer_tab_body,
)
from ..components.hints import with_hint
from ..components.icons import icon_button
from ..help_text import hint_text
from ..components.graph_view import (
    QFEP_GRAPH_CONFIG,
    build_cytoscape_stylesheet,
    build_graph_toolbar,
    build_perturbation_graph_component,
    build_reset_layout,
    cyto,
    format_signed_kcal,
    render_network_metric_chips,
    reset_network_figure,
)
from ..components.mol_viewer import (
    build_mol_viewer_component,
    build_mol_viewer_spec,
    build_resettable_viewer_header,
    reset_mol_viewer_spec,
)
from ..components.results_layout import (
    build_correlation_card,
    build_detail_drawer,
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
from ..components.home_views import build_membrane_prep_button, build_toggle_switch, manual_submit_commands, toggle_is_on
from ..hpc import detect_execution_environment, dispatch_bundle_submission
from ..reports import export_benchmark_csv, generate_qligfep_report
from ..services.provenance import has_existing_run_or_manifest, load_setup_provenance
from ..services.qligfep_service import (
    QLIGFEP_FORCE_FIELD,
    QLIGFEP_FORCE_FIELDS,
    build_perturbation_network,
    build_qligfep_setup_plan,
    classify_qligfep_edge_states,
    compute_ligand_overview,
    compute_pair_similarity,
    compute_replicate_allocation_advisor,
    design_intermediate_compounds,
    export_qligfep_bundle,
    export_qligfep_extension,
    generate_qligfep_resubmit,
    insert_intermediate_into_network,
    load_qligfep_project,
    mutate_network_edge,
    preview_restraint_mapping_3d,
    qligfep_forcefield_options,
    recompute_with_exclusions,
    refresh_network_annotations,
    status_reason,
    suggest_cycle_closure_edges,
    validate_custom_intermediate,
)

try:
    import dash_ag_grid as dag
except ImportError:
    dag = None


from .qligfep_setup import (
    ANALYZE_GRAPH_ID,
    ANALYZE_GRAPH_PREFIX,
    EMPTY_NETWORK,
    EQ_ESTIMATORS,
    NEQ_ESTIMATORS,
    QLIG_FLAG_SPECS,
    QLIG_LABEL_OPTIONS,
    QLIG_LAYOUT_OPTIONS,
    SELECTED_EDGE_STORE,
    SETUP_GRAPH_ID,
    SETUP_GRAPH_PREFIX,
    SIM_TOGGLES,
    STATUS_PILLS,
    TRIAGE_FILTERS,
    _eyebrow,
    _node_lookup,
    _project_files_mtime,
    _prov_scalar,
    _render_mode_a,
    _render_mode_a_asrun,
    _render_mode_a_extend,
    _setting_row,
    _toggle,
    load_setup_network_from_project,
    status_pill,
    status_pill_parts,
    toggle_on,
)

def _is_neq_project(payload: Optional[Dict[str, Any]]) -> bool:
    data = payload or {}
    if str((data.get("discovery") or {}).get("protocol") or "").lower() == "neq":
        return True
    return any(str(e.get("protocol") or "").lower() == "neq" for e in data.get("edges", []))


def _estimator_options(payload: Optional[Dict[str, Any]]) -> Tuple[List[Dict[str, str]], str]:
    if _is_neq_project(payload):
        return list(NEQ_ESTIMATORS), "NEQ-BAR"
    return list(EQ_ESTIMATORS), "CCC-BAR"


def _modeb_estimator_controls(
    payload: Optional[Mapping[str, Any]],
) -> Tuple[List[Dict[str, Any]], str, List[Dict[str, Any]], List[str]]:
    """Return ``(estimator_options, default_estimator, auto_equil_options, auto_equil_value)``.

    MBAR and auto-equilibration are offered only when the shared ``compute_replicate_dg``
    probe (stored in ``payload["estimator_support"]``) reports them supported for the
    loaded project.
    """
    data = payload or {}
    raw_edges = data.get("raw_edges") or {}
    support = data.get("estimator_support")
    if not support and raw_edges:
        from ..services.qligfep_service import probe_estimator_support

        support = probe_estimator_support(raw_edges)

    if not raw_edges or not isinstance(support, Mapping):
        # Empty workspace placeholder before a project is loaded
        opts = [
            {"label": "BAR (stored)", "value": "bar_qfep"},
            {"label": "BAR (Python)", "value": "bar_python"},
            {"label": "MBAR", "value": "mbar"},
        ]
        return opts, "bar_qfep", [{"label": "", "value": "on"}], []

    opts = [{"label": "BAR (stored)", "value": "bar_qfep"}]
    if support.get("bar_python"):
        opts.append({"label": "BAR (Python)", "value": "bar_python"})
    if support.get("mbar"):
        opts.append({"label": "MBAR", "value": "mbar"})
    auto_ok = bool(support.get("auto_equil"))
    auto_opts = [{"label": "", "value": "on", "disabled": not auto_ok}]
    return opts, "bar_qfep", auto_opts, []


def _format_estimator_badge(payload: Optional[Mapping[str, Any]]) -> str:
    """Compact status string showing ``estimator_used`` and aggregate ``estimator_status``."""
    data = payload or {}
    used = data.get("estimator_used") or (data.get("ccc_summary") or {}).get("estimator_used")
    statuses = data.get("estimator_status") or (data.get("ccc_summary") or {}).get("estimator_status") or {}
    if not used and not statuses:
        return ""
    if isinstance(statuses, Mapping):
        if statuses.get("unsupported"):
            st = "unsupported"
        elif statuses.get("no_overlap"):
            st = "no_overlap"
        elif statuses.get("incomplete") and not statuses.get("ok"):
            st = "incomplete"
        elif statuses.get("ok"):
            st = "ok"
        else:
            st = next(iter(statuses), "")
    else:
        st = str(statuses)
    parts = [p for p in (str(used) if used else "", st) if p]
    return " · ".join(parts)


def _estimator_calc_sem(edge: Dict[str, Any], estimator: str = "CCC-BAR") -> Tuple[Optional[float], Optional[float]]:
    est = str(estimator or "CCC-BAR")
    if est == "BAR":
        return edge.get("ddg_bar"), edge.get("ddg_bar_sem")
    if est == "OS":
        return edge.get("ddg_os"), edge.get("ddg_bar_sem")
    if est == "Zwanzig":
        return edge.get("ddg_zwanzig"), edge.get("ddg_bar_sem")
    if est == "NEQ-BAR":
        val = edge.get("ddg_neq")
        if val is None:
            val = edge.get("ddg_bar")
        return val, edge.get("ddg_bar_sem")
    return edge.get("ddg_ccc"), edge.get("ddg_ccc_sem")


def _status_counts(edges: Sequence[Dict[str, Any]]) -> Dict[str, int]:
    return {
        "all": len(edges),
        "total": len(edges),
        "bad": sum(1 for e in edges if str(e.get("grade") or "").upper() in ("BAD", "FAILED")),
        "fair": sum(1 for e in edges if str(e.get("grade") or "").upper() == "FAIR"),
        "good": sum(1 for e in edges if str(e.get("grade") or "").upper() == "GOOD"),
    }


def _flag_options(edges: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return [
        {"value": key, "label": label, "count": len(filter_edge_triage_rows(edges, key))}
        for key, label in QLIG_FLAG_SPECS
    ]


def filter_edge_triage_rows(edges: Sequence[Dict[str, Any]], filter_key: str = "all") -> List[Dict[str, Any]]:
    """Filter triage edge rows according to FEP+-style quick filter chips."""
    key = (filter_key or "all").lower()
    if key == "all":
        return list(edges)
    if key in ("good", "fair", "bad"):
        wanted = {"good": {"GOOD"}, "fair": {"FAIR"}, "bad": {"BAD", "FAILED"}}[key]
        return [e for e in edges if str(e.get("grade") or "").upper() in wanted]
    if key == "excluded":
        return [e for e in edges if e.get("active") is False]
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


def _filter_edges_combined(
    edges: Sequence[Dict[str, Any]],
    *,
    status_filter: str = "all",
    flags: Optional[Sequence[str]] = None,
    search: str = "",
    show_only_excluded: bool = False,
) -> List[Dict[str, Any]]:
    rows = filter_edge_triage_rows(edges, status_filter or "all")
    active_flags = [str(f) for f in (flags or ()) if str(f)]
    if active_flags:
        matched_ids = set()  # type: set
        for fkey in active_flags:
            for item in filter_edge_triage_rows(rows, fkey):
                matched_ids.add(item["edge_id"])
        rows = [e for e in rows if e["edge_id"] in matched_ids]
    if show_only_excluded:
        rows = [e for e in rows if e.get("active") is False]
    q = str(search or "").strip().lower()
    if q:
        filtered = []
        for e in rows:
            reason = e.get("status_reason") or status_reason(e)
            haystack = " ".join(
                [
                    str(e.get("edge_id") or ""),
                    str(e.get("from") or ""),
                    str(e.get("to") or ""),
                    str(e.get("grade") or ""),
                    str(reason or ""),
                ]
            ).lower()
            if q in haystack:
                filtered.append(e)
        rows = filtered
    return rows


def triage_filter_options(edges: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Filter chip options with live counts, e.g. ``All 7`` · ``✕ Bad 2`` · ``▲ Fair 5``."""
    return [
        {"label": "{0} {1}".format(label, len(filter_edge_triage_rows(edges, key))), "value": key}
        for key, label in TRIAGE_FILTERS
    ]


def _short_status_reason(reason: str) -> str:
    """Compact primary reason for narrow table cells (full reason stays in tooltip & drawer)."""
    txt = str(reason or "").strip()
    if not txt:
        return ""
    first = txt.split(",", 1)[0].strip()
    if first.startswith("hysteresis "):
        val = first.split()[1] if len(first.split()) > 1 else ""
        return "hyst. " + val if val else "hysteresis"
    if first.startswith("cycle error "):
        val = first.split()[2] if len(first.split()) > 2 else ""
        return "cycle " + val if val else "cycle err"
    if first.startswith("SEM "):
        val = first.split()[1] if len(first.split()) > 1 else ""
        return "SEM " + val if val else "high SEM"
    if "failed replicate" in first:
        return first.replace("replicate", "rep")
    if "input mismatch" in first:
        return "input mismatch"
    if "missing" in first:
        return "missing"
    return first


def format_edge_triage_rows(
    edges: Sequence[Dict[str, Any]],
    selected_edge: Optional[str] = None,
    estimator: str = "CCC-BAR",
) -> List[Dict[str, Any]]:
    """Format edge metrics for AG Grid / fallback triage table display (2-decimal ΔΔG, true minus)."""
    rows = []  # type: List[Dict[str, Any]]
    for e in edges:
        if e.get("setup_not_run") and not e.get("has_outputs"):
            status_text, status_cls = status_pill_parts("SETUP_NOT_RUN")
        else:
            status_text, status_cls = status_pill_parts(e.get("grade"))
        reason = e.get("status_reason") or status_reason(e)
        short_reason = _short_status_reason(reason)
        status_display = "{0} \u00b7 {1}".format(status_text, reason) if reason else status_text
        status_table = status_text
        calc_val, calc_sem = _estimator_calc_sem(e, estimator)
        exp_val = e.get("ddg_exp")
        if calc_val is not None and math.isfinite(float(calc_val)):
            ddg_calc_str = "{0} \u00b1 {1:.2f}".format(format_signed_kcal(calc_val), calc_sem or 0.0)
        else:
            ddg_calc_str = "\u2014"
        if (
            calc_val is not None
            and exp_val is not None
            and math.isfinite(float(calc_val))
            and math.isfinite(float(exp_val))
        ):
            err_str = format_signed_kcal(float(calc_val) - float(exp_val))
        else:
            err_str = "\u2014"
        w_reps = "{0}/{1}".format(e.get("water_n_valid", 0), e.get("water_n_expected", 0))
        p_reps = "{0}/{1}".format(e.get("protein_n_valid", 0), e.get("protein_n_expected", 0))
        hyst_str = "{0:.2f}".format(e["max_hysteresis"]) if e.get("max_hysteresis") is not None else "\u2014"
        ccc_str = "{0:.2f}".format(e["worst_ccc"]) if e.get("worst_ccc") is not None else "\u2014"
        rows.append(
            {
                "edge_id": e["edge_id"],
                "from": e["from"],
                "to": e["to"],
                "edge_label": "{0} \u2192 {1}".format(e["from"], e["to"]),
                "ddg_calc": ddg_calc_str,
                "ddg_bar": "{0} \u00b1 {1:.2f}".format(
                    format_signed_kcal(e.get("ddg_bar")), e.get("ddg_bar_sem") or 0.0
                ),
                "ddg_ccc": "{0} \u00b1 {1:.2f}".format(
                    format_signed_kcal(e.get("ddg_ccc")), e.get("ddg_ccc_sem") or 0.0
                ),
                "ddg_exp": format_signed_kcal(exp_val),
                "error": err_str,
                "hysteresis": hyst_str,
                "cycle_error": ccc_str,
                "replicates": "{0} \u00b7 {1}".format(w_reps, p_reps),
                "water_reps": w_reps,
                "prot_reps": p_reps,
                "water_hyst": "{0:.2f}".format(e["water_hysteresis"]) if e.get("water_hysteresis") is not None else "\u2014",
                "prot_hyst": "{0:.2f}".format(e["protein_hysteresis"]) if e.get("protein_hysteresis") is not None else "\u2014",
                "worst_ccc": ccc_str,
                "consistent": e.get("consistency_status", "unverified"),
                "badge": e.get("badge", "\u25cb Missing"),
                "status": status_text,
                "status_reason": reason,
                "status_display": status_display,
                "status_table": status_table,
                "status_class": status_cls,
                "color": e.get("color", "#8C97A9"),
                "grade": e.get("grade", "MISSING"),
                "estimator_used": e.get("estimator_used") or "\u2014",
                "estimator_status": e.get("estimator_status") or "",
                "needs_resubmit": bool(e.get("needs_resubmit")),
                "active": bool(e.get("active", True)),
                "excluded": not bool(e.get("active", True)),
                "selected": selected_edge is not None and e["edge_id"] == selected_edge,
            }
        )
    return rows


def build_ag_grid_column_defs() -> List[Dict[str, Any]]:
    """Return ``dash-ag-grid`` column definitions for the QligFEP collection table (no horizontal scroll at 1440 px)."""
    cell_pad = {"paddingLeft": "6px", "paddingRight": "6px", "fontSize": "12px"}
    num = {"sortable": True, "type": "rightAligned", "cellClass": "md3-num", "cellStyle": cell_pad}
    return [
        {
            "field": "edge_label",
            "headerName": "Edge",
            "headerTooltip": hint_text("table.col.id"),
            "checkboxSelection": True,
            "headerCheckboxSelection": True,
            "sortable": True,
            "pinned": "left",
            "minWidth": 112,
            "cellStyle": {"paddingLeft": "4px", "paddingRight": "6px", "fontSize": "12px"},
        },
        dict(
            num,
            field="ddg_calc",
            headerName="\u0394\u0394G calc (kcal/mol)",
            headerTooltip=hint_text("table.col.ddg"),
            minWidth=86,
            flex=1.05,
        ),
        dict(
            num,
            field="ddg_exp",
            headerName="Exp",
            headerTooltip=hint_text("table.col.exp"),
            minWidth=48,
            flex=0.62,
        ),
        dict(
            num,
            field="error",
            headerName="Error",
            headerTooltip=hint_text("table.col.error"),
            minWidth=48,
            flex=0.62,
        ),
        dict(num, field="hysteresis", headerName="Hyst. (kcal/mol)", headerTooltip=hint_text("table.col.hyst"), minWidth=76, hide=True),
        dict(num, field="cycle_error", headerName="Cycle err. (kcal/mol)", minWidth=76, hide=True),
        {"field": "replicates", "headerName": "Reps (W \u00b7 P)", "sortable": True, "minWidth": 84, "hide": True},
        {
            "field": "status_table",
            "headerName": "Status",
            "headerTooltip": hint_text("table.col.status"),
            "sortable": True,
            "cellClass": "md3-status-cell",
            "tooltipField": "status_display",
            "minWidth": 96,
            "flex": 1.25,
            "cellStyle": cell_pad,
        },
    ]


def _render_triage_table(
    rows: Sequence[Dict[str, Any]],
    *,
    html: Any,
    dcc: Any,
    selected_edge: Optional[str] = None,
    selected_rows: Optional[Sequence[str]] = None,
) -> Any:
    """Render ``dash-ag-grid`` when installed or accessible MD³ HTML table fallback."""
    if dag is not None:
        is_short = len(rows) <= 12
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
            id="qlig-triage-grid",
            rowData=list(rows),
            columnDefs=build_ag_grid_column_defs(),
            columnSize="responsiveSizeToFit",
            defaultColDef={"resizable": True, "sortable": True, "wrapHeaderText": True, "autoHeaderHeight": True},
            getRowId="params.data.edge_id",
            rowClassRules={"is-excluded": "params.data.excluded", "is-selected": "params.data.selected"},
            dashGridOptions=grid_opts,
            style={"width": "100%"} if is_short else {"height": "460px", "width": "100%"},
        )  # type: Dict[str, Any]
        if selected_edge and any(r["edge_id"] == selected_edge for r in rows):
            grid_kwargs["scrollTo"] = {"rowId": selected_edge}
        try:
            return dag.AgGrid(**grid_kwargs)
        except TypeError:  # older dash-ag-grid without scrollTo / getRowId / columnSize
            for key in ("columnSize", "scrollTo", "getRowId", "rowClassRules"):
                grid_kwargs.pop(key, None)
            return dag.AgGrid(**grid_kwargs)

    sel_set = set(selected_rows or ())
    header = html.Tr(
        [
            html.Th("Select"),
            html.Th("Edge"),
            html.Th("\u0394\u0394G calc \u00b1 SEM (kcal/mol)", className="md3-greek md3-num"),
            html.Th("\u0394\u0394G exp (kcal/mol)", className="md3-greek md3-num"),
            html.Th("Error (kcal/mol)", className="md3-num"),
            html.Th("Status"),
        ]
    )
    body_rows = []
    for r in rows:
        cls = []
        if r.get("excluded"):
            cls.append("is-excluded")
        if r.get("selected"):
            cls.append("is-selected")
        eid = r["edge_id"]
        checked = eid in sel_set
        status_children = [html.Span(r.get("status", ""), className="md3-status-pill " + r.get("status_class", "is-missing"))]
        if r.get("status_reason"):
            status_children.append(html.Span(" \u00b7 " + r["status_reason"], className="md3-caption"))
        body_rows.append(
            html.Tr(
                className=" ".join(cls),
                children=[
                    html.Td(
                        with_hint(
                            html.Button(
                                "\u2611" if checked else "\u2610",
                                id={"type": "qlig-row-check", "index": eid},
                                n_clicks=0,
                                type="button",
                                className="md3-btn-ghost",
                                **{"aria-label": "Select row {0}".format(r["edge_label"])},
                            ),
                            text="Toggle row selection for bulk actions",
                        )
                    ),
                    html.Td(
                        with_hint(
                            html.Button(
                                r["edge_label"],
                                id={"type": "qlig-triage-row", "index": eid},
                                n_clicks=0,
                                type="button",
                                className="md3-btn-ghost md3-row-select",
                                **{"aria-label": "Inspect edge {0}".format(r["edge_label"])},
                            ),
                            text="Open detail drawer for this edge",
                        )
                    ),
                    html.Td(r["ddg_calc"], className="md3-num"),
                    html.Td(r["ddg_exp"], className="md3-num"),
                    html.Td(r["error"], className="md3-num"),
                    html.Td(status_children),
                ],
            )
        )
    return html.Div(
        id="qlig-triage-grid",
        className="md3-table-scroll",
        children=[html.Table(className="md3-table", children=[html.Thead(header), html.Tbody(body_rows)])],
    )


# ---------------------------------------------------------------------------
# Mode A pure helpers (Dash-free, unit-testable)
# ---------------------------------------------------------------------------



def _summary_stats_from_kpis(kpis: Optional[Dict[str, Any]]) -> List[Dict[str, str]]:
    """Build compact summary strip stat readouts (95% CI & N in tooltip)."""
    data = kpis or {}
    n = int(data.get("n") or 0)
    specs = (
        ("RMSE", "RMSE", "kcal/mol"),
        ("MUE", "MUE", "kcal/mol"),
        ("SPEARMAN", "\u03c1", ""),
        ("R2", "R\u00b2", ""),
        ("KTAU", "\u03c4", ""),
    )
    out = []  # type: List[Dict[str, str]]
    for key, label, unit in specs:
        entry = data.get(key) or {}
        mle = entry.get("mle")
        lo = entry.get("low")
        hi = entry.get("high")
        if mle is None:
            val_str = "\u2014"
            tip = "{0}: no paired experimental data (N = {1})".format(label, n)
        else:
            val_str = _fmt_plain(mle)
            unit_txt = " ({0})".format(unit) if unit else ""
            tip = "{0}{1} \u00b7 95% CI [{2}, {3}] \u00b7 N = {4}".format(
                label, unit_txt, _fmt_plain(lo), _fmt_plain(hi), n
            )
        out.append({"label": label, "value": val_str, "tooltip": tip})
    return out


def _build_cycle_popover_items(cycles: Sequence[Dict[str, Any]], *, html: Any) -> List[Any]:
    if not cycles:
        return []
    items = [
        html.Button(
            "Clear cycle highlight",
            id={"type": "qlig-cycle-pick", "index": -1},
            n_clicks=0,
            type="button",
            className="md3-menu-item",
        )
    ]
    for idx, c in enumerate(cycles):
        err = format_signed_kcal(c.get("closure_error"))
        items.append(
            html.Button(
                "{0} ({1} kcal/mol)".format(c.get("cycle_label", ""), err),
                id={"type": "qlig-cycle-pick", "index": idx},
                n_clicks=0,
                type="button",
                className="md3-menu-item",
            )
        )
    return items


def _active_corr_kpis(
    payload: Dict[str, Any],
    *,
    estimator: str,
    corr_mode: str = "both",
) -> Tuple[Dict[str, Any], bool, bool]:
    """Return ``(kpis_for_strip, has_ddg_exp, has_dg_exp)``."""
    edges = payload.get("edges", [])
    nodes = payload.get("nodes", [])
    ddg_pts, kpis_ddg = extract_correlation_points(payload, kind="ddg", estimator=estimator)
    dg_pts, kpis_dg = extract_correlation_points(payload, kind="dg", estimator=estimator)
    has_ddg = bool(ddg_pts) or any(e.get("ddg_exp") is not None for e in edges)
    has_dg = bool(dg_pts) or any(n.get("dg_exp") is not None for n in nodes)
    if corr_mode == "dg" and has_dg:
        return kpis_dg, has_ddg, has_dg
    if has_ddg:
        return kpis_ddg, has_ddg, has_dg
    return kpis_dg, has_ddg, has_dg


def _build_resubmit_cli_and_files(
    project_payload: Optional[Dict[str, Any]],
    edge_ids: Sequence[str],
    *,
    strategy: str = "failed",
    mode: str = "slurm",
    legs: Optional[Sequence[str]] = None,
    extra_reps: Optional[int] = 2,
    steps_raw: Any = None,
    walltime: Optional[str] = None,
    output_path: Optional[str] = None,
) -> Tuple[str, List[str], Optional[int], Optional[float]]:
    root = str((project_payload or {}).get("project_root") or ".")
    chosen_edges = [str(e) for e in (edge_ids or ()) if str(e)]
    chosen_legs = [str(l) for l in (legs or ("1.water", "2.protein")) if l in ("1.water", "2.protein")]
    if not chosen_legs:
        chosen_legs = ["1.water", "2.protein"]

    steps_int = None  # type: Optional[int]
    step_mult = None  # type: Optional[float]
    raw_txt = str(steps_raw or "").strip()
    if raw_txt:
        cleaned = raw_txt.rstrip("xX").strip()
        try:
            if raw_txt.lower().endswith("x") or "." in cleaned:
                val = float(cleaned)
                if val > 0:
                    step_mult = val
            else:
                ival = int(cleaned)
                if ival > 0:
                    steps_int = ival
        except ValueError:
            pass

    out_str = str(output_path or "").strip() or str(Path(root) / "resubmit_selected.sh")
    cmd_parts = [
        "qfep_resubmit",
        "--workflow",
        "qligfep",
        "--project",
        shlex.quote(root),
        "--strategy",
        shlex.quote(strategy or "failed"),
        "--mode",
        shlex.quote(mode or "slurm"),
        "--legs",
        " ".join(shlex.quote(l) for l in chosen_legs),
        "--output",
        shlex.quote(out_str),
    ]
    if chosen_edges:
        cmd_parts.extend(["--edges", " ".join(shlex.quote(e) for e in chosen_edges)])
    if strategy == "extend_reps" and extra_reps:
        cmd_parts.extend(["--extra-reps", str(int(extra_reps))])
    if strategy == "extend_md":
        if steps_int is not None:
            cmd_parts.extend(["--steps", str(steps_int)])
        elif step_mult is not None:
            cmd_parts.extend(["--step-multiplier", "{0:g}".format(step_mult)])
    if str(walltime or "").strip():
        cmd_parts.extend(["--walltime", shlex.quote(str(walltime).strip())])
    cli_cmd = " ".join(cmd_parts)

    files = [out_str]  # type: List[str]
    for eid in chosen_edges:
        for leg in chosen_legs:
            leg_dir = Path(root) / leg / eid
            if strategy == "extend_reps":
                files.append(str(leg_dir / "inputfiles" / "run*.sh (updated seeds & --array)"))
            elif strategy == "extend_md":
                files.append(str(leg_dir / "inputfiles" / "md_*.inp (updated steps)"))
    return cli_cmd, files, steps_int, step_mult


def _render_allocation_advisor(project_payload: Dict[str, Any], *, html: Any, budget: int = 8) -> Any:
    """Render the WP-08 Replicate Allocation Advisor table as a flat ``.md3-card-section``."""
    try:
        advice = compute_replicate_allocation_advisor(project_payload, budget=budget)
    except Exception as exc:
        return html.Div(
            id="qlig-allocation-advisor-wrap",
            className="md3-card-section",
            children=[
                html.H4("Replicate Allocation Advisor", className="md3-section-title"),
                html.P(f"Allocation advisor unavailable: {exc}", className="md3-caption"),
            ],
        )

    ranked = list(advice.get("ranked") or [])
    if not ranked:
        return html.Div(
            id="qlig-allocation-advisor-wrap",
            className="md3-card-section",
            children=[
                html.H4("Replicate Allocation Advisor", className="md3-section-title"),
                html.P("Load active perturbation edges to rank next replicates.", className="md3-caption"),
            ],
        )

    rows_html = [
        html.Tr(
            [
                html.Td(str(idx + 1), className="md3-num"),
                html.Td(f"{r['from']} \u2192 {r['to']}"),
                html.Td(str(r["count"]), className="md3-num"),
                html.Td(f"{float(r['sem_before']):.3f} \u2192 {float(r['sem_after']):.3f}", className="md3-num"),
                html.Td(f"{float(r['delta_trace']):.4f}", className="md3-num"),
            ]
        )
        for idx, r in enumerate(ranked[:8])
    ]
    init_tr = advice.get("initial_trace_cov")
    fin_tr = advice.get("final_trace_cov")
    trace_note = (
        f"Trace(Cov) with +{budget} replicates: {float(init_tr):.3f} \u2192 {float(fin_tr):.3f}"
        if init_tr is not None and fin_tr is not None
        else "Greedy Sherman-Morrison ranking of next replicate per edge."
    )
    return html.Div(
        id="qlig-allocation-advisor-wrap",
        className="md3-card-section",
        children=[
            html.H4("Replicate Allocation Advisor", className="md3-section-title"),
            html.P(trace_note, className="md3-caption"),
            html.Table(
                className="md3-report-table",
                children=[
                    html.Thead(
                        html.Tr(
                            [
                                html.Th("Rank"),
                                html.Th("Edge"),
                                html.Th("Current Reps"),
                                html.Th("SEM (Before \u2192 After)"),
                                html.Th("\u0394Trace(Cov)"),
                            ]
                        )
                    ),
                    html.Tbody(rows_html),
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
    node_positions: Optional[Mapping[str, Any]] = None,
) -> Any:
    """Build QligFEP Results using the shared v3 ``results_layout.py`` template."""
    edges = project_payload.get("edges", [])
    cycles = project_payload.get("cycles", [])
    est_opts, default_est = _estimator_options(project_payload)
    kpis_strip, has_ddg_exp, has_dg_exp = _active_corr_kpis(
        project_payload, estimator=default_est, corr_mode="both"
    )
    has_experimental = has_ddg_exp or has_dg_exp

    modeb_opts, modeb_val, auto_opts, auto_val = _modeb_estimator_controls(project_payload)
    extra_controls = [
        with_hint(
            html.Div(
                className="md3-strip-labeled-dropdown",
                style={"minWidth": "140px"},
                children=[
                    html.Label("Edge estimator", htmlFor="qlig-modeb-estimator", className="md3-strip-dropdown-label"),
                    dcc.Dropdown(
                        id="qlig-modeb-estimator",
                        options=modeb_opts,
                        value=modeb_val,
                        clearable=False,
                    ),
                ],
            ),
            "results.estimator",
        ),
        with_hint(
            html.Div(
                className="md3-strip-inline-toggle",
                style={"display": "inline-flex", "alignItems": "center", "gap": "6px"},
                children=[
                    html.Span("Auto-equil", className="md3-caption"),
                    dcc.Checklist(
                        id="qlig-auto-equil",
                        className="md3-toggle-switch",
                        options=auto_opts,
                        value=auto_val,
                    ),
                ],
            ),
            "qlig.results.auto_equil",
        ),
        html.Span(
            id="qlig-estimator-status",
            className="md3-caption",
            children=_format_estimator_badge(project_payload),
        ),
        with_hint(
            dcc.RadioItems(
                id="qlig-cycle-closure",
                className="md3-segmented",
                options=[
                    {"label": "MLE", "value": "mle"},
                    {"label": "SFC", "value": "sfc"},
                ],
                value="mle",
            ),
            "qlig.results.cycle_closure",
        ),
    ]

    summary_strip = build_summary_strip(
        "qlig",
        estimators=est_opts,
        selected_estimator=default_est,
        item_label="edges",
        counts=_status_counts(edges),
        stats=_summary_stats_from_kpis(kpis_strip),
        has_experimental=has_experimental and int((kpis_strip or {}).get("n") or 0) >= 2,
        excluded_count=sum(1 for e in edges if e.get("active") is False),
        extra_controls=extra_controls,
        extra_actions=[{"id": "qlig-export-csv-btn", "label": "Export Benchmark CSV"}],
        add_exp_action_id="qlig-add-exp-csv-btn" if not has_experimental else None,
    )

    graph_comp = build_perturbation_graph_component(
        project_payload,
        label_mode="calc",
        estimator=default_est,
        theme=theme,
        component_id=ANALYZE_GRAPH_ID,
        mode="analyze",
        layout_name="cose",
        height="460px",
        selected_edge=None,
        show_title=False,
        node_positions=node_positions,
    )
    table_rows = format_edge_triage_rows(edges, selected_edge=None, estimator=default_est)
    table_comp = _render_triage_table(table_rows, html=html, dcc=dcc, selected_edge=None)

    split_section = build_split_primary_table(
        "qlig",
        primary_title="Perturbation Map",
        primary_content=html.Div(id="qlig-graph-container", children=[graph_comp]),
        table_title="Perturbations",
        table_content=table_comp,
        status_counts=_status_counts(edges),
        active_status="all",
        flag_options=_flag_options(edges),
        selected_flags=[],
        label_options=list(QLIG_LABEL_OPTIONS),
        selected_label="calc",
        cycle_items=_build_cycle_popover_items(cycles, html=html),
        layout_options=list(QLIG_LAYOUT_OPTIONS),
        selected_layout="cose",
        show_reset_btn=True,
        show_fullscreen_btn=True,
        primary_toolbar_extra=[
            with_hint(
                html.Button(
                    "Extend Map",
                    id="qlig-results-extend-btn",
                    n_clicks=0,
                    type="button",
                    className="md3-btn-secondary",
                ),
                "qlig.map.extend",
            )
        ],
        search_placeholder="Filter edges",
        selected_count=0,
    )

    if has_experimental:
        fig_ddg, _ = build_correlation_figure(
            project_payload,
            kind="ddg",
            estimator=default_est,
            show_ols=True,
            show_quadrants=False,
            theme=theme,
            show_title=False,
            height=340,
        )
        fig_dg, _ = build_correlation_figure(
            project_payload,
            kind="dg",
            estimator=default_est,
            show_ols=True,
            show_quadrants=False,
            theme=theme,
            show_title=False,
            height=340,
        )
        default_corr_mode = "both" if (has_ddg_exp and has_dg_exp) else ("ddg" if has_ddg_exp else "dg")
        ddg_wrap = html.Div(
            id="qlig-corr-ddg-wrap",
            style={"display": "block" if has_ddg_exp else "none", "minWidth": 0, "width": "100%"},
            children=[
                html.Div("\u0394\u0394G calc vs exp", className="md3-caption md3-greek", style={"marginBottom": "4px"}),
                dcc.Graph(
                    id="qlig-corr-ddg-plot",
                    figure=fig_ddg,
                    config=dict(QFEP_GRAPH_CONFIG),
                    responsive=True,
                    style={"height": "340px", "width": "100%"},
                ),
            ],
        )
        dg_wrap = html.Div(
            id="qlig-corr-dg-wrap",
            style={"display": "block" if has_dg_exp else "none", "minWidth": 0, "width": "100%"},
            children=[
                html.Div("\u0394G calc vs exp", className="md3-caption md3-greek", style={"marginBottom": "4px"}),
                dcc.Graph(
                    id="qlig-corr-dg-plot",
                    figure=fig_dg,
                    config=dict(QFEP_GRAPH_CONFIG),
                    responsive=True,
                    style={"height": "340px", "width": "100%"},
                ),
            ],
        )
        corr_section = build_correlation_card(
            "qlig",
            title="Correlation",
            has_experimental=True,
            show_mode_toggle=True,
            corr_mode=default_corr_mode,
            mode_options=[
                {"label": "Both", "value": "both"},
                {"label": "\u0394\u0394G", "value": "ddg"},
                {"label": "\u0394G", "value": "dg"},
            ],
            show_ols=True,
            show_quadrants=False,
            export_graph_id="qlig-corr-ddg-plot" if has_ddg_exp else "qlig-corr-dg-plot",
            plots=[ddg_wrap, dg_wrap],
        )
    else:
        corr_section = html.Div(
            id="qlig-corr-empty",
            style={"display": "none"},
            children=[
                html.Div(id="qlig-corr-ddg-wrap"),
                html.Div(id="qlig-corr-dg-wrap"),
            ],
        )

    drawer = build_detail_drawer(
        "qlig",
        title="",
        is_open=False,
        status=None,
        status_reason="",
        summary_metrics=[],
        is_excluded=False,
        tabs=list(QLIG_DRAWER_TABS),
        active_tab="convergence",
        tab_body=[],
        extra_actions=[
            with_hint(
                html.Button(
                    "Open in Setup",
                    id="qlig-drawer-open-setup-btn",
                    n_clicks=0,
                    type="button",
                    className="md3-btn-secondary",
                ),
                "drawer.open_setup",
            ),
            with_hint(
                html.Button(
                    "Add Cycle Closure",
                    id="qlig-drawer-add-closure-btn",
                    n_clicks=0,
                    type="button",
                    className="md3-btn-secondary",
                    style={"display": "none"},
                ),
                "drawer.add_closure",
            ),
        ],
    )

    proj_root = str(project_payload.get("project_root") or "")
    default_out = str(Path(proj_root) / "resubmit_selected.sh") if proj_root else "resubmit_selected.sh"
    resub_dialog = build_resubmission_dialog(
        "qlig",
        is_open=False,
        legs_options=[
            {"label": "1.water", "value": "1.water"},
            {"label": "2.protein", "value": "2.protein"},
        ],
        selected_legs=["1.water", "2.protein"],
        output_path=default_out,
    )

    reload_banner = html.Div(
        id="qlig-reload-banner",
        className="md3-asrun-bar",
        style={"display": "none", "marginBottom": "8px"},
        children=[
            html.Span("Project updated on disk — reload results to inspect new or extended edges.", className="md3-caption"),
            with_hint(
                html.Button(
                    "Reload results",
                    id="qlig-reload-btn",
                    n_clicks=0,
                    type="button",
                    className="md3-btn-secondary",
                ),
                "results.reload",
            ),
        ],
    )

    return html.Div(
        id="qlig-mode-b-panel",
        className="md3-qlig-results",
        children=[
            reload_banner,
            summary_strip,
            split_section,
            corr_section,
            build_folded_group(
                "Replicate allocation advisor",
                [_render_allocation_advisor(project_payload, html=html)],
            ),
            html.Div(id="qlig-report-status", className="md3-caption"),
            drawer,
            resub_dialog,
        ],
    )


def _empty_project_payload(proj_path: str = "") -> Dict[str, Any]:
    return {
        "project_root": proj_path,
        "nodes_meta": {},
        "depictions": {},
        "raw_edges": {},
        "edges": [],
        "nodes": [],
        "cycles": [],
        "ccc_summary": {},
    }


def build_qligfep_tab(
    *,
    theme: str = "light",
    project_state: Optional[Dict[str, Any]] = None,
    mode: str = "analyze",
    hpc_backend: Any = None,
    setup_intent: Optional[Mapping[str, Any]] = None,
    node_positions: Optional[Mapping[str, Any]] = None,
    **_: Any,
) -> Any:
    """Build the QligFEP tab rendering ONLY Setup (``mode="setup"``) or ONLY Results (``"analyze"``)."""
    dash_mods = get_dash_modules()
    dcc = dash_mods["dcc"]
    html = dash_mods["html"]

    resolved_mode = "setup" if str(mode or "").lower() == "setup" else "analyze"
    wf = str((project_state or {}).get("workflow") or "qligfep")
    proj_path = (project_state or {}).get("resolved_root") or (project_state or {}).get("path") or ""
    is_qlig_project = bool(proj_path) and Path(str(proj_path)).is_dir() and wf in ("", "qligfep", "unknown")
    intent_dict = dict(setup_intent or {})
    intent = str(intent_dict.get("intent") or "").lower()

    if resolved_mode == "setup":
        env = detect_execution_environment(hpc_backend)
        if intent == "extend" and is_qlig_project:
            ext_dir = str(intent_dict.get("source_path") or proj_path or "")
            prov = load_setup_provenance(ext_dir, "qligfep")
            network = load_setup_network_from_project(ext_dir) if ext_dir else dict(EMPTY_NETWORK)
            setup_panel = _render_mode_a_extend(
                theme=theme,
                html=html,
                dcc=dcc,
                project_dir=ext_dir,
                provenance=prov,
                network=network,
                env=env,
                node_positions=node_positions,
                focus_edge=intent_dict.get("focus_edge"),
            )
            res_payload_data = {}
        elif intent == "duplicate":
            src_dir = str(intent_dict.get("source_path") or proj_path or "")
            prov = load_setup_provenance(src_dir, "qligfep")
            network = load_setup_network_from_project(src_dir) if src_dir else dict(EMPTY_NETWORK)
            copy_dir = "{0}_copy".format(src_dir.rstrip("/")) if src_dir else ""
            setup_panel = _render_mode_a(
                theme=theme,
                html=html,
                dcc=dcc,
                network=network,
                env=env,
                project_dir=copy_dir,
                prefill=prov,
            )
            res_payload_data = {}
        elif (
            is_qlig_project
            and intent not in ("new", "duplicate", "extend")
            and has_existing_run_or_manifest(str(proj_path), "qligfep")
        ):
            prov = load_setup_provenance(str(proj_path), "qligfep")
            results_payload = load_qligfep_project(str(proj_path), use_cache=False)
            network = load_setup_network_from_project(str(proj_path))
            setup_panel = _render_mode_a_asrun(
                theme=theme,
                html=html,
                dcc=dcc,
                project_dir=str(proj_path),
                provenance=prov,
                results_payload=results_payload,
                node_positions=node_positions,
                selected_edge=intent_dict.get("selected_edge"),
            )
            res_payload_data = results_payload
        else:
            network = load_setup_network_from_project(str(proj_path)) if (is_qlig_project and intent != "new") else dict(EMPTY_NETWORK)
            setup_dir = str(proj_path) if (is_qlig_project and intent != "new") else ""
            setup_panel = _render_mode_a(
                theme=theme,
                html=html,
                dcc=dcc,
                network=network,
                env=env,
                project_dir=setup_dir,
            )
            res_payload_data = {}

        return html.Div(
            id="qlig-tab-root",
            className="md3-qlig-setup",
            children=[
                dcc.Store(id="qlig-setup-network-store", data=network),
                dcc.Store(id="qlig-setup-results-payload-store", data=res_payload_data),
                dcc.Store(id="qlig-setup-node-positions-store", data=dict(node_positions or {})),
                dcc.Store(id="qlig-project-dir-store", data=str(proj_path or "")),
                dcc.Store(id="qlig-active-mode-store", data="setup"),
                dcc.Store(id="qlig-setup-selection-store", data={"nodes": [], "edge": None}),
                dcc.Store(id="qlig-int-modal-open-store", data=False),
                dcc.Store(id="qlig-submit-trigger-store", data=0),
                html.Div(
                    id="qlig-mode-a-wrapper",
                    children=[setup_panel],
                ),
            ],
        )

    if is_qlig_project:
        project_payload = load_qligfep_project(str(proj_path), use_cache=True)
    else:
        project_payload = _empty_project_payload(str(proj_path))
    edges = project_payload.get("edges", [])
    return html.Div(
        id="qlig-tab-root",
        className="md3-qlig-analyze",
        children=[
            dcc.Store(id="qlig-project-data-store", data=project_payload),
            dcc.Store(id="qlig-result-key-store", data=None),
            dcc.Store(id="qlig-active-mode-store", data="analyze"),
            dcc.Store(id=SELECTED_EDGE_STORE, data=None),
            dcc.Store(id="qlig-exclusions-store", data={"edges": [], "nodes": [], "show_only_excluded": False}),
            dcc.Store(id="qlig-highlighted-cycle-store", data=None),
            dcc.Store(id="qlig-flags-store", data=[]),
            dcc.Store(id="qlig-selected-rows-store", data=[]),
            dcc.Store(id="qlig-visible-order-store", data=[e["edge_id"] for e in edges]),
            dcc.Store(id="qlig-corr-click-store", data=None),
            dcc.Store(id="qlig-resub-open-store", data={"open": False, "edges": []}),
            dcc.Store(id="qlig-fullscreen-store", data=False),
            dcc.Store(id="qlig-reset-nonce-store", data=0),
            dcc.Store(id="qlig-project-mtime-store", data=_project_files_mtime(project_payload.get("project_root") or str(proj_path or ""))),
            dcc.Interval(id="qlig-mtime-poll", interval=4000, n_intervals=0),
            html.Div(
                id="qlig-mode-b-wrapper",
                children=[_render_mode_b(project_payload, theme=theme, html=html, dcc=dcc, node_positions=node_positions)],
            ),
        ],
    )


