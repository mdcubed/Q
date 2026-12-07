"""QligFEP workbench tab (Setup & Results on the shared v3 template).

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

TRIAGE_FILTERS = (
    ("all", "All"),
    ("good", "\u25cf Good"),
    ("fair", "\u25b2 Fair"),
    ("bad", "\u2715 Bad"),
    ("needs_resubmit", "Needs resubmission"),
    ("failed_reps", "Failed replicates"),
    ("high_hysteresis", "High hysteresis"),
    ("high_cycle_error", "Cycle error > 1 kcal/mol"),
    ("input_mismatch", "Input mismatch"),
    ("excluded", "Excluded"),
)

QLIG_FLAG_SPECS = (
    ("failed_reps", "Failed replicates"),
    ("high_hysteresis", "High hysteresis"),
    ("high_cycle_error", "Cycle error > 1 kcal/mol"),
    ("input_mismatch", "Input mismatch"),
    ("excluded", "Excluded"),
)

EQ_ESTIMATORS = [
    {"label": "CCC-BAR", "value": "CCC-BAR"},
    {"label": "BAR", "value": "BAR"},
    {"label": "OS", "value": "OS"},
    {"label": "Zwanzig", "value": "Zwanzig"},
]

NEQ_ESTIMATORS = [
    {"label": "NEQ-BAR", "value": "NEQ-BAR"},
    {"label": "CCC-BAR", "value": "CCC-BAR"},
]

QLIG_LABEL_OPTIONS = [
    {"label": "\u0394\u0394G calc", "value": "calc"},
    {"label": "\u0394\u0394G exp", "value": "exp"},
    {"label": "Error", "value": "error"},
    {"label": "Hysteresis", "value": "hysteresis"},
    {"label": "Replicates", "value": "reps"},
]

QLIG_LAYOUT_OPTIONS = [
    {"label": "CoSE", "value": "cose"},
    {"label": "Grid", "value": "grid"},
    {"label": "Circle", "value": "circle"},
]

# QC tier pills: always glyph + word (never colour alone).
STATUS_PILLS = {
    "GOOD": ("\u25cf Good", "is-good"),
    "FAIR": ("\u25b2 Fair", "is-fair"),
    "BAD": ("\u2715 Bad", "is-bad"),
    "FAILED": ("\u2715 Failed", "is-bad"),
    "MISSING": ("\u25cb Missing", "is-missing"),
    "SETUP_NOT_RUN": ("\u25cb Set up, not run", "is-missing"),
    "UNSCORED": ("\u25cb Unscored", "is-missing"),
}

SETUP_GRAPH_PREFIX = "qlig-setup"
SETUP_GRAPH_ID = "qlig-setup-cytoscape"
ANALYZE_GRAPH_PREFIX = "qlig"
ANALYZE_GRAPH_ID = "qlig-analyze-graph"
SELECTED_EDGE_STORE = "md3-selected-edge-store"
EMPTY_NETWORK = {"method": "mcs", "nodes": [], "edges": []}  # type: Dict[str, Any]

# (id, label, one-line help <= 60 chars, default ON)
SIM_TOGGLES = (
    ("qlig-hmr", "HMR 3.0 fs / 2.5 amu (experimental)", "Unqualified 3 fs HMR; off = qualified 2 fs.", False),
    ("qlig-fast-nonbond", "Fast Nonbonded SIMD", "Q6 vectorized nonbonded kernels (--fast-nonbond on).", True),
    ("qlig-compact-outputs", "Compact Outputs & Archive Logs", "Tar logs and prune trajectories after validation.", True),
    ("qlig-fire-min", "FIRE Minimization", "FIRE energy minimization before equilibration.", False),
    ("qlig-production", "Production Cleanup", "Prune trajectories and .en/.re after qfep.out.", False),
)


def status_pill_parts(grade: Optional[str]) -> Tuple[str, str]:
    """Return ``(text, modifier_class)`` for a QC tier, e.g. ``("● Good", "is-good")``."""
    return STATUS_PILLS.get(str(grade or "MISSING").upper(), STATUS_PILLS["MISSING"])


def status_pill(grade: Optional[str], *, html: Any = None) -> Any:
    """``html.Span.md3-status-pill`` with glyph + word for a QC tier."""
    if html is None:
        html = get_dash_modules()["html"]
    text, modifier = status_pill_parts(grade)
    return html.Span(text, className="md3-status-pill " + modifier)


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


def toggle_on(value: Any) -> bool:
    """Read an ``.md3-toggle-switch`` checklist value (``["on"]`` = ON)."""
    if isinstance(value, bool):
        return value
    return "on" in (value or [])


def resolve_md_settings(
    *,
    hmr: Any = (),
    fast_nonbond: Any = ("on",),
    compact: Any = ("on",),
    fire: Any = (),
    production: Any = (),
    timestep_override: Optional[str] = "auto",
    thermostat: Optional[str] = None,
    tau_t: Optional[float] = None,
    water_radius: Optional[float] = None,
    parallel_chains: Any = (),
    lambda_file: Optional[str] = None,
    hrex: Any = (),
    softcore_method: Optional[str] = None,
    include_intermediates: Any = (),
    hmr_qatoms: Any = None,
) -> Dict[str, Any]:
    """Map Simulation Settings toggles onto ``build_qligfep_setup_plan`` keyword arguments."""
    hmr_on = toggle_on(list(hmr) if isinstance(hmr, tuple) else hmr)
    timestep = "3fs" if hmr_on else "2fs"
    if timestep_override and timestep_override != "auto":
        timestep = str(timestep_override)

    if timestep == "4fs":
        hmr_mass = 3.024
        eff_thermostat = str(thermostat).strip().lower() if thermostat else "csvr"
        eff_tau_t = float(tau_t) if tau_t not in (None, "") else (100.0 if eff_thermostat == "csvr" else None)
    elif timestep == "3fs":
        hmr_mass = 2.5 if hmr_on else 2.5
        eff_thermostat = str(thermostat).strip().lower() if thermostat else None
        eff_tau_t = float(tau_t) if tau_t not in (None, "") else None
    else:
        hmr_mass = 2.5 if (hmr_on and timestep == "auto") else 0.0
        eff_thermostat = str(thermostat).strip().lower() if thermostat else None
        eff_tau_t = float(tau_t) if tau_t not in (None, "") else None

    if hmr_qatoms is None:
        hmr_qatoms_on = timestep == "4fs"
    else:
        hmr_qatoms_on = toggle_on(list(hmr_qatoms) if isinstance(hmr_qatoms, tuple) else hmr_qatoms)

    out: Dict[str, Any] = {
        "timestep": timestep,
        "hmr_mass": hmr_mass,
        "fast_nonbond": toggle_on(list(fast_nonbond) if isinstance(fast_nonbond, tuple) else fast_nonbond),
        "compact_outputs": toggle_on(list(compact) if isinstance(compact, tuple) else compact),
        "minimize": toggle_on(list(fire) if isinstance(fire, tuple) else fire),
        "production": toggle_on(list(production) if isinstance(production, tuple) else production),
    }
    if hmr_qatoms_on and hmr_mass > 0.0:
        out["hmr_qatoms"] = True
    elif hmr_qatoms is not None and timestep == "4fs":
        out["hmr_qatoms"] = False
    if eff_thermostat is not None:
        out["thermostat"] = eff_thermostat
    if eff_tau_t is not None:
        out["tau_t"] = eff_tau_t
    if water_radius not in (None, ""):
        out["water_radius"] = float(water_radius)
    if toggle_on(list(parallel_chains) if isinstance(parallel_chains, tuple) else parallel_chains):
        out["parallel_chains"] = True
    if lambda_file and str(lambda_file).strip():
        out["lambda_file"] = str(lambda_file).strip()
    if toggle_on(list(hrex) if isinstance(hrex, tuple) else hrex):
        out["hrex"] = True
    if softcore_method:
        out["softcore_method"] = str(softcore_method)
    if toggle_on(list(include_intermediates) if isinstance(include_intermediates, tuple) else include_intermediates):
        out["include_intermediates"] = True
    return out


def parse_ligand_input(text: Optional[str], *, param_dir: Optional[str] = None) -> List[Dict[str, Any]]:
    """Parse an SDF/.smi path or inline ``SMILES [name]`` entries (comma / newline separated)."""
    raw = str(text or "").strip()
    if not raw:
        return []
    path = Path(raw).expanduser()
    if path.is_file() and path.suffix.lower() in (".sdf", ".sd", ".mol"):
        return compute_ligand_overview(str(path), param_dir=param_dir or None)
    if path.is_file():
        raw = path.read_text(encoding="utf-8", errors="replace")
    items = []  # type: List[Dict[str, Any]]
    for idx, entry in enumerate(e.strip() for e in re.split(r"[,\n;]+", raw)):
        if not entry or entry.startswith("#"):
            continue
        parts = entry.split()
        smiles = parts[0]
        name = parts[1] if len(parts) > 1 else "lig_{0}".format(len(items) + 1)
        items.append({"name": name, "smiles": smiles})
    return compute_ligand_overview(items, param_dir=param_dir or None) if items else []


def _node_ids(network: Optional[Dict[str, Any]]) -> List[str]:
    return [str(n.get("id") or n.get("node_id") or n.get("name")) for n in (network or {}).get("nodes", [])]


def _node_lookup(network: Optional[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    return {str(n.get("id") or n.get("node_id") or n.get("name")): n for n in (network or {}).get("nodes", [])}


def _unique_intermediate_name(network: Dict[str, Any], a: str, b: str, requested: Optional[str]) -> str:
    existing = set(_node_ids(network))
    base = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(requested or "").strip()) or "int_{0}_{1}".format(a, b)
    name, k = base, 2
    while name in existing:
        name = "{0}_{1}".format(base, k)
        k += 1
    return name


def apply_setup_map_action(
    network: Optional[Dict[str, Any]],
    action: str,
    *,
    source: Optional[str] = None,
    target: Optional[str] = None,
    ligands_input: Optional[str] = None,
    param_dir: Optional[str] = None,
    method: str = "mcs",
    int_smiles: Optional[str] = None,
    int_name: Optional[str] = None,
    keep_direct: bool = True,
) -> Tuple[Dict[str, Any], str]:
    """Apply one Mode A map edit and return ``(network, status_message)``.

    ``action`` is ``build`` | ``add`` | ``delete`` | ``close_cycles`` | ``insert``.  Every result carries
    refreshed per-edge similarity scores and ``network_metrics``.
    """
    net = dict(network or EMPTY_NETWORK)
    act = str(action or "").lower()
    try:
        if act == "build":
            ligs = parse_ligand_input(ligands_input, param_dir=param_dir)
            if not ligs:
                return net, "No ligands parsed: provide an .sdf/.smi path or comma-separated SMILES."
            new_net = build_perturbation_network(ligs, method=method or "mcs")
            m = new_net["network_metrics"]
            return new_net, "Map built: {0} ligands, {1} edges, {2} cycles.".format(m["n_nodes"], m["n_edges"], m["n_cycles"])
        if act in ("add", "delete"):
            if not source or not target:
                return net, "Select both a Source and a Target ligand."
            new_net = mutate_network_edge(net, act, source, target)
            edge = next(
                (e for e in new_net.get("edges", []) if {str(e["from"]), str(e["to"])} == {str(source), str(target)}),
                None,
            )
            if act == "add" and edge is not None:
                sim = edge.get("similarity")
                sim_txt = "{0:.2f} ({1} MCS, {2})".format(sim, edge.get("mcs_atoms"), status_pill_parts(edge.get("sim_grade"))[0]) if sim is not None else "unscored"
                return new_net, "Added {0} \u2014 {1}: similarity {2}.".format(source, target, sim_txt)
            return new_net, "Removed {0} \u2014 {1}; {2} edge(s) remain.".format(source, target, len(new_net.get("edges", [])))
        if act == "close_cycles":
            suggestions = suggest_cycle_closure_edges(net, max_suggestions=3)
            if not suggestions:
                return refresh_network_annotations(net), "Every ligand is already in a closed cycle; no edge added."
            new_net = net
            for s in suggestions:
                new_net = mutate_network_edge(new_net, "add", s["from"], s["to"])
            labels = ", ".join(
                "{0}\u2014{1} ({2})".format(s["from"], s["to"], "{0:.2f}".format(s["similarity"]) if s["similarity"] is not None else "\u2014")
                for s in suggestions
            )
            return new_net, "Added {0} cycle-closure edge(s): {1}.".format(len(suggestions), labels)
        if act == "insert":
            if not source or not target:
                return net, "Pick ligand A and ligand B before inserting an intermediate."
            if not int_smiles:
                return net, "Enter or pick an intermediate SMILES first."
            name = _unique_intermediate_name(net, source, target, int_name)
            new_net = insert_intermediate_into_network(
                net,
                name=name,
                smiles=int_smiles,
                source_a=source,
                target_b=target,
                keep_direct_edge=bool(keep_direct),
            )
            m = new_net["network_metrics"]
            return new_net, "Inserted {0} between {1} and {2} ({3}); map now has {4} cycle(s).".format(
                name,
                source,
                target,
                "direct edge kept \u2192 3-cycle closed" if keep_direct else "direct edge replaced",
                m["n_cycles"],
            )
    except ValueError as exc:
        return net, "\u26a0 {0}".format(exc)
    return net, "Unsupported map action: {0}".format(action)


def load_setup_network_from_project(project_path: Optional[str]) -> Dict[str, Any]:
    """Pre-load an existing mapping JSON (``mapping.json`` / ``lomap.json`` / ``qmap.json``) or run tree."""
    if not project_path:
        return dict(EMPTY_NETWORK)
    root = Path(str(project_path))
    if not root.is_dir():
        return dict(EMPTY_NETWORK)

    payload = None
    method_name = "mapping.json"
    for cand in ("mapping.json", "lomap.json", "qmap.json"):
        cp = root / cand
        if cp.is_file():
            try:
                data = json.loads(cp.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    payload = data
                    method_name = str(data.get("method") or cand)
                    break
            except (OSError, ValueError):
                pass

    sdf_smiles = {}  # type: Dict[str, str]
    try:
        from rdkit import Chem

        for sdf_path in sorted(root.glob("*.sdf")):
            try:
                suppl = Chem.SDMolSupplier(str(sdf_path), removeHs=False)
                mol = next((m for m in suppl if m is not None), None)
                if mol is not None:
                    sdf_smiles[sdf_path.stem] = Chem.MolToSmiles(Chem.RemoveHs(mol))
            except Exception:
                pass
    except ImportError:
        pass

    nodes = []  # type: List[Dict[str, Any]]
    edges = []  # type: List[Dict[str, Any]]
    if payload is not None:
        raw_nodes = payload.get("nodes", [])
        if isinstance(raw_nodes, dict):
            raw_nodes = [dict(v or {}, id=k) for k, v in raw_nodes.items()]
        for n in raw_nodes:
            if isinstance(n, str):
                nodes.append({"id": n, "smiles": sdf_smiles.get(n), "formal_charge": 0, "is_intermediate": False})
                continue
            if not isinstance(n, dict):
                continue
            nid = str(n.get("id") or n.get("name") or n.get("node_id"))
            nodes.append(
                {
                    "id": nid,
                    "smiles": n.get("smiles") or sdf_smiles.get(nid),
                    "formal_charge": int(n.get("formal_charge") or 0),
                    "is_intermediate": bool(n.get("is_intermediate")),
                }
            )
        for e in payload.get("edges", []):
            if isinstance(e, dict) and e.get("from") is not None and e.get("to") is not None:
                edges.append(
                    {
                        "from": str(e.get("from")),
                        "to": str(e.get("to")),
                        "weight": e.get("weight"),
                        "similarity": e.get("similarity") if e.get("similarity") is not None else e.get("weight"),
                    }
                )
    else:
        seen_n = sorted(p.stem for p in root.glob("*.sdf"))
        edge_pairs = []  # type: List[Tuple[str, str]]
        for leg in ("1.water", "2.protein"):
            ldir = root / leg
            if ldir.is_dir():
                for ed in sorted(ldir.glob("FEP_*")):
                    parts = ed.name[4:].split("_", 1)
                    if len(parts) == 2 and (parts[0], parts[1]) not in edge_pairs:
                        edge_pairs.append((parts[0], parts[1]))
                        for tok in parts:
                            if tok not in seen_n:
                                seen_n.append(tok)
        nodes = [
            {"id": nid, "smiles": sdf_smiles.get(nid), "formal_charge": 0, "is_intermediate": False}
            for nid in seen_n
        ]
        edges = [{"from": a, "to": b} for a, b in edge_pairs]

    if not nodes and not edges:
        return dict(EMPTY_NETWORK)
    net = {"method": method_name, "nodes": nodes, "edges": edges}
    return refresh_network_annotations(net, depictions=True)


# ---------------------------------------------------------------------------
# Mode A renderers
# ---------------------------------------------------------------------------


def _eyebrow(html: Any, text: str) -> Any:
    return html.Div(className="md3-eyebrow", children=[html.Span(className="md3-eyebrow-rule"), html.Span(text)])


def _extract_control_id(control: Any) -> Optional[str]:
    """Return the underlying Dash input/dropdown/checklist ``id`` wrapped inside a control."""
    cid = getattr(control, "id", None)
    if isinstance(cid, str) and cid:
        return cid
    children = getattr(control, "children", None)
    if isinstance(children, (list, tuple)):
        for ch in children:
            found = _extract_control_id(ch)
            if found:
                return found
    elif children is not None:
        return _extract_control_id(children)
    return None


def _toggle(dcc: Any, component_id: str, on: bool, *, aria_label: str = "") -> Any:
    kw = {"data-a11y-label": aria_label} if aria_label else {}
    return dcc.Checklist(
        id=component_id,
        className="md3-toggle-switch",
        options=[{"label": "", "value": "on"}],
        value=["on"] if on else [],
        **kw,
    )


_SIM_TOGGLE_HINTS = {
    "qlig-hmr": "qlig.setup.hmr",
    "qlig-fast-nonbond": "qlig.setup.fast_nonbond",
    "qlig-compact-outputs": "qlig.setup.compact",
    "qlig-fire-min": "qlig.setup.minimize",
    "qlig-production": "qlig.setup.production",
}


def _setting_row(
    html: Any,
    label: str,
    help_text: str,
    control: Any,
    *,
    wide: bool = False,
    hint_key: Optional[str] = None,
) -> Any:
    cls = "md3-setting-row md3-setting-row--compact" + (" is-wide" if wide else "")
    ctrl_id = _extract_control_id(control)
    lbl_node = (
        html.Label(label, htmlFor=ctrl_id, className="md3-setting-label")
        if ctrl_id
        else html.Span(label, className="md3-setting-label")
    )
    label_node = with_hint(
        lbl_node,
        hint_key,
        text=(None if hint_key else (help_text or label)),
    )
    row_kw = {"data-a11y-label": label} if ctrl_id else {}
    return html.Div(
        className=cls,
        children=[
            html.Div(className="md3-setting-text", children=[label_node]),
            control,
        ],
        **row_kw,
    )


def build_setup_edge_table(network: Optional[Dict[str, Any]], *, html: Any = None) -> Any:
    """Compact edge list (weakest similarity first) shown under the Map Edge Editor."""
    if html is None:
        html = get_dash_modules()["html"]
    edges = list((network or {}).get("edges", []))
    if not edges:
        return html.P("No edges yet \u2014 build a map or add edges.", className="md3-caption")
    edges.sort(key=lambda e: (e.get("similarity") is None, e.get("similarity") if e.get("similarity") is not None else 0.0))
    rows = []
    for e in edges:
        sim = e.get("similarity")
        rows.append(
            html.Tr(
                [
                    html.Td("{0} \u2014 {1}".format(e["from"], e["to"])),
                    html.Td("{0:.2f}".format(sim) if sim is not None else "\u2014"),
                    html.Td(str(e.get("mcs_atoms")) if e.get("mcs_atoms") is not None else "\u2014"),
                    html.Td("\u2713" if e.get("same_charge", True) else "\u0394q"),
                    html.Td(status_pill(e.get("sim_grade", "UNSCORED"), html=html)),
                ]
            )
        )
    return html.Table(
        className="md3-compact-table",
        style={"width": "100%", "borderCollapse": "collapse", "fontSize": "0.82rem"},
        children=[
            html.Thead(html.Tr([html.Th("Edge"), html.Th("Sim"), html.Th("MCS"), html.Th("Charge"), html.Th("Grade")])),
            html.Tbody(rows),
        ],
    )


def build_intermediate_cards(candidates: Sequence[Dict[str, Any]], *, html: Any = None) -> List[Any]:
    """Render 2D SVG candidate cards (``.md3-intermediate-card``) with leg similarities."""
    if html is None:
        html = get_dash_modules()["html"]
    cards = []
    for idx, cand in enumerate(candidates):
        img = (
            html.Img(src=cand["depiction_uri"], alt=cand.get("smiles", ""), style={"width": "100%", "height": "120px", "objectFit": "contain"})
            if cand.get("depiction_uri")
            else html.Code(cand.get("smiles", ""))
        )
        gain = cand.get("sim_gain")
        harmonic = cand.get("harmonic_score")
        chiral_ok = cand.get("chiral_preserved", True)
        harmonic_txt = " \u00b7 harmonic {0:.2f}".format(float(harmonic)) if harmonic is not None else ""
        chiral_txt = "Stereo preserved" if chiral_ok else "Stereo check"
        cards.append(
            html.Div(
                className="md3-intermediate-card",
                children=[
                    img,
                    html.Div(cand.get("name", "int_{0}".format(idx + 1)), className="md3-setting-label"),
                    html.Div(
                        "sim(A, Int) {0:.2f} \u00b7 sim(Int, B) {1:.2f}{2}".format(
                            cand.get("sim_to_a") or 0.0,
                            cand.get("sim_to_b") or 0.0,
                            harmonic_txt,
                        ),
                        className="md3-caption",
                    ),
                    html.Div(
                        "direct {0:.2f} \u2192 weakest leg {1:.2f} ({2}{3:.2f}) \u00b7 {4}".format(
                            cand.get("direct_sim") or 0.0,
                            cand.get("min_leg_sim") or 0.0,
                            "+" if (gain or 0.0) >= 0 else "\u2212",
                            abs(gain or 0.0),
                            chiral_txt,
                        ),
                        className="md3-caption",
                    ),
                    html.Div(cand.get("rationale", ""), className="md3-setting-help"),
                    html.Button(
                        "Use Intermediate",
                        id={"type": "qlig-int-use", "index": idx},
                        n_clicks=0,
                        className="md3-btn-secondary",
                    ),
                ],
            )
        )
    return cards


def render_custom_intermediate_preview(result: Dict[str, Any], *, html: Any = None) -> Any:
    """Live 2D preview / validation feedback for the custom SMILES input."""
    if html is None:
        html = get_dash_modules()["html"]
    if not result.get("smiles"):
        return html.P("Type a SMILES to preview it and score both legs.", className="md3-caption")
    if not result.get("valid"):
        return html.P(
            [html.Span("\u2715 Bad", className="md3-status-pill is-bad"), " " + str(result.get("error") or "Invalid SMILES")],
            className="md3-caption",
            role="alert",
        )
    children = []
    if result.get("depiction_uri"):
        children.append(html.Img(src=result["depiction_uri"], style={"height": "120px", "objectFit": "contain"}))
    lines = [html.Div("\u2713 " + result.get("canonical_smiles", ""), className="md3-setting-label")]
    if result.get("sim_to_a") is not None:
        lines.append(
            html.Div(
                "sim(A, Int) {0:.2f} \u00b7 sim(Int, B) {1:.2f} \u00b7 direct {2:.2f}".format(
                    result["sim_to_a"], result["sim_to_b"], result.get("direct_sim") or 0.0
                ),
                className="md3-caption",
            )
        )
    children.append(html.Div(lines))
    return html.Div(className="md3-intermediate-card md3-intermediate-preview is-selected", children=children)


def _parse_sphere_center(raw: Optional[str]) -> Optional[List[float]]:
    coords = parse_sphere_center(raw)
    return [float(c) for c in coords] if coords is not None else None


def build_ligand_overview_table(
    network: Optional[Dict[str, Any]],
    *,
    status_message: str = "",
    html: Any = None,
) -> Any:
    """Render compact Ligand Overview table (charges, .lib/.prm status, SMILES)."""
    if html is None:
        html = get_dash_modules()["html"]
    nodes = list((network or {}).get("nodes", []))
    nodes_children = []  # type: List[Any]
    if status_message:
        cls = "md3-caption is-warning" if status_message.startswith("\u26a0") else "md3-caption"
        nodes_children.append(html.P(status_message, className=cls, style={"margin": "4px 0 8px"}))
    if not nodes:
        if not status_message:
            nodes_children.append(
                html.P(
                    "Load ligands (.sdf, .smi, or SMILES) to build and score the map.",
                    className="md3-caption",
                    style={"margin": "6px 0"},
                )
            )
        return html.Div(nodes_children)
    rows = []
    for n in nodes[:30]:
        nid = str(n.get("id") or n.get("name") or "")
        q = int(n.get("formal_charge") or 0)
        q_txt = "{0:+d}".format(q) if q != 0 else "0"
        n_at = str(n.get("n_atoms")) if n.get("n_atoms") is not None else "\u2014"
        if n.get("param_ready") or (n.get("has_lib") and n.get("has_prm")):
            p_cell = html.Span("\u2713 Ready", className="md3-status-pill is-good")
        elif n.get("has_lib") or n.get("has_prm"):
            p_cell = html.Span("\u25b2 Partial", className="md3-status-pill is-fair")
        else:
            p_cell = html.Span("Pending", className="md3-caption")
        smi = str(n.get("smiles") or "\u2014")
        if len(smi) > 36:
            smi = smi[:33] + "\u2026"
        rows.append(
            html.Tr(
                [
                    html.Td(nid),
                    html.Td(q_txt, className="md3-num"),
                    html.Td(n_at, className="md3-num"),
                    html.Td(p_cell),
                    html.Td(html.Code(smi)),
                ]
            )
        )
    table = html.Table(
        className="md3-compact-table",
        style={"width": "100%", "borderCollapse": "collapse", "fontSize": "0.82rem", "marginTop": "6px"},
        children=[
            html.Thead(html.Tr([html.Th("Ligand"), html.Th("Charge"), html.Th("Atoms"), html.Th(".lib/.prm"), html.Th("SMILES")])),
            html.Tbody(rows),
        ],
    )
    nodes_children.append(html.Div(style={"maxHeight": "180px", "overflowY": "auto"}, children=[table]))
    return html.Div(nodes_children)


def _render_setup_3d_viewer(
    *,
    receptor: Optional[str] = None,
    sphere_radius: Optional[float] = 25.0,
    sphere_center: Optional[str] = None,
    reset_clicks: Optional[int] = 0,
    theme: str = "light",
    asrun: bool = False,
    html: Any = None,
) -> Any:
    """Return 160 px placeholder until receptor PDB is loaded; else 3D viewer or 1-line WebGL fallback."""
    if html is None:
        html = get_dash_modules()["html"]
    rec_clean = str(receptor or "").strip()
    if not rec_clean:
        if asrun:
            return [html.P("Receptor PDB: unknown (no 3D scene recorded)", className="md3-caption")]
        return [
            build_viewer_placeholder(
                "Load a protein to preview the sphere",
                comp_id="qlig-setup-3d-placeholder",
            )
        ]
    dash_molstar = get_dash_modules().get("dash_molstar")
    if dash_molstar is None or not hasattr(dash_molstar, "MolstarViewer"):
        rad_txt = "{0:.1f} \u00c5".format(float(sphere_radius) if sphere_radius else 25.0)
        if asrun:
            return [
                html.P(
                    "3D scene: {0} \u00b7 Sphere {1} (3D viewer requires WebGL)".format(
                        Path(rec_clean).name or rec_clean,
                        rad_txt,
                    ),
                    id="qlig-asrun-3d-line",
                    className="md3-caption",
                )
            ]
        return [
            html.Div(
                className="md3-viewer-placeholder",
                id="qlig-setup-3d",
                children=[
                    html.Span("3D view needs WebGL", className="md3-setting-label"),
                    html.Span(
                        "Receptor: {0} \u00b7 Sphere {1}".format(
                            Path(rec_clean).name or rec_clean,
                            rad_txt,
                        ),
                        className="md3-caption",
                    ),
                ],
            )
        ]
    try:
        parsed_center = _parse_sphere_center(sphere_center)
    except ValueError:
        parsed_center = None
    spec = build_mol_viewer_spec(
        theme=theme or "light",
        receptor_path=rec_clean,
        sphere_center=parsed_center,
        sphere_radius=float(sphere_radius) if sphere_radius else 25.0,
    )
    if reset_clicks:
        spec = reset_mol_viewer_spec(spec, reset_clicks)
    return [build_mol_viewer_component(spec, theme=theme or "light", component_id="qlig-setup-3d", height="240px")]


def _build_review_postwrite_children(
    *,
    html: Any,
    files_written: Optional[Sequence[str]] = None,
    submit_commands: Optional[Sequence[str]] = None,
    bundle_dir: str = "./qfep_run",
) -> List[Any]:
    out = []  # type: List[Any]
    if files_written:
        out.append(
            html.Div(
                className="md3-review-files",
                children=[html.Code(str(f)) for f in files_written],
            )
        )
    cmds = list(submit_commands or manual_submit_commands(bundle_dir or "./qfep_run"))
    out.append(
        html.Details(
            className="md3-folded-group",
            children=[
                html.Summary("Submit commands", className="md3-folded-summary"),
                html.Div(
                    style={"position": "relative", "marginTop": "6px"},
                    children=[
                        html.Pre(
                            "\n".join(str(c) for c in cmds),
                            id="qlig-submit-cmds-pre",
                            className="md3-copy-block",
                        ),
                    ],
                ),
            ],
        )
    )
    return out


def compute_qlig_setup_summary(
    network: Optional[Dict[str, Any]],
    *,
    receptor: Optional[str] = None,
    sphere_radius: Optional[float] = 25.0,
    ff: Optional[str] = QLIGFEP_FORCE_FIELD,
    protocol: Optional[str] = "eq",
    replicates: Optional[int] = 5,
    windows: Optional[int] = 11,
    temperature: Optional[float] = 300.0,
    sampling: Optional[str] = "sigmoidal",
    timestep: Optional[str] = "auto",
    hmr: Any = (),
    fast_nonbond: Any = ("on",),
    compact: Any = ("on",),
    fire: Any = (),
    production: Any = (),
    thermostat: Optional[str] = None,
    tau_t: Optional[float] = None,
    water_radius: Optional[float] = None,
    parallel_chains: Any = (),
    lambda_file: Optional[str] = None,
    hrex: Any = (),
    softcore_method: Optional[str] = None,
    include_intermediates: Any = (),
    scratch_dir: Optional[str] = None,
    cluster: Optional[str] = "ILF",
    output_dir: Optional[str] = None,
    project_dir: Optional[str] = None,
    hmr_qatoms: Any = None,
) -> Dict[str, Any]:
    """Build unified step summaries, Review & Write rows, issues, and live CLI preview."""
    net = network or dict(EMPTY_NETWORK)
    m = net.get("network_metrics") or {}
    n_nodes = int(m.get("n_nodes") if m.get("n_nodes") is not None else len(net.get("nodes", [])))
    n_edges = int(m.get("n_edges") if m.get("n_edges") is not None else len(net.get("edges", [])))
    n_cycles = int(m.get("n_cycles") or 0)
    n_comp = int(m.get("n_components") or (1 if n_nodes else 0))

    rec_clean = str(receptor or "").strip()
    rec_lbl = Path(rec_clean).name if rec_clean else "No protein loaded"
    if n_nodes and rec_clean:
        step1_sum = "{0} ligands \u00b7 {1}".format(n_nodes, rec_lbl)
    elif n_nodes:
        step1_sum = "{0} ligands".format(n_nodes)
    elif rec_clean:
        step1_sum = rec_lbl
    else:
        step1_sum = ""

    if n_edges:
        step2_sum = "{0} ligands \u00b7 {1} edges \u00b7 {2} cycles".format(n_nodes, n_edges, n_cycles)
    elif n_nodes:
        step2_sum = "{0} ligands".format(n_nodes)
    else:
        step2_sum = ""

    ff_clean = str(ff or QLIGFEP_FORCE_FIELD)
    proto_clean = str(protocol or "eq").lower()
    proto_lbl = "NEQ Switching" if proto_clean == "neq" else "Equilibrium"
    rep_i = int(replicates or 5)
    win_i = int(windows or 11)
    try:
        temp_f = float(temperature if temperature not in (None, "") else 300.0)
    except (TypeError, ValueError):
        temp_f = 300.0
    temp_str = "{0:g} K".format(temp_f)

    md_cfg = resolve_md_settings(
        hmr=hmr,
        fast_nonbond=fast_nonbond,
        compact=compact,
        fire=fire,
        production=production,
        timestep_override=timestep,
        thermostat=thermostat,
        tau_t=tau_t,
        water_radius=water_radius,
        parallel_chains=parallel_chains,
        lambda_file=lambda_file,
        hrex=hrex,
        softcore_method=softcore_method,
        include_intermediates=include_intermediates,
        hmr_qatoms=hmr_qatoms,
    )
    hmr_lbl = "HMR {0}".format(md_cfg["timestep"]) if float(md_cfg.get("hmr_mass") or 0.0) > 0 else md_cfg["timestep"]
    step3_sum = "{0} \u00b7 {1} \u00b7 {2}\u00d7{3} \u03bb \u00b7 {4}".format(
        ff_clean, proto_lbl, rep_i, win_i, temp_str
    )

    cluster_clean = str(cluster or "ILF")
    resolved_out = str(output_dir or "").strip() or str(project_dir or "").strip()
    out_lbl = Path(resolved_out).name if resolved_out else "./qfep_run"
    step4_sum = "{0} \u00b7 {1}".format(cluster_clean, out_lbl)

    issues = []  # type: List[Dict[str, str]]
    if n_nodes == 0:
        issues.append({"message": "Load ligands in Step 1", "target_id": "qlig-step-inputs"})
    if n_edges == 0:
        issues.append({"message": "Build or add edges in Step 2", "target_id": "qlig-step-map"})
    elif n_comp > 1:
        issues.append({"message": "{0} disconnected map components".format(n_comp), "target_id": "qlig-step-map"})
    if not resolved_out:
        issues.append({"message": "Set output directory or open workspace", "target_id": "qlig-step-cluster"})
    if md_cfg["timestep"] == "4fs" and not md_cfg.get("hmr_qatoms"):
        issues.append({"message": "4 fs timestep requires HMR on Q-atoms (--hmr-qatoms)", "target_id": "qlig-hmr-qatoms"})

    try:
        plan_net = net if n_edges > 0 else {"nodes": [{"name": "lig1"}, {"name": "lig2"}], "edges": [{"from": "<lig1>", "to": "<lig2>"}]}
        plan = build_qligfep_setup_plan(
            resolved_out or "./qfep_run",
            plan_net,
            force_field=ff_clean,
            protocol=proto_clean,
            cluster=cluster_clean,
            replicates=rep_i,
            windows=win_i,
            sampling=str(sampling or "sigmoidal"),
            sphere_radius=float(sphere_radius) if sphere_radius else 25.0,
            scratch_dir=(scratch_dir or "").strip() or None,
            temperature=temp_f,
            **md_cfg,
        )
        cmds = list(plan.get("cli_commands") or [])
        if n_edges > 0:
            cli_cmd = "\n".join(cmds)
        else:
            cli_cmd = "# Add edges in Step 2 to generate per-edge commands:\n" + (cmds[0] if cmds else "")
    except ValueError as exc:
        cli_cmd = "# {0}".format(exc)

    out_display = (
        (Path(resolved_out).name or resolved_out)
        if resolved_out and len(resolved_out) > 26
        else (resolved_out or "Workspace root required")
    )

    return {
        "step1_summary": step1_sum,
        "step2_summary": step2_sum,
        "step3_summary": step3_sum,
        "step4_summary": step4_sum,
        "step1_done": n_nodes > 0 and bool(rec_clean),
        "step2_done": n_edges > 0 and n_comp <= 1,
        "step3_done": False,
        "step4_done": bool(resolved_out),
        "subtitle": "QligFEP \u00b7 {0}".format(proto_lbl),
        "summary_rows": [
            ("Ligands", str(n_nodes)),
            ("Edges \u00b7 Cycles", "{0} edges \u00b7 {1} cycles".format(n_edges, n_cycles)),
            ("Force field", "{0} \u00b7 {1}".format(ff_clean, hmr_lbl)),
            ("Sampling", "{0} \u00b7 {1}\u00d7{2} \u03bb".format(sampling or "sigmoidal", rep_i, win_i)),
            ("Cluster", cluster_clean),
            ("Output", out_display),
        ],
        "issues": issues,
        "cli_command": cli_cmd,
        "bundle_dir": resolved_out or "./qfep_run",
    }


def _selection_pair(sel_state: Optional[Dict[str, Any]], edge_from: Optional[str], edge_to: Optional[str]) -> Tuple[Optional[str], Optional[str]]:
    state = sel_state or {}
    edge = state.get("edge")
    if isinstance(edge, dict) and edge.get("from") and edge.get("to"):
        return str(edge["from"]), str(edge["to"])
    nodes = list(state.get("nodes") or [])
    if len(nodes) >= 2 and nodes[0] != nodes[1]:
        return str(nodes[0]), str(nodes[1])
    if edge_from and edge_to and edge_from != edge_to:
        return str(edge_from), str(edge_to)
    return None, None


def _prov_scalar(prov: Optional[Mapping[str, Any]], key: str, default: Any) -> Any:
    entry = (prov or {}).get(key)
    if not isinstance(entry, Mapping):
        return default
    if entry.get("mixed") or entry.get("source") == "unknown" or entry.get("value") in (None, ""):
        return default
    return entry.get("value")


def _render_mode_a_asrun(
    *,
    theme: str,
    html: Any,
    dcc: Any,
    project_dir: str,
    provenance: Mapping[str, Any],
    results_payload: Mapping[str, Any],
    node_positions: Optional[Mapping[str, Any]] = None,
    selected_edge: Optional[str] = None,
) -> Any:
    """Build QligFEP As-run read-only Setup from provenance & shared perturbation map (§2.1–2.3)."""
    fields = provenance.get("fields") or {}
    meta = provenance.get("_meta") or {}
    net = load_setup_network_from_project(project_dir)
    if not net.get("nodes") and results_payload.get("nodes"):
        net = dict(results_payload)

    n_lig = len(net.get("nodes") or [])
    n_edg = len(net.get("edges") or [])
    rec_val = (fields.get("receptor_pdb") or {}).get("value") or ""
    step1_sum = "{0} ligands{1}".format(n_lig, " \u00b7 " + Path(str(rec_val)).name if rec_val else "") if n_lig else ""
    step2_sum = "{0} ligands \u00b7 {1} edges".format(n_lig, n_edg) if n_edg else ""

    proto_v = (fields.get("protocol") or {}).get("value")
    rep_v = (fields.get("replicates") or {}).get("value")
    win_v = (fields.get("windows") or {}).get("value")
    temp_v = (fields.get("temperature") or {}).get("value")
    sim_parts = [str(x) for x in (proto_v, "{0} reps".format(rep_v) if rep_v is not None else None, "{0} \u03bb".format(win_v) if win_v is not None else None, "{0} K".format(temp_v) if temp_v is not None else None) if x]
    step3_sum = " \u00b7 ".join(sim_parts)

    cl_v = (fields.get("cluster") or {}).get("value")
    step4_sum = " \u00b7 ".join([str(x) for x in (cl_v, Path(project_dir).name if project_dir else None) if x])

    header_bar = build_asrun_header(
        "qlig",
        setup_date=meta.get("setup_date"),
        duplicate_btn_id="qlig-duplicate-new-btn",
        extend_btn_id="qlig-asrun-extend-btn",
    )

    step_inputs = build_setup_step(
        "qlig-step-inputs",
        1,
        "Ligands and protein",
        step1_sum,
        [
            html.Div(
                className="md3-sim-grid",
                children=[
                    build_provenance_row("Ligands", fields.get("n_ligands"), hint_key="qlig.setup.ligands"),
                    build_provenance_row("Ligand files", fields.get("ligand_files"), hint_key="qlig.setup.ligands"),
                    build_provenance_row("Mapping", fields.get("mapping_file"), hint_key="qlig.setup.mapping"),
                    build_provenance_row("Receptor PDB", fields.get("receptor_pdb"), hint_key="qlig.setup.receptor"),
                    build_provenance_row("Water PDB", fields.get("water_pdb"), hint_key="qlig.setup.receptor"),
                    build_provenance_row("Sphere Radius", fields.get("sphere_radius"), unit="\u00c5", hint_key="qlig.setup.radius"),
                    build_provenance_row("Cysbonds", fields.get("cysbonds"), hint_key="qlig.setup.cysbonds"),
                    build_provenance_row("Water threshold", fields.get("wath"), hint_key="qlig.setup.wath"),
                ],
            ),
            html.Div(
                style={"marginTop": "8px"},
                children=_render_setup_3d_viewer(
                    receptor=(fields.get("receptor_pdb") or {}).get("value"),
                    sphere_radius=(fields.get("sphere_radius") or {}).get("value") or 25.0,
                    theme=theme,
                    asrun=True,
                    html=html,
                ),
            ),
            html.Div(
                style={"marginTop": "8px"},
                children=[build_ligand_overview_table(net, html=html)],
            ),
        ],
        open_=True,
        completed=n_lig > 0,
        summary_id="qlig-step-inputs-summary",
        hint_key="qlig.setup.step_inputs",
    )

    overlay_toggle = with_hint(
        html.Div(
            style={"display": "inline-flex", "alignItems": "center", "gap": "6px"},
            children=[
                build_toggle_switch("qlig-setup-results-overlay", value=False),
                html.Span("Results overlay", className="md3-caption"),
            ],
        ),
        "qlig.map.overlay",
    )
    asrun_toolbar = html.Div(
        className="md3-graph-toolbar",
        style={"display": "flex", "alignItems": "center", "gap": "8px", "flexWrap": "wrap", "marginBottom": "8px"},
        children=[
            overlay_toggle,
            dcc.Dropdown(
                id="qlig-asrun-layout-select",
                options=[{"label": l, "value": v} for v, l in [("cose", "CoSE"), ("grid", "Grid"), ("circle", "Circle"), ("breadthfirst", "Hierarchy")]],
                value="cose",
                clearable=False,
                searchable=False,
                placeholder="Map layout",
                className="md3-layout-select",
                style={"width": "135px"},
            ),
            with_hint(
                html.Button(
                    "\u21ba Reset",
                    id="qlig-asrun-reset-view-btn",
                    n_clicks=0,
                    type="button",
                    className="md3-reset-btn",
                    **{"aria-label": "Reset perturbation map view"},
                ),
                "qlig.map.reset",
            ),
            html.Div(
                id="qlig-asrun-metrics-badge",
                className="md3-network-metrics",
                style={"display": "flex", "gap": "6px", "flexWrap": "wrap", "marginLeft": "auto"},
                children=render_network_metric_chips(net.get("network_metrics"), html=html),
            ),
        ],
    )
    map_payload = dict(results_payload) if results_payload.get("edges") else net
    asrun_graph = build_perturbation_graph_component(
        map_payload,
        theme=theme,
        component_id="qlig-asrun-graph",
        mode="setup",
        layout_name="cose",
        height="460px",
        selected_edge=selected_edge,
        show_title=False,
        node_positions=node_positions,
    )
    step_map = build_setup_step(
        "qlig-step-map",
        2,
        "Perturbation map",
        step2_sum,
        [
            asrun_toolbar,
            html.Div(id="qlig-asrun-graph-container", children=[asrun_graph]),
            build_folded_group(
                "Edge list",
                [html.Div(id="qlig-asrun-edge-table", children=[build_setup_edge_table(net, html=html)])],
                open_=False,
                group_id="qlig-asrun-edge-list-fold",
            ),
        ],
        open_=True,
        completed=n_edg > 0,
        summary_id="qlig-step-map-summary",
        hint_key="qlig.setup.step_map",
    )

    step_sim = build_setup_step(
        "qlig-step-sim",
        3,
        "Simulation",
        step3_sum,
        [
            html.Div(
                className="md3-sim-grid",
                children=[
                    build_provenance_row("Force Field", fields.get("force_field"), hint_key="qlig.setup.forcefield"),
                    build_provenance_row("Protocol", fields.get("protocol"), hint_key="qlig.setup.protocol"),
                    build_provenance_row("Replicates", fields.get("replicates"), hint_key="qlig.setup.replicates"),
                    build_provenance_row("\u03bb-windows", fields.get("windows"), hint_key="qlig.setup.windows"),
                    build_provenance_row("Temperature", fields.get("temperature"), unit="K", hint_key="qlig.setup.temperature"),
                    build_provenance_row("Timestep", fields.get("timestep"), hint_key="qlig.setup.timestep"),
                    build_provenance_row("\u03bb sampling", fields.get("sampling"), hint_key="qlig.setup.sampling"),
                    build_provenance_row("Start \u03bb", fields.get("start"), hint_key="qlig.setup.start"),
                    build_provenance_row("HMR mass", fields.get("hmr_mass"), unit="amu", hint_key="qlig.setup.hmr"),
                    build_provenance_row("Fast Nonbonded", fields.get("fast_nonbond"), hint_key="qlig.setup.fast_nonbond"),
                    build_provenance_row("Compact Outputs", fields.get("compact_outputs"), hint_key="qlig.setup.compact"),
                    build_provenance_row("Scratch dir", fields.get("scratch_dir"), hint_key="qlig.setup.scratch"),
                ],
            )
        ],
        open_=True,
        summary_id="qlig-step-sim-summary",
        hint_key="qlig.setup.step_sim",
    )

    slurm_info = meta.get("slurm") or {}
    part_entry = {"value": slurm_info.get("partition"), "source": "inferred" if slurm_info.get("partition") else "unknown", "origin": "run script"}
    out_entry = {"value": project_dir, "source": "recorded" if (fields.get("cluster") or {}).get("source") == "recorded" else "inferred", "origin": "workspace"}
    step_cluster = build_setup_step(
        "qlig-step-cluster",
        4,
        "Cluster & output",
        step4_sum,
        [
            html.Div(
                className="md3-sim-grid",
                children=[
                    build_provenance_row("Cluster profile", fields.get("cluster"), hint_key="qlig.setup.cluster"),
                    build_provenance_row("Slurm partition", part_entry, hint_key="qlig.setup.cluster"),
                    build_provenance_row("Output directory", out_entry, hint_key="qlig.setup.out_dir"),
                ],
            )
        ],
        open_=True,
        summary_id="qlig-step-cluster-summary",
        hint_key="qlig.setup.step_cluster",
    )

    ff_disp = (fields.get("force_field") or {}).get("value") or "Unknown"
    proto_disp = str(proto_v or "Unknown").upper()
    summary_rows = [
        ("Ligands", str(n_lig)),
        ("Edges", str(n_edg)),
        ("Protocol", proto_disp),
        ("Force field", str(ff_disp)),
        ("Sampling", step3_sum or "Unknown"),
        ("Cluster", str(cl_v or "Unknown")),
    ]
    cli_cmds = list(meta.get("cli_commands") or [])
    run_card = build_run_record_card(
        "qlig",
        subtitle="QligFEP \u00b7 {0}".format("NEQ" if proto_v == "neq" else ("EQ" if proto_v == "eq" else "As run")),
        summary_rows=summary_rows,
        cli_command="\n".join(cli_cmds),
        cli_reconstructed=bool(meta.get("cli_reconstructed")),
        files_present=list(meta.get("files_present") or []),
        qfep_version=meta.get("qfep_version"),
        setup_date=meta.get("setup_date"),
    )

    return html.Div(
        id="qlig-mode-a-panel",
        className="md3-asrun-setup",
        children=[
            header_bar,
            build_setup_shell(
                [step_inputs, step_map, step_sim, step_cluster],
                run_card,
                shell_id="qlig-setup-shell",
            ),
        ],
    )


def _project_files_mtime(project_dir: Optional[str]) -> float:
    """Return max modification timestamp of core project metadata files (0.0 if absent)."""
    if not project_dir:
        return 0.0
    root = Path(str(project_dir))
    if not root.is_dir():
        return 0.0
    best = 0.0
    for name in ("mapping.json", "qfep_project.json", "run_manifest.json"):
        p = root / name
        try:
            if p.exists():
                best = max(best, float(p.stat().st_mtime))
        except OSError:
            pass
    try:
        for p in root.glob("setup_extend_*.sh"):
            best = max(best, float(p.stat().st_mtime))
    except OSError:
        pass
    return best


_EXTEND_STATE_LABELS = {
    "done": ("Done", "is-good", "Locked (already simulated)"),
    "failed_partial": ("Partial", "is-bad", "Locked (partial/failed replicates; use Resubmit)"),
    "setup_not_run": ("Set up, not run", "is-missing", "Input files exist; include in submit script"),
    "missing": ("Missing", "is-fair", "In mapping.json without leg folders; will set up & submit"),
    "new": ("New", "is-good", "Added in this session; will set up & submit"),
}


def _annotate_extend_network(
    project_dir: str,
    network: Mapping[str, Any],
    *,
    session_new_edges: Sequence[Any] = (),
    new_ligands: Sequence[Any] = (),
) -> Tuple[Dict[str, Any], Dict[str, Dict[str, Any]]]:
    """Annotate ``network['edges']`` with ``extend_state`` and return ``(annotated_net, state_map)``."""
    net = dict(network or EMPTY_NETWORK)
    edges = [dict(e) for e in (net.get("edges") or [])]
    states = classify_qligfep_edge_states(
        project_dir,
        edges,
        session_new_edges=session_new_edges,
    )
    annotated_edges = []  # type: List[Dict[str, Any]]
    for edge in edges:
        eid = edge.get("edge_id") or "FEP_{0}_{1}".format(edge.get("from"), edge.get("to"))
        st = states.get(eid, {})
        edge["edge_id"] = eid
        edge["extend_state"] = st.get("state", "missing")
        annotated_edges.append(edge)

    new_lig_names = {
        str(l.get("name") or l.get("node_id") or l) if isinstance(l, Mapping) else str(l)
        for l in (new_ligands or ())
    }
    nodes = []  # type: List[Dict[str, Any]]
    for n in net.get("nodes") or []:
        nd = dict(n)
        nid = str(nd.get("node_id") or nd.get("name") or nd.get("id") or "")
        if nid in new_lig_names and nd.get("param_ready") is None:
            nd["param_ready"] = False
        nodes.append(nd)

    annotated_net = {
        **net,
        "nodes": nodes,
        "edges": annotated_edges,
        "session_new_edges": list(session_new_edges or ()),
        "new_ligands": list(new_ligands or ()),
    }
    return annotated_net, states


def _build_extend_plan_data(
    project_dir: str,
    network: Mapping[str, Any],
    states: Mapping[str, Mapping[str, Any]],
    prov: Mapping[str, Any],
    *,
    default_cluster: str = "ILF",
) -> Dict[str, Any]:
    """Compute setup_edges, submit_only_edges, CLI commands, and confirmation gate flags."""
    fields = dict((prov or {}).get("fields") or {})
    meta = dict((prov or {}).get("_meta") or {})
    setup_edges = []  # type: List[Dict[str, Any]]
    submit_only_edges = []  # type: List[Dict[str, Any]]
    for edge in network.get("edges") or []:
        eid = edge.get("edge_id") or "FEP_{0}_{1}".format(edge.get("from"), edge.get("to"))
        st = str((states.get(eid) or {}).get("state") or edge.get("extend_state") or "missing")
        if st in ("new", "missing"):
            setup_edges.append(edge)
        elif st == "setup_not_run":
            submit_only_edges.append(edge)

    core_keys = ("force_field", "protocol", "replicates", "windows", "timestep", "cluster", "sphere_radius")
    uncertain_params = [
        k for k in core_keys if (fields.get(k) or {}).get("source", "unknown") in ("inferred", "unknown")
    ]
    ff = str((fields.get("force_field") or {}).get("value") or QLIGFEP_FORCE_FIELD)
    if ff not in QLIGFEP_FORCE_FIELDS:
        ff = QLIGFEP_FORCE_FIELD
    proto = str((fields.get("protocol") or {}).get("value") or "eq").lower()
    if proto not in ("eq", "neq"):
        proto = "eq"
    try:
        reps = int((fields.get("replicates") or {}).get("value") or 5)
    except (TypeError, ValueError):
        reps = 5
    try:
        wins = int((fields.get("windows") or {}).get("value") or 11)
    except (TypeError, ValueError):
        wins = 11
    ts = str((fields.get("timestep") or {}).get("value") or "2fs")
    if ts not in ("1fs", "2fs", "3fs", "4fs"):
        ts = "2fs"
    samp = str((fields.get("sampling") or {}).get("value") or "sigmoidal")
    start = str((fields.get("start") or {}).get("value") or "1")
    cl = str((fields.get("cluster") or {}).get("value") or default_cluster)
    if cl not in CLUSTER_DICT and cl not in ("LOCAL", "LOCALP"):
        cl = default_cluster
    try:
        rad = float((fields.get("sphere_radius") or {}).get("value") or 25.0)
    except (TypeError, ValueError):
        rad = 25.0
    hmr_raw = (fields.get("hmr_mass") or {}).get("value")
    try:
        hmr_mass = float(hmr_raw) if hmr_raw is not None else (2.5 if ts == "3fs" else (3.024 if ts == "4fs" else 0.0))
    except (TypeError, ValueError):
        hmr_mass = 2.5 if ts == "3fs" else (3.024 if ts == "4fs" else 0.0)
    hmr_q_raw = (fields.get("hmr_qatoms") or {}).get("value")
    hmr_qatoms = bool(hmr_q_raw) if hmr_q_raw is not None else (ts == "4fs")
    fast_nb = (fields.get("fast_nonbond") or {}).get("value")
    if fast_nb is None:
        fast_nb = True
    compact = (fields.get("compact_outputs") or {}).get("value")
    scratch = (fields.get("scratch_dir") or {}).get("value")
    minimize = bool((fields.get("minimize") or {}).get("value") or False)
    production = bool((fields.get("production") or {}).get("value") or False)

    setup_params = {
        "force_field": ff,
        "protocol": proto,
        "cluster": cl,
        "replicates": reps,
        "windows": wins,
        "sampling": samp,
        "start": start,
        "timestep": ts,
        "sphere_radius": rad,
        "hmr_mass": hmr_mass,
        "hmr_qatoms": hmr_qatoms,
        "fast_nonbond": None if fast_nb is None else bool(fast_nb),
        "compact_outputs": compact,
        "scratch_dir": scratch,
        "minimize": minimize,
        "production": production,
    }
    # Carry the original run's temperature and method controls into the extension commands.
    for prov_key in ("temperature", "softcore_method", "charge_method"):
        prov_val = (fields.get(prov_key) or {}).get("value")
        if prov_val not in (None, ""):
            setup_params[prov_key] = prov_val
    plan = build_qligfep_setup_plan(
        project_dir or ".",
        {"nodes": network.get("nodes") or [], "edges": setup_edges},
        **{k: v for k, v in setup_params.items() if v is not None},
    )
    involved_nodes = {str(e.get("from")) for e in setup_edges} | {str(e.get("to")) for e in setup_edges}
    unparam_ligands = [
        str(n.get("node_id") or n.get("name") or "")
        for n in (network.get("nodes") or [])
        if (n.get("param_ready") is False or n.get("is_intermediate"))
        and (str(n.get("node_id") or n.get("name") or "") in involved_nodes or n in (network.get("new_ligands") or []))
    ]
    needs_confirm = bool(uncertain_params or unparam_ligands)
    return {
        "setup_edges": setup_edges,
        "submit_only_edges": submit_only_edges,
        "setup_params": setup_params,
        "cli_commands": list(plan.get("cli_commands") or []),
        "uncertain_params": uncertain_params,
        "unparam_ligands": unparam_ligands,
        "needs_confirm": needs_confirm,
        "meta": meta,
    }


def _render_extend_suggestions_list(
    suggestions: Sequence[Mapping[str, Any]],
    *,
    html: Any,
    focus_edge: Optional[str] = None,
) -> List[Any]:
    if not suggestions:
        return [html.P("No additional cycle-closure or bridge edges suggested.", className="md3-caption")]
    cards = []  # type: List[Any]
    for idx, sug in enumerate(suggestions):
        src, dst = sug.get("from", ""), sug.get("to", "")
        sim = sug.get("similarity")
        sim_txt = "{0:.2f} ({1} MCS)".format(sim, sug.get("mcs_atoms")) if sim is not None else "unscored"
        focus_badge = (
            html.Span("Focus closure", className="md3-status-pill is-good", style={"marginLeft": "6px"})
            if sug.get("closes_focus")
            else None
        )
        cards.append(
            html.Div(
                className="md3-intermediate-card",
                style={"display": "flex", "justifyContent": "space-between", "alignItems": "center", "gap": "8px", "padding": "8px 10px"},
                children=[
                    html.Div(
                        children=[
                            html.Div(
                                children=[
                                    html.Strong("{0} \u2014 {1}".format(src, dst)),
                                    html.Span(" \u00b7 sim {0}".format(sim_txt), className="md3-caption"),
                                    focus_badge,
                                ],
                            ),
                            html.Div(str(sug.get("reason") or ""), className="md3-setting-help"),
                        ]
                    ),
                    html.Button(
                        "Add {0}\u2014{1}".format(src, dst),
                        id={"type": "qlig-extend-apply-sug", "index": idx},
                        n_clicks=0,
                        type="button",
                        className="md3-btn-secondary",
                    ),
                ],
            )
        )
    return cards


def _render_extend_edge_table(
    network: Mapping[str, Any],
    states: Mapping[str, Mapping[str, Any]],
    *,
    html: Any,
) -> Any:
    edges = list(network.get("edges") or [])
    if not edges:
        return html.P("No edges in network.", className="md3-caption")
    rows = []  # type: List[Any]
    for e in edges:
        eid = e.get("edge_id") or "FEP_{0}_{1}".format(e.get("from"), e.get("to"))
        st = str((states.get(eid) or {}).get("state") or e.get("extend_state") or "missing")
        lbl, pill_cls, note = _EXTEND_STATE_LABELS.get(st, ("Missing", "is-fair", ""))
        sim = e.get("similarity")
        sim_txt = "{0:.2f}".format(float(sim)) if sim is not None else "\u2014"
        rows.append(
            html.Tr(
                children=[
                    html.Td(html.Code(eid, className="md3-code")),
                    html.Td(html.Span(lbl, className="md3-status-pill " + pill_cls)),
                    html.Td(sim_txt, className="md3-num"),
                    html.Td(note, className="md3-caption"),
                ]
            )
        )
    return html.Table(
        className="md3-mini-table",
        style={"width": "100%", "marginTop": "8px"},
        children=[
            html.Thead(html.Tr([html.Th("Edge"), html.Th("State"), html.Th("Sim"), html.Th("Action")])),
            html.Tbody(rows),
        ],
    )


def _render_extend_plan_card_children(
    plan_data: Mapping[str, Any],
    *,
    html: Any,
    dcc: Any,
    env_info: Mapping[str, Any],
    checked_vals: Optional[Sequence[str]] = None,
    status_children: Any = None,
) -> Dict[str, Any]:
    """Build dynamic parts of the Extend plan card (lists, CLI, confirmation visibility)."""
    setup_edges = list(plan_data.get("setup_edges") or [])
    submit_only = list(plan_data.get("submit_only_edges") or [])
    unparam = list(plan_data.get("unparam_ligands") or [])
    uncertain = list(plan_data.get("uncertain_params") or [])
    cli_cmds = list(plan_data.get("cli_commands") or [])

    setup_list = (
        [
            html.Li(
                [
                    html.Code(e.get("edge_id") or "FEP_{0}_{1}".format(e.get("from"), e.get("to")), className="md3-code"),
                    html.Span(" ({0})".format(e.get("extend_state", "new")), className="md3-caption"),
                ]
            )
            for e in setup_edges
        ]
        if setup_edges
        else [html.Li("None queued yet — add edges on the map.", className="md3-caption")]
    )
    submit_list = (
        [
            html.Li(
                html.Code(e.get("edge_id") or "FEP_{0}_{1}".format(e.get("from"), e.get("to")), className="md3-code")
            )
            for e in submit_only
        ]
        if submit_only
        else [html.Li("None", className="md3-caption")]
    )
    param_warn = (
        html.Div(
            className="md3-caption is-warning",
            children="Parametrization needed (.lib/.prm missing): " + ", ".join(unparam),
        )
        if unparam
        else html.Div("All new ligands have parameters or no unparametrized ligands queued.", className="md3-caption")
    )
    confirm_reasons = []  # type: List[str]
    if uncertain:
        confirm_reasons.append("inferred/unknown run parameters (" + ", ".join(uncertain[:4]) + ")")
    if unparam:
        confirm_reasons.append("ligands needing parameters (" + ", ".join(unparam[:3]) + ")")
    cli_text = "\n".join(cli_cmds) if cli_cmds else "# No New or Missing edges queued for qligfep setup."
    return {
        "setup_list": setup_list,
        "submit_list": submit_list,
        "param_warn": param_warn,
        "cli_text": cli_text,
        "confirm_reasons": ", ".join(confirm_reasons),
        "needs_confirm": bool(plan_data.get("needs_confirm")),
    }


def _render_mode_a_extend(
    *,
    theme: str,
    html: Any,
    dcc: Any,
    project_dir: str,
    provenance: Mapping[str, Any],
    network: Mapping[str, Any],
    env: Optional[Mapping[str, Any]] = None,
    node_positions: Optional[Mapping[str, Any]] = None,
    focus_edge: Optional[str] = None,
) -> Any:
    """Build QligFEP Extend Map mode on the shared Setup shell (§2.4)."""
    env_info = env or detect_execution_environment(None)
    fields = dict((provenance or {}).get("fields") or {})
    default_cluster = "ILF" if "ILF" in CLUSTER_DICT else next(iter(CLUSTER_DICT))

    annotated_net, states = _annotate_extend_network(project_dir, network)
    plan_data = _build_extend_plan_data(project_dir, annotated_net, states, provenance, default_cluster=default_cluster)
    suggestions = suggest_cycle_closure_edges(annotated_net, max_suggestions=5, focus_edge=focus_edge)

    counts = {k: 0 for k in _EXTEND_STATE_LABELS}
    for st in states.values():
        key = str(st.get("state") or "missing")
        if key in counts:
            counts[key] += 1

    proj_name = Path(project_dir).name if project_dir else "Workspace"
    focus_pill = (
        html.Span("Focus: " + str(focus_edge), className="md3-status-pill is-fair", style={"marginLeft": "8px"})
        if focus_edge
        else None
    )
    header_bar = html.Div(
        className="md3-asrun-bar",
        children=[
            html.Div(
                style={"display": "flex", "alignItems": "center", "gap": "8px", "flexWrap": "wrap"},
                children=[
                    html.Span("Extending existing QligFEP run", className="md3-setting-label"),
                    html.Span(proj_name, className="md3-caption"),
                    focus_pill,
                ],
            ),
            html.Div(
                style={"display": "flex", "alignItems": "center", "gap": "8px"},
                children=[
                    html.Button(
                        "Back to As-run",
                        id="qlig-extend-cancel-btn",
                        n_clicks=0,
                        type="button",
                        className="md3-btn-ghost",
                    ),
                ],
            ),
        ],
    )

    legend_bar = html.Div(
        id="qlig-extend-legend",
        style={"display": "flex", "gap": "6px", "flexWrap": "wrap", "marginBottom": "8px"},
        children=[
            html.Span("{0}: {1}".format(lbl, counts[k]), className="md3-status-pill " + cls)
            for k, (lbl, cls, _) in _EXTEND_STATE_LABELS.items()
        ],
    )

    node_opts = _node_options(annotated_net)
    extend_controls = html.Div(
        children=[
            html.Div(
                style={"display": "flex", "gap": "8px", "flexWrap": "wrap", "alignItems": "center", "marginBottom": "8px"},
                children=[
                    dcc.Input(
                        id="qlig-extend-lig-smiles",
                        type="text",
                        placeholder="New ligand SMILES",
                        className="md3-input",
                        style={"flex": "1 1 220px"},
                    ),
                    dcc.Input(
                        id="qlig-extend-lig-name",
                        type="text",
                        placeholder="Ligand ID (e.g. lig_new)",
                        className="md3-input",
                        style={"width": "155px"},
                    ),
                    with_hint(
                        html.Button(
                            "Add Ligand",
                            id="qlig-extend-add-lig-btn",
                            n_clicks=0,
                            type="button",
                            className="md3-btn-secondary",
                        ),
                        "qlig.extend.add_ligand",
                    ),
                    html.Span(id="qlig-extend-lig-status", className="md3-caption"),
                ],
            ),
            html.Div(
                className="md3-graph-toolbar",
                style={"display": "flex", "gap": "8px", "flexWrap": "wrap", "alignItems": "center", "marginBottom": "8px"},
                children=[
                    dcc.Dropdown(
                        id="qlig-extend-pair-from",
                        options=node_opts,
                        value=None,
                        placeholder="From ligand",
                        style={"width": "140px"},
                    ),
                    dcc.Dropdown(
                        id="qlig-extend-pair-to",
                        options=node_opts,
                        value=None,
                        placeholder="To ligand",
                        style={"width": "140px"},
                    ),
                    with_hint(
                        html.Button(
                            "Add Edge",
                            id="qlig-extend-add-edge-btn",
                            n_clicks=0,
                            type="button",
                            className="md3-btn-secondary",
                        ),
                        "qlig.map.add_edge",
                    ),
                    with_hint(
                        html.Button(
                            "Suggest Edges",
                            id="qlig-extend-suggest-btn",
                            n_clicks=0,
                            type="button",
                            className="md3-btn-secondary",
                        ),
                        "qlig.extend.suggest",
                    ),
                    with_hint(
                        html.Button(
                            "Remove New Edge",
                            id="qlig-extend-del-edge-btn",
                            n_clicks=0,
                            type="button",
                            className="md3-btn-secondary",
                        ),
                        "qlig.map.remove",
                    ),
                    dcc.Dropdown(
                        id="qlig-extend-layout-select",
                        options=[{"label": l, "value": v} for v, l in [("cose", "CoSE"), ("grid", "Grid"), ("circle", "Circle")]],
                        value="cose",
                        clearable=False,
                        searchable=False,
                        style={"width": "120px"},
                    ),
                    with_hint(
                        html.Button(
                            "\u21ba Reset",
                            id="qlig-extend-reset-view-btn",
                            n_clicks=0,
                            type="button",
                            className="md3-reset-btn",
                            **{"aria-label": "Reset extend map view"},
                        ),
                        "qlig.map.reset",
                    ),
                ],
            ),
        ]
    )

    extend_graph = build_perturbation_graph_component(
        annotated_net,
        theme=theme,
        component_id="qlig-extend-cytoscape",
        mode="extend",
        layout_name="cose",
        height="460px",
        selected_edge=focus_edge,
        show_title=False,
        node_positions=node_positions,
    )

    step_extend_map = build_setup_step(
        "qlig-extend-step-map",
        1,
        "Extend perturbation map",
        "{0} ligands · {1} edges".format(len(annotated_net.get("nodes") or []), len(annotated_net.get("edges") or [])),
        [
            legend_bar,
            extend_controls,
            html.Div(
                id="qlig-extend-suggestions",
                style={"display": "flex", "flexDirection": "column", "gap": "6px", "marginBottom": "8px"},
                children=_render_extend_suggestions_list(suggestions, html=html, focus_edge=focus_edge),
            ),
            html.Div(id="qlig-extend-graph-container", children=[extend_graph]),
            html.Div(id="qlig-extend-map-status", className="md3-caption", style={"marginTop": "6px"}),
            html.Div(id="qlig-extend-edge-table", children=[_render_extend_edge_table(annotated_net, states, html=html)]),
        ],
        open_=True,
        completed=bool(annotated_net.get("edges")),
        hint_key="qlig.setup.step_map",
    )

    step_locked_params = build_setup_step(
        "qlig-extend-step-params",
        2,
        "Locked run parameters",
        "{0} · {1} reps · {2} \u03bb".format(
            (fields.get("force_field") or {}).get("value") or "Unknown FF",
            (fields.get("replicates") or {}).get("value") or "?",
            (fields.get("windows") or {}).get("value") or "?",
        ),
        [
            html.Div(
                className="md3-sim-grid",
                children=[
                    build_provenance_row("Force Field", fields.get("force_field"), hint_key="qlig.setup.forcefield"),
                    build_provenance_row("Protocol", fields.get("protocol"), hint_key="qlig.setup.protocol"),
                    build_provenance_row("Replicates", fields.get("replicates"), hint_key="qlig.setup.replicates"),
                    build_provenance_row("\u03bb-windows", fields.get("windows"), hint_key="qlig.setup.windows"),
                    build_provenance_row("Timestep", fields.get("timestep"), hint_key="qlig.setup.timestep"),
                    build_provenance_row("Cluster", fields.get("cluster"), hint_key="qlig.setup.cluster"),
                    build_provenance_row("Sphere Radius", fields.get("sphere_radius"), unit="\u00c5", hint_key="qlig.setup.radius"),
                    build_provenance_row("Receptor PDB", fields.get("receptor_pdb"), hint_key="qlig.setup.receptor"),
                ],
            )
        ],
        open_=False,
        hint_key="qlig.setup.step_sim",
    )

    plan_parts = _render_extend_plan_card_children(plan_data, html=html, dcc=dcc, env_info=env_info)
    needs_confirm = bool(plan_parts["needs_confirm"])
    confirm_label = (
        "I confirm the extension parameters ({0})".format(plan_parts["confirm_reasons"])
        if plan_parts["confirm_reasons"]
        else "Confirm extension parameters"
    )
    extend_plan_card = html.Aside(
        id="qlig-extend-plan-card",
        className="md3-card md3-review-card",
        children=[
            html.Div(
                className="md3-review-header",
                children=[
                    html.H3("Extend plan", className="md3-section-title"),
                    html.Span(proj_name, className="md3-caption"),
                ],
            ),
            html.Div(
                className="md3-review-rows",
                children=[
                    html.Div(
                        style={"marginBottom": "8px"},
                        children=[
                            html.Div("Set up and run (New / Missing)", className="md3-setting-label"),
                            html.Ul(id="qlig-extend-setup-list", style={"margin": "4px 0 0 16px", "padding": 0}, children=plan_parts["setup_list"]),
                        ],
                    ),
                    html.Div(
                        style={"marginBottom": "8px"},
                        children=[
                            html.Div("Run only (Set up, not run)", className="md3-setting-label"),
                            html.Ul(id="qlig-extend-submit-list", style={"margin": "4px 0 0 16px", "padding": 0}, children=plan_parts["submit_list"]),
                        ],
                    ),
                    html.Div(id="qlig-extend-param-warn", style={"marginBottom": "8px"}, children=[plan_parts["param_warn"]]),
                ],
            ),
            html.Details(
                open=True,
                children=[
                    html.Summary("qligfep commands (new edges only)", className="md3-setting-label"),
                    html.Pre(id="qlig-extend-cli-preview", className="md3-code-block", children=plan_parts["cli_text"]),
                ],
            ),
            html.Div(
                id="qlig-extend-confirm-wrap",
                style={"display": "block" if needs_confirm else "none", "margin": "8px 0"},
                children=[
                    with_hint(
                        dcc.Checklist(
                            id="qlig-extend-confirm-chk",
                            options=[{"label": confirm_label, "value": "ok"}],
                            value=[],
                        ),
                        "qlig.extend.confirm",
                    )
                ],
            ),
            html.Div(
                className="md3-review-actions",
                style={"display": "flex", "gap": "8px", "flexWrap": "wrap", "marginTop": "10px"},
                children=[
                    with_hint(
                        html.Button(
                            "Write Missing Edges",
                            id="qlig-extend-write-btn",
                            n_clicks=0,
                            type="button",
                            disabled=needs_confirm,
                            className="md3-btn",
                        ),
                        "qlig.extend.write",
                    ),
                    html.Button(
                        "Write and Submit Missing Edges",
                        id="qlig-extend-submit-btn",
                        n_clicks=0,
                        type="button",
                        disabled=(not env_info["can_submit_now"]) or needs_confirm,
                        className="md3-btn-secondary",
                    ),
                    html.Button(
                        "View Updated Results",
                        id="qlig-extend-view-results-btn",
                        n_clicks=0,
                        type="button",
                        className="md3-btn-ghost",
                    ),
                ],
            ),
            html.Div(id="qlig-extend-write-status", style={"marginTop": "8px"}, children=[]),
        ],
    )

    return html.Div(
        id="qlig-mode-a-panel",
        className="md3-extend-setup",
        children=[
            dcc.Store(id="qlig-extend-network-store", data=annotated_net),
            dcc.Store(id="qlig-extend-prov-store", data=dict(provenance or {})),
            dcc.Store(id="qlig-extend-selection-store", data={"edge": focus_edge, "nodes": []}),
            dcc.Store(id="qlig-extend-suggestions-store", data=suggestions),
            dcc.Store(id="qlig-extend-focus-store", data=focus_edge),
            header_bar,
            build_setup_shell(
                [step_extend_map, step_locked_params],
                extend_plan_card,
                shell_id="qlig-setup-shell",
            ),
        ],
    )


def _render_mode_a(
    *,
    theme: str,
    html: Any,
    dcc: Any,
    network: Optional[Dict[str, Any]] = None,
    env: Optional[Dict[str, Any]] = None,
    project_dir: str = "",
    prefill: Optional[Mapping[str, Any]] = None,
) -> Any:
    """Build QligFEP Setup on the shared v3 stepper + sticky Review & Write template (§3.6)."""
    net = network or dict(EMPTY_NETWORK)
    env_info = env or detect_execution_environment(None)
    node_opts = [{"label": n, "value": n} for n in _node_ids(net)]
    cluster_opts = [{"label": c, "value": c} for c in CLUSTER_DICT]
    default_cluster = "ILF" if "ILF" in CLUSTER_DICT else next(iter(CLUSTER_DICT))
    pf = prefill or {}
    pf_ff = str(_prov_scalar(pf, "force_field", QLIGFEP_FORCE_FIELD))
    if pf_ff not in QLIGFEP_FORCE_FIELDS:
        pf_ff = QLIGFEP_FORCE_FIELD
    pf_proto = str(_prov_scalar(pf, "protocol", "eq")).lower()
    if pf_proto not in ("eq", "neq"):
        pf_proto = "eq"
    pf_rep = int(_prov_scalar(pf, "replicates", 5))
    pf_win = int(_prov_scalar(pf, "windows", 11))
    try:
        pf_temp = float(_prov_scalar(pf, "temperature", 300.0))
    except (TypeError, ValueError):
        pf_temp = 300.0
    pf_samp = str(_prov_scalar(pf, "sampling", "sigmoidal"))
    pf_ts = str(_prov_scalar(pf, "timestep", "auto"))
    if pf_ts not in ("auto", "1fs", "2fs", "3fs", "4fs"):
        pf_ts = "auto"
    pf_cl = str(_prov_scalar(pf, "cluster", default_cluster))
    if pf_cl not in CLUSTER_DICT:
        pf_cl = default_cluster
    pf_rad = float(_prov_scalar(pf, "sphere_radius", 25.0))
    pf_rec = str(_prov_scalar(pf, "receptor_pdb", "") or "")
    pf_hmr = bool(_prov_scalar(pf, "hmr_mass", 2.5 if pf_ts == "3fs" else (3.024 if pf_ts == "4fs" else 0.0)))
    pf_hmr_q = bool(_prov_scalar(pf, "hmr_qatoms", pf_ts == "4fs"))
    if pf_ts == "auto":
        pf_ts = "3fs" if pf_hmr else "2fs"
    pf_fast = bool(_prov_scalar(pf, "fast_nonbond", True))
    pf_comp = bool(_prov_scalar(pf, "compact_outputs", True))
    pf_fire = bool(_prov_scalar(pf, "minimize", False))
    pf_prod = bool(_prov_scalar(pf, "production", False))
    pf_scratch = str(_prov_scalar(pf, "scratch_dir", "") or "")
    has_nodes = bool(net.get("nodes"))
    has_edges = bool(net.get("edges"))

    summary_info = compute_qlig_setup_summary(
        net,
        ff=pf_ff,
        protocol=pf_proto,
        replicates=pf_rep,
        windows=pf_win,
        temperature=pf_temp,
        sampling=pf_samp,
        timestep=pf_ts,
        hmr=["on"] if pf_hmr else [],
        hmr_qatoms=["on"] if pf_hmr_q else [],
        fast_nonbond=["on"] if pf_fast else [],
        compact=["on"] if pf_comp else [],
        fire=["on"] if pf_fire else [],
        production=["on"] if pf_prod else [],
        scratch_dir=pf_scratch,
        receptor=pf_rec,
        sphere_radius=pf_rad,
        cluster=pf_cl,
        output_dir=project_dir,
        project_dir=project_dir,
    )

    # ---- Step 1: Ligands and protein (open by default) ----
    step1_children = [
        html.Div(
            style={"display": "flex", "gap": "8px", "flexWrap": "wrap", "alignItems": "center"},
            children=[
                html.Label("Ligands file (.sdf, .smi, or SMILES)", htmlFor="qlig-ligands-sdf", className="sr-only"),
                dcc.Input(
                    id="qlig-ligands-sdf",
                    type="text",
                    placeholder="Ligands file (.sdf, .smi, or SMILES)",
                    className="md3-input",
                    style={"flex": "1 1 260px"},
                ),
                html.Label("Parameter folder (.lib/.prm)", htmlFor="qlig-param-dir", className="sr-only"),
                dcc.Input(
                    id="qlig-param-dir",
                    type="text",
                    placeholder=".lib/.prm folder",
                    className="md3-input",
                    style={"width": "150px"},
                ),
                html.Label("Network mapping method", htmlFor="qlig-map-method", className="sr-only"),
                dcc.Dropdown(
                    id="qlig-map-method",
                    options=[
                        {"label": "MCS / LOMAP score", "value": "mcs"},
                        {"label": "qlomap", "value": "qlomap"},
                        {"label": "qkonnektor", "value": "qkonnektor"},
                        {"label": "qmapfep", "value": "qmapfep"},
                    ],
                    value="mcs",
                    clearable=False,
                    searchable=False,
                    style={"width": "175px"},
                ),
                html.Button("Build Map", id="qlig-build-map-btn", n_clicks=0, type="button", className="md3-btn"),
            ],
        ),
        html.Div(id="qlig-overview-container", children=[build_ligand_overview_table(net, html=html)]),
        html.Div(
            style={"display": "flex", "gap": "8px", "flexWrap": "wrap", "alignItems": "center", "margin": "10px 0"},
            children=[
                html.Label("Protein PDB", htmlFor="qlig-receptor-pdb", className="sr-only"),
                dcc.Input(
                    id="qlig-receptor-pdb",
                    type="text",
                    value=pf_rec,
                    placeholder="Protein PDB",
                    debounce=True,
                    className="md3-input",
                    style={"flex": "1 1 200px"},
                ),
                build_membrane_prep_button("qligfep"),
                html.Label("Sphere center (X,Y,Z or ligand)", htmlFor="qlig-sphere-center", className="sr-only"),
                dcc.Input(
                    id="qlig-sphere-center",
                    type="text",
                    placeholder="Center X,Y,Z or ligand",
                    debounce=True,
                    className="md3-input",
                    style={"flex": "1 1 170px"},
                ),
                html.Label("Sphere radius (\u00c5)", htmlFor="qlig-sphere-radius", className="sr-only"),
                with_hint(
                    dcc.Input(
                        id="qlig-sphere-radius",
                        type="number",
                        value=pf_rad,
                        min=10,
                        step=1,
                        className="md3-input",
                        style={"width": "90px"},
                    ),
                    "qlig.setup.radius",
                ),
                html.Label("Cysbonds (-b)", htmlFor="qlig-cysbonds", className="sr-only"),
                dcc.Input(
                    id="qlig-cysbonds",
                    type="text",
                    placeholder="Cysbonds (-b)",
                    className="md3-input",
                    style={"width": "130px"},
                ),
                html.Label("Water probe radius (wath)", htmlFor="qlig-wath", className="sr-only"),
                with_hint(
                    dcc.Input(
                        id="qlig-wath",
                        type="number",
                        value=1.4,
                        step=0.1,
                        className="md3-input",
                        style={"width": "85px"},
                    ),
                    "qlig.setup.wath",
                ),
                html.Span(
                    id="qlig-setup-3d-reset-wrap",
                    style={"display": "none"},
                    children=[
                        icon_button(
                            "qlig-setup-3d-reset-view-btn",
                            "reset",
                            aria_label="Reset 3D sphere view",
                            hint_key="qlig.setup.reset_3d",
                        )
                    ],
                ),
            ],
        ),
        html.Div(id="qlig-setup-3d-wrap", children=_render_setup_3d_viewer(theme=theme, html=html)),
    ]
    step_inputs = build_setup_step(
        "qlig-step-inputs",
        1,
        "Ligands and protein",
        summary_info["step1_summary"],
        step1_children,
        open_=True,
        completed=summary_info["step1_done"],
        summary_id="qlig-step-inputs-summary",
        hint_key="qlig.setup.step_inputs",
    )

    # ---- Step 2: Perturbation map (full-width >= 480 px + on-map toolbar) ----
    add_edge_popover = html.Div(
        className="md3-popover-wrap",
        children=[
            icon_button(
                "qlig-edge-popover-btn",
                "more",
                aria_label="Pick source and target ligands",
                hint_key="qlig.map.edge_popover",
            ),
            html.Div(
                className="md3-popover-panel",
                style={"minWidth": "240px", "left": "0", "right": "auto"},
                children=[
                    html.Div("Pick ligand pair", className="md3-setting-label", style={"marginBottom": "6px"}),
                    dcc.Dropdown(
                        id="qlig-edge-from",
                        options=node_opts,
                        value=None,
                        placeholder="Source ligand",
                        style={"marginBottom": "6px"},
                    ),
                    dcc.Dropdown(
                        id="qlig-edge-to",
                        options=node_opts,
                        value=None,
                        placeholder="Target ligand",
                        style={"marginBottom": "8px"},
                    ),
                    html.Button(
                        "Add Selected Pair",
                        id="qlig-popover-add-edge-btn",
                        n_clicks=0,
                        type="button",
                        className="md3-btn",
                        style={"width": "100%"},
                    ),
                ],
            ),
        ],
    )

    map_toolbar = html.Div(
        className="md3-graph-toolbar",
        style={"display": "flex", "alignItems": "center", "gap": "8px", "flexWrap": "wrap", "marginBottom": "8px"},
        children=[
            with_hint(
                html.Button(
                    "Add Edge",
                    id="qlig-add-edge-btn",
                    n_clicks=0,
                    type="button",
                    disabled=True,
                    className="md3-btn-secondary",
                ),
                "qlig.map.add_edge",
            ),
            add_edge_popover,
            with_hint(
                html.Button(
                    "Remove",
                    id="qlig-del-edge-btn",
                    n_clicks=0,
                    type="button",
                    disabled=True,
                    className="md3-btn-secondary",
                ),
                "qlig.map.remove",
            ),
            with_hint(
                html.Button(
                    "Close Cycles",
                    id="qlig-close-cycles-btn",
                    n_clicks=0,
                    type="button",
                    className="md3-btn-secondary",
                ),
                "qlig.map.close_cycles",
            ),
            with_hint(
                html.Button(
                    "Suggest Intermediate",
                    id="qlig-suggest-int-btn",
                    n_clicks=0,
                    type="button",
                    disabled=True,
                    className="md3-btn-secondary",
                ),
                "qlig.map.suggest_int",
            ),
            dcc.Dropdown(
                id=SETUP_GRAPH_PREFIX + "-layout-select",
                options=[{"label": l, "value": v} for v, l in [("cose", "CoSE"), ("grid", "Grid"), ("circle", "Circle"), ("breadthfirst", "Hierarchy")]],
                value="cose",
                clearable=False,
                searchable=False,
                placeholder="Map layout",
                className="md3-layout-select",
                style={"width": "135px"},
            ),
            with_hint(
                html.Button(
                    "\u21ba Reset",
                    id=SETUP_GRAPH_PREFIX + "-reset-view-btn",
                    n_clicks=0,
                    type="button",
                    className="md3-reset-btn",
                    **{"aria-label": "Reset perturbation map view"},
                ),
                "qlig.map.reset",
            ),
            html.Div(
                id=SETUP_GRAPH_PREFIX + "-metrics-badge",
                className="md3-network-metrics",
                style={"display": "flex", "gap": "6px", "flexWrap": "wrap", "marginLeft": "auto"},
                children=render_network_metric_chips(net.get("network_metrics"), html=html),
            ),
        ],
    )

    step2_children = [
        map_toolbar,
        html.Div(
            id="qlig-setup-graph-container",
            children=[
                build_perturbation_graph_component(
                    net,
                    theme=theme,
                    component_id=SETUP_GRAPH_ID,
                    mode="setup",
                    layout_name="cose",
                    height="480px",
                    show_title=False,
                )
            ],
        ),
        html.P(
            "",
            id="qlig-map-selection-hint",
            className="md3-caption",
            style={"margin": "6px 0 0"},
        ),
        build_folded_group(
            "Edge list",
            [html.Div(id="qlig-setup-edge-table", children=[build_setup_edge_table(net, html=html)])],
            open_=False,
            group_id="qlig-edge-list-fold",
        ),
    ]
    step_map = build_setup_step(
        "qlig-step-map",
        2,
        "Perturbation map",
        summary_info["step2_summary"],
        step2_children,
        open_=has_nodes or has_edges,
        completed=summary_info["step2_done"],
        summary_id="qlig-step-map-summary",
        hint_key="qlig.setup.step_map",
    )

    # ---- Step 3: Simulation (compact 2-col grid + folded Performance & Advanced) ----
    pf_toggle_defaults = {
        "qlig-hmr": pf_hmr,
        "qlig-fast-nonbond": pf_fast,
        "qlig-compact-outputs": pf_comp,
        "qlig-fire-min": pf_fire,
        "qlig-production": pf_prod,
    }
    toggles = [
        _setting_row(
            html,
            label,
            help_text,
            _toggle(dcc, tid, pf_toggle_defaults.get(tid, default_on)),
            hint_key=_SIM_TOGGLE_HINTS.get(tid),
        )
        for tid, label, help_text, default_on in SIM_TOGGLES
        if tid != "qlig-hmr"
    ]
    perf_group = build_folded_group(
        "Performance & storage",
        [
            html.Div(
                style={"display": "none"},
                children=[_toggle(dcc, "qlig-hmr", pf_hmr)],
            ),
            html.Div(
                className="md3-sim-grid",
                children=toggles
                + [
                    _setting_row(
                        html,
                        "Scratch dir",
                        "Node-local scratch base ('off' disables).",
                        dcc.Input(
                            id="qlig-scratch-dir",
                            type="text",
                            value=pf_scratch,
                            placeholder="/scratch or $TMPDIR",
                            className="md3-input",
                            style={"width": "150px"},
                        ),
                        wide=True,
                        hint_key="qlig.setup.scratch",
                    ),
                ],
            )
        ],
        open_=False,
        group_id="qlig-sim-perf-fold",
    )
    adv_group = build_folded_group(
        "Advanced overrides",
        [
            html.Div(
                className="md3-sim-grid",
                children=[
                    _setting_row(
                        html,
                        "Thermostat",
                        "Temperature coupling algorithm (CSVR default for production).",
                        dcc.Dropdown(
                            id="qlig-thermostat",
                            options=[
                                {"label": "berendsen", "value": "berendsen"},
                                {"label": "csvr", "value": "csvr"},
                            ],
                            value="csvr",
                            clearable=False,
                            searchable=False,
                            style={"width": "140px"},
                        ),
                        hint_key="setup.thermostat",
                    ),
                    _setting_row(
                        html,
                        "tau_t (fs)",
                        "Thermostat relaxation time (default 100 fs for CSVR).",
                        dcc.Input(
                            id="qlig-tau-t",
                            type="number",
                            value=None,
                            min=1.0,
                            placeholder="auto",
                            className="md3-input",
                            style={"width": "90px"},
                        ),
                        hint_key="setup.tau_t",
                    ),
                    _setting_row(
                        html,
                        "Water leg radius (\u00c5)",
                        "Optional smaller sphere radius for water leg (--water-radius).",
                        dcc.Input(
                            id="qlig-water-radius",
                            type="number",
                            value=None,
                            min=10.0,
                            step=0.5,
                            placeholder="same",
                            className="md3-input",
                            style={"width": "90px"},
                        ),
                        hint_key="qlig.setup.water_radius",
                    ),
                    _setting_row(
                        html,
                        "\u03bb sampling",
                        "Window spacing schedule.",
                        dcc.Dropdown(
                            id="qlig-sampling",
                            options=[
                                {"label": x, "value": x}
                                for x in ("sigmoidal", "exponential", "linear", "reverse_exponential", "custom")
                            ],
                            value=pf_samp,
                            clearable=False,
                            searchable=False,
                            style={"width": "160px"},
                        ),
                        hint_key="qlig.setup.sampling",
                    ),
                    _setting_row(
                        html,
                        "Custom \u03bb-file",
                        "Path to custom lambda schedule (--lambda-file).",
                        dcc.Input(
                            id="qlig-lambda-file",
                            type="text",
                            value="",
                            placeholder="path/to/lambdas.txt",
                            className="md3-input",
                            style={"width": "160px"},
                        ),
                        hint_key="qlig.setup.lambda_file",
                    ),
                    _setting_row(
                        html,
                        "NEQ\u00b2 / Softcore",
                        "Softcore potential for equilibrium or NEQ\u00b2 switching.",
                        dcc.Dropdown(
                            id="qlig-softcore",
                            options=[{"label": x, "value": x} for x in ("standard", "beutler", "gapsys")],
                            value="standard",
                            clearable=False,
                            searchable=False,
                            style={"width": "140px"},
                        ),
                        hint_key="qlig.setup.softcore",
                    ),
                    _setting_row(
                        html,
                        "Parallel Chains",
                        "Run forward & reverse chains concurrently after mid-lambda.",
                        _toggle(dcc, "qlig-parallel-chains", False),
                        hint_key="qlig.setup.parallel_chains",
                    ),
                ],
            )
        ],
        open_=False,
        group_id="qlig-sim-adv-fold",
    )
    step3_children = [
        html.Div(
            className="md3-sim-grid",
            children=[
                _setting_row(
                    html,
                    "Force Field",
                    "Ligand and protein parameter set.",
                    dcc.Dropdown(
                        id="qlig-ff",
                        options=qligfep_forcefield_options(),
                        value=pf_ff,
                        clearable=False,
                        searchable=False,
                        style={"width": "220px"},
                    ),
                    hint_key="qlig.setup.forcefield",
                ),
                _setting_row(
                    html,
                    "Protocol",
                    "Equilibrium \u03bb-windows (BAR) or NEQ switching.",
                    dcc.Dropdown(
                        id="qlig-protocol",
                        options=[{"label": "Equilibrium", "value": "eq"}, {"label": "NEQ Switching", "value": "neq"}],
                        value=pf_proto,
                        clearable=False,
                        searchable=False,
                        style={"width": "150px"},
                    ),
                    hint_key="qlig.setup.protocol",
                ),
                _setting_row(
                    html,
                    "Replicates",
                    "Independent seeds per leg.",
                    dcc.Input(
                        id="qlig-replicates",
                        type="number",
                        value=pf_rep,
                        min=1,
                        className="md3-input",
                        style={"width": "85px"},
                    ),
                    hint_key="qlig.setup.replicates",
                ),
                _setting_row(
                    html,
                    "\u03bb-windows",
                    "Alchemical windows per leg.",
                    dcc.Input(
                        id="qlig-windows",
                        type="number",
                        value=pf_win,
                        min=3,
                        className="md3-input",
                        style={"width": "85px"},
                    ),
                    hint_key="qlig.setup.windows",
                ),
                _setting_row(
                    html,
                    "Temperature (K)",
                    "Thermostat target bath temperature.",
                    dcc.Input(
                        id="qlig-temperature",
                        type="number",
                        value=pf_temp,
                        min=50,
                        className="md3-input",
                        style={"width": "85px"},
                    ),
                    hint_key="qlig.setup.temperature",
                ),
                _setting_row(
                    html,
                    "Timestep & HMR",
                    "Unified timestep and HMR preset (4 fs auto-enables Q-atom HMR + CSVR).",
                    dcc.Dropdown(
                        id="qlig-timestep",
                        options=[
                            {"label": "1.0 fs", "value": "1fs"},
                            {"label": "2.0 fs (qualified default)", "value": "2fs"},
                            {"label": "3.0 fs HMR (experimental / unqualified)", "value": "3fs"},
                            {"label": "4.0 fs HMR (experimental / unqualified \u2014 CSVR)", "value": "4fs"},
                        ],
                        value=pf_ts,
                        clearable=False,
                        searchable=False,
                        style={"width": "230px"},
                    ),
                    hint_key="qlig.setup.timestep",
                ),
                _setting_row(
                    html,
                    "HMR on Q-atoms",
                    "Also repartition perturbed ligand hydrogens (required for 4 fs).",
                    _toggle(dcc, "qlig-hmr-qatoms", pf_hmr_q),
                    hint_key="qlig.setup.hmr",
                ),
            ],
        ),
        perf_group,
        adv_group,
    ]
    step_sim = build_setup_step(
        "qlig-step-sim",
        3,
        "Simulation",
        summary_info["step3_summary"],
        step3_children,
        open_=False,
        completed=summary_info["step3_done"],
        summary_id="qlig-step-sim-summary",
        hint_key="qlig.setup.step_sim",
    )

    # ---- Step 4: Cluster & output ----
    step4_children = [
        html.Div(
            className="md3-sim-grid",
            children=[
                _setting_row(
                    html,
                    "Cluster profile",
                    "Scheduler / local preset used for run wrappers.",
                    dcc.Dropdown(
                        id="qlig-cluster",
                        options=cluster_opts,
                        value=pf_cl,
                        clearable=False,
                        style={"width": "170px"},
                    ),
                    hint_key="qlig.setup.cluster",
                ),
                _setting_row(
                    html,
                    "Output directory",
                    "Folder receiving mapping.json and run wrappers.",
                    dcc.Input(
                        id="qlig-output-dir",
                        type="text",
                        value=project_dir,
                        placeholder="Bundle directory (defaults to open workspace)",
                        className="md3-input",
                        style={"width": "220px"},
                    ),
                    wide=True,
                    hint_key="qlig.setup.out_dir",
                ),
            ],
        ),
    ]
    step_cluster = build_setup_step(
        "qlig-step-cluster",
        4,
        "Cluster & output",
        summary_info["step4_summary"],
        step4_children,
        open_=False,
        completed=summary_info["step4_done"],
        summary_id="qlig-step-cluster-summary",
        hint_key="qlig.setup.step_cluster",
    )

    # ---- Sticky Right Column: Review & Write ----
    review_card = build_review_write_card(
        "qlig",
        subtitle=summary_info["subtitle"],
        summary_rows=summary_info["summary_rows"],
        issues=summary_info["issues"],
        cli_command=summary_info["cli_command"],
        env=env_info,
        primary_id="qlig-write-bundle-btn",
        primary_label="Write Bundle",
        submit_id="qlig-submit-now-btn",
        bundle_dir=summary_info["bundle_dir"],
        status_id="qlig-setup-status",
    )

    # ---- Intermediate Designer Modal (opened from Suggest Intermediate) ----
    intermediate_modal = html.Div(
        id="qlig-intermediate-modal-backdrop",
        className="md3-modal-backdrop",
        style={"display": "none"},
        children=[
            html.Div(
                id="qlig-intermediate-modal",
                className="md3-modal",
                role="dialog",
                **{"aria-modal": "true", "aria-labelledby": "qlig-intermediate-modal-title"},
                children=[
                    html.Div(
                        className="md3-modal-header",
                        children=[
                            html.H3("Suggest Intermediate", id="qlig-intermediate-modal-title"),
                            icon_button(
                                "qlig-int-modal-close-btn",
                                "close",
                                aria_label="Close intermediate designer",
                                hint_key="modal.close",
                                **{"data-md3-close": "true"},
                            ),
                        ],
                    ),
                    html.Div(
                        className="md3-modal-body",
                        children=[
                            html.P(
                                "Bridge a hard perturbation A \u2192 B with an MCS-guided intermediate.",
                                className="md3-setting-help",
                            ),
                            html.Div(
                                style={"display": "flex", "gap": "8px", "flexWrap": "wrap", "alignItems": "center", "marginBottom": "10px"},
                                children=[
                                    dcc.Dropdown(id="qlig-int-pair-a", options=node_opts, value=None, placeholder="Ligand A", style={"width": "160px"}),
                                    dcc.Dropdown(id="qlig-int-pair-b", options=node_opts, value=None, placeholder="Ligand B", style={"width": "160px"}),
                                    html.Button("Refresh Candidates", id="qlig-int-refresh-btn", n_clicks=0, type="button", className="md3-btn-secondary"),
                                ],
                            ),
                            html.Div(id="qlig-int-pair-info", className="md3-caption"),
                            dcc.Store(id="qlig-int-candidates-store", data=[]),
                            html.Div(id="qlig-int-candidates", className="md3-intermediate-grid", children=[]),
                            html.Div(
                                style={"display": "flex", "gap": "8px", "flexWrap": "wrap", "alignItems": "center", "marginTop": "10px"},
                                children=[
                                    dcc.Input(
                                        id="qlig-int-custom-smiles",
                                        type="text",
                                        debounce=True,
                                        placeholder="Custom intermediate SMILES (live 2D preview)",
                                        className="md3-input",
                                        style={"flex": "1 1 260px"},
                                    ),
                                    dcc.Input(
                                        id="qlig-int-name",
                                        type="text",
                                        placeholder="Name (auto: int_A_B)",
                                        className="md3-input",
                                        style={"width": "165px"},
                                    ),
                                ],
                            ),
                            html.Div(id="qlig-int-custom-preview", style={"marginTop": "8px"}),
                            html.Div(
                                style={"marginTop": "10px"},
                                children=[
                                    _setting_row(
                                        html,
                                        "Keep direct edge for cycle closure",
                                        "Retain A \u2014 B so A \u2192 Int \u2192 B closes a 3-cycle.",
                                        _toggle(dcc, "qlig-int-keep-direct", True),
                                    ),
                                    _setting_row(
                                        html,
                                        "Include Intermediates in Setup (--intermediates-smi)",
                                        "Write intermediates.smi and pass --intermediates-smi to setup.",
                                        _toggle(dcc, "qlig-include-intermediates", True),
                                        hint_key="qlig.setup.include_intermediates",
                                    ),
                                ],
                            ),
                        ],
                    ),
                    html.Div(
                        className="md3-modal-footer",
                        children=[
                            html.Button(
                                "Cancel",
                                id="qlig-int-modal-cancel-btn",
                                n_clicks=0,
                                type="button",
                                className="md3-btn-ghost",
                                **{"data-md3-close": "true"},
                            ),
                            html.Button("Insert into Map", id="qlig-insert-int-btn", n_clicks=0, type="button", className="md3-btn"),
                        ],
                    ),
                ],
            )
        ],
    )

    return html.Div(
        id="qlig-mode-a-panel",
        children=[
            build_setup_shell(
                [step_inputs, step_map, step_sim, step_cluster],
                review_card,
                shell_id="qlig-setup-shell",
            ),
            intermediate_modal,
        ],
    )


# ---------------------------------------------------------------------------
# Mode B renderer (QligFEP Results on shared v3 Results template)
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


def _triggered_id(ctx: Any) -> str:
    trig = getattr(ctx, "triggered", None) or []
    if not trig:
        return ""
    prop = str(trig[0].get("prop_id", ""))
    return prop.rsplit(".", 1)[0] if "." in prop else prop


def _node_options(network: Optional[Dict[str, Any]]) -> List[Dict[str, str]]:
    return [{"label": n, "value": n} for n in _node_ids(network)]


def _register_reset_view_callback(app: Any, *, prefix: str, graph_id: str, Input: Any, Output: Any, State: Any) -> None:
    """``↺ Reset View`` → re-run + fit Cytoscape layout (new nonce) or bump Plotly ``uirevision``."""
    if cyto is not None:

        @app.callback(
            Output(graph_id, "layout"),
            [Input(prefix + "-reset-view-btn", "n_clicks"), Input(prefix + "-layout-select", "value")],
        )
        def _reset_cytoscape_view(n_clicks: Optional[int], layout_name: Optional[str]) -> Dict[str, Any]:
            return build_reset_layout(layout_name or "cose", n_clicks or 0)

        _reset_cytoscape_view.__name__ = "_reset_view_" + prefix.replace("-", "_")
        return

    @app.callback(
        Output(graph_id, "figure"),
        [Input(prefix + "-reset-view-btn", "n_clicks")],
        [State(graph_id, "figure")],
    )
    def _reset_plotly_view(n_clicks: Optional[int], figure: Optional[Dict[str, Any]]) -> Any:
        return reset_network_figure(figure or {}, n_clicks or 0)

    _reset_plotly_view.__name__ = "_reset_view_" + prefix.replace("-", "_")


_RECOMPUTED_RESULTS_LRU = OrderedDict()  # type: OrderedDict[str, Dict[str, Any]]
_RECOMPUTED_RESULTS_LOCK = threading.Lock()
_RECOMPUTED_RESULTS_MAXSIZE = 32


def clear_recomputed_results_cache() -> None:
    """Clear the server-side recomputed QligFEP results LRU cache."""
    with _RECOMPUTED_RESULTS_LOCK:
        _RECOMPUTED_RESULTS_LRU.clear()


def _recompute(
    payload: Optional[Dict[str, Any]],
    excl_state: Any,
    *,
    estimator: Optional[str] = None,
    auto_equil: Any = None,
    cycle_closure: Optional[str] = None,
) -> Dict[str, Any]:
    base = payload or _empty_project_payload()
    if not base.get("edges") and not base.get("nodes"):
        return dict(base)
    st = excl_state if isinstance(excl_state, dict) else {}
    excl_edges = st.get("edges") or ()
    excl_nodes = st.get("nodes") or ()
    return recompute_with_exclusions(
        base,
        excluded_edges=excl_edges,
        excluded_nodes=excl_nodes,
        estimator=str(estimator or "bar_qfep"),
        auto_equil=toggle_on(auto_equil),
        cycle_closure=str(cycle_closure or "mle"),
    )


_RAW_ENERGY_EXACT_NAMES = frozenset(
    {"energy_table.csv", "energies.npz", "qfep.out", "foreign_bar.json", "FAILED.log"}
)
_RAW_ENERGY_SUFFIXES = (".en", ".fhe")


def _raw_energy_fingerprint(payload: Optional[Mapping[str, Any]]) -> List[Tuple[str, int, int]]:
    """Collect deterministic ``(relpath, mtime_ns, size)`` fingerprints for raw energy files on disk."""
    if not isinstance(payload, Mapping):
        return []
    root_raw = str(payload.get("project_root") or "").strip()
    root_path = Path(root_raw) if root_raw else None
    root_str = str(root_path) if (root_path is not None and root_path.is_dir()) else None

    rep_dirs = []  # type: List[Path]
    seen_dirs = set()
    raw_edges = payload.get("raw_edges")
    if isinstance(raw_edges, Mapping):
        for edge in raw_edges.values():
            if not isinstance(edge, Mapping):
                continue
            for leg_key in ("1.water", "2.protein"):
                leg = edge.get(leg_key)
                if not isinstance(leg, Mapping):
                    continue
                for rep in leg.get("replicates") or ():
                    if not isinstance(rep, Mapping):
                        continue
                    rdir_raw = str(rep.get("rep_dir") or "").strip()
                    if not rdir_raw or rdir_raw in seen_dirs:
                        continue
                    seen_dirs.add(rdir_raw)
                    rdir = Path(rdir_raw)
                    if rdir.is_dir():
                        rep_dirs.append(rdir)

    fingerprints = []  # type: List[Tuple[str, int, int]]
    if rep_dirs:
        for rdir in rep_dirs:
            try:
                with os.scandir(rdir) as it:
                    for entry in it:
                        name = entry.name
                        if name not in _RAW_ENERGY_EXACT_NAMES and not name.endswith(_RAW_ENERGY_SUFFIXES):
                            continue
                        try:
                            if not entry.is_file():
                                continue
                            st = entry.stat()
                        except OSError:
                            continue
                        rel = os.path.relpath(entry.path, root_str) if root_str else entry.path
                        fingerprints.append((rel, int(st.st_mtime_ns), int(st.st_size)))
            except OSError:
                continue
    elif root_str is not None and root_path is not None:
        for leg_name in ("1.water", "2.protein"):
            leg_dir = root_path / leg_name
            if not leg_dir.is_dir():
                continue
            for pattern in (
                "**/energy_table.csv",
                "**/*.en",
                "**/*.fhe",
                "**/energies.npz",
                "**/qfep.out",
                "**/foreign_bar.json",
                "**/FAILED.log",
            ):
                for p in leg_dir.glob(pattern):
                    try:
                        if not p.is_file():
                            continue
                        st = p.stat()
                    except OSError:
                        continue
                    rel = os.path.relpath(str(p), root_str)
                    fingerprints.append((rel, int(st.st_mtime_ns), int(st.st_size)))

    fingerprints.sort()
    return fingerprints


def _recompute_cache_key(
    payload: Optional[Dict[str, Any]],
    excl_state: Any,
    *,
    estimator: Optional[str] = None,
    auto_equil: Any = None,
    cycle_closure: Optional[str] = None,
) -> str:
    st = excl_state if isinstance(excl_state, dict) else {}
    key_obj = {
        "payload": payload or _empty_project_payload(),
        "raw_fingerprint": _raw_energy_fingerprint(payload),
        "excl_edges": sorted(str(x) for x in (st.get("edges") or ())),
        "excl_nodes": sorted(str(x) for x in (st.get("nodes") or ())),
        "estimator": str(estimator or "bar_qfep"),
        "auto_equil": toggle_on(auto_equil),
        "cycle_closure": str(cycle_closure or "mle"),
    }
    return hashlib.sha256(
        json.dumps(key_obj, sort_keys=True, default=str).encode("utf-8")
    ).hexdigest()[:16]


def _compute_or_get_recomputed(
    payload: Optional[Dict[str, Any]],
    excl_state: Any,
    *,
    estimator: Optional[str] = None,
    auto_equil: Any = None,
    cycle_closure: Optional[str] = None,
) -> Tuple[str, Dict[str, Any]]:
    key = _recompute_cache_key(
        payload, excl_state, estimator=estimator, auto_equil=auto_equil, cycle_closure=cycle_closure
    )
    with _RECOMPUTED_RESULTS_LOCK:
        cached = _RECOMPUTED_RESULTS_LRU.get(key)
        if cached is not None:
            _RECOMPUTED_RESULTS_LRU.move_to_end(key)
            return key, cached
    recomputed = _recompute(
        payload, excl_state, estimator=estimator, auto_equil=auto_equil, cycle_closure=cycle_closure
    )
    with _RECOMPUTED_RESULTS_LOCK:
        _RECOMPUTED_RESULTS_LRU[key] = recomputed
        _RECOMPUTED_RESULTS_LRU.move_to_end(key)
        while len(_RECOMPUTED_RESULTS_LRU) > _RECOMPUTED_RESULTS_MAXSIZE:
            _RECOMPUTED_RESULTS_LRU.popitem(last=False)
    return key, recomputed


def _get_recomputed_by_key(
    result_key: Any,
    fallback_payload: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    token = str(result_key or "").split(":", 1)[0].strip()
    if token:
        with _RECOMPUTED_RESULTS_LOCK:
            cached = _RECOMPUTED_RESULTS_LRU.get(token)
            if cached is not None:
                _RECOMPUTED_RESULTS_LRU.move_to_end(token)
                return cached
    base = fallback_payload or _empty_project_payload()
    return dict(base)


_CORR_SUPPORTS_SELECTION = None  # type: Optional[bool]


def _correlation_figure(payload: Dict[str, Any], *, selected_edge: Optional[str], excluded: Sequence[str], **kwargs: Any) -> Any:
    """Call ``build_correlation_figure`` with linked-selection kwargs when the installed version supports them."""
    global _CORR_SUPPORTS_SELECTION
    if _CORR_SUPPORTS_SELECTION is None:
        import inspect

        try:
            params = inspect.signature(build_correlation_figure).parameters
            _CORR_SUPPORTS_SELECTION = "selected_edge" in params and "excluded_ids" in params
        except (TypeError, ValueError):
            _CORR_SUPPORTS_SELECTION = False
    if _CORR_SUPPORTS_SELECTION:
        return build_correlation_figure(payload, selected_edge=selected_edge, excluded_ids=list(excluded), **kwargs)
    return build_correlation_figure(payload, **kwargs)


def _edge_for_node(payload: Dict[str, Any], node_id: str) -> Optional[str]:
    for e in payload.get("edges", []):
        if node_id in (e.get("from"), e.get("to")):
            return e.get("edge_id")
    return None


def resolve_selected_edge_from_trigger(
    trigger_id: str,
    trigger_value: Any,
    payload: Optional[Dict[str, Any]],
) -> Any:
    """Map a click from the map / collection table / correlation plots onto an ``edge_id`` (``None`` clears).

    Returns the string ``"__no_update__"`` when the trigger carries no selection.
    """
    data = payload or {}
    edge_ids = {e.get("edge_id") for e in data.get("edges", [])}
    if trigger_id == "qlig-drawer-close-btn":
        return None if trigger_value else "__no_update__"
    if not trigger_value:
        return "__no_update__"
    candidate = None  # type: Optional[str]
    if trigger_id.startswith("{"):
        try:
            candidate = str(json.loads(trigger_id).get("index"))
        except ValueError:
            candidate = None
    elif isinstance(trigger_value, dict) and "points" in trigger_value:
        pts = trigger_value.get("points") or []
        cd = pts[0].get("customdata") if pts else None
        if isinstance(cd, (list, tuple)):
            cd = cd[0] if cd else None
        candidate = str(cd) if cd is not None else None
        if candidate not in edge_ids and candidate is not None:
            candidate = _edge_for_node(data, candidate)
    elif isinstance(trigger_value, dict):
        candidate = trigger_value.get("edge_id") or trigger_value.get("id") or trigger_value.get("rowId")
        if candidate is None and isinstance(trigger_value.get("data"), dict):
            candidate = trigger_value["data"].get("edge_id")
    if candidate is None or candidate not in edge_ids:
        return "__no_update__"
    return candidate


def _register_mode_b_callbacks(app: Any, dash_mods: Dict[str, Any]) -> None:
    Input = dash_mods["Input"]
    Output = dash_mods["Output"]
    State = dash_mods["State"]
    ALL = dash_mods["ALL"]
    html = dash_mods["html"]
    dcc = dash_mods["dcc"]
    no_update = dash_mods["no_update"]

    @app.callback(
        Output("qlig-project-data-store", "data"),
        [
            Input("md3-project-store", "data"),
            Input("qlig-reload-btn", "n_clicks"),
        ],
        [State("qlig-project-data-store", "data")],
    )
    def _sync_qligfep_from_project_store(
        project_state: Optional[Dict[str, Any]],
        n_reload: Optional[int] = 0,
        current: Optional[Dict[str, Any]] = None,
    ) -> Any:
        trig = _triggered_id(dash_mods["callback_context"])
        wf = str((project_state or {}).get("workflow") or "")
        proj_path = str((project_state or {}).get("resolved_root") or (project_state or {}).get("path") or "")
        if not proj_path and current:
            proj_path = str(current.get("project_root") or "")
        if wf not in ("", "qligfep", "unknown") or not proj_path or not Path(proj_path).is_dir():
            return no_update
        is_reload = trig == "qlig-reload-btn" and bool(n_reload)
        payload = load_qligfep_project(proj_path, use_cache=not is_reload)
        if (
            not is_reload
            and current
            and current.get("project_root") == payload.get("project_root")
            and len(current.get("edges", [])) == len(payload.get("edges", []))
        ):
            return no_update
        return payload

    @app.callback(
        [
            Output("qlig-estimator-select", "options"),
            Output("qlig-estimator-select", "value"),
            Output("qlig-cycles-popover", "children"),
        ],
        [Input("qlig-project-data-store", "data")],
    )
    def _sync_project_metadata(project_payload: Optional[Dict[str, Any]]) -> Tuple[Any, Any, Any]:
        payload = project_payload or _empty_project_payload()
        est_opts, default_est = _estimator_options(payload)
        cycle_items = _build_cycle_popover_items(payload.get("cycles", []), html=html)
        if not cycle_items:
            cycle_items = [html.Span("No cycles in current network.", className="md3-caption")]
        return est_opts, default_est, cycle_items

    @app.callback(
        [
            Output("qlig-modeb-estimator", "options"),
            Output("qlig-modeb-estimator", "value"),
            Output("qlig-auto-equil", "options"),
            Output("qlig-auto-equil", "value"),
        ],
        [Input("qlig-project-data-store", "data")],
    )
    def _sync_modeb_estimator_support(project_payload: Optional[Dict[str, Any]]) -> Tuple[Any, Any, Any, Any]:
        return _modeb_estimator_controls(project_payload)

    @app.callback(
        Output("qlig-result-key-store", "data"),
        [
            Input("qlig-project-data-store", "data"),
            Input("qlig-exclusions-store", "data"),
            Input("qlig-modeb-estimator", "value"),
            Input("qlig-auto-equil", "value"),
            Input("qlig-cycle-closure", "value"),
        ],
    )
    def _compute_qlig_result_key(
        project_payload: Optional[Dict[str, Any]],
        excl_state: Optional[Dict[str, Any]] = None,
        modeb_estimator: Optional[str] = None,
        auto_equil: Any = None,
        cycle_closure: Optional[str] = None,
    ) -> str:
        key, _ = _compute_or_get_recomputed(
            project_payload,
            excl_state,
            estimator=modeb_estimator,
            auto_equil=auto_equil,
            cycle_closure=cycle_closure,
        )
        show_only = 1 if bool((excl_state or {}).get("show_only_excluded")) else 0
        return f"{key}:{show_only}"

    @app.callback(
        Output("qlig-estimator-status", "children"),
        [Input("qlig-result-key-store", "data")],
        [State("qlig-project-data-store", "data")],
    )
    def _update_estimator_status_badge(
        result_key: Optional[str],
        project_payload: Optional[Dict[str, Any]] = None,
    ) -> str:
        recomputed = _get_recomputed_by_key(result_key, project_payload)
        return _format_estimator_badge(recomputed)

    @app.callback(
        Output("qlig-highlighted-cycle-store", "data"),
        [
            Input({"type": "qlig-cycle-pick", "index": ALL}, "n_clicks"),
            Input("qlig-project-data-store", "data"),
        ],
        [State("qlig-highlighted-cycle-store", "data")],
    )
    def _pick_cycle_highlight(
        _clicks: Any,
        _project: Optional[Dict[str, Any]],
        current_idx: Optional[int],
    ) -> Any:
        trig = getattr(dash_mods["callback_context"], "triggered", None) or []
        if not trig:
            return no_update
        prop_id = str(trig[0].get("prop_id") or "")
        comp_id = prop_id.rsplit(".", 1)[0]
        if comp_id == "qlig-project-data-store":
            return None
        if not trig[0].get("value") or not comp_id.startswith("{"):
            return no_update
        try:
            idx = int(json.loads(comp_id).get("index", -1))
        except (TypeError, ValueError):
            return no_update
        if idx < 0 or idx == current_idx:
            return None
        return idx

    @app.callback(
        Output("qlig-flags-store", "data"),
        [Input("qlig-flags-filter", "value")],
    )
    def _sync_flags_store(flags_val: Optional[List[str]]) -> List[str]:
        return list(flags_val or [])

    @app.callback(
        Output("qlig-exclusions-store", "data"),
        [
            Input("qlig-bulk-exclude-btn", "n_clicks"),
            Input("qlig-bulk-restore-btn", "n_clicks"),
            Input("qlig-restore-all-btn", "n_clicks"),
            Input("qlig-show-excluded-btn", "n_clicks"),
            Input("qlig-drawer-exclude-btn", "n_clicks"),
            Input("qlig-project-data-store", "data"),
        ],
        [
            State("qlig-exclusions-store", "data"),
            State("qlig-selected-rows-store", "data"),
            State(SELECTED_EDGE_STORE, "data"),
        ],
    )
    def _manage_exclusions(
        n_bulk_excl: Optional[int],
        n_bulk_rest: Optional[int],
        n_rest_all: Optional[int],
        n_show_excl: Optional[int],
        n_drawer_excl: Optional[int],
        _proj_trig: Optional[Dict[str, Any]],
        excl_state: Optional[Dict[str, Any]],
        selected_rows: Optional[List[str]],
        selected_edge: Optional[str],
    ) -> Any:
        trig_id = _triggered_id(dash_mods["callback_context"])
        cur = dict(excl_state or {"edges": [], "nodes": [], "show_only_excluded": False})
        cur_edges = list(cur.get("edges") or [])
        cur_nodes = list(cur.get("nodes") or [])
        show_only = bool(cur.get("show_only_excluded", False))

        if trig_id == "qlig-project-data-store":
            return {"edges": [], "nodes": [], "show_only_excluded": False}
        if trig_id == "qlig-restore-all-btn" and n_rest_all:
            return {"edges": [], "nodes": [], "show_only_excluded": False}
        if trig_id == "qlig-show-excluded-btn" and n_show_excl:
            return {"edges": cur_edges, "nodes": cur_nodes, "show_only_excluded": not show_only}
        if trig_id == "qlig-bulk-exclude-btn" and n_bulk_excl:
            for eid in selected_rows or []:
                if eid not in cur_edges:
                    cur_edges.append(eid)
            return {"edges": cur_edges, "nodes": cur_nodes, "show_only_excluded": show_only}
        if trig_id == "qlig-bulk-restore-btn" and n_bulk_rest:
            drop = set(selected_rows or [])
            cur_edges = [e for e in cur_edges if e not in drop]
            if not cur_edges:
                show_only = False
            return {"edges": cur_edges, "nodes": cur_nodes, "show_only_excluded": show_only}
        if trig_id == "qlig-drawer-exclude-btn" and n_drawer_excl and selected_edge:
            if selected_edge in cur_edges:
                cur_edges.remove(selected_edge)
            else:
                cur_edges.append(selected_edge)
            if not cur_edges:
                show_only = False
            return {"edges": cur_edges, "nodes": cur_nodes, "show_only_excluded": show_only}
        return no_update

    # --- Perturbation map (updated on computed result key / estimator / label / cycle)
    map_inputs = [
        Input("qlig-estimator-select", "value"),
        Input("qlig-primary-label-select", "value"),
        Input("qlig-highlighted-cycle-store", "data"),
        Input("qlig-result-key-store", "data"),
    ]
    map_states = [State("qlig-layout-select", "value"), State("qlig-project-data-store", "data")]
    if cyto is None:
        map_inputs.extend([Input(SELECTED_EDGE_STORE, "data"), Input("qlig-reset-view-btn", "n_clicks")])
    else:
        map_states.append(State(SELECTED_EDGE_STORE, "data"))

    @app.callback(
        Output("qlig-graph-container", "children"),
        map_inputs,
        map_states,
    )
    def _update_mode_b_map(
        estimator: Optional[str],
        label_mode: Optional[str],
        cycle_idx: Optional[int],
        result_key: Optional[str],
        *rest: Any
    ) -> Any:
        if cyto is None:
            selected, reset_clicks, layout_name, project_payload = rest[0], rest[1], rest[2], rest[3]
        else:
            layout_name, project_payload, selected = rest[0], rest[1], rest[2]
            reset_clicks = 0
        recomputed = _get_recomputed_by_key(result_key, project_payload)
        cycles = recomputed.get("cycles", [])
        highlighted_cycle = (
            cycles[int(cycle_idx)]["cycle"]
            if cycle_idx is not None and 0 <= int(cycle_idx) < len(cycles)
            else None
        )
        return build_perturbation_graph_component(
            recomputed,
            label_mode=label_mode or "calc",
            estimator=estimator or "CCC-BAR",
            highlighted_cycle=highlighted_cycle,
            theme="light",
            component_id=ANALYZE_GRAPH_ID,
            mode="analyze",
            layout_name=layout_name or "cose",
            height="460px",
            selected_edge=selected,
            show_title=False,
            uirevision="qfep-network-reset-{0}".format(int(reset_clicks or 0)),
        )

    if cyto is not None:

        @app.callback(
            Output(ANALYZE_GRAPH_ID, "stylesheet"),
            [Input(SELECTED_EDGE_STORE, "data")],
        )
        def _highlight_selected_edge_on_map(selected: Optional[str]) -> List[Dict[str, Any]]:
            return build_cytoscape_stylesheet(theme="light", mode="analyze", selected_edge=selected)

        @app.callback(
            Output(ANALYZE_GRAPH_ID, "layout"),
            [Input("qlig-reset-view-btn", "n_clicks"), Input("qlig-layout-select", "value")],
        )
        def _reset_analyze_cytoscape(n_clicks: Optional[int], layout_name: Optional[str]) -> Dict[str, Any]:
            return build_reset_layout(layout_name or "cose", n_clicks or 0)

    @app.callback(
        [Output("qlig-primary-card", "style"), Output("qlig-fullscreen-store", "data")],
        [Input("qlig-fullscreen-btn", "n_clicks")],
        [State("qlig-fullscreen-store", "data")],
    )
    def _toggle_map_fullscreen(n_clicks: Optional[int], is_fs: Optional[bool]) -> Tuple[Dict[str, str], bool]:
        if not n_clicks:
            return {}, bool(is_fs)
        nxt = not bool(is_fs)
        if nxt:
            return {
                "position": "fixed",
                "inset": "64px 24px 24px 24px",
                "zIndex": "1120",
                "height": "calc(100vh - 88px)",
            }, True
        return {}, False

    # --- Replicate Allocation Advisor (WP-08)
    @app.callback(
        Output("qlig-allocation-advisor-wrap", "children"),
        [Input("qlig-result-key-store", "data")],
        [State("qlig-project-data-store", "data")],
    )
    def _update_allocation_advisor(
        result_key: Optional[str],
        project_payload: Optional[Dict[str, Any]] = None,
    ) -> Any:
        recomputed = _get_recomputed_by_key(result_key, project_payload)
        advisor = _render_allocation_advisor(recomputed, html=html)
        return getattr(advisor, "children", advisor)

    # --- Summary strip counts, stats, and conditional exclusions segment
    @app.callback(
        [
            Output("qlig-strip-counts", "children"),
            Output("qlig-strip-stats", "children"),
            Output("qlig-exclusions-segment", "style"),
            Output("qlig-exclusions-label", "children"),
            Output("qlig-show-excluded-btn", "children"),
        ],
        [
            Input("qlig-estimator-select", "value"),
            Input("qlig-corr-mode", "value"),
            Input("qlig-result-key-store", "data"),
        ],
        [
            State("qlig-exclusions-store", "data"),
            State("qlig-project-data-store", "data"),
        ],
    )
    def _update_summary_strip(
        estimator: Optional[str],
        corr_mode: Optional[str],
        result_key: Optional[str],
        excl_state: Optional[Dict[str, Any]] = None,
        project_payload: Optional[Dict[str, Any]] = None,
    ) -> Tuple[Any, Any, Dict[str, str], str, str]:
        recomputed = _get_recomputed_by_key(result_key, project_payload)
        edges = recomputed.get("edges", [])
        cnt = _status_counts(edges)
        counts_children = build_summary_count_children(cnt, item_label="edges", prefix="qlig")
        kpis, has_ddg, has_dg = _active_corr_kpis(
            recomputed,
            estimator=estimator or "CCC-BAR",
            corr_mode=corr_mode or "both",
        )
        stat_nodes = build_summary_stat_nodes(
            _summary_stats_from_kpis(kpis),
            has_experimental=(has_ddg or has_dg) and int((kpis or {}).get("n") or 0) >= 2,
        )
        excl_n = sum(1 for e in edges if e.get("active") is False)
        excl_style = {"display": "inline-flex" if excl_n > 0 else "none"}
        excl_label = "\u25b2 {0} excluded from statistics".format(excl_n)
        show_only = bool((excl_state or {}).get("show_only_excluded"))
        show_btn_txt = "Show all" if show_only else "Show"
        return counts_children, stat_nodes, excl_style, excl_label, show_btn_txt

    # --- Collection table, status filter chips, and visible table order
    table_inputs = [
        Input("qlig-estimator-select", "value"),
        Input("qlig-status-filter", "value"),
        Input("qlig-flags-store", "data"),
        Input("qlig-search-input", "value"),
        Input("qlig-result-key-store", "data"),
        Input("qlig-bulk-clear-btn", "n_clicks"),
    ]
    table_states = [
        State("qlig-selected-rows-store", "data"),
        State("qlig-exclusions-store", "data"),
        State("qlig-project-data-store", "data"),
    ]
    if dag is None:
        table_inputs.extend([Input(SELECTED_EDGE_STORE, "data"), Input("qlig-selected-rows-store", "data")])
    else:
        table_states.append(State(SELECTED_EDGE_STORE, "data"))

    @app.callback(
        [
            Output("qlig-table-container", "children"),
            Output("qlig-status-filter", "options"),
            Output("qlig-visible-order-store", "data"),
        ],
        table_inputs,
        table_states,
    )
    def _update_collection_table(
        estimator: Optional[str],
        status_filter: Optional[str],
        flags: Optional[List[str]],
        search_val: Optional[str],
        result_key: Optional[str],
        _clear_clicks: Optional[int],
        *rest: Any
    ) -> Tuple[Any, List[Dict[str, str]], List[str]]:
        if dag is None:
            selected_rows_state, excl_state, project_payload, selected_edge, selected_rows_in = (
                rest[0], rest[1], rest[2], rest[3], rest[4]
            )
            sel_rows = selected_rows_in or selected_rows_state or []
        else:
            selected_rows_state, excl_state, project_payload, selected_edge = (
                rest[0], rest[1], rest[2], rest[3]
            )
            sel_rows = selected_rows_state

        recomputed = _get_recomputed_by_key(result_key, project_payload)
        edges = recomputed.get("edges", [])
        show_only_excl = bool((excl_state or {}).get("show_only_excluded"))
        filtered = _filter_edges_combined(
            edges,
            status_filter=status_filter or "all",
            flags=flags,
            search=search_val or "",
            show_only_excluded=show_only_excl,
        )
        rows = format_edge_triage_rows(filtered, selected_edge=selected_edge, estimator=estimator or "CCC-BAR")
        table = _render_triage_table(rows, html=html, dcc=dcc, selected_edge=selected_edge, selected_rows=sel_rows)
        chip_opts = build_status_filter_options(_status_counts(edges))
        visible_order = [r["edge_id"] for r in rows]
        return table, chip_opts, visible_order

    # --- Bulk selection tracking (AG Grid selectedRows or HTML fallback checkboxes)
    if dag is not None:

        @app.callback(
            [
                Output("qlig-selected-rows-store", "data"),
                Output("qlig-bulk-bar", "style"),
                Output("qlig-bulk-count", "children"),
            ],
            [
                Input("qlig-triage-grid", "selectedRows"),
                Input("qlig-bulk-clear-btn", "n_clicks"),
                Input("qlig-project-data-store", "data"),
            ],
        )
        def _sync_bulk_selection_ag(
            selected_rows: Optional[List[Dict[str, Any]]],
            _clear_clicks: Optional[int],
            _proj: Optional[Dict[str, Any]],
        ) -> Tuple[List[str], Dict[str, str], str]:
            trig_id = _triggered_id(dash_mods["callback_context"])
            if trig_id in ("qlig-bulk-clear-btn", "qlig-project-data-store"):
                return [], {"display": "none"}, "0 selected"
            ids = [str(r["edge_id"]) for r in (selected_rows or []) if isinstance(r, dict) and r.get("edge_id")]
            n = len(ids)
            return ids, {"display": "flex" if n > 0 else "none"}, "{0} selected".format(n)

    else:

        @app.callback(
            [
                Output("qlig-selected-rows-store", "data"),
                Output("qlig-bulk-bar", "style"),
                Output("qlig-bulk-count", "children"),
            ],
            [
                Input({"type": "qlig-row-check", "index": ALL}, "n_clicks"),
                Input("qlig-bulk-clear-btn", "n_clicks"),
                Input("qlig-project-data-store", "data"),
            ],
            [State("qlig-selected-rows-store", "data")],
        )
        def _sync_bulk_selection_html(
            _check_clicks: Any,
            _clear_clicks: Optional[int],
            _proj: Optional[Dict[str, Any]],
            current_ids: Optional[List[str]],
        ) -> Tuple[List[str], Dict[str, str], str]:
            trig = getattr(dash_mods["callback_context"], "triggered", None) or []
            if not trig:
                return no_update, no_update, no_update
            prop_id = str(trig[0].get("prop_id") or "")
            comp_id = prop_id.rsplit(".", 1)[0]
            if comp_id in ("qlig-bulk-clear-btn", "qlig-project-data-store"):
                return [], {"display": "none"}, "0 selected"
            if not trig[0].get("value") or not comp_id.startswith("{"):
                return no_update, no_update, no_update
            try:
                eid = str(json.loads(comp_id).get("index") or "")
            except (TypeError, ValueError):
                return no_update, no_update, no_update
            cur = list(current_ids or [])
            if eid in cur:
                cur.remove(eid)
            elif eid:
                cur.append(eid)
            n = len(cur)
            return cur, {"display": "flex" if n > 0 else "none"}, "{0} selected".format(n)

    # --- Correlation plots (only active when experimental data exists)
    @app.callback(
        [
            Output("qlig-corr-ddg-plot", "figure"),
            Output("qlig-corr-dg-plot", "figure"),
            Output("qlig-corr-ddg-wrap", "style"),
            Output("qlig-corr-dg-wrap", "style"),
        ],
        [
            Input("qlig-estimator-select", "value"),
            Input("qlig-corr-mode", "value"),
            Input("qlig-corr-options", "value"),
            Input("qlig-result-key-store", "data"),
            Input(SELECTED_EDGE_STORE, "data"),
        ],
        [
            State("qlig-exclusions-store", "data"),
            State("qlig-project-data-store", "data"),
        ],
    )
    def _update_mode_b_correlation(
        estimator: Optional[str],
        corr_mode: Optional[str],
        corr_options: Optional[List[str]],
        result_key: Optional[str],
        selected: Optional[str],
        excl_state: Optional[Dict[str, Any]] = None,
        project_payload: Optional[Dict[str, Any]] = None,
    ) -> Tuple[Any, Any, Any, Any]:
        recomputed = _get_recomputed_by_key(result_key, project_payload)
        _, has_ddg, has_dg = _active_corr_kpis(
            recomputed, estimator=estimator or "CCC-BAR", corr_mode=corr_mode or "both"
        )
        if not (has_ddg or has_dg):
            return no_update, no_update, no_update, no_update
        excluded = [e["edge_id"] for e in recomputed.get("edges", []) if e.get("active") is False]
        excl_nodes = list((excl_state or {}).get("nodes") or ())
        opts = set(corr_options or ())
        common = dict(
            estimator=estimator or "CCC-BAR",
            show_ols="ols" in opts,
            show_quadrants="quad" in opts,
            theme="light",
            show_title=False,
            height=340,
        )
        fig_ddg, _ = _correlation_figure(recomputed, kind="ddg", selected_edge=selected, excluded=excluded, **common)
        sel_node = None
        if selected:
            edge_obj = next((e for e in recomputed.get("edges", []) if e.get("edge_id") == selected), None)
            if edge_obj:
                sel_node = edge_obj.get("to")
        fig_dg, _ = _correlation_figure(recomputed, kind="dg", selected_edge=sel_node, excluded=excl_nodes, **common)

        cmode = corr_mode or "both"
        show_ddg = has_ddg and cmode in ("both", "ddg")
        show_dg = has_dg and cmode in ("both", "dg")
        if not show_ddg and not show_dg:
            show_ddg = has_ddg
            show_dg = has_dg
        return (
            fig_ddg,
            fig_dg,
            {"display": "block" if show_ddg else "none"},
            {"display": "block" if show_dg else "none"},
        )

    @app.callback(
        Output("qlig-corr-click-store", "data"),
        [Input("qlig-corr-ddg-plot", "clickData"), Input("qlig-corr-dg-plot", "clickData")],
        [State("qlig-project-data-store", "data")],
    )
    def _capture_corr_click(
        ddg_click: Optional[Dict[str, Any]],
        dg_click: Optional[Dict[str, Any]],
        project_payload: Optional[Dict[str, Any]],
    ) -> Any:
        trig = getattr(dash_mods["callback_context"], "triggered", None) or []
        if not trig:
            return no_update
        prop_id = str(trig[0].get("prop_id") or "")
        comp_id = prop_id.rsplit(".", 1)[0]
        val = trig[0].get("value")
        res = resolve_selected_edge_from_trigger(comp_id, val, project_payload)
        if res == "__no_update__" or res is None:
            return no_update
        return {"edge_id": res, "ts": time.time()}

    # --- Linked selection -> md3-selected-edge-store (map, table, correlation, drawer nav/close)
    map_click = Input(ANALYZE_GRAPH_ID, "tapEdge") if cyto is not None else Input(ANALYZE_GRAPH_ID, "clickData")
    table_click = (
        Input("qlig-triage-grid", "cellClicked") if dag is not None else Input({"type": "qlig-triage-row", "index": ALL}, "n_clicks")
    )
    sel_states = [
        State("qlig-project-data-store", "data"),
        State(SELECTED_EDGE_STORE, "data"),
        State("qlig-visible-order-store", "data"),
    ]
    if dag is not None:
        sel_states.append(State("qlig-triage-grid", "virtualRowData"))

    @app.callback(
        Output(SELECTED_EDGE_STORE, "data"),
        [
            map_click,
            table_click,
            Input("qlig-corr-click-store", "data"),
            Input("qlig-drawer-prev-btn", "n_clicks"),
            Input("qlig-drawer-next-btn", "n_clicks"),
            Input("qlig-drawer-close-btn", "n_clicks"),
            Input("qlig-project-data-store", "data"),
        ],
        sel_states,
    )
    def _select_edge_from_views(*args: Any) -> Any:
        if dag is not None:
            payload, current_edge, visible_order, virtual_rows = args[-4], args[-3], args[-2], args[-1]
        else:
            payload, current_edge, visible_order = args[-3], args[-2], args[-1]
            virtual_rows = None

        trig = getattr(dash_mods["callback_context"], "triggered", None) or []
        if not trig:
            return no_update
        prop_id = str(trig[0].get("prop_id") or "")
        trig_id = prop_id.rsplit(".", 1)[0] if "." in prop_id else prop_id
        value = trig[0].get("value")

        if trig_id == "qlig-project-data-store":
            return None
        if trig_id == "qlig-drawer-close-btn":
            return None if value else no_update
        if trig_id == "qlig-corr-click-store":
            if isinstance(value, dict) and value.get("edge_id"):
                return value["edge_id"]
            return no_update
        if trig_id in ("qlig-drawer-prev-btn", "qlig-drawer-next-btn"):
            if not value:
                return no_update
            order = []  # type: List[str]
            if isinstance(virtual_rows, list) and virtual_rows:
                order = [str(r["edge_id"]) for r in virtual_rows if isinstance(r, dict) and r.get("edge_id")]
            if not order:
                order = [str(eid) for eid in (visible_order or []) if eid]
            if not order:
                order = [str(e["edge_id"]) for e in (payload or {}).get("edges", [])]
            if not order:
                return no_update
            delta = -1 if trig_id == "qlig-drawer-prev-btn" else 1
            if current_edge in order:
                idx = order.index(current_edge)
                return order[(idx + delta) % len(order)]
            return order[0]

        if dag is not None and trig_id == "qlig-triage-grid" and isinstance(value, dict) and not value.get("rowId"):
            row_idx = value.get("rowIndex")
            value = dict(value)
            rows_src = virtual_rows if isinstance(virtual_rows, list) and virtual_rows else None
            if rows_src and isinstance(row_idx, int) and 0 <= row_idx < len(rows_src):
                value["rowId"] = rows_src[row_idx].get("edge_id")
            else:
                edges = (payload or {}).get("edges", [])
                if isinstance(row_idx, int) and 0 <= row_idx < len(edges):
                    value["rowId"] = edges[row_idx].get("edge_id")

        result = resolve_selected_edge_from_trigger(trig_id, value, payload)
        return no_update if result == "__no_update__" else result

    # --- Detail Drawer header, summary & open/close state
    @app.callback(
        [
            Output("qlig-detail-drawer", "className"),
            Output("qlig-drawer-title", "children"),
            Output("qlig-drawer-status-pill", "children"),
            Output("qlig-drawer-reason", "children"),
            Output("qlig-drawer-summary", "children"),
            Output("qlig-drawer-exclude-btn", "children"),
            Output("qlig-drawer-add-closure-btn", "style"),
        ],
        [
            Input(SELECTED_EDGE_STORE, "data"),
            Input("qlig-result-key-store", "data"),
            Input("qlig-estimator-select", "value"),
        ],
        [State("qlig-project-data-store", "data")],
    )
    def _update_detail_drawer_shell(
        selected_edge: Optional[str],
        result_key: Optional[str],
        estimator: Optional[str],
        project_payload: Optional[Dict[str, Any]] = None,
    ) -> Tuple[Any, ...]:
        if not selected_edge:
            return "md3-drawer md3-detail-drawer", "Selection Details", [], "", [], "Exclude", {"display": "none"}
        recomputed = _get_recomputed_by_key(result_key, project_payload)
        edge = next((e for e in recomputed.get("edges", []) if e.get("edge_id") == selected_edge), None)
        if edge is None:
            return "md3-drawer md3-detail-drawer", "Selection Details", [], "", [], "Exclude", {"display": "none"}

        src, dst = edge.get("from", ""), edge.get("to", "")
        title = "{0} \u2192 {1}".format(src, dst)
        grade = str(edge.get("grade") or "MISSING").lower()
        pill_status = "bad" if grade == "failed" else grade
        reason = edge.get("status_reason") or status_reason(edge)
        calc_val, calc_sem = _estimator_calc_sem(edge, estimator or "CCC-BAR")
        exp_val = edge.get("ddg_exp")
        calc_txt = (
            "{0} \u00b1 {1:.2f}".format(format_signed_kcal(calc_val), calc_sem or 0.0)
            if calc_val is not None and math.isfinite(float(calc_val))
            else "\u2014"
        )
        bar_sem_val = edge.get("ddg_bar_analytical_sem")
        if bar_sem_val is not None and math.isfinite(float(bar_sem_val)):
            calc_txt = "{0} (BAR \u03c3 {1:.2f})".format(calc_txt, float(bar_sem_val))
        exp_txt = format_signed_kcal(exp_val)
        err_txt = (
            format_signed_kcal(float(calc_val) - float(exp_val))
            if (
                calc_val is not None
                and exp_val is not None
                and math.isfinite(float(calc_val))
                and math.isfinite(float(exp_val))
            )
            else "\u2014"
        )
        reps_txt = "water {0}/{1} \u00b7 protein {2}/{3}".format(
            edge.get("water_n_valid", 0),
            edge.get("water_n_expected", 0),
            edge.get("protein_n_valid", 0),
            edge.get("protein_n_expected", 0),
        )
        est_used = edge.get("estimator_used") or "\u2014"
        est_stat = edge.get("estimator_status") or ""
        est_txt = "{0} ({1})".format(est_used, est_stat) if est_stat else str(est_used)
        if est_stat in ("unsupported", "no_overlap") and edge.get("estimator_reason"):
            reason = "{0} | {1}".format(reason, edge["estimator_reason"]) if reason else str(edge["estimator_reason"])
        metrics = [
            ("\u0394\u0394G calc", calc_txt),
            ("Exp", exp_txt),
            ("Error", err_txt),
            ("Replicates", reps_txt),
            ("Estimator", est_txt),
        ]
        summary_nodes = [
            html.Div(
                className="md3-stat-readout",
                children=[html.Span(lbl, className="md3-caption"), html.Strong(val)],
            )
            for lbl, val in metrics
        ]
        is_excl = edge.get("active") is False
        show_closure = str(edge.get("grade") or "").upper() in ("BAD", "FAIR", "FAILED", "MISSING")
        pill_key = "SETUP_NOT_RUN" if (edge.get("setup_not_run") and not edge.get("has_outputs")) else edge.get("grade")
        return (
            "md3-drawer md3-detail-drawer is-open",
            title,
            [status_pill(pill_key, html=html)],
            reason,
            summary_nodes,
            "Restore" if is_excl else "Exclude",
            {"display": "inline-flex"} if show_closure else {"display": "none"},
        )

    # --- Lazy Detail Drawer tab body (renders active tab only when drawer is open)
    @app.callback(
        Output("qlig-drawer-tab-body", "children"),
        [
            Input(SELECTED_EDGE_STORE, "data"),
            Input("qlig-drawer-tabs", "value"),
            Input("qlig-project-data-store", "data"),
        ],
    )
    def _update_detail_drawer_tab(
        edge_id: Optional[str],
        active_tab: Optional[str],
        project_payload: Optional[Dict[str, Any]],
    ) -> List[Any]:
        if not edge_id:
            return []
        payload = project_payload or {}
        edge_bundle = payload.get("raw_edges", {}).get(edge_id)
        if not edge_bundle:
            return []
        nodes_lookup = {n["node_id"]: n for n in payload.get("nodes", [])}
        return build_qlig_drawer_tab_body(
            edge_bundle,
            nodes_lookup,
            active_tab=active_tab or "convergence",
            theme="light",
            project_root=payload.get("project_root"),
        )

    @app.callback(
        Output("qlig-drawer-windows-graph-wrap", "children"),
        [Input("qlig-drawer-windows-leg", "value")],
        [State(SELECTED_EDGE_STORE, "data"), State("qlig-project-data-store", "data")],
    )
    def _switch_drawer_windows_leg(
        leg: Optional[str],
        edge_id: Optional[str],
        project_payload: Optional[Dict[str, Any]],
    ) -> Any:
        if not edge_id:
            return no_update
        payload = project_payload or {}
        edge_bundle = payload.get("raw_edges", {}).get(edge_id)
        if not edge_bundle or edge_bundle.get("protocol") == "neq":
            return no_update
        children = build_qlig_drawer_tab_body(
            edge_bundle,
            None,
            active_tab="windows",
            leg=leg or "1.water",
            theme="light",
            project_root=payload.get("project_root"),
        )
        # Last child is qlig-drawer-windows-graph-wrap
        return getattr(children[-1], "children", children)

    # --- Resubmission Dialog (open/close + live CLI/files preview + write script)
    @app.callback(
        [
            Output("qlig-resub-open-store", "data"),
            Output("qlig-resub-modal", "style"),
            Output("qlig-resub-summary", "children"),
            Output("qlig-resub-outpath", "value"),
        ],
        [
            Input("qlig-bulk-resubmit-btn", "n_clicks"),
            Input("qlig-drawer-resubmit-btn", "n_clicks"),
            Input("qlig-resub-close-btn", "n_clicks"),
            Input("qlig-resub-cancel-btn", "n_clicks"),
        ],
        [
            State("qlig-resub-open-store", "data"),
            State("qlig-selected-rows-store", "data"),
            State(SELECTED_EDGE_STORE, "data"),
            State("qlig-project-data-store", "data"),
        ],
    )
    def _manage_resub_modal(
        n_bulk: Optional[int],
        n_drawer: Optional[int],
        n_close: Optional[int],
        n_cancel: Optional[int],
        _cur_state: Optional[Dict[str, Any]],
        selected_rows: Optional[List[str]],
        selected_edge: Optional[str],
        project_payload: Optional[Dict[str, Any]],
    ) -> Tuple[Any, ...]:
        trig_id = _triggered_id(dash_mods["callback_context"])
        if trig_id in ("qlig-resub-close-btn", "qlig-resub-cancel-btn") and (n_close or n_cancel):
            return {"open": False, "edges": []}, {"display": "none"}, no_update, no_update
        edges_to_run = []  # type: List[str]
        if trig_id == "qlig-bulk-resubmit-btn" and n_bulk:
            edges_to_run = list(selected_rows or [])
        elif trig_id == "qlig-drawer-resubmit-btn" and n_drawer and selected_edge:
            edges_to_run = [selected_edge]
        else:
            return no_update, no_update, no_update, no_update
        if not edges_to_run:
            edges_to_run = [e["edge_id"] for e in (project_payload or {}).get("edges", []) if e.get("needs_resubmit")]
        root = str((project_payload or {}).get("project_root") or "")
        out_path = str(Path(root) / "resubmit_selected.sh") if root else "resubmit_selected.sh"
        summary = "{0} edge(s) selected: {1}".format(len(edges_to_run), ", ".join(edges_to_run) or "none")
        return {"open": True, "edges": edges_to_run}, {"display": "flex"}, summary, out_path

    job_runner = getattr(app, "qfep_job_runner", None)

    @app.callback(
        [
            Output("qlig-resub-cli-preview", "children"),
            Output("qlig-resub-files-preview", "children"),
        ],
        [
            Input("qlig-resub-open-store", "data"),
            Input("qlig-resub-strategy", "value"),
            Input("qlig-resub-execution", "value"),
            Input("qlig-resub-legs", "value"),
            Input("qlig-resub-extra-reps", "value"),
            Input("qlig-resub-steps", "value"),
            Input("qlig-resub-walltime", "value"),
            Input("qlig-resub-outpath", "value"),
            Input("qlig-resub-write-btn", "n_clicks"),
        ],
        [State("qlig-project-data-store", "data")],
    )
    def _preview_and_write_resubmit(
        open_state: Optional[Dict[str, Any]],
        strategy: Optional[str],
        execution: Optional[str],
        legs: Optional[List[str]],
        extra_reps: Optional[int],
        steps_raw: Optional[str],
        walltime: Optional[str],
        outpath: Optional[str],
        n_write: Optional[int],
        project_payload: Optional[Dict[str, Any]],
    ) -> Tuple[str, str]:
        edges_to_run = list((open_state or {}).get("edges") or [])
        cli_cmd, files, steps_int, step_mult = _build_resubmit_cli_and_files(
            project_payload,
            edges_to_run,
            strategy=strategy or "failed",
            mode=execution or "slurm",
            legs=legs,
            extra_reps=extra_reps,
            steps_raw=steps_raw,
            walltime=walltime,
            output_path=outpath,
        )
        files_txt = "\n".join(files)
        trig_id = _triggered_id(dash_mods["callback_context"])
        if trig_id == "qlig-resub-write-btn" and n_write:
            if not project_payload or not project_payload.get("project_root"):
                return cli_cmd, "No loaded QligFEP project directory."
            chosen_legs = [str(l) for l in (legs or ("1.water", "2.protein")) if l in ("1.water", "2.protein")]
            if not chosen_legs:
                chosen_legs = ["1.water", "2.protein"]

            def _do_write() -> Dict[str, Any]:
                print("[CLI] " + cli_cmd)
                if set(chosen_legs) == {"1.water", "2.protein"}:
                    return generate_qligfep_resubmit(
                        project_payload,
                        edges_to_run,
                        strategy=strategy or "failed",
                        mode=execution or "slurm",
                        output_path=outpath or None,
                        extra_replicates=int(extra_reps or 2),
                        steps=steps_int,
                        step_multiplier=step_mult,
                        walltime=str(walltime or "").strip() or None,
                        apply_changes=True,
                    )
                from QligFEP.resubmit import ResubmitTarget, build_resubmit_script

                root = Path(project_payload["project_root"])
                targets = []  # type: List[Any]
                for eid in edges_to_run:
                    for leg in chosen_legs:
                        leg_dir = root / leg / eid
                        if leg_dir.is_dir():
                            targets.append(
                                ResubmitTarget(
                                    workflow="qligfep",
                                    directory=leg_dir,
                                    label=eid + " (" + leg + ")",
                                    leg=leg,
                                )
                            )
                out_script = Path(outpath) if outpath else (root / "resubmit_selected.sh")
                return build_resubmit_script(
                    targets,
                    strategy=strategy or "failed",
                    mode=execution or "slurm",
                    output_path=out_script,
                    extra_replicates=int(extra_reps or 2),
                    steps=steps_int,
                    step_multiplier=step_mult,
                    walltime=str(walltime or "").strip() or None,
                    apply_changes=True,
                )

            if job_runner is not None:
                jid = job_runner.submit_callable(
                    "Write resubmit_selected.sh",
                    _do_write,
                    metadata={"workflow": "qligfep", "cli_command": cli_cmd},
                )
                rec = job_runner.wait(jid, timeout=15.0)
                res = rec.result if isinstance(rec.result, dict) else {"script_text": str(rec.error or "Failed")}
            else:
                res = _do_write()
            return cli_cmd, res.get("script_text", files_txt)
        return cli_cmd, files_txt

    @app.callback(
        Output("qlig-report-status", "children"),
        [Input("qlig-export-csv-btn", "n_clicks")],
        [
            State("qlig-result-key-store", "data"),
            State("qlig-project-data-store", "data"),
            State("qlig-exclusions-store", "data"),
            State("qlig-modeb-estimator", "value"),
            State("qlig-auto-equil", "value"),
            State("qlig-cycle-closure", "value"),
        ],
    )
    def _export_qlig_benchmark_csv(
        n_csv: Optional[int],
        result_key: Optional[str] = None,
        project_payload: Optional[Dict[str, Any]] = None,
        excl_state: Optional[Dict[str, Any]] = None,
        modeb_estimator: Optional[str] = None,
        auto_equil: Any = None,
        cycle_closure: Optional[str] = None,
    ) -> Any:
        if not n_csv:
            return no_update
        if result_key:
            recomputed = _get_recomputed_by_key(result_key, project_payload)
        else:
            _, recomputed = _compute_or_get_recomputed(
                project_payload,
                excl_state,
                estimator=modeb_estimator,
                auto_equil=auto_equil,
                cycle_closure=cycle_closure,
            )
        root = Path(str(recomputed.get("project_root") or Path.cwd()))
        out_path = root / "reports" / "qligfep_benchmark_metrics.csv"
        export_benchmark_csv("qligfep", recomputed, output_path=out_path)
        return f"Exported benchmark CSV to {out_path}"


def register_qligfep_callbacks(app: Any) -> None:
    """Register interactive Dash callbacks for QligFEP Mode A & Mode B."""
    dash_mods = get_dash_modules()
    Input = dash_mods["Input"]
    Output = dash_mods["Output"]
    State = dash_mods["State"]
    ALL = dash_mods["ALL"]
    html = dash_mods["html"]
    dcc = dash_mods["dcc"]
    no_update = dash_mods["no_update"]

    _register_mode_b_callbacks(app, dash_mods)

    # ------------------------------------------------------------------ Mode A
    if cyto is not None:

        @app.callback(
            Output("qlig-setup-selection-store", "data"),
            [
                Input(SETUP_GRAPH_ID, "tapNodeData"),
                Input(SETUP_GRAPH_ID, "tapEdgeData"),
                Input("qlig-setup-network-store", "data"),
            ],
            [State("qlig-setup-selection-store", "data")],
        )
        def _handle_setup_map_tap(
            tap_node: Optional[Dict[str, Any]],
            tap_edge: Optional[Dict[str, Any]],
            _network_changed: Optional[Dict[str, Any]],
            cur_sel: Optional[Dict[str, Any]],
        ) -> Dict[str, Any]:
            trig_id = _triggered_id(dash_mods["callback_context"])
            if trig_id == "qlig-setup-network-store":
                return {"nodes": [], "edge": None}
            if trig_id == SETUP_GRAPH_ID:
                # Inspect which property triggered (tapEdgeData vs tapNodeData)
                triggered = getattr(dash_mods["callback_context"], "triggered", None) or []
                prop = str(triggered[0].get("prop_id") or "") if triggered else ""
                if prop.endswith(".tapEdgeData") and isinstance(tap_edge, dict):
                    src = str(tap_edge.get("source") or "")
                    dst = str(tap_edge.get("target") or "")
                    if src and dst:
                        return {"nodes": [src, dst], "edge": {"from": src, "to": dst}}
                if prop.endswith(".tapNodeData") and isinstance(tap_node, dict):
                    nid = str(tap_node.get("id") or "")
                    if nid:
                        prev = [str(n) for n in (cur_sel or {}).get("nodes") or [] if n]
                        if not prev or prev[-1] == nid:
                            new_nodes = [nid]
                        else:
                            new_nodes = [prev[-1], nid]
                        return {"nodes": new_nodes, "edge": None}
            return no_update

    else:

        @app.callback(
            Output("qlig-setup-selection-store", "data"),
            [Input("qlig-setup-network-store", "data")],
        )
        def _reset_setup_selection(_network_changed: Optional[Dict[str, Any]]) -> Dict[str, Any]:
            return {"nodes": [], "edge": None}

    @app.callback(
        [
            Output("qlig-add-edge-btn", "disabled"),
            Output("qlig-del-edge-btn", "disabled"),
            Output("qlig-suggest-int-btn", "disabled"),
            Output("qlig-map-selection-hint", "children"),
        ],
        [
            Input("qlig-setup-selection-store", "data"),
            Input("qlig-edge-from", "value"),
            Input("qlig-edge-to", "value"),
        ],
        [State("qlig-setup-network-store", "data")],
    )
    def _sync_setup_selection_buttons(
        sel_state: Optional[Dict[str, Any]],
        edge_from: Optional[str],
        edge_to: Optional[str],
        network: Optional[Dict[str, Any]],
    ) -> Tuple[bool, bool, bool, str]:
        a, b = _selection_pair(sel_state, edge_from, edge_to)
        edges = list((network or {}).get("edges") or [])
        has_edge = bool(a and b and any({str(e.get("from")), str(e.get("to"))} == {a, b} for e in edges))
        if (sel_state or {}).get("edge") and a and b:
            return (
                True,
                not has_edge,
                False,
                "Selected edge: {0} \u2014 {1}. Use Remove or Suggest Intermediate.".format(a, b),
            )
        if a and b:
            hint = "Selected {0} and {1}. ".format(a, b) + (
                "Edge exists \u2014 click Remove or Suggest Intermediate." if has_edge else "Click Add Edge or Suggest Intermediate."
            )
            return has_edge, not has_edge, False, hint
        nodes_sel = list((sel_state or {}).get("nodes") or [])
        if len(nodes_sel) == 1:
            return (
                True,
                True,
                True,
                "Selected ligand: {0}. Click a second ligand to add an edge.".format(nodes_sel[0]),
            )
        return (
            True,
            True,
            True,
            "",
        )

    map_buttons = {
        "qlig-build-map-btn": "build",
        "qlig-add-edge-btn": "add",
        "qlig-del-edge-btn": "delete",
        "qlig-close-cycles-btn": "close_cycles",
        "qlig-insert-int-btn": "insert",
        "qlig-popover-add-edge-btn": "add_popover",
    }

    @app.callback(
        [
            Output("qlig-setup-network-store", "data"),
            Output("qlig-setup-graph-container", "children"),
            Output(SETUP_GRAPH_PREFIX + "-metrics-badge", "children"),
            Output("qlig-overview-container", "children"),
            Output("qlig-setup-edge-table", "children"),
            Output("qlig-edge-from", "options"),
            Output("qlig-edge-to", "options"),
            Output("qlig-int-pair-a", "options"),
            Output("qlig-int-pair-b", "options"),
            Output("qlig-step-map", "open"),
        ],
        [Input(btn_id, "n_clicks") for btn_id in map_buttons],
        [
            State("qlig-ligands-sdf", "value"),
            State("qlig-param-dir", "value"),
            State("qlig-map-method", "value"),
            State("qlig-edge-from", "value"),
            State("qlig-edge-to", "value"),
            State("qlig-int-pair-a", "value"),
            State("qlig-int-pair-b", "value"),
            State("qlig-int-custom-smiles", "value"),
            State("qlig-int-name", "value"),
            State("qlig-int-keep-direct", "value"),
            State("qlig-setup-network-store", "data"),
            State(SETUP_GRAPH_PREFIX + "-layout-select", "value"),
            State("qlig-setup-selection-store", "data"),
        ],
    )
    def _update_setup_map(*args: Any) -> Tuple[Any, ...]:
        n_btn = len(map_buttons)
        rest = args[n_btn:]
        (
            lig_input,
            param_dir,
            method,
            edge_from,
            edge_to,
            pair_a,
            pair_b,
            int_smiles,
            int_name,
            keep_direct,
            current_network,
            layout_name,
            sel_state,
        ) = rest[:13]
        theme = rest[13] if len(rest) > 13 else "light"
        trig_id = _triggered_id(dash_mods["callback_context"])
        action = map_buttons.get(trig_id)
        if action is None:
            return (no_update,) * 10

        if action == "insert":
            src, dst = pair_a, pair_b
        elif action == "add_popover":
            action = "add"
            src, dst = edge_from, edge_to
        elif action in ("add", "delete"):
            src, dst = _selection_pair(sel_state, edge_from, edge_to)
        else:
            src, dst = edge_from, edge_to

        net, message = apply_setup_map_action(
            current_network,
            action,
            source=src,
            target=dst,
            ligands_input=lig_input,
            param_dir=param_dir,
            method=method or "mcs",
            int_smiles=int_smiles,
            int_name=int_name,
            keep_direct=toggle_on(keep_direct),
        )
        graph = build_perturbation_graph_component(
            net,
            theme=theme or "light",
            component_id=SETUP_GRAPH_ID,
            mode="setup",
            layout_name=layout_name or "cose",
            height="480px",
            show_title=False,
        )
        opts = _node_options(net)
        open_map = True if (action == "build" and bool(net.get("nodes"))) else no_update
        return (
            net,
            [graph],
            render_network_metric_chips(net.get("network_metrics"), html=html),
            [build_ligand_overview_table(net, status_message=message, html=html)],
            [build_setup_edge_table(net, html=html)],
            opts,
            opts,
            opts,
            opts,
            open_map,
        )

    _register_reset_view_callback(
        app, prefix=SETUP_GRAPH_PREFIX, graph_id=SETUP_GRAPH_ID, Input=Input, Output=Output, State=State
    )

    @app.callback(
        [
            Output("qlig-intermediate-modal-backdrop", "style"),
            Output("qlig-int-pair-a", "value"),
            Output("qlig-int-pair-b", "value"),
            Output("qlig-int-modal-open-store", "data"),
        ],
        [
            Input("qlig-suggest-int-btn", "n_clicks"),
            Input("qlig-int-modal-close-btn", "n_clicks"),
            Input("qlig-int-modal-cancel-btn", "n_clicks"),
            Input("qlig-setup-network-store", "data"),
        ],
        [
            State("qlig-setup-selection-store", "data"),
            State("qlig-edge-from", "value"),
            State("qlig-edge-to", "value"),
            State("qlig-int-modal-open-store", "data"),
        ],
    )
    def _toggle_intermediate_modal(
        n_open: Optional[int],
        n_close: Optional[int],
        n_cancel: Optional[int],
        _network_changed: Optional[Dict[str, Any]],
        sel_state: Optional[Dict[str, Any]],
        edge_from: Optional[str],
        edge_to: Optional[str],
        is_open: Optional[bool],
    ) -> Tuple[Any, Any, Any, Any]:
        trig_id = _triggered_id(dash_mods["callback_context"])
        if trig_id == "qlig-suggest-int-btn" and n_open:
            a, b = _selection_pair(sel_state, edge_from, edge_to)
            return {"display": "flex"}, a, b, True
        if trig_id in ("qlig-int-modal-close-btn", "qlig-int-modal-cancel-btn") and (n_close or n_cancel):
            return {"display": "none"}, no_update, no_update, False
        if trig_id == "qlig-setup-network-store" and is_open:
            return {"display": "none"}, no_update, no_update, False
        return no_update, no_update, no_update, no_update

    @app.callback(
        [
            Output("qlig-int-candidates", "children"),
            Output("qlig-int-candidates-store", "data"),
            Output("qlig-int-pair-info", "children"),
        ],
        [
            Input("qlig-int-refresh-btn", "n_clicks"),
            Input("qlig-int-pair-a", "value"),
            Input("qlig-int-pair-b", "value"),
        ],
        [State("qlig-setup-network-store", "data")],
    )
    def _suggest_intermediates(
        _n_clicks: Optional[int],
        pair_a: Optional[str],
        pair_b: Optional[str],
        network: Optional[Dict[str, Any]],
    ) -> Tuple[Any, Any, Any]:
        lookup = _node_lookup(network)
        if not pair_a or not pair_b or pair_a == pair_b or pair_a not in lookup or pair_b not in lookup:
            return [], [], "Pick two different ligands A and B from the map."
        smi_a, smi_b = lookup[pair_a].get("smiles"), lookup[pair_b].get("smiles")
        if not smi_a or not smi_b:
            return [], [], "Both ligands need SMILES to design intermediates."
        direct = compute_pair_similarity(str(smi_a), str(smi_b))
        cands = design_intermediate_compounds(str(smi_a), str(smi_b), name_a=pair_a, name_b=pair_b, max_candidates=4)
        info = "Direct {0} \u2192 {1}: similarity {2:.2f} ({3} MCS atoms, {4}). {5}".format(
            pair_a,
            pair_b,
            direct["score"],
            direct["mcs_atoms"],
            direct["grade"],
            "{0} candidate(s) found.".format(len(cands)) if cands else "No valid intermediates found (RDKit required).",
        )
        return build_intermediate_cards(cands, html=html), cands, info

    @app.callback(
        [Output("qlig-int-custom-smiles", "value"), Output("qlig-int-name", "value")],
        [Input({"type": "qlig-int-use", "index": ALL}, "n_clicks")],
        [State("qlig-int-candidates-store", "data")],
    )
    def _use_candidate(_n_clicks_list: Optional[List[Optional[int]]], candidates: Optional[List[Dict[str, Any]]]) -> Tuple[Any, Any]:
        trig = getattr(dash_mods["callback_context"], "triggered", None) or []
        if not trig or not trig[0].get("value"):
            return no_update, no_update
        try:
            idx = int(json.loads(str(trig[0]["prop_id"]).rsplit(".", 1)[0])["index"])
        except (ValueError, KeyError, TypeError):
            return no_update, no_update
        cands = candidates or []
        if not 0 <= idx < len(cands):
            return no_update, no_update
        return cands[idx]["smiles"], cands[idx].get("name", "")

    @app.callback(
        Output("qlig-int-custom-preview", "children"),
        [
            Input("qlig-int-custom-smiles", "value"),
            Input("qlig-int-pair-a", "value"),
            Input("qlig-int-pair-b", "value"),
        ],
        [State("qlig-setup-network-store", "data")],
    )
    def _preview_custom_intermediate(
        smiles: Optional[str],
        pair_a: Optional[str],
        pair_b: Optional[str],
        network: Optional[Dict[str, Any]],
    ) -> Any:
        lookup = _node_lookup(network)
        smi_a = (lookup.get(pair_a or "") or {}).get("smiles") or ""
        smi_b = (lookup.get(pair_b or "") or {}).get("smiles") or ""
        result = validate_custom_intermediate(smiles or "", smi_a, smi_b)
        return render_custom_intermediate_preview(result, html=html)

    @app.callback(
        [Output("qlig-setup-3d-wrap", "children"), Output("qlig-setup-3d-reset-wrap", "style")],
        [
            Input("qlig-receptor-pdb", "value"),
            Input("qlig-sphere-radius", "value"),
            Input("qlig-sphere-center", "value"),
            Input("qlig-setup-3d-reset-view-btn", "n_clicks"),
        ],
    )
    def _update_setup_3d_preview(
        receptor: Optional[str],
        radius: Optional[float],
        center: Optional[str],
        n_clicks: Optional[int],
    ) -> Tuple[Any, Dict[str, str]]:
        rec_clean = str(receptor or "").strip()
        children = _render_setup_3d_viewer(
            receptor=rec_clean,
            sphere_radius=radius,
            sphere_center=center,
            reset_clicks=n_clicks or 0,
            html=html,
        )
        has_webgl = bool(get_dash_modules().get("dash_molstar"))
        btn_style = {"display": "inline-flex"} if (rec_clean and has_webgl) else {"display": "none"}
        return children, btn_style

    @app.callback(
        [
            Output("qlig-step-inputs-summary", "children"),
            Output("qlig-step-map-summary", "children"),
            Output("qlig-step-sim-summary", "children"),
            Output("qlig-step-cluster-summary", "children"),
            Output("qlig-review-subtitle", "children"),
            Output("qlig-review-rows", "children"),
            Output("qlig-review-issues", "children"),
            Output("qlig-review-cli", "children"),
        ],
        [
            Input("qlig-setup-network-store", "data"),
            Input("qlig-receptor-pdb", "value"),
            Input("qlig-sphere-radius", "value"),
            Input("qlig-ff", "value"),
            Input("qlig-protocol", "value"),
            Input("qlig-replicates", "value"),
            Input("qlig-windows", "value"),
            Input("qlig-temperature", "value"),
            Input("qlig-sampling", "value"),
            Input("qlig-timestep", "value"),
            Input("qlig-hmr", "value"),
            Input("qlig-fast-nonbond", "value"),
            Input("qlig-compact-outputs", "value"),
            Input("qlig-fire-min", "value"),
            Input("qlig-production", "value"),
            Input("qlig-thermostat", "value"),
            Input("qlig-tau-t", "value"),
            Input("qlig-water-radius", "value"),
            Input("qlig-parallel-chains", "value"),
            Input("qlig-lambda-file", "value"),
            Input("qlig-softcore", "value"),
            Input("qlig-include-intermediates", "value"),
            Input("qlig-scratch-dir", "value"),
            Input("qlig-cluster", "value"),
            Input("qlig-output-dir", "value"),
            Input("md3-project-store", "data"),
            Input("qlig-hmr-qatoms", "value"),
        ],
    )
    def _sync_setup_review_and_steps(
        network: Optional[Dict[str, Any]],
        receptor: Optional[str],
        sphere_radius: Optional[float],
        ff: Optional[str],
        protocol: Optional[str],
        replicates: Optional[int],
        windows: Optional[int],
        temperature: Optional[float],
        sampling: Optional[str],
        timestep: Optional[str],
        hmr: Any,
        fast_nb: Any,
        compact: Any,
        fire: Any,
        production: Any,
        thermostat: Optional[str],
        tau_t: Optional[float],
        water_radius: Optional[float],
        parallel_chains: Any,
        lambda_file: Optional[str],
        softcore: Optional[str],
        include_intermediates: Any,
        scratch_dir: Optional[str],
        cluster: Optional[str],
        output_dir: Optional[str],
        project_state_or_dir: Any,
        hmr_qatoms: Any = None,
    ) -> Tuple[Any, ...]:
        proj_dir = (
            str(project_state_or_dir.get("resolved_root") or project_state_or_dir.get("path") or "")
            if isinstance(project_state_or_dir, dict)
            else str(project_state_or_dir or "")
        )
        info = compute_qlig_setup_summary(
            network,
            receptor=receptor,
            sphere_radius=sphere_radius,
            ff=ff,
            protocol=protocol,
            replicates=replicates,
            windows=windows,
            temperature=temperature,
            sampling=sampling,
            timestep=timestep,
            hmr=hmr,
            fast_nonbond=fast_nb,
            compact=compact,
            fire=fire,
            production=production,
            thermostat=thermostat,
            tau_t=tau_t,
            water_radius=water_radius,
            parallel_chains=parallel_chains,
            lambda_file=lambda_file,
            softcore_method=softcore,
            include_intermediates=include_intermediates,
            scratch_dir=scratch_dir,
            cluster=cluster,
            output_dir=output_dir,
            project_dir=proj_dir,
            hmr_qatoms=hmr_qatoms,
        )
        rows_el = [
            html.Div(
                className="md3-review-row",
                children=[
                    html.Span(str(lbl), className="md3-caption"),
                    html.Span(str(val), className="md3-num"),
                ],
            )
            for lbl, val in info["summary_rows"]
        ]
        issue_nodes = [
            html.A(
                "\u25b2 {0}".format(iss["message"]),
                href="#{0}".format(iss["target_id"]),
                className="md3-review-issue",
            )
            for iss in info["issues"]
        ]
        return (
            info["step1_summary"],
            info["step2_summary"],
            info["step3_summary"],
            info["step4_summary"],
            info["subtitle"],
            rows_el,
            issue_nodes,
            info["cli_command"],
        )

    backend = getattr(app, "qfep_hpc_backend", None)
    job_runner = getattr(app, "qfep_job_runner", None)

    @app.callback(
        [Output("qlig-thermostat", "value"), Output("qlig-tau-t", "value")],
        [Input("qlig-timestep", "value")],
    )
    def _sync_qligfep_4fs_thermostat(ts_val: Optional[str]) -> Tuple[Any, Any]:
        if ts_val == "4fs":
            return "csvr", 100.0
        return no_update, no_update

    @app.callback(
        Output("qlig-hmr-qatoms", "value"),
        [Input("qlig-timestep", "value")],
    )
    def _sync_qligfep_4fs_hmr_qatoms(ts_val: Optional[str]) -> Any:
        if ts_val == "4fs":
            return ["on"]
        return no_update

    @app.callback(
        Output("qlig-receptor-pdb", "value"),
        [Input("md3-membrane-result-store", "data")],
    )
    def _apply_membrane_to_qligfep(mem_res: Optional[Dict[str, Any]]) -> Any:
        if isinstance(mem_res, dict) and mem_res.get("pdb_path") and mem_res.get("target_tab") == "qligfep":
            return str(mem_res["pdb_path"])
        return no_update

    @app.callback(
        Output("qlig-submit-trigger-store", "data"),
        [Input("qlig-submit-now-btn", "n_clicks")],
    )
    def _forward_hpc_submit(n_clicks: Optional[int]) -> Any:
        if not n_clicks:
            return no_update
        return int(n_clicks)

    @app.callback(
        [Output("qlig-setup-status", "children"), Output("qlig-review-postwrite", "children")],
        [Input("qlig-write-bundle-btn", "n_clicks"), Input("qlig-submit-trigger-store", "data")],
        [
            State("md3-project-store", "data"),
            State("qlig-output-dir", "value"),
            State("qlig-setup-network-store", "data"),
            State("qlig-ff", "value"),
            State("qlig-protocol", "value"),
            State("qlig-replicates", "value"),
            State("qlig-windows", "value"),
            State("qlig-sampling", "value"),
            State("qlig-timestep", "value"),
            State("qlig-cluster", "value"),
            State("qlig-scratch-dir", "value"),
            State("qlig-sphere-radius", "value"),
            State("qlig-sphere-center", "value"),
            State("qlig-hmr", "value"),
            State("qlig-fast-nonbond", "value"),
            State("qlig-compact-outputs", "value"),
            State("qlig-fire-min", "value"),
            State("qlig-production", "value"),
            State("qlig-thermostat", "value"),
            State("qlig-tau-t", "value"),
            State("qlig-water-radius", "value"),
            State("qlig-parallel-chains", "value"),
            State("qlig-lambda-file", "value"),
            State("qlig-softcore", "value"),
            State("qlig-include-intermediates", "value"),
            State("qlig-temperature", "value"),
            State("qlig-receptor-pdb", "value"),
            State("qlig-param-dir", "value"),
            State("qlig-map-method", "value"),
            State("qlig-cysbonds", "value"),
            State("qlig-wath", "value"),
            State("qlig-hmr-qatoms", "value"),
        ],
    )
    def _export_bundle_callback(
        n_write: Optional[int],
        n_submit_trig: Optional[int],
        project_state_or_dir: Any,
        output_dir: Optional[str],
        network: Optional[Dict[str, Any]],
        ff: Optional[str],
        protocol: Optional[str],
        replicates: Optional[int],
        windows: Optional[int],
        sampling: Optional[str],
        timestep: Optional[str],
        cluster: Optional[str],
        scratch_dir: Optional[str],
        sphere_radius: Optional[float],
        sphere_center: Optional[str],
        hmr: Any,
        fast_nb: Any,
        compact: Any,
        fire: Any,
        production: Any,
        thermostat: Optional[str] = None,
        tau_t: Optional[float] = None,
        water_radius: Optional[float] = None,
        parallel_chains: Any = (),
        lambda_file: Optional[str] = None,
        softcore: Optional[str] = None,
        include_intermediates: Any = (),
        temperature: Optional[float] = 300.0,
        receptor_pdb: Optional[str] = None,
        param_dir: Optional[str] = None,
        map_method: Optional[str] = None,
        cysbonds: Optional[str] = None,
        wath: Optional[float] = None,
        hmr_qatoms: Any = None,
    ) -> Tuple[Any, Any]:
        trig_id = _triggered_id(dash_mods["callback_context"])
        if trig_id not in ("qlig-write-bundle-btn", "qlig-submit-trigger-store") or not (n_write or n_submit_trig):
            return no_update, no_update
        resolved_proj = (
            str(project_state_or_dir.get("resolved_root") or project_state_or_dir.get("path") or "")
            if isinstance(project_state_or_dir, dict)
            else str(project_state_or_dir or "")
        )
        project_dir = str(output_dir or "").strip() or resolved_proj
        if not project_dir:
            return [html.P("\u26a0 Open a workspace or set Output directory first.", className="md3-caption is-warning")], no_update
        net = network or dict(EMPTY_NETWORK)
        if not net.get("edges"):
            return [html.P("\u26a0 Perturbation map has no edges yet.", className="md3-caption is-warning")], no_update
        try:
            parsed_center = _parse_sphere_center(sphere_center)
        except ValueError as exc:
            return [html.P("\u26a0 Export failed: {0}".format(exc), className="md3-caption is-warning")], no_update
        params = {
            "force_field": ff or QLIGFEP_FORCE_FIELD,
            "protocol": protocol or "eq",
            "replicates": int(replicates or 5),
            "windows": int(windows or 11),
            "temperature": float(temperature) if temperature not in (None, "") else 300.0,
            "sampling": sampling or "sigmoidal",
            "cluster": cluster or "ILF",
            "scratch_dir": (scratch_dir or "").strip() or None,
            "sphere_radius": float(sphere_radius) if sphere_radius else 25.0,
            "sphere_center": parsed_center,
            "receptor_pdb": (receptor_pdb or "").strip() or None,
            "param_dir": (param_dir or "").strip() or None,
            "map_method": map_method or None,
            "cysbonds": (cysbonds or "").strip() or None,
            "wath": float(wath) if wath not in (None, "") else None,
        }
        params.update(
            resolve_md_settings(
                hmr=hmr,
                fast_nonbond=fast_nb,
                compact=compact,
                fire=fire,
                production=production,
                timestep_override=timestep,
                thermostat=thermostat,
                tau_t=tau_t,
                water_radius=water_radius,
                parallel_chains=parallel_chains,
                lambda_file=lambda_file,
                softcore_method=softcore,
                include_intermediates=include_intermediates,
                hmr_qatoms=hmr_qatoms,
            )
        )

        def _do_export() -> Dict[str, Any]:
            res = export_qligfep_bundle(project_dir, net, params, dry_run=True)
            for cmd in (res.get("plan") or {}).get("cli_commands") or []:
                print("[CLI] " + cmd)
            return res

        try:
            if job_runner is not None and hasattr(job_runner, "submit_callable"):
                first_cmd = ""
                try:
                    _plan_skip = {
                        "receptor_pdb",
                        "water_pdb",
                        "ligand_files",
                        "param_dir",
                        "map_method",
                    }
                    preview = build_qligfep_setup_plan(project_dir, net, **{k: v for k, v in params.items() if k not in _plan_skip})
                    first_cmd = "; ".join(preview.get("cli_commands") or [])
                except ValueError:
                    first_cmd = ""
                jid = job_runner.submit_callable(
                    "Write QligFEP bundle",
                    _do_export,
                    metadata={"workflow": "qligfep", "cli_command": first_cmd},
                )
                rec = job_runner.wait(jid, timeout=15.0)
                if not isinstance(rec.result, dict):
                    raise OSError(str(rec.error or "Bundle export failed"))
                out = rec.result
            else:
                out = _do_export()
        except (ValueError, OSError) as exc:
            return [html.P("\u26a0 Export failed: {0}".format(exc), className="md3-caption is-warning")], no_update

        env = detect_execution_environment(backend)
        submit_now = trig_id == "qlig-submit-trigger-store" and bool(env["can_submit_now"])
        disp = dispatch_bundle_submission(project_dir, backend=backend, runner=job_runner, submit_now=submit_now)
        status = [
            html.P("Wrote QligFEP bundle to " + out["qfep_project_json"], className="md3-caption"),
            html.P(disp.get("message", ""), className="md3-caption"),
        ]
        if out.get("intermediates_smi"):
            status.append(
                html.P(
                    "Virtual intermediates written to intermediates.smi.",
                    className="md3-caption",
                )
            )
        written_names = [
            "mapping.json",
            "setup_qligfep.sh",
            "submit_all.sh",
            "qfep_project.json",
        ]
        if out.get("intermediates_smi"):
            written_names.append("intermediates.smi")
        submit_cmds = (
            list(disp.get("manual_commands") or [])
            if not disp.get("submitted")
            else ["# Submitted: " + " ".join(disp.get("command") or [])]
        )
        postwrite = _build_review_postwrite_children(
            html=html,
            files_written=written_names,
            submit_commands=submit_cmds,
            bundle_dir=project_dir,
        )
        return status, postwrite

    @app.callback(
        Output("qlig-asrun-graph-container", "children"),
        [
            Input("qlig-setup-results-overlay", "value"),
            Input("qlig-asrun-layout-select", "value"),
            Input("qlig-asrun-reset-view-btn", "n_clicks"),
        ],
        [
            State("qlig-setup-results-payload-store", "data"),
            State("qlig-setup-network-store", "data"),
            State("qlig-setup-node-positions-store", "data"),
        ],
    )
    def _update_asrun_map_overlay(
        overlay_val: Any,
        layout_name: Optional[str],
        n_reset: Optional[int],
        results_payload: Optional[Dict[str, Any]],
        net_payload: Optional[Dict[str, Any]],
        node_positions: Optional[Dict[str, Any]],
    ) -> Any:
        overlay_on = toggle_is_on(overlay_val)
        payload = (results_payload if isinstance(results_payload, dict) and results_payload.get("edges") else net_payload) or dict(EMPTY_NETWORK)
        return [
            build_perturbation_graph_component(
                payload,
                label_mode="calc" if overlay_on else "similarity",
                theme="light",
                component_id="qlig-asrun-graph",
                mode="analyze" if overlay_on else "setup",
                layout_name=layout_name or "cose",
                height="460px",
                show_title=False,
                uirevision="qlig-asrun-reset-{0}".format(int(n_reset or 0)),
                node_positions=node_positions,
            )
        ]

    @app.callback(
        Output({"type": "md3-hook-setup-intent", "index": "qlig"}, "data"),
        [
            Input("qlig-duplicate-new-btn", "n_clicks"),
            Input("qlig-asrun-extend-btn", "n_clicks"),
        ],
        [State("qlig-project-dir-store", "data")],
    )
    def _trigger_qlig_asrun_intent(
        n_dup: Optional[int],
        n_ext: Optional[int],
        proj_dir: Optional[str],
    ) -> Any:
        trig = _triggered_id(dash_mods["callback_context"])
        if trig == "qlig-duplicate-new-btn" and n_dup:
            return {"intent": "duplicate", "source_path": proj_dir or "", "nonce": int(time.time() * 1000)}
        if trig == "qlig-asrun-extend-btn" and n_ext:
            return {"intent": "extend", "source_path": proj_dir or "", "nonce": int(time.time() * 1000)}
        return no_update

    @app.callback(
        [
            Output("qlig-reload-banner", "style"),
            Output("qlig-project-mtime-store", "data"),
        ],
        [
            Input("qlig-mtime-poll", "n_intervals"),
            Input("qlig-project-data-store", "data"),
        ],
        [
            State("qlig-project-data-store", "data"),
            State("qlig-project-mtime-store", "data"),
        ],
    )
    def _manage_reload_banner(
        _n_tick: Optional[int],
        _proj_in: Optional[Dict[str, Any]],
        proj_state: Optional[Dict[str, Any]],
        baseline_mtime: Optional[float],
    ) -> Tuple[Any, Any]:
        trig = _triggered_id(dash_mods["callback_context"])
        root = str(((proj_state or _proj_in) or {}).get("project_root") or "")
        cur_mtime = _project_files_mtime(root)
        if trig == "qlig-project-data-store":
            return {"display": "none"}, cur_mtime
        if trig == "qlig-mtime-poll" and root and cur_mtime > float(baseline_mtime or 0.0) + 1e-6:
            return {"display": "flex", "marginBottom": "8px"}, no_update
        return no_update, no_update

    @app.callback(
        [Output({"type": "md3-hook-setup-intent", "index": "qlig-res"}, "data")],
        [
            Input("qlig-results-extend-btn", "n_clicks"),
            Input("qlig-drawer-add-closure-btn", "n_clicks"),
            Input("qlig-drawer-open-setup-btn", "n_clicks"),
        ],
        [
            State("qlig-project-data-store", "data"),
            State(SELECTED_EDGE_STORE, "data"),
        ],
    )
    def _trigger_qlig_results_extend_intent(
        n_res_ext: Optional[int],
        n_closure: Optional[int],
        n_open_setup: Optional[int],
        proj_payload: Optional[Dict[str, Any]],
        selected_edge: Optional[str],
    ) -> Tuple[Any]:
        trig = _triggered_id(dash_mods["callback_context"])
        root = str((proj_payload or {}).get("project_root") or "")
        if trig == "qlig-results-extend-btn" and n_res_ext:
            return ({"intent": "extend", "source_path": root, "nonce": int(time.time() * 1000)},)
        if trig == "qlig-drawer-add-closure-btn" and n_closure:
            return ({"intent": "extend", "source_path": root, "focus_edge": selected_edge, "nonce": int(time.time() * 1000)},)
        if trig == "qlig-drawer-open-setup-btn" and n_open_setup:
            return ({"intent": "as_run", "source_path": root, "selected_edge": selected_edge, "nonce": int(time.time() * 1000)},)
        return (no_update,)

    @app.callback(
        [Output("qlig-status-filter", "value")],
        [Input({"type": "qlig-strip-chip", "index": ALL}, "n_clicks")],
        [State("qlig-status-filter", "value")],
    )
    def _click_qlig_strip_chip(clicks: Any, cur_status: Optional[str]) -> Tuple[Any]:
        trig = getattr(dash_mods["callback_context"], "triggered", None) or []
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
        [Output({"type": "md3-hook-setup-intent", "index": "qlig-ext"}, "data")],
        [
            Input("qlig-extend-cancel-btn", "n_clicks"),
            Input("qlig-extend-view-results-btn", "n_clicks"),
        ],
    )
    def _trigger_qlig_extend_nav_intent(
        n_cancel: Optional[int],
        n_results: Optional[int],
    ) -> Tuple[Any]:
        trig = _triggered_id(dash_mods["callback_context"])
        if trig == "qlig-extend-cancel-btn" and n_cancel:
            return ({"intent": "as_run", "nonce": int(time.time() * 1000)},)
        if trig == "qlig-extend-view-results-btn" and n_results:
            return ({"intent": "analyze", "nonce": int(time.time() * 1000)},)
        return (no_update,)

    @app.callback(
        [Output("qlig-extend-selection-store", "data")],
        [
            Input("qlig-extend-cytoscape", "tapEdgeData"),
            Input("qlig-extend-cytoscape", "selectedNodeData"),
        ],
        [State("qlig-extend-selection-store", "data")],
    )
    def _sync_extend_selection(
        tap_edge: Optional[Dict[str, Any]],
        sel_nodes: Optional[List[Dict[str, Any]]],
        cur_sel: Optional[Dict[str, Any]],
    ) -> Tuple[Any]:
        trig = _triggered_id(dash_mods["callback_context"])
        cur = dict(cur_sel or {"edge": None, "nodes": []})
        if trig == "qlig-extend-cytoscape" and tap_edge:
            cur["edge"] = tap_edge.get("edge_id") or tap_edge.get("id")
        if sel_nodes is not None:
            cur["nodes"] = [n.get("id") for n in sel_nodes if n.get("id")]
        return (cur,)

    @app.callback(
        [
            Output("qlig-extend-network-store", "data"),
            Output("qlig-extend-suggestions-store", "data"),
            Output("qlig-extend-pair-from", "options"),
            Output("qlig-extend-pair-to", "options"),
            Output("qlig-extend-lig-status", "children"),
            Output("qlig-extend-map-status", "children"),
            Output("qlig-extend-lig-smiles", "value"),
            Output("qlig-extend-lig-name", "value"),
        ],
        [
            Input("qlig-extend-add-lig-btn", "n_clicks"),
            Input("qlig-extend-add-edge-btn", "n_clicks"),
            Input({"type": "qlig-extend-apply-sug", "index": ALL}, "n_clicks"),
            Input("qlig-extend-del-edge-btn", "n_clicks"),
            Input("qlig-extend-suggest-btn", "n_clicks"),
        ],
        [
            State("qlig-extend-network-store", "data"),
            State("qlig-extend-suggestions-store", "data"),
            State("qlig-extend-lig-smiles", "value"),
            State("qlig-extend-lig-name", "value"),
            State("qlig-extend-pair-from", "value"),
            State("qlig-extend-pair-to", "value"),
            State("qlig-extend-selection-store", "data"),
            State("qlig-extend-focus-store", "data"),
            State("qlig-project-dir-store", "data"),
        ],
    )
    def _mutate_extend_map(
        n_add_lig: Optional[int],
        n_add_edge: Optional[int],
        sug_clicks: Any,
        n_del_edge: Optional[int],
        n_suggest: Optional[int],
        net_data: Optional[Dict[str, Any]],
        cur_sugs: Optional[List[Dict[str, Any]]],
        lig_smiles: Optional[str],
        lig_name: Optional[str],
        pair_from: Optional[str],
        pair_to: Optional[str],
        sel_state: Optional[Dict[str, Any]],
        focus_edge: Optional[str],
        project_dir: Optional[str],
    ) -> Tuple[Any, ...]:
        ctx = dash_mods["callback_context"]
        trig = _triggered_id(ctx)
        if not trig:
            return (no_update,) * 8
        net = dict(net_data or EMPTY_NETWORK)
        session_new = list(net.get("session_new_edges") or [])
        new_ligs = list(net.get("new_ligands") or [])
        proj_root = str(project_dir or "")
        sugs = list(cur_sugs or [])
        lig_msg = no_update
        map_msg = no_update
        clr_smiles = no_update
        clr_name = no_update

        if trig == "qlig-extend-add-lig-btn" and n_add_lig:
            smi = str(lig_smiles or "").strip()
            name = str(lig_name or "").strip()
            if not smi:
                return (no_update, no_update, no_update, no_update, "\u26a0 Enter a SMILES string.", no_update, no_update, no_update)
            existing_ids = {str(n.get("node_id") or n.get("name") or "") for n in (net.get("nodes") or [])}
            if not name:
                idx = len(existing_ids) + 1
                while "lig_new_{0}".format(idx) in existing_ids:
                    idx += 1
                name = "lig_new_{0}".format(idx)
            if name in existing_ids:
                return (no_update, no_update, no_update, no_update, "\u26a0 Ligand ID already in map: {0}".format(name), no_update, no_update, no_update)
            val = validate_custom_intermediate(smi, "", "", name=name)
            if not val.get("valid"):
                return (no_update, no_update, no_update, no_update, "\u26a0 Invalid SMILES: {0}".format(val.get("error") or ""), no_update, no_update, no_update)
            has_param = False
            if proj_root and Path(proj_root).is_dir():
                has_param = bool(list(Path(proj_root).glob("**/{0}.lib".format(name))) and list(Path(proj_root).glob("**/{0}.prm".format(name))))
            new_node = {
                "node_id": name,
                "name": name,
                "smiles": val.get("canonical_smiles") or smi,
                "formal_charge": int(val.get("formal_charge") or 0),
                "depiction_uri": val.get("depiction_uri"),
                "param_ready": has_param,
            }
            net["nodes"] = list(net.get("nodes") or []) + [new_node]
            new_ligs.append({"name": name, "smiles": new_node["smiles"], "param_ready": has_param})
            lig_msg = "Added ligand {0} ({1}).".format(name, "params ready" if has_param else "needs parametrization")
            clr_smiles, clr_name = "", ""
            sugs = suggest_cycle_closure_edges(net, max_suggestions=5, focus_edge=focus_edge)

        elif trig == "qlig-extend-add-edge-btn" and n_add_edge:
            if not pair_from or not pair_to or pair_from == pair_to:
                return (no_update, no_update, no_update, no_update, no_update, "\u26a0 Select two distinct ligands.", no_update, no_update)
            net, map_msg = mutate_network_edge(net, "add", pair_from, pair_to)
            session_new.append([pair_from, pair_to])
            sugs = suggest_cycle_closure_edges(net, max_suggestions=5, focus_edge=focus_edge)

        elif trig.startswith("{") and "qlig-extend-apply-sug" in trig:
            if not sug_clicks or not any(sug_clicks):
                return (no_update,) * 8
            try:
                idx = int(json.loads(trig).get("index", -1))
            except (TypeError, ValueError):
                idx = -1
            if 0 <= idx < len(sugs):
                sug = sugs[idx]
                net, map_msg = mutate_network_edge(net, "add", sug["from"], sug["to"])
                session_new.append([sug["from"], sug["to"]])
                sugs = suggest_cycle_closure_edges(net, max_suggestions=5, focus_edge=focus_edge)

        elif trig == "qlig-extend-del-edge-btn" and n_del_edge:
            sel_edge = (sel_state or {}).get("edge")
            if not sel_edge:
                return (no_update, no_update, no_update, no_update, no_update, "\u26a0 Select a newly added edge on the map to remove.", no_update, no_update)
            states = classify_qligfep_edge_states(proj_root, net.get("edges") or [], session_new_edges=session_new)
            st = (states.get(sel_edge) or {}).get("state")
            if st != "new":
                return (no_update, no_update, no_update, no_update, no_update, "\u26a0 Only edges added this session can be removed ({0} is {1}).".format(sel_edge, st or "locked"), no_update, no_update)
            edge_obj = next((e for e in (net.get("edges") or []) if (e.get("edge_id") or "FEP_{0}_{1}".format(e.get("from"), e.get("to"))) == sel_edge), None)
            if edge_obj:
                net, map_msg = mutate_network_edge(net, "remove", edge_obj["from"], edge_obj["to"])
                pair_set = {frozenset((str(edge_obj["from"]), str(edge_obj["to"])))}
                session_new = [p for p in session_new if len(p) >= 2 and frozenset((str(p[0]), str(p[1]))) not in pair_set]
                sugs = suggest_cycle_closure_edges(net, max_suggestions=5, focus_edge=focus_edge)

        elif trig == "qlig-extend-suggest-btn" and n_suggest:
            active_focus = (sel_state or {}).get("edge") or focus_edge
            sugs = suggest_cycle_closure_edges(net, max_suggestions=5, focus_edge=active_focus)
            map_msg = "Refreshed {0} cycle-closure suggestion(s).".format(len(sugs))

        else:
            return (no_update,) * 8

        annotated, _ = _annotate_extend_network(
            proj_root,
            net,
            session_new_edges=session_new,
            new_ligands=new_ligs,
        )
        opts = _node_options(annotated)
        return (annotated, sugs, opts, opts, lig_msg, map_msg, clr_smiles, clr_name)

    @app.callback(
        [
            Output("qlig-extend-graph-container", "children"),
            Output("qlig-extend-suggestions", "children"),
            Output("qlig-extend-edge-table", "children"),
            Output("qlig-extend-legend", "children"),
            Output("qlig-extend-setup-list", "children"),
            Output("qlig-extend-submit-list", "children"),
            Output("qlig-extend-param-warn", "children"),
            Output("qlig-extend-cli-preview", "children"),
            Output("qlig-extend-confirm-wrap", "style"),
            Output("qlig-extend-write-btn", "disabled"),
            Output("qlig-extend-submit-btn", "disabled"),
        ],
        [
            Input("qlig-extend-network-store", "data"),
            Input("qlig-extend-suggestions-store", "data"),
            Input("qlig-extend-layout-select", "value"),
            Input("qlig-extend-reset-view-btn", "n_clicks"),
            Input("qlig-extend-confirm-chk", "value"),
        ],
        [
            State("qlig-project-dir-store", "data"),
            State("qlig-extend-prov-store", "data"),
            State("qlig-setup-node-positions-store", "data"),
            State("qlig-extend-focus-store", "data"),
        ],
    )
    def _refresh_extend_view(
        net_data: Optional[Dict[str, Any]],
        suggestions: Optional[List[Dict[str, Any]]],
        layout_name: Optional[str],
        n_reset: Optional[int],
        confirm_vals: Optional[List[str]],
        project_dir: Optional[str],
        prov: Optional[Dict[str, Any]],
        node_positions: Optional[Dict[str, Any]],
        focus_edge: Optional[str],
    ) -> Tuple[Any, ...]:
        proj_root = str(project_dir or "")
        net = dict(net_data or EMPTY_NETWORK)
        annotated, states = _annotate_extend_network(
            proj_root,
            net,
            session_new_edges=net.get("session_new_edges") or (),
            new_ligands=net.get("new_ligands") or (),
        )
        default_cluster = "ILF" if "ILF" in CLUSTER_DICT else next(iter(CLUSTER_DICT))
        plan_data = _build_extend_plan_data(proj_root, annotated, states, prov or {}, default_cluster=default_cluster)
        env_info = detect_execution_environment(backend)
        parts = _render_extend_plan_card_children(
            plan_data,
            html=html,
            dcc=dcc,
            env_info=env_info,
            checked_vals=confirm_vals,
        )

        counts = {k: 0 for k in _EXTEND_STATE_LABELS}
        for st in states.values():
            key = str(st.get("state") or "missing")
            if key in counts:
                counts[key] += 1
        legend_children = [
            html.Span("{0}: {1}".format(lbl, counts[k]), className="md3-status-pill " + cls)
            for k, (lbl, cls, _) in _EXTEND_STATE_LABELS.items()
        ]
        graph_comp = build_perturbation_graph_component(
            annotated,
            theme="light",
            component_id="qlig-extend-cytoscape",
            mode="extend",
            layout_name=layout_name or "cose",
            height="460px",
            selected_edge=focus_edge,
            show_title=False,
            uirevision="qlig-extend-reset-{0}".format(int(n_reset or 0)),
            node_positions=node_positions,
        )
        needs_confirm = bool(parts["needs_confirm"])
        confirmed = not needs_confirm or ("ok" in (confirm_vals or []))
        has_work = bool(plan_data.get("setup_edges") or plan_data.get("submit_only_edges"))
        write_disabled = (not confirmed) or (not has_work)
        submit_disabled = write_disabled or (not bool(env_info.get("can_submit_now")))
        return (
            [graph_comp],
            _render_extend_suggestions_list(suggestions or [], html=html, focus_edge=focus_edge),
            [_render_extend_edge_table(annotated, states, html=html)],
            legend_children,
            parts["setup_list"],
            parts["submit_list"],
            [parts["param_warn"]],
            parts["cli_text"],
            {"display": "block" if needs_confirm else "none", "margin": "8px 0"},
            write_disabled,
            submit_disabled,
        )

    @app.callback(
        [Output("qlig-extend-write-status", "children")],
        [
            Input("qlig-extend-write-btn", "n_clicks"),
            Input("qlig-extend-submit-btn", "n_clicks"),
        ],
        [
            State("qlig-project-dir-store", "data"),
            State("qlig-extend-network-store", "data"),
            State("qlig-extend-prov-store", "data"),
            State("qlig-extend-confirm-chk", "value"),
        ],
    )
    def _execute_extend_export(
        n_write: Optional[int],
        n_submit: Optional[int],
        project_dir: Optional[str],
        net_data: Optional[Dict[str, Any]],
        prov: Optional[Dict[str, Any]],
        confirm_vals: Optional[List[str]],
    ) -> Tuple[Any]:
        trig = _triggered_id(dash_mods["callback_context"])
        if trig not in ("qlig-extend-write-btn", "qlig-extend-submit-btn"):
            return (no_update,)
        if trig == "qlig-extend-write-btn" and not n_write:
            return (no_update,)
        if trig == "qlig-extend-submit-btn" and not n_submit:
            return (no_update,)
        proj_root = str(project_dir or "")
        if not proj_root or not Path(proj_root).is_dir():
            return ([html.P("\u26a0 Open an existing QligFEP workspace first.", className="md3-caption is-warning")],)

        net = dict(net_data or EMPTY_NETWORK)
        annotated, states = _annotate_extend_network(
            proj_root,
            net,
            session_new_edges=net.get("session_new_edges") or (),
            new_ligands=net.get("new_ligands") or (),
        )
        default_cluster = "ILF" if "ILF" in CLUSTER_DICT else next(iter(CLUSTER_DICT))
        plan_data = _build_extend_plan_data(proj_root, annotated, states, prov or {}, default_cluster=default_cluster)
        if plan_data["needs_confirm"] and "ok" not in (confirm_vals or []):
            return ([html.P("\u26a0 Confirm inferred parameters or unparametrized ligands first.", className="md3-caption is-warning")],)

        target_keys = [
            e.get("edge_id") or "FEP_{0}_{1}".format(e.get("from"), e.get("to"))
            for e in (plan_data.get("setup_edges") or []) + (plan_data.get("submit_only_edges") or [])
        ]
        if not target_keys:
            return ([html.P("\u26a0 No New, Missing, or Set-up-not-run edges queued.", className="md3-caption is-warning")],)

        try:
            res = export_qligfep_extension(
                proj_root,
                annotated,
                target_keys,
                plan_data["setup_params"],
                new_ligands=net.get("new_ligands") or (),
                dry_run=True,
            )
        except (ValueError, OSError) as exc:
            return ([html.P("\u26a0 Extension export refused: {0}".format(exc), className="md3-caption is-warning")],)

        msgs = [
            html.P(
                "\u2713 Wrote {0} and {1} (mapping backup: {2}).".format(
                    Path(res["setup_script"]).name,
                    Path(res["submit_script"]).name,
                    Path(res["mapping_backup"]).name if res.get("mapping_backup") else "none",
                ),
                className="md3-caption",
            )
        ]
        if res.get("intermediates_smi"):
            msgs.append(
                html.P(
                    "New ligands needing parameters written to {0}.".format(Path(res["intermediates_smi"]).name),
                    className="md3-caption",
                )
            )
        if trig == "qlig-extend-submit-btn":
            env = detect_execution_environment(backend)
            sub_name = Path(res["submit_script"]).name
            if env.get("can_submit_now") and backend is not None and hasattr(backend, "execute"):
                backend.execute("bash " + shlex.quote(sub_name), cwd=proj_root)
                msgs.append(html.P("Submitted via " + sub_name, className="md3-caption"))
            else:
                msgs.append(html.P("Run `bash {0}` on your Slurm host to submit missing edges.".format(sub_name), className="md3-caption"))
        return (msgs,)


__all__ = [
    "SIM_TOGGLES",
    "TRIAGE_FILTERS",
    "apply_setup_map_action",
    "build_ag_grid_column_defs",
    "build_intermediate_cards",
    "build_ligand_overview_table",
    "build_qligfep_tab",
    "build_setup_edge_table",
    "compute_qlig_setup_summary",
    "filter_edge_triage_rows",
    "format_edge_triage_rows",
    "load_setup_network_from_project",
    "parse_ligand_input",
    "register_qligfep_callbacks",
    "render_custom_intermediate_preview",
    "resolve_md_settings",
    "toggle_on",
]
