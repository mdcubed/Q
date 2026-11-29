"""QligFEP workbench tab (Setup & Results on the shared v3 template).

``build_qligfep_tab(mode=...)`` renders exactly one mode: the shell re-renders the tab whenever the
global ``md3-mode-switch`` changes, so each mode's callbacks only ever reference IDs that coexist in
the same layout (plus the always-present ``md3-*`` shell stores).
"""

import json
import math
import re
import shlex
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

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
    build_summary_strip,
)
from ..hpc import detect_execution_environment, dispatch_bundle_submission
from ..services.qligfep_service import (
    build_perturbation_network,
    compute_ligand_overview,
    compute_pair_similarity,
    design_intermediate_compounds,
    export_qligfep_bundle,
    generate_qligfep_resubmit,
    insert_intermediate_into_network,
    load_qligfep_project,
    mutate_network_edge,
    preview_restraint_mapping_3d,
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
    "UNSCORED": ("\u25cb Unscored", "is-missing"),
}

SETUP_GRAPH_PREFIX = "qlig-setup"
SETUP_GRAPH_ID = "qlig-setup-cytoscape"
ANALYZE_GRAPH_PREFIX = "qlig"
ANALYZE_GRAPH_ID = "qlig-analyze-graph"
SELECTED_EDGE_STORE = "md3-selected-edge-store"
EMPTY_NETWORK = {"method": "mcs", "nodes": [], "edges": []}  # type: Dict[str, Any]

# (id, label, one-line help, default ON)
SIM_TOGGLES = (
    ("qlig-hmr", "HMR 3.0 fs / 2.5 amu", "Hydrogen mass repartitioning: 3 fs timestep with 2.5 amu hydrogens.", True),
    ("qlig-fast-nonbond", "Fast Nonbonded SIMD", "Q6 vectorized nonbonded kernels (--fast-nonbond on).", True),
    ("qlig-compact-outputs", "Compact Outputs & Archive Logs", "Tar logs, prune .dcd/.en/.re after validated completion.", True),
    ("qlig-fire-min", "FIRE Minimization", "FIRE energy minimization before the first equilibration stage.", False),
    ("qlig-production", "Production Cleanup", "No trajectories; remove .en/.re/dualtop.top once qfep.out exists.", False),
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
        status_text, status_cls = status_pill_parts(e.get("grade"))
        reason = e.get("status_reason") or status_reason(e)
        short_reason = _short_status_reason(reason)
        status_display = "{0} \u00b7 {1}".format(status_text, reason) if reason else status_text
        status_table = "{0} \u00b7 {1}".format(status_text, short_reason) if short_reason else status_text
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
                "needs_resubmit": bool(e.get("needs_resubmit")),
                "active": bool(e.get("active", True)),
                "excluded": not bool(e.get("active", True)),
                "selected": selected_edge is not None and e["edge_id"] == selected_edge,
            }
        )
    return rows


def build_ag_grid_column_defs() -> List[Dict[str, Any]]:
    """Return ``dash-ag-grid`` column definitions for the QligFEP collection table (no horizontal scroll at 1440 px)."""
    num = {"sortable": True, "type": "rightAligned", "cellClass": "md3-num"}
    return [
        {
            "field": "edge_label",
            "headerName": "Edge",
            "checkboxSelection": True,
            "headerCheckboxSelection": True,
            "sortable": True,
            "minWidth": 154,
            "flex": 1.4,
        },
        dict(
            num,
            field="ddg_calc",
            headerName="\u0394\u0394G calc (kcal/mol)",
            headerTooltip="\u0394\u0394G calc \u00b1 SEM (kcal/mol)",
            width=106,
        ),
        dict(
            num,
            field="ddg_exp",
            headerName="Exp (kcal/mol)",
            headerTooltip="\u0394\u0394G exp (kcal/mol)",
            width=72,
        ),
        dict(
            num,
            field="error",
            headerName="Error (kcal/mol)",
            headerTooltip="Error (\u0394\u0394G calc \u2212 \u0394\u0394G exp, kcal/mol)",
            width=72,
        ),
        dict(num, field="hysteresis", headerName="Hysteresis (kcal/mol)", width=96, hide=True),
        dict(num, field="cycle_error", headerName="Cycle error (kcal/mol)", width=96, hide=True),
        {"field": "replicates", "headerName": "Replicates (W \u00b7 P)", "sortable": True, "width": 96, "hide": True},
        {
            "field": "status_table",
            "headerName": "Status",
            "sortable": True,
            "cellClass": "md3-status-cell",
            "tooltipField": "status_display",
            "minWidth": 156,
            "flex": 1.35,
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
        grid_kwargs = dict(
            id="qlig-triage-grid",
            rowData=list(rows),
            columnDefs=build_ag_grid_column_defs(),
            defaultColDef={"resizable": True, "sortable": True, "wrapHeaderText": True, "autoHeaderHeight": True},
            getRowId="params.data.edge_id",
            rowClassRules={"is-excluded": "params.data.excluded", "is-selected": "params.data.selected"},
            dashGridOptions={
                "rowSelection": "multiple",
                "suppressRowClickSelection": True,
                "rowHeight": 32,
                "headerHeight": 42,
                "tooltipShowDelay": 200,
            },
            style={"height": "420px", "width": "100%"},
        )  # type: Dict[str, Any]
        if selected_edge and any(r["edge_id"] == selected_edge for r in rows):
            grid_kwargs["scrollTo"] = {"rowId": selected_edge}
        try:
            return dag.AgGrid(**grid_kwargs)
        except TypeError:  # older dash-ag-grid without scrollTo / getRowId
            for key in ("scrollTo", "getRowId", "rowClassRules"):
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
                        html.Button(
                            "\u2611" if checked else "\u2610",
                            id={"type": "qlig-row-check", "index": eid},
                            n_clicks=0,
                            type="button",
                            className="md3-btn-ghost",
                            title="Toggle row selection for bulk actions",
                            **{"aria-label": "Select row {0}".format(r["edge_label"])},
                        )
                    ),
                    html.Td(
                        html.Button(
                            r["edge_label"],
                            id={"type": "qlig-triage-row", "index": eid},
                            n_clicks=0,
                            type="button",
                            className="md3-btn-ghost md3-row-select",
                            title="Open detail drawer for this edge",
                            **{"aria-label": "Inspect edge {0}".format(r["edge_label"])},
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
    hmr: Any = ("on",),
    fast_nonbond: Any = ("on",),
    compact: Any = ("on",),
    fire: Any = (),
    production: Any = (),
    timestep_override: Optional[str] = "auto",
) -> Dict[str, Any]:
    """Map Simulation Settings toggles onto ``build_qligfep_setup_plan`` keyword arguments."""
    hmr_on = toggle_on(list(hmr) if isinstance(hmr, tuple) else hmr)
    timestep = "3fs" if hmr_on else "2fs"
    if timestep_override and timestep_override != "auto":
        timestep = str(timestep_override)
    return {
        "timestep": timestep,
        "hmr_mass": 2.5 if hmr_on else 0.0,
        "fast_nonbond": toggle_on(list(fast_nonbond) if isinstance(fast_nonbond, tuple) else fast_nonbond),
        "compact_outputs": toggle_on(list(compact) if isinstance(compact, tuple) else compact),
        "minimize": toggle_on(list(fire) if isinstance(fire, tuple) else fire),
        "production": toggle_on(list(production) if isinstance(production, tuple) else production),
    }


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
    """Pre-load an existing ``mapping.json`` (if any) as an annotated Mode A network."""
    if not project_path:
        return dict(EMPTY_NETWORK)
    root = Path(str(project_path))
    mapping = root / "mapping.json"
    if not mapping.is_file():
        return dict(EMPTY_NETWORK)
    try:
        payload = json.loads(mapping.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return dict(EMPTY_NETWORK)
    raw_nodes = payload.get("nodes", [])
    if isinstance(raw_nodes, dict):
        raw_nodes = [dict(v or {}, id=k) for k, v in raw_nodes.items()]
    nodes = []
    for n in raw_nodes:
        if not isinstance(n, dict):
            continue
        nid = str(n.get("id") or n.get("name") or n.get("node_id"))
        nodes.append(
            {
                "id": nid,
                "smiles": n.get("smiles"),
                "formal_charge": int(n.get("formal_charge") or 0),
                "is_intermediate": bool(n.get("is_intermediate")),
            }
        )
    edges = [
        {"from": str(e.get("from")), "to": str(e.get("to"))}
        for e in payload.get("edges", [])
        if isinstance(e, dict) and e.get("from") is not None and e.get("to") is not None
    ]
    net = {"method": str(payload.get("method") or "mapping.json"), "nodes": nodes, "edges": edges}
    return refresh_network_annotations(net, depictions=True)


# ---------------------------------------------------------------------------
# Mode A renderers
# ---------------------------------------------------------------------------


def _eyebrow(html: Any, text: str) -> Any:
    return html.Div(className="md3-eyebrow", children=[html.Span(className="md3-eyebrow-rule"), html.Span(text)])


def _toggle(dcc: Any, component_id: str, on: bool) -> Any:
    return dcc.Checklist(
        id=component_id,
        className="md3-toggle-switch",
        options=[{"label": "", "value": "on"}],
        value=["on"] if on else [],
    )


def _setting_row(html: Any, label: str, help_text: str, control: Any) -> Any:
    return html.Div(
        className="md3-setting-row",
        children=[
            html.Div(
                className="md3-setting-text",
                children=[html.Div(label, className="md3-setting-label"), html.Div(help_text, className="md3-setting-help")],
            ),
            control,
        ],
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
        cards.append(
            html.Div(
                className="md3-intermediate-card",
                children=[
                    img,
                    html.Div(cand.get("name", "int_{0}".format(idx + 1)), className="md3-setting-label"),
                    html.Div(
                        "sim(A, Int) {0:.2f} \u00b7 sim(Int, B) {1:.2f}".format(cand.get("sim_to_a") or 0.0, cand.get("sim_to_b") or 0.0),
                        className="md3-caption",
                    ),
                    html.Div(
                        "direct {0:.2f} \u2192 weakest leg {1:.2f} ({2}{3:.2f})".format(
                            cand.get("direct_sim") or 0.0,
                            cand.get("min_leg_sim") or 0.0,
                            "+" if (gain or 0.0) >= 0 else "\u2212",
                            abs(gain or 0.0),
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


def build_submit_panel(env: Dict[str, Any], *, html: Any = None) -> Any:
    """Smart HPC-vs-local submit action panel (``.md3-submit-panel``)."""
    if html is None:
        html = get_dash_modules()["html"]
    badge_mod = {"direct_slurm": "is-direct", "ssh_slurm": "is-ssh"}.get(str(env.get("mode")), "is-offline")
    return html.Div(
        className="md3-card md3-submit-panel",
        id="qlig-submit-panel",
        children=[
            _eyebrow(html, "Submit"),
            html.Div(
                className="md3-exec-badge " + badge_mod,
                id="qlig-exec-env-badge",
                role="status",
                children=env.get("label", ""),
            ),
            html.P(env.get("description", ""), className="md3-setting-help"),
            html.Button(
                env.get("primary_action_label", "Write Slurm Wrappers & Bundle"),
                id="qlig-submit-primary-btn",
                n_clicks=0,
                className="md3-btn md3-submit-primary",
            ),
            html.Button(
                env.get("secondary_action_label", "Show Manual Submit Commands"),
                id="qlig-export-bundle-btn",
                n_clicks=0,
                className="md3-btn-secondary",
                style={"marginLeft": "8px"},
            ),
            html.Div(
                id="qlig-export-status",
                className="md3-note-rule",
                children=[html.P("Writes mapping.json, setup_qligfep.sh, 1.water/, 2.protein/, submit_all.sh and qfep_project.json.")],
            ),
            html.Pre(id="qlig-submit-instructions", className="md3-copy-block", children=""),
        ],
    )


def _render_mode_a(
    *,
    theme: str,
    html: Any,
    dcc: Any,
    network: Optional[Dict[str, Any]] = None,
    env: Optional[Dict[str, Any]] = None,
) -> Any:
    """Build focused Mode A: 62% map / edge editor / intermediate designer + 38% settings & submit."""
    net = network or dict(EMPTY_NETWORK)
    env_info = env or detect_execution_environment(None)
    node_opts = [{"label": n, "value": n} for n in _node_ids(net)]
    cluster_opts = [{"label": c, "value": c} for c in CLUSTER_DICT]
    default_cluster = "ILF_SERIAL" if "ILF_SERIAL" in CLUSTER_DICT else next(iter(CLUSTER_DICT))
    viewer_spec = build_mol_viewer_spec(theme=theme, sphere_radius=25.0)

    map_card = html.Div(
        className="md3-card",
        children=[
            _eyebrow(html, "1 \u00b7 Ligands & Interactive Perturbation Map"),
            html.Div(
                style={"display": "flex", "gap": "8px", "flexWrap": "wrap", "marginBottom": "10px"},
                children=[
                    dcc.Input(
                        id="qlig-ligands-sdf",
                        type="text",
                        placeholder="Ligand .sdf or .smi path, or SMILES name, SMILES name",
                        className="md3-input",
                        style={"flex": "1 1 260px"},
                    ),
                    dcc.Input(id="qlig-param-dir", type="text", placeholder=".lib/.prm folder", className="md3-input", style={"width": "150px"}),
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
                        style={"width": "170px"},
                    ),
                    html.Button("Build Map", id="qlig-build-map-btn", n_clicks=0, className="md3-btn"),
                ],
            ),
            build_graph_toolbar(SETUP_GRAPH_PREFIX, default_layout="cose", metrics=net.get("network_metrics")),
            html.Div(
                id="qlig-setup-graph-container",
                children=[
                    build_perturbation_graph_component(
                        net,
                        theme=theme,
                        component_id=SETUP_GRAPH_ID,
                        mode="setup",
                        layout_name="cose",
                        height="440px",
                    )
                ],
            ),
            html.Div(
                id="qlig-overview-container",
                className="md3-caption",
                children=[
                    html.P(
                        "Edges are scored live: score = exp(\u22120.1 \u00b7 unmatched heavy atoms) \u00d7 0.6 if the net charge changes."
                        if net.get("nodes")
                        else "Load ligands to build a similarity-scored perturbation map.",
                        className="md3-caption",
                    )
                ],
            ),
        ],
    )

    editor_card = html.Div(
        className="md3-card",
        children=[
            _eyebrow(html, "2 \u00b7 Map Edge Editor"),
            html.P("Add or remove perturbations \u2014 similarity scores, cycles and Min Sim update instantly.", className="md3-setting-help"),
            html.Div(
                style={"display": "flex", "gap": "8px", "flexWrap": "wrap", "alignItems": "center", "marginBottom": "10px"},
                children=[
                    dcc.Dropdown(id="qlig-edge-from", options=node_opts, value=None, placeholder="Source", style={"width": "150px"}),
                    dcc.Dropdown(id="qlig-edge-to", options=node_opts, value=None, placeholder="Target", style={"width": "150px"}),
                    html.Button("+ Add Edge", id="qlig-add-edge-btn", n_clicks=0, className="md3-btn-secondary"),
                    html.Button("\u2212 Remove Edge", id="qlig-del-edge-btn", n_clicks=0, className="md3-btn-secondary"),
                    html.Button(
                        "+ Close Cycles",
                        id="qlig-close-cycles-btn",
                        n_clicks=0,
                        className="md3-btn-secondary",
                        title="Add up to 3 high-similarity edges that close cycles through uncycled ligands",
                    ),
                ],
            ),
            html.Div(id="qlig-setup-edge-table", children=[build_setup_edge_table(net, html=html)]),
        ],
    )

    designer_card = html.Div(
        className="md3-card",
        children=[
            _eyebrow(html, "3 \u00b7 Intermediate Compound Designer"),
            html.P(
                "Bridge a hard perturbation A \u2192 B through an MCS-guided intermediate so both legs score higher than the direct edge.",
                className="md3-setting-help",
            ),
            html.Div(
                style={"display": "flex", "gap": "8px", "flexWrap": "wrap", "alignItems": "center", "marginBottom": "10px"},
                children=[
                    dcc.Dropdown(id="qlig-int-pair-a", options=node_opts, value=None, placeholder="Ligand A", style={"width": "160px"}),
                    dcc.Dropdown(id="qlig-int-pair-b", options=node_opts, value=None, placeholder="Ligand B", style={"width": "160px"}),
                    html.Button("Suggest Intermediates", id="qlig-suggest-int-btn", n_clicks=0, className="md3-btn-secondary"),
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
                        style={"flex": "1 1 280px"},
                    ),
                    dcc.Input(id="qlig-int-name", type="text", placeholder="Name (auto: int_A_B)", className="md3-input", style={"width": "170px"}),
                ],
            ),
            html.Div(id="qlig-int-custom-preview", style={"marginTop": "8px"}),
            html.Div(
                style={"display": "flex", "gap": "12px", "flexWrap": "wrap", "alignItems": "center", "marginTop": "10px"},
                children=[
                    _setting_row(
                        html,
                        "Keep direct edge for cycle closure",
                        "Keeps A \u2014 B so A \u2192 Int \u2192 B closes a 3-membered cycle.",
                        _toggle(dcc, "qlig-int-keep-direct", True),
                    ),
                    html.Button("Insert into Map", id="qlig-insert-int-btn", n_clicks=0, className="md3-btn"),
                ],
            ),
        ],
    )

    protein_details = html.Details(
        className="md3-advanced",
        children=[
            html.Summary("Protein, Sphere & 3D Preview"),
            html.Div(
                style={"display": "flex", "gap": "8px", "flexWrap": "wrap", "margin": "10px 0"},
                children=[
                    dcc.Input(id="qlig-receptor-pdb", type="text", placeholder="receptor.pdb", className="md3-input"),
                    dcc.Input(id="qlig-sphere-center", type="text", placeholder="Center X,Y,Z or ref ligand", className="md3-input"),
                    dcc.Input(id="qlig-sphere-radius", type="number", value=25.0, className="md3-input", style={"width": "90px"}),
                    dcc.Input(id="qlig-cysbonds", type="text", placeholder="Cysbonds (-b)", className="md3-input", style={"width": "140px"}),
                    dcc.Input(id="qlig-wath", type="number", value=1.4, className="md3-input", style={"width": "90px"}),
                ],
            ),
            build_resettable_viewer_header("qlig-setup-3d", title="3D Restraint & Sphere Preview"),
            html.Div(
                id="qlig-setup-3d-wrap",
                children=[build_mol_viewer_component(viewer_spec, theme=theme, component_id="qlig-setup-3d", height="240px")],
            ),
        ],
    )

    toggles = [
        _setting_row(html, label, help_text, _toggle(dcc, tid, default_on))
        for tid, label, help_text, default_on in SIM_TOGGLES
    ]
    settings_card = html.Div(
        className="md3-card",
        children=[
            _eyebrow(html, "Simulation Settings"),
            _setting_row(
                html,
                "Force Field",
                "Ligand + protein parameter set.",
                dcc.Dropdown(
                    id="qlig-ff",
                    options=[{"label": x, "value": x} for x in ("OPLS2015", "OPLS2005", "AMBER14sb")],
                    value="OPLS2015",
                    clearable=False,
                    style={"width": "140px"},
                ),
            ),
            _setting_row(
                html,
                "Protocol",
                "Equilibrium \u03bb-windows (BAR) or NEQ switching.",
                dcc.Dropdown(
                    id="qlig-protocol",
                    options=[{"label": "Equilibrium", "value": "eq"}, {"label": "NEQ Switching", "value": "neq"}],
                    value="eq",
                    clearable=False,
                    style={"width": "140px"},
                ),
            ),
        ]
        + toggles
        + [
            html.Details(
                className="md3-advanced",
                children=[
                    html.Summary("Advanced Overrides"),
                    _setting_row(
                        html,
                        "Cluster profile",
                        "Slurm template used for run*.sh wrappers.",
                        dcc.Dropdown(id="qlig-cluster", options=cluster_opts, value=default_cluster, clearable=False, style={"width": "150px"}),
                    ),
                    _setting_row(
                        html,
                        "\u03bb-windows",
                        "Number of alchemical windows per leg.",
                        dcc.Input(id="qlig-windows", type="number", value=11, min=3, className="md3-input", style={"width": "80px"}),
                    ),
                    _setting_row(
                        html,
                        "Replicates",
                        "Independent seeds per leg.",
                        dcc.Input(id="qlig-replicates", type="number", value=5, min=1, className="md3-input", style={"width": "80px"}),
                    ),
                    _setting_row(
                        html,
                        "\u03bb sampling",
                        "Window spacing schedule.",
                        dcc.Dropdown(
                            id="qlig-sampling",
                            options=[{"label": x, "value": x} for x in ("sigmoidal", "linear", "exponential", "reverse_exponential")],
                            value="sigmoidal",
                            clearable=False,
                            style={"width": "150px"},
                        ),
                    ),
                    _setting_row(
                        html,
                        "Timestep override",
                        "Auto = 3 fs with HMR, 2 fs without.",
                        dcc.Dropdown(
                            id="qlig-timestep",
                            options=[{"label": "Auto", "value": "auto"}] + [{"label": x, "value": x} for x in ("1fs", "2fs", "3fs", "4fs")],
                            value="auto",
                            clearable=False,
                            style={"width": "110px"},
                        ),
                    ),
                    _setting_row(
                        html,
                        "Scratch dir",
                        "Node-local scratch base (blank = cluster default, 'off' disables).",
                        dcc.Input(
                            id="qlig-scratch-dir",
                            type="text",
                            value="",
                            placeholder="/scratch or $TMPDIR",
                            className="md3-input",
                            style={"width": "150px"},
                        ),
                    ),
                ],
            ),
        ],
    )

    return html.Div(
        id="qlig-mode-a-panel",
        className="md3-two-col",
        children=[
            html.Div(className="md3-col-main", children=[map_card, editor_card, designer_card, protein_details]),
            html.Div(className="md3-col-side", children=[settings_card, build_submit_panel(env_info, html=html)]),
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


def _render_mode_b(
    project_payload: Dict[str, Any],
    *,
    theme: str,
    html: Any,
    dcc: Any,
) -> Any:
    """Build QligFEP Results using the shared v3 ``results_layout.py`` template."""
    edges = project_payload.get("edges", [])
    cycles = project_payload.get("cycles", [])
    est_opts, default_est = _estimator_options(project_payload)
    kpis_strip, has_ddg_exp, has_dg_exp = _active_corr_kpis(
        project_payload, estimator=default_est, corr_mode="both"
    )
    has_experimental = has_ddg_exp or has_dg_exp

    summary_strip = build_summary_strip(
        "qlig",
        estimators=est_opts,
        selected_estimator=default_est,
        item_label="edges",
        counts=_status_counts(edges),
        stats=_summary_stats_from_kpis(kpis_strip),
        excluded_count=sum(1 for e in edges if e.get("active") is False),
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
            style={"display": "block" if has_ddg_exp else "none"},
            children=[
                html.Div("\u0394\u0394G calc vs exp", className="md3-caption md3-greek", style={"marginBottom": "4px"}),
                dcc.Graph(id="qlig-corr-ddg-plot", figure=fig_ddg, config=dict(QFEP_GRAPH_CONFIG)),
            ],
        )
        dg_wrap = html.Div(
            id="qlig-corr-dg-wrap",
            style={"display": "block" if has_dg_exp else "none"},
            children=[
                html.Div("\u0394G calc vs exp", className="md3-caption md3-greek", style={"marginBottom": "4px"}),
                dcc.Graph(id="qlig-corr-dg-plot", figure=fig_dg, config=dict(QFEP_GRAPH_CONFIG)),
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
        corr_section = build_correlation_card(
            "qlig",
            title="Correlation",
            has_experimental=False,
            show_mode_toggle=False,
            empty_message="No experimental data",
            empty_action_label="Add CSV",
            empty_action_id="qlig-add-exp-csv-btn",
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

    return html.Div(
        id="qlig-mode-b-panel",
        className="md3-qlig-results",
        children=[
            summary_strip,
            split_section,
            corr_section,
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

    if resolved_mode == "setup":
        network = load_setup_network_from_project(str(proj_path)) if is_qlig_project else dict(EMPTY_NETWORK)
        env = detect_execution_environment(hpc_backend)
        return html.Div(
            id="qlig-tab-root",
            className="md3-qlig-setup",
            children=[
                dcc.Store(id="qlig-setup-network-store", data=network),
                dcc.Store(id="qlig-active-mode-store", data="setup"),
                html.Div(
                    id="qlig-mode-a-wrapper",
                    children=[_render_mode_a(theme=theme, html=html, dcc=dcc, network=network, env=env)],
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
            dcc.Store(id="qlig-client-bridge-store", data=None),
            html.Div(
                id="qlig-mode-b-wrapper",
                children=[_render_mode_b(project_payload, theme=theme, html=html, dcc=dcc)],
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


def _recompute(payload: Optional[Dict[str, Any]], excl_state: Any) -> Dict[str, Any]:
    base = payload or _empty_project_payload()
    if not base.get("edges") and not base.get("nodes"):
        return dict(base)
    st = excl_state if isinstance(excl_state, dict) else {}
    excl_edges = st.get("edges") or ()
    excl_nodes = st.get("nodes") or ()
    return recompute_with_exclusions(base, excluded_edges=excl_edges, excluded_nodes=excl_nodes)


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
        [Input("md3-project-store", "data")],
        [State("qlig-project-data-store", "data")],
    )
    def _sync_qligfep_from_project_store(
        project_state: Optional[Dict[str, Any]],
        current: Optional[Dict[str, Any]] = None,
    ) -> Any:
        wf = str((project_state or {}).get("workflow") or "")
        proj_path = str((project_state or {}).get("resolved_root") or (project_state or {}).get("path") or "")
        if wf not in ("", "qligfep", "unknown") or not proj_path or not Path(proj_path).is_dir():
            return no_update
        payload = load_qligfep_project(proj_path, use_cache=True)
        if (
            current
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

    # --- Perturbation map (updated on data / estimator / label / cycle / exclusions)
    map_inputs = [
        Input("qlig-estimator-select", "value"),
        Input("qlig-primary-label-select", "value"),
        Input("qlig-highlighted-cycle-store", "data"),
        Input("qlig-exclusions-store", "data"),
        Input("qlig-project-data-store", "data"),
    ]
    map_states = [State("qlig-layout-select", "value")]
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
        excl_state: Optional[Dict[str, Any]],
        project_payload: Optional[Dict[str, Any]],
        *rest: Any
    ) -> Any:
        if cyto is None:
            selected, reset_clicks, layout_name = rest[0], rest[1], rest[2]
        else:
            layout_name, selected = rest[0], rest[1]
            reset_clicks = 0
        recomputed = _recompute(project_payload, excl_state)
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
            Input("qlig-exclusions-store", "data"),
            Input("qlig-project-data-store", "data"),
        ],
    )
    def _update_summary_strip(
        estimator: Optional[str],
        corr_mode: Optional[str],
        excl_state: Optional[Dict[str, Any]],
        project_payload: Optional[Dict[str, Any]],
    ) -> Tuple[Any, Any, Dict[str, str], str, str]:
        recomputed = _recompute(project_payload, excl_state)
        edges = recomputed.get("edges", [])
        cnt = _status_counts(edges)
        counts_children = [
            html.Strong("{0} edges".format(cnt["total"])),
            html.Span("\u2715 {0}".format(cnt["bad"]), className="md3-status-pill is-bad"),
            html.Span("\u25b2 {0}".format(cnt["fair"]), className="md3-status-pill is-fair"),
            html.Span("\u25cf {0}".format(cnt["good"]), className="md3-status-pill is-good"),
        ]
        kpis, _, _ = _active_corr_kpis(
            recomputed,
            estimator=estimator or "CCC-BAR",
            corr_mode=corr_mode or "both",
        )
        stat_nodes = []
        for st in _summary_stats_from_kpis(kpis):
            stat_nodes.append(
                html.Span(
                    className="md3-stat-readout",
                    title=st["tooltip"],
                    children=[html.Span(st["label"], className="md3-caption"), html.Strong(st["value"])],
                )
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
        Input("qlig-exclusions-store", "data"),
        Input("qlig-project-data-store", "data"),
        Input("qlig-bulk-clear-btn", "n_clicks"),
    ]
    table_states = [State("qlig-selected-rows-store", "data")]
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
        excl_state: Optional[Dict[str, Any]],
        project_payload: Optional[Dict[str, Any]],
        _clear_clicks: Optional[int],
        *rest: Any
    ) -> Tuple[Any, List[Dict[str, str]], List[str]]:
        if dag is None:
            selected_rows_state, selected_edge, selected_rows_in = rest[0], rest[1], rest[2]
            sel_rows = selected_rows_in or selected_rows_state or []
        else:
            sel_rows, selected_edge = rest[0], rest[1]

        recomputed = _recompute(project_payload, excl_state)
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
            Input("qlig-exclusions-store", "data"),
            Input("qlig-project-data-store", "data"),
            Input(SELECTED_EDGE_STORE, "data"),
        ],
    )
    def _update_mode_b_correlation(
        estimator: Optional[str],
        corr_mode: Optional[str],
        corr_options: Optional[List[str]],
        excl_state: Optional[Dict[str, Any]],
        project_payload: Optional[Dict[str, Any]],
        selected: Optional[str],
    ) -> Tuple[Any, Any, Any, Any]:
        recomputed = _recompute(project_payload, excl_state)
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
        ],
        [
            Input(SELECTED_EDGE_STORE, "data"),
            Input("qlig-exclusions-store", "data"),
            Input("qlig-project-data-store", "data"),
            Input("qlig-estimator-select", "value"),
        ],
    )
    def _update_detail_drawer_shell(
        selected_edge: Optional[str],
        excl_state: Optional[Dict[str, Any]],
        project_payload: Optional[Dict[str, Any]],
        estimator: Optional[str],
    ) -> Tuple[Any, ...]:
        if not selected_edge:
            return "md3-drawer md3-detail-drawer", "Selection Details", [], "", [], "Exclude"
        recomputed = _recompute(project_payload, excl_state)
        edge = next((e for e in recomputed.get("edges", []) if e.get("edge_id") == selected_edge), None)
        if edge is None:
            return "md3-drawer md3-detail-drawer", "Selection Details", [], "", [], "Exclude"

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
        metrics = [
            ("\u0394\u0394G calc", calc_txt),
            ("Exp", exp_txt),
            ("Error", err_txt),
            ("Replicates", reps_txt),
        ]
        summary_nodes = [
            html.Div(
                className="md3-stat-readout",
                children=[html.Span(lbl, className="md3-caption"), html.Strong(val)],
            )
            for lbl, val in metrics
        ]
        is_excl = edge.get("active") is False
        return (
            "md3-drawer md3-detail-drawer is-open",
            title,
            [status_pill(edge.get("grade"), html=html)],
            reason,
            summary_nodes,
            "Restore" if is_excl else "Exclude",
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
        edge_bundle = (project_payload or {}).get("raw_edges", {}).get(edge_id)
        if not edge_bundle or edge_bundle.get("protocol") == "neq":
            return no_update
        children = build_qlig_drawer_tab_body(
            edge_bundle,
            None,
            active_tab="windows",
            leg=leg or "2.protein",
            theme="light",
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

    # --- Clientside bridges to shell Export Figure / Export Report / Experimental Data modals
    if hasattr(app, "clientside_callback"):
        app.clientside_callback(
            """
            function(n_strip, n_drawer, n_rep, n_csv) {
                var ctx = window.dash_clientside && window.dash_clientside.callback_context;
                if (!ctx || !ctx.triggered || !ctx.triggered.length) { return window.dash_clientside.no_update; }
                var trig = ctx.triggered[0];
                if (!trig || !trig.value) { return window.dash_clientside.no_update; }
                var tid = (trig.prop_id || "").split(".")[0];
                if (tid === "qlig-strip-export-report-btn") {
                    var rep = document.getElementById("md3-switcher-export-report-btn");
                    if (rep) { rep.click(); }
                } else if (tid === "qlig-add-exp-csv-btn") {
                    var exp = document.getElementById("md3-switcher-exp-data-btn");
                    if (exp) { exp.click(); }
                } else {
                    var btn = document.querySelector('[id*="md3-export-fig-open"]');
                    if (btn) { btn.click(); }
                }
                return Date.now();
            }
            """,
            Output("qlig-client-bridge-store", "data"),
            [
                Input("qlig-strip-export-fig-btn", "n_clicks"),
                Input("qlig-drawer-export-btn", "n_clicks"),
                Input("qlig-strip-export-report-btn", "n_clicks"),
                Input("qlig-add-exp-csv-btn", "n_clicks"),
            ],
        )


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
    map_buttons = {
        "qlig-build-map-btn": "build",
        "qlig-add-edge-btn": "add",
        "qlig-del-edge-btn": "delete",
        "qlig-close-cycles-btn": "close_cycles",
        "qlig-insert-int-btn": "insert",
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
        ],
    )
    def _update_setup_map(*args: Any) -> Tuple[Any, ...]:
        n_btn = len(map_buttons)
        clicks = args[:n_btn]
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
        ) = rest[:12]
        theme = rest[12] if len(rest) > 12 else "light"
        trig_id = _triggered_id(dash_mods["callback_context"])
        action = map_buttons.get(trig_id)
        if action is None:
            return (no_update,) * 9

        if action == "insert":
            src, dst = pair_a, pair_b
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
            height="440px",
        )
        opts = _node_options(net)
        status_cls = "md3-caption" if not message.startswith("\u26a0") else "md3-caption is-warning"
        return (
            net,
            [graph],
            render_network_metric_chips(net.get("network_metrics"), html=html),
            [html.P(message, className=status_cls)],
            [build_setup_edge_table(net, html=html)],
            opts,
            opts,
            opts,
            opts,
        )

    _register_reset_view_callback(
        app, prefix=SETUP_GRAPH_PREFIX, graph_id=SETUP_GRAPH_ID, Input=Input, Output=Output, State=State
    )

    @app.callback(
        [
            Output("qlig-int-candidates", "children"),
            Output("qlig-int-candidates-store", "data"),
            Output("qlig-int-pair-info", "children"),
        ],
        [Input("qlig-suggest-int-btn", "n_clicks")],
        [
            State("qlig-int-pair-a", "value"),
            State("qlig-int-pair-b", "value"),
            State("qlig-setup-network-store", "data"),
        ],
    )
    def _suggest_intermediates(
        n_clicks: Optional[int],
        pair_a: Optional[str],
        pair_b: Optional[str],
        network: Optional[Dict[str, Any]],
    ) -> Tuple[Any, Any, Any]:
        if not n_clicks:
            return no_update, no_update, no_update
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
    def _use_candidate(n_clicks_list: Optional[List[Optional[int]]], candidates: Optional[List[Dict[str, Any]]]) -> Tuple[Any, Any]:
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
        Output("qlig-setup-3d-wrap", "children"),
        [Input("qlig-setup-3d-reset-view-btn", "n_clicks")],
        [State("qlig-receptor-pdb", "value"), State("qlig-sphere-radius", "value")],
    )
    def _reset_setup_3d(n_clicks: Optional[int], receptor: Optional[str], radius: Optional[float], theme: Optional[str] = "light") -> Any:
        if not n_clicks:
            return no_update
        spec = build_mol_viewer_spec(
            theme=theme or "light",
            receptor_path=receptor or None,
            sphere_radius=float(radius) if radius else 25.0,
        )
        return [
            build_mol_viewer_component(
                reset_mol_viewer_spec(spec, n_clicks),
                theme=theme or "light",
                component_id="qlig-setup-3d",
                height="240px",
            )
        ]

    backend = getattr(app, "qfep_hpc_backend", None)
    job_runner = getattr(app, "qfep_job_runner", None)

    @app.callback(
        [Output("qlig-export-status", "children"), Output("qlig-submit-instructions", "children")],
        [Input("qlig-submit-primary-btn", "n_clicks"), Input("qlig-export-bundle-btn", "n_clicks")],
        [
            State("md3-project-store", "data"),
            State("qlig-setup-network-store", "data"),
            State("qlig-ff", "value"),
            State("qlig-protocol", "value"),
            State("qlig-replicates", "value"),
            State("qlig-windows", "value"),
            State("qlig-sampling", "value"),
            State("qlig-timestep", "value"),
            State("qlig-cluster", "value"),
            State("qlig-scratch-dir", "value"),
            State("qlig-hmr", "value"),
            State("qlig-fast-nonbond", "value"),
            State("qlig-compact-outputs", "value"),
            State("qlig-fire-min", "value"),
            State("qlig-production", "value"),
        ],
    )
    def _export_bundle_callback(
        n_primary: Optional[int],
        n_secondary: Optional[int],
        project_state_or_dir: Any,
        network: Optional[Dict[str, Any]],
        ff: Optional[str],
        protocol: Optional[str],
        replicates: Optional[int],
        windows: Optional[int],
        sampling: Optional[str],
        timestep: Optional[str],
        cluster: Optional[str],
        scratch_dir: Optional[str],
        hmr: Any,
        fast_nb: Any,
        compact: Any,
        fire: Any,
        production: Any,
    ) -> Tuple[Any, Any]:
        trig_id = _triggered_id(dash_mods["callback_context"])
        if trig_id not in ("qlig-submit-primary-btn", "qlig-export-bundle-btn") or not (n_primary or n_secondary):
            return no_update, no_update
        if isinstance(project_state_or_dir, dict):
            project_dir = str(project_state_or_dir.get("resolved_root") or project_state_or_dir.get("path") or "")
        else:
            project_dir = str(project_state_or_dir or "")
        if not project_dir:
            return [html.P("Open or create a project workspace first.")], ""
        net = network or dict(EMPTY_NETWORK)
        if not net.get("edges"):
            return [html.P("The perturbation map has no edges yet \u2014 build or edit the map first.")], ""
        params = {
            "force_field": ff or "OPLS2015",
            "protocol": protocol or "eq",
            "replicates": int(replicates or 5),
            "windows": int(windows or 11),
            "sampling": sampling or "sigmoidal",
            "cluster": cluster or "ILF_SERIAL",
            "scratch_dir": (scratch_dir or "").strip() or None,
        }
        params.update(
            resolve_md_settings(
                hmr=hmr,
                fast_nonbond=fast_nb,
                compact=compact,
                fire=fire,
                production=production,
                timestep_override=timestep,
            )
        )
        try:
            out = export_qligfep_bundle(project_dir, net, params, dry_run=True)
        except (ValueError, OSError) as exc:
            return [html.P("\u26a0 Export failed: {0}".format(exc))], ""
        env = detect_execution_environment(backend)
        submit_now = trig_id == "qlig-submit-primary-btn" and bool(env["can_submit_now"])
        disp = dispatch_bundle_submission(project_dir, backend=backend, runner=job_runner, submit_now=submit_now)
        status = [
            html.P("Exported QligFEP bundle to " + out["qfep_project_json"]),
            html.P(disp.get("message", ""), className="md3-caption"),
        ]
        if out.get("intermediates_smi"):
            status.append(
                html.P(
                    "Virtual intermediates listed in intermediates.smi \u2014 parametrize them before running setup_qligfep.sh.",
                    className="md3-caption",
                )
            )
        instructions = disp.get("instructions", "") if not disp.get("submitted") else "# Submitted: " + " ".join(disp.get("command") or [])
        return status, instructions


__all__ = [
    "SIM_TOGGLES",
    "TRIAGE_FILTERS",
    "apply_setup_map_action",
    "build_ag_grid_column_defs",
    "build_intermediate_cards",
    "build_qligfep_tab",
    "build_setup_edge_table",
    "build_submit_panel",
    "filter_edge_triage_rows",
    "format_edge_triage_rows",
    "load_setup_network_from_project",
    "parse_ligand_input",
    "register_qligfep_callbacks",
    "render_custom_intermediate_preview",
    "resolve_md_settings",
    "toggle_on",
]
