"""QligFEP workbench tab (Mode A: Setup & Smart Submit | Mode B: Triage, CCC & Plots).

``build_qligfep_tab(mode=...)`` renders exactly one mode: the shell re-renders the tab whenever the
global ``md3-mode-switch`` changes, so each mode's callbacks only ever reference IDs that coexist in
the same layout (plus the always-present ``md3-*`` shell stores).
"""

import json
import re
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
from ..hpc import detect_execution_environment, dispatch_bundle_submission
from ..reports import export_benchmark_csv, generate_qligfep_report
from ..services.qligfep_service import (
    QLIGFEP_FORCE_FIELD,
    QLIGFEP_FORCE_FIELDS,
    build_perturbation_network,
    compute_ligand_overview,
    compute_pair_similarity,
    compute_replicate_allocation_advisor,
    design_intermediate_compounds,
    export_qligfep_bundle,
    generate_qligfep_resubmit,
    insert_intermediate_into_network,
    load_qligfep_project,
    mutate_network_edge,
    preview_restraint_mapping_3d,
    recompute_with_exclusions,
    refresh_network_annotations,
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
ANALYZE_GRAPH_PREFIX = "qlig-map"
ANALYZE_GRAPH_ID = "qlig-cytoscape"
SELECTED_EDGE_STORE = "md3-selected-edge-store"
ANALYSIS_SECTIONS = (
    ("qlig-sec-map", "Perturbation Map"),
    ("qlig-sec-triage", "Convergence Triage"),
    ("qlig-sec-deepdive", "Edge Deep-Dive"),
    ("qlig-sec-corr", "\u0394\u0394G and \u0394G Correlation"),
)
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


def triage_filter_options(edges: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Filter chip options with live counts, e.g. ``All 7`` · ``● Good 4`` · ``Excluded 1``."""
    return [
        {"label": "{0} {1}".format(label, len(filter_edge_triage_rows(edges, key))), "value": key}
        for key, label in TRIAGE_FILTERS
    ]


def format_edge_triage_rows(
    edges: Sequence[Dict[str, Any]],
    selected_edge: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Format edge metrics for AG Grid / fallback triage table display (2-decimal ΔΔG, true minus)."""
    rows = []  # type: List[Dict[str, Any]]
    for e in edges:
        status_text, status_cls = status_pill_parts(e.get("grade"))
        rows.append(
            {
                "edge_id": e["edge_id"],
                "from": e["from"],
                "to": e["to"],
                "ddg_bar": "{0} \u00b1 {1:.2f}".format(
                    format_signed_kcal(e.get("ddg_bar")), e.get("ddg_bar_sem") or 0.0
                ),
                "ddg_ccc": "{0} \u00b1 {1:.2f}".format(
                    format_signed_kcal(e.get("ddg_ccc")), e.get("ddg_ccc_sem") or 0.0
                ),
                "ddg_exp": format_signed_kcal(e.get("ddg_exp")),
                "water_reps": "{0}/{1}".format(e.get("water_n_valid", 0), e.get("water_n_expected", 0)),
                "prot_reps": "{0}/{1}".format(e.get("protein_n_valid", 0), e.get("protein_n_expected", 0)),
                "water_hyst": "{0:.2f}".format(e["water_hysteresis"]) if e.get("water_hysteresis") is not None else "\u2014",
                "prot_hyst": "{0:.2f}".format(e["protein_hysteresis"]) if e.get("protein_hysteresis") is not None else "\u2014",
                "worst_ccc": "{0:.2f}".format(e["worst_ccc"]) if e.get("worst_ccc") is not None else "\u2014",
                "consistent": e.get("consistency_status", "unverified"),
                "badge": e.get("badge", "\u25cb Missing"),
                "status": status_text,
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
    """Return ``dash-ag-grid`` column definitions for the QligFEP triage table."""
    num = {"sortable": True, "type": "rightAligned", "cellClass": "md3-num"}
    return [
        {"field": "from", "headerName": "From", "checkboxSelection": True, "headerCheckboxSelection": True, "sortable": True},
        {"field": "to", "headerName": "To", "sortable": True},
        dict(num, field="ddg_bar", headerName="\u0394\u0394G BAR \u00b1 SEM (kcal/mol)"),
        dict(num, field="ddg_ccc", headerName="\u0394\u0394G CCC \u00b1 SEM (kcal/mol)"),
        dict(num, field="ddg_exp", headerName="Exp \u0394\u0394G (kcal/mol)"),
        dict(num, field="water_reps", headerName="Water Reps"),
        dict(num, field="prot_reps", headerName="Prot Reps"),
        dict(num, field="water_hyst", headerName="Water Hyst. (kcal/mol)"),
        dict(num, field="prot_hyst", headerName="Prot Hyst. (kcal/mol)"),
        dict(num, field="worst_ccc", headerName="Worst CCC (kcal/mol)"),
        {"field": "consistent", "headerName": "Input Match", "sortable": True},
        {"field": "status", "headerName": "Status", "sortable": True, "cellClass": "md3-status-cell"},
    ]


def _render_triage_table(rows: Sequence[Dict[str, Any]], *, html: Any, dcc: Any, selected_edge: Optional[str] = None) -> Any:
    """Render ``dash-ag-grid`` when installed or accessible MD³ HTML table fallback."""
    if dag is not None:
        grid_kwargs = dict(
            id="qlig-triage-grid",
            rowData=list(rows),
            columnDefs=build_ag_grid_column_defs(),
            getRowId="params.data.edge_id",
            rowClassRules={"is-excluded": "params.data.excluded", "is-selected": "params.data.selected"},
            dashGridOptions={"rowSelection": "multiple", "suppressRowClickSelection": True, "rowHeight": 32, "headerHeight": 32},
            style={"height": "360px", "width": "100%"},
        )  # type: Dict[str, Any]
        if selected_edge and any(r["edge_id"] == selected_edge for r in rows):
            grid_kwargs["scrollTo"] = {"rowId": selected_edge}
        try:
            return dag.AgGrid(**grid_kwargs)
        except TypeError:  # older dash-ag-grid without scrollTo / getRowId
            for key in ("scrollTo", "getRowId", "rowClassRules"):
                grid_kwargs.pop(key, None)
            return dag.AgGrid(**grid_kwargs)

    header = html.Tr(
        [
            html.Th("Edge"),
            html.Th("\u0394\u0394G BAR \u00b1 SEM (kcal/mol)", className="md3-greek md3-num"),
            html.Th("\u0394\u0394G CCC \u00b1 SEM (kcal/mol)", className="md3-greek md3-num"),
            html.Th("Exp \u0394\u0394G (kcal/mol)", className="md3-greek md3-num"),
            html.Th("Water", className="md3-num"),
            html.Th("Protein", className="md3-num"),
            html.Th("Hyst. W / P (kcal/mol)", className="md3-num"),
            html.Th("Worst CCC (kcal/mol)", className="md3-num"),
            html.Th("Inputs"),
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
        body_rows.append(
            html.Tr(
                className=" ".join(cls),
                children=[
                    html.Td(
                        html.Button(
                            "{0} \u2192 {1}".format(r["from"], r["to"]),
                            id={"type": "qlig-triage-row", "index": r["edge_id"]},
                            n_clicks=0,
                            className="md3-btn-ghost md3-row-select",
                            title="Select this edge in every view",
                            **{"aria-label": "Select edge {0} to {1}".format(r["from"], r["to"])}
                        )
                    ),
                    html.Td(r["ddg_bar"], className="md3-num"),
                    html.Td(r["ddg_ccc"], className="md3-num"),
                    html.Td(r["ddg_exp"], className="md3-num"),
                    html.Td(r["water_reps"], className="md3-num"),
                    html.Td(r["prot_reps"], className="md3-num"),
                    html.Td("{0} / {1}".format(r["water_hyst"], r["prot_hyst"]), className="md3-num"),
                    html.Td(r["worst_ccc"], className="md3-num"),
                    html.Td(r["consistent"]),
                    html.Td(html.Span(r.get("status", ""), className="md3-status-pill " + r.get("status_class", "is-missing"))),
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
    thermostat: Optional[str] = None,
    tau_t: Optional[float] = None,
    water_radius: Optional[float] = None,
    parallel_chains: Any = (),
    lambda_file: Optional[str] = None,
    hrex: Any = (),
    softcore_method: Optional[str] = None,
    include_intermediates: Any = (),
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

    out: Dict[str, Any] = {
        "timestep": timestep,
        "hmr_mass": hmr_mass,
        "fast_nonbond": toggle_on(list(fast_nonbond) if isinstance(fast_nonbond, tuple) else fast_nonbond),
        "compact_outputs": toggle_on(list(compact) if isinstance(compact, tuple) else compact),
        "minimize": toggle_on(list(fire) if isinstance(fire, tuple) else fire),
        "production": toggle_on(list(production) if isinstance(production, tuple) else production),
    }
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
                    _setting_row(
                        html,
                        "Include Intermediates in Setup (--intermediates-smi)",
                        "Write intermediates.smi and pass --intermediates-smi to setup.",
                        _toggle(dcc, "qlig-include-intermediates", True),
                    ),
                    html.Button("Insert into Map", id="qlig-insert-int-btn", n_clicks=0, className="md3-btn"),
                ],
            ),
        ],
    )

    from ..components.home_views import build_membrane_prep_button

    protein_details = html.Details(
        className="md3-advanced",
        children=[
            html.Summary("Protein, Sphere & 3D Preview"),
            html.Div(
                style={"display": "flex", "gap": "8px", "flexWrap": "wrap", "margin": "10px 0"},
                children=[
                    dcc.Input(id="qlig-receptor-pdb", type="text", placeholder="receptor.pdb", className="md3-input"),
                    build_membrane_prep_button("qligfep"),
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
                    options=[{"label": x, "value": x} for x in QLIGFEP_FORCE_FIELDS],
                    value=QLIGFEP_FORCE_FIELD,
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
            _setting_row(
                html,
                "Timestep / HMR",
                "4.0 fs HMR auto-selects CSVR + 100 fs + skin 1.5 A.",
                dcc.Dropdown(
                    id="qlig-timestep",
                    options=[
                        {"label": "Auto (from HMR)", "value": "auto"},
                        {"label": "1.0 fs", "value": "1fs"},
                        {"label": "2.0 fs", "value": "2fs"},
                        {"label": "3.0 fs HMR", "value": "3fs"},
                        {"label": "4.0 fs HMR (CSVR + skin 1.5 A)", "value": "4fs"},
                    ],
                    value="auto",
                    clearable=False,
                    style={"width": "220px"},
                ),
            ),
            _setting_row(
                html,
                "Thermostat",
                "Temperature coupling algorithm (auto CSVR for 4.0 fs HMR).",
                dcc.Dropdown(
                    id="qlig-thermostat",
                    options=[
                        {"label": "berendsen", "value": "berendsen"},
                        {"label": "csvr", "value": "csvr"},
                    ],
                    value="berendsen",
                    clearable=False,
                    style={"width": "140px"},
                ),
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
                    style={"width": "100px"},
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
                        "Water leg radius (\u00c5)",
                        "Optional smaller sphere radius for water leg (--water-radius).",
                        dcc.Input(id="qlig-water-radius", type="number", value=None, min=10.0, step=0.5, placeholder="same", className="md3-input", style={"width": "90px"}),
                    ),
                    _setting_row(
                        html,
                        "\u03bb sampling",
                        "Window spacing schedule.",
                        dcc.Dropdown(
                            id="qlig-sampling",
                            options=[{"label": x, "value": x} for x in ("sigmoidal", "exponential", "linear", "reverse_exponential", "custom")],
                            value="sigmoidal",
                            clearable=False,
                            style={"width": "160px"},
                        ),
                    ),
                    _setting_row(
                        html,
                        "Custom \u03bb-file",
                        "Path to custom lambda schedule (--lambda-file).",
                        dcc.Input(id="qlig-lambda-file", type="text", value="", placeholder="path/to/lambdas.txt", className="md3-input", style={"width": "160px"}),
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
                            style={"width": "140px"},
                        ),
                    ),
                    _setting_row(
                        html,
                        "Parallel Chains",
                        "Run forward & reverse chains concurrently after mid-lambda (--parallel-chains).",
                        _toggle(dcc, "qlig-parallel-chains", False),
                    ),
                    _setting_row(
                        html,
                        "HREX (--hrex)",
                        "Enable Hamiltonian replica exchange driver across lambda windows.",
                        _toggle(dcc, "qlig-hrex", False),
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
# Mode B renderer (results triage inside the 3-region analysis shell)
# ---------------------------------------------------------------------------


def _exclusion_banner_text(n_edges: int, n_nodes: int) -> str:
    parts = []
    if n_edges:
        parts.append("{0} edge{1}".format(n_edges, "" if n_edges == 1 else "s"))
    if n_nodes:
        parts.append("{0} node{1}".format(n_nodes, "" if n_nodes == 1 else "s"))
    return "\u25b2 {0} excluded from these statistics".format(" and ".join(parts)) if parts else ""


def _banner(html: Any, banner_id: str, restore_id: str, text: str) -> Any:
    return html.Div(
        id=banner_id,
        className="md3-card-banner md3-warning-banner",
        role="status",
        style={"display": "flex" if text else "none"},
        children=[
            html.Span(text, id=banner_id + "-text"),
            html.Button(
                "Restore",
                id=restore_id,
                n_clicks=0,
                className="md3-btn-ghost md3-banner-action",
                title="Include every excluded edge and node again",
            ),
        ],
    )


def build_section_index(counts: Dict[str, Optional[int]], *, html: Any = None) -> List[Any]:
    """Anchor links for the sticky section index (``#md3-section-index``) with optional counts."""
    if html is None:
        html = get_dash_modules()["html"]
    links = []
    for sec_id, label in ANALYSIS_SECTIONS:
        children = [html.Span(label, className="md3-section-label")]
        if counts.get(sec_id) is not None:
            children.append(html.Span(str(counts[sec_id]), className="md3-count md3-num"))
        links.append(html.A(children, href="#" + sec_id, className="md3-section-link"))
    return links


def _section_counts(payload: Dict[str, Any]) -> Dict[str, Optional[int]]:
    edges = payload.get("edges", [])
    return {
        "qlig-sec-map": len(edges),
        "qlig-sec-triage": sum(1 for e in edges if e.get("needs_resubmit")),
        "qlig-sec-deepdive": None,
        "qlig-sec-corr": sum(1 for e in edges if e.get("active", True) and e.get("ddg_exp") is not None),
    }


def build_footer_readout_text(payload: Dict[str, Any], kpis: Optional[Dict[str, Any]] = None) -> str:
    """``7 edges · 2 excluded · RMSE 0.84 kcal/mol`` activity-footer readout."""
    edges = payload.get("edges", [])
    n_excl = sum(1 for e in edges if e.get("active") is False)
    parts = ["{0} edges".format(len(edges)), "{0} excluded".format(n_excl)]
    rmse = (kpis or {}).get("RMSE")
    if isinstance(rmse, dict):
        rmse = rmse.get("value")
    if isinstance(rmse, (int, float)) and rmse == rmse:
        parts.append("RMSE {0:.2f} kcal/mol".format(float(rmse)))
    return " \u00b7 ".join(parts)


def build_edge_inspector_body(
    payload: Dict[str, Any],
    selected_edge: Optional[str],
    *,
    html: Any = None,
) -> List[Any]:
    """Sticky Edge Inspector contents: ΔΔG, replicates, status pill, cycle error, exclusion state."""
    if html is None:
        html = get_dash_modules()["html"]
    edge = next((e for e in payload.get("edges", []) if e.get("edge_id") == selected_edge), None)
    if edge is None:
        return [html.P("Select an edge in the map, the triage table or a correlation plot.", className="md3-caption")]

    def _row(label: str, value: str) -> Any:
        return html.Div(
            className="md3-inspector-row",
            children=[html.Span(label, className="md3-setting-help"), html.Span(value, className="md3-num")],
        )

    ddg_bar = "{0} \u00b1 {1:.2f} kcal/mol".format(format_signed_kcal(edge.get("ddg_bar")), edge.get("ddg_bar_sem") or 0.0)
    ddg_ccc = "{0} \u00b1 {1:.2f} kcal/mol".format(format_signed_kcal(edge.get("ddg_ccc")), edge.get("ddg_ccc_sem") or 0.0)
    exp = format_signed_kcal(edge.get("ddg_exp"))
    children = [
        html.Div("{0} \u2192 {1}".format(edge.get("from"), edge.get("to")), className="md3-inspector-title md3-section-title"),
        status_pill(edge.get("grade"), html=html),
    ]
    if edge.get("active") is False:
        children.append(html.Span("Excluded", className="md3-status-pill is-missing"))
    children.extend(
        [
            _row("\u0394\u0394G BAR", ddg_bar),
            _row("\u0394\u0394G CCC", ddg_ccc),
            _row("Exp \u0394\u0394G", exp + (" kcal/mol" if exp != "\u2014" else "")),
            _row(
                "Replicates (water / protein)",
                "{0}/{1} \u00b7 {2}/{3}".format(
                    edge.get("water_n_valid", 0),
                    edge.get("water_n_expected", 0),
                    edge.get("protein_n_valid", 0),
                    edge.get("protein_n_expected", 0),
                ),
            ),
            _row("Max hysteresis", "{0:.2f} kcal/mol".format(edge["max_hysteresis"]) if edge.get("max_hysteresis") is not None else "\u2014"),
            _row("Worst cycle error", "{0:.2f} kcal/mol".format(edge["worst_ccc"]) if edge.get("worst_ccc") is not None else "\u2014"),
        ]
    )
    if edge.get("needs_resubmit"):
        children.append(html.P("\u25b2 Flagged for resubmission.", className="md3-caption"))
    return children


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
) -> Any:
    """Build Mode B: sticky section index · main cards (map, triage, deep-dive, correlation) · sticky inspector."""
    edges = project_payload.get("edges", [])
    nodes = project_payload.get("nodes", [])
    cycles = project_payload.get("cycles", [])

    edge_options = [
        {"label": "{0} ({1})".format(e["edge_id"], status_pill_parts(e.get("grade"))[0]), "value": e["edge_id"]}
        for e in edges
    ]
    node_options = [{"label": n["node_id"], "value": n["node_id"]} for n in nodes]
    cycle_options = [
        {"label": "{0} | error {1} kcal/mol".format(c["cycle_label"], format_signed_kcal(c.get("closure_error"))), "value": idx}
        for idx, c in enumerate(cycles)
    ]

    default_edge_id = edges[0]["edge_id"] if edges else None
    default_edge_bundle = project_payload.get("raw_edges", {}).get(default_edge_id) if default_edge_id else None
    nodes_lookup = {n["node_id"]: n for n in nodes}

    fig_ddg, kpis_ddg = build_correlation_figure(project_payload, kind="ddg", estimator="CCC-BAR", theme=theme)
    fig_dg, kpis_dg = build_correlation_figure(project_payload, kind="dg", estimator="CCC-BAR", theme=theme)
    triage_rows = format_edge_triage_rows(edges, selected_edge=default_edge_id)
    map_metrics = {"n_nodes": len(nodes), "n_edges": len(edges), "n_cycles": len(cycles), "min_similarity": None}

    map_card = html.Section(
        id="qlig-sec-map",
        className="md3-card",
        children=[
            _eyebrow(html, "Perturbation Map"),
            html.Div(
                className="md3-control-row",
                children=[
                    dcc.RadioItems(
                        id="qlig-label-mode",
                        className="md3-segmented",
                        options=[
                            {"label": "BAR \u0394\u0394G", "value": "bar"},
                            {"label": "CCC \u0394\u0394G", "value": "ccc"},
                            {"label": "Exp \u0394\u0394G", "value": "exp"},
                            {"label": "Hysteresis", "value": "hysteresis"},
                            {"label": "Replicates", "value": "reps"},
                        ],
                        value="bar",
                    ),
                    dcc.Dropdown(
                        id="qlig-cycle-select",
                        options=cycle_options,
                        value=None,
                        placeholder="Highlight basis cycle",
                        style={"minWidth": "260px"},
                    ),
                ],
            ),
            html.Div(
                className="md3-control-row",
                title="Excluded edges and nodes are left out of statistics; nothing on disk changes",
                children=[
                    dcc.Dropdown(
                        id="qlig-exclude-edges",
                        options=edge_options,
                        value=[],
                        multi=True,
                        placeholder="Exclude edges",
                        style={"minWidth": "240px"},
                    ),
                    dcc.Dropdown(
                        id="qlig-exclude-nodes",
                        options=node_options,
                        value=[],
                        multi=True,
                        placeholder="Exclude nodes",
                        style={"minWidth": "200px"},
                    ),
                ],
            ),
            build_graph_toolbar(ANALYZE_GRAPH_PREFIX, default_layout="cose", metrics=map_metrics),
            html.Div(
                id="qlig-graph-container",
                children=[
                    build_perturbation_graph_component(
                        project_payload,
                        label_mode="bar",
                        theme=theme,
                        component_id=ANALYZE_GRAPH_ID,
                        layout_name="cose",
                        selected_edge=default_edge_id,
                    )
                ],
            ),
            _banner(html, "qlig-exclusion-banner", "qlig-restore-exclusions-btn", ""),
        ],
    )

    triage_card = html.Section(
        id="qlig-sec-triage",
        className="md3-card",
        children=[
            _eyebrow(html, "Convergence Triage"),
            html.Div(
                className="md3-control-row",
                children=[
                    html.Label("Estimator", htmlFor="qlig-modeb-estimator", className="md3-setting-label"),
                    dcc.Dropdown(
                        id="qlig-modeb-estimator",
                        options=[
                            {"label": "BAR (qfep)", "value": "bar_qfep"},
                            {"label": "MBAR", "value": "mbar"},
                            {"label": "BAR (Python)", "value": "bar_python"},
                        ],
                        value="bar_qfep",
                        clearable=False,
                        style={"width": "170px"},
                    ),
                    _setting_row(
                        html,
                        "Auto-equil (WP-06)",
                        "Chodera statistical inefficiency equilibration trimming.",
                        _toggle(dcc, "qlig-auto-equil", False),
                    ),
                    html.Label("Cycle Closure", htmlFor="qlig-cycle-closure", className="md3-setting-label"),
                    dcc.RadioItems(
                        id="qlig-cycle-closure",
                        className="md3-segmented",
                        options=[
                            {"label": "MLE", "value": "mle"},
                            {"label": "SFC", "value": "sfc"},
                        ],
                        value="mle",
                    ),
                ],
            ),
            dcc.RadioItems(
                id="qlig-triage-filter",
                className="md3-filter-chips",
                options=triage_filter_options(edges),
                value="all",
            ),
            html.Div(
                className="md3-control-row",
                children=[
                    html.Label("Inspect edge", htmlFor="qlig-inspect-edge-select", className="md3-setting-label"),
                    dcc.Dropdown(
                        id="qlig-inspect-edge-select",
                        options=edge_options,
                        value=default_edge_id,
                        clearable=True,
                        placeholder="Select edge",
                        style={"minWidth": "240px"},
                    ),
                ],
            ),
            html.Div(id="qlig-triage-table-wrap", children=[_render_triage_table(triage_rows, html=html, dcc=dcc, selected_edge=default_edge_id)]),
            _render_allocation_advisor(project_payload, html=html),
            html.Div(
                className="md3-card-section md3-control-row",
                children=[
                    dcc.Dropdown(
                        id="qlig-resubmit-edges",
                        options=edge_options,
                        value=[e["edge_id"] for e in edges if e.get("needs_resubmit")],
                        multi=True,
                        placeholder="Edges to resubmit",
                        style={"minWidth": "240px"},
                    ),
                    dcc.Dropdown(
                        id="qlig-resubmit-strategy",
                        options=[
                            {"label": "Re-run failed or missing replicates", "value": "failed"},
                            {"label": "Add extra replicates", "value": "extend_reps"},
                            {"label": "Extend MD steps", "value": "extend_md"},
                        ],
                        value="failed",
                        clearable=False,
                        style={"width": "260px"},
                    ),
                    dcc.RadioItems(
                        id="qlig-resubmit-mode",
                        className="md3-segmented",
                        options=[{"label": "Slurm", "value": "slurm"}, {"label": "Local", "value": "local"}],
                        value="slurm",
                    ),
                    html.Label("Extra replicates", htmlFor="qlig-resubmit-extra-reps", className="md3-setting-help"),
                    dcc.Input(
                        id="qlig-resubmit-extra-reps",
                        type="number",
                        value=2,
                        min=1,
                        className="md3-input",
                        style={"width": "80px"},
                    ),
                    dcc.Input(
                        id="qlig-resubmit-steps",
                        type="number",
                        placeholder="MD steps",
                        className="md3-input",
                        style={"width": "110px"},
                    ),
                    html.Button("Write resubmit_selected.sh", id="qlig-write-resubmit-btn", n_clicks=0, className="md3-btn"),
                ],
            ),
            html.Pre(id="qlig-resubmit-preview", className="md3-log-pre md3-copy-block", children="Select edges and click Write resubmit_selected.sh."),
        ],
    )

    deepdive = html.Section(
        id="qlig-sec-deepdive",
        className="md3-section-anchor",
        children=[
            build_edge_drawer_component(
                default_edge_bundle,
                nodes_lookup=nodes_lookup,
                theme=theme,
                project_root=project_payload.get("project_root"),
            )
        ],
    )

    corr_card = html.Section(
        id="qlig-sec-corr",
        className="md3-card",
        children=[
            _eyebrow(html, "\u0394\u0394G and \u0394G Correlation"),
            html.Div(
                className="md3-control-row",
                children=[
                    dcc.RadioItems(
                        id="qlig-corr-estimator",
                        className="md3-segmented",
                        options=[{"label": x, "value": x} for x in ("CCC-BAR", "BAR", "OS", "Zwanzig", "NEQ-BAR")],
                        value="CCC-BAR",
                    ),
                    dcc.Checklist(
                        id="qlig-corr-options",
                        className="md3-checklist",
                        options=[
                            {"label": " OLS fit", "value": "ols"},
                            {"label": " Classification quadrants", "value": "quad"},
                        ],
                        value=["ols"],
                    ),
                    html.Button(
                        "Publication Preview",
                        id="qlig-pub-export-btn",
                        n_clicks=0,
                        className="md3-btn-secondary",
                        title="Restyle the \u0394\u0394G plot with the MD\u00b3 publication figure guide",
                    ),
                    html.Button(
                        "Export HTML Report",
                        id="qlig-export-html-btn",
                        n_clicks=0,
                        className="md3-btn-secondary",
                    ),
                    html.Button(
                        "Export Benchmark CSV",
                        id="qlig-export-csv-btn",
                        n_clicks=0,
                        className="md3-btn-secondary",
                    ),
                ],
            ),
            html.Div(id="qlig-kpi-strip", className="md3-kpi-strip", children=format_kpi_cards(kpis_ddg, html=html)),
            html.Div(
                className="md3-plot-grid",
                children=[
                    html.Div(
                        className="md3-plot-cell",
                        children=[
                            html.Div(
                                className="md3-plot-header",
                                children=[
                                    html.Span("\u0394\u0394G calc vs exp", className="md3-setting-label md3-greek"),
                                    _export_fig_button(html, "qlig-corr-ddg-plot"),
                                ],
                            ),
                            dcc.Graph(id="qlig-corr-ddg-plot", figure=fig_ddg, config=QFEP_GRAPH_CONFIG),
                        ],
                    ),
                    html.Div(
                        className="md3-plot-cell",
                        children=[
                            html.Div(
                                className="md3-plot-header",
                                children=[
                                    html.Span("\u0394G calc vs exp", className="md3-setting-label md3-greek"),
                                    _export_fig_button(html, "qlig-corr-dg-plot"),
                                ],
                            ),
                            dcc.Graph(id="qlig-corr-dg-plot", figure=fig_dg, config=QFEP_GRAPH_CONFIG),
                        ],
                    ),
                ],
            ),
            html.Div(id="qlig-pub-export-status", className="md3-caption"),
            _banner(html, "qlig-corr-exclusion-banner", "qlig-corr-restore-btn", ""),
        ],
    )

    inspector = [
        html.Button(
            "\u25c2",
            id="qlig-inspector-toggle-btn",
            n_clicks=0,
            className="md3-icon-btn md3-inspector-toggle",
            title="Open or collapse the edge inspector",
            **{"aria-label": "Toggle edge inspector"},
        ),
        html.Div(
            className="md3-inspector-header",
            children=[html.Div("Edge Inspector", className="md3-section-title")],
        ),
        html.Div(id="qlig-inspector-body", className="md3-inspector-body", children=build_edge_inspector_body(project_payload, default_edge_id, html=html)),
        html.Div(
            className="md3-inspector-actions",
            children=[
                html.Button("Exclude", id="qlig-inspector-exclude-btn", n_clicks=0, className="md3-btn-secondary", title="Exclude or include this edge in statistics"),
                html.Button("Resubmit", id="qlig-inspector-resubmit-btn", n_clicks=0, className="md3-btn-secondary", title="Write resubmit_selected.sh for this edge"),
                html.A("Open Deep-Dive", href="#qlig-sec-deepdive", className="md3-btn-ghost md3-link-btn"),
                html.Button("Clear Selection", id="qlig-clear-selection-btn", n_clicks=0, className="md3-btn-ghost", title="Clear the selected edge"),
            ],
        ),
    ]

    return html.Div(
        id="qlig-mode-b-panel",
        className="md3-analysis-shell",
        children=[
            html.Nav(
                id="md3-section-index",
                className="md3-section-index",
                children=build_section_index(_section_counts(project_payload), html=html),
                **{"aria-label": "Analysis sections"}
            ),
            html.Div(className="md3-analysis-main", children=[map_card, triage_card, deepdive, corr_card]),
            html.Aside(
                id="md3-sticky-inspector",
                className="md3-sticky-inspector",
                children=inspector,
                **{"aria-label": "Edge inspector"}
            ),
        ],
    )


def _export_fig_button(html: Any, graph_id: str) -> Any:
    return html.Button(
        "Export Figure",
        id={"type": "md3-export-fig-open", "index": graph_id},
        n_clicks=0,
        className="md3-btn-ghost",
        title="Export this figure (SVG, PDF or PNG)",
        **{"aria-label": "Export figure"}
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
    """Build the QligFEP tab rendering ONLY Mode A (``mode="setup"``) or ONLY Mode B (``"analyze"``)."""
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
    default_edge_id = edges[0]["edge_id"] if edges else None
    return html.Div(
        id="qlig-tab-root",
        className="md3-qlig-analyze",
        children=[
            dcc.Store(id="qlig-project-data-store", data=project_payload),
            dcc.Store(id="qlig-active-mode-store", data="analyze"),
            dcc.Store(id=SELECTED_EDGE_STORE, data=default_edge_id),
            html.Div(
                id="qlig-mode-b-wrapper",
                children=[_render_mode_b(project_payload, theme=theme, html=html, dcc=dcc)],
            ),
            html.Div(
                id="qlig-footer-readout",
                className="md3-footer-readout md3-num",
                role="status",
                children=build_footer_readout_text(project_payload),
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


def _recompute(
    payload: Optional[Dict[str, Any]],
    excl_edges: Any,
    excl_nodes: Any,
    *,
    estimator: Optional[str] = None,
    auto_equil: Any = None,
    cycle_closure: Optional[str] = None,
) -> Dict[str, Any]:
    base = payload or _empty_project_payload()
    if not base.get("edges") and not base.get("nodes"):
        return dict(base)
    return recompute_with_exclusions(
        base,
        excluded_edges=excl_edges or (),
        excluded_nodes=excl_nodes or (),
        estimator=str(estimator or "bar_qfep"),
        auto_equil=toggle_on(auto_equil),
        cycle_closure=str(cycle_closure or "mle"),
    )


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
    """Map a click from the map / triage table / correlation plots onto an ``edge_id`` (``None`` clears).

    Returns the string ``"__no_update__"`` when the trigger carries no selection.
    """
    data = payload or {}
    edge_ids = {e.get("edge_id") for e in data.get("edges", [])}
    if trigger_id == "qlig-clear-selection-btn":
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
        [
            Output("qlig-project-data-store", "data"),
            Output("qlig-cycle-select", "options"),
            Output("qlig-exclude-edges", "options"),
            Output("qlig-exclude-nodes", "options"),
            Output("qlig-inspect-edge-select", "options"),
            Output("qlig-resubmit-edges", "options"),
            Output("qlig-resubmit-edges", "value"),
        ],
        [Input("md3-project-store", "data")],
        [State("qlig-project-data-store", "data")],
    )
    def _sync_qligfep_from_project_store(project_state: Optional[Dict[str, Any]], current: Optional[Dict[str, Any]] = None) -> Tuple[Any, ...]:
        wf = str((project_state or {}).get("workflow") or "")
        proj_path = str((project_state or {}).get("resolved_root") or (project_state or {}).get("path") or "")
        if wf not in ("", "qligfep", "unknown") or not proj_path or not Path(proj_path).is_dir():
            return (no_update,) * 7
        payload = load_qligfep_project(proj_path, use_cache=True)
        if current and current.get("project_root") == payload.get("project_root") and len(current.get("edges", [])) == len(payload.get("edges", [])):
            return (no_update,) * 7  # tab was just rendered from the same project
        edges = payload.get("edges", [])
        nodes = payload.get("nodes", [])
        cycles = payload.get("cycles", [])
        edge_options = [
            {"label": "{0} ({1})".format(e["edge_id"], status_pill_parts(e.get("grade"))[0]), "value": e["edge_id"]}
            for e in edges
        ]
        node_options = [{"label": n["node_id"], "value": n["node_id"]} for n in nodes]
        cycle_options = [
            {"label": "{0} | error {1} kcal/mol".format(c["cycle_label"], format_signed_kcal(c.get("closure_error"))), "value": idx}
            for idx, c in enumerate(cycles)
        ]
        resubmit_vals = [e["edge_id"] for e in edges if e.get("needs_resubmit")]
        return (payload, cycle_options, edge_options, node_options, edge_options, edge_options, resubmit_vals)

    # --- Perturbation map (re-rendered on data / label / exclusion changes; selection via stylesheet)
    map_inputs = [
        Input("qlig-label-mode", "value"),
        Input("qlig-cycle-select", "value"),
        Input("qlig-exclude-edges", "value"),
        Input("qlig-exclude-nodes", "value"),
        Input("qlig-project-data-store", "data"),
        Input("qlig-modeb-estimator", "value"),
        Input("qlig-auto-equil", "value"),
        Input("qlig-cycle-closure", "value"),
    ]
    map_states = [State("md3-theme-store", "data"), State(ANALYZE_GRAPH_PREFIX + "-layout-select", "value")]
    if cyto is None:
        map_inputs.append(Input(SELECTED_EDGE_STORE, "data"))
    else:
        map_states.append(State(SELECTED_EDGE_STORE, "data"))

    @app.callback(
        [Output("qlig-graph-container", "children"), Output(ANALYZE_GRAPH_PREFIX + "-metrics-badge", "children")],
        map_inputs,
        map_states,
    )
    def _update_mode_b_map(
        label_mode: Optional[str],
        cycle_idx: Optional[int],
        excl_edges: Optional[List[str]],
        excl_nodes: Optional[List[str]],
        project_payload: Optional[Dict[str, Any]],
        modeb_estimator: Optional[str],
        auto_equil: Any,
        cycle_closure: Optional[str],
        *rest: Any
    ) -> Tuple[Any, Any]:
        if cyto is None:
            selected, theme, layout_name = rest[0], rest[1], rest[2]
        else:
            theme, layout_name, selected = rest[0], rest[1], rest[2]
        recomputed = _recompute(
            project_payload,
            excl_edges,
            excl_nodes,
            estimator=modeb_estimator,
            auto_equil=auto_equil,
            cycle_closure=cycle_closure,
        )
        cycles = recomputed.get("cycles", [])
        highlighted_cycle = (
            cycles[int(cycle_idx)]["cycle"] if cycle_idx is not None and 0 <= int(cycle_idx) < len(cycles) else None
        )
        graph_comp = build_perturbation_graph_component(
            recomputed,
            label_mode=label_mode or "bar",
            highlighted_cycle=highlighted_cycle,
            theme=theme or "light",
            component_id=ANALYZE_GRAPH_ID,
            layout_name=layout_name or "cose",
            selected_edge=selected,
        )
        active_edges = [e for e in recomputed.get("edges", []) if e.get("active", True)]
        chips = render_network_metric_chips(
            {"n_nodes": len(recomputed.get("nodes", [])), "n_edges": len(active_edges), "n_cycles": len(cycles), "min_similarity": None},
            html=html,
        )
        return graph_comp, chips

    if cyto is not None:

        @app.callback(
            Output(ANALYZE_GRAPH_ID, "stylesheet"),
            [Input(SELECTED_EDGE_STORE, "data"), Input("md3-theme-store", "data")],
        )
        def _highlight_selected_edge_on_map(selected: Optional[str], theme: Optional[str]) -> List[Dict[str, Any]]:
            return build_cytoscape_stylesheet(theme=theme or "light", mode="analyze", selected_edge=selected)

    _register_reset_view_callback(app, prefix=ANALYZE_GRAPH_PREFIX, graph_id=ANALYZE_GRAPH_ID, Input=Input, Output=Output, State=State)

    # --- Triage table + filter chip counts + Replicate Allocation Advisor
    @app.callback(
        [
            Output("qlig-triage-table-wrap", "children"),
            Output("qlig-triage-filter", "options"),
            Output("qlig-allocation-advisor-wrap", "children"),
        ],
        [
            Input("qlig-triage-filter", "value"),
            Input("qlig-exclude-edges", "value"),
            Input("qlig-exclude-nodes", "value"),
            Input("qlig-project-data-store", "data"),
            Input(SELECTED_EDGE_STORE, "data"),
            Input("qlig-modeb-estimator", "value"),
            Input("qlig-auto-equil", "value"),
            Input("qlig-cycle-closure", "value"),
        ],
    )
    def _update_triage_table(
        triage_filter: Optional[str],
        excl_edges: Optional[List[str]],
        excl_nodes: Optional[List[str]],
        project_payload: Optional[Dict[str, Any]],
        selected: Optional[str],
        modeb_estimator: Optional[str] = None,
        auto_equil: Any = None,
        cycle_closure: Optional[str] = None,
    ) -> Tuple[Any, Any, Any]:
        recomputed = _recompute(
            project_payload,
            excl_edges,
            excl_nodes,
            estimator=modeb_estimator,
            auto_equil=auto_equil,
            cycle_closure=cycle_closure,
        )
        edges = recomputed.get("edges", [])
        filtered = filter_edge_triage_rows(edges, triage_filter or "all")
        table = _render_triage_table(format_edge_triage_rows(filtered, selected_edge=selected), html=html, dcc=dcc, selected_edge=selected)
        advisor = _render_allocation_advisor(recomputed, html=html)
        return table, triage_filter_options(edges), getattr(advisor, "children", advisor)

    # --- Correlation plots, KPIs and footer readout
    @app.callback(
        [
            Output("qlig-corr-ddg-plot", "figure"),
            Output("qlig-corr-dg-plot", "figure"),
            Output("qlig-kpi-strip", "children"),
            Output("qlig-footer-readout", "children"),
        ],
        [
            Input("qlig-corr-estimator", "value"),
            Input("qlig-corr-options", "value"),
            Input("qlig-exclude-edges", "value"),
            Input("qlig-exclude-nodes", "value"),
            Input("qlig-project-data-store", "data"),
            Input(SELECTED_EDGE_STORE, "data"),
            Input("qlig-modeb-estimator", "value"),
            Input("qlig-auto-equil", "value"),
            Input("qlig-cycle-closure", "value"),
        ],
        [State("md3-theme-store", "data")],
    )
    def _update_mode_b_correlation(
        estimator: Optional[str],
        corr_options: Optional[List[str]],
        excl_edges: Optional[List[str]],
        excl_nodes: Optional[List[str]],
        project_payload: Optional[Dict[str, Any]],
        selected: Optional[str],
        modeb_estimator: Optional[str],
        auto_equil: Any,
        cycle_closure: Optional[str],
        theme: Optional[str],
    ) -> Tuple[Any, Any, Any, Any]:
        recomputed = _recompute(
            project_payload,
            excl_edges,
            excl_nodes,
            estimator=modeb_estimator,
            auto_equil=auto_equil,
            cycle_closure=cycle_closure,
        )
        excluded = [e["edge_id"] for e in recomputed.get("edges", []) if e.get("active") is False]
        opts = set(corr_options or ())
        common = dict(
            estimator=estimator or "CCC-BAR",
            show_ols="ols" in opts,
            show_quadrants="quad" in opts,
            theme=theme or "light",
        )
        fig_ddg, kpis_ddg = _correlation_figure(recomputed, kind="ddg", selected_edge=selected, excluded=excluded, **common)
        fig_dg, _ = _correlation_figure(recomputed, kind="dg", selected_edge=None, excluded=list(excl_nodes or ()), **common)
        return fig_ddg, fig_dg, format_kpi_cards(kpis_ddg, html=html), build_footer_readout_text(recomputed, kpis_ddg)

    # --- Section index counts + exclusion banners
    @app.callback(
        [
            Output("md3-section-index", "children"),
            Output("qlig-exclusion-banner", "style"),
            Output("qlig-exclusion-banner-text", "children"),
            Output("qlig-corr-exclusion-banner", "style"),
            Output("qlig-corr-exclusion-banner-text", "children"),
        ],
        [
            Input("qlig-exclude-edges", "value"),
            Input("qlig-exclude-nodes", "value"),
            Input("qlig-project-data-store", "data"),
        ],
    )
    def _update_index_and_banners(
        excl_edges: Optional[List[str]],
        excl_nodes: Optional[List[str]],
        project_payload: Optional[Dict[str, Any]],
    ) -> Tuple[Any, ...]:
        recomputed = _recompute(project_payload, excl_edges, excl_nodes)
        text = _exclusion_banner_text(len(excl_edges or []), len(excl_nodes or []))
        style = {"display": "flex" if text else "none"}
        return build_section_index(_section_counts(recomputed), html=html), style, text, dict(style), text

    # --- Edge inspector
    @app.callback(
        [Output("qlig-inspector-body", "children"), Output("qlig-inspector-exclude-btn", "children")],
        [
            Input(SELECTED_EDGE_STORE, "data"),
            Input("qlig-exclude-edges", "value"),
            Input("qlig-exclude-nodes", "value"),
            Input("qlig-project-data-store", "data"),
        ],
    )
    def _update_inspector(
        selected: Optional[str],
        excl_edges: Optional[List[str]],
        excl_nodes: Optional[List[str]],
        project_payload: Optional[Dict[str, Any]],
    ) -> Tuple[Any, str]:
        recomputed = _recompute(project_payload, excl_edges, excl_nodes)
        label = "Include" if selected and selected in set(excl_edges or ()) else "Exclude"
        return build_edge_inspector_body(recomputed, selected, html=html), label

    @app.callback(
        Output("md3-sticky-inspector", "className"),
        [Input("qlig-inspector-toggle-btn", "n_clicks")],
        [State("md3-sticky-inspector", "className")],
    )
    def _toggle_inspector(n_clicks: Optional[int], current: Optional[str]) -> Any:
        if not n_clicks:
            return no_update
        classes = (current or "md3-sticky-inspector").split()
        if "is-open" in classes:
            classes.remove("is-open")
        else:
            classes.append("is-open")
        return " ".join(classes)

    # --- Linked selection: 4 writers -> edge picker -> md3-selected-edge-store -> 5 readers
    map_click = Input(ANALYZE_GRAPH_ID, "tapEdgeData") if cyto is not None else Input(ANALYZE_GRAPH_ID, "clickData")
    table_click = (
        Input("qlig-triage-grid", "cellClicked") if dag is not None else Input({"type": "qlig-triage-row", "index": ALL}, "n_clicks")
    )

    @app.callback(
        Output("qlig-inspect-edge-select", "value"),
        [
            map_click,
            table_click,
            Input("qlig-corr-ddg-plot", "clickData"),
            Input("qlig-corr-dg-plot", "clickData"),
            Input("qlig-clear-selection-btn", "n_clicks"),
        ],
        [State("qlig-project-data-store", "data")],
    )
    def _select_edge_from_views(*args: Any) -> Any:
        payload = args[-1]
        trig = getattr(dash_mods["callback_context"], "triggered", None) or []
        if not trig:
            return no_update
        prop_id = str(trig[0].get("prop_id", ""))
        trig_id = prop_id.rsplit(".", 1)[0] if "." in prop_id else prop_id
        value = trig[0].get("value")
        if dag is not None and trig_id == "qlig-triage-grid" and isinstance(value, dict) and not value.get("rowId"):
            row_idx = value.get("rowIndex")
            value = dict(value)
            edges = (payload or {}).get("edges", [])
            if isinstance(row_idx, int) and 0 <= row_idx < len(edges):
                value["rowId"] = edges[row_idx].get("edge_id")
        result = resolve_selected_edge_from_trigger(trig_id, value, payload)
        return no_update if result == "__no_update__" else result

    @app.callback(Output(SELECTED_EDGE_STORE, "data"), [Input("qlig-inspect-edge-select", "value")])
    def _store_selected_edge(edge_id: Optional[str]) -> Optional[str]:
        return edge_id or None

    # --- Reversible exclusions from the inspector + Restore banners
    @app.callback(
        [Output("qlig-exclude-edges", "value"), Output("qlig-exclude-nodes", "value")],
        [
            Input("qlig-inspector-exclude-btn", "n_clicks"),
            Input("qlig-restore-exclusions-btn", "n_clicks"),
            Input("qlig-corr-restore-btn", "n_clicks"),
        ],
        [State(SELECTED_EDGE_STORE, "data"), State("qlig-exclude-edges", "value"), State("qlig-exclude-nodes", "value")],
    )
    def _toggle_exclusions(
        n_excl: Optional[int],
        n_restore: Optional[int],
        n_restore_corr: Optional[int],
        selected: Optional[str],
        excl_edges: Optional[List[str]],
        excl_nodes: Optional[List[str]],
    ) -> Tuple[Any, Any]:
        trig_id = _triggered_id(dash_mods["callback_context"])
        if trig_id in ("qlig-restore-exclusions-btn", "qlig-corr-restore-btn") and (n_restore or n_restore_corr):
            return [], []
        if trig_id == "qlig-inspector-exclude-btn" and n_excl and selected:
            current = list(excl_edges or [])
            if selected in current:
                current.remove(selected)
            else:
                current.append(selected)
            return current, no_update
        return no_update, no_update

    @app.callback(
        Output("qlig-edge-drawer", "children"),
        [Input(SELECTED_EDGE_STORE, "data"), Input("qlig-project-data-store", "data")],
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
        comp = build_edge_drawer_component(
            edge_bundle,
            nodes_lookup=nodes_lookup,
            theme=theme or "light",
            project_root=payload.get("project_root"),
        )
        return getattr(comp, "children", comp)

    @app.callback(
        Output("qlig-resubmit-preview", "children"),
        [Input("qlig-write-resubmit-btn", "n_clicks"), Input("qlig-inspector-resubmit-btn", "n_clicks")],
        [
            State("qlig-project-data-store", "data"),
            State("qlig-resubmit-edges", "value"),
            State("qlig-resubmit-strategy", "value"),
            State("qlig-resubmit-mode", "value"),
            State("qlig-resubmit-extra-reps", "value"),
            State("qlig-resubmit-steps", "value"),
            State(SELECTED_EDGE_STORE, "data"),
        ],
    )
    def _write_resubmit_callback(
        n_clicks: Optional[int],
        n_inspector: Optional[int],
        project_payload: Optional[Dict[str, Any]],
        selected_edges: Optional[List[str]],
        strategy: Optional[str],
        mode: Optional[str],
        extra_reps: Optional[int],
        steps: Optional[int],
        selected_edge: Optional[str] = None,
    ) -> str:
        if not n_clicks and not n_inspector:
            return "Select edges and click Write resubmit_selected.sh."
        if not project_payload or not project_payload.get("project_root"):
            return "No loaded QligFEP project directory."
        if _triggered_id(dash_mods["callback_context"]) == "qlig-inspector-resubmit-btn" and selected_edge:
            edges_to_run = [selected_edge]
        else:
            edges_to_run = selected_edges or [e["edge_id"] for e in project_payload.get("edges", []) if e.get("needs_resubmit")]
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
        [
            Input("qlig-pub-export-btn", "n_clicks"),
            Input("qlig-export-html-btn", "n_clicks"),
            Input("qlig-export-csv-btn", "n_clicks"),
        ],
        [
            State("qlig-corr-ddg-plot", "figure"),
            State("qlig-project-data-store", "data"),
            State("qlig-exclude-edges", "value"),
            State("qlig-exclude-nodes", "value"),
            State("qlig-modeb-estimator", "value"),
            State("qlig-auto-equil", "value"),
            State("qlig-cycle-closure", "value"),
            State("md3-theme-store", "data"),
        ],
    )
    def _export_pub_figure(
        n_clicks: Optional[int],
        n_html: Optional[int],
        n_csv: Optional[int],
        fig_dict: Optional[Dict[str, Any]],
        project_payload: Optional[Dict[str, Any]] = None,
        excl_edges: Optional[List[str]] = None,
        excl_nodes: Optional[List[str]] = None,
        modeb_estimator: Optional[str] = None,
        auto_equil: Any = None,
        cycle_closure: Optional[str] = None,
        theme: Optional[str] = None,
    ) -> str:
        trig_id = _triggered_id(dash_mods["callback_context"])
        if trig_id in ("qlig-export-html-btn", "qlig-export-csv-btn") and (n_html or n_csv):
            recomputed = _recompute(
                project_payload,
                excl_edges,
                excl_nodes,
                estimator=modeb_estimator,
                auto_equil=auto_equil,
                cycle_closure=cycle_closure,
            )
            root = Path(str(recomputed.get("project_root") or Path.cwd()))
            out_dir = root / "reports"
            if trig_id == "qlig-export-html-btn":
                out_path = out_dir / "qligfep_benchmark_report.html"
                generate_qligfep_report(recomputed, theme=theme or "light", output_path=out_path)
                return f"Exported offline HTML report to {out_path}"
            out_path = out_dir / "qligfep_benchmark_metrics.csv"
            export_benchmark_csv("qligfep", recomputed, output_path=out_path)
            return f"Exported benchmark CSV to {out_path}"
        if not n_clicks or not fig_dict:
            return ""
        import plotly.graph_objects as go

        pub = build_publication_figure(go.Figure(fig_dict))
        return "Prepared MD\u00b3 publication figure (white background, Arial, {0} traces).".format(len(pub.data))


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
            State("md3-theme-store", "data"),
        ],
    )
    def _update_setup_map(*args: Any) -> Tuple[Any, ...]:
        n_btn = len(map_buttons)
        clicks = args[:n_btn]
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
            theme,
        ) = args[n_btn:]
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
        [State("qlig-receptor-pdb", "value"), State("qlig-sphere-radius", "value"), State("md3-theme-store", "data")],
    )
    def _reset_setup_3d(n_clicks: Optional[int], receptor: Optional[str], radius: Optional[float], theme: Optional[str]) -> Any:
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
        [Output("qlig-thermostat", "value"), Output("qlig-tau-t", "value")],
        [Input("qlig-timestep", "value")],
    )
    def _sync_qligfep_4fs_thermostat(ts_val: Optional[str]) -> Tuple[Any, Any]:
        if ts_val == "4fs":
            return "csvr", 100.0
        return no_update, no_update

    @app.callback(
        Output("qlig-receptor-pdb", "value"),
        [Input("md3-membrane-result-store", "data")],
    )
    def _apply_membrane_to_qligfep(mem_res: Optional[Dict[str, Any]]) -> Any:
        if isinstance(mem_res, dict) and mem_res.get("pdb_path") and mem_res.get("target_tab") == "qligfep":
            return str(mem_res["pdb_path"])
        return no_update

    @app.callback(
        [Output("qlig-export-status", "children"), Output("qlig-submit-instructions", "children")],
        [Input("qlig-submit-primary-btn", "n_clicks"), Input("qlig-export-bundle-btn", "n_clicks")],
        [
            State("md3-project-input", "value"),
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
            State("qlig-thermostat", "value"),
            State("qlig-tau-t", "value"),
            State("qlig-water-radius", "value"),
            State("qlig-parallel-chains", "value"),
            State("qlig-lambda-file", "value"),
            State("qlig-hrex", "value"),
            State("qlig-softcore", "value"),
            State("qlig-include-intermediates", "value"),
        ],
    )
    def _export_bundle_callback(
        n_primary: Optional[int],
        n_secondary: Optional[int],
        project_dir: Optional[str],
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
        thermostat: Optional[str] = None,
        tau_t: Optional[float] = None,
        water_radius: Optional[float] = None,
        parallel_chains: Any = (),
        lambda_file: Optional[str] = None,
        hrex: Any = (),
        softcore: Optional[str] = None,
        include_intermediates: Any = (),
    ) -> Tuple[Any, Any]:
        trig_id = _triggered_id(dash_mods["callback_context"])
        if trig_id not in ("qlig-submit-primary-btn", "qlig-export-bundle-btn") or not (n_primary or n_secondary):
            return no_update, no_update
        if not project_dir:
            return [html.P("Specify a Project Root path in the project bar first.")], ""
        net = network or dict(EMPTY_NETWORK)
        if not net.get("edges"):
            return [html.P("The perturbation map has no edges yet \u2014 build or edit the map first.")], ""
        params = {
            "force_field": ff or QLIGFEP_FORCE_FIELD,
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
                thermostat=thermostat,
                tau_t=tau_t,
                water_radius=water_radius,
                parallel_chains=parallel_chains,
                lambda_file=lambda_file,
                hrex=hrex,
                softcore_method=softcore,
                include_intermediates=include_intermediates,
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
