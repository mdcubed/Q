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
from ..components.convergence_plots import (
    evaluate_prepare_checklist,
    render_prepare_checklist,
)
from ..components.corr_plot import (
    _fmt_plain,
    build_correlation_figure,
    extract_correlation_points,
)
from ..services.option_schema import get_protocol_preset_options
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


def _node_options(network: Optional[Dict[str, Any]]) -> List[Dict[str, str]]:
    return [{"label": n, "value": n} for n in _node_ids(network)]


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
        html.Details(
            className="md3-folded-group",
            open=False,
            children=[
                with_hint(
                    html.Summary("Stage 1 Prepare checklist", className="md3-folded-summary"),
                    "setup.prepare_checklist",
                ),
                render_prepare_checklist(
                    evaluate_prepare_checklist(
                        "qligfep",
                        {
                            "ligands": "",
                            "proj_dir": project_dir,
                            "receptor_pdb": pf_rec,
                            "sphere_radius": pf_rad,
                            "boundary_mode": "sphere",
                            "gcmc": False,
                            "timestep": pf_ts,
                            "hmr_qatoms": pf_hmr_q,
                            "cluster": pf_cl,
                        },
                    ),
                    comp_id="qlig-prepare-checklist",
                    html=html,
                ),
            ],
        ),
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
                    "Protocol Preset",
                    "Validated or experimental preset across timestep, HMR, and thermostat.",
                    dcc.Dropdown(
                        id="qlig-preset",
                        options=[{"label": "Custom (manual)", "value": "custom"}]
                        + get_protocol_preset_options("qligfep"),
                        value="custom",
                        clearable=False,
                        searchable=False,
                        style={"width": "220px"},
                    ),
                    hint_key="qlig.setup.preset",
                ),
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

