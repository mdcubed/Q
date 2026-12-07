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
from ..services.option_schema import PROTOCOL_PRESETS_BY_ID, apply_protocol_preset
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
    _annotate_extend_network,
    _build_extend_plan_data,
    _build_review_postwrite_children,
    _extract_control_id,
    _eyebrow,
    _node_ids,
    _node_lookup,
    _node_options,
    _parse_sphere_center,
    _project_files_mtime,
    _prov_scalar,
    _render_extend_edge_table,
    _render_extend_plan_card_children,
    _render_extend_suggestions_list,
    _render_mode_a,
    _render_mode_a_asrun,
    _render_mode_a_extend,
    _render_setup_3d_viewer,
    _selection_pair,
    _setting_row,
    _toggle,
    _unique_intermediate_name,
    apply_setup_map_action,
    build_intermediate_cards,
    build_ligand_overview_table,
    build_setup_edge_table,
    compute_qlig_setup_summary,
    load_setup_network_from_project,
    parse_ligand_input,
    render_custom_intermediate_preview,
    resolve_md_settings,
    status_pill,
    status_pill_parts,
    toggle_on,
)
from .qligfep_results import (
    _active_corr_kpis,
    _build_cycle_popover_items,
    _build_resubmit_cli_and_files,
    _empty_project_payload,
    _estimator_calc_sem,
    _estimator_options,
    _filter_edges_combined,
    _flag_options,
    _format_estimator_badge,
    _is_neq_project,
    _modeb_estimator_controls,
    _render_allocation_advisor,
    _render_mode_b,
    _render_triage_table,
    _short_status_reason,
    _status_counts,
    _summary_stats_from_kpis,
    build_ag_grid_column_defs,
    filter_edge_triage_rows,
    format_edge_triage_rows,
    triage_filter_options,
)

def _triggered_id(ctx: Any) -> str:
    try:
        trig = getattr(ctx, "triggered", None) or []
    except Exception:
        return ""
    if not trig:
        return ""
    prop = str(trig[0].get("prop_id", ""))
    return prop.rsplit(".", 1)[0] if "." in prop else prop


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
    import sys as _sys

    shim_mod = _sys.modules.get("QligFEP.gui.tabs.qligfep_tab")
    recompute_fn = getattr(shim_mod, "recompute_with_exclusions", recompute_with_exclusions)
    return recompute_fn(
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
        [Input("qlig-timestep", "value"), Input("qlig-preset", "value")],
    )
    def _sync_qligfep_4fs_thermostat(
        ts_val: Optional[str],
        preset_id: Optional[str] = None,
    ) -> Tuple[Any, Any]:
        trig = _triggered_id(dash_mods["callback_context"])
        if trig == "qlig-preset" and preset_id in PROTOCOL_PRESETS_BY_ID:
            merged = apply_protocol_preset(str(preset_id), "qligfep", {})
            return merged.get("thermostat", no_update), merged.get("tau_t", no_update)
        if ts_val == "4fs":
            return "csvr", 100.0
        return no_update, no_update

    @app.callback(
        Output("qlig-hmr-qatoms", "value"),
        [Input("qlig-timestep", "value"), Input("qlig-preset", "value")],
    )
    def _sync_qligfep_4fs_hmr_qatoms(
        ts_val: Optional[str],
        preset_id: Optional[str] = None,
    ) -> Any:
        trig = _triggered_id(dash_mods["callback_context"])
        if trig == "qlig-preset" and preset_id in PROTOCOL_PRESETS_BY_ID:
            merged = apply_protocol_preset(str(preset_id), "qligfep", {})
            return ["on"] if merged.get("hmr_qatoms") else []
        if ts_val == "4fs":
            return ["on"]
        return no_update

    @app.callback(
        [Output("qlig-timestep", "value"), Output("qlig-hmr", "value")],
        [Input("qlig-preset", "value")],
    )
    def _apply_qligfep_preset(preset_id: Optional[str]) -> Tuple[Any, Any]:
        if preset_id not in PROTOCOL_PRESETS_BY_ID:
            return no_update, no_update
        merged = apply_protocol_preset(str(preset_id), "qligfep", {})
        ts = merged.get("timestep", no_update)
        hmr_on = ["on"] if float(merged.get("hmr_mass") or 0.0) > 0.0 else []
        return ts, hmr_on

    @app.callback(
        Output("qlig-prepare-checklist", "children"),
        [
            Input("qlig-ligands-sdf", "value"),
            Input("qlig-receptor-pdb", "value"),
            Input("qlig-sphere-radius", "value"),
            Input("qlig-timestep", "value"),
            Input("qlig-hmr-qatoms", "value"),
            Input("qlig-cluster", "value"),
            Input("md3-project-store", "data"),
        ],
    )
    def _update_qlig_prepare_checklist(
        ligands: Optional[str],
        receptor_pdb: Optional[str],
        sphere_radius: Optional[float],
        timestep: Optional[str],
        hmr_qatoms: Any,
        cluster: Optional[str],
        project_state: Any,
    ) -> Any:
        proj_dir = (
            str(project_state.get("resolved_root") or project_state.get("path") or "")
            if isinstance(project_state, dict)
            else str(project_state or "")
        )
        items = evaluate_prepare_checklist(
            "qligfep",
            {
                "ligands": ligands,
                "proj_dir": proj_dir,
                "receptor_pdb": receptor_pdb,
                "sphere_radius": sphere_radius,
                "boundary_mode": "sphere",
                "gcmc": False,
                "timestep": timestep,
                "hmr_qatoms": toggle_on(hmr_qatoms),
                "cluster": cluster,
            },
        )
        return render_prepare_checklist(items, html=html).children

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

