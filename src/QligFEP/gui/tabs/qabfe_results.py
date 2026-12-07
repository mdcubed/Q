"""Q-ABFE Results (Mode B) layout, diagnostics tabs, and tab entry builder.

Q-ABFE Dash tab — Setup (Mode A) and Results on shared v3 template (Batch & Single Run).

Results view uses the shared method-agnostic ``results_layout.py`` builders:
- Batch (``targets > 1``): summary strip + 55%/45% split ΔG_bind bar chart & AG Grid table +
  experimental correlation card + slide-over Detail Drawer (lazy Cycle, Overlap, Convergence,
  Boresch tabs) + Resubmission dialog. Auto-selects first valid target on load so zero empty axes render.
- Single Run (``targets <= 1``): summary strip + main-area ``Cycle | Overlap | Convergence | Boresch``
  tabs directly under the strip with zero empty axes.
"""

import json
import math
import shlex
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

from .. import get_dash_modules
from ..components.convergence_plots import (
    render_buried_water_view,
    render_run_status_table,
    render_sampling_view,
)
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
from ..components.icons import icon_button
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
from ..reports import export_benchmark_csv, generate_qabfe_report
from ..services.provenance import has_existing_run_or_manifest, load_setup_provenance
from ..services.qabfe_service import (
    GRADE_COLORS,
    GRADE_SYMBOLS,
    QABFE_FORCE_FIELD,
    QABFE_FORCE_FIELDS,
    build_abfe_vs_rbfe_figure,
    build_batch_correlation_figure,
    build_batch_dg_bar_figure,
    build_boresch_diagnostics_figure,
    build_cycle_component_table,
    build_cycle_waterfall_figure,
    build_mbar_overlap_figure,
    build_qabfe_resubmit_plan,
    build_stage_convergence_figure,
    compare_qabfe_vs_qligfep,
    compute_qabfe_batch_summary_stats,
    compute_run_min_overlap,
    export_qabfe_batch_bundle,
    export_qabfe_cluster_bundle,
    format_qabfe_status_reason,
    get_qabfe_forcefield_options,
    load_qabfe_batch,
    load_qabfe_run,
    preview_boresch_anchors,
    qabfe_target_flags,
)
from ..tabs.cluster_tab import get_all_profiles

try:
    import dash_ag_grid as dag
except ImportError:
    dag = None

SELECTED_TARGET_STORE = "md3-selected-target-store"


from .qabfe_setup import (
    _build_qabfe_asrun,
    _build_qabfe_setup_children,
    _compute_qabfe_review_and_steps,
    _fmt_num,
    _labeled_dropdown,
    _labeled_input,
    _qabfe_prov_val,
    _qabfe_viewer,
    _render_boresch_preview_summary,
    _render_qabfe_postwrite,
    _resolve_qabfe_hmr,
)

QABFE_FLAG_DEFS = (
    ("missing_stages", "Missing stages"),
    ("low_overlap", "Low overlap"),
    ("collinear_risk", "Collinear risk"),
    ("high_hyst", "High hysteresis"),
    ("extend_switch", "Extend switching"),
    ("incomplete_reps", "Incomplete reps"),
    ("implausible_dg", "Implausible |dG_bind| > 20"),
    ("excluded", "Excluded"),
)



def _badge_class(grade: str) -> str:
    return {
        "good": "md3-grade-badge md3-badge-good",
        "fair": "md3-grade-badge md3-badge-fair",
        "bad": "md3-grade-badge md3-badge-bad",
    }.get(grade, "md3-grade-badge md3-badge-missing")


def _render_qc_badge(html: Any, text: str, grade: str) -> Any:
    sym = GRADE_SYMBOLS.get(grade, "\u25cb")
    return html.Span(f"{sym} {text}", className=_badge_class(grade))


def _format_sub_text(html: Any, text: str) -> Any:
    """Render `_bind` / `_hyd` / `O_adj` with real HTML `<sub>` elements."""
    if "_bind" in text:
        parts = text.split("_bind")
        out = []  # type: List[Any]
        for idx, part in enumerate(parts):
            if idx > 0:
                out.append(html.Sub("bind"))
            if part:
                out.append(part)
        return out
    if "_hyd" in text:
        parts = text.split("_hyd")
        out = []
        for idx, part in enumerate(parts):
            if idx > 0:
                out.append(html.Sub("hyd"))
            if part:
                out.append(part)
        return out
    return text


def _render_cycle_table(html: Any, rows: Sequence[Mapping[str, Any]]) -> Any:
    if not rows:
        return build_empty_state(
            "Load a Q-ABFE run to inspect thermodynamic cycle components.",
            comp_id="qabfe-cycle-empty",
        )
    header = html.Tr(
        [
            html.Th("Component"),
            html.Th("Cycle Term"),
            html.Th("Raw \u0394G (kcal/mol)", className="md3-num md3-greek"),
            html.Th("Signed (kcal/mol)", className="md3-num md3-greek"),
            html.Th("SEM", className="md3-num"),
            html.Th(["Min ", html.Span("O", className="md3-italic"), html.Sub("adj")], className="md3-num"),
            html.Th("QC Status"),
        ]
    )
    body_rows = []
    for row in rows:
        raw_val = row.get("raw_dg_kcal")
        raw_str = _fmt_num(raw_val, signed=True, decimals=2)
        signed_str = _fmt_num(row.get("signed_dg_kcal", 0.0), signed=True, decimals=2)
        sem_str = _fmt_num(row.get("sem_kcal", 0.0), signed=False, decimals=2)
        ov_val = row.get("min_adjacent_overlap")
        ov_str = "\u2014" if ov_val is None else f"{float(ov_val):.3f}"
        grade = str(row.get("grade", "missing"))
        body_rows.append(
            html.Tr(
                [
                    html.Td(html.Code(_format_sub_text(html, str(row.get("component", ""))))),
                    html.Td(_format_sub_text(html, str(row.get("cycle_label", ""))), className="md3-greek"),
                    html.Td(raw_str, className="md3-num md3-greek"),
                    html.Td(signed_str, className="md3-num md3-greek"),
                    html.Td(sem_str, className="md3-num"),
                    html.Td(ov_str, className="md3-num"),
                    html.Td(status_pill(grade)),
                ]
            )
        )
    return html.Div(
        className="md3-table-scroll",
        children=[
            html.Table(
                className="md3-table",
                children=[html.Thead(header), html.Tbody(body_rows)],
            )
        ],
    )


def _qabfe_batch_strip_stats(stats_payload: Mapping[str, Any]) -> List[Dict[str, Any]]:
    metrics = stats_payload.get("metrics") or {}
    mode_lbl = str(metrics.get("mode") or "binding")
    by_mode = stats_payload.get("by_mode") or {}
    hyd_m = by_mode.get("hydration") or {}
    hyd_n = int(hyd_m.get("n_with_exp") or 0)
    n_exp = int(metrics.get("n_with_exp") or 0)
    pr = metrics.get("pearson_r")
    r_note = f" \u00b7 Pearson r = {pr:.2f}" if pr is not None and math.isfinite(float(pr)) else ""
    hyd_note = (
        f"; Hydration N = {hyd_n} (RMSE={_fmt_num(hyd_m.get('rmse_kcal'))})"
        if mode_lbl == "binding" and hyd_n > 0
        else ""
    )
    tip = (
        f"{mode_lbl.capitalize()} N = {n_exp} complete targets with experimental \u0394G{r_note}{hyd_note}"
        if n_exp > 0
        else "Attach experimental CSV/JSON via Project menu to compute validation stats"
    )
    return [
        {"label": "RMSE", "value": _fmt_num(metrics.get("rmse_kcal")), "tooltip": tip},
        {"label": "MUE", "value": _fmt_num(metrics.get("mue_kcal")), "tooltip": tip},
        {"label": "\u03c1", "value": _fmt_num(metrics.get("spearman_rho")), "tooltip": tip},
        {"label": "R\u00b2", "value": _fmt_num(metrics.get("r2")), "tooltip": tip},
        {"label": "\u03c4", "value": _fmt_num(metrics.get("kendall_tau")), "tooltip": tip},
    ]


def qabfe_status_and_flag_counts(
    targets: Sequence[Mapping[str, Any]],
    excluded_targets: Sequence[str] = (),
) -> Tuple[Dict[str, int], List[Dict[str, Any]]]:
    """Compute status chip counts and non-zero flag counts for Q-ABFE batch targets."""
    excl_set = set(str(t) for t in (excluded_targets or ()))
    bad_n = sum(1 for r in targets if str(r.get("grade") or "").lower() == "bad")
    fair_n = sum(1 for r in targets if str(r.get("grade") or "").lower() == "fair")
    good_n = sum(1 for r in targets if str(r.get("grade") or "").lower() == "good")
    status_counts = {"all": len(targets), "bad": bad_n, "fair": fair_n, "good": good_n}

    flag_counts = {k: 0 for k, _ in QABFE_FLAG_DEFS}
    for r in targets:
        nm = str(r.get("name") or "")
        for fk in qabfe_target_flags(r, is_excluded=(nm in excl_set)):
            if fk in flag_counts:
                flag_counts[fk] += 1
    flag_opts = [
        {"label": lbl, "value": key, "count": flag_counts[key]}
        for key, lbl in QABFE_FLAG_DEFS
    ]
    return status_counts, flag_opts


def filter_qabfe_targets(
    targets: Sequence[Mapping[str, Any]],
    *,
    status_filter: str = "all",
    selected_flags: Sequence[str] = (),
    search_query: str = "",
    excluded_targets: Sequence[str] = (),
    show_excluded_only: bool = False,
) -> List[Dict[str, Any]]:
    """Filter Q-ABFE batch targets by status chip, Flags multi-select, search text, and exclusions."""
    excl_set = set(str(t) for t in (excluded_targets or ()))
    st_key = str(status_filter or "all").lower()
    flag_set = set(str(f) for f in (selected_flags or ()) if str(f))
    q = str(search_query or "").strip().lower()

    out = []  # type: List[Dict[str, Any]]
    for r in targets:
        nm = str(r.get("name") or "")
        is_excl = nm in excl_set
        if show_excluded_only and not is_excl:
            continue
        gr = str(r.get("grade") or "missing").lower()
        if st_key in ("good", "fair", "bad") and gr != st_key:
            continue
        if flag_set:
            rflags = set(qabfe_target_flags(r, is_excluded=is_excl))
            if not flag_set.issubset(rflags):
                continue
        if q and q not in nm.lower():
            continue
        out.append(dict(r))
    return out


def _qabfe_status_display_parts(row: Mapping[str, Any]) -> Tuple[str, str, str]:
    gr = str(row.get("grade") or "missing").lower()
    if gr == "good":
        return "\u25cf Good", "is-good", "good"
    if gr == "fair":
        return "\u25b2 Fair", "is-fair", "fair"
    if gr == "bad":
        return "\u2715 Bad", "is-bad", "bad"
    return "\u25cb Missing", "is-missing", "missing"


def format_qabfe_batch_table_rows(
    batch_data: Mapping[str, Any],
    *,
    targets_subset: Optional[Sequence[Mapping[str, Any]]] = None,
    selected_target: Optional[str] = None,
    excluded_targets: Sequence[str] = (),
) -> List[Dict[str, Any]]:
    """Format Q-ABFE batch targets for AG Grid and HTML fallback table (units in headers only)."""
    targets = list(targets_subset if targets_subset is not None else (batch_data.get("targets") or []))
    runs = batch_data.get("runs") or {}
    excl_set = set(str(t) for t in (excluded_targets or ()))
    out = []  # type: List[Dict[str, Any]]
    for row in targets:
        nm = str(row.get("name") or "")
        run_rec = runs.get(nm) if isinstance(runs, Mapping) else None
        dg_c = row.get("dg_calc_kcal")
        sem = row.get("sem_kcal")
        is_hyd = str(row.get("mode") or "abfe").strip().lower() == "hydration"
        impl_tag = " [!]" if (not is_hyd and dg_c is not None and abs(float(dg_c)) > 20.0) else ""
        dg_txt = (
            f"{_fmt_num(dg_c, signed=True)} \u00b1 {_fmt_num(sem)}{impl_tag}"
            if dg_c is not None
            else "\u2014"
        )
        min_ov = compute_run_min_overlap(run_rec)
        status_disp, status_cls, _ = _qabfe_status_display_parts(row)
        out.append(
            {
                "name": nm,
                "mode": "hydration" if is_hyd else "abfe",
                "mode_label": "Hyd" if is_hyd else "Bind",
                "dg_calc_sem": dg_txt,
                "dg_bind_sem": "\u2014" if is_hyd else dg_txt,
                "dg_hyd_sem": dg_txt if is_hyd else "\u2014",
                "dg_exp": _fmt_num(row.get("dg_exp_kcal"), signed=True),
                "error": _fmt_num(row.get("residual_kcal"), signed=True),
                "stages": f"{row.get('n_stages_present', 0)}/{row.get('n_stages_expected', 0)}",
                "min_overlap": _fmt_num(min_ov),
                "status_display": status_disp,
                "status_reason_full": format_qabfe_status_reason(row, short=False),
                "status_class": status_cls,
                "excluded": nm in excl_set,
                "selected": selected_target is not None and nm == selected_target,
            }
        )
    return out


def _batch_table_mode(targets: Sequence[Mapping[str, Any]]) -> str:
    has_bind = any(str(r.get("mode") or "abfe").strip().lower() != "hydration" for r in targets)
    has_hyd = any(str(r.get("mode") or "abfe").strip().lower() == "hydration" for r in targets)
    if has_bind and has_hyd:
        return "mixed"
    if has_hyd:
        return "hydration"
    return "abfe"


def build_qabfe_ag_grid_columns(*, mode: str = "abfe") -> List[Dict[str, Any]]:
    """Return AG Grid column definitions fitting 45% pane at 1440 px with zero horizontal scroll."""
    cell_pad = {"paddingLeft": "5px", "paddingRight": "5px", "fontSize": "12px"}
    num = {
        "sortable": True,
        "type": "rightAligned",
        "cellClass": "md3-num",
        "cellStyle": cell_pad,
    }
    name_col = {
        "field": "name",
        "headerName": "Target",
        "headerTooltip": hint_text("table.col.id"),
        "checkboxSelection": True,
        "headerCheckboxSelection": True,
        "sortable": True,
        "pinned": "left",
        "minWidth": 108,
        "flex": 1.25,
        "cellStyle": {"paddingLeft": "4px", "paddingRight": "5px", "fontSize": "12px"},
    }
    status_col = {
        "field": "status_display",
        "headerName": "Status",
        "headerTooltip": hint_text("table.col.status"),
        "tooltipField": "status_reason_full",
        "sortable": True,
        "minWidth": 82,
        "flex": 1.05,
        "cellStyle": cell_pad,
    }
    if mode == "mixed":
        return [
            name_col,
            dict(
                num,
                field="dg_bind_sem",
                headerName="\u0394G bind (kcal/mol)",
                headerTooltip=hint_text("table.col.dg_bind"),
                minWidth=86,
                flex=1.0,
                wrapHeaderText=True,
            ),
            dict(
                num,
                field="dg_hyd_sem",
                headerName="\u0394G hyd (kcal/mol)",
                headerTooltip="Calculated hydration free energy (\u0394G_hyd \u00b1 SEM)",
                minWidth=84,
                flex=1.0,
                wrapHeaderText=True,
            ),
            dict(
                num,
                field="dg_exp",
                headerName="Exp",
                headerTooltip=hint_text("table.col.exp"),
                minWidth=48,
                flex=0.55,
                wrapHeaderText=True,
            ),
            dict(num, field="error", headerName="Error", headerTooltip=hint_text("table.col.error"), minWidth=48, flex=0.55),
            dict(
                num,
                field="stages",
                headerName="Stages",
                headerTooltip=hint_text("table.col.stages"),
                minWidth=50,
                flex=0.55,
                wrapHeaderText=True,
            ),
            status_col,
        ]
    dg_hdr = "\u0394G hyd (kcal/mol)" if mode == "hydration" else "\u0394G bind (kcal/mol)"
    dg_tip = "Calculated hydration free energy (\u0394G_hyd \u00b1 SEM)" if mode == "hydration" else hint_text("table.col.dg_bind")
    return [
        name_col,
        dict(
            num,
            field="dg_calc_sem",
            headerName=dg_hdr,
            headerTooltip=dg_tip,
            minWidth=92,
            flex=1.05,
            wrapHeaderText=True,
        ),
        dict(
            num,
            field="dg_exp",
            headerName="Exp",
            headerTooltip=hint_text("table.col.exp"),
            minWidth=48,
            flex=0.60,
            wrapHeaderText=True,
        ),
        dict(num, field="error", headerName="Error", headerTooltip=hint_text("table.col.error"), minWidth=48, flex=0.60),
        dict(
            num,
            field="stages",
            headerName="Stages",
            headerTooltip=hint_text("table.col.stages"),
            minWidth=52,
            flex=0.65,
            wrapHeaderText=True,
        ),
        dict(
            num,
            field="min_overlap",
            headerName="Min ov.",
            headerTooltip=hint_text("table.col.min_overlap"),
            minWidth=58,
            flex=0.65,
            wrapHeaderText=True,
        ),
        status_col,
    ]


def _render_batch_table(
    html: Any,
    batch_data: Mapping[str, Any],
    *,
    targets_subset: Optional[Sequence[Mapping[str, Any]]] = None,
    selected_target: Optional[str] = None,
    excluded_targets: Sequence[str] = (),
) -> Any:
    targets = list(targets_subset if targets_subset is not None else (batch_data.get("targets") or []))
    if not targets:
        empty = build_empty_state(
            "No Q-ABFE batch targets match the current filters.",
            comp_id="qabfe-table-empty",
        )
        if dag is not None:
            return html.Div(
                children=[
                    empty,
                    html.Div(
                        style={"display": "none"},
                        children=[
                            dag.AgGrid(
                                id="qabfe-triage-grid",
                                rowData=[],
                                columnDefs=build_qabfe_ag_grid_columns(),
                            )
                        ],
                    ),
                ]
            )
        return empty
    table_mode = _batch_table_mode(targets)
    formatted = format_qabfe_batch_table_rows(
        batch_data,
        targets_subset=targets,
        selected_target=selected_target,
        excluded_targets=excluded_targets,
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
            id="qabfe-triage-grid",
            rowData=formatted,
            columnDefs=build_qabfe_ag_grid_columns(mode=table_mode),
            columnSize="responsiveSizeToFit",
            defaultColDef={"resizable": True, "sortable": True, "suppressMenuHide": True, "wrapHeaderText": True, "autoHeaderHeight": True},
            getRowId="params.data.name",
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

    if table_mode == "mixed":
        headers = [
            ("Target", ""),
            ("\u0394G_bind \u00b1 SEM (kcal/mol)", "md3-num md3-greek"),
            ("\u0394G_hyd \u00b1 SEM (kcal/mol)", "md3-num md3-greek"),
            ("\u0394G exp (kcal/mol)", "md3-num md3-greek"),
            ("Error", "md3-num"),
            ("Stages", "md3-num"),
            ("Status", ""),
        ]
    else:
        dg_col_hdr = "\u0394G_hyd \u00b1 SEM (kcal/mol)" if table_mode == "hydration" else "\u0394G_bind \u00b1 SEM (kcal/mol)"
        headers = [
            ("Target", ""),
            (dg_col_hdr, "md3-num md3-greek"),
            ("\u0394G exp (kcal/mol)", "md3-num md3-greek"),
            ("Error", "md3-num"),
            ("Stages", "md3-num"),
            ("Min ov.", "md3-num"),
            ("Status", ""),
        ]
    body_rows = []
    for row in formatted:
        cls = []
        if row.get("excluded"):
            cls.append("is-excluded")
        if row.get("selected"):
            cls.append("is-selected")
        val_cells = (
            [
                html.Td(row["dg_bind_sem"], className="md3-num md3-greek"),
                html.Td(row["dg_hyd_sem"], className="md3-num md3-greek"),
                html.Td(row["dg_exp"], className="md3-num md3-greek"),
                html.Td(row["error"], className="md3-num"),
                html.Td(row["stages"], className="md3-num"),
            ]
            if table_mode == "mixed"
            else [
                html.Td(row["dg_calc_sem"], className="md3-num md3-greek"),
                html.Td(row["dg_exp"], className="md3-num md3-greek"),
                html.Td(row["error"], className="md3-num"),
                html.Td(row["stages"], className="md3-num"),
                html.Td(row["min_overlap"], className="md3-num"),
            ]
        )
        body_rows.append(
            html.Tr(
                className=" ".join(cls),
                children=[
                    html.Td(
                        with_hint(
                            html.Button(
                                row["name"],
                                id={"type": "qabfe-row-btn", "index": row["name"]},
                                n_clicks=0,
                                type="button",
                                className="md3-btn-ghost",
                                **{"aria-label": f"Inspect target {row['name']}"},
                            ),
                            text="Inspect target diagnostics",
                        )
                    ),
                    *val_cells,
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
        id="qabfe-triage-grid",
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



def _render_overlap_graph_or_empty(
    dcc: Any,
    run_data: Mapping[str, Any],
    *,
    stage_key: Optional[str],
    rep_idx: int,
    theme: str = "light",
) -> Any:
    if str(run_data.get("protocol", "eq")) == "neq" or not (run_data.get("stages") or {}):
        return build_empty_state(
            "MBAR overlap matrix applies to equilibrium (EQ) runs; see Convergence for NEQ work overlap.",
            comp_id="qabfe-overlap-empty",
        )
    fig = build_mbar_overlap_figure(
        run_data, stage_key=stage_key, replicate_idx=rep_idx, theme=theme, show_title=False
    )
    has_heatmap = any(getattr(tr, "type", "") == "heatmap" for tr in fig.data)
    if not has_heatmap:
        return build_empty_state(
            f"No MBAR overlap matrix available for {stage_key or 'selected stage'}.",
            comp_id="qabfe-overlap-empty",
        )
    return dcc.Graph(
        id="md3-qabfe-overlap-graph",
        figure=fig,
        config=QFEP_GRAPH_CONFIG,
        style={"height": "410px"},
    )


def _render_conv_graph_or_empty(
    dcc: Any,
    run_data: Mapping[str, Any],
    *,
    stage_key: Optional[str],
    theme: str = "light",
) -> Any:
    fig = build_stage_convergence_figure(
        run_data,
        stage_key=stage_key,
        leg=stage_key or "water",
        theme=theme,
        show_title=False,
    )
    if not fig.data:
        return build_empty_state(
            f"No convergence profile available for {stage_key or 'selected stage'}.",
            comp_id="qabfe-conv-empty",
        )
    return dcc.Graph(
        id="md3-qabfe-convergence-graph",
        figure=fig,
        config=QFEP_GRAPH_CONFIG,
        style={"height": "490px"},
    )


def _render_qabfe_diagnostic_tab(
    html: Any,
    dcc: Any,
    tab_key: str,
    run_data: Optional[Mapping[str, Any]],
    *,
    stage_key: Optional[str] = None,
    rep_idx: int = 0,
    theme: str = "light",
    in_drawer: bool = False,
) -> Any:
    data = dict(run_data or {})
    if not data or data.get("status") in (None, "empty", "missing") and not data.get("stages") and not data.get("legs"):
        return build_empty_state(
            "Load a Q-ABFE run to inspect cycle, overlap, convergence and Boresch diagnostics.",
            comp_id="qabfe-tab-empty",
        )

    tab = str(tab_key or "cycle")
    if tab == "cycle":
        wf_fig = build_cycle_waterfall_figure(data, theme=theme, show_title=False)
        cycle_rows = build_cycle_component_table(data)
        cycle_children = [
            dcc.Graph(
                id="md3-qabfe-waterfall-graph",
                figure=wf_fig,
                config=QFEP_GRAPH_CONFIG,
                style={"height": "390px"},
            ),
            html.Div(
                id="md3-qabfe-cycle-table",
                children=_render_cycle_table(html, cycle_rows),
            ),
        ]
        if in_drawer:
            return html.Div(
                style={"display": "flex", "flexDirection": "column", "gap": "14px"},
                children=cycle_children,
            )
        return html.Div(
            className="md3-qabfe-cycle-grid",
            children=cycle_children,
        )

    stage_opts, first_stage = _stage_options_for_run(data)
    chosen_stage = stage_key if any(o["value"] == stage_key for o in stage_opts) else first_stage

    if tab == "overlap":
        if str(data.get("protocol", "eq")) == "neq" or not (data.get("stages") or {}):
            return build_empty_state(
                "MBAR overlap matrix applies to equilibrium (EQ) runs; see Convergence for NEQ work overlap.",
                comp_id="qabfe-overlap-empty",
            )
        n_reps = len(((data.get("stages") or {}).get(chosen_stage or "") or {}).get("replicates") or [])
        ctrl_row = html.Div(
            style={"display": "flex", "gap": "12px", "alignItems": "flex-end", "flexWrap": "wrap", "marginBottom": "10px"},
            children=[
                html.Div(
                    style={"minWidth": "190px", "flex": "1 1 190px"},
                    children=_labeled_dropdown(
                        html,
                        dcc,
                        "Stage",
                        "md3-qabfe-stage-select",
                        stage_opts,
                        value=chosen_stage,
                        clearable=False,
                    ),
                ),
                html.Div(
                    style={"minWidth": "120px"},
                    children=_labeled_input(
                        html,
                        dcc,
                        f"Replicate (0\u2013{max(0, n_reps - 1)})",
                        "md3-qabfe-rep-select",
                        value=rep_idx,
                        input_type="number",
                    ),
                ),
            ],
        )
        return html.Div(
            children=[
                ctrl_row,
                html.Div(
                    id="md3-qabfe-overlap-slot",
                    children=_render_overlap_graph_or_empty(
                        dcc, data, stage_key=chosen_stage, rep_idx=rep_idx, theme=theme
                    ),
                ),
            ]
        )

    if tab == "convergence":
        if not (data.get("stages") or {}) and not (data.get("neq_work_traces") or {}):
            return build_empty_state(
                "No convergence profiles available for this run.",
                comp_id="qabfe-conv-empty",
            )
        ctrl_row = html.Div(
            style={"display": "flex", "gap": "12px", "alignItems": "flex-end", "flexWrap": "wrap", "marginBottom": "10px"},
            children=[
                html.Div(
                    style={"minWidth": "200px", "maxWidth": "280px", "flex": "1 1 200px"},
                    children=_labeled_dropdown(
                        html,
                        dcc,
                        "Stage / Leg",
                        "md3-qabfe-conv-stage-select",
                        stage_opts,
                        value=chosen_stage,
                        clearable=False,
                    ),
                )
            ],
        )
        return html.Div(
            children=[
                ctrl_row,
                html.Div(
                    id="md3-qabfe-conv-slot",
                    children=_render_conv_graph_or_empty(dcc, data, stage_key=chosen_stage, theme=theme),
                ),
            ]
        )

    if tab == "sampling":
        return render_sampling_view(
            data.get("sampling"),
            theme=theme,
            graph_id="md3-qabfe-sampling-graph",
            html=html,
            dcc=dcc,
        )

    if tab == "buried_water":
        return render_buried_water_view(
            data.get("buried_water"),
            theme=theme,
            graph_id="md3-qabfe-buried-water-graph",
            html=html,
            dcc=dcc,
        )

    if tab == "run":
        return render_run_status_table(
            data.get("run_status") or [],
            table_id="md3-qabfe-run-status-table",
            html=html,
        )

    # tab == "boresch"
    boresch_logs = data.get("boresch_logs") or {}
    if str(data.get("mode", "abfe")) == "hydration" or int(boresch_logs.get("n_loaded") or 0) == 0:
        return build_empty_state(
            "No .boresch restraint logs (hydration run or missing complex/1.restr logs).",
            comp_id="qabfe-boresch-empty",
        )
    boresch_fig = build_boresch_diagnostics_figure(
        boresch_logs,
        boresch_params=data.get("boresch_params"),
        theme=theme,
        show_title=False,
    )
    return dcc.Graph(
        id="md3-qabfe-boresch-graph",
        figure=boresch_fig,
        config=QFEP_GRAPH_CONFIG,
        style={"height": "520px"},
    )


def _drawer_summary_for_run(
    target_row: Optional[Mapping[str, Any]],
    run_data: Optional[Mapping[str, Any]],
) -> List[Tuple[str, str]]:
    if not run_data and not target_row:
        return []
    r = target_row or {}
    d = run_data or {}
    dg_val = r.get("dg_calc_kcal") if r else d.get("dg_total_kcal")
    sem_val = r.get("sem_kcal") if r else d.get("sem_kcal")
    dg_txt = f"{_fmt_num(dg_val, signed=True)} \u00b1 {_fmt_num(sem_val)} kcal/mol" if dg_val is not None else "\u2014"
    stages_txt = f"{d.get('n_stages_present', r.get('n_stages_present', 0))}/{d.get('n_stages_expected', r.get('n_stages_expected', 0))}"
    min_ov = compute_run_min_overlap(d)
    return [
        ("\u0394G calc", dg_txt),
        ("Exp", _fmt_num(r.get("dg_exp_kcal"), signed=True)),
        ("Error", _fmt_num(r.get("residual_kcal"), signed=True)),
        ("Stages", stages_txt),
        ("Min overlap", _fmt_num(min_ov)),
    ]


def _pick_first_valid_target(batch_data: Mapping[str, Any]) -> Optional[str]:
    targets = list(batch_data.get("targets") or [])
    if not targets:
        return None
    for row in targets:
        if row.get("status") != "empty":
            return str(row["name"])
    return str(targets[0]["name"])


def _build_qabfe_analyze_children(
    html: Any,
    dcc: Any,
    *,
    theme: str,
    proj_path: str,
    initial_run: Mapping[str, Any],
    initial_batch: Mapping[str, Any],
    selected_target: Optional[str] = None,
) -> List[Any]:
    targets = list(initial_batch.get("targets") or [])
    is_batch = len(targets) > 1
    resubmit_opts = _resubmit_stage_choices(initial_run)

    if is_batch:
        sel_target = selected_target or _pick_first_valid_target(initial_batch)
        stats_payload = compute_qabfe_batch_summary_stats(initial_batch)
        status_counts, flag_opts = qabfe_status_and_flag_counts(targets)
        has_exp = int((stats_payload.get("metrics") or {}).get("n_with_exp") or 0) > 0
        has_abfe = any(str(r.get("mode", "abfe")).lower() != "hydration" for r in targets)
        has_hyd = any(str(r.get("mode", "abfe")).lower() == "hydration" for r in targets)
        if has_abfe and has_hyd:
            bar_title = [html.Span(["\u0394G", html.Sub("bind"), " & \u0394G", html.Sub("hyd"), " by Target"])]
        elif has_abfe:
            bar_title = [html.Span(["\u0394G", html.Sub("bind"), " by Target"])]
        else:
            bar_title = [html.Span(["\u0394G", html.Sub("hyd"), " by Target"])]

        summary_strip = build_summary_strip(
            "qabfe",
            estimators=None,
            item_label="targets",
            counts=stats_payload,
            stats=_qabfe_batch_strip_stats(stats_payload),
            has_experimental=has_exp,
            excluded_count=0,
            extra_actions=[
                {"id": "qabfe-recompute-btn", "label": "Recompute estimators"},
                {"id": "qabfe-export-csv-btn", "label": "Export Benchmark CSV"},
            ],
            add_exp_action_id="qabfe-add-exp-csv-btn" if not has_exp else None,
        )

        bar_fig = build_batch_dg_bar_figure(
            initial_batch,
            theme=theme,
            selected_target=sel_target,
            show_title=False,
        )
        bar_export_btn = icon_button(
            {"type": EXPORT_FIG_OPEN_TYPE, "index": "md3-qabfe-batch-bar-graph"},
            "export",
            aria_label="Export bar figure",
            hint_key="results.export_fig",
        )

        split_view = build_split_primary_table(
            "qabfe",
            primary_title=bar_title,
            primary_content=dcc.Graph(
                id="md3-qabfe-batch-bar-graph",
                figure=bar_fig,
                config=QFEP_GRAPH_CONFIG,
                responsive=True,
                style={"height": "470px", "width": "100%"},
            ),
            primary_toolbar_extra=[bar_export_btn],
            show_reset_btn=False,
            show_fullscreen_btn=False,
            table_title="Targets",
            table_content=_render_batch_table(
                html,
                initial_batch,
                selected_target=sel_target,
            ),
            status_counts=status_counts,
            active_status="all",
            flag_options=flag_opts,
            selected_flags=[],
            search_placeholder="Filter targets",
            selected_count=0,
        )

        corr_plots = []  # type: List[Any]
        if has_exp:
            corr_plots.append(
                html.Div(
                    style={"gridColumn": "1 / -1", "minWidth": 0, "width": "100%"},
                    children=[
                        dcc.Graph(
                            id="md3-qabfe-batch-corr-graph",
                            figure=build_batch_correlation_figure(
                                initial_batch,
                                theme=theme,
                                selected_target=sel_target,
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
                "qabfe",
                title="Experimental Correlation",
                has_experimental=True,
                show_mode_toggle=False,
                show_ols=True,
                show_quadrants=False,
                export_graph_id="md3-qabfe-batch-corr-graph",
                plots=corr_plots,
            )
            if has_exp
            else None
        )

        detail_drawer = build_detail_drawer(
            "qabfe",
            title=sel_target or "Target Details",
            is_open=False,
            tabs=[
                {"id": "cycle", "label": "Cycle"},
                {"id": "overlap", "label": "Overlap"},
                {"id": "convergence", "label": "Convergence"},
                {"id": "boresch", "label": "Boresch"},
                {"id": "sampling", "label": "Sampling"},
                {"id": "buried_water", "label": "Buried Water"},
                {"id": "run", "label": "Run Status"},
            ],
            active_tab="cycle",
            tab_body=[],
        )

        resub_dialog = build_resubmission_dialog(
            "qabfe",
            is_open=False,
            legs_options=resubmit_opts,
            selected_legs=[o["value"] for o in resubmit_opts],
            output_path=str(Path(proj_path) / "resubmit_selected.sh") if proj_path else "resubmit_selected.sh",
        )

        hidden_export_children = []  # type: List[Any]
        if not has_exp:
            # Keep correlation graph ID mounted with zero empty axes so clickData Input never drops callbacks.
            hidden_export_children.append(html.Div(id="md3-qabfe-batch-corr-graph"))

        hidden_export_triggers = html.Div(
            style={"display": "none"},
            children=hidden_export_children,
        )

        compare_card = html.Section(
            id="md3-qabfe-sec-compare",
            className="md3-card",
            children=[
                html.Div(
                    className="md3-card-title-row",
                    children=[
                        with_hint(html.H3("Compare vs QligFEP"), "qabfe.results.compare"),
                        icon_button(
                            {"type": EXPORT_FIG_OPEN_TYPE, "index": "md3-qabfe-compare-graph"},
                            "export",
                            aria_label="Export comparison figure",
                            hint_key="results.export_fig",
                        ),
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
                            type="button",
                            className="md3-btn",
                        ),
                    ],
                ),
                html.Div(id="md3-qabfe-compare-metrics", className="md3-kpi-strip"),
                html.Div(
                    id="md3-qabfe-compare-graph-wrap",
                    style={"display": "none"},
                    children=[
                        dcc.Graph(
                            id="md3-qabfe-compare-graph",
                            figure=build_abfe_vs_rbfe_figure(None, theme=theme),
                            config=QFEP_GRAPH_CONFIG,
                        ),
                    ],
                ),
            ],
        )

        return [
            summary_strip,
            html.Div(id="md3-qabfe-report-status", className="md3-caption"),
            split_view,
            *( [corr_card] if corr_card is not None else [] ),
            compare_card,
            detail_drawer,
            resub_dialog,
            hidden_export_triggers,
        ]

    # Single Run mode (targets <= 1): summary strip + Cycle | Overlap | Convergence | Boresch tabs
    data = dict(initial_run or {})
    grade = str(data.get("grade") or "missing").lower()
    has_run = bool(data and data.get("status") not in (None, "empty", "missing"))
    single_counts = {
        "total": 1 if has_run else 0,
        "bad": 1 if has_run and grade == "bad" else 0,
        "fair": 1 if has_run and grade == "fair" else 0,
        "good": 1 if has_run and grade == "good" else 0,
    }
    dg_val = data.get("dg_total_kcal")
    sem_val = data.get("sem_kcal")
    dg_lbl = ["\u0394G", html.Sub("hyd")] if data.get("mode") == "hydration" else ["\u0394G", html.Sub("bind")]
    dg_plain = "\u0394G_hyd" if data.get("mode") == "hydration" else "\u0394G_bind"
    dg_str = f"{_fmt_num(dg_val, signed=True)} \u00b1 {_fmt_num(sem_val)}" if dg_val is not None else "\u2014"
    stages_str = (
        f"{data.get('n_stages_present', 0)}/{data.get('n_stages_expected', 0)}" if has_run else "\u2014"
    )
    min_ov_str = _fmt_num(compute_run_min_overlap(data))
    reason_str = format_qabfe_status_reason(data, short=False)
    single_stats = [
        {"label": dg_lbl, "plain_label": dg_plain, "value": dg_str, "tooltip": reason_str or "Calculated free energy"},
        {"label": "Stages", "value": stages_str, "tooltip": "Completed stages or legs"},
        {"label": "Min overlap", "value": min_ov_str, "tooltip": "Minimum adjacent overlap"},
    ]
    proto_lbl = str(data.get("protocol") or "eq").upper()
    mode_lbl = "Hydration" if data.get("mode") == "hydration" else "ABFE"
    extra_ctrls = [
        html.Span(f"{proto_lbl} \u00b7 {mode_lbl}", className="md3-workflow-pill"),
        html.Span(
            id="qabfe-single-status-reason",
            className="md3-caption",
            children=reason_str if has_run else "",
        ),
    ]

    summary_strip = build_summary_strip(
        "qabfe",
        estimators=None,
        item_label="run",
        counts=single_counts,
        stats=single_stats,
        empty_stats_text=None,
        excluded_count=0,
        extra_controls=extra_ctrls,
        extra_actions=[
            {"id": "qabfe-recompute-btn", "label": "Recompute estimators"},
            {"id": "qabfe-export-csv-btn", "label": "Export Benchmark CSV"},
            {"id": "qabfe-single-resubmit-btn", "label": "Resubmit stages"},
        ],
    )

    tabs_card = html.Section(
        id="qabfe-single-diagnostics-card",
        className="md3-card",
        children=[
            html.Div(
                className="md3-card-title-row",
                children=[
                    html.H3("Diagnostics"),
                    icon_button(
                        {"type": EXPORT_FIG_OPEN_TYPE, "index": "md3-qabfe-waterfall-graph"},
                        "export",
                        aria_label="Export figure",
                        hint_key="results.export_fig",
                    ),
                ],
            ),
            dcc.Tabs(
                id="qabfe-single-tabs",
                value="cycle",
                children=[
                    dcc.Tab(label="Cycle", value="cycle"),
                    dcc.Tab(label="Overlap", value="overlap"),
                    dcc.Tab(label="Convergence", value="convergence"),
                    dcc.Tab(label="Boresch", value="boresch"),
                    dcc.Tab(label="Sampling", value="sampling"),
                    dcc.Tab(label="Buried Water", value="buried_water"),
                    dcc.Tab(label="Run Status", value="run"),
                ],
            ),
            html.Div(
                id="qabfe-single-tab-body",
                style={"marginTop": "14px"},
                children=_render_qabfe_diagnostic_tab(
                    html, dcc, "cycle", data, theme=theme, in_drawer=False
                ),
            ),
        ],
    )

    resub_dialog = build_resubmission_dialog(
        "qabfe",
        is_open=False,
        legs_options=resubmit_opts,
        selected_legs=[o["value"] for o in resubmit_opts],
        output_path=str(Path(proj_path) / "resubmit_selected.sh") if proj_path else "resubmit_selected.sh",
    )

    return [
        summary_strip,
        html.Div(id="md3-qabfe-report-status", className="md3-caption"),
        tabs_card,
        resub_dialog,
    ]


def build_qabfe_tab(
    *,
    theme: str = "light",
    project_state: Optional[Mapping[str, Any]] = None,
    mode: str = "analyze",
    user_path: Optional[Union[Path, str]] = None,
    hpc_backend: Any = None,
    setup_intent: Optional[Mapping[str, Any]] = None,
    **_: Any,
) -> Any:
    """Build the Q-ABFE panel, rendering ONLY Setup (``mode="setup"``) or Results (``"analyze"``)."""
    dash_mods = get_dash_modules()
    dcc = dash_mods["dcc"]
    html = dash_mods["html"]

    proj_path = str((project_state or {}).get("resolved_root") or (project_state or {}).get("path") or "")
    wf = str((project_state or {}).get("workflow") or "")
    exp_path = (project_state or {}).get("experimental_path") or None
    active_mode = normalize_mode(mode)
    intent_dict = dict(setup_intent or {})
    intent = str(intent_dict.get("intent") or "").lower()

    initial_run = {}  # type: Dict[str, Any]
    initial_batch = {}  # type: Dict[str, Any]
    selected_target = None  # type: Optional[str]
    if active_mode == "analyze" and proj_path and Path(proj_path).exists():
        if wf == "qabfe_batch":
            initial_batch = load_qabfe_batch(proj_path, exp_data=exp_path)
            selected_target = _pick_first_valid_target(initial_batch)
            if selected_target:
                initial_run = (initial_batch.get("runs") or {}).get(selected_target, {})
        elif wf == "qabfe":
            initial_run = load_qabfe_run(proj_path)
        else:
            probe = load_qabfe_batch(proj_path, exp_data=exp_path)
            if len(probe.get("targets") or []) > 1:
                initial_batch = probe
                selected_target = _pick_first_valid_target(initial_batch)
                if selected_target:
                    initial_run = (initial_batch.get("runs") or {}).get(selected_target, {})
            else:
                initial_run = load_qabfe_run(proj_path)

    if active_mode == "setup":
        env_info = get_execution_environment(hpc_backend)
        if intent == "duplicate":
            src_dir = str(intent_dict.get("source_path") or proj_path or "")
            prov_wf = wf if wf in ("qabfe", "qabfe_batch") else "qabfe"
            prov = load_setup_provenance(src_dir, prov_wf)
            copy_dir = "{0}_copy".format(src_dir.rstrip("/")) if src_dir else "qabfe_run_copy"
            setup_children = _build_qabfe_setup_children(
                html,
                dcc,
                theme=theme,
                user_path=user_path,
                env=env_info,
                prefill=prov,
                copy_dir=copy_dir,
            )
        elif (
            proj_path
            and Path(proj_path).is_dir()
            and wf in ("", "qabfe", "qabfe_batch", "unknown")
            and intent not in ("new", "duplicate")
            and has_existing_run_or_manifest(proj_path, wf or "qabfe")
        ):
            prov = load_setup_provenance(proj_path, wf if wf in ("qabfe", "qabfe_batch") else "qabfe")
            setup_children = _build_qabfe_asrun(html, dcc, theme=theme, project_dir=proj_path, provenance=prov)
        else:
            setup_children = _build_qabfe_setup_children(
                html, dcc, theme=theme, user_path=user_path, env=env_info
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
            selected_target=selected_target,
        )

    return html.Div(
        id="md3-qabfe-tab",
        children=[
            dcc.Store(id="md3-qabfe-run-store", data=initial_run),
            dcc.Store(id="md3-qabfe-batch-store", data=initial_batch),
            dcc.Store(id="md3-qabfe-boresch-store", data={}),
            dcc.Store(id=SELECTED_TARGET_STORE, data=selected_target),
            dcc.Store(id="qabfe-drawer-open-store", data=False),
            dcc.Store(id="qabfe-excluded-store", data=[]),
            dcc.Store(id="qabfe-show-excluded-store", data=False),
            dcc.Store(id="qabfe-resub-open-store", data=False),
            dcc.Store(id="qabfe-resub-targets-store", data=[]),
            dcc.Store(id="qabfe-project-dir-store", data=proj_path),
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



__all__ = ["SELECTED_TARGET_STORE", "QABFE_FLAG_DEFS", "build_qabfe_tab"]
