"""Q-ABFE Dash tab — Setup (Mode A) and Results on shared v3 template (Batch & Single Run).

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


def _fmt_num(val: Optional[float], *, signed: bool = False, decimals: int = 2) -> str:
    if val is None:
        return "\u2014"
    v = float(val)
    if not math.isfinite(v):
        return "\u2014"
    fmt = "{0:." + str(decimals) + "f}"
    if signed:
        if v < 0:
            return "\u2212" + fmt.format(abs(v))
        if v > 0:
            return "+" + fmt.format(v)
        return fmt.format(0.0)
    return fmt.format(v)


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
    hint_key: Optional[str] = None,
    disabled: bool = False,
    wrapper_id: Optional[str] = None,
    wrapper_style: Optional[Dict[str, Any]] = None,
) -> Any:
    lbl = html.Label(label, htmlFor=comp_id, style={"fontSize": "0.82rem", "fontWeight": "700"})
    if hint_key:
        lbl = with_hint(lbl, hint_key)
    wrap_kw = {}  # type: Dict[str, Any]
    if wrapper_id:
        wrap_kw["id"] = wrapper_id
    if wrapper_style is not None:
        wrap_kw["style"] = wrapper_style
    return html.Div(
        children=[
            lbl,
            dcc.Input(
                id=comp_id,
                type=input_type,
                value=value,
                placeholder=placeholder,
                disabled=disabled,
                className="md3-input",
                style={"width": "100%", "boxSizing": "border-box"},
            ),
        ],
        **wrap_kw,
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
    hint_key: Optional[str] = None,
    disabled: bool = False,
    wrapper_id: Optional[str] = None,
    wrapper_style: Optional[Dict[str, Any]] = None,
) -> Any:
    lbl = html.Label(label, htmlFor=comp_id, style={"fontSize": "0.82rem", "fontWeight": "700"})
    if hint_key:
        lbl = with_hint(lbl, hint_key)
    wrap_kw = {}  # type: Dict[str, Any]
    if wrapper_id:
        wrap_kw["id"] = wrapper_id
    if wrapper_style is not None:
        wrap_kw["style"] = wrapper_style
    return html.Div(
        children=[
            lbl,
            dcc.Dropdown(
                id=comp_id,
                options=list(options),
                value=value,
                clearable=clearable,
                disabled=disabled,
            ),
        ],
        **wrap_kw,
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


def _qabfe_viewer(spec: Optional[Mapping[str, Any]], *, theme: str, nonce: Any = 0, asrun: bool = False) -> List[Any]:
    """Render 160 px sphere placeholder until protein & anchors load, or WebGL/Mol* (1-line in As-run)."""
    html = get_dash_modules()["html"]
    has_struct = bool(spec and (spec.get("pdb_path") or spec.get("pdb_text") or spec.get("protein_anchors")))
    if not has_struct:
        if asrun:
            return [html.P("Protein PDB: unknown (no 3D scene recorded)", className="md3-caption")]
        return [
            build_viewer_placeholder(
                "Load a protein to preview the sphere",
                comp_id="md3-qabfe-mol-placeholder",
            )
        ]
    if get_dash_modules().get("dash_molstar") is None:
        if asrun:
            pdb_name = Path(str(spec.get("pdb_path") or "")).name if spec else "protein.pdb"
            return [html.P(f"3D complex: {pdb_name} (3D viewer requires WebGL)", className="md3-caption")]
        return [
            html.Div(
                id="md3-qabfe-mol-webgl-fallback",
                className="md3-viewer-placeholder",
                children=[html.Span("3D view needs WebGL", className="md3-caption")],
            )
        ]
    return [
        html.Div(
            key=f"md3-qabfe-mol-{nonce or 0}",
            children=[
                build_mol_viewer_component(
                    dict(spec), theme=theme, component_id="md3-qabfe-mol-viewer", height="320px"
                )
            ],
        )
    ]


def _compute_qabfe_review_and_steps(
    *,
    ligand_path: Optional[str],
    protein_pdb: Optional[str],
    out_dir: Optional[str],
    lig_resname: Optional[str],
    center_str: Optional[str],
    sphere_radius: Any,
    mode_val: Optional[str],
    protocol_val: Optional[str],
    charge_mode: Optional[str],
    softcore: Optional[str],
    ff_val: Optional[str],
    timestep: Optional[str],
    hmr_mass: Any,
    fast_nonbond_toggle: Any,
    nb_precision: Optional[str],
    cluster_val: Optional[str],
    replicates: Any,
    temperature: Any,
    n_restr: Any,
    n_elec: Any,
    n_vdw: Any,
    prod_steps: Any,
    n_switches: Any,
    switch_steps: Any,
    setup_flags: Any,
    scratch_dir: Optional[str],
    hmr_toggle: Any,
    hmr_qatoms_toggle: Any,
    boresch_state: Optional[Mapping[str, Any]] = None,
    thermostat: Optional[str] = None,
    tau_t: Any = None,
    membrane_preset: Optional[str] = None,
    neutralize_sphere: Optional[str] = None,
    coion_env_restraint_k: Any = None,
    vdw_complex_ns: Any = None,
    hrex_toggle: Any = None,
    hrex_stages: Any = None,
    gcmc_toggle: Any = None,
    gcmc_radius: Any = None,
    gcmc_ghost_waters: Any = None,
) -> Dict[str, Any]:
    lig_clean = str(ligand_path or "").strip()
    prot_clean = str(protein_pdb or "").strip()
    out_clean = str(out_dir or "qabfe_run").strip() or "qabfe_run"
    mode_clean = str(mode_val or "abfe").lower()
    proto_clean = str(protocol_val or "eq").lower()
    ff_clean = str(ff_val or QABFE_FORCE_FIELD)
    cluster_clean = str(cluster_val or "ILF")
    rep_val = int(replicates or 5)
    temp_val = float(temperature or 298.15)
    radius_val = float(sphere_radius or 25.0)
    hmr_on = toggle_is_on(hmr_toggle)
    ts_val, mass_val = _resolve_qabfe_hmr(hmr_on, timestep, hmr_mass)
    flags = set(setup_flags or [])

    issues = []  # type: List[Dict[str, str]]
    if not lig_clean:
        issues.append({"message": "Ligand structure (.sdf / .pdb) is required", "target_id": "md3-qabfe-ligand-path"})
    elif not Path(lig_clean).exists() and "dry_run" not in flags:
        issues.append({"message": f"Ligand file not found: {lig_clean}", "target_id": "md3-qabfe-ligand-path"})
    if mode_clean == "abfe":
        if not prot_clean:
            issues.append({"message": "Protein Complex PDB is required for ABFE", "target_id": "md3-qabfe-protein-pdb"})
        elif not Path(prot_clean).exists() and "dry_run" not in flags:
            issues.append({"message": f"Protein PDB not found: {prot_clean}", "target_id": "md3-qabfe-protein-pdb"})
    center_parts: Optional[List[str]] = None
    if center_str and str(center_str).strip():
        parts = str(center_str).replace(",", " ").split()
        try:
            if len(parts) != 3 or any(not math.isfinite(float(p)) for p in parts):
                raise ValueError("invalid")
            center_parts = [f"{float(p):g}" for p in parts]
        except ValueError:
            issues.append({"message": "Sphere center must be 3 numbers (X Y Z)", "target_id": "md3-qabfe-center"})
    if hmr_on and mass_val <= 0:
        issues.append({"message": "HMR mass must be positive when HMR is enabled", "target_id": "md3-qabfe-hmr-mass"})
    if ts_val == "4fs" and not toggle_is_on(hmr_qatoms_toggle):
        issues.append(
            {
                "message": "4 fs timestep requires HMR on Q-atoms (--hmr-qatoms)",
                "target_id": "md3-qabfe-hmr-qatoms-toggle",
            }
        )

    coion_k_val: float = 0.0
    if coion_env_restraint_k not in (None, ""):
        try:
            coion_k_val = float(coion_env_restraint_k)
            if not math.isfinite(coion_k_val) or coion_k_val < 0.0:
                raise ValueError("invalid")
        except (TypeError, ValueError):
            issues.append({"message": "Co-ion env restraint k must be >= 0", "target_id": "md3-qabfe-coion-env-restraint-k"})
            coion_k_val = 0.0

    vdw_ns_val: Optional[float] = None
    if vdw_complex_ns not in (None, ""):
        try:
            vdw_ns_val = float(vdw_complex_ns)
            if not math.isfinite(vdw_ns_val) or vdw_ns_val <= 0.0:
                raise ValueError("invalid")
        except (TypeError, ValueError):
            issues.append({"message": "complex/3.vdw duration (ns) must be > 0", "target_id": "md3-qabfe-vdw-complex-ns"})
            vdw_ns_val = None

    hrex_on = toggle_is_on(hrex_toggle)
    hrex_stage_list = (
        [tok.strip() for tok in str(hrex_stages or "").replace(",", " ").split() if tok.strip()]
        if hrex_stages
        else []
    )
    if hrex_on and not hrex_stage_list:
        hrex_stage_list = ["complex/3.vdw"]

    gcmc_on = toggle_is_on(gcmc_toggle)
    gcmc_rad_val: Optional[float] = None
    if gcmc_radius not in (None, ""):
        try:
            gcmc_rad_val = float(gcmc_radius)
            if not math.isfinite(gcmc_rad_val) or gcmc_rad_val <= 0.0:
                raise ValueError("invalid")
        except (TypeError, ValueError):
            issues.append({"message": "GCMC radius must be > 0 A", "target_id": "md3-qabfe-gcmc-radius"})
            gcmc_rad_val = None
    gcmc_ghost_val: Optional[int] = None
    if gcmc_ghost_waters not in (None, ""):
        try:
            gcmc_ghost_val = int(gcmc_ghost_waters)
            if gcmc_ghost_val < 1:
                raise ValueError("invalid")
        except (TypeError, ValueError):
            issues.append({"message": "GCMC ghost waters must be >= 1", "target_id": "md3-qabfe-gcmc-ghost-waters"})
            gcmc_ghost_val = None

    cli_tokens = [
        "qabfe",
        "--mode",
        mode_clean,
        "--protocol",
        proto_clean,
        "--ff",
        ff_clean,
        "--cluster",
        cluster_clean,
        "--replicates",
        str(rep_val),
        "--temperature",
        f"{temp_val:g}",
        "--sphere-radius",
        f"{radius_val:g}",
        "--out",
        out_clean,
    ]
    if lig_clean:
        cli_tokens.extend(["--ligand", lig_clean])
    if prot_clean and mode_clean == "abfe":
        cli_tokens.extend(["--protein", prot_clean])
    if lig_resname and str(lig_resname).strip() != "LIG":
        cli_tokens.extend(["--lig-resname", str(lig_resname).strip()])
    if center_parts is not None:
        cli_tokens.extend(["--center", *center_parts])
    cli_tokens.extend(["--timestep", ts_val])
    eff_thermostat = "csvr" if (ts_val == "4fs" and not thermostat) else (thermostat or None)
    eff_tau_t = float(tau_t) if tau_t not in (None, "") else (100.0 if eff_thermostat == "csvr" else None)
    if eff_thermostat:
        cli_tokens.extend(["--thermostat", str(eff_thermostat)])
    if eff_tau_t is not None:
        cli_tokens.extend(["--tau-t", f"{eff_tau_t:g}"])
    if mass_val > 0.0:
        cli_tokens.extend(["--hmr-mass", f"{mass_val:g}"])
        if toggle_is_on(hmr_qatoms_toggle):
            cli_tokens.append("--hmr-qatoms")
    if toggle_is_on(fast_nonbond_toggle):
        cli_tokens.extend(["--fast-nonbond", "on"])
    if nb_precision:
        cli_tokens.extend(["--nb-precision", str(nb_precision)])
    if charge_mode and charge_mode != "auto":
        cli_tokens.extend(["--charge-mode", str(charge_mode)])
    if softcore:
        cli_tokens.extend(["--softcore-method", str(softcore)])
    if n_restr not in (None, ""):
        cli_tokens.extend(["--n-restr-windows", str(n_restr)])
    if n_elec not in (None, ""):
        cli_tokens.extend(["--n-elec-windows", str(n_elec)])
    if n_vdw not in (None, ""):
        cli_tokens.extend(["--n-vdw-windows", str(n_vdw)])
    if proto_clean == "neq":
        cli_tokens.extend(["--n-switches", str(int(n_switches or 100)), "--switch-steps", str(int(switch_steps or 250000))])
    else:
        cli_tokens.extend(["--prod-steps", str(int(prod_steps or 33333))])
    if scratch_dir and str(scratch_dir).strip():
        cli_tokens.extend(["--scratch-dir", str(scratch_dir).strip()])
    mem_clean = str(membrane_preset or "off").strip().lower()
    if mem_clean in ("auto", "on"):
        cli_tokens.extend(["--membrane", mem_clean])
    neut_clean = str(neutralize_sphere or "off").strip().lower()
    if neut_clean and neut_clean != "off":
        cli_tokens.extend(["--neutralize-sphere", neut_clean])
    if coion_k_val > 0.0:
        cli_tokens.extend(["--coion-env-restraint-k", f"{coion_k_val:g}"])
    if vdw_ns_val is not None:
        cli_tokens.extend(["--vdw-complex-ns", f"{vdw_ns_val:g}"])
    if hrex_on:
        cli_tokens.append("--hrex")
        if hrex_stage_list:
            cli_tokens.extend(["--hrex-stages", *hrex_stage_list])
    if gcmc_on:
        cli_tokens.append("--gcmc")
        if gcmc_rad_val is not None:
            cli_tokens.extend(["--gcmc-radius", f"{gcmc_rad_val:g}"])
        if gcmc_ghost_val is not None:
            cli_tokens.extend(["--gcmc-ghost-waters", str(gcmc_ghost_val)])
    if "dry_run" in flags:
        cli_tokens.append("--dry-run")
    if "skip_pb" in flags:
        cli_tokens.append("--skip-pb")
    if "smoke" in flags:
        cli_tokens.append("--smoke")

    lig_lbl = Path(lig_clean).name if lig_clean else ""
    prot_lbl = Path(prot_clean).name if prot_clean else ("Not used" if mode_clean == "hydration" else "")
    if lig_clean or prot_clean:
        inputs_sum = f"{lig_lbl or 'No ligand'} \u00b7 {prot_lbl or 'No protein'} \u00b7 R={radius_val:g} \u00c5"
    else:
        inputs_sum = ""
    if boresch_state and boresch_state.get("collinearity_check"):
        col_ok = bool((boresch_state.get("collinearity_check") or {}).get("ok"))
        boresch_sum = "Anchors OK (6 atoms)" if col_ok else "COLLINEAR_RISK detected"
    elif mode_clean == "hydration":
        boresch_sum = "Skipped (hydration)"
    else:
        boresch_sum = ""

    calc_lbl = "Hydration" if mode_clean == "hydration" else "ABFE"
    proto_lbl = "NEQ" if proto_clean == "neq" else "EQ"
    hmr_lbl = f"{ts_val} HMR" if hmr_on else ts_val
    sim_sum = f"{calc_lbl} \u00b7 {proto_lbl} \u00b7 {ff_clean} \u00b7 {rep_val} reps \u00b7 {temp_val:g} K"
    cluster_sum = f"{cluster_clean} \u00b7 {out_clean}"
    subtitle = f"Q-ABFE \u00b7 {calc_lbl} \u00b7 {proto_lbl}"

    review_rows = [
        ("Calculation", f"{calc_lbl} ({proto_lbl})"),
        ("Ligand", lig_lbl),
        ("Force Field", f"{ff_clean} \u00b7 {hmr_lbl}"),
        ("Sampling", f"{rep_val} reps \u00b7 {temp_val:g} K"),
        ("Cluster", cluster_clean),
        ("Output", out_clean),
    ]
    return {
        "subtitle": subtitle,
        "step_summaries": {
            "inputs": inputs_sum,
            "boresch": boresch_sum,
            "sim": sim_sum,
            "cluster": cluster_sum,
        },
        "review_rows": review_rows,
        "issues": issues,
        "cli_command": " ".join(shlex.quote(tok) for tok in cli_tokens),
    }


def _render_qabfe_postwrite(html: Any, files: Sequence[str], bundle_dir: str) -> List[Any]:
    cmds = manual_submit_commands(bundle_dir or "qabfe_run")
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
                            id="md3-qabfe-submit-cmds-pre",
                            className="md3-copy-block",
                        ),
                    ],
                ),
            ],
        )
    )
    return nodes


def _qabfe_prov_val(prov: Optional[Mapping[str, Any]], key: str, default: Any) -> Any:
    entry = (prov or {}).get(key)
    if not isinstance(entry, Mapping):
        return default
    if entry.get("mixed") or entry.get("source") == "unknown" or entry.get("value") in (None, ""):
        return default
    return entry.get("value")


def _build_qabfe_asrun(
    html: Any,
    dcc: Any,
    *,
    theme: str = "light",
    project_dir: str,
    provenance: Mapping[str, Any],
) -> List[Any]:
    """Build Q-ABFE As-run read-only Setup strictly from provenance (§2.1–2.3)."""
    fields = dict(provenance.get("fields") or {})
    meta = provenance.get("_meta") or {}
    if project_dir:
        qproj_path = Path(project_dir) / "qfep_project.json"
        if qproj_path.is_file():
            try:
                qproj_raw = json.loads(qproj_path.read_text(encoding="utf-8", errors="ignore"))
            except (OSError, ValueError, TypeError):
                qproj_raw = {}
            if isinstance(qproj_raw, Mapping):
                sp = qproj_raw.get("setup_params") if isinstance(qproj_raw.get("setup_params"), Mapping) else {}
                for pk in (
                    "neutralize_sphere",
                    "membrane_preset",
                    "coion_env_restraint_k",
                    "vdw_complex_ns",
                    "hrex",
                    "hrex_stages",
                    "gcmc",
                    "gcmc_radius_A",
                    "gcmc_ghost_waters",
                ):
                    if pk not in fields:
                        val = sp.get(pk) if pk in sp and sp.get(pk) not in (None, "") else qproj_raw.get(pk)
                        if val not in (None, ""):
                            fields[pk] = {"value": val, "source": "recorded", "origin": "qfep_project.json"}
    targets = list(meta.get("targets") or [])

    mode_v = (fields.get("mode") or {}).get("value")
    proto_v = (fields.get("protocol") or {}).get("value")
    ff_v = (fields.get("force_field") or {}).get("value")
    rep_v = (fields.get("replicates") or {}).get("value")
    temp_v = (fields.get("temperature") or {}).get("value")
    rad_v = (fields.get("sphere_radius") or {}).get("value")
    cl_v = (fields.get("cluster") or {}).get("value")

    s1_parts = [str(x) for x in ("{0} target(s)".format(len(targets)) if targets else None, "{0} \u00c5".format(rad_v) if rad_v is not None else None) if x]
    s1_sum = " \u00b7 ".join(s1_parts)
    bor_v = (fields.get("boresch_anchors") or {}).get("value")
    s2_sum = "Boresch anchors recorded" if bor_v else ""
    s3_parts = [
        str(x)
        for x in (
            mode_v,
            proto_v,
            ff_v,
            "{0} reps".format(rep_v) if rep_v is not None else None,
            "{0} K".format(temp_v) if temp_v is not None else None,
        )
        if x
    ]
    s3_sum = " \u00b7 ".join(s3_parts)
    s4_sum = " \u00b7 ".join([str(x) for x in (cl_v, Path(project_dir).name if project_dir else None) if x])

    header_bar = build_asrun_header(
        "qabfe",
        setup_date=meta.get("setup_date"),
        duplicate_btn_id="qabfe-duplicate-new-btn",
    )

    t_chips = [html.Span(t, className="md3-file-chip") for t in targets] if len(targets) > 1 else []
    step_inputs = build_setup_step(
        "qabfe-step-inputs",
        1,
        "Ligand, protein and sphere",
        s1_sum,
        [
            html.Div(
                className="md3-sim-grid",
                children=[
                    build_provenance_row("Targets", fields.get("n_targets")),
                    build_provenance_row("Ligand Structure", fields.get("ligand_path"), hint_key="qabfe.setup.ligand"),
                    build_provenance_row("Protein Complex PDB", fields.get("protein_pdb"), hint_key="qabfe.setup.protein"),
                    build_provenance_row("Ligand Resname", fields.get("lig_resname"), hint_key="qabfe.setup.resname"),
                    build_provenance_row("Sphere Center", fields.get("center"), hint_key="qabfe.setup.center"),
                    build_provenance_row("Sphere Radius", fields.get("sphere_radius"), unit="\u00c5", hint_key="qabfe.setup.radius"),
                ],
            ),
            *( [html.Div(className="md3-files-list", children=t_chips)] if t_chips else [] ),
            html.Div(
                style={"marginTop": "8px"},
                children=_qabfe_viewer(
                    {"pdb_path": (fields.get("protein_pdb") or {}).get("value")} if (fields.get("protein_pdb") or {}).get("value") else None,
                    theme=theme,
                    asrun=True,
                ),
            ),
        ],
        open_=True,
        completed=bool(targets),
        summary_id="qabfe-step-inputs-summary",
        hint_key="qabfe.setup.step_inputs",
    )

    step_boresch = build_setup_step(
        "qabfe-step-boresch",
        2,
        "Boresch anchors",
        s2_sum,
        [
            html.Div(
                className="md3-sim-grid",
                children=[
                    build_provenance_row("Boresch params", fields.get("boresch_anchors"), hint_key="qabfe.setup.preview_anchors"),
                ],
            )
        ],
        open_=True,
        summary_id="qabfe-step-boresch-summary",
        hint_key="qabfe.setup.step_boresch",
    )

    step_sim = build_setup_step(
        "qabfe-step-sim",
        3,
        "Simulation",
        s3_sum,
        [
            html.Div(
                className="md3-sim-grid",
                children=[
                    build_provenance_row("Calculation", fields.get("mode"), hint_key="qabfe.setup.calc_mode"),
                    build_provenance_row("Protocol", fields.get("protocol"), hint_key="qabfe.setup.protocol"),
                    build_provenance_row("Force Field", fields.get("force_field"), hint_key="qabfe.setup.forcefield"),
                    build_provenance_row("Replicates", fields.get("replicates"), hint_key="qabfe.setup.replicates"),
                    build_provenance_row("Temperature", fields.get("temperature"), unit="K", hint_key="qabfe.setup.temperature"),
                    build_provenance_row("Charge Mode", fields.get("charge_mode")),
                    build_provenance_row("Softcore", fields.get("softcore_method")),
                    build_provenance_row("Timestep", fields.get("timestep")),
                    build_provenance_row("HMR Mass", fields.get("hmr_mass"), unit="amu", hint_key="qabfe.setup.hmr"),
                    build_provenance_row("HMR Q-atoms", fields.get("hmr_qatoms"), hint_key="qabfe.setup.hmr_qatoms"),
                    build_provenance_row("Fast Nonbonded", fields.get("fast_nonbond"), hint_key="qabfe.setup.fast_nonbond"),
                    build_provenance_row("Compact Outputs", fields.get("compact_outputs"), hint_key="qabfe.setup.compact"),
                    build_provenance_row("Scratch Dir", fields.get("scratch_dir"), hint_key="qabfe.setup.scratch"),
                    build_provenance_row("Membrane Preset", fields.get("membrane_preset")),
                    build_provenance_row("Sphere Neutralization", fields.get("neutralize_sphere")),
                    build_provenance_row("Co-ion Env Restraint k", fields.get("coion_env_restraint_k")),
                    build_provenance_row("complex/3.vdw Length", fields.get("vdw_complex_ns"), unit="ns"),
                    build_provenance_row("HREX", fields.get("hrex")),
                    build_provenance_row("HREX Stages", fields.get("hrex_stages")),
                    build_provenance_row("Active-Site GCMC", fields.get("gcmc")),
                    build_provenance_row("GCMC Radius", fields.get("gcmc_radius_A"), unit="\u00c5"),
                    build_provenance_row("GCMC Ghost Waters", fields.get("gcmc_ghost_waters")),
                ],
            )
        ],
        open_=True,
        summary_id="qabfe-step-sim-summary",
        hint_key="qabfe.setup.step_sim",
    )

    out_entry = {"value": project_dir, "source": "recorded" if (fields.get("cluster") or {}).get("source") == "recorded" else "inferred", "origin": "workspace"}
    step_cluster = build_setup_step(
        "qabfe-step-cluster",
        4,
        "Cluster & output",
        s4_sum,
        [
            html.Div(
                className="md3-sim-grid",
                children=[
                    build_provenance_row("Cluster Profile", fields.get("cluster"), hint_key="qabfe.setup.cluster"),
                    build_provenance_row("Output Directory", out_entry, hint_key="qabfe.setup.out_dir"),
                ],
            )
        ],
        open_=True,
        summary_id="qabfe-step-cluster-summary",
        hint_key="qabfe.setup.step_cluster",
    )

    review_rows = [
        ("Calculation", str(mode_v or "Unknown")),
        ("Protocol", str(proto_v or "Unknown")),
        ("Force Field", str(ff_v or "Unknown")),
        ("Sampling", "{0} reps \u00b7 {1} K".format(rep_v or "?", temp_v or "?")),
        ("Cluster", str(cl_v or "Unknown")),
    ]
    cli_cmds = list(meta.get("cli_commands") or [])
    run_card = build_run_record_card(
        "md3-qabfe",
        subtitle="Q-ABFE \u00b7 As run",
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
            [step_inputs, step_boresch, step_sim, step_cluster],
            run_card,
            shell_id="qabfe-setup-shell",
        ),
    ]


def _build_qabfe_setup_children(
    html: Any,
    dcc: Any,
    *,
    theme: str,
    user_path: Optional[Union[Path, str]],
    env: Mapping[str, Any],
    prefill: Optional[Mapping[str, Any]] = None,
    copy_dir: Optional[str] = None,
) -> List[Any]:
    profiles = get_all_profiles(user_path=user_path)
    cluster_options = [{"label": name, "value": name} for name in sorted(profiles)]
    default_cluster = "ILF" if "ILF" in profiles else next(iter(profiles), "ILF")
    default_compact = bool((profiles.get(default_cluster) or {}).get("COMPACT_OUTPUTS", True))

    pf = prefill or {}
    pf_lig = str(_qabfe_prov_val(pf, "ligand_path", "") or "")
    pf_prot = str(_qabfe_prov_val(pf, "protein_pdb", "") or "")
    pf_resname = str(_qabfe_prov_val(pf, "lig_resname", "LIG") or "LIG")
    pf_rad = float(_qabfe_prov_val(pf, "sphere_radius", 25.0))
    pf_mode = str(_qabfe_prov_val(pf, "mode", "abfe") or "abfe").lower()
    if pf_mode not in ("abfe", "hydration"):
        pf_mode = "abfe"
    pf_proto = str(_qabfe_prov_val(pf, "protocol", "eq") or "eq").lower()
    if pf_proto not in ("eq", "neq"):
        pf_proto = "eq"
    pf_ff = str(_qabfe_prov_val(pf, "force_field", QABFE_FORCE_FIELD) or QABFE_FORCE_FIELD)
    if pf_ff not in QABFE_FORCE_FIELDS:
        pf_ff = QABFE_FORCE_FIELD
    pf_cl = str(_qabfe_prov_val(pf, "cluster", default_cluster) or default_cluster)
    if pf_cl not in profiles:
        pf_cl = default_cluster
    pf_rep = int(_qabfe_prov_val(pf, "replicates", 5))
    pf_temp = float(_qabfe_prov_val(pf, "temperature", 298.15))
    pf_charge = str(_qabfe_prov_val(pf, "charge_mode", "auto") or "auto")
    pf_sc = str(_qabfe_prov_val(pf, "softcore_method", "beutler") or "beutler")
    pf_ts = str(_qabfe_prov_val(pf, "timestep", "auto") or "auto")
    if pf_ts not in ("auto", "1fs", "2fs", "3fs", "4fs"):
        pf_ts = "auto"
    pf_thermostat = str(_qabfe_prov_val(pf, "thermostat", "csvr") or "csvr")
    if pf_thermostat not in ("berendsen", "csvr"):
        pf_thermostat = "csvr"
    pf_tau_t = _qabfe_prov_val(pf, "tau_t", None)
    pf_hmr = _qabfe_prov_val(pf, "hmr_mass", "")
    pf_hmr_on = bool(pf_hmr) if pf else False
    pf_hmr_q = bool(_qabfe_prov_val(pf, "hmr_qatoms", pf_ts == "4fs")) if pf else (pf_ts == "4fs")
    if pf_ts == "auto":
        pf_ts = "3fs" if pf_hmr_on else "2fs"
    pf_fast = bool(_qabfe_prov_val(pf, "fast_nonbond", True)) if pf else True
    pf_comp = bool(_qabfe_prov_val(pf, "compact_outputs", default_compact)) if pf else default_compact
    pf_scratch = str(_qabfe_prov_val(pf, "scratch_dir", "") or "")
    pf_out = str(copy_dir or "qabfe_run")
    pf_ctr_raw = _qabfe_prov_val(pf, "center", None)
    pf_ctr_str = " ".join(str(x) for x in pf_ctr_raw) if isinstance(pf_ctr_raw, (list, tuple)) else ""
    pf_mem = str(_qabfe_prov_val(pf, "membrane_preset", "off") or "off")
    if pf_mem not in ("auto", "on", "off"):
        pf_mem = "off"
    pf_neut = str(_qabfe_prov_val(pf, "neutralize_sphere", "off") or "off")
    if pf_neut not in ("boundary_titrate", "counterions", "off"):
        pf_neut = "off"
    pf_coion_k = _qabfe_prov_val(pf, "coion_env_restraint_k", "")
    if pf_coion_k in (0, 0.0):
        pf_coion_k = ""
    pf_vdw_ns = _qabfe_prov_val(pf, "vdw_complex_ns", "")
    pf_hrex = bool(_qabfe_prov_val(pf, "hrex", False))
    raw_pf_hrex_st = _qabfe_prov_val(pf, "hrex_stages", "")
    pf_hrex_stages = (
        " ".join(str(x) for x in raw_pf_hrex_st)
        if isinstance(raw_pf_hrex_st, (list, tuple))
        else str(raw_pf_hrex_st or "")
    )
    pf_gcmc = bool(_qabfe_prov_val(pf, "gcmc", False))
    pf_gcmc_rad = _qabfe_prov_val(pf, "gcmc_radius_A", "")
    pf_gcmc_ghost = _qabfe_prov_val(pf, "gcmc_ghost_waters", "")

    initial_review = _compute_qabfe_review_and_steps(
        ligand_path=pf_lig,
        protein_pdb=pf_prot,
        out_dir=pf_out,
        lig_resname=pf_resname,
        center_str=pf_ctr_str,
        sphere_radius=pf_rad,
        mode_val=pf_mode,
        protocol_val=pf_proto,
        charge_mode=pf_charge,
        softcore=pf_sc,
        ff_val=pf_ff,
        timestep=pf_ts,
        hmr_mass=pf_hmr,
        fast_nonbond_toggle=["on"] if pf_fast else [],
        nb_precision="double",
        cluster_val=pf_cl,
        replicates=pf_rep,
        temperature=pf_temp,
        n_restr="",
        n_elec="",
        n_vdw="",
        prod_steps=33333,
        n_switches=100,
        switch_steps=250000,
        setup_flags=[],
        scratch_dir=pf_scratch,
        hmr_toggle=["on"] if pf_hmr_on else [],
        hmr_qatoms_toggle=["on"] if pf_hmr_q else [],
        boresch_state={},
        thermostat=pf_thermostat,
        tau_t=pf_tau_t,
        membrane_preset=pf_mem,
        neutralize_sphere=pf_neut,
        coion_env_restraint_k=pf_coion_k,
        vdw_complex_ns=pf_vdw_ns,
        hrex_toggle=["on"] if pf_hrex else [],
        hrex_stages=pf_hrex_stages,
        gcmc_toggle=["on"] if pf_gcmc else [],
        gcmc_radius=pf_gcmc_rad,
        gcmc_ghost_waters=pf_gcmc_ghost,
    )
    sums = initial_review["step_summaries"]

    step_inputs = build_setup_step(
        "qabfe-step-inputs",
        1,
        "Ligand, protein and sphere",
        sums["inputs"],
        [
            html.Div(
                style={"display": "flex", "gap": "10px", "flexWrap": "wrap", "alignItems": "center", "marginBottom": "10px"},
                children=[
                    with_hint(
                        dcc.RadioItems(
                            id="md3-qabfe-setup-mode",
                            className="md3-segmented",
                            options=[
                                {"label": "Single Ligand", "value": "single"},
                                {"label": "Multi-Ligand Batch (SDF)", "value": "batch"},
                            ],
                            value="single",
                        ),
                        "qabfe.setup.batch_mode",
                    ),
                    build_membrane_prep_button("qabfe"),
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
                                hint_key="qabfe.setup.batch_sdf",
                            ),
                            _labeled_input(
                                html,
                                dcc,
                                "Experimental dG Property Key",
                                "md3-qabfe-exp-key",
                                value="r_exp_dg",
                                hint_key="qabfe.setup.exp_key",
                            ),
                            _labeled_input(
                                html,
                                dcc,
                                "Parallel qparams Workers",
                                "md3-qabfe-batch-workers",
                                value=4,
                                input_type="number",
                                hint_key="qabfe.setup.batch_workers",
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
                        value=pf_lig,
                        placeholder="Ligand (.sdf / .pdb)",
                    ),
                    _labeled_input(
                        html,
                        dcc,
                        "Protein Complex PDB (abfe)",
                        "md3-qabfe-protein-pdb",
                        value=pf_prot,
                        placeholder="Protein PDB",
                    ),
                    _labeled_input(html, dcc, "Ligand Resname", "md3-qabfe-lig-resname", value=pf_resname),
                    _labeled_input(
                        html,
                        dcc,
                        "Sphere Center X Y Z",
                        "md3-qabfe-center",
                        value=pf_ctr_str,
                        placeholder="auto (ligand COM)",
                    ),
                    _labeled_input(
                        html,
                        dcc,
                        "Sphere Radius (\u00c5)",
                        "md3-qabfe-sphere-radius",
                        value=pf_rad,
                        input_type="number",
                    ),
                ],
            ),
            html.Div(
                style={"marginTop": "12px"},
                children=[
                    build_folded_group(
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
                                        placeholder="optional water.pdb",
                                    ),
                                    _labeled_input(
                                        html,
                                        dcc,
                                        "Trajectory (.dcd/.pdb)",
                                        "md3-qabfe-trajectory-path",
                                        placeholder="optional anchor traj",
                                    ),
                                    _labeled_input(html, dcc, "Cysbond Spec", "md3-qabfe-cysbond", value="auto"),
                                ],
                            )
                        ],
                        open_=False,
                        group_id="qabfe-optional-files-group",
                    )
                ],
            ),
        ],
        open_=True,
        summary_id="qabfe-step-inputs-summary",
        hint_key="qabfe.setup.step_inputs",
    )

    step_boresch = build_setup_step(
        "qabfe-step-boresch",
        2,
        "Boresch anchors",
        sums["boresch"],
        [
            html.Div(
                className="md3-viewer-header",
                children=[
                    html.Span("3D Boresch Anchor Preview", className="md3-field-label"),
                    html.Div(
                        style={"display": "flex", "gap": "8px", "alignItems": "center"},
                        children=[
                            with_hint(
                                html.Button(
                                    "Preview Anchors",
                                    id="md3-qabfe-preview-anchors-btn",
                                    n_clicks=0,
                                    className="md3-btn-secondary",
                                ),
                                "qabfe.setup.preview_anchors",
                            ),
                            with_hint(
                                html.Button(
                                    "\u21ba Reset 3D View",
                                    id="md3-qabfe-mol-reset-btn",
                                    n_clicks=0,
                                    className="md3-reset-btn",
                                ),
                                "qabfe.setup.reset_3d",
                            ),
                        ],
                    ),
                ],
            ),
            html.Div(id="md3-qabfe-mol-container", children=_qabfe_viewer(None, theme=theme)),
            html.Div(
                id="md3-qabfe-boresch-preview-summary",
                style={"marginTop": "8px"},
                children=[],
            ),
        ],
        open_=False,
        summary_id="qabfe-step-boresch-summary",
        hint_key="qabfe.setup.step_boresch",
    )

    step_sim = build_setup_step(
        "qabfe-step-sim",
        3,
        "Simulation",
        sums["sim"],
        [
            html.Div(
                className="md3-sim-grid",
                children=[
                    build_setting_row(
                        "Calculation",
                        "Binding (complex + water) or hydration only.",
                        dcc.Dropdown(
                            id="md3-qabfe-mode",
                            options=[
                                {"label": "ABFE (complex + water)", "value": "abfe"},
                                {"label": "Hydration (water)", "value": "hydration"},
                            ],
                            value=pf_mode,
                            clearable=False,
                        ),
                        hint_key="qabfe.setup.calc_mode",
                    ),
                    build_setting_row(
                        "Protocol",
                        "Equilibrium MBAR/BAR or NEQ Crooks switching.",
                        dcc.Dropdown(
                            id="md3-qabfe-protocol",
                            options=[
                                {"label": "EQ \u2014 MBAR/BAR", "value": "eq"},
                                {"label": "NEQ \u2014 TI Crooks", "value": "neq"},
                            ],
                            value=pf_proto,
                            clearable=False,
                        ),
                        hint_key="qabfe.setup.protocol",
                    ),
                    build_setting_row(
                        "Force Field",
                        "Protein and ligand force field family.",
                        dcc.Dropdown(
                            id="md3-qabfe-ff",
                            options=get_qabfe_forcefield_options(),
                            value=pf_ff,
                            clearable=False,
                        ),
                        hint_key="qabfe.setup.forcefield",
                    ),
                    build_setting_row(
                        "Replicates",
                        "Independent seeds per stage.",
                        dcc.Input(
                            id="md3-qabfe-replicates",
                            type="number",
                            value=pf_rep,
                            min=1,
                            className="md3-input",
                            style={"width": "90px"},
                        ),
                        hint_key="qabfe.setup.replicates",
                    ),
                    build_setting_row(
                        "Temperature (K)",
                        "Simulation temperature in Kelvin.",
                        dcc.Input(
                            id="md3-qabfe-temperature",
                            type="number",
                            value=pf_temp,
                            className="md3-input",
                            style={"width": "90px"},
                        ),
                        hint_key="qabfe.setup.temperature",
                    ),
                    build_setting_row(
                        "Timestep & HMR",
                        "Unified timestep and HMR preset (4 fs auto-enables Q-atom HMR + CSVR).",
                        dcc.Dropdown(
                            id="md3-qabfe-timestep",
                            options=[
                                {"label": "1.0 fs", "value": "1fs"},
                                {"label": "2.0 fs (qualified default)", "value": "2fs"},
                                {"label": "3.0 fs HMR (experimental / unqualified)", "value": "3fs"},
                                {"label": "4.0 fs HMR (experimental / unqualified \u2014 CSVR)", "value": "4fs"},
                            ],
                            value=pf_ts,
                            clearable=False,
                        ),
                        hint_key="qabfe.setup.timestep",
                    ),
                    build_setting_row(
                        "HMR on Q-atoms",
                        "Also repartition perturbed ligand hydrogens (required for 4 fs).",
                        build_toggle_switch("md3-qabfe-hmr-qatoms-toggle", value=pf_hmr_q),
                        hint_key="qabfe.setup.hmr_qatoms",
                    ),
                ],
            ),
            html.Div(
                style={"display": "none"},
                children=[build_toggle_switch("md3-qabfe-hmr-toggle", value=pf_hmr_on)],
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
                                build_toggle_switch("md3-qabfe-hmr-toggle", value=pf_hmr_on),
                                hint_key="qabfe.setup.hmr",
                            ),
                            build_setting_row(
                                "HMR on Q-atoms",
                                "Also repartition perturbed ligand hydrogens.",
                                build_toggle_switch("md3-qabfe-hmr-qatoms-toggle", value=pf_hmr_q),
                                hint_key="qabfe.setup.hmr_qatoms",
                            ),
                            build_setting_row(
                                "Fast Nonbonded SIMD",
                                "Q6 vectorised nonbonded kernel.",
                                build_toggle_switch("md3-qabfe-fast-nonbond-toggle", value=pf_fast),
                                hint_key="qabfe.setup.fast_nonbond",
                            ),
                            build_setting_row(
                                "Compact Outputs & Archive Logs",
                                "Prune intermediate files and zip logs.",
                                build_toggle_switch("md3-qabfe-compact-toggle", value=pf_comp),
                                hint_key="qabfe.setup.compact",
                            ),
                            build_setting_row(
                                "Scratch Dir",
                                "Optional node-local scratch directory.",
                                dcc.Input(
                                    id="md3-qabfe-scratch-dir",
                                    type="text",
                                    value=pf_scratch,
                                    placeholder="cluster default",
                                    className="md3-input",
                                    style={"width": "100%"},
                                ),
                                wide=True,
                                hint_key="qabfe.setup.scratch",
                            ),
                        ],
                    )
                ],
                open_=False,
                group_id="qabfe-perf-group",
            ),
            build_folded_group(
                "Advanced overrides",
                [
                    html.Div(
                        className="md3-form-grid",
                        style={"gridTemplateColumns": "repeat(auto-fit, minmax(140px, 1fr))"},
                        children=[
                            _labeled_dropdown(
                                html,
                                dcc,
                                "Thermostat",
                                "md3-qabfe-thermostat",
                                [
                                    {"label": "berendsen", "value": "berendsen"},
                                    {"label": "csvr", "value": "csvr"},
                                ],
                                value=pf_thermostat,
                                hint_key="setup.thermostat",
                            ),
                            _labeled_input(
                                html,
                                dcc,
                                "tau_t (fs)",
                                "md3-qabfe-tau-t",
                                value=pf_tau_t,
                                input_type="number",
                                placeholder="auto",
                                hint_key="setup.tau_t",
                            ),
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
                                disabled=(pf_proto == "neq"),
                                wrapper_id="md3-qabfe-wrap-prod-steps",
                                wrapper_style={"display": "none"} if pf_proto == "neq" else {},
                            ),
                            _labeled_input(
                                html,
                                dcc,
                                "NEQ Switches / Rep",
                                "md3-qabfe-n-switches",
                                value=100,
                                input_type="number",
                                disabled=(pf_proto == "eq"),
                                wrapper_id="md3-qabfe-wrap-n-switches",
                                wrapper_style={"display": "none"} if pf_proto == "eq" else {},
                            ),
                            _labeled_input(
                                html,
                                dcc,
                                "NEQ Switch Steps",
                                "md3-qabfe-switch-steps",
                                value=250000,
                                input_type="number",
                                disabled=(pf_proto == "eq"),
                                wrapper_id="md3-qabfe-wrap-switch-steps",
                                wrapper_style={"display": "none"} if pf_proto == "eq" else {},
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
                open_=False,
                group_id="qabfe-advanced-group",
            ),
            build_folded_group(
                "Membrane, neutralization & enhanced sampling",
                [
                    html.Div(
                        className="md3-form-grid",
                        style={"gridTemplateColumns": "repeat(auto-fit, minmax(150px, 1fr))"},
                        children=[
                            _labeled_dropdown(
                                html,
                                dcc,
                                "Membrane Preset",
                                "md3-qabfe-membrane",
                                [
                                    {"label": "Off", "value": "off"},
                                    {"label": "Auto (lipid detect)", "value": "auto"},
                                    {"label": "On (28 \u00c5 / 7 \u00c5)", "value": "on"},
                                ],
                                value=pf_mem,
                            ),
                            _labeled_dropdown(
                                html,
                                dcc,
                                "Sphere Neutralization",
                                "md3-qabfe-neutralize-sphere",
                                [
                                    {"label": "off", "value": "off"},
                                    {"label": "boundary_titrate", "value": "boundary_titrate"},
                                    {"label": "counterions", "value": "counterions"},
                                ],
                                value=pf_neut,
                            ),
                            _labeled_input(
                                html,
                                dcc,
                                "Co-ion Env Restraint k",
                                "md3-qabfe-coion-env-restraint-k",
                                value=pf_coion_k,
                                input_type="number",
                                placeholder="0.0",
                            ),
                            _labeled_input(
                                html,
                                dcc,
                                "complex/3.vdw Length (ns)",
                                "md3-qabfe-vdw-complex-ns",
                                value=pf_vdw_ns,
                                input_type="number",
                                placeholder="auto (e.g. 0.5)",
                            ),
                            _labeled_input(
                                html,
                                dcc,
                                "HREX Stages",
                                "md3-qabfe-hrex-stages",
                                value=pf_hrex_stages,
                                placeholder="complex/3.vdw",
                            ),
                            _labeled_input(
                                html,
                                dcc,
                                "GCMC Radius (\u00c5)",
                                "md3-qabfe-gcmc-radius",
                                value=pf_gcmc_rad,
                                input_type="number",
                                placeholder="6.0",
                                disabled=(not pf_gcmc or pf_bmode == "pbc"),
                                wrapper_id="md3-qabfe-wrap-gcmc-radius",
                                wrapper_style={"display": "none"} if (not pf_gcmc or pf_bmode == "pbc") else {},
                            ),
                            _labeled_input(
                                html,
                                dcc,
                                "GCMC Ghost Waters",
                                "md3-qabfe-gcmc-ghost-waters",
                                value=pf_gcmc_ghost,
                                input_type="number",
                                placeholder="64",
                                disabled=(not pf_gcmc or pf_bmode == "pbc"),
                                wrapper_id="md3-qabfe-wrap-gcmc-ghost-waters",
                                wrapper_style={"display": "none"} if (not pf_gcmc or pf_bmode == "pbc") else {},
                            ),
                        ],
                    ),
                    html.Div(
                        className="md3-sim-grid",
                        style={"marginTop": "10px"},
                        children=[
                            build_setting_row(
                                "Enable HREX",
                                "Hamiltonian replica exchange on selected ABFE stages.",
                                build_toggle_switch("md3-qabfe-hrex-toggle", value=pf_hrex),
                            ),
                            build_setting_row(
                                "Active-Site GCMC",
                                "Enable grand canonical Monte Carlo ghost-water insertion/deletion.",
                                build_toggle_switch("md3-qabfe-gcmc-toggle", value=pf_gcmc),
                            ),
                        ],
                    ),
                ],
                open_=False,
                group_id="qabfe-sampling-group",
            ),
        ],
        open_=False,
        summary_id="qabfe-step-sim-summary",
        hint_key="qabfe.setup.step_sim",
    )

    step_cluster = build_setup_step(
        "qabfe-step-cluster",
        4,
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
                            id="md3-qabfe-cluster", options=cluster_options, value=pf_cl, clearable=False
                        ),
                        hint_key="qabfe.setup.cluster",
                    ),
                    build_setting_row(
                        "Output Bundle Directory",
                        "Target folder for Q-ABFE bundle & scripts.",
                        dcc.Input(
                            id="md3-qabfe-out-dir",
                            type="text",
                            value=pf_out,
                            className="md3-input",
                            style={"width": "100%"},
                        ),
                        wide=True,
                        hint_key="qabfe.setup.out_dir",
                    ),
                ],
            ),
        ],
        open_=False,
        summary_id="qabfe-step-cluster-summary",
        hint_key="qabfe.setup.step_cluster",
    )

    review_card = build_review_write_card(
        "md3-qabfe",
        subtitle=initial_review["subtitle"],
        summary_rows=initial_review["review_rows"],
        issues=initial_review["issues"],
        cli_command=initial_review["cli_command"],
        env=dict(env),
        primary_id="md3-qabfe-export-btn",
        primary_label="Write Bundle",
        submit_id="md3-qabfe-write-only-btn",
        bundle_dir=pf_out,
        status_id="md3-qabfe-setup-status",
        status_children=[],
    )

    return [
        build_setup_shell(
            [step_inputs, step_boresch, step_sim, step_cluster],
            review_card,
            shell_id="qabfe-setup-shell",
        )
    ]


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


def register_qabfe_callbacks(
    app: Any,
    *,
    hpc_backend: Any = None,
    job_runner: Any = None,
    user_path: Optional[Union[Path, str]] = None,
) -> None:
    """Register interactive Setup and Results Dash callbacks for the Q-ABFE tab."""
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
        theme_val: Optional[str] = "light",
    ):
        cur_theme = theme_val or "light"
        triggered = getattr(callback_context, "triggered", None) or []
        trig_id = triggered[0].get("prop_id", "").split(".", 1)[0] if triggered else ""
        default_spec = build_mol_viewer_spec(theme=cur_theme, sphere_radius=float(sphere_radius or 25.0))

        if trig_id == "md3-qabfe-mol-reset-btn":
            if not reset_clicks:
                return no_update, no_update, no_update
            spec = (boresch_state or {}).get("viewer_spec")
            return no_update, _qabfe_viewer(spec, theme=cur_theme, nonce=reset_clicks), no_update

        if not n_clicks:
            return (
                {},
                _qabfe_viewer(None, theme=cur_theme),
                html.P(
                    "Click 'Preview Anchors' to compute optimal Boresch anchors.", className="md3-caption"
                ),
            )
        if not protein_pdb:
            return (
                {},
                _qabfe_viewer(None, theme=cur_theme),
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
                _qabfe_viewer(None, theme=cur_theme),
                html.P(f"Anchor preview error: {exc}", style={"color": GRADE_COLORS["bad"]}),
            )

    can_submit_env = bool(get_execution_environment(hpc_backend).get("can_submit_now"))
    export_inputs = [Input("md3-qabfe-export-btn", "n_clicks")]
    if can_submit_env:
        export_inputs.append(Input("md3-qabfe-write-only-btn", "n_clicks"))
    else:
        export_inputs.append(Input({"type": "qabfe-submit-extra", "index": ALL}, "n_clicks"))
    export_inputs.extend(
        [
            Input("md3-qabfe-timestep", "value"),
            Input("md3-membrane-result-store", "data"),
            Input("md3-qabfe-setup-mode", "value"),
            Input("md3-qabfe-gcmc-toggle", "value"),
            Input("md3-qabfe-protocol", "value"),
        ]
    )

    @app.callback(
        [
            Output("md3-qabfe-setup-status", "children"),
            Output("md3-qabfe-review-postwrite", "children"),
            Output("md3-qabfe-thermostat", "value"),
            Output("md3-qabfe-tau-t", "value"),
            Output("md3-qabfe-protein-pdb", "value"),
            Output("md3-qabfe-batch-panel", "style"),
            Output("md3-qabfe-hmr-qatoms-toggle", "value"),
            Output("md3-qabfe-wrap-gcmc-radius", "style"),
            Output("md3-qabfe-gcmc-radius", "disabled"),
            Output("md3-qabfe-wrap-gcmc-ghost-waters", "style"),
            Output("md3-qabfe-gcmc-ghost-waters", "disabled"),
            Output("md3-qabfe-wrap-prod-steps", "style"),
            Output("md3-qabfe-prod-steps", "disabled"),
            Output("md3-qabfe-wrap-n-switches", "style"),
            Output("md3-qabfe-n-switches", "disabled"),
            Output("md3-qabfe-wrap-switch-steps", "style"),
            Output("md3-qabfe-switch-steps", "disabled"),
        ],
        export_inputs,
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
            State("md3-qabfe-membrane", "value"),
            State("md3-qabfe-neutralize-sphere", "value"),
            State("md3-qabfe-coion-env-restraint-k", "value"),
            State("md3-qabfe-vdw-complex-ns", "value"),
            State("md3-qabfe-hrex-toggle", "value"),
            State("md3-qabfe-hrex-stages", "value"),
            State("md3-qabfe-gcmc-radius", "value"),
            State("md3-qabfe-gcmc-ghost-waters", "value"),
        ],
    )
    def _export_setup(
        n_clicks: Optional[int],
        write_clicks: Any = None,
        timestep: Optional[str] = None,
        mem_result: Optional[Dict[str, Any]] = None,
        setup_mode: Optional[str] = None,
        gcmc_toggle: Any = None,
        protocol_val: Optional[str] = None,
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
        membrane_preset: Optional[str] = None,
        neutralize_sphere: Optional[str] = None,
        coion_env_restraint_k: Any = None,
        vdw_complex_ns: Any = None,
        hrex_toggle: Any = None,
        hrex_stages: Any = None,
        gcmc_radius: Any = None,
        gcmc_ghost_waters: Any = None,
    ):
        _no11 = (no_update,) * 11
        _no10 = (no_update,) * 10
        triggered = getattr(callback_context, "triggered", None) or []
        trig_id = triggered[0].get("prop_id", "").split(".", 1)[0] if triggered else ""
        if trig_id in ("md3-qabfe-gcmc-toggle", "md3-qabfe-protocol"):
            is_gcmc = bool(gcmc_toggle and "on" in gcmc_toggle)
            is_neq = str(protocol_val or "eq").lower() == "neq"
            gcmc_style = {} if is_gcmc else {"display": "none"}
            eq_style = {"display": "none"} if is_neq else {}
            neq_style = {} if is_neq else {"display": "none"}
            return (
                no_update, no_update, no_update, no_update, no_update, no_update, no_update,
                gcmc_style, not is_gcmc,
                gcmc_style, not is_gcmc,
                eq_style, is_neq,
                neq_style, not is_neq,
                neq_style, not is_neq,
            )
        if trig_id == "md3-qabfe-timestep":
            if timestep == "4fs":
                return (no_update, no_update, "csvr", 100.0, no_update, no_update, ["on"]) + _no10
            return (no_update,) * 6 + _no11
        if trig_id == "md3-membrane-result-store":
            if isinstance(mem_result, dict) and mem_result.get("pdb_path") and mem_result.get("target_tab") == "qabfe":
                return (no_update, no_update, no_update, no_update, str(mem_result["pdb_path"]), no_update) + _no11
            return (no_update,) * 6 + _no11
        if trig_id == "md3-qabfe-setup-mode":
            panel_style = (
                {"display": "block", "marginBottom": "12px"}
                if setup_mode == "batch"
                else {"display": "none", "marginBottom": "12px"}
            )
            return (no_update, no_update, no_update, no_update, no_update, panel_style) + _no11
        if not (n_clicks or write_clicks) or trig_id not in (
            "md3-qabfe-export-btn",
            "md3-qabfe-write-only-btn",
        ):
            return (html.Span("Ready to configure Q-ABFE."), no_update, no_update, no_update, no_update, no_update) + _no11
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
            "hmr_qatoms": bool(mass_val > 0.0 and toggle_is_on(hmr_qatoms_toggle)),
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
            "membrane_preset": membrane_preset or "off",
            "neutralize_sphere": neutralize_sphere or "off",
            "coion_env_restraint_k": coion_env_restraint_k,
            "vdw_complex_ns": vdw_complex_ns,
            "hrex": toggle_is_on(hrex_toggle),
            "hrex_stages": hrex_stages,
            "gcmc": toggle_is_on(gcmc_toggle),
            "gcmc_radius_A": gcmc_radius,
            "gcmc_ghost_waters": gcmc_ghost_waters,
        }
        review_state = _compute_qabfe_review_and_steps(
            ligand_path=ligand_path,
            protein_pdb=protein_pdb,
            out_dir=out_dir,
            lig_resname=lig_resname,
            center_str=center_str,
            sphere_radius=sphere_radius,
            mode_val=mode_val,
            protocol_val=protocol_val,
            charge_mode=charge_mode,
            softcore=softcore,
            ff_val=ff_val,
            timestep=timestep,
            hmr_mass=hmr_mass,
            fast_nonbond_toggle=fast_nonbond_toggle,
            nb_precision=nb_precision,
            cluster_val=cluster_val,
            replicates=replicates,
            temperature=temperature,
            n_restr=n_restr,
            n_elec=n_elec,
            n_vdw=n_vdw,
            prod_steps=prod_steps,
            n_switches=n_switches,
            switch_steps=switch_steps,
            setup_flags=setup_flags,
            scratch_dir=scratch_dir,
            hmr_toggle=hmr_toggle,
            hmr_qatoms_toggle=hmr_qatoms_toggle,
            thermostat=thermostat,
            tau_t=tau_t,
            membrane_preset=membrane_preset,
            neutralize_sphere=neutralize_sphere,
            coion_env_restraint_k=coion_env_restraint_k,
            vdw_complex_ns=vdw_complex_ns,
            hrex_toggle=hrex_toggle,
            hrex_stages=hrex_stages,
            gcmc_toggle=gcmc_toggle,
            gcmc_radius=gcmc_radius,
            gcmc_ghost_waters=gcmc_ghost_waters,
        )
        params["cli_command"] = review_state["cli_command"]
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
                ) + _no11
            status = html.Span(
                f"Wrote Q-ABFE Batch ({bres['n_ligands']} ligands) to {bres['out_dir']} | "
                f"timestep={bres['timestep']}, thermostat={bres.get('thermostat') or 'default'}"
            )
            postwrite = _render_qabfe_postwrite(
                html,
                [Path(bres["batch_manifest"]).name, Path(bres["submit_batch"]).name, "qfep_project.json"],
                str(bres["out_dir"]),
            )
            return (status, postwrite, no_update, no_update, no_update, no_update) + _no11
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
            ) + _no11
        if job_runner is not None and hasattr(job_runner, "append_log"):
            try:
                job_runner.append_log(f"[CLI] {review_state['cli_command']}")
            except Exception:
                pass
        env_info = get_execution_environment(hpc_backend)
        submit_now = trig_id == "md3-qabfe-write-only-btn" and bool(env_info.get("can_submit_now"))
        result = dispatch_submission(
            res["out_dir"], backend=hpc_backend, runner=job_runner, submit_now=submit_now
        )
        status = render_dispatch_result(result, bundle_dir=str(res["out_dir"]))
        written_files = [
            f"{p.name}"
            for p in (
                Path(res["out_dir"]) / "run_manifest.json",
                Path(res["out_dir"]) / "qfep_project.json",
                Path(res["out_dir"]) / "submit_all.sh",
                Path(res["out_dir"]) / ".offline_submit_plan.json",
            )
            if p.exists()
        ] or ["run_manifest.json", "qfep_project.json", "submit_all.sh"]
        return (status, _render_qabfe_postwrite(html, written_files, str(res["out_dir"])), no_update, no_update, no_update, no_update) + _no11

    @app.callback(
        [
            Output("md3-qabfe-batch-store", "data"),
            Output("md3-qabfe-run-store", "data"),
            Output("qabfe-project-dir-store", "data"),
        ],
        [
            Input("qabfe-recompute-btn", "n_clicks"),
            Input("md3-project-store", "data"),
        ],
        [
            State("qabfe-project-dir-store", "data"),
            State("md3-qabfe-batch-store", "data"),
            State("md3-qabfe-run-store", "data"),
            State(SELECTED_TARGET_STORE, "data"),
        ],
    )
    def _recompute_or_sync_qabfe(
        recompute_clicks: Optional[int],
        project_state: Optional[Mapping[str, Any]],
        stored_dir: Optional[str],
        current_batch: Optional[Dict[str, Any]],
        current_run: Optional[Dict[str, Any]],
        selected_target: Optional[str],
    ) -> Tuple[Any, Any, Any]:
        triggered = getattr(callback_context, "triggered", None) or []
        trig_id = triggered[0].get("prop_id", "").split(".", 1)[0] if triggered else ""
        wf = str((project_state or {}).get("workflow") or "")
        state_dir = str(
            (project_state or {}).get("resolved_root") or (project_state or {}).get("path") or ""
        )
        exp_path = (project_state or {}).get("experimental_path") or None

        if trig_id == "qabfe-recompute-btn" and recompute_clicks:
            root_str = str(state_dir or stored_dir or (current_batch or {}).get("batch_dir") or (current_run or {}).get("project_dir") or "")
            if not root_str or not Path(root_str).exists():
                return no_update, no_update, no_update
            targets = list((current_batch or {}).get("targets") or [])
            if len(targets) > 1:
                recomputed_runs = {}  # type: Dict[str, Dict[str, Any]]
                for t in targets:
                    t_dir = t.get("project_dir")
                    if t_dir and Path(str(t_dir)).exists():
                        recomputed_runs[str(t["name"])] = load_qabfe_run(t_dir, recompute=True, cache=False)
                batch_data = load_qabfe_batch(root_str, exp_data=exp_path, cache=False)
                if recomputed_runs:
                    batch_data["runs"] = recomputed_runs
                sel = selected_target if selected_target in (batch_data.get("runs") or {}) else _pick_first_valid_target(batch_data)
                run_data = (batch_data.get("runs") or {}).get(sel, {}) if sel else {}
                return batch_data, run_data, root_str
            run_data = load_qabfe_run(root_str, recompute=True, cache=False)
            return {}, run_data, root_str

        if trig_id == "md3-project-store":
            if wf not in ("qabfe", "qabfe_batch") or not state_dir or not Path(state_dir).exists():
                return no_update, no_update, no_update
            if state_dir == str(stored_dir or "") and (current_batch or current_run):
                return no_update, no_update, no_update
            if wf == "qabfe_batch":
                batch_data = load_qabfe_batch(state_dir, exp_data=exp_path)
                sel = _pick_first_valid_target(batch_data)
                run_data = (batch_data.get("runs") or {}).get(sel, {}) if sel else {}
                return batch_data, run_data, state_dir
            return {}, load_qabfe_run(state_dir), state_dir

        return no_update, no_update, no_update

    @app.callback(
        [
            Output(SELECTED_TARGET_STORE, "data"),
            Output("qabfe-drawer-open-store", "data"),
            Output("qabfe-excluded-store", "data"),
            Output("qabfe-show-excluded-store", "data"),
            Output("qabfe-triage-grid", "selectedRows"),
        ],
        [
            Input("md3-qabfe-batch-bar-graph", "clickData"),
            Input("md3-qabfe-batch-corr-graph", "clickData"),
            Input("qabfe-triage-grid", "cellClicked"),
            Input({"type": "qabfe-row-btn", "index": ALL}, "n_clicks"),
            Input("qabfe-drawer-close-btn", "n_clicks"),
            Input("qabfe-drawer-prev-btn", "n_clicks"),
            Input("qabfe-drawer-next-btn", "n_clicks"),
            Input("qabfe-drawer-exclude-btn", "n_clicks"),
            Input("qabfe-bulk-exclude-btn", "n_clicks"),
            Input("qabfe-bulk-restore-btn", "n_clicks"),
            Input("qabfe-bulk-clear-btn", "n_clicks"),
            Input("qabfe-restore-all-btn", "n_clicks"),
            Input("qabfe-show-excluded-btn", "n_clicks"),
        ],
        [
            State(SELECTED_TARGET_STORE, "data"),
            State("qabfe-drawer-open-store", "data"),
            State("qabfe-excluded-store", "data"),
            State("qabfe-show-excluded-store", "data"),
            State("md3-qabfe-batch-store", "data"),
            State("qabfe-status-filter", "value"),
            State("qabfe-flags-filter", "value"),
            State("qabfe-search-input", "value"),
            State("qabfe-triage-grid", "selectedRows"),
        ],
    )
    def _handle_qabfe_selection_and_exclusions(
        bar_click: Optional[Dict[str, Any]],
        corr_click: Optional[Dict[str, Any]],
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
        cur_target: Optional[str],
        cur_open: Optional[bool],
        cur_excluded: Optional[List[str]],
        cur_show_excl: Optional[bool],
        batch_data: Optional[Mapping[str, Any]],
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

        targets = list((batch_data or {}).get("targets") or [])
        valid_names = {str(r.get("name")) for r in targets}
        excl_list = [str(t) for t in (cur_excluded or []) if str(t) in valid_names]
        show_excl = bool(cur_show_excl)

        def _extract_click_target(cd: Optional[Dict[str, Any]]) -> Optional[str]:
            if not cd or not isinstance(cd, dict):
                return None
            pts = cd.get("points") or []
            if not pts:
                return None
            val = pts[0].get("customdata") or pts[0].get("x")
            if isinstance(val, (list, tuple)):
                val = val[0] if val else None
            return str(val) if val in valid_names else None

        if trig_id in ("md3-qabfe-batch-bar-graph", "md3-qabfe-batch-corr-graph"):
            picked = _extract_click_target(
                bar_click if trig_id == "md3-qabfe-batch-bar-graph" else corr_click
            )
            if not picked:
                return (no_update,) * 5
            return picked, True, no_update, no_update, no_update

        if trig_id == "qabfe-triage-grid" and grid_cell:
            if str(grid_cell.get("colId") or "") == "0":
                return (no_update,) * 5
            picked = grid_cell.get("rowId") or (grid_cell.get("data") or {}).get("name")
            if not picked or str(picked) not in valid_names:
                return (no_update,) * 5
            return str(picked), True, no_update, no_update, no_update

        if trig_id.startswith("{") and trig_val:
            try:
                picked = str(json.loads(trig_id).get("index") or "")
            except (TypeError, ValueError):
                picked = ""
            if picked in valid_names:
                return picked, True, no_update, no_update, no_update
            return (no_update,) * 5

        if trig_id == "qabfe-drawer-close-btn" and drawer_close_clicks:
            return cur_target, False, no_update, no_update, no_update

        if trig_id in ("qabfe-drawer-prev-btn", "qabfe-drawer-next-btn"):
            if not (drawer_prev_clicks or drawer_next_clicks):
                return (no_update,) * 5
            filtered = filter_qabfe_targets(
                targets,
                status_filter=status_filter or "all",
                selected_flags=flags_filter or [],
                search_query=search_query or "",
                excluded_targets=excl_list,
                show_excluded_only=show_excl,
            )
            order = [str(r["name"]) for r in filtered] or [str(r["name"]) for r in targets]
            if not order:
                return (no_update,) * 5
            step = -1 if trig_id == "qabfe-drawer-prev-btn" else 1
            if cur_target in order:
                nxt = order[(order.index(cur_target) + step) % len(order)]
            else:
                nxt = order[0]
            return nxt, True, no_update, no_update, no_update

        if trig_id == "qabfe-drawer-exclude-btn" and drawer_excl_clicks and cur_target in valid_names:
            if cur_target in excl_list:
                excl_list = [t for t in excl_list if t != cur_target]
            else:
                excl_list.append(cur_target)
            return no_update, no_update, excl_list, no_update, no_update

        checked_names = [
            str(r.get("name"))
            for r in (selected_rows or [])
            if isinstance(r, dict) and r.get("name") in valid_names
        ]
        if trig_id == "qabfe-bulk-exclude-btn" and bulk_excl_clicks:
            for t in checked_names:
                if t not in excl_list:
                    excl_list.append(t)
            return no_update, no_update, excl_list, no_update, []

        if trig_id == "qabfe-bulk-restore-btn" and bulk_rest_clicks:
            rm = set(checked_names)
            excl_list = [t for t in excl_list if t not in rm]
            if not excl_list:
                show_excl = False
            return no_update, no_update, excl_list, show_excl, []

        if trig_id == "qabfe-bulk-clear-btn" and bulk_clear_clicks:
            return no_update, no_update, no_update, no_update, []

        if trig_id == "qabfe-restore-all-btn" and restore_all_clicks:
            return no_update, no_update, [], False, no_update

        if trig_id == "qabfe-show-excluded-btn" and show_excl_clicks:
            return no_update, no_update, no_update, (not show_excl), no_update

        return (no_update,) * 5

    @app.callback(
        [
            Output("qabfe-strip-counts", "children"),
            Output("qabfe-strip-stats", "children"),
            Output("qabfe-exclusions-segment", "style"),
            Output("qabfe-exclusions-label", "children"),
            Output("qabfe-show-excluded-btn", "children"),
            Output("md3-qabfe-batch-bar-graph", "figure"),
            Output("qabfe-status-filter", "options"),
            Output("qabfe-flags-filter", "options"),
            Output("qabfe-table-container", "children"),
            Output("qabfe-bulk-bar", "style"),
            Output("qabfe-bulk-count", "children"),
            Output("md3-qabfe-batch-corr-graph", "figure"),
        ],
        [
            Input("md3-qabfe-batch-store", "data"),
            Input(SELECTED_TARGET_STORE, "data"),
            Input("qabfe-excluded-store", "data"),
            Input("qabfe-show-excluded-store", "data"),
            Input("qabfe-status-filter", "value"),
            Input("qabfe-flags-filter", "value"),
            Input("qabfe-search-input", "value"),
            Input("qabfe-triage-grid", "selectedRows"),
            Input("qabfe-corr-options", "value"),
        ],
    )
    def _update_qabfe_batch_overview(
        batch_data: Optional[Mapping[str, Any]],
        selected_target: Optional[str],
        excluded_targets: Optional[List[str]],
        show_excl_only: Optional[bool],
        status_filter: Optional[str],
        flags_filter: Optional[List[str]],
        search_query: Optional[str],
        selected_rows: Optional[List[Dict[str, Any]]],
        corr_options: Optional[List[str]],
    ) -> Tuple[Any, ...]:
        targets = list((batch_data or {}).get("targets") or [])
        if len(targets) <= 1:
            return (no_update,) * 12

        excl = [str(t) for t in (excluded_targets or [])]
        stats_payload = compute_qabfe_batch_summary_stats(batch_data or {}, excluded_targets=excl)
        status_counts, flag_opts = qabfe_status_and_flag_counts(targets, excluded_targets=excl)
        filtered = filter_qabfe_targets(
            targets,
            status_filter=status_filter or "all",
            selected_flags=flags_filter or [],
            search_query=search_query or "",
            excluded_targets=excl,
            show_excluded_only=bool(show_excl_only),
        )

        has_exp_active = int((stats_payload.get("metrics") or {}).get("n_with_exp") or 0) > 0
        counts_children = build_summary_count_children(stats_payload, item_label="targets", prefix="qabfe")
        stat_nodes = build_summary_stat_nodes(
            _qabfe_batch_strip_stats(stats_payload),
            has_experimental=has_exp_active,
        )

        excl_n = int(stats_payload["excluded_count"])
        excl_style = {"display": "inline-flex" if excl_n > 0 else "none"}
        excl_label = f"\u25b2 {excl_n} excluded from statistics"
        show_btn_txt = "Show all" if show_excl_only else "Show"

        bar_fig = build_batch_dg_bar_figure(
            batch_data or {},
            theme="light",
            selected_target=selected_target,
            excluded_targets=excl,
            show_title=False,
        )

        chip_opts = build_status_filter_options(status_counts)
        nz_flag_opts = [
            {"label": f"{o['label']} ({o['count']})", "value": o["value"]}
            for o in flag_opts
            if int(o.get("count") or 0) > 0
        ]
        table_node = _render_batch_table(
            html,
            batch_data or {},
            targets_subset=filtered,
            selected_target=selected_target,
            excluded_targets=excl,
        )

        sel_n = len(selected_rows or [])
        bulk_style = {"display": "flex" if sel_n > 0 else "none"}
        bulk_txt = f"{sel_n} selected"

        has_exp = int((stats_payload.get("metrics") or {}).get("n_with_exp") or 0) > 0
        opts_set = set(corr_options or [])
        corr_fig = (
            build_batch_correlation_figure(
                batch_data or {},
                theme="light",
                selected_target=selected_target,
                excluded_targets=excl,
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
            corr_fig,
        )

    @app.callback(
        [
            Output("qabfe-detail-drawer", "className"),
            Output("qabfe-drawer-title", "children"),
            Output("qabfe-drawer-status-pill", "children"),
            Output("qabfe-drawer-reason", "children"),
            Output("qabfe-drawer-summary", "children"),
            Output("qabfe-drawer-exclude-btn", "children"),
            Output("qabfe-drawer-tab-body", "children"),
        ],
        [
            Input(SELECTED_TARGET_STORE, "data"),
            Input("qabfe-drawer-open-store", "data"),
            Input("qabfe-drawer-tabs", "value"),
            Input("md3-qabfe-batch-store", "data"),
            Input("qabfe-excluded-store", "data"),
        ],
    )
    def _update_qabfe_drawer(
        selected_target: Optional[str],
        is_open: Optional[bool],
        active_tab: Optional[str],
        batch_data: Optional[Mapping[str, Any]],
        excluded_targets: Optional[List[str]],
    ) -> Tuple[Any, ...]:
        targets = list((batch_data or {}).get("targets") or [])
        runs = (batch_data or {}).get("runs") or {}
        target_row = next((r for r in targets if r.get("name") == selected_target), None)
        run_data = runs.get(selected_target) if selected_target else None
        drawer_open = bool(is_open and selected_target and (target_row is not None or run_data is not None))
        drawer_cls = "md3-drawer md3-detail-drawer" + (" is-open" if drawer_open else "")
        if not drawer_open:
            return drawer_cls, (selected_target or "Target Details"), [], "", [], "Exclude", []

        info = target_row or run_data or {}
        grade = str(info.get("grade") or "missing").lower()
        reason_txt = format_qabfe_status_reason(info, short=False)
        metrics_nodes = [
            html.Div(
                className="md3-stat-readout",
                children=[html.Span(lbl, className="md3-caption"), html.Strong(val)],
            )
            for lbl, val in _drawer_summary_for_run(target_row, run_data)
        ]
        is_excl = selected_target in set(excluded_targets or [])
        excl_label = "Restore" if is_excl else "Exclude"
        body = _render_qabfe_diagnostic_tab(
            html,
            dcc,
            str(active_tab or "cycle"),
            run_data,
            theme="light",
            in_drawer=True,
        )
        return (
            drawer_cls,
            str(selected_target),
            [status_pill(grade)],
            reason_txt,
            metrics_nodes,
            excl_label,
            body,
        )

    @app.callback(
        Output("qabfe-single-tab-body", "children"),
        [
            Input("qabfe-single-tabs", "value"),
            Input("md3-qabfe-run-store", "data"),
        ],
    )
    def _update_qabfe_single_tab_body(
        active_tab: Optional[str],
        run_data: Optional[Mapping[str, Any]],
    ) -> Any:
        return _render_qabfe_diagnostic_tab(
            html,
            dcc,
            str(active_tab or "cycle"),
            run_data,
            theme="light",
            in_drawer=False,
        )

    @app.callback(
        Output("md3-qabfe-overlap-slot", "children"),
        [
            Input("md3-qabfe-stage-select", "value"),
            Input("md3-qabfe-rep-select", "value"),
        ],
        [
            State("md3-qabfe-batch-store", "data"),
            State("md3-qabfe-run-store", "data"),
            State(SELECTED_TARGET_STORE, "data"),
        ],
    )
    def _update_qabfe_overlap_slot(
        stage_key: Optional[str],
        rep_idx: Optional[int],
        batch_data: Optional[Mapping[str, Any]],
        run_store: Optional[Mapping[str, Any]],
        selected_target: Optional[str],
    ) -> Any:
        runs = (batch_data or {}).get("runs") or {}
        run_data = runs.get(selected_target) if (runs and selected_target in runs) else (run_store or {})
        return _render_overlap_graph_or_empty(
            dcc,
            run_data,
            stage_key=stage_key,
            rep_idx=int(rep_idx or 0),
            theme="light",
        )

    @app.callback(
        [
            Output("md3-qabfe-compare-metrics", "children"),
            Output("md3-qabfe-compare-graph", "figure"),
            Output("md3-qabfe-compare-graph-wrap", "style"),
        ],
        [
            Input("md3-qabfe-compare-btn", "n_clicks"),
            Input("md3-qabfe-batch-store", "data"),
        ],
        [State("md3-qabfe-compare-qligfep-dir", "value")],
    )
    def _compare_qabfe_vs_qligfep_cb(
        compare_clicks: Optional[int],
        batch_data: Optional[Mapping[str, Any]],
        qligfep_dir: Optional[str],
    ) -> Tuple[Any, Any, Dict[str, str]]:
        triggered = getattr(callback_context, "triggered", None) or []
        trig_id = triggered[0].get("prop_id", "").split(".", 1)[0] if triggered else ""
        if trig_id == "md3-qabfe-compare-btn" and compare_clicks:
            if batch_data and qligfep_dir and str(qligfep_dir).strip():
                try:
                    cmp_res = compare_qabfe_vs_qligfep(batch_data, str(qligfep_dir).strip())
                    has_pairs = bool(cmp_res.get("n_edges", 0))
                    return (
                        format_kpi_cards(cmp_res.get("kpis") or {"n": 0}, html=html),
                        build_abfe_vs_rbfe_figure(cmp_res, theme="light"),
                        {"display": "block" if has_pairs else "none"},
                    )
                except Exception as exc:
                    return (
                        html.Span(f"Comparison error: {exc}", className="md3-caption"),
                        build_abfe_vs_rbfe_figure(None, theme="light"),
                        {"display": "none"},
                    )
            return (
                html.Span("Load a Q-ABFE batch and specify a companion QligFEP directory.", className="md3-caption"),
                build_abfe_vs_rbfe_figure(None, theme="light"),
                {"display": "none"},
            )
        return [], build_abfe_vs_rbfe_figure(None, theme="light"), {"display": "none"}

    @app.callback(
        Output("md3-qabfe-report-status", "children"),
        [Input("qabfe-export-csv-btn", "n_clicks")],
        [
            State("md3-qabfe-batch-store", "data"),
            State("md3-qabfe-run-store", "data"),
            State("qabfe-project-dir-store", "data"),
        ],
    )
    def _export_qabfe_benchmark_csv(
        n_clicks: Optional[int],
        batch_data: Optional[Mapping[str, Any]],
        run_data: Optional[Mapping[str, Any]],
        proj_dir: Optional[str],
    ) -> Any:
        if not n_clicks:
            return no_update
        payload = dict(batch_data) if (batch_data and batch_data.get("targets")) else dict(run_data or {})
        root = Path(str(payload.get("batch_dir") or payload.get("project_dir") or proj_dir or Path.cwd()))
        out_path = root / "reports" / "qabfe_benchmark_metrics.csv"
        export_benchmark_csv("qabfe", payload, output_path=out_path)
        return f"Exported benchmark CSV to {out_path}"

    @app.callback(
        Output("md3-qabfe-conv-slot", "children"),
        [Input("md3-qabfe-conv-stage-select", "value")],
        [
            State("md3-qabfe-batch-store", "data"),
            State("md3-qabfe-run-store", "data"),
            State(SELECTED_TARGET_STORE, "data"),
        ],
    )
    def _update_qabfe_conv_slot(
        stage_key: Optional[str],
        batch_data: Optional[Mapping[str, Any]],
        run_store: Optional[Mapping[str, Any]],
        selected_target: Optional[str],
    ) -> Any:
        runs = (batch_data or {}).get("runs") or {}
        run_data = runs.get(selected_target) if (runs and selected_target in runs) else (run_store or {})
        return _render_conv_graph_or_empty(
            dcc,
            run_data,
            stage_key=stage_key,
            theme="light",
        )

    @app.callback(
        [
            Output("qabfe-resub-open-store", "data"),
            Output("qabfe-resub-targets-store", "data"),
            Output("qabfe-resub-modal", "style"),
            Output("qabfe-resub-legs", "options"),
            Output("qabfe-resub-legs", "value"),
            Output("qabfe-resub-cli-preview", "children"),
            Output("qabfe-resub-files-preview", "children"),
        ],
        [
            Input("qabfe-bulk-resubmit-btn", "n_clicks"),
            Input("qabfe-drawer-resubmit-btn", "n_clicks"),
            Input("qabfe-single-resubmit-btn", "n_clicks"),
            Input("qabfe-resub-close-btn", "n_clicks"),
            Input("qabfe-resub-cancel-btn", "n_clicks"),
            Input("qabfe-resub-write-btn", "n_clicks"),
            Input("qabfe-resub-strategy", "value"),
            Input("qabfe-resub-execution", "value"),
            Input("qabfe-resub-legs", "value"),
            Input("qabfe-resub-extra-reps", "value"),
            Input("qabfe-resub-steps", "value"),
            Input("qabfe-resub-walltime", "value"),
            Input("qabfe-resub-outpath", "value"),
        ],
        [
            State("qabfe-resub-open-store", "data"),
            State("qabfe-resub-targets-store", "data"),
            State("md3-qabfe-batch-store", "data"),
            State("md3-qabfe-run-store", "data"),
            State("qabfe-triage-grid", "selectedRows"),
            State(SELECTED_TARGET_STORE, "data"),
        ],
    )
    def _handle_qabfe_resubmission_dialog(
        bulk_clicks: Optional[int],
        drawer_clicks: Optional[int],
        single_clicks: Optional[int],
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
        batch_data: Optional[Mapping[str, Any]],
        run_store: Optional[Mapping[str, Any]],
        selected_rows: Optional[List[Dict[str, Any]]],
        selected_target: Optional[str],
    ) -> Tuple[Any, ...]:
        triggered = getattr(callback_context, "triggered", None) or []
        trig_id = triggered[0].get("prop_id", "").split(".", 1)[0] if triggered else ""

        is_open = bool(cur_open)
        target_names = list(cur_targets or [])
        if trig_id == "qabfe-bulk-resubmit-btn" and bulk_clicks:
            target_names = [
                str(r["name"])
                for r in (selected_rows or [])
                if isinstance(r, dict) and r.get("name")
            ]
            is_open = True
        elif trig_id == "qabfe-drawer-resubmit-btn" and drawer_clicks and selected_target:
            target_names = [str(selected_target)]
            is_open = True
        elif trig_id == "qabfe-single-resubmit-btn" and single_clicks:
            r_name = str((run_store or {}).get("name") or "run")
            target_names = [r_name]
            is_open = True
        elif trig_id in ("qabfe-resub-close-btn", "qabfe-resub-cancel-btn") and (
            close_clicks or cancel_clicks
        ):
            is_open = False

        runs = (batch_data or {}).get("runs") or {}
        sample_run = runs.get(target_names[0]) if (target_names and target_names[0] in runs) else (run_store or {})
        leg_opts = _resubmit_stage_choices(sample_run)
        valid_leg_vals = {o["value"] for o in leg_opts}
        chosen_legs = [lg for lg in (legs or []) if lg in valid_leg_vals]
        if not chosen_legs and leg_opts:
            chosen_legs = [o["value"] for o in leg_opts]

        strat = str(strategy or "failed")
        exec_mode = str(execution or "slurm")
        reps_val = int(extra_reps or 2) if extra_reps is not None else 2
        step_mult = None
        if steps_str and str(steps_str).strip():
            try:
                step_mult = float(str(steps_str).strip())
            except ValueError:
                step_mult = None

        batch_targets = list((batch_data or {}).get("targets") or [])
        proj_root = str((batch_data or {}).get("batch_dir") or (run_store or {}).get("project_dir") or "")
        out_clean = str(out_path or "").strip() or (
            str(Path(proj_root) / "resubmit_selected.sh") if proj_root else "resubmit_selected.sh"
        )
        do_write = trig_id == "qabfe-resub-write-btn" and bool(write_clicks)

        script_chunks = []  # type: List[str]
        if len(batch_targets) > 1:
            sel_dirs = [
                Path(str(t["project_dir"]))
                for t in batch_targets
                if (not target_names or str(t["name"]) in set(target_names)) and t.get("project_dir")
            ]
        elif (run_store or {}).get("project_dir"):
            sel_dirs = [Path(str(run_store["project_dir"]))]
        else:
            sel_dirs = []

        if sel_dirs and chosen_legs:
            for tdir in sel_dirs:
                try:
                    plan = build_qabfe_resubmit_plan(
                        tdir,
                        chosen_legs,
                        strategy=strat,
                        mode=exec_mode,
                        extra_replicates=reps_val,
                        step_multiplier=step_mult,
                        walltime=(str(walltime).strip() if walltime and str(walltime).strip() else None),
                        apply_changes=(do_write and len(sel_dirs) == 1),
                    )
                    script_chunks.append(f"# Target: {tdir.name}\n{plan.get('script_text', '')}")
                except Exception as exc:
                    script_chunks.append(f"# Target: {tdir.name} skipped ({exc})")
            combined_script = "\n\n".join(script_chunks)
            if do_write and len(sel_dirs) > 1:
                Path(out_clean).write_text(combined_script + "\n", encoding="utf-8")
        else:
            combined_script = "#!/bin/bash\n# Select a Q-ABFE target and stages to preview resubmission.\n"

        cmd_parts = [
            "qfep_resubmit",
            "--workflow",
            "qabfe",
        ]
        if proj_root:
            cmd_parts.extend(["--project", shlex.quote(proj_root)])
        cmd_parts.extend(
            [
                "--strategy",
                shlex.quote(strat),
                "--mode",
                shlex.quote(exec_mode),
                "--output",
                shlex.quote(out_clean),
            ]
        )
        if chosen_legs:
            cmd_parts.extend(["--stages", shlex.quote(",".join(chosen_legs))])
        if target_names:
            cmd_parts.extend(["--targets", shlex.quote(",".join(str(t) for t in target_names))])
        if strat == "extend_reps" and reps_val:
            cmd_parts.extend(["--extra-reps", str(int(reps_val))])
        if strat == "extend_md" and step_mult is not None:
            cmd_parts.extend(["--step-multiplier", f"{step_mult:g}"])
        if walltime and str(walltime).strip():
            cmd_parts.extend(["--walltime", shlex.quote(str(walltime).strip())])
        cli_txt = " ".join(cmd_parts)
        files_txt = f"# Written to {out_clean}\n\n{combined_script}" if do_write else combined_script
        if do_write and job_runner is not None:
            try:
                job_runner.append_log(f"[CLI] {cli_txt}")
            except Exception:
                pass

        return (
            is_open,
            target_names,
            {"display": "flex" if is_open else "none"},
            leg_opts,
            chosen_legs,
            cli_txt,
            files_txt,
        )

    @app.callback(
        [
            Output("qabfe-step-inputs-summary", "children"),
            Output("qabfe-step-boresch-summary", "children"),
            Output("qabfe-step-sim-summary", "children"),
            Output("qabfe-step-cluster-summary", "children"),
            Output("md3-qabfe-review-subtitle", "children"),
            Output("md3-qabfe-review-rows", "children"),
            Output("md3-qabfe-review-issues", "children"),
            Output("md3-qabfe-review-cli", "children"),
        ],
        [
            Input("md3-qabfe-ligand-path", "value"),
            Input("md3-qabfe-protein-pdb", "value"),
            Input("md3-qabfe-out-dir", "value"),
            Input("md3-qabfe-lig-resname", "value"),
            Input("md3-qabfe-center", "value"),
            Input("md3-qabfe-sphere-radius", "value"),
            Input("md3-qabfe-mode", "value"),
            Input("md3-qabfe-protocol", "value"),
            Input("md3-qabfe-charge-mode", "value"),
            Input("md3-qabfe-softcore", "value"),
            Input("md3-qabfe-ff", "value"),
            Input("md3-qabfe-timestep", "value"),
            Input("md3-qabfe-hmr-mass", "value"),
            Input("md3-qabfe-fast-nonbond-toggle", "value"),
            Input("md3-qabfe-nb-precision", "value"),
            Input("md3-qabfe-cluster", "value"),
            Input("md3-qabfe-replicates", "value"),
            Input("md3-qabfe-temperature", "value"),
            Input("md3-qabfe-n-restr", "value"),
            Input("md3-qabfe-n-elec", "value"),
            Input("md3-qabfe-n-vdw", "value"),
            Input("md3-qabfe-prod-steps", "value"),
            Input("md3-qabfe-n-switches", "value"),
            Input("md3-qabfe-switch-steps", "value"),
            Input("md3-qabfe-setup-flags", "value"),
            Input("md3-qabfe-scratch-dir", "value"),
            Input("md3-qabfe-hmr-toggle", "value"),
            Input("md3-qabfe-hmr-qatoms-toggle", "value"),
            Input("md3-qabfe-boresch-store", "data"),
            Input("md3-qabfe-thermostat", "value"),
            Input("md3-qabfe-tau-t", "value"),
            Input("md3-qabfe-membrane", "value"),
            Input("md3-qabfe-neutralize-sphere", "value"),
            Input("md3-qabfe-coion-env-restraint-k", "value"),
            Input("md3-qabfe-vdw-complex-ns", "value"),
            Input("md3-qabfe-hrex-toggle", "value"),
            Input("md3-qabfe-hrex-stages", "value"),
            Input("md3-qabfe-gcmc-toggle", "value"),
            Input("md3-qabfe-gcmc-radius", "value"),
            Input("md3-qabfe-gcmc-ghost-waters", "value"),
        ],
    )
    def _update_qabfe_review_and_steps(
        ligand_path,
        protein_pdb,
        out_dir,
        lig_resname,
        center_str,
        sphere_radius,
        mode_val,
        protocol_val,
        charge_mode,
        softcore,
        ff_val,
        timestep,
        hmr_mass,
        fast_nonbond_toggle,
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
        scratch_dir,
        hmr_toggle,
        hmr_qatoms_toggle,
        boresch_state,
        thermostat=None,
        tau_t=None,
        membrane_preset=None,
        neutralize_sphere=None,
        coion_env_restraint_k=None,
        vdw_complex_ns=None,
        hrex_toggle=None,
        hrex_stages=None,
        gcmc_toggle=None,
        gcmc_radius=None,
        gcmc_ghost_waters=None,
    ):
        info = _compute_qabfe_review_and_steps(
            ligand_path=ligand_path,
            protein_pdb=protein_pdb,
            out_dir=out_dir,
            lig_resname=lig_resname,
            center_str=center_str,
            sphere_radius=sphere_radius,
            mode_val=mode_val,
            protocol_val=protocol_val,
            charge_mode=charge_mode,
            softcore=softcore,
            ff_val=ff_val,
            timestep=timestep,
            hmr_mass=hmr_mass,
            fast_nonbond_toggle=fast_nonbond_toggle,
            nb_precision=nb_precision,
            cluster_val=cluster_val,
            replicates=replicates,
            temperature=temperature,
            n_restr=n_restr,
            n_elec=n_elec,
            n_vdw=n_vdw,
            prod_steps=prod_steps,
            n_switches=n_switches,
            switch_steps=switch_steps,
            setup_flags=setup_flags,
            scratch_dir=scratch_dir,
            hmr_toggle=hmr_toggle,
            hmr_qatoms_toggle=hmr_qatoms_toggle,
            boresch_state=boresch_state,
            thermostat=thermostat,
            tau_t=tau_t,
            membrane_preset=membrane_preset,
            neutralize_sphere=neutralize_sphere,
            coion_env_restraint_k=coion_env_restraint_k,
            vdw_complex_ns=vdw_complex_ns,
            hrex_toggle=hrex_toggle,
            hrex_stages=hrex_stages,
            gcmc_toggle=gcmc_toggle,
            gcmc_radius=gcmc_radius,
            gcmc_ghost_waters=gcmc_ghost_waters,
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
        return (
            sums["inputs"],
            sums["boresch"],
            sums["sim"],
            sums["cluster"],
            info["subtitle"],
            rows_el,
            issue_nodes,
            info["cli_command"],
        )

    @app.callback(
        Output({"type": "md3-hook-setup-intent", "index": "qabfe"}, "data"),
        [Input("qabfe-duplicate-new-btn", "n_clicks")],
        [State("qabfe-project-dir-store", "data")],
    )
    def _trigger_qabfe_duplicate(n_dup: Optional[int], proj_dir: Optional[str]) -> Any:
        if not n_dup:
            return no_update
        return {"intent": "duplicate", "source_path": proj_dir or "", "nonce": int(time.time() * 1000)}

    @app.callback(
        [Output("qabfe-status-filter", "value")],
        [Input({"type": "qabfe-strip-chip", "index": ALL}, "n_clicks")],
        [State("qabfe-status-filter", "value")],
    )
    def _click_qabfe_strip_chip(clicks: Any, cur_status: Optional[str]) -> Tuple[Any]:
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


__all__ = ["build_qabfe_tab", "register_qabfe_callbacks"]
