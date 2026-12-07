"""Shared method-agnostic Results layout builders for Q-FEP GUI v3 (§3.3-§3.5).

All three methods (QligFEP, QresFEP, Q-ABFE) share these reusable layout primitives
with zero method-specific logic inside this module. Every builder imports Dash lazily
via :func:`QligFEP.gui.get_dash_modules` and maintains full Python 3.6.15 /
Dash 1.14.0 compatibility.
"""

from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

from .. import get_dash_modules
from .hints import with_hint
from .home_views import EXPORT_FIG_OPEN_TYPE, status_pill
from .icons import ICON_COLOR_HEADING, ICON_COLOR_PRIMARY, icon_button, render_icon
from .splitter import splitter


def build_empty_state(
    message: str,
    action_label: Optional[str] = None,
    action_id: Optional[Union[str, Dict[str, Any]]] = None,
    *,
    comp_id: Optional[str] = None,
) -> Any:
    """Render a crisp one-line empty state with an optional single action button."""
    html = get_dash_modules()["html"]
    children = [html.Span(str(message), className="md3-body-text")]  # type: List[Any]
    if action_label and action_id:
        children.append(
            html.Button(
                str(action_label),
                id=action_id,
                n_clicks=0,
                type="button",
                className="md3-btn-secondary",
            )
        )
    kwargs = {"id": comp_id} if comp_id else {}
    return html.Div(className="md3-empty-state", children=children, **kwargs)


def build_summary_count_children(
    counts: Optional[Dict[str, int]] = None,
    *,
    item_label: str = "items",
    prefix: Optional[str] = None,
) -> List[Any]:
    """Build summary count readout omitting zero-count status pills (§1.7 / v3.1 clickable chips)."""
    html = get_dash_modules()["html"]
    cnt = dict(counts or {})
    total_n = int(cnt.get("total", 0))
    children = [html.Strong(f"{total_n} {item_label}")]  # type: List[Any]
    for key, glyph, cls, lbl in (
        ("bad", "\u2715", "is-bad", "Bad"),
        ("fair", "\u25b2", "is-fair", "Fair"),
        ("good", "\u25cf", "is-good", "Good"),
    ):
        n = int(cnt.get(key, 0))
        if n > 0:
            if prefix:
                chip = html.Button(
                    f"{glyph} {n}",
                    id={"type": f"{prefix}-strip-chip", "index": key},
                    n_clicks=0,
                    type="button",
                    className=f"md3-status-pill md3-strip-chip {cls}",
                    **{"aria-label": f"Filter table by {lbl} ({n})"},
                )
            else:
                chip = html.Span(f"{glyph} {n}", className=f"md3-status-pill {cls}")
            children.append(
                with_hint(
                    chip,
                    "results.status." + key,
                    text=f"{n} {lbl}. Click to filter.",
                )
            )
    return children


def build_summary_stat_nodes(
    stats: Optional[Sequence[Dict[str, Any]]] = None,
    *,
    has_experimental: Optional[bool] = None,
    empty_stats_text: Optional[str] = "No experimental data",
    add_exp_action_id: Optional[Union[str, Dict[str, Any]]] = None,
) -> List[Any]:
    """Build compact stat readouts, hiding ``—`` placeholders when experimental data is absent (§1.7)."""
    html = get_dash_modules()["html"]
    raw_stats = list(stats or ())
    if has_experimental is False:
        if add_exp_action_id and empty_stats_text:
            return [
                with_hint(
                    html.Button(
                        f"{empty_stats_text} \u00b7 Add CSV",
                        id=add_exp_action_id,
                        n_clicks=0,
                        type="button",
                        className="md3-inline-cta",
                    ),
                    "results.add_csv",
                )
            ]
        return [with_hint(html.Span(str(empty_stats_text), className="md3-caption"), "results.no_exp")] if empty_stats_text else []

    stat_nodes = []  # type: List[Any]
    for st in raw_stats:
        raw_lbl = st.get("label")
        lbl = "" if raw_lbl is None else (raw_lbl if isinstance(raw_lbl, str) else "")
        raw_val = st.get("value")
        val = str(raw_val).strip() if raw_val is not None else ""
        if not val or val in ("\u2014", "-", "—"):
            continue
        tip_lbl = str(st.get("plain_label") or lbl or "Stat")
        tip = str(st.get("tooltip") or f"{tip_lbl}: {val}")
        span_kwargs = {"className": "md3-stat-readout"}  # type: Dict[str, Any]
        if st.get("id"):
            span_kwargs["id"] = st["id"]
        stat_nodes.append(
            with_hint(
                html.Span(
                    children=[
                        html.Span(raw_lbl if not isinstance(raw_lbl, str) else lbl, className="md3-caption"),
                        html.Strong(val),
                    ],
                    **span_kwargs,
                ),
                text=tip,
            )
        )
    if not stat_nodes and raw_stats and empty_stats_text:
        return [html.Span(str(empty_stats_text), className="md3-caption")]
    return stat_nodes


def build_summary_strip(
    prefix: str,
    *,
    estimators: Optional[Sequence[Dict[str, str]]] = None,
    selected_estimator: Optional[str] = None,
    item_label: str = "items",
    counts: Optional[Dict[str, int]] = None,
    stats: Optional[Sequence[Dict[str, Any]]] = None,
    has_experimental: Optional[bool] = None,
    empty_stats_text: Optional[str] = "No experimental data",
    add_exp_action_id: Optional[Union[str, Dict[str, Any]]] = None,
    excluded_count: int = 0,
    extra_controls: Optional[Sequence[Any]] = None,
    extra_actions: Optional[Sequence[Dict[str, str]]] = None,
    strip_id: Optional[str] = None,
) -> Any:
    """Build the 56 px summary strip (§3.3): estimator, status counts, stats, exclusions & actions."""
    mods = get_dash_modules()
    dcc = mods["dcc"]
    html = mods["html"]

    est_opts = list(estimators or [])
    left_group = []  # type: List[Any]
    if est_opts:
        default_est = selected_estimator or est_opts[0].get("value")
        est_label = "Display estimator" if prefix == "qlig" else "Estimator"
        left_group.append(
            html.Div(
                className="md3-strip-labeled-dropdown",
                style={"minWidth": "150px"},
                children=[
                    html.Label(est_label, htmlFor=f"{prefix}-estimator-select", className="md3-strip-dropdown-label"),
                    dcc.Dropdown(
                        id=f"{prefix}-estimator-select",
                        options=est_opts,
                        value=default_est,
                        clearable=False,
                        placeholder="Estimator",
                    ),
                ],
            )
        )

    counts_node = html.Div(
        id=f"{prefix}-strip-counts",
        className="md3-summary-counts",
        children=build_summary_count_children(counts, item_label=item_label, prefix=prefix),
    )
    left_group.append(counts_node)

    if extra_controls:
        left_group.extend(list(extra_controls))

    stat_nodes = build_summary_stat_nodes(
        stats,
        has_experimental=has_experimental,
        empty_stats_text=empty_stats_text,
        add_exp_action_id=add_exp_action_id,
    )

    excl_n = int(excluded_count or 0)
    exclusions_node = html.Div(
        id=f"{prefix}-exclusions-segment",
        className="md3-exclusions-segment",
        style={"display": "inline-flex" if excl_n > 0 else "none"},
        children=[
            html.Span(
                f"\u25b2 {excl_n} excluded from statistics",
                id=f"{prefix}-exclusions-label",
            ),
            html.Button(
                "Show",
                id=f"{prefix}-show-excluded-btn",
                n_clicks=0,
                type="button",
                className="md3-banner-action",
            ),
            html.Button(
                "Restore all",
                id=f"{prefix}-restore-all-btn",
                n_clicks=0,
                type="button",
                className="md3-banner-action",
            ),
        ],
    )

    action_items = [
        html.Button(
            "Export figure",
            id=f"{prefix}-strip-export-fig-btn",
            n_clicks=0,
            type="button",
            className="md3-menu-item",
        ),
        html.Button(
            "Export report",
            id=f"{prefix}-strip-export-report-btn",
            n_clicks=0,
            type="button",
            className="md3-menu-item",
        ),
    ]
    for act in extra_actions or ():
        act_id = act.get("id")
        act_lbl = act.get("label")
        if act_id and act_lbl:
            action_items.append(
                html.Button(
                    str(act_lbl),
                    id=act_id,
                    n_clicks=0,
                    type="button",
                    className="md3-menu-item",
                )
            )

    actions_menu = html.Div(
        className="md3-menu",
        children=[
            icon_button(
                f"{prefix}-strip-actions-btn",
                "export",
                aria_label="Export and summary actions",
                hint_key="results.actions_menu",
                className="md3-icon-btn",
                color=ICON_COLOR_PRIMARY,
            ),
            html.Div(className="md3-menu-panel md3-menu-panel-right", children=action_items),
        ],
    )

    right_group = html.Div(
        className="md3-summary-group",
        children=[
            html.Div(id=f"{prefix}-strip-stats", className="md3-summary-stats", children=stat_nodes),
            exclusions_node,
            actions_menu,
        ],
    )

    return html.Section(
        id=strip_id or f"{prefix}-summary-strip",
        className="md3-summary-strip",
        children=[
            html.Div(className="md3-summary-group", children=left_group),
            right_group,
        ],
    )


def build_status_filter_options(status_counts: Optional[Dict[str, int]] = None) -> List[Dict[str, str]]:
    """Build status chip options (All + non-zero Bad/Fair/Good chips; hides 0-count chips)."""
    cnt = dict(status_counts or {})
    total = int(cnt.get("all", cnt.get("total", 0)))
    opts = [{"label": f"All {total}", "value": "all"}]
    specs = (
        ("bad", "\u2715 Bad"),
        ("fair", "\u25b2 Fair"),
        ("good", "\u25cf Good"),
    )
    for key, text in specs:
        n = int(cnt.get(key, 0))
        if n > 0:
            opts.append({"label": f"{text} {n}", "value": key})
    return opts


def build_nonzero_flag_options(flag_options: Optional[Sequence[Dict[str, Any]]] = None) -> List[Dict[str, str]]:
    """Return formatted multi-select flag options, omitting any flag whose count is 0."""
    out = []  # type: List[Dict[str, str]]
    for item in flag_options or ():
        val = str(item.get("value") or "")
        lbl = str(item.get("label") or val)
        cnt = int(item.get("count", 0))
        if val and cnt > 0:
            text = lbl if f"({cnt})" in lbl else f"{lbl} ({cnt})"
            out.append({"label": text, "value": val})
    return out


def build_split_primary_table(
    prefix: str,
    *,
    primary_title: str,
    primary_content: Any,
    table_title: str,
    table_content: Any,
    status_counts: Optional[Dict[str, int]] = None,
    active_status: str = "all",
    flag_options: Optional[Sequence[Dict[str, Any]]] = None,
    selected_flags: Optional[Sequence[str]] = None,
    label_options: Optional[Sequence[Dict[str, str]]] = None,
    selected_label: Optional[str] = None,
    cycle_items: Optional[Sequence[Any]] = None,
    layout_options: Optional[Sequence[Dict[str, str]]] = None,
    selected_layout: str = "cose",
    show_reset_btn: bool = True,
    show_fullscreen_btn: bool = True,
    primary_toolbar_extra: Optional[Sequence[Any]] = None,
    search_value: str = "",
    search_placeholder: str = "Search",
    selected_count: int = 0,
) -> Any:
    """Build the 55%/45% split primary visual + collection table layout (§3.3)."""
    mods = get_dash_modules()
    dcc = mods["dcc"]
    html = mods["html"]

    toolbar_children = []  # type: List[Any]
    if label_options:
        lbl_opts = list(label_options)
        toolbar_children.append(
            html.Div(
                style={"minWidth": "132px"},
                children=[
                    dcc.Dropdown(
                        id=f"{prefix}-primary-label-select",
                        options=lbl_opts,
                        value=selected_label or lbl_opts[0].get("value"),
                        clearable=False,
                        placeholder="Label",
                    )
                ],
            )
        )

    if cycle_items is not None:
        cycle_body = list(cycle_items) or [html.Span("No cycles in current network.", className="md3-caption")]
        toolbar_children.append(
            html.Div(
                className="md3-popover-wrap",
                children=[
                    icon_button(
                        f"{prefix}-cycles-btn",
                        "layers",
                        aria_label="Highlight cycles",
                        hint_key="qlig.map.cycles",
                    ),
                    html.Div(
                        id=f"{prefix}-cycles-popover",
                        className="md3-popover-panel",
                        children=cycle_body,
                    ),
                ],
            )
        )

    if layout_options:
        lay_opts = list(layout_options)
        toolbar_children.append(
            html.Div(
                className="md3-popover-wrap",
                children=[
                    icon_button(
                        f"{prefix}-layout-btn",
                        "filter",
                        aria_label="Layout",
                        hint_key="qlig.map.layout",
                    ),
                    html.Div(
                        id=f"{prefix}-layout-popover",
                        className="md3-popover-panel",
                        children=[
                            dcc.RadioItems(
                                id=f"{prefix}-layout-select",
                                options=lay_opts,
                                value=selected_layout or lay_opts[0].get("value"),
                            )
                        ],
                    ),
                ],
            )
        )

    if primary_toolbar_extra:
        toolbar_children.extend(list(primary_toolbar_extra))

    if show_reset_btn:
        toolbar_children.append(
            icon_button(
                f"{prefix}-reset-view-btn",
                "reset",
                aria_label="Reset view",
                hint_key="qlig.map.reset",
            )
        )

    if show_fullscreen_btn:
        toolbar_children.append(
            icon_button(
                f"{prefix}-fullscreen-btn",
                "fullscreen",
                aria_label="Fullscreen",
                hint_key="results.maximize",
            )
        )
    else:
        toolbar_children.append(
            icon_button(
                f"{prefix}-primary-max-btn",
                "fullscreen",
                aria_label="Maximize panel",
                hint_key="card.maximize",
                **{"data-md3-maximize": f"{prefix}-primary-card"},
            )
        )

    primary_card = html.Section(
        id=f"{prefix}-primary-card",
        className="md3-card md3-results-primary-card",
        children=[
            html.Div(
                className="md3-card-title-row",
                children=[
                    html.H3(primary_title),
                    html.Div(className="md3-graph-toolbar", children=toolbar_children),
                ],
            ),
            html.Div(id=f"{prefix}-primary-body", children=primary_content),
        ],
    )

    chip_opts = build_status_filter_options(status_counts)
    nz_flags = build_nonzero_flag_options(flag_options)

    filter_controls = [
        dcc.RadioItems(
            id=f"{prefix}-status-filter",
            className="md3-filter-chips",
            options=chip_opts,
            value=active_status or "all",
        )
    ]

    right_filters = []  # type: List[Any]
    if nz_flags:
        right_filters.append(
            html.Div(
                style={"minWidth": "148px"},
                children=[
                    dcc.Dropdown(
                        id=f"{prefix}-flags-filter",
                        options=nz_flags,
                        value=list(selected_flags or []),
                        multi=True,
                        placeholder="Flags",
                    )
                ],
            )
        )
    right_filters.append(
        dcc.Input(
            id=f"{prefix}-search-input",
            type="text",
            value=search_value,
            placeholder=search_placeholder,
            className="md3-input",
            style={"width": "156px"},
        )
    )

    sel_n = int(selected_count or 0)
    bulk_bar = html.Div(
        id=f"{prefix}-bulk-bar",
        className="md3-bulk-bar",
        style={"display": "flex" if sel_n > 0 else "none"},
        children=[
            html.Span(f"{sel_n} selected", id=f"{prefix}-bulk-count"),
            html.Div(
                className="md3-bulk-actions",
                children=[
                    html.Button(
                        "Exclude",
                        id=f"{prefix}-bulk-exclude-btn",
                        n_clicks=0,
                        type="button",
                        className="md3-btn-secondary",
                    ),
                    html.Button(
                        "Restore",
                        id=f"{prefix}-bulk-restore-btn",
                        n_clicks=0,
                        type="button",
                        className="md3-btn-secondary",
                    ),
                    html.Button(
                        "Resubmit",
                        id=f"{prefix}-bulk-resubmit-btn",
                        n_clicks=0,
                        type="button",
                        className="md3-btn",
                    ),
                    html.Button(
                        "Clear",
                        id=f"{prefix}-bulk-clear-btn",
                        n_clicks=0,
                        type="button",
                        className="md3-btn-ghost",
                    ),
                ],
            ),
        ],
    )

    table_card = html.Section(
        id=f"{prefix}-table-card",
        className="md3-card md3-results-table-card",
        children=[
            html.Div(
                className="md3-card-title-row",
                children=[
                    html.H3(table_title),
                    icon_button(
                        f"{prefix}-table-max-btn",
                        "fullscreen",
                        aria_label="Maximize table panel",
                        hint_key="card.maximize",
                        **{"data-md3-maximize": f"{prefix}-table-card"},
                    ),
                ],
            ),
            html.Div(
                className="md3-table-controls",
                children=filter_controls + [html.Div(style={"display": "flex", "gap": "8px", "alignItems": "center", "flexWrap": "wrap"}, children=right_filters)],
            ),
            html.Div(
                id=f"{prefix}-table-container",
                className="md3-results-table-wrap",
                children=table_content,
            ),
            bulk_bar,
        ],
    )

    split_grid = html.Div(
        id=f"{prefix}-results-split",
        className="md3-results-split",
        children=[
            primary_card,
            splitter(
                f"{prefix}-split-v",
                "vertical",
                min=25,
                max=75,
                default=55,
                storage_key=f"{prefix}_split_v",
                unit="%",
                css_var="--split-left",
                target_selector=f"#{prefix}-results-split",
                label="Resize primary view and table",
            ),
            table_card,
        ],
    )
    h_splitter = splitter(
        f"{prefix}-split-h",
        "horizontal",
        min=320,
        max=820,
        default=520,
        storage_key=f"{prefix}_split_h",
        unit="px",
        css_var="--split-top",
        target_selector=f"#{prefix}-results-split",
        label="Resize top results row and correlation panel",
    )
    return html.Div(
        id=f"{prefix}-results-split-wrap",
        className="md3-results-split-wrap",
        children=[split_grid, h_splitter],
    )


def build_correlation_card(
    prefix: str,
    *,
    title: str = "Correlation",
    has_experimental: bool = True,
    show_mode_toggle: bool = True,
    corr_mode: str = "ddg",
    mode_options: Optional[Sequence[Dict[str, str]]] = None,
    show_ols: bool = True,
    show_quadrants: bool = False,
    export_graph_id: Optional[str] = None,
    plots: Optional[Sequence[Any]] = None,
    empty_message: str = "No experimental data",
    empty_action_label: Optional[str] = "Add CSV",
    empty_action_id: Optional[Union[str, Dict[str, Any]]] = None,
) -> Any:
    """Build the Correlation card (§3.3) with optional ΔΔG/ΔG switch, OLS/quadrant toggles & empty state."""
    mods = get_dash_modules()
    dcc = mods["dcc"]
    html = mods["html"]

    header_controls = []  # type: List[Any]
    if show_mode_toggle:
        m_opts = list(
            mode_options
            or [
                {"label": "\u0394\u0394G", "value": "ddg"},
                {"label": "\u0394G", "value": "dg"},
            ]
        )
        header_controls.append(
            dcc.RadioItems(
                id=f"{prefix}-corr-mode",
                className="md3-segmented",
                options=m_opts,
                value=corr_mode or m_opts[0]["value"],
            )
        )

    opt_vals = []  # type: List[str]
    if show_ols:
        opt_vals.append("ols")
    if show_quadrants:
        opt_vals.append("quad")
    header_controls.append(
        dcc.Checklist(
            id=f"{prefix}-corr-options",
            className="md3-inline-options",
            options=[
                {"label": "OLS fit", "value": "ols"},
                {"label": "Classification quadrants", "value": "quad"},
            ],
            value=opt_vals,
        )
    )

    target_graph = export_graph_id or f"{prefix}-corr-plot"
    export_btn = icon_button(
        {"type": EXPORT_FIG_OPEN_TYPE, "index": target_graph},
        "export",
        aria_label="Export correlation figure",
        hint_key="results.export_fig",
    )
    corr_max_btn = icon_button(
        f"{prefix}-corr-max-btn",
        "fullscreen",
        aria_label="Maximize correlation panel",
        hint_key="card.maximize",
        **{"data-md3-maximize": f"{prefix}-correlation-card"},
    )
    corr_collapse_btn = icon_button(
        f"{prefix}-corr-collapse-btn",
        "chevron_up",
        aria_label="Collapse correlation panel",
        hint_key="card.collapse",
        **{"data-md3-collapse": f"{prefix}-correlation-card", "aria-expanded": "true"},
    )

    if has_experimental:
        body = html.Div(
            id=f"{prefix}-corr-plots",
            className="md3-corr-grid",
            children=list(plots or []),
        )
    else:
        body = build_empty_state(
            empty_message,
            action_label=empty_action_label,
            action_id=empty_action_id or f"{prefix}-add-exp-csv-btn",
            comp_id=f"{prefix}-corr-empty",
        )

    return html.Section(
        id=f"{prefix}-correlation-card",
        className="md3-card",
        children=[
            html.Div(
                className="md3-card-title-row",
                children=[
                    html.Div(
                        style={"display": "flex", "alignItems": "center", "gap": "16px", "flexWrap": "wrap"},
                        children=[with_hint(html.H3(title, id=f"{prefix}-corr-title"), "results.corr_card")] + header_controls,
                    ),
                    html.Div(
                        style={"display": "inline-flex", "alignItems": "center", "gap": "4px"},
                        children=[corr_collapse_btn, corr_max_btn, export_btn],
                    ),
                ],
            ),
            body,
        ],
    )


def build_detail_drawer(
    prefix: str,
    *,
    title: str = "",
    is_open: bool = False,
    status: Optional[str] = None,
    status_reason: str = "",
    summary_metrics: Optional[Sequence[Tuple[str, str]]] = None,
    is_excluded: bool = False,
    tabs: Optional[Sequence[Dict[str, Any]]] = None,
    active_tab: Optional[str] = None,
    tab_body: Any = None,
    extra_actions: Optional[Sequence[Any]] = None,
) -> Any:
    """Build the 520 px right-side slide-over Detail Drawer (§3.4)."""
    mods = get_dash_modules()
    dcc = mods["dcc"]
    html = mods["html"]

    header = html.Div(
        className="md3-drawer-header",
        children=[
            html.Div(
                style={"minWidth": "0"},
                children=[
                    html.H3(title or "Selection Details", id=f"{prefix}-drawer-title", style={"margin": "0"}),
                    html.Div(
                        style={"display": "flex", "alignItems": "center", "gap": "8px", "flexWrap": "wrap", "marginTop": "6px"},
                        children=[
                            html.Span(
                                id=f"{prefix}-drawer-status-pill",
                                children=[status_pill(status)] if status else [],
                            ),
                            html.Span(
                                str(status_reason or ""),
                                id=f"{prefix}-drawer-reason",
                                className="md3-caption",
                            ),
                        ],
                    ),
                ],
            ),
            html.Div(
                style={"display": "inline-flex", "alignItems": "center", "gap": "4px", "flexShrink": "0"},
                children=[
                    icon_button(
                        {"type": "md3-drawer-pin-btn", "index": prefix},
                        "pin",
                        aria_label="Pin detail drawer",
                        hint_key="drawer.pin",
                        color=ICON_COLOR_HEADING,
                        **{"data-md3-pin-drawer": "true"},
                    ),
                    icon_button(
                        f"{prefix}-drawer-prev-btn",
                        "chevron_left",
                        aria_label="Previous item",
                        hint_key="drawer.prev",
                        color=ICON_COLOR_HEADING,
                    ),
                    icon_button(
                        f"{prefix}-drawer-next-btn",
                        "chevron_right",
                        aria_label="Next item",
                        hint_key="drawer.next",
                        color=ICON_COLOR_HEADING,
                    ),
                    icon_button(
                        f"{prefix}-drawer-close-btn",
                        "close",
                        aria_label="Close detail drawer",
                        hint_key="drawer.close",
                        color=ICON_COLOR_HEADING,
                        **{"data-md3-close": "true"},
                    ),
                ],
            ),
        ],
    )

    summary_children = []  # type: List[Any]
    for lbl, val in summary_metrics or ():
        summary_children.append(
            html.Div(
                className="md3-stat-readout",
                children=[
                    html.Span(str(lbl), className="md3-caption"),
                    html.Strong(str(val)),
                ],
            )
        )

    action_children = [
        html.Button(
            "Restore" if is_excluded else "Exclude",
            id=f"{prefix}-drawer-exclude-btn",
            n_clicks=0,
            type="button",
            className="md3-btn-secondary",
        ),
        html.Button(
            "Resubmit",
            id=f"{prefix}-drawer-resubmit-btn",
            n_clicks=0,
            type="button",
            className="md3-btn-secondary",
        ),
    ]
    action_children.extend(list(extra_actions or ()))
    action_children.append(
        icon_button(
            f"{prefix}-drawer-export-btn",
            "export",
            aria_label="Export selection diagnostics",
            hint_key="drawer.export",
        )
    )
    actions_row = html.Div(
        className="md3-drawer-actions",
        children=action_children,
    )

    tab_specs = list(tabs or [])
    tabs_children = []  # type: List[Any]
    for t in tab_specs:
        tid = str(t.get("id") or t.get("value") or "")
        tlbl = str(t.get("label") or tid)
        tcontent = t.get("content")
        tab_kwargs = {"label": tlbl, "value": tid}
        if tcontent is not None:
            tab_kwargs["children"] = tcontent if isinstance(tcontent, list) else [tcontent]
        tabs_children.append(dcc.Tab(**tab_kwargs))

    default_tab = active_tab or (str(tab_specs[0].get("id") or tab_specs[0].get("value")) if tab_specs else None)
    body_children = [
        html.Div(id=f"{prefix}-drawer-summary", className="md3-drawer-summary", children=summary_children),
        actions_row,
    ]
    if tabs_children:
        body_children.append(
            dcc.Tabs(
                id=f"{prefix}-drawer-tabs",
                className="md3-drawer-tabs",
                value=default_tab,
                children=tabs_children,
            )
        )
    if tab_body is not None or tabs_children:
        body_children.append(
            html.Div(
                id=f"{prefix}-drawer-tab-body",
                style={"marginTop": "12px"},
                children=tab_body if tab_body is not None else [],
            )
        )

    return html.Aside(
        id=f"{prefix}-detail-drawer",
        className="md3-drawer md3-detail-drawer" + (" is-open" if is_open else ""),
        role="dialog",
        **{"aria-label": title or "Selection details"},
        children=[
            splitter(
                f"{prefix}-drawer-splitter",
                "vertical",
                min=360,
                max=960,
                default=520,
                storage_key="drawer_width",
                unit="px",
                css_var="--drawer-width",
                label="Resize detail drawer",
            ),
            header,
            html.Div(className="md3-drawer-body", children=body_children),
        ],
    )


def build_resubmission_dialog(
    prefix: str,
    *,
    is_open: bool = False,
    strategies: Optional[Sequence[Dict[str, str]]] = None,
    selected_strategy: str = "failed",
    execution_mode: str = "slurm",
    legs_options: Optional[Sequence[Dict[str, str]]] = None,
    selected_legs: Optional[Sequence[str]] = None,
    extra_replicates: int = 2,
    md_steps: str = "",
    walltime: str = "",
    output_path: str = "resubmit_selected.sh",
    cli_preview: str = "",
    files_preview: Optional[Union[str, Sequence[str]]] = None,
    selected_summary: str = "",
) -> Any:
    """Build the shared Resubmission modal dialog (§3.5)."""
    mods = get_dash_modules()
    dcc = mods["dcc"]
    html = mods["html"]

    strat_opts = list(
        strategies
        or [
            {"label": "Failed or missing replicates", "value": "failed"},
            {"label": "Extend replicates (append seeds)", "value": "extend_reps"},
            {"label": "Extend MD steps", "value": "extend_md"},
        ]
    )
    leg_opts = list(
        legs_options
        or [
            {"label": "Leg 1", "value": "leg1"},
            {"label": "Leg 2", "value": "leg2"},
        ]
    )
    leg_vals = list(selected_legs if selected_legs is not None else [o["value"] for o in leg_opts])
    if isinstance(files_preview, (list, tuple)):
        files_txt = "\n".join(str(x) for x in files_preview)
    else:
        files_txt = str(files_preview or output_path)

    def _field(label: str, ctrl: Any) -> Any:
        return html.Div(
            className="md3-field",
            children=[html.Div(label, className="md3-field-label"), ctrl],
        )

    grid = html.Div(
        className="md3-form-grid",
        children=[
            _field(
                "Strategy",
                dcc.Dropdown(
                    id=f"{prefix}-resub-strategy",
                    options=strat_opts,
                    value=selected_strategy or strat_opts[0]["value"],
                    clearable=False,
                ),
            ),
            _field(
                "Execution",
                dcc.RadioItems(
                    id=f"{prefix}-resub-execution",
                    className="md3-segmented",
                    options=[
                        {"label": "Slurm", "value": "slurm"},
                        {"label": "Local", "value": "local"},
                    ],
                    value=execution_mode if execution_mode in ("slurm", "local") else "slurm",
                ),
            ),
            _field(
                "Legs or stages",
                dcc.Checklist(
                    id=f"{prefix}-resub-legs",
                    className="md3-inline-options",
                    options=leg_opts,
                    value=leg_vals,
                ),
            ),
            _field(
                "Extra replicates",
                dcc.Input(
                    id=f"{prefix}-resub-extra-reps",
                    type="number",
                    value=extra_replicates,
                    min=0,
                    className="md3-input",
                    style={"width": "100%"},
                ),
            ),
            _field(
                "MD steps or multiplier",
                dcc.Input(
                    id=f"{prefix}-resub-steps",
                    type="text",
                    value=str(md_steps or ""),
                    placeholder="Steps or multiplier",
                    className="md3-input",
                    style={"width": "100%"},
                ),
            ),
            _field(
                "Walltime",
                dcc.Input(
                    id=f"{prefix}-resub-walltime",
                    type="text",
                    value=str(walltime or ""),
                    placeholder="0-12:00:00",
                    className="md3-input",
                    style={"width": "100%"},
                ),
            ),
            html.Div(
                style={"gridColumn": "1 / -1"},
                children=[
                    _field(
                        "Output path",
                        dcc.Input(
                            id=f"{prefix}-resub-outpath",
                            type="text",
                            value=str(output_path or "resubmit_selected.sh"),
                            placeholder="Output script path",
                            className="md3-input",
                            style={"width": "100%"},
                        ),
                    )
                ],
            ),
        ],
    )

    body_children = []  # type: List[Any]
    if selected_summary:
        body_children.append(
            html.Div(selected_summary, id=f"{prefix}-resub-summary", className="md3-caption", style={"marginBottom": "12px"})
        )
    body_children.extend(
        [
            grid,
            html.Div(
                style={"marginTop": "12px"},
                children=[
                    html.Div("Equivalent CLI Command", className="md3-field-label"),
                    html.Pre(
                        cli_preview or "# Select items and strategy to preview CLI command",
                        id=f"{prefix}-resub-cli-preview",
                        className="md3-copy-block",
                    ),
                ],
            ),
            html.Div(
                style={"marginTop": "12px"},
                children=[
                    html.Div("Files to Write", className="md3-field-label"),
                    html.Pre(
                        files_txt,
                        id=f"{prefix}-resub-files-preview",
                        className="md3-log-pre",
                    ),
                ],
            ),
        ]
    )

    return html.Div(
        id=f"{prefix}-resub-modal",
        className="md3-modal-backdrop",
        style={"display": "flex" if is_open else "none"},
        children=[
            html.Div(
                className="md3-modal",
                role="dialog",
                **{"aria-label": "Resubmission plan"},
                children=[
                    html.Div(
                        className="md3-modal-header",
                        children=[
                            html.H3("Resubmit Selected"),
                            icon_button(
                                f"{prefix}-resub-close-btn",
                                "close",
                                aria_label="Close resubmission dialog",
                                hint_key="modal.close",
                                color=ICON_COLOR_HEADING,
                                **{"data-md3-close": "true"},
                            ),
                        ],
                    ),
                    html.Div(className="md3-modal-body", children=body_children),
                    html.Div(
                        className="md3-modal-footer",
                        children=[
                            html.Button(
                                "Cancel",
                                id=f"{prefix}-resub-cancel-btn",
                                n_clicks=0,
                                type="button",
                                className="md3-btn-secondary",
                                **{"data-md3-close": "true"},
                            ),
                            html.Button(
                                "Write resubmit_selected.sh",
                                id=f"{prefix}-resub-write-btn",
                                n_clicks=0,
                                type="button",
                                className="md3-btn",
                            ),
                        ],
                    ),
                ],
            )
        ],
    )


__all__ = [
    "build_correlation_card",
    "build_detail_drawer",
    "build_empty_state",
    "build_nonzero_flag_options",
    "build_resubmission_dialog",
    "build_split_primary_table",
    "build_status_filter_options",
    "build_summary_count_children",
    "build_summary_stat_nodes",
    "build_summary_strip",
]
