"""Unit tests for the shared method-agnostic v3 Results template (results_layout.py)."""

from pathlib import Path

from QligFEP.gui.components import results_layout as rl


def _walk(node):
    if node is None or isinstance(node, (str, int, float, bool)):
        return
    yield node
    children = getattr(node, "children", None)
    if isinstance(children, (list, tuple)):
        for ch in children:
            for sub in _walk(ch):
                yield sub
    elif children is not None:
        for sub in _walk(children):
            yield sub


def _find_id(root, comp_id):
    for comp in _walk(root):
        if getattr(comp, "id", None) == comp_id:
            return comp
    return None


def test_results_layout_contains_no_method_specific_logic():
    import ast

    raw = Path(rl.__file__).read_text(encoding="utf-8")
    tree = ast.parse(raw)
    # Exclude module-level docstring only, verify zero method-specific terms in code/literals
    first_stmt = tree.body[0] if tree.body else None
    code_start = first_stmt.end_lineno if isinstance(first_stmt, ast.Expr) and isinstance(first_stmt.value, ast.Constant) else 0
    body_src = "\n".join(raw.splitlines()[code_start:]).lower()
    for term in ("qligfep", "qresfep", "qabfe", "q-abfe", "tripeptide", "boresch", "lomap"):
        assert term not in body_src, f"Method-specific term {term!r} leaked into results_layout.py"
    assert "from __future__ import annotations" not in raw


def test_build_summary_strip_stats_counts_and_conditional_exclusions():
    from QligFEP.gui import get_dash_modules

    html = get_dash_modules()["html"]
    strip_none = rl.build_summary_strip(
        "demo",
        estimators=[{"label": "EST-A", "value": "a"}, {"label": "EST-B", "value": "b"}],
        selected_estimator="a",
        item_label="items",
        counts={"total": 7, "bad": 2, "fair": 5, "good": 0},
        stats=[
            {"label": "RMSE", "value": "1.19", "tooltip": "95% CI [0.82, 1.48] · N = 7"},
            {"label": "MUE", "value": "1.08", "tooltip": "95% CI [0.66, 1.47] · N = 7"},
        ],
        excluded_count=0,
        extra_controls=[html.Span("Extra", id="demo-extra")],
        extra_actions=[{"id": "demo-recompute-btn", "label": "Recompute estimators"}],
    )
    assert _find_id(strip_none, "demo-summary-strip") is not None
    assert _find_id(strip_none, "demo-estimator-select") is not None
    assert _find_id(strip_none, "demo-extra") is not None
    assert _find_id(strip_none, "demo-recompute-btn") is not None
    counts_node = _find_id(strip_none, "demo-strip-counts")
    assert "\u2715 2" in repr(counts_node) and "\u25b2 5" in repr(counts_node)
    assert "\u25cf 0" not in repr(counts_node)
    excl_hidden = _find_id(strip_none, "demo-exclusions-segment")
    assert excl_hidden is not None and excl_hidden.style["display"] == "none"

    strip_no_exp = rl.build_summary_strip(
        "demo",
        item_label="targets",
        counts={"total": 3, "bad": 0, "fair": 3, "good": 0},
        stats=[{"label": "RMSE", "value": "\u2014"}, {"label": "MUE", "value": "\u2014"}],
        has_experimental=False,
    )
    assert "\u2715 0" not in repr(_find_id(strip_no_exp, "demo-strip-counts"))
    assert "\u25cf 0" not in repr(_find_id(strip_no_exp, "demo-strip-counts"))
    stats_box = _find_id(strip_no_exp, "demo-strip-stats")
    assert "No experimental data" in repr(stats_box)
    assert "\u2014" not in repr(stats_box)

    strip_excl = rl.build_summary_strip(
        "demo",
        excluded_count=2,
        counts={"total": 7, "bad": 1, "fair": 4, "good": 2},
    )
    excl_vis = _find_id(strip_excl, "demo-exclusions-segment")
    assert excl_vis.style["display"] == "inline-flex"
    assert "2 excluded from statistics" in repr(excl_vis)
    assert _find_id(strip_excl, "demo-show-excluded-btn") is not None
    assert _find_id(strip_excl, "demo-restore-all-btn") is not None


def test_build_split_primary_table_hides_zero_chips_zero_flags_and_shows_bulk_bar():
    from QligFEP.gui import get_dash_modules

    html = get_dash_modules()["html"]
    split_idle = rl.build_split_primary_table(
        "m",
        primary_title="Primary Visual",
        primary_content=html.Div("Graph"),
        table_title="Collection",
        table_content=html.Div("Table"),
        status_counts={"all": 7, "bad": 2, "fair": 5, "good": 0},
        flag_options=[
            {"label": "High hysteresis", "value": "high_hyst", "count": 4},
            {"label": "Failed replicates", "value": "failed_reps", "count": 0},
        ],
        label_options=[{"label": "Calc", "value": "calc"}],
        cycle_items=[html.Button("Cycle 1", id="c1")],
        layout_options=[{"label": "CoSE", "value": "cose"}, {"label": "Circle", "value": "circle"}],
        selected_count=0,
    )
    status_radio = _find_id(split_idle, "m-status-filter")
    assert [o["value"] for o in status_radio.options] == ["all", "bad", "fair"]
    flags_dd = _find_id(split_idle, "m-flags-filter")
    assert [o["value"] for o in flags_dd.options] == ["high_hyst"]
    assert _find_id(split_idle, "m-bulk-bar").style["display"] == "none"

    # Icon buttons all carry aria-label & hint aria-describedby (no native title=)
    for comp in _walk(split_idle):
        if type(comp).__name__ == "Button" and "md3-icon-btn" in str(getattr(comp, "className", "")):
            assert getattr(comp, "aria-label", None)
            assert not getattr(comp, "title", None)
            assert getattr(comp, "aria-describedby", None)

    # Zero nonzero flags -> Flags dropdown omitted; selected_count > 0 -> Bulk bar visible
    split_sel = rl.build_split_primary_table(
        "m",
        primary_title="Primary Visual",
        primary_content=html.Div("Graph"),
        table_title="Collection",
        table_content=html.Div("Table"),
        status_counts={"all": 3, "bad": 0, "fair": 0, "good": 3},
        flag_options=[{"label": "Failed", "value": "failed", "count": 0}],
        selected_count=2,
    )
    assert _find_id(split_sel, "m-flags-filter") is None
    assert _find_id(split_sel, "m-bulk-bar").style["display"] == "flex"
    assert "2 selected" in repr(_find_id(split_sel, "m-bulk-count"))


def test_build_correlation_card_and_empty_state():
    from QligFEP.gui import get_dash_modules

    html = get_dash_modules()["html"]
    card_with_data = rl.build_correlation_card(
        "c",
        has_experimental=True,
        show_mode_toggle=True,
        corr_mode="ddg",
        show_ols=True,
        show_quadrants=True,
        plots=[html.Div("Plot 1"), html.Div("Plot 2")],
    )
    assert _find_id(card_with_data, "c-corr-mode") is not None
    opts = _find_id(card_with_data, "c-corr-options")
    assert [o["label"] for o in opts.options] == ["OLS fit", "Classification quadrants"]
    assert _find_id(card_with_data, "c-corr-plots") is not None

    card_empty = rl.build_correlation_card(
        "c",
        has_experimental=False,
        empty_message="No experimental data",
        empty_action_label="Add CSV",
        empty_action_id="c-add-csv-btn",
    )
    assert _find_id(card_empty, "c-corr-plots") is None
    empty_box = _find_id(card_empty, "c-corr-empty")
    assert empty_box is not None and "No experimental data" in repr(empty_box)
    assert _find_id(card_empty, "c-add-csv-btn") is not None


def test_build_detail_drawer_and_resubmission_dialog():
    from QligFEP.gui import get_dash_modules

    html = get_dash_modules()["html"]
    drawer = rl.build_detail_drawer(
        "d",
        title="item_A -> item_B",
        is_open=True,
        status="bad",
        status_reason="hysteresis 2.29 kcal/mol (limit 1.00)",
        summary_metrics=[("Calc", "+1.43 \u00b1 0.47"), ("Exp", "\u22120.02")],
        tabs=[
            {"id": "conv", "label": "Convergence"},
            {"id": "win", "label": "Windows"},
            {"id": "struct", "label": "Structure"},
        ],
        tab_body=[html.Div("Active tab plot")],
    )
    aside = _find_id(drawer, "d-detail-drawer")
    assert "is-open" in aside.className
    assert "hysteresis 2.29 kcal/mol" in repr(_find_id(aside, "d-drawer-reason"))
    assert _find_id(aside, "d-drawer-prev-btn") is not None
    assert _find_id(aside, "d-drawer-next-btn") is not None
    assert getattr(_find_id(aside, "d-drawer-close-btn"), "data-md3-close", None) == "true"
    assert _find_id(aside, "d-drawer-tabs") is not None

    dialog = rl.build_resubmission_dialog(
        "r",
        is_open=True,
        cli_preview="qfep_resubmit --strategy failed",
        files_preview=["resubmit_selected.sh"],
    )
    assert _find_id(dialog, "r-resub-modal").style["display"] == "flex"
    for suffix in (
        "strategy",
        "execution",
        "legs",
        "extra-reps",
        "steps",
        "walltime",
        "outpath",
        "cli-preview",
        "files-preview",
        "cancel-btn",
        "write-btn",
    ):
        assert _find_id(dialog, f"r-resub-{suffix}") is not None
    assert "Write resubmit_selected.sh" in repr(_find_id(dialog, "r-resub-write-btn"))
