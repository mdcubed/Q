"""Task 9 checks: ``qfep`` Plotly template on correlation plots + Edge Deep-Dive drawer layout rules."""

import json
import re

import plotly.io as pio
import pytest

from QligFEP.gui.components.corr_plot import (
    build_correlation_figure,
    build_publication_figure,
    format_kpi_cards,
)
from QligFEP.gui.components.edge_drawer import (
    build_edge_drawer_component,
    build_neq_work_kde_figure,
    build_replicate_strip_figure,
    build_side_by_side_profiles_figure,
    build_status_pill,
    build_window_energy_breakdown_figure,
    leg_replicate_grade,
)
from QligFEP.gui.components.graph_view import QFEP_GRAPH_CONFIG, QFEP_TEMPLATE_NAME

HEX_RE = re.compile(r"#[0-9A-Fa-f]{3,8}\b")


def _edge(eid, src, dst, calc, sem, exp, grade="GOOD", active=True, n_valid=3):
    return {
        "edge_id": eid,
        "from": src,
        "to": dst,
        "ddg_ccc": calc,
        "ddg_ccc_sem": sem,
        "ddg_bar": calc,
        "ddg_bar_sem": sem,
        "ddg_exp": exp,
        "grade": grade,
        "active": active,
        "water_n_valid": n_valid,
        "water_n_expected": 3,
        "protein_n_valid": n_valid,
        "protein_n_expected": 3,
    }


@pytest.fixture()
def payload():
    return {
        "edges": [
            _edge("FEP_ejm_31_ejm_42", "ejm_31", "ejm_42", 0.49, 0.16, -0.24),
            _edge("FEP_ejm_31_ejm_46", "ejm_31", "ejm_46", -1.10, 0.20, -0.90, grade="FAIR", n_valid=2),
            _edge("FEP_ejm_42_ejm_46", "ejm_42", "ejm_46", -1.40, 0.25, -0.70, grade="BAD"),
            _edge("FEP_ejm_46_ejm_48", "ejm_46", "ejm_48", 2.10, 0.30, 1.20),
            _edge("FEP_ejm_48_ejm_50", "ejm_48", "ejm_50", 0.30, 0.10, 0.80, active=False),
        ],
        "nodes": [
            {"node_id": "ejm_31", "dg_exp": -9.4, "dg_ccc": -9.1, "dg_sem": 0.2},
            {"node_id": "ejm_42", "dg_exp": -9.6, "dg_ccc": -8.6, "dg_sem": 0.2},
            {"node_id": "ejm_46", "dg_exp": -10.3, "dg_ccc": -10.2, "dg_sem": 0.3},
            {"node_id": "ejm_48", "dg_exp": -9.1, "dg_ccc": -8.1, "dg_sem": 0.3},
            {"node_id": "ejm_50", "dg_exp": -8.3, "dg_ccc": -7.9, "dg_sem": 0.3, "active": False},
        ],
    }


def _trace(fig, name):
    for tr in fig.data:
        if tr.name == name:
            return tr
    return None


def _main_trace(fig):
    return _trace(fig, "Edges") or _trace(fig, "Molecules")


# --------------------------------------------------------------------------- template


@pytest.mark.parametrize("theme", ["light", "dark"])
def test_qfep_template_is_default_and_plot_area_white(payload, theme):
    assert pio.templates.default == QFEP_TEMPLATE_NAME
    assert QFEP_TEMPLATE_NAME in pio.templates
    fig, _ = build_correlation_figure(payload, kind="ddg", theme=theme)
    assert fig.layout.plot_bgcolor == "#FFFFFF"
    assert "Arial" in fig.layout.font.family
    assert fig.layout.template.layout.xaxis.gridcolor == "#E5E9F0"


# --------------------------------------------------------------------------- correlation plots


@pytest.mark.parametrize("kind", ["ddg", "dg"])
def test_legend_above_and_colourbar_outside_right_never_overlap(payload, kind):
    fig, _ = build_correlation_figure(payload, kind=kind, show_ols=True, theme="light")
    legend = fig.layout.legend
    assert legend.orientation == "h"
    assert legend.yanchor == "bottom" and legend.y >= 1.0
    cbar = _main_trace(fig).marker.colorbar
    assert cbar.x >= 1.0 and cbar.xanchor == "left"
    # Colourbar spans paper y in [y - len/2, y + len/2]; it must stay below the legend's bottom edge.
    top = cbar.y + cbar.len / 2.0
    assert cbar.yanchor == "middle" and top < legend.y
    assert fig.layout.margin.r >= 80 and fig.layout.margin.t >= 80


def test_signed_residual_diverging_colours_and_axis_units(payload):
    fig, _ = build_correlation_figure(payload, kind="ddg", theme="light")
    main = _main_trace(fig)
    assert main.marker.cmid == 0
    assert main.marker.colorbar.title.text == "Residual (kcal/mol)"
    colors = list(main.marker.color)
    assert min(colors) < 0 < max(colors)
    scale = [tuple(c) for c in main.marker.colorscale]
    assert scale[0][1].upper() == "#0167A8" and scale[-1][1].upper() == "#EA6302"
    assert fig.layout.xaxis.title.text == "ΔΔG exp (kcal/mol)"
    assert fig.layout.yaxis.title.text == "ΔΔG calc (kcal/mol)"
    fig_dg, _ = build_correlation_figure(payload, kind="dg")
    assert fig_dg.layout.xaxis.title.text == "ΔG exp (kcal/mol)"
    assert fig_dg.layout.yaxis.title.text == "ΔG calc (kcal/mol)"
    assert "Click point" not in json.loads(fig.to_json()).__repr__()
    assert "Click point" not in (fig.layout.title.text or "")


def test_reference_bands_use_one_neutral_grey(payload):
    fig, _ = build_correlation_figure(payload, kind="ddg")
    band2 = _trace(fig, "±2 kcal/mol")
    band1 = _trace(fig, "±1 kcal/mol")
    ident = _trace(fig, "Identity (y = x)")
    rgb = lambda c: c[c.index("(") + 1:].rsplit(",", 1)[0].replace(" ", "")  # noqa: E731
    assert rgb(band2.fillcolor) == rgb(band1.fillcolor) == rgb(ident.line.color)
    texts = [a.text for a in fig.layout.annotations]
    assert "y = x" in texts and any("±2" in t for t in texts)


def test_rich_hover_text_and_click_customdata(payload):
    fig, _ = build_correlation_figure(payload, kind="ddg")
    main = _main_trace(fig)
    assert "FEP_ejm_31_ejm_42" in list(main.customdata)
    idx = list(main.customdata).index("FEP_ejm_31_ejm_42")
    hover = main.hovertext[idx]
    assert hover == (
        "ejm_31 → ejm_42 · ΔΔG +0.49 ± 0.16 kcal/mol · Exp \u22120.24 · Residual +0.73 · 3/3 replicates · ● Good"
    )
    tiers = " ".join(main.hovertext)
    assert "▲ Fair" in tiers and "✕ Bad" in tiers and "2/3 replicates" in tiers
    fig_dg, _ = build_correlation_figure(payload, kind="dg")
    assert "ejm_31" in list(_main_trace(fig_dg).customdata)
    assert "ΔG \u22129.10 ± 0.20 kcal/mol" in " ".join(_main_trace(fig_dg).hovertext)


def test_selected_edge_ring(payload):
    fig, _ = build_correlation_figure(payload, kind="ddg", selected_edge="FEP_ejm_31_ejm_42")
    sel = _trace(fig, "Selected")
    assert sel is not None
    assert sel.marker.symbol == "circle-open"
    assert sel.marker.size > _main_trace(fig).marker.size
    assert list(sel.customdata) == ["FEP_ejm_31_ejm_42"]
    assert (sel.x[0], sel.y[0]) == (-0.24, 0.49)
    assert fig.data[-1].name == "Selected"
    fig_none, _ = build_correlation_figure(payload, kind="ddg", selected_edge="nope")
    assert _trace(fig_none, "Selected") is None


def test_excluded_and_inactive_points_hollow_grey_without_changing_stats(payload):
    _, kpis_ref = build_correlation_figure(payload, kind="ddg")
    fig, kpis = build_correlation_figure(payload, kind="ddg", excluded_ids=["FEP_ejm_42_ejm_46"])
    assert kpis == kpis_ref
    excl = _trace(fig, "Excluded")
    assert excl is not None
    assert excl.marker.symbol == "circle-open"
    assert excl.marker.color.upper() == "#8C97A9"
    assert set(excl.customdata) == {"FEP_ejm_42_ejm_46", "FEP_ejm_48_ejm_50"}
    assert "FEP_ejm_42_ejm_46" not in list(_main_trace(fig).customdata)
    assert "FEP_ejm_48_ejm_50" not in list(_main_trace(fig).customdata)
    # Inactive points are drawn even without excluded_ids, still never in the KPIs (n = 4 active).
    fig_ref, _ = build_correlation_figure(payload, kind="ddg")
    assert list(_trace(fig_ref, "Excluded").customdata) == ["FEP_ejm_48_ejm_50"]
    assert kpis_ref["n"] == 4
    fig_dg, _ = build_correlation_figure(payload, kind="dg", selected_edge="ejm_50")
    assert list(_trace(fig_dg, "Excluded").customdata) == ["ejm_50"]
    assert list(_trace(fig_dg, "Selected").customdata) == ["ejm_50"]


def test_empty_payload_and_publication_figure_unchanged(payload):
    fig_empty, kpis = build_correlation_figure({"edges": [], "nodes": []}, kind="ddg")
    assert kpis["n"] == 0
    assert fig_empty.layout.xaxis.title.text == "ΔΔG exp (kcal/mol)"
    fig, _ = build_correlation_figure(payload, kind="ddg", theme="dark")
    pub = build_publication_figure(fig)
    assert pub.layout.paper_bgcolor == "#FFFFFF"
    assert pub.layout.plot_bgcolor == "#FFFFFF"
    assert "Arial" in pub.layout.font.family


# --------------------------------------------------------------------------- Dash component walking


def _walk(comp):
    yield comp
    children = getattr(comp, "children", None)
    if children is None:
        return
    if not isinstance(children, (list, tuple)):
        children = [children]
    for ch in children:
        if hasattr(ch, "to_plotly_json"):
            for sub in _walk(ch):
                yield sub


def _props(comp):
    return comp.to_plotly_json().get("props", {})


def _classes(comp):
    return (getattr(comp, "className", None) or "").split()


def _text(comp):
    ch = getattr(comp, "children", None)
    if isinstance(ch, str):
        return ch
    if isinstance(ch, (list, tuple)):
        return "".join(c for c in ch if isinstance(c, str))
    return ""


def test_kpi_cards_classes_only_with_units():
    kpis = {
        "n": 6,
        "RMSE": {"mle": 0.81, "low": 0.5, "high": 1.1},
        "MUE": {"mle": 0.62, "low": 0.4, "high": 0.9},
        "KTAU": {"mle": -0.2, "low": -0.6, "high": 0.4},
        "SPEARMAN": {"mle": None, "low": None, "high": None},
        "R2": {"mle": 0.44, "low": 0.1, "high": 0.8},
    }
    cards = format_kpi_cards(kpis)
    assert len(cards) == 5
    nums = []
    for card in cards:
        assert any("md3-stat-chip" in _classes(n) for n in _walk(card))
        for node in _walk(card):
            assert not HEX_RE.search(json.dumps(_props(node).get("style") or {}))
            assert "style" not in _props(node)
            if "md3-num" in _classes(node):
                nums.append(_text(node))
    joined = json.dumps([c.to_plotly_json() for c in cards], default=str, ensure_ascii=False)
    assert "kcal/mol" in joined
    assert "0.81" in nums and "\u22120.20" in nums


def _edge_bundle(protocol="eq"):
    lam = [1.0, 0.75, 0.5, 0.25, 0.0]
    profiles = {
        "lambda_val": lam,
        "fwd_dG_mean": [0.0, 1.0, 2.0, 2.5, 3.0],
        "rev_dG_mean": [0.0, 1.1, 2.2, 2.6, 3.2],
        "bar_dG_mean": [0.0, 1.05, 2.1, 2.55, 3.1],
        "fwd_dG_std": [0.0, 0.1, 0.1, 0.1, 0.1],
        "rev_dG_std": [0.0, 0.1, 0.1, 0.1, 0.1],
        "window_dG": [0.0, 1.0, 1.0, 0.5, 0.5],
    }
    rep_ok = {"replicate": 1, "status": "SUCCESS", "dGbar": 3.1, "dGos": 3.0, "dGf": 3.0, "dGr": -3.2, "dG": 3.0}
    rep_bad = {"replicate": 2, "status": "CRASHED", "dGbar": None}
    energy = [{"lambda_val": x, "EQel": -10.0 * x, "EQvdW": -2.0, "EQbond": 1.0, "Eqrstr": 0.1} for x in lam]
    leg_w = {"profiles": profiles, "rep_profiles": [], "replicates": [dict(rep_ok)], "energy_terms": energy}
    leg_p = {
        "profiles": profiles,
        "rep_profiles": [],
        "replicates": [dict(rep_ok), rep_bad],
        "energy_terms": energy,
        "neq_works": {"forward": [1.0, 1.2, 0.9, 1.4], "reverse": [-1.1, -1.3, -0.8, -1.2]},
    }
    return {
        "edge_id": "FEP_ejm_31_ejm_42",
        "from": "ejm_31",
        "to": "ejm_42",
        "ddg_exp": -0.24,
        "protocol": protocol,
        "1.water": leg_w,
        "2.protein": leg_p,
    }


def test_drawer_figures_use_template_units_and_outside_legends():
    bundle = _edge_bundle("neq")
    figs = [
        build_side_by_side_profiles_figure(bundle),
        build_window_energy_breakdown_figure(bundle),
        build_replicate_strip_figure(bundle),
        build_neq_work_kde_figure(bundle),
    ]
    for fig in figs:
        assert fig.layout.plot_bgcolor == "#FFFFFF"
        assert fig.layout.template.layout.xaxis.gridcolor == "#E5E9F0"
        assert fig.layout.legend.x >= 1.0 and fig.layout.legend.xanchor == "left"
    assert figs[0].layout.xaxis.title.text == "λ (state 1)"
    assert figs[0].layout.yaxis.title.text == "ΔG (kcal/mol)"
    assert figs[1].layout.xaxis2.title.text == "λ (state 1)"
    assert "kcal/mol" in figs[2].layout.yaxis.title.text
    assert "\u2212" in " ".join(" ".join(tr.hovertext or []) for tr in figs[2].data)


def test_status_pills_and_leg_grades():
    assert leg_replicate_grade({"replicates": []}) == "MISSING"
    assert leg_replicate_grade({"replicates": [{"status": "SUCCESS"}]}) == "GOOD"
    assert leg_replicate_grade({"replicates": [{"status": "SUCCESS"}, {"status": "FAILED"}]}) == "FAIR"
    assert leg_replicate_grade({"replicates": [{"status": "FAILED"}]}) == "BAD"
    for grade, cls, text in (
        ("GOOD", "is-good", "● Good"),
        ("FAIR", "is-fair", "▲ Fair"),
        ("BAD", "is-bad", "✕ Bad"),
        ("MISSING", "is-missing", "○ Missing"),
    ):
        pill = build_status_pill(grade)
        assert _classes(pill) == ["md3-status-pill", cls]
        assert pill.children == text


@pytest.mark.parametrize("protocol", ["eq", "neq"])
def test_drawer_single_card_sections_export_buttons_and_labels(protocol):
    drawer = build_edge_drawer_component(_edge_bundle(protocol), nodes_lookup=None, theme="dark")
    assert drawer.id == "qlig-edge-drawer"
    nodes = list(_walk(drawer))
    cards = [n for n in nodes if "md3-card" in _classes(n)]
    assert cards == [drawer]
    assert sum(1 for n in nodes if "md3-card-section" in _classes(n)) >= 4

    graphs = [n for n in nodes if type(n).__name__ == "Graph"]
    expected = ["qlig-edge-drawer-profiles", "qlig-edge-drawer-energy", "qlig-edge-drawer-strip"]
    if protocol == "neq":
        expected.append("qlig-edge-drawer-neq-kde")
    assert [g.id for g in graphs] == expected
    for g in graphs:
        assert g.config == QFEP_GRAPH_CONFIG

    buttons = [n for n in nodes if type(n).__name__ == "Button"]
    export_ids = [b.id for b in buttons if isinstance(b.id, dict)]
    assert export_ids == [{"type": "md3-export-fig-open", "index": gid} for gid in expected]
    for b in buttons:
        props = _props(b)
        label = _text(b)
        assert props.get("aria-label")
        assert "md3-ghost-btn" in _classes(b)
        assert label == "Export Figure"
        assert "..." not in label and "\u2026" not in label

    for n in nodes:
        props = _props(n)
        assert not HEX_RE.search(json.dumps(props.get("style") or {}))
        for key in ("placeholder", "title"):
            val = props.get(key)
            if isinstance(val, str):
                assert "..." not in val and "\u2026" not in val
        txt = _text(n)
        assert "..." not in txt

    pills = [n for n in nodes if "md3-status-pill" in _classes(n)]
    assert [p.children for p in pills] == ["● Good", "▲ Fair"]
    assert any("md3-num" in _classes(n) and _text(n) == "\u22120.24" for n in nodes)


def test_drawer_empty_state_single_card():
    drawer = build_edge_drawer_component(None)
    assert drawer.id == "qlig-edge-drawer"
    assert [n for n in _walk(drawer) if "md3-card" in _classes(n)] == [drawer]


def test_phase6_all_workflow_figures_use_qfep_white_bg_and_clean_subplots():
    from QligFEP.gui.components.edge_drawer import (
        build_neq_work_pair_figure,
        build_qlig_windows_tab,
    )
    from QligFEP.gui.services import qabfe_service as qabfe_svc
    from QligFEP.gui.services import qresfep_service as qres_svc

    bundle = _edge_bundle("neq")
    win_fig = build_window_energy_breakdown_figure(bundle, show_title=False)
    # Row 1 x-axis must have no title so it cannot collide with Row 2 subplot title
    assert not (win_fig.layout.xaxis.title.text or "")
    assert win_fig.layout.xaxis2.title.text == "λ (state 1)"
    assert win_fig.layout.plot_bgcolor == "#FFFFFF"
    assert win_fig.layout.paper_bgcolor == "#FFFFFF"
    neq_pair = build_neq_work_pair_figure(bundle)
    assert neq_pair.layout.legend.orientation == "h"
    assert neq_pair.layout.legend.y >= 1.10

    tab_children = build_qlig_windows_tab(_edge_bundle("eq"))
    win_graph = next(n for n in _walk(tab_children[1]) if type(n).__name__ == "Graph")
    assert win_graph.id == "qlig-drawer-energy-graph"
    assert win_graph.config == QFEP_GRAPH_CONFIG

    # QresFEP 4-panel & bar & scatter
    mut_rec = {
        "mutation": "LEU39ALA",
        "panels": {
            "protein": {"FEP1": {"summary": {"progress": [0.0, 0.5, 1.0], "fwd_dG_mean": [0.0, 1.0, 2.0], "rev_dG_mean": [0.0, 1.1, 2.1], "bar_dG_mean": [0.0, 1.05, 2.05]}, "replicates": {}}},
            "tripeptide": {"FEP1": {"summary": {"progress": [0.0, 0.5, 1.0], "fwd_dG_mean": [0.0, 0.5, 1.0], "rev_dG_mean": [0.0, 0.5, 1.0], "bar_dG_mean": [0.0, 0.5, 1.0]}, "replicates": {}}},
        },
    }
    qres_conv = qres_svc.build_stage_convergence_figure(mut_rec, show_title=False)
    assert qres_conv.layout.template.layout.plot_bgcolor == "#FFFFFF"
    assert qres_conv.layout.plot_bgcolor == "#FFFFFF"
    assert qres_conv.layout.legend.orientation == "h"
    assert qres_conv.layout.legend.y >= 1.08

    # Q-ABFE convergence & Boresch & waterfall
    run_stub = {
        "mode": "abfe",
        "protocol": "eq",
        "dg_total_kcal": -7.32,
        "sem_kcal": 0.38,
        "status": "complete",
        "stages": {
            "water/1.elec": {
                "replicates": [
                    {"windows": [0.0, 0.5, 1.0], "f_k_kcal": [0.0, 1.0, 2.0]},
                    {"windows": [0.0, 0.5, 1.0], "f_k_kcal": [0.0, 1.2, 2.1]},
                ]
            }
        },
        "legs": {},
    }
    wf_fig = qabfe_svc.build_cycle_waterfall_figure(run_stub, show_title=False)
    assert wf_fig.layout.plot_bgcolor == "#FFFFFF"
    assert "\u22127.32" in wf_fig.data[0].text[-1]
    qabfe_conv = qabfe_svc.build_stage_convergence_figure(run_stub, stage_key="water/1.elec", show_title=False)
    assert qabfe_conv.layout.legend.orientation == "h"
    assert qabfe_conv.layout.legend.y >= 1.12
    boresch_fig = qabfe_svc.build_boresch_diagnostics_figure(
        {
            "logs": [
                {
                    "step": [0, 1, 2],
                    "r": [5.0, 5.1, 5.0],
                    "thA_deg": [90.0, 92.0, 88.0],
                    "thB_deg": [85.0, 87.0, 86.0],
                    "phA_deg": [10.0, 12.0, 11.0],
                    "phB_deg": [-20.0, -18.0, -19.0],
                    "phC_deg": [45.0, 44.0, 46.0],
                    "summary": {"collinear_risk": False},
                }
            ]
        },
        show_title=False,
    )
    assert boresch_fig.layout.plot_bgcolor == "#FFFFFF"
    assert boresch_fig.layout.legend.orientation == "h"


def test_phase6_export_figure_svg_pdf_png_width_dpi_and_app_hooks(tmp_path, monkeypatch):
    import struct
    import dash
    from QligFEP.gui.app import create_app
    from QligFEP.gui.components.home_views import export_figure_file

    fig, _ = build_correlation_figure(
        {
            "edges": [_edge("FEP_a_b", "a", "b", 0.5, 0.1, -0.2), _edge("FEP_b_c", "b", "c", -0.8, 0.2, -0.6)],
            "nodes": [],
        },
        kind="ddg",
        show_title=False,
    )
    spec = fig.to_plotly_json()
    svg_p = export_figure_file(spec, fmt="svg", width_mm=85, out_path=tmp_path / "fig.svg")
    pdf_p = export_figure_file(spec, fmt="pdf", width_mm=114, out_path=tmp_path / "fig.pdf")
    png_300 = export_figure_file(spec, fmt="png", width_mm=85, dpi=300, out_path=tmp_path / "fig300.png")
    png_600 = export_figure_file(spec, fmt="png", width_mm=85, dpi=600, out_path=tmp_path / "fig600.png")

    assert svg_p.read_bytes().startswith(b"<svg") and len(svg_p.read_bytes()) > 500
    assert pdf_p.read_bytes().startswith(b"%PDF-") and len(pdf_p.read_bytes()) > 500
    b300 = png_300.read_bytes()
    b600 = png_600.read_bytes()
    assert b300.startswith(b"\x89PNG") and b600.startswith(b"\x89PNG")
    w300, _ = struct.unpack(">II", b300[16:24])
    w600, _ = struct.unpack(">II", b600[16:24])
    assert abs(w300 - round(85.0 / 25.4 * 300)) <= 4
    assert abs(w600 - round(85.0 / 25.4 * 600)) <= 6

    fake_ctx = type("Ctx", (), {"triggered": []})()
    monkeypatch.setattr(dash, "callback_context", fake_ctx)
    app = create_app(project_dir=tmp_path)
    cb_inputs = set()
    for meta in app.callback_map.values():
        for inp in meta.get("inputs", []):
            cb_inputs.add(str(inp.get("id")))
    for prefix in ("qlig", "qresfep", "qabfe"):
        assert f"{prefix}-strip-export-report-btn" in cb_inputs
        assert f"{prefix}-add-exp-csv-btn" in cb_inputs
        assert f"{prefix}-strip-export-fig-btn" in cb_inputs
        assert f"{prefix}-drawer-export-btn" in cb_inputs

    # Verify _EXPORT_TARGETS includes drawer & primary graph IDs and hook triggers open modal
    exp_key = next(k for k in app.callback_map if "md3-export-fig-target.options" in k)
    exp_cb = app.callback_map[exp_key]["callback"].__wrapped__
    fake_ctx.triggered = [{"prop_id": '{"index":"qlig","type":"md3-hook-export-fig"}.data', "value": 1}]
    state_qlig, style_qlig, opts_qlig, val_qlig = exp_cb(
        [], [1, 0, 0], [0, 0, 0], 0, {"open": False}, "qligfep", {"workflow": "qligfep"}
    )
    assert state_qlig["open"] is True and style_qlig["display"] == "flex"
    assert val_qlig == "qlig-corr-ddg-plot"
    assert any(o["value"] == "qlig-drawer-energy-graph" for o in opts_qlig)

    fake_ctx.triggered = [{"prop_id": '{"index":"qlig-drawer-energy-graph","type":"md3-export-fig-open"}.n_clicks', "value": 1}]
    state_win, style_win, _, val_win = exp_cb(
        [1], [0, 0, 0], [0, 0, 0], 0, {"open": False}, "qligfep", {"workflow": "qligfep"}
    )
    assert state_win["open"] is True and style_win["display"] == "flex"
    assert val_win == "qlig-drawer-energy-graph"

    fake_ctx.triggered = [{"prop_id": '{"index":"qresfep","type":"md3-hook-export-fig"}.data', "value": 1}]
    _, _, opts_qres, val_qres = exp_cb([], [0, 1, 0], [0, 0, 0], 0, None, "qresfep", {"workflow": "qresfep"})
    assert val_qres == "qresfep-ddg-bar-graph"
    assert {o["value"] for o in opts_qres} >= {"qresfep-ddg-bar-graph", "qresfep-exp-scatter-graph", "qresfep-stage-conv-graph"}

    fake_ctx.triggered = [{"prop_id": '{"index":"qabfe","type":"md3-hook-drawer-fig"}.data', "value": 1}]
    _, _, opts_qabfe, val_qabfe = exp_cb([], [0, 0, 0], [0, 0, 1], 0, None, "qabfe", {"workflow": "qabfe_batch"})
    assert val_qabfe == "md3-qabfe-waterfall-graph"
    assert {o["value"] for o in opts_qabfe} >= {
        "md3-qabfe-batch-bar-graph",
        "md3-qabfe-batch-corr-graph",
        "md3-qabfe-waterfall-graph",
        "md3-qabfe-overlap-graph",
        "md3-qabfe-convergence-graph",
        "md3-qabfe-boresch-graph",
    }
