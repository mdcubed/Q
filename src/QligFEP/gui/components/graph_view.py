"""Interactive perturbation network map (Cytoscape + Plotly fallback) with MD³ styles."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

if TYPE_CHECKING:
    import plotly.graph_objects as go

try:
    from QligFEP.analysis_qc import CONVERGENCE_STYLES
except (ImportError, SyntaxError):
    CONVERGENCE_STYLES = {
        "GOOD": {"color": "#028E99", "line_style": "solid", "line_width": 2.5, "symbol": "✓", "badge": "✓ Good"},
        "FAIR": {"color": "#EA6302", "line_style": "dashed", "line_width": 2.5, "symbol": "▲", "badge": "▲ Fair"},
        "BAD": {"color": "#C13536", "line_style": "dotted", "line_width": 3.5, "symbol": "✕", "badge": "✕ Bad"},
        "FAILED": {"color": "#C13536", "line_style": "dotted", "line_width": 3.5, "symbol": "✕", "badge": "✕ Failed"},
        "MISSING": {"color": "#8C97A9", "line_style": "thin-dashed", "line_width": 1.5, "symbol": "○", "badge": "○ Missing"},
    }

from .. import get_dash_modules

try:
    import dash_cytoscape as cyto
except ImportError:
    cyto = None

PUBLICATION_PALETTE = [
    "#202B3E",
    "#0167A8",
    "#028E99",
    "#C13536",
    "#EA6302",
    "#9D4489",
    "#8F9816",
    "#8C97A9",
]

# Okabe-Ito (colour-blind safe) for series beyond the eight MD³ publication colours.
OKABE_ITO_PALETTE = [
    "#E69F00",
    "#56B4E9",
    "#009E73",
    "#F0E442",
    "#0072B2",
    "#D55E00",
    "#CC79A7",
    "#000000",
]

QFEP_TEMPLATE_NAME = "qfep"
QFEP_GRID_COLOR = "#E5E9F0"
QFEP_AXIS_COLOR = "#4D5B78"
QFEP_FONT_FAMILY = "Arial, sans-serif"
# Signed residuals: blue-white-orange diverging (never red against green).
QFEP_DIVERGING_SCALE = [[0.0, "#0167A8"], [0.5, "#FFFFFF"], [1.0, "#EA6302"]]
QFEP_SEQUENTIAL_SCALE = "Cividis"
# Plotly modebar: hover-only with download, zoom and reset.
QFEP_GRAPH_CONFIG = {
    "displayModeBar": "hover",
    "displaylogo": False,
    "modeBarButtonsToRemove": ["select2d", "lasso2d", "autoScale2d", "toggleSpikelines", "hoverClosestCartesian", "hoverCompareCartesian", "sendDataToCloud"],
}


def build_qfep_template() -> "go.layout.Template":
    """The single ``qfep`` Plotly template: MD³ palette, Arial 12 px, #E5E9F0 grid, #4D5B78 axes, white plot."""
    import plotly.graph_objects as go

    axis = {
        "gridcolor": QFEP_GRID_COLOR,
        "zerolinecolor": QFEP_GRID_COLOR,
        "linecolor": QFEP_AXIS_COLOR,
        "tickcolor": QFEP_AXIS_COLOR,
        "showline": True,
        "ticks": "outside",
        "tickfont": {"family": QFEP_FONT_FAMILY, "size": 12, "color": QFEP_AXIS_COLOR},
        "title": {"font": {"family": QFEP_FONT_FAMILY, "size": 12, "color": QFEP_AXIS_COLOR}},
        "automargin": True,
    }
    return go.layout.Template(
        layout={
            "colorway": list(PUBLICATION_PALETTE),
            "font": {"family": QFEP_FONT_FAMILY, "size": 12, "color": QFEP_AXIS_COLOR},
            "paper_bgcolor": "#FFFFFF",
            "plot_bgcolor": "#FFFFFF",
            "xaxis": dict(axis),
            "yaxis": dict(axis),
            "legend": {
                "orientation": "h",
                "yanchor": "bottom",
                "y": 1.02,
                "xanchor": "left",
                "x": 0.0,
                "bgcolor": "rgba(255,255,255,0)",
                "font": {"family": QFEP_FONT_FAMILY, "size": 12},
            },
            "colorscale": {"sequential": QFEP_SEQUENTIAL_SCALE, "diverging": QFEP_DIVERGING_SCALE},
            "hoverlabel": {
                "bgcolor": "#0B1A33",
                "bordercolor": "#0B1A33",
                "font": {"family": QFEP_FONT_FAMILY, "size": 12, "color": "#FFFFFF"},
            },
            "title": {"font": {"family": QFEP_FONT_FAMILY, "size": 14}},
            "margin": {"l": 56, "r": 24, "t": 56, "b": 48},
        }
    )


def register_qfep_template(set_default: bool = True) -> str:
    """Register ``plotly.io.templates["qfep"]`` (idempotent) and optionally make it the default."""
    import plotly.io as pio

    pio.templates[QFEP_TEMPLATE_NAME] = build_qfep_template()
    if set_default:
        pio.templates.default = QFEP_TEMPLATE_NAME
    return QFEP_TEMPLATE_NAME


try:
    register_qfep_template(set_default=True)
except ImportError:
    pass


def format_signed_kcal(value: Optional[float], decimals: int = 2) -> str:
    """Format a free-energy number with proper Unicode minus ``−``."""
    if value is None or not math.isfinite(float(value)):
        return "—"
    v = float(value)
    fmt = "{0:." + str(decimals) + "f}"
    if v < 0:
        return "\u2212" + fmt.format(abs(v))
    if v > 0:
        return "+" + fmt.format(v)
    return fmt.format(0.0)


def get_md3_plot_tokens(theme: str = "light") -> Dict[str, str]:
    """Return MD³ Light/Dark figure styling tokens (figure paper = ``--content``, plot area always white)."""
    if theme == "dark":
        return {
            "paper_bg": "#112A52",
            "plot_bg": "#FFFFFF",
            "text": "#F3EEDF",
            "body": "#B9C4D8",
            "caption": "#9FB4DC",
            "grid": QFEP_GRID_COLOR,
            "axis": "#9FB4DC",
            "accent": "#D4AF5A",
            "primary": "#0167A8",
            "secondary": "#202B3E",
            "in_plot_text": QFEP_AXIS_COLOR,
        }
    return {
        "paper_bg": "#FFFFFF",
        "plot_bg": "#FFFFFF",
        "text": "#0B1A33",
        "body": "#33415C",
        "caption": "#4D5B78",
        "grid": QFEP_GRID_COLOR,
        "axis": QFEP_AXIS_COLOR,
        "accent": "#2A5A99",
        "primary": "#0167A8",
        "secondary": "#202B3E",
        "in_plot_text": QFEP_AXIS_COLOR,
    }


def apply_md3_figure_theme(fig: go.Figure, theme: str = "light") -> go.Figure:
    """Apply the ``qfep`` template + theme paper (``--content``); the plot area stays white in both themes."""
    tok = get_md3_plot_tokens(theme)
    axis = {
        "gridcolor": tok["grid"],
        "linecolor": tok["axis"],
        "tickcolor": tok["axis"],
        "zerolinecolor": tok["grid"],
        "tickfont": {"family": QFEP_FONT_FAMILY, "color": tok["caption"], "size": 12},
        "title_font": {"family": QFEP_FONT_FAMILY, "color": tok["caption"], "size": 12},
    }
    fig.update_layout(
        template=QFEP_TEMPLATE_NAME,
        paper_bgcolor=tok["paper_bg"],
        plot_bgcolor=tok["plot_bg"],
        font={"family": QFEP_FONT_FAMILY, "color": tok["body"], "size": 12},
        xaxis=dict(axis),
        yaxis=dict(axis),
        legend={"bgcolor": "rgba(0,0,0,0)", "font": {"family": QFEP_FONT_FAMILY, "color": tok["body"], "size": 12}},
        margin={"l": 56, "r": 24, "t": 56, "b": 48},
    )
    return fig


_ESTIMATOR_KEYS = {
    "CCC-BAR": ("ddg_ccc", "ddg_ccc_sem"),
    "BAR": ("ddg_bar", "ddg_bar_sem"),
    "OS": ("ddg_os", "ddg_bar_sem"),
    "Zwanzig": ("ddg_zwanzig", "ddg_bar_sem"),
    "NEQ-BAR": ("ddg_neq", "ddg_bar_sem"),
}


def _estimator_ddg_sem(edge: Dict[str, Any], estimator: str = "CCC-BAR") -> Tuple[Optional[float], Optional[float]]:
    val_key, sem_key = _ESTIMATOR_KEYS.get(estimator, ("ddg_ccc", "ddg_ccc_sem"))
    val = edge.get(val_key)
    if val is None and estimator == "NEQ-BAR":
        val = edge.get("ddg_bar")
    sem = edge.get(sem_key)
    return val, sem


def _format_edge_label(edge: Dict[str, Any], label_mode: str, estimator: str = "CCC-BAR") -> str:
    """Build edge label matching user-selected toggle mode and active estimator."""
    mode = (label_mode or "calc").lower()
    if mode == "calc":
        val, sem = _estimator_ddg_sem(edge, estimator)
        txt = format_signed_kcal(val)
        return "{0} ± {1:.2f}".format(txt, sem) if sem is not None else txt
    if mode == "ccc":
        val, sem = edge.get("ddg_ccc"), edge.get("ddg_ccc_sem")
        txt = format_signed_kcal(val)
        return "{0} ± {1:.2f}".format(txt, sem) if sem is not None else txt
    if mode == "exp":
        return "Exp: " + format_signed_kcal(edge.get("ddg_exp"))
    if mode == "error":
        val, _ = _estimator_ddg_sem(edge, estimator)
        exp_val = edge.get("ddg_exp")
        if val is None or exp_val is None or not (math.isfinite(float(val)) and math.isfinite(float(exp_val))):
            return "Err: \u2014"
        return "Err: " + format_signed_kcal(float(val) - float(exp_val))
    if mode == "hysteresis":
        h = edge.get("max_hysteresis")
        return "Hyst: {0:.2f}".format(h) if h is not None else "Hyst: \u2014"
    if mode == "reps":
        return "W {0}/{1} \u00b7 P {2}/{3}".format(
            edge.get("water_n_valid", 0),
            edge.get("water_n_expected", 0),
            edge.get("protein_n_valid", 0),
            edge.get("protein_n_expected", 0),
        )
    if mode == "summary":
        bar_txt = format_signed_kcal(edge.get("ddg_bar"))
        return "{0} {1} (W {2}/{3} P {4}/{5})".format(
            edge.get("symbol", ""),
            bar_txt,
            edge.get("water_n_valid", 0),
            edge.get("water_n_expected", 0),
            edge.get("protein_n_valid", 0),
            edge.get("protein_n_expected", 0),
        ).strip()

    # Default: "bar"
    val, sem = edge.get("ddg_bar"), edge.get("ddg_bar_sem")
    txt = format_signed_kcal(val)
    return "{0} ± {1:.2f}".format(txt, sem) if sem is not None else txt


def _node_identifier(node: Dict[str, Any]) -> str:
    return str(node.get("node_id") or node.get("id") or node.get("name"))


def _edge_identifier(edge: Dict[str, Any]) -> str:
    if edge.get("edge_id"):
        return str(edge["edge_id"])
    return "FEP_{0}_{1}".format(edge.get("from"), edge.get("to"))


SIMILARITY_EDGE_STYLES = {
    "GOOD": {"color": "#028E99", "line_style": "solid", "line_width": 3.0},
    "FAIR": {"color": "#EA6302", "line_style": "dashed", "line_width": 2.5},
    "BAD": {"color": "#C13536", "line_style": "dotted", "line_width": 3.5},
    "UNSCORED": {"color": "#8C97A9", "line_style": "dashed", "line_width": 1.5},
}

INTERMEDIATE_TAG = "[INT]"


def format_similarity_label(edge: Dict[str, Any]) -> str:
    """Setup-mode edge label, e.g. ``"0.82 (14 MCS)"`` (``"—"`` when unscored)."""
    sim = edge.get("similarity")
    if sim is None:
        return "\u2014"
    mcs = edge.get("mcs_atoms")
    label = "{0:.2f}".format(float(sim))
    if mcs is not None:
        label += " ({0} MCS)".format(int(mcs))
    if edge.get("same_charge") is False:
        label += " \u0394q"
    return label


def build_cytoscape_elements(
    project_payload: Dict[str, Any],
    *,
    label_mode: str = "bar",
    estimator: str = "CCC-BAR",
    highlighted_cycle: Optional[Sequence[str]] = None,
    excluded_edges: Optional[Iterable[str]] = None,
    excluded_nodes: Optional[Iterable[str]] = None,
    mode: str = "analyze",
    node_positions: Optional[Mapping[str, Any]] = None,
) -> List[Dict[str, Any]]:
    """Convert QligFEP nodes & edges into ``dash-cytoscape`` JSON elements.

    ``mode="analyze"`` shows crisp node IDs (with ΔG/Exp in ``tooltip``) and colors edges by
    convergence grade.  ``mode="setup"`` labels edges ``"0.82 (14 MCS)"``, colors them by
    similarity grade and tags virtual intermediates with ``[INT]`` + a dashed border.
    ``mode="extend"`` dims locked completed/partial edges in solid slate and highlights
    new/missing edges in dashed accent teal.
    """
    is_extend = str(mode or "analyze").lower() == "extend"
    setup = str(mode or "analyze").lower() in ("setup", "extend")
    excl_e = set(excluded_edges or ())
    excl_n = set(excluded_nodes or ())
    cycle_nodes = set(highlighted_cycle[:-1] if highlighted_cycle else ())
    cycle_pairs = set()
    if highlighted_cycle and len(highlighted_cycle) >= 2:
        for a, b in zip(highlighted_cycle[:-1], highlighted_cycle[1:]):
            cycle_pairs.add((str(a), str(b)))
            cycle_pairs.add((str(b), str(a)))

    elements = []  # type: List[Dict[str, Any]]
    nodes = project_payload.get("nodes", [])
    n_count = max(1, len(nodes))
    radius = 180.0 if n_count <= 8 else 22.0 * n_count

    for idx, node in enumerate(nodes):
        nid = _node_identifier(node)
        is_active = bool(node.get("active", True)) and nid not in excl_n
        is_int = bool(node.get("is_intermediate"))
        dg_ccc = node.get("dg_ccc")
        dg_exp = node.get("dg_exp")
        display_id = "{0} {1}".format(INTERMEDIATE_TAG, nid) if is_int else nid
        tip_parts = [display_id]
        if dg_ccc is not None and math.isfinite(float(dg_ccc)):
            sem = node.get("dg_sem")
            sem_txt = " \u00b1 {0:.2f}".format(sem) if sem is not None else ""
            tip_parts.append("\u0394G {0}{1}".format(format_signed_kcal(dg_ccc), sem_txt))
        if dg_exp is not None and math.isfinite(float(dg_exp)):
            tip_parts.append("Exp {0}".format(format_signed_kcal(dg_exp)))
        if setup:
            label_lines = list(tip_parts)
            if node.get("formal_charge"):
                label_lines.append("q = {0:+d}".format(int(node["formal_charge"])))
            node_label = "\n".join(label_lines)
        else:
            node_label = display_id

        classes = []
        if not is_active:
            classes.append("excluded")
        if node.get("depiction_uri"):
            classes.append("has-image")
        if nid in cycle_nodes:
            classes.append("cycle-highlight")
        if is_int:
            classes.append("intermediate")

        angle = 2.0 * math.pi * float(idx) / float(n_count)
        pos_override = (node_positions or {}).get(nid) if isinstance(node_positions, Mapping) else None
        if isinstance(pos_override, Mapping) and pos_override.get("x") is not None and pos_override.get("y") is not None:
            px, py = float(pos_override["x"]), float(pos_override["y"])
        elif node.get("x") is not None and node.get("y") is not None:
            px, py = float(node["x"]), float(node["y"])
        else:
            px, py = radius * math.cos(angle), radius * math.sin(angle)
        elements.append(
            {
                "data": {
                    "id": nid,
                    "label": node_label,
                    "tooltip": " \u00b7 ".join(tip_parts),
                    "dg_ccc": dg_ccc,
                    "dg_sem": node.get("dg_sem"),
                    "dg_exp": dg_exp,
                    "depiction_uri": node.get("depiction_uri") or "",
                    "active": is_active,
                    "component": node.get("component"),
                    "smiles": node.get("smiles") or "",
                    "is_intermediate": is_int,
                },
                "position": {"x": px, "y": py},
                "classes": " ".join(classes),
            }
        )

    for edge in project_payload.get("edges", []):
        eid = _edge_identifier(edge)
        src = str(edge["from"])
        dst = str(edge["to"])
        is_active = bool(edge.get("active", True)) and eid not in excl_e and src not in excl_n and dst not in excl_n
        in_cycle = (src, dst) in cycle_pairs

        ext_state = str(edge.get("extend_state") or "").lower()
        if setup and is_extend and ext_state:
            ext_styles = {
                "done": {"color": "#7A8599", "line_style": "solid", "line_width": 2.0, "cls": "extend-done", "tag": "done"},
                "failed_partial": {"color": "#C13536", "line_style": "dotted", "line_width": 2.5, "cls": "extend-partial", "tag": "partial"},
                "setup_not_run": {"color": "#2563EB", "line_style": "dashed", "line_width": 2.5, "cls": "extend-setup-not-run", "tag": "set up"},
                "missing": {"color": "#028E99", "line_style": "dashed", "line_width": 3.2, "cls": "extend-new", "tag": "missing"},
                "new": {"color": "#028E99", "line_style": "dashed", "line_width": 3.2, "cls": "extend-new", "tag": "new"},
            }
            es = ext_styles.get(ext_state, ext_styles["new"])
            style = {"color": es["color"], "line_style": es["line_style"], "line_width": es["line_width"]}
            grade = ext_state.upper()
            classes = [es["cls"]]
            sim_lbl = format_similarity_label(edge)
            label = "{0} ({1})".format(sim_lbl, es["tag"]) if sim_lbl != "\u2014" else es["tag"]
            line_style = es["line_style"]
            edge_tip = "{0} \u2192 {1} \u00b7 {2} \u00b7 {3}".format(src, dst, es["tag"], sim_lbl)
        elif setup:
            grade = str(edge.get("sim_grade") or ("UNSCORED" if edge.get("similarity") is None else "GOOD"))
            style = dict(SIMILARITY_EDGE_STYLES.get(grade, SIMILARITY_EDGE_STYLES["UNSCORED"]))
            if edge.get("sim_color"):
                style["color"] = edge["sim_color"]
            classes = ["sim-" + grade.lower()]
            if edge.get("same_charge") is False:
                classes.append("charge-change")
            label = format_similarity_label(edge)
            line_style = style["line_style"]
            edge_tip = "{0} \u2192 {1} \u00b7 {2}".format(src, dst, label)
        else:
            grade = str(edge.get("grade") or "MISSING")
            style = CONVERGENCE_STYLES.get(grade, CONVERGENCE_STYLES["MISSING"])
            classes = ["grade-" + grade.lower()]
            label = _format_edge_label(edge, label_mode, estimator=estimator)
            line_style = "dashed" if style["line_style"] in ("dashed", "thin-dashed") else style["line_style"]
            calc_v, calc_s = _estimator_ddg_sem(edge, estimator)
            calc_txt = format_signed_kcal(calc_v) + (" \u00b1 {0:.2f}".format(calc_s) if calc_s is not None else "")
            exp_txt = format_signed_kcal(edge.get("ddg_exp"))
            edge_tip = "{0} \u2192 {1} \u00b7 \u0394\u0394G {2} \u00b7 Exp {3} \u00b7 {4}/{5} \u00b7 {6}/{7} replicates".format(
                src,
                dst,
                calc_txt,
                exp_txt,
                edge.get("water_n_valid", 0),
                edge.get("water_n_expected", 0),
                edge.get("protein_n_valid", 0),
                edge.get("protein_n_expected", 0),
            )
        if not is_active:
            classes.append("excluded")
        if in_cycle:
            classes.append("cycle-highlight")

        elements.append(
            {
                "data": {
                    "id": eid,
                    "edge_id": eid,
                    "source": src,
                    "target": dst,
                    "label": label,
                    "tooltip": edge_tip,
                    "grade": grade,
                    "color": style["color"],
                    "line_style": line_style,
                    "line_width": float(style["line_width"]) + (1.5 if in_cycle else 0.0),
                    "active": is_active,
                    "highlighted": in_cycle,
                    "similarity": edge.get("similarity"),
                    "mcs_atoms": edge.get("mcs_atoms"),
                },
                "classes": " ".join(classes),
            }
        )
    return elements


def build_cytoscape_stylesheet(
    theme: str = "light",
    mode: str = "analyze",
    selected_edge: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Build MD³-styled colorblind-safe ``dash-cytoscape`` stylesheet (``mode="setup"`` = undirected map).

    ``selected_edge`` (linked selection) is drawn wider in the theme accent colour.
    """
    tok = get_md3_plot_tokens(theme)
    node_bg = "#FFFFFF" if theme == "light" else "#112A52"
    node_border = "#2A5A99" if theme == "light" else "#D4AF5A"
    highlight_color = "#1F4478" if theme == "light" else "#D4AF5A"
    intermediate_border = "#028E99" if theme == "light" else "#5CC8D0"
    selected_color = "#2A5A99" if theme == "light" else "#D4AF5A"
    setup = str(mode or "analyze").lower() in ("setup", "extend")

    rules = [
        {
            "selector": "node",
            "style": {
                "label": "data(label)",
                "text-valign": "bottom",
                "text-halign": "center",
                "text-wrap": "wrap",
                "font-family": "Arial, Helvetica, sans-serif",
                "font-size": "13px",
                "font-weight": "bold",
                "color": tok["text"],
                "background-color": node_bg,
                "border-width": 2,
                "border-color": node_border,
                "width": 88,
                "height": 68,
                "shape": "round-rectangle",
            },
        },
        {
            "selector": "node.has-image",
            "style": {
                "shape": "round-rectangle",
                "width": "116px",
                "height": "116px",
                "background-color": "#FFFFFF",
                "background-image": "data(depiction_uri)",
                "background-fit": "contain",
                "background-width": "84%",
                "background-height": "78%",
                "text-valign": "bottom",
                "text-halign": "center",
                "text-margin-y": "6px",
                "text-background-color": node_bg,
                "text-background-opacity": 0.94,
                "text-background-padding": "3px",
                "font-size": "13px",
                "font-weight": "bold",
                "color": tok["text"],
            },
        },
        {
            "selector": "node.intermediate",
            "style": {
                "border-style": "dashed",
                "border-width": 3,
                "border-color": intermediate_border,
                "font-style": "italic",
            },
        },
        {
            "selector": "node.excluded",
            "style": {"opacity": 0.32, "border-style": "dashed"},
        },
        {
            "selector": "node.cycle-highlight",
            "style": {"border-width": 4, "border-color": highlight_color},
        },
        {
            "selector": "node:selected",
            "style": {"border-width": 4, "border-color": selected_color},
        },
        {
            "selector": "edge",
            "style": {
                "label": "data(label)",
                "curve-style": "bezier",
                "target-arrow-shape": "none" if setup else "triangle",
                "line-color": "data(color)",
                "target-arrow-color": "data(color)",
                "line-style": "data(line_style)",
                "width": "data(line_width)",
                "font-family": "Arial, Helvetica, sans-serif",
                "font-size": "12px",
                "color": tok["text"],
                "text-background-color": node_bg,
                "text-background-opacity": 0.90,
                "text-background-padding": "3px",
            },
        },
        {
            "selector": "edge.charge-change",
            "style": {"source-arrow-shape": "tee", "source-arrow-color": "data(color)"},
        },
        {
            "selector": "edge.excluded",
            "style": {"opacity": 0.35, "line-style": "dashed", "line-color": "#8C97A9", "target-arrow-color": "#8C97A9"},
        },
        {
            "selector": "edge.cycle-highlight",
            "style": {
                "width": 5,
                "shadow-blur": 8,
                "shadow-color": highlight_color,
            },
        },
        {
            "selector": "edge:selected",
            "style": {
                "width": 4,
                "line-color": selected_color,
                "target-arrow-color": selected_color,
                "line-style": "solid",
                "underlay-color": selected_color,
                "underlay-opacity": 0.24,
                "underlay-padding": 5,
            },
        },
    ]
    if selected_edge:
        safe = str(selected_edge).replace("\\", "\\\\").replace('"', '\\"')
        rules.append(
            {
                "selector": 'edge[id = "{0}"]'.format(safe),
                "style": {
                    "width": 4,
                    "line-color": selected_color,
                    "target-arrow-color": selected_color,
                    "line-style": "solid",
                    "underlay-color": selected_color,
                    "underlay-opacity": 0.24,
                    "underlay-padding": 5,
                    "font-weight": "bold",
                    "z-index": 99,
                },
            }
        )
    return rules


# ---------------------------------------------------------------------------
# Graph toolbar: ↺ Reset View, layout switcher, live network metrics badge
# ---------------------------------------------------------------------------

LAYOUT_OPTIONS = (
    ("cose", "Force-directed (CoSE)"),
    ("circle", "Circle"),
    ("concentric", "Concentric"),
    ("breadthfirst", "Tree (breadth-first)"),
    ("grid", "Grid"),
    ("preset", "Preset positions"),
)
_LAYOUT_NAMES = tuple(name for name, _ in LAYOUT_OPTIONS)


def build_reset_layout(layout_name: Optional[str] = "cose", n_clicks: Optional[int] = 0) -> Dict[str, Any]:
    """Cytoscape ``layout`` that re-runs + fits the graph; a new ``nonce`` forces Dash to re-apply it.

    Works identically on Dash 1.14 and Dash 4.x: changing the ``layout`` prop value (via ``nonce``)
    triggers ``cy.layout(...).run()`` with ``fit=True`` which snaps zoom & pan back to a centered view.
    """
    name = layout_name if layout_name in _LAYOUT_NAMES else "cose"
    layout = {
        "name": name,
        "fit": True,
        "padding": 28,
        "animate": True,
        "nonce": int(n_clicks or 0),
    }  # type: Dict[str, Any]
    if name == "cose":
        layout.update({"idealEdgeLength": 170, "nodeRepulsion": 9000, "nodeOverlap": 24, "componentSpacing": 120, "randomize": False})
    elif name == "breadthfirst":
        layout.update({"directed": False, "spacingFactor": 1.15})
    elif name == "concentric":
        layout.update({"minNodeSpacing": 40})
    return layout


def render_network_metric_chips(metrics: Optional[Dict[str, Any]], *, html: Any = None) -> List[Any]:
    """Render ``Nodes``, ``Edges``, ``Cycles``, ``Min Sim`` (``.md3-stat-chip``) for the toolbar badge."""
    if html is None:
        html = get_dash_modules()["html"]
    m = metrics or {}
    min_sim = m.get("min_similarity")
    chips = [
        ("Nodes", m.get("n_nodes", 0)),
        ("Edges", m.get("n_edges", 0)),
        ("Cycles", m.get("n_cycles", 0)),
        ("Min Sim", "{0:.2f}".format(float(min_sim)) if min_sim is not None else "\u2014"),
    ]
    if m.get("n_components", 1) and int(m.get("n_components", 1)) > 1:
        chips.append(("Components", m.get("n_components")))
    out = []
    for label, value in chips:
        cls = "md3-stat-chip"
        if label == "Min Sim" and min_sim is not None and float(min_sim) < 0.4:
            cls += " is-warning"
        if label == "Components":
            cls += " is-warning"
        out.append(
            html.Span(
                className=cls,
                children=[html.Span(label, className="md3-stat-chip-label"), " ", html.B(str(value))],
            )
        )
    return out


def build_graph_toolbar(
    prefix: str,
    *,
    default_layout: str = "cose",
    metrics: Optional[Dict[str, Any]] = None,
) -> Any:
    """Toolbar with ``↺ Reset View`` (``{prefix}-reset-view-btn``), layout dropdown (``{prefix}-layout-select``)
    and live network metrics badge (``{prefix}-metrics-badge``)."""
    from .hints import with_hint

    dash_mods = get_dash_modules()
    html = dash_mods["html"]
    dcc = dash_mods["dcc"]
    return html.Div(
        className="md3-graph-toolbar",
        style={"display": "flex", "alignItems": "center", "gap": "10px", "flexWrap": "wrap", "marginBottom": "8px"},
        children=[
            with_hint(
                html.Button(
                    "\u21ba Reset View",
                    id=f"{prefix}-reset-view-btn",
                    n_clicks=0,
                    className="md3-reset-btn",
                    **{"aria-label": "Reset map view"},
                ),
                "qlig.map.reset",
            ),
            dcc.Dropdown(
                id=f"{prefix}-layout-select",
                options=[{"label": lbl, "value": val} for val, lbl in LAYOUT_OPTIONS],
                value=default_layout if default_layout in _LAYOUT_NAMES else "cose",
                clearable=False,
                searchable=False,
                placeholder="Map layout",
                className="md3-layout-select",
                style={"width": "200px"},
            ),
            html.Div(
                id=f"{prefix}-metrics-badge",
                className="md3-network-metrics",
                style={"display": "flex", "gap": "6px", "flexWrap": "wrap", "marginLeft": "auto"},
                children=render_network_metric_chips(metrics, html=html),
            ),
        ],
    )


def reset_network_figure(figure: Any, n_clicks: Optional[int] = 0) -> Any:
    """Reset a Plotly fallback map view by bumping ``layout.uirevision`` (discarding user zoom/pan)."""
    revision = "qfep-network-reset-{0}".format(int(n_clicks or 0))
    if hasattr(figure, "update_layout"):
        figure.update_layout(uirevision=revision, xaxis={"autorange": False}, yaxis={"autorange": False})
        return figure
    fig = dict(figure or {})
    layout = dict(fig.get("layout") or {})
    layout["uirevision"] = revision
    for axis in ("xaxis", "yaxis"):
        ax = dict(layout.get(axis) or {})
        if ax.get("range"):
            ax["autorange"] = False
        else:
            ax["autorange"] = True
        layout[axis] = ax
    fig["layout"] = layout
    return fig


def build_network_fallback_figure(
    project_payload: Dict[str, Any],
    *,
    label_mode: str = "bar",
    estimator: str = "CCC-BAR",
    highlighted_cycle: Optional[Sequence[str]] = None,
    theme: str = "light",
    mode: str = "analyze",
    uirevision: Any = "qfep-network",
    selected_edge: Optional[str] = None,
    show_title: bool = True,
) -> go.Figure:
    """Build interactive Plotly perturbation graph (used when ``dash-cytoscape`` is absent).

    ``uirevision`` is stamped on the layout so ``↺ Reset View`` (see :func:`reset_network_figure`)
    can discard user zoom/pan by changing it.
    """
    import plotly.graph_objects as go

    setup = str(mode or "analyze").lower() == "setup"
    elements = build_cytoscape_elements(
        project_payload,
        label_mode=label_mode,
        estimator=estimator,
        highlighted_cycle=highlighted_cycle,
        mode=mode,
    )
    pos = {}  # type: Dict[str, Tuple[float, float]]
    node_elems = [e for e in elements if "source" not in e["data"]]
    edge_elems = [e for e in elements if "source" in e["data"]]
    for e in node_elems:
        pos[e["data"]["id"]] = (e["position"]["x"], e["position"]["y"])

    fig = go.Figure()
    dash_map = {"solid": "solid", "dashed": "dash", "dotted": "dot"}
    tok_sel = "#2A5A99" if theme == "light" else "#D4AF5A"
    label_x, label_y, label_txt, label_custom = [], [], [], []

    for e in edge_elems:
        d = e["data"]
        x0, y0 = pos.get(d["source"], (0.0, 0.0))
        x1, y1 = pos.get(d["target"], (0.0, 0.0))
        opacity = 1.0 if d["active"] else 0.28
        is_sel = selected_edge is not None and d["edge_id"] == selected_edge
        fig.add_trace(
            go.Scatter(
                x=[x0, x1],
                y=[y0, y1],
                mode="lines",
                line={
                    "color": (tok_sel if is_sel else (d["color"] if d["active"] else "#8C97A9")),
                    "width": float(d["line_width"]) + (3.0 if is_sel else 0.0),
                    "dash": dash_map.get(d["line_style"], "solid") if d["active"] else "dash",
                },
                opacity=opacity,
                hoverinfo="text",
                hovertext=d.get("tooltip") or "{0} → {1} | {2} [{3}]".format(
                    d["source"], d["target"], d["label"], d["grade"]
                ),
                customdata=[d["edge_id"], d["edge_id"]],
                showlegend=False,
            )
        )
        label_x.append(0.5 * (x0 + x1))
        label_y.append(0.5 * (y0 + y1))
        label_txt.append(d["label"])
        label_custom.append(d["edge_id"])

    if label_x:
        fig.add_trace(
            go.Scatter(
                x=label_x,
                y=label_y,
                mode="text",
                text=label_txt,
                textfont={"family": QFEP_FONT_FAMILY, "size": 12, "color": QFEP_AXIS_COLOR},
                customdata=label_custom,
                hoverinfo="skip",
                showlegend=False,
            )
        )

    tok = get_md3_plot_tokens(theme)
    has_any_image = any(bool(e["data"].get("depiction_uri")) for e in node_elems)
    int_color = "#028E99" if theme == "light" else "#5CC8D0"
    fig.add_trace(
        go.Scatter(
            x=[pos[e["data"]["id"]][0] for e in node_elems],
            y=[pos[e["data"]["id"]][1] for e in node_elems],
            mode="markers+text",
            text=[
                ("{0} {1}".format(INTERMEDIATE_TAG, e["data"]["id"]) if e["data"].get("is_intermediate") else e["data"]["id"])
                for e in node_elems
            ],
            textposition="bottom center",
            textfont={"family": QFEP_FONT_FAMILY, "size": 12, "color": tok["in_plot_text"]},
            marker={
                "symbol": "square" if has_any_image else "circle",
                "size": 58 if has_any_image else 22,
                "color": "#FFFFFF" if has_any_image else tok["plot_bg"],
                "line": {
                    "width": [3.5 if e["data"].get("is_intermediate") else 2.5 for e in node_elems],
                    "color": [int_color if e["data"].get("is_intermediate") else tok["accent"] for e in node_elems],
                },
                "opacity": [1.0 if e["data"]["active"] else 0.35 for e in node_elems],
            },
            hovertext=[e["data"].get("tooltip") or e["data"]["label"].replace("\n", " | ") for e in node_elems],
            hoverinfo="text",
            customdata=[e["data"]["id"] for e in node_elems],
            showlegend=False,
        )
    )

    layout_images = []  # type: List[Dict[str, Any]]
    for e in node_elems:
        uri = e["data"].get("depiction_uri")
        if uri:
            nx, ny = pos[e["data"]["id"]]
            layout_images.append(
                {
                    "source": uri,
                    "xref": "x",
                    "yref": "y",
                    "x": nx,
                    "y": ny,
                    "sizex": 90.0,
                    "sizey": 72.0,
                    "xanchor": "center",
                    "yanchor": "middle",
                    "sizing": "contain",
                    "opacity": 1.0 if e["data"]["active"] else 0.35,
                    "layer": "above",
                }
            )

    apply_md3_figure_theme(fig, theme=theme)
    xaxis_cfg = {"visible": False, "showgrid": False, "zeroline": False}  # type: Dict[str, Any]
    yaxis_cfg = {
        "visible": False,
        "showgrid": False,
        "zeroline": False,
        "scaleanchor": "x",
        "scaleratio": 1,
    }  # type: Dict[str, Any]
    if pos:
        xs_all = [p[0] for p in pos.values()]
        ys_all = [p[1] for p in pos.values()]
        pad = 95.0 if has_any_image else 60.0
        xaxis_cfg["range"] = [min(xs_all) - pad, max(xs_all) + pad]
        yaxis_cfg["range"] = [min(ys_all) - pad, max(ys_all) + pad]

    title_txt = (
        "Perturbation Map (Similarity-Scored Edges)"
        if setup
        else "Perturbation Map (Colorblind-Safe Convergence Encoding)"
    )
    layout_kwargs = {
        "xaxis": xaxis_cfg,
        "yaxis": yaxis_cfg,
        "images": layout_images,
        "hovermode": "closest",
        "height": 460 if not show_title else (480 if has_any_image else 440),
        "uirevision": uirevision,
    }
    if show_title:
        layout_kwargs["title"] = title_txt
    else:
        layout_kwargs["margin"] = {"l": 12, "r": 12, "t": 12, "b": 12}
    fig.update_layout(**layout_kwargs)
    return fig


def build_perturbation_graph_component(
    project_payload: Dict[str, Any],
    *,
    label_mode: str = "bar",
    estimator: str = "CCC-BAR",
    highlighted_cycle: Optional[Sequence[str]] = None,
    theme: str = "light",
    component_id: str = "qlig-cytoscape",
    mode: str = "analyze",
    layout_name: str = "preset",
    height: str = "460px",
    selected_edge: Optional[str] = None,
    show_title: bool = True,
    uirevision: Any = "qfep-network",
    node_positions: Optional[Mapping[str, Any]] = None,
) -> Any:
    """Build ``dash-cytoscape`` interactive perturbation graph or Plotly fallback."""
    dash_mods = get_dash_modules()
    dcc = dash_mods["dcc"]
    html = dash_mods["html"]

    elements = build_cytoscape_elements(
        project_payload,
        label_mode=label_mode,
        estimator=estimator,
        highlighted_cycle=highlighted_cycle,
        mode=mode,
        node_positions=node_positions,
    )
    stylesheet = build_cytoscape_stylesheet(theme=theme, mode=mode, selected_edge=selected_edge)
    store = dcc.Store(id=component_id + "-elements-store", data=elements)

    if cyto is not None:
        node_ids = [e["data"]["id"] for e in elements if "source" not in e["data"]]
        has_all_pos = bool(node_ids and node_positions and all(nid in node_positions for nid in node_ids))
        eff_layout = "preset" if has_all_pos else layout_name
        init_layout = (
            {**build_reset_layout(eff_layout, 0), "animate": False}
            if eff_layout != "preset"
            else {"name": "preset", "fit": True, "padding": 28, "animate": False}
        )
        graph = cyto.Cytoscape(
            id=component_id,
            elements=elements,
            stylesheet=stylesheet,
            layout=init_layout,
            style={"width": "100%", "height": height},
            minZoom=0.15,
            maxZoom=3.0,
        )
        return html.Div([store, graph], className="md3-graph-canvas", **{"data-qfep-cy-guard": "true"})

    fig = build_network_fallback_figure(
        project_payload,
        label_mode=label_mode,
        estimator=estimator,
        highlighted_cycle=highlighted_cycle,
        theme=theme,
        mode=mode,
        uirevision=uirevision,
        selected_edge=selected_edge,
        show_title=show_title,
    )
    return html.Div(
        [
            store,
            dcc.Graph(id=component_id, figure=fig, config=QFEP_GRAPH_CONFIG),
        ],
        className="md3-graph-canvas",
    )


__all__ = [
    "INTERMEDIATE_TAG",
    "LAYOUT_OPTIONS",
    "PUBLICATION_PALETTE",
    "SIMILARITY_EDGE_STYLES",
    "apply_md3_figure_theme",
    "build_cytoscape_elements",
    "build_cytoscape_stylesheet",
    "build_graph_toolbar",
    "build_network_fallback_figure",
    "build_perturbation_graph_component",
    "build_reset_layout",
    "format_signed_kcal",
    "format_similarity_label",
    "get_md3_plot_tokens",
    "render_network_metric_chips",
    "reset_network_figure",
]
