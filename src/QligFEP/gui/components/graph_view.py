"""Interactive perturbation network map (Cytoscape + Plotly fallback) with MD³ styles."""

import math
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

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
    """Return MD³ Light/Dark figure styling tokens."""
    if theme == "dark":
        return {
            "paper_bg": "#0B1A33",
            "plot_bg": "#112A52",
            "text": "#F3EEDF",
            "caption": "#9FB4DC",
            "grid": "rgba(159, 180, 220, 0.22)",
            "axis": "#9FB4DC",
            "accent": "#D4AF5A",
            "primary": "#F3EEDF",
            "secondary": "#9FB4DC",
        }
    return {
        "paper_bg": "#FFFFFF",
        "plot_bg": "#FBF9F3",
        "text": "#0B1A33",
        "caption": "#4D5B78",
        "grid": "rgba(42, 90, 153, 0.14)",
        "axis": "#33415C",
        "accent": "#2A5A99",
        "primary": "#0167A8",
        "secondary": "#202B3E",
    }


def apply_md3_figure_theme(fig: go.Figure, theme: str = "light") -> go.Figure:
    """Apply MD³ typography (Arial for Greek glyphs), zero-CDN offline layout."""
    tok = get_md3_plot_tokens(theme)
    fig.update_layout(
        paper_bgcolor=tok["paper_bg"],
        plot_bgcolor=tok["plot_bg"],
        font={"family": "Arial, Helvetica, sans-serif", "color": tok["text"], "size": 12},
        xaxis={
            "gridcolor": tok["grid"],
            "linecolor": tok["axis"],
            "zerolinecolor": tok["grid"],
            "tickfont": {"color": tok["caption"]},
            "title_font": {"family": "Arial, Helvetica, sans-serif", "color": tok["text"]},
        },
        yaxis={
            "gridcolor": tok["grid"],
            "linecolor": tok["axis"],
            "zerolinecolor": tok["grid"],
            "tickfont": {"color": tok["caption"]},
            "title_font": {"family": "Arial, Helvetica, sans-serif", "color": tok["text"]},
        },
        legend={"bgcolor": "rgba(0,0,0,0)", "font": {"color": tok["text"]}},
        margin={"l": 56, "r": 24, "t": 48, "b": 48},
    )
    return fig


def _format_edge_label(edge: Dict[str, Any], label_mode: str) -> str:
    """Build edge label matching user-selected toggle mode."""
    mode = (label_mode or "bar").lower()
    if mode == "ccc":
        val, sem = edge.get("ddg_ccc"), edge.get("ddg_ccc_sem")
        txt = format_signed_kcal(val)
        return "{0} ± {1:.2f}".format(txt, sem) if sem is not None else txt
    if mode == "exp":
        return "Exp: " + format_signed_kcal(edge.get("ddg_exp"))
    if mode == "hysteresis":
        h = edge.get("max_hysteresis")
        return "Hyst: {0:.2f}".format(h) if h is not None else "Hyst: —"
    if mode == "reps":
        return "W {0}/{1} | P {2}/{3}".format(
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


def build_cytoscape_elements(
    project_payload: Dict[str, Any],
    *,
    label_mode: str = "bar",
    highlighted_cycle: Optional[Sequence[str]] = None,
    excluded_edges: Optional[Iterable[str]] = None,
    excluded_nodes: Optional[Iterable[str]] = None,
) -> List[Dict[str, Any]]:
    """Convert QligFEP nodes & edges into ``dash-cytoscape`` JSON elements."""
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
    radius = 180.0

    for idx, node in enumerate(nodes):
        nid = str(node["node_id"])
        is_active = bool(node.get("active", True)) and nid not in excl_n
        dg_ccc = node.get("dg_ccc")
        dg_exp = node.get("dg_exp")
        label_lines = [nid]
        if dg_ccc is not None and math.isfinite(float(dg_ccc)):
            sem = node.get("dg_sem")
            sem_txt = " ± {0:.2f}".format(sem) if sem is not None else ""
            label_lines.append("ΔG {0}{1}".format(format_signed_kcal(dg_ccc), sem_txt))
        if dg_exp is not None and math.isfinite(float(dg_exp)):
            label_lines.append("Exp {0}".format(format_signed_kcal(dg_exp)))

        classes = []
        if not is_active:
            classes.append("excluded")
        if node.get("depiction_uri"):
            classes.append("has-image")
        if nid in cycle_nodes:
            classes.append("cycle-highlight")

        angle = 2.0 * math.pi * float(idx) / float(n_count)
        elements.append(
            {
                "data": {
                    "id": nid,
                    "label": "\n".join(label_lines),
                    "dg_ccc": dg_ccc,
                    "dg_sem": node.get("dg_sem"),
                    "dg_exp": dg_exp,
                    "depiction_uri": node.get("depiction_uri") or "",
                    "active": is_active,
                    "component": node.get("component"),
                },
                "position": {"x": radius * math.cos(angle), "y": radius * math.sin(angle)},
                "classes": " ".join(classes),
            }
        )

    for edge in project_payload.get("edges", []):
        eid = str(edge["edge_id"])
        src = str(edge["from"])
        dst = str(edge["to"])
        is_active = bool(edge.get("active", True)) and eid not in excl_e and src not in excl_n and dst not in excl_n
        grade = str(edge.get("grade") or "MISSING")
        style = CONVERGENCE_STYLES.get(grade, CONVERGENCE_STYLES["MISSING"])
        in_cycle = (src, dst) in cycle_pairs

        classes = ["grade-" + grade.lower()]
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
                    "label": _format_edge_label(edge, label_mode),
                    "grade": grade,
                    "color": style["color"],
                    "line_style": "dashed" if style["line_style"] in ("dashed", "thin-dashed") else style["line_style"],
                    "line_width": float(style["line_width"]) + (1.5 if in_cycle else 0.0),
                    "active": is_active,
                    "highlighted": in_cycle,
                },
                "classes": " ".join(classes),
            }
        )
    return elements


def build_cytoscape_stylesheet(theme: str = "light") -> List[Dict[str, Any]]:
    """Build MD³-styled colorblind-safe ``dash-cytoscape`` stylesheet."""
    tok = get_md3_plot_tokens(theme)
    node_bg = "#FFFFFF" if theme == "light" else "#112A52"
    node_border = "#2A5A99" if theme == "light" else "#D4AF5A"
    highlight_color = "#1F4478" if theme == "light" else "#D4AF5A"

    return [
        {
            "selector": "node",
            "style": {
                "label": "data(label)",
                "text-valign": "bottom",
                "text-halign": "center",
                "text-wrap": "wrap",
                "font-family": "Arial, Helvetica, sans-serif",
                "font-size": "11px",
                "color": tok["text"],
                "background-color": node_bg,
                "border-width": 2,
                "border-color": node_border,
                "width": 84,
                "height": 64,
                "shape": "round-rectangle",
            },
        },
        {
            "selector": "node.has-image",
            "style": {
                "shape": "round-rectangle",
                "width": "112px",
                "height": "112px",
                "background-color": "#FFFFFF",
                "background-image": "data(depiction_uri)",
                "background-fit": "contain",
                "background-width": "82%",
                "background-height": "76%",
                "text-valign": "bottom",
                "text-halign": "center",
                "text-margin-y": "6px",
                "text-background-color": node_bg,
                "text-background-opacity": 0.9,
                "text-background-padding": "2px",
                "color": tok["text"],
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
            "selector": "edge",
            "style": {
                "label": "data(label)",
                "curve-style": "bezier",
                "target-arrow-shape": "triangle",
                "line-color": "data(color)",
                "target-arrow-color": "data(color)",
                "line-style": "data(line_style)",
                "width": "data(line_width)",
                "font-family": "Arial, Helvetica, sans-serif",
                "font-size": "10px",
                "color": tok["text"],
                "text-background-color": node_bg,
                "text-background-opacity": 0.85,
                "text-background-padding": "2px",
            },
        },
        {
            "selector": "edge.excluded",
            "style": {"opacity": 0.25},
        },
        {
            "selector": "edge.cycle-highlight",
            "style": {
                "width": 5,
                "shadow-blur": 8,
                "shadow-color": highlight_color,
            },
        },
    ]


def build_network_fallback_figure(
    project_payload: Dict[str, Any],
    *,
    label_mode: str = "bar",
    highlighted_cycle: Optional[Sequence[str]] = None,
    theme: str = "light",
) -> go.Figure:
    """Build interactive Plotly perturbation graph (used when ``dash-cytoscape`` is absent)."""
    elements = build_cytoscape_elements(
        project_payload,
        label_mode=label_mode,
        highlighted_cycle=highlighted_cycle,
    )
    pos = {}  # type: Dict[str, Tuple[float, float]]
    node_elems = [e for e in elements if "source" not in e["data"]]
    edge_elems = [e for e in elements if "source" in e["data"]]
    for e in node_elems:
        pos[e["data"]["id"]] = (e["position"]["x"], e["position"]["y"])

    fig = go.Figure()
    dash_map = {"solid": "solid", "dashed": "dash", "dotted": "dot"}
    label_x, label_y, label_txt, label_custom = [], [], [], []

    for e in edge_elems:
        d = e["data"]
        x0, y0 = pos.get(d["source"], (0.0, 0.0))
        x1, y1 = pos.get(d["target"], (0.0, 0.0))
        opacity = 1.0 if d["active"] else 0.28
        fig.add_trace(
            go.Scatter(
                x=[x0, x1],
                y=[y0, y1],
                mode="lines",
                line={
                    "color": d["color"],
                    "width": float(d["line_width"]),
                    "dash": dash_map.get(d["line_style"], "solid"),
                },
                opacity=opacity,
                hoverinfo="text",
                hovertext="{0} → {1} | {2} [{3}]".format(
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
                textfont={"family": "Arial, Helvetica, sans-serif", "size": 10},
                customdata=label_custom,
                hoverinfo="skip",
                showlegend=False,
            )
        )

    tok = get_md3_plot_tokens(theme)
    has_any_image = any(bool(e["data"].get("depiction_uri")) for e in node_elems)
    fig.add_trace(
        go.Scatter(
            x=[pos[e["data"]["id"]][0] for e in node_elems],
            y=[pos[e["data"]["id"]][1] for e in node_elems],
            mode="markers+text",
            text=[e["data"]["id"] for e in node_elems],
            textposition="bottom center",
            marker={
                "symbol": "square" if has_any_image else "circle",
                "size": 58 if has_any_image else 22,
                "color": "#FFFFFF" if has_any_image else tok["plot_bg"],
                "line": {"width": 2.5, "color": tok["accent"]},
                "opacity": [1.0 if e["data"]["active"] else 0.35 for e in node_elems],
            },
            hovertext=[e["data"]["label"].replace("\n", " | ") for e in node_elems],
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

    fig.update_layout(
        title="Perturbation Map (Colorblind-Safe Convergence Encoding)",
        xaxis=xaxis_cfg,
        yaxis=yaxis_cfg,
        images=layout_images,
        hovermode="closest",
        height=480 if has_any_image else 440,
    )
    return fig


def build_perturbation_graph_component(
    project_payload: Dict[str, Any],
    *,
    label_mode: str = "bar",
    highlighted_cycle: Optional[Sequence[str]] = None,
    theme: str = "light",
    component_id: str = "qlig-cytoscape",
) -> Any:
    """Build ``dash-cytoscape`` interactive perturbation graph or Plotly fallback."""
    dash_mods = get_dash_modules()
    dcc = dash_mods["dcc"]
    html = dash_mods["html"]

    elements = build_cytoscape_elements(
        project_payload,
        label_mode=label_mode,
        highlighted_cycle=highlighted_cycle,
    )
    stylesheet = build_cytoscape_stylesheet(theme=theme)
    store = dcc.Store(id=component_id + "-elements-store", data=elements)

    if cyto is not None:
        graph = cyto.Cytoscape(
            id=component_id,
            elements=elements,
            stylesheet=stylesheet,
            layout={"name": "preset"},
            style={"width": "100%", "height": "460px"},
        )
        return html.Div([store, graph], className="md3-card")

    fig = build_network_fallback_figure(
        project_payload,
        label_mode=label_mode,
        highlighted_cycle=highlighted_cycle,
        theme=theme,
    )
    return html.Div(
        [
            store,
            dcc.Graph(id=component_id, figure=fig, config={"displayModeBar": True}),
        ],
        className="md3-card",
    )
