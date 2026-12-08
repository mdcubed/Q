"""Automated compliance checks for Q-FEP GUI rules (tokens, typography, writing, layout shell, Export Figure)."""

import re
from pathlib import Path

import pytest

go = pytest.importorskip("plotly.graph_objects")

from QligFEP.gui.app import create_app
from QligFEP.gui.components.home_views import (
    EXPORT_FIG_MODAL_ID,
    SECTION_INDEX_ID,
    STICKY_INSPECTOR_ID,
    export_dpi_options,
    export_figure_file,
)
from QligFEP.gui.tabs.qabfe_tab import build_qabfe_tab
from QligFEP.gui.tabs.qligfep_tab import build_qligfep_tab
from QligFEP.gui.tabs.qresfep_tab import build_qresfep_tab

GUI_ROOT = Path(__file__).resolve().parents[2] / "src" / "QligFEP" / "gui"
CSS_PATH = GUI_ROOT / "assets" / "md3-theme.css"


def _walk_components(node):
    """Yield every component and sub-dict/list recursively inside a Dash tree."""
    if node is None or isinstance(node, (str, int, float, bool)):
        return
    yield node
    children = getattr(node, "children", None)
    if isinstance(children, (list, tuple)):
        for ch in children:
            for sub in _walk_components(ch):
                yield sub
    elif children is not None:
        for sub in _walk_components(children):
            yield sub


def _find_by_id(root, comp_id):
    for comp in _walk_components(root):
        if getattr(comp, "id", None) == comp_id:
            return comp
    return None


def _assert_no_nested_cards(root):
    def _recurse(node, inside_card):
        if node is None or isinstance(node, (str, int, float, bool)):
            return
        cls = str(getattr(node, "className", "") or "")
        tokens = set(cls.split())
        is_card = "md3-card" in tokens
        if inside_card and is_card:
            raise AssertionError(
                f"Nested .md3-card detected inside another .md3-card: id={getattr(node, 'id', None)!r}"
            )
        next_inside = inside_card or is_card
        children = getattr(node, "children", None)
        if isinstance(children, (list, tuple)):
            for ch in children:
                _recurse(ch, next_inside)
        elif children is not None:
            _recurse(children, next_inside)

    _recurse(root, False)


def test_css_tokens_typography_and_no_hardcoded_hex():
    css = CSS_PATH.read_text()
    css_nc = re.sub(r"/\*.*?\*/", "", css, flags=re.S)
    blocks = re.findall(r"([^{}]+)\{([^{}]*)\}", css_nc)
    bad_hex = []
    font_families = set()
    font_sizes = set()
    for sel, body in blocks:
        sel_s = " ".join(sel.split())
        is_token_block = any(k in sel_s for k in (":root", "[data-theme", "[data-md3-theme")) and "--" in body
        for line in body.splitlines():
            ls = line.strip()
            if not ls:
                continue
            if not is_token_block and re.search(r"#[0-9A-Fa-f]{3,8}\b", ls):
                bad_hex.append((sel_s, ls))
            m_ff = re.match(r"font-family\s*:\s*([^;]+)", ls)
            if m_ff:
                font_families.add(m_ff.group(1).strip())
            m_fs = re.match(r"font-size\s*:\s*([^;]+)", ls)
            if m_fs:
                font_sizes.add(m_fs.group(1).strip())

    assert bad_hex == [], f"Unexpected non-token hex colors in CSS: {bad_hex}"
    assert "IBM Plex Sans" not in css
    assert "Helvetica Neue" not in css
    assert font_families.issubset(
        {"var(--font-title)", "var(--font-body)", "var(--font-body) !important", "var(--font-code)"}
    ), f"Disallowed CSS font families: {font_families}"
    assert font_sizes.issubset(
        {"var(--fs-display)", "var(--fs-title)", "var(--fs-body)", "var(--fs-small)", "var(--fs-code)"}
    ), f"Disallowed CSS font sizes: {font_sizes}"


def test_no_ellipsis_or_unhyphenated_qabfe_in_ui_components(tmp_path):
    app = create_app(project_dir=tmp_path, theme="light")
    roots = [
        app.layout,
        *build_qligfep_tab(theme="light", mode="setup"),
        *build_qligfep_tab(theme="light", mode="analyze"),
        *build_qresfep_tab(theme="light", mode="setup"),
        *build_qresfep_tab(theme="light", mode="analyze"),
        *build_qabfe_tab(theme="light", mode="setup"),
        *build_qabfe_tab(theme="light", mode="analyze"),
    ]
    bad_placeholders = []
    bad_qabfe = []
    for root in roots:
        for comp in _walk_components(root):
            ph = getattr(comp, "placeholder", None)
            if isinstance(ph, str) and ("..." in ph or "\u2026" in ph):
                bad_placeholders.append((getattr(comp, "id", None), ph))
            children = getattr(comp, "children", None)
            if isinstance(children, str) and "Waiting for job output" not in children:
                if re.search(r"\bQABFE\b", children):
                    bad_qabfe.append((getattr(comp, "id", None), children))
                if type(comp).__name__ == "Button" and ("..." in children or "\u2026" in children):
                    bad_placeholders.append((getattr(comp, "id", None), children))

    assert bad_placeholders == [], f"Ellipses found on buttons/placeholders: {bad_placeholders}"
    assert bad_qabfe == [], f"Visible strings using 'QABFE' instead of 'Q-ABFE': {bad_qabfe}"


def test_light_only_v3_shell_and_export_figure_dialog(tmp_path):
    app = create_app(project_dir=tmp_path, theme="light")
    assert getattr(app.layout, "data-theme") == "light"
    assert getattr(app.layout, "data-md3-theme") == "light"

    # Removed v2 chrome must be absent
    for removed_id in (
        "md3-theme-store",
        "md3-theme-toggle-btn",
        "md3-ramp-strip",
        "md3-menubar",
        "md3-project-bar",
        "md3-project-input",
        "md3-activity-dock",
        "md3-progress-banner",
        "md3-hpc-badge",
    ):
        assert _find_by_id(app.layout, removed_id) is None, f"{removed_id} should be removed"

    # Present v3 single 56 px top bar, switcher, mode switch, jobs drawer, settings & help
    for expected_id in (
        "md3-topbar",
        "md3-project-switcher",
        "md3-mode-switch",
        "md3-jobs-btn",
        "md3-jobs-drawer",
        "md3-progress-line",
        "md3-settings-btn",
        "md3-help-btn",
        "md3-exp-data-modal",
    ):
        assert _find_by_id(app.layout, expected_id) is not None, f"Missing {expected_id}"

    mode_switch = _find_by_id(app.layout, "md3-mode-switch")
    assert [o["label"] for o in mode_switch.options] == ["Setup", "Results"]
    assert [o["value"] for o in mode_switch.options] == ["setup", "analyze"]

    # Every icon button must have aria-label + accessible hint (no native browser title=)
    for comp in _walk_components(app.layout):
        if type(comp).__name__ == "Button" and "md3-icon-btn" in str(getattr(comp, "className", "")):
            assert getattr(comp, "aria-label", None), f"Icon button {getattr(comp, 'id', None)} missing aria-label"
            assert not getattr(comp, "title", None), f"Icon button {getattr(comp, 'id', None)} should not keep native title="
            assert getattr(comp, "aria-describedby", None), f"Icon button {getattr(comp, 'id', None)} missing aria-describedby"

    modal = _find_by_id(app.layout, EXPORT_FIG_MODAL_ID)
    assert modal is not None
    assert all(o["disabled"] for o in export_dpi_options("svg"))
    assert all(o["disabled"] for o in export_dpi_options("pdf"))
    assert not any(o["disabled"] for o in export_dpi_options("png"))

    fig = go.Figure(data=[go.Scatter(x=[0, 1], y=[0, 1])])
    svg_out = export_figure_file(fig.to_dict(), fmt="svg", width_mm=85, out_path=tmp_path / "test.svg")
    png_out = export_figure_file(fig.to_dict(), fmt="png", width_mm=114, dpi=300, out_path=tmp_path / "test.png")
    assert svg_out.is_file() and "<svg" in svg_out.read_text(errors="ignore")
    assert png_out.is_file() and png_out.read_bytes().startswith(b"\x89PNG")


@pytest.mark.parametrize(
    "builder,strip_id",
    [
        (lambda: build_qligfep_tab(theme="light", mode="analyze"), "qlig-summary-strip"),
        (lambda: build_qresfep_tab(theme="light", mode="analyze"), "qresfep-summary-strip"),
        (lambda: build_qabfe_tab(theme="light", mode="analyze"), "qabfe-summary-strip"),
    ],
)
def test_results_tabs_use_shared_template_and_no_nested_cards(builder, strip_id):
    children = builder()
    root_wrapper = type("_Wrap", (), {"children": children, "className": "", "id": "root"})()
    assert _find_by_id(root_wrapper, strip_id) is not None
    assert _find_by_id(root_wrapper, SECTION_INDEX_ID) is None
    assert _find_by_id(root_wrapper, STICKY_INSPECTOR_ID) is None
    _assert_no_nested_cards(root_wrapper)


def test_home_view_deduplicates_recent_and_demo_quickpick_ids(tmp_path):
    from QligFEP.gui.components.home_views import QUICKPICK_TYPE, RECENT_PICK_TYPE, build_home_view

    demo_dir = tmp_path / "demo_run"
    demo_dir.mkdir()
    home = build_home_view(
        theme="light",
        recent_projects=[str(demo_dir), str(demo_dir)],
        demo_projects=[
            {"label": "demo_run", "path": str(demo_dir)},
            {"label": "demo_run", "path": str(demo_dir)},
        ],
    )
    quickpick_indices = []
    recent_indices = []
    for comp in _walk_components(home):
        cid = getattr(comp, "id", None)
        if isinstance(cid, dict) and cid.get("type") == QUICKPICK_TYPE:
            quickpick_indices.append(cid.get("index"))
        if isinstance(cid, dict) and cid.get("type") == RECENT_PICK_TYPE:
            recent_indices.append(cid.get("index"))
    assert len(quickpick_indices) == 1
    assert len(set(quickpick_indices)) == len(quickpick_indices)
    assert len(recent_indices) == 1
    assert _find_by_id(home, "md3-home-footer") is not None


def test_icons_module_renders_offline_svgs_with_aria_labels():
    from QligFEP.gui.components.icons import ICON_NAMES, icon_button, icon_data_uri, icon_svg

    for name in ("folder", "plus", "settings", "help", "jobs", "export", "close", "reset", "fullscreen", "layers", "filter", "search", "info", "copy"):
        assert name in ICON_NAMES
        svg = icon_svg(name)
        stripped = svg.replace('xmlns="http://www.w3.org/2000/svg"', "")
        assert "<svg " in svg and "http" not in stripped.lower()
        assert icon_data_uri(name).startswith("data:image/svg+xml;base64,")
    btn = icon_button("btn-id", "settings", aria_label="Open Settings")
    raw_btn = _find_by_id(btn, "btn-id")
    assert raw_btn is not None
    assert getattr(raw_btn, "aria-label") == "Open Settings"
    assert not getattr(raw_btn, "title", None)
    assert getattr(raw_btn, "aria-describedby", None) == "md3-sr-btn-id"
