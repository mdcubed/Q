"""Unit tests for the v3.1 portal hover/focus hint system and centralized help_text registry."""

import re

from QligFEP.gui.app import create_app
from QligFEP.gui.components import hints as hints_mod
from QligFEP.gui.components.project_bar import HELP_HINTS_CHECK_ID
from QligFEP.gui.help_text import HINTS, hint_text
from QligFEP.gui.tabs.qabfe_tab import build_qabfe_tab
from QligFEP.gui.tabs.qligfep_tab import build_qligfep_tab
from QligFEP.gui.tabs.qresfep_tab import build_qresfep_tab


def _walk(node):
    if node is None or isinstance(node, (str, bytes, int, float, bool)):
        return
    if isinstance(node, (list, tuple)):
        for x in node:
            yield from _walk(x)
        return
    yield node
    children = getattr(node, "children", None)
    if children is not None:
        yield from _walk(children)


def _find(root, target_id):
    for comp in _walk(root):
        if getattr(comp, "id", None) == target_id:
            return comp
    return None


def test_hints_registry_concise_and_lookup():
    assert len(HINTS) >= 40
    for key, val in HINTS.items():
        assert isinstance(val, str) and val.strip(), key
        # <= 2 sentences concise check
        sentences = [s for s in re.split(r"(?<=[.!?])\s+", val.strip()) if s]
        assert len(sentences) <= 3, f"{key} too verbose: {val}"
    assert hint_text("qlig.setup.replicates").startswith("Independent seeds per leg")
    assert hint_text("nonexistent.key", "fallback") == "fallback"


def test_with_hint_strips_title_adds_aria_and_tooltip():
    from dash import html

    btn = html.Button("Save", id="save-btn", title="Old browser tooltip")
    wrapped = hints_mod.with_hint(btn, "qlig.setup.replicates", placement="top")
    assert getattr(btn, "title", None) is None
    assert getattr(btn, "aria-describedby") == "md3-sr-save-btn"
    sr = _find(wrapped, "md3-sr-save-btn")
    assert sr is not None and "Independent seeds per leg" in sr.children
    tip = _find(wrapped, "md3-tip-save-btn")
    if hints_mod._dbc is not None:
        assert tip is not None
        assert tip.delay == {"show": 600, "hide": 100}
        assert tip.trigger == "hover focus"
        assert tip.placement == "top"


def test_with_hint_safe_when_dbc_absent(monkeypatch):
    from dash import html

    monkeypatch.setattr(hints_mod, "_dbc", None)
    btn = html.Button("Run", id="run-btn", title="Legacy title")
    wrapped = hints_mod.with_hint(btn, "topbar.jobs")
    assert getattr(btn, "title", None) is None
    assert _find(wrapped, "md3-sr-run-btn") is not None
    assert _find(wrapped, "md3-tip-run-btn") is None


def test_zero_native_html_title_attributes_and_help_hints_switch(tmp_path):
    app = create_app(project_dir=tmp_path, theme="light")
    chk = _find(app.layout, HELP_HINTS_CHECK_ID)
    assert chk is not None
    assert chk.value == ["on"]
    assert _find(app.layout, "md3-hover-hints-store") is not None

    roots = [
        app.layout,
        *build_qligfep_tab(mode="setup"),
        *build_qligfep_tab(mode="analyze"),
        *build_qresfep_tab(mode="setup"),
        *build_qresfep_tab(mode="analyze"),
        *build_qabfe_tab(mode="setup"),
        *build_qabfe_tab(mode="analyze"),
    ]
    leftover_titles = []
    for root in roots:
        for comp in _walk(root):
            if getattr(comp, "title", None):
                leftover_titles.append((type(comp).__name__, getattr(comp, "id", None), comp.title))
    assert leftover_titles == [], f"Found native HTML title= attrs: {leftover_titles}"


def test_all_referenced_hint_keys_registered():
    import ast
    from pathlib import Path

    gui_root = Path(__file__).resolve().parents[2] / "src" / "QligFEP" / "gui"
    missing = []
    for py_file in sorted(gui_root.rglob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            fn_name = getattr(node.func, "id", None) or getattr(node.func, "attr", None)
            if fn_name == "with_hint" and len(node.args) >= 2:
                arg2 = node.args[1]
                if isinstance(arg2, ast.Constant) and isinstance(arg2.value, str):
                    if arg2.value not in HINTS:
                        missing.append((py_file.name, arg2.value))
            for kw in node.keywords:
                if kw.arg == "hint_key" and isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, str):
                    if kw.value.value not in HINTS:
                        missing.append((py_file.name, kw.value.value))
    assert missing == [], f"Unregistered hint keys: {missing}"
