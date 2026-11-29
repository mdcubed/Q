"""Filesystem directory browser modal and workflow annotation helpers for Q-FEP GUI.

Pure-Python listing and bookmark discovery helpers (`list_directory_entries`,
`get_quick_bookmarks`) work with zero Dash dependencies. The Dash modal builder
(`build_dir_browser_modal`, `build_dir_browser_contents`) uses only core HTML/DCC
primitives via :func:`QligFEP.gui.get_dash_modules` so it runs compatibly on both
Dash 1.14 (Python 3.6) and Dash 2.x/4.x (Python 3.11+).
"""

import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

from .. import get_dash_modules

DIR_MODAL_ID = "md3-dir-modal"
DIR_CARD_ID = "md3-dir-card"
DIR_CLOSE_BTN_ID = "md3-dir-close-btn"
DIR_UP_BTN_ID = "md3-dir-up-btn"
DIR_FILTER_INPUT_ID = "md3-dir-filter"
DIR_SELECT_BTN_ID = "md3-dir-select-btn"
DIR_CURRENT_PATH_ID = "md3-dir-current-path"
DIR_CRUMBS_ID = "md3-dir-breadcrumbs"
DIR_BOOKMARKS_ID = "md3-dir-bookmarks"
DIR_ENTRIES_ID = "md3-dir-entries"
DIR_BOOKMARK_TYPE = "md3-dir-bookmark"
DIR_CRUMB_TYPE = "md3-dir-crumb"
DIR_ITEM_TYPE = "md3-dir-item"

_WORKFLOW_BADGES = {
    "qligfep": "QligFEP",
    "qresfep": "QresFEP",
    "qabfe": "QABFE",
    "qabfe_batch": "QABFE Batch",
}


def _fast_dir_names(path: Path) -> Tuple[set, set]:
    """Return ``(subdir_names, file_names)`` for immediate children, or empty sets on error."""
    subdirs = set()
    files = set()
    try:
        with os.scandir(str(path)) as it:
            for entry in it:
                try:
                    if entry.is_dir(follow_symlinks=True):
                        subdirs.add(entry.name)
                    elif entry.is_file(follow_symlinks=True):
                        files.add(entry.name)
                except OSError:
                    continue
    except OSError:
        return set(), set()
    return subdirs, files


def _read_manifest_workflow(manifest_path: Path) -> str:
    try:
        if manifest_path.stat().st_size > 131072:
            return "unknown"
        data = json.loads(manifest_path.read_text(encoding="utf-8", errors="ignore"))
        if isinstance(data, dict):
            wf = str(data.get("workflow", "unknown")).strip().lower()
            if wf in _WORKFLOW_BADGES:
                return wf
    except (OSError, ValueError, TypeError):
        pass
    return "unknown"


def _looks_like_qabfe_subdir(subpath: Path) -> bool:
    subdirs, files = _fast_dir_names(subpath)
    if (
        "run_manifest.json" in files
        or "abfe_results.json" in files
        or "neq_abfe_results.json" in files
    ):
        return True
    if "water" in subdirs and "complex" in subdirs:
        return True
    return False


def _annotate_directory(path: Path) -> Tuple[str, str, str]:
    """Fast, symlink-safe workflow detection returning ``(workflow, badge, subtitle)``."""
    subdirs, files = _fast_dir_names(path)

    if "qfep_project.json" in files:
        wf = _read_manifest_workflow(path / "qfep_project.json")
        if wf in _WORKFLOW_BADGES:
            return wf, _WORKFLOW_BADGES[wf], "Saved Q-FEP project manifest"

    if "1.water" in subdirs and "2.protein" in subdirs:
        return "qligfep", "QligFEP", "1.water + 2.protein"
    if "1.water" in subdirs or "2.protein" in subdirs:
        leg = "1.water" if "1.water" in subdirs else "2.protein"
        return "qligfep", "QligFEP", "{0} leg".format(leg)

    if "protein" in subdirs and "tripeptide" in subdirs:
        return "qresfep", "QresFEP", "protein + tripeptide"
    if "holo" in subdirs and "apo" in subdirs:
        return "qresfep", "QresFEP", "holo + apo"

    if "run_manifest.json" in files or "abfe_results.json" in files or "neq_abfe_results.json" in files:
        return "qabfe", "QABFE", "QABFE run directory"
    if "water" in subdirs and "complex" in subdirs:
        return "qabfe", "QABFE", "water + complex"

    if "4_fep" in subdirs:
        sub4, _ = _fast_dir_names(path / "4_fep")
        if "1.water" in sub4 or "2.protein" in sub4:
            return "qligfep", "QligFEP", "Auto-descends to 4_fep/"

    if "legs" in subdirs:
        sublegs, _ = _fast_dir_names(path / "legs")
        if any(leg in sublegs for leg in ("protein", "tripeptide", "holo", "apo")):
            return "qresfep", "QresFEP", "Auto-descends to legs/"

    qabfe_hits = 0
    for sname in sorted(subdirs):
        if sname.startswith("."):
            continue
        if _looks_like_qabfe_subdir(path / sname):
            qabfe_hits += 1
            if qabfe_hits >= 2:
                return "qabfe_batch", "QABFE Batch", "Contains multiple QABFE targets"
    if qabfe_hits == 1:
        return "qabfe", "QABFE", "Auto-descends to QABFE target"

    return "unknown", "", ""


def _build_breadcrumbs(current: Path) -> List[Dict[str, str]]:
    """Build clickable breadcrumb parts from filesystem root to ``current``."""
    parts = current.parts
    if not parts:
        return [{"label": str(current), "path": str(current)}]
    crumbs = []  # type: List[Dict[str, str]]
    accum = Path(parts[0])
    crumbs.append({"label": parts[0], "path": str(accum)})
    for seg in parts[1:]:
        accum = accum / seg
        crumbs.append({"label": seg, "path": str(accum)})
    return crumbs


def list_directory_entries(
    path: Optional[Union[str, Path]] = None,
    *,
    filter_text: str = "",
    show_hidden: bool = False,
) -> Dict[str, Any]:
    """List directory breadcrumbs and workflow-annotated child folders safely."""
    error_msg = ""
    raw = str(path or "").strip()
    candidate = Path(raw).expanduser() if raw else Path.cwd()
    if not candidate.exists() or not candidate.is_dir():
        if raw:
            error_msg = "Directory not found: {0}".format(raw)
        candidate = Path.cwd()
        if not candidate.exists() or not candidate.is_dir():
            candidate = Path.home()

    try:
        current = candidate.resolve()
    except OSError:
        current = Path(os.path.abspath(str(candidate)))

    parent = current.parent
    parent_path = str(parent) if parent != current else ""
    breadcrumbs = _build_breadcrumbs(current)

    cur_wf, cur_badge, cur_sub = _annotate_directory(current)
    cur_resolved = str(current)
    try:
        from QligFEP.project import discover_project

        disc = discover_project(current)
        if disc.get("workflow") and disc.get("workflow") != "unknown":
            cur_wf = str(disc["workflow"])
            cur_badge = _WORKFLOW_BADGES.get(cur_wf, cur_wf.upper())
        if disc.get("resolved_root"):
            cur_resolved = str(disc["resolved_root"])
        if disc.get("warnings") and not cur_sub:
            cur_sub = str(disc["warnings"][0])
    except Exception:
        pass

    query = str(filter_text or "").strip().lower()
    entries = []  # type: List[Dict[str, Any]]
    try:
        with os.scandir(str(current)) as it:
            scanned = list(it)
    except PermissionError:
        error_msg = "Permission denied: {0}".format(current)
        scanned = []
    except OSError as exc:
        error_msg = str(exc)
        scanned = []

    for entry in sorted(scanned, key=lambda e: e.name.lower()):
        name = entry.name
        if not show_hidden and name.startswith("."):
            continue
        if query and query not in name.lower():
            continue
        try:
            is_dir = entry.is_dir(follow_symlinks=True)
            is_link = entry.is_symlink()
        except OSError:
            continue
        if not is_dir:
            continue
        epath = Path(entry.path)
        wf, badge, subtitle = _annotate_directory(epath)
        entries.append(
            {
                "name": name,
                "path": str(epath),
                "workflow": wf,
                "badge": badge,
                "subtitle": subtitle,
                "is_symlink": bool(is_link),
            }
        )

    return {
        "current_path": str(current),
        "parent_path": parent_path,
        "breadcrumbs": breadcrumbs,
        "entries": entries,
        "current_workflow": cur_wf,
        "current_badge": cur_badge,
        "resolved_root": cur_resolved,
        "current_summary": cur_sub,
        "error": error_msg,
    }


def get_quick_bookmarks(start_dir: Optional[Union[str, Path]] = None) -> List[Dict[str, str]]:
    """Return existing quick-navigation bookmarks (Demo Data, Tutorials, Workspace, Home)."""
    cwd = Path(start_dir).expanduser() if start_dir else Path.cwd()
    pkg_root = Path(__file__).resolve().parents[4]
    dev_demo_default = (
        Path(os.environ["QFEP_DEMO_DATA_DIR"]).expanduser()
        if os.environ.get("QFEP_DEMO_DATA_DIR")
        else Path.home() / "gui_demo_data"
    )

    def _first_dir(candidates: List[Path]) -> Optional[Path]:
        for cand in candidates:
            try:
                if cand.is_dir():
                    return cand.resolve()
            except OSError:
                continue
        return None

    bookmarks = []  # type: List[Dict[str, str]]
    demo_dir = _first_dir(
        [
            cwd / "gui_demo_data",
            cwd.parent / "gui_demo_data",
            pkg_root.parent / "gui_demo_data",
            dev_demo_default,
        ]
    )
    if demo_dir is not None:
        bookmarks.append(
            {
                "label": "Demo Data",
                "path": str(demo_dir),
                "subtitle": "Prepared FEP examples",
            }
        )

    tutorials_dir = _first_dir(
        [
            cwd / "tutorials",
            pkg_root / "tutorials",
            cwd.parent / "Q" / "tutorials",
        ]
    )
    if tutorials_dir is not None:
        bookmarks.append(
            {
                "label": "Tutorials",
                "path": str(tutorials_dir),
                "subtitle": "Walkthrough datasets",
            }
        )

    ws_dir = _first_dir([cwd, Path.cwd()])
    if ws_dir is not None:
        bookmarks.append(
            {
                "label": "Current Workspace",
                "path": str(ws_dir),
                "subtitle": ws_dir.name or str(ws_dir),
            }
        )

    home_dir = _first_dir([Path.home()])
    if home_dir is not None:
        bookmarks.append(
            {
                "label": "Home",
                "path": str(home_dir),
                "subtitle": "~",
            }
        )

    return bookmarks


def _theme_palette(theme: str) -> Dict[str, str]:
    is_dark = str(theme or "light").strip().lower() == "dark"
    if is_dark:
        return {
            "backdrop": "rgba(2, 6, 23, 0.72)",
            "surface": "#0F172A",
            "sidebar": "#111C33",
            "card_hover": "#1E293B",
            "border": "#334155",
            "text": "#F1F5F9",
            "muted": "#94A3B8",
            "accent": "#38BDF8",
            "accent_fg": "#082F49",
            "badge_bg": "#1E3A5F",
            "badge_fg": "#BAE6FD",
            "input_bg": "#1E293B",
            "danger": "#FCA5A5",
        }
    return {
        "backdrop": "rgba(15, 23, 42, 0.45)",
        "surface": "#FFFFFF",
        "sidebar": "#F8FAFC",
        "card_hover": "#F1F5F9",
        "border": "#CBD5E1",
        "text": "#0F172A",
        "muted": "#64748B",
        "accent": "#0369A1",
        "accent_fg": "#FFFFFF",
        "badge_bg": "#E0F2FE",
        "badge_fg": "#0369A1",
        "input_bg": "#FFFFFF",
        "danger": "#B91C1C",
    }


def _workflow_badge_style(workflow: str, pal: Dict[str, str]) -> Dict[str, str]:
    styles = {
        "qligfep": ("#DBEAFE", "#1D4ED8"),
        "qresfep": ("#EDE9FE", "#6D28D9"),
        "qabfe": ("#DCFCE7", "#15803D"),
        "qabfe_batch": ("#E0F2FE", "#0369A1"),
    }
    bg, fg = styles.get(workflow, (pal["badge_bg"], pal["badge_fg"]))
    return {
        "display": "inline-block",
        "padding": "2px 8px",
        "borderRadius": "999px",
        "fontSize": "11px",
        "fontWeight": "600",
        "backgroundColor": bg,
        "color": fg,
        "marginLeft": "8px",
        "whiteSpace": "nowrap",
    }


def render_dir_breadcrumbs(
    breadcrumbs: List[Dict[str, str]],
    *,
    theme: str = "light",
) -> List[Any]:
    """Render clickable breadcrumb buttons for ``md3-dir-breadcrumbs``."""
    mods = get_dash_modules()
    html = mods["html"]
    pal = _theme_palette(theme)

    crumb_nodes = []  # type: List[Any]
    for idx, crumb in enumerate(breadcrumbs):
        if idx > 0:
            crumb_nodes.append(
                html.Span(
                    "/",
                    style={"color": pal["muted"], "margin": "0 2px", "fontSize": "12px"},
                )
            )
        crumb_nodes.append(
            html.Button(
                crumb["label"],
                id={"type": DIR_CRUMB_TYPE, "index": crumb["path"]},
                n_clicks=0,
                type="button",
                className="md3-dir-crumb-btn",
                style={
                    "background": "transparent",
                    "border": "none",
                    "padding": "2px 6px",
                    "borderRadius": "4px",
                    "cursor": "pointer",
                    "fontSize": "12px",
                    "fontWeight": "600" if idx == len(breadcrumbs) - 1 else "500",
                    "color": pal["accent"] if idx == len(breadcrumbs) - 1 else pal["text"],
                },
            )
        )
    return crumb_nodes


def render_dir_bookmarks(
    bookmarks: List[Dict[str, str]],
    *,
    theme: str = "light",
) -> List[Any]:
    """Render Quick Bookmarks sidebar buttons for ``md3-dir-bookmarks``."""
    mods = get_dash_modules()
    html = mods["html"]
    pal = _theme_palette(theme)

    bookmark_nodes = []  # type: List[Any]
    for bm in bookmarks:
        bookmark_nodes.append(
            html.Button(
                [
                    html.Div(
                        bm["label"],
                        style={"fontWeight": "600", "fontSize": "13px", "color": pal["text"]},
                    ),
                    html.Div(
                        bm["subtitle"],
                        style={
                            "fontSize": "11px",
                            "color": pal["muted"],
                            "overflow": "hidden",
                            "textOverflow": "ellipsis",
                            "whiteSpace": "nowrap",
                        },
                    ),
                ],
                id={"type": DIR_BOOKMARK_TYPE, "index": bm["path"]},
                n_clicks=0,
                type="button",
                title=bm["path"],
                className="md3-dir-bookmark-btn",
                style={
                    "display": "block",
                    "width": "100%",
                    "textAlign": "left",
                    "padding": "8px 10px",
                    "marginBottom": "6px",
                    "border": "1px solid " + pal["border"],
                    "borderRadius": "6px",
                    "backgroundColor": pal["surface"],
                    "cursor": "pointer",
                },
            )
        )
    return bookmark_nodes


def render_dir_entries(
    entries: List[Dict[str, Any]],
    *,
    error: str = "",
    theme: str = "light",
) -> List[Any]:
    """Render clickable directory rows for ``md3-dir-entries``."""
    mods = get_dash_modules()
    html = mods["html"]
    pal = _theme_palette(theme)

    entry_nodes = []  # type: List[Any]
    for entry in entries:
        row_children = [
            html.Div(
                [
                    html.Span(
                        entry["name"] + ("/" if not entry["name"].endswith("/") else ""),
                        style={"fontWeight": "600", "fontSize": "13px", "color": pal["text"]},
                    ),
                    (
                        html.Span(
                            entry["badge"],
                            style=_workflow_badge_style(entry["workflow"], pal),
                        )
                        if entry["badge"]
                        else None
                    ),
                ],
                style={"display": "flex", "alignItems": "center", "flexWrap": "wrap"},
            ),
            (
                html.Div(
                    entry["subtitle"],
                    style={"fontSize": "11px", "color": pal["muted"], "marginTop": "2px"},
                )
                if entry["subtitle"]
                else None
            ),
        ]
        entry_nodes.append(
            html.Button(
                [c for c in row_children if c is not None],
                id={"type": DIR_ITEM_TYPE, "index": entry["path"]},
                n_clicks=0,
                type="button",
                title=entry["path"],
                className="md3-dir-item-btn",
                style={
                    "display": "block",
                    "width": "100%",
                    "textAlign": "left",
                    "padding": "8px 12px",
                    "marginBottom": "4px",
                    "border": "1px solid " + pal["border"],
                    "borderRadius": "6px",
                    "backgroundColor": pal["surface"],
                    "cursor": "pointer",
                },
            )
        )

    if not entry_nodes:
        empty_text = error or "No matching subdirectories"
        entry_nodes.append(
            html.Div(
                empty_text,
                style={
                    "padding": "24px",
                    "textAlign": "center",
                    "fontSize": "13px",
                    "color": pal["danger"] if error else pal["muted"],
                },
            )
        )
    return entry_nodes


def build_dir_browser_contents(
    *,
    current_path: str = "",
    filter_text: str = "",
    show_hidden: bool = False,
    theme: str = "light",
    start_dir: Optional[Union[str, Path]] = None,
) -> List[Any]:
    """Build inner modal card contents for ``md3-dir-modal`` (Dash 1.14 & 4.x compatible)."""
    mods = get_dash_modules()
    html = mods["html"]
    dcc = mods["dcc"]

    pal = _theme_palette(theme)
    listing = list_directory_entries(
        current_path,
        filter_text=filter_text,
        show_hidden=show_hidden,
    )
    bookmarks = get_quick_bookmarks(start_dir=start_dir)

    crumb_nodes = render_dir_breadcrumbs(listing["breadcrumbs"], theme=theme)
    bookmark_nodes = render_dir_bookmarks(bookmarks, theme=theme)
    entry_nodes = render_dir_entries(listing["entries"], error=listing["error"], theme=theme)

    cur_badge_node = (
        html.Span(
            listing["current_badge"],
            style=_workflow_badge_style(listing["current_workflow"], pal),
        )
        if listing["current_badge"]
        else None
    )

    header = html.Div(
        [
            html.Div(
                [
                    html.Span(
                        "Browse Q-FEP Project Directory",
                        style={"fontSize": "15px", "fontWeight": "700", "color": pal["text"]},
                    ),
                    cur_badge_node,
                ],
                style={"display": "flex", "alignItems": "center"},
            ),
            html.Button(
                "Close",
                id=DIR_CLOSE_BTN_ID,
                n_clicks=0,
                type="button",
                className="md3-dir-close-btn",
                style={
                    "padding": "4px 10px",
                    "borderRadius": "6px",
                    "border": "1px solid " + pal["border"],
                    "backgroundColor": "transparent",
                    "color": pal["text"],
                    "cursor": "pointer",
                    "fontSize": "12px",
                    "fontWeight": "600",
                },
            ),
        ],
        style={
            "display": "flex",
            "justifyContent": "space-between",
            "alignItems": "center",
            "padding": "12px 16px",
            "borderBottom": "1px solid " + pal["border"],
        },
    )

    toolbar = html.Div(
        [
            html.Button(
                "Up",
                id=DIR_UP_BTN_ID,
                n_clicks=0,
                type="button",
                disabled=(not bool(listing["parent_path"])),
                className="md3-dir-up-btn",
                style={
                    "padding": "6px 10px",
                    "borderRadius": "6px",
                    "border": "1px solid " + pal["border"],
                    "backgroundColor": pal["sidebar"],
                    "color": pal["text"] if listing["parent_path"] else pal["muted"],
                    "cursor": "pointer" if listing["parent_path"] else "not-allowed",
                    "fontSize": "12px",
                    "fontWeight": "600",
                    "marginRight": "8px",
                },
            ),
            html.Div(
                crumb_nodes,
                id=DIR_CRUMBS_ID,
                style={
                    "flex": "1",
                    "display": "flex",
                    "alignItems": "center",
                    "flexWrap": "wrap",
                    "padding": "4px 8px",
                    "borderRadius": "6px",
                    "border": "1px solid " + pal["border"],
                    "backgroundColor": pal["sidebar"],
                    "minHeight": "30px",
                },
            ),
            dcc.Input(
                id=DIR_FILTER_INPUT_ID,
                type="text",
                value=filter_text,
                placeholder="Filter folders...",
                style={
                    "marginLeft": "8px",
                    "width": "180px",
                    "padding": "6px 10px",
                    "borderRadius": "6px",
                    "border": "1px solid " + pal["border"],
                    "backgroundColor": pal["input_bg"],
                    "color": pal["text"],
                    "fontSize": "12px",
                },
            ),
        ],
        style={
            "display": "flex",
            "alignItems": "center",
            "padding": "10px 16px",
            "borderBottom": "1px solid " + pal["border"],
        },
    )

    body = html.Div(
        [
            html.Div(
                [
                    html.Div(
                        "Quick Bookmarks",
                        style={
                            "fontSize": "11px",
                            "fontWeight": "700",
                            "textTransform": "uppercase",
                            "letterSpacing": "0.04em",
                            "color": pal["muted"],
                            "marginBottom": "8px",
                        },
                    ),
                    html.Div(bookmark_nodes, id=DIR_BOOKMARKS_ID),
                ],
                style={
                    "width": "210px",
                    "flexShrink": "0",
                    "padding": "12px",
                    "borderRight": "1px solid " + pal["border"],
                    "backgroundColor": pal["sidebar"],
                    "overflowY": "auto",
                },
            ),
            html.Div(
                entry_nodes,
                id=DIR_ENTRIES_ID,
                style={
                    "flex": "1",
                    "padding": "12px",
                    "overflowY": "auto",
                    "minHeight": "260px",
                    "maxHeight": "380px",
                },
            ),
        ],
        style={"display": "flex", "flex": "1", "overflow": "hidden"},
    )

    footer_path = listing["current_path"]
    if listing["resolved_root"] and listing["resolved_root"] != listing["current_path"]:
        footer_note = "Selected: {0}  (auto-descends to {1})".format(
            listing["current_path"],
            Path(listing["resolved_root"]).name,
        )
    else:
        footer_note = listing["current_path"]

    footer = html.Div(
        [
            html.Div(
                footer_note,
                id=DIR_CURRENT_PATH_ID,
                title=footer_path,
                style={
                    "flex": "1",
                    "fontSize": "12px",
                    "color": pal["muted"],
                    "fontFamily": "monospace",
                    "overflow": "hidden",
                    "textOverflow": "ellipsis",
                    "whiteSpace": "nowrap",
                    "marginRight": "12px",
                },
            ),
            html.Button(
                "Select This Folder",
                id=DIR_SELECT_BTN_ID,
                n_clicks=0,
                type="button",
                className="md3-dir-select-btn",
                style={
                    "padding": "7px 14px",
                    "borderRadius": "6px",
                    "border": "none",
                    "backgroundColor": pal["accent"],
                    "color": pal["accent_fg"],
                    "cursor": "pointer",
                    "fontSize": "12px",
                    "fontWeight": "600",
                },
            ),
        ],
        style={
            "display": "flex",
            "alignItems": "center",
            "justifyContent": "space-between",
            "padding": "10px 16px",
            "borderTop": "1px solid " + pal["border"],
            "backgroundColor": pal["sidebar"],
        },
    )

    return [header, toolbar, body, footer]


def build_dir_browser_modal(
    *,
    current_path: str = "",
    is_open: bool = False,
    filter_text: str = "",
    show_hidden: bool = False,
    theme: str = "light",
    start_dir: Optional[Union[str, Path]] = None,
) -> Any:
    """Build the pure Dash HTML/CSS directory browser modal (``id='md3-dir-modal'``)."""
    mods = get_dash_modules()
    html = mods["html"]
    pal = _theme_palette(theme)

    card = html.Div(
        build_dir_browser_contents(
            current_path=current_path,
            filter_text=filter_text,
            show_hidden=show_hidden,
            theme=theme,
            start_dir=start_dir,
        ),
        id=DIR_CARD_ID,
        className="md3-dir-card",
        style={
            "width": "92vw",
            "maxWidth": "820px",
            "maxHeight": "80vh",
            "backgroundColor": pal["surface"],
            "border": "1px solid " + pal["border"],
            "borderRadius": "10px",
            "boxShadow": "0 20px 50px rgba(0, 0, 0, 0.35)",
            "display": "flex",
            "flexDirection": "column",
            "overflow": "hidden",
        },
    )

    return html.Div(
        [card],
        id=DIR_MODAL_ID,
        className="md3-dir-modal",
        style={
            "display": "flex" if is_open else "none",
            "position": "fixed",
            "top": "0",
            "left": "0",
            "right": "0",
            "bottom": "0",
            "zIndex": "1050",
            "backgroundColor": pal["backdrop"],
            "alignItems": "center",
            "justifyContent": "center",
            "padding": "16px",
        },
    )


__all__ = [
    "DIR_BOOKMARKS_ID",
    "DIR_BOOKMARK_TYPE",
    "DIR_CARD_ID",
    "DIR_CLOSE_BTN_ID",
    "DIR_CRUMBS_ID",
    "DIR_CRUMB_TYPE",
    "DIR_CURRENT_PATH_ID",
    "DIR_ENTRIES_ID",
    "DIR_FILTER_INPUT_ID",
    "DIR_ITEM_TYPE",
    "DIR_MODAL_ID",
    "DIR_SELECT_BTN_ID",
    "DIR_UP_BTN_ID",
    "build_dir_browser_contents",
    "build_dir_browser_modal",
    "get_quick_bookmarks",
    "list_directory_entries",
    "render_dir_bookmarks",
    "render_dir_breadcrumbs",
    "render_dir_entries",
]
