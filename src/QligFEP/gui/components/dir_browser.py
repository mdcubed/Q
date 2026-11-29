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
from .hints import with_hint
from .icons import icon_button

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
    "qabfe": "Q-ABFE",
    "qabfe_batch": "Q-ABFE Batch",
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
    if "run_manifest.json" in files or "abfe_results.json" in files or "neq_abfe_results.json" in files:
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
        return "qabfe", "Q-ABFE", "Q-ABFE run directory"
    if "water" in subdirs and "complex" in subdirs:
        return "qabfe", "Q-ABFE", "water + complex"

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
                return "qabfe_batch", "Q-ABFE Batch", "Contains multiple Q-ABFE targets"
    if qabfe_hits == 1:
        return "qabfe", "Q-ABFE", "Auto-descends to Q-ABFE target"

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


_WORKFLOW_BADGE_LABELS = {
    "qligfep": "QligFEP",
    "qresfep": "QresFEP",
    "qabfe": "Q-ABFE",
    "qabfe_batch": "Q-ABFE Batch",
}


def _badge_text(badge: str) -> str:
    """Normalise visible product names inside workflow badges (QABFE -> Q-ABFE)."""
    return str(badge or "").replace("Q-ABFE", "Q-ABFE")


def render_dir_breadcrumbs(
    breadcrumbs: List[Dict[str, str]],
    *,
    theme: str = "light",
) -> List[Any]:
    """Render clickable breadcrumb buttons for ``md3-dir-breadcrumbs`` (token-styled via CSS)."""
    mods = get_dash_modules()
    html = mods["html"]

    crumb_nodes = []  # type: List[Any]
    for idx, crumb in enumerate(breadcrumbs):
        if idx > 0:
            crumb_nodes.append(html.Span("/", className="md3-dir-crumb-sep"))
        is_last = idx == len(breadcrumbs) - 1
        crumb_nodes.append(
            with_hint(
                html.Button(
                    crumb["label"],
                    id={"type": DIR_CRUMB_TYPE, "index": crumb["path"]},
                    n_clicks=0,
                    type="button",
                    className="md3-dir-crumb-btn",
                    style={"fontWeight": "700"} if is_last else {},
                ),
                "browser.crumb",
                text=crumb["path"],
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

    bookmark_nodes = []  # type: List[Any]
    for bm in bookmarks:
        bookmark_nodes.append(
            with_hint(
                html.Button(
                    [
                        html.Span(
                            [
                                html.Span(bm["label"], style={"fontWeight": "700"}),
                                html.Span(bm["subtitle"], className="md3-dir-bookmark-sub"),
                            ],
                            className="md3-dir-name",
                        )
                    ],
                    id={"type": DIR_BOOKMARK_TYPE, "index": bm["path"]},
                    n_clicks=0,
                    type="button",
                    className="md3-dir-bookmark-btn",
                    style={"minHeight": "40px"},
                ),
                "browser.bookmark",
                text=bm["path"],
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

    entry_nodes = []  # type: List[Any]
    for entry in entries:
        name = entry["name"] + ("/" if not entry["name"].endswith("/") else "")
        label = [
            html.Span("\U0001F4C1", className="md3-dir-icon", **{"aria-hidden": "true"}),
            html.Span(
                [
                    html.Span(name, style={"fontWeight": "700"}),
                    html.Span(entry["subtitle"], className="md3-dir-bookmark-sub")
                    if entry.get("subtitle")
                    else None,
                ],
                className="md3-dir-name",
            ),
        ]
        if entry.get("badge"):
            label.append(html.Span(_badge_text(entry["badge"]), className="md3-dir-badge is-workflow"))
        entry_nodes.append(
            with_hint(
                html.Button(
                    [c for c in label if c is not None],
                    id={"type": DIR_ITEM_TYPE, "index": entry["path"]},
                    n_clicks=0,
                    type="button",
                    className="md3-dir-item-btn",
                ),
                text=entry["path"],
            )
        )

    if not entry_nodes:
        empty_text = error or "No matching subdirectories"
        entry_nodes.append(
            html.Div(
                empty_text,
                className="md3-dir-error" if error else "md3-caption",
                style={"padding": "24px", "textAlign": "center"},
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
    """Build inner dialog contents for ``md3-dir-modal`` (Dash 1.14 & 4.x compatible)."""
    mods = get_dash_modules()
    html = mods["html"]
    dcc = mods["dcc"]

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
        html.Span(_badge_text(listing["current_badge"]), className="md3-dir-badge is-workflow")
        if listing["current_badge"]
        else None
    )

    header = html.Div(
        [
            html.Div(
                [h for h in (html.H3("Open Project Folder"), cur_badge_node) if h is not None],
                style={"display": "flex", "alignItems": "center", "gap": "12px"},
            ),
            with_hint(
                html.Button(
                    "Close",
                    id=DIR_CLOSE_BTN_ID,
                    n_clicks=0,
                    type="button",
                    className="md3-btn-ghost md3-dir-close-btn",
                    **{"data-md3-close": "true"},
                ),
                "browser.close",
            ),
        ],
        className="md3-modal-header",
    )

    toolbar = html.Div(
        [
            with_hint(
                html.Button(
                    "Up",
                    id=DIR_UP_BTN_ID,
                    n_clicks=0,
                    type="button",
                    disabled=(not bool(listing["parent_path"])),
                    className="md3-btn-secondary md3-dir-up-btn",
                ),
                "browser.parent",
            ),
            html.Div(crumb_nodes, id=DIR_CRUMBS_ID, className="md3-dir-crumbs", style={"flex": "1"}),
            dcc.Input(
                id=DIR_FILTER_INPUT_ID,
                type="text",
                value=filter_text,
                placeholder="Filter folders",
                className="md3-input",
                style={"width": "200px"},
            ),
        ],
        style={
            "display": "flex",
            "alignItems": "center",
            "gap": "8px",
            "padding": "8px 16px",
            "borderBottom": "1px solid var(--divider)",
        },
    )

    body = html.Div(
        [
            html.Div(
                [
                    html.Div("Quick Bookmarks", className="md3-section-index-title"),
                    html.Div(bookmark_nodes, id=DIR_BOOKMARKS_ID),
                ],
                className="md3-dir-sidebar",
            ),
            html.Div(entry_nodes, id=DIR_ENTRIES_ID, className="md3-dir-main md3-dir-list"),
        ],
        className="md3-dir-modal-body",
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
            with_hint(
                html.Div(
                    footer_note,
                    id=DIR_CURRENT_PATH_ID,
                    className="md3-dir-path",
                    style={"flex": "1", "overflow": "hidden", "textOverflow": "ellipsis", "whiteSpace": "nowrap"},
                ),
                text=footer_path,
            ),
            html.Button(
                "Select This Folder",
                id=DIR_SELECT_BTN_ID,
                n_clicks=0,
                type="button",
                className="md3-btn md3-dir-select-btn",
            ),
        ],
        className="md3-dir-modal-footer",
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
    """Build the pure Dash HTML/CSS directory browser dialog (``id='md3-dir-modal'``)."""
    mods = get_dash_modules()
    html = mods["html"]

    card = html.Div(
        build_dir_browser_contents(
            current_path=current_path,
            filter_text=filter_text,
            show_hidden=show_hidden,
            theme=theme,
            start_dir=start_dir,
        ),
        id=DIR_CARD_ID,
        className="md3-modal md3-dir-card",
        role="dialog",
        **{"aria-label": "Open project folder"},
    )

    return html.Div(
        [card],
        id=DIR_MODAL_ID,
        className="md3-modal-backdrop md3-dir-backdrop",
        style={"display": "flex" if is_open else "none"},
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
