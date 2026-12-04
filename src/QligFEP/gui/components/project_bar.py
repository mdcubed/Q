"""Single 56 px white top bar, project switcher, 2 px progress line, and Jobs & Logs drawer."""

import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

from .. import get_dash_modules, tool_logo_data_uri
from .hints import with_hint
from .icons import ICON_COLOR_HEADING, ICON_COLOR_PRIMARY, icon_button, render_icon

_METHOD_TITLES = {
    "qligfep": "QligFEP",
    "qresfep": "QresFEP",
    "qabfe": "Q-ABFE",
}

_WORKFLOW_LABELS = {
    "qligfep": "QligFEP",
    "qresfep": "QresFEP",
    "qabfe": "Q-ABFE",
    "qabfe_batch": "Q-ABFE Batch",
}

TOPBAR_ID = "md3-topbar"
PROJECT_SWITCHER_ID = "md3-project-switcher"
PROJECT_SWITCHER_BTN_ID = "md3-project-switcher-btn"
PROJECT_NAME_ID = "md3-project-name"
WORKFLOW_PILL_ID = "md3-workflow-pill"
SWITCHER_RECENTS_ID = "md3-switcher-recents"
SWITCHER_RECENT_TYPE = "md3-switcher-recent"
SWITCHER_OPEN_BTN_ID = "md3-switcher-open-btn"
SWITCHER_NEW_BTN_ID = "md3-switcher-new-btn"
SWITCHER_RELOAD_BTN_ID = "md3-switcher-reload-btn"
SWITCHER_EXPORT_REPORT_BTN_ID = "md3-switcher-export-report-btn"
SWITCHER_EXP_DATA_BTN_ID = "md3-switcher-exp-data-btn"
SWITCHER_CLOSE_BTN_ID = "md3-switcher-close-btn"

MODE_SWITCH_WRAP_ID = "md3-mode-switch-wrap"
MODE_SWITCH_ID = "md3-mode-switch"

JOBS_BTN_ID = "md3-jobs-btn"
JOBS_COUNT_ID = "md3-jobs-count"
JOBS_SPINNER_ID = "md3-jobs-spinner"
JOBS_DRAWER_ID = "md3-jobs-drawer"
JOBS_CLOSE_BTN_ID = "md3-jobs-close-btn"
JOBS_LIST_ID = "md3-jobs-list"
JOB_LOG_PRE_ID = "md3-job-log-pre"
JOB_STATUS_SUMMARY_ID = "md3-job-status-summary"

SETTINGS_BTN_ID = "md3-settings-btn"

HELP_MENU_ID = "md3-help-menu"
HELP_BTN_ID = "md3-help-btn"
HELP_HINTS_CHECK_ID = "md3-hover-hints-toggle"
HELP_DOCS_BTN_ID = "md3-help-docs-btn"
HELP_TUTORIALS_BTN_ID = "md3-help-tutorials-btn"
HELP_CITE_BTN_ID = "md3-help-cite-btn"
HELP_ABOUT_BTN_ID = "md3-help-about-btn"

PROGRESS_LINE_ID = "md3-progress-line"
PROGRESS_LINE_FILL_ID = "md3-progress-line-fill"


def detect_project_layout(project_dir: Optional[Union[str, Path]]) -> Dict[str, Any]:
    """Safely inspect ``project_dir`` for QligFEP, QresFEP, or Q-ABFE layouts.

    Delegates to :func:`QligFEP.project.discover_project` when available (preserving
    ``resolved_root`` auto-descent into ``4_fep/``, ``legs/``, or batch parents), with
    a pure-stdlib fallback. Never raises on missing or partial paths.
    """
    if not project_dir:
        return {
            "exists": False,
            "path": "",
            "resolved_root": "",
            "workflow": "unknown",
            "has_manifest": False,
            "summary": "No project directory selected",
        }

    root = Path(project_dir).expanduser()
    if not root.exists():
        return {
            "exists": False,
            "path": str(root),
            "resolved_root": str(root),
            "workflow": "unknown",
            "has_manifest": False,
            "summary": f"Path not found: {root}",
        }

    manifest_path = root / "qfep_project.json"
    has_manifest = manifest_path.is_file()

    try:
        from QligFEP.project import discover_project

        disc = discover_project(root)
        wf = str(disc.get("workflow") or "unknown")
        resolved = str(disc.get("resolved_root") or root)
        proto = disc.get("protocol")
        lbl = _WORKFLOW_LABELS.get(wf, wf.upper() if wf != "unknown" else "Directory")
        if resolved != str(root) and wf != "unknown":
            summary = f"Detected {lbl} ({proto or 'eq'}) via {Path(resolved).name}/"
        elif wf != "unknown":
            summary = f"Detected {lbl} ({proto or 'eq'})"
        elif has_manifest:
            summary = f"Loaded qfep_project.json ({wf})"
        else:
            summary = f"Directory ready ({root.name})"
        return {
            "exists": True,
            "path": str(root),
            "resolved_root": resolved,
            "workflow": wf,
            "protocol": proto,
            "has_manifest": has_manifest,
            "summary": summary,
        }
    except Exception:
        pass

    if has_manifest:
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            manifest = {}
        workflow = str(manifest.get("workflow", "unknown"))
        return {
            "exists": True,
            "path": str(root),
            "resolved_root": str(root),
            "workflow": workflow,
            "has_manifest": True,
            "summary": f"Loaded qfep_project.json ({workflow})",
        }

    if (root / "1.water").is_dir() and (root / "2.protein").is_dir():
        return {
            "exists": True,
            "path": str(root),
            "resolved_root": str(root),
            "workflow": "qligfep",
            "has_manifest": False,
            "summary": "Detected QligFEP directory (1.water + 2.protein)",
        }

    if (root / "4_fep").is_dir() and (
        (root / "4_fep" / "1.water").is_dir() or (root / "4_fep" / "2.protein").is_dir()
    ):
        return {
            "exists": True,
            "path": str(root),
            "resolved_root": str(root / "4_fep"),
            "workflow": "qligfep",
            "has_manifest": False,
            "summary": "Detected QligFEP via 4_fep/",
        }

    if (root / "protein").is_dir() and (root / "tripeptide").is_dir():
        return {
            "exists": True,
            "path": str(root),
            "resolved_root": str(root),
            "workflow": "qresfep",
            "has_manifest": False,
            "summary": "Detected QresFEP directory (protein + tripeptide)",
        }

    if (root / "run_manifest.json").is_file() or (root / "abfe_results.json").is_file():
        return {
            "exists": True,
            "path": str(root),
            "resolved_root": str(root),
            "workflow": "qabfe",
            "has_manifest": False,
            "summary": "Detected Q-ABFE run directory",
        }

    if (root / "water").is_dir() and (root / "complex").is_dir():
        return {
            "exists": True,
            "path": str(root),
            "resolved_root": str(root),
            "workflow": "qabfe",
            "has_manifest": False,
            "summary": "Detected Q-ABFE legs (water + complex)",
        }

    return {
        "exists": True,
        "path": str(root),
        "resolved_root": str(root),
        "workflow": "unknown",
        "has_manifest": False,
        "summary": f"Directory ready ({root.name})",
    }


def _has_matching_file(root: Path, filenames: Sequence[str], suffixes: Sequence[str] = ()) -> bool:
    """Bounded filesystem walk checking for result outputs without parsing."""
    if not root.is_dir():
        return False
    fname_set = set(filenames)
    try:
        for _dirpath, _dirnames, files in os.walk(str(root)):
            for fname in files:
                if fname in fname_set:
                    return True
                if suffixes and any(fname.endswith(suf) for suf in suffixes):
                    return True
                if fname.startswith("neq_") and fname.endswith(".log"):
                    return True
    except OSError:
        return False
    return False


def project_has_results(project_info: Optional[Union[Dict[str, Any], str, Path]]) -> bool:
    """Return True when ``project_info`` has finished/partial FEP results on disk."""
    if not project_info:
        return False
    if isinstance(project_info, (str, Path)):
        info = detect_project_layout(project_info)
    else:
        info = dict(project_info)
    if not info.get("exists"):
        return False
    resolved_str = str(info.get("resolved_root") or info.get("path") or "")
    if not resolved_str:
        return False
    root = Path(resolved_str)
    if not root.is_dir():
        return False

    wf = str(info.get("workflow") or "unknown").lower()
    if wf == "qligfep":
        return any(
            _has_matching_file(
                root / leg,
                ("qfep.out", "foreign_bar.json", "energies.npz"),
                suffixes=(".fhe",),
            )
            for leg in ("1.water", "2.protein")
        )
    if wf == "qresfep":
        return any(
            _has_matching_file(
                root / leg,
                ("qfep.out", "foreign_bar.json", "energies.npz"),
                suffixes=(".fhe",),
            )
            for leg in ("protein", "tripeptide", "holo", "apo")
        )
    if wf in ("qabfe", "qabfe_batch"):
        return _has_matching_file(
            root,
            ("abfe_results.json", "neq_abfe_results.json", "qfep.out", "foreign_bar.json"),
            suffixes=(".work", ".fhe"),
        )
    return False


def workflow_pill_text(layout_info: Optional[Dict[str, Any]]) -> str:
    """Format a compact ``method · protocol`` badge label from ``detect_project_layout``."""
    info = layout_info or {}
    wf = str(info.get("workflow") or "unknown")
    if wf == "unknown":
        return "No Workspace" if not info.get("path") else "Unclassified"
    lbl = _WORKFLOW_LABELS.get(wf, wf.upper())
    proto = info.get("protocol")
    return f"{lbl} \u00b7 {str(proto).upper()}" if proto else lbl


def render_switcher_recents(
    recent_entries: Optional[Sequence[Dict[str, Any]]] = None,
) -> List[Any]:
    """Render up to 8 recent-project menu entries for the top-bar Project Switcher."""
    html = get_dash_modules()["html"]
    entries = list(recent_entries or [])[:8]
    if not entries:
        return [
            html.Div(
                "No recent projects",
                className="md3-caption",
                style={"padding": "6px 12px"},
            )
        ]
    items = []  # type: List[Any]
    for entry in entries:
        p = str(entry.get("path") or "")
        if not p:
            continue
        name = str(entry.get("name") or Path(p).name or p)
        badge = str(entry.get("method_badge") or "Project")
        items.append(
            with_hint(
                html.Button(
                    [
                        html.Span(name, className="md3-switcher-recent-name"),
                        html.Span(badge, className="md3-menu-badge"),
                    ],
                    id={"type": SWITCHER_RECENT_TYPE, "index": p},
                    n_clicks=0,
                    type="button",
                    className="md3-menu-item",
                ),
                text=p,
            )
        )
    return items


def build_topbar(
    *,
    project_path: str = "",
    project_info: Optional[Dict[str, Any]] = None,
    mode: str = "analyze",
    in_workspace: bool = False,
    jobs: Optional[Sequence[Dict[str, Any]]] = None,
    recent_entries: Optional[Sequence[Dict[str, Any]]] = None,
) -> Any:
    """Build the single 56 px white top bar (§3.1)."""
    dash_mods = get_dash_modules()
    dcc = dash_mods["dcc"]
    html = dash_mods["html"]

    layout_info = dict(project_info) if project_info else detect_project_layout(project_path)
    resolved_path = str(layout_info.get("path") or project_path or "")
    proj_name = Path(resolved_path).name or resolved_path or "No Project"
    mode_val = "setup" if str(mode or "").strip().lower() == "setup" else "analyze"

    job_list = list(jobs or [])
    active_count = sum(1 for j in job_list if j.get("status") in ("PENDING", "RUNNING"))
    badge_count = active_count if active_count else len(job_list)

    sep = html.Div(className="md3-menu-sep")

    project_switcher = html.Div(
        id=PROJECT_SWITCHER_ID,
        className="md3-menu md3-switcher",
        style={"display": "inline-block" if in_workspace else "none"},
        children=[
            with_hint(
                html.Button(
                    id=PROJECT_SWITCHER_BTN_ID,
                    n_clicks=0,
                    type="button",
                    className="md3-switcher-trigger",
                    **{"aria-label": "Project menu"},
                    children=[
                        render_icon("folder", size=15, color=ICON_COLOR_PRIMARY),
                        html.Span(proj_name, id=PROJECT_NAME_ID, className="md3-switcher-name"),
                        html.Span(
                            workflow_pill_text(layout_info),
                            id=WORKFLOW_PILL_ID,
                            className="md3-workflow-pill",
                        ),
                        render_icon("chevron_down", size=14, color=ICON_COLOR_PRIMARY),
                    ],
                ),
                "topbar.switcher",
                text=(resolved_path if resolved_path else None),
            ),
            html.Div(
                className="md3-menu-panel md3-switcher-panel",
                children=[
                    html.Div("Recent Projects", className="md3-menu-section-title"),
                    html.Div(
                        id=SWITCHER_RECENTS_ID,
                        children=render_switcher_recents(recent_entries),
                    ),
                    sep,
                    html.Button(
                        "Open Project",
                        id=SWITCHER_OPEN_BTN_ID,
                        n_clicks=0,
                        type="button",
                        className="md3-menu-item",
                    ),
                    html.Button(
                        "New Project",
                        id=SWITCHER_NEW_BTN_ID,
                        n_clicks=0,
                        type="button",
                        className="md3-menu-item",
                    ),
                    html.Button(
                        "Reload from Disk",
                        id=SWITCHER_RELOAD_BTN_ID,
                        n_clicks=0,
                        type="button",
                        className="md3-menu-item",
                    ),
                    html.Button(
                        "Export Report",
                        id=SWITCHER_EXPORT_REPORT_BTN_ID,
                        n_clicks=0,
                        type="button",
                        className="md3-menu-item",
                    ),
                    html.Button(
                        "Experimental Data",
                        id=SWITCHER_EXP_DATA_BTN_ID,
                        n_clicks=0,
                        type="button",
                        className="md3-menu-item",
                    ),
                    html.Div(className="md3-menu-sep"),
                    html.Button(
                        "Close Project",
                        id=SWITCHER_CLOSE_BTN_ID,
                        n_clicks=0,
                        type="button",
                        className="md3-menu-item",
                    ),
                ],
            ),
        ],
    )

    mode_switch_wrap = html.Div(
        id=MODE_SWITCH_WRAP_ID,
        style={"display": "inline-flex" if in_workspace else "none", "alignItems": "center"},
        children=[
            dcc.RadioItems(
                id=MODE_SWITCH_ID,
                className="md3-segmented",
                options=[
                    {"label": "Setup", "value": "setup"},
                    {"label": "Results", "value": "analyze"},
                ],
                value=mode_val,
            )
        ],
    )

    jobs_btn = with_hint(
        html.Button(
            id=JOBS_BTN_ID,
            n_clicks=0,
            type="button",
            className="md3-btn-ghost md3-jobs-btn" + (" is-active" if active_count else ""),
            **{"aria-label": "Jobs and Logs"},
            children=[
                html.Span(
                    id=JOBS_SPINNER_ID,
                    className="md3-spinner",
                    style={"display": "inline-block" if active_count else "none"},
                    **{"aria-hidden": "true"},
                ),
                render_icon("jobs", size=16, color=ICON_COLOR_PRIMARY),
                html.Span("Jobs"),
                html.Span(
                    str(badge_count) if badge_count else "",
                    id=JOBS_COUNT_ID,
                    className="md3-jobs-count",
                    style={"display": "inline-flex" if badge_count else "none"},
                ),
            ],
        ),
        "topbar.jobs",
    )

    settings_btn = icon_button(
        SETTINGS_BTN_ID,
        "settings",
        aria_label="Settings",
        hint_key="topbar.settings",
        className="md3-icon-btn",
        size=18,
        color=ICON_COLOR_HEADING,
    )

    help_menu = html.Div(
        id=HELP_MENU_ID,
        className="md3-menu md3-help-menu",
        children=[
            icon_button(
                HELP_BTN_ID,
                "help",
                aria_label="Help",
                hint_key="topbar.help",
                className="md3-icon-btn",
                size=18,
                color=ICON_COLOR_HEADING,
            ),
            html.Div(
                className="md3-menu-panel md3-menu-panel-right",
                children=[
                    with_hint(
                        html.Div(
                            className="md3-menu-check-row",
                            children=[
                                dcc.Checklist(
                                    id=HELP_HINTS_CHECK_ID,
                                    className="md3-checklist",
                                    options=[{"label": "Hover hints", "value": "on"}],
                                    value=["on"],
                                )
                            ],
                        ),
                        "topbar.hover_hints",
                    ),
                    html.Div(className="md3-menu-sep"),
                    html.Button(
                        "Documentation",
                        id=HELP_DOCS_BTN_ID,
                        n_clicks=0,
                        type="button",
                        className="md3-menu-item",
                    ),
                    html.Button(
                        "Tutorials",
                        id=HELP_TUTORIALS_BTN_ID,
                        n_clicks=0,
                        type="button",
                        className="md3-menu-item",
                    ),
                    html.Button(
                        "Cite Q-FEP",
                        id=HELP_CITE_BTN_ID,
                        n_clicks=0,
                        type="button",
                        className="md3-menu-item",
                    ),
                    html.Button(
                        "About",
                        id=HELP_ABOUT_BTN_ID,
                        n_clicks=0,
                        type="button",
                        className="md3-menu-item",
                    ),
                ],
            ),
        ],
    )

    return html.Header(
        id=TOPBAR_ID,
        className="md3-topbar",
        children=[
            html.Div(
                className="md3-canvas md3-topbar-inner",
                children=[
                    html.Div(
                        className="md3-topbar-left",
                        children=[
                            with_hint(
                                html.Button(
                                    id="md3-lockup-home-btn",
                                    n_clicks=0,
                                    type="button",
                                    className="md3-lockup-btn",
                                    **{"aria-label": "Q-FEP Home"},
                                    children=[
                                        html.Img(
                                            id="md3-qfep-logo",
                                            src=tool_logo_data_uri("qfep", "lockup", "light"),
                                            alt="Q-FEP",
                                            className="md3-qfep-lockup",
                                        ),
                                        html.Img(
                                            id="md3-qfep-mark-logo",
                                            src=tool_logo_data_uri("qfep", "mark", "light"),
                                            alt="Q-FEP",
                                            className="md3-qfep-mark",
                                        ),
                                    ],
                                ),
                                "topbar.home",
                            ),
                            project_switcher,
                        ],
                    ),
                    html.Div(
                        className="md3-topbar-right",
                        children=[
                            mode_switch_wrap,
                            jobs_btn,
                            settings_btn,
                            help_menu,
                        ],
                    ),
                ],
            )
        ],
    )


def build_progress_line(*, is_active: bool = False, pct: int = 0) -> Any:
    """Build the 2 px progress indicator sitting directly under the top bar."""
    html = get_dash_modules()["html"]
    width_pct = max(4, min(100, int(pct)))
    return html.Div(
        id=PROGRESS_LINE_ID,
        className="md3-progress-line",
        style={"display": "block" if is_active else "none"},
        children=[
            html.Div(
                id=PROGRESS_LINE_FILL_ID,
                className="md3-progress-line-fill",
                style={"width": f"{width_pct}%"},
            )
        ],
    )


def render_jobs_list(jobs: Optional[Sequence[Dict[str, Any]]] = None) -> List[Any]:
    """Render job progress cards (elapsed, ETA, equivalent CLI command) for the Jobs drawer."""
    html = get_dash_modules()["html"]
    job_list = list(jobs or [])
    if not job_list:
        return [
            html.Div(
                "No background jobs recorded in this session.",
                className="md3-caption",
                style={"padding": "8px 0"},
            )
        ]

    cards = []  # type: List[Any]
    for job in job_list[:15]:
        status = str(job.get("status") or "PENDING").upper()
        if status == "COMPLETED":
            pill_cls = "md3-status-pill is-good"
            pill_txt = "\u25cf Completed"
        elif status in ("RUNNING", "PENDING"):
            pill_cls = "md3-status-pill is-fair"
            pill_txt = "\u25b2 Running" if status == "RUNNING" else "\u25cb Pending"
        else:
            pill_cls = "md3-status-pill is-bad"
            pill_txt = "\u2715 Failed" if status == "FAILED" else "\u2715 Cancelled"

        pct = int(round(float(job.get("progress_pct") or 0.0)))
        elapsed = float(job.get("elapsed_s") or 0.0)
        eta_txt = str(job.get("eta_formatted") or "\u2014")
        step_lbl = str(job.get("step_label") or "")
        meta = job.get("metadata") or {}
        cli_cmd = str(meta.get("cli_command") or job.get("command") or "")

        card_children = [
            html.Div(
                className="md3-job-item-head",
                children=[
                    html.Strong(str(job.get("name") or "Job")),
                    html.Span(pill_txt, className=pill_cls),
                ],
            ),
            html.Div(
                f"{pct}% \u00b7 Elapsed {elapsed:.1f}s \u00b7 ETA {eta_txt}"
                + (f" \u00b7 {step_lbl}" if step_lbl else ""),
                className="md3-caption md3-num",
            ),
        ]
        if cli_cmd:
            card_children.append(html.Pre(cli_cmd, className="md3-copy-block md3-job-cli"))
        cards.append(html.Div(className="md3-job-item", children=card_children))
    return cards


def build_jobs_drawer(
    *,
    logs: Optional[Sequence[str]] = None,
    jobs: Optional[Sequence[Dict[str, Any]]] = None,
    is_open: bool = False,
) -> Any:
    """Build the right-side Jobs & Logs slide-over drawer (§3.1)."""
    html = get_dash_modules()["html"]
    log_lines = list(logs or [])
    job_list = list(jobs or [])
    status_line = (
        f"Active/Recent Jobs: {len(job_list)}"
        if job_list
        else "Idle \u00b7 Background loads & exports appear here"
    )
    pre_text = "\n".join(log_lines) if log_lines else "[Q-FEP GUI] Waiting for job output."

    return html.Aside(
        id=JOBS_DRAWER_ID,
        className="md3-drawer md3-jobs-drawer" + (" is-open" if is_open else ""),
        role="dialog",
        **{"aria-label": "Jobs and Logs"},
        children=[
            html.Div(
                className="md3-drawer-header",
                children=[
                    html.Div(
                        children=[
                            html.H3("Jobs & Logs", style={"margin": "0"}),
                            html.Span(status_line, id=JOB_STATUS_SUMMARY_ID, className="md3-caption"),
                        ]
                    ),
                    icon_button(
                        JOBS_CLOSE_BTN_ID,
                        "close",
                        aria_label="Close jobs drawer",
                        hint_key="modal.close",
                        className="md3-icon-btn",
                        color=ICON_COLOR_HEADING,
                        **{"data-md3-close": "true"},
                    ),
                ],
            ),
            html.Div(
                className="md3-drawer-body",
                children=[
                    html.Div(id="md3-jobs-feedback", className="md3-caption", style={"marginBottom": "8px"}),
                    html.Div(id=JOBS_LIST_ID, children=render_jobs_list(job_list)),
                    html.H4("Job Logs", className="md3-subhead", style={"marginTop": "16px"}),
                    html.Pre(pre_text, id=JOB_LOG_PRE_ID, className="md3-log-pre"),
                ],
            ),
        ],
    )


__all__ = [
    "HELP_ABOUT_BTN_ID",
    "HELP_BTN_ID",
    "HELP_CITE_BTN_ID",
    "HELP_DOCS_BTN_ID",
    "HELP_HINTS_CHECK_ID",
    "HELP_MENU_ID",
    "HELP_TUTORIALS_BTN_ID",
    "JOBS_BTN_ID",
    "JOBS_CLOSE_BTN_ID",
    "JOBS_COUNT_ID",
    "JOBS_DRAWER_ID",
    "JOBS_LIST_ID",
    "JOBS_SPINNER_ID",
    "JOB_LOG_PRE_ID",
    "JOB_STATUS_SUMMARY_ID",
    "MODE_SWITCH_ID",
    "MODE_SWITCH_WRAP_ID",
    "PROGRESS_LINE_FILL_ID",
    "PROGRESS_LINE_ID",
    "PROJECT_NAME_ID",
    "PROJECT_SWITCHER_BTN_ID",
    "PROJECT_SWITCHER_ID",
    "SETTINGS_BTN_ID",
    "SWITCHER_CLOSE_BTN_ID",
    "SWITCHER_EXPORT_REPORT_BTN_ID",
    "SWITCHER_EXP_DATA_BTN_ID",
    "SWITCHER_NEW_BTN_ID",
    "SWITCHER_OPEN_BTN_ID",
    "SWITCHER_RECENTS_ID",
    "SWITCHER_RECENT_TYPE",
    "SWITCHER_RELOAD_BTN_ID",
    "TOPBAR_ID",
    "WORKFLOW_PILL_ID",
    "build_jobs_drawer",
    "build_progress_line",
    "build_topbar",
    "detect_project_layout",
    "project_has_results",
    "render_jobs_list",
    "render_switcher_recents",
    "workflow_pill_text",
]
