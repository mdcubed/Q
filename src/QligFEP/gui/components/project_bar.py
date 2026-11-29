"""Workspace Context Bar, workflow status pill, progress/ETA banner, and bottom activity dock."""

import json
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Union

from .. import get_dash_modules, tool_logo_data_uri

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


def workflow_pill_text(layout_info: Dict[str, Any]) -> str:
    """Format a compact CryoSPARC-style status pill label from ``detect_project_layout``."""
    wf = str(layout_info.get("workflow") or "unknown")
    if wf == "unknown":
        return "No Workspace Loaded" if not layout_info.get("path") else "Unclassified Folder"
    lbl = _WORKFLOW_LABELS.get(wf, wf.upper())
    proto = layout_info.get("protocol")
    return f"{lbl} · {str(proto).upper()}" if proto else lbl


def build_project_bar(
    *,
    theme: str = "light",
    project_path: str = "",
    mode: str = "analyze",
    hpc_tier: str = "offline",
    log_count: int = 0,
    method: str = "qligfep",
) -> Any:
    """Build the 48 px sticky workspace bar.

    Left → right: active method mark (40 px), underline tool tabs (QligFEP · QresFEP ·
    Q-ABFE · Cluster Profiles), project path input, ``Browse``, ``Load Project`` (the only
    primary button here), the detected-project chip (summary on hover) and the single
    ``Setup / Analyze`` segmented switch (``md3-mode-switch``). The Light / Dark switch and
    HPC badge live in the header; ``hpc_tier`` and ``log_count`` are kept for API stability.
    """
    dash_mods = get_dash_modules()
    dcc = dash_mods["dcc"]
    html = dash_mods["html"]

    method_key = method if method in _METHOD_TITLES else "qligfep"
    layout_info = detect_project_layout(project_path)
    mode_val = "setup" if str(mode or "").strip().lower() == "setup" else "analyze"
    tone = "dark" if theme == "dark" else "light"

    tabs = []
    for tab in ("qligfep", "qresfep", "qabfe", "cluster"):
        label = _METHOD_TITLES.get(tab, "Cluster Profiles")
        tabs.append(
            html.Button(
                label,
                id=f"md3-tool-tab-{tab}",
                n_clicks=0,
                className="md3-tool-tab is-active" if tab == method_key else "md3-tool-tab",
                title=(
                    "Open Cluster Profiles & Scheduler settings"
                    if tab == "cluster"
                    else f"Switch the workspace to {label}"
                ),
            )
        )

    return html.Div(
        id="md3-project-bar",
        className="md3-workspace-bar md3-project-bar",
        children=[
            html.Img(
                id="md3-context-logo",
                src=tool_logo_data_uri(method_key, "mark", tone),
                alt="",
                className="md3-context-logo",
                style={"width": "40px", "height": "40px", "flexShrink": "0"},
            ),
            html.Span(_METHOD_TITLES[method_key], id="md3-context-method", className="md3-sr-only"),
            html.Nav(tabs, className="md3-tool-tabs", **{"aria-label": "Tools"}),
            html.Div(className="md3-bar-sep"),
            dcc.Input(
                id="md3-project-input",
                type="text",
                value=project_path,
                placeholder="Project folder path",
                className="md3-input md3-context-path",
            ),
            html.Button(
                "Browse",
                id="md3-browse-project-btn",
                n_clicks=0,
                className="md3-btn-secondary",
                title="Open the folder browser with Demo Data and Tutorial bookmarks",
            ),
            html.Button(
                "Load Project",
                id="md3-load-project-btn",
                n_clicks=0,
                className="md3-btn",
                title="Load or reload the project folder and auto-detect its method",
            ),
            html.Div(
                className="md3-chip-wrap",
                tabIndex="0",
                children=[
                    html.Span(
                        workflow_pill_text(layout_info),
                        id="md3-workflow-pill",
                        className="md3-workflow-pill",
                    ),
                    html.Span(
                        layout_info["summary"],
                        id="md3-project-summary",
                        className="md3-project-summary",
                    ),
                ],
            ),
            html.Div(className="md3-bar-sep"),
            dcc.RadioItems(
                id="md3-mode-switch",
                className="md3-segmented",
                options=[
                    {"label": "Setup", "value": "setup"},
                    {"label": "Analyze", "value": "analyze"},
                ],
                value=mode_val,
            ),
        ],
    )


def build_progress_banner(*, is_active: bool = False) -> Any:
    """Build the animated background loading progress banner with step label & ETA."""
    dash_mods = get_dash_modules()
    html = dash_mods["html"]

    return html.Div(
        id="md3-progress-banner",
        className="md3-progress-banner",
        style={"display": "block" if is_active else "none"},
        children=[
            html.Div(
                className="md3-progress-header",
                children=[
                    html.Strong("Loading workspace\u2026", id="md3-progress-label"),
                    html.Span(
                        "0% \u00b7 Elapsed 0.0s \u00b7 ETA \u2014",
                        id="md3-progress-stats",
                        className="md3-caption",
                    ),
                ],
            ),
            html.Div(
                className="md3-progress-track",
                children=[
                    html.Div(
                        id="md3-progress-fill",
                        className="md3-progress-fill",
                        style={"width": "0%"},
                    )
                ],
            ),
        ],
    )


def build_job_log_drawer(
    *,
    logs: Optional[Sequence[str]] = None,
    jobs: Optional[Sequence[Dict[str, Any]]] = None,
    is_open: bool = False,
) -> Any:
    """Build the collapsible background job status & live log drawer."""
    dash_mods = get_dash_modules()
    html = dash_mods["html"]

    log_lines = list(logs or [])
    job_list = list(jobs or [])
    status_line = (
        f"Active/Recent Jobs: {len(job_list)}"
        if job_list
        else "No background jobs submitted in this session."
    )
    pre_text = "\n".join(log_lines) if log_lines else "[Q-FEP GUI] Waiting for job output..."

    container_style = {"display": "block"} if is_open else {"display": "none"}
    return html.Div(
        id="md3-job-log-drawer",
        className="md3-log-drawer",
        style=container_style,
        children=[
            html.Div(
                style={"display": "flex", "justifyContent": "space-between", "alignItems": "center"},
                children=[
                    html.Strong("Background Job Queue & Live Log Stream"),
                    html.Span(status_line, id="md3-job-status-summary", className="md3-caption"),
                ],
            ),
            html.Pre(pre_text, id="md3-job-log-pre", className="md3-log-pre"),
        ],
    )


def build_activity_dock(
    *,
    logs: Optional[Sequence[str]] = None,
    jobs: Optional[Sequence[Dict[str, Any]]] = None,
    is_open: bool = False,
) -> Any:
    """Build the sticky CryoSPARC-style bottom Activity Dock housing the job log drawer."""
    dash_mods = get_dash_modules()
    html = dash_mods["html"]

    log_lines = list(logs or [])
    job_list = list(jobs or [])
    running_count = sum(1 for j in job_list if j.get("status") == "RUNNING")
    pill_text = f"Running: {running_count}" if running_count else "Idle"
    latest_summary = (
        f"Latest: {job_list[0].get('name', '')} ({job_list[0].get('status', '')})"
        if job_list
        else "Activity Dock \u00b7 Background jobs & non-blocking dataset loads stream here"
    )

    return html.Div(
        id="md3-activity-dock",
        className="md3-activity-dock",
        children=[
            html.Div(
                className="md3-canvas",
                children=[
                    html.Div(
                        className="md3-activity-dock-bar",
                        children=[
                            html.Div(
                                style={
                                    "display": "flex",
                                    "alignItems": "center",
                                    "gap": "10px",
                                    "flexWrap": "wrap",
                                },
                                children=[
                                    html.Span(
                                        pill_text, id="md3-activity-pill", className="md3-provenance-badge"
                                    ),
                                    html.Span(
                                        latest_summary, id="md3-activity-summary", className="md3-caption"
                                    ),
                                ],
                            ),
                            html.Button(
                                f"Job Logs ({len(log_lines)})",
                                id="md3-toggle-logs-btn",
                                n_clicks=0,
                                className="md3-btn-secondary",
                            ),
                        ],
                    ),
                    build_job_log_drawer(logs=log_lines, jobs=job_list, is_open=is_open),
                ],
            )
        ],
    )


__all__ = [
    "build_activity_dock",
    "build_job_log_drawer",
    "build_progress_banner",
    "build_project_bar",
    "detect_project_layout",
    "workflow_pill_text",
]
