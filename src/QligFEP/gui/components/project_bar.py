"""Persistent project bar, workflow mode switcher, theme toggle, and job log drawer."""

import json
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Union

from .. import get_dash_modules


def detect_project_layout(project_dir: Optional[Union[str, Path]]) -> Dict[str, Any]:
    """Safely inspect ``project_dir`` for QligFEP, QresFEP, or QABFE layouts.

    Returns a normalized summary dictionary and never raises on missing paths.
    """
    if not project_dir:
        return {
            "exists": False,
            "path": "",
            "workflow": "unknown",
            "has_manifest": False,
            "summary": "No project directory selected",
        }

    root = Path(project_dir).expanduser()
    if not root.exists():
        return {
            "exists": False,
            "path": str(root),
            "workflow": "unknown",
            "has_manifest": False,
            "summary": f"Path not found: {root}",
        }

    manifest_path = root / "qfep_project.json"
    if manifest_path.is_file():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            manifest = {}
        workflow = str(manifest.get("workflow", "unknown"))
        return {
            "exists": True,
            "path": str(root),
            "workflow": workflow,
            "has_manifest": True,
            "summary": f"Loaded qfep_project.json ({workflow})",
        }

    if (root / "1.water").is_dir() and (root / "2.protein").is_dir():
        return {
            "exists": True,
            "path": str(root),
            "workflow": "qligfep",
            "has_manifest": False,
            "summary": "Detected QligFEP directory (1.water + 2.protein)",
        }

    if (root / "protein").is_dir() and (root / "tripeptide").is_dir():
        return {
            "exists": True,
            "path": str(root),
            "workflow": "qresfep",
            "has_manifest": False,
            "summary": "Detected QresFEP directory (protein + tripeptide)",
        }

    if (root / "run_manifest.json").is_file() or (root / "abfe_results.json").is_file():
        return {
            "exists": True,
            "path": str(root),
            "workflow": "qabfe",
            "has_manifest": False,
            "summary": "Detected QABFE run directory",
        }

    if (root / "water").is_dir() and (root / "complex").is_dir():
        return {
            "exists": True,
            "path": str(root),
            "workflow": "qabfe",
            "has_manifest": False,
            "summary": "Detected QABFE legs (water + complex)",
        }

    return {
        "exists": True,
        "path": str(root),
        "workflow": "unknown",
        "has_manifest": False,
        "summary": f"Directory ready ({root.name})",
    }


def build_project_bar(
    *,
    theme: str = "light",
    project_path: str = "",
    mode: str = "analyze",
    hpc_tier: str = "offline",
    log_count: int = 0,
) -> Any:
    """Build the persistent MD³ project loader, mode switcher, and theme toolbar."""
    dash_mods = get_dash_modules()
    dcc = dash_mods["dcc"]
    html = dash_mods["html"]

    layout_info = detect_project_layout(project_path)
    next_theme_label = "Dark Theme" if theme == "light" else "Light Theme"
    tier_label = "Tier 2: SSH/Slurm" if hpc_tier == "ssh_slurm" else "Tier 1: Offline Bundle"

    return html.Div(
        id="md3-project-bar",
        className="md3-project-bar",
        children=[
            html.Div(
                style={"display": "flex", "alignItems": "center", "gap": "8px", "flexWrap": "wrap"},
                children=[
                    html.Label(
                        "Project Root:",
                        htmlFor="md3-project-input",
                        style={"fontWeight": "700", "fontSize": "0.875rem"},
                    ),
                    dcc.Input(
                        id="md3-project-input",
                        type="text",
                        value=project_path,
                        placeholder="/path/to/fep_project",
                        className="md3-input",
                        style={"minWidth": "300px"},
                    ),
                    html.Button(
                        "Load Project",
                        id="md3-load-project-btn",
                        n_clicks=0,
                        className="md3-btn",
                    ),
                    html.Span(
                        layout_info["summary"],
                        id="md3-project-summary",
                        className="md3-caption",
                    ),
                ],
            ),
            html.Div(
                style={"display": "flex", "alignItems": "center", "gap": "10px", "flexWrap": "wrap"},
                children=[
                    dcc.RadioItems(
                        id="md3-mode-switch",
                        options=[
                            {"label": " Setup & Export", "value": "setup"},
                            {"label": " Load & Analyze", "value": "analyze"},
                        ],
                        value=mode,
                        labelStyle={"display": "inline-block", "marginRight": "10px", "fontSize": "0.85rem"},
                    ),
                    html.Span(
                        tier_label,
                        id="md3-hpc-tier-badge",
                        className="md3-provenance-badge",
                    ),
                    html.Button(
                        f"Job Logs ({log_count})",
                        id="md3-toggle-logs-btn",
                        n_clicks=0,
                        className="md3-btn-secondary",
                    ),
                    html.Button(
                        next_theme_label,
                        id="md3-theme-toggle-btn",
                        n_clicks=0,
                        className="md3-btn-secondary",
                    ),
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


__all__ = ["build_job_log_drawer", "build_project_bar", "detect_project_layout"]
