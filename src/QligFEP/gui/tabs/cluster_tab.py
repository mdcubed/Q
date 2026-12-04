"""Cluster Profiles tab — inspect CLUSTER_DICT presets and manage ~/.qgui/clusters.json."""

import json
import os
from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, Optional, Union

from QligFEP.settings.settings import CLUSTER_DICT

from .. import get_dash_modules

USER_CLUSTERS_PATH = Path.home() / ".qgui" / "clusters.json"

PROFILE_FIELDS = (
    "NODES",
    "NTASKS",
    "CPUS_PER_TASK",
    "TIME",
    "ACCOUNT",
    "MODULES",
    "USE_MPI",
    "SCRATCH_DIR",
    "ARCHIVE_LOGS",
    "COMPACT_OUTPUTS",
    "QDYN",
    "QDYNP",
    "QDYN_NEQ",
    "QPREP",
    "QFEP",
    "QCALC",
)


def _normalize_profile(raw: Dict[str, Any]) -> Dict[str, Any]:
    """Return a JSON-serializable cluster profile dictionary preserving standard keys."""
    out = {}  # type: Dict[str, Any]
    for key, val in raw.items():
        if isinstance(val, Path):
            out[str(key)] = str(val)
        elif isinstance(val, (str, int, float, bool)) or val is None:
            out[str(key)] = val
        else:
            out[str(key)] = str(val)
    return out


def load_built_in_profiles() -> Dict[str, Dict[str, Any]]:
    """Return JSON-serializable copies of built-in ``CLUSTER_DICT`` profiles."""
    return {name: _normalize_profile(deepcopy(cfg)) for name, cfg in CLUSTER_DICT.items()}


def load_user_profiles(path: Optional[Union[Path, str]] = None) -> Dict[str, Dict[str, Any]]:
    """Load custom user profiles from ``~/.qgui/clusters.json`` (or ``path``)."""
    target = Path(path) if path is not None else USER_CLUSTERS_PATH
    if not target.is_file():
        return {}
    try:
        payload = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Failed to parse cluster profiles JSON at {target}: {exc}") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"Expected JSON object in {target}, got {type(payload).__name__}")
    return {str(k): _normalize_profile(v) for k, v in payload.items() if isinstance(v, dict)}


def save_user_profile(
    name: str,
    profile: Dict[str, Any],
    path: Optional[Union[Path, str]] = None,
) -> Path:
    """Save or update a named cluster profile in ``~/.qgui/clusters.json`` atomically."""
    cleaned_name = str(name).strip()
    if not cleaned_name:
        raise ValueError("Cluster profile name must be non-empty")

    target = Path(path) if path is not None else USER_CLUSTERS_PATH
    existing = load_user_profiles(target) if target.is_file() else {}
    existing[cleaned_name] = _normalize_profile(profile)

    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_suffix(".json.tmp")
    tmp_path.write_text(json.dumps(existing, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(str(tmp_path), str(target))
    return target


def delete_user_profile(name: str, path: Optional[Union[Path, str]] = None) -> bool:
    """Delete a custom user profile from ``~/.qgui/clusters.json`` if present."""
    target = Path(path) if path is not None else USER_CLUSTERS_PATH
    if not target.is_file():
        return False
    existing = load_user_profiles(target)
    if name not in existing:
        return False
    del existing[name]
    tmp_path = target.with_suffix(".json.tmp")
    tmp_path.write_text(json.dumps(existing, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(str(tmp_path), str(target))
    return True


def get_all_profiles(user_path: Optional[Union[Path, str]] = None) -> Dict[str, Dict[str, Any]]:
    """Merge built-in ``CLUSTER_DICT`` profiles with user overrides."""
    merged = {}  # type: Dict[str, Dict[str, Any]]
    builtins = load_built_in_profiles()
    for name, cfg in builtins.items():
        entry = dict(cfg)
        entry["_source"] = "builtin"
        merged[name] = entry

    users = load_user_profiles(user_path)
    for name, cfg in users.items():
        entry = dict(cfg)
        entry["_source"] = "override" if name in builtins else "user"
        merged[name] = entry
    return merged


def build_cluster_tab(
    *,
    theme: str = "light",
    selected_profile: str = "ILF_SERIAL",
    user_path: Optional[Union[Path, str]] = None,
) -> Any:
    """Build the Cluster Profiles Dash tab for inspecting and saving cluster presets."""
    dash_mods = get_dash_modules()
    dcc = dash_mods["dcc"]
    html = dash_mods["html"]

    profiles = get_all_profiles(user_path=user_path)
    if selected_profile not in profiles:
        selected_profile = next(iter(profiles), "LOCAL")
    current = profiles.get(selected_profile, {})

    options = [
        {
            "label": f"{name} ({cfg.get('_source', 'builtin')})",
            "value": name,
        }
        for name, cfg in profiles.items()
    ]
    compact_flags = []
    if current.get("COMPACT_OUTPUTS"):
        compact_flags.append("compact_outputs")
    if current.get("ARCHIVE_LOGS"):
        compact_flags.append("archive_logs")

    return html.Div(
        id="md3-cluster-tab",
        children=[
            html.Div(
                className="md3-eyebrow",
                children=[
                    html.Span(className="md3-eyebrow-rule"),
                    html.Span("Cluster Profiles & Scheduler Settings"),
                ],
            ),
            html.Div(
                className="md3-card",
                children=[
                    html.H3("Active & Saved Cluster Profiles"),
                    html.P(
                        f"Inspect built-in CLUSTER_DICT presets or save custom profiles to {Path(user_path) if user_path else USER_CLUSTERS_PATH}.",
                        className="md3-caption",
                    ),
                    html.Div(
                        style={"display": "flex", "gap": "12px", "flexWrap": "wrap", "marginBottom": "12px"},
                        children=[
                            dcc.Dropdown(
                                id="md3-cluster-select",
                                options=options,
                                value=selected_profile,
                                clearable=False,
                                style={"minWidth": "280px"},
                            ),
                            dcc.Input(
                                id="md3-cluster-save-name",
                                type="text",
                                value=selected_profile,
                                placeholder="Profile name",
                                className="md3-input",
                            ),
                            html.Button(
                                "Save Profile to ~/.qgui/clusters.json",
                                id="md3-cluster-save-btn",
                                n_clicks=0,
                                className="md3-btn",
                            ),
                        ],
                    ),
                    html.Div(
                        style={"display": "grid", "gridTemplateColumns": "repeat(auto-fit, minmax(220px, 1fr))", "gap": "10px"},
                        children=[
                            html.Div([
                                html.Label("NODES"),
                                dcc.Input(id="md3-cluster-nodes", type="text", value=str(current.get("NODES", "1")), className="md3-input", style={"width": "100%"}),
                            ]),
                            html.Div([
                                html.Label("NTASKS"),
                                dcc.Input(id="md3-cluster-ntasks", type="text", value=str(current.get("NTASKS", "1")), className="md3-input", style={"width": "100%"}),
                            ]),
                            html.Div([
                                html.Label("ACCOUNT"),
                                dcc.Input(id="md3-cluster-account", type="text", value=str(current.get("ACCOUNT", "")), className="md3-input", style={"width": "100%"}),
                            ]),
                            html.Div([
                                html.Label("TIME / SLURM Directives"),
                                dcc.Input(id="md3-cluster-time", type="text", value=str(current.get("TIME", "")), className="md3-input", style={"width": "100%"}),
                            ]),
                            html.Div([
                                html.Label("SCRATCH_DIR (Node-Local)"),
                                dcc.Input(
                                    id="md3-cluster-scratch-dir",
                                    type="text",
                                    value=str(current.get("SCRATCH_DIR", "") or ""),
                                    placeholder="/scratch or $TMPDIR (blank = off)",
                                    className="md3-input",
                                    style={"width": "100%"},
                                ),
                            ]),
                        ],
                    ),
                    html.Div(
                        style={"marginTop": "10px"},
                        children=[
                            dcc.Checklist(
                                id="md3-cluster-compact-outputs",
                                options=[
                                    {
                                        "label": " COMPACT_OUTPUTS (prune *.dcd/*.en on completion)",
                                        "value": "compact_outputs",
                                    },
                                    {
                                        "label": " ARCHIVE_LOGS (pack logs into logs_rep*.tar.gz)",
                                        "value": "archive_logs",
                                    },
                                ],
                                value=compact_flags,
                                labelStyle={"display": "inline-block", "marginRight": "16px", "fontSize": "0.86rem"},
                            ),
                        ],
                    ),
                    html.Div(
                        style={"marginTop": "10px"},
                        children=[
                            html.Label("MODULES & Environment Preamble"),
                            dcc.Textarea(
                                id="md3-cluster-modules",
                                value=str(current.get("MODULES", "")),
                                className="md3-input",
                                style={"width": "100%", "minHeight": "90px", "fontFamily": "monospace"},
                            ),
                        ],
                    ),
                    html.Div(
                        id="md3-cluster-save-status",
                        className="md3-note-rule",
                        children=[
                            html.Span(f"Selected profile '{selected_profile}' (USE_MPI={current.get('USE_MPI', True)}).")
                        ],
                    ),
                ],
            ),
        ],
    )


__all__ = [
    "PROFILE_FIELDS",
    "USER_CLUSTERS_PATH",
    "build_cluster_tab",
    "delete_user_profile",
    "get_all_profiles",
    "load_built_in_profiles",
    "load_user_profiles",
    "save_user_profile",
]
