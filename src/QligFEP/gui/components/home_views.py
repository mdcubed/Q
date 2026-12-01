"""Q-FEP GUI v2.0 shell views: desktop menu bar, Home, Method selector & Settings modal.

Also hosts small shared UI helpers used by the Mode A setup panels of every method
tab (labeled setting rows, ON/OFF pill toggle switches, ``<details>`` advanced
overrides, and the Smart HPC-vs-Local submit panel) so QligFEP, QresFEP and Q-ABFE
render settings identically.

All Dash imports happen lazily through :func:`QligFEP.gui.get_dash_modules`, so
importing this module never requires the optional ``[gui]`` extras. Everything is
Python 3.6 (``simba`` Dash 1.14.0) and Dash 4.x compatible.
"""

import json
import platform
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Union

from .. import TOOL_LABELS, get_dash_modules, logo_data_uri, tool_logo_data_uri

# --------------------------------------------------------------------------- IDs
VIEW_HOME = "home"
VIEW_METHOD_SELECT = "method_select"
VIEW_WORKSPACE = "workspace"
VIEWS = (VIEW_HOME, VIEW_METHOD_SELECT, VIEW_WORKSPACE)

MODE_SETUP = "setup"
MODE_ANALYZE = "analyze"
MODE_OPTIONS = [
    {"label": "Setup (Mode A)", "value": MODE_SETUP},
    {"label": "Analysis (Mode B)", "value": MODE_ANALYZE},
]

METHOD_IDS = ("qligfep", "qresfep", "qabfe")

LOCKUP_HOME_BTN_ID = "md3-lockup-home-btn"
HPC_BADGE_ID = "md3-hpc-badge"

MENU_NEW_PROJECT_ID = "md3-menu-new-project"
MENU_OPEN_PROJECT_ID = "md3-menu-open-project"
MENU_BROWSE_FOLDER_ID = "md3-menu-browse-folder"
MENU_RELOAD_ID = "md3-menu-reload"
MENU_HOME_ID = "md3-menu-home"
MENU_MODE_SETUP_ID = "md3-menu-mode-setup"
MENU_MODE_ANALYZE_ID = "md3-menu-mode-analyze"
MENU_SETTINGS_CLUSTERS_ID = "md3-menu-settings-clusters"
MENU_SETTINGS_ENV_ID = "md3-menu-settings-env"
MENU_EXPORT_FIG_ID = "md3-menu-export-fig"
QFEP_MARK_ID = "md3-qfep-mark-logo"

TOOL_TAB_IDS = ("qligfep", "qresfep", "qabfe", "cluster")
TOOL_TAB_LABELS = {
    "qligfep": "QligFEP",
    "qresfep": "QresFEP",
    "qabfe": "Q-ABFE",
    "cluster": "Cluster Profiles",
}


def tool_tab_id(tab: str) -> str:
    """Return the workspace-bar underline tool-tab button ID for ``tab``."""
    return f"md3-tool-tab-{tab}"


def tool_tab_class(tab: str, active: Optional[str]) -> str:
    """CSS class for an underline tool tab (``is-active`` on the current method)."""
    return "md3-tool-tab is-active" if tab == active else "md3-tool-tab"


def menu_method_id(method: str) -> str:
    """Return the Method-menu item ID for ``method``."""
    return f"md3-menu-method-{method}"


HOME_VIEW_ID = "md3-home-view"
HOME_LOGO_ID = "md3-home-logo"
HOME_NEW_BTN_ID = "md3-home-new-btn"
HOME_OPEN_BTN_ID = "md3-home-open-btn"
QUICKPICK_TYPE = "md3-quickpick"

METHOD_VIEW_ID = "md3-method-view"
METHOD_BACK_BTN_ID = "md3-method-back-btn"


def method_card_id(method: str) -> str:
    """Return the Method-selector card button ID for ``method``."""
    return f"md3-method-card-{method}"


def method_logo_id(method: str) -> str:
    """Return the Method-selector card logo ``<img>`` ID for ``method``."""
    return f"md3-method-logo-{method}"


WORKSPACE_VIEW_ID = "md3-workspace-view"

SETTINGS_MODAL_ID = "md3-settings-modal"
SETTINGS_CLOSE_BTN_ID = "md3-settings-close-btn"
SETTINGS_TITLE_ID = "md3-settings-title"
SETTINGS_CLUSTERS_SECTION_ID = "md3-settings-clusters-section"
SETTINGS_ENV_SECTION_ID = "md3-settings-env-section"

METHOD_SPECS = (
    {
        "id": "qligfep",
        "menu_label": "QligFEP (Ligand RBFE)",
        "title": "QligFEP",
        "tagline": "Ligand RBFE",
        "description": "Relative binding free energies across a ligand perturbation map.",
    },
    {
        "id": "qresfep",
        "menu_label": "QresFEP (Mutation FEP)",
        "title": "QresFEP",
        "tagline": "Mutation FEP",
        "description": "Protein residue mutation \u0394\u0394G scans with tripeptide reference legs.",
    },
    {
        "id": "qabfe",
        "menu_label": "Q-ABFE (Absolute BFE)",
        "title": "Q-ABFE",
        "tagline": "Absolute BFE",
        "description": "Absolute binding & hydration free energies with Boresch restraints.",
    },
)


def view_style(view: str, target: str) -> Dict[str, str]:
    """Return ``{"display": "block"}`` when ``view == target`` else hidden."""
    return {"display": "block"} if view == target else {"display": "none"}


def normalize_mode(mode: Optional[str]) -> str:
    """Normalize any mode token onto ``"setup"`` or ``"analyze"``."""
    return (
        MODE_SETUP if str(mode or "").strip().lower() in ("setup", "a", "mode_a", "export") else MODE_ANALYZE
    )


def workflow_to_method(workflow: Optional[str]) -> Optional[str]:
    """Map a ``detect_project_layout`` workflow token onto a method tab id."""
    wf = str(workflow or "").strip().lower()
    if wf == "qabfe_batch":
        wf = "qabfe"
    return wf if wf in METHOD_IDS else None


# ------------------------------------------------------- Execution environment
def get_execution_environment(hpc_backend: Any = None) -> Dict[str, Any]:
    """Detect HPC vs local execution via ``QligFEP.gui.hpc.detect_execution_environment``.

    Falls back to a pure-stdlib ``shutil.which("sbatch")`` probe if the HPC dispatch
    module is unavailable, so the GUI always renders a sensible submit action.
    """
    detector = None
    try:
        from ..hpc import detect_execution_environment as detector  # type: ignore
    except ImportError:
        try:
            from ..hpc.direct_slurm import detect_execution_environment as detector  # type: ignore
        except ImportError:
            detector = None

    env = None  # type: Optional[Dict[str, Any]]
    if detector is not None:
        try:
            env = dict(detector(hpc_backend=hpc_backend))
        except Exception:
            env = None

    if not env:
        sbatch_path = shutil.which("sbatch")
        tier = str(getattr(hpc_backend, "tier", "") or "")
        if sbatch_path:
            env = {
                "mode": "direct_slurm",
                "can_submit_now": True,
                "label": "HPC Environment Detected (Slurm Direct)",
                "primary_action_label": "Submit Jobs to Cluster Now",
                "secondary_action_label": "Write Slurm Wrappers & Bundle",
                "sbatch_path": sbatch_path,
            }
        elif tier == "ssh_slurm":
            env = {
                "mode": "ssh_slurm",
                "can_submit_now": True,
                "label": "HPC SSH ControlMaster Active",
                "primary_action_label": "Push & Submit to Cluster",
                "secondary_action_label": "Write Slurm Wrappers & Bundle",
            }
        else:
            env = {
                "mode": "offline",
                "can_submit_now": False,
                "label": "Local Workstation \u2014 Slurm Scripts Only",
                "primary_action_label": "Write Slurm Wrappers & Bundle",
                "secondary_action_label": "Write Slurm Wrappers & Bundle",
            }

    env.setdefault("mode", "offline")
    env["can_submit_now"] = bool(env.get("can_submit_now"))
    env.setdefault("label", "Local Workstation \u2014 Slurm Scripts Only")
    env["hpc_ready"] = env["mode"] in ("direct_slurm", "ssh_slurm") and env["can_submit_now"]
    env["badge_text"] = "HPC Ready" if env["hpc_ready"] else "Local Bundle"
    return env


def dispatch_submission(
    bundle_dir: Union[str, Path],
    *,
    backend: Any = None,
    runner: Any = None,
    submit_now: bool = False,
) -> Dict[str, Any]:
    """Call ``dispatch_bundle_submission`` (HPC module) with a manual-guide fallback."""
    dispatcher = None
    try:
        from ..hpc import dispatch_bundle_submission as dispatcher  # type: ignore
    except ImportError:
        try:
            from ..hpc.direct_slurm import dispatch_bundle_submission as dispatcher  # type: ignore
        except ImportError:
            dispatcher = None
    if dispatcher is not None:
        try:
            return dict(dispatcher(bundle_dir, backend=backend, runner=runner, submit_now=submit_now))
        except Exception as exc:  # pragma: no cover - defensive UI path
            res = _manual_dispatch_result(bundle_dir)
            res["ok"] = False
            res["message"] = f"Submission dispatch failed: {exc}"
            return res
    return _manual_dispatch_result(bundle_dir)


def _manual_dispatch_result(bundle_dir: Union[str, Path]) -> Dict[str, Any]:
    cmds = manual_submit_commands(bundle_dir)
    return {
        "ok": True,
        "mode": "offline",
        "submitted": False,
        "job_id": None,
        "job_ids": [],
        "command": [],
        "scripts": [],
        "manual_commands": cmds,
        "instructions": "\n".join(cmds),
        "message": "Slurm scripts written. Copy the bundle to your cluster and run submit_all.sh.",
    }


def manual_submit_commands(
    bundle_dir: Union[str, Path],
    *,
    remote: str = "user@cluster:/path/to/runs/",
    submit_script: str = "submit_all.sh",
) -> List[str]:
    """Return the copy-paste ``rsync`` + ``bash submit_all.sh`` manual submission guide."""
    path = Path(str(bundle_dir or ".")).expanduser()
    name = path.name or "qfep_bundle"
    remote_root = remote.rstrip("/")
    host, _, remote_dir = remote_root.partition(":")
    return [
        "# 1) Copy the bundle to your cluster (excludes heavy trajectories)",
        f"rsync -av --exclude '*.dcd' {path}/ {remote_root}/{name}/",
        "# 2) Log in and submit every Slurm job in one go",
        f"ssh {host or 'user@cluster'} 'cd {remote_dir or '/path/to/runs'}/{name} && bash {submit_script}'",
    ]


# ------------------------------------------------------ Shared settings widgets
def build_toggle_switch(
    comp_id: Union[str, Dict[str, Any]],
    *,
    value: bool = True,
    label: str = "",
    disabled: bool = False,
) -> Any:
    """Return an ON/OFF pill switch (``dcc.Checklist`` styled by ``.md3-toggle-switch``).

    Read the value with :func:`toggle_is_on` (``"on" in (value or [])``).
    """
    dcc = get_dash_modules()["dcc"]
    option = {"label": label, "value": "on"}
    if disabled:
        option["disabled"] = True
    return dcc.Checklist(
        id=comp_id,
        className="md3-toggle-switch",
        options=[option],
        value=["on"] if value else [],
    )


def toggle_is_on(value: Any) -> bool:
    """Return True when a ``.md3-toggle-switch`` Checklist value is switched ON."""
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in ("on", "true", "1", "yes")
    try:
        return "on" in list(value or [])
    except TypeError:
        return False


def build_setting_row(
    label: str,
    help_text: str,
    control: Any,
    *,
    row_id: Optional[str] = None,
    wide: bool = False,
) -> Any:
    """Return a labeled setting row: bold label + one-line helper on the left, control right."""
    html = get_dash_modules()["html"]
    kwargs = {"id": row_id} if row_id else {}
    return html.Div(
        className="md3-setting-row",
        children=[
            html.Div(
                className="md3-setting-text",
                children=[
                    html.Div(label, className="md3-setting-label"),
                    html.Div(help_text, className="md3-setting-help"),
                ],
            ),
            html.Div(
                control,
                className="md3-setting-control md3-setting-control-wide" if wide else "md3-setting-control",
            ),
        ],
        **kwargs,
    )


def build_field(label: str, control: Any, *, help_text: str = "") -> Any:
    """Return a stacked form field (bold label above control, optional helper below)."""
    html = get_dash_modules()["html"]
    children = [html.Div(label, className="md3-field-label"), control]
    if help_text:
        children.append(html.Span(help_text, className="md3-field-help"))
    return html.Div(className="md3-field", children=children)


def build_advanced_details(summary: str, children: Sequence[Any], *, open_: bool = False) -> Any:
    """Return a collapsible ``<details class="md3-advanced">`` block."""
    html = get_dash_modules()["html"]
    kwargs = {"open": True} if open_ else {}
    return html.Details(className="md3-advanced", children=[html.Summary(summary)] + list(children), **kwargs)


def build_submit_panel(
    prefix: str,
    env: Optional[Dict[str, Any]] = None,
    *,
    primary_id: Optional[str] = None,
    write_only_id: Optional[str] = None,
    guide_id: Optional[str] = None,
    bundle_hint: str = "./qfep_bundle",
) -> Any:
    """Return the Smart HPC-vs-Local submit panel.

    On an HPC login node (``can_submit_now``) the primary button reads
    **Generate & Submit to Slurm Now** and a secondary *Write Scripts Only* button is
    shown. On a local workstation the primary button reads **Write Slurm Scripts &
    Bundle (Manual Submit)** and a copyable ``rsync`` + ``bash submit_all.sh`` guide is
    rendered below it.
    """
    html = get_dash_modules()["html"]
    env = env or get_execution_environment()
    can_submit = bool(env.get("can_submit_now"))
    p_id = primary_id or f"{prefix}-submit-btn"
    w_id = write_only_id or f"{prefix}-write-only-btn"
    g_id = guide_id or f"{prefix}-submit-guide"
    primary_label = (
        "Generate & Submit to Slurm Now" if can_submit else "Write Slurm Scripts & Bundle (Manual Submit)"
    )
    badge_cls = "md3-hpc-badge is-ready" if env.get("hpc_ready") else "md3-hpc-badge is-local"

    write_only_style = {} if can_submit else {"display": "none"}
    guide_children = (
        [html.Span("Jobs are submitted directly with sbatch from this node.", className="md3-caption")]
        if can_submit
        else [
            html.Span(
                "After writing the bundle, submit it manually from your cluster:", className="md3-caption"
            ),
            html.Pre("\n".join(manual_submit_commands(bundle_hint)), className="md3-copy-block"),
        ]
    )
    return html.Div(
        className="md3-submit-panel",
        id=f"{prefix}-submit-panel",
        children=[
            html.Div(
                className="md3-submit-env",
                children=[
                    html.Span(env.get("badge_text", "Local Bundle"), className=badge_cls),
                    html.Span(str(env.get("label", "")), className="md3-caption"),
                ],
            ),
            html.Div(
                className="md3-submit-actions",
                children=[
                    html.Button(primary_label, id=p_id, n_clicks=0, className="md3-btn md3-submit-primary"),
                    html.Button(
                        "Write Scripts Only",
                        id=w_id,
                        n_clicks=0,
                        className="md3-btn-secondary",
                        style=write_only_style,
                    ),
                ],
            ),
            html.Div(id=g_id, style={"marginTop": "10px"}, children=guide_children),
        ],
    )


def render_dispatch_result(result: Dict[str, Any], *, bundle_dir: str = "") -> Any:
    """Render the outcome of :func:`dispatch_submission` (submitted job IDs or manual guide)."""
    html = get_dash_modules()["html"]
    msg = str(result.get("message") or "")
    if result.get("submitted"):
        ids = ", ".join(str(j) for j in (result.get("job_ids") or []) if j) or str(result.get("job_id") or "")
        return html.Div(
            children=[
                html.Span("\u25cf Submitted to Slurm", className="md3-grade-badge md3-badge-good"),
                html.Span(f"  Job IDs: {ids or 'pending'}  {msg}", className="md3-caption"),
            ]
        )
    cmds = list(result.get("manual_commands") or []) or manual_submit_commands(bundle_dir or ".")
    ok = result.get("ok", True)
    return html.Div(
        children=[
            html.Span(
                "\u25cf Slurm scripts & bundle written" if ok else "\u2715 Dispatch problem",
                className="md3-grade-badge md3-badge-good" if ok else "md3-grade-badge md3-badge-bad",
            ),
            html.Div(msg, className="md3-caption", style={"marginTop": "6px"}),
            html.Pre("\n".join(str(c) for c in cmds), className="md3-copy-block"),
        ]
    )


# ---------------------------------------------------------------- Menu bar
def _menu(html: Any, label: str, items: Sequence[Any], *, menu_id: str) -> Any:
    return html.Div(
        className="md3-menu",
        id=menu_id,
        children=[
            html.Button(label, className="md3-menu-trigger", n_clicks=0, id=f"{menu_id}-trigger"),
            html.Div(className="md3-menu-panel", children=list(items)),
        ],
    )


def _menu_item(html: Any, label: str, comp_id: str, *, hint: str = "") -> Any:
    children = [html.Span(label)]
    if hint:
        children.append(html.Span(hint, className="md3-menu-hint"))
    return html.Button(children, id=comp_id, n_clicks=0, className="md3-menu-item")


def _menu_label_item(html: Any, label: str, target_id: str, *, hint: str = "") -> Any:
    """Menu entry forwarding its click to an existing button through ``<label for=...>``."""
    children = [html.Span(label)]
    if hint:
        children.append(html.Span(hint, className="md3-menu-hint"))
    return html.Label(children, htmlFor=target_id, className="md3-menu-item")


def build_menubar(
    *,
    theme: str = "light",
    env: Optional[Dict[str, Any]] = None,
) -> Any:
    """Build the always-visible 56 px header (Q-FEP lockup, File/Method/View/Settings menus,
    HPC status badge, Light / Dark switch and the MD³ crest)."""
    html = get_dash_modules()["html"]
    env = env or get_execution_environment()
    is_dark = theme == "dark"
    tone = "dark" if is_dark else "light"
    sep = html.Div(className="md3-menu-sep")

    file_menu = _menu(
        html,
        "File",
        [
            _menu_item(html, "New Project", MENU_NEW_PROJECT_ID, hint="Setup"),
            _menu_item(html, "Open Project", MENU_OPEN_PROJECT_ID, hint="Analyze"),
            _menu_item(html, "Browse Folder", MENU_BROWSE_FOLDER_ID),
            _menu_item(html, "Reload Current", MENU_RELOAD_ID),
            sep,
            _menu_item(html, "Export Figure", MENU_EXPORT_FIG_ID),
        ],
        menu_id="md3-menu-file",
    )
    method_menu = _menu(
        html,
        "Method",
        [_menu_item(html, spec["menu_label"], menu_method_id(spec["id"])) for spec in METHOD_SPECS]
        + [sep, _menu_item(html, "Back to Home", MENU_HOME_ID)],
        menu_id="md3-menu-method",
    )
    view_menu = _menu(
        html,
        "View",
        [
            _menu_item(html, "Setup Mode", MENU_MODE_SETUP_ID, hint="Mode A"),
            _menu_item(html, "Analyze Mode", MENU_MODE_ANALYZE_ID, hint="Mode B"),
            sep,
            _menu_label_item(html, "Toggle Light / Dark Theme", "md3-theme-toggle-btn"),
            _menu_label_item(html, "Activity & Job Logs", "md3-toggle-logs-btn"),
        ],
        menu_id="md3-menu-view",
    )
    settings_menu = _menu(
        html,
        "Settings",
        [
            _menu_item(html, "Cluster Profiles & Scheduler", MENU_SETTINGS_CLUSTERS_ID),
            _menu_item(html, "Execution Environment Info", MENU_SETTINGS_ENV_ID),
        ],
        menu_id="md3-menu-settings",
    )

    badge_cls = "md3-hpc-badge is-ready" if env.get("hpc_ready") else "md3-hpc-badge is-local"
    return html.Header(
        id="md3-menubar",
        className="md3-menubar",
        children=[
            html.Div(
                className="md3-canvas md3-menubar-inner",
                children=[
                    html.Div(
                        className="md3-menubar-left",
                        children=[
                            html.Button(
                                id=LOCKUP_HOME_BTN_ID,
                                n_clicks=0,
                                className="md3-lockup-btn",
                                title="Q-FEP Home",
                                children=[
                                    html.Img(
                                        id="md3-qfep-logo",
                                        src=tool_logo_data_uri("qfep", "lockup", tone),
                                        alt="Q-FEP home",
                                        className="md3-qfep-lockup",
                                    ),
                                    html.Img(
                                        id=QFEP_MARK_ID,
                                        src=tool_logo_data_uri("qfep", "mark", tone),
                                        alt="Q-FEP home",
                                        className="md3-qfep-mark",
                                    ),
                                ],
                                **{"aria-label": "Q-FEP home"},
                            ),
                            file_menu,
                            method_menu,
                            view_menu,
                            settings_menu,
                        ],
                    ),
                    html.Div(
                        className="md3-menubar-right",
                        children=[
                            html.Span(
                                env.get("badge_text", "Local Bundle"),
                                id=HPC_BADGE_ID,
                                className=badge_cls,
                                title=str(env.get("label", "")),
                            ),
                            html.Button(
                                id="md3-theme-toggle-btn",
                                n_clicks=0,
                                className="md3-theme-switch",
                                title="Switch between the light and dark theme",
                                children=[
                                    html.Span("Light", className="md3-seg md3-seg-light"),
                                    html.Span("Dark", className="md3-seg md3-seg-dark"),
                                ],
                                **{"aria-label": "Light Theme" if is_dark else "Dark Theme"},
                            ),
                            html.Div(
                                className="md3-logo-slot",
                                children=[
                                    html.Img(
                                        id="md3-brand-logo",
                                        src=logo_data_uri("dark" if is_dark else "blue"),
                                        alt="MD\u00b3 Group",
                                        className="md3-logo-mark",
                                    )
                                ],
                            ),
                        ],
                    ),
                ],
            )
        ],
    )


# ---------------------------------------------------------------- Home view
def _recent_projects_path() -> Path:
    return Path.home() / ".qgui" / "recent_projects.json"


def load_recent_projects(limit: int = 3, path: Optional[Union[str, Path]] = None) -> List[str]:
    """Return up to ``limit`` existing recent project paths from ``~/.qgui/recent_projects.json``."""
    target = Path(path) if path else _recent_projects_path()
    try:
        data = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    out = []  # type: List[str]
    for item in data if isinstance(data, list) else []:
        p = str(item)
        if p and p not in out and Path(p).is_dir():
            out.append(p)
        if len(out) >= limit:
            break
    return out


def remember_recent_project(
    project_path: str, path: Optional[Union[str, Path]] = None, limit: int = 10
) -> None:
    """Prepend ``project_path`` to ``~/.qgui/recent_projects.json`` (best-effort, never raises)."""
    if not project_path:
        return
    target = Path(path) if path else _recent_projects_path()
    try:
        existing = json.loads(target.read_text(encoding="utf-8")) if target.is_file() else []
        if not isinstance(existing, list):
            existing = []
        items = [str(project_path)] + [str(p) for p in existing if str(p) != str(project_path)]
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(items[:limit], indent=2), encoding="utf-8")
    except (OSError, ValueError, TypeError):
        return


def discover_demo_projects(limit: int = 6) -> List[Dict[str, str]]:
    """Return ``[{"label", "path"}]`` for demo datasets found next to the Q checkout."""
    try:
        from .dir_browser import get_quick_bookmarks

        bookmarks = get_quick_bookmarks()
    except Exception:
        return []
    demo_root = next((b.get("path") for b in bookmarks if b.get("label") == "Demo Data"), None)
    if not demo_root:
        return []
    out = []  # type: List[Dict[str, str]]
    try:
        children = sorted(p for p in Path(demo_root).iterdir() if p.is_dir() and not p.name.startswith("."))
    except OSError:
        return []
    for child in children[:limit]:
        label = child.name
        if len(label) > 3 and label[:2].isdigit() and label[2] == "_":
            label = label[3:]
        out.append({"label": label.replace("_", " "), "path": str(child)})
    return out


def build_home_view(
    *,
    theme: str = "light",
    demo_projects: Optional[Iterable[Dict[str, str]]] = None,
    recent_projects: Optional[Iterable[str]] = None,
    visible: bool = True,
) -> Any:
    """Build the focused starting page: hero logo, two action cards, quick-pick bar."""
    html = get_dash_modules()["html"]
    is_dark = theme == "dark"
    demos = list(demo_projects if demo_projects is not None else discover_demo_projects())
    recents = list(recent_projects if recent_projects is not None else load_recent_projects())

    chips = []  # type: List[Any]
    seen_paths = set()
    for rec in recents:
        rec_key = str(Path(rec).resolve()) if rec else rec
        if not rec or rec_key in seen_paths:
            continue
        seen_paths.add(rec_key)
        chips.append(
            html.Button(
                "\u21bb " + (Path(rec).name or rec),
                id={"type": QUICKPICK_TYPE, "index": rec},
                n_clicks=0,
                className="md3-chip-btn",
                title=rec,
            )
        )
    for demo in demos:
        d_path = str(demo.get("path") or "")
        d_key = str(Path(d_path).resolve()) if d_path else d_path
        if not d_path or d_key in seen_paths:
            continue
        seen_paths.add(d_key)
        chips.append(
            html.Button(
                demo["label"],
                id={"type": QUICKPICK_TYPE, "index": d_path},
                n_clicks=0,
                className="md3-chip-btn",
                title=d_path,
            )
        )
    quick_children = (
        [html.Span("Quick open", className="md3-quickpick-label")] + chips
        if chips
        else [html.Span("Tip: File \u2192 Open Project loads any finished run.", className="md3-caption")]
    )

    return html.Div(
        id=HOME_VIEW_ID,
        className="md3-view md3-home",
        style={"display": "flex"} if visible else {"display": "none"},
        children=[
            html.Div(
                className="md3-hero",
                children=[
                    html.Img(
                        id=HOME_LOGO_ID,
                        src=tool_logo_data_uri("qfep", "lockup", "dark" if is_dark else "light"),
                        alt="Q-FEP",
                        className="md3-hero-logo",
                    ),
                    html.H1("Free Energy Perturbation Workbench", className="md3-hero-title"),
                    html.P(
                        "Set up, submit and analyse QligFEP, QresFEP and Q-ABFE campaigns \u2014 "
                        "offline-first, Slurm-ready, MD\u00b3 Group.",
                        className="md3-hero-subtitle",
                    ),
                ],
            ),
            html.Div(
                className="md3-action-grid",
                children=[
                    html.Button(
                        id=HOME_NEW_BTN_ID,
                        n_clicks=0,
                        className="md3-action-card",
                        children=[
                            html.Span("+", className="md3-action-icon"),
                            html.Span("New Project", className="md3-action-title"),
                            html.Span(
                                "Choose a method and build inputs, settings and Slurm scripts (Mode A).",
                                className="md3-action-desc",
                            ),
                        ],
                    ),
                    html.Button(
                        id=HOME_OPEN_BTN_ID,
                        n_clicks=0,
                        className="md3-action-card",
                        children=[
                            html.Span("\U0001F4C2", className="md3-action-icon"),
                            html.Span("Open Project", className="md3-action-title"),
                            html.Span(
                                "Browse to a run folder; the method is auto-detected and opened in Analysis (Mode B).",
                                className="md3-action-desc",
                            ),
                        ],
                    ),
                ],
            ),
            html.Div(className="md3-quickpick", id="md3-quickpick-bar", children=quick_children),
        ],
    )


# ---------------------------------------------------------- Method selector
def build_method_select_view(*, theme: str = "light", visible: bool = False) -> Any:
    """Build the Method selector with three large iconic method cards (110 px logos)."""
    html = get_dash_modules()["html"]
    tone = "dark" if theme == "dark" else "light"
    cards = []
    for spec in METHOD_SPECS:
        cards.append(
            html.Button(
                id=method_card_id(spec["id"]),
                n_clicks=0,
                className="md3-method-card",
                title=f"Start a new {spec['title']} project in Setup (Mode A)",
                children=[
                    html.Img(
                        id=method_logo_id(spec["id"]),
                        src=tool_logo_data_uri(spec["id"], "mark", tone),
                        alt=spec["title"],
                        className="md3-method-logo",
                    ),
                    html.Span(spec["title"], className="md3-method-title"),
                    html.Span(spec["tagline"], className="md3-eyebrow", style={"marginBottom": "0"}),
                    html.Span(spec["description"], className="md3-method-desc"),
                    html.Span("Start setup \u2192", className="md3-method-cta"),
                ],
            )
        )
    return html.Div(
        id=METHOD_VIEW_ID,
        className="md3-view md3-method-view",
        style={"display": "block"} if visible else {"display": "none"},
        children=[
            html.Div(
                className="md3-method-header",
                children=[
                    html.Button(
                        "\u2190 Back to Home", id=METHOD_BACK_BTN_ID, n_clicks=0, className="md3-back-btn"
                    ),
                    html.H2("Choose a free-energy method"),
                    html.Span("Opens the method workspace in Setup (Mode A)", className="md3-caption"),
                ],
            ),
            html.Div(className="md3-method-grid", children=cards),
        ],
    )


# ---------------------------------------------------------- Settings modal
def settings_modal_style(is_open: bool) -> Dict[str, str]:
    """Inline style for the Settings modal backdrop (flex when open)."""
    return {"display": "flex"} if is_open else {"display": "none"}


def build_env_info_table(env: Dict[str, Any], *, hpc_tier: str = "offline") -> Any:
    """Render the Execution Environment Info table shown in Settings."""
    html = get_dash_modules()["html"]
    try:
        import dash

        dash_ver = str(getattr(dash, "__version__", "?"))
    except ImportError:  # pragma: no cover
        dash_ver = "not installed"
    try:
        from QligFEP import __version__ as qver
    except Exception:  # pragma: no cover
        qver = "?"
    rows = [
        ("Execution mode", str(env.get("mode", "offline"))),
        ("Status", str(env.get("label", ""))),
        (
            "Can submit from this machine",
            "Yes" if env.get("can_submit_now") else "No (write bundle & submit manually)",
        ),
        ("sbatch", str(env.get("sbatch_path") or shutil.which("sbatch") or "not found on PATH")),
        ("HPC backend tier", hpc_tier),
        ("Primary action", str(env.get("primary_action_label", ""))),
        ("Python", sys.version.split()[0]),
        ("Dash", dash_ver),
        ("QligFEP", str(qver)),
        ("Platform", platform.platform()),
    ]
    return html.Table(
        className="md3-env-table",
        children=[html.Tbody([html.Tr([html.Td(k), html.Td(v)]) for k, v in rows])],
    )


def build_settings_modal(
    *,
    theme: str = "light",
    cluster_panel: Any = None,
    env: Optional[Dict[str, Any]] = None,
    hpc_tier: str = "offline",
) -> Any:
    """Build the Settings modal hosting Cluster Profiles & Scheduler + environment info."""
    html = get_dash_modules()["html"]
    env = env or get_execution_environment()
    return html.Div(
        id=SETTINGS_MODAL_ID,
        className="md3-modal-backdrop",
        style=settings_modal_style(False),
        children=[
            html.Div(
                className="md3-modal",
                role="dialog",
                children=[
                    html.Div(
                        className="md3-modal-header",
                        children=[
                            html.H3("Cluster Profiles & Scheduler", id=SETTINGS_TITLE_ID),
                            html.Button(
                                "Close",
                                id=SETTINGS_CLOSE_BTN_ID,
                                n_clicks=0,
                                className="md3-btn-secondary",
                                title="Close settings (Esc)",
                                **{"data-md3-close": "true"},
                            ),
                        ],
                    ),
                    html.Div(
                        className="md3-modal-body",
                        children=[
                            html.Div(
                                id=SETTINGS_CLUSTERS_SECTION_ID,
                                style={"display": "block"},
                                children=[cluster_panel] if cluster_panel is not None else [],
                            ),
                            html.Div(
                                id=SETTINGS_ENV_SECTION_ID,
                                style={"display": "none"},
                                children=[
                                    html.P(
                                        "Q-FEP picks the submit action from this environment: on an HPC login "
                                        "node jobs go straight to Slurm; on a workstation the GUI writes a bundle "
                                        "you rsync to the cluster and run with bash submit_all.sh.",
                                        className="md3-caption",
                                    ),
                                    build_env_info_table(env, hpc_tier=hpc_tier),
                                ],
                            ),
                        ],
                    ),
                ],
            )
        ],
    )


# ------------------------------------------------- Status pills & numbers
_STATUS_PILLS = {
    "good": ("\u25cf", "Good", "is-good"),
    "fair": ("\u25b2", "Fair", "is-fair"),
    "warn": ("\u25b2", "Fair", "is-fair"),
    "bad": ("\u2715", "Bad", "is-bad"),
    "failed": ("\u2715", "Failed", "is-bad"),
    "missing": ("\u25cb", "Missing", "is-missing"),
}


def status_pill_parts(status: Optional[str]) -> Dict[str, str]:
    """Map a QC grade (GOOD/FAIR/BAD/FAILED/MISSING, any case) onto glyph, word and CSS class."""
    key = str(status or "missing").strip().lower()
    glyph, word, cls = _STATUS_PILLS.get(key, _STATUS_PILLS["missing"])
    return {"glyph": glyph, "word": word, "className": f"md3-status-pill {cls}", "text": f"{glyph} {word}"}


def status_pill(status: Optional[str], *, title: Optional[str] = None, suffix: str = "") -> Any:
    """Render a QC status badge: glyph + word in the status colour (``● Good``, ``▲ Fair``, ``✕ Bad``)."""
    html = get_dash_modules()["html"]
    parts = status_pill_parts(status)
    kwargs = {"title": title} if title else {}
    return html.Span(
        parts["text"] + (f" \u00b7 {suffix}" if suffix else ""), className=parts["className"], **kwargs
    )


def fmt_signed(value: Optional[float], decimals: int = 2) -> str:
    """Format with an explicit sign and a true minus (U+2212); ``—`` for missing values."""
    if value is None:
        return "\u2014"
    try:
        val = float(value)
    except (TypeError, ValueError):
        return "\u2014"
    txt = f"{abs(val):.{decimals}f}"
    if float(txt) == 0.0:
        return txt
    return ("\u2212" if val < 0 else "+") + txt


def fmt_unsigned(value: Optional[float], decimals: int = 2) -> str:
    """Format an unsigned readout with fixed decimals; ``—`` when missing."""
    if value is None:
        return "\u2014"
    try:
        return f"{float(value):.{decimals}f}"
    except (TypeError, ValueError):
        return "\u2014"


# ------------------------------------------------------ Analysis shell (Task 8)
SECTION_INDEX_ID = "md3-section-index"
STICKY_INSPECTOR_ID = "md3-sticky-inspector"


def build_analysis_shell(
    sections: Sequence[Dict[str, Any]],
    main_children: Sequence[Any],
    inspector_children: Optional[Sequence[Any]] = None,
    *,
    inspector_title: str = "Inspector",
    shell_id: Optional[str] = None,
) -> Any:
    """Build the analysis-mode shell: sticky section index · main column · sticky inspector.

    ``sections`` is ``[{"id": anchor_id, "label": str, "count": optional}]`` in workflow
    order; render each main section as ``html.Section(id=anchor_id, className="md3-card")``.
    Breakpoints (inspector rail / overlay below 1440 px, horizontal index below 1024 px) are
    pure CSS; the rail button toggles ``.is-open`` through the shell's offline script.
    """
    html = get_dash_modules()["html"]
    links = [html.Div("On This Page", className="md3-section-index-title")]
    for sec in sections:
        label = [html.Span(str(sec.get("label", "")))]
        if sec.get("count") is not None:
            label.append(html.Span(str(sec.get("count")), className="md3-count"))
        links.append(html.A(label, href="#" + str(sec["id"]), className="md3-section-link"))
    nav = html.Nav(links, id=SECTION_INDEX_ID, className="md3-section-index", **{"aria-label": "Sections"})
    main = html.Div(list(main_children), className="md3-analysis-main")
    children = [nav, main]
    if inspector_children is not None:
        children.append(
            html.Aside(
                id=STICKY_INSPECTOR_ID,
                className="md3-sticky-inspector",
                children=[
                    html.Button(
                        "\u25c2",
                        className="md3-inspector-toggle",
                        n_clicks=0,
                        title=f"Show or hide the {inspector_title.lower()}",
                        **{"data-md3-toggle": "inspector", "aria-label": f"Toggle {inspector_title}"},
                    ),
                    html.Div(inspector_title, className="md3-inspector-title"),
                    html.Div(list(inspector_children)),
                ],
                **{"aria-label": inspector_title},
            )
        )
    kwargs = {"id": shell_id} if shell_id else {}
    return html.Div(
        children,
        className="md3-analysis-shell"
        if inspector_children is not None
        else "md3-analysis-shell no-inspector",
        **kwargs,
    )


def build_inspector_rows(rows: Sequence[Any]) -> Any:
    """Render ``[(label, value), ...]`` as the inspector's right-aligned definition list."""
    html = get_dash_modules()["html"]
    items = []  # type: List[Any]
    for label, value in rows:
        items.append(html.Dt(label))
        items.append(html.Dd(value))
    return html.Dl(items, className="md3-inspector-dl")


# ------------------------------------------------------ Export Figure (Task 12)
EXPORT_FIG_OPEN_TYPE = "md3-export-fig-open"
EXPORT_FIG_MODAL_ID = "md3-export-fig-modal"
EXPORT_FIG_WIDTHS_MM = (85, 114, 174)


def build_export_fig_button(graph_id: str, *, label: str = "Export Figure") -> Any:
    """Ghost header button opening the shared Export Figure dialog for ``graph_id``."""
    html = get_dash_modules()["html"]
    return html.Button(
        label,
        id={"type": EXPORT_FIG_OPEN_TYPE, "index": graph_id},
        n_clicks=0,
        className="md3-btn-ghost",
        title="Export this figure as SVG, PDF or PNG",
        **{"aria-label": f"Export figure {graph_id}"},
    )


def export_dpi_options(fmt: Optional[str]) -> List[Dict[str, Any]]:
    """DPI choices; enabled for PNG only (SVG/PDF are vector)."""
    disabled = str(fmt or "svg").lower() != "png"
    return [{"label": f"{d} DPI", "value": d, "disabled": disabled} for d in (300, 600)]


def build_export_fig_modal() -> Any:
    """Build the single Export Figure dialog (format, journal width, DPI, background)."""
    mods = get_dash_modules()
    html = mods["html"]
    dcc = mods["dcc"]

    def _row(label: str, control: Any) -> List[Any]:
        return [html.Div(label, className="md3-field-label"), control]

    grid = html.Div(
        className="md3-export-grid",
        children=_row(
            "Figure",
            dcc.Dropdown(
                id="md3-export-fig-target",
                options=[],
                value=None,
                placeholder="Select a figure",
                clearable=False,
            ),
        )
        + _row(
            "Format",
            dcc.RadioItems(
                id="md3-export-fig-format",
                className="md3-segmented",
                options=[
                    {"label": "SVG", "value": "svg"},
                    {"label": "PDF", "value": "pdf"},
                    {"label": "PNG", "value": "png"},
                ],
                value="svg",
            ),
        )
        + _row(
            "Journal Width",
            html.Div(
                style={"display": "flex", "gap": "8px", "alignItems": "center", "flexWrap": "wrap"},
                children=[
                    dcc.RadioItems(
                        id="md3-export-fig-width",
                        className="md3-segmented",
                        options=[{"label": f"{w} mm", "value": str(w)} for w in EXPORT_FIG_WIDTHS_MM]
                        + [{"label": "Custom", "value": "custom"}],
                        value="85",
                    ),
                    dcc.Input(
                        id="md3-export-fig-custom-width",
                        type="number",
                        min=20,
                        max=400,
                        step=1,
                        value=120,
                        placeholder="Width in mm",
                        className="md3-input",
                        style={"width": "112px"},
                    ),
                ],
            ),
        )
        + _row(
            "Resolution",
            dcc.RadioItems(
                id="md3-export-fig-dpi",
                className="md3-segmented",
                options=export_dpi_options("svg"),
                value=300,
            ),
        )
        + _row(
            "Background",
            dcc.RadioItems(
                id="md3-export-fig-bg",
                className="md3-segmented",
                options=[
                    {"label": "Opaque", "value": "opaque"},
                    {"label": "Transparent", "value": "transparent"},
                ],
                value="opaque",
            ),
        )
        + _row(
            "File Name",
            dcc.Input(
                id="md3-export-fig-filename",
                type="text",
                value="qfep_figure",
                placeholder="File name without extension",
                className="md3-input",
                style={"width": "100%"},
            ),
        ),
    )
    return html.Div(
        id=EXPORT_FIG_MODAL_ID,
        className="md3-modal-backdrop",
        style={"display": "none"},
        children=[
            html.Div(
                className="md3-modal is-narrow",
                role="dialog",
                children=[
                    html.Div(
                        className="md3-modal-header",
                        children=[
                            html.H3("Export Figure"),
                            html.Span(
                                "MD\u00b3 Publication Figure Guide: Arial 5\u20137 pt, white background",
                                className="md3-caption",
                            ),
                        ],
                    ),
                    html.Div(
                        className="md3-modal-body",
                        children=[grid, html.Div(id="md3-export-fig-status", style={"marginTop": "12px"})],
                    ),
                    html.Div(
                        className="md3-modal-footer",
                        children=[
                            html.Button(
                                "Cancel",
                                id="md3-export-fig-cancel",
                                n_clicks=0,
                                className="md3-btn-secondary",
                                title="Close without exporting (Esc)",
                                **{"data-md3-close": "true"},
                            ),
                            html.Button(
                                "Apply",
                                id="md3-export-fig-apply",
                                n_clicks=0,
                                className="md3-btn-secondary",
                                title="Remember these settings for the next export",
                            ),
                            html.Button(
                                "Export", id="md3-export-fig-export", n_clicks=0, className="md3-btn"
                            ),
                        ],
                    ),
                ],
                **{"aria-label": "Export figure"},
            )
        ],
    )


def export_figure_file(
    figure: Dict[str, Any],
    *,
    fmt: str = "svg",
    width_mm: float = 85.0,
    dpi: int = 300,
    background: str = "opaque",
    out_path: Union[str, Path],
    aspect: Optional[float] = None,
) -> Path:
    """Write ``figure`` with MD³ publication styling at ``width_mm`` (kaleido backend).

    Vector formats are sized at 96 px/inch so the file is exactly ``width_mm`` wide; PNG is
    rendered at ``dpi`` (pixel width = width_mm / 25.4 × dpi). Fonts become Arial 7 pt
    (ticks 6 pt) and the background is white (opaque) or transparent. Data are untouched.
    """
    import plotly.graph_objects as go
    import plotly.io as pio

    fmt_key = str(fmt or "svg").lower()
    if fmt_key not in ("svg", "pdf", "png"):
        raise ValueError(f"Unsupported export format {fmt!r}")
    fig = go.Figure(figure)
    width_px = float(width_mm) / 25.4 * 96.0
    layout = figure.get("layout") or {}
    if aspect is None:
        w0 = float(layout.get("width") or 0) or 640.0
        h0 = float(layout.get("height") or 0) or 450.0
        aspect = h0 / w0
    height_px = max(80.0, width_px * float(aspect))
    pt = 96.0 / 72.0
    bg = "rgba(0,0,0,0)" if str(background).lower() == "transparent" else "white"
    fig.update_layout(
        template="plotly_white",
        width=int(round(width_px)),
        height=int(round(height_px)),
        font={"family": "Arial", "size": 7 * pt, "color": "black"},
        paper_bgcolor=bg,
        plot_bgcolor=bg,
        margin={"l": 40, "r": 12, "t": 28, "b": 36},
    )
    fig.update_xaxes(tickfont={"size": 6 * pt}, title_font={"size": 7 * pt})
    fig.update_yaxes(tickfont={"size": 6 * pt}, title_font={"size": 7 * pt})
    scale = float(dpi) / 96.0 if fmt_key == "png" else 1.0
    w_px = int(round(width_px))
    h_px = int(round(height_px))
    try:
        data = pio.to_image(fig, format=fmt_key, width=w_px, height=h_px, scale=scale)
    except Exception:
        from kaleido.scopes.plotly import PlotlyScope

        data = PlotlyScope().transform(
            fig.to_plotly_json(), format=fmt_key, width=w_px, height=h_px, scale=scale
        )
    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(data)
    return target


# ------------------------------------------------------ Membrane Prep Modal
MEMBRANE_OPEN_TYPE = "md3-membrane-open"
MEMBRANE_MODAL_ID = "md3-membrane-modal"


def build_membrane_prep_button(tab_id: str, *, label: str = "Prepare Membrane") -> Any:
    """Button opening the shared Membrane / GPCR Prep dialog for ``tab_id``."""
    html = get_dash_modules()["html"]
    return html.Button(
        label,
        id={"type": MEMBRANE_OPEN_TYPE, "index": tab_id},
        n_clicks=0,
        className="md3-btn-secondary",
        title="Embed receptor in POPC membrane (OpenMM + Lipid21) or import PyMemDyn MDoutput.tgz",
        **{"aria-label": f"Prepare membrane for {tab_id}"},
    )


def build_membrane_prep_modal() -> Any:
    """Build the shared Membrane / GPCR Prep modal (OpenMM Lipid21 or PyMemDyn importer)."""
    from ..services.membrane_service import (
        MEMBRANE_DEFAULT_EQUIL_NS,
        MEMBRANE_DEFAULT_IONIC_STRENGTH,
        get_membrane_water_models,
    )

    mods = get_dash_modules()
    html = mods["html"]
    dcc = mods["dcc"]
    water_models = list(get_membrane_water_models())
    default_water = water_models[0] if water_models else "TIP3P"

    def _row(label: str, control: Any) -> List[Any]:
        return [html.Div(label, className="md3-field-label"), control]

    grid = html.Div(
        className="md3-export-grid",
        children=_row(
            "Backend",
            dcc.RadioItems(
                id="md3-mem-backend",
                className="md3-segmented",
                options=[
                    {"label": "OpenMM + Lipid21", "value": "openmm"},
                    {"label": "PyMemDyn MDoutput.tgz", "value": "pymemdyn"},
                ],
                value="openmm",
            ),
        )
        + _row(
            "Input PDB / MDoutput",
            dcc.Input(
                id="md3-mem-input-path",
                type="text",
                value="",
                placeholder="/path/to/receptor.pdb or MDoutput.tgz",
                className="md3-input",
                style={"width": "100%"},
            ),
        )
        + _row(
            "Output Directory",
            dcc.Input(
                id="md3-mem-out-dir",
                type="text",
                value="./membrane_prep",
                placeholder="./membrane_prep",
                className="md3-input",
                style={"width": "100%"},
            ),
        )
        + _row(
            "Water Model",
            dcc.Dropdown(
                id="md3-mem-water-model",
                options=[{"label": w, "value": w} for w in water_models],
                value=default_water,
                clearable=False,
            ),
        )
        + _row(
            "NaCl Molarity (M)",
            dcc.Input(
                id="md3-mem-ionic-strength",
                type="number",
                value=MEMBRANE_DEFAULT_IONIC_STRENGTH,
                min=0.0,
                max=2.0,
                step=0.05,
                className="md3-input",
                style={"width": "120px"},
            ),
        )
        + _row(
            "Equilibration (ns)",
            dcc.Input(
                id="md3-mem-equil-ns",
                type="number",
                value=MEMBRANE_DEFAULT_EQUIL_NS,
                min=0.0,
                step=0.5,
                className="md3-input",
                style={"width": "120px"},
            ),
        )
        + _row(
            "SLURM Export",
            dcc.Checklist(
                id="md3-mem-write-slurm",
                options=[{"label": " Write qmem_prep.slurm script", "value": "on"}],
                value=[],
                labelStyle={"fontSize": "0.86rem"},
            ),
        ),
    )

    return html.Div(
        id=MEMBRANE_MODAL_ID,
        className="md3-modal-backdrop",
        style={"display": "none"},
        children=[
            html.Div(
                className="md3-modal is-narrow",
                role="dialog",
                children=[
                    html.Div(
                        className="md3-modal-header",
                        children=[
                            html.H3("Membrane & GPCR Preparation"),
                            html.Span(
                                "Embed in POPC bilayer via OpenMM + Lipid21 or import PyMemDyn MDoutput.tgz",
                                className="md3-caption",
                            ),
                        ],
                    ),
                    html.Div(
                        className="md3-modal-body",
                        children=[
                            grid,
                            html.Pre(
                                id="md3-mem-cli-preview",
                                className="md3-log-pre",
                                style={"marginTop": "10px"},
                                children="Configure inputs and click Dry-Run Plan or Run Membrane Prep.",
                            ),
                            html.Div(id="md3-mem-status", className="md3-caption", style={"marginTop": "8px"}),
                        ],
                    ),
                    html.Div(
                        className="md3-modal-footer",
                        children=[
                            html.Button(
                                "Close",
                                id="md3-mem-cancel-btn",
                                n_clicks=0,
                                className="md3-btn-secondary",
                                title="Close without applying (Esc)",
                                **{"data-md3-close": "true"},
                            ),
                            html.Button(
                                "Dry-Run Plan",
                                id="md3-mem-dryrun-btn",
                                n_clicks=0,
                                className="md3-btn-secondary",
                            ),
                            html.Button(
                                "Run & Apply PDB",
                                id="md3-mem-run-btn",
                                n_clicks=0,
                                className="md3-btn",
                            ),
                        ],
                    ),
                ],
                **{"aria-label": "Membrane preparation"},
            )
        ],
    )


__all__ = [
    "EXPORT_FIG_MODAL_ID",
    "EXPORT_FIG_OPEN_TYPE",
    "SECTION_INDEX_ID",
    "STICKY_INSPECTOR_ID",
    "TOOL_TAB_IDS",
    "TOOL_TAB_LABELS",
    "build_analysis_shell",
    "build_export_fig_button",
    "build_export_fig_modal",
    "build_membrane_prep_button",
    "build_membrane_prep_modal",
    "MEMBRANE_MODAL_ID",
    "MEMBRANE_OPEN_TYPE",
    "build_inspector_rows",
    "export_dpi_options",
    "export_figure_file",
    "fmt_signed",
    "fmt_unsigned",
    "status_pill",
    "status_pill_parts",
    "tool_tab_class",
    "tool_tab_id",
    "HOME_NEW_BTN_ID",
    "HOME_OPEN_BTN_ID",
    "HOME_VIEW_ID",
    "LOCKUP_HOME_BTN_ID",
    "MENU_EXPORT_FIG_ID",
    "MENU_HOME_ID",
    "METHOD_IDS",
    "METHOD_SPECS",
    "METHOD_VIEW_ID",
    "MODE_ANALYZE",
    "MODE_OPTIONS",
    "MODE_SETUP",
    "QUICKPICK_TYPE",
    "TOOL_LABELS",
    "VIEW_HOME",
    "VIEW_METHOD_SELECT",
    "VIEW_WORKSPACE",
    "WORKSPACE_VIEW_ID",
    "build_advanced_details",
    "build_env_info_table",
    "build_field",
    "build_home_view",
    "build_menubar",
    "build_method_select_view",
    "build_setting_row",
    "build_settings_modal",
    "build_submit_panel",
    "build_toggle_switch",
    "discover_demo_projects",
    "dispatch_submission",
    "get_execution_environment",
    "load_recent_projects",
    "manual_submit_commands",
    "menu_method_id",
    "method_card_id",
    "method_logo_id",
    "normalize_mode",
    "remember_recent_project",
    "render_dispatch_result",
    "settings_modal_style",
    "toggle_is_on",
    "view_style",
    "workflow_to_method",
]
