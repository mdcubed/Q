"""Q-FEP GUI v3 shell views: Home, Method chooser, Settings, Help & Experimental Data modals.

Also hosts small shared UI helpers used by Setup and Results tabs (labeled setting rows,
ON/OFF pill toggle switches, ``<details>`` advanced overrides, Smart HPC-vs-Local submit
panel, status pills, Export Figure dialog, and legacy ``build_analysis_shell`` until
Phases 3-4 migrate all tabs onto ``results_layout.py``).

All Dash imports happen lazily through :func:`QligFEP.gui.get_dash_modules`, and all
code stays Python 3.6 (``simba`` Dash 1.14.0) and Dash 4.x compatible.
"""

import json
import platform
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Union

from .. import TOOL_LABELS, get_dash_modules, tool_logo_data_uri
from .hints import with_hint
from .icons import ICON_COLOR_HEADING, ICON_COLOR_PRIMARY, icon_button, render_icon
from .project_bar import detect_project_layout, project_has_results

# --------------------------------------------------------------------------- IDs
VIEW_HOME = "home"
VIEW_METHOD_SELECT = "method_select"
VIEW_WORKSPACE = "workspace"
VIEWS = (VIEW_HOME, VIEW_METHOD_SELECT, VIEW_WORKSPACE)

MODE_SETUP = "setup"
MODE_ANALYZE = "analyze"
MODE_OPTIONS = [
    {"label": "Setup", "value": MODE_SETUP},
    {"label": "Results", "value": MODE_ANALYZE},
]

METHOD_IDS = ("qligfep", "qresfep", "qabfe")

LOCKUP_HOME_BTN_ID = "md3-lockup-home-btn"

HOME_VIEW_ID = "md3-home-view"
HOME_LOGO_ID = "md3-home-logo"
HOME_NEW_BTN_ID = "md3-home-new-btn"
HOME_OPEN_BTN_ID = "md3-home-open-btn"
HOME_DOCS_BTN_ID = "md3-home-docs-btn"
HOME_CITE_BTN_ID = "md3-home-cite-btn"
QUICKPICK_TYPE = "md3-quickpick"
RECENT_PICK_TYPE = "md3-recent-pick"
RECENT_REMOVE_TYPE = "md3-recent-remove"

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
SETTINGS_TAB_SWITCH_ID = "md3-settings-tab-switch"
SETTINGS_CLUSTERS_SECTION_ID = "md3-settings-clusters-section"
SETTINGS_ENV_SECTION_ID = "md3-settings-env-section"

DOCS_MODAL_ID = "md3-docs-modal"
DOCS_CLOSE_BTN_ID = "md3-docs-close-btn"
TUTORIALS_MODAL_ID = "md3-tutorials-modal"
TUTORIALS_CLOSE_BTN_ID = "md3-tutorials-close-btn"
TUTORIALS_BROWSE_BTN_ID = "md3-tutorials-browse-btn"
CITE_MODAL_ID = "md3-cite-modal"
CITE_CLOSE_BTN_ID = "md3-cite-close-btn"
CITE_COPY_BTN_ID = "md3-cite-copy-btn"
CITE_TEXT_ID = "md3-cite-text"
CITE_STATUS_ID = "md3-cite-status"
ABOUT_MODAL_ID = "md3-about-modal"
ABOUT_CLOSE_BTN_ID = "md3-about-close-btn"

EXP_DATA_MODAL_ID = "md3-exp-data-modal"
EXP_DATA_CLOSE_BTN_ID = "md3-exp-data-close-btn"
EXP_DATA_APPLY_BTN_ID = "md3-exp-data-apply-btn"
EXP_DATA_PATH_ID = "md3-exp-data-path"
EXP_DATA_UPLOAD_ID = "md3-exp-data-upload"
EXP_DATA_STATUS_ID = "md3-exp-data-status"

METHOD_SPECS = (
    {
        "id": "qligfep",
        "menu_label": "QligFEP (Ligand RBFE)",
        "title": "QligFEP",
        "tagline": "Ligand RBFE",
        "description": "Relative binding free energies across a ligand perturbation map.",
        "typical_inputs": "Typical inputs: ligand SDF/SMILES, receptor PDB, force field",
    },
    {
        "id": "qresfep",
        "menu_label": "QresFEP (Mutation FEP)",
        "title": "QresFEP",
        "tagline": "Mutation FEP",
        "description": "Protein residue mutation \u0394\u0394G scans with tripeptide reference legs.",
        "typical_inputs": "Typical inputs: prepared protein PDB, chain, residue mutations",
    },
    {
        "id": "qabfe",
        "menu_label": "Q-ABFE (Absolute BFE)",
        "title": "Q-ABFE",
        "tagline": "Absolute BFE",
        "description": "Absolute binding & hydration free energies with Boresch restraints.",
        "typical_inputs": "Typical inputs: receptor PDB, ligand SDF/MOL2, Boresch anchors",
    },
)

_DEMO_READABLE_NAMES = {
    "01_qligfep_windowed_tyk2": "TYK2 \u00b7 QligFEP windowed",
    "02_qligfep_windowed_5ht2a_2cb_2ch": "5-HT2A \u00b7 QligFEP GPCR",
    "03_qligfep_neq_tyk2": "TYK2 \u00b7 QligFEP NEQ",
    "04_qresfep_t4l": "T4L \u00b7 QresFEP mutation scan",
    "05_qabfe_eq_batch": "Batch \u00b7 Q-ABFE equilibrium",
    "06_qabfe_neq": "Batch \u00b7 Q-ABFE NEQ",
}

_METHOD_BADGES = {
    "qligfep": "QligFEP",
    "qresfep": "QresFEP",
    "qabfe": "Q-ABFE",
    "qabfe_batch": "Q-ABFE",
}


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
    """Detect HPC vs local execution via ``QligFEP.gui.hpc.detect_execution_environment``."""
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
    """Return an ON/OFF pill switch (``dcc.Checklist`` styled by ``.md3-toggle-switch``)."""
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


def _extract_setting_control_id(control: Any) -> Optional[str]:
    cid = getattr(control, "id", None)
    if isinstance(cid, str) and cid:
        return cid
    children = getattr(control, "children", None)
    if isinstance(children, (list, tuple)):
        for ch in children:
            found = _extract_setting_control_id(ch)
            if found:
                return found
    elif children is not None:
        return _extract_setting_control_id(children)
    return None


def build_setting_row(
    label: str,
    help_text: str,
    control: Any,
    *,
    row_id: Optional[str] = None,
    wide: bool = False,
    hint_key: Optional[str] = None,
) -> Any:
    """Return a compact 40 px labeled setting row with explanation moved into a hover hint."""
    html = get_dash_modules()["html"]
    kwargs = {"id": row_id} if row_id else {}
    if label:
        kwargs["data-a11y-label"] = label
    ctrl_id = _extract_setting_control_id(control)
    lbl_inner = (
        html.Label(label, htmlFor=ctrl_id, className="md3-setting-label")
        if ctrl_id
        else html.Span(label, className="md3-setting-label")
    )
    label_node = with_hint(
        lbl_inner,
        hint_key,
        text=(None if hint_key else (help_text or label)),
    )
    return html.Div(
        className="md3-setting-row md3-setting-row--compact",
        children=[
            html.Div(className="md3-setting-text", children=[label_node]),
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
    """Return the Smart HPC-vs-Local submit panel."""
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
    """Render the outcome of :func:`dispatch_submission`."""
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


# ---------------------------------------------------------------- Home view
def _recent_projects_path() -> Path:
    return Path.home() / ".qgui" / "recent_projects.json"


def _format_last_opened(ts: Any) -> str:
    if ts is None:
        return "Recently"
    try:
        epoch = float(ts)
    except (TypeError, ValueError):
        return str(ts) or "Recently"
    delta = max(0.0, time.time() - epoch)
    if delta < 60:
        return "Just now"
    if delta < 3600:
        return f"{int(delta // 60)}m ago"
    if delta < 86400:
        return f"{int(delta // 3600)}h ago"
    return datetime.fromtimestamp(epoch).strftime("%Y-%m-%d")


def format_project_status_summary(project_info: Dict[str, Any]) -> str:
    """Produce a concise one-line status string using per-tier glyph counts (§4.3)."""
    if not project_info.get("exists"):
        return "Missing folder"
    n_bad = project_info.get("n_bad")
    n_fair = project_info.get("n_fair")
    n_good = project_info.get("n_good")
    glyphs = []  # type: List[str]
    if n_bad is not None and int(n_bad) > 0:
        glyphs.append(f"\u2715 {int(n_bad)}")
    if n_fair is not None and int(n_fair) > 0:
        glyphs.append(f"\u25b2 {int(n_fair)}")
    if n_good is not None and int(n_good) > 0:
        glyphs.append(f"\u25cf {int(n_good)}")
    if glyphs:
        return " ".join(glyphs)
    if project_info.get("n_edges") is not None:
        n_edges = int(project_info["n_edges"])
        n_flagged = project_info.get("n_flagged")
        if n_flagged is not None and int(n_flagged) > 0:
            ok_n = max(0, n_edges - int(n_flagged))
            parts = [f"\u25b2 {int(n_flagged)}"]
            if ok_n > 0:
                parts.append(f"\u25cf {ok_n}")
            return " ".join(parts)
        return f"\u25cf {n_edges}" if n_edges > 0 else "0 edges"
    if project_info.get("n_mutations") is not None:
        return f"{int(project_info['n_mutations'])} mutations"
    if project_info.get("n_targets") is not None:
        return f"{int(project_info['n_targets'])} targets"
    if project_has_results(project_info):
        return "Results ready"
    return "Setup only"


def _is_batch_child(path_str: str, all_resolved: Sequence[Path]) -> bool:
    """True when another entry in ``all_resolved`` is an ancestor (batch parent) of ``path_str``."""
    try:
        cur = Path(path_str).resolve()
    except OSError:
        return False
    for other in all_resolved:
        if other != cur and other in cur.parents:
            return True
    return False


def remove_recent_project(
    project_path: str,
    path: Optional[Union[str, Path]] = None,
) -> None:
    """Remove ``project_path`` from ``~/.qgui/recent_projects.json`` (best-effort, never raises)."""
    target = Path(path) if path else _recent_projects_path()
    try:
        if not target.is_file():
            return
        existing = json.loads(target.read_text(encoding="utf-8"))
        if not isinstance(existing, list):
            return
        try:
            rm_res = str(Path(project_path).resolve())
        except OSError:
            rm_res = str(project_path)
        kept = []
        for entry in existing:
            ep = str(entry.get("path") if isinstance(entry, dict) else entry)
            try:
                ep_res = str(Path(ep).resolve())
            except OSError:
                ep_res = ep
            if ep != str(project_path) and ep_res != rm_res:
                kept.append(entry)
        target.write_text(json.dumps(kept, indent=2), encoding="utf-8")
    except (OSError, ValueError, TypeError):
        return


def load_recent_projects(limit: int = 8, path: Optional[Union[str, Path]] = None) -> List[str]:
    """Return up to ``limit`` existing recent project paths from ``~/.qgui/recent_projects.json``."""
    target = Path(path) if path else _recent_projects_path()
    try:
        data = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    out = []  # type: List[str]
    for item in data if isinstance(data, list) else []:
        raw_p = item.get("path") if isinstance(item, dict) else item
        p = str(raw_p or "")
        if p and p not in out and Path(p).is_dir():
            out.append(p)
        if len(out) >= limit:
            break
    return out


def load_recent_project_entries(
    limit: int = 8,
    path: Optional[Union[str, Path]] = None,
) -> List[Dict[str, Any]]:
    """Return rich recent-project metadata entries (method badge, path, timestamp, status)."""
    target = Path(path) if path else _recent_projects_path()
    try:
        data = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []

    raw_entries = []  # type: List[Dict[str, Any]]
    seen = set()
    resolved_all = []  # type: List[Path]
    for item in data if isinstance(data, list) else []:
        if isinstance(item, dict):
            p_str = str(item.get("path") or "")
            stored_ts = item.get("last_opened")
            stored_summary = str(item.get("status_summary") or "")
        else:
            p_str = str(item or "")
            stored_ts = None
            stored_summary = ""
        if not p_str:
            continue
        p_obj = Path(p_str)
        if not p_obj.is_dir():
            continue
        try:
            res_p = p_obj.resolve()
            key = str(res_p)
        except OSError:
            res_p = p_obj
            key = p_str
        if key in seen:
            continue
        seen.add(key)
        resolved_all.append(res_p)
        info = detect_project_layout(p_str)
        wf = str(info.get("workflow") or "unknown")
        badge = _METHOD_BADGES.get(wf, "Folder")
        status_txt = stored_summary or format_project_status_summary(info)
        if "flagged" in status_txt:
            status_txt = format_project_status_summary(info)
        raw_entries.append(
            {
                "path": p_str,
                "name": p_obj.name or p_str,
                "workflow": wf,
                "method_badge": badge,
                "last_opened_label": _format_last_opened(stored_ts),
                "status_summary": status_txt,
            }
        )
    out = [rec for rec in raw_entries if not _is_batch_child(rec["path"], resolved_all)]
    return out[:limit]


def remember_recent_project(
    project_path: str,
    path: Optional[Union[str, Path]] = None,
    limit: int = 10,
    *,
    workflow: Optional[str] = None,
    status_summary: Optional[str] = None,
) -> None:
    """Prepend ``project_path`` to ``~/.qgui/recent_projects.json`` (best-effort, never raises)."""
    if not project_path:
        return
    target = Path(path) if path else _recent_projects_path()
    try:
        existing = json.loads(target.read_text(encoding="utf-8")) if target.is_file() else []
        if not isinstance(existing, list):
            existing = []
        new_entry = {
            "path": str(project_path),
            "last_opened": time.time(),
            "workflow": str(workflow or ""),
            "status_summary": str(status_summary or ""),
        }
        items = [new_entry]
        for entry in existing:
            ep = str(entry.get("path") if isinstance(entry, dict) else entry)
            if ep and ep != str(project_path):
                items.append(entry)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(items[:limit], indent=2), encoding="utf-8")
    except (OSError, ValueError, TypeError):
        return


def discover_demo_projects(limit: int = 6) -> List[Dict[str, str]]:
    """Return ``[{"label", "path"}]`` with readable demo names."""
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
        raw_name = child.name
        if raw_name in _DEMO_READABLE_NAMES:
            label = _DEMO_READABLE_NAMES[raw_name]
        else:
            cleaned = raw_name[3:] if (len(raw_name) > 3 and raw_name[:2].isdigit() and raw_name[2] == "_") else raw_name
            label = cleaned.replace("_", " ").replace("qabfe", "Q-ABFE").replace("qligfep", "QligFEP").replace("qresfep", "QresFEP")
        out.append({"label": label, "path": str(child)})
    return out


def _build_home_recent_rows(rec_entries: Sequence[Mapping[str, Any]]) -> List[Any]:
    """Render Recent Projects row list with hover remove buttons."""
    html = get_dash_modules()["html"]
    recent_rows = []  # type: List[Any]
    seen_recent = set()
    for rec in rec_entries:
        p_str = str(rec.get("path") or "")
        if not p_str:
            continue
        try:
            r_key = str(Path(p_str).resolve())
        except OSError:
            r_key = p_str
        if r_key in seen_recent:
            continue
        seen_recent.add(r_key)
        nm = str(rec.get("name") or Path(p_str).name)
        recent_rows.append(
            html.Div(
                className="md3-recent-item",
                children=[
                    with_hint(
                        html.Button(
                            id={"type": RECENT_PICK_TYPE, "index": p_str},
                            n_clicks=0,
                            type="button",
                            className="md3-recent-row",
                            children=[
                                html.Span(str(rec.get("method_badge") or "Folder"), className="md3-recent-badge"),
                                html.Div(
                                    className="md3-recent-main",
                                    children=[html.Span(nm, className="md3-recent-name")],
                                ),
                                html.Div(
                                    className="md3-recent-meta",
                                    children=[
                                        html.Span(str(rec.get("status_summary") or ""), className="md3-recent-status"),
                                        html.Span(str(rec.get("last_opened_label") or ""), className="md3-caption"),
                                    ],
                                ),
                            ],
                        ),
                        "topbar.recent_item",
                        text=p_str,
                    ),
                    with_hint(
                        html.Button(
                            "\u2715",
                            id={"type": RECENT_REMOVE_TYPE, "index": p_str},
                            n_clicks=0,
                            type="button",
                            className="md3-recent-remove",
                            **{"aria-label": f"Remove {nm} from recent projects"},
                        ),
                        "home.recent.remove",
                    ),
                ],
            )
        )
    return recent_rows


def build_home_view(
    *,
    theme: str = "light",
    demo_projects: Optional[Iterable[Dict[str, str]]] = None,
    recent_projects: Optional[Iterable[Union[str, Dict[str, Any]]]] = None,
    visible: bool = True,
    version: str = "",
) -> Any:
    """Build the focused v3 starting page (§3.2): hero, 2 action cards, Recent Projects, Try a Demo, Home footer."""
    html = get_dash_modules()["html"]
    demos = list(demo_projects if demo_projects is not None else discover_demo_projects())

    if recent_projects is not None:
        rec_entries = []  # type: List[Dict[str, Any]]
        for item in recent_projects:
            if isinstance(item, dict):
                rec_entries.append(item)
            else:
                p_str = str(item)
                if not p_str:
                    continue
                info = detect_project_layout(p_str)
                wf = str(info.get("workflow") or "unknown")
                rec_entries.append(
                    {
                        "path": p_str,
                        "name": Path(p_str).name or p_str,
                        "workflow": wf,
                        "method_badge": _METHOD_BADGES.get(wf, "Folder"),
                        "last_opened_label": "Recently",
                        "status_summary": format_project_status_summary(info),
                    }
                )
    else:
        rec_entries = load_recent_project_entries(limit=8)
    recent_rows = _build_home_recent_rows(rec_entries)

    demo_chips = []  # type: List[Any]
    seen_demos = set()
    for demo in demos:
        d_path = str(demo.get("path") or "")
        if not d_path:
            continue
        try:
            d_key = str(Path(d_path).resolve())
        except OSError:
            d_key = d_path
        if d_key in seen_demos:
            continue
        seen_demos.add(d_key)
        demo_chips.append(
            with_hint(
                html.Button(
                    demo["label"],
                    id={"type": QUICKPICK_TYPE, "index": d_path},
                    n_clicks=0,
                    type="button",
                    className="md3-chip-btn",
                ),
                "home.demo.open",
                text=d_path,
            )
        )

    children_blocks = [
        html.Div(
            className="md3-hero",
            children=[
                html.Img(
                    id=HOME_LOGO_ID,
                    src=tool_logo_data_uri("qfep", "lockup", "light"),
                    alt="Q-FEP",
                    className="md3-hero-logo",
                ),
                html.H1("Free Energy Perturbation Workbench", className="md3-hero-title"),
            ],
        ),
        html.Div(
            className="md3-action-grid",
            children=[
                with_hint(
                    html.Button(
                        id=HOME_NEW_BTN_ID,
                        n_clicks=0,
                        type="button",
                        className="md3-action-card",
                        children=[
                            html.Span(
                                render_icon("plus", size=28, color=ICON_COLOR_PRIMARY),
                                className="md3-action-icon",
                            ),
                            html.Span("New Project", className="md3-action-title"),
                        ],
                    ),
                    "home.new_project",
                ),
                with_hint(
                    html.Button(
                        id=HOME_OPEN_BTN_ID,
                        n_clicks=0,
                        type="button",
                        className="md3-action-card",
                        children=[
                            html.Span(
                                render_icon("folder", size=28, color=ICON_COLOR_PRIMARY),
                                className="md3-action-icon",
                            ),
                            html.Span("Open Project", className="md3-action-title"),
                        ],
                    ),
                    "home.open_project",
                ),
            ],
        ),
    ]

    if recent_rows:
        children_blocks.append(
            html.Section(
                id="md3-recent-projects-section",
                className="md3-home-section",
                children=[
                    html.Div(
                        className="md3-eyebrow",
                        children=[
                            html.Span(className="md3-eyebrow-rule"),
                            html.Span("Recent Projects"),
                        ],
                    ),
                    html.Div(id="md3-home-recent-list", className="md3-recent-list", children=recent_rows),
                ],
            )
        )

    demo_bar_children = (
        [html.Span("Try a demo", className="md3-quickpick-label")] + demo_chips
        if demo_chips
        else [html.Span("Open a project folder to load any QligFEP, QresFEP or Q-ABFE run.", className="md3-caption")]
    )
    children_blocks.append(
        html.Div(className="md3-quickpick", id="md3-quickpick-bar", children=demo_bar_children)
    )

    ver_label = f"Q-FEP v{version}" if version else "Q-FEP Workbench"
    children_blocks.append(
        html.Footer(
            id="md3-home-footer",
            className="md3-home-footer",
            children=[
                html.Span(
                    "MD\u00b3 Group \u2014 Mechanistic Drug Design and Discovery \u00b7 University of Copenhagen"
                ),
                html.Div(
                    className="md3-home-footer-links",
                    children=[
                        html.Span(ver_label, className="md3-caption"),
                        html.Button(
                            "Documentation",
                            id=HOME_DOCS_BTN_ID,
                            n_clicks=0,
                            type="button",
                            className="md3-btn-ghost md3-home-footer-btn",
                        ),
                        html.Button(
                            "Cite Q-FEP",
                            id=HOME_CITE_BTN_ID,
                            n_clicks=0,
                            type="button",
                            className="md3-btn-ghost md3-home-footer-btn",
                        ),
                    ],
                ),
            ],
        )
    )

    return html.Div(
        id=HOME_VIEW_ID,
        className="md3-view md3-home",
        style={"display": "flex"} if visible else {"display": "none"},
        children=children_blocks,
    )


# ---------------------------------------------------------- Method selector
def build_method_select_view(*, theme: str = "light", visible: bool = False) -> Any:
    """Build the Method selector with three method cards (no 'Mode A' jargon)."""
    html = get_dash_modules()["html"]
    cards = []
    for spec in METHOD_SPECS:
        cards.append(
            with_hint(
                html.Button(
                    id=method_card_id(spec["id"]),
                    n_clicks=0,
                    type="button",
                    className="md3-method-card",
                    children=[
                        html.Img(
                            id=method_logo_id(spec["id"]),
                            src=tool_logo_data_uri(spec["id"], "mark", "light"),
                            alt=spec["title"],
                            className="md3-method-logo",
                        ),
                        html.Span(spec["title"], className="md3-method-title"),
                        html.Span(spec["tagline"], className="md3-eyebrow", style={"marginBottom": "0"}),
                        html.Span(spec["description"], className="md3-method-desc"),
                        html.Span(spec["typical_inputs"], className="md3-caption md3-method-inputs"),
                        html.Span("Start setup \u2192", className="md3-method-cta"),
                    ],
                ),
                "home.method." + spec["id"],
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
                        "\u2190 Back to Home",
                        id=METHOD_BACK_BTN_ID,
                        n_clicks=0,
                        type="button",
                        className="md3-back-btn",
                    ),
                    html.H2("Choose a free-energy method"),
                    html.Span("Opens the method workspace in Setup", className="md3-caption"),
                ],
            ),
            html.Div(className="md3-method-grid", children=cards),
        ],
    )


# ---------------------------------------------------------- Settings modal
def settings_modal_style(is_open: bool) -> Dict[str, str]:
    """Inline style for modal backdrops (flex when open)."""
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
    """Build the Settings modal hosting Cluster Profiles & Scheduler + Environment Info."""
    mods = get_dash_modules()
    html = mods["html"]
    dcc = mods["dcc"]
    env = env or get_execution_environment()
    return html.Div(
        id=SETTINGS_MODAL_ID,
        className="md3-modal-backdrop",
        style=settings_modal_style(False),
        children=[
            html.Div(
                className="md3-modal",
                role="dialog",
                **{"aria-label": "Settings"},
                children=[
                    html.Div(
                        className="md3-modal-header",
                        children=[
                            html.H3("Settings", id=SETTINGS_TITLE_ID),
                            html.Div(
                                style={"display": "flex", "alignItems": "center", "gap": "12px"},
                                children=[
                                    dcc.RadioItems(
                                        id=SETTINGS_TAB_SWITCH_ID,
                                        className="md3-segmented",
                                        options=[
                                            {"label": "Cluster Profiles", "value": "clusters"},
                                            {"label": "Environment", "value": "env"},
                                        ],
                                        value="clusters",
                                    ),
                                    icon_button(
                                        SETTINGS_CLOSE_BTN_ID,
                                        "close",
                                        aria_label="Close settings",
                                        hint_key="modal.close",
                                        className="md3-icon-btn",
                                        color=ICON_COLOR_HEADING,
                                        **{"data-md3-close": "true"},
                                    ),
                                ],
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
                    html.Div(
                        className="md3-modal-footer",
                        style={"display": "flex", "justifyContent": "space-between", "alignItems": "center", "gap": "8px"},
                        children=[
                            with_hint(
                                html.Button(
                                    "Reset panel layout",
                                    id="md3-reset-layout-btn",
                                    n_clicks=0,
                                    type="button",
                                    className="md3-btn-secondary",
                                ),
                                "settings.reset_layout",
                            ),
                            html.Span(id="md3-reset-layout-status", className="md3-caption"),
                        ],
                    ),
                ],
            )
        ],
    )


# -------------------------------- Help & Experimental Data modals (v3 §3.1)
_CITATION_TEXT = (
    "@article{jespers2019qligfep,\n"
    "  title={QligFEP: an automated workflow for small molecule free energy calculations in Q},\n"
    "  author={Jespers, Willem and Esguerra, Mauricio and Aqvist, Johan and Gutierrez-de-Teran, Hugo},\n"
    "  journal={Journal of Cheminformatics},\n"
    "  volume={11},\n"
    "  number={1},\n"
    "  pages={26},\n"
    "  year={2019},\n"
    "  doi={10.1186/s13321-019-0348-5}\n"
    "}\n\n"
    "@article{jespers2019qresfep,\n"
    "  title={QresFEP: an automated protocol for free energy calculations of protein mutations in Q},\n"
    "  author={Jespers, Willem and Isaksen, Geir V and Andberg, Tor A H and Vasile, Silvana and "
    "van Veen, Arie and Aqvist, Johan and Brandsdal, Bjorn O and Gutierrez-de-Teran, Hugo},\n"
    "  journal={Journal of Chemical Theory and Computation},\n"
    "  volume={15},\n"
    "  number={10},\n"
    "  pages={5461--5473},\n"
    "  year={2019}\n"
    "}"
)


def _load_offline_docs_markdown(*, version: str = "") -> str:
    """Read ``docs/qfep_gui.md`` offline from repo root if available."""
    ver_label = f"v{version}" if version else "Workbench"
    try:
        docs_path = Path(__file__).resolve().parents[4] / "docs" / "qfep_gui.md"
        if docs_path.is_file():
            raw = docs_path.read_text(encoding="utf-8")
            # Strip GitHub HTML <p align="center"> header block if present
            if raw.lstrip().startswith("<p "):
                idx = raw.find("</p>")
                if idx != -1:
                    raw = raw[idx + 4 :].lstrip()
            if version:
                raw = raw.replace("Q-FEP GUI v3.0", f"Q-FEP {ver_label}")
                raw = raw.replace("Q-FEP v3.0", f"Q-FEP {ver_label}")
            return raw
    except Exception:
        pass
    return (
        f"# Q-FEP {ver_label} \u2014 Interactive Workbench User Guide\n\n"
        "Use **New Project** to set up QligFEP, QresFEP or Q-ABFE bundles, or **Open Project** "
        "to inspect finished results, convergence diagnostics and resubmission plans."
    )


def build_help_modals(*, version: str = "") -> List[Any]:
    """Build offline Help dialogs: Documentation, Tutorials, Cite Q-FEP, and About."""
    mods = get_dash_modules()
    html = mods["html"]
    dcc = mods["dcc"]

    docs_md = _load_offline_docs_markdown(version=version)
    ver_txt = f"v{version}" if version else "Workbench"

    def _dialog(modal_id: str, close_id: str, title: str, body: Sequence[Any], *, narrow: bool = False, footer: Optional[Sequence[Any]] = None) -> Any:
        card_children = [
            html.Div(
                className="md3-modal-header",
                children=[
                    html.H3(title),
                    icon_button(
                        close_id,
                        "close",
                        aria_label=f"Close {title}",
                        hint_key="modal.close",
                        className="md3-icon-btn",
                        color=ICON_COLOR_HEADING,
                        **{"data-md3-close": "true"},
                    ),
                ],
            ),
            html.Div(className="md3-modal-body", children=list(body)),
        ]
        if footer:
            card_children.append(html.Div(className="md3-modal-footer", children=list(footer)))
        return html.Div(
            id=modal_id,
            className="md3-modal-backdrop",
            style=settings_modal_style(False),
            children=[
                html.Div(
                    className="md3-modal is-narrow" if narrow else "md3-modal",
                    role="dialog",
                    **{"aria-label": title},
                    children=card_children,
                )
            ],
        )

    docs_modal = _dialog(
        DOCS_MODAL_ID,
        DOCS_CLOSE_BTN_ID,
        "Q-FEP Documentation",
        [dcc.Markdown(docs_md, className="md3-docs-markdown")],
    )

    tutorials_modal = _dialog(
        TUTORIALS_MODAL_ID,
        TUTORIALS_CLOSE_BTN_ID,
        "Tutorials & Example Datasets",
        [
            html.P(
                "Explore prepared tutorials and compact demo datasets offline. "
                "Open any dataset folder to inspect Setup inputs or finished Results.",
                className="md3-body-text",
            ),
            html.Ul(
                className="md3-tutorials-list",
                children=[
                    html.Li("TYK2 QligFEP windowed — 6 ligands, 7 cycle-closed edges, 3 replicates."),
                    html.Li("TYK2 QligFEP NEQ — non-equilibrium switching work distributions."),
                    html.Li("T4L QresFEP — 5 residue mutations with 3D structural heatmap."),
                    html.Li("Q-ABFE Eq Batch & NEQ — thermodynamic cycle waterfall, MBAR overlap and Boresch anchors."),
                ],
            ),
        ],
        narrow=True,
        footer=[
            html.Button(
                "Open Tutorials Folder",
                id=TUTORIALS_BROWSE_BTN_ID,
                n_clicks=0,
                type="button",
                className="md3-btn",
            )
        ],
    )

    cite_modal = _dialog(
        CITE_MODAL_ID,
        CITE_CLOSE_BTN_ID,
        "Cite Q-FEP",
        [
            html.P(
                "If you use QligFEP, QresFEP or Q-ABFE in published work, please cite:",
                className="md3-caption",
            ),
            html.Pre(_CITATION_TEXT, id=CITE_TEXT_ID, className="md3-copy-block"),
            html.Div(id=CITE_STATUS_ID, className="md3-caption", style={"marginTop": "8px"}),
        ],
        narrow=True,
        footer=[
            html.Button(
                [render_icon("copy", size=15, color="#FFFFFF"), html.Span("Copy BibTeX")],
                id=CITE_COPY_BTN_ID,
                n_clicks=0,
                type="button",
                className="md3-btn",
            )
        ],
    )

    about_modal = _dialog(
        ABOUT_MODAL_ID,
        ABOUT_CLOSE_BTN_ID,
        "About Q-FEP",
        [
            html.Div(
                style={"display": "flex", "alignItems": "center", "gap": "16px", "marginBottom": "12px"},
                children=[
                    html.Img(
                        src=tool_logo_data_uri("qfep", "lockup", "light"),
                        alt="Q-FEP",
                        style={"height": "48px", "width": "auto"},
                    ),
                    html.Div(
                        children=[
                            html.Strong(f"Q-FEP Workbench ({ver_txt})"),
                            html.Div(
                                "MD\u00b3 Group \u2014 Mechanistic Drug Design and Discovery",
                                className="md3-caption",
                            ),
                            html.Div(
                                "Department of Drug Design and Pharmacology, University of Copenhagen",
                                className="md3-caption",
                            ),
                        ]
                    ),
                ],
            ),
            html.P(
                "Offline-first workbench for QligFEP, QresFEP and Q-ABFE setup, "
                "Slurm bundle generation, convergence diagnostics and publication-ready figure export.",
                className="md3-body-text",
            ),
        ],
        narrow=True,
    )

    return [docs_modal, tutorials_modal, cite_modal, about_modal]


def build_exp_data_modal() -> Any:
    """Build the compact modal for attaching or replacing experimental CSV/JSON data."""
    mods = get_dash_modules()
    html = mods["html"]
    dcc = mods["dcc"]

    return html.Div(
        id=EXP_DATA_MODAL_ID,
        className="md3-modal-backdrop",
        style=settings_modal_style(False),
        children=[
            html.Div(
                className="md3-modal is-narrow",
                role="dialog",
                **{"aria-label": "Experimental Data"},
                children=[
                    html.Div(
                        className="md3-modal-header",
                        children=[
                            html.H3("Experimental Data"),
                            icon_button(
                                EXP_DATA_CLOSE_BTN_ID,
                                "close",
                                aria_label="Close experimental data dialog",
                                hint_key="modal.close",
                                className="md3-icon-btn",
                                color=ICON_COLOR_HEADING,
                                **{"data-md3-close": "true"},
                            ),
                        ],
                    ),
                    html.Div(
                        className="md3-modal-body",
                        children=[
                            html.P(
                                "Attach or replace a CSV or JSON file with experimental affinities to "
                                "compute correlation statistics.",
                                className="md3-caption",
                            ),
                            build_field(
                                "CSV or JSON Path",
                                dcc.Input(
                                    id=EXP_DATA_PATH_ID,
                                    type="text",
                                    value="",
                                    placeholder="Select or enter CSV or JSON path",
                                    className="md3-input",
                                    style={"width": "100%"},
                                ),
                            ),
                            html.Div(
                                style={"marginTop": "12px"},
                                children=[
                                    dcc.Upload(
                                        id=EXP_DATA_UPLOAD_ID,
                                        className="md3-upload-drop",
                                        children=html.Div("Drop or select CSV / JSON file"),
                                        multiple=False,
                                    )
                                ],
                            ),
                            html.Div(id=EXP_DATA_STATUS_ID, className="md3-caption", style={"marginTop": "8px"}),
                        ],
                    ),
                    html.Div(
                        className="md3-modal-footer",
                        children=[
                            html.Button(
                                "Cancel",
                                id=EXP_DATA_CLOSE_BTN_ID + "-cancel",
                                n_clicks=0,
                                type="button",
                                className="md3-btn-secondary",
                                **{"data-md3-close": "true"},
                            ),
                            html.Button(
                                "Attach and Reload",
                                id=EXP_DATA_APPLY_BTN_ID,
                                n_clicks=0,
                                type="button",
                                className="md3-btn",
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
    badge = html.Span(
        parts["text"] + (f" \u00b7 {suffix}" if suffix else ""),
        className=parts["className"],
    )
    return with_hint(badge, text=title) if title else badge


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


# ----------------------------------------- Legacy Analysis shell (until Phases 3-4)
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
    """Build the legacy v2 analysis shell (kept for existing tabs until Phases 3-4)."""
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
                    with_hint(
                        html.Button(
                            "\u25c2",
                            className="md3-inspector-toggle",
                            n_clicks=0,
                            **{"data-md3-toggle": "inspector", "aria-label": f"Toggle {inspector_title}"},
                        ),
                        text=f"Show or hide the {inspector_title.lower()}",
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


# ------------------------------------------------------ Export Figure
EXPORT_FIG_OPEN_TYPE = "md3-export-fig-open"
EXPORT_FIG_MODAL_ID = "md3-export-fig-modal"
EXPORT_FIG_WIDTHS_MM = (85, 114, 174)


def build_export_fig_button(graph_id: str, *, label: Optional[str] = None, hint_key: str = "results.export_fig") -> Any:
    """Icon header button opening the shared Export Figure dialog for ``graph_id``."""
    html = get_dash_modules()["html"]
    btn = html.Button(
        [render_icon("export", size=14, color=ICON_COLOR_PRIMARY), html.Span(label)]
        if label
        else [render_icon("export", size=14, color=ICON_COLOR_PRIMARY)],
        id={"type": EXPORT_FIG_OPEN_TYPE, "index": graph_id},
        n_clicks=0,
        type="button",
        className="md3-icon-btn",
        **{"aria-label": f"Export figure {graph_id}"},
    )
    return with_hint(btn, hint_key)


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
                **{"aria-label": "Export figure"},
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
                            with_hint(
                                html.Button(
                                    "Cancel",
                                    id="md3-export-fig-cancel",
                                    n_clicks=0,
                                    className="md3-btn-secondary",
                                    **{"data-md3-close": "true"},
                                ),
                                "modal.export.cancel",
                            ),
                            with_hint(
                                html.Button(
                                    "Apply",
                                    id="md3-export-fig-apply",
                                    n_clicks=0,
                                    className="md3-btn-secondary",
                                ),
                                "modal.export.apply",
                            ),
                            html.Button(
                                "Export", id="md3-export-fig-export", n_clicks=0, className="md3-btn"
                            ),
                        ],
                    ),
                ],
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
    """Write ``figure`` with MD³ publication styling at ``width_mm`` (kaleido backend)."""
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
    has_cbar = any(
        bool(getattr(getattr(tr, "marker", None), "showscale", False)) or getattr(tr, "type", "") == "heatmap"
        for tr in fig.data
    )
    tpl_name = "qfep" if "qfep" in pio.templates else "plotly_white"
    fig.update_layout(
        template=tpl_name,
        width=int(round(width_px)),
        height=int(round(height_px)),
        font={"family": "Arial", "size": 7 * pt, "color": "black"},
        paper_bgcolor=bg,
        plot_bgcolor=bg,
        margin={"l": 44, "r": 72 if has_cbar else 16, "t": 44, "b": 38},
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
    return with_hint(
        html.Button(
            label,
            id={"type": MEMBRANE_OPEN_TYPE, "index": tab_id},
            n_clicks=0,
            type="button",
            className="md3-btn-secondary",
            **{"aria-label": f"Prepare membrane for {tab_id}"},
        ),
        "setup.membrane",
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
                            with_hint(
                                html.Button(
                                    "Close",
                                    id="md3-mem-cancel-btn",
                                    n_clicks=0,
                                    type="button",
                                    className="md3-btn-secondary",
                                    **{"data-md3-close": "true"},
                                ),
                                "modal.close",
                            ),
                            html.Button(
                                "Dry-Run Plan",
                                id="md3-mem-dryrun-btn",
                                n_clicks=0,
                                type="button",
                                className="md3-btn-secondary",
                            ),
                            html.Button(
                                "Run & Apply PDB",
                                id="md3-mem-run-btn",
                                n_clicks=0,
                                type="button",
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
    "ABOUT_CLOSE_BTN_ID",
    "ABOUT_MODAL_ID",
    "CITE_CLOSE_BTN_ID",
    "CITE_COPY_BTN_ID",
    "CITE_MODAL_ID",
    "CITE_STATUS_ID",
    "CITE_TEXT_ID",
    "DOCS_CLOSE_BTN_ID",
    "DOCS_MODAL_ID",
    "EXPORT_FIG_MODAL_ID",
    "EXPORT_FIG_OPEN_TYPE",
    "EXPORT_FIG_WIDTHS_MM",
    "EXP_DATA_APPLY_BTN_ID",
    "EXP_DATA_CLOSE_BTN_ID",
    "EXP_DATA_MODAL_ID",
    "EXP_DATA_PATH_ID",
    "EXP_DATA_STATUS_ID",
    "EXP_DATA_UPLOAD_ID",
    "HOME_CITE_BTN_ID",
    "HOME_DOCS_BTN_ID",
    "HOME_LOGO_ID",
    "MEMBRANE_MODAL_ID",
    "MEMBRANE_OPEN_TYPE",
    "HOME_NEW_BTN_ID",
    "HOME_OPEN_BTN_ID",
    "HOME_VIEW_ID",
    "LOCKUP_HOME_BTN_ID",
    "METHOD_BACK_BTN_ID",
    "METHOD_IDS",
    "METHOD_SPECS",
    "METHOD_VIEW_ID",
    "MODE_ANALYZE",
    "MODE_OPTIONS",
    "MODE_SETUP",
    "QUICKPICK_TYPE",
    "RECENT_PICK_TYPE",
    "RECENT_REMOVE_TYPE",
    "SECTION_INDEX_ID",
    "SETTINGS_CLOSE_BTN_ID",
    "SETTINGS_CLUSTERS_SECTION_ID",
    "SETTINGS_ENV_SECTION_ID",
    "SETTINGS_MODAL_ID",
    "SETTINGS_TAB_SWITCH_ID",
    "SETTINGS_TITLE_ID",
    "STICKY_INSPECTOR_ID",
    "TOOL_LABELS",
    "TUTORIALS_BROWSE_BTN_ID",
    "TUTORIALS_CLOSE_BTN_ID",
    "TUTORIALS_MODAL_ID",
    "VIEW_HOME",
    "VIEW_METHOD_SELECT",
    "VIEW_WORKSPACE",
    "WORKSPACE_VIEW_ID",
    "build_advanced_details",
    "build_analysis_shell",
    "build_env_info_table",
    "build_exp_data_modal",
    "build_export_fig_button",
    "build_export_fig_modal",
    "build_field",
    "build_help_modals",
    "build_home_view",
    "build_inspector_rows",
    "build_method_select_view",
    "build_setting_row",
    "build_settings_modal",
    "build_submit_panel",
    "build_toggle_switch",
    "discover_demo_projects",
    "dispatch_submission",
    "export_dpi_options",
    "export_figure_file",
    "fmt_signed",
    "fmt_unsigned",
    "format_project_status_summary",
    "get_execution_environment",
    "load_recent_project_entries",
    "load_recent_projects",
    "manual_submit_commands",
    "method_card_id",
    "method_logo_id",
    "normalize_mode",
    "remember_recent_project",
    "remove_recent_project",
    "render_dispatch_result",
    "settings_modal_style",
    "status_pill",
    "status_pill_parts",
    "toggle_is_on",
    "view_style",
    "workflow_to_method",
]
