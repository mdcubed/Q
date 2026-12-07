"""Main Dash entrypoint and v3 calm light-only workbench shell for Q-FEP GUI (``qfep-gui``).

Shell layout (1680 px max canvas, 24 px gutters):

* **Single 56 px white top bar** (always visible): clickable ``Q-FEP`` lockup -> Home,
  Project switcher menu (in workspace), ``Setup | Results`` segmented control (in
  workspace), ``Jobs N`` drawer button, Settings (``⚙``) and Help (``?``), plus a 2 px
  progress line underneath while background jobs run.
* **Views** driven by ``md3-view-store``:

  - ``home`` — hero lockup, New/Open cards, Recent Projects list, Try a Demo chips, Home footer.
  - ``method_select`` — three method cards (QligFEP, QresFEP, Q-ABFE) opening Setup.
  - ``workspace`` — single active method panel rendered into ``#md3-tab-content``.
"""

import argparse
import base64
import json
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union
from urllib.parse import urlencode

from QligFEP import __version__

from . import (
    GuiDependencyError,
    get_dash_modules,
    has_dash,
    load_theme_css,
    qfep_logo_data_uri,
    require_gui_message,
)
from .components.dir_browser import (
    DIR_BOOKMARK_TYPE,
    DIR_BOOKMARKS_ID,
    DIR_CLOSE_BTN_ID,
    DIR_CRUMB_TYPE,
    DIR_CRUMBS_ID,
    DIR_CURRENT_PATH_ID,
    DIR_ENTRIES_ID,
    DIR_FILTER_INPUT_ID,
    DIR_ITEM_TYPE,
    DIR_MODAL_ID,
    DIR_SELECT_BTN_ID,
    DIR_UP_BTN_ID,
    build_dir_browser_modal,
    get_quick_bookmarks,
    list_directory_entries,
    render_dir_bookmarks,
    render_dir_breadcrumbs,
    render_dir_entries,
)
from .components.home_views import (
    ABOUT_CLOSE_BTN_ID,
    ABOUT_MODAL_ID,
    CITE_CLOSE_BTN_ID,
    CITE_COPY_BTN_ID,
    CITE_MODAL_ID,
    CITE_STATUS_ID,
    CITE_TEXT_ID,
    DOCS_CLOSE_BTN_ID,
    DOCS_MODAL_ID,
    EXP_DATA_APPLY_BTN_ID,
    EXP_DATA_CLOSE_BTN_ID,
    EXP_DATA_MODAL_ID,
    EXP_DATA_PATH_ID,
    EXP_DATA_STATUS_ID,
    EXP_DATA_UPLOAD_ID,
    EXPORT_FIG_MODAL_ID,
    EXPORT_FIG_OPEN_TYPE,
    HOME_CITE_BTN_ID,
    HOME_DOCS_BTN_ID,
    HOME_NEW_BTN_ID,
    HOME_OPEN_BTN_ID,
    HOME_VIEW_ID,
    LOCKUP_HOME_BTN_ID,
    MEMBRANE_MODAL_ID,
    MEMBRANE_OPEN_TYPE,
    METHOD_BACK_BTN_ID,
    METHOD_SPECS,
    METHOD_VIEW_ID,
    QUICKPICK_TYPE,
    RECENT_PICK_TYPE,
    RECENT_REMOVE_TYPE,
    SETTINGS_CLOSE_BTN_ID,
    SETTINGS_CLUSTERS_SECTION_ID,
    SETTINGS_ENV_SECTION_ID,
    SETTINGS_MODAL_ID,
    SETTINGS_TAB_SWITCH_ID,
    SETTINGS_TITLE_ID,
    TUTORIALS_BROWSE_BTN_ID,
    TUTORIALS_CLOSE_BTN_ID,
    TUTORIALS_MODAL_ID,
    VIEW_HOME,
    VIEW_METHOD_SELECT,
    VIEW_WORKSPACE,
    WORKSPACE_VIEW_ID,
    _build_home_recent_rows,
    build_exp_data_modal,
    build_export_fig_modal,
    build_help_modals,
    build_home_view,
    build_membrane_prep_modal,
    build_method_select_view,
    build_settings_modal,
    export_dpi_options,
    export_figure_file,
    format_project_status_summary,
    get_execution_environment,
    load_recent_project_entries,
    method_card_id,
    normalize_mode,
    remember_recent_project,
    remove_recent_project,
    settings_modal_style,
    workflow_to_method,
)
from .components.project_bar import (
    HELP_ABOUT_BTN_ID,
    HELP_CITE_BTN_ID,
    HELP_DOCS_BTN_ID,
    HELP_HINTS_CHECK_ID,
    HELP_TUTORIALS_BTN_ID,
    JOB_LOG_PRE_ID,
    JOB_STATUS_SUMMARY_ID,
    JOBS_BTN_ID,
    JOBS_CLOSE_BTN_ID,
    JOBS_COUNT_ID,
    JOBS_DRAWER_ID,
    JOBS_LIST_ID,
    JOBS_SPINNER_ID,
    MODE_SWITCH_ID,
    MODE_SWITCH_WRAP_ID,
    PROGRESS_LINE_FILL_ID,
    PROGRESS_LINE_ID,
    PROJECT_NAME_ID,
    PROJECT_SWITCHER_BTN_ID,
    PROJECT_SWITCHER_ID,
    SETTINGS_BTN_ID,
    SWITCHER_CLOSE_BTN_ID,
    SWITCHER_EXP_DATA_BTN_ID,
    SWITCHER_EXPORT_REPORT_BTN_ID,
    SWITCHER_NEW_BTN_ID,
    SWITCHER_OPEN_BTN_ID,
    SWITCHER_RECENT_TYPE,
    SWITCHER_RECENTS_ID,
    SWITCHER_RELOAD_BTN_ID,
    WORKFLOW_PILL_ID,
    build_jobs_drawer,
    build_progress_line,
    build_topbar,
    detect_project_layout,
    project_has_results,
    render_jobs_list,
    render_switcher_recents,
    workflow_pill_text,
)
from .hpc import HPCBackend, get_hpc_backend
from .jobs import JobRunner, JobStatus
from .reports import generate_convergence_report
from .tabs import (
    TabSpec,
    build_cluster_tab,
    default_tab_registry,
    register_qabfe_callbacks,
    register_qligfep_callbacks,
    register_qresfep_callbacks,
)
from .tabs.cluster_tab import get_all_profiles, save_user_profile

# Small offline shell helpers: close dropdown menus after item click, toggle legacy
# sticky-inspector rail, close open modals/drawers on Esc, copy citation text,
# and snapshot live Plotly figures for Export Figure.
_SHELL_CLIENT_SCRIPT = """
<script>
(function () {
  document.addEventListener("click", function (ev) {
    var t = ev.target;
    if (!t || !t.closest) { return; }
    var copyBtn = t.closest('[data-md3-copy-target]');
    if (copyBtn) {
      var targetId = copyBtn.getAttribute("data-md3-copy-target");
      var srcEl = targetId ? document.getElementById(targetId) : null;
      if (srcEl && navigator.clipboard && navigator.clipboard.writeText) {
        navigator.clipboard.writeText(srcEl.innerText || srcEl.textContent || "").catch(function () {});
      }
      return;
    }
    var toggle = t.closest('[data-md3-toggle="inspector"]');
    if (toggle) {
      var aside = toggle.closest(".md3-sticky-inspector");
      if (aside) { aside.classList.toggle("is-open"); }
      return;
    }
    var item = t.closest(".md3-menu-item");
    if (!item) { return; }
    if (item.closest(".md3-menu-check-row")) { return; }
    var menu = item.closest(".md3-menu");
    if (!menu) { return; }
    menu.classList.add("is-closing");
    setTimeout(function () {
      if (document.activeElement && document.activeElement.blur) { document.activeElement.blur(); }
    }, 0);
    var reopen = function () { menu.classList.remove("is-closing"); menu.removeEventListener("mouseleave", reopen); };
    menu.addEventListener("mouseleave", reopen);
  }, true);

  document.addEventListener("keydown", function (ev) {
    if (ev.key !== "Escape") { return; }
    var modals = document.querySelectorAll(".md3-modal-backdrop");
    for (var i = 0; i < modals.length; i++) {
      var m = modals[i];
      if (m.style && m.style.display && m.style.display !== "none") {
        var btn = m.querySelector('[data-md3-close="true"]');
        if (btn) { btn.click(); return; }
      }
    }
    var drawers = document.querySelectorAll(".md3-drawer.is-open");
    for (var j = 0; j < drawers.length; j++) {
      var dbtn = drawers[j].querySelector('[data-md3-close="true"]');
      if (dbtn) { dbtn.click(); return; }
    }
  });

  window.__qfepGrabFigure = function (graphId) {
    var host = graphId ? document.getElementById(graphId) : null;
    var plot = host ? (host.classList.contains("js-plotly-plot") ? host : host.querySelector(".js-plotly-plot")) : null;
    if (!plot && graphId && (graphId.indexOf("drawer") !== -1 || graphId.indexOf("qresfep-stage-") !== -1 || graphId.indexOf("md3-qabfe-") !== -1)) {
      var drawerPlot = document.querySelector(".md3-detail-drawer.is-open .js-plotly-plot");
      if (drawerPlot && drawerPlot.data) { plot = drawerPlot; }
    }
    if (!plot) {
      var all = document.querySelectorAll(".js-plotly-plot");
      for (var i = 0; i < all.length; i++) {
        if (all[i].offsetParent !== null && all[i].data) { plot = all[i]; break; }
      }
    }
    if (!plot || !plot.data) { return null; }
    return {
      data: JSON.parse(JSON.stringify(plot.data)),
      layout: JSON.parse(JSON.stringify(plot.layout || {}))
    };
  };

  window.__qfepCopyText = function (elId) {
    var el = document.getElementById(elId);
    if (!el) { return false; }
    var txt = el.innerText || el.textContent || "";
    if (navigator.clipboard && navigator.clipboard.writeText) {
      navigator.clipboard.writeText(txt).catch(function () {});
      return true;
    }
    return false;
  };

  function _patchCytoscapeLifecycle(cyInstance) {
    if (typeof window._qfepPatchCytoscapeLifecycle === "function") {
      window._qfepPatchCytoscapeLifecycle(cyInstance);
      return;
    }
    if (!cyInstance || typeof cyInstance !== "object") { return; }
    var proto = Object.getPrototypeOf(cyInstance);
    if (!proto || proto._qfepNotifyGuarded) { return; }
    proto._qfepNotifyGuarded = true;
    var origHeadless = proto.headless;
    if (typeof origHeadless === "function") {
      proto.headless = function () {
        if (!this || !this._private || !this._private.renderer) { return true; }
        try { return origHeadless.apply(this, arguments); } catch (_err) { return true; }
      };
    }
    var origGetFitViewport = proto.getFitViewport;
    if (typeof origGetFitViewport === "function") {
      proto.getFitViewport = function () {
        if (!this || this._qfepDestroyed || !this._private || !this._private.renderer) {
          return { zoom: 1, pan: { x: 0, y: 0 } };
        }
        try { return origGetFitViewport.apply(this, arguments); } catch (_err) { return { zoom: 1, pan: { x: 0, y: 0 } }; }
      };
    }
    var origEndBatch = proto.endBatch;
    if (typeof origEndBatch === "function") {
      proto.endBatch = function () {
        if ((typeof this.destroyed === "function" && this.destroyed()) ||
            (typeof this.renderer === "function" && !this.renderer())) {
          var priv = this._private;
          if (priv) {
            priv.batchCount = 0;
            priv.batchNotifications = {};
          }
          return this;
        }
        return origEndBatch.apply(this, arguments);
      };
    }
    var origResize = proto.resize;
    if (typeof origResize === "function") {
      proto.resize = function () {
        if ((typeof this.destroyed === "function" && this.destroyed()) ||
            (typeof this.renderer === "function" && !this.renderer())) {
          return this;
        }
        return origResize.apply(this, arguments);
      };
    }
    var origLayout = proto.layout;
    if (typeof origLayout === "function") {
      proto.layout = function () {
        if ((typeof this.destroyed === "function" && this.destroyed()) ||
            (typeof this.renderer === "function" && !this.renderer())) {
          var noop = {
            run: function () { return noop; },
            stop: function () { return noop; },
            on: function () { return noop; },
            one: function () { return noop; },
            off: function () { return noop; }
          };
          return noop;
        }
        return origLayout.apply(this, arguments);
      };
    }
    var origDestroy = proto.destroy;
    if (typeof origDestroy === "function") {
      proto.destroy = function () {
        if (typeof window._qfepCancelCytoscapePending === "function") {
          window._qfepCancelCytoscapePending(this);
        }
        if (this) { this._qfepDestroyed = true; }
        try { return origDestroy.apply(this, arguments); } catch (_err) { return this; }
      };
    }
  }

  var _qfepCyRef = window.cy;
  if (_qfepCyRef) { _patchCytoscapeLifecycle(_qfepCyRef); }
  try {
    Object.defineProperty(window, "cy", {
      configurable: true,
      get: function () { return _qfepCyRef; },
      set: function (val) {
        _qfepCyRef = val;
        _patchCytoscapeLifecycle(val);
      }
    });
  } catch (_err) {}
})();
</script>
"""

_NARROW_RESULTS_OVERFLOW_CSS = """
.md3-results-split-wrap,
.md3-results-split,
.md3-results-primary-card,
.md3-results-table-card,
.md3-results-table-wrap,
.md3-summary-strip,
.md3-card {
  max-width: 100%;
  min-width: 0;
  box-sizing: border-box;
}
.md3-results-table-wrap,
#md3-qabfe-cycle-table {
  overflow-x: auto;
  -webkit-overflow-scrolling: touch;
}
.md3-qabfe-cycle-grid {
  display: grid;
  grid-template-columns: minmax(0, 54fr) minmax(0, 46fr);
  gap: 16px;
  align-items: start;
  min-width: 0;
}
@media (max-width: 900px) {
  .md3-qabfe-cycle-grid {
    grid-template-columns: minmax(0, 1fr);
  }
}
@media (max-width: 1099px) {
  .md3-results-split,
  .md3-results-primary-card,
  .md3-results-table-card,
  .md3-summary-strip,
  .md3-table-controls {
    width: 100%;
    max-width: 100%;
    min-width: 0;
  }
}
"""


def build_arg_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser for ``qfep-gui`` (works without Dash installed)."""
    parser = argparse.ArgumentParser(
        prog="qfep-gui",
        description=(
            "Launch the Q-FEP GUI (MD\u00b3 Workbench for QligFEP, QresFEP, and Q-ABFE).\n"
            'Requires optional [gui] extras: pip install -e ".[gui]"'
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--host", default="127.0.0.1", help="Host interface to bind (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8050, help="Port to listen on (default: 8050)")
    parser.add_argument("--debug", action="store_true", help="Enable Dash debug reloader")
    parser.add_argument(
        "--project",
        default=None,
        help="Optional project directory to preload (opens Results when results exist, else Setup)",
    )
    parser.add_argument(
        "--theme",
        choices=("light", "dark"),
        default="light",
        help="UI theme (light only in v3; kept for CLI compatibility)",
    )
    parser.add_argument("--version", action="version", version=f"qfep-gui (QligFEP {__version__})")
    return parser


def _build_index_string(css_text: str, favicon_uri: str, title: str) -> str:
    """Build a self-contained offline Dash HTML shell with inline CSS and SVG favicon."""
    return f"""<!DOCTYPE html>
<html>
    <head>
        {{%metas%}}
        <title>{title}</title>
        <link rel="icon" type="image/svg+xml" href="{favicon_uri}">
        {{%css%}}
        <style>{css_text}{_NARROW_RESULTS_OVERFLOW_CSS}</style>
    </head>
    <body>
        {{%app_entry%}}
        <footer>
            {{%config%}}
            {{%scripts%}}
            {{%renderer%}}
        </footer>
        {_SHELL_CLIENT_SCRIPT}
    </body>
</html>"""


def _dir_modal_style(is_open: bool) -> Dict[str, str]:
    return {
        "display": "flex" if is_open else "none",
        "position": "fixed",
        "top": "0",
        "left": "0",
        "right": "0",
        "bottom": "0",
        "zIndex": "1200",
        "backgroundColor": "rgba(11, 26, 51, 0.45)",
        "alignItems": "center",
        "justifyContent": "center",
        "padding": "16px",
    }


def _view_styles(view: str) -> Tuple[Dict[str, str], Dict[str, str], Dict[str, str]]:
    """Return (home, method_select, workspace) inline styles for ``view``."""
    return (
        {"display": "flex"} if view == VIEW_HOME else {"display": "none"},
        {"display": "block"} if view == VIEW_METHOD_SELECT else {"display": "none"},
        {"display": "block"} if view == VIEW_WORKSPACE else {"display": "none"},
    )


def _triggered_ids(callback_context: Any) -> List[str]:
    """Return component-id strings for every triggered input (ignores the initial ``"."``)."""
    out = []  # type: List[str]
    for trig in getattr(callback_context, "triggered", None) or []:
        prop_id = str(trig.get("prop_id") or "")
        if not prop_id or prop_id == ".":
            continue
        out.append(prop_id.rsplit(".", 1)[0])
    return out


def _preload_project_dataset(
    project_info: Dict[str, Any],
    progress_cb: Any,
    *,
    use_cache: bool = True,
) -> Dict[str, Any]:
    """Warm caches and track step/ETA progress for the detected Q-FEP workflow."""
    resolved = str(project_info.get("resolved_root") or project_info.get("path") or "")
    wf = str(project_info.get("workflow") or "unknown")
    exp_path = project_info.get("experimental_path") or None
    if not project_info.get("exists") or not resolved:
        progress_cb(1, 1, str(project_info.get("summary") or "Invalid workspace path"))
        return dict(project_info)

    if wf == "qligfep":
        from .services.qligfep_service import load_qligfep_project

        payload = load_qligfep_project(resolved, use_cache=use_cache, progress_cb=progress_cb)
        edges = payload.get("edges") or []
        out = dict(project_info)
        out["n_edges"] = len(edges)
        out["n_nodes"] = len(payload.get("nodes") or [])
        out["n_bad"] = sum(1 for e in edges if str(e.get("grade") or "").upper() in ("BAD", "FAILED"))
        out["n_fair"] = sum(1 for e in edges if str(e.get("grade") or "").upper() == "FAIR")
        out["n_good"] = sum(1 for e in edges if str(e.get("grade") or "").upper() == "GOOD")
        out["n_flagged"] = out["n_bad"] + out["n_fair"]
        return out

    if wf == "qresfep":
        from .services.qresfep_service import load_qresfep_project

        payload = load_qresfep_project(
            resolved,
            experimental_csv=exp_path,
            use_cache=use_cache,
            progress_cb=progress_cb,
        )
        rows = payload.get("triage_rows") or []
        out = dict(project_info)
        out["n_mutations"] = len(rows)
        out["n_bad"] = sum(1 for r in rows if str(r.get("status") or "").upper() in ("BAD", "FAILED"))
        out["n_fair"] = sum(1 for r in rows if str(r.get("status") or "").upper() == "FAIR")
        out["n_good"] = sum(1 for r in rows if str(r.get("status") or "").upper() == "GOOD")
        return out

    if wf == "qabfe_batch":
        from .services.qabfe_service import load_qabfe_batch

        payload = load_qabfe_batch(
            resolved,
            exp_data=exp_path,
            cache=use_cache,
            progress_cb=progress_cb,
        )
        trows = payload.get("targets") or []
        out = dict(project_info)
        out["n_targets"] = len(trows)
        out["n_bad"] = sum(1 for r in trows if str(r.get("grade") or "").lower() in ("bad", "failed"))
        out["n_fair"] = sum(1 for r in trows if str(r.get("grade") or "").lower() == "fair")
        out["n_good"] = sum(1 for r in trows if str(r.get("grade") or "").lower() == "good")
        return out

    if wf == "qabfe":
        from .services.qabfe_service import load_qabfe_run

        load_qabfe_run(resolved, cache=use_cache, progress_cb=progress_cb)
        return dict(project_info)

    progress_cb(1, 1, str(project_info.get("summary") or "Directory scanned"))
    return dict(project_info)


def _equivalent_load_cli(project_info: Dict[str, Any]) -> str:
    """Return the equivalent CLI command recorded in Jobs for loading ``project_info``."""
    p = str(project_info.get("path") or project_info.get("resolved_root") or ".")
    return f"qfep-gui --project {p}"


def _render_signature(
    tab: str,
    mode: str,
    project_state: Optional[Dict[str, Any]],
    setup_intent: Optional[Dict[str, Any]] = None,
) -> str:
    """Identity of the rendered workspace panel."""
    state = project_state or {}
    si = setup_intent or {}
    return "|".join(
        [
            str(tab),
            str(mode),
            str(state.get("path") or ""),
            str(state.get("workflow") or ""),
            str(state.get("reload_nonce") or ""),
            str(state.get("experimental_path") or ""),
            str(si.get("intent") or ""),
            str(si.get("source_path") or ""),
            str(si.get("focus_edge") or ""),
            str(si.get("nonce") or ""),
        ]
    )


def _workspace_tab_ids(registry: Dict[str, TabSpec]) -> List[str]:
    """Primary workspace methods (excluding any legacy cluster entry if custom registry passed)."""
    ids = [tid for tid in registry if tid != "cluster"]
    return ids or list(registry)


def _write_uploaded_exp_file(
    proj_root: str,
    contents: Optional[str],
    filename: Optional[str],
) -> Optional[Path]:
    """Decode a ``dcc.Upload`` data URL and save it inside ``proj_root`` (or cwd fallback)."""
    if not contents or "," not in str(contents):
        return None
    _header, b64_data = str(contents).split(",", 1)
    raw = base64.b64decode(b64_data)
    target_dir = Path(proj_root) if proj_root and Path(proj_root).is_dir() else Path.cwd()
    fname = Path(str(filename or "experimental.csv")).name
    suffix = Path(fname).suffix.lower()
    dest_name = "experimental.json" if suffix == ".json" else "experimental.csv"
    dest = target_dir / dest_name
    dest.write_bytes(raw)
    return dest


def create_app(
    *,
    project_dir: Optional[Union[str, Path]] = None,
    theme: str = "light",
    title: str = "Q-FEP \u2014 MD\u00b3 Workbench",
    job_runner: Optional[JobRunner] = None,
    hpc_backend: Optional[HPCBackend] = None,
    tab_registry: Optional[Dict[str, TabSpec]] = None,
    user_clusters_path: Optional[Union[Path, str]] = None,
) -> Any:
    """Create and configure the v3 light-only Dash application shell."""
    if theme not in ("light", "dark"):
        raise ValueError(f"Invalid theme {theme!r}; expected 'light' or 'dark'")
    active_theme = "light"

    dash_mods = get_dash_modules()
    dash = dash_mods["dash"]
    dcc = dash_mods["dcc"]
    html = dash_mods["html"]
    ALL = dash_mods["ALL"]
    Input = dash_mods["Input"]
    Output = dash_mods["Output"]
    State = dash_mods["State"]
    callback_context = dash_mods["callback_context"]
    no_update = dash_mods["no_update"]

    runner = job_runner or JobRunner()
    backend = hpc_backend or get_hpc_backend()
    registry = tab_registry or default_tab_registry()
    if not registry:
        raise ValueError("tab_registry must contain at least one TabSpec")
    workspace_tabs = _workspace_tab_ids(registry)
    env = get_execution_environment(backend)
    hpc_tier = str(getattr(backend, "tier", "offline") or "offline")

    initial_project = str(project_dir) if project_dir is not None else ""
    project_info = detect_project_layout(initial_project)
    detected_method = workflow_to_method(project_info.get("workflow"))
    initial_tab = detected_method if detected_method in workspace_tabs else workspace_tabs[0]
    initial_view = VIEW_WORKSPACE if project_dir is not None else VIEW_HOME
    if project_dir is not None:
        initial_mode = "analyze" if project_has_results(project_info) else "setup"
    else:
        initial_mode = "setup"

    app = dash.Dash(
        __name__,
        title=title,
        suppress_callback_exceptions=True,
    )
    app.index_string = _build_index_string(
        css_text=load_theme_css(),
        favicon_uri=qfep_logo_data_uri("small"),
        title=title,
    )
    app.qfep_job_runner = runner
    app.qfep_hpc_backend = backend
    app.qfep_tab_registry = registry
    app.qfep_execution_env = env

    if initial_view == VIEW_WORKSPACE:
        initial_tab_content = registry[initial_tab].builder(
            theme=active_theme,
            project_state=project_info,
            mode=initial_mode,
            user_path=user_clusters_path,
        )
    else:
        initial_tab_content = []
    dir_init = list_directory_entries(initial_project or None)
    initial_browse_path = str(dir_init.get("current_path") or initial_project)
    workspace_style = _view_styles(initial_view)[2]
    initial_sig = (
        _render_signature(initial_tab, initial_mode, project_info) if initial_view == VIEW_WORKSPACE else None
    )
    recent_entries = load_recent_project_entries(limit=8)
    init_jobs = [j.to_dict() for j in runner.list_jobs()]

    app.layout = html.Div(
        id="md3-root",
        className="md3-app-shell",
        **{"data-md3-theme": active_theme, "data-theme": active_theme},
        children=[
            dcc.Location(id="md3-url", refresh=False),
            dcc.Store(id="md3-export-fig-store", data={"open": False, "target": None}),
            dcc.Store(id="md3-membrane-state-store", data={"open": False, "target_tab": None}),
            dcc.Store(id="md3-membrane-result-store", data=None),
            dcc.Store(
                id="md3-export-fig-prefs",
                storage_type="local",
                data={"fmt": "svg", "width": "85", "custom_width": 120, "dpi": 300, "bg": "opaque"},
            ),
            dcc.Store(id="md3-export-fig-snapshot", data=None),
            dcc.Store(id="md3-view-store", data=initial_view),
            dcc.Store(id="md3-active-tab-store", data=initial_tab),
            dcc.Store(id="md3-mode-store", data=initial_mode),
            dcc.Store(id="md3-render-sig-store", data=initial_sig),
            dcc.Store(id="md3-jobs-open-store", data=False),
            dcc.Store(id="md3-settings-open-store", data={"open": False, "section": "clusters"}),
            dcc.Store(id="md3-help-modal-store", data=None),
            dcc.Store(id="md3-exp-modal-store", data={"open": False}),
            dcc.Store(id="md3-hover-hints-store", storage_type="local", data=True),
            dcc.Store(id="md3-setup-intent-store", data={}),
            dcc.Store(id="md3-qlig-node-positions-store", data={}),
            dcc.Store(id="md3-drawer-pinned", storage_type="local", data=False),
            *[
                dcc.Store(id={"type": htype, "index": pref}, data=0)
                for htype in (
                    "md3-hook-report",
                    "md3-hook-exp-csv",
                    "md3-hook-export-fig",
                    "md3-hook-drawer-fig",
                    "md3-hook-setup-intent",
                )
                for pref in ("qlig", "qresfep", "qabfe")
            ],
            dcc.Store(id="md3-project-store", data=project_info),
            dcc.Store(
                id="md3-dir-state-store",
                data={"current_path": initial_browse_path, "is_open": False},
            ),
            dcc.Store(id="md3-load-job-store", data=None),
            dcc.Interval(id="md3-progress-interval", interval=300, n_intervals=0, disabled=True),
            build_topbar(
                project_path=initial_project,
                project_info=project_info,
                mode=initial_mode,
                in_workspace=(initial_view == VIEW_WORKSPACE),
                jobs=init_jobs,
                recent_entries=recent_entries,
            ),
            build_progress_line(is_active=False),
            html.Main(
                id="md3-main",
                className="md3-canvas md3-main-content",
                children=[
                    build_home_view(
                        theme=active_theme,
                        visible=(initial_view == VIEW_HOME),
                        version=__version__,
                    ),
                    build_method_select_view(
                        theme=active_theme,
                        visible=(initial_view == VIEW_METHOD_SELECT),
                    ),
                    html.Div(
                        id=WORKSPACE_VIEW_ID,
                        className="md3-view md3-workspace-view",
                        style=workspace_style,
                        children=[
                            html.Div(
                                id="md3-tab-content",
                                className="md3-workspace-panel",
                                children=initial_tab_content,
                            ),
                        ],
                    ),
                ],
            ),
            build_jobs_drawer(
                logs=runner.get_logs(limit=200),
                jobs=init_jobs,
                is_open=False,
            ),
            build_dir_browser_modal(
                current_path=initial_browse_path,
                is_open=False,
                theme=active_theme,
            ),
            build_settings_modal(
                theme=active_theme,
                cluster_panel=build_cluster_tab(theme=active_theme, user_path=user_clusters_path),
                env=env,
                hpc_tier=hpc_tier,
            ),
            build_exp_data_modal(),
            build_export_fig_modal(),
            build_membrane_prep_modal(),
            *build_help_modals(version=__version__),
        ],
    )
    _register_shell_callbacks(
        app=app,
        ALL=ALL,
        Input=Input,
        Output=Output,
        State=State,
        callback_context=callback_context,
        no_update=no_update,
        registry=registry,
        runner=runner,
        user_clusters_path=user_clusters_path,
    )
    register_qligfep_callbacks(app)
    register_qresfep_callbacks(
        app,
        user_clusters_path=user_clusters_path,
        hpc_backend=backend,
        job_runner=runner,
    )
    register_qabfe_callbacks(
        app,
        hpc_backend=backend,
        job_runner=runner,
        user_path=user_clusters_path,
    )
    return app


def _register_shell_callbacks(
    *,
    app: Any,
    ALL: Any,
    Input: Any,
    Output: Any,
    State: Any,
    callback_context: Any,
    no_update: Any,
    registry: Dict[str, TabSpec],
    runner: JobRunner,
    user_clusters_path: Optional[Union[Path, str]],
) -> None:
    """Register core v3 shell callbacks (navigation, dir browser, async load, jobs, settings, help, export)."""

    workspace_tabs = _workspace_tab_ids(registry)
    method_specs = [spec for spec in METHOD_SPECS if spec["id"] in registry]
    method_ids = [spec["id"] for spec in method_specs]
    card_ids = [method_card_id(mid) for mid in method_ids]

    @app.callback(
        Output(MODE_SWITCH_ID, "value"),
        [Input(cid, "n_clicks") for cid in card_ids]
        + [
            Input("md3-project-store", "data"),
            Input({"type": "md3-hook-setup-intent", "index": ALL}, "data"),
        ],
        [State(MODE_SWITCH_ID, "value")],
    )
    def _set_mode_switch(*args: Any) -> Any:
        n_cards = len(card_ids)
        project_state = (args[n_cards] if len(args) > n_cards else {}) or {}
        hook_vals = args[n_cards + 1] if len(args) >= n_cards + 3 else None
        trig = _triggered_ids(callback_context)
        if not trig:
            return no_update
        if any(cid in trig for cid in card_ids):
            return "setup"
        if "md3-hook-setup-intent" in repr(trig):
            if isinstance(hook_vals, list):
                candidates = [v for v in hook_vals if isinstance(v, dict) and v.get("intent")]
                if candidates:
                    candidates.sort(key=lambda d: int(d.get("nonce") or 0))
                    latest_intent = str(candidates[-1].get("intent") or "").lower()
                    if latest_intent == "analyze":
                        return "analyze"
                    if latest_intent in ("duplicate", "extend", "as_run", "new"):
                        return "setup"
        if "md3-project-store" in trig and (
            workflow_to_method(project_state.get("workflow")) or project_state.get("exists")
        ):
            return "analyze" if project_has_results(project_state) else "setup"
        return no_update

    @app.callback(
        Output("md3-setup-intent-store", "data"),
        [Input(cid, "n_clicks") for cid in card_ids]
        + [
            Input("md3-project-store", "data"),
            Input({"type": "md3-hook-setup-intent", "index": ALL}, "data"),
        ],
    )
    def _manage_setup_intent(*args: Any) -> Any:
        hook_vals = args[-1]
        trig = _triggered_ids(callback_context)
        if not trig:
            return no_update
        if any(cid in trig for cid in card_ids):
            return {"intent": "new"}
        if "md3-hook-setup-intent" in repr(trig):
            if isinstance(hook_vals, list):
                candidates = [v for v in hook_vals if isinstance(v, dict) and v.get("intent")]
                if candidates:
                    candidates.sort(key=lambda d: int(d.get("nonce") or 0))
                    latest = dict(candidates[-1])
                    return {} if str(latest.get("intent") or "").lower() == "analyze" else latest
        if "md3-project-store" in trig:
            return {}
        return no_update

    nav_inputs = (
        [
            Input(LOCKUP_HOME_BTN_ID, "n_clicks"),
            Input(SWITCHER_CLOSE_BTN_ID, "n_clicks"),
            Input(METHOD_BACK_BTN_ID, "n_clicks"),
            Input(HOME_NEW_BTN_ID, "n_clicks"),
            Input(SWITCHER_NEW_BTN_ID, "n_clicks"),
        ]
        + [Input(cid, "n_clicks") for cid in card_ids]
        + [Input(MODE_SWITCH_ID, "value"), Input("md3-project-store", "data")]
    )

    @app.callback(
        [
            Output("md3-view-store", "data"),
            Output(HOME_VIEW_ID, "style"),
            Output(METHOD_VIEW_ID, "style"),
            Output(WORKSPACE_VIEW_ID, "style"),
            Output("md3-active-tab-store", "data"),
            Output("md3-mode-store", "data"),
            Output(PROJECT_SWITCHER_ID, "style"),
            Output(MODE_SWITCH_WRAP_ID, "style"),
        ],
        nav_inputs,
        [
            State("md3-view-store", "data"),
            State("md3-active-tab-store", "data"),
        ],
    )
    def _navigate(*args: Any) -> Tuple[Any, ...]:
        cur_view = args[-2] or VIEW_HOME
        cur_tab = args[-1] if args[-1] in registry else workspace_tabs[0]
        project_state = args[-3] or {}
        mode_val = normalize_mode(args[-4])
        trig = _triggered_ids(callback_context)
        if not trig:
            return (no_update,) * 8

        view = cur_view
        tab = cur_tab
        if any(t in trig for t in (LOCKUP_HOME_BTN_ID, SWITCHER_CLOSE_BTN_ID, METHOD_BACK_BTN_ID)):
            view = VIEW_HOME
        elif any(t in trig for t in (HOME_NEW_BTN_ID, SWITCHER_NEW_BTN_ID)):
            view = VIEW_METHOD_SELECT
        else:
            picked = None
            for mid, cid in zip(method_ids, card_ids):
                if cid in trig:
                    picked = mid
                    break
            if picked is not None:
                view = VIEW_WORKSPACE
                tab = picked
            elif "md3-project-store" in trig:
                detected = workflow_to_method(project_state.get("workflow"))
                if detected and detected in registry:
                    view = VIEW_WORKSPACE
                    tab = detected
                elif project_state.get("exists"):
                    view = VIEW_WORKSPACE
            elif MODE_SWITCH_ID in trig and cur_view == VIEW_WORKSPACE:
                view = VIEW_WORKSPACE

        home_s, method_s, ws_s = _view_styles(view)
        in_ws = view == VIEW_WORKSPACE
        switcher_s = {"display": "inline-block"} if in_ws else {"display": "none"}
        mode_wrap_s = {"display": "inline-flex", "alignItems": "center"} if in_ws else {"display": "none"}
        return view, home_s, method_s, ws_s, tab, mode_val, switcher_s, mode_wrap_s

    @app.callback(
        [Output("md3-tab-content", "children"), Output("md3-render-sig-store", "data")],
        [
            Input("md3-active-tab-store", "data"),
            Input("md3-mode-store", "data"),
            Input("md3-project-store", "data"),
            Input("md3-view-store", "data"),
            Input("md3-setup-intent-store", "data"),
        ],
        [
            State("md3-render-sig-store", "data"),
            State("md3-qlig-node-positions-store", "data"),
        ],
    )
    def _render_workspace(
        active_tab: Optional[str],
        mode_val: Optional[str],
        project_state: Optional[Dict[str, Any]],
        view: Optional[str],
        setup_intent: Optional[Dict[str, Any]],
        last_sig: Optional[str],
        node_positions: Optional[Dict[str, Any]],
    ) -> Tuple[Any, Any]:
        if (view or VIEW_HOME) != VIEW_WORKSPACE:
            return no_update, no_update
        tab = active_tab if active_tab in registry else workspace_tabs[0]
        mode = normalize_mode(mode_val)
        state = project_state or {}
        si = dict(setup_intent or {})
        sig = _render_signature(tab, mode, state, si)
        if sig == last_sig:
            return no_update, no_update
        content = registry[tab].builder(
            theme="light",
            project_state=state,
            mode=mode,
            user_path=user_clusters_path,
            setup_intent=si,
            node_positions=dict(node_positions or {}),
        )
        return content, sig

    @app.callback(
        Output("md3-url", "search"),
        [
            Input("md3-view-store", "data"),
            Input("md3-mode-store", "data"),
            Input("md3-project-store", "data"),
        ],
    )
    def _sync_url_search(
        view: Optional[str],
        mode_val: Optional[str],
        project_state: Optional[Dict[str, Any]],
    ) -> str:
        if (view or VIEW_HOME) != VIEW_WORKSPACE:
            return ""
        params = {"mode": normalize_mode(mode_val)}
        proj_p = str((project_state or {}).get("path") or "")
        if proj_p:
            params["project"] = proj_p
        return "?" + urlencode(params)

    @app.callback(
        [
            Output(DIR_MODAL_ID, "style"),
            Output("md3-dir-state-store", "data"),
            Output(DIR_CURRENT_PATH_ID, "children"),
            Output(DIR_UP_BTN_ID, "disabled"),
            Output(DIR_CRUMBS_ID, "children"),
            Output(DIR_BOOKMARKS_ID, "children"),
            Output(DIR_ENTRIES_ID, "children"),
        ],
        [
            Input(DIR_CLOSE_BTN_ID, "n_clicks"),
            Input(DIR_SELECT_BTN_ID, "n_clicks"),
            Input(DIR_UP_BTN_ID, "n_clicks"),
            Input(DIR_FILTER_INPUT_ID, "value"),
            Input({"type": DIR_BOOKMARK_TYPE, "index": ALL}, "n_clicks"),
            Input({"type": DIR_CRUMB_TYPE, "index": ALL}, "n_clicks"),
            Input({"type": DIR_ITEM_TYPE, "index": ALL}, "n_clicks"),
            Input(HOME_OPEN_BTN_ID, "n_clicks"),
            Input(SWITCHER_OPEN_BTN_ID, "n_clicks"),
            Input(TUTORIALS_BROWSE_BTN_ID, "n_clicks"),
        ],
        [
            State("md3-dir-state-store", "data"),
            State("md3-project-store", "data"),
        ],
    )
    def _manage_dir_browser(
        close_clicks: Optional[int],
        select_clicks: Optional[int],
        up_clicks: Optional[int],
        filter_text: Optional[str],
        _bookmark_clicks: Any,
        _crumb_clicks: Any,
        _item_clicks: Any,
        _home_open_clicks: Optional[int] = None,
        _switcher_open_clicks: Optional[int] = None,
        _tutorials_open_clicks: Optional[int] = None,
        dir_state: Optional[Dict[str, Any]] = None,
        project_state: Optional[Dict[str, Any]] = None,
    ) -> Tuple[Any, ...]:
        state = dict(dir_state or {})
        cur_path = str(state.get("current_path") or "")
        is_open = bool(state.get("is_open", False))

        triggered = getattr(callback_context, "triggered", None) or []
        if not triggered:
            return (_dir_modal_style(False), state) + (no_update,) * 5

        prop_id = str(triggered[0].get("prop_id") or "")
        trig_val = triggered[0].get("value")
        comp_id = prop_id.rsplit(".", 1)[0]

        if comp_id in (DIR_CLOSE_BTN_ID, DIR_SELECT_BTN_ID):
            if not trig_val:
                return (no_update,) * 7
            new_state = {"current_path": cur_path, "is_open": False}
            return (_dir_modal_style(False), new_state) + (no_update,) * 5

        if comp_id == TUTORIALS_BROWSE_BTN_ID:
            if not trig_val:
                return (no_update,) * 7
            bms = get_quick_bookmarks()
            tut_bm = next((b.get("path") for b in bms if b.get("label") == "Tutorials"), None)
            target = str(tut_bm or cur_path or "").strip() or None
            is_open = True
        elif comp_id in (HOME_OPEN_BTN_ID, SWITCHER_OPEN_BTN_ID):
            if not trig_val:
                return (no_update,) * 7
            proj_p = str((project_state or {}).get("path") or "")
            target = str(proj_p or cur_path or "").strip() or None
            is_open = True
        elif comp_id == DIR_UP_BTN_ID:
            if not trig_val:
                return (no_update,) * 7
            cur_listing = list_directory_entries(cur_path or None)
            target = str(cur_listing.get("parent_path") or cur_listing.get("current_path") or "")
            is_open = True
        elif comp_id == DIR_FILTER_INPUT_ID:
            if not is_open:
                return (no_update,) * 7
            listing = list_directory_entries(cur_path or None, filter_text=filter_text or "")
            entries_ui = render_dir_entries(
                listing.get("entries", []),
                error=str(listing.get("error") or ""),
                theme="light",
            )
            return (no_update, no_update, no_update, no_update, no_update, no_update, entries_ui)
        elif comp_id.startswith("{"):
            if not trig_val:
                return (no_update,) * 7
            try:
                id_obj = json.loads(comp_id)
            except (TypeError, ValueError):
                return (no_update,) * 7
            target = str(id_obj.get("index") or "").strip() or None
            is_open = True
        else:
            return (no_update,) * 7

        listing = list_directory_entries(target, filter_text=filter_text or "")
        resolved_path = str(listing.get("current_path") or cur_path)
        parent_path = listing.get("parent_path")
        bookmarks = get_quick_bookmarks(start_dir=resolved_path)

        return (
            _dir_modal_style(is_open),
            {"current_path": resolved_path, "is_open": is_open},
            resolved_path,
            parent_path is None,
            render_dir_breadcrumbs(listing.get("breadcrumbs", []), theme="light"),
            render_dir_bookmarks(bookmarks, theme="light"),
            render_dir_entries(
                listing.get("entries", []),
                error=str(listing.get("error") or ""),
                theme="light",
            ),
        )

    @app.callback(
        Output("md3-load-job-store", "data"),
        [
            Input(DIR_SELECT_BTN_ID, "n_clicks"),
            Input(SWITCHER_RELOAD_BTN_ID, "n_clicks"),
            Input({"type": QUICKPICK_TYPE, "index": ALL}, "n_clicks"),
            Input({"type": RECENT_PICK_TYPE, "index": ALL}, "n_clicks"),
            Input({"type": SWITCHER_RECENT_TYPE, "index": ALL}, "n_clicks"),
            Input(EXP_DATA_APPLY_BTN_ID, "n_clicks"),
        ],
        [
            State("md3-project-store", "data"),
            State("md3-dir-state-store", "data"),
            State(EXP_DATA_PATH_ID, "value"),
            State(EXP_DATA_UPLOAD_ID, "contents"),
            State(EXP_DATA_UPLOAD_ID, "filename"),
        ],
    )
    def _start_project_load(
        select_clicks: Optional[int],
        reload_clicks: Optional[int] = None,
        _quick_clicks: Any = None,
        _recent_clicks: Any = None,
        _switcher_recent_clicks: Any = None,
        exp_apply_clicks: Optional[int] = None,
        project_state: Optional[Dict[str, Any]] = None,
        dir_state: Optional[Dict[str, Any]] = None,
        exp_path_val: Optional[str] = None,
        exp_upload_contents: Optional[str] = None,
        exp_upload_filename: Optional[str] = None,
    ) -> Any:
        triggered = getattr(callback_context, "triggered", None) or []
        if not triggered:
            return no_update
        prop_id = str(triggered[0].get("prop_id") or "")
        trig_val = triggered[0].get("value")
        comp_id = prop_id.rsplit(".", 1)[0]

        force_refresh = False
        attached_exp = (project_state or {}).get("experimental_path") or None

        if comp_id.startswith("{"):
            if not trig_val:
                return no_update
            try:
                target_path = str(json.loads(comp_id).get("index") or "").strip()
            except (TypeError, ValueError):
                return no_update
        elif comp_id == DIR_SELECT_BTN_ID:
            if not select_clicks:
                return no_update
            target_path = str(
                (dir_state or {}).get("current_path")
                or (project_state or {}).get("path")
                or ""
            ).strip()
        elif comp_id == SWITCHER_RELOAD_BTN_ID:
            if not reload_clicks:
                return no_update
            target_path = str((project_state or {}).get("path") or "").strip()
            force_refresh = True
        elif comp_id == EXP_DATA_APPLY_BTN_ID:
            if not exp_apply_clicks:
                return no_update
            target_path = str((project_state or {}).get("path") or "").strip()
            root_dest = str((project_state or {}).get("resolved_root") or target_path)
            saved_upload = _write_uploaded_exp_file(root_dest, exp_upload_contents, exp_upload_filename)
            if saved_upload is not None:
                attached_exp = str(saved_upload)
            elif str(exp_path_val or "").strip():
                attached_exp = str(exp_path_val).strip()
            force_refresh = True
        else:
            return no_update

        if not target_path:
            return no_update

        info = detect_project_layout(target_path)
        info["reload_nonce"] = time.time()
        if attached_exp:
            info["experimental_path"] = attached_exp
        wf_label = workflow_pill_text(info)
        cli_cmd = _equivalent_load_cli(info)
        job_id_holder = []  # type: List[str]
        ready_event = threading.Event()

        def _run_load() -> Dict[str, Any]:
            ready_event.wait(timeout=2.0)
            jid = job_id_holder[0] if job_id_holder else ""
            print(f"[CLI] {cli_cmd}")

            def _progress_cb(done: int, total: int, label: str) -> None:
                if jid:
                    runner.update_progress(jid, done, total, label)

            return _preload_project_dataset(info, _progress_cb, use_cache=(not force_refresh))

        job_id = runner.submit_callable(
            f"Load {wf_label}",
            _run_load,
            metadata={"path": target_path, "workflow": info.get("workflow"), "cli_command": cli_cmd},
        )
        job_id_holder.append(job_id)
        ready_event.set()
        return {"job_id": job_id, "info": info, "ts": time.time()}

    @app.callback(
        [
            Output("md3-progress-interval", "disabled"),
            Output(PROGRESS_LINE_ID, "style"),
            Output(PROGRESS_LINE_FILL_ID, "style"),
            Output("md3-project-store", "data"),
            Output(PROJECT_NAME_ID, "children"),
            Output(PROJECT_SWITCHER_BTN_ID, "title"),
            Output(WORKFLOW_PILL_ID, "children"),
            Output(JOBS_COUNT_ID, "children"),
            Output(JOBS_COUNT_ID, "style"),
            Output(JOBS_SPINNER_ID, "style"),
            Output(JOBS_BTN_ID, "className"),
            Output(SWITCHER_RECENTS_ID, "children"),
            Output("md3-home-recent-list", "children"),
        ],
        [
            Input("md3-load-job-store", "data"),
            Input("md3-progress-interval", "n_intervals"),
            Input({"type": RECENT_REMOVE_TYPE, "index": ALL}, "n_clicks"),
        ],
        [State("md3-project-store", "data")],
    )
    def _poll_project_load(
        load_job: Optional[Dict[str, Any]],
        _n_intervals: Optional[int],
        _rm_clicks: Any,
        _cur_project: Optional[Dict[str, Any]],
    ) -> Tuple[Any, ...]:
        trig = getattr(callback_context, "triggered", None) or []
        all_jobs = runner.list_jobs()
        active_jobs = sum(1 for j in all_jobs if j.status in (JobStatus.PENDING, JobStatus.RUNNING))
        count_val = active_jobs if active_jobs else len(all_jobs)
        badge_num = str(count_val) if count_val > 0 else ""
        badge_style = {"display": "inline-flex"} if count_val > 0 else {"display": "none"}
        spinner_s = {"display": "inline-block"} if active_jobs else {"display": "none"}
        btn_cls = "md3-btn-ghost md3-jobs-btn is-active" if active_jobs else "md3-btn-ghost md3-jobs-btn"

        if trig and RECENT_REMOVE_TYPE in str(trig[0].get("prop_id") or "") and trig[0].get("value"):
            try:
                rm_path = str(json.loads(str(trig[0]["prop_id"]).rsplit(".", 1)[0]).get("index") or "")
            except (TypeError, ValueError):
                rm_path = ""
            if rm_path:
                remove_recent_project(rm_path)
            entries = load_recent_project_entries(limit=8)
            return (
                no_update,
                no_update,
                no_update,
                no_update,
                no_update,
                no_update,
                no_update,
                badge_num,
                badge_style,
                spinner_s,
                btn_cls,
                render_switcher_recents(entries),
                _build_home_recent_rows(entries),
            )

        idle = (
            True,
            {"display": "none"},
            {"width": "0%"},
            no_update,
            no_update,
            no_update,
            no_update,
            badge_num,
            badge_style,
            spinner_s,
            btn_cls,
            no_update,
            no_update,
        )
        if not load_job or not load_job.get("job_id"):
            return idle

        job_id = str(load_job["job_id"])
        fallback_info = dict(load_job.get("info") or {})
        rec = runner.get_job(job_id)
        if rec is None:
            return idle

        pct = max(4, min(100, int(round(rec.progress_pct))))
        proj_path = str(fallback_info.get("path") or "")
        proj_name = Path(proj_path).name or proj_path or "No Project"
        pill = workflow_pill_text(fallback_info)

        if rec.status in (JobStatus.PENDING, JobStatus.RUNNING):
            return (
                False,
                {"display": "block"},
                {"width": f"{pct}%"},
                no_update,
                proj_name,
                proj_path,
                pill,
                badge_num,
                badge_style,
                {"display": "inline-block"},
                "md3-btn-ghost md3-jobs-btn is-active",
                no_update,
                no_update,
            )

        if rec.status == JobStatus.COMPLETED:
            final_info = dict(rec.result) if isinstance(rec.result, dict) else fallback_info
            final_path = str(final_info.get("path") or proj_path)
            final_name = Path(final_path).name or final_path or "No Project"
            final_pill = workflow_pill_text(final_info)
            if final_info.get("exists"):
                remember_recent_project(
                    final_path,
                    workflow=final_info.get("workflow"),
                    status_summary=format_project_status_summary(final_info),
                )
            entries = load_recent_project_entries(limit=8)
            recents_ui = render_switcher_recents(entries)
            home_recents_ui = _build_home_recent_rows(entries)
            return (
                True,
                {"display": "none"},
                {"width": "100%"},
                final_info,
                final_name,
                final_path,
                final_pill,
                badge_num,
                badge_style,
                {"display": "none"},
                "md3-btn-ghost md3-jobs-btn",
                recents_ui,
                home_recents_ui,
            )

        return (
            True,
            {"display": "none"},
            {"width": "0%"},
            no_update,
            proj_name,
            proj_path,
            pill,
            badge_num,
            badge_style,
            {"display": "none"},
            "md3-btn-ghost md3-jobs-btn",
            no_update,
            no_update,
        )

    for _pref in ("qlig", "qresfep", "qabfe"):
        for _htype, _btn_id in (
            ("md3-hook-report", f"{_pref}-strip-export-report-btn"),
            ("md3-hook-exp-csv", f"{_pref}-add-exp-csv-btn"),
            ("md3-hook-export-fig", f"{_pref}-strip-export-fig-btn"),
            ("md3-hook-drawer-fig", f"{_pref}-drawer-export-btn"),
        ):
            @app.callback(
                Output({"type": _htype, "index": _pref}, "data"),
                [Input(_btn_id, "n_clicks")],
            )
            def _relay_hook_click(n_clicks: Optional[int]) -> Any:
                if not n_clicks:
                    return no_update
                return int(n_clicks)

    @app.callback(
        [
            Output("md3-jobs-open-store", "data"),
            Output(JOBS_DRAWER_ID, "className"),
            Output(JOBS_LIST_ID, "children"),
            Output(JOB_LOG_PRE_ID, "children"),
            Output(JOB_STATUS_SUMMARY_ID, "children"),
            Output("md3-jobs-feedback", "children"),
        ],
        [
            Input(JOBS_BTN_ID, "n_clicks"),
            Input(JOBS_CLOSE_BTN_ID, "n_clicks"),
            Input("md3-project-store", "data"),
            Input(SWITCHER_EXPORT_REPORT_BTN_ID, "n_clicks"),
            Input({"type": "md3-hook-report", "index": ALL}, "data"),
            Input("md3-progress-interval", "n_intervals"),
        ],
        [
            State("md3-jobs-open-store", "data"),
            State("md3-project-store", "data"),
        ],
    )
    def _toggle_jobs_and_export_report(
        jobs_btn_clicks: Optional[int],
        close_clicks: Optional[int],
        _project_trigger: Optional[Dict[str, Any]],
        export_report_clicks: Optional[int],
        _hook_report_clicks: Optional[List[Any]],
        _n_intervals: Optional[int],
        is_open: Optional[bool],
        project_state: Optional[Dict[str, Any]],
    ) -> Tuple[Any, ...]:
        triggered_list = getattr(callback_context, "triggered", None) or []
        trig = _triggered_ids(callback_context)
        open_state = bool(is_open)
        feedback = no_update
        report_clicked = False
        for item in triggered_list:
            prop_id = str(item.get("prop_id") or "").rsplit(".", 1)[0]
            if not item.get("value"):
                continue
            if prop_id == SWITCHER_EXPORT_REPORT_BTN_ID and export_report_clicks:
                report_clicked = True
                break
            if prop_id.startswith("{") and "md3-hook-report" in prop_id:
                report_clicked = True
                break

        if JOBS_BTN_ID in trig and jobs_btn_clicks:
            open_state = not open_state
        elif JOBS_CLOSE_BTN_ID in trig and close_clicks:
            open_state = False
        elif report_clicked:
            state = dict(project_state or {})
            wf = str(state.get("workflow") or "").lower()
            root_str = str(state.get("resolved_root") or state.get("path") or "")
            if not root_str or wf not in ("qligfep", "qresfep", "qabfe", "qabfe_batch"):
                feedback = "Load a QligFEP, QresFEP or Q-ABFE project before exporting a report."
                open_state = True
            else:
                out_path = Path(root_str) / "qfep_convergence_report.html"
                cli_cmd = f"qfep_analysis --report {out_path} {root_str}"

                def _write_report() -> str:
                    print(f"[CLI] {cli_cmd}")
                    if wf == "qligfep":
                        from .services.qligfep_service import load_qligfep_project

                        payload = load_qligfep_project(root_str, use_cache=True)
                    elif wf == "qresfep":
                        from .services.qresfep_service import load_qresfep_project

                        payload = load_qresfep_project(
                            root_str,
                            experimental_csv=state.get("experimental_path") or None,
                            use_cache=True,
                        )
                    elif wf == "qabfe_batch":
                        from .services.qabfe_service import load_qabfe_batch

                        payload = load_qabfe_batch(
                            root_str,
                            exp_data=state.get("experimental_path") or None,
                            cache=True,
                        )
                    else:
                        from .services.qabfe_service import load_qabfe_run

                        payload = load_qabfe_run(root_str, cache=True)
                    generate_convergence_report(wf, payload, output_path=out_path)
                    return str(out_path)

                jid = runner.submit_callable(
                    "Export HTML Report",
                    _write_report,
                    metadata={"path": root_str, "workflow": wf, "cli_command": cli_cmd},
                )
                rec = runner.wait(jid, timeout=15.0)
                if rec.status == JobStatus.COMPLETED:
                    feedback = f"Saved offline convergence report to {out_path}"
                else:
                    feedback = f"Report export failed: {rec.error or 'unknown error'}"
                open_state = True

        logs = runner.get_logs(limit=200)
        jobs_dicts = [j.to_dict() for j in runner.list_jobs()]
        drawer_cls = "md3-drawer md3-jobs-drawer is-open" if open_state else "md3-drawer md3-jobs-drawer"
        pre_text = "\n".join(logs) if logs else "[Q-FEP GUI] Waiting for job output."
        summary = (
            f"Active/Recent Jobs: {len(jobs_dicts)}"
            if jobs_dicts
            else "Idle \u00b7 Background loads & exports appear here"
        )
        return open_state, drawer_cls, render_jobs_list(jobs_dicts), pre_text, summary, feedback

    @app.callback(
        [
            Output("md3-settings-open-store", "data"),
            Output(SETTINGS_MODAL_ID, "style"),
            Output(SETTINGS_TITLE_ID, "children"),
            Output(SETTINGS_CLUSTERS_SECTION_ID, "style"),
            Output(SETTINGS_ENV_SECTION_ID, "style"),
        ],
        [
            Input(SETTINGS_BTN_ID, "n_clicks"),
            Input(SETTINGS_CLOSE_BTN_ID, "n_clicks"),
            Input(SETTINGS_TAB_SWITCH_ID, "value"),
        ],
        [State("md3-settings-open-store", "data")],
    )
    def _toggle_settings(
        open_clicks: Optional[int],
        close_clicks: Optional[int],
        tab_val: Optional[str],
        settings_state: Optional[Dict[str, Any]],
    ) -> Tuple[Any, ...]:
        trig = _triggered_ids(callback_context)
        state = dict(settings_state or {"open": False, "section": "clusters"})
        if SETTINGS_BTN_ID in trig and open_clicks:
            state["open"] = True
        elif SETTINGS_CLOSE_BTN_ID in trig and close_clicks:
            state["open"] = False
        if SETTINGS_TAB_SWITCH_ID in trig and tab_val in ("clusters", "env"):
            state["section"] = tab_val
        section = state.get("section", "clusters")
        title = "Settings \u00b7 Environment" if section == "env" else "Settings \u00b7 Cluster Profiles"
        return (
            state,
            settings_modal_style(bool(state.get("open"))),
            title,
            {"display": "block"} if section == "clusters" else {"display": "none"},
            {"display": "block"} if section == "env" else {"display": "none"},
        )

    @app.callback(
        [
            Output("md3-cluster-save-name", "value"),
            Output("md3-cluster-nodes", "value"),
            Output("md3-cluster-ntasks", "value"),
            Output("md3-cluster-account", "value"),
            Output("md3-cluster-time", "value"),
            Output("md3-cluster-modules", "value"),
            Output("md3-cluster-scratch-dir", "value"),
            Output("md3-cluster-compact-outputs", "value"),
            Output("md3-cluster-save-status", "children"),
        ],
        [Input("md3-cluster-select", "value"), Input("md3-cluster-save-btn", "n_clicks")],
        [
            State("md3-cluster-save-name", "value"),
            State("md3-cluster-nodes", "value"),
            State("md3-cluster-ntasks", "value"),
            State("md3-cluster-account", "value"),
            State("md3-cluster-time", "value"),
            State("md3-cluster-modules", "value"),
            State("md3-cluster-scratch-dir", "value"),
            State("md3-cluster-compact-outputs", "value"),
        ],
    )
    def _handle_cluster_profile(
        selected_name: Optional[str],
        save_clicks: Optional[int],
        save_name: Optional[str],
        nodes: Optional[str],
        ntasks: Optional[str],
        account: Optional[str],
        time_val: Optional[str],
        modules: Optional[str],
        scratch_dir: Optional[str] = None,
        compact_flags: Optional[List[str]] = None,
    ) -> Tuple[str, str, str, str, str, str, str, List[str], str]:
        triggered = getattr(callback_context, "triggered", None) or []
        trigger_id = triggered[0].get("prop_id", "").split(".", 1)[0] if triggered else ""

        profiles = get_all_profiles(user_path=user_clusters_path)
        if trigger_id == "md3-cluster-save-btn" and save_clicks:
            target_name = (save_name or selected_name or "").strip()
            base_profile = dict(profiles.get(selected_name or "", {}))
            base_profile.pop("_source", None)
            flags_set = set(compact_flags or [])
            scratch_val = str(scratch_dir or "").strip()
            compact_bool = "compact_outputs" in flags_set
            archive_bool = "archive_logs" in flags_set
            saved_flags = []  # type: List[str]
            if compact_bool:
                saved_flags.append("compact_outputs")
            if archive_bool:
                saved_flags.append("archive_logs")
            base_profile.update(
                {
                    "NODES": str(nodes or "1"),
                    "NTASKS": str(ntasks or "1"),
                    "ACCOUNT": str(account or ""),
                    "TIME": str(time_val or ""),
                    "MODULES": str(modules or ""),
                    "SCRATCH_DIR": scratch_val,
                    "COMPACT_OUTPUTS": compact_bool,
                    "ARCHIVE_LOGS": archive_bool,
                }
            )
            saved_path = save_user_profile(target_name, base_profile, path=user_clusters_path)
            return (
                target_name,
                base_profile["NODES"],
                base_profile["NTASKS"],
                base_profile["ACCOUNT"],
                base_profile["TIME"],
                base_profile["MODULES"],
                scratch_val,
                saved_flags,
                f"Saved profile '{target_name}' to {saved_path}.",
            )

        prof_name = selected_name or next(iter(profiles), "LOCAL")
        prof = profiles.get(prof_name, {})
        load_flags = []  # type: List[str]
        if prof.get("COMPACT_OUTPUTS"):
            load_flags.append("compact_outputs")
        if prof.get("ARCHIVE_LOGS"):
            load_flags.append("archive_logs")
        return (
            prof_name,
            str(prof.get("NODES", "1")),
            str(prof.get("NTASKS", "1")),
            str(prof.get("ACCOUNT", "")),
            str(prof.get("TIME", "")),
            str(prof.get("MODULES", "")),
            str(prof.get("SCRATCH_DIR", "") or ""),
            load_flags,
            f"Loaded profile '{prof_name}' (USE_MPI={prof.get('USE_MPI', True)}).",
        )

    @app.callback(
        [
            Output("md3-help-modal-store", "data"),
            Output(DOCS_MODAL_ID, "style"),
            Output(TUTORIALS_MODAL_ID, "style"),
            Output(CITE_MODAL_ID, "style"),
            Output(ABOUT_MODAL_ID, "style"),
        ],
        [
            Input(HELP_DOCS_BTN_ID, "n_clicks"),
            Input(HOME_DOCS_BTN_ID, "n_clicks"),
            Input(HELP_TUTORIALS_BTN_ID, "n_clicks"),
            Input(HELP_CITE_BTN_ID, "n_clicks"),
            Input(HOME_CITE_BTN_ID, "n_clicks"),
            Input(HELP_ABOUT_BTN_ID, "n_clicks"),
            Input(DOCS_CLOSE_BTN_ID, "n_clicks"),
            Input(TUTORIALS_CLOSE_BTN_ID, "n_clicks"),
            Input(TUTORIALS_BROWSE_BTN_ID, "n_clicks"),
            Input(CITE_CLOSE_BTN_ID, "n_clicks"),
            Input(ABOUT_CLOSE_BTN_ID, "n_clicks"),
        ],
        [State("md3-help-modal-store", "data")],
    )
    def _manage_help_modals(*args: Any) -> Tuple[Any, ...]:
        trig = _triggered_ids(callback_context)
        if not trig:
            return (None,) + (settings_modal_style(False),) * 4
        tid = trig[0]
        which = None
        if tid in (HELP_DOCS_BTN_ID, HOME_DOCS_BTN_ID):
            which = "docs"
        elif tid == HELP_TUTORIALS_BTN_ID:
            which = "tutorials"
        elif tid in (HELP_CITE_BTN_ID, HOME_CITE_BTN_ID):
            which = "cite"
        elif tid == HELP_ABOUT_BTN_ID:
            which = "about"
        return (
            which,
            settings_modal_style(which == "docs"),
            settings_modal_style(which == "tutorials"),
            settings_modal_style(which == "cite"),
            settings_modal_style(which == "about"),
        )

    if hasattr(app, "clientside_callback"):
        app.clientside_callback(
            f"""
            function(n_clicks) {{
                if (!n_clicks) {{ return window.dash_clientside.no_update; }}
                if (typeof window.__qfepCopyText === "function") {{
                    window.__qfepCopyText("{CITE_TEXT_ID}");
                    return "Copied BibTeX citation to clipboard.";
                }}
                return "Select the BibTeX text above to copy.";
            }}
            """,
            Output(CITE_STATUS_ID, "children"),
            [Input(CITE_COPY_BTN_ID, "n_clicks")],
        )

    @app.callback(
        [
            Output("md3-exp-modal-store", "data"),
            Output(EXP_DATA_MODAL_ID, "style"),
            Output(EXP_DATA_STATUS_ID, "children"),
        ],
        [
            Input(SWITCHER_EXP_DATA_BTN_ID, "n_clicks"),
            Input({"type": "md3-hook-exp-csv", "index": ALL}, "data"),
            Input(EXP_DATA_CLOSE_BTN_ID, "n_clicks"),
            Input(EXP_DATA_CLOSE_BTN_ID + "-cancel", "n_clicks"),
            Input(EXP_DATA_APPLY_BTN_ID, "n_clicks"),
            Input(EXP_DATA_UPLOAD_ID, "filename"),
        ],
        [State("md3-exp-modal-store", "data"), State(EXP_DATA_PATH_ID, "value")],
    )
    def _manage_exp_data_modal(
        open_clicks: Optional[int],
        _hook_csv_clicks: Optional[List[Any]],
        _close1: Optional[int],
        _close2: Optional[int],
        _apply_clicks: Optional[int],
        uploaded_name: Optional[str],
        modal_state: Optional[Dict[str, Any]],
        path_val: Optional[str],
    ) -> Tuple[Any, ...]:
        triggered_list = getattr(callback_context, "triggered", None) or []
        trig = _triggered_ids(callback_context)
        if not trig:
            return {"open": False}, settings_modal_style(False), ""
        tid = trig[0]
        trig_val = triggered_list[0].get("value") if triggered_list else None
        if tid == SWITCHER_EXP_DATA_BTN_ID and open_clicks:
            return {"open": True}, settings_modal_style(True), ""
        if tid.startswith("{") and "md3-hook-exp-csv" in tid and trig_val:
            return {"open": True}, settings_modal_style(True), ""
        if tid == EXP_DATA_UPLOAD_ID and uploaded_name:
            return {"open": True}, settings_modal_style(True), f"Ready to attach {uploaded_name}."
        if tid == EXP_DATA_APPLY_BTN_ID and trig_val:
            return {"open": False}, settings_modal_style(False), ""
        if tid in (EXP_DATA_CLOSE_BTN_ID, EXP_DATA_CLOSE_BTN_ID + "-cancel") and trig_val:
            return {"open": False}, settings_modal_style(False), ""
        return no_update, no_update, no_update

    _EXPORT_TARGETS = {
        "qligfep": [
            {"label": "Perturbation Correlation (\u0394\u0394G)", "value": "qlig-corr-ddg-plot"},
            {"label": "Estimated Absolute \u0394G", "value": "qlig-corr-dg-plot"},
            {"label": "Convergence: \u0394G(\u03bb) Profiles", "value": "qlig-drawer-profile-graph"},
            {"label": "Convergence: NEQ Work Distributions", "value": "qlig-drawer-work-graph"},
            {"label": "Windows: \u03b4\u0394G & Energy Breakdown", "value": "qlig-drawer-energy-graph"},
            {"label": "Replicates: Estimator & SLURM Strip", "value": "qlig-drawer-rep-graph"},
        ],
        "qresfep": [
            {"label": "Mutation \u0394\u0394G Bar Chart", "value": "qresfep-ddg-bar-graph"},
            {"label": "Experimental Correlation", "value": "qresfep-exp-scatter-graph"},
            {"label": "Stage Convergence (\u0394G vs \u03bb)", "value": "qresfep-stage-conv-graph"},
        ],
        "qabfe": [
            {"label": "Batch \u0394G_bind by Target", "value": "md3-qabfe-batch-bar-graph"},
            {"label": "Batch Experimental Correlation", "value": "md3-qabfe-batch-corr-graph"},
            {"label": "Cycle Waterfall", "value": "md3-qabfe-waterfall-graph"},
            {"label": "MBAR Overlap Matrix", "value": "md3-qabfe-overlap-graph"},
            {"label": "Stage Convergence", "value": "md3-qabfe-convergence-graph"},
            {"label": "Boresch Restraint Diagnostics", "value": "md3-qabfe-boresch-graph"},
        ],
    }

    _STRIP_EXPORT_DEFAULTS = {
        "qlig": ("qligfep", "qlig-corr-ddg-plot"),
        "qresfep": ("qresfep", "qresfep-ddg-bar-graph"),
        "qabfe": ("qabfe", "md3-qabfe-batch-bar-graph"),
    }
    _DRAWER_EXPORT_DEFAULTS = {
        "qlig": ("qligfep", "qlig-drawer-profile-graph"),
        "qresfep": ("qresfep", "qresfep-stage-conv-graph"),
        "qabfe": ("qabfe", "md3-qabfe-waterfall-graph"),
    }

    @app.callback(
        [
            Output("md3-export-fig-store", "data"),
            Output(EXPORT_FIG_MODAL_ID, "style"),
            Output("md3-export-fig-target", "options"),
            Output("md3-export-fig-target", "value"),
        ],
        [
            Input({"type": EXPORT_FIG_OPEN_TYPE, "index": ALL}, "n_clicks"),
            Input({"type": "md3-hook-export-fig", "index": ALL}, "data"),
            Input({"type": "md3-hook-drawer-fig", "index": ALL}, "data"),
            Input("md3-export-fig-cancel", "n_clicks"),
        ],
        [
            State("md3-export-fig-store", "data"),
            State("md3-active-tab-store", "data"),
            State("md3-project-store", "data"),
        ],
    )
    def _toggle_export_modal(
        open_btn_clicks: Optional[List[Any]],
        _hook_strip_clicks: Optional[List[Any]],
        _hook_drawer_clicks: Optional[List[Any]],
        cancel_clicks: Optional[int],
        export_state: Optional[Dict[str, Any]],
        active_tab: Optional[str],
        project_state: Optional[Dict[str, Any]],
    ) -> Tuple[Any, ...]:
        triggered_list = getattr(callback_context, "triggered", None) or []
        trig = _triggered_ids(callback_context)
        state = dict(export_state or {"open": False, "target": None})
        tab = "qabfe" if active_tab == "qabfe_batch" else (active_tab if active_tab in _EXPORT_TARGETS else "qligfep")
        opts = list(_EXPORT_TARGETS[tab])

        if "md3-export-fig-cancel" in trig and cancel_clicks:
            state["open"] = False
            return state, settings_modal_style(False), opts, state.get("target") or (opts[0]["value"] if opts else None)

        opened_target = None
        for item in triggered_list:
            prop_id = str(item.get("prop_id") or "")
            tid = prop_id.rsplit(".", 1)[0]
            tval = item.get("value")
            if not tval or not tid.startswith("{"):
                continue
            try:
                parsed = json.loads(tid)
            except Exception:
                continue
            ptype = parsed.get("type")
            pidx = parsed.get("index")
            if ptype == "md3-hook-export-fig" and pidx in _STRIP_EXPORT_DEFAULTS:
                tab, opened_target = _STRIP_EXPORT_DEFAULTS[pidx]
                if pidx == "qabfe" and str((project_state or {}).get("workflow") or "").lower() == "qabfe":
                    opened_target = "md3-qabfe-waterfall-graph"
                opts = list(_EXPORT_TARGETS[tab])
                break
            if ptype == "md3-hook-drawer-fig" and pidx in _DRAWER_EXPORT_DEFAULTS:
                tab, opened_target = _DRAWER_EXPORT_DEFAULTS[pidx]
                opts = list(_EXPORT_TARGETS[tab])
                break
            if ptype == EXPORT_FIG_OPEN_TYPE and any(bool(c) for c in (open_btn_clicks or [])):
                opened_target = pidx
                if opened_target:
                    if str(opened_target).startswith("qlig-"):
                        tab = "qligfep"
                    elif str(opened_target).startswith("qresfep-"):
                        tab = "qresfep"
                    elif str(opened_target).startswith("md3-qabfe-"):
                        tab = "qabfe"
                    opts = list(_EXPORT_TARGETS[tab])
                    if all(o["value"] != opened_target for o in opts):
                        opts.insert(0, {"label": str(opened_target), "value": str(opened_target)})
                break

        if opened_target is not None:
            state = {"open": True, "target": opened_target}
            return state, settings_modal_style(True), opts, opened_target
        if not triggered_list:
            state["open"] = False
            return state, settings_modal_style(False), opts, state.get("target") or (opts[0]["value"] if opts else None)
        return no_update, no_update, opts, no_update

    @app.callback(
        Output("md3-export-fig-dpi", "options"),
        [Input("md3-export-fig-format", "value")],
    )
    def _sync_export_dpi(fmt: Optional[str]) -> List[Dict[str, Any]]:
        return export_dpi_options(fmt)

    @app.callback(
        [
            Output("md3-export-fig-prefs", "data"),
            Output("md3-export-fig-status", "children"),
        ],
        [
            Input("md3-export-fig-apply", "n_clicks"),
            Input("md3-export-fig-snapshot", "data"),
        ],
        [
            State("md3-export-fig-format", "value"),
            State("md3-export-fig-width", "value"),
            State("md3-export-fig-custom-width", "value"),
            State("md3-export-fig-dpi", "value"),
            State("md3-export-fig-bg", "value"),
            State("md3-export-fig-filename", "value"),
            State("md3-project-store", "data"),
        ],
    )
    def _handle_export_actions(
        _apply_clicks: Optional[int],
        snapshot: Optional[Dict[str, Any]],
        fmt: Optional[str],
        width_choice: Optional[str],
        custom_width: Optional[float],
        dpi_val: Optional[int],
        bg_val: Optional[str],
        filename: Optional[str],
        project_state: Optional[Dict[str, Any]],
    ) -> Tuple[Any, Any]:
        trig = _triggered_ids(callback_context)
        prefs = {
            "fmt": fmt or "svg",
            "width": width_choice or "85",
            "custom_width": float(custom_width or 120),
            "dpi": int(dpi_val or 300),
            "bg": bg_val or "opaque",
        }
        if not trig:
            return no_update, ""
        if "md3-export-fig-apply" in trig:
            return (
                prefs,
                html_span_msg(
                    f"Saved export defaults: {(fmt or 'svg').upper()}, "
                    f"{custom_width if width_choice == 'custom' else width_choice} mm, "
                    f"{bg_val or 'opaque'}."
                ),
            )
        if "md3-export-fig-snapshot" in trig:
            if snapshot is None:
                return no_update, ""
            if not isinstance(snapshot, dict) or not snapshot.get("data"):
                return (
                    prefs,
                    "No rendered plot data captured yet for that figure (open Results view first).",
                )
            width_mm = float(custom_width or 120) if width_choice == "custom" else float(width_choice or 85)
            fmt_clean = str(fmt or "svg").lower()
            stem = Path(str(filename or "qfep_figure").strip() or "qfep_figure").stem
            proj_dir = (project_state or {}).get("resolved_root") or (project_state or {}).get("path")
            out_dir = (Path(str(proj_dir)) / "exports") if proj_dir else (Path.cwd() / "qfep_exports")
            out_path = out_dir / f"{stem}.{fmt_clean}"
            try:
                written = export_figure_file(
                    snapshot,
                    fmt=fmt_clean,
                    width_mm=width_mm,
                    dpi=int(dpi_val or 300),
                    background=str(bg_val or "opaque"),
                    out_path=out_path,
                )
                return prefs, f"Saved {fmt_clean.upper()} ({width_mm:g} mm) to {written}"
            except Exception as exc:
                return prefs, f"Export failed: {exc}"
        return no_update, no_update

    def html_span_msg(text: str) -> Any:
        return get_dash_modules()["html"].Span(text, className="md3-caption")

    if hasattr(app, "clientside_callback"):
        app.clientside_callback(
            """
            function(n_clicks, target_id) {
                if (!n_clicks) { return window.dash_clientside.no_update; }
                if (typeof window.__qfepGrabFigure === "function") {
                    var fig = window.__qfepGrabFigure(target_id);
                    if (fig) { fig.__ts = Date.now(); return fig; }
                }
                return {"__ts": Date.now(), "data": null};
            }
            """,
            Output("md3-export-fig-snapshot", "data"),
            [Input("md3-export-fig-export", "n_clicks")],
            [State("md3-export-fig-target", "value")],
        )

    @app.callback(
        [
            Output("md3-membrane-state-store", "data"),
            Output(MEMBRANE_MODAL_ID, "style"),
        ],
        [
            Input({"type": MEMBRANE_OPEN_TYPE, "index": ALL}, "n_clicks"),
            Input("md3-mem-cancel-btn", "n_clicks"),
        ],
        [
            State("md3-membrane-state-store", "data"),
            State("md3-active-tab-store", "data"),
        ],
    )
    def _toggle_membrane_modal(
        open_clicks: Optional[List[Any]],
        _cancel_clicks: Optional[int],
        mem_state: Optional[Dict[str, Any]],
        active_tab: Optional[str],
    ) -> Tuple[Any, Any]:
        trig = _triggered_ids(callback_context)
        state = dict(mem_state or {"open": False, "target_tab": None})
        if "md3-mem-cancel-btn" in trig:
            state["open"] = False
            return state, settings_modal_style(False)
        for tid in trig:
            if tid.startswith("{"):
                try:
                    parsed = json.loads(tid)
                    if parsed.get("type") == MEMBRANE_OPEN_TYPE and any(bool(c) for c in (open_clicks or [])):
                        target_tab = str(parsed.get("index") or active_tab or "qligfep")
                        state = {"open": True, "target_tab": target_tab}
                        return state, settings_modal_style(True)
                except Exception:
                    pass
        state["open"] = False
        return state, settings_modal_style(False)

    @app.callback(
        [
            Output("md3-mem-cli-preview", "children"),
            Output("md3-mem-status", "children"),
            Output("md3-membrane-result-store", "data"),
        ],
        [
            Input("md3-mem-dryrun-btn", "n_clicks"),
            Input("md3-mem-run-btn", "n_clicks"),
        ],
        [
            State("md3-mem-backend", "value"),
            State("md3-mem-input-path", "value"),
            State("md3-mem-out-dir", "value"),
            State("md3-mem-water-model", "value"),
            State("md3-mem-ionic-strength", "value"),
            State("md3-mem-equil-ns", "value"),
            State("md3-mem-write-slurm", "value"),
            State("md3-membrane-state-store", "data"),
            State("md3-active-tab-store", "data"),
        ],
    )
    def _handle_membrane_prep(
        dry_clicks: Optional[int],
        run_clicks: Optional[int],
        backend_val: Optional[str],
        input_path: Optional[str],
        out_dir: Optional[str],
        water_model: Optional[str],
        ionic_strength: Optional[float],
        equil_ns: Optional[float],
        write_slurm: Optional[List[str]],
        mem_state: Optional[Dict[str, Any]],
        active_tab: Optional[str],
    ) -> Tuple[Any, Any, Any]:
        from .services.membrane_service import run_membrane_prep_service

        trig = _triggered_ids(callback_context)
        if not trig or not (dry_clicks or run_clicks):
            return no_update, no_update, no_update
        is_dry = "md3-mem-dryrun-btn" in trig
        res = run_membrane_prep_service(
            {
                "backend": backend_val or "openmm",
                "input_path": input_path or "",
                "out_dir": out_dir or "./membrane_prep",
                "water_model": water_model,
                "ionic_strength": ionic_strength,
                "equil_ns": equil_ns,
                "write_slurm": "on" in (write_slurm or []),
            },
            dry_run=is_dry,
            runner=None if is_dry else runner,
        )
        target_tab = (mem_state or {}).get("target_tab") or active_tab or "qligfep"
        payload = (
            {
                "pdb_path": res.get("ready_pdb"),
                "metadata_json": res.get("metadata_json"),
                "target_tab": target_tab,
                "nonce": int((dry_clicks or 0) + (run_clicks or 0)),
            }
            if res.get("ok") and res.get("ready_pdb")
            else no_update
        )
        return res.get("cli_command", ""), res.get("message", ""), payload

    if getattr(app, "clientside_callback", None) is not None:
        app.clientside_callback(
            """
            function(vals) {
                var enabled = Array.isArray(vals) && vals.indexOf("on") !== -1;
                if (window.__qfepHints && typeof window.__qfepHints.setEnabled === "function") {
                    window.__qfepHints.setEnabled(enabled);
                } else {
                    try { window.localStorage.setItem("qfep_hover_hints", enabled ? "true" : "false"); } catch (e) {}
                    if (document.body) { document.body.classList.toggle("md3-hints-off", !enabled); }
                }
                return enabled;
            }
            """,
            Output("md3-hover-hints-store", "data"),
            [Input(HELP_HINTS_CHECK_ID, "value")],
        )

        app.clientside_callback(
            """
            function(pinned) {
                var isPinned = Boolean(pinned);
                window.setTimeout(function() {
                    var ws = document.getElementById("md3-tab-content");
                    if (ws) {
                        var hasOpen = Boolean(ws.querySelector(".md3-drawer.is-open"));
                        ws.classList.toggle("md3-results--docked-open", isPinned && hasOpen);
                    }
                    window.dispatchEvent(new Event("resize"));
                }, 40);
                return isPinned ? "md3-workspace-panel md3-results--docked" : "md3-workspace-panel";
            }
            """,
            Output("md3-tab-content", "className"),
            [Input("md3-drawer-pinned", "data")],
        )

        app.clientside_callback(
            """
            function(n_clicks) {
                if (!n_clicks) { return window.dash_clientside.no_update; }
                if (typeof window.qfepResetPanelLayout === "function") {
                    window.qfepResetPanelLayout();
                }
                return "Panel layout reset to defaults.";
            }
            """,
            Output("md3-reset-layout-status", "children"),
            [Input("md3-reset-layout-btn", "n_clicks")],
        )

    @app.callback(
        [Output("md3-drawer-pinned", "data")],
        [
            Input({"type": "md3-drawer-pin-btn", "index": ALL}, "n_clicks"),
            Input("md3-reset-layout-btn", "n_clicks"),
        ],
        [State("md3-drawer-pinned", "data")],
    )
    def _toggle_drawer_pin(pin_clicks: Any, n_reset: Optional[int], cur_pinned: Any) -> Tuple[Any]:
        trig = _triggered_ids(callback_context)
        if not trig:
            return (no_update,)
        if "md3-reset-layout-btn" in trig and n_reset:
            return (False,)
        if "md3-drawer-pin-btn" in repr(trig) and any(pin_clicks or ()):
            return (not bool(cur_pinned),)
        return (no_update,)


def _run_dash_server(app: Any, *, host: str, port: int, debug: bool) -> None:
    """Start Dash HTTP server compatibly across Dash 1.x and Dash 2.x/3.x."""
    if hasattr(app, "run"):
        app.run(host=host, port=port, debug=debug)
    else:
        app.run_server(host=host, port=port, debug=debug)


def main_exe(argv: Optional[Sequence[str]] = None) -> int:
    """CLI entrypoint registered as ``qfep-gui``."""
    parser = build_arg_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if not has_dash():
        print(require_gui_message("dash"), file=sys.stderr)
        return 1

    try:
        app = create_app(project_dir=args.project, theme=args.theme)
    except GuiDependencyError as exc:
        print(str(exc), file=sys.stderr)
        return 1

    _run_dash_server(app, host=args.host, port=args.port, debug=args.debug)
    return 0


if __name__ == "__main__":
    raise SystemExit(main_exe())
