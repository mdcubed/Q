"""Main Dash entrypoint and MD³-themed desktop shell for Q-FEP GUI v2.0 (``qfep-gui``).

Shell layout (everything centred inside a focused 1240 px ``.md3-canvas``):

* **Menu bar** (always visible): clickable ``Q-FEP`` lockup → Home, real
  ``File`` / ``Method`` / ``View`` / ``Settings`` dropdown menus, HPC status badge,
  theme toggle and the compact MD³ crest.
* **Views** driven by ``md3-view-store``:

  - ``home`` — hero logo + two action cards (New Project / Open Project) + quick picks.
  - ``method_select`` — three iconic method cards opening a workspace in Mode A.
  - ``workspace`` — Context Bar (method mark, project path, Browse/Load, Mode dropdown)
    and exactly ONE method panel (Mode A *or* Mode B) rendered via the tab registry.

* **Settings modal** hosting Cluster Profiles & Scheduler + Execution Environment info.
"""

import argparse
import json
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

from QligFEP import __version__

from . import (
    GuiDependencyError,
    get_dash_modules,
    has_dash,
    load_theme_css,
    logo_data_uri,
    qfep_logo_data_uri,
    require_gui_message,
    tool_logo_data_uri,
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
    EXPORT_FIG_MODAL_ID,
    EXPORT_FIG_OPEN_TYPE,
    HOME_NEW_BTN_ID,
    HOME_OPEN_BTN_ID,
    HOME_VIEW_ID,
    LOCKUP_HOME_BTN_ID,
    MEMBRANE_MODAL_ID,
    MEMBRANE_OPEN_TYPE,
    MENU_BROWSE_FOLDER_ID,
    MENU_EXPORT_FIG_ID,
    MENU_HOME_ID,
    MENU_MODE_ANALYZE_ID,
    MENU_MODE_SETUP_ID,
    MENU_NEW_PROJECT_ID,
    MENU_OPEN_PROJECT_ID,
    MENU_RELOAD_ID,
    MENU_SETTINGS_CLUSTERS_ID,
    MENU_SETTINGS_ENV_ID,
    METHOD_BACK_BTN_ID,
    METHOD_IDS,
    METHOD_SPECS,
    METHOD_VIEW_ID,
    QUICKPICK_TYPE,
    SETTINGS_CLOSE_BTN_ID,
    SETTINGS_CLUSTERS_SECTION_ID,
    SETTINGS_ENV_SECTION_ID,
    SETTINGS_MODAL_ID,
    SETTINGS_TITLE_ID,
    VIEW_HOME,
    VIEW_METHOD_SELECT,
    VIEW_WORKSPACE,
    WORKSPACE_VIEW_ID,
    build_export_fig_modal,
    build_home_view,
    build_membrane_prep_modal,
    build_menubar,
    build_method_select_view,
    build_settings_modal,
    export_dpi_options,
    export_figure_file,
    get_execution_environment,
    menu_method_id,
    method_card_id,
    method_logo_id,
    normalize_mode,
    remember_recent_project,
    settings_modal_style,
    workflow_to_method,
)
from .components.project_bar import (
    build_activity_dock,
    build_progress_banner,
    build_project_bar,
    detect_project_layout,
    workflow_pill_text,
)
from .hpc import HPCBackend, get_hpc_backend
from .jobs import JobRunner, JobStatus, format_eta
from .tabs import (
    TabSpec,
    build_cluster_tab,
    default_tab_registry,
    register_qabfe_callbacks,
    register_qligfep_callbacks,
    register_qresfep_callbacks,
)
from .tabs.cluster_tab import get_all_profiles, save_user_profile

# Small offline shell helpers: close dropdown menus after item click, sync data-theme
# onto <html> & #md3-root, toggle the tablet sticky-inspector rail, close modals on Esc,
# and snapshot live Plotly figures for Export Figure.
_MENU_CLOSE_SCRIPT = """
<script>
(function () {
  function syncThemeAttr() {
    var root = document.getElementById("md3-root");
    if (!root) { return; }
    var stored = null;
    try {
      var raw = window.localStorage ? window.localStorage.getItem("md3-theme-store") : null;
      if (raw) { stored = JSON.parse(raw); }
    } catch (e) {}
    var t = root.getAttribute("data-md3-theme") || "light";
    if ((stored === "light" || stored === "dark") && !root.dataset.md3SyncedInit) {
      root.dataset.md3SyncedInit = "1";
      if (t !== stored) {
        t = stored;
        root.setAttribute("data-md3-theme", t);
      }
    }
    if (root.getAttribute("data-theme") !== t) { root.setAttribute("data-theme", t); }
    if (document.documentElement.getAttribute("data-theme") !== t) {
      document.documentElement.setAttribute("data-theme", t);
    }
  }
  if (typeof MutationObserver !== "undefined") {
    var obs = new MutationObserver(syncThemeAttr);
    obs.observe(document.documentElement, {
      attributes: true,
      childList: true,
      subtree: true,
      attributeFilter: ["data-md3-theme"],
    });
  }
  syncThemeAttr();
  document.addEventListener("DOMContentLoaded", syncThemeAttr);

  document.addEventListener("click", function (ev) {
    var t = ev.target;
    if (!t || !t.closest) { return; }
    var toggle = t.closest('[data-md3-toggle="inspector"]');
    if (toggle) {
      var aside = toggle.closest(".md3-sticky-inspector");
      if (aside) { aside.classList.toggle("is-open"); }
      return;
    }
    var item = t.closest(".md3-menu-item");
    if (!item) { return; }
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
        if (btn) { btn.click(); }
      }
    }
  });

  window.__qfepGrabFigure = function (graphId) {
    var host = graphId ? document.getElementById(graphId) : null;
    var plot = host ? (host.classList.contains("js-plotly-plot") ? host : host.querySelector(".js-plotly-plot")) : null;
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
})();
</script>
"""


def build_arg_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser for ``qfep-gui`` (works without Dash installed)."""
    parser = argparse.ArgumentParser(
        prog="qfep-gui",
        description=(
            "Launch the Q-FEP GUI (MD³ Workbench for QligFEP, QresFEP, and Q-ABFE).\n"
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
        help="Optional project directory to preload (opens its workspace in Analysis Mode B)",
    )
    parser.add_argument(
        "--theme",
        choices=("light", "dark"),
        default="light",
        help="Initial MD³ theme (default: light)",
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
        <style>{css_text}</style>
    </head>
    <body>
        {{%app_entry%}}
        <footer>
            {{%config%}}
            {{%scripts%}}
            {{%renderer%}}
        </footer>
        {_MENU_CLOSE_SCRIPT}
    </body>
</html>"""


def _render_ramp_strip(html: Any) -> Any:
    return html.Div(
        id="md3-ramp-strip",
        className="md3-ramp-strip",
        children=[html.Div(className=f"md3-ramp-step-{i}") for i in range(1, 11)],
    )


def _dir_modal_style(is_open: bool, theme: str = "light") -> Dict[str, str]:
    backdrop = (
        "rgba(2, 6, 23, 0.72)"
        if str(theme or "light").strip().lower() == "dark"
        else "rgba(15, 23, 42, 0.45)"
    )
    return {
        "display": "flex" if is_open else "none",
        "position": "fixed",
        "top": "0",
        "left": "0",
        "right": "0",
        "bottom": "0",
        "zIndex": "1050",
        "backgroundColor": backdrop,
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


def _preload_project_dataset(project_info: Dict[str, Any], progress_cb: Any) -> Dict[str, Any]:
    """Warm caches and track step/ETA progress for the detected Q-FEP workflow."""
    resolved = str(project_info.get("resolved_root") or project_info.get("path") or "")
    wf = str(project_info.get("workflow") or "unknown")
    if not project_info.get("exists") or not resolved:
        progress_cb(1, 1, str(project_info.get("summary") or "Invalid workspace path"))
        return dict(project_info)

    if wf == "qligfep":
        from .services.qligfep_service import load_qligfep_project

        payload = load_qligfep_project(resolved, use_cache=True, progress_cb=progress_cb)
        out = dict(project_info)
        out["n_edges"] = len(payload.get("edges") or [])
        out["n_nodes"] = len(payload.get("nodes") or [])
        return out

    if wf == "qresfep":
        from .services.qresfep_service import load_qresfep_project

        payload = load_qresfep_project(resolved, use_cache=True, progress_cb=progress_cb)
        out = dict(project_info)
        out["n_mutations"] = len(payload.get("triage_rows") or [])
        return out

    if wf == "qabfe_batch":
        from .services.qabfe_service import load_qabfe_batch

        payload = load_qabfe_batch(resolved, cache=True, progress_cb=progress_cb)
        out = dict(project_info)
        out["n_targets"] = len(payload.get("targets") or [])
        return out

    if wf == "qabfe":
        from .services.qabfe_service import load_qabfe_run

        load_qabfe_run(resolved, cache=True, progress_cb=progress_cb)
        return dict(project_info)

    progress_cb(1, 1, str(project_info.get("summary") or "Directory scanned"))
    return dict(project_info)


def _render_signature(tab: str, mode: str, project_state: Optional[Dict[str, Any]]) -> str:
    """Identity of the rendered workspace panel (method | mode | project path | workflow)."""
    state = project_state or {}
    return "|".join([str(tab), str(mode), str(state.get("path") or ""), str(state.get("workflow") or "")])


def _workspace_tab_ids(registry: Dict[str, TabSpec]) -> List[str]:
    """Primary workspace methods = every registry entry except the Cluster Profiles tab."""
    ids = [tid for tid in registry if tid != "cluster"]
    return ids or list(registry)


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
    """Create and configure the Dash application shell with MD³ visual identity."""
    if theme not in ("light", "dark"):
        raise ValueError(f"Invalid theme {theme!r}; expected 'light' or 'dark'")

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
    initial_mode = "analyze" if project_dir is not None else "setup"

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
            theme=theme,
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

    app.layout = html.Div(
        id="md3-root",
        className="md3-app-shell",
        **{"data-md3-theme": theme, "data-theme": theme},
        children=[
            dcc.Store(id="md3-theme-store", data=theme, storage_type="local"),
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
            dcc.Store(id="md3-logs-open-store", data=False),
            dcc.Store(id="md3-settings-open-store", data={"open": False, "section": "clusters"}),
            dcc.Store(id="md3-project-store", data=project_info),
            dcc.Store(
                id="md3-dir-state-store",
                data={"current_path": initial_browse_path, "is_open": False},
            ),
            dcc.Store(id="md3-load-job-store", data=None),
            dcc.Interval(id="md3-progress-interval", interval=300, n_intervals=0, disabled=True),
            _render_ramp_strip(html),
            build_menubar(theme=theme, env=env),
            html.Main(
                id="md3-main",
                className="md3-canvas md3-main-content",
                children=[
                    build_progress_banner(is_active=False),
                    build_home_view(theme=theme, visible=(initial_view == VIEW_HOME)),
                    build_method_select_view(theme=theme, visible=(initial_view == VIEW_METHOD_SELECT)),
                    html.Div(
                        id=WORKSPACE_VIEW_ID,
                        className="md3-view md3-workspace-view",
                        style=workspace_style,
                        children=[
                            build_project_bar(
                                theme=theme,
                                project_path=initial_project,
                                mode=initial_mode,
                                hpc_tier=hpc_tier,
                                log_count=len(runner.get_logs()),
                                method=initial_tab,
                            ),
                            html.Div(
                                id="md3-tab-content",
                                className="md3-workspace-panel",
                                style={"marginTop": "18px"},
                                children=initial_tab_content,
                            ),
                        ],
                    ),
                ],
            ),
            html.Footer(
                className="md3-footer",
                children=[
                    html.Div(
                        className="md3-canvas md3-footer-inner",
                        children=[
                            html.Span(
                                "MD\u00b3 Group \u2014 Mechanistic Drug Design and Discovery \u00b7 "
                                "Department of Drug Design and Pharmacology, University of Copenhagen"
                            ),
                            html.Span(f"Q-FEP Workbench v{__version__} \u00b7 Offline-First Architecture"),
                        ],
                    )
                ],
            ),
            build_dir_browser_modal(
                current_path=initial_browse_path,
                is_open=False,
                theme=theme,
            ),
            build_settings_modal(
                theme=theme,
                cluster_panel=build_cluster_tab(theme=theme, user_path=user_clusters_path),
                env=env,
                hpc_tier=hpc_tier,
            ),
            build_export_fig_modal(),
            build_membrane_prep_modal(),
            build_activity_dock(
                logs=runner.get_logs(limit=200),
                jobs=[j.to_dict() for j in runner.list_jobs()],
                is_open=False,
            ),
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
    """Register core shell callbacks (theme, logos, navigation, dir browser, async load, logs, settings)."""

    @app.callback(
        [
            Output("md3-theme-store", "data"),
            Output("md3-root", "data-md3-theme"),
            Output("md3-brand-logo", "src"),
            Output("md3-theme-toggle-btn", "aria-label"),
        ],
        [Input("md3-theme-toggle-btn", "n_clicks")],
        [State("md3-theme-store", "data")],
    )
    def _toggle_theme(n_clicks: Optional[int], current_theme: Optional[str]) -> Tuple[str, str, str, str]:
        base_theme = current_theme or "light"
        if not n_clicks:
            variant = "dark" if base_theme == "dark" else "blue"
            btn_label = "Light Theme" if base_theme == "dark" else "Dark Theme"
            return base_theme, base_theme, logo_data_uri(variant), btn_label
        new_theme = "dark" if base_theme == "light" else "light"
        variant = "dark" if new_theme == "dark" else "blue"
        btn_label = "Light Theme" if new_theme == "dark" else "Dark Theme"
        return new_theme, new_theme, logo_data_uri(variant), btn_label

    @app.callback(
        Output("md3-qfep-logo", "src"),
        [Input("md3-theme-store", "data")],
    )
    def _sync_qfep_logo(theme_val: Optional[str]) -> str:
        tone = "dark" if (theme_val or "light") == "dark" else "light"
        return tool_logo_data_uri("qfep", "lockup", tone)

    workspace_tabs = _workspace_tab_ids(registry)
    method_specs = [spec for spec in METHOD_SPECS if spec["id"] in registry]
    method_ids = [spec["id"] for spec in method_specs]

    @app.callback(
        [Output("md3-home-logo", "src")]
        + [Output(method_logo_id(mid), "src") for mid in method_ids]
        + [Output("md3-context-logo", "src"), Output("md3-context-method", "children")],
        [Input("md3-theme-store", "data"), Input("md3-active-tab-store", "data")],
    )
    def _sync_secondary_logos(theme_val: Optional[str], active_tab: Optional[str]) -> List[Any]:
        tone = "dark" if (theme_val or "light") == "dark" else "light"
        tab = active_tab if active_tab in METHOD_IDS else "qligfep"
        label = registry[active_tab].label if active_tab in registry else "QligFEP"
        return (
            [tool_logo_data_uri("qfep", "lockup", tone)]
            + [tool_logo_data_uri(mid, "mark", tone) for mid in method_ids]
            + [tool_logo_data_uri(tab, "mark", tone), label]
        )

    card_ids = [method_card_id(mid) for mid in method_ids]
    menu_method_ids = [menu_method_id(mid) for mid in method_ids]

    @app.callback(
        Output("md3-mode-switch", "value"),
        [Input(MENU_MODE_SETUP_ID, "n_clicks"), Input(MENU_MODE_ANALYZE_ID, "n_clicks")]
        + [Input(cid, "n_clicks") for cid in card_ids]
        + [Input("md3-project-store", "data")],
        [State("md3-mode-switch", "value")],
    )
    def _set_mode_switch(*args: Any) -> Any:
        project_state = args[-2] or {}
        trig = _triggered_ids(callback_context)
        if not trig:
            return no_update
        if MENU_MODE_SETUP_ID in trig or any(cid in trig for cid in card_ids):
            return "setup"
        if MENU_MODE_ANALYZE_ID in trig:
            return "analyze"
        if "md3-project-store" in trig and workflow_to_method(project_state.get("workflow")):
            return "analyze"
        return no_update

    nav_inputs = (
        [
            Input(LOCKUP_HOME_BTN_ID, "n_clicks"),
            Input(MENU_HOME_ID, "n_clicks"),
            Input(METHOD_BACK_BTN_ID, "n_clicks"),
            Input(HOME_NEW_BTN_ID, "n_clicks"),
            Input(MENU_NEW_PROJECT_ID, "n_clicks"),
        ]
        + [Input(cid, "n_clicks") for cid in card_ids]
        + [Input(mid, "n_clicks") for mid in menu_method_ids]
        + [Input("md3-mode-switch", "value"), Input("md3-project-store", "data")]
    )

    @app.callback(
        [
            Output("md3-view-store", "data"),
            Output(HOME_VIEW_ID, "style"),
            Output(METHOD_VIEW_ID, "style"),
            Output(WORKSPACE_VIEW_ID, "style"),
            Output("md3-active-tab-store", "data"),
            Output("md3-mode-store", "data"),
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
            return (no_update,) * 6

        view = cur_view
        tab = cur_tab
        if any(t in trig for t in (LOCKUP_HOME_BTN_ID, MENU_HOME_ID, METHOD_BACK_BTN_ID)):
            view = VIEW_HOME
        elif any(t in trig for t in (HOME_NEW_BTN_ID, MENU_NEW_PROJECT_ID)):
            view = VIEW_METHOD_SELECT
        else:
            picked = None
            for mid, cid, menu_id in zip(method_ids, card_ids, menu_method_ids):
                if cid in trig or menu_id in trig:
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
            elif "md3-mode-switch" in trig and cur_view != VIEW_WORKSPACE:
                view = VIEW_WORKSPACE

        home_s, method_s, ws_s = _view_styles(view)
        return view, home_s, method_s, ws_s, tab, mode_val

    @app.callback(
        [Output("md3-tab-content", "children"), Output("md3-render-sig-store", "data")],
        [
            Input("md3-active-tab-store", "data"),
            Input("md3-mode-store", "data"),
            Input("md3-project-store", "data"),
            Input("md3-view-store", "data"),
        ],
        [State("md3-theme-store", "data"), State("md3-render-sig-store", "data")],
    )
    def _render_workspace(
        active_tab: Optional[str],
        mode_val: Optional[str],
        project_state: Optional[Dict[str, Any]],
        view: Optional[str],
        theme_val: Optional[str],
        last_sig: Optional[str],
    ) -> Tuple[Any, Any]:
        if (view or VIEW_HOME) != VIEW_WORKSPACE:
            return no_update, no_update
        tab = active_tab if active_tab in registry else workspace_tabs[0]
        mode = normalize_mode(mode_val)
        cur_theme = theme_val or "light"
        state = project_state or {}
        sig = _render_signature(tab, mode, state)
        if sig == last_sig:
            return no_update, no_update
        content = registry[tab].builder(
            theme=cur_theme,
            project_state=state,
            mode=mode,
            user_path=user_clusters_path,
        )
        return content, sig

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
            Input("md3-browse-project-btn", "n_clicks"),
            Input(DIR_CLOSE_BTN_ID, "n_clicks"),
            Input(DIR_SELECT_BTN_ID, "n_clicks"),
            Input(DIR_UP_BTN_ID, "n_clicks"),
            Input(DIR_FILTER_INPUT_ID, "value"),
            Input({"type": DIR_BOOKMARK_TYPE, "index": ALL}, "n_clicks"),
            Input({"type": DIR_CRUMB_TYPE, "index": ALL}, "n_clicks"),
            Input({"type": DIR_ITEM_TYPE, "index": ALL}, "n_clicks"),
            Input(HOME_OPEN_BTN_ID, "n_clicks"),
            Input(MENU_OPEN_PROJECT_ID, "n_clicks"),
            Input(MENU_BROWSE_FOLDER_ID, "n_clicks"),
        ],
        [
            State("md3-dir-state-store", "data"),
            State("md3-project-input", "value"),
            State("md3-theme-store", "data"),
        ],
    )
    def _manage_dir_browser(
        browse_clicks: Optional[int],
        close_clicks: Optional[int],
        select_clicks: Optional[int],
        up_clicks: Optional[int],
        filter_text: Optional[str],
        _bookmark_clicks: Any,
        _crumb_clicks: Any,
        _item_clicks: Any,
        _home_open_clicks: Optional[int] = None,
        _menu_open_clicks: Optional[int] = None,
        _menu_browse_clicks: Optional[int] = None,
        dir_state: Optional[Dict[str, Any]] = None,
        project_input_val: Optional[str] = None,
        theme_val: Optional[str] = None,
    ) -> Tuple[Any, ...]:
        cur_theme = theme_val or "light"
        state = dict(dir_state or {})
        cur_path = str(state.get("current_path") or "")
        is_open = bool(state.get("is_open", False))

        triggered = getattr(callback_context, "triggered", None) or []
        if not triggered:
            return (_dir_modal_style(False, cur_theme), state) + (no_update,) * 5

        prop_id = str(triggered[0].get("prop_id") or "")
        trig_val = triggered[0].get("value")
        comp_id = prop_id.rsplit(".", 1)[0]

        if comp_id in (DIR_CLOSE_BTN_ID, DIR_SELECT_BTN_ID):
            if not trig_val:
                return (no_update,) * 7
            new_state = {"current_path": cur_path, "is_open": False}
            return (_dir_modal_style(False, cur_theme), new_state) + (no_update,) * 5

        if comp_id in (
            "md3-browse-project-btn",
            HOME_OPEN_BTN_ID,
            MENU_OPEN_PROJECT_ID,
            MENU_BROWSE_FOLDER_ID,
        ):
            if not trig_val:
                return (no_update,) * 7
            target = str(project_input_val or cur_path or "").strip() or None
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
                theme=cur_theme,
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
            _dir_modal_style(is_open, cur_theme),
            {"current_path": resolved_path, "is_open": is_open},
            resolved_path,
            parent_path is None,
            render_dir_breadcrumbs(listing.get("breadcrumbs", []), theme=cur_theme),
            render_dir_bookmarks(bookmarks, theme=cur_theme),
            render_dir_entries(
                listing.get("entries", []),
                error=str(listing.get("error") or ""),
                theme=cur_theme,
            ),
        )

    @app.callback(
        [Output("md3-project-input", "value"), Output("md3-load-job-store", "data")],
        [
            Input("md3-load-project-btn", "n_clicks"),
            Input(DIR_SELECT_BTN_ID, "n_clicks"),
            Input(MENU_RELOAD_ID, "n_clicks"),
            Input({"type": QUICKPICK_TYPE, "index": ALL}, "n_clicks"),
        ],
        [State("md3-project-input", "value"), State("md3-dir-state-store", "data")],
    )
    def _start_project_load(
        load_clicks: Optional[int],
        select_clicks: Optional[int],
        reload_clicks: Optional[int] = None,
        quick_clicks: Any = None,
        project_input: Optional[str] = None,
        dir_state: Optional[Dict[str, Any]] = None,
    ) -> Tuple[Any, Any]:
        triggered = getattr(callback_context, "triggered", None) or []
        if not triggered:
            return no_update, no_update
        prop_id = str(triggered[0].get("prop_id") or "")
        trig_val = triggered[0].get("value")
        comp_id = prop_id.rsplit(".", 1)[0]

        if comp_id.startswith("{"):
            if not trig_val:
                return no_update, no_update
            try:
                target_path = str(json.loads(comp_id).get("index") or "").strip()
            except (TypeError, ValueError):
                return no_update, no_update
        elif comp_id == DIR_SELECT_BTN_ID:
            if not select_clicks:
                return no_update, no_update
            target_path = str((dir_state or {}).get("current_path") or project_input or "").strip()
        elif comp_id in ("md3-load-project-btn", MENU_RELOAD_ID):
            if not (load_clicks or reload_clicks):
                return no_update, no_update
            target_path = str(project_input or "").strip()
        else:
            return no_update, no_update

        info = detect_project_layout(target_path)
        wf_label = workflow_pill_text(info)
        job_id_holder = []  # type: List[str]
        ready_event = threading.Event()

        def _run_load() -> Dict[str, Any]:
            ready_event.wait(timeout=2.0)
            jid = job_id_holder[0] if job_id_holder else ""

            def _progress_cb(done: int, total: int, label: str) -> None:
                if jid:
                    runner.update_progress(jid, done, total, label)

            return _preload_project_dataset(info, _progress_cb)

        job_id = runner.submit_callable(
            f"Load {wf_label}",
            _run_load,
            metadata={"path": target_path, "workflow": info.get("workflow")},
        )
        job_id_holder.append(job_id)
        ready_event.set()
        return target_path, {"job_id": job_id, "info": info, "ts": time.time()}

    @app.callback(
        [
            Output("md3-progress-interval", "disabled"),
            Output("md3-progress-banner", "style"),
            Output("md3-progress-label", "children"),
            Output("md3-progress-stats", "children"),
            Output("md3-progress-fill", "style"),
            Output("md3-project-store", "data"),
            Output("md3-workflow-pill", "children"),
            Output("md3-project-summary", "children"),
            Output("md3-activity-pill", "children"),
            Output("md3-activity-summary", "children"),
        ],
        [Input("md3-load-job-store", "data"), Input("md3-progress-interval", "n_intervals")],
        [State("md3-project-store", "data")],
    )
    def _poll_project_load(
        load_job: Optional[Dict[str, Any]],
        _n_intervals: Optional[int],
        _cur_project: Optional[Dict[str, Any]],
    ) -> Tuple[Any, ...]:
        idle = (True, {"display": "none"}) + (no_update,) * 8
        if not load_job or not load_job.get("job_id"):
            return idle

        job_id = str(load_job["job_id"])
        fallback_info = dict(load_job.get("info") or {})
        rec = runner.get_job(job_id)
        if rec is None:
            return idle

        pct = max(0, min(100, int(round(rec.progress_pct))))
        eta_txt = format_eta(rec.eta_s)
        elapsed_txt = "{0:.1f}s".format(rec.elapsed_s)

        if rec.status in (JobStatus.PENDING, JobStatus.RUNNING):
            pill = workflow_pill_text(fallback_info)
            step = rec.step_label or f"Loading {pill} workspace\u2026"
            stats = f"{pct}% \u00b7 Elapsed {elapsed_txt} \u00b7 ETA {eta_txt}"
            return (
                False,
                {"display": "block"},
                step,
                stats,
                {"width": f"{max(6, pct)}%"},
                no_update,
                pill,
                f"Loading {pill} in background\u2026",
                "Running: 1",
                step,
            )

        if rec.status == JobStatus.COMPLETED:
            final_info = dict(rec.result) if isinstance(rec.result, dict) else fallback_info
            pill = workflow_pill_text(final_info)
            summary_txt = str(final_info.get("summary") or "Workspace loaded")
            folder_name = Path(str(final_info.get("path") or "")).name or str(final_info.get("path") or "")
            if final_info.get("exists"):
                remember_recent_project(str(final_info.get("path") or ""))
            return (
                True,
                {"display": "none"},
                f"Loaded {pill}",
                f"100% \u00b7 Elapsed {elapsed_txt} \u00b7 Done",
                {"width": "100%"},
                final_info,
                pill,
                summary_txt,
                "Idle",
                f"Loaded {pill} ({folder_name}) in {elapsed_txt}",
            )

        err_msg = rec.error or "Failed to load workspace"
        return (
            True,
            {"display": "none"},
            "Workspace load failed",
            err_msg,
            {"width": "0%"},
            no_update,
            no_update,
            f"Load error: {err_msg}",
            "Error",
            f"Load failed: {err_msg}",
        )

    @app.callback(
        [
            Output("md3-logs-open-store", "data"),
            Output("md3-job-log-drawer", "style"),
            Output("md3-job-log-pre", "children"),
            Output("md3-job-status-summary", "children"),
            Output("md3-toggle-logs-btn", "children"),
        ],
        [Input("md3-toggle-logs-btn", "n_clicks"), Input("md3-project-store", "data")],
        [State("md3-logs-open-store", "data")],
    )
    def _toggle_logs(
        n_clicks: Optional[int],
        _project_state: Optional[Dict[str, Any]],
        is_open: Optional[bool],
    ) -> Tuple[bool, Dict[str, str], str, str, str]:
        triggered = getattr(callback_context, "triggered", None) or []
        trig_id = triggered[0].get("prop_id", "").split(".", 1)[0] if triggered else ""
        open_state = bool(is_open)
        if trig_id == "md3-toggle-logs-btn" and n_clicks:
            open_state = not open_state
        logs = runner.get_logs(limit=200)
        jobs = runner.list_jobs()
        style = {"display": "block"} if open_state else {"display": "none"}
        pre_text = "\n".join(logs) if logs else "[Q-FEP GUI] Waiting for job output..."
        summary = (
            f"Active/Recent Jobs: {len(jobs)}" if jobs else "No background jobs submitted in this session."
        )
        return open_state, style, pre_text, summary, f"Job Logs ({len(logs)})"

    @app.callback(
        [
            Output("md3-settings-open-store", "data"),
            Output(SETTINGS_MODAL_ID, "style"),
            Output(SETTINGS_TITLE_ID, "children"),
            Output(SETTINGS_CLUSTERS_SECTION_ID, "style"),
            Output(SETTINGS_ENV_SECTION_ID, "style"),
        ],
        [
            Input(MENU_SETTINGS_CLUSTERS_ID, "n_clicks"),
            Input(MENU_SETTINGS_ENV_ID, "n_clicks"),
            Input(SETTINGS_CLOSE_BTN_ID, "n_clicks"),
        ],
        [State("md3-settings-open-store", "data")],
    )
    def _toggle_settings(
        _clusters_clicks: Optional[int],
        _env_clicks: Optional[int],
        _close_clicks: Optional[int],
        settings_state: Optional[Dict[str, Any]],
    ) -> Tuple[Any, ...]:
        trig = _triggered_ids(callback_context)
        state = dict(settings_state or {"open": False, "section": "clusters"})
        if MENU_SETTINGS_CLUSTERS_ID in trig:
            state = {"open": True, "section": "clusters"}
        elif MENU_SETTINGS_ENV_ID in trig:
            state = {"open": True, "section": "env"}
        elif SETTINGS_CLOSE_BTN_ID in trig:
            state = {"open": False, "section": state.get("section", "clusters")}
        else:
            state["open"] = False
        section = state.get("section", "clusters")
        title = "Execution Environment Info" if section == "env" else "Cluster Profiles & Scheduler"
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

    _EXPORT_TARGETS = {
        "qligfep": [
            {"label": "Perturbation Correlation (ddG)", "value": "qlig-corr-ddg-plot"},
            {"label": "Estimated Absolute dG", "value": "qlig-corr-dg-plot"},
            {"label": "Window Free-Energy Profiles", "value": "qlig-drawer-profile-graph"},
            {"label": "Replicate Convergence Strip", "value": "qlig-drawer-rep-graph"},
            {"label": "NEQ Work Distributions", "value": "qlig-drawer-work-graph"},
            {"label": "Window Overlap Matrix", "value": "qlig-drawer-overlap-graph"},
        ],
        "qresfep": [
            {"label": "Mutation Heatmap Strip", "value": "qresfep-heatmap-strip-graph"},
            {"label": "Stage Convergence (dG vs lambda)", "value": "qresfep-stage-conv-graph"},
            {"label": "Mutation ddG Bar Chart", "value": "qresfep-ddg-bar-graph"},
            {"label": "Experimental Correlation", "value": "qresfep-exp-scatter-graph"},
        ],
        "qabfe": [
            {"label": "Cycle Waterfall", "value": "md3-qabfe-waterfall-graph"},
            {"label": "MBAR Overlap Matrix", "value": "md3-qabfe-overlap-graph"},
            {"label": "Replicate Convergence", "value": "md3-qabfe-convergence-graph"},
            {"label": "Boresch Restraint Trace", "value": "md3-qabfe-boresch-graph"},
            {"label": "Batch Correlation", "value": "md3-qabfe-batch-corr-graph"},
        ],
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
            Input(MENU_EXPORT_FIG_ID, "n_clicks"),
            Input("md3-export-fig-cancel", "n_clicks"),
        ],
        [
            State("md3-export-fig-store", "data"),
            State("md3-active-tab-store", "data"),
        ],
    )
    def _toggle_export_modal(
        open_btn_clicks: Optional[List[Any]],
        menu_clicks: Optional[int],
        cancel_clicks: Optional[int],
        export_state: Optional[Dict[str, Any]],
        active_tab: Optional[str],
    ) -> Tuple[Any, ...]:
        trig = _triggered_ids(callback_context)
        state = dict(export_state or {"open": False, "target": None})
        tab = active_tab if active_tab in _EXPORT_TARGETS else "qligfep"
        opts = list(_EXPORT_TARGETS[tab])
        if "md3-export-fig-cancel" in trig:
            state["open"] = False
            return state, settings_modal_style(False), opts, state.get("target") or (opts[0]["value"] if opts else None)
        opened_target = None
        for tid in trig:
            if tid == MENU_EXPORT_FIG_ID and menu_clicks:
                opened_target = opts[0]["value"] if opts else None
                break
            if tid.startswith("{"):
                try:
                    parsed = json.loads(tid)
                    if parsed.get("type") == EXPORT_FIG_OPEN_TYPE and any(bool(c) for c in (open_btn_clicks or [])):
                        opened_target = parsed.get("index")
                        if opened_target and all(o["value"] != opened_target for o in opts):
                            opts.insert(0, {"label": str(opened_target), "value": str(opened_target)})
                        break
                except Exception:
                    pass
        if opened_target is not None:
            state = {"open": True, "target": opened_target}
            return state, settings_modal_style(True), opts, opened_target
        state["open"] = False
        return state, settings_modal_style(False), opts, state.get("target") or (opts[0]["value"] if opts else None)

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
            if not snapshot or not isinstance(snapshot, dict) or not snapshot.get("data"):
                return (
                    prefs,
                    "No rendered plot data captured yet for that figure (open Analysis view first).",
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
