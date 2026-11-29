"""Main Dash entrypoint and MD³-themed shell for Q-FEP GUI (``qfep-gui``)."""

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
from .components.project_bar import (
    build_activity_dock,
    build_progress_banner,
    build_project_bar,
    detect_project_layout,
    workflow_pill_text,
)
from .hpc import HPCBackend, get_hpc_backend
from .jobs import JobStatus, JobRunner, format_eta
from .tabs import (
    TabSpec,
    default_tab_registry,
    register_qabfe_callbacks,
    register_qligfep_callbacks,
    register_qresfep_callbacks,
)
from .tabs.cluster_tab import get_all_profiles, save_user_profile


def build_arg_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser for ``qfep-gui`` (works without Dash installed)."""
    parser = argparse.ArgumentParser(
        prog="qfep-gui",
        description=(
            "Launch the Q-FEP GUI (MD³ Workbench for QligFEP, QresFEP, and QABFE).\n"
            'Requires optional [gui] extras: pip install -e ".[gui]"'
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--host", default="127.0.0.1", help="Host interface to bind (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8050, help="Port to listen on (default: 8050)")
    parser.add_argument("--debug", action="store_true", help="Enable Dash debug reloader")
    parser.add_argument("--project", default=None, help="Optional project directory to preload")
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
    </body>
</html>"""


def _render_ramp_strip(html: Any) -> Any:
    return html.Div(
        id="md3-ramp-strip",
        className="md3-ramp-strip",
        children=[html.Div(className=f"md3-ramp-step-{i}") for i in range(1, 11)],
    )


def _render_navbar(html: Any, theme: str) -> Any:
    mark_variant = "dark" if theme == "dark" else "blue"
    lockup_variant = "lockup-dark" if theme == "dark" else "lockup-light"
    return html.Header(
        id="md3-navbar",
        className="md3-navbar",
        children=[
            html.Div(
                className="md3-brand-block",
                children=[
                    html.Img(
                        id="md3-qfep-logo",
                        src=qfep_logo_data_uri(lockup_variant),
                        alt="Q-FEP \u2014 Free Energy Perturbation Suite",
                        className="md3-qfep-lockup",
                    ),
                    html.Div(
                        className="md3-brand-meta",
                        children=[
                            html.Div(
                                className="md3-provenance-badge",
                                children=[
                                    html.Span("Q6 \u00b7 QligFEP \u00b7 QresFEP \u00b7 QABFE \u2014 "),
                                    html.Strong("qusers/Q"),
                                    html.Span(" | MD\u00b3 Group"),
                                ],
                            ),
                        ],
                    ),
                ],
            ),
            html.Div(
                className="md3-navbar-right",
                children=[
                    html.Div(
                        className="md3-logo-slot",
                        children=[
                            html.Img(
                                id="md3-brand-logo",
                                src=logo_data_uri(mark_variant),
                                alt="MD\u00b3 Group",
                                className="md3-logo-mark",
                            )
                        ],
                    )
                ],
            ),
        ],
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


def _render_tab_bar(html: Any, registry: Dict[str, TabSpec], active_tab: str) -> Any:
    buttons = []
    for tab_id, spec in registry.items():
        cls = "md3-tab-btn is-active" if tab_id == active_tab else "md3-tab-btn"
        buttons.append(
            html.Button(
                spec.label,
                id=f"md3-tab-btn-{tab_id}",
                n_clicks=0,
                className=cls,
                title=spec.description,
            )
        )
    return html.Nav(id="md3-tab-bar", className="md3-tab-bar", children=buttons)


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

    initial_project = str(project_dir) if project_dir is not None else ""
    project_info = detect_project_layout(initial_project)
    detected_wf = project_info.get("workflow")
    if detected_wf == "qabfe_batch":
        detected_wf = "qabfe"
    initial_tab = detected_wf if detected_wf in registry else next(iter(registry))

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

    initial_tab_content = registry[initial_tab].builder(
        theme=theme,
        project_state=project_info,
        user_path=user_clusters_path,
    )
    dir_init = list_directory_entries(initial_project or None)
    initial_browse_path = str(dir_init.get("current_path") or initial_project)

    app.layout = html.Div(
        id="md3-root",
        className="md3-app-shell",
        **{"data-md3-theme": theme},
        children=[
            dcc.Store(id="md3-theme-store", data=theme),
            dcc.Store(id="md3-active-tab-store", data=initial_tab),
            dcc.Store(id="md3-logs-open-store", data=False),
            dcc.Store(id="md3-project-store", data=project_info),
            dcc.Store(
                id="md3-dir-state-store",
                data={"current_path": initial_browse_path, "is_open": False},
            ),
            dcc.Store(id="md3-load-job-store", data=None),
            dcc.Interval(id="md3-progress-interval", interval=300, n_intervals=0, disabled=True),
            _render_ramp_strip(html),
            _render_navbar(html, theme),
            build_project_bar(
                theme=theme,
                project_path=initial_project,
                mode="analyze",
                hpc_tier=backend.tier,
                log_count=len(runner.get_logs()),
            ),
            build_progress_banner(is_active=False),
            _render_tab_bar(html, registry, initial_tab),
            html.Main(
                id="md3-tab-content",
                className="md3-main-content",
                children=initial_tab_content,
            ),
            html.Footer(
                className="md3-footer",
                children=[
                    html.Span(
                        "MD\u00b3 Group \u2014 Mechanistic Drug Design and Discovery \u00b7 "
                        "Department of Drug Design and Pharmacology, University of Copenhagen"
                    ),
                    html.Span(f"Q-FEP Workbench v{__version__} \u00b7 Offline-First Architecture"),
                ],
            ),
            build_dir_browser_modal(
                current_path=initial_browse_path,
                is_open=False,
                theme=theme,
            ),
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
    register_qresfep_callbacks(app, user_clusters_path=user_clusters_path)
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
    """Register core shell callbacks (theme, Q-FEP lockup, tabs, dir browser, async load, logs, clusters)."""

    @app.callback(
        [
            Output("md3-theme-store", "data"),
            Output("md3-root", "data-md3-theme"),
            Output("md3-brand-logo", "src"),
            Output("md3-theme-toggle-btn", "children"),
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
        variant = "lockup-dark" if (theme_val or "light") == "dark" else "lockup-light"
        return qfep_logo_data_uri(variant)

    tab_ids = list(registry.keys())
    tab_inputs = [Input(f"md3-tab-btn-{tid}", "n_clicks") for tid in tab_ids] + [
        Input("md3-project-store", "data")
    ]
    tab_btn_outputs = [Output(f"md3-tab-btn-{tid}", "className") for tid in tab_ids]

    @app.callback(
        [Output("md3-active-tab-store", "data"), Output("md3-tab-content", "children")] + tab_btn_outputs,
        tab_inputs,
        [
            State("md3-active-tab-store", "data"),
            State("md3-theme-store", "data"),
        ],
    )
    def _switch_tab(*args: Any) -> List[Any]:
        n_tabs = len(tab_ids)
        project_state = args[n_tabs] or {}
        active_tab = args[n_tabs + 1] or tab_ids[0]
        theme = args[n_tabs + 2] or "light"

        triggered = getattr(callback_context, "triggered", None) or []
        if triggered:
            prop_id = triggered[0].get("prop_id", "")
            prefix = "md3-tab-btn-"
            if prop_id.startswith(prefix):
                candidate = prop_id.split(".", 1)[0][len(prefix) :]
                if candidate in registry:
                    active_tab = candidate
            elif prop_id.startswith("md3-project-store"):
                wf = str((project_state or {}).get("workflow") or "")
                mapped = "qabfe" if wf == "qabfe_batch" else wf
                if mapped in registry:
                    active_tab = mapped

        content = registry[active_tab].builder(
            theme=theme,
            project_state=project_state,
            user_path=user_clusters_path,
        )
        classes = [
            "md3-tab-btn is-active" if tid == active_tab else "md3-tab-btn"
            for tid in tab_ids
        ]
        return [active_tab, content] + classes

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
        dir_state: Optional[Dict[str, Any]],
        project_input_val: Optional[str],
        theme_val: Optional[str],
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

        if comp_id == "md3-browse-project-btn":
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
        [Input("md3-load-project-btn", "n_clicks"), Input(DIR_SELECT_BTN_ID, "n_clicks")],
        [State("md3-project-input", "value"), State("md3-dir-state-store", "data")],
    )
    def _start_project_load(
        load_clicks: Optional[int],
        select_clicks: Optional[int],
        project_input: Optional[str],
        dir_state: Optional[Dict[str, Any]],
    ) -> Tuple[Any, Any]:
        triggered = getattr(callback_context, "triggered", None) or []
        if not triggered or not (load_clicks or select_clicks):
            return no_update, no_update

        prop_id = str(triggered[0].get("prop_id") or "")
        if prop_id.startswith(DIR_SELECT_BTN_ID):
            target_path = str((dir_state or {}).get("current_path") or project_input or "").strip()
        else:
            target_path = str(project_input or "").strip()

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
        if not load_job or not load_job.get("job_id"):
            return (
                True,
                {"display": "none"},
                no_update,
                no_update,
                no_update,
                no_update,
                no_update,
                no_update,
                no_update,
                no_update,
            )

        job_id = str(load_job["job_id"])
        fallback_info = dict(load_job.get("info") or {})
        rec = runner.get_job(job_id)
        if rec is None:
            return (
                True,
                {"display": "none"},
                no_update,
                no_update,
                no_update,
                no_update,
                no_update,
                no_update,
                no_update,
                no_update,
            )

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
            f"Active/Recent Jobs: {len(jobs)}"
            if jobs
            else "No background jobs submitted in this session."
        )
        return open_state, style, pre_text, summary, f"Job Logs ({len(logs)})"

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
