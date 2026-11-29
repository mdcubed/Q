"""Main Dash entrypoint and MD³-themed shell for Q-FEP GUI (``qfep-gui``)."""

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

from QligFEP import __version__

from . import (
    GuiDependencyError,
    get_dash_modules,
    has_dash,
    load_theme_css,
    logo_data_uri,
    require_gui_message,
)
from .components.project_bar import build_job_log_drawer, build_project_bar, detect_project_layout
from .hpc import HPCBackend, get_hpc_backend
from .jobs import JobRunner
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
    return html.Header(
        id="md3-navbar",
        className="md3-navbar",
        children=[
            html.Div(
                className="md3-brand-block",
                children=[
                    html.H1("Q-FEP", className="md3-product-title"),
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
    Input = dash_mods["Input"]
    Output = dash_mods["Output"]
    State = dash_mods["State"]
    callback_context = dash_mods["callback_context"]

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
        favicon_uri=logo_data_uri("solid"),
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

    app.layout = html.Div(
        id="md3-root",
        className="md3-app-shell",
        **{"data-md3-theme": theme},
        children=[
            dcc.Store(id="md3-theme-store", data=theme),
            dcc.Store(id="md3-active-tab-store", data=initial_tab),
            dcc.Store(id="md3-logs-open-store", data=False),
            dcc.Store(id="md3-project-store", data=project_info),
            _render_ramp_strip(html),
            _render_navbar(html, theme),
            build_project_bar(
                theme=theme,
                project_path=initial_project,
                mode="analyze",
                hpc_tier=backend.tier,
                log_count=len(runner.get_logs()),
            ),
            build_job_log_drawer(
                logs=runner.get_logs(limit=200),
                jobs=[j.to_dict() for j in runner.list_jobs()],
                is_open=False,
            ),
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
        ],
    )

    _register_shell_callbacks(
        app=app,
        Input=Input,
        Output=Output,
        State=State,
        callback_context=callback_context,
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
    Input: Any,
    Output: Any,
    State: Any,
    callback_context: Any,
    registry: Dict[str, TabSpec],
    runner: JobRunner,
    user_clusters_path: Optional[Union[Path, str]],
) -> None:
    """Register core shell callbacks (theme toggle, tab switching, project load, logs, cluster save)."""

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

    tab_ids = list(registry.keys())
    tab_inputs = [Input(f"md3-tab-btn-{tid}", "n_clicks") for tid in tab_ids]
    tab_btn_outputs = [Output(f"md3-tab-btn-{tid}", "className") for tid in tab_ids]

    @app.callback(
        [Output("md3-active-tab-store", "data"), Output("md3-tab-content", "children")] + tab_btn_outputs,
        tab_inputs,
        [
            State("md3-active-tab-store", "data"),
            State("md3-theme-store", "data"),
            State("md3-project-store", "data"),
        ],
    )
    def _switch_tab(*args: Any) -> List[Any]:
        n_tabs = len(tab_ids)
        active_tab = args[n_tabs] or tab_ids[0]
        theme = args[n_tabs + 1] or "light"
        project_state = args[n_tabs + 2] or {}

        triggered = getattr(callback_context, "triggered", None) or []
        if triggered:
            prop_id = triggered[0].get("prop_id", "")
            prefix = "md3-tab-btn-"
            if prop_id.startswith(prefix):
                candidate = prop_id.split(".", 1)[0][len(prefix) :]
                if candidate in registry:
                    active_tab = candidate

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
        [Output("md3-project-store", "data"), Output("md3-project-summary", "children")],
        [Input("md3-load-project-btn", "n_clicks")],
        [State("md3-project-input", "value")],
    )
    def _load_project(n_clicks: Optional[int], project_input: Optional[str]) -> Tuple[Dict[str, Any], str]:
        info = detect_project_layout(project_input)
        return info, str(info["summary"])

    @app.callback(
        [
            Output("md3-logs-open-store", "data"),
            Output("md3-job-log-drawer", "style"),
            Output("md3-job-log-pre", "children"),
            Output("md3-job-status-summary", "children"),
            Output("md3-toggle-logs-btn", "children"),
        ],
        [Input("md3-toggle-logs-btn", "n_clicks")],
        [State("md3-logs-open-store", "data")],
    )
    def _toggle_logs(
        n_clicks: Optional[int],
        is_open: Optional[bool],
    ) -> Tuple[bool, Dict[str, str], str, str, str]:
        open_state = bool(is_open)
        if n_clicks:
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
    ) -> Tuple[str, str, str, str, str, str, str]:
        triggered = getattr(callback_context, "triggered", None) or []
        trigger_id = triggered[0].get("prop_id", "").split(".", 1)[0] if triggered else ""

        profiles = get_all_profiles(user_path=user_clusters_path)
        if trigger_id == "md3-cluster-save-btn" and save_clicks:
            target_name = (save_name or selected_name or "").strip()
            base_profile = dict(profiles.get(selected_name or "", {}))
            base_profile.pop("_source", None)
            base_profile.update(
                {
                    "NODES": str(nodes or "1"),
                    "NTASKS": str(ntasks or "1"),
                    "ACCOUNT": str(account or ""),
                    "TIME": str(time_val or ""),
                    "MODULES": str(modules or ""),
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
                f"Saved profile '{target_name}' to {saved_path}.",
            )

        prof_name = selected_name or next(iter(profiles), "LOCAL")
        prof = profiles.get(prof_name, {})
        return (
            prof_name,
            str(prof.get("NODES", "1")),
            str(prof.get("NTASKS", "1")),
            str(prof.get("ACCOUNT", "")),
            str(prof.get("TIME", "")),
            str(prof.get("MODULES", "")),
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
