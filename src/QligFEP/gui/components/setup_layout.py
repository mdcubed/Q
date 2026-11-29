"""Shared method-agnostic Setup layout builders for Q-FEP GUI v3 (§3.6).

All three methods (QligFEP, QresFEP, Q-ABFE) share these collapsible stepper,
folded settings group, 160 px structure-viewer placeholder, and sticky Review & Write
builders so Setup looks identical across methods while preserving exact CLI/bundle
outputs. Maintains full Python 3.6.15 / Dash 1.14.0 compatibility.
"""

from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

from .. import get_dash_modules
from .hints import with_hint
from .home_views import get_execution_environment, manual_submit_commands
from .icons import ICON_COLOR_HEADING, ICON_COLOR_MUTED, icon_button, render_icon


STEP_CIRCLES = {
    1: "\u2460",
    2: "\u2461",
    3: "\u2462",
    4: "\u2463",
    5: "\u2464",
}


def build_viewer_placeholder(
    message: str = "Load a protein to preview the sphere",
    *,
    comp_id: Optional[str] = None,
) -> Any:
    """Return a clean 160 px placeholder box shown until a 3D structure is loaded."""
    html = get_dash_modules()["html"]
    kwargs = {"id": comp_id} if comp_id else {}
    return html.Div(
        className="md3-viewer-placeholder",
        children=[
            html.Span(render_icon("layers", size=18, color=ICON_COLOR_MUTED)),
            html.Span(str(message), className="md3-caption"),
        ],
        **kwargs,
    )


def build_setup_step(
    step_id: str,
    step_num: int,
    title: str,
    summary: str,
    children: Sequence[Any],
    *,
    open_: bool = False,
    completed: bool = False,
    summary_id: Optional[str] = None,
    hint_key: Optional[str] = None,
) -> Any:
    """Render a collapsible vertical stepper section (§3.6).

    Untouched steps omit the right-hand summary; step description lives in the
    title hover hint (``hint_key``).
    """
    html = get_dash_modules()["html"]
    badge_char = "\u2713" if completed else STEP_CIRCLES.get(int(step_num), str(step_num))
    badge_cls = "md3-step-num is-done" if completed else "md3-step-num"
    summary_kwargs = {"id": summary_id} if summary_id else {}
    details_kwargs = {"open": True} if open_ else {}
    title_el = html.Span(str(title), className="md3-setup-step-title")
    if hint_key:
        title_el = with_hint(title_el, hint_key)
    return html.Details(
        id=step_id,
        className="md3-card md3-setup-step",
        children=[
            html.Summary(
                className="md3-setup-step-header",
                children=[
                    html.Span(
                        className="md3-setup-step-left",
                        children=[
                            html.Span(badge_char, className=badge_cls),
                            title_el,
                        ],
                    ),
                    html.Span(
                        str(summary or ""),
                        className="md3-setup-step-summary md3-caption",
                        **summary_kwargs,
                    ),
                ],
            ),
            html.Div(className="md3-setup-step-body", children=list(children)),
        ],
        **details_kwargs,
    )


def build_folded_group(
    summary: str,
    children: Sequence[Any],
    *,
    open_: bool = False,
    group_id: Optional[str] = None,
) -> Any:
    """Render a folded settings group ('Performance & storage', 'Advanced overrides')."""
    html = get_dash_modules()["html"]
    kwargs = {"open": True} if open_ else {}
    if group_id:
        kwargs["id"] = group_id
    return html.Details(
        className="md3-folded-group",
        children=[
            html.Summary(str(summary), className="md3-folded-summary"),
            html.Div(className="md3-folded-body", children=list(children)),
        ],
        **kwargs,
    )


def build_review_write_card(
    prefix: str,
    *,
    subtitle: str,
    summary_rows: Optional[Sequence[Tuple[str, str]]] = None,
    issues: Optional[Sequence[Dict[str, str]]] = None,
    cli_command: str = "",
    env: Optional[Dict[str, Any]] = None,
    primary_id: Optional[str] = None,
    primary_label: str = "Write Bundle",
    submit_id: Optional[str] = None,
    files_written: Optional[Sequence[str]] = None,
    submit_commands: Optional[Sequence[str]] = None,
    bundle_dir: str = "./qfep_run",
    status_id: Optional[str] = None,
    status_children: Any = None,
) -> Any:
    """Render the sticky right-column Review & Write panel (§3.6)."""
    html = get_dash_modules()["html"]
    env_info = env or get_execution_environment()
    can_submit = bool(env_info.get("can_submit_now"))
    env_chip_text = "Slurm (HPC)" if can_submit else "Local bundle"
    env_text = (
        "Direct Slurm scheduler detected (sbatch ready)"
        if can_submit
        else "Local bundle (no scheduler detected)"
    )

    rows_el = [
        html.Div(
            className="md3-review-row",
            children=[
                html.Span(str(lbl), className="md3-caption"),
                html.Span(str(val), className="md3-num"),
            ],
        )
        for lbl, val in (summary_rows or ())
    ]

    issue_nodes = []  # type: List[Any]
    for iss in issues or ():
        msg = str(iss.get("message") or iss.get("label") or "")
        target = str(iss.get("target_id") or "")
        if not msg:
            continue
        if target:
            issue_nodes.append(
                html.A(
                    f"\u25b2 {msg}",
                    href=f"#{target}",
                    className="md3-review-issue",
                )
            )
        else:
            issue_nodes.append(html.Div(f"\u25b2 {msg}", className="md3-review-issue"))

    cli_txt = str(cli_command or "").strip() or "# Configure inputs to preview CLI command"
    p_id = primary_id or f"{prefix}-write-bundle-btn"
    s_id = submit_id or f"{prefix}-submit-now-btn"
    st_id = status_id or f"{prefix}-setup-status"

    btn_row = [
        html.Button(
            primary_label,
            id=p_id,
            n_clicks=0,
            type="button",
            className="md3-btn md3-submit-primary",
        )
    ]
    if can_submit and submit_id:
        btn_row.append(
            html.Button(
                "Submit to Slurm",
                id=s_id,
                n_clicks=0,
                type="button",
                className="md3-btn-secondary",
            )
        )

    post_write_nodes = []  # type: List[Any]
    if files_written:
        post_write_nodes.append(
            html.Div(
                className="md3-review-files",
                children=[html.Code(str(f)) for f in files_written],
            )
        )
    cmds = list(submit_commands or manual_submit_commands(bundle_dir or "./qfep_run"))
    post_write_nodes.append(
        html.Details(
            className="md3-folded-group",
            children=[
                html.Summary("Submit commands", className="md3-folded-summary"),
                html.Div(
                    style={"position": "relative", "marginTop": "6px"},
                    children=[
                        html.Pre(
                            "\n".join(str(c) for c in cmds),
                            id=f"{prefix}-submit-cmds-pre",
                            className="md3-copy-block",
                        ),
                    ],
                ),
            ],
        )
    )

    return html.Section(
        id=f"{prefix}-review-card",
        className="md3-card md3-review-card",
        children=[
            html.Div(
                style={"display": "flex", "justifyContent": "space-between", "alignItems": "baseline", "gap": "8px"},
                children=[
                    html.H3("Review & Write", style={"margin": "0"}),
                    html.Span(str(subtitle), id=f"{prefix}-review-subtitle", className="md3-caption"),
                ],
            ),
            html.Div(id=f"{prefix}-review-rows", className="md3-review-rows", children=rows_el),
            html.Div(id=f"{prefix}-review-issues", className="md3-review-issues", children=issue_nodes),
            html.Div(
                className="md3-review-cli-wrap",
                children=[
                    html.Details(
                        id=f"{prefix}-review-cli-fold",
                        className="md3-folded-group",
                        children=[
                            html.Summary(
                                className="md3-folded-summary md3-cli-summary-row",
                                children=[
                                    with_hint(html.Span("CLI"), "review.cli_toggle"),
                                    icon_button(
                                        f"{prefix}-copy-cli-btn",
                                        "copy",
                                        aria_label="Copy CLI command",
                                        hint_key="review.copy_cli",
                                        color=ICON_COLOR_HEADING,
                                        **{"data-md3-copy-target": f"{prefix}-review-cli"},
                                    ),
                                ],
                            ),
                            html.Pre(cli_txt, id=f"{prefix}-review-cli", className="md3-copy-block md3-cli-preview"),
                        ],
                    ),
                ],
            ),
            with_hint(
                html.Div(
                    id=f"{prefix}-review-env-chip",
                    className="md3-review-env",
                    children=[
                        html.Span(env_chip_text, className="md3-status-pill is-missing"),
                        render_icon("info", size=14, color=ICON_COLOR_MUTED),
                    ],
                ),
                "review.env",
                text=str(env_info.get("label") or env_text),
            ),
            html.Div(id=st_id, className="md3-review-status", children=status_children or []),
            html.Div(className="md3-review-actions", children=btn_row),
            html.Div(id=f"{prefix}-review-postwrite", children=post_write_nodes),
        ],
    )


def build_setup_shell(
    steps: Sequence[Any],
    review_card: Any,
    *,
    shell_id: Optional[str] = None,
) -> Any:
    """Render the unified Setup layout: vertical stepper left + sticky Review & Write right."""
    html = get_dash_modules()["html"]
    kwargs = {"id": shell_id} if shell_id else {}
    return html.Div(
        className="md3-setup-shell",
        children=[
            html.Div(className="md3-setup-steps", children=list(steps)),
            html.Aside(className="md3-setup-side", children=[review_card]),
        ],
        **kwargs,
    )


__all__ = [
    "build_folded_group",
    "build_review_write_card",
    "build_setup_shell",
    "build_setup_step",
    "build_viewer_placeholder",
]
