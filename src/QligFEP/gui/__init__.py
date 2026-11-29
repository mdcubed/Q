"""Q-FEP GUI package — MD³ workbench shell, caching, jobs, and HPC adapters.

All static assets (CSS, SVG marks, Q-FEP overlap logos) are loaded via
``importlib.resources`` (with ``pkgutil.get_data`` fallback on Python < 3.9) so
the ``gui`` subtree remains self-contained and relocatable. Importing this
package never requires optional ``[gui]`` dependencies (``dash``, ``plotly``, etc.).
"""

import base64
import pkgutil
from pathlib import Path
from typing import Any, Dict

try:
    from importlib import resources as _importlib_resources
except ImportError:  # Python < 3.7 fallback
    _importlib_resources = None

LOGO_VARIANTS = ("blue", "dark", "solid")
QFEP_LOGO_VARIANTS = (
    "blue",
    "dark",
    "light",
    "lockup-blue",
    "lockup-dark",
    "lockup-light",
    "mono",
    "small",
)


class GuiDependencyError(ImportError):
    """Raised when optional ``[gui]`` dependencies are not installed."""


def require_gui_message(missing: str = "dash") -> str:
    """Return user-facing installation guidance for missing ``[gui]`` dependencies."""
    return (
        f"Optional Q-FEP GUI dependency '{missing}' is not installed.\n"
        'Install the GUI extras with:\n    pip install -e ".[gui]"\n'
        "Base QligFEP/QresFEP/Q-ABFE CLI tools work without [gui]."
    )


def has_dash() -> bool:
    """Return True if ``dash`` is importable in the current environment."""
    try:
        import dash  # noqa: F401

        return True
    except ImportError:
        return False


def get_dash_modules() -> Dict[str, Any]:
    """Import Dash core, HTML, and optional component modules compatibly across Dash 1.x/2.x."""
    try:
        import dash
    except ImportError as exc:
        raise GuiDependencyError(require_gui_message("dash")) from exc

    try:
        from dash import ALL, Input, Output, State, callback_context, dcc, html
    except ImportError:
        import dash_core_components as dcc  # type: ignore
        import dash_html_components as html  # type: ignore
        from dash import callback_context
        from dash.dependencies import ALL, Input, Output, State

    no_update = getattr(dash, "no_update", None)

    try:
        import dash_bootstrap_components as dbc
    except ImportError:
        dbc = None

    try:
        import dash_molstar
    except ImportError:
        dash_molstar = None

    return {
        "dash": dash,
        "html": html,
        "dcc": dcc,
        "ALL": ALL,
        "Input": Input,
        "Output": Output,
        "State": State,
        "callback_context": callback_context,
        "no_update": no_update,
        "dbc": dbc,
        "dash_molstar": dash_molstar,
    }


def _assets_root():
    if _importlib_resources is not None and hasattr(_importlib_resources, "files"):
        return _importlib_resources.files(__name__).joinpath("assets")
    return None


def get_asset_path(*parts: str) -> Path:
    """Resolve an asset path via ``importlib.resources``."""
    root = _assets_root()
    if root is not None:
        node = root
        for part in parts:
            node = node.joinpath(part)
        with _importlib_resources.as_file(node) as resolved:
            return Path(resolved)
    return Path(__file__).resolve().parent.joinpath("assets", *parts)


def read_asset_text(*parts: str) -> str:
    """Read UTF-8 asset text via ``importlib.resources`` (or ``pkgutil.get_data``)."""
    root = _assets_root()
    if root is not None:
        node = root
        for part in parts:
            node = node.joinpath(part)
        return node.read_text(encoding="utf-8")
    raw = pkgutil.get_data(__name__, "assets/" + "/".join(parts))
    if raw is None:
        raise FileNotFoundError(f"Asset not found: assets/{'/'.join(parts)}")
    return raw.decode("utf-8")


def load_theme_css() -> str:
    """Load the vendored ``md3-theme.css`` stylesheet via ``importlib.resources``."""
    return read_asset_text("md3-theme.css")


def load_logo_svg(variant: str = "blue") -> str:
    """Load an unmodified MD³ SVG mark (``blue``, ``dark``, or ``solid``)."""
    if variant not in LOGO_VARIANTS:
        raise ValueError(f"Invalid MD³ logo variant {variant!r}; expected one of {LOGO_VARIANTS}")
    return read_asset_text("logos", f"md3-mark-{variant}.svg")


def logo_data_uri(variant: str = "blue") -> str:
    """Return an offline base64 SVG data URI for the requested MD³ mark variant."""
    svg_bytes = load_logo_svg(variant).encode("utf-8")
    encoded = base64.b64encode(svg_bytes).decode("ascii")
    return f"data:image/svg+xml;base64,{encoded}"


def load_qfep_logo_svg(variant: str = "lockup-light") -> str:
    """Load a vendored Q-FEP overlap SVG logo (``lockup-light``, ``lockup-dark``, etc.)."""
    if variant not in QFEP_LOGO_VARIANTS:
        raise ValueError(f"Invalid Q-FEP logo variant {variant!r}; expected one of {QFEP_LOGO_VARIANTS}")
    return read_asset_text("logos", f"qfep-overlap-{variant}.svg")


def qfep_logo_data_uri(variant: str = "lockup-light") -> str:
    """Return an offline base64 SVG data URI for the requested Q-FEP overlap logo variant."""
    svg_bytes = load_qfep_logo_svg(variant).encode("utf-8")
    encoded = base64.b64encode(svg_bytes).decode("ascii")
    return f"data:image/svg+xml;base64,{encoded}"


TOOL_LOGO_TOOLS = ("qfep", "qligfep", "qresfep", "qabfe")
TOOL_LOGO_STYLES = ("mark", "lockup")
TOOL_LOGO_THEMES = ("light", "dark")
TOOL_LABELS = {
    "qfep": "Q-FEP",
    "qligfep": "QligFEP",
    "qresfep": "QresFEP",
    "qabfe": "Q-ABFE",
}


def tool_logo_filename(tool: str, style: str = "mark", theme: str = "light") -> str:
    """Return the vendored SVG filename for a Q-FEP suite ``tool`` logo.

    Light theme uses the transparent-background ``*-blue.svg`` artwork, dark theme
    uses the navy-filled ``*-dark.svg`` artwork. ``qfep`` maps onto the
    ``qfep-overlap-*`` family (``qfep-overlap-blue.svg`` / ``qfep-overlap-lockup-blue.svg``).
    """
    tool_key = str(tool or "").strip().lower()
    style_key = str(style or "").strip().lower()
    theme_key = str(theme or "").strip().lower()
    if tool_key not in TOOL_LOGO_TOOLS:
        raise ValueError(f"Invalid tool {tool!r}; expected one of {TOOL_LOGO_TOOLS}")
    if style_key not in TOOL_LOGO_STYLES:
        raise ValueError(f"Invalid logo style {style!r}; expected one of {TOOL_LOGO_STYLES}")
    if theme_key not in TOOL_LOGO_THEMES:
        raise ValueError(f"Invalid logo theme {theme!r}; expected one of {TOOL_LOGO_THEMES}")
    tone = "dark" if theme_key == "dark" else "blue"
    if tool_key == "qfep":
        if style_key == "lockup":
            return f"qfep-overlap-lockup-{tone}.svg"
        return f"qfep-overlap-{tone}.svg"
    return f"{tool_key}-{style_key}-{tone}.svg"


def load_tool_logo_svg(tool: str, style: str = "mark", theme: str = "light") -> str:
    """Load the raw SVG text for a suite tool logo (see :func:`tool_logo_filename`)."""
    return read_asset_text("logos", tool_logo_filename(tool, style, theme))


_TOOL_URI_CACHE = {}  # type: Dict[str, str]


def tool_logo_data_uri(tool: str, style: str = "mark", theme: str = "light") -> str:
    """Return an offline base64 SVG data URI for ``tool`` in {qfep, qligfep, qresfep, qabfe}.

    ``style`` is ``"mark"`` (square glyph) or ``"lockup"`` (glyph + wordmark);
    ``theme`` is ``"light"`` (transparent ``*-blue.svg``) or ``"dark"`` (``*-dark.svg``).
    """
    fname = tool_logo_filename(tool, style, theme)
    cached = _TOOL_URI_CACHE.get(fname)
    if cached is not None:
        return cached
    svg_bytes = read_asset_text("logos", fname).encode("utf-8")
    encoded = base64.b64encode(svg_bytes).decode("ascii")
    uri = f"data:image/svg+xml;base64,{encoded}"
    _TOOL_URI_CACHE[fname] = uri
    return uri


__all__ = [
    "GuiDependencyError",
    "LOGO_VARIANTS",
    "QFEP_LOGO_VARIANTS",
    "TOOL_LABELS",
    "TOOL_LOGO_STYLES",
    "TOOL_LOGO_THEMES",
    "TOOL_LOGO_TOOLS",
    "get_asset_path",
    "get_dash_modules",
    "has_dash",
    "load_logo_svg",
    "load_qfep_logo_svg",
    "load_theme_css",
    "load_tool_logo_svg",
    "logo_data_uri",
    "qfep_logo_data_uri",
    "read_asset_text",
    "require_gui_message",
    "tool_logo_data_uri",
    "tool_logo_filename",
]
