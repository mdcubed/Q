"""Offline-first local SVG icon kit (Lucide-style paths, zero CDN).

All icons are rendered from bundled SVG path data as base64 SVG data URIs
(``<img>`` via :func:`render_icon` and :func:`icon_button`) so they work
identically on Dash 1.14.0 (Python 3.6) and Dash 2.x/4.x without needing
``html.Svg`` or external icon fonts.
"""

import base64
from typing import Any, Dict, Optional, Union

from .. import get_dash_modules

ICON_COLOR_PRIMARY = "#1F4478"
ICON_COLOR_HEADING = "#0B1A33"
ICON_COLOR_MUTED = "#4D5B78"
ICON_COLOR_ON_ACCENT = "#FFFFFF"

_SVG_PATHS = {
    "folder": (
        '<path d="M4 20h16a2 2 0 0 0 2-2V8a2 2 0 0 0-2-2h-7.93a2 2 0 0 1-1.66-.9l-.82-1.2A2 2 0 0 0 7.93 3H4a2 2 0 0 0-2 2v13c0 1.1.9 2 2 2Z"/>'
    ),
    "plus": (
        '<path d="M5 12h14"/><path d="M12 5v14"/>'
    ),
    "settings": (
        '<path d="M12.22 2h-.44a2 2 0 0 0-2 2v.18a2 2 0 0 1-1 1.73l-.43.25a2 2 0 0 1-2 0l-.15-.08a2 2 0 0 0-2.73.73l-.22.38a2 2 0 0 0 .73 2.73l.15.1a2 2 0 0 1 1 1.72v.51a2 2 0 0 1-1 1.74l-.15.09a2 2 0 0 0-.73 2.73l.22.38a2 2 0 0 0 2.73.73l.15-.08a2 2 0 0 1 2 0l.43.25a2 2 0 0 1 1 1.73V20a2 2 0 0 0 2 2h.44a2 2 0 0 0 2-2v-.18a2 2 0 0 1 1-1.73l.43-.25a2 2 0 0 1 2 0l.15.08a2 2 0 0 0 2.73-.73l.22-.39a2 2 0 0 0-.73-2.73l-.15-.08a2 2 0 0 1-1-1.74v-.5a2 2 0 0 1 1-1.74l.15-.09a2 2 0 0 0 .73-2.73l-.22-.38a2 2 0 0 0-2.73-.73l-.15.08a2 2 0 0 1-2 0l-.43-.25a2 2 0 0 1-1-1.73V4a2 2 0 0 0-2-2z"/>'
        '<circle cx="12" cy="12" r="3"/>'
    ),
    "help": (
        '<circle cx="12" cy="12" r="10"/>'
        '<path d="M9.09 9a3 3 0 0 1 5.83 1c0 2-3 3-3 3"/>'
        '<path d="M12 17h.01"/>'
    ),
    "jobs": (
        '<circle cx="12" cy="12" r="10"/>'
        '<polyline points="12 6 12 12 16 14"/>'
    ),
    "clock": (
        '<circle cx="12" cy="12" r="10"/>'
        '<polyline points="12 6 12 12 16 14"/>'
    ),
    "export": (
        '<path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/>'
        '<polyline points="7 10 12 15 17 10"/>'
        '<line x1="12" x2="12" y1="15" y2="3"/>'
    ),
    "chevron_down": '<path d="m6 9 6 6 6-6"/>',
    "chevron_up": '<path d="m18 15-6-6-6 6"/>',
    "chevron_left": '<path d="m15 18-6-6 6-6"/>',
    "chevron_right": '<path d="m9 18 6-6-6-6"/>',
    "close": '<path d="M18 6 6 18"/><path d="m6 6 12 12"/>',
    "reset": (
        '<path d="M3 12a9 9 0 1 0 9-9 9.75 9.75 0 0 0-6.74 2.74L3 8"/>'
        '<path d="M3 3v5h5"/>'
    ),
    "refresh": (
        '<path d="M3 12a9 9 0 0 1 9-9 9.75 9.75 0 0 1 6.74 2.74L21 8"/>'
        '<path d="M21 3v5h-5"/>'
        '<path d="M21 12a9 9 0 0 1-9 9 9.75 9.75 0 0 1-6.74-2.74L3 16"/>'
        '<path d="M8 16H3v5"/>'
    ),
    "fullscreen": (
        '<polyline points="15 3 21 3 21 9"/>'
        '<polyline points="9 21 3 21 3 15"/>'
        '<line x1="21" x2="14" y1="3" y2="10"/>'
        '<line x1="3" x2="10" y1="21" y2="14"/>'
    ),
    "layers": (
        '<polygon points="12 2 2 7 12 12 22 7 12 2"/>'
        '<polyline points="2 17 12 22 22 17"/>'
        '<polyline points="2 12 12 17 22 12"/>'
    ),
    "filter": '<polygon points="22 3 2 3 10 12.46 10 19 14 21 14 12.46 22 3"/>',
    "search": '<circle cx="11" cy="11" r="8"/><path d="m21 21-4.3-4.3"/>',
    "info": (
        '<circle cx="12" cy="12" r="10"/>'
        '<path d="M12 16v-4"/>'
        '<path d="M12 8h.01"/>'
    ),
    "copy": (
        '<rect width="14" height="14" x="8" y="8" rx="2" ry="2"/>'
        '<path d="M4 16c-1.1 0-2-.9-2-2V4c0-1.1.9-2 2-2h10c1.1 0 2 .9 2 2"/>'
    ),
    "check": '<polyline points="20 6 9 17 4 12"/>',
    "pin": (
        '<line x1="12" x2="12" y1="17" y2="22"/>'
        '<path d="M5 17h14v-1.76a2 2 0 0 0-1.11-1.79l-1.78-.9A2 2 0 0 1 15 10.76V6h1a2 2 0 0 0 0-4H8a2 2 0 0 0 0 4h1v4.76a2 2 0 0 1-1.11 1.79l-1.78.9A2 2 0 0 0 5 15.24Z"/>'
    ),
    "more": (
        '<circle cx="12" cy="12" r="1"/>'
        '<circle cx="19" cy="12" r="1"/>'
        '<circle cx="5" cy="12" r="1"/>'
    ),
}

ICON_NAMES = tuple(sorted(_SVG_PATHS.keys()))
_URI_CACHE = {}  # type: Dict[str, str]


def icon_svg(
    name: str,
    *,
    color: str = ICON_COLOR_PRIMARY,
    size: int = 16,
    stroke_width: float = 2.0,
) -> str:
    """Return a clean standalone SVG string for ``name`` (offline, zero CDN)."""
    key = str(name or "").strip().lower()
    if key not in _SVG_PATHS:
        raise ValueError(f"Unknown icon {name!r}; expected one of {ICON_NAMES}")
    px = int(size)
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{px}" height="{px}" '
        f'viewBox="0 0 24 24" fill="none" stroke="{color}" '
        f'stroke-width="{stroke_width:g}" stroke-linecap="round" stroke-linejoin="round">'
        f"{_SVG_PATHS[key]}</svg>"
    )


def icon_data_uri(
    name: str,
    *,
    color: str = ICON_COLOR_PRIMARY,
    size: int = 16,
    stroke_width: float = 2.0,
) -> str:
    """Return a base64-encoded ``data:image/svg+xml`` URI for ``name``."""
    cache_key = f"{name}|{color}|{int(size)}|{stroke_width:g}"
    cached = _URI_CACHE.get(cache_key)
    if cached is not None:
        return cached
    svg = icon_svg(name, color=color, size=size, stroke_width=stroke_width)
    encoded = base64.b64encode(svg.encode("utf-8")).decode("ascii")
    uri = f"data:image/svg+xml;base64,{encoded}"
    _URI_CACHE[cache_key] = uri
    return uri


def render_icon(
    name: str,
    *,
    size: int = 16,
    color: str = ICON_COLOR_PRIMARY,
    stroke_width: float = 2.0,
    className: str = "md3-icon-svg",
    alt: str = "",
) -> Any:
    """Render ``name`` as a decorative ``html.Img`` backed by an offline SVG data URI."""
    html = get_dash_modules()["html"]
    px = f"{int(size)}px"
    return html.Img(
        src=icon_data_uri(name, color=color, size=size, stroke_width=stroke_width),
        alt=alt,
        className=className,
        style={"width": px, "height": px, "display": "block", "flexShrink": "0"},
        **{"aria-hidden": "true"} if alt == "" else {},
    )


def icon_button(
    comp_id: Union[str, Dict[str, Any]],
    icon_name: str,
    *,
    aria_label: str,
    hint_key: Optional[str] = None,
    title: Optional[str] = None,
    placement: str = "auto",
    label: Optional[str] = None,
    className: str = "md3-icon-btn",
    size: int = 16,
    color: str = ICON_COLOR_PRIMARY,
    disabled: bool = False,
    n_clicks: int = 0,
    **extra_props: Any,
) -> Any:
    """Build an accessible icon button (always sets ``aria-label`` + delayed MD³ hover/focus hint)."""
    if not str(aria_label or "").strip():
        raise ValueError("icon_button requires a non-empty aria_label")
    from QligFEP.gui.components.hints import with_hint

    html = get_dash_modules()["html"]
    tip = str(title if title is not None else aria_label)
    children = [render_icon(icon_name, size=size, color=color)]
    if label is not None and str(label):
        children.append(html.Span(str(label)))
    props = {
        "id": comp_id,
        "n_clicks": n_clicks,
        "type": "button",
        "className": className,
        "aria-label": aria_label,
    }
    if disabled:
        props["disabled"] = True
    props.update(extra_props)
    btn = html.Button(children, **props)
    return with_hint(btn, hint_key, placement=placement, text=(None if hint_key else tip))


__all__ = [
    "ICON_COLOR_HEADING",
    "ICON_COLOR_MUTED",
    "ICON_COLOR_ON_ACCENT",
    "ICON_COLOR_PRIMARY",
    "ICON_NAMES",
    "icon_button",
    "icon_data_uri",
    "icon_svg",
    "render_icon",
]
