"""Reusable hover/focus hint helper (``with_hint``) backed by ``help_text.HINTS``.

Uses ``dash_bootstrap_components.Tooltip`` (show delay 600 ms, hide 100 ms,
``trigger="hover focus"`` rendered in a portal) when ``dbc`` is installed, while
always attaching an ``.sr-only`` description + ``aria-describedby`` so screen
readers and keyboard focus hints work everywhere (including legacy Dash 1.14
environments without ``dash_bootstrap_components``).
"""

import hashlib
from typing import Any, Optional, Union

from QligFEP.gui import get_dash_modules
from QligFEP.gui.help_text import hint_text

try:  # pragma: no cover - optional in Python 3.6 / Dash 1.14 legacy simba env
    import dash_bootstrap_components as _dbc
except ImportError:  # pragma: no cover
    _dbc = None


_COUNTER = 0


def _id_slug(raw_id: Union[str, dict, None], key: Optional[str]) -> str:
    global _COUNTER
    if isinstance(raw_id, str) and raw_id.strip():
        clean = "".join(ch if (ch.isalnum() or ch in "-_") else "-" for ch in raw_id.strip())
        return clean
    if isinstance(raw_id, dict):
        digest = hashlib.sha1(repr(sorted(raw_id.items())).encode("utf-8")).hexdigest()[:8]
        return "dict-" + digest
    _COUNTER += 1
    base = (key or "hint").replace(".", "-")
    base = "".join(ch if (ch.isalnum() or ch in "-_") else "-" for ch in base)
    return "md3-ht-{0}-{1}".format(base, _COUNTER)


def strip_native_title(component: Any) -> Any:
    """Remove any native ``title`` prop on ``component`` so only one tooltip renders."""
    if hasattr(component, "title"):
        try:
            delattr(component, "title")
        except Exception:
            try:
                component.title = None
            except Exception:
                pass
    return component


def with_hint(
    component: Any,
    key: Optional[str] = None,
    *,
    placement: str = "auto",
    text: Optional[str] = None,
    trigger: str = "hover focus",
) -> Any:
    """Wrap ``component`` with ``aria-describedby``, `.sr-only` text, and delayed portal tooltip.

    - Pointer hover appears after 600 ms and disappears 100 ms after mouse leave.
    - Keyboard focus shows immediately via ``assets/hints_a11y.js`` reading the
      ``aria-describedby`` element, and closes cleanly on Esc (WCAG 2.2 1.4.13).
    - Always removes any native ``title`` attribute so two tooltips never stack.
    """
    html = get_dash_modules()["html"]
    body = text if text is not None else (hint_text(key) if key else "")
    body = str(body or "").strip()
    strip_native_title(component)
    if not body:
        return component

    comp_id = getattr(component, "id", None)
    slug = _id_slug(comp_id, key)
    if comp_id is None:
        comp_id = "md3-t-" + slug
        try:
            component.id = comp_id
        except Exception:
            pass

    sr_id = "md3-sr-" + slug
    existing_desc = getattr(component, "aria-describedby", None)
    desc_val = f"{existing_desc} {sr_id}".strip() if existing_desc else sr_id
    try:
        setattr(component, "aria-describedby", desc_val)
    except Exception:
        pass
    try:
        setattr(component, "data-hint-key", str(key or ""))
    except Exception:
        pass

    sr_span = html.Span(body, id=sr_id, className="sr-only md3-hint-sr")
    children = [component, sr_span]

    if _dbc is not None and hasattr(_dbc, "Tooltip"):
        children.append(
            _dbc.Tooltip(
                body,
                id="md3-tip-" + slug,
                target=comp_id,
                placement=placement,
                trigger=trigger,
                delay={"show": 600, "hide": 100},
                className="md3-tooltip",
                autohide=True,
            )
        )

    return html.Span(children, className="md3-hint-wrap")


__all__ = ["strip_native_title", "with_hint", "hint_text"]
