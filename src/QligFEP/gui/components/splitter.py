"""Zero-dependency accessible panel splitter separator component (v3.1 §3)."""

from typing import Any, Optional, Union

from .. import get_dash_modules


def splitter(
    id: str,
    orientation: str = "vertical",
    *,
    min: Union[int, float] = 25,
    max: Union[int, float] = 75,
    default: Union[int, float] = 55,
    storage_key: str,
    unit: str = "%",
    css_var: str = "--split-left",
    target_selector: Optional[str] = None,
    label: Optional[str] = None,
) -> Any:
    """Render an accessible drag & keyboard panel splitter (``role="separator"``)."""
    html = get_dash_modules()["html"]
    orient = "horizontal" if str(orientation or "").lower() == "horizontal" else "vertical"
    is_drawer = css_var == "--drawer-width"
    cls = "md3-splitter " + (
        "md3-splitter-drawer"
        if is_drawer
        else ("md3-splitter-h" if orient == "horizontal" else "md3-splitter-v")
    )
    default_label = (
        "Resize detail drawer"
        if is_drawer
        else ("Resize top and bottom panels" if orient == "horizontal" else "Resize left and right panels")
    )
    attrs = {
        "role": "separator",
        "tabIndex": "0",
        "aria-orientation": orient,
        "aria-label": label or default_label,
        "aria-valuemin": str(min),
        "aria-valuemax": str(max),
        "aria-valuenow": str(default),
        "data-splitter": id,
        "data-orientation": orient,
        "data-min": str(min),
        "data-max": str(max),
        "data-default": str(default),
        "data-unit": unit,
        "data-storage-key": storage_key,
        "data-css-var": css_var,
    }
    if target_selector:
        attrs["data-target-selector"] = target_selector
    return html.Div(id=id, className=cls, **attrs)


__all__ = ["splitter"]
