"""Reusable UI components for Q-FEP GUI (top bar, icons, jobs drawer, 3D viewer)."""

from .icons import (
    ICON_NAMES,
    icon_button,
    icon_data_uri,
    icon_svg,
    render_icon,
)
from .mol_viewer import MolSceneSpec, build_mol_viewer_component, build_mol_viewer_spec, get_3d_palette
from .project_bar import (
    build_jobs_drawer,
    build_progress_line,
    build_topbar,
    detect_project_layout,
    project_has_results,
    workflow_pill_text,
)

__all__ = [
    "ICON_NAMES",
    "MolSceneSpec",
    "build_jobs_drawer",
    "build_mol_viewer_component",
    "build_mol_viewer_spec",
    "build_progress_line",
    "build_topbar",
    "detect_project_layout",
    "get_3d_palette",
    "icon_button",
    "icon_data_uri",
    "icon_svg",
    "project_has_results",
    "render_icon",
    "workflow_pill_text",
]
