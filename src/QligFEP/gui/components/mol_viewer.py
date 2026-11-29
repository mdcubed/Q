"""3D molecular viewer wrapper (dash-molstar with offline JSON scene spec fallback)."""

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

from .. import get_dash_modules
from .hints import with_hint

# Theme palettes derived from MD³ visual identity style-guide §5 (Imagery)
PALETTE_LIGHT = {
    "background": "#FBF9F3",
    "receptor": "#C6D2E4",
    "ligand": "#0167A8",
    "restraint": "#028E99",
    "highlight": "#EA6302",
    "sphere": "#2A5A99",
}

PALETTE_DARK = {
    "background": "#0B1A33",
    "receptor": "#F3EEDF",
    "ligand": "#D4AF5A",
    "restraint": "#E9CF8A",
    "highlight": "#D4AF5A",
    "sphere": "#9FB4DC",
}


def get_3d_palette(theme: str = "light") -> Dict[str, str]:
    """Return the MD³ 3D visualization palette for ``light`` or ``dark`` themes."""
    if theme == "dark":
        return dict(PALETTE_DARK)
    return dict(PALETTE_LIGHT)


class MolSceneSpec:
    """Offline-serializable 3D scene specification for pocket, sphere, ligands & Boresch."""

    def __init__(
        self,
        theme: str = "light",
        receptor_path: Optional[str] = None,
        ligand_paths: Optional[List[str]] = None,
        sphere_center: Optional[List[float]] = None,
        sphere_radius: Optional[float] = None,
        restraint_atoms: Optional[List[int]] = None,
        boresch_anchors: Optional[Dict[str, Any]] = None,
        palette: Optional[Dict[str, str]] = None,
    ) -> None:
        self.theme = theme
        self.receptor_path = receptor_path
        self.ligand_paths = list(ligand_paths or [])
        self.sphere_center = list(sphere_center) if sphere_center is not None else None
        self.sphere_radius = sphere_radius
        self.restraint_atoms = list(restraint_atoms or [])
        self.boresch_anchors = dict(boresch_anchors) if boresch_anchors else None
        self.palette = dict(palette) if palette else get_3d_palette(theme)

    def to_dict(self) -> Dict[str, Any]:
        """Serialize the scene spec to a JSON-compatible dictionary."""
        return {
            "theme": self.theme,
            "receptor_path": self.receptor_path,
            "ligand_paths": list(self.ligand_paths),
            "sphere_center": list(self.sphere_center) if self.sphere_center is not None else None,
            "sphere_radius": self.sphere_radius,
            "restraint_atoms": list(self.restraint_atoms),
            "boresch_anchors": dict(self.boresch_anchors) if self.boresch_anchors else None,
            "palette": dict(self.palette),
        }


def build_mol_viewer_spec(
    *,
    theme: str = "light",
    receptor_path: Optional[Union[str, Path]] = None,
    ligand_paths: Optional[Sequence[Union[str, Path]]] = None,
    sphere_center: Optional[Sequence[float]] = None,
    sphere_radius: Optional[float] = None,
    restraint_atoms: Optional[Sequence[int]] = None,
    boresch_anchors: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Construct an offline JSON 3D viewer spec with the MD³ Light/Dark color palette."""
    center = [float(x) for x in sphere_center] if sphere_center is not None else None
    spec = MolSceneSpec(
        theme=theme,
        receptor_path=str(receptor_path) if receptor_path else None,
        ligand_paths=[str(p) for p in (ligand_paths or [])],
        sphere_center=center,
        sphere_radius=float(sphere_radius) if sphere_radius is not None else None,
        restraint_atoms=[int(a) for a in (restraint_atoms or [])],
        boresch_anchors=dict(boresch_anchors) if boresch_anchors else None,
    )
    return spec.to_dict()


def reset_mol_viewer_spec(spec: Optional[Dict[str, Any]], n_clicks: Optional[int]) -> Dict[str, Any]:
    """Return a copy of ``spec`` with a new ``view_nonce`` so the viewer remounts at default zoom."""
    updated = dict(spec or build_mol_viewer_spec())
    updated["view_nonce"] = int(n_clicks or 0)
    return updated


def build_resettable_viewer_header(
    prefix: str,
    *,
    title: str = "3D Molecular Preview",
    caption: str = "",
) -> Any:
    """Viewer header row with a title and an ``↺ Reset View`` button (``{prefix}-reset-view-btn``)."""
    dash_mods = get_dash_modules()
    html = dash_mods["html"]
    left = [html.Span(className="md3-eyebrow-rule"), html.Span(title)]
    if caption:
        left.append(html.Span(caption, className="md3-caption", style={"marginLeft": "8px"}))
    return html.Div(
        className="md3-viewer-header",
        style={"display": "flex", "alignItems": "center", "justifyContent": "space-between", "gap": "8px"},
        children=[
            html.Div(className="md3-eyebrow", children=left),
            with_hint(
                html.Button(
                    "\u21ba Reset View",
                    id=f"{prefix}-reset-view-btn",
                    n_clicks=0,
                    className="md3-reset-btn",
                    **{"aria-label": "Reset 3D view"},
                ),
                "qlig.setup.reset_3d",
            ),
        ],
    )


def build_mol_viewer_component(
    spec: Optional[Dict[str, Any]] = None,
    *,
    theme: str = "light",
    component_id: str = "md3-mol-viewer",
    height: str = "400px",
) -> Any:
    """Build a ``dash-molstar`` viewer component when installed, or offline spec card fallback."""
    dash_mods = get_dash_modules()
    dcc = dash_mods["dcc"]
    html = dash_mods["html"]
    dash_molstar = dash_mods["dash_molstar"]

    resolved_spec = spec or build_mol_viewer_spec(theme=theme)
    palette = resolved_spec.get("palette") or get_3d_palette(theme)

    store = dcc.Store(id=f"{component_id}-spec", data=resolved_spec)

    if dash_molstar is not None and hasattr(dash_molstar, "MolstarViewer"):
        viewer = dash_molstar.MolstarViewer(
            id=component_id,
            style={"height": height, "width": "100%"},
        )
        # A changing React ``key`` on the wrapper remounts the WebGL viewer at its default camera.
        keyed = html.Div(viewer, key="{0}-view-{1}".format(component_id, resolved_spec.get("view_nonce", 0)))
        return html.Div([store, keyed], className="md3-viewer-frame")

    receptor = resolved_spec.get("receptor_path") or "No receptor loaded"
    n_ligands = len(resolved_spec.get("ligand_paths") or [])
    radius = resolved_spec.get("sphere_radius")
    sphere_text = f"{radius:.1f} \u00c5" if isinstance(radius, (int, float)) else "Unset"

    return html.Div(
        id=component_id,
        className="md3-viewer-frame",
        style={"minHeight": height},
        children=[
            store,
            html.Div(
                className="md3-eyebrow",
                children=[html.Span(className="md3-eyebrow-rule"), html.Span("3D Molecular Preview")],
            ),
            html.Div(
                className="md3-note-rule",
                children=[
                    html.P(f"Receptor: {receptor} | Ligands: {n_ligands} | Solvation sphere: {sphere_text}"),
                    html.P(
                        'Install dash-molstar (`pip install -e ".[gui]"`) to enable interactive WebGL rendering.',
                        className="md3-caption",
                    ),
                ],
            ),
        ],
    )


__all__ = [
    "MolSceneSpec",
    "PALETTE_DARK",
    "PALETTE_LIGHT",
    "build_mol_viewer_component",
    "build_mol_viewer_spec",
    "build_resettable_viewer_header",
    "get_3d_palette",
    "reset_mol_viewer_spec",
]
