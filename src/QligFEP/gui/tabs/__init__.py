"""Top-level tab registry for Q-FEP GUI (QligFEP, QresFEP, QABFE, Cluster Profiles)."""

from typing import Any, Callable, Dict

from .. import get_dash_modules
from .cluster_tab import build_cluster_tab


class TabSpec:
    """Registration descriptor for a top-level workbench tab."""

    def __init__(
        self,
        tab_id: str,
        label: str,
        builder: Callable[..., Any],
        order: int = 0,
        description: str = "",
    ) -> None:
        self.tab_id = tab_id
        self.label = label
        self.builder = builder
        self.order = order
        self.description = description


def _make_placeholder_builder(title: str, subtitle: str, eyebrow: str) -> Callable[..., Any]:
    """Create a clean MD³ placeholder card for tabs wired in Stage B2."""

    def _build(*, theme: str = "light", **_: Any) -> Any:
        dash_mods = get_dash_modules()
        html = dash_mods["html"]
        return html.Div(
            className="md3-card",
            children=[
                html.Div(
                    className="md3-eyebrow",
                    children=[html.Span(className="md3-eyebrow-rule"), html.Span(eyebrow)],
                ),
                html.H3(title),
                html.Div(
                    className="md3-note-rule",
                    children=[html.P(subtitle, className="md3-body-text")],
                ),
            ],
        )

    return _build


def default_tab_registry() -> Dict[str, TabSpec]:
    """Return ordered default tabs: QligFEP, QresFEP, QABFE, and Cluster Profiles."""
    tabs = [
        TabSpec(
            tab_id="qligfep",
            label="QligFEP",
            builder=_make_placeholder_builder(
                title="QligFEP — Ligand Relative Binding Free Energy",
                subtitle=(
                    "Setup & Cluster Export | Interactive Perturbation Map, Edge Hysteresis, "
                    "Cycle-Closure Correction, and Targeted Resubmission."
                ),
                eyebrow="Ligand RBFE · Eq & NEQ",
            ),
            order=10,
            description="Ligand RBFE setup, triage, and analysis workbench",
        ),
        TabSpec(
            tab_id="qresfep",
            label="QresFEP",
            builder=_make_placeholder_builder(
                title="QresFEP — Protein Residue Mutation FEP",
                subtitle=(
                    "Alanine Scan & Sphere Setup | 3D Mutation Heatmap and 4-Panel "
                    "Protein/Tripeptide FEP1/FEP2 Convergence."
                ),
                eyebrow="Protein Mutation FEP",
            ),
            order=20,
            description="Residue mutation FEP setup, 3D heatmap, and stage diagnostics",
        ),
        TabSpec(
            tab_id="qabfe",
            label="QABFE",
            builder=_make_placeholder_builder(
                title="QABFE — Absolute Binding & Hydration Free Energy",
                subtitle=(
                    "Boresch Anchor 3D Preview | Thermodynamic Cycle Waterfall, "
                    "MBAR Overlap Matrix, and Restraint Diagnostics."
                ),
                eyebrow="Absolute BFE · Eq & NEQ",
            ),
            order=30,
            description="Absolute binding and hydration free energy setup and diagnostics",
        ),
        TabSpec(
            tab_id="cluster",
            label="Cluster Profiles",
            builder=lambda *, theme="light", **kwargs: build_cluster_tab(theme=theme, **kwargs),
            order=40,
            description="View built-in CLUSTER_DICT presets and manage ~/.qgui/clusters.json",
        ),
    ]
    return {t.tab_id: t for t in sorted(tabs, key=lambda spec: spec.order)}


__all__ = ["TabSpec", "build_cluster_tab", "default_tab_registry"]
