"""Top-level tab registry for Q-FEP GUI (QligFEP, QresFEP, Q-ABFE, Cluster Profiles).

Tab submodules are imported inside the registry/registration functions rather than
at package import time so importing ``QligFEP.gui.tabs.cluster_tab`` from service
modules never triggers a circular import with ``*_tab.py``.
"""

from typing import Any, Callable, Dict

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


def build_qligfep_tab(*args: Any, **kwargs: Any) -> Any:
    """Build the QligFEP workbench tab."""
    from .qligfep_tab import build_qligfep_tab as _impl

    return _impl(*args, **kwargs)


def build_qresfep_tab(*args: Any, **kwargs: Any) -> Any:
    """Build the QresFEP workbench tab."""
    from .qresfep_tab import build_qresfep_tab as _impl

    return _impl(*args, **kwargs)


def build_qabfe_tab(*args: Any, **kwargs: Any) -> Any:
    """Build the Q-ABFE workbench tab."""
    from .qabfe_tab import build_qabfe_tab as _impl

    return _impl(*args, **kwargs)


def register_qligfep_callbacks(app: Any) -> None:
    """Register QligFEP callbacks on ``app``."""
    from .qligfep_tab import register_qligfep_callbacks as _impl

    _impl(app)


def register_qresfep_callbacks(app: Any, *args: Any, **kwargs: Any) -> None:
    """Register QresFEP callbacks on ``app``."""
    from .qresfep_tab import register_qresfep_callbacks as _impl

    _impl(app, *args, **kwargs)


def register_qabfe_callbacks(app: Any, *args: Any, **kwargs: Any) -> None:
    """Register Q-ABFE callbacks on ``app``."""
    from .qabfe_tab import register_qabfe_callbacks as _impl

    _impl(app, *args, **kwargs)


def default_tab_registry() -> Dict[str, TabSpec]:
    """Return ordered default tabs: QligFEP, QresFEP, Q-ABFE, and Cluster Profiles."""
    tabs = [
        TabSpec(
            tab_id="qligfep",
            label="QligFEP",
            builder=lambda *, theme="light", project_state=None, mode="analyze", **_: build_qligfep_tab(
                theme=theme,
                project_state=project_state,
                mode=mode,
            ),
            order=10,
            description="Ligand RBFE setup, triage, cycle-closure, and analysis workbench",
        ),
        TabSpec(
            tab_id="qresfep",
            label="QresFEP",
            builder=lambda *, theme="light", project_state=None, mode="analyze", user_path=None, **_: build_qresfep_tab(
                theme=theme,
                project_state=project_state,
                default_mode=mode,
                user_path=user_path,
            ),
            order=20,
            description="Residue mutation FEP setup, 3D heatmap, and stage diagnostics",
        ),
        TabSpec(
            tab_id="qabfe",
            label="Q-ABFE",
            builder=lambda *, theme="light", project_state=None, mode="analyze", user_path=None, **_: build_qabfe_tab(
                theme=theme,
                project_state=project_state,
                mode=mode,
                user_path=user_path,
            ),
            order=30,
            description="Absolute binding and hydration free energy setup, MBAR, and Boresch diagnostics",
        ),
        TabSpec(
            tab_id="cluster",
            label="Cluster Profiles",
            builder=lambda *, theme="light", user_path=None, **_: build_cluster_tab(
                theme=theme,
                user_path=user_path,
            ),
            order=40,
            description="View built-in CLUSTER_DICT presets and manage ~/.qgui/clusters.json",
        ),
    ]
    return {t.tab_id: t for t in sorted(tabs, key=lambda spec: spec.order)}


__all__ = [
    "TabSpec",
    "build_cluster_tab",
    "build_qabfe_tab",
    "build_qligfep_tab",
    "build_qresfep_tab",
    "default_tab_registry",
    "register_qabfe_callbacks",
    "register_qligfep_callbacks",
    "register_qresfep_callbacks",
]
