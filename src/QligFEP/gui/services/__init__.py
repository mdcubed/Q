"""Service adapter layer bridging pure-Python Q-FEP backends and Dash UI tabs.

Dash callbacks never parse simulation outputs directly; all project loading,
plotting specs, and setup bundle exports route through this package.
Submodules and exported symbols are loaded lazily via ``__getattr__`` so
importing ``QligFEP.gui.services`` never eagerly pulls optional ``[gui]``
dependencies such as ``plotly`` or ``dash``.
"""

import importlib
from typing import Any, Dict, Tuple

_SUBMODULES = frozenset(
    {
        "membrane_service",
        "qabfe_service",
        "qligfep_service",
        "qresfep_service",
    }
)

_EXPORTS: Dict[str, Tuple[str, str]] = {
    "build_membrane_prep_plan": ("membrane_service", "build_membrane_prep_plan"),
    "get_membrane_water_models": ("membrane_service", "get_membrane_water_models"),
    "run_membrane_prep_service": ("membrane_service", "run_membrane_prep_service"),
    "compare_qabfe_vs_qligfep": ("qabfe_service", "compare_qabfe_vs_qligfep"),
    "export_qabfe_batch_bundle": ("qabfe_service", "export_qabfe_batch_bundle"),
    "export_qabfe_cluster_bundle": ("qabfe_service", "export_qabfe_cluster_bundle"),
    "load_qabfe_batch": ("qabfe_service", "load_qabfe_batch"),
    "load_qabfe_run": ("qabfe_service", "load_qabfe_run"),
    "preview_boresch_anchors": ("qabfe_service", "preview_boresch_anchors"),
    "build_perturbation_network": ("qligfep_service", "build_perturbation_network"),
    "compute_edge_buried_water_qc": ("qligfep_service", "compute_edge_buried_water_qc"),
    "compute_ligand_overview": ("qligfep_service", "compute_ligand_overview"),
    "compute_replicate_allocation_advisor": ("qligfep_service", "compute_replicate_allocation_advisor"),
    "export_qligfep_bundle": ("qligfep_service", "export_qligfep_bundle"),
    "load_qligfep_project": ("qligfep_service", "load_qligfep_project"),
    "recompute_with_exclusions": ("qligfep_service", "recompute_with_exclusions"),
    "export_or_run_qresfep_setup": ("qresfep_service", "export_or_run_qresfep_setup"),
    "generate_alanine_scan": ("qresfep_service", "generate_alanine_scan"),
    "load_qresfep_project": ("qresfep_service", "load_qresfep_project"),
    "parse_pdb_residues": ("qresfep_service", "parse_pdb_residues"),
}


def __getattr__(name: str) -> Any:
    if name in _SUBMODULES:
        mod = importlib.import_module(f".{name}", __name__)
        globals()[name] = mod
        return mod
    target = _EXPORTS.get(name)
    if target is not None:
        submod_name, attr_name = target
        submod = importlib.import_module(f".{submod_name}", __name__)
        val = getattr(submod, attr_name)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))


__all__ = [
    "build_membrane_prep_plan",
    "build_perturbation_network",
    "compare_qabfe_vs_qligfep",
    "compute_edge_buried_water_qc",
    "compute_ligand_overview",
    "compute_replicate_allocation_advisor",
    "export_or_run_qresfep_setup",
    "export_qabfe_batch_bundle",
    "export_qabfe_cluster_bundle",
    "export_qligfep_bundle",
    "generate_alanine_scan",
    "get_membrane_water_models",
    "load_qabfe_batch",
    "load_qabfe_run",
    "load_qligfep_project",
    "load_qresfep_project",
    "membrane_service",
    "parse_pdb_residues",
    "preview_boresch_anchors",
    "qabfe_service",
    "qligfep_service",
    "qresfep_service",
    "recompute_with_exclusions",
    "run_membrane_prep_service",
]
