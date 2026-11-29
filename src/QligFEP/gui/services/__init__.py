"""Service adapter layer bridging pure-Python Q-FEP backends and Dash UI tabs.

Dash callbacks never parse simulation outputs directly; all project loading,
plotting specs, and setup bundle exports route through this package.
"""

from . import qabfe_service, qligfep_service, qresfep_service
from .qabfe_service import (
    export_qabfe_cluster_bundle,
    load_qabfe_batch,
    load_qabfe_run,
    preview_boresch_anchors,
)
from .qligfep_service import (
    build_perturbation_network,
    compute_ligand_overview,
    export_qligfep_bundle,
    load_qligfep_project,
    recompute_with_exclusions,
)
from .qresfep_service import (
    export_or_run_qresfep_setup,
    generate_alanine_scan,
    load_qresfep_project,
    parse_pdb_residues,
)

__all__ = [
    "build_perturbation_network",
    "compute_ligand_overview",
    "export_or_run_qresfep_setup",
    "export_qabfe_cluster_bundle",
    "export_qligfep_bundle",
    "generate_alanine_scan",
    "load_qabfe_batch",
    "load_qabfe_run",
    "load_qligfep_project",
    "load_qresfep_project",
    "parse_pdb_residues",
    "preview_boresch_anchors",
    "qabfe_service",
    "qligfep_service",
    "qresfep_service",
    "recompute_with_exclusions",
]
