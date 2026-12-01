"""Centralized force-field and water-model registry for QligFEP."""

from .registry import (
    FORCEFIELDS,
    ForceFieldSpec,
    default_forcefield,
    get_forcefield,
    is_registered_forcefield,
    list_forcefields,
    parse_prm_options_file,
)
from .water_models import (
    TIP3P_CHARMM,
    TIP3P_JC,
    TIP3P_OPLS,
    TIP3P_OPLS_OW,
    WATER_MODELS,
    IonParameters,
    WaterModel,
    get_water_model,
    list_water_models,
)

__all__ = [
    "ForceFieldSpec",
    "FORCEFIELDS",
    "parse_prm_options_file",
    "is_registered_forcefield",
    "get_forcefield",
    "list_forcefields",
    "default_forcefield",
    "IonParameters",
    "WaterModel",
    "TIP3P_JC",
    "TIP3P_OPLS",
    "TIP3P_OPLS_OW",
    "TIP3P_CHARMM",
    "WATER_MODELS",
    "get_water_model",
    "list_water_models",
]
