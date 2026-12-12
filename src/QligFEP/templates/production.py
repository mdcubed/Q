"""Production MD configurations for FEP simulations."""

import math
from dataclasses import dataclass
from typing import Literal

from .md_template import MDParameters


@dataclass
class ProductionConfig:
    """Configuration for production MD runs.

    Attributes:
        params: MD simulation parameters
        distance_restraint_force: Force constant for distance restraints
    """

    params: MDParameters
    distance_restraint_force: float


# ============================================================
# Explicit parameter dictionaries - can be imported and inspected
# ============================================================

PRODUCTION_2FS_PARAMS = dict(
    steps=5000,
    stepsize=2.0,
    temperature="T_VAR",
    bath_coupling=10.0,
    constrain_hydrogens=True,
    interval_output=25,
    interval_energy=10,
    interval_trajectory=100,
    interval_non_bond=25,
)

PRODUCTION_3FS_PARAMS = dict(
    steps=3333,
    stepsize=3.0,
    temperature="T_VAR",
    bath_coupling=10.0,
    constrain_hydrogens=True,
    interval_output=25,
    interval_energy=10,
    interval_trajectory=100,
    interval_non_bond=16,
    polarization_window_steps=67,
)

PRODUCTION_4FS_PARAMS = dict(
    steps=2500,
    stepsize=4.0,
    temperature="T_VAR",
    bath_coupling=100.0,
    constrain_hydrogens=True,
    interval_output=25,
    interval_energy=10,
    interval_trajectory=100,
    interval_non_bond=12,
    lincs_tol=1e-4,
    polarization_window_steps=50,
)

PRODUCTION_1FS_PARAMS = dict(
    steps=10000,
    stepsize=1.0,
    temperature="T_VAR",
    bath_coupling=10.0,
    constrain_hydrogens=False,
    interval_output=25,
    interval_energy=10,
    interval_trajectory=100,
    interval_non_bond=25,
)


def get_production_config(
    timestep: Literal["1fs", "2fs", "3fs", "4fs"],
    shell_radius: int,
    distance_restraint_force: float = 0.5,
    hmr_mass: float = 0.0,
    hmr_qatoms: bool = False,
    fast_nonbond: Literal["on", "off"] | None = None,
    nb_precision: Literal["double", "mixed"] | None = None,
    thermostat: Literal["berendsen", "csvr"] | None = None,
    tau_t: float | None = None,
    **overrides,
) -> ProductionConfig:
    """Return production MD configuration for the given timestep.

    Production MD files include energy output and use WATER_RESTRAINT
    for sequence restraints (empty for protein systems).

    Args:
        timestep: Simulation timestep ("1fs", "2fs", "3fs", or "4fs")
        shell_radius: Spherical boundary radius
        distance_restraint_force: Force constant for distance restraints
        hmr_mass: Target hydrogen mass (amu) for HMR (0.0 disables)
        fast_nonbond: Q6 [MD] fast_nonbond ("on"/"off", or None to omit)
        nb_precision: Q6 [MD] nb_precision ("double"/"mixed", or None to omit)
        thermostat: Q6 [MD] thermostat ("berendsen"/"csvr", or None to omit)
        tau_t: Thermostat relaxation time tau_T in fs (defaults to 100.0 for csvr,
            10.0 for berendsen/None)
        **overrides: Override any base parameter by name (e.g., steps=10000,
            bath_coupling=5.0, interval_energy=5)

    Returns:
        ProductionConfig for md_*.inp files
    """
    if timestep not in {"1fs", "2fs", "3fs", "4fs"}:
        raise ValueError(f"Unsupported timestep: {timestep!r}")
    if timestep in {"3fs", "4fs"} and hmr_mass <= 0.0:
        raise ValueError(f"timestep={timestep!r} requires hmr_mass > 0.0 (e.g. 2.5 for 3fs, 3.024 for 4fs)")
    if thermostat is not None:
        thermostat = thermostat.strip().lower()
        if thermostat not in {"berendsen", "csvr"}:
            raise ValueError(f"Unsupported thermostat: {thermostat!r}")
    if tau_t is not None:
        tau_t = float(tau_t)
        if not math.isfinite(tau_t) or tau_t <= 0.0:
            raise ValueError(f"tau_t must be positive and finite, got {tau_t!r}")
    if thermostat is None:
        thermostat = "csvr"

    base_map = {
        "1fs": PRODUCTION_1FS_PARAMS,
        "2fs": PRODUCTION_2FS_PARAMS,
        "3fs": PRODUCTION_3FS_PARAMS,
        "4fs": PRODUCTION_4FS_PARAMS,
    }
    base_params = base_map[timestep]
    merged_params = {
        **base_params,
        "hmr_mass": hmr_mass,
        "hmr_qatoms": bool(hmr_qatoms and hmr_mass > 0.0),
        "fast_nonbond": fast_nonbond,
        "nb_precision": nb_precision,
        "thermostat": thermostat,
    }
    if tau_t is not None:
        merged_params["bath_coupling"] = tau_t
    elif thermostat == "csvr":
        merged_params["bath_coupling"] = 100.0
    elif thermostat == "berendsen":
        merged_params["bath_coupling"] = 10.0
    merged_params.update(overrides)
    if "excluded_thermostat" not in overrides and float(merged_params["stepsize"]) > 2.0:
        merged_params["excluded_thermostat"] = (
            "separate" if merged_params.get("thermostat") == "csvr" else "none"
        )
    if float(merged_params["stepsize"]) >= 4.0:
        merged_params.setdefault("freeze_exterior_excluded", True)
        merged_params.setdefault("excluded_force", 50.0)
    merged_params["shell_radius"] = shell_radius

    return ProductionConfig(
        params=MDParameters(**merged_params),
        distance_restraint_force=distance_restraint_force,
    )
