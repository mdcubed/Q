"""Non-equilibrium endpoint MD configurations for fast-switching FEP.

These drive the relax_*, eq6_* and neq_* input files: MD held at an endpoint
lambda, with the neq_* switching runs additionally carrying a [lambda_scaling]
section (added by the caller).
"""

import math
from typing import Literal

from .md_template import MDParameters

NEQ_ENDPOINT_2FS_PARAMS = dict(
    stepsize=2.0,
    temperature="T_VAR",
    bath_coupling=10.0,
    constrain_hydrogens=True,
    constrain_solute=True,
    interval_output=10,
    interval_trajectory=100000000,
)

NEQ_ENDPOINT_3FS_PARAMS = dict(
    stepsize=3.0,
    temperature="T_VAR",
    bath_coupling=10.0,
    constrain_hydrogens=True,
    constrain_solute=True,
    interval_output=10,
    interval_trajectory=100000000,
    interval_non_bond=16,
    polarization_window_steps=67,
)

NEQ_ENDPOINT_4FS_PARAMS = dict(
    stepsize=4.0,
    temperature="T_VAR",
    bath_coupling=10.0,
    constrain_hydrogens=True,
    constrain_solute=True,
    interval_output=10,
    interval_trajectory=100000000,
    interval_non_bond=12,
    polarization_window_steps=50,
)

NEQ_ENDPOINT_1FS_PARAMS = dict(
    stepsize=1.0,
    temperature="T_VAR",
    bath_coupling=10.0,
    constrain_hydrogens=False,
    constrain_solute=False,
    interval_output=10,
    interval_trajectory=100000000,
)


def get_neq_endpoint_config(
    timestep: Literal["1fs", "2fs", "3fs", "4fs"],
    shell_radius: int,
    steps: int,
    hmr_mass: float = 0.0,
    hmr_qatoms: bool = False,
    fast_nonbond: Literal["on", "off"] | None = None,
    nb_precision: Literal["double", "mixed"] | None = None,
    thermostat: Literal["berendsen", "csvr"] | None = None,
    tau_t: float | None = None,
    polarization_window_steps: int | None = None,
) -> MDParameters:
    """Return the MD parameters for a non-equilibrium endpoint input file.

    Shared by the relax_*, eq6_* and neq_* files, which differ only in step
    count (and, for neq_*, an added [lambda_scaling] section handled by the
    caller). Temperature stays as the "T_VAR" placeholder the run script fills.

    Args:
        timestep: Simulation timestep ("1fs", "2fs", "3fs", or "4fs")
        shell_radius: Spherical boundary radius
        steps: Number of MD steps for this endpoint file
        hmr_mass: Target hydrogen mass (amu) for HMR (0.0 disables)
        fast_nonbond: Q6 [MD] fast_nonbond ("on"/"off", or None to omit)
        nb_precision: Q6 [MD] nb_precision ("double"/"mixed", or None to omit)
        thermostat: Q6 [MD] thermostat ("berendsen"/"csvr", or None to omit)
        tau_t: Thermostat relaxation time tau_T in fs (defaults to 100.0 for csvr,
            10.0 for berendsen/None)
        polarization_window_steps: Optional override for [solvent] dipole averaging window.

    Returns:
        MDParameters for a relax/eq6/neq .inp file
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
        "1fs": NEQ_ENDPOINT_1FS_PARAMS,
        "2fs": NEQ_ENDPOINT_2FS_PARAMS,
        "3fs": NEQ_ENDPOINT_3FS_PARAMS,
        "4fs": NEQ_ENDPOINT_4FS_PARAMS,
    }
    base_params = dict(base_map[timestep])
    if tau_t is not None:
        base_params["bath_coupling"] = tau_t
    elif thermostat == "csvr":
        base_params["bath_coupling"] = 100.0
    if polarization_window_steps is not None:
        base_params["polarization_window_steps"] = polarization_window_steps
    if float(base_params["stepsize"]) > 2.0:
        base_params["excluded_thermostat"] = "separate" if thermostat == "csvr" else "none"
    if float(base_params["stepsize"]) >= 4.0:
        base_params.setdefault("freeze_exterior_excluded", True)
        base_params.setdefault("excluded_force", 50.0)
    return MDParameters(
        **base_params,
        steps=steps,
        shell_radius=shell_radius,
        hmr_mass=hmr_mass,
        hmr_qatoms=bool(hmr_qatoms and hmr_mass > 0.0),
        fast_nonbond=fast_nonbond,
        nb_precision=nb_precision,
        thermostat=thermostat,
    )
