"""Equilibration stage configurations for FEP simulations."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

from .md_template import MDParameters


@dataclass
class EquilibrationConfig:
    """Data class for a single equilibration stage. These parameters are used to
    override the defaults in MDParameters (see method get_equilibration_configs).

    To render a full configuration:

    >>> from QligFEP.templates import get_equilibration_configs, render_md_input
    >>> configs = get_equilibration_configs("2fs", shell_radius=25)
    >>> eq5 = configs[4]
    >>> content = render_md_input(
    ...     params=eq5.params,
    ...     lambda1="0.500",
    ...     lambda2="0.500",
    ...     trajectory_file="eq5.dcd",
    ...     final_file="eq5.re",
    ...     restart_file="eq4.re",
    ... )

    Attributes:
        name: Stage name (eq1, eq2, etc.)
        params: MD simulation parameters
        sequence_restraint_force: Force constant for sequence restraints (eq1-eq4)
        distance_restraint_force: Force constant for distance restraints. If None,
            use the production dr_force value (eq5 uses production force).
        use_water_restraint: If True, use WATER_RESTRAINT placeholder instead of
            atom-range sequence restraints (eq5 only)
    """

    name: str
    params: MDParameters
    sequence_restraint_force: float
    distance_restraint_force: float | None
    use_water_restraint: bool = False


# ======================================================================
# Equilibration parameter sets used to override defaults in MDParameters
# ======================================================================

# eq1 is identical for both timesteps (fixed small timestep for initial equilibration).
# FIRE minimization is opt-in. When enabled, hydrogens are constrained here as
# they are in eq2-eq5: the minimizer must constrain bonds to hydrogen regardless
# (the zero-LJ polar hydrogens of AMBER collapse into acceptors otherwise; see
# fire_constrain_hydrogens in md.f90). Without minimization, eq1 retains the
# historical unconstrained-hydrogen protocol.
EQ1_PARAMS = dict(
    steps=5000,
    stepsize=0.2,
    temperature=1,
    bath_coupling=0.2,
    constrain_hydrogens=False,
    interval_output=5,
)

# 2fs timestep variants
EQ2_2FS_PARAMS = dict(
    steps=5000,
    stepsize=2.0,
    temperature=50,
    bath_coupling=2.0,
    constrain_hydrogens=True,
    interval_output=5,
)

EQ3_2FS_PARAMS = dict(
    steps=5000,
    stepsize=2.0,
    temperature=150,
    bath_coupling=2.0,
    constrain_hydrogens=True,
    interval_output=5,
)

EQ4_2FS_PARAMS = dict(
    steps=5000,
    stepsize=2.0,
    temperature=275,
    bath_coupling=2.0,
    constrain_hydrogens=True,
    interval_output=5,
)

EQ5_2FS_PARAMS = dict(
    steps=50000,
    stepsize=2.0,
    temperature="T_VAR",
    bath_coupling=10.0,
    constrain_hydrogens=True,
    interval_output=25,
)

# 3fs/4fs HMR equilibration: ramp safely through eq1-eq4 before switching to 3.0/4.0 fs at eq5.
EQ1_HMR_PARAMS = dict(
    steps=10000,
    stepsize=0.1,
    temperature=1,
    bath_coupling=0.2,
    constrain_hydrogens=False,
    interval_output=5,
    interval_non_bond=25,
)

EQ2_HMR_PARAMS = dict(
    steps=10000,
    stepsize=1.0,
    temperature=50,
    bath_coupling=2.0,
    constrain_hydrogens=True,
    interval_output=5,
    interval_non_bond=25,
)

EQ3_HMR_PARAMS = dict(
    steps=5000,
    stepsize=2.0,
    temperature=150,
    bath_coupling=2.0,
    constrain_hydrogens=True,
    interval_output=5,
    interval_non_bond=25,
)

EQ4_HMR_PARAMS = dict(
    steps=5000,
    stepsize=2.0,
    temperature=275,
    bath_coupling=2.0,
    constrain_hydrogens=True,
    interval_output=5,
    interval_non_bond=25,
)

EQ1_4FS_PARAMS = EQ1_HMR_PARAMS
EQ2_4FS_PARAMS = EQ2_HMR_PARAMS
EQ3_4FS_PARAMS = EQ3_HMR_PARAMS
EQ4_4FS_PARAMS = EQ4_HMR_PARAMS

EQ5_3FS_PARAMS = dict(
    steps=33333,
    stepsize=3.0,
    temperature="T_VAR",
    bath_coupling=10.0,
    constrain_hydrogens=True,
    interval_output=25,
    interval_non_bond=16,
    polarization_window_steps=67,
)

# eq5 before 4.0 fs production stays at 2.0 fs (matching GROMACS 2 fs equilibration)
# before switching to 4.0 fs HMR + CSVR + verlet_skin 1.5 in production.
EQ5_4FS_PARAMS = dict(
    steps=50000,
    stepsize=2.0,
    temperature="T_VAR",
    bath_coupling=10.0,
    constrain_hydrogens=True,
    interval_output=25,
    interval_non_bond=25,
)

# 1fs timestep variants
EQ2_1FS_PARAMS = dict(
    steps=10000,
    stepsize=1.0,
    temperature=50,
    bath_coupling=1.0,
    constrain_hydrogens=False,
    interval_output=5,
)

EQ3_1FS_PARAMS = dict(
    steps=10000,
    stepsize=1.0,
    temperature=150,
    bath_coupling=1.0,
    constrain_hydrogens=False,
    interval_output=5,
)

EQ4_1FS_PARAMS = dict(
    steps=10000,
    stepsize=1.0,
    temperature=275,
    bath_coupling=1.0,
    constrain_hydrogens=False,
    interval_output=5,
)

EQ5_1FS_PARAMS = dict(
    steps=100000,
    stepsize=1.0,
    temperature="T_VAR",
    bath_coupling=10.0,
    constrain_hydrogens=False,
    interval_output=25,
)

# ======================================================================================
# Config tuples: (name, params_dict, seq_restraint_force, dr_force, use_water_restraint)
# ======================================================================================

_CONFIGS_3FS = [
    ("eq1", EQ1_HMR_PARAMS, 10.0, 1.5, False),
    ("eq2", EQ2_HMR_PARAMS, 10.0, 1.5, False),
    ("eq3", EQ3_HMR_PARAMS, 5.0, 1.5, False),
    ("eq4", EQ4_HMR_PARAMS, 2.5, 1.5, False),
    ("eq5", EQ5_3FS_PARAMS, 0.0, None, True),  # dr_force=None means use production dr_force
]

_CONFIGS_4FS = [
    ("eq1", EQ1_HMR_PARAMS, 10.0, 1.5, False),
    ("eq2", EQ2_HMR_PARAMS, 10.0, 1.5, False),
    ("eq3", EQ3_HMR_PARAMS, 5.0, 1.5, False),
    ("eq4", EQ4_HMR_PARAMS, 2.5, 1.5, False),
    ("eq5", EQ5_4FS_PARAMS, 0.0, None, True),  # dr_force=None means use production dr_force
]

_CONFIGS_2FS = [
    ("eq1", EQ1_PARAMS, 10.0, 1.5, False),
    ("eq2", EQ2_2FS_PARAMS, 10.0, 1.5, False),
    ("eq3", EQ3_2FS_PARAMS, 5.0, 1.5, False),
    ("eq4", EQ4_2FS_PARAMS, 2.5, 1.5, False),
    ("eq5", EQ5_2FS_PARAMS, 0.0, None, True),  # dr_force=None means use production dr_force
]

_CONFIGS_1FS = [
    ("eq1", EQ1_PARAMS, 10.0, 1.5, False),
    ("eq2", EQ2_1FS_PARAMS, 10.0, 1.5, False),
    ("eq3", EQ3_1FS_PARAMS, 5.0, 1.5, False),
    ("eq4", EQ4_1FS_PARAMS, 2.5, 1.5, False),
    ("eq5", EQ5_1FS_PARAMS, 0.0, None, True),  # dr_force=None means use production dr_force
]


# QresFEP uses a fixed 1 fs timestep for eq1-eq4; eq5 follows the
# production timestep.

_RESFEP_SHARED = dict(
    lrf=True,
    # Separate baths prevent boundary-heated solvent from over-cooling the solute.
    separate_scaling=True,
)

RESFEP_EQ1_PARAMS = dict(
    steps=10000, stepsize=0.1, temperature=1, bath_coupling=0.2,
    constrain_hydrogens=False, interval_output=5, **_RESFEP_SHARED,
)

RESFEP_EQ2_PARAMS = dict(
    steps=10000, stepsize=1.0, temperature=50, bath_coupling=1.0,
    constrain_hydrogens=False, interval_output=5, **_RESFEP_SHARED,
)

RESFEP_EQ3_PARAMS = dict(
    steps=10000, stepsize=1.0, temperature=150, bath_coupling=1.0,
    constrain_hydrogens=False, interval_output=5, **_RESFEP_SHARED,
)

RESFEP_EQ4_PARAMS = dict(
    steps=10000, stepsize=1.0, temperature=275, bath_coupling=1.0,
    constrain_hydrogens=False, interval_output=5, **_RESFEP_SHARED,
)

#: eq5 is the only stage that follows the production timestep: (steps, stepsize,
#: constrain_hydrogens, interval_non_bond) per timestep. Its length matches ligand FEP's
#: eq5 (0.1 ns at either timestep); the manuscript protocol overrides it with 5 ns.
_RESFEP_EQ5_BY_TIMESTEP = {
    "1fs": (EQ5_1FS_PARAMS["steps"], 1.0, False, 25),
    "2fs": (EQ5_2FS_PARAMS["steps"], 2.0, True, 25),
    "3fs": (EQ5_3FS_PARAMS["steps"], 3.0, True, 16),
    "4fs": (EQ5_4FS_PARAMS["steps"], 2.0, True, 25),
}


def _validate_perf_options(
    timestep: str,
    hmr_mass: float,
    fast_nonbond: str | None,
    nb_precision: str | None,
    thermostat: str | None = None,
    tau_t: float | None = None,
) -> tuple[str | None, str | None, float | None]:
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
    return nb_precision, thermostat, tau_t


def get_resfep_equilibration_configs(
    timestep: Literal["1fs", "2fs", "3fs", "4fs"],
    shell_radius: int,
    eq5_steps: int | None = None,
    separate_scaling: bool = True,
    hmr_mass: float = 0.0,
    hmr_qatoms: bool = False,
    fast_nonbond: Literal["on", "off"] | None = None,
    nb_precision: Literal["double", "mixed"] | None = None,
    thermostat: Literal["berendsen", "csvr"] | None = None,
    tau_t: float | None = None,
    polarization_window_steps: int | None = None,
) -> list[EquilibrationConfig]:
    """Return the QresFEP equilibration configurations.

    Args:
        timestep: Production timestep ("1fs", "2fs", "3fs", or "4fs"); only eq5 follows it.
        shell_radius: Inner radius of the restrained boundary shell.
        eq5_steps: Length of the final equilibration in steps.
        separate_scaling: Scale solute and solvent independently.
        hmr_mass: Target hydrogen mass (amu) for HMR (0.0 disables).
        fast_nonbond: Q6 [MD] fast_nonbond ("on"/"off", or None to omit).
        nb_precision: Q6 [MD] nb_precision ("double"/"mixed", or None to omit).
        thermostat: Thermostat for eq5 ("berendsen"/"csvr", or None to omit); eq1-eq4
            heating always stays Berendsen.
        tau_t: Thermostat relaxation time tau_T (fs) for eq5 (defaults to 100.0 for csvr,
            10.0 for berendsen/None).
        polarization_window_steps: Optional override for [solvent] dipole averaging window.

    Returns:
        List of EquilibrationConfig for eq1 through eq5.
    """
    nb_precision, thermostat, tau_t = _validate_perf_options(
        timestep, hmr_mass, fast_nonbond, nb_precision, thermostat, tau_t
    )
    steps, stepsize, constrain_hydrogens, eq5_non_bond = _RESFEP_EQ5_BY_TIMESTEP[timestep]
    if eq5_steps is not None:
        steps = int(eq5_steps)
    eq5_bath_coupling = tau_t if tau_t is not None else (100.0 if thermostat == "csvr" else 10.0)
    eq5_params = dict(
        steps=steps,
        stepsize=stepsize,
        temperature="T_VAR",
        bath_coupling=eq5_bath_coupling,
        constrain_hydrogens=constrain_hydrogens,
        interval_output=5,
        interval_non_bond=eq5_non_bond,
        **_RESFEP_SHARED,
    )
    if timestep == "3fs":
        eq5_params["polarization_window_steps"] = (
            polarization_window_steps if polarization_window_steps is not None else 67
        )
    elif polarization_window_steps is not None:
        eq5_params["polarization_window_steps"] = polarization_window_steps

    # (name, params, sequence restraint force). The hybrid residue is held by distance
    # restraints throughout, so the whole-solute sequence restraint is released at eq5,
    # where only the reference tripeptide keeps an anchor.
    raw_configs = [
        ("eq1", RESFEP_EQ1_PARAMS, 10.0),
        ("eq2", RESFEP_EQ2_PARAMS, 10.0),
        ("eq3", RESFEP_EQ3_PARAMS, 5.0),
        ("eq4", RESFEP_EQ4_PARAMS, 5.0),
        ("eq5", eq5_params, 0.0),
    ]

    # Override on a copy because the module-level dictionaries are shared constants.
    configs = []
    for name, params, seq_force in raw_configs:
        stage_thermo = thermostat if name == "eq5" else ("berendsen" if thermostat is not None else None)
        stage_kwargs = {
            **params,
            "separate_scaling": separate_scaling,
            "hmr_mass": hmr_mass,
            "hmr_qatoms": bool(hmr_qatoms and hmr_mass > 0.0),
            "fast_nonbond": fast_nonbond,
            "nb_precision": nb_precision,
            "thermostat": stage_thermo,
        }
        if float(stage_kwargs["stepsize"]) > 2.0:
            stage_kwargs["excluded_thermostat"] = (
                "separate" if stage_thermo == "csvr" else "none"
            )
        configs.append(
            EquilibrationConfig(
                name=name,
                params=MDParameters(**stage_kwargs, shell_radius=shell_radius),
                sequence_restraint_force=seq_force,
                distance_restraint_force=None,
                use_water_restraint=(name == "eq5"),
            )
        )
    return configs


def get_equilibration_configs(
    timestep: Literal["1fs", "2fs", "3fs", "4fs"],
    shell_radius: int,
    minimize: bool = False,
    hmr_mass: float = 0.0,
    hmr_qatoms: bool = False,
    fast_nonbond: Literal["on", "off"] | None = None,
    nb_precision: Literal["double", "mixed"] | None = None,
    thermostat: Literal["berendsen", "csvr"] | None = None,
    tau_t: float | None = None,
    polarization_window_steps: int | None = None,
) -> list[EquilibrationConfig]:
    """Return equilibration configurations for the given timestep.

    The equilibration protocol consists of 5 stages:
    - eq1: Initial equilibration at 1K with small timestep (0.2fs)
    - eq2: Heating to 50K
    - eq3: Heating to 150K
    - eq4: Heating to 275K
    - eq5: Final equilibration at target temperature (T_VAR)

    Args:
        timestep: Simulation timestep ("1fs", "2fs", "3fs", or "4fs")
        shell_radius: Spherical boundary radius
        minimize: Run FIRE minimization before eq1. Disabled by default.
        hmr_mass: Target hydrogen mass (amu) for HMR (0.0 disables).
        fast_nonbond: Q6 [MD] fast_nonbond ("on"/"off", or None to omit).
        nb_precision: Q6 [MD] nb_precision ("double"/"mixed", or None to omit).
        thermostat: Thermostat for eq5 ("berendsen"/"csvr", or None to omit); eq1-eq4
            heating always stays Berendsen.
        tau_t: Thermostat relaxation time tau_T (fs) for eq5 (defaults to 100.0 for csvr,
            10.0 for berendsen/None).
        polarization_window_steps: Optional override for [solvent] dipole averaging window.

    Returns:
        List of EquilibrationConfig for eq1 through eq5
    """
    nb_precision, thermostat, tau_t = _validate_perf_options(
        timestep, hmr_mass, fast_nonbond, nb_precision, thermostat, tau_t
    )
    configs_by_ts = {"1fs": _CONFIGS_1FS, "2fs": _CONFIGS_2FS, "3fs": _CONFIGS_3FS, "4fs": _CONFIGS_4FS}
    raw_configs = configs_by_ts[timestep]
    configs = []
    for name, params, seq_force, dr_force, use_water in raw_configs:
        stage_params = dict(params)
        stage_params["hmr_mass"] = hmr_mass
        stage_params["hmr_qatoms"] = bool(hmr_qatoms and hmr_mass > 0.0)
        stage_params["fast_nonbond"] = fast_nonbond
        stage_params["nb_precision"] = nb_precision
        if name == "eq5":
            stage_params["thermostat"] = thermostat
            if tau_t is not None:
                stage_params["bath_coupling"] = tau_t
            elif thermostat == "csvr":
                stage_params["bath_coupling"] = 100.0
            if polarization_window_steps is not None:
                stage_params["polarization_window_steps"] = polarization_window_steps
        elif thermostat is not None:
            stage_params["thermostat"] = "berendsen"
        if float(stage_params["stepsize"]) > 2.0:
            stage_params["excluded_thermostat"] = (
                "separate" if stage_params.get("thermostat") == "csvr" else "none"
            )
        if name == "eq1":
            stage_params["minimize"] = minimize
            # FIRE always constrains hydrogen bonds internally. Match the
            # following eq1 MD potential only when minimization is requested.
            stage_params["constrain_hydrogens"] = minimize
        configs.append(
            EquilibrationConfig(
                name=name,
                params=MDParameters(**stage_params, shell_radius=shell_radius),
                sequence_restraint_force=seq_force,
                distance_restraint_force=dr_force,
                use_water_restraint=use_water,
            )
        )
    return configs
