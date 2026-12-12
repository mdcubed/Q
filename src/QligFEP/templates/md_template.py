"""Base MD template and render function for Q input files."""

import math
from dataclasses import dataclass


def derive_window_seed(replicate: int, window: int, base_seed: int = 0) -> int:
    """Return a deterministic positive 31-bit integer seed from ``(replicate, window)``.

    Uses a 64-bit SplitMix finalizer so adjacent replicates, windows, or base seeds
    produce uncorrelated positive integer seeds in ``[1, 2147483646]`` suitable for
    Q6 ``random_seed`` / ``csvr_seed_rng``.
    """
    x = ((int(base_seed) & 0xFFFFFFFF) + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    x = (x ^ ((int(replicate) + 1) * 0xBF58476D1CE4E5B9)) & 0xFFFFFFFFFFFFFFFF
    x = (x ^ ((int(window) + 1) * 0x94D049BB133111EB)) & 0xFFFFFFFFFFFFFFFF
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    x = x ^ (x >> 31)
    return int(x % 2147483646) + 1


@dataclass
class MDParameters:
    """Parameters for a Q molecular-dynamics input (.inp) file.

    Each field maps to a key the Q engine (src/q6/md.f90) reads from a named
    [section]. The sections are:

      - [MD]       core dynamics: integration, thermostat, constraints, minimiser.
      - [cut-offs] hard spherical non-bonded cutoffs (A); q_atom ~ infinite.
      - [sphere]   solute boundary-shell restraint (SCAAS droplet).
      - [solvent]  water boundary restraints + opt-in per-state Born correction.
      - [intervals]/[files] output cadence and filenames.

    The temperature field accepts "T_VAR" for runtime substitution by the job
    submission script.
    """

    # Simulation core
    steps: int
    stepsize: float  # fs; engine converts to internal units (dt = 0.020462 * stepsize)
    temperature: int | str  # K target; or "T_VAR" placeholder
    bath_coupling: float  # fs; Berendsen bath relaxation time (tau_T), must be >= stepsize

    # Constraint settings. Algorithms are listed in "solute solvent" order.
    constrain_solvent: bool = True  # Always on: QligFEP uses rigid HOH water
    constrain_hydrogens: bool = True
    constrain_solute: bool = False
    constraint_algorithm: str = "lincs settle"

    # Other MD settings
    lrf: bool = True  # Local Reaction Field Taylor expansion beyond the cutoff
    separate_scaling: bool = True  # couple solute and solvent to the heat bath separately
    # Thermostat algorithm: "berendsen" or "csvr"; None omits (engine default berendsen).
    thermostat: str | None = None
    # Optional explicit random_seed emitted in [MD] (for CSVR per-window/segment RNG).
    random_seed: int | str | None = None
    # Thermostat treatment for excluded atoms: None omits when stepsize <= 2.0 fs,
    # emits 'separate' when stepsize > 2.0 fs under CSVR, and emits 'none' when
    # stepsize > 2.0 fs under Berendsen (avoiding Berendsen parametric resonance).
    excluded_thermostat: str | None = None

    # Cut-offs in Angstrom (usually constant)
    cutoff_solute_solvent: int = 10
    cutoff_solute_solute: int = 10
    cutoff_solvent_solvent: int = 10
    cutoff_q_atom: int = 99  # ~infinite: Q-atoms see all environment (FEP consistency)
    cutoff_lrf: int = 99  # outer LRF radius; engine requires >= the cutoffs above

    # Sphere
    shell_force: float = 10.0  # kcal/mol/A^2; harmonic restraint of boundary-shell solute atoms
    shell_radius: int = 25  # A; inner radius of the restrained shell (rexcl_i)
    freeze_exterior_excluded: bool | None = None  # freeze strictly exterior excluded atoms
    excluded_force: float | None = None  # kcal/mol/A^2; harmonic restraint on unfrozen excluded atoms

    # Solvent
    radial_force: float = 60.0  # kcal/mol/A^2; radial restraint keeping surface waters in
    polarization: bool = True  # SCAAS surface-water dipole-orientation restraint
    polarization_force: float = 20.0  # kcal/mol/rad^2; force constant for the orientation restraint
    polarization_window_steps: int | None = None  # [solvent] dipole-averaging window in steps (67 at 3fs, 50 at 4fs)

    # Intervals
    interval_output: int = 5
    interval_trajectory: int = 100
    interval_non_bond: int = 25
    interval_energy: int | None = None  # Only for production MD
    energy_final: bool = False  # Also emit final restart-step record into .en

    # Files
    topology: str = "dualtop.top"
    fep_file: str = "FEP_VAR"

    # Energy minimization (FIRE, before MD)
    minimize: bool = False
    max_minimize_steps: int = 1000
    minimize_tolerance: float = 0.1  # kcal/mol/Å
    minimize_step_size: float = 0.001  # Å (steepest-descent baseline only)
    # Hold the Q-atoms (both dual-topology ligands) fixed during minimization.
    # Off by default: the two ligands do not interact (each is a dummy in the
    # other's state), so relaxing them is sound and lets each settle against its
    # own pocket. Turn on to relax only the environment around fixed ligand poses.
    minimize_freeze_qatoms: bool = False

    # Q6 CPU optimization & Hydrogen Mass Repartitioning (omitted when default/None)
    hmr_mass: float = 0.0  # amu; 0.0 disables HMR
    hmr_qatoms: bool = False  # repartition Q-atom X-H bonds as well as environment
    fast_nonbond: str | None = None  # "on" or "off"; None omits (engine default)
    nb_precision: str | None = None  # "double" or "mixed"; None omits (engine default)
    # Optional LINCS & Verlet buffer overrides (omitted when None; uses engine defaults)
    lincs_order: int | None = None
    lincs_iter: int | None = None
    lincs_max_iter: int | None = None
    lincs_tol: float | None = None
    verlet_skin: float | None = None

    # Grand Canonical Monte Carlo (GCMC) solvent sampling (omitted unless gcmc=True)
    gcmc: bool = False
    gcmc_center: tuple[float, float, float] | None = None
    gcmc_radius: float = 6.0
    gcmc_water_model: str = "TIP3P"
    gcmc_adams_b: float | None = None
    gcmc_interval: int = 100
    gcmc_trials: int = 10
    gcmc_ghost_waters: int = 64
    gcmc_init_active: int = 0
    gcmc_seed: int = 42

    def __post_init__(self) -> None:
        """Normalize and validate the engine's two-part algorithm selector and CPU-opt fields."""
        methods = self.constraint_algorithm.lower().split()
        if len(methods) != 2:
            raise ValueError("constraint_algorithm requires solute and solvent methods")
        solute, solvent = methods
        if solute not in {"shake", "lincs"}:
            raise ValueError(f"unsupported solute constraint algorithm: {solute}")
        if solvent not in {"shake", "lincs", "settle"}:
            raise ValueError(f"unsupported solvent constraint algorithm: {solvent}")
        self.constraint_algorithm = f"{solute} {solvent}"
        if self.hmr_mass < 0.0:
            raise ValueError(f"hmr_mass must be >= 0.0, got {self.hmr_mass}")
        if self.fast_nonbond is not None and self.fast_nonbond not in {"on", "off"}:
            raise ValueError(f"Unsupported fast_nonbond: {self.fast_nonbond!r}")
        if self.nb_precision is not None and self.nb_precision not in {"double", "mixed"}:
            raise ValueError(f"Unsupported nb_precision: {self.nb_precision!r}")
        if self.thermostat is not None:
            t_mode = self.thermostat.strip().lower()
            if t_mode not in {"berendsen", "csvr"}:
                raise ValueError(f"Unsupported thermostat: {self.thermostat!r}")
            self.thermostat = t_mode
        if self.excluded_thermostat is not None:
            mode = self.excluded_thermostat.strip().lower()
            if mode not in {"separate", "none", "legacy"}:
                raise ValueError(f"Unsupported excluded_thermostat: {self.excluded_thermostat!r}")
            self.excluded_thermostat = mode
        if self.polarization_window_steps is not None and (
            isinstance(self.polarization_window_steps, bool)
            or not isinstance(self.polarization_window_steps, int)
            or self.polarization_window_steps < 1
        ):
            raise ValueError(
                f"polarization_window_steps must be a positive integer, got {self.polarization_window_steps!r}"
            )
        if self.excluded_force is not None:
            if isinstance(self.excluded_force, bool):
                raise ValueError(
                    f"excluded_force must be finite and >= 0.0, got {self.excluded_force!r}"
                )
            eff_fk = float(self.excluded_force)
            if not math.isfinite(eff_fk) or eff_fk < 0.0:
                raise ValueError(
                    f"excluded_force must be finite and >= 0.0, got {self.excluded_force!r}"
                )
            self.excluded_force = eff_fk
        self.lincs_tol, self.verlet_skin = validate_lincs_and_verlet(
            lincs_order=self.lincs_order,
            lincs_iter=self.lincs_iter,
            lincs_max_iter=self.lincs_max_iter,
            lincs_tol=self.lincs_tol,
            verlet_skin=self.verlet_skin,
        )
        if self.gcmc:
            if float(self.gcmc_radius) <= 0.0:
                raise ValueError(f"gcmc_radius must be > 0, got {self.gcmc_radius}")
            if int(self.gcmc_interval) < 1:
                raise ValueError(f"gcmc_interval must be >= 1, got {self.gcmc_interval}")
            if int(self.gcmc_trials) < 0:
                raise ValueError(f"gcmc_trials must be >= 0, got {self.gcmc_trials}")
            if int(self.gcmc_ghost_waters) < 1:
                raise ValueError(f"gcmc_ghost_waters must be >= 1, got {self.gcmc_ghost_waters}")
            if not (0 <= int(self.gcmc_init_active) <= int(self.gcmc_ghost_waters)):
                raise ValueError(
                    f"gcmc_init_active must be in [0, {self.gcmc_ghost_waters}], got {self.gcmc_init_active}"
                )


def validate_lincs_and_verlet(
    *,
    lincs_order: int | None = None,
    lincs_iter: int | None = None,
    lincs_max_iter: int | None = None,
    lincs_tol: float | None = None,
    verlet_skin: float | None = None,
) -> tuple[float | None, float | None]:
    """Validate optional LINCS/Verlet [MD] overrides and return normalized floats."""
    for int_name, val in (
        ("lincs_order", lincs_order),
        ("lincs_iter", lincs_iter),
        ("lincs_max_iter", lincs_max_iter),
    ):
        if val is not None and (isinstance(val, bool) or not isinstance(val, int) or val < 1):
            raise ValueError(f"{int_name} must be a positive integer, got {val!r}")
    if lincs_iter is not None and lincs_max_iter is not None and lincs_max_iter < lincs_iter:
        raise ValueError(f"lincs_max_iter ({lincs_max_iter}) must be >= lincs_iter ({lincs_iter})")

    norm_tol: float | None = None
    if lincs_tol is not None:
        if isinstance(lincs_tol, bool):
            raise ValueError(f"lincs_tol must be positive and finite, got {lincs_tol!r}")
        norm_tol = float(lincs_tol)
        if not math.isfinite(norm_tol) or norm_tol <= 0.0:
            raise ValueError(f"lincs_tol must be positive and finite, got {lincs_tol!r}")

    norm_skin: float | None = None
    if verlet_skin is not None:
        if isinstance(verlet_skin, bool):
            raise ValueError(f"verlet_skin must be >= 0.0 and finite, got {verlet_skin!r}")
        norm_skin = float(verlet_skin)
        if not math.isfinite(norm_skin) or norm_skin < 0.0:
            raise ValueError(f"verlet_skin must be >= 0.0 and finite, got {verlet_skin!r}")

    return norm_tol, norm_skin


def format_lincs_and_verlet_lines(
    *,
    lincs_order: int | None = None,
    lincs_iter: int | None = None,
    lincs_max_iter: int | None = None,
    lincs_tol: float | None = None,
    verlet_skin: float | None = None,
) -> str:
    """Format non-None optional LINCS and Verlet skin [MD] lines."""
    lines = []
    for key, val in (
        ("lincs_order", lincs_order),
        ("lincs_iter", lincs_iter),
        ("lincs_max_iter", lincs_max_iter),
        ("lincs_tol", lincs_tol),
        ("verlet_skin", verlet_skin),
    ):
        if val is not None:
            lines.append(f"{key:<26}{val}\n")
    return "".join(lines)


def onoff(val: bool) -> str:
    """Convert boolean to 'on'/'off' string."""
    return "on" if val else "off"


def format_gcmc_section(
    *,
    center: tuple[float, float, float] | list[float],
    radius_A: float = 6.0,
    water_model: str = "TIP3P",
    adams_b: float | None = None,
    cycle_interval: int = 100,
    trials_per_cycle: int = 10,
    n_ghost: int = 64,
    n_init_active: int = 0,
    gcmc_seed: int = 42,
) -> str:
    """Render a canonical unified ``[GCMC]`` section for Fortran ``q6``."""
    if len(center) != 3:
        raise ValueError(f"GCMC center must have 3 coordinates, got {center!r}")
    cx, cy, cz = (float(center[0]), float(center[1]), float(center[2]))
    wm = str(water_model).strip().upper()
    if wm not in {"TIP3P", "OPC3"}:
        wm = "OPC3" if wm.startswith("OPC") else "TIP3P"
    b_line = f"adams_b                   {float(adams_b):.4f}\n" if adams_b is not None else ""
    return (
        "[GCMC]\n"
        "gcmc                      on\n"
        f"center                    {cx:.3f} {cy:.3f} {cz:.3f}\n"
        f"radius                    {float(radius_A):.3f}\n"
        f"water_model               {wm}\n"
        f"{b_line}"
        f"cycle_interval            {int(cycle_interval)}\n"
        f"trials_per_cycle          {int(trials_per_cycle)}\n"
        f"n_ghost                   {int(n_ghost)}\n"
        f"n_init_active             {int(n_init_active)}\n"
        f"gcmc_seed                 {int(gcmc_seed)}\n"
    )


def render_md_input(
    params: MDParameters,
    lambda1: str,
    lambda2: str,
    trajectory_file: str | None,
    final_file: str,
    distance_restraints: str = "",
    sequence_restraints: str = "",
    wall_restraints: str = "",
    restart_file: str | None = None,
    energy_file: str | None = None,
    is_eq1: bool = False,
    lambda_scaling: str | None = None,
    foreign_lambdas: list[str] | None = None,
    foreign_hamiltonian_mode: str = "correction",
    gcmc_section: str | None = None,
) -> str:
    """Render an MD input file from parameters.

    Args:
        params: MD simulation parameters
        lambda1: First lambda value (e.g., "0.500" or "FLOAT_LAMBDA1")
        lambda2: Second lambda value (e.g., "0.500" or "FLOAT_LAMBDA2")
        trajectory_file: Trajectory output filename (e.g., "eq1.dcd"). When
            ``None``, write interval 0 and omit the trajectory entry from
            ``[files]`` so Q does not create a DCD.
        final_file: Final restart filename (e.g., "eq1.re")
        distance_restraints: Pre-formatted distance restraints section
        sequence_restraints: Pre-formatted sequence restraints section
        wall_restraints: Pre-formatted wall restraints section (for counter-ions)
        restart_file: Restart input filename (None for eq1)
        energy_file: Energy output filename (None for equilibration)
        is_eq1: True for eq1.inp which has random_seed and initial_temperature
        lambda_scaling: Pre-formatted [lambda_scaling] body for the non-equilibrium
            switching runs (scaling_parameter/L_sigmoid). Omitted when None.
        foreign_lambdas: State-2 target weights for exact cross-window work.
            Used by nonlinear soft-core BAR.
        foreign_hamiltonian_mode: ``correction`` for production, ``direct`` for
            complete target-H reevaluation, or ``validate`` to compare both.

    Returns:
        Complete .inp file content as string
    """
    # Pre-build optional sections (empty string = omitted from output).
    # The template literal below is written flush-left so the rendered output
    # carries no leading whitespace regardless of how multi-line restraint
    # sections are passed in.
    if is_eq1:
        seed_tok = params.random_seed if params.random_seed is not None else "SEED_VAR"
        equilibration_start = f"random_seed               {seed_tok}\ninitial_temperature       1\n"
    elif params.random_seed is not None:
        equilibration_start = f"random_seed               {params.random_seed}\n"
    else:
        equilibration_start = ""

    minimization_settings = (
        (
            f"minimize                  on\n"
            f"max_minimize_steps        {params.max_minimize_steps}\n"
            f"minimize_tolerance        {params.minimize_tolerance}\n"
            f"minimize_step_size        {params.minimize_step_size}\n"
            + ("minimize_freeze_qatoms    on\n" if params.minimize_freeze_qatoms else "")
        )
        if params.minimize
        else ""
    )

    energy_interval = (
        f"energy                    {params.interval_energy}\n" if params.interval_energy is not None else ""
    )
    energy_final_setting = "energy_final              on\n" if params.energy_final else ""

    restart_file_name = f"restart                   {restart_file}\n" if restart_file else ""
    energy_file_name = f"energy                    {energy_file}\n" if energy_file else ""
    trajectory_interval = params.interval_trajectory if trajectory_file else 0
    trajectory_file_name = (
        f"trajectory                {trajectory_file}\n" if trajectory_file else ""
    )

    lambda_scaling_section = f"\n[lambda_scaling]\n{lambda_scaling}\n" if lambda_scaling else ""
    foreign_lambdas_section = (
        "\n[foreign_lambdas]\n" + "\n".join(foreign_lambdas) + "\n" if foreign_lambdas else ""
    )
    if foreign_lambdas and foreign_hamiltonian_mode not in {"correction", "direct", "validate"}:
        raise ValueError(f"unsupported foreign Hamiltonian mode: {foreign_hamiltonian_mode}")
    foreign_mode_setting = (
        f"foreign_hamiltonian_mode  {foreign_hamiltonian_mode}\n" if foreign_lambdas else ""
    )
    thermostat_setting = (
        f"thermostat                {params.thermostat}\n"
        if params.thermostat is not None
        else ""
    )
    if params.excluded_thermostat is not None:
        excl_thermostat = params.excluded_thermostat
    elif params.stepsize > 2.0:
        excl_thermostat = "separate" if params.thermostat == "csvr" else "none"
    else:
        excl_thermostat = None
    excluded_thermostat_setting = (
        f"excluded_thermostat       {excl_thermostat}\n"
        if excl_thermostat is not None
        else ""
    )
    hmr_setting = f"hmr_mass                  {params.hmr_mass}\n" if params.hmr_mass > 0.0 else ""
    hmr_qatoms_setting = "hmr_qatoms                on\n" if params.hmr_qatoms else ""
    fast_nonbond_setting = (
        f"fast_nonbond              {params.fast_nonbond}\n"
        if params.fast_nonbond is not None
        else ""
    )
    nb_precision_setting = (
        f"nb_precision              {params.nb_precision}\n"
        if params.nb_precision is not None
        else ""
    )
    lincs_verlet_setting = format_lincs_and_verlet_lines(
        lincs_order=params.lincs_order,
        lincs_iter=params.lincs_iter,
        lincs_max_iter=params.lincs_max_iter,
        lincs_tol=params.lincs_tol,
        verlet_skin=params.verlet_skin,
    )
    polarization_window_setting = (
        f"polarization_window_steps {params.polarization_window_steps}\n"
        if params.polarization_window_steps is not None
        else ""
    )
    freeze_exterior_excluded_setting = (
        f"freeze_exterior_excluded  {onoff(params.freeze_exterior_excluded)}\n"
        if params.freeze_exterior_excluded is not None
        else ""
    )
    excluded_force_setting = (
        f"excluded_force            {params.excluded_force}\n"
        if params.excluded_force is not None
        else ""
    )
    resolved_gcmc_section = gcmc_section
    if resolved_gcmc_section is None and params.gcmc:
        resolved_gcmc_section = format_gcmc_section(
            center=params.gcmc_center if params.gcmc_center is not None else (0.0, 0.0, 0.0),
            radius_A=params.gcmc_radius,
            water_model=params.gcmc_water_model,
            adams_b=params.gcmc_adams_b,
            cycle_interval=params.gcmc_interval,
            trials_per_cycle=params.gcmc_trials,
            n_ghost=params.gcmc_ghost_waters,
            n_init_active=params.gcmc_init_active,
            gcmc_seed=params.gcmc_seed,
        )
    gcmc_block = f"\n{resolved_gcmc_section.rstrip()}\n" if resolved_gcmc_section else ""

    return f"""\
[MD]
steps                     {params.steps}
stepsize                  {params.stepsize}
temperature               {params.temperature}
bath_coupling             {params.bath_coupling}
{equilibration_start}\
constrain_solvent         {onoff(params.constrain_solvent)}
constrain_hydrogens       {onoff(params.constrain_hydrogens)}
constrain_solute          {onoff(params.constrain_solute)}
constraint_algorithm      {params.constraint_algorithm}
lrf                       {onoff(params.lrf)}
separate_scaling          {onoff(params.separate_scaling)}
{thermostat_setting}\
{excluded_thermostat_setting}\
{hmr_setting}\
{hmr_qatoms_setting}\
{fast_nonbond_setting}\
{nb_precision_setting}\
{lincs_verlet_setting}\
{foreign_mode_setting}\
{minimization_settings}\

[cut-offs]
solute_solvent            {params.cutoff_solute_solvent}
solute_solute             {params.cutoff_solute_solute}
solvent_solvent           {params.cutoff_solvent_solvent}
q_atom                    {params.cutoff_q_atom}
lrf                       {params.cutoff_lrf}

[sphere]
shell_force               {params.shell_force}
shell_radius              {params.shell_radius}
{freeze_exterior_excluded_setting}\
{excluded_force_setting}\

[solvent]
radial_force              {params.radial_force}
polarization              {onoff(params.polarization)}
polarization_force        {params.polarization_force}
{polarization_window_setting}

[intervals]
output                    {params.interval_output}
{energy_interval}\
{energy_final_setting}\
trajectory                {trajectory_interval}
non_bond                  {params.interval_non_bond}

[files]
topology                  {params.topology}
{trajectory_file_name}\
{restart_file_name}\
{energy_file_name}\
final                     {final_file}
fep                       {params.fep_file}

[trajectory_atoms]
not excluded

[lambdas]
{lambda1} {lambda2}
{foreign_lambdas_section}
[sequence_restraints]
{sequence_restraints}

[distance_restraints]
{distance_restraints}

[wall_restraints]
{wall_restraints}
{lambda_scaling_section}{gcmc_block}"""
