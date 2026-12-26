import contextlib
import glob
import math
import os
import re
import stat
from dataclasses import replace as dc_replace
from itertools import zip_longest
from pathlib import Path
from typing import Literal, Optional, Sequence, Union

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors

from .CLI.parser_base import parse_sphere_center
from .CLI.utils import handle_cysbonds, parse_restraint_method
from .counter_ions import minimize_coulomb_on_sphere
from .forcefields import get_forcefield, get_water_model, list_forcefields
from .functions import COG, overlapping_pairs
from .IO import QprepError, get_lambdas as _shared_get_lambdas, qprep_error_check, replace, run_qprep
from .logger import logger
from .pdb_utils import (
    calculate_distance,
    filter_out_of_sphere_fragments,
    pdb_parse_in,
    pdb_parse_out,
    read_pdb_to_dataframe,
    reindex_pdb_residues,
    rm_HOH_clash_NN,
    shift_from_ligand_collision,
)
from .provenance import copy_with_provenance, is_comment, provenance_header
from .settings.settings import (
    CLUSTER_DICT,
    CONFIGS,
    format_slurm_time_block,
    quote_shell_assignment_or_cmd,
    resolve_io_options,
)
from .templates import (
    QprepFEPParameters,
    derive_window_seed,
    format_energy_files,
    get_equilibration_configs,
    get_neq_endpoint_config,
    get_production_config,
    render_md_input,
    render_qfep_input,
    render_qprep_fep_input,
)
from .templates.run_local import LocalRunConfig, render_local_run
from .templates.sections import (
    format_distance_restraints,
    format_sequence_restraint,
    format_water_restraint,
)

WATER_ATOM_TYPES = {
    ff_id: get_water_model(get_forcefield(ff_id).water_model).atom_types
    for ff_id in list_forcefields("qligfep")
}

_DEFAULT_WATER_MODEL = get_water_model("TIP3P_JC")
TIP3P_CHARGE_O = _DEFAULT_WATER_MODEL.q_O
TIP3P_CHARGE_H = _DEFAULT_WATER_MODEL.q_H

QPREP_MISSING_PARAM_PATTERN = re.compile(
    r"missing improper|missing torsion|missing bond|missing angle|not found|>{5}\s*ERROR|missing parameters",
    re.IGNORECASE,
)


def check_qprep_missing_parameters(qprep_out_path: Union[str, Path], ff_name: str = "") -> None:
    """Fail hard if a ``qprep`` output file reports missing parameters or fatal errors."""
    out_path = Path(qprep_out_path)
    text = out_path.read_text(encoding="utf-8", errors="replace")
    bad_lines = [line.strip() for line in text.splitlines() if QPREP_MISSING_PARAM_PATTERN.search(line)]
    if bad_lines:
        ff_hint = f" ({ff_name})" if ff_name else ""
        summary = "\n".join(bad_lines[:20])
        logger.error(
            f"Found {len(bad_lines)} missing-parameter/error line(s) in {out_path}{ff_hint}:\n{summary}"
        )
        raise QprepError(
            f"qprep reported missing parameters or errors in {out_path}{ff_hint}:\n{summary}"
        )


def _format_fep_atom_type(parts: Sequence[str], vdw_rule: str = "arithmetic") -> str:
    """Format one ``.prm`` ``[atom_types]`` row into a Q FEP ``[atom_types]`` line.

    Arithmetic (``R*1 R*2 eps1 R*3 eps2&3 mass``) and geometric
    (``A1 A2 B1 A3 B2&3 mass``) ``.prm`` rows both place non-bonded parameters
    in columns ``(1, 3)``, 1-4 parameters in ``(4, 5)``, and mass in ``6``.
    Fields shorter than 10 characters keep fixed 10-char padding for golden parity;
    longer high-precision fields (e.g. OpenFF v2 / OPC3) receive a trailing space so
    adjacent columns never concatenate in Fortran list-directed reads.
    """
    if len(parts) < 7:
        raise ValueError(f"Expected >= 7 columns in [atom_types] row, got {parts!r}")
    _ = vdw_rule
    cols = (parts[0], parts[1], parts[3], "0", "0", parts[4], parts[5], parts[6])
    return "".join(f"{val:10}" if len(val) < 10 else f"{val} " for val in cols)


def zero_lj_atom_types(fep_vdw) -> set[str]:
    """Names of FEP [atom_types] entries without a Lennard-Jones wall (R* or epsilon zero)."""
    zero = {"DUM"}
    for line in fep_vdw:
        name, r_star, epsilon = line.split()[:3]
        if float(r_star) == 0.0 or float(epsilon) == 0.0:
            zero.add(name)
    return zero


def nonlinear_softcore_activation(
    change_vdw,
    zero_lj_types=("DUM",),
    charges=None,
) -> dict[int, tuple[int, int]]:
    """Map endpoint atom types (and optional partial charges) to real-state nonlinear softcore flags.

    A state is enabled when its atom is real (has LJ wall or non-zero charge) and the
    other endpoint is dummy (zero LJ and zero charge, or ``DUM`` when charges are omitted),
    or when its atom has a Lennard-Jones wall that the other endpoint lacks (e.g. a carbon
    turning into a charged, zero-LJ hydrogen). An atom with zero LJ and zero charge in a
    state is a dummy in that state and never enabled.
    """
    charge_map: dict[int, tuple[float, float]] = {}
    if charges is not None:
        if isinstance(charges, dict):
            charge_map = {int(k): (float(v[0]), float(v[1])) for k, v in charges.items()}
        else:
            for row in charges:
                charge_map[int(row[0])] = (float(row[1]), float(row[2]))

    activation = {}
    for q_idx, type_s1, type_s2 in change_vdw:
        idx = int(q_idx)
        wall_s1, wall_s2 = type_s1 not in zero_lj_types, type_s2 not in zero_lj_types
        if charges is not None and idx in charge_map:
            q1, q2 = charge_map[idx]
            dum_s1 = (not wall_s1) and abs(q1) < 1e-12
            dum_s2 = (not wall_s2) and abs(q2) < 1e-12
            real_s1, real_s2 = not dum_s1, not dum_s2
        else:
            real_s1, real_s2 = type_s1 != "DUM", type_s2 != "DUM"
        activation[idx] = (
            int((real_s1 and not real_s2) or (wall_s1 and not wall_s2)),
            int((real_s2 and not real_s1) or (wall_s2 and not wall_s1)),
        )
    return activation


def adjacent_state2_lambdas(lambda1: str, lambda2: str, lambdas: list[str]) -> list[str]:
    """Return previous/current/next state-2 weights for a two-state schedule."""
    pairs = list(zip(lambdas, reversed(lambdas)))
    try:
        index = pairs.index((lambda1, lambda2))
    except ValueError as exc:
        raise ValueError(f"lambda pair {(lambda1, lambda2)} is absent from the FEP schedule") from exc
    return [pairs[i][1] for i in range(max(0, index - 1), min(len(pairs), index + 2))]


CHLORIDE_NAME = {
    ff_id: get_forcefield(ff_id).ion_names["Cl-"]
    for ff_id in list_forcefields("qligfep")
    if "Cl-" in get_forcefield(ff_id).ion_names
}

# Residue name for the co-alchemical counter-water. Must not be HOH, since
# qprep treats HOH as solvent and the counter-water needs to be a solute.
COUNTER_WATER_RESNAME = "CWT"

# Applied only when --production is used without an explicit --clean list.
PRODUCTION_CLEANUP = ("en", "re", "dualtop.top")


def lrf_required_for_edge(same_charge: "bool | None") -> bool:
    """Whether this edge must run with LRF on.

    A charge-changing edge (``same_charge`` is False) changes the in-sphere net charge, whose
    long-range (~1/r) Coulomb a bare cutoff truncates — adding a large, state-dependent artifact
    that the post-hoc finite-sphere Born correction cannot remove (it is not the continuum
    ``-C*Q**2`` monopole term; it is a cutoff-truncation error). LRF (reaction field) restores the
    long-range interaction. Neutral edges (``same_charge`` True) cancel between states and are fine
    with a plain cutoff, so the configured default is kept.
    """
    return same_charge is False


def normalize_sphere_radius(radius: Union[str, float, int]) -> str:
    """Validate and normalize a simulation sphere radius in Ångström to string."""
    val = float(radius)
    if not math.isfinite(val) or val <= 0.0:
        raise ValueError(f"Simulation sphere radius must be positive and finite, got {radius!r}")
    return str(int(val)) if val.is_integer() else f"{val:g}"


def validate_per_leg_radii(
    protein_radius: Union[str, float, int],
    water_radius: Optional[Union[str, float, int]],
    same_charge: Optional[bool],
    edge_label: str = "",
) -> str:
    """Validate and return the water-leg radius against the protein-leg radius.

    Neutral edges (``same_charge`` True or unknown at CLI time) may use a smaller
    water-leg radius (e.g. 20 Å vs 25 Å). Charge-changing edges (``same_charge is False``)
    must use the same sphere radius in both legs; mismatched radii raise ``ValueError``.
    """
    prot_str = normalize_sphere_radius(protein_radius)
    if water_radius is None:
        return prot_str
    water_str = normalize_sphere_radius(water_radius)
    if same_charge is False and abs(float(water_str) - float(prot_str)) > 1e-6:
        edge_info = f" ({edge_label})" if edge_label else ""
        raise ValueError(
            f"Mismatched water_radius ({water_str} A) and protein sphereradius ({prot_str} A) "
            f"are not allowed for charge-changing edge{edge_info}: use the same radius in both legs."
        )
    return water_str


def _is_hydrogen_atom(atom_name: str, element_symbol: str) -> bool:
    elem = str(element_symbol).strip().upper()
    if elem:
        return elem in {"H", "D"}
    name = str(atom_name).strip().lstrip("0123456789").upper()
    return name.startswith("H")


def extract_ligand_heavy_coords(
    pdb_path: Union[str, Path],
    residue_names: Optional[tuple[str, ...]] = ("LIG", "LID"),
) -> np.ndarray:
    """Return ``(N, 3)`` heavy-atom coordinates for ligand residues in a PDB file."""
    df = read_pdb_to_dataframe(pdb_path)
    if df.empty:
        return np.empty((0, 3), dtype=float)
    if residue_names is not None:
        df = df[df["residue_name"].isin(residue_names)]
    else:
        df = df[~df["residue_name"].isin(["HOH", "SOD", "CLA", "NA", "CL", "CWT"])]
    if df.empty:
        return np.empty((0, 3), dtype=float)
    heavy_mask = [
        not _is_hydrogen_atom(atom_name, elem)
        for atom_name, elem in zip(df["atom_name"], df["element_symbol"])
    ]
    heavy_df = df.loc[heavy_mask]
    if heavy_df.empty:
        return np.empty((0, 3), dtype=float)
    return heavy_df[["x", "y", "z"]].to_numpy(dtype=float)


def validate_ligand_shell_clearance(
    ligand_coords,
    cog,
    shell_radius: Union[str, float, int],
    cutoff: float = 10.0,
    margin: float = 2.0,
    label: str = "",
) -> float:
    """Assert min distance from any ligand heavy atom to the restrained water shell >= cutoff + margin.

    Args:
        ligand_coords: ``(N, 3)`` coordinate array or sequence of coordinate arrays.
        cog: 3D coordinates of the simulation sphere center.
        shell_radius: Inner radius of the restrained boundary shell (Å).
        cutoff: Non-bonded solute-solvent cutoff (Å; default 10.0).
        margin: Minimum clearance buffer beyond ``cutoff`` (Å; default 2.0).
        label: Optional context label included in error messages.

    Returns:
        Minimum clearance in Å (``shell_radius - max_heavy_distance_from_cog``).
    """
    arrays = (
        [np.asarray(ligand_coords, dtype=float)]
        if isinstance(ligand_coords, np.ndarray)
        else [np.asarray(arr, dtype=float) for arr in ligand_coords]
    )
    non_empty = [arr.reshape(-1, 3) for arr in arrays if arr.size > 0]
    if not non_empty:
        raise ValueError("No ligand heavy atoms found to validate shell clearance.")
    coords = np.vstack(non_empty)
    center = np.asarray(cog, dtype=float).reshape(3)
    max_dist = float(np.linalg.norm(coords - center, axis=1).max())
    shell_r = float(shell_radius)
    min_clearance = shell_r - max_dist
    required = float(cutoff) + float(margin)
    if min_clearance < required - 1e-9:
        ctx = f" for {label}" if label else ""
        raise ValueError(
            f"Minimum distance from ligand heavy atoms to the restrained water shell{ctx} is "
            f"{min_clearance:.2f} A (shell_radius={shell_r:g} A, max_ligand_radius={max_dist:.2f} A), "
            f"which is less than cutoff + {float(margin):g} A ({required:.2f} A)."
        )
    return min_clearance



def cleanup_command(suffixes) -> str:
    """Shell line deleting ``*<suffix>`` files, skipping patterns with no match.

    The run scripts use ``set -e``; a bare ``rm -r *dcd`` fails when trajectories
    are disabled, which marked completed replicates as FAILED.
    """
    patterns = " ".join("*" + x for x in suffixes)
    return f'for f in {patterns}; do [ -e "$f" ] && rm -r -- "$f"; done; true\n'

def _parse_cysbond_endpoint(token: str) -> tuple[int, str]:
    """Parse a ``[chain]resseq:atom`` disulfide endpoint into ``(int(resseq), atom)``."""
    res_part, at_part = token.split(":", 1)
    m = re.fullmatch(r"[A-Za-z]?(\d+)", res_part.strip())
    if m is None:
        raise ValueError(f"Invalid disulfide residue descriptor: {token!r}")
    return int(m.group(1)), at_part.strip()


class QligFEP:
    """
    Create dual topology FEP files based on two ligands.

    Note on ``parallel_chains`` (``--start 0.5``): running the ``lambda -> 1`` and
    ``lambda -> 0`` branches concurrently is statistically equivalent to sequential
    execution, and bitwise identical only if each chain keeps the same MPI rank count.
    """

    hmr_qatoms: bool = False

    def __init__(
        self,
        lig1: str,
        lig2: str,
        FF: str,
        system: str,
        cluster: str = "TETRA",
        sphereradius: Union[str, float, int] = "25",
        water_radius: Optional[Union[str, float, int]] = None,
        cysbond: str = "none",
        start: Literal["0.0", "0.5"] = "0.0",
        temperature: str = "298",
        replicates: str = "10",
        sampling: Literal["sigmoidal", "linear", "exponential", "reverse_exponential", "custom"] = "sigmoidal",
        lambda_file: Optional[str] = None,
        timestep: Literal["1fs", "2fs", "3fs", "4fs"] = "2fs",
        to_clean: Optional[list[str]] = None,
        water_thresh: Union[float, int] = 1.4,
        dr_force: float = 0.5,
        random_state: Optional[int] = 42,
        wath_ligand_only: bool = False,
        neq: bool = False,
        neq_reps: int = 5,
        neq_steps: int = 50000,
        neq_eq_steps: int = 1000,
        neq_relax_steps: int = 5000,
        neq_L: float = 8.0,
        neq_schedule: Literal["sigmoidal", "linear"] = "sigmoidal",
        protein_charge: Optional[int] = None,
        charge_method: str = "ion_match",
        minimize: bool = False,
        production: bool = False,
        softcore_method: str = "standard",
        hmr_mass: float = 0.0,
        hmr_qatoms: bool = False,
        fast_nonbond: Optional[Literal["on", "off"]] = None,
        nb_precision: Optional[Literal["double", "mixed"]] = None,
        thermostat: Optional[Literal["berendsen", "csvr"]] = None,
        tau_t: Optional[float] = None,
        compact_outputs: Optional[bool] = None,
        scratch_dir: Optional[str] = None,
        parallel_chains: bool = False,
        sphere_center: Optional[Union[str, Sequence[float]]] = None,
    ):
        if timestep not in {"1fs", "2fs", "3fs", "4fs"}:
            raise ValueError(f"Unsupported timestep: {timestep!r}")
        if hmr_mass < 0.0:
            raise ValueError(f"hmr_mass must be >= 0.0, got {hmr_mass}")
        if timestep in {"3fs", "4fs"} and hmr_mass <= 0.0:
            raise ValueError(f"timestep={timestep!r} requires hmr_mass > 0.0 (e.g. 2.5 for 3fs, 3.024 for 4fs)")
        if fast_nonbond is not None and fast_nonbond not in {"on", "off"}:
            raise ValueError(f"Unsupported fast_nonbond: {fast_nonbond!r}")
        if nb_precision is not None and nb_precision not in {"double", "mixed"}:
            raise ValueError(f"Unsupported nb_precision: {nb_precision!r}")
        if thermostat is not None:
            thermostat = thermostat.strip().lower()
            if thermostat not in {"berendsen", "csvr"}:
                raise ValueError(f"Unsupported thermostat: {thermostat!r}")
        if tau_t is not None:
            tau_t = float(tau_t)
            if not math.isfinite(tau_t) or tau_t <= 0.0:
                raise ValueError(f"tau_t must be positive and finite, got {tau_t!r}")
        if fast_nonbond == "on" and nb_precision is None:
            nb_precision = "double"
        self.timestep = timestep
        self.hmr_mass = float(hmr_mass)
        self.hmr_qatoms = bool(hmr_qatoms)
        self.fast_nonbond = fast_nonbond
        self.nb_precision = nb_precision
        self.thermostat = thermostat
        self.tau_t = tau_t
        self.random_state = random_state
        self.compact_outputs = compact_outputs
        self.scratch_dir = scratch_dir
        self.minimize = minimize
        self.production = production
        if softcore_method not in {"standard", "beutler", "gapsys"}:
            raise ValueError(f"Unsupported softcore method: {softcore_method}")
        self.softcore_method = softcore_method
        self._charge_changing_nonlinear: bool = False
        self.lig1 = lig1
        self.lig2 = lig2
        self.FF = FF
        self._ff_spec = get_forcefield(FF)
        self.lib_file, self.prm_file = str(self._ff_spec.lib), str(self._ff_spec.prm)
        self._water_model = get_water_model(self._ff_spec.water_model)
        self.system = system
        self.rootdir = os.getcwd()
        self.cluster = cluster
        self.protein_radius = normalize_sphere_radius(sphereradius)
        self.water_radius = normalize_sphere_radius(water_radius) if water_radius is not None else None
        self.sphereradius = (
            self.water_radius if (self.system == "water" and self.water_radius is not None) else self.protein_radius
        )
        self.sphere_center = parse_sphere_center(sphere_center)
        self.cysbond = cysbond
        self.start = "1" if start == "0.0" else start
        if parallel_chains and self.start != "0.5" and not neq:
            raise ValueError("parallel_chains=True requires start='0.5'")
        self.parallel_chains = bool(parallel_chains)
        self.include = ["ATOM", "HETATM"]
        self.temperature = temperature
        self.replicates = replicates
        if sampling == "custom" and not lambda_file:
            raise ValueError("sampling='custom' requires lambda_file")
        self.sampling = sampling
        self.lambda_file = lambda_file
        if to_clean is not None:
            self.to_clean = list(to_clean)
        elif self.production:
            self.to_clean = list(PRODUCTION_CLEANUP)
        else:
            self.to_clean = None
        self.water_thresh = water_thresh
        self.dr_force = dr_force  # dr for distance restraint
        self.wath_ligand_only = wath_ligand_only
        self.neq = neq
        self.neq_reps = neq_reps
        self.neq_steps = neq_steps
        self.neq_eq_steps = neq_eq_steps
        self.neq_relax_steps = neq_relax_steps
        self.neq_L = neq_L
        self.neq_schedule = neq_schedule
        if self.neq and self.cluster in ("LOCAL", "LOCALP"):
            # NEQ setups are generated from the SLURM run_neq.sh template, which needs the
            # qdynp/qdyn engine paths that only the cluster profiles carry; there is no local NEQ runner.
            raise ValueError(
                f"--neq is not supported on cluster '{self.cluster}': the {self.cluster} profile "
                "does not define QDYN_NEQ. Use a SLURM cluster profile for non-equilibrium setups."
            )
        # Temporary until flag is here
        self.ABS = False  # True
        self.ABS_waters = []
        self.write_dir = None
        self.pdb_fname = f"{self.lig1}_{self.lig2}.pdb"
        self.seeds = self.set_seeds(random_state)
        self._window_seed_base = int(random_state) if random_state is not None else int(self.seeds[0])
        self.n_counter_ions = 0
        # counter ion type to neutralized charge-changing perturbations (e.g., SOD or CLA)
        self.ion_type = None
        self.protein_charge = protein_charge
        valid_charge_methods = ("none", "ion_match", "coalchemical_water")
        if charge_method not in valid_charge_methods:
            raise ValueError(f"charge_method={charge_method!r} not in {valid_charge_methods}")
        self.charge_method = charge_method
        # Populated by read_files() once formal charges are known.
        self.same_charge: Optional[bool] = None
        # Co-alchemical water state, populated by place_counter_water() when
        # charge_method == "coalchemical_water". Each entry is a dict with
        # keys "topology_indices" (3 ints) and "qatoms" (3 Q-atom descriptors).
        self.counter_water_atoms: list = []
        # VdW lines for ion + water atom types, written into the FEP file.
        self.counter_ion_vdw: list = []

        if self.system == "protein":
            # Get last atom and residue from complexfile!
            txt_lines = Path("protein.pdb").read_text().splitlines()
            for line in reversed(txt_lines):
                if line.startswith("ATOM") or line.startswith("HETATM"):
                    try:
                        resnr = int(line[22:26])
                        atnr = int(line[6:11])
                    except (IndexError, ValueError):
                        continue
                    break
            self.residueoffset = resnr
            self.atomoffset = atnr
            # NOTE: atomoffset is updated in `write_FEP_file` as Q might protonate
            # amino acids outside the sphere, making the residue offset incorrect.
        else:
            self.atomoffset = 0
            self.residueoffset = 0

    def _trajectory_output(self, params, filename: str) -> Optional[str]:
        """Configure and return a trajectory filename for an MD input."""
        if self.production:
            params.interval_trajectory = 0
            return None
        return filename

    def set_seeds(self, random_state):
        """Set the seeds for reproduciblity"""
        if random_state is None:
            return np.random.default_rng().integers(0, 32767, size=int(self.replicates))
        rng = np.random.default_rng(random_state)
        return rng.integers(0, 32767, size=int(self.replicates))

    def makedir(self):
        lignames = f"{self.lig1}_{self.lig2}"
        directory = self.rootdir + "/FEP_" + lignames
        if not os.path.exists(directory):
            os.makedirs(directory)

        if not os.path.exists(directory + "/inputfiles"):
            os.makedirs(directory + "/inputfiles")

        self.write_dir = directory
        return directory

    def read_files(self):
        changes_1 = {}
        changes_2 = {}
        charges = []
        atomtypes = []
        merged_molsize = 0

        with open(self.lig1 + ".lib") as infile:
            block = 0
            for line in infile:
                line = line.split()
                if len(line) > 0:
                    if line[0] == "[atoms]":
                        block = 1
                        continue
                    if line[0] == "[bonds]":
                        block = 2

                if block == 1 and len(line) > 0:
                    # construct for FEP file
                    merged_molsize = merged_molsize + 1
                    charges.append([merged_molsize, line[3], "0.000"])
                    atomtypes.append([merged_molsize, line[2], "DUM"])

                if block == 2:
                    break

            molsize_lig1 = len(atomtypes)

        with open(self.lig2 + ".lib") as infile:
            block = 0
            for line in infile:
                line = line.split()
                if len(line) > 0:
                    if line[0] == "[atoms]":
                        block = 1
                        continue
                    if line[0] == "[bonds]":
                        block = 2

                if block == 1 and len(line) > 0:
                    # construct for FEP file
                    merged_molsize = merged_molsize + 1
                    charges.append([merged_molsize, "0.000", line[3]])

                    # adjustments to be made for lib and prm files
                    cnt = 0
                    for i in [line[1], line[2]]:
                        cnt = cnt + 1
                        if self._ff_spec.ligand2_type_rule == "prefix_X":
                            j = "X" + i
                        elif self._ff_spec.ligand2_type_rule == "renumber":
                            match = re.match(r"([a-z]+)([0-9]+)", i, re.I)
                            if match:
                                items = match.groups()
                                j = str(items[0]) + str(int(items[1]) + int(molsize_lig1))
                            else:
                                j = "X" + i
                        else:
                            raise ValueError(
                                f"Unsupported ligand2_type_rule: {self._ff_spec.ligand2_type_rule!r}"
                            )

                        if cnt == 1:
                            changes_1[i] = j
                        if cnt == 2:
                            if len(j) > 8:
                                raise ValueError(
                                    f"Renamed ligand-2 atom type {j!r} exceeds Q's 8-character limit"
                                )
                            changes_2[i] = j
                            atomtypes.append([merged_molsize, "DUM", j])

        molsize_lig2 = merged_molsize - molsize_lig1

        # Compute formal charges from partial charge sums
        self.charge_lig1 = round(sum(float(c[1]) for c in charges[:molsize_lig1]))
        self.charge_lig2 = round(sum(float(c[2]) for c in charges[molsize_lig1:]))
        self.same_charge = self.charge_lig1 == self.charge_lig2
        if self.water_radius is not None:
            validate_per_leg_radii(
                self.protein_radius,
                self.water_radius,
                self.same_charge,
                edge_label=f"{self.lig1}->{self.lig2}",
            )

        return ([changes_1, changes_2], [charges, atomtypes], [molsize_lig1, molsize_lig2])

    def change_lib(self, replacements, writedir):
        replacements["LIG"] = "LID"
        pattern = re.compile(r"\b(" + "|".join(replacements.keys()) + r")\b")

        with open(self.lig2 + ".lib") as infile:
            file_replaced = []
            for line in infile:
                # Leave comments (e.g. the source's provenance header) untouched.
                line2 = line if is_comment(line) else pattern.sub(lambda x: replacements[x.group()], line)
                file_replaced.append(line2)

        with open(writedir + "/" + self.lig2 + "_renumber.lib", "w") as outfile:
            outfile.write(
                provenance_header(
                    "QligFEP.qligfep.QligFEP.change_lib",
                    details={
                        "Purpose": f"ligand 2 of {self.lig1} -> {self.lig2}, renumbered (LIG -> LID)",
                        "Force field": self.FF,
                    },
                )
            )
            for line in file_replaced:
                outfile.write(line)

        copy_with_provenance(
            self.lig1 + ".lib",
            writedir + "/" + self.lig1 + ".lib",
            "QligFEP.qligfep.QligFEP.change_lib",
            details={"Purpose": f"ligand 1 of {self.lig1} -> {self.lig2} (copied unchanged)"},
        )

    def change_prm(self, replacements, writedir):
        pattern = re.compile(r"\b(" + "|".join(replacements.keys()) + r")\b")
        file1 = glob.glob(self.lig1 + ".prm")[0]
        file2 = glob.glob(self.lig2 + ".prm")[0]
        prm_file = self.prm_file
        prm_merged = {"vdw": [], "bonds": [], "angle": [], "torsion": [], "improper": []}

        for file in [file1, file2]:
            with open(file) as infile:
                block = 0
                for line in infile:
                    if file == file2 and not is_comment(line):
                        line = pattern.sub(lambda x: replacements[x.group()], line)
                    stripped = line.strip()
                    if stripped == "[atom_types]":
                        block = 1
                        continue
                    elif stripped == "[bonds]":
                        block = 2
                        continue
                    elif stripped == "[angles]":
                        block = 3
                        continue
                    elif stripped == "[torsions]":
                        block = 4
                        continue
                    if stripped == "[impropers]":
                        block = 5
                        continue
                    if block == 1:
                        prm_merged["vdw"].append(line)

                    elif block == 2:
                        prm_merged["bonds"].append(line)

                    elif block == 3:
                        prm_merged["angle"].append(line)

                    elif block == 4:
                        prm_merged["torsion"].append(line)

                    elif block == 5:
                        prm_merged["improper"].append(line)

        prm_fname = f"{writedir}/{self.FF}_{self.lig1}_{self.lig2}_merged.prm"
        with open(prm_file) as infile, open(prm_fname, "w") as outfile:
            outfile.write(
                provenance_header(
                    "QligFEP.qligfep.QligFEP.change_prm",
                    details={
                        "Purpose": f"{self.FF} merged with ligand parameters of {self.lig1} and {self.lig2}",
                    },
                )
            )
            for line in infile:
                block = 0
                outfile.write(line)
                if len(line) > 1:
                    if line == "! Ligand vdW parameters\n":
                        block = 1
                    elif line == "! Ligand bond parameters\n":
                        block = 2
                    elif line == "! Ligand angle parameters\n":
                        block = 3
                    elif line == "! Ligand torsion parameters\n":
                        block = 4
                    elif line == "! Ligand improper parameters\n":
                        block = 5
                # Read the parameters in from file and store them
                if block == 1:
                    for line in prm_merged["vdw"]:
                        outfile.write(line)

                elif block == 2:
                    for line in prm_merged["bonds"]:
                        outfile.write(line)
                elif block == 3:
                    for line in prm_merged["angle"]:
                        outfile.write(line)
                elif block == 4:
                    for line in prm_merged["torsion"]:
                        outfile.write(line)

                elif block == 5:
                    for line in prm_merged["improper"]:
                        outfile.write(line)

        # AND return the vdW list for the FEP file
        FEP_vdw = []
        for line in prm_merged["vdw"]:
            stripped = line.strip()
            if stripped and not stripped.startswith(("!", "*")):
                parts = stripped.split()
                if len(parts) >= 7:
                    FEP_vdw.append(_format_fep_atom_type(parts, vdw_rule=self._ff_spec.vdw_rule))
        return FEP_vdw

    def write_FEP_file(
        self, change_charges, change_vdw, FEP_vdw, writedir, lig_size1, lig_size2, softcore_method=None
    ):
        if softcore_method is None:
            softcore_method = self.softcore_method
        if softcore_method not in {"standard", "beutler", "gapsys"}:
            raise ValueError(f"Unsupported softcore method: {softcore_method}")
        self.softcore_method = softcore_method
        lig_size1 = int(lig_size1)
        lig_size2 = int(lig_size2)
        lig_tot = lig_size1 + lig_size2
        exclude_residues = list(dict.fromkeys(["HOH", self._water_model.resname, "LIG", "LID", COUNTER_WATER_RESNAME]))
        if self.system == "water" and self.n_counter_ions > 0 and self.ion_type:
            # Method 1 (real ion in water leg) excludes the ion residue too.
            exclude_residues.append(self.ion_type)
        self.atomoffset = (
            read_pdb_to_dataframe(Path(writedir) / "top_p.pdb")
            .query("~residue_name.isin(@exclude_residues)")
            .shape[0]
        )

        net_s1 = sum(float(c[1]) for c in change_charges)
        net_s2 = sum(float(c[2]) for c in change_charges)
        if self.counter_water_atoms:
            for cw in self.counter_water_atoms:
                for qatom in cw["qatoms"]:
                    net_s1 += float(qatom["charge_s1"])
                    net_s2 += float(qatom["charge_s2"])
        self._charge_changing_nonlinear = (
            softcore_method in {"gapsys", "beutler"} and abs(net_s1 - net_s2) > 1e-2
        )

        # Counter-water Q-atom topology indices (3 per counter-water). Empty
        # unless place_counter_water() populated them (Method 3 only).
        cw_topo_indices = []
        if self.counter_water_atoms:
            for cw in self.counter_water_atoms:
                cw_topo_indices.extend(cw["topology_indices"])

        with open(writedir + "/FEP1.fep", "w") as outfile:
            total_atoms = len(change_charges)
            outfile.write("!info: " + self.lig1 + " --> " + self.lig2 + "\n")
            outfile.write("[FEP]\n")
            outfile.write("states 2\n")
            # Legacy methods interpret [softcore] values as desired maximum LJ
            # energies. Nonlinear softcore uses explicit 0/1 activation flags instead.
            outfile.write(
                f"softcore_use_max_potential {'off' if softcore_method in {'gapsys', 'beutler'} else 'on'}\n"
            )
            if softcore_method != "standard":
                outfile.write(f"softcore_method {softcore_method}\n")
            outfile.write("\n")

            # defining the atom order taken user given offset into account
            outfile.write("[atoms]\n")
            for i in range(1, total_atoms + 1):
                outfile.write(f"{str(i):5}{str(i + self.atomoffset):5}\n")
            for idx, topo_idx in enumerate(cw_topo_indices):
                q_idx = total_atoms + 1 + idx
                outfile.write(f"{str(q_idx):5}{str(topo_idx):5}\n")
            outfile.write("\n\n")

            # changing charges
            outfile.write("[change_charges]\n")

            for line in change_charges:
                outfile.write(f"{line[0]:<5}{line[1]:>10}{line[2]:>10}\n")
            if self.counter_water_atoms:
                q_idx = total_atoms
                for cw in self.counter_water_atoms:
                    for qatom in cw["qatoms"]:
                        q_idx += 1
                        outfile.write(f"{q_idx:<5}{qatom['charge_s1']:>10}{qatom['charge_s2']:>10}\n")
            outfile.write("\n\n")

            # add the Q atomtypes
            outfile.write("[atom_types]\n")
            for line in FEP_vdw:
                outfile.write(line + "\n")
            if self.counter_ion_vdw:
                for vdw_line in self.counter_ion_vdw:
                    outfile.write(vdw_line + "\n")

            outfile.write("DUM       0.0000    0.0000    0         0         0.0000    0.0000    1.0080")
            outfile.write("\n\n")

            outfile.write("[softcore]\n")
            if softcore_method in {"gapsys", "beutler"}:
                # Activate the fixed-parameter REAL state while its Hamiltonian
                # weight vanishes. The DUM state has zero LJ/charge and needs no
                # regularization. Derive semantics from [change_atoms], not from
                # ligand-size assumptions, so mixed and counter-water topologies
                # remain correct.
                all_change_vdw = list(change_vdw)
                all_change_charges = list(change_charges)
                all_vdw_lines = list(FEP_vdw) + list(self.counter_ion_vdw)
                if self.counter_water_atoms:
                    q_idx = total_atoms
                    for cw in self.counter_water_atoms:
                        for qatom in cw["qatoms"]:
                            q_idx += 1
                            all_change_vdw.append((q_idx, qatom["type_s1"], qatom["type_s2"]))
                            all_change_charges.append((q_idx, qatom["charge_s1"], qatom["charge_s2"]))
                activation = nonlinear_softcore_activation(
                    all_change_vdw, zero_lj_atom_types(all_vdw_lines), charges=all_change_charges
                )
                for i in range(1, lig_tot + 1):
                    flag_s1, flag_s2 = activation.get(i, (0, 0))
                    outfile.write(f"{i:<5}{flag_s1:>10}{flag_s2:>10}\n")
                if self.counter_water_atoms:
                    q_idx = total_atoms
                    for cw in self.counter_water_atoms:
                        for qatom in cw["qatoms"]:
                            q_idx += 1
                            flag_s1, flag_s2 = activation.get(q_idx, (0, 0))
                            outfile.write(f"{q_idx:<5}{flag_s1:>10}{flag_s2:>10}\n")
            else:
                # Preserve historical, dormant ghost-state orientation exactly.
                for i in range(1, lig_size1 + 1):
                    outfile.write("{:<5}{:>10}{:>10}\n".format(str(i), "0", "20"))

                for i in range(1 + lig_size1, lig_tot + 1):
                    outfile.write("{:<5}{:>10}{:>10}\n".format(str(i), "20", "0"))
                if self.counter_water_atoms:
                    q_idx = total_atoms
                    for cw in self.counter_water_atoms:
                        for qatom in cw["qatoms"]:
                            q_idx += 1
                            outfile.write(
                                "{:<5}{:>10}{:>10}\n".format(
                                    str(q_idx), qatom["softcore_s1"], qatom["softcore_s2"]
                                )
                            )

            outfile.write("\n\n")

            # changing atom types
            outfile.write("[change_atoms]\n")
            for line in change_vdw:
                outfile.write(f"{line[0]:<5}{line[1]:>10}{line[2]:>10}\n")
            if self.counter_water_atoms:
                q_idx = total_atoms
                for cw in self.counter_water_atoms:
                    for qatom in cw["qatoms"]:
                        q_idx += 1
                        outfile.write(f"{q_idx:<5}{qatom['type_s1']:>10}{qatom['type_s2']:>10}\n")

    def merge_pdbs(self, writedir):
        replacements = {}
        replacements["LIG"] = "LID"
        file_replaced = []
        occupied = []
        atnr = self.atomoffset
        with open(self.lig2 + ".pdb") as infile:
            for line in infile:
                if line.split()[0].strip() in self.include:
                    atom1 = pdb_parse_in(line)
                    atom1[4] = "LID"
                    occupied.append((atom1[8], atom1[9], atom1[10]))
                    file_replaced.append(pdb_parse_out(atom1) + "\n")

        protein_contents = ""
        if self.system == "protein":
            with open("protein.pdb") as protfile:
                protein_contents = protfile.read()
            occupied += [
                (a[8], a[9], a[10])
                for a in map(pdb_parse_in, protein_contents.splitlines())
                if isinstance(a, list)
            ]

        with open(f"{self.lig1}.pdb") as ligfile:
            lig1_atoms = [a for a in map(pdb_parse_in, ligfile) if isinstance(a, list)]

        # Lig1 (LIG) is translated as a rigid body so no atom lands on a lig2 (LID) or
        # on other alchemical atom. Q crashes on atoms occupying the exact same space.
        # The previous solution was to apply a fixed 0.001 offset, but this can cause
        # ligand clashes in a few rare cases. This solution is the same, but increments
        # are checked in a while loop so that clashes are fully avoided.
        shift = shift_from_ligand_collision([(a[8], a[9], a[10]) for a in lig1_atoms], occupied)

        with open(f"{writedir}/{self.pdb_fname}", "w") as outfile:
            if protein_contents:
                outfile.write(protein_contents)
                if not protein_contents.endswith("\n"):
                    outfile.write("\n")
            for atom1 in lig1_atoms:
                atnr += 1  # The atoms are not allowed to overlap in Q
                atom1[1] = atom1[1] + self.atomoffset
                atom1[6] = atom1[6] + self.residueoffset
                atom1[8] = atom1[8] + shift
                atom1[9] = atom1[9] + shift
                atom1[10] = atom1[10] + shift
                outfile.write(pdb_parse_out(atom1) + "\n")

            self.residueoffset = self.residueoffset + 2
            resnr = f"{self.residueoffset:4}"
            for line in file_replaced:
                atnr = atnr + 1
                atchange = f"{atnr:5}"
                line = line[0:6] + atchange + line[11:22] + resnr + line[26:]
                outfile.write(line)

    def place_counter_ions(self, writedir: str) -> int:
        """Place counter-ions in the combined PDB to neutralize charge differences.

        Only applicable for water system when ligands have different formal charges.
        Ions are placed on a sphere (radius = sphereradius - 11) centered on the
        ligand COG to maximize separation via Coulomb minimization.

        When protein_charge is provided (via setupFEP), the water leg is set up to
        match the protein leg's total system charge so that electrostatic artifacts
        from the charged sphere cancel in the ddG calculation.

        Args:
            writedir: Directory containing the combined PDB (inputfiles subdirectory).

        Returns:
            Number of counter-ions placed.
        """
        delta_q = self.charge_lig1 - self.charge_lig2
        if delta_q == 0 or self.system != "water":
            return 0
        if self.charge_method != "ion_match":
            return 0

        chloride = self._ff_spec.ion_names.get("Cl-", "CLA")
        sodium = self._ff_spec.ion_names.get("Na+", "SOD")

        if self.protein_charge is not None:
            water_charge = self.charge_lig1 + self.charge_lig2
            ions_charge = self.protein_charge - water_charge
            n_ions = abs(ions_charge)
            self.ion_type = chloride if ions_charge < 0 else sodium
            logger.info(
                f"Matching protein leg charge {self.protein_charge}: "
                f"placing {n_ions} {self.ion_type} ion(s)"
            )
        else:
            n_ions = abs(delta_q)
            self.ion_type = chloride if delta_q > 0 else sodium

        self.n_counter_ions = n_ions

        cog = np.array(self._get_cog_from_water(writedir))
        ion_radius = int(self.sphereradius) - 11
        ion_xyz = minimize_coulomb_on_sphere(n_ions, ion_radius, cog, seed=42)

        # Read existing PDB to get last atom serial and residue number
        pdb_path = Path(writedir) / self.pdb_fname
        pdb_text = pdb_path.read_text()
        last_atnr = 0
        last_resnr = 0
        for line in pdb_text.splitlines():
            if line.startswith(("ATOM", "HETATM")):
                try:
                    last_atnr = max(last_atnr, int(line[6:11]))
                    last_resnr = max(last_resnr, int(line[22:26]))
                except (ValueError, IndexError):
                    continue

        # Append ion ATOM lines to the combined PDB
        with open(pdb_path, "a") as outfile:
            for i in range(n_ions):
                atnr = last_atnr + 1 + i
                resnr = last_resnr + 1 + i
                x, y, z = ion_xyz[i]
                ion_name = self.ion_type
                line = (
                    f"ATOM  {atnr:5d}  {ion_name:<3s} {ion_name:<4s} {resnr:4d}    "
                    f"{x:8.3f}{y:8.3f}{z:8.3f}  0.00  0.00\n"
                )
                outfile.write(line)

        return n_ions

    def place_counter_water(self, writedir: str) -> int:
        """Co-alchemical counter-water placement (Method 3).

        Appends one or more water residues (CWT) to the merged PDB as solute
        atoms. In the FEP, each counter-water oxygen perturbs between a real
        water oxygen and a Na+/Cl- ion, with its two hydrogens perturbing
        between real H and DUM. The net effect is a charge-conserving swap
        across the two FEP endpoints, with no softcore needed (both ends have
        finite VdW for O <-> ion, and the H <-> DUM pair is zero VdW on both
        sides). Must be called BEFORE qprep so the waters become solute atoms.

        Args:
            writedir: Inputfiles directory containing the merged PDB.

        Returns:
            Number of counter-waters placed.
        """
        delta_q = self.charge_lig1 - self.charge_lig2
        if delta_q == 0:
            return 0
        if self.charge_method != "coalchemical_water":
            return 0

        chloride = self._ff_spec.ion_names.get("Cl-", "CLA")
        sodium = self._ff_spec.ion_names.get("Na+", "SOD")
        wm = self._water_model
        water_o, water_h = wm.atom_types
        n_ions = abs(delta_q)

        # Choose state assignment that minimizes absolute system charge at each
        # endpoint. If lig2 has smaller |q|, the ion is "real" in state 1 (lig1
        # endpoint); otherwise it's real in state 2.
        ion_real_in_state1 = abs(self.charge_lig2) <= abs(self.charge_lig1)
        if ion_real_in_state1:
            ion_real_charge = (self.charge_lig2 - self.charge_lig1) / n_ions
        else:
            ion_real_charge = (self.charge_lig1 - self.charge_lig2) / n_ions
        self.ion_type = chloride if ion_real_charge < 0 else sodium
        ion_real_charge = round(ion_real_charge)

        h_sc_real = "1" if self.softcore_method in {"gapsys", "beutler"} else "0"
        if ion_real_in_state1:
            o_qatom = {
                "charge_s1": float(ion_real_charge),
                "charge_s2": wm.q_O,
                "type_s1": self.ion_type,
                "type_s2": water_o,
                "softcore_s1": "0",
                "softcore_s2": "0",
            }
            h_qatom = {
                "charge_s1": 0.0,
                "charge_s2": wm.q_H,
                "type_s1": "DUM",
                "type_s2": water_h,
                "softcore_s1": "0",
                "softcore_s2": h_sc_real,
            }
        else:
            o_qatom = {
                "charge_s1": wm.q_O,
                "charge_s2": float(ion_real_charge),
                "type_s1": water_o,
                "type_s2": self.ion_type,
                "softcore_s1": "0",
                "softcore_s2": "0",
            }
            h_qatom = {
                "charge_s1": wm.q_H,
                "charge_s2": 0.0,
                "type_s1": water_h,
                "type_s2": "DUM",
                "softcore_s1": h_sc_real,
                "softcore_s2": "0",
            }

        vdw_lines = [self._read_vdw_from_ff(self.ion_type), self._read_vdw_from_ff(water_o)]

        with contextlib.suppress(ValueError):
            # Some FFs omit HW from [atom_types] because its VdW is zero.
            vdw_lines.append(self._read_vdw_from_ff(water_h))

        pdb_path = Path(writedir) / self.pdb_fname
        pdb_df = read_pdb_to_dataframe(pdb_path)
        lig_df = pdb_df[pdb_df["residue_name"] == "LIG"]
        if self.sphere_center is not None:
            lig_cog = np.array(self.sphere_center, dtype=float)
        else:
            lig_cog = np.array([lig_df["x"].mean(), lig_df["y"].mean(), lig_df["z"].mean()])

        sphere_r = int(self.sphereradius)
        target_dist = max(sphere_r - 11.0, 10.0)
        if sphere_r - 5.0 - 10.0 < 3.0:
            logger.warning(
                f"Sphere radius {sphere_r}A is narrow for counter-water placement: "
                f"valid distance band is only {sphere_r - 5.0 - 10.0:.1f}A wide. "
                f"Consider a larger sphere for charge-changing perturbations."
            )

        placement_dir = self._counter_water_direction(pdb_df, lig_cog)

        positions = []
        for i in range(n_ions):
            if i == 0:
                positions.append(lig_cog + placement_dir * target_dist)
                continue
            angle = 2.0 * np.pi * i / n_ions
            cos_a, sin_a = np.cos(angle), np.sin(angle)
            perp = np.cross(placement_dir, [0, 0, 1])
            if np.linalg.norm(perp) < 1e-6:
                perp = np.cross(placement_dir, [0, 1, 0])
            perp = perp / np.linalg.norm(perp)
            rotated = placement_dir * cos_a + perp * sin_a
            rotated = rotated / np.linalg.norm(rotated)
            positions.append(lig_cog + rotated * target_dist)

        last_serial = int(pdb_df["atom_serial_number"].max())
        last_resseq = int(pdb_df["residue_seq_number"].max())
        resname = COUNTER_WATER_RESNAME

        def _pdb_atom(serial, name, resseq, pos, element):
            return pdb_parse_out(
                [
                    "ATOM  ",
                    serial,
                    name,
                    " ",
                    resname,
                    " ",
                    resseq,
                    " ",
                    *pos,
                    1.00,
                    0.00,
                    element,
                    "  ",
                ]
            )

        o_name, h1_name, h2_name = wm.atom_names
        self.counter_water_atoms = []
        with open(pdb_path, "a") as fh:
            for i, o_pos in enumerate(positions):
                resseq = last_resseq + 1 + i
                o_serial = last_serial + 1 + i * 3
                h1_serial = o_serial + 1
                h2_serial = o_serial + 2
                h1_pos, h2_pos = wm.hydrogen_positions(o_pos, placement_dir)
                fh.write(_pdb_atom(o_serial, o_name, resseq, o_pos, " O") + "\n")
                fh.write(_pdb_atom(h1_serial, h1_name, resseq, h1_pos, " H") + "\n")
                fh.write(_pdb_atom(h2_serial, h2_name, resseq, h2_pos, " H") + "\n")
                self.counter_water_atoms.append(
                    {
                        "topology_indices": [o_serial, h1_serial, h2_serial],
                        "qatoms": [o_qatom, h_qatom.copy(), h_qatom.copy()],
                    }
                )

        self.n_counter_ions = n_ions
        self.counter_ion_vdw = vdw_lines
        logger.info(
            f"Placed {n_ions} counter-water(s) for {self.ion_type} swap "
            f"({o_qatom['type_s1']} -> {o_qatom['type_s2']})"
        )
        return n_ions

    def update_counter_water_indices(self, writedir: str) -> None:
        """Refresh counter-water topology indices after qprep renumbers atoms.

        qprep emits a fresh top_p.pdb whose serial numbers may differ from the
        ones we wrote into the merged PDB. We locate the CWT residues by name
        and overwrite each entry's topology_indices.
        """
        if not self.counter_water_atoms:
            return
        pdb_df = read_pdb_to_dataframe(Path(writedir) / "top_p.pdb")
        cwt_df = pdb_df[pdb_df["residue_name"] == COUNTER_WATER_RESNAME]
        if len(cwt_df) == 0:
            raise ValueError(
                f"No {COUNTER_WATER_RESNAME} residues found in top_p.pdb after qprep. "
                "Check that cwt.lib is loaded in qprep.inp."
            )
        cwt_resseqs = sorted(cwt_df["residue_seq_number"].unique())
        if len(cwt_resseqs) != len(self.counter_water_atoms):
            raise ValueError(
                f"Expected {len(self.counter_water_atoms)} CWT residues in top_p.pdb, "
                f"found {len(cwt_resseqs)}"
            )
        for i, resseq in enumerate(cwt_resseqs):
            res_atoms = cwt_df[cwt_df["residue_seq_number"] == resseq].sort_values("atom_serial_number")
            topo_indices = res_atoms["atom_serial_number"].astype(int).tolist()
            self.counter_water_atoms[i]["topology_indices"] = topo_indices

    @staticmethod
    def _tip3p_hydrogen_positions(o_pos, direction):
        """Compute the two H positions for a water molecule using the default WaterModel."""
        return get_water_model("TIP3P_JC").hydrogen_positions(o_pos, direction)

    def _counter_water_direction(self, pdb_df, lig_cog):
        """Pick a placement direction for the counter-water that points away
        from the protein bulk (or +x in pure water systems)."""
        non_lig_residues = {"LIG", "LID", "HOH", self._water_model.resname}
        protein_df = pdb_df[~pdb_df["residue_name"].isin(non_lig_residues)]
        if len(protein_df) > 0:
            protein_com = np.array([protein_df["x"].mean(), protein_df["y"].mean(), protein_df["z"].mean()])
            direction = lig_cog - protein_com
            norm = np.linalg.norm(direction)
            if norm > 1e-6:
                return direction / norm
        return np.array([1.0, 0.0, 0.0])

    def _read_vdw_from_ff(self, atom_type: str) -> str:
        """Pull a VdW parameter line for `atom_type` from the FF .prm file and
        format it for the FEP [atom_types] block."""
        in_atom_types = False
        with open(self.prm_file) as fh:
            for line in fh:
                stripped = line.strip()
                if stripped == "[atom_types]":
                    in_atom_types = True
                    continue
                if in_atom_types and stripped.startswith("["):
                    break
                if in_atom_types and stripped and not stripped.startswith(("!", "*")):
                    parts = stripped.split()
                    if parts and parts[0] == atom_type and len(parts) >= 7:
                        return _format_fep_atom_type(parts, vdw_rule=self._ff_spec.vdw_rule)
        raise ValueError(f"Atom type {atom_type!r} not found in {self.prm_file}")

    def _format_counter_water_restraint(self) -> str:
        """Sequence-restraint lines pinning each counter-water oxygen, applied
        across all eq and production stages. Returns "" if no counter-waters."""
        if not getattr(self, "counter_water_atoms", None):
            return ""
        lines = []
        for cw in self.counter_water_atoms:
            o_idx = cw["topology_indices"][0]
            lines.append(format_sequence_restraint(o_idx, o_idx, force=1.0))
        return "\n".join(lines)

    def write_water_pdb(self, writedir):
        header = self.sphereradius + ".0 SPHERE\n"
        water_resname = self._water_model.resname
        known_water_resnames = {"HOH", "WAT", "SOL", "TIP3", "T3P", "OPC", "SPC"}
        with open("water.pdb") as infile, open(writedir + "/water.pdb", "w") as outfile:
            outfile.write(header)
            for line in infile:
                if line.startswith("TITLE"):  # qprep doesn't accept titles
                    continue
                if line.startswith(("ATOM", "HETATM")) and len(line) >= 20:
                    cur_res = line[17:20].strip()
                    if cur_res in known_water_resnames and cur_res != water_resname:
                        line = line[:17] + f"{water_resname:<3s}" + line[20:]
                outfile.write(line)

    def get_lambdas(self, windows, sampling, lambda_file: Optional[str] = None):
        lf = lambda_file if lambda_file is not None else getattr(self, "lambda_file", None)
        return _shared_get_lambdas(windows, sampling, lambda_file=lf)

    def set_restraints(self, writedir, restraint_method, strict_check: bool = True) -> list[list[int]]:
        """Function to set the restraints for FEP. Originally, this was performed on
        overlapping atoms, but based on our observations this was changed to a more
        chemistry-aware method, implemented under `QligFEP.restraints.restraint_setter`.

        The configuration on how these restraints will be applied depend on three strings, passed into
        `method` as `{ring_compare_method}_{surround_compare_method}_{atom_max_distance}`. Alternatively, the user
        can opt for `overlap` which simply restrains atoms within 1 A from each other, or `kartograf` to use
        the package's functionality without further post-processing of the mappings.

        Explanation:
            Ring atom compare: `aromaticity`, `hibridization`, `element`. Setting the first part of the
                string as either of these, will determine how the substituents / ring atoms are treated to be
                defined as equivalent.

            Surround atom compare: `p` (permissive), `ls` (less strict), `strict`.
                Setting the second part of the string as either of these, will determine if or how the
                direct surrounding atoms to the ring strictures will be taken into account for ring equivalence.

            - Permissive: Only the ring atoms are compared.
            - Less strict: The ring atoms and their direct surroundings are compared, but element type
                is ignored.
            - Strict: The ring atoms and their direct surroundings are element-wise compared.

            Kartograf atom max distance (optional): int or float to be used by `kartograf` as the maximum distance between
                atoms to be considered for mapping. This is by default set to 0.95 A, but can be changed by passing `_0.95`,
                for example, at the end of the `restraint_method` string.

        Args:
            writedir: directory to get the input files from, e.g.: FEP_lig1_lig2/inputfiles.
            strict_check: whether to assert the atom indexes are correctly assigned.

        Returns:
            list: list of overlapping atoms.
        """
        pdbfile = writedir + f"/inputfiles/{self.lig1}_{self.lig2}.pdb"
        if self.system == "protein":
            restraint_pdb = Path(pdbfile).parent / "top_p.pdb"
        elif self.system == "water":
            restraint_pdb = Path(pdbfile)
        else:
            raise ValueError(
                f"System {self.system} not supported by this distance "
                "restraint method. Please use 'protein' or 'water'."
            )
        pdb_df = read_pdb_to_dataframe(restraint_pdb)
        subset_lig1 = pdb_df.query("residue_name == 'LIG'").reset_index()
        subset_lig2 = pdb_df.query("residue_name == 'LID'").reset_index()
        logger.debug(f"Subset LIG shape: {subset_lig1.shape}")
        logger.debug(f"Subset LID shape: {subset_lig2.shape}")
        if restraint_method == "overlap":
            reslist = ["LIG", "LID"]
            torestraint_list = overlapping_pairs(str(restraint_pdb), reslist)
        else:
            # These preparation dependencies are distributed through conda-forge rather
            # than PyPI. Import them only for restraint methods that need them so the
            # analysis and input-rendering modules remain usable in a pip/uv environment.
            from .restraints.restraint_setter import RestraintSetter

            parsed = parse_restraint_method(restraint_method)
            atom_max_distance = parsed.pop("kartograf_max_atom_distance", 0.95)
            parent_write_dir = Path(writedir).parent
            lig1_path = parent_write_dir / f"{self.lig1}.sdf"
            lig2_path = parent_write_dir / f"{self.lig2}.sdf"
            if not lig1_path.exists() or not lig2_path.exists():
                logger.error(
                    "Using restraint methods other than `overlap` requires the sdf of the ligands to also be in the perturbation directory."
                )
                raise FileNotFoundError(
                    f"Could not find the sdf files for the ligands in the perturbation directory: {lig1_path}, {lig2_path}"
                )
            else:
                logger.debug(f'Loading sdf for restraint calculation:\nlig1:"{lig1_path}"\nlig2"{lig2_path}"')
                rsetter = RestraintSetter(lig1_path, lig2_path, kartograf_max_atom_distance=atom_max_distance)
                restraints = rsetter.set_restraints(**parsed)
                logger.debug(f"Restraints set using {restraint_method} method. Parameters: {parsed}")
                if strict_check:  # Good to check in case sdf in directory doesn't belong to the structure
                    rdLig1 = rsetter.molA.to_rdkit()
                    rdLig2 = rsetter.molB.to_rdkit()
                    for AtomIdx_Lig1, AtomIdx_Lig2 in restraints.items():
                        try:
                            rowLig1 = subset_lig1.iloc[AtomIdx_Lig1]
                            rowLig2 = subset_lig2.iloc[AtomIdx_Lig2]
                        except IndexError:
                            qprep_out_path = Path(writedir) / "qprep.out"
                            logger.error(
                                f"Index error for atom {AtomIdx_Lig1} in LIG or {AtomIdx_Lig2} in LID. "
                                "It's likely coming from a qprep failure.\nPlease check the qprep output at "
                                f"{qprep_out_path}."
                            )
                            qprep_error_check(qprep_out_path, self.FF)
                        atom1_in_pdb = rowLig1["atom_name"].strip("1234567890")
                        atom1_in_rdkit = rdLig1.GetAtomWithIdx(AtomIdx_Lig1).GetSymbol()
                        atom2_in_pdb = rowLig2["atom_name"].strip("1234567890")
                        atom2_in_rdkit = rdLig2.GetAtomWithIdx(AtomIdx_Lig2).GetSymbol()
                        assert atom1_in_pdb == atom1_in_rdkit
                        assert atom2_in_pdb == atom2_in_rdkit
                # convert the numbers accordingly
                pdb_atoms_lig1 = subset_lig1["atom_serial_number"].values
                pdb_atoms_lig2 = subset_lig2["atom_serial_number"].values
                torestraint_list = [[pdb_atoms_lig1[k], pdb_atoms_lig2[v]] for k, v in restraints.items()]
        lig1_serials = {int(x) for x in subset_lig1["atom_serial_number"].values}
        lig2_serials = {int(x) for x in subset_lig2["atom_serial_number"].values}
        for a, b in torestraint_list:
            if int(a) not in lig1_serials or int(b) not in lig2_serials:
                lig1_range = f"{min(lig1_serials)}..{max(lig1_serials)}" if lig1_serials else "empty"
                lig2_range = f"{min(lig2_serials)}..{max(lig2_serials)}" if lig2_serials else "empty"
                raise ValueError(
                    f"Distance restraint pair ({a}, {b}) falls outside "
                    f"LIG ({lig1_range}) / LID ({lig2_range}) atom serials in {restraint_pdb}."
                )
        rest_atom_count = len(torestraint_list)
        rest_pct_lig1 = rest_atom_count / subset_lig1.shape[0]
        rest_pct_lig2 = rest_atom_count / subset_lig2.shape[0]
        if rest_pct_lig1 > 0.3 or rest_pct_lig2 > 0.3 or rest_atom_count < 6:
            logger.warning(
                f"{rest_atom_count} restraints set with `{restraint_method}` account for {rest_pct_lig1:.2%} "
                f"of lig1 and {rest_pct_lig2:.2%} of lig2. Make sure this is intendend. Too few restraints might "
                "lead to crashes or unstable perturbations."
            )
        return torestraint_list

    def _requires_perstate_born(self) -> bool:
        """Whether nonlinear softcore needs in-loop per-state Born correction."""
        if getattr(self, "softcore_method", "standard") not in {"gapsys", "beutler"}:
            return False
        if self.system == "vacuum":
            return False
        if getattr(self, "_charge_changing_nonlinear", False):
            return True
        if self.counter_water_atoms or self.charge_method == "coalchemical_water":
            return False
        return getattr(self, "same_charge", None) is False

    def _finalize_md_input(self, content: str) -> str:
        """Apply edge-level Born/LRF solvent flags when required by nonlinear softcore."""
        if not self._requires_perstate_born():
            return content
        if "lrf                       off" in content:
            content = content.replace("lrf                       off", "lrf                       on", 1)
        if "perstate_born_correction" in content:
            return content
        return re.sub(
            r"(polarization_force[^\n]*\n)",
            (
                r"\1charge_correction         off\n"
                r"perstate_born_correction  on\n"
                r"polarization_adaptation   off\n"
                r"polarization_zero_offsets on\n"
            ),
            content,
            count=1,
        )

    def _write_equilibration_files(
        self,
        writedir,
        lig_size1,
        lig_size2,
        overlapping_atoms,
        eq_lambda1,
        eq_lambda2,
        cw_restraint="",
        wall_restraints="",
    ):
        """Write the eq1-eq5 equilibration input files from the templates module.

        Shared by the windowed and non-equilibrium setups. Returns the list of written
        file names.
        """
        file_list = []
        for i, eq_config in enumerate(
            get_equilibration_configs(
                self.timestep,
                int(self.sphereradius),
                minimize=self.minimize,
                hmr_mass=self.hmr_mass,
                hmr_qatoms=getattr(self, "hmr_qatoms", False),
                fast_nonbond=self.fast_nonbond,
                nb_precision=self.nb_precision,
                thermostat=self.thermostat,
                tau_t=self.tau_t,
            )
        ):
            if self.thermostat == "csvr" and eq_config.name == "eq5":
                eq_config.params.random_seed = derive_window_seed(1, 0, self._window_seed_base)
            dr_str, seq_str = self._format_restraints_for_eq(
                overlapping_atoms, lig_size1, lig_size2, eq_config, self.dr_force
            )
            if cw_restraint:
                seq_str = f"{seq_str}\n{cw_restraint}" if seq_str else cw_restraint

            content = render_md_input(
                params=eq_config.params,
                lambda1=eq_lambda1,
                lambda2=eq_lambda2,
                trajectory_file=self._trajectory_output(eq_config.params, f"{eq_config.name}.dcd"),
                final_file=f"{eq_config.name}.re",
                restart_file=f"eq{i}.re" if i > 0 else None,
                distance_restraints=dr_str,
                sequence_restraints=seq_str,
                wall_restraints=wall_restraints,
                is_eq1=(i == 0),
            )
            (Path(writedir) / f"{eq_config.name}.inp").write_text(self._finalize_md_input(content))
            file_list.append(f"{eq_config.name}.inp")
            logger.debug(f"Writing {eq_config.name}.inp")
        return file_list

    def _format_restraints_for_eq(
        self,
        overlapping_atoms: list,
        lig_size1: int,
        lig_size2: int,
        eq_config,
        dr_force: float,
    ) -> tuple[str, str]:
        """Format distance and sequence restraints for an equilibration stage.

        Args:
            overlapping_atoms: List of [atom1, atom2] pairs for distance restraints
            lig_size1: Number of atoms in ligand 1
            lig_size2: Number of atoms in ligand 2
            eq_config: EquilibrationConfig for this stage
            dr_force: Distance restraint force to use for eq5 (production dr_force)

        Returns:
            Tuple of (distance_restraints_str, sequence_restraints_str)
        """
        # Distance restraints: use config force, or dr_force for eq5
        force = (
            eq_config.distance_restraint_force if eq_config.distance_restraint_force is not None else dr_force
        )
        distance_restraints = format_distance_restraints([(a, b) for a, b in overlapping_atoms], force=force)

        # Sequence restraints depend on system type and stage
        if eq_config.use_water_restraint:
            # eq5/production: water systems use water restraint, protein systems have none
            if self.system in ("water", "vacuum"):
                sequence_restraints = format_water_restraint(
                    self.atomoffset + 1,
                    self.atomoffset + lig_size1 + lig_size2,
                    force=1.0,
                )
            else:  # protein
                sequence_restraints = ""
        else:
            # eq1-eq4: water/vacuum systems use sequence restraints, protein systems also do
            if self.system in ("water", "vacuum", "protein"):
                sequence_restraints = format_sequence_restraint(
                    self.atomoffset + 1,
                    self.atomoffset + lig_size1 + lig_size2,
                    force=eq_config.sequence_restraint_force,
                )
            else:
                sequence_restraints = ""

        return distance_restraints, sequence_restraints

    def _foreign_targets(self, lambda1: str, lambda2: str, lambdas: list[str]) -> list[str] | None:
        if getattr(self, "softcore_method", "standard") not in {"gapsys", "beutler"}:
            return None
        return adjacent_state2_lambdas(lambda1, lambda2, lambdas)

    def write_md_files(
        self,
        lambdas: list[str],
        writedir: str,
        lig_size1: int,
        lig_size2: int,
        overlapping_atoms: list,
        wall_restraints: str = "",
    ) -> list[list[str]]:
        """Write equilibration and production MD input files using templates module.

        Args:
            lambdas: List of lambda values for the FEP windows
            writedir: Directory to write files to (inputfiles subdirectory)
            lig_size1: Number of atoms in ligand 1
            lig_size2: Number of atoms in ligand 2
            overlapping_atoms: List of [atom1, atom2] pairs for distance restraints
            wall_restraints: Pre-formatted wall restraints for counter-ions

        Returns:
            List of three file lists: [eq_files + md_start, forward_lambda_files, reverse_lambda_files]
        """
        file_list2 = []  # forward lambda files
        file_list3 = []  # reverse lambda files

        # Sequence restraint pinning the counter-water oxygen(s), if any.
        # Appended to every eq and production stage's sequence_restraints.
        cw_restraint = self._format_counter_water_restraint()

        # Determine equilibration lambdas based on start mode
        if self.start == "0.5":
            eq_lambda1, eq_lambda2 = "0.500", "0.500"
        else:  # start == "0.0" or "1"
            eq_lambda1, eq_lambda2 = "1.000", "0.000"

        prod_config = get_production_config(
            self.timestep,
            int(self.sphereradius),
            self.dr_force,
            hmr_mass=self.hmr_mass,
            hmr_qatoms=getattr(self, "hmr_qatoms", False),
            fast_nonbond=self.fast_nonbond,
            nb_precision=self.nb_precision,
            thermostat=self.thermostat,
            tau_t=self.tau_t,
        )

        # eq files + initial md file
        file_list1 = self._write_equilibration_files(
            writedir,
            lig_size1,
            lig_size2,
            overlapping_atoms,
            eq_lambda1,
            eq_lambda2,
            cw_restraint,
            wall_restraints,
        )

        # Format restraints for production files
        prod_dr_str = format_distance_restraints([(a, b) for a, b in overlapping_atoms], force=self.dr_force)
        if self.system in ("water", "vacuum"):
            prod_seq_str = format_water_restraint(
                self.atomoffset + 1,
                self.atomoffset + lig_size1 + lig_size2,
                force=1.0,
            )
        else:  # protein
            prod_seq_str = ""
        if cw_restraint:
            prod_seq_str = f"{prod_seq_str}\n{cw_restraint}" if prod_seq_str else cw_restraint

        # Write production files based on start mode
        if self.start == "0.5":
            file_list1, file_list2, file_list3 = self._write_production_05(
                lambdas, writedir, prod_config, prod_dr_str, prod_seq_str, file_list1, wall_restraints
            )
        else:
            file_list1, file_list2, file_list3 = self._write_production_1(
                lambdas, writedir, prod_config, prod_dr_str, prod_seq_str, file_list1, wall_restraints
            )

        return [file_list1, file_list2, file_list3]

    def _write_production_05(
        self,
        lambdas: list[str],
        writedir: str,
        prod_config,
        dr_str: str,
        seq_str: str,
        file_list1: list[str],
        wall_str: str = "",
    ) -> tuple[list[str], list[str], list[str]]:
        """Write production MD files for start=0.5 mode.

        Starts from 0.500/0.500, then branches in both directions.
        """
        file_list2 = []
        file_list3 = []

        # Split lambdas into forward and reverse from center
        if "0.500" not in lambdas:
            raise ValueError("start='0.5' requires '0.500' to be present in the lambda schedule")
        lambda_1 = []
        lambda_2 = []
        block = 0
        for lmbda in lambdas:
            if lmbda == "0.500":
                block = 1
            if block == 0:
                lambda_1.append(lmbda)
            if block == 1:
                lambda_2.append(lmbda)

        lambda_1 = lambda_1[::-1]
        lambda_2 = lambda_2[1:]

        win_idx = 1
        init_params = (
            dc_replace(
                prod_config.params,
                random_seed=derive_window_seed(1, win_idx, self._window_seed_base),
            )
            if prod_config.params.thermostat == "csvr"
            else prod_config.params
        )

        # Write initial md_0500_0500.inp
        content = render_md_input(
            params=init_params,
            lambda1="0.500",
            lambda2="0.500",
            trajectory_file=self._trajectory_output(prod_config.params, "md_0500_0500.dcd"),
            final_file="md_0500_0500.re",
            restart_file="eq5.re",
            energy_file="md_0500_0500.en",
            distance_restraints=dr_str,
            sequence_restraints=seq_str,
            wall_restraints=wall_str,
            foreign_lambdas=self._foreign_targets("0.500", "0.500", lambdas),
        )
        filepath = Path(writedir) / "md_0500_0500.inp"
        filepath.write_text(self._finalize_md_input(content))
        file_list1.append("md_0500_0500.inp")

        # Write lambda window files
        for index, lambda_list in enumerate([lambda_1, lambda_2], start=1):
            filename_N = "md_0500_0500"

            for l1 in lambda_list:
                win_idx += 1
                val2 = 1.0 - float(l1)
                l2 = "0.000" if abs(val2) < 0.0005 else f"{val2:.3f}"

                filename = f"md_{l1.replace('.', '')}_{l2.replace('.', '')}"
                win_params = (
                    dc_replace(
                        prod_config.params,
                        random_seed=derive_window_seed(1, win_idx, self._window_seed_base),
                    )
                    if prod_config.params.thermostat == "csvr"
                    else prod_config.params
                )

                content = render_md_input(
                    params=win_params,
                    lambda1=l1,
                    lambda2=l2,
                    trajectory_file=self._trajectory_output(prod_config.params, f"{filename}.dcd"),
                    final_file=f"{filename}.re",
                    restart_file=f"{filename_N}.re",
                    energy_file=f"{filename}.en",
                    distance_restraints=dr_str,
                    sequence_restraints=seq_str,
                    wall_restraints=wall_str,
                    foreign_lambdas=self._foreign_targets(l1, l2, lambdas),
                )
                filepath = Path(writedir) / f"{filename}.inp"
                filepath.write_text(self._finalize_md_input(content))

                filename_N = filename

                if index == 1:
                    file_list2.append(f"{filename}.inp")
                else:
                    file_list3.append(f"{filename}.inp")

        return file_list1, file_list2, file_list3

    def _write_production_1(
        self,
        lambdas: list[str],
        writedir: str,
        prod_config,
        dr_str: str,
        seq_str: str,
        file_list1: list[str],
        wall_str: str = "",
    ) -> tuple[list[str], list[str], list[str]]:
        """Write production MD files for start=0.0/1 mode.

        Starts from 1.000/0.000 and goes through all windows sequentially.
        """
        file_list2 = []
        file_list3 = []
        total_lambda = len(lambdas)

        win_idx = 1
        init_params = (
            dc_replace(
                prod_config.params,
                random_seed=derive_window_seed(1, win_idx, self._window_seed_base),
            )
            if prod_config.params.thermostat == "csvr"
            else prod_config.params
        )

        # Write initial md_1000_0000.inp
        content = render_md_input(
            params=init_params,
            lambda1="1.000",
            lambda2="0.000",
            trajectory_file=self._trajectory_output(prod_config.params, "md_1000_0000.dcd"),
            final_file="md_1000_0000.re",
            restart_file="eq5.re",
            energy_file="md_1000_0000.en",
            distance_restraints=dr_str,
            sequence_restraints=seq_str,
            wall_restraints=wall_str,
            foreign_lambdas=self._foreign_targets("1.000", "0.000", lambdas),
        )
        filepath = Path(writedir) / "md_1000_0000.inp"
        filepath.write_text(self._finalize_md_input(content))
        file_list1.append("md_1000_0000.inp")

        filename_N = "md_1000_0000"

        for lmbda in lambdas:
            if lmbda == "1.000":
                continue

            win_idx += 1
            l1 = lmbda
            val2 = 1.0 - float(l1)
            l2 = "0.000" if abs(val2) < 0.0005 else f"{val2:.3f}"

            filename = f"md_{l1.replace('.', '')}_{l2.replace('.', '')}"
            win_params = (
                dc_replace(
                    prod_config.params,
                    random_seed=derive_window_seed(1, win_idx, self._window_seed_base),
                )
                if prod_config.params.thermostat == "csvr"
                else prod_config.params
            )

            content = render_md_input(
                params=win_params,
                lambda1=l1,
                lambda2=l2,
                trajectory_file=self._trajectory_output(prod_config.params, f"{filename}.dcd"),
                final_file=f"{filename}.re",
                restart_file=f"{filename_N}.re",
                energy_file=f"{filename}.en",
                distance_restraints=dr_str,
                sequence_restraints=seq_str,
                wall_restraints=wall_str,
                foreign_lambdas=self._foreign_targets(l1, l2, lambdas),
            )
            filepath = Path(writedir) / f"{filename}.inp"
            filepath.write_text(self._finalize_md_input(content))

            filename_N = filename
            file_list2.append(f"{filename}.inp")

        return file_list1, file_list2, file_list3

    def _write_endpoint_file(
        self,
        file_out,
        lambda1,
        lambda2,
        steps,
        distance_restraints,
        sequence_restraints,
        lambda_scaling=None,
        wall_restraints="",
        segment_index: Optional[int] = None,
    ):
        """Write a single non-equilibrium endpoint MD input file via render_md_input.

        Used for both the endpoint equilibration files (eq6_*) and the lambda-switching
        files (neq_*). The per-replicate restart/final file names and the temperature stay
        as RESTARTFILE/FINALFILE/T_VAR placeholders that the run script fills in. When
        lambda_scaling is given it becomes the [lambda_scaling] section that drives lambda
        over the run (a switching run); without it the file is a plain equilibrium MD at
        the endpoint.
        """
        params = get_neq_endpoint_config(
            self.timestep,
            int(self.sphereradius),
            steps,
            hmr_mass=self.hmr_mass,
            hmr_qatoms=getattr(self, "hmr_qatoms", False),
            fast_nonbond=self.fast_nonbond,
            nb_precision=self.nb_precision,
            thermostat=self.thermostat,
            tau_t=self.tau_t,
        )
        if params.thermostat == "csvr" and segment_index is not None:
            params.random_seed = derive_window_seed(1, segment_index, self._window_seed_base)
        content = render_md_input(
            params=params,
            lambda1=lambda1,
            lambda2=lambda2,
            trajectory_file=self._trajectory_output(params, "neq.dcd"),
            final_file="FINALFILE",
            restart_file="RESTARTFILE",
            distance_restraints=distance_restraints,
            sequence_restraints=sequence_restraints,
            wall_restraints=wall_restraints,
            lambda_scaling=lambda_scaling,
        )
        Path(file_out).write_text(self._finalize_md_input(content))

    def write_MD_neq(self, writedir, lig_size1, lig_size2, overlapping_atoms, wall_restraints=""):
        """Write the non-equilibrium input files: eq1-5 (equilibration), relax_{0,1}
        (one-time endpoint relaxation), eq6_{0,1} (endpoint equilibration spacing) and
        neq_{0,1} (lambda switching). State 0 starts at lambda 0.0->1.0 and state 1 at
        1.0->0.0; the run script relaxes each endpoint once, then chains the restarts and
        repeats the switches per replicate. Returns the list of written file names.
        """
        cw_restraint = self._format_counter_water_restraint()
        file_list = self._write_equilibration_files(
            writedir,
            lig_size1,
            lig_size2,
            overlapping_atoms,
            "0.500",
            "0.500",
            cw_restraint=cw_restraint,
            wall_restraints=wall_restraints,
        )

        dr_str = format_distance_restraints([(a, b) for a, b in overlapping_atoms], force=self.dr_force)
        if self.system in ("water", "vacuum"):
            seq_str = format_water_restraint(
                self.atomoffset + 1, self.atomoffset + lig_size1 + lig_size2, force=1.0
            )
        else:  # protein
            seq_str = ""
        if cw_restraint:
            seq_str = f"{seq_str}\n{cw_restraint}" if seq_str else cw_restraint

        lambda_scaling = f"scaling_parameter          {self.neq_schedule}\nL_sigmoid        {self.neq_L}"
        endpoint_lambdas = {"0": ("0.000", "1.000"), "1": ("1.000", "0.000")}
        seg_idx = 0
        for state, (lambda1, lambda2) in endpoint_lambdas.items():
            seg_idx += 1
            self._write_endpoint_file(
                writedir + f"/relax_{state}.inp",
                lambda1,
                lambda2,
                self.neq_relax_steps,
                dr_str,
                seq_str,
                wall_restraints=wall_restraints,
                segment_index=seg_idx,
            )
            seg_idx += 1
            self._write_endpoint_file(
                writedir + f"/eq6_{state}.inp",
                lambda1,
                lambda2,
                self.neq_eq_steps,
                dr_str,
                seq_str,
                wall_restraints=wall_restraints,
                segment_index=seg_idx,
            )
            seg_idx += 1
            self._write_endpoint_file(
                writedir + f"/neq_{state}.inp",
                lambda1,
                lambda2,
                self.neq_steps,
                dr_str,
                seq_str,
                lambda_scaling,
                wall_restraints=wall_restraints,
                segment_index=seg_idx,
            )
            file_list += [f"relax_{state}.inp", f"eq6_{state}.inp", f"neq_{state}.inp"]
        return file_list

    def write_neq_runfile(self, writedir, file_list):
        """Write the SLURM run script for a non-equilibrium FEP. Each array task runs
        eq1-5, then loops `neq_reps` iterations of a forward/reverse lambda switch pair with the
        serial qdyn engine (NEQ mode selected by the [lambda_scaling] section in neq_*.inp).

        Each iteration produces a forward and a reverse switch, so `neq_reps` iterations give
        ``2*neq_reps`` independent switches. They run concurrently, so the allocation is sized to
        hold them all in a single wave: ``max(2*neq_reps, cluster_default)``. Flooring at the
        cluster default keeps at least the billed core count (some clusters bill a fixed minimum,
        and the equilibration runs the parallel qdynp engine across all of them); growing to the
        switch count when the protocol needs more avoids a starved tail wave that would double the
        switch-phase wall time.
        """
        if self.neq_reps < 1:
            raise ValueError(f"neq_reps must be >= 1 to size the switch allocation, got {self.neq_reps}")

        src = CONFIGS["INPUT_DIR"] + "/run_neq.sh"
        tgt = writedir + "/run" + self.cluster + ".sh"

        cluster_cfg = CLUSTER_DICT[self.cluster]
        io_opts = resolve_io_options(
            cluster_cfg,
            compact_outputs=getattr(self, "compact_outputs", None),
            scratch_dir=getattr(self, "scratch_dir", None),
        )
        replacements = {k: v for k, v in cluster_cfg.items() if isinstance(v, str)}
        for _bin_key in ("QDYN", "QDYNP", "QDYN_NEQ", "QPREP", "QFEP", "QCALC"):
            if _bin_key in replacements:
                replacements[_bin_key] = quote_shell_assignment_or_cmd(replacements[_bin_key])
        replacements["TIME"] = format_slurm_time_block(cluster_cfg)
        replacements["FEPS"] = "FEP1.fep"
        replacements["NEQ_REPS"] = str(self.neq_reps)
        replacements["SCRATCH_DIR_VAR"] = io_opts["scratch_dir"]
        replacements["ARCHIVE_LOGS_VAR"] = "1" if io_opts["archive_logs"] else "0"
        replacements["COMPACT_OUTPUTS_VAR"] = "1" if io_opts["compact_outputs"] else "0"
        n_switches = 2 * self.neq_reps
        ncores = max(n_switches, int(replacements["NTASKS"]))
        replacements["NTASKS"] = str(ncores)
        logger.info(f"NEQ run: {n_switches} switches per replicate on {ncores} cores (one concurrent wave).")
        temps = [t.strip() for t in str(self.temperature).split(",") if t.strip()]
        with open(src) as infile, open(tgt, "w") as outfile:
            for line in infile:
                if line.strip() == "#SBATCH --array=1-TOTAL_JOBS":
                    replacements["TOTAL_JOBS"] = str(int(self.replicates) * len(temps))
                if line.strip() == "temperatures=(TEMP_VAR)":
                    replacements["TEMP_VAR"] = " ".join(temps)
                if line.strip() == "seeds=(RANDOM_SEEDS)":
                    replacements["RANDOM_SEEDS"] = " ".join([str(s) for s in self.seeds])
                if line.strip() == "#SBATCH -A ACCOUNT":
                    try:  # Try to take account info - not for all clusters!
                        replacements["ACCOUNT"]
                    except KeyError:
                        line = ""
                if line.strip() == "#SBATCH -J JOBNAME":
                    if self.cluster == "DARDEL":  # TODO: refactor this...
                        outfile.write("#SBATCH -p shared\n")
                    elif self.cluster == "SNELLIUS":
                        outfile.write("#SBATCH -p rome\n")
                    try:
                        if self.system == "water":
                            jobname = "w_"
                        elif self.system == "protein":
                            jobname = "p_"
                        elif self.system == "vacuum":
                            jobname = "v_"
                        jobname += self.lig1 + "_" + self.lig2
                        replacements["JOBNAME"] = jobname
                    except Exception as e:
                        logger.error(f"Something went wrong while defining the jobname:\n{e}")
                        line = ""
                outline = replace(line, replacements)
                if " " in replacements.get("QDYNP", ""):
                    outline = outline.replace(" $qdynp ", ' "$qdynp" ')
                if " " in replacements.get("QDYN_NEQ", "") and outline.strip().startswith("$qdyn "):
                    outline = outline.replace("$qdyn ", '"$qdyn" ', 1)
                if outline.strip().startswith("#SBATCH --mem-per-cpu=512") and self.cluster == "CSB":
                    continue
                outfile.write(outline)
                if line.strip() == "#CLEANUP" and self.to_clean is not None:
                    rm_line = cleanup_command(self.to_clean)
                    outfile.write(rm_line)

        try:
            st = os.stat(tgt)
            os.chmod(tgt, st.st_mode | stat.S_IEXEC)
        except OSError:
            logger.warning(f"Could not change permission for {tgt}")

    def write_submitfile(self, writedir):
        if self.cluster in ("LOCAL", "LOCALP"):
            return
        replacements = {}
        replacements["RUNFILE"] = "run" + self.cluster + ".sh"
        submit_in = CONFIGS["ROOT_DIR"] + "/INPUTS/FEP_submit.sh"
        submit_out = writedir + ("/FEP_submit.sh")
        with open(submit_in) as infile, open(submit_out, "w") as outfile:
            for line in infile:
                line = replace(line, replacements)
                outfile.write(line)

        try:
            st = os.stat(submit_out)
            os.chmod(submit_out, st.st_mode | stat.S_IEXEC)
        except OSError:
            print("WARNING: Could not change permission for " + submit_out)

    def _write_local_runfile(self, writedir, file_list):
        """Generate a local run script using the Python template."""
        cluster_config = CLUSTER_DICT[self.cluster]
        eq_basenames = (
            [Path(f).stem for f in file_list[0] if Path(f).name.startswith("eq")]
            if file_list and file_list[0]
            else [Path(f).stem for f in sorted(glob.glob(writedir + "/eq*.inp"))]
        )

        # Collect MD basenames in execution order without picking up stale files
        if file_list and file_list[0]:
            initial_mds = [Path(f).stem for f in file_list[0] if Path(f).name.startswith("md")]
            if self.start == "1":
                md_basenames = initial_mds + [Path(f).stem for f in file_list[1]]
            else:
                md_basenames = initial_mds
                for md1, md2 in zip_longest(file_list[1], file_list[2]):
                    if md1 is not None:
                        md_basenames.append(Path(md1).stem)
                    if md2 is not None:
                        md_basenames.append(Path(md2).stem)
        elif self.start == "1":
            md_basenames = [Path(f).stem for f in reversed(sorted(glob.glob(writedir + "/md*.inp")))]
        elif self.start == "0.5":
            md_1 = file_list[1]
            md_2 = file_list[2]
            md_basenames = ["md_0500_0500"]
            for i in range(len(md_1)):
                md_basenames.append(Path(md_1[i]).stem)
                md_basenames.append(Path(md_2[i]).stem)

        config = LocalRunConfig(
            qdyn_path=cluster_config["QDYN"],
            qfep_path=cluster_config["QFEP"],
            use_mpi=cluster_config["USE_MPI"],
            ntasks=int(cluster_config["NTASKS"]),
            temperatures=[t.strip() for t in str(self.temperature).split(",") if t.strip()],
            seeds=self.seeds,
            eq_files=eq_basenames,
            md_files=md_basenames,
            fep_files=["FEP1.fep"],
            final_md_restart="md_0000_1000.re",
            cleanup_patterns=self.to_clean if self.to_clean else None,
            direct_hamiltonian_analysis=getattr(self, "softcore_method", "standard") in {"gapsys", "beutler"},
        )

        script_content = render_local_run(config)
        tgt = writedir + "/run" + self.cluster + ".sh"
        with open(tgt, "w") as outfile:
            outfile.write(script_content)

        try:
            st = os.stat(tgt)
            os.chmod(tgt, st.st_mode | stat.S_IEXEC)
        except Exception:
            logger.warning(f"Could not change permission for {tgt}")

    @staticmethod
    def _format_parallel_05_block(
        md_1: list[str],
        md_2: list[str],
        mpirun: str,
        use_mpi: bool,
        default_ntasks: int,
    ) -> str:
        """Render concurrent lambda->1 and lambda->0 chains after md_0500_0500.

        Statistically equivalent to sequential chains; bitwise identical only if
        each chain retains the original per-chain MPI rank count.
        """
        lines: list[str] = [
            f"{mpirun} md_0500_0500.inp > md_0500_0500.log",
            "",
            "# Concurrent lambda->1 and lambda->0 chains (statistically equivalent;",
            "# bitwise identical only when per-chain rank count is unchanged).",
        ]
        if use_mpi:
            lines.extend(
                [
                    f'_total_tasks="${{SLURM_NTASKS:-{default_ntasks}}}"',
                    "_chain_tasks=$(( _total_tasks / 2 ))",
                    'if [ "$_chain_tasks" -lt 1 ]; then _chain_tasks=1; fi',
                    '_cpuset_1=""',
                    '_cpuset_2=""',
                    'if [ -n "${cpu_list:-}" ]; then',
                    "    _all_cpus=()",
                    "    while IFS= read -r _c; do",
                    '        [ -n "$_c" ] && _all_cpus+=("$_c")',
                    '    done < <(_expand_cpulist "$cpu_list")',
                    '    if [ "${#_all_cpus[@]}" -ge $(( 2 * _chain_tasks )) ]; then',
                    '        _cpuset_1="$(IFS=,; echo "${_all_cpus[*]:0:_chain_tasks}")"',
                    '        _cpuset_2="$(IFS=,; echo "${_all_cpus[*]:_chain_tasks:_chain_tasks}")"',
                    "    fi",
                    "fi",
                    "_run_chain1() {",
                    '    if [ -n "${SLURM_JOB_ID:-}" ] && command -v srun >/dev/null 2>&1; then',
                    '        srun --exact -n "$_chain_tasks" --cpu-bind=cores "$qdyn" "$1" > "$2"',
                    '    elif [ -n "$_cpuset_1" ]; then',
                    '        mpirun -n "$_chain_tasks" --cpu-set "$_cpuset_1" --bind-to core "$qdyn" "$1" > "$2"',
                    "    else",
                    '        mpirun -n "$_chain_tasks" "$qdyn" "$1" > "$2"',
                    "    fi",
                    "}",
                    "_run_chain2() {",
                    '    if [ -n "${SLURM_JOB_ID:-}" ] && command -v srun >/dev/null 2>&1; then',
                    '        srun --exact -n "$_chain_tasks" --cpu-bind=cores "$qdyn" "$1" > "$2"',
                    '    elif [ -n "$_cpuset_2" ]; then',
                    '        mpirun -n "$_chain_tasks" --cpu-set "$_cpuset_2" --bind-to core "$qdyn" "$1" > "$2"',
                    "    else",
                    '        mpirun -n "$_chain_tasks" "$qdyn" "$1" > "$2"',
                    "    fi",
                    "}",
                ]
            )
        else:
            lines.extend(
                [
                    '_cpu_1=""',
                    '_cpu_2=""',
                    'if [ -n "${cpu_list:-}" ]; then',
                    "    _all_cpus=()",
                    "    while IFS= read -r _c; do",
                    '        [ -n "$_c" ] && _all_cpus+=("$_c")',
                    '    done < <(_expand_cpulist "$cpu_list")',
                    '    if [ "${#_all_cpus[@]}" -ge 2 ]; then',
                    '        _cpu_1="${_all_cpus[0]}"',
                    '        _cpu_2="${_all_cpus[1]}"',
                    "    fi",
                    "fi",
                    "_run_chain1() {",
                    '    if [ -n "$_cpu_1" ] && command -v taskset >/dev/null 2>&1; then',
                    '        taskset -c "$_cpu_1" "$qdyn" "$1" > "$2"',
                    "    else",
                    '        "$qdyn" "$1" > "$2"',
                    "    fi",
                    "}",
                    "_run_chain2() {",
                    '    if [ -n "$_cpu_2" ] && command -v taskset >/dev/null 2>&1; then',
                    '        taskset -c "$_cpu_2" "$qdyn" "$1" > "$2"',
                    "    else",
                    '        "$qdyn" "$1" > "$2"',
                    "    fi",
                    "}",
                ]
            )

        lines.append("(")
        for md1 in md_1:
            stem = md1[:-4]
            lines.append(f"    time _run_chain1 {stem}.inp {stem}.log")
        lines.append(") > chain_to_1.stdout.log 2>&1 &")
        lines.append("_pid_chain_1=$!")

        lines.append("(")
        for md2 in md_2:
            stem = md2[:-4]
            lines.append(f"    time _run_chain2 {stem}.inp {stem}.log")
        lines.append(") > chain_to_0.stdout.log 2>&1 &")
        lines.append("_pid_chain_2=$!")

        lines.extend(
            [
                "_rc_chain_1=0",
                'wait "$_pid_chain_1" || _rc_chain_1=$?',
                "_rc_chain_2=0",
                'wait "$_pid_chain_2" || _rc_chain_2=$?',
                "cat chain_to_1.stdout.log chain_to_0.stdout.log 2>/dev/null || true",
                "rm -f -- chain_to_1.stdout.log chain_to_0.stdout.log",
                'if [ "$_rc_chain_1" -ne 0 ] || [ "$_rc_chain_2" -ne 0 ]; then',
                '    echo "ERROR: parallel lambda chains failed (chain_to_1 rc=$_rc_chain_1, chain_to_0 rc=$_rc_chain_2)"',
                "    exit 1",
                "fi",
                "",
            ]
        )
        return "\n".join(lines)

    def write_runfile(self, writedir, file_list):
        if self.cluster in ("LOCAL", "LOCALP"):
            self._write_local_runfile(writedir, file_list)
            return

        src = CONFIGS["INPUT_DIR"] + "/run.sh"
        tgt = writedir + "/run" + self.cluster + ".sh"
        EQ_files = (
            [f for f in file_list[0] if Path(f).name.startswith("eq")]
            if file_list and file_list[0]
            else sorted(glob.glob(writedir + "/eq*.inp"))
        )

        if self.start == "1":
            MD_files = (
                [f for f in file_list[0] if Path(f).name.startswith("md")] + list(file_list[1])
                if file_list and file_list[0]
                else reversed(sorted(glob.glob(writedir + "/md*.inp")))
            )

        elif self.start == "0.5":
            md_1 = file_list[1]
            md_2 = file_list[2]

        # --map-by core pins one rank per core in the job's cpuset. Above two ranks, mpirun defaults to
        # spreading ranks evenly across sockets, ignoring how many cores SLURM placed on each; on an
        # uneven split (e.g. 6+2 of 8) that maps more ranks to the small socket than it has cores, and
        # --bind-to core then refuses to launch ("binding more processes than cpus on a resource").
        use_mpi = CLUSTER_DICT[self.cluster].get("USE_MPI", True)
        qdyn_has_spaces = " " in str(CLUSTER_DICT[self.cluster].get("QDYN", ""))
        qdyn_ref = '"$qdyn"' if qdyn_has_spaces else "$qdyn"
        mpirun = (
            f"time mpirun -n $SLURM_NTASKS --map-by core --bind-to core {qdyn_ref}"
            if use_mpi
            else f"time {qdyn_ref}"
        )

        cluster_cfg = CLUSTER_DICT[self.cluster]
        io_opts = resolve_io_options(
            cluster_cfg,
            compact_outputs=getattr(self, "compact_outputs", None),
            scratch_dir=getattr(self, "scratch_dir", None),
        )
        replacements = {k: v for k, v in cluster_cfg.items() if isinstance(v, str)}
        for _bin_key in ("QDYN", "QDYNP", "QDYN_NEQ", "QPREP", "QFEP", "QCALC"):
            if _bin_key in replacements:
                replacements[_bin_key] = quote_shell_assignment_or_cmd(replacements[_bin_key])
        replacements["TIME"] = format_slurm_time_block(cluster_cfg)
        replacements["FEPS"] = "FEP1.fep"
        replacements["SCRATCH_DIR_VAR"] = io_opts["scratch_dir"]
        replacements["ARCHIVE_LOGS_VAR"] = "1" if io_opts["archive_logs"] else "0"
        replacements["COMPACT_OUTPUTS_VAR"] = "1" if io_opts["compact_outputs"] else "0"
        temps = [t.strip() for t in str(self.temperature).split(",") if t.strip()]
        nonlinear = getattr(self, "softcore_method", "standard") in {"gapsys", "beutler"}
        in_qfep_block = False
        with open(src) as infile, open(tgt, "w") as outfile:
            for line in infile:
                if line.strip() == "#SBATCH --array=1-TOTAL_JOBS":
                    replacements["TOTAL_JOBS"] = str(int(self.replicates) * len(temps))
                if line.strip() == "temperatures=(TEMP_VAR)":
                    replacements["TEMP_VAR"] = " ".join(temps)
                if line.strip() == "seeds=(RANDOM_SEEDS)":
                    replacements["RANDOM_SEEDS"] = " ".join([str(s) for s in self.seeds])
                if line.strip() == "#SBATCH -A ACCOUNT":
                    try:  # Try to take account info - not for all clusters!
                        replacements["ACCOUNT"]
                    except KeyError:
                        line = ""
                if line.strip() == "#SBATCH -J JOBNAME":
                    if self.cluster == "DARDEL":  # TODO: refactor this...
                        outfile.write("#SBATCH -p shared\n")
                    elif self.cluster == "SNELLIUS":
                        outfile.write("#SBATCH -p rome\n")
                    try:
                        if self.system == "water":
                            jobname = "w_"
                        elif self.system == "protein":
                            jobname = "p_"
                        elif self.system == "vacuum":
                            jobname = "v_"
                        jobname += self.lig1 + "_" + self.lig2
                        replacements["JOBNAME"] = jobname
                    except Exception as e:
                        logger.error(f"Something went wrong while defining the jobname:\n{e}")
                        line = ""
                if nonlinear and line.strip() == "#QFEP_BEGIN":
                    in_qfep_block = True
                    outfile.write(
                        'qligfep_fhe_analyze . -T "$temperature" -o foreign_bar > foreign_bar.out || {\n'
                        '    echo "ERROR: qligfep_fhe_analyze failed for FEP$((index+1)) replicate $run_num"\n'
                        '    exit 1\n'
                        '}\n'
                        'if [ ! -s foreign_bar.json ]; then\n'
                        '    echo "ERROR: foreign_bar.json missing or empty for FEP$((index+1)) replicate $run_num"\n'
                        '    exit 1\n'
                        'fi\n'
                    )
                    continue
                if in_qfep_block:
                    in_qfep_block = line.strip() != "#QFEP_END"
                    continue
                outline = replace(line, replacements)
                # This configuration is not available for CSB
                if outline.strip().startswith("#SBATCH --mem-per-cpu=512") and self.cluster == "CSB":
                    continue
                outfile.write(outline)
                if (
                    line.strip() == "#SBATCH --ntasks-per-node=NTASKS"
                    and getattr(self, "parallel_chains", False)
                    and self.start == "0.5"
                    and not use_mpi
                    and "--cpus-per-task" not in replacements.get("TIME", "")
                ):
                    outfile.write("#SBATCH --cpus-per-task=2\n")
                if line.strip() == "#EQ_FILES":
                    for line in EQ_files:
                        file_base = Path(line).stem
                        outfile.write(f"{mpirun} {file_base}.inp > {file_base}.log\n")

                if line.strip() == "#RUN_FILES":
                    if self.start == "1":
                        for line in MD_files:
                            file_base = line.split("/")[-1][:-4]
                            outfile.write(f"{mpirun} {file_base}.inp > {file_base}.log\n")

                    elif self.start == "0.5":
                        if getattr(self, "parallel_chains", False):
                            default_ntasks = int(replacements.get("NTASKS", "1") or 1)
                            outfile.write(
                                self._format_parallel_05_block(
                                    md_1, md_2, mpirun, use_mpi, default_ntasks
                                )
                            )
                        else:
                            outfile.write(f"{mpirun} md_0500_0500.inp > md_0500_0500.log\n\n")
                            for md1, md2 in zip_longest(md_1, md_2):
                                if md1 is not None:
                                    outfile.write(f"{mpirun} {md1[:-4]}.inp > {md1[:-4]}.log\n")
                                if md2 is not None:
                                    outfile.write(f"{mpirun} {md2[:-4]}.inp > {md2[:-4]}.log\n")
                                outfile.write("\n")
                if line.strip() == "#CLEANUP" and self.to_clean is not None:
                    replacements["CLEANUP"] = "#Cleaned {} files\n".format(" ".join(self.to_clean))
                    outline = replace(line, replacements)
                    if self.production and self.minimize and "log" in self.to_clean:
                        outfile.write(
                            "if [ -f eq1.log ]; then cp eq1.log eq1.minimization; fi\n"
                        )
                    rm_line = cleanup_command(self.to_clean)
                    outfile.write(rm_line)
                    outfile.write(outline[1:])

    def write_qfep(self, windows, lambdas):
        qfep_out = self.write_dir + "/inputfiles/qfep.inp"
        # TO DO: multiple files will need to be written out for temperature range
        energy_files = format_energy_files(lambdas)
        first_temperature = float(str(self.temperature).split(",")[0].strip())
        content = render_qfep_input(
            total_lambdas=len(lambdas),
            temperature=first_temperature,
            windows=windows,
            energy_files=energy_files,
        )
        with open(qfep_out, "w") as outfile:
            outfile.write(content)

    def avoid_water_protein_clashes(self, writedir, header: Optional[str] = None, save_removed: bool = False):
        """Function to remove water molecules too close to protein & ligands | ligands (water leg).
        Thresholds are the distances in Ångström from the protein & ligands | ligands atoms
        to the nearest heavy atom in the water molecule (HOH).

        The threshold used for the removal of these clashing water molecules are defined in the
        `self.water_thresh` attribute.

        Args:
            writedir: directory in which QligFEP will write the input files.
            header: header to be added to the water.pdb file. This detail is needed in Qprep's
                current version (2024/07/21), as it doesn't recognize the radius when merging an
                existing water.pdb file to the topology.
            save_removed: whether to save the removed water molecules to a file. This is automatically
                set to True in the `CLI` in case `--log-level` is passed as either `debug` or `trace`.
        """
        waterfile = Path(writedir) / "water.pdb"
        protfile = Path(writedir) / self.pdb_fname
        threshold = self.water_thresh
        system_to_log = "protein & ligands" if self.system == "protein" else "ligands"

        logger.info(f"Removing water molecules too close to {system_to_log} - threshold: {threshold} A.")
        _, n_removed = rm_HOH_clash_NN(
            pdb_df_query=read_pdb_to_dataframe(waterfile),
            pdb_df_target=read_pdb_to_dataframe(protfile),
            th=threshold,
            output_file=waterfile,
            heavy_only=True,
            ligand_only=self.wath_ligand_only,
            header=header,
            save_removed=save_removed,
        )

    def _get_cog_from_water(self, writedir: str) -> list[float]:
        """Extract sphere COG from explicit ``sphere_center``, ``water.pdb`` TITLE, or ``lig1`` COG.

        Args:
            writedir: directory where inputfiles are written (e.g., FEP_lig1_lig2/inputfiles)

        Returns:
            list[float]: [x, y, z] coordinates of center of geometry
        """
        if self.sphere_center is not None:
            return [float(c) for c in self.sphere_center]
        cog_regex = re.compile(r"([-]?\d{1,3}\.\d{3})\s+([-]?\d{1,3}\.\d{3})\s+([-]?\d{1,3}\.\d{3})")
        water_pdb_path = Path(writedir).parents[1] / "water.pdb"

        if water_pdb_path.exists():
            first_lines = water_pdb_path.read_text().split("\n")[:3]
            for line in first_lines:
                if line.startswith("TITLE"):
                    matches = cog_regex.search(line)
                    if matches:
                        return [float(x) for x in matches.groups()]

        # Fallback: calculate from ligand
        logger.debug("COG not found in water.pdb TITLE, calculating from ligand.")
        return list(COG(self.lig1 + ".pdb"))

    def _update_offsets_from_pdb(self, pdb_path: Path) -> None:
        """Update atomoffset and residueoffset from filtered PDB.

        After filtering fragments from the protein PDB, the atom and residue
        numbering may have changed. This method recalculates the offsets.

        Args:
            pdb_path: Path to the (filtered) merged PDB file
        """
        pdb_df = read_pdb_to_dataframe(pdb_path)
        water_resnames = ["HOH", self._water_model.resname, "LIG", "LID"]
        protein_atoms = pdb_df[~pdb_df["residue_name"].isin(water_resnames)]
        if not protein_atoms.empty:
            self.atomoffset = int(protein_atoms["atom_serial_number"].max())
            self.residueoffset = int(protein_atoms["residue_seq_number"].max())
            logger.debug(f"Updated offsets: atomoffset={self.atomoffset}, residueoffset={self.residueoffset}")

    def filter_protein_fragments(self, writedir: str) -> tuple[int, int]:
        """Filter merged PDB to remove molecular fragments completely outside sphere.

        Uses MDAnalysis topology-based fragment detection. Entire chains, cofactors,
        lipids, or other molecular units are removed if ALL their atoms are outside
        the simulation sphere.

        Args:
            writedir: directory where inputfiles are written (e.g., FEP_lig1_lig2/inputfiles)

        Returns:
            Tuple of (original_atom_count, filtered_atom_count)
        """
        cog = self._get_cog_from_water(writedir)
        merged_pdb = Path(writedir) / self.pdb_fname

        orig_count, filt_count = filter_out_of_sphere_fragments(merged_pdb, cog, float(self.sphereradius))

        # Update offsets if structure was filtered
        if filt_count < orig_count:
            self._update_offsets_from_pdb(merged_pdb)
            logger.info(
                f"Filtered structure: {orig_count} → {filt_count} atoms ({orig_count - filt_count} removed)"
            )

        return orig_count, filt_count

    def write_qprep(self, writedir):
        """Write the qprep.inp file for Q. If the system is water, the center of geometry
        will be calculated from the lig1's atoms coordinates. If the system is protein, it
        will try to extract the center of geometry from the TITLE line in the water.pdb file,
        added by the `qprep_prot` program.

        Args:
            writedir: directory in which QligFEP will write the input files.
        """
        self.cog = self._get_cog_from_water(writedir)
        center = f"{self.cog[0]} {self.cog[1]} {self.cog[2]}"

        qprep_out = writedir + "/qprep.inp"

        # We reindex the residues prior to defining the cysbonds because Q considers
        # the first residue to be always 1, regardless of the numbering in the PDB file.
        merged_pdb_path = Path(writedir) / self.pdb_fname
        if self.sphere_center is not None and merged_pdb_path.exists():
            pdb_df = read_pdb_to_dataframe(merged_pdb_path)
            q_df = pdb_df[pdb_df["residue_name"].isin(["LIG", "LID"])]
            if not q_df.empty:
                q_coords = q_df[["x", "y", "z"]].to_numpy(dtype=float)
                max_q_dist = float(np.linalg.norm(q_coords - np.asarray(self.cog, dtype=float), axis=1).max())
                max_allowed = float(self.sphereradius) - 3.0
                if max_q_dist > max_allowed + 1e-9:
                    raise ValueError(
                        f"Q atoms for {self.lig1}->{self.lig2} ({self.system}) extend to {max_q_dist:.2f} A "
                        f"from sphere center {self.cog}, exceeding R - 3 A ({max_allowed:.2f} A)."
                    )
        if self.system in ("water", "protein") and merged_pdb_path.exists():
            lig_heavy = extract_ligand_heavy_coords(merged_pdb_path, residue_names=("LIG", "LID"))
            if lig_heavy.size > 0:
                prod_cfg = get_production_config(
                    self.timestep,
                    int(round(float(self.sphereradius))),
                    self.dr_force,
                    hmr_mass=self.hmr_mass,
                    hmr_qatoms=getattr(self, "hmr_qatoms", False),
                    thermostat=self.thermostat,
                    tau_t=self.tau_t,
                )
                validate_ligand_shell_clearance(
                    lig_heavy,
                    self.cog,
                    float(self.sphereradius),
                    cutoff=float(prod_cfg.params.cutoff_solute_solvent),
                    margin=2.0,
                    label=f"{self.lig1}->{self.lig2} ({self.system})",
                )

        # Determine solvent specification
        if self.system == "vacuum":
            solvent = ""
            solvate = False
        elif self.system == "water":
            solvent = f"1 {self._water_model.resname}"
            solvate = True
        else:  # protein
            solvent = "4 water.pdb"
            solvate = True

        reindex_pdb_residues(merged_pdb_path, merged_pdb_path)
        pdb_df = read_pdb_to_dataframe(merged_pdb_path)
        density = self.get_sphere_density(pdb_df) if self.system == "protein" else 0.05794
        cysbond_str = handle_cysbonds(
            self.cysbond, merged_pdb_path, comment_out=(self.system != "protein")
        )
        if self.system == "protein" and self.cysbond == "auto" and cysbond_str != "":
            # cysbond shouldn't be there if the AA is out of the sphere radius
            new_cysbond_str = ""
            for line in cysbond_str.strip().split("\n"):
                parts = line.split()
                resn1, at1 = _parse_cysbond_endpoint(parts[1])
                resn2, at2 = _parse_cysbond_endpoint(parts[2])
                norm_tail = " ".join(parts[3:])
                norm_line = f"{parts[0]} {resn1}:{at1} {resn2}:{at2}" + (
                    f" {norm_tail}" if norm_tail else ""
                )

                atom1 = pdb_df.query("residue_seq_number == @resn1 & atom_name == @at1")
                atom2 = pdb_df.query("residue_seq_number == @resn2 & atom_name == @at2")
                if not atom1.empty and not atom2.empty:
                    atom1_coords = atom1[["x", "y", "z"]].values[0]
                    atom2_coords = atom2[["x", "y", "z"]].values[0]

                    dist1 = calculate_distance(atom1_coords, self.cog)
                    dist2 = calculate_distance(atom2_coords, self.cog)
                    logger.debug(f"{resn1}:{at1} and {resn2}:{at2} within {dist1} and {dist2} of the COG.")
                    if dist1 <= int(self.sphereradius) and dist2 <= int(self.sphereradius):
                        new_cysbond_str += norm_line + "\n"
                    else:
                        logger.info(
                            f"Excluding cysbond {norm_line}; one or both atoms are outside the sphere radius."
                        )
                else:
                    logger.warning(f"Atom information not found for bond {norm_line}.")
            cysbond_str = new_cysbond_str

        params = QprepFEPParameters(
            ff_lib=self.lib_file,
            lig1_lib=self.lig1 + ".lib",
            lig2_lib=self.lig2 + "_renumber.lib",
            ligand_prm=self.FF + "_" + self.lig1 + "_" + self.lig2 + "_merged.prm",
            ligand_pdb=self.lig1 + "_" + self.lig2 + ".pdb",
            center=center,
            sphere_radius=self.sphereradius,
            solute_density=f"{density:.5f}",
            solvent=solvent,
            cysbonds=cysbond_str,
            solvate=solvate,
        )

        content = render_qprep_fep_input(params)
        with open(qprep_out, "w") as outfile:
            outfile.write(content)

    def get_sphere_density(self, pdb_df: pd.DataFrame) -> float:
        """Calculate the solute density for the FEP system taking into consideration the different
        densities for protein and lipids. The density is calculated as the weighted average
        of the densities of the protein and lipids, where the weights are the number of atoms
        in each.

        Args:
            pdb_df: DataFrame containing the PDB file information.

        Returns:
            float: The density of the system.
        """
        # regex with negative lookbehind to avoid matching NH, CH, OH (heavy atoms)
        H_atom_regex = re.compile(r"(?<![NCO])H\d*")  # noqa: F841
        protein_vol = 0.05794  # A**-3
        lipid_vol = 0.03431  # A**-3 from octane

        knn = NearestNeighbors(radius=float(self.sphereradius), metric="euclidean", n_jobs=4)
        atom_coord_arr = pdb_df[["x", "y", "z"]].values
        knn.fit(np.array(atom_coord_arr))
        _, indices = knn.radius_neighbors(np.array(self.cog).reshape(1, -1))
        water_res = self._water_model.resname
        heavy_atoms_df = (
            pdb_df.iloc[indices[0]]
            .query("residue_name != 'HOH' and residue_name != @water_res")
            .query("~atom_name.str.match(@H_atom_regex)")
        )
        n_lipid_at = heavy_atoms_df.query("residue_name == 'POP'").shape[0]
        if n_lipid_at == 0:
            return 0.05794
        n_protein_at = heavy_atoms_df.shape[0] - n_lipid_at

        density = (n_protein_at * protein_vol + n_lipid_at * lipid_vol) / heavy_atoms_df.shape[0]
        if density != 0.05794:
            logger.info(f"Calculated solute density: {density:.5f} g/cm^3")

        return density

    def qprep(self, writedir):
        orig_cwd = os.getcwd()
        os.chdir(writedir)
        try:
            cluster_options = CLUSTER_DICT[self.cluster]
            qprep_path = cluster_options["QPREP"]
            logger.info(f"Running QPREP from path {qprep_path}")
            run_qprep(qprep_path, "qprep.inp", "qprep.out", self.FF)
            check_qprep_missing_parameters(Path("qprep.out"), self.FF)
        finally:
            os.chdir(orig_cwd)
