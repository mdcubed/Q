"""Set up free energy perturbations for amino-acid mutations (QresFEP).

Follows the dual-topology protocol of Koenekoop et al. (2025): the mutated
position carries both side chains at once inside a single hybrid residue, and
the perturbation runs as two consecutive FEP stages.

  stage 1  the wild-type side chain is discharged while the mutant one is a
           chargeless soft-core ghost
  stage 2  the mutant side chain is charged and grown in, and the wild-type one
           is turned into a ghost

Stage 2 starts from stage 1's final coordinates, so the pair is one calculation
split in two. The shift in folding free energy comes from running the same
mutation twice -- once in the protein, once in a small capped reference peptide
-- and subtracting.

Inputs come from a finished ``qprep_prot`` run in the working directory
(the prepared protein PDB, ``water.pdb`` and ``prep.json``) plus a PDB of the
mutant residue alone, positioned on the wild-type backbone.
"""

from __future__ import annotations

import glob
import itertools
import json
import math
import os
import re
import shutil
import stat
import subprocess
from dataclasses import replace as dc_replace
from pathlib import Path

from . import amino_acids
from .forcefields.registry import default_forcefield, get_forcefield, list_forcefields
from .forcefields.water_models import get_water_model
from .functions import euclidian_overlap, resfep_lambda_ladder, sphere_solute_density
from .IO import AA, read_prm, replace, run_qprep
from .logger import logger
from .pdb_utils import pdb_parse_in, pdb_parse_out
from .peptide_caps import PeptideBuildError, build_reference_peptide
from .provenance import copy_with_provenance, provenance_header
from .resfep_protocols import DEFAULT_PRODUCTION_STEPS
from .settings.settings import (
    CLUSTER_DICT,
    CONFIGS,
    format_slurm_time_block,
    quote_shell_assignment_or_cmd,
    resolve_io_options,
)
from .sphere_prep import SpherePrep, residue_distance_from_center
from .templates import (
    QprepResFEPParameters,
    derive_window_seed,
    format_sequence_restraint,
    format_wall_restraints,
    get_production_config,
    get_resfep_equilibration_configs,
    render_md_input,
    render_qfep_input,
    render_qprep_resfep_input,
)

#: Force fields the hybrid construction supports. Backbone charges, glycine CA/HA charges and
#: types are read from the selected library. The first entry, the force field of the published
#: QresFEP-2 protocol, is the default.
QRESFEP_FORCE_FIELDS = list_forcefields("qresfep")
QRESFEP_FORCE_FIELD = default_forcefield("qresfep")

#: The two stages of a dual-topology mutation, in the order they must run.
FEP_STAGES = ("FEP1.fep", "FEP2.fep")

#: Residues carrying a formal charge. A mutation touching one changes the net
#: charge of the sphere, so the reference leg has to be charge-matched.
CHARGED_RESIDUES = frozenset({"ASP", "GLU", "LYS", "ARG", "HIP"})

#: Soft-core maximum potential for side-chain atoms in their ghost state, in
#: kcal/mol -- Q reads it as a potential because the FEP file sets
#: `softcore_use_max_potential on`.
SOFTCORE_MAX_POTENTIAL = "20"

#: Soft-core methods whose Hamiltonian is nonlinear in lambda. They need explicit
#: activation flags, foreign-lambda energies and foreign-work BAR instead of qfep.
NONLINEAR_SOFTCORE_METHODS = frozenset({"gapsys", "beutler"})
SOFTCORE_METHODS = frozenset({"standard"}) | NONLINEAR_SOFTCORE_METHODS


def nonlinear_activation_flags(
    charges: tuple[float, float],
    walls: tuple[tuple[float, float], tuple[float, float]],
    *,
    is_backbone: bool = False,
) -> tuple[int, int]:
    """Return qdyn's nonlinear soft-core activation flags for one Q-atom.

    Mirrors the checks in qdyn's ``get_fep``: an atom is a dummy in a state when
    its LJ parameters and charge are all zero, and it has a Lennard-Jones wall
    when both LJ parameters are non-zero. A state is activated when its atom is
    real and the other state's is a dummy, or when it has a wall the other
    state lacks. QresFEP needs this charge-aware rule because a side-chain atom
    can be neutral in both states of a stage (e.g. a polar hydrogen while its
    side chain is grown in at zero charge). Shared backbone atoms (e.g.
    ``CA``/``HA``) that retain matching non-dummy LJ status across both states stay
    un-softcored ``(0, 0)`` while their partial charges interpolate linearly.
    """
    dummy = [walls[s][0] == 0.0 and walls[s][1] == 0.0 and charges[s] == 0.0 for s in (0, 1)]
    wall = [walls[s][0] != 0.0 and walls[s][1] != 0.0 for s in (0, 1)]
    if is_backbone and not dummy[0] and not dummy[1] and wall[0] == wall[1]:
        return (0, 0)
    return (
        int((not dummy[0] and dummy[1]) or (wall[0] and not wall[1])),
        int((not dummy[1] and dummy[0]) or (wall[1] and not wall[0])),
    )


def _inject_perstate_born_correction(inp_text: str) -> str:
    """Emit ``charge_correction off`` and ``perstate_born_correction on`` in ``[solvent]``."""
    lines = inp_text.splitlines()
    out: list[str] = []
    in_solvent = False
    injected = False
    extras = ("charge_correction         off", "perstate_born_correction  on")
    for line in lines:
        stripped = line.strip()
        if stripped.startswith("[") and stripped.endswith("]"):
            if in_solvent and not injected:
                out.extend(extras)
                injected = True
            in_solvent = stripped.lower() == "[solvent]"
            out.append(line)
            continue
        if in_solvent and stripped.split(None, 1)[0:1] in (
            ["charge_correction"],
            ["perstate_born_correction"],
        ):
            continue
        out.append(line)
    if in_solvent and not injected:
        out.extend(extras)
    return "\n".join(out) + ("\n" if inp_text.endswith("\n") else "")


def neighbour_state2_weights(current: str, stage_weights: list[str]) -> list[str]:
    """Return the state-2 weights of a window and its neighbours within one stage.

    QresFEP ladders are not symmetric, so neighbours are taken from the sorted
    state-2 weights of the stage itself.
    """
    ordered = sorted(set(stage_weights), key=float)
    index = ordered.index(current)
    return ordered[max(0, index - 1) : index + 2]


#: Distance-restraint window and force holding the two side chains superimposed.
#: Pairs closer than `low` are free; the force acts beyond it.
RESTRAINT_LOW = 0.0
RESTRAINT_HIGH = 0.5
RESTRAINT_FORCE = 10.0

#: Residues qprep adds as solvent, after the solute it was given.
_SOLVENT_RESIDUES = frozenset({"HOH", "SOL", "WAT"})

#: Parameter-file sections copied into both the temporary and final merged files.
_PARAMETER_SECTIONS = ("[options]", "[atom_types]", "[bonds]", "[angles]", "[torsions]", "[impropers]")

def _atom_keys(pdb_path: Path) -> list[tuple]:
    """(residue name, x, y, z) of every atom, coordinates rounded to 0.01 A, to recognise a copy."""
    return [
        (line[17:21].strip(), *(round(float(line[i : i + 8]), 2) for i in (30, 38, 46)))
        for line in pdb_path.read_text().splitlines()
        if line.startswith(("ATOM", "HETATM"))
    ]


#: Stage analysis for nonlinear soft-core, replacing the qfep block of run_resfep.sh.
_FOREIGN_BAR_STAGE = """\
# Nonlinear soft-core: BAR on the foreign work written to the .fhe files.
timeout 10m qligfep_fhe_analyze . -T "$temperature" -o foreign_bar > foreign_bar.out || {
    fhe_rc=$?
    echo "ERROR: qligfep_fhe_analyze failed for FEP$stage replicate $run_num with exit status $fhe_rc."
    exit 1
}
if [ ! -s foreign_bar.json ]; then
    echo "ERROR: foreign-work BAR produced no result for FEP$stage replicate $run_num."
    exit 1
fi
printf 'status=ok\\nstage=%s\\ntemperature=%s\\nreplicate=%s\\nseed=%s\\nproduction_logs=%s\\nforeign_bar=complete\\n' \\
    "$stage" "$temperature" "$run_num" "$seed" "${#production_logs[@]}" \\
    > stage_validation.status
"""

#: Local profiles cannot run the two chained FEP stages.
_LOCAL_CLUSTERS = frozenset({"LOCAL", "LOCALP"})


class MutationError(Exception):
    """Raised when a requested mutation cannot be set up."""


def parse_mutation(mutation: str) -> tuple[str, int, str]:
    """Split a mutation string into wild-type, position and mutant.

    Accepts one- or three-letter residue codes on either side, so ``L39A`` and
    ``LEU39ALA`` name the same mutation.

    Args:
        mutation: The mutation, e.g. ``LEU39ALA``.

    Returns:
        ``(wild_type, position, mutant)``, residues as three-letter codes.

    Raises:
        MutationError: If the string does not name a position, or either residue
            is not a known amino acid.
    """
    parts = re.split(r"(\d+)", mutation.strip())
    if len(parts) != 3 or not parts[1].isdigit():
        raise MutationError(
            f"Could not read {mutation!r}; expected <wild-type><position><mutant>, e.g. LEU39ALA"
        )

    residues = []
    for code in (parts[0], parts[2]):
        code = code.upper()
        if len(code) == 1:
            try:
                residues.append(AA(code))
            except KeyError as exc:
                raise MutationError(f"{code!r} in {mutation!r} is not an amino acid") from exc
        elif code in amino_acids.SIDE_CHAINS:
            residues.append(code)
        else:
            raise MutationError(f"{code!r} in {mutation!r} is not an amino acid")

    return residues[0], int(parts[1]), residues[1]


_WILDCARDS = ("?", "X")


def _index_prm_bonded(parameters: dict[str, list[str]]) -> dict[str, object]:
    """Index bonded parameter rules from merged Q ``.prm`` sections."""
    bonds: dict[tuple[str, str], list[str]] = {}
    angles: dict[tuple[str, str, str], list[str]] = {}
    torsions: list[tuple[tuple[str, str, str, str], list[str]]] = []
    impropers: list[tuple[tuple[str, str, str, str], list[str]]] = []

    for line in parameters.get("[bonds]", []):
        code = line.split("!", 1)[0].strip()
        if not code or code.startswith("*"):
            continue
        toks = code.split()
        if len(toks) >= 4:
            bonds.setdefault(tuple(sorted((toks[0], toks[1]))), toks[2:])

    for line in parameters.get("[angles]", []):
        code = line.split("!", 1)[0].strip()
        if not code or code.startswith("*"):
            continue
        toks = code.split()
        if len(toks) >= 5:
            angles.setdefault((min(toks[0], toks[2]), toks[1], max(toks[0], toks[2])), toks[3:])

    for line in parameters.get("[torsions]", []):
        code = line.split("!", 1)[0].strip()
        if not code or code.startswith("*"):
            continue
        toks = code.split()
        if len(toks) >= 8:
            torsions.append(((toks[0], toks[1], toks[2], toks[3]), toks[4:]))

    for line in parameters.get("[impropers]", []):
        code = line.split("!", 1)[0].strip()
        if not code or code.startswith("*"):
            continue
        toks = code.split()
        if len(toks) >= 6:
            impropers.append(((toks[0], toks[1], toks[2], toks[3]), toks[4:]))

    return {
        "[bonds]": bonds,
        "[angles]": angles,
        "[torsions]": torsions,
        "[impropers]": impropers,
    }


def _lookup_bonded_params(
    index: dict[str, object], section: str, types: tuple[str, ...]
) -> list[list[str]] | None:
    """Look up bonded parameter tail tokens using Q's precedence rules."""
    if section == "[bonds]":
        tail = index["[bonds]"].get(tuple(sorted((types[0], types[1]))))
        return [tail] if tail is not None else None

    if section == "[angles]":
        tail = index["[angles]"].get((min(types[0], types[2]), types[1], max(types[0], types[2])))
        return [tail] if tail is not None else None

    if section == "[torsions]":
        ti, tj, tk, tl = types
        tiers: tuple[list[list[str]], list[list[str]], list[list[str]], list[list[str]]] = (
            [],
            [],
            [],
            [],
        )
        for (r0, r1, r2, r3), tail in index["[torsions]"]:
            if (ti, tj, tk, tl) == (r0, r1, r2, r3) or (tl, tk, tj, ti) == (r0, r1, r2, r3):
                tiers[0].append(tail)
            elif r0 in _WILDCARDS and r3 not in _WILDCARDS and (
                (tj, tk, tl) == (r1, r2, r3) or (ti, tj, tk) == (r3, r2, r1)
            ):
                tiers[1].append(tail)
            elif r3 in _WILDCARDS and r0 not in _WILDCARDS and (
                (ti, tj, tk) == (r0, r1, r2) or (tj, tk, tl) == (r2, r1, r0)
            ):
                tiers[2].append(tail)
            elif r0 in _WILDCARDS and r3 in _WILDCARDS and (
                (tj, tk) == (r1, r2) or (tj, tk) == (r2, r1)
            ):
                tiers[3].append(tail)
        for matches in tiers:
            if matches:
                seen: set[tuple[str, ...]] = set()
                ordered: list[list[str]] = []
                for tail in matches:
                    key = tuple(tail)
                    if key not in seen:
                        seen.add(key)
                        ordered.append(tail)
                return ordered
        return None

    if section == "[impropers]":
        t0, t1, t2, t3 = types
        wildcard_match: list[str] | None = None
        for (r0, r1, r2, r3), tail in index["[impropers]"]:
            if (t0, t1, t2, t3) == (r0, r1, r2, r3):
                return [tail]
            if (
                wildcard_match is None
                and r1 == t1
                and (r0 == t0 or r0 in _WILDCARDS)
                and (r2 == t2 or r2 in _WILDCARDS)
                and (r3 == t3 or r3 in _WILDCARDS)
            ):
                wildcard_match = tail
        return [wildcard_match] if wildcard_match is not None else None

    return None


def _resolve_with_backbone_map(
    index: dict[str, object],
    section: str,
    types: tuple[str, ...],
    bb_map: dict[str, str],
) -> list[list[str]] | None:
    """Resolve missing dual-topology bonded terms by aliasing backbone atom types."""
    if not bb_map:
        return None

    candidates: list[tuple[str, ...]] = []
    if section == "[bonds]":
        candidates.append((bb_map.get(types[0], types[0]), bb_map.get(types[1], types[1])))
    elif section == "[angles]":
        candidates.append((types[0], bb_map.get(types[1], types[1]), types[2]))
        candidates.append(tuple(bb_map.get(t, t) for t in types))
    elif section == "[torsions]":
        candidates.append(
            (types[0], bb_map.get(types[1], types[1]), bb_map.get(types[2], types[2]), types[3])
        )
        candidates.append(tuple(bb_map.get(t, t) for t in types))
    elif section == "[impropers]":
        candidates.append(tuple(bb_map.get(t, t) for t in types))

    seen: set[tuple[str, ...]] = set()
    for cand in candidates:
        if cand == types or cand in seen:
            continue
        seen.add(cand)
        tails = _lookup_bonded_params(index, section, cand)
        if tails is not None:
            return tails
    return None


class QresFEP:
    """Generate the input files for one amino-acid mutation FEP."""

    hmr_qatoms: bool = False

    def __init__(
        self,
        mutation: str,
        chain: str,
        system: str,
        force_field: str,
        cluster: str,
        windows: int = 25,
        sampling: str = "exponential",
        start: str = "1",
        timestep: str = "2fs",
        temperature: str = "298",
        replicates: int = 10,
        tripeptide_flanks: str = "A",
        eq5_steps: int | None = None,
        production_steps: int = DEFAULT_PRODUCTION_STEPS,
        cofactors: list[str] | None = None,
        seeds: list[int] | None = None,
        to_clean: list[str] | None = None,
        write_trajectories: bool = True,
        separate_scaling: bool = True,
        workdir: Path | None = None,
        softcore_method: str = "standard",
        hmr_mass: float = 0.0,
        hmr_qatoms: bool = False,
        fast_nonbond: str | None = None,
        nb_precision: str | None = None,
        thermostat: str | None = None,
        tau_t: float | None = None,
        compact_outputs: bool | None = None,
        scratch_dir: str | None = None,
        mbar: bool = False,
    ):
        """
        Args:
            mutation: Mutation in the input PDB's numbering, e.g. ``LEU39ALA``.
            chain: Chain of the mutated residue in the input PDB.
            system: ``protein`` for the bound leg, ``tripeptide`` for the reference.
            force_field: Force field name or path; must match the preparation.
            cluster: Cluster profile from ``CLUSTER_DICT``.
            windows: Lambda windows *per stage*; the total is twice this.
            sampling: Lambda spacing. ``exponential`` gives stage 1 exponential and
                stage 2 reverse-exponential spacing, concentrating windows where
                each stage is steep; any other choice uses one spacing for both.
            start: Lambda endpoint the simulations start from.
            timestep: ``1fs`` or ``2fs``.
            temperature: Temperature in K, or a comma-separated list.
            replicates: Independent repeats.
            tripeptide_flanks: Residues flanking the mutated one in the reference
                peptide: ``A`` (Ala), ``G`` (Gly), ``X`` (none) or ``Z`` (the
                native neighbours).
            eq5_steps: Length of the final equilibration in steps.
            production_steps: Production length per lambda window in steps.
            cofactors: Cofactor basenames; each needs a ``.pdb``, ``.lib`` and ``.prm``.
            seeds: Random seeds, one per replicate.
            to_clean: File suffixes to delete after each run.
            write_trajectories: Write DCD trajectories. Disable for quota-safe
                production when trajectories are not needed for analysis.
            separate_scaling: Scale solute and solvent independently.
            workdir: Directory holding the preparation output. Defaults to cwd.
            softcore_method: ``standard`` (legacy maximum-potential soft-core),
                or the lambda-dependent ``gapsys`` or ``beutler`` soft-core,
                which are analysed with foreign-work BAR instead of qfep.
        """
        self.workdir = Path(workdir or Path.cwd())
        self.wild_type, self.position, self.mutant = parse_mutation(mutation)
        self.chain = chain
        self.system = system
        self.force_field = force_field
        try:
            self._ff_spec = get_forcefield(self.force_field)
        except FileNotFoundError as exc:
            supported = list_forcefields("qresfep")
            raise MutationError(
                f"QresFEP supports {', '.join(supported)}, got {self.force_field!r}"
            ) from exc
        if "qresfep" not in self._ff_spec.supports:
            supported = list_forcefields("qresfep")
            raise MutationError(
                f"QresFEP supports {', '.join(supported)}, got {self.force_field!r}"
            )
        if softcore_method not in SOFTCORE_METHODS:
            raise MutationError(f"Unsupported softcore method: {softcore_method!r}")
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
        self.softcore_method = softcore_method
        self.hmr_mass = float(hmr_mass)
        self.hmr_qatoms = bool(hmr_qatoms)
        self.fast_nonbond = fast_nonbond
        self.nb_precision = nb_precision
        self.thermostat = thermostat
        self.tau_t = tau_t
        self.compact_outputs = compact_outputs
        self.scratch_dir = scratch_dir
        self.mbar = bool(mbar)
        self.cluster = cluster
        self.windows = int(windows)
        self.sampling = sampling
        self.start = start
        self.timestep = timestep
        self.temperature = str(temperature)
        self.replicates = int(replicates)
        self.tripeptide_flanks = tripeptide_flanks
        self.eq5_steps = int(eq5_steps) if eq5_steps else None
        self.production_steps = int(production_steps)
        if self.production_steps <= 0:
            raise MutationError("Production steps must be a positive integer")
        self.cofactors = list(cofactors or [])
        self.to_clean = to_clean
        self.write_trajectories = bool(write_trajectories)
        self.separate_scaling = bool(separate_scaling)
        self.seeds = list(seeds) if seeds is not None else list(range(1, self.replicates + 1))
        if len(self.seeds) != self.replicates:
            raise MutationError(
                f"Expected {self.replicates} random seeds, received {len(self.seeds)}"
            )
        if any(not isinstance(seed, int) or not 1 <= seed <= 9999 for seed in self.seeds):
            raise MutationError("Random seeds must be integers from 1 through 9999")

        self.from_gly = self.wild_type == "GLY"
        self.to_gly = self.mutant == "GLY"
        self.backbone = amino_acids.backbone_atoms(self.from_gly, self.to_gly)
        self.hybrid_name = f"{AA(self.wild_type)}2{AA(self.mutant)}"

        self.prep: SpherePrep | None = None
        self.pdb: dict[int, list] = {}
        self.atom_ids: dict[str, str] = {}
        self.merged_lib: dict[str, list[str]] = {}
        #: Backbone atom -> (wild-type charge, mutant charge), from the library.
        self.backbone_charges: dict[str, tuple[str, str]] = {}
        #: Backbone atom -> (wild-type atom type, mutant atom type), from the library.
        self.backbone_types: dict[str, tuple[str, str]] = {}
        #: Physical bonded parameters aliased across residue-class backbone types.
        self.resolved_bonded: dict[str, list[str]] = {}
        self.zero_force: dict[str, list[str]] = {}
        self.anchor_atom: int | None = None
        self.counter_ions = 0
        self.system_size = 0

        self.name = f"{self.wild_type}{self.position}{self.mutant}"
        self.directory = self.workdir / f"FEP_{self.name}"
        self.inputfiles = self.directory / "inputfiles"

    # ------------------------------------------------------------------
    # Inputs
    # ------------------------------------------------------------------

    @property
    def mutant_pdb_path(self) -> Path:
        """PDB holding the mutant residue alone, on the wild-type backbone."""
        return self.workdir / f"{self.mutant}{self.position}.pdb"

    def read_prep(self) -> None:
        """Load the sphere preparation and resolve the mutation into Q numbering.

        Raises:
            FileNotFoundError: If a required input is missing.
            MutationError: If the residue at the requested position is not the
                stated wild type.
        """
        self.prep = SpherePrep.read(self.workdir)
        if self.prep.force_field != self.force_field:
            raise MutationError(
                f"The sphere was prepared with {self.prep.force_field}, but QresFEP was "
                f"requested with {self.force_field}. Prepare and set up the sphere with the "
                "same force field."
            )
        self.protein_pdb = self.workdir / self.prep.prepared_pdb
        self.radius = self.prep.radius
        self.center = self.prep.center
        self.shell_radius = self.radius

        # Check the mutation describes the prepared structure before checking for
        # files: naming the wrong wild type is the more fundamental mistake, and
        # reporting a missing PDB first would send the user off to build one that
        # was never going to work.
        self.q_position = self.prep.q_number(self.position, self.chain)
        self._check_residue_is_in_the_sphere()

        prepared_name = self.prep.residue_name(self.position, self.chain)
        if prepared_name != self.wild_type:
            raise MutationError(self._wrong_wild_type_message(prepared_name))

        required = [self.protein_pdb, self.workdir / "water.pdb", self.mutant_pdb_path]
        for cofactor in self.cofactors:
            required += [self.workdir / f"{cofactor}{ext}" for ext in (".pdb", ".lib", ".prm")]
        missing = [path.name for path in required if not path.exists()]
        if missing:
            raise FileNotFoundError(f"Missing required input file(s): {', '.join(missing)}")

        logger.info(
            f"{self.name} (chain {self.chain}) is Q residue {self.q_position}; "
            f"hybrid residue {self.hybrid_name}"
        )

    def _check_residue_is_in_the_sphere(self) -> None:
        """Refuse to mutate a residue the prepared sphere does not properly simulate.

        The sphere is built around one centre, and everything beyond its radius is
        outside the simulated system. Mutating a residue out there produces files
        that look ordinary and describe nothing: the perturbed side chain is not in
        the region being sampled.

        This has to be checked by geometry rather than by inference from the
        residue name. A charged residue outside the boundary is at least visible,
        because preparation renames it to a neutral form -- but a neutral residue
        is renamed by nothing, and would otherwise pass unnoticed.

        Mutating a set of residues therefore means preparing a sphere per residue,
        which also re-derives which *other* charges get neutralised: a charge left
        standing outside the sphere would poison the region that is simulated.

        Raises:
            MutationError: If the residue lies beyond the sphere radius.
        """
        distance = residue_distance_from_center(self.protein_pdb, self.q_position, self.center)
        if math.isnan(distance):
            logger.debug(f"Could not locate Q residue {self.q_position} to check its distance")
            return

        if distance > self.radius:
            raise MutationError(
                f"Residue {self.position} of chain {self.chain} sits {distance:.1f} A from the "
                f"sphere centre {self.center}, beyond the {self.radius:.0f} A radius, so it is "
                "not part of the simulated system. Prepare a sphere centred on this residue "
                "before mutating it.\n"
                "Mutating several residues means one `qprep_prot` run per residue: the sphere "
                "has to enclose the residue being mutated, and each centre also decides which "
                "other charges are neutralised."
            )

        if distance > self.prep.boundary_radius:
            logger.warning(
                f"Residue {self.position} of chain {self.chain} sits {distance:.1f} A from the "
                f"sphere centre, inside the {self.radius:.0f} A radius but within the "
                f"{self.prep.neutralization_offset:.0f} A restrained boundary shell. Its "
                "environment is dominated by the boundary rather than by the protein, and "
                "nearby charges there were neutralised during preparation. Re-centre the "
                "sphere on this residue unless you specifically want this."
            )

    def _wrong_wild_type_message(self, prepared_name: str) -> str:
        """Explain that the prepared residue is not the one the mutation names.

        Reached only for residues inside the sphere -- anything beyond it is
        rejected earlier, by :meth:`_check_residue_is_in_the_sphere`. So the cause
        here is always neutralisation: the residue lies in the restrained boundary
        shell, where preparation strips formal charges.
        """
        distance = residue_distance_from_center(self.protein_pdb, self.q_position, self.center)
        distance_note = (
            f" It sits {distance:.1f} A from the sphere centre, within the "
            f"{self.prep.neutralization_offset:.0f} A restrained boundary shell, where "
            "`qprep_prot` neutralises charged residues."
            if not math.isnan(distance)
            else ""
        )
        return (
            f"Residue {self.position} of chain {self.chain} is {prepared_name} in "
            f"{self.prep.prepared_pdb}, not {self.wild_type}.{distance_note} Re-centre the "
            f"sphere on this residue so it keeps its charge. Asking for {prepared_name}"
            f"{self.position}{self.mutant} instead would run, but it is a different "
            f"perturbation from {self.wild_type}{self.position}{self.mutant} -- only do that "
            "if the neutral form is what you mean to mutate."
        )

    def create_environment(self) -> None:
        """Create the FEP directory and copy in the libraries."""
        # Both legs of a mutation take the same directory name, so setting one up
        # on top of the other silently destroys the first. The legs are moved apart
        # (into protein/ and tripeptide/) between runs; warn if that has not happened.
        previous = self.inputfiles / "resfep_config.json"
        if previous.exists():
            try:
                earlier_system = json.loads(previous.read_text()).get("system")
            except json.JSONDecodeError:
                earlier_system = None
            if earlier_system and earlier_system != self.system:
                logger.warning(
                    f"{self.directory} already holds the {earlier_system} leg and is about to be "
                    f"overwritten with the {self.system} leg. Move the finished leg out of the way "
                    "first -- the analysis expects protein/ and tripeptide/ to hold one leg each."
                )

        self.inputfiles.mkdir(parents=True, exist_ok=True)
        lib_path = Path(self._ff_spec.lib)
        self.ff_lib_name = lib_path.name
        generator = "QligFEP.qresfep.QresFEP.create_environment"
        copy_with_provenance(
            lib_path,
            self.inputfiles / self.ff_lib_name,
            generator,
            details={"Purpose": f"force field library for {self.name} (copied unchanged)"},
        )
        for cofactor in self.cofactors:
            copy_with_provenance(
                self.workdir / f"{cofactor}.lib",
                self.inputfiles / f"{cofactor}.lib",
                generator,
                details={"Purpose": f"cofactor {cofactor} library for {self.name} (copied unchanged)"},
            )

    def read_pdb(self) -> None:
        """Build the complex with the mutant side chain grafted onto the wild type.

        The mutant's side-chain atoms are lower-cased and inserted straight after
        the wild-type residue's backbone oxygen, so both topologies live in one
        residue that ``qprep`` reads through a single library entry.
        """
        mutant_side_chain = []
        for line in self.mutant_pdb_path.read_text().splitlines():
            if not line.startswith("ATOM"):
                continue
            # Mutant residues usually come from PyMOL, which numbers branched
            # hydrogens the other way round from the force field libraries.
            atom = pdb_parse_in(amino_acids.normalize_pdb_atom_name(line))
            if atom[2] in self.backbone:
                continue
            mutant_side_chain.append(atom)

        if not mutant_side_chain:
            raise MutationError(
                f"{self.mutant_pdb_path.name} holds no atoms outside the backbone "
                f"{self.backbone}. It should be the mutant residue only, aligned onto the "
                "wild-type backbone."
            )

        # `qprep_prot -cof` already writes the cofactors into the prepared PDB; appending them
        # again would put two overlapping copies in the topology.
        present = set(_atom_keys(self.protein_pdb))
        pdb_files = [self.protein_pdb]
        for cofactor in self.cofactors:
            cofactor_pdb = self.workdir / f"{cofactor}.pdb"
            atoms = _atom_keys(cofactor_pdb)
            if atoms and all(atom in present for atom in atoms):
                logger.info(f"Cofactor {cofactor} is already in {self.protein_pdb.name}; not adding it twice")
            else:
                pdb_files.append(cofactor_pdb)
        serial = itertools.count(1)
        residue_counter = itertools.count(1)
        residue_numbers: dict[tuple, int] = {}

        for pdb_file in pdb_files:
            for line in pdb_file.read_text().splitlines():
                if not line.startswith(("ATOM", "HETATM")):
                    continue
                atom = pdb_parse_in(line)

                # Crystallographic waters belong to the prepared solvent sphere,
                # not to the solute complex. They are supplied again through
                # water.pdb below, so qprep can discard any that clash with the
                # hybrid side chain just like it does for grid solvent.
                if atom[4] in _SOLVENT_RESIDUES:
                    continue

                # Q numbers residues positionally, so the complex is renumbered as
                # it is read rather than trusting the numbers in the file.
                key = (pdb_file.name, atom[6], atom[5])
                if key not in residue_numbers:
                    residue_numbers[key] = next(residue_counter)
                residue = residue_numbers[key]
                atom[6] = residue
                atom[1] = next(serial)

                if residue == self.q_position:
                    atom[4] = self.hybrid_name

                self.pdb.setdefault(residue, []).append(atom)
                self.system_size += 1

                if residue == self.q_position and atom[2] == "O":
                    for mutant_atom in mutant_side_chain:
                        mutant_atom[1] = next(serial)
                        mutant_atom[2] = mutant_atom[2].lower()
                        mutant_atom[4] = self.hybrid_name
                        mutant_atom[6] = residue
                        self.pdb[residue].append(mutant_atom)
                        self.system_size += 1

        if self.q_position not in self.pdb:
            raise MutationError(
                f"Q residue {self.q_position} was not found in {self.protein_pdb.name}"
            )

    # ------------------------------------------------------------------
    # Hybrid residue parameters
    # ------------------------------------------------------------------

    def write_hybrid_lib(self) -> None:
        """Write the library entry for the hybrid residue.

        The wild-type entry is taken whole and the mutant's side chain appended
        with lower-cased names, minus the backbone definitions the two share. A
        bond from CA to the mutant's first side-chain atom attaches the second
        topology to the shared backbone.
        """
        headers = ["[atoms]", "[bonds]", "[connections]", "[impropers]", "[info]"]
        if self._ff_spec.switch_atoms:
            headers.append("[charge_groups]")

        lib_path = Path(self._ff_spec.lib)
        entries = self._read_library_entries(lib_path, {self.wild_type, self.mutant})
        for residue in (self.wild_type, self.mutant):
            if residue not in entries:
                raise MutationError(f"{residue} has no entry in {lib_path.name}")

        atoms = {residue: self._library_atoms(entries[residue]) for residue in (self.wild_type, self.mutant)}
        self.backbone_charges = {
            name: (atoms[self.wild_type][name][1], atoms[self.mutant][name][1])
            for name in self.backbone
            if name in atoms[self.wild_type] and name in atoms[self.mutant]
        }
        self.backbone_types = {
            name: (atoms[self.wild_type][name][0], atoms[self.mutant][name][0])
            for name in self.backbone
            if name in atoms[self.wild_type] and name in atoms[self.mutant]
        }
        # Glycine carries its own backbone atom types (CA/N/H/C/O); when mutating out of
        # glycine the hybrid takes the mutant's backbone types so side-chain attachments match.
        from_gly_bb_types = (
            {name: types[1] for name, types in self.backbone_types.items()}
            if self.from_gly
            else {}
        )

        header = None
        for line in entries[self.wild_type]:
            if from_gly_bb_types and header == "[atoms]":
                toks = line.split()
                if len(toks) >= 4 and toks[0].isdigit() and toks[1] in from_gly_bb_types:
                    line = re.sub(
                        rf"^(\s*\d+\s+{re.escape(toks[1])}\s+)\S+",
                        lambda match, rep=from_gly_bb_types[toks[1]]: match.group(1) + rep,
                        line,
                    )
            if any(line.lstrip().startswith(candidate) for candidate in headers):
                header = line.strip().split()[0]
                self.merged_lib[header] = []
            elif header is not None:
                self.merged_lib[header].append(line)

        self.merged_lib.setdefault("[bonds]", [])
        if self.from_gly:
            self.merged_lib["[bonds]"].append("\tCA    ha\n")
        if self.to_gly:
            self.merged_lib["[bonds]"].extend(["\tCA    ha2\n", "\tCA    ha3\n"])
        else:
            self.merged_lib["[bonds]"].append("\tCA    cb\n")

        lowercase: dict[str, str] = {}
        header = None
        for line in entries[self.mutant]:
            if any(line.lstrip().startswith(candidate) for candidate in headers):
                header = line.strip().split()[0]
                continue
            tokens = line.strip().split()
            if not tokens:
                continue
            if header == "[atoms]" and len(tokens) > 1 and tokens[1] not in self.backbone:
                lowercase[tokens[1]] = tokens[1].lower()
            if header == "[connections]":  # the hybrid joins the chain only once
                continue
            if len(tokens) > 1 and (tokens[0] in self.backbone or tokens[1] in self.backbone):
                continue
            self.merged_lib.setdefault(header, []).append(replace(line, lowercase))

        # Q atoms are handled entirely by the FEP file, so the hybrid residue
        # declares no charge groups of its own.
        self.merged_lib["[charge_groups]"] = []

        self.hybrid_lib_name = f"{self.hybrid_name}.lib"
        with open(self.inputfiles / self.hybrid_lib_name, "w") as out:
            out.write(
                provenance_header(
                    "QligFEP.qresfep.QresFEP.write_hybrid_lib",
                    details={
                        "Purpose": f"dual-topology residue {self.hybrid_name} for {self.name}",
                        "Force field": Path(self.force_field).name,
                    },
                )
            )
            out.write(f"{{{self.hybrid_name}}}\n")
            for header in headers:
                out.write(f"\n    {header}\n")
                for index, line in enumerate(self.merged_lib.get(header, []), 1):
                    if header == "[atoms]":
                        tokens = line.split()
                        out.write(f"    {index:2d} {tokens[1]:<10}{tokens[2]:<10}{tokens[3]:<10}\n")
                    else:
                        out.write(line)

    @staticmethod
    def _library_atoms(entry: list[str]) -> dict[str, tuple[str, str]]:
        """Atom name -> (type, charge) from the [atoms] section of a raw library entry."""
        atoms, section = {}, None
        for line in entry:
            tokens = line.split()
            if tokens and tokens[0].startswith("["):
                section = tokens[0]
            elif section == "[atoms]" and len(tokens) >= 4 and tokens[0].isdigit():
                atoms[tokens[1]] = (tokens[2], tokens[3])
        return atoms

    @staticmethod
    def _read_library_entries(lib_path: Path, wanted: set[str]) -> dict[str, list[str]]:
        """Return the raw lines of the named residues in a Q library file."""
        entries: dict[str, list[str]] = {}
        current = None
        for line in lib_path.read_text().splitlines(keepends=True):
            if line.startswith("*"):
                continue
            if line.startswith("{"):
                current = line[1 : line.index("}")]
                continue
            if current in wanted:
                entries.setdefault(current, []).append(line)
        return entries

    def find_missing_bonded(self) -> None:
        """Resolve or zero-out missing bonded terms that span the dual topologies.

        Terms missing solely because a multi-class force field (such as OpenFF
        Rosemary) assigns a distinct backbone atom type to the wild-type vs.
        mutant residue class are aliased to their physical parameters rather
        than zeroed. Only genuine cross-topology couplings (wild-type side chain
        to mutant side chain, with no physical parameters) receive a zero force
        constant.

        Uses ``complex.pdb`` when available (required for ``tripeptide`` legs
        so synthetic ``ACE``/``ALA``/``GLY``/``NME`` flanks are probed), and runs
        a second probe pass whenever the first pass resolves a physical bond so
        incident angles/torsions skipped during pass 1 are also discovered.
        """
        parameters = read_prm([str(path) for path in self._parameter_files()])
        prm_index = _index_prm_bonded(parameters)

        complex_pdb = self.inputfiles / "complex.pdb"
        if complex_pdb.exists():
            shutil.copy(complex_pdb, self.inputfiles / "tmp.pdb")
        elif self.system != "protein":
            self.write_complex()
            shutil.copy(complex_pdb, self.inputfiles / "tmp.pdb")
        else:
            with open(self.inputfiles / "tmp.pdb", "w") as out:
                for atoms in self.pdb.values():
                    for atom in atoms:
                        out.write(f"{pdb_parse_out(atom)}\n")

        src_idx, dst_idx = (1, 0) if self.from_gly else (0, 1)
        bb_map = {
            pair[src_idx]: pair[dst_idx]
            for pair in self.backbone_types.values()
            if pair[src_idx] != pair[dst_idx]
        }

        (self.inputfiles / "tmp.inp").write_text(
            "\n".join(
                [
                    f"rl {self.hybrid_lib_name}",
                    f"rl {self.ff_lib_name}",
                    # tmp.pdb holds the cofactors too; without their libraries qprep stops at them
                    # before it reports the hybrid's missing terms.
                    *[f"rl {cofactor}.lib" for cofactor in self.cofactors],
                    "rprm tmp.prm",
                    "rp tmp.pdb",
                    f"boundary 1 {' '.join(str(c) for c in self.center)} {self.radius}",
                    "maketop tmp.top",
                    "q",
                ]
            )
            + "\n"
        )

        self.resolved_bonded = {"[bonds]": [], "[angles]": [], "[torsions]": [], "[impropers]": []}
        self.zero_force = {"[bonds]": [], "[angles]": [], "[torsions]": [], "[impropers]": []}
        seen_keys: dict[str, set[tuple[str, ...]]] = {section: set() for section in self.zero_force}

        for pass_idx in range(2):
            with open(self.inputfiles / "tmp.prm", "w") as out:
                out.write(
                    provenance_header(
                        "QligFEP.qresfep.QresFEP.find_missing_bonded",
                        details={"Purpose": f"temporary parameters to probe missing terms for {self.name}"},
                    )
                )
                for section in _PARAMETER_SECTIONS:
                    out.write(f"{section}\n")
                    out.writelines(parameters[section])
                    if self.resolved_bonded.get(section):
                        out.writelines(self.resolved_bonded[section])
                    if self.zero_force.get(section):
                        out.writelines(self.zero_force[section])

            self._run_qprep("tmp.inp", "tmp.out", check=False)

            resolved_new_bond = False
            for line in (self.inputfiles / "tmp.out").read_text().splitlines():
                tokens = line.split()
                if len(tokens) < 3 or tokens[1] != "Missing":
                    continue
                kind = tokens[2]
                if kind == "bond" and len(tokens) >= 5:
                    section = "[bonds]"
                    types: tuple[str, ...] = (tokens[-2], tokens[-1])
                    canon_key: tuple[str, ...] = tuple(sorted(types))
                elif kind == "angle" and len(tokens) >= 6:
                    section = "[angles]"
                    types = (tokens[-3], tokens[-2], tokens[-1])
                    canon_key = (min(types[0], types[2]), types[1], max(types[0], types[2]))
                elif kind == "torsion" and len(tokens) >= 7:
                    section = "[torsions]"
                    types = tuple(tokens[-4:])
                    canon_key = min(types, tuple(reversed(types)))
                elif kind == "improper" and len(tokens) >= 7:
                    section = "[impropers]"
                    types = tuple(tokens[-4:])
                    canon_key = types
                else:
                    continue

                if canon_key in seen_keys[section]:
                    continue
                seen_keys[section].add(canon_key)

                tails = _resolve_with_backbone_map(prm_index, section, types, bb_map)
                if tails is not None:
                    prefix = "".join(f"{atom_type:<11}" for atom_type in types)
                    for tail in tails:
                        self.resolved_bonded[section].append(f"{prefix} {' '.join(tail)}\n")
                    if section == "[bonds]":
                        resolved_new_bond = True
                    continue

                if section == "[bonds]":
                    raise MutationError(
                        f"Missing physical bond parameter for atom types {types[0]}-{types[1]} "
                        f"in {self.name} ({self.force_field}); refusing to assign a zero force constant."
                    )
                if section == "[angles]":
                    entry = f"{types[0]:11}{types[1]:11}{types[2]:11}{0.0: 8.2f}{110.0:>12.7}\n"
                elif section == "[torsions]":
                    entry = (
                        f"{types[0]:11}{types[1]:11}{types[2]:11}{types[3]:11}"
                        f"{0.0:<10.3f}{1:2d}.000{'0.000':>10}{'1':>10}\n"
                    )
                else:
                    entry = (
                        f"{types[0]:11}{types[1]:11}{types[2]:11}{types[3]:11}"
                        f"{0.0: 8.2f}{0.0:>12.7}\n"
                    )
                self.zero_force[section].append(entry)

            if pass_idx == 0 and not resolved_new_bond:
                break

        resolved_counts = {key: len(value) for key, value in self.resolved_bonded.items() if value}
        zero_counts = {key: len(value) for key, value in self.zero_force.items() if value}
        logger.info(
            f"Resolved backbone-aliased terms: {resolved_counts or 'none'}; "
            f"zero-force cross-topology terms: {zero_counts or 'none'}"
        )

        for leftover in glob.glob(str(self.inputfiles / "tmp*")):
            os.remove(leftover)

    def _parameter_files(self) -> list[Path]:
        """Return the parameter files the hybrid topology is built from."""
        return [Path(self._ff_spec.prm)] + [self.workdir / f"{c}.prm" for c in self.cofactors]

    def write_merged_prm(self) -> None:
        """Write the parameter file, including backbone-aliased and zero-force terms."""
        parameters = read_prm([str(path) for path in self._parameter_files()])

        self.prm_name = f"{Path(self.force_field).name}_merged.prm"
        with open(self.inputfiles / self.prm_name, "w") as out:
            out.write(
                provenance_header(
                    "QligFEP.qresfep.QresFEP.write_merged_prm",
                    details={
                        "Purpose": f"merged parameters with zero-force dual-topology terms for {self.name}",
                    },
                )
            )
            for section in _PARAMETER_SECTIONS:
                out.write(f"{section}\n")
                out.writelines(parameters[section])
                if self.resolved_bonded.get(section):
                    out.write(f"! Backbone-aliased physical {section.strip('[]')} dual topology\n")
                    out.writelines(self.resolved_bonded[section])
                    out.write("\n")
                if self.zero_force.get(section):
                    out.write(f"! Zero order {section.strip('[]')} dual topology\n")
                    out.writelines(self.zero_force[section])
                    out.write("\n")

    # ------------------------------------------------------------------
    # Coordinates
    # ------------------------------------------------------------------

    def write_complex(self) -> None:
        """Write the coordinates ``qprep`` builds the topology from."""
        if self.system == "protein":
            with open(self.inputfiles / "complex.pdb", "w") as out:
                for atoms in self.pdb.values():
                    for atom in atoms:
                        out.write(f"{pdb_parse_out(atom)}\n")
        else:
            self._write_reference_peptide()

    def _write_reference_peptide(self) -> None:
        """Cut the mutated residue out and cap it into a small reference peptide.

        The reference leg reproduces the same mutation with no protein around it,
        so the residue is extracted -- with its native neighbours or with
        synthetic Ala/Gly flanks -- and capped with ACE and NMA.
        """
        if self.tripeptide_flanks == "Z":  # keep the native neighbours
            source_residues = [self.q_position - 1, self.q_position, self.q_position + 1]
        else:
            source_residues = [self.q_position]

        missing = [residue for residue in source_residues if residue not in self.pdb]
        if missing:
            raise MutationError(
                f"Cannot build a native-sequence reference peptide: Q residue(s) {missing} "
                "are not in the prepared sphere. Use -t A, -t G or -t X instead."
            )

        try:
            peptide = build_reference_peptide(
                [self.pdb[residue] for residue in source_residues], self.tripeptide_flanks
            )
        except PeptideBuildError as error:
            raise MutationError(str(error)) from error

        renames = self._ff_spec.qresfep_caps
        serial = itertools.count(1)
        for atom in peptide:
            atom[1] = next(serial)
            if atom[4] in renames:  # the cap templates carry reference-template cap names
                residue_name, atom_names = renames[atom[4]]
                atom[2] = atom_names.get(atom[2], atom[2])
                atom[4] = residue_name

        self.system_size = len(peptide)
        complex_pdb = self.inputfiles / "complex.pdb"
        with open(complex_pdb, "w") as out:
            for atom in peptide:
                out.write(f"{pdb_parse_out(atom)}\n")
            self.counter_ions = self._append_counter_ions(out, len(peptide))

    def _append_counter_ions(self, out, first_free_serial: int) -> int:
        """Charge-match the reference sphere to the protein sphere.

        A mutation that changes the net charge leaves the two legs at different
        total charge, and that difference does not cancel in the thermodynamic
        cycle. Ions are placed on a shell inside the boundary to bring the
        reference sphere to the charge the protein sphere carries.

        Returns:
            The number of ions written.
        """
        if not (CHARGED_RESIDUES & {self.wild_type, self.mutant}):
            return 0

        from .counter_ions import minimize_coulomb_on_sphere

        charge = self.prep.total_charge
        if self.wild_type in ("ASP", "GLU"):
            charge += 1
        elif self.wild_type in ("ARG", "LYS", "HIP"):
            charge -= 1

        if charge == 0:
            return 0

        # Kept clear of the boundary shell, where the radial restraints act.
        placement_radius = int(self.radius) - 11
        positions = minimize_coulomb_on_sphere(abs(charge), placement_radius, self.center)
        ion = (
            self._ff_spec.ion_names["Cl-"]
            if charge < 0
            else self._ff_spec.ion_names.get("Na+", "SOD")
        )
        serial = first_free_serial
        for residue, (x, y, z) in enumerate(positions, start=6):
            serial += 1
            out.write(
                f"ATOM   {serial:4}  {ion} {ion}   {residue:3}     "
                f"{x:7.3f} {y:7.3f} {z:7.3f}  0.00  0.00           \n"
            )
        logger.info(f"Added {len(positions)} {ion} ion(s) to match the protein sphere charge")
        return len(positions)

    def write_water(self) -> None:
        """Copy the prepared water sphere, dropping molecules that clash with cofactors."""
        cofactor_coordinates = []
        for cofactor in self.cofactors:
            for line in (self.workdir / f"{cofactor}.pdb").read_text().splitlines():
                if line.startswith(("ATOM", "HETATM")):
                    atom = pdb_parse_in(line)
                    cofactor_coordinates.append([atom[8], atom[9], atom[10]])

        clashing: set[int] = set()
        waters: dict[int, list[str]] = {}
        for line in (self.workdir / "water.pdb").read_text().splitlines():
            if not line.startswith(("ATOM", "HETATM")):
                continue  # qprep rejects TITLE lines
            # Read the columns directly: qprep writes water.pdb without the
            # occupancy and B-factor fields, so a full PDB parse would fail.
            residue = int(line[22:26])
            waters.setdefault(residue, []).append(line)
            if not cofactor_coordinates:
                continue
            position = [float(line[30:38]), float(line[38:46]), float(line[46:54])]
            if any(euclidian_overlap(position, other, 1.6) for other in cofactor_coordinates):
                clashing.add(residue)

        with open(self.inputfiles / "water.pdb", "w") as out:
            out.write(f"{self.radius:.1f} SPHERE\n")
            for residue, lines in waters.items():
                if residue not in clashing:
                    out.write("\n".join(lines) + "\n")

        if clashing:
            logger.info(f"Removed {len(clashing)} water molecule(s) clashing with cofactors")

    # ------------------------------------------------------------------
    # Topology
    # ------------------------------------------------------------------

    def write_qprep(self) -> None:
        """Write the qprep input that builds the hybrid topology."""
        libraries = [self.hybrid_lib_name, self.ff_lib_name]
        libraries += [f"{cofactor}.lib" for cofactor in self.cofactors]

        # The protein leg reuses the water sphere built during preparation; the
        # reference peptide is small enough that qprep solvates it from scratch.
        water_res = (
            get_water_model(self._ff_spec.water_model).resname
            if self._ff_spec.water_model
            else "HOH"
        )
        solvent = "4 water.pdb" if self.system == "protein" else f"1 {water_res}"

        cysbonds = ""
        if self.system == "protein":
            cysbonds = "".join(
                f"addbond {first}:SG {second}:SG y\n" for first, second in self.prep.disulfides
            )

        density = (
            sphere_solute_density(self.protein_pdb, self.center, self.radius)
            if self.system == "protein"
            else 0.05794
        )
        params = QprepResFEPParameters(
            libraries=libraries,
            prm=self.prm_name,
            pdb="complex.pdb",
            center=" ".join(str(c) for c in self.center),
            sphere_radius=f"{self.radius:.1f}",
            solute_density=f"{density:.5f}",
            solvent=solvent,
            cysbonds=cysbonds,
        )
        (self.inputfiles / "qprep.inp").write_text(render_qprep_resfep_input(params))

    def run_qprep(self) -> None:
        """Build the topology and read back the atom numbering Q assigned."""
        # Dual-topology hybrid .lib entries carry nonzero mutant-dummy partial charges
        # (zeroed at MD runtime via FEP1.fep), making qprep's raw sum non-integral.
        self._run_qprep("qprep.inp", "qprep.out", allow_fractional_charge=True)
        self._read_topology_atom_ids()
        self._read_topology_size()

    def _read_topology_size(self) -> None:
        """Take the solute size from the topology rather than from the PDB.

        ``qprep`` builds atoms the input PDB does not carry -- the proton of a
        residue prepared in a neutral form (``GLU`` as ``GLH``), a missing
        N-terminal hydrogen -- so the complex PDB undercounts the solute. The
        whole-solute restraint of eq1--eq4 spans ``1..system_size``, and anything
        past that count moves unrestrained while the rest of the protein is held.

        Counter-ions are not part of it: they sit at the end of the solute, are
        held by their own wall restraint, and :meth:`_wall_restraints` addresses
        them as the atoms just past ``system_size``.
        """
        solute = 0
        for line in (self.inputfiles / "top_p.pdb").read_text().splitlines():
            if line.startswith("ATOM") and line[17:20].strip() not in _SOLVENT_RESIDUES:
                solute += 1

        size = solute - self.counter_ions
        if size != self.system_size:
            logger.debug(
                f"qprep built {solute - self.system_size - self.counter_ions} atom(s) the "
                f"input PDB did not carry; restraining {size} solute atoms, not "
                f"{self.system_size}"
            )
        self.system_size = size

    def _run_qprep(
        self,
        input_file: str,
        output_file: str,
        check: bool = True,
        allow_fractional_charge: bool = False,
    ) -> None:
        qprep_path = CLUSTER_DICT[self.cluster]["QPREP"]
        cwd = Path.cwd()
        try:
            os.chdir(self.inputfiles)
            if check:
                run_qprep(
                    qprep_path,
                    input_file,
                    output_file,
                    self.force_field,
                    allow_fractional_charge=allow_fractional_charge,
                )
            else:
                # The probe run is *expected* to report missing parameters, so
                # run_qprep's error check would reject it. qprep reads its
                # directives from stdin, hence the redirection.
                with open(input_file) as stdin, open(output_file, "w") as stdout:
                    subprocess.run([qprep_path], stdin=stdin, stdout=stdout, stderr=subprocess.STDOUT)
        finally:
            os.chdir(cwd)

    def _read_topology_atom_ids(self) -> None:
        """Record the topology atom index of every hybrid-residue atom.

        Everything downstream -- the FEP files, the distance restraints, the
        reference peptide's anchor -- addresses atoms by their index in the
        topology, which only ``qprep`` can assign. The hybrid residue is found by
        its ``<WT>2<MUT>`` name.
        """
        hybrid = self.pdb[self.q_position]
        position = itertools.count()
        self.anchor_atom = None

        for line in (self.inputfiles / "top_p.pdb").read_text().splitlines():
            if not line.startswith("ATOM"):
                continue
            tokens = line.split()
            serial, name, residue_name = tokens[1], tokens[2], tokens[3]
            if residue_name != self.hybrid_name:
                continue

            index = next(position)
            if index < len(hybrid):
                hybrid[index][1] = int(serial)
                hybrid[index][2] = name
                hybrid[index][8] = tokens[5]
                hybrid[index][9] = tokens[6]
                hybrid[index][10] = tokens[7]
            if name.upper() in amino_acids.SIDE_CHAIN_ATOM_NAMES:
                self.atom_ids[name] = serial
            if name == "CA":
                self.anchor_atom = int(serial)

        if not self.atom_ids:
            raise MutationError(
                f"No {self.hybrid_name} residue found in top_p.pdb. Check inputfiles/qprep.out."
            )

    # ------------------------------------------------------------------
    # Simulation inputs
    # ------------------------------------------------------------------

    def lambda_schedule(self) -> list[list[str]]:
        """Return the lambda values of each stage, in the order they are run."""
        if self.sampling == "exponential":
            # Each stage is steep at the end where its own topology switches, so
            # the two get mirrored spacing.
            return [
                resfep_lambda_ladder(self.windows, "exponential"),
                resfep_lambda_ladder(self.windows, "reverse_exponential"),
            ]
        schedule = resfep_lambda_ladder(self.windows, self.sampling)
        return [list(schedule), list(schedule)]

    def _distance_restraints(self) -> str:
        """Restrain equivalent heavy atoms of the two side chains onto each other."""
        wild_type_atoms, mutant_atoms = amino_acids.side_chain_pair(self.wild_type, self.mutant)
        pairs = amino_acids.match_heavy_atoms(
            wild_type_atoms, mutant_atoms, self.pdb[self.q_position]
        )
        lines = [
            f"{self.atom_ids[wt]} {self.atom_ids[mut]} "
            f"{RESTRAINT_LOW} {RESTRAINT_HIGH} {RESTRAINT_FORCE} 0"
            for wt, mut in pairs
            if wt in self.atom_ids and mut in self.atom_ids
        ]
        logger.info(f"{len(lines)} distance restraint(s) between the two side chains")
        return "\n".join(lines)

    def _anchor_restraint(self) -> str:
        """Hold the reference peptide at the centre of its sphere.

        With no protein around it the capped peptide would drift to the boundary,
        so its alpha carbon is pinned. The protein leg needs no such anchor.
        """
        if self.system == "protein" or self.anchor_atom is None:
            return ""
        return f"{self.anchor_atom} {self.anchor_atom} 1.0 0 0"

    def _wall_restraints(self) -> str:
        """Keep the charge-matching ions away from the boundary shell."""
        if not self.counter_ions:
            return ""
        first = self.system_size + 1
        return format_wall_restraints(
            first, first + self.counter_ions - 1, radius=int(self.radius) - 5, force=1.0
        )

    def _equilibration_lambdas(self) -> tuple[str, str]:
        """Return the lambda pair the equilibration runs at.

        Equilibration sits at the endpoint the first stage starts from. A mutation
        out of glycine runs in the opposite direction, since the transformation
        has to begin from the larger side chain.
        """
        if self.from_gly or self.start == "0.5":
            return "0.000", "1.000"
        return "1.000", "0.000"

    def _is_charge_changing_nonlinear(self) -> bool:
        """Return True when nonlinear soft-core sees > 1e-3 e net Q-charge change in either stage."""
        if self.softcore_method not in NONLINEAR_SOFTCORE_METHODS:
            return False
        atom_entries = self.merged_lib.get("[atoms]")
        if atom_entries:
            for first_stage in (True, False):
                net_0 = 0.0
                net_1 = 0.0
                for entry in atom_entries:
                    tokens = entry.split()
                    c0, c1 = self._charge_pair(tokens[1], tokens[3], first_stage)
                    net_0 += float(c0)
                    net_1 += float(c1)
                if abs(net_0 - net_1) > 1e-3:
                    return True
            return False
        if CHARGED_RESIDUES & {self.wild_type, self.mutant}:
            return True
        return any(abs(float(a) - float(b)) > 1e-3 for a, b in self.backbone_charges.values())

    def write_equilibration(self) -> None:
        """Write eq1 through eq5."""
        distance_restraints = self._distance_restraints()
        anchor = self._anchor_restraint()
        wall = self._wall_restraints()
        lambda1, lambda2 = self._equilibration_lambdas()
        perstate_born = self._is_charge_changing_nonlinear()

        configs = get_resfep_equilibration_configs(
            self.timestep,
            self.shell_radius,
            self.eq5_steps,
            separate_scaling=self.separate_scaling,
            hmr_mass=self.hmr_mass,
            hmr_qatoms=getattr(self, "hmr_qatoms", False),
            fast_nonbond=self.fast_nonbond,
            nb_precision=self.nb_precision,
            thermostat=self.thermostat,
            tau_t=self.tau_t,
        )
        for index, config in enumerate(configs):
            if self.thermostat == "csvr" and config.name == "eq5":
                config.params.random_seed = derive_window_seed(1, 0, self.seeds[0])
            if config.use_water_restraint:
                sequence_restraints = anchor
            else:
                sequence_restraints = format_sequence_restraint(
                    1, self.system_size, config.sequence_restraint_force
                )
            content = render_md_input(
                params=config.params,
                lambda1=lambda1,
                lambda2=lambda2,
                trajectory_file=f"{config.name}.dcd" if self.write_trajectories else None,
                final_file=f"{config.name}.re",
                restart_file=None if index == 0 else f"{configs[index - 1].name}.re",
                distance_restraints=distance_restraints,
                sequence_restraints=sequence_restraints,
                wall_restraints=wall,
                is_eq1=(index == 0),
            )
            if perstate_born:
                content = _inject_perstate_born_correction(content)
            (self.inputfiles / f"{config.name}.inp").write_text(content)

    def write_production(self) -> list[list[str]]:
        """Write the production MD inputs of both stages.

        Returns:
            The MD basenames of each stage, in run order.
        """
        distance_restraints = self._distance_restraints()
        anchor = self._anchor_restraint()
        wall = self._wall_restraints()
        perstate_born = self._is_charge_changing_nonlinear()
        config = get_production_config(
            self.timestep,
            self.shell_radius,
            steps=self.production_steps,
            interval_output=5,
            separate_scaling=self.separate_scaling,
            hmr_mass=self.hmr_mass,
            hmr_qatoms=getattr(self, "hmr_qatoms", False),
            fast_nonbond=self.fast_nonbond,
            nb_precision=self.nb_precision,
            thermostat=self.thermostat,
            tau_t=self.tau_t,
        )

        stage_files = []
        win_idx = 0
        for stage, lambdas in enumerate(self.lambda_schedule(), start=1):
            windows = []
            for window in range(self.windows):
                if self.start == "0.5" and stage == 1:
                    value = 1.000 - float(lambdas[-window - 1])
                else:
                    value = float(lambdas[window])

                first, second = f"{value:.3f}", f"{1.000 - value:.3f}"
                basename = f"md_{stage}_{first}_{second}".replace(".", "")
                # Glycine mutations and mid-lambda starts run the transformation the
                # other way round; the file name keeps the canonical order so the
                # analysis and the run script can still find the windows.
                if self.from_gly or (self.start == "0.5" and stage == 1):
                    first, second = second, first
                windows.append((basename, first, second))

            stage_weights = [second for _, _, second in windows]
            names = []
            previous = "eq5.re"  # stage 2 inherits stage 1's endpoint under this name
            for basename, first, second in windows:
                win_idx += 1
                foreign = (
                    neighbour_state2_weights(second, stage_weights)
                    if self.softcore_method in NONLINEAR_SOFTCORE_METHODS
                    else None
                )
                win_params = (
                    dc_replace(
                        config.params,
                        random_seed=derive_window_seed(1, win_idx, self.seeds[0]),
                    )
                    if config.params.thermostat == "csvr"
                    else config.params
                )

                content = render_md_input(
                    params=win_params,
                    lambda1=first,
                    lambda2=second,
                    trajectory_file=f"{basename}.dcd" if self.write_trajectories else None,
                    final_file=f"{basename}.re",
                    restart_file=previous,
                    energy_file=f"{basename}.en",
                    distance_restraints=distance_restraints,
                    sequence_restraints=anchor,
                    wall_restraints=wall,
                    foreign_lambdas=foreign,
                )
                if perstate_born:
                    content = _inject_perstate_born_correction(content)
                (self.inputfiles / f"{basename}.inp").write_text(content)
                names.append(basename)
                previous = f"{basename}.re"
            stage_files.append(names)

        return stage_files

    def write_qfep(self) -> None:
        """Write the qfep header; the run script appends each stage's energy files."""
        content = render_qfep_input(
            total_lambdas=self.windows,
            temperature=float(self.temperature.split(",")[0]),
            windows=self.windows,
            energy_files=[],
        )
        (self.inputfiles / "qfep.inp").write_text(content + "\n")

    # ------------------------------------------------------------------
    # FEP files
    # ------------------------------------------------------------------

    def write_fep_files(self) -> None:
        """Write FEP1.fep and FEP2.fep.

        A mutation out of glycine has its two stages swapped, so that the
        transformation always begins from the larger side chain.
        """
        vdw_parameters = read_prm([str(self._ff_spec.prm)])["[atom_types]"]

        filenames = list(FEP_STAGES)
        if self.from_gly:
            filenames.reverse()

        for stage_name, filename in zip(FEP_STAGES, filenames):
            content = self._render_fep_file(stage_name == "FEP1.fep", vdw_parameters)
            (self.inputfiles / filename).write_text(content)

    def _render_fep_file(self, is_first_stage: bool, vdw_parameters: list[str]) -> str:
        hybrid = self.pdb[self.q_position]
        nonlinear = self.softcore_method in NONLINEAR_SOFTCORE_METHODS
        lines = [
            f"! Dual topology QresFEP: {self.hybrid_name}",
            "",
            "[FEP]",
            "   states 2",
            f"   softcore_use_max_potential {'off' if nonlinear else 'on'}",
        ]
        if nonlinear:
            lines.append(f"   softcore_method {self.softcore_method}")
        lines += ["", "[atoms]"]
        for index, atom in enumerate(hybrid, start=1):
            lines.append(f"{index:4d} {atom[1]:4d} ! {atom[2]:<4s}")

        charge_pairs, type_pairs = [], []
        lines += ["", "[change_charges]"]
        for index, entry in enumerate(self.merged_lib["[atoms]"], start=1):
            tokens = entry.split()
            first, second = self._charge_pair(tokens[1], tokens[3], is_first_stage)
            charge_pairs.append((float(first), float(second)))
            lines.append(f"{index:4d}{first:>10s}{second:>10s}")

        # Q-atom LJ parameters per type: A and B of the first LJ code.
        lj_parameters = {}
        lines += ["", "[atom_types]"]
        types = [entry.split() for entry in vdw_parameters if len(entry.split()) >= 7]
        dummy_type = self._ff_spec.dummy_type
        if not any(tokens[0] == dummy_type[0] for tokens in types):  # e.g. libraries whose .prm omits DUM
            types.append([dummy_type[0], dummy_type[1], "0.0", *dummy_type[2:]])
        for tokens in types:
            try:
                lj_parameters[tokens[0]] = (float(tokens[1]), float(tokens[3]))
                # Keep fixed-width alignment when fields fit, but never glue >=10-char OpenFF v2 values.
                t0 = f"{tokens[0]:<8s}" if len(tokens[0]) < 8 else f"{tokens[0]} "
                cols = [f"{v:>10s}" if len(v) < 10 else f" {v}" for v in (tokens[1], tokens[3], tokens[4], tokens[5], tokens[6])]
                lines.append(f"{t0}{cols[0]}{cols[1]}  0.0  0.0{cols[2]}{cols[3]}{cols[4]}")
            except ValueError:
                # Preserve exact column-header formatting of legacy parameter files.
                lines.append(
                    f"{tokens[0]:<8s}{tokens[1]:>10s}{tokens[3]:>10s}  0.0  0.0"
                    f"{tokens[4]:>10s}{tokens[5]:>10s}{tokens[6]:>10s}"
                )

        lines += ["", "[change_atoms]"]
        for index, entry in enumerate(self.merged_lib["[atoms]"], start=1):
            tokens = entry.split()
            first, second = self._type_pair(tokens[1], tokens[2], is_first_stage)
            type_pairs.append((first, second))
            lines.append(f"{index:4d}{first:>10s}{second:>10s}")

        if nonlinear:
            net = [sum(pair[state] for pair in charge_pairs) for state in (0, 1)]
            if abs(net[0] - net[1]) > 1e-3:
                logger.info(
                    f"{self.softcore_method} soft-core stage ({'FEP1' if is_first_stage else 'FEP2'}) "
                    f"for {self.name} changes net Q-charge ({net[0]:+.4f} -> {net[1]:+.4f}); "
                    "emitting perstate_born_correction on / charge_correction off in .inp inputs."
                )

        dummy_name = dummy_type[0]
        lines += ["", "[softcore]"]
        for index, entry in enumerate(self.merged_lib["[atoms]"], start=1):
            name = entry.split()[1]
            if nonlinear:
                walls = tuple(lj_parameters[atom_type] for atom_type in type_pairs[index - 1])
                flags = nonlinear_activation_flags(
                    charge_pairs[index - 1],
                    walls,
                    is_backbone=(name in self.backbone and dummy_name not in type_pairs[index - 1]),
                )
                pair = (str(flags[0]), str(flags[1]))
            elif name in self.backbone:
                pair = ("0", "0")  # the shared backbone is never softcored
            elif is_first_stage:
                pair = ("0", SOFTCORE_MAX_POTENTIAL)
            else:
                pair = (SOFTCORE_MAX_POTENTIAL, "0")
            lines.append(f"{index:4d}{pair[0]:>10s}{pair[1]:>10s}")

        # The two side chains occupy the same space and must not see each other.
        lines += ["", "[excluded_pairs]"]
        side_chain = [(atom[1], atom[2]) for atom in hybrid if atom[2] not in self.backbone]
        wild_type_serials = [serial for serial, name in side_chain if not name.islower()]
        mutant_serials = [serial for serial, name in side_chain if name.islower()]
        for first_serial in wild_type_serials:
            for second_serial in mutant_serials:
                lines.append(f"{first_serial:6d}{second_serial:6d}{'1':>5s}{'1':>5s}")

        # No bond spans the two topologies, so nothing needs zeroing here.
        lines += ["", "[bond_types]", "", "[change_bonds]", ""]
        lines += ["[angle_types]", "", "[change_angles]"] + self._zero_angles()
        lines += ["", "[torsion_types]", "", "[change_torsions]"] + self._zero_torsions()

        return "\n".join(lines) + "\n"

    def _charge_pair(self, name: str, charge: str, is_first_stage: bool) -> tuple[str, str]:
        """Return one hybrid atom's charge in both states of a stage."""
        if name.islower():  # mutant side chain: charged in stage 2
            if self.from_gly and name == "ha":
                return ("0.000", charge) if is_first_stage else (charge, charge)
            return ("0.000", "0.000") if is_first_stage else ("0.000", charge)

        # wild-type side chain: discharged in stage 1
        if self.to_gly and name == "HA":
            return (charge, charge) if is_first_stage else (charge, "0.000")
        if name in self.backbone:
            # The shared backbone takes the mutant's charges in the stage that also handles the
            # glycine HA atoms (stage 2, or stage 1 out of glycine, whose stages run swapped). In
            # OPLS-AA/M only CA next to glycine differs; ff14SB backbone charges are per residue.
            wild_type, mutant = self.backbone_charges.get(name, (charge, charge))
            if self.from_gly:
                return (wild_type, mutant) if is_first_stage else (mutant, mutant)
            return (wild_type, wild_type) if is_first_stage else (wild_type, mutant)
        return (charge, "0.000") if is_first_stage else ("0.000", "0.000")

    def _type_pair(self, name: str, atom_type: str, is_first_stage: bool) -> tuple[str, str]:
        """Return one hybrid atom's type in both states of a stage."""
        dummy = self._ff_spec.dummy_type[0]
        if name.islower():  # mutant side chain (glycine's ha included): grown in during stage 2
            return (dummy, atom_type) if is_first_stage else (atom_type, atom_type)

        if self.to_gly and name == "HA":
            return (atom_type, atom_type) if is_first_stage else (atom_type, dummy)
        if name in self.backbone:
            return (atom_type, atom_type)
        return (atom_type, atom_type) if is_first_stage else (atom_type, dummy)

    def _zero_angles(self) -> list[str]:
        """Zero the angles that would couple the two side chains through CA."""
        if self.from_gly:
            angles = [
                ("HA3", "CA", "cb"), ("HA2", "CA", "cb"),
                ("HA3", "CA", "ha"), ("HA2", "CA", "ha"),
            ]
        elif self.to_gly:
            angles = [
                ("ha3", "CA", "CB"), ("ha2", "CA", "CB"),
                ("ha3", "CA", "HA"), ("ha2", "CA", "HA"),
            ]
        else:
            angles = [("CB", "CA", "cb")]

        lines = []
        for names in angles:
            if not all(name in self.atom_ids for name in names):
                logger.debug(f"Skipping zero-angle {names}: not every atom is in the topology")
                continue
            ids = [self.atom_ids[name] for name in names]
            lines.append(f"{ids[0]:>6s}{ids[1]:>6s}{ids[2]:>6s}{0:>5d}{0:>5d}")
        return lines

    def _zero_torsions(self) -> list[str]:
        """Zero the chi1 torsions that would couple the two side chains."""
        lines = []
        for residue in (self.wild_type, self.mutant):
            atoms = amino_acids.chi1_atoms(residue)
            if not atoms:  # glycine has no chi1
                continue

            is_mutant = residue == self.mutant
            atoms = [atom.lower() if is_mutant else atom.upper() for atom in atoms]
            core = ["cb", "CA"] if is_mutant else ["CB", "CA"]
            if self.from_gly and is_mutant:
                dummies = ["HA2", "HA3"]
            elif self.to_gly and not is_mutant:
                dummies = ["ha2", "ha3"]
            elif is_mutant:
                dummies = ["CB"]
            else:
                dummies = ["cb"]

            for atom in atoms:
                for dummy in dummies:
                    names = [atom, core[0], core[1], dummy]
                    if not all(name in self.atom_ids for name in names):
                        logger.debug(
                            f"Skipping zero-torsion {names}: not every atom is in the topology"
                        )
                        continue
                    ids = [self.atom_ids[name] for name in names]
                    lines.append(f"{ids[0]:>6s}{ids[1]:>6s}{ids[2]:>6s}{ids[3]:>6s}{0:>4d}{0:>4d}")
        return lines

    # ------------------------------------------------------------------
    # Job scripts
    # ------------------------------------------------------------------

    def write_runfile(self, stage_files: list[list[str]]) -> None:
        """Write the cluster run script driving both FEP stages.

        Raises:
            MutationError: If asked for a local profile. The two stages have to be
                chained through a job that carries stage 1's endpoint into stage 2,
                which only the SLURM script does; emitting it for LOCAL would
                produce a script that cannot run.
        """
        if self.cluster in _LOCAL_CLUSTERS:
            raise MutationError(
                "QresFEP has no local run script: the two FEP stages must be chained, "
                "which only the cluster script does. Pick a cluster profile from "
                "settings.py, or run the generated eq*.inp / md_*.inp by hand."
            )

        template = Path(CONFIGS["INPUT_DIR"]) / "run_resfep.sh"
        target = self.inputfiles / f"run{self.cluster}.sh"

        cluster_cfg = CLUSTER_DICT[self.cluster]
        io_opts = resolve_io_options(
            cluster_cfg,
            compact_outputs=getattr(self, "compact_outputs", None),
            scratch_dir=getattr(self, "scratch_dir", None),
        )
        substitutions = {k: v for k, v in cluster_cfg.items() if isinstance(v, str)}
        for _bin_key in ("QDYN", "QDYNP", "QDYN_NEQ", "QPREP", "QFEP", "QCALC"):
            if _bin_key in substitutions:
                substitutions[_bin_key] = quote_shell_assignment_or_cmd(substitutions[_bin_key])
        substitutions["TIME"] = format_slurm_time_block(cluster_cfg)
        substitutions["FEPS"] = " ".join(FEP_STAGES)
        substitutions["JOBNAME"] = f"{self.system[0]}_{self.name}"
        substitutions["TOTAL_JOBS"] = str(self.replicates * len(self.temperature.split(",")))
        substitutions["TEMP_VAR"] = self.temperature.replace(",", " ")
        substitutions["RANDOM_SEEDS"] = " ".join(str(seed) for seed in self.seeds)
        substitutions["SCRATCH_DIR_VAR"] = io_opts["scratch_dir"]
        substitutions["ARCHIVE_LOGS_VAR"] = "1" if io_opts["archive_logs"] else "0"
        substitutions["COMPACT_OUTPUTS_VAR"] = "1" if io_opts["compact_outputs"] else "0"
        # Stage 2 restarts from stage 1's last window.
        substitutions["RESTARTFILE"] = f"{stage_files[0][-1]}.re"

        use_mpi = CLUSTER_DICT[self.cluster].get("USE_MPI", True)
        qdyn_has_spaces = " " in str(cluster_cfg.get("QDYN", ""))
        qdyn_ref = '"$qdyn"' if qdyn_has_spaces else "$qdyn"
        mpirun = (
            f"time mpirun -n $SLURM_NTASKS --map-by core --bind-to core {qdyn_ref}"
            if use_mpi
            else f"time {qdyn_ref}"
        )
        equilibration = [
            Path(path).stem for path in sorted(glob.glob(str(self.inputfiles / "eq*.inp")))
        ]

        nonlinear = self.softcore_method in NONLINEAR_SOFTCORE_METHODS
        in_qfep_block = False
        with open(template) as source, open(target, "w") as out:
            for line in source:
                if line.strip() == "#SBATCH -A ACCOUNT" and "ACCOUNT" not in substitutions:
                    continue
                # Nonlinear soft-core is not linear in lambda, so qfep's
                # reconstruction is invalid; the stage is analysed with BAR on
                # the foreign work qdyn writes to the .fhe files instead.
                if nonlinear and line.strip() == "#QFEP_BEGIN":
                    in_qfep_block = True
                    out.write(_FOREIGN_BAR_STAGE)
                    continue
                if in_qfep_block:
                    in_qfep_block = line.strip() != "#QFEP_END"
                    continue
                out.write(replace(line, substitutions))

                if line.strip() == "#EQ_FILES":
                    for name in equilibration:
                        out.write(f"{mpirun} {name}.inp > {name}.log\n")
                for marker, stage in (("#RUN_1_FILES", 0), ("#RUN_2_FILES", 1)):
                    if line.strip() == marker:
                        for name in stage_files[stage]:
                            out.write(f"echo {name}\n{mpirun} {name}.inp > {name}.log\n")
                if line.strip() == "#CLEANUP":
                    if self.mbar:
                        out.write(
                            "if [ -f qfep.inp ]; then\n"
                            "    _py_cmd=\"$(command -v python3 || command -v python || true)\"\n"
                            "    if [ -n \"$_py_cmd\" ]; then\n"
                            "        \"$_py_cmd\" -c \"from QligFEP.estimators import write_energies_npz; "
                            "write_energies_npz('.')\" 2>/dev/null || "
                            "echo \"WARNING: failed to write energies.npz\"\n"
                            "    fi\n"
                            "fi\n"
                        )
                    if self.to_clean:
                        out.write(
                            "rm -f -- "
                            + " ".join(f"*{suffix}" for suffix in self.to_clean)
                            + "\n"
                        )

        target.chmod(target.stat().st_mode | stat.S_IEXEC)

    def write_submitfile(self) -> None:
        """Write the FEP_submit.sh wrapper that queues the run script."""
        if self.cluster in _LOCAL_CLUSTERS:
            return
        template = Path(CONFIGS["ROOT_DIR"]) / "INPUTS" / "FEP_submit.sh"
        target = self.directory / "FEP_submit.sh"
        target.write_text(replace(template.read_text(), {"RUNFILE": f"run{self.cluster}.sh"}))
        target.chmod(target.stat().st_mode | stat.S_IEXEC)

    # ------------------------------------------------------------------

    def run(self) -> Path:
        """Generate every input file for this mutation.

        Returns:
            The FEP directory that was created.
        """
        self.read_prep()
        self.create_environment()
        self.read_pdb()
        self.write_hybrid_lib()
        self.write_complex()
        self.find_missing_bonded()
        self.write_merged_prm()
        self.write_water()
        self.write_qprep()
        self.run_qprep()
        self.write_equilibration()
        stage_files = self.write_production()
        self.write_fep_files()
        self.write_qfep()
        self.write_runfile(stage_files)
        self.write_submitfile()
        logger.info(f"Wrote {self.directory}")
        return self.directory
