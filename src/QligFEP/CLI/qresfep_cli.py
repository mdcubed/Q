"""Command line interface for setting up amino-acid mutation FEP (QresFEP)."""

import argparse
import datetime
import json
import random
from pathlib import Path
from typing import Optional

from ..logger import logger, setup_logger
from ..provenance import provenance_record
from ..qresfep import QRESFEP_FORCE_FIELD, QRESFEP_FORCE_FIELDS, QresFEP
from ..resfep_protocols import DEFAULT_PRODUCTION_STEPS, RESFEP_PROTOCOLS, apply_protocol
from ..settings.settings import CLUSTER_DICT


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="qresfep",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description=(
            "Generate the input files for an amino-acid mutation FEP, using the dual-topology "
            "protocol. Run `qprep_prot` first: this reads its prep.json, prepared protein PDB "
            "and water.pdb from the working directory.\n\n"
            "The mutant residue must also be present as <MUT><POSITION>.pdb (e.g. ALA39.pdb), "
            "holding that residue alone, positioned on the wild-type backbone.\n\n"
            "A complete calculation needs both legs:\n"
            f"  qresfep -m LEU39ALA -mc A -S protein    -FF {QRESFEP_FORCE_FIELD} -c SNELLIUS\n"
            f"  qresfep -m LEU39ALA -mc A -S tripeptide -FF {QRESFEP_FORCE_FIELD} -c SNELLIUS"
        ),
    )

    required = parser.add_argument_group("required arguments")
    required.add_argument(
        "-m",
        "--mutation",
        dest="mutation",
        required=True,
        help=(
            "The mutation, as <wild-type><position><mutant> (e.g. LEU39ALA or L39A). "
            "The position is the residue number in the PDB given to `qprep_prot`."
        ),
    )
    required.add_argument(
        "-mc",
        "--mutchain",
        dest="chain",
        required=True,
        help="Chain of the mutated residue, as in the input PDB.",
    )
    required.add_argument(
        "-S",
        "--system",
        dest="system",
        required=True,
        choices=["protein", "tripeptide"],
        help=(
            "Which leg of the thermodynamic cycle to set up: `protein` for the mutation in "
            "the folded protein, `tripeptide` for the capped reference peptide. "
            "ddG_fold is the difference between the two."
        ),
    )
    required.add_argument(
        "-c",
        "--cluster",
        dest="cluster",
        required=True,
        choices=list(CLUSTER_DICT.keys()),
        help="Cluster the run scripts are written for; profiles live in settings.py.",
    )

    optional = parser.add_argument_group("optional arguments")
    optional.add_argument(
        "-FF",
        "--forcefield",
        dest="force_field",
        default=QRESFEP_FORCE_FIELD,
        choices=list(QRESFEP_FORCE_FIELDS),
        help=(
            "Force field, which must match the one used for `qprep_prot`: "
            f"{', '.join(QRESFEP_FORCE_FIELDS)}. Defaults to {QRESFEP_FORCE_FIELD}."
        ),
    )
    optional.add_argument(
        "-t",
        "--tripeptide",
        dest="tripeptide_flanks",
        default="A",
        choices=["A", "G", "X", "Z"],
        help=(
            "Residues flanking the mutated one in the reference peptide: A (Ala), G (Gly), "
            "X (none), Z (the native neighbours). Z gives less stable results for "
            "charge-changing mutations. Defaults to A."
        ),
    )
    optional.add_argument(
        "-w",
        "--windows",
        dest="windows",
        type=int,
        default=25,
        help=(
            "Lambda windows *per stage*. A dual-topology mutation runs two stages, so the "
            "total is twice this number. Defaults to 25."
        ),
    )
    optional.add_argument(
        "-s",
        "--sampling",
        dest="sampling",
        default="exponential",
        choices=["linear", "sigmoidal", "exponential", "reverse_exponential"],
        help=(
            "Lambda spacing. `exponential` gives stage 1 exponential and stage 2 "
            "reverse-exponential spacing, concentrating windows where each stage is "
            "steep. Defaults to exponential."
        ),
    )
    optional.add_argument(
        "-l",
        "--start",
        dest="start",
        default="1",
        choices=["1", "0.5", "0"],
        help="Lambda endpoint the simulations start from. Defaults to 1.",
    )
    optional.add_argument(
        "-ts",
        "--timestep",
        dest="timestep",
        default="2fs",
        choices=["1fs", "2fs", "3fs", "4fs"],
        help="Simulation timestep; SHAKE/LINCS on hydrogens follows it (4fs requires --hmr-mass > 0). Defaults to 2fs.",
    )
    optional.add_argument(
        "--hmr-mass",
        dest="hmr_mass",
        type=float,
        default=0.0,
        help="Target hydrogen mass (amu) for HMR (0.0 disables; e.g. 3.024 for 4fs).",
    )
    optional.add_argument(
        "--hmr-qatoms",
        dest="hmr_qatoms",
        action="store_true",
        default=False,
        help="Apply HMR mass repartitioning to Q-atoms as well (disabled by default for alchemical stability).",
    )
    optional.add_argument(
        "--fast-nonbond",
        dest="fast_nonbond",
        choices=["on", "off"],
        default=None,
        help="Q6 [MD] fast_nonbond setting (on/off; omitted to use engine default).",
    )
    optional.add_argument(
        "--nb-precision",
        dest="nb_precision",
        choices=["double", "mixed"],
        default=None,
        help="Q6 [MD] nb_precision setting (double/mixed; defaults to double when --fast-nonbond on).",
    )
    optional.add_argument(
        "--thermostat",
        dest="thermostat",
        choices=["berendsen", "csvr"],
        default=None,
        help="Q6 [MD] thermostat (berendsen or csvr; omitted uses engine default berendsen).",
    )
    optional.add_argument(
        "--tau-t",
        dest="tau_t",
        type=float,
        default=None,
        help="Thermostat relaxation time tau_T in fs for eq5/production (defaults to 100.0 for csvr).",
    )
    optional.add_argument(
        "--compact-outputs",
        dest="compact_outputs",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Archive Q logs (.tar.gz) and remove bulky .dcd/.en/.re/.top/.inp on completion (default: cluster profile).",
    )
    optional.add_argument(
        "--scratch-dir",
        dest="scratch_dir",
        type=str,
        default=None,
        help="Node-local scratch base directory (e.g. /scratch, or 'off' to disable; default: cluster profile).",
    )
    optional.add_argument(
        "-T",
        "--temperature",
        dest="temperature",
        default="298",
        help="Temperature in K; several as 'T1,T2,...'. Defaults to 298.",
    )
    optional.add_argument(
        "-r",
        "--replicates",
        dest="replicates",
        type=int,
        default=10,
        help="Independent repeats. Defaults to 10.",
    )
    optional.add_argument(
        "-eqs",
        "--eq5-steps",
        dest="eq5_steps",
        type=int,
        default=None,
        help=(
            "Length of the final equilibration (eq5) in steps, overriding the default "
            "0.1 ns (50,000 steps at 2 fs), the same length as ligand FEP. Use it to "
            "match a set that was equilibrated for longer."
        ),
    )
    optional.add_argument(
        "-ps",
        "--production-steps",
        dest="production_steps",
        type=int,
        default=DEFAULT_PRODUCTION_STEPS,
        help=f"Production length per lambda window in steps. Defaults to {DEFAULT_PRODUCTION_STEPS}.",
    )
    optional.add_argument(
        "-cof",
        "--cofactors",
        dest="cofactors",
        nargs="*",
        help="Cofactor basenames; each needs a .pdb, .lib and .prm in the working directory.",
    )
    optional.add_argument(
        "-clean",
        "--files-to-clean",
        dest="to_clean",
        nargs="+",
        default=None,
        help=(
            "Suffixes to delete once a run finishes, e.g. `-clean dcd` to drop trajectories. "
            "Defaults to keeping everything."
        ),
    )
    optional.add_argument(
        "--no-trajectories",
        dest="write_trajectories",
        action="store_false",
        default=True,
        help="Disable DCD output in every equilibration and production input.",
    )
    optional.add_argument(
        "--separate-scaling",
        dest="separate_scaling",
        choices=["on", "off"],
        default="on",
        help="Set Q's separate_scaling option. Defaults to on.",
    )
    optional.add_argument(
        "-sc",
        "--softcore-method",
        dest="softcore_method",
        choices=["standard", "gapsys", "beutler"],
        default="standard",
        help=(
            "Soft-core method. 'standard' is the legacy maximum-potential soft-core analysed "
            "with qfep. 'gapsys' and 'beutler' are lambda-dependent soft-cores analysed with "
            "foreign-work BAR (qligfep_fhe_analyze), using perstate_born_correction when "
            "net Q-charge changes."
        ),
    )
    optional.add_argument(
        "--protocol",
        dest="protocol",
        choices=list(RESFEP_PROTOCOLS),
        default="custom",
        help=(
            "Named protocol preset: qresfep2 (-w 50 -s sigmoidal -t Z -ps 10000), "
            "manuscript, or custom. Defaults to custom."
        ),
    )
    optional.add_argument(
        "--manuscript-settings",
        action="store_true",
        help="Force the residue-FEP manuscript protocol settings.",
    )
    optional.add_argument(
        "--mbar",
        dest="mbar",
        action="store_true",
        help="Archive energies.npz per replicate for MBAR/pybar analysis (WP-06).",
    )
    seed_options = optional.add_mutually_exclusive_group()
    seed_options.add_argument(
        "-rs",
        "--random_state",
        dest="random_state",
        type=int,
        default=None,
        help="Seed for the per-replicate random seeds, for reproducible runs. Defaults to None.",
    )
    seed_options.add_argument(
        "--seeds",
        dest="seeds",
        nargs="+",
        type=int,
        default=None,
        help=(
            "Explicit MD random seed for each replicate. The number of values must equal "
            "--replicates; mutually exclusive with --random-state."
        ),
    )
    optional.add_argument(
        "-log",
        "--log-level",
        dest="log",
        default="info",
        choices=["trace", "debug", "info", "warning", "error", "critical"],
        help="Log level. Defaults to info.",
    )
    args = parser.parse_args()
    if args.manuscript_settings and args.protocol not in ("custom", "manuscript"):
        parser.error(f"--manuscript-settings cannot be combined with --protocol {args.protocol}")
    if args.manuscript_settings:
        args.protocol = "manuscript"
    if args.protocol != "custom":
        apply_protocol(args, args.protocol)
    return args


def main(args: Optional[argparse.Namespace] = None, **kwargs) -> Path:
    """Set up one mutation leg.

    Args:
        args: Parsed command line arguments.
        kwargs: Overrides passed straight to :class:`~QligFEP.qresfep.QresFEP`.

    Returns:
        The FEP directory that was created.
    """
    parameters = {}
    if args is not None:
        setup_logger(level=args.log.upper())
        rng = random.Random(args.random_state)
        seeds = (
            list(args.seeds)
            if args.seeds is not None
            else [rng.randint(1, 9999) for _ in range(args.replicates)]
        )
        parameters = {
            "mutation": args.mutation,
            "chain": args.chain,
            "system": args.system,
            "force_field": args.force_field,
            "cluster": args.cluster,
            "windows": args.windows,
            "sampling": args.sampling,
            "start": args.start,
            "timestep": args.timestep,
            "temperature": args.temperature,
            "replicates": args.replicates,
            "tripeptide_flanks": args.tripeptide_flanks,
            "eq5_steps": args.eq5_steps,
            "production_steps": args.production_steps,
            "cofactors": args.cofactors,
            "to_clean": args.to_clean,
            "write_trajectories": args.write_trajectories,
            "separate_scaling": args.separate_scaling == "on",
            "seeds": seeds,
            "softcore_method": args.softcore_method,
            "hmr_mass": getattr(args, "hmr_mass", 0.0),
            "hmr_qatoms": getattr(args, "hmr_qatoms", False),
            "fast_nonbond": getattr(args, "fast_nonbond", None),
            "nb_precision": getattr(args, "nb_precision", None),
            "thermostat": getattr(args, "thermostat", None),
            "tau_t": getattr(args, "tau_t", None),
            "compact_outputs": getattr(args, "compact_outputs", None),
            "scratch_dir": getattr(args, "scratch_dir", None),
            "mbar": getattr(args, "mbar", False),
        }
    parameters.update(kwargs)

    run = QresFEP(**parameters)
    directory = run.run()

    # Record resolved values, including defaults; analysis uses `start` to infer
    # the direction of each stage.
    (directory / "inputfiles" / "resfep_config.json").write_text(
        json.dumps(
            {
                "mutation": run.name,
                "wild_type": run.wild_type,
                "position": run.position,
                "mutant": run.mutant,
                "chain": run.chain,
                "system": run.system,
                "force_field": run.force_field,
                "cluster": run.cluster,
                "windows": run.windows,
                "sampling": run.sampling,
                "start": run.start,
                "timestep": run.timestep,
                "temperature": run.temperature,
                "replicates": run.replicates,
                "tripeptide_flanks": run.tripeptide_flanks,
                "eq5_steps": run.eq5_steps,
                "production_steps": run.production_steps,
                "cofactors": run.cofactors,
                "to_clean": run.to_clean,
                "write_trajectories": run.write_trajectories,
                "separate_scaling": run.separate_scaling,
                "softcore_method": run.softcore_method,
                "hmr_mass": run.hmr_mass,
                "hmr_qatoms": run.hmr_qatoms,
                "fast_nonbond": run.fast_nonbond,
                "nb_precision": run.nb_precision,
                "thermostat": run.thermostat,
                "tau_t": run.tau_t,
                "compact_outputs": run.compact_outputs,
                "scratch_dir": run.scratch_dir,
                "seeds": run.seeds,
                "manuscript_settings": bool(args is not None and getattr(args, "manuscript_settings", False)),
                "q_position": run.q_position,
                "hybrid_residue": run.hybrid_name,
                "sphere_radius": run.radius,
                "sphere_center": run.center,
                "time": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                **provenance_record(),
            },
            indent=4,
        )
    )
    logger.info(f"{run.name} ({run.system}) set up in {directory}")
    return directory


def main_exe():
    args = parse_arguments()
    main(args)


if __name__ == "__main__":
    main_exe()
