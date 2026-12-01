"""Command-line entrypoints for QABFE setup (`qabfe`) and analysis (`qabfe_analyze`)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ..logger import logger, setup_logger
from ..qabfe.analysis import analyze_abfe
from ..qabfe.neq import QNEQABFEConfig, QNEQABFESetup, analyze_neq_abfe
from ..qabfe.setup import QABFEConfig, QABFESetup, _default_windows
from ..settings.settings import CLUSTER_DICT


def build_setup_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="qabfe",
        description="Set up staged equilibrium or non-equilibrium (NEQ-TI) ABFE / hydration calculations for Q6.",
    )
    parser.add_argument("--protocol", choices=["eq", "neq"], default="eq", help="ABFE protocol: eq or neq")
    parser.add_argument("--ligand", type=Path, required=True, help="Ligand structure (.sdf/.pdb)")
    parser.add_argument("--ligand-pdb", type=Path, default=None, help="Ligand PDB file (defaults to <ligand>.pdb)")
    parser.add_argument("--ligand-lib", type=Path, default=None, help="Ligand Q .lib file (defaults to <ligand>.lib)")
    parser.add_argument("--ligand-prm", type=Path, default=None, help="Ligand Q .prm file (defaults to <ligand>.prm)")
    parser.add_argument("--protein", type=Path, default=None, help="Prepared protein/system PDB (required for abfe mode)")
    parser.add_argument("--water", type=Path, default=None, help="Optional prepared water sphere PDB")
    parser.add_argument("--trajectory", type=Path, default=None, help="Optional trajectory (.dcd/.pdb) for Boresch anchors")
    parser.add_argument("-o", "--out", type=Path, required=True, help="Output directory")
    parser.add_argument("--mode", choices=["abfe", "hydration"], default="abfe")
    parser.add_argument(
        "-ff",
        "--ff",
        default="AMBER14sb",
        choices=["AMBER14sb", "OPLS2015", "OPLS2005", "OPLSAAM", "CHARMM36"],
        help="Force field",
    )
    parser.add_argument("--charge-mode", choices=["auto", "coion", "pb", "none"], default="auto")
    parser.add_argument("--softcore-method", choices=["beutler", "gapsys"], default="beutler")
    parser.add_argument(
        "--foreign-targets",
        choices=["all", "adjacent"],
        default="all",
        help="Foreign-lambda targets written per equilibrium window: 'all' (MBAR+BAR, default) or 'adjacent' (k+/-1 BAR-only)",
    )
    parser.add_argument("--sphere-radius", type=float, default=25.0, help="Spherical boundary radius in Angstrom")
    parser.add_argument("--center", type=float, nargs=3, metavar=("X", "Y", "Z"), default=None)
    parser.add_argument("-c", "--cluster", choices=sorted(CLUSTER_DICT.keys()), default="ILF")
    parser.add_argument("--q-bin", type=Path, default=None, help="Path to directory with qdyn/qdynp/qprep/qfep")
    parser.add_argument("--apbs-bin", type=Path, default=Path("/projects/ilfgrid/apps/pymol/bin/apbs"))
    parser.add_argument("-r", "--replicates", type=int, default=5)
    parser.add_argument("-T", "--temperature", type=float, default=298.15)
    parser.add_argument("--timestep", choices=["1fs", "2fs", "3fs", "4fs"], default="2fs")
    parser.add_argument(
        "--hmr-mass",
        type=float,
        default=0.0,
        help="Target hydrogen mass (amu) for HMR (0.0 disables; e.g. 2.5 for 3fs, 3.024 for 4fs)",
    )
    parser.add_argument(
        "--fast-nonbond",
        choices=["on", "off"],
        default=None,
        help="Q6 [MD] fast_nonbond setting (on/off; omitted to use engine default)",
    )
    parser.add_argument(
        "--nb-precision",
        choices=["double", "mixed"],
        default=None,
        help="Q6 [MD] nb_precision setting (double/mixed; omitted to use engine default)",
    )
    parser.add_argument(
        "--thermostat",
        choices=["berendsen", "csvr"],
        default=None,
        help="Q6 [MD] thermostat (berendsen or csvr; omitted uses engine default berendsen)",
    )
    parser.add_argument(
        "--tau-t",
        type=float,
        default=None,
        help="Thermostat relaxation time tau_T in fs for eq5/production (defaults to 100.0 for csvr, 10.0 for berendsen)",
    )
    parser.add_argument(
        "--compact-outputs",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Archive Q logs (.tar.gz/.gz) and remove bulky intermediates on completion (default: cluster profile)",
    )
    parser.add_argument(
        "--scratch-dir",
        type=str,
        default=None,
        help="Node-local scratch base directory (e.g. /scratch, or 'off' to disable; default: cluster profile)",
    )
    parser.add_argument("--lig-resname", default="LIG")
    parser.add_argument(
        "--symmetry-correction",
        choices=["off", "anchor"],
        default="off",
        help="Ligand rotational symmetry correction mode (default: off -> dG_sym = 0; anchor -> proper 3D anchor orbit)",
    )
    parser.add_argument(
        "--ligand-sigma",
        type=int,
        default=None,
        help="Manual override for ligand symmetry number sigma_lig (>= 1; sets sigma_method=manual)",
    )
    parser.add_argument("--cysbond", default="auto", help="Disulfide bonds: 'auto', 'none', or '81_160,246_250'")
    parser.add_argument("--eq-steps", type=int, default=None, help="Steps per eq1..eq4 stage")
    parser.add_argument("--eq-final-steps", type=int, default=None, help="Steps for eq5 stage")
    parser.add_argument("--prod-steps", type=int, default=None, help="MD steps per equilibrium window (--protocol eq)")
    parser.add_argument("--eq-prod-steps", type=int, default=None, help="End-state equilibrium steps (--protocol neq)")
    parser.add_argument("--n-restr-windows", type=int, default=None)
    parser.add_argument("--n-elec-windows", type=int, default=None)
    parser.add_argument("--n-vdw-windows", type=int, default=None)
    parser.add_argument("--n-switches", type=int, default=100, help="NEQ switches per direction per replicate (--protocol neq)")
    parser.add_argument("--switch-steps", type=int, default=250000, help="MD steps per NEQ switch (--protocol neq)")
    parser.add_argument("--work-interval", type=int, default=100, help="Work output interval in steps (--protocol neq)")
    parser.add_argument("--smoke", action="store_true", help="Compact window counts/steps for smoke tests")
    parser.add_argument("--dry-run", action="store_true", help="Generate inputs without running qprep")
    parser.add_argument("--skip-pb", action="store_true", help="Skip calling APBS during setup")
    parser.add_argument("--log", default="INFO", help="Logging level")
    return parser


def main_setup(argv: list[str] | None = None) -> None:
    parser = build_setup_parser()
    args = parser.parse_args(argv)
    setup_logger(level=args.log.upper())

    lig_sdf = args.ligand if args.ligand.suffix.lower() in {".sdf", ".mol"} else None
    lig_pdb = args.ligand_pdb or (args.ligand if args.ligand.suffix.lower() == ".pdb" else args.ligand.with_suffix(".pdb"))

    if args.protocol == "neq":
        neq_cfg = QNEQABFEConfig(
            ligand_sdf=lig_sdf,
            ligand_pdb=lig_pdb,
            ligand_lib=args.ligand_lib,
            ligand_prm=args.ligand_prm,
            protein_pdb=args.protein,
            water_pdb=args.water,
            trajectory_path=args.trajectory,
            out_dir=args.out,
            mode=args.mode,
            forcefield=args.ff,
            charge_mode=args.charge_mode,
            softcore_method=args.softcore_method,
            sphere_radius=args.sphere_radius,
            center=tuple(args.center) if args.center is not None else None,
            cluster=args.cluster,
            q_bin=args.q_bin,
            apbs_bin=args.apbs_bin,
            replicates=args.replicates,
            temperature=args.temperature,
            timestep=args.timestep,
            hmr_mass=args.hmr_mass,
            fast_nonbond=args.fast_nonbond,
            nb_precision=args.nb_precision,
            thermostat=getattr(args, "thermostat", None),
            tau_t=getattr(args, "tau_t", None),
            compact_outputs=getattr(args, "compact_outputs", None),
            scratch_dir=getattr(args, "scratch_dir", None),
            n_switches=args.n_switches,
            switch_steps=args.switch_steps,
            work_interval=args.work_interval,
            symmetry_correction=args.symmetry_correction,
            ligand_sigma=args.ligand_sigma,
            lig_resname=args.lig_resname,
            cysbond=args.cysbond,
            smoke=args.smoke,
            dry_run=args.dry_run,
            run_pb=not args.skip_pb,
        )
        if args.eq_steps is not None:
            neq_cfg.eq_steps = args.eq_steps
        if args.eq_final_steps is not None:
            neq_cfg.eq_final_steps = args.eq_final_steps
        if args.eq_prod_steps is not None:
            neq_cfg.eq_prod_steps = args.eq_prod_steps
        manifest = QNEQABFESetup(neq_cfg).run()
        print(
            f"QNEQ-ABFE setup written to {args.out} "
            f"(protocol=neq, mode={manifest['mode']}, charge_mode={manifest['charge_mode']})"
        )
        return

    cfg = QABFEConfig(
        ligand_sdf=lig_sdf,
        ligand_pdb=lig_pdb,
        ligand_lib=args.ligand_lib,
        ligand_prm=args.ligand_prm,
        protein_pdb=args.protein,
        water_pdb=args.water,
        trajectory_path=args.trajectory,
        out_dir=args.out,
        mode=args.mode,
        forcefield=args.ff,
        charge_mode=args.charge_mode,
        softcore_method=args.softcore_method,
        foreign_targets=args.foreign_targets,
        sphere_radius=args.sphere_radius,
        center=tuple(args.center) if args.center is not None else None,
        cluster=args.cluster,
        q_bin=args.q_bin,
        apbs_bin=args.apbs_bin,
        replicates=args.replicates,
        temperature=args.temperature,
        timestep=args.timestep,
        hmr_mass=args.hmr_mass,
        fast_nonbond=args.fast_nonbond,
        nb_precision=args.nb_precision,
        thermostat=getattr(args, "thermostat", None),
        tau_t=getattr(args, "tau_t", None),
        compact_outputs=getattr(args, "compact_outputs", None),
        scratch_dir=getattr(args, "scratch_dir", None),
        symmetry_correction=args.symmetry_correction,
        ligand_sigma=args.ligand_sigma,
        lig_resname=args.lig_resname,
        cysbond=args.cysbond,
        smoke=args.smoke,
        dry_run=args.dry_run,
        run_pb=not args.skip_pb,
    )
    if args.eq_steps is not None:
        cfg.eq_steps = args.eq_steps
    if args.eq_final_steps is not None:
        cfg.eq_final_steps = args.eq_final_steps
    if args.prod_steps is not None:
        cfg.prod_steps = args.prod_steps
    if args.n_restr_windows is not None:
        cfg.restr_lambdas = _default_windows(args.n_restr_windows)
    if args.n_elec_windows is not None:
        cfg.elec_lambdas = _default_windows(args.n_elec_windows)
    if args.n_vdw_windows is not None:
        if args.n_vdw_windows == 21:
            logger.warning(
                "--n-vdw-windows 21 overrides the default tail-dense vdW lambda schedule "
                "with a uniform linspace(0.0, 1.0, 21) schedule."
            )
        cfg.vdw_lambdas = _default_windows(args.n_vdw_windows)

    manifest = QABFESetup(cfg).run()
    print(f"QABFE setup written to {args.out} (mode={manifest['mode']}, charge_mode={manifest['charge_mode']})")


def build_analyze_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="qabfe_analyze",
        description="Analyze equilibrium (MBAR/BAR) or NEQ-TI (Crooks/BAR) QABFE results.",
    )
    parser.add_argument("project_dir", type=Path, help="QABFE project directory")
    parser.add_argument("--protocol", choices=["eq", "neq"], default="eq", help="ABFE protocol: eq or neq")
    parser.add_argument("-T", "--temperature", type=float, default=298.15)
    parser.add_argument("--skip", type=int, default=0, help="Initial samples to discard per window (eq)")
    parser.add_argument("--stride", type=int, default=1, help="Sample stride (eq)")
    parser.add_argument("--n-boot", type=int, default=200, help="Bootstrap resamples (neq)")
    parser.add_argument(
        "--symmetry-correction",
        choices=["off", "anchor"],
        default=None,
        help=(
            "Optional post-hoc symmetry override ('off' zeros manifest dG_sym; 'anchor' recomputes "
            "proper 3D anchor-orbit symmetry from boresch_params.json + complex_merged.pdb + ligand; "
            "default reads run_manifest.json)"
        ),
    )
    parser.add_argument(
        "--ligand-sigma",
        type=int,
        default=None,
        help="Optional post-hoc manual ligand symmetry number override (>= 1)",
    )
    parser.add_argument("-o", "--output-dir", type=Path, default=None, help="Output directory (defaults to project_dir)")
    parser.add_argument("--json", action="store_true", help="Print JSON summary instead of text table")
    return parser


def main_analyze(argv: list[str] | None = None) -> None:
    parser = build_analyze_parser()
    args = parser.parse_args(argv)
    if args.protocol == "neq":
        res = analyze_neq_abfe(
            args.project_dir,
            temperature=args.temperature,
            n_boot=args.n_boot,
            output_dir=args.output_dir,
            symmetry_correction=args.symmetry_correction,
            ligand_sigma=args.ligand_sigma,
        )
    else:
        res = analyze_abfe(
            args.project_dir,
            temperature=args.temperature,
            skip=args.skip,
            stride=args.stride,
            output_dir=args.output_dir,
            symmetry_correction=args.symmetry_correction,
            ligand_sigma=args.ligand_sigma,
        )
    if args.json:
        print(json.dumps(res, indent=2))
    else:
        print(res["formatted_summary"])
