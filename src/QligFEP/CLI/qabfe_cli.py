"""Command-line entrypoints for QABFE setup (`qabfe`), batch (`qabfe_batch`), and analysis (`qabfe_analyze`)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from ..forcefields.registry import default_forcefield, list_forcefields
from ..logger import logger, setup_logger
from ..pipeline.qabfe_batch import analyze_qabfe_batch, run_qabfe_batch
from ..qabfe.analysis import (
    QABFEAnalysisContextError,
    analyze_abfe,
    enforce_neq_cycle_completeness,
    resolve_qabfe_analysis_context,
)
from ..qabfe.charge_correction import parse_membrane_slab_override, resolve_apbs_bin
from ..qabfe.neq import QNEQABFEConfig, QNEQABFESetup, analyze_neq_abfe
from ..qabfe.setup import QABFEConfig, QABFESetup, _default_windows
from ..settings.settings import CLUSTER_DICT


def _parse_sphere_center(
    center_args: list[float] | None,
    sphere_center_str: str | None,
) -> tuple[float, float, float] | None:
    if center_args is not None and sphere_center_str is not None:
        raise ValueError("Specify either --center X Y Z or --sphere-center x,y,z, not both")
    if sphere_center_str is not None:
        parts = [p.strip() for p in sphere_center_str.split(",") if p.strip()]
        if len(parts) != 3:
            raise ValueError(
                f"Invalid --sphere-center {sphere_center_str!r}; expected comma-separated 'x,y,z'"
            )
        return (float(parts[0]), float(parts[1]), float(parts[2]))
    if center_args is not None:
        return (float(center_args[0]), float(center_args[1]), float(center_args[2]))
    return None


def _add_common_abfe_options(parser: argparse.ArgumentParser) -> None:
    """Register single- and batch-ligand QABFE setup options without duplicating FF lists."""
    parser.add_argument("--protocol", choices=["eq", "neq"], default="eq", help="ABFE protocol: eq or neq")
    parser.add_argument("--protein", type=Path, default=None, help="Prepared protein/system PDB (required for abfe mode)")
    parser.add_argument("--water", type=Path, default=None, help="Optional prepared water sphere PDB")
    parser.add_argument("--trajectory", type=Path, default=None, help="Optional trajectory (.dcd/.pdb) for Boresch anchors")
    parser.add_argument("-o", "--out", type=Path, required=True, help="Output directory")
    parser.add_argument("--mode", choices=["abfe", "hydration"], default="abfe")
    parser.add_argument(
        "-ff",
        "--ff",
        default=default_forcefield("qabfe"),
        choices=list(list_forcefields("qabfe")),
        help="Force field",
    )
    parser.add_argument(
        "--charge-mode",
        "--charge-correction",
        dest="charge_mode",
        choices=["auto", "coion", "pb", "none"],
        default="auto",
        help="Charge correction mode for net-charged ligands (auto, coion, pb, none)",
    )
    parser.add_argument("--softcore-method", choices=["beutler", "gapsys"], default="beutler")
    parser.add_argument(
        "--foreign-targets",
        choices=["all", "adjacent"],
        default="adjacent",
        help="Foreign-lambda targets written per equilibrium window: 'adjacent' (k+/-1 BAR-only, default) or 'all' (MBAR+BAR)",
    )
    parser.add_argument(
        "--sphere-radius",
        type=float,
        default=None,
        help="Spherical boundary radius in Angstrom (default: 25.0, or 28.0 when --membrane preset is active)",
    )
    parser.add_argument(
        "--water-radius",
        type=float,
        default=None,
        help="Optional water-leg spherical radius in Angstrom (batch mode; defaults to --sphere-radius)",
    )
    parser.add_argument("--center", type=float, nargs=3, metavar=("X", "Y", "Z"), default=None)
    parser.add_argument(
        "--sphere-center",
        type=str,
        default=None,
        metavar="X,Y,Z",
        help="Shared receptor-frame sphere center as comma-separated 'x,y,z' (recommended across congeneric series)",
    )
    parser.add_argument(
        "--membrane",
        nargs="?",
        const="on",
        default="off",
        choices=["auto", "on", "off"],
        help="Membrane ABFE preset (sphere_radius=28 A, co-ion clearance=7 A, vdw_complex_ns=0.5); pass --membrane or --membrane auto/on/off",
    )
    parser.add_argument(
        "--membrane-slab",
        type=str,
        default=None,
        metavar="Z_MIN,Z_MAX",
        help="Explicit hydrophobic membrane core z-bounds 'z_min,z_max' in Angstrom (overrides auto-detection)",
    )
    parser.add_argument(
        "--env-charge-mode",
        choices=["none", "distributed"],
        default="none",
        help="Environment charge treatment in APBS coion_residual mode (default: none; optional: distributed)",
    )
    parser.add_argument(
        "--neutralize-sphere",
        choices=["off", "boundary_titrate", "counterions"],
        default="off",
        help="Neutralize interior non-ligand environment net charge in complex sphere",
    )
    parser.add_argument(
        "--neutralize-protect-radius",
        type=float,
        default=16.0,
        help="Minimum radius (A) from sphere center for boundary_titrate residue titration (default: 16.0)",
    )
    parser.add_argument(
        "--coion-env-restraint-k",
        type=float,
        default=0.0,
        help="Optional harmonic restraint force constant (kcal/mol/A^2) on mobile lipid headgroups/sidechains within 8 A of coion_xyz",
    )
    parser.add_argument(
        "--hrex",
        action="store_true",
        default=False,
        help="Enable file-based HREX on complex/3.vdw (shorthand for --hrex-stages complex/3.vdw)",
    )
    parser.add_argument(
        "--hrex-stages",
        nargs="+",
        default=None,
        help="Explicit stage keys to run with HREX (e.g. complex/3.vdw)",
    )
    parser.add_argument(
        "--hrex-swap-ps",
        type=float,
        default=2.5,
        help="HREX exchange interval in ps (default: 2.5)",
    )
    parser.add_argument(
        "--hrex-workers",
        type=int,
        default=None,
        help="Worker count passed to hrex_driver (--workers)",
    )
    parser.add_argument(
        "--gcmc",
        action="store_true",
        default=False,
        help="Enable Grand Canonical Monte Carlo (GCMC) solvent sampling on pocket waters",
    )
    parser.add_argument(
        "--gcmc-stages",
        nargs="+",
        default=None,
        help="Stage keys for GCMC solvent sampling when --gcmc is enabled (default: complex/1.restr complex/2.elec complex/3.vdw)",
    )
    parser.add_argument(
        "--gcmc-radius",
        type=float,
        default=6.0,
        help="GCMC spherical insertion/deletion region radius in A (default: 6.0)",
    )
    parser.add_argument(
        "--gcmc-ghost-waters",
        type=int,
        default=64,
        help="Number of trailing ghost reservoir waters in topology for GCMC (default: 64)",
    )
    parser.add_argument(
        "--gcmc-interval",
        type=int,
        default=250,
        help="MD steps between GCMC Monte Carlo cycles (default: 250)",
    )
    parser.add_argument(
        "--gcmc-trials",
        type=int,
        default=5,
        help="Number of GCMC insertion/deletion trials per cycle (default: 5)",
    )
    parser.add_argument(
        "--gcmc-adams-b",
        type=float,
        default=None,
        help="Explicit Adams excess chemical potential parameter B (default: auto-calibrated from water_model and T)",
    )
    parser.add_argument(
        "--gcmc-center",
        type=str,
        default=None,
        metavar="X,Y,Z",
        help="Optional explicit GCMC pocket center 'x,y,z' in A (default: sphere center)",
    )
    parser.add_argument("-c", "--cluster", choices=sorted(CLUSTER_DICT.keys()), default="ILF")
    parser.add_argument("--q-bin", type=Path, default=None, help="Path to directory with qdyn/qdynp/qprep/qfep")
    parser.add_argument("--apbs-bin", type=Path, default=Path(resolve_apbs_bin()))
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
        "--hmr-qatoms",
        action="store_true",
        default=False,
        help="Opt-in: apply HMR to perturbed Q-atoms as well (default: off to avoid water/2.vdw shift)",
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
        help="Thermostat relaxation time tau_T in fs for eq5/production (defaults to 10.0 for csvr/berendsen)",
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
    parser.add_argument(
        "--vdw-complex-ns",
        type=float,
        default=None,
        help="Independent per-window duration in ns for complex/3.vdw (recommended >= 0.5-1.0 ns for POPC GPCRs)",
    )
    parser.add_argument("--eq-prod-steps", type=int, default=None, help="End-state equilibrium steps (--protocol neq)")
    parser.add_argument(
        "--energy-interval",
        type=int,
        default=None,
        help="Explicit [intervals] energy step cadence (disables stage-length auto-scaling)",
    )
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


def _add_batch_options(parser: argparse.ArgumentParser) -> None:
    """Register options specific to multi-ligand QABFE batch setup."""
    parser.add_argument("--apo-ref", type=Path, default=None, help="Optional shared apo reference directory")
    parser.add_argument("--exp-key", default="r_exp_dg", help="SDF property name holding experimental dG (kcal/mol)")
    parser.add_argument("--workers", type=int, default=1, help="Parallel worker count for parameterization and setup")
    parser.add_argument("--resume", action="store_true", help="Skip ligands already prepared/parameterized in --out")
    parser.add_argument("--am1bcc", action="store_true", help="Use AM1-BCC instead of NAGL partial charges in OpenFF")
    parser.add_argument("--openff-ff", default="openff-2.3.0.offxml", help="OpenFF force field XML name")
    parser.add_argument("--nagl-model", default="openff-gnn-am1bcc-1.0.0.pt", help="OpenFF NAGL charge model name")
    parser.add_argument(
        "--per-ligand-center",
        action="store_true",
        default=False,
        help="Disable shared batch centroid and center each ligand on its own COM (warns; not recommended for series)",
    )
    parser.add_argument("--fail-fast", action="store_true", help="Abort batch immediately on the first ligand error")
    parser.add_argument("--json", action="store_true", help="Print JSON batch manifest summary")


def build_setup_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="qabfe",
        description="Set up staged equilibrium or non-equilibrium (NEQ-TI) ABFE / hydration calculations for Q6.",
    )
    parser.add_argument("--ligand", type=Path, required=False, default=None, help="Ligand structure (.sdf/.pdb)")
    parser.add_argument(
        "--sdf-batch",
        nargs="?",
        const="__FROM_LIGAND__",
        default=None,
        help="Multi-ligand SDF file or directory of .sdf/.mol2 files for batch QABFE setup",
    )
    parser.add_argument("--ligand-pdb", type=Path, default=None, help="Ligand PDB file (defaults to <ligand>.pdb)")
    parser.add_argument("--ligand-lib", type=Path, default=None, help="Ligand Q .lib file (defaults to <ligand>.lib)")
    parser.add_argument("--ligand-prm", type=Path, default=None, help="Ligand Q .prm file (defaults to <ligand>.prm)")
    _add_common_abfe_options(parser)
    _add_batch_options(parser)
    return parser


def build_batch_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="qabfe_batch",
        description="Parameterize and set up multi-ligand QABFE (Eq or NEQ) campaigns against a shared receptor.",
    )
    parser.add_argument(
        "--ligands",
        "--sdf-batch",
        "--ligand",
        dest="ligands",
        type=Path,
        required=True,
        help="Multi-ligand SDF file or directory containing .sdf/.mol2 ligand files",
    )
    _add_common_abfe_options(parser)
    _add_batch_options(parser)
    return parser


def _resolve_hrex_stages(args: argparse.Namespace) -> tuple[str, ...]:
    raw_stages = getattr(args, "hrex_stages", None)
    if raw_stages:
        out: list[str] = []
        for item in raw_stages:
            for tok in str(item).split(","):
                tok_s = tok.strip()
                if tok_s:
                    out.append(tok_s)
        return tuple(dict.fromkeys(out))
    if getattr(args, "hrex", False):
        return ("complex/3.vdw",)
    return ()


def _resolve_gcmc_stages(args: argparse.Namespace) -> tuple[str, ...]:
    raw_stages = getattr(args, "gcmc_stages", None)
    if raw_stages:
        out: list[str] = []
        for item in raw_stages:
            for tok in str(item).split(","):
                tok_s = tok.strip()
                if tok_s:
                    out.append(tok_s)
        return tuple(dict.fromkeys(out))
    return ("complex/3.vdw",)


def _run_batch_from_args(args: argparse.Namespace, ligand_source: Path) -> dict[str, Any]:
    resolved_center = _parse_sphere_center(args.center, getattr(args, "sphere_center", None))
    resolved_gcmc_center = _parse_sphere_center(getattr(args, "gcmc_center", None), None)
    resolved_slab = parse_membrane_slab_override(getattr(args, "membrane_slab", None))
    manifest = run_qabfe_batch(
        ligands=ligand_source,
        out_dir=args.out,
        protein_pdb=args.protein,
        water_pdb=args.water,
        trajectory_path=args.trajectory,
        apo_ref=args.apo_ref,
        protocol=args.protocol,
        mode=args.mode,
        forcefield=args.ff,
        charge_mode=args.charge_mode,
        softcore_method=args.softcore_method,
        foreign_targets=args.foreign_targets,
        sphere_radius=args.sphere_radius,
        water_radius=args.water_radius,
        center=resolved_center,
        per_ligand_center=bool(getattr(args, "per_ligand_center", False)),
        membrane_slab=resolved_slab,
        membrane_preset=getattr(args, "membrane", "off"),
        env_charge_mode=getattr(args, "env_charge_mode", "none"),
        neutralize_sphere=getattr(args, "neutralize_sphere", "off"),
        neutralize_protect_radius_A=float(getattr(args, "neutralize_protect_radius", 16.0)),
        coion_env_restraint_k=float(getattr(args, "coion_env_restraint_k", 0.0)),
        hrex_stages=_resolve_hrex_stages(args),
        hrex_swap_ps=float(getattr(args, "hrex_swap_ps", 2.5)),
        hrex_workers=getattr(args, "hrex_workers", None),
        gcmc=bool(getattr(args, "gcmc", False)),
        gcmc_stages=_resolve_gcmc_stages(args),
        gcmc_radius_A=float(getattr(args, "gcmc_radius", 6.0)),
        gcmc_ghost_waters=int(getattr(args, "gcmc_ghost_waters", 64)),
        gcmc_interval=int(getattr(args, "gcmc_interval", 100)),
        gcmc_trials=int(getattr(args, "gcmc_trials", 10)),
        gcmc_adams_b=getattr(args, "gcmc_adams_b", None),
        gcmc_center=resolved_gcmc_center,
        cluster=args.cluster,
        q_bin=args.q_bin,
        apbs_bin=args.apbs_bin,
        replicates=args.replicates,
        temperature=args.temperature,
        timestep=args.timestep,
        hmr_mass=args.hmr_mass,
        hmr_qatoms=bool(getattr(args, "hmr_qatoms", False)),
        fast_nonbond=args.fast_nonbond,
        nb_precision=args.nb_precision,
        thermostat=args.thermostat,
        tau_t=args.tau_t,
        compact_outputs=args.compact_outputs,
        scratch_dir=args.scratch_dir,
        symmetry_correction=args.symmetry_correction,
        ligand_sigma=args.ligand_sigma,
        lig_resname=args.lig_resname,
        cysbond=args.cysbond,
        eq_steps=args.eq_steps,
        eq_final_steps=args.eq_final_steps,
        prod_steps=args.prod_steps,
        interval_energy=args.energy_interval,
        vdw_complex_ns=getattr(args, "vdw_complex_ns", None),
        eq_prod_steps=args.eq_prod_steps,
        n_restr_windows=args.n_restr_windows,
        n_elec_windows=args.n_elec_windows,
        n_vdw_windows=args.n_vdw_windows,
        n_switches=args.n_switches,
        switch_steps=args.switch_steps,
        work_interval=args.work_interval,
        smoke=args.smoke,
        dry_run=args.dry_run,
        run_pb=not args.skip_pb,
        exp_key=args.exp_key,
        workers=args.workers,
        resume=args.resume,
        use_am1bcc=args.am1bcc,
        openff_forcefield=args.openff_ff,
        nagl_model=args.nagl_model,
        fail_fast=args.fail_fast,
    )
    if args.json:
        print(json.dumps(manifest, indent=2))
    else:
        print(
            f"QABFE batch setup written to {args.out} "
            f"(protocol={manifest['protocol']}, total={manifest['n_total']}, "
            f"prepared={manifest['n_prepared']}, skipped={manifest['n_skipped']}, failed={manifest['n_failed']}; "
            f"manifest={manifest['manifest_path']}, submit={manifest['submit_script']})"
        )
    if manifest["n_failed"] > 0 and manifest["n_prepared"] + manifest["n_skipped"] == 0:
        raise RuntimeError(f"All {manifest['n_failed']} ligand(s) in QABFE batch failed setup")
    return manifest


def _normalize_negative_csv_argv(argv: list[str] | None) -> list[str] | None:
    """Convert `['--membrane-slab', '-15.5,15.5']` into `['--membrane-slab=-15.5,15.5']`
    (and likewise for `--sphere-center`) so argparse does not mistake negative CSV values for flags.
    """
    if argv is None:
        import sys
        raw = list(sys.argv[1:])
    else:
        raw = list(argv)
    out: list[str] = []
    i = 0
    while i < len(raw):
        tok = raw[i]
        if tok in {"--membrane-slab", "--sphere-center", "--gcmc-center"} and i + 1 < len(raw) and raw[i + 1].startswith("-"):
            out.append(f"{tok}={raw[i + 1]}")
            i += 2
        else:
            out.append(tok)
            i += 1
    return out


def main_setup(argv: list[str] | None = None) -> None:
    parser = build_setup_parser()
    args = parser.parse_args(_normalize_negative_csv_argv(argv))
    setup_logger(level=args.log.upper())

    if args.sdf_batch is not None:
        batch_src = args.ligand if args.sdf_batch == "__FROM_LIGAND__" else Path(args.sdf_batch)
        if batch_src is None:
            parser.error("--sdf-batch requires a path or --ligand pointing to a multi-ligand SDF/directory")
        _run_batch_from_args(args, batch_src)
        return

    if args.ligand is None:
        parser.error("one of --ligand or --sdf-batch is required")

    lig_sdf = args.ligand if args.ligand.suffix.lower() in {".sdf", ".mol"} else None
    lig_pdb = args.ligand_pdb or (args.ligand if args.ligand.suffix.lower() == ".pdb" else args.ligand.with_suffix(".pdb"))

    resolved_center = _parse_sphere_center(args.center, getattr(args, "sphere_center", None))
    resolved_gcmc_center = _parse_sphere_center(getattr(args, "gcmc_center", None), None)
    resolved_slab = parse_membrane_slab_override(getattr(args, "membrane_slab", None))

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
            center=resolved_center,
            membrane_slab=resolved_slab,
            membrane_preset=getattr(args, "membrane", "off"),
            env_charge_mode=getattr(args, "env_charge_mode", "none"),
            neutralize_sphere=getattr(args, "neutralize_sphere", "off"),
            neutralize_protect_radius_A=float(getattr(args, "neutralize_protect_radius", 16.0)),
            coion_env_restraint_k=float(getattr(args, "coion_env_restraint_k", 0.0)),
            gcmc=bool(getattr(args, "gcmc", False)),
            gcmc_stages=_resolve_gcmc_stages(args),
            gcmc_radius_A=float(getattr(args, "gcmc_radius", 6.0)),
            gcmc_ghost_waters=int(getattr(args, "gcmc_ghost_waters", 64)),
            gcmc_interval=int(getattr(args, "gcmc_interval", 100)),
            gcmc_trials=int(getattr(args, "gcmc_trials", 10)),
            gcmc_adams_b=getattr(args, "gcmc_adams_b", None),
            gcmc_center=resolved_gcmc_center,
            cluster=args.cluster,
            q_bin=args.q_bin,
            apbs_bin=args.apbs_bin,
            replicates=args.replicates,
            temperature=args.temperature,
            timestep=args.timestep,
            hmr_mass=args.hmr_mass,
            hmr_qatoms=bool(getattr(args, "hmr_qatoms", False)),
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
        center=resolved_center,
        membrane_slab=resolved_slab,
        membrane_preset=getattr(args, "membrane", "off"),
        env_charge_mode=getattr(args, "env_charge_mode", "none"),
        neutralize_sphere=getattr(args, "neutralize_sphere", "off"),
        neutralize_protect_radius_A=float(getattr(args, "neutralize_protect_radius", 16.0)),
        coion_env_restraint_k=float(getattr(args, "coion_env_restraint_k", 0.0)),
        hrex_stages=_resolve_hrex_stages(args),
        hrex_swap_ps=float(getattr(args, "hrex_swap_ps", 2.5)),
        hrex_workers=getattr(args, "hrex_workers", None),
        gcmc=bool(getattr(args, "gcmc", False)),
        gcmc_stages=_resolve_gcmc_stages(args),
        gcmc_radius_A=float(getattr(args, "gcmc_radius", 6.0)),
        gcmc_ghost_waters=int(getattr(args, "gcmc_ghost_waters", 64)),
        gcmc_interval=int(getattr(args, "gcmc_interval", 100)),
        gcmc_trials=int(getattr(args, "gcmc_trials", 10)),
        gcmc_adams_b=getattr(args, "gcmc_adams_b", None),
        gcmc_center=resolved_gcmc_center,
        cluster=args.cluster,
        q_bin=args.q_bin,
        apbs_bin=args.apbs_bin,
        replicates=args.replicates,
        temperature=args.temperature,
        timestep=args.timestep,
        hmr_mass=args.hmr_mass,
        hmr_qatoms=bool(getattr(args, "hmr_qatoms", False)),
        vdw_complex_ns=getattr(args, "vdw_complex_ns", None),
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
    if args.energy_interval is not None:
        cfg.interval_energy = int(args.energy_interval)
        cfg.auto_scale_energy_interval = False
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


def main_batch(argv: list[str] | None = None) -> None:
    parser = build_batch_parser()
    args = parser.parse_args(_normalize_negative_csv_argv(argv))
    setup_logger(level=args.log.upper())
    _run_batch_from_args(args, args.ligands)


def build_analyze_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="qabfe_analyze",
        description="Analyze equilibrium (MBAR/BAR), NEQ-TI (Crooks/BAR), or batch QABFE results.",
    )
    parser.add_argument("project_dir", nargs="?", type=Path, default=None, help="QABFE project or batch directory")
    parser.add_argument(
        "--batch",
        nargs="?",
        const="__FROM_POS__",
        default=None,
        help="Analyze a multi-ligand QABFE batch directory and write abfe_benchmark_summary.{csv,json}",
    )
    parser.add_argument(
        "--protocol",
        choices=["eq", "neq"],
        default=None,
        help="ABFE protocol: eq or neq (default: from run_manifest.json / project tree; a conflicting value is an error)",
    )
    parser.add_argument(
        "-T",
        "--temperature",
        type=float,
        default=None,
        help=(
            "Analysis temperature in K (default: run_manifest.json temperature_K, else the single FEP1/<T> "
            "folder, else 298.15). Must match the manifest when both are given."
        ),
    )
    parser.add_argument("--skip", type=int, default=0, help="Initial samples to discard per window (eq)")
    parser.add_argument("--stride", type=int, default=1, help="Sample stride (eq)")
    parser.add_argument("--n-boot", type=int, default=200, help="Bootstrap resamples (neq)")
    parser.add_argument("--n-bench-boot", type=int, default=1000, help="Bootstrap resamples for batch benchmark CIs")
    parser.add_argument("--seed", type=int, default=42, help="RNG seed for batch benchmark bootstrap CIs")
    parser.add_argument("--exp-data", type=Path, default=None, help="Optional CSV/JSON with experimental dG for batch mode")
    parser.add_argument("--recompute", action="store_true", help="Re-run per-ligand analysis even if result JSON exists")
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

    if args.batch is not None:
        batch_dir = args.project_dir if args.batch == "__FROM_POS__" else Path(args.batch)
        if batch_dir is None:
            parser.error("--batch requires a directory path (or positional project_dir)")
        res = analyze_qabfe_batch(
            batch_dir,
            protocol=args.protocol,
            temperature=args.temperature,
            skip=args.skip,
            stride=args.stride,
            n_boot=args.n_boot,
            n_bench_boot=args.n_bench_boot,
            seed=args.seed,
            symmetry_correction=args.symmetry_correction,
            ligand_sigma=args.ligand_sigma,
            exp_data=args.exp_data,
            output_dir=args.output_dir,
            recompute=args.recompute,
        )
        if args.json:
            print(json.dumps(res, indent=2))
        else:
            print(res["formatted_summary"])
        return

    if args.project_dir is None:
        parser.error("project_dir is required unless --batch <dir> is provided")

    try:
        ctx = resolve_qabfe_analysis_context(args.project_dir, protocol=args.protocol, temperature=args.temperature)
    except QABFEAnalysisContextError as exc:
        parser.error(str(exc))
    if ctx["protocol"] == "neq":
        res = analyze_neq_abfe(
            args.project_dir,
            temperature=ctx["temperature_K"],
            n_boot=args.n_boot,
            output_dir=args.output_dir,
            symmetry_correction=args.symmetry_correction,
            ligand_sigma=args.ligand_sigma,
        )
        res = enforce_neq_cycle_completeness(
            res,
            ctx,
            output_dir=args.output_dir if args.output_dir is not None else args.project_dir,
        )
    else:
        try:
            res = analyze_abfe(
                args.project_dir,
                temperature=ctx["temperature_K"],
                skip=args.skip,
                stride=args.stride,
                output_dir=args.output_dir,
                symmetry_correction=args.symmetry_correction,
                ligand_sigma=args.ligand_sigma,
            )
        except QABFEAnalysisContextError as exc:
            parser.error(str(exc))
    if res.get("status") == "incomplete":
        logger.warning(
            "QABFE cycle is incomplete; no final free energy was published "
            f"(missing/incomplete: {', '.join(sorted(res.get('incomplete_stages') or {}) or res.get('missing_legs') or [])})"
        )
    if args.json:
        print(json.dumps(res, indent=2))
    else:
        print(res["formatted_summary"])
