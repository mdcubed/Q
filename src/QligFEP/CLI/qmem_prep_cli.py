"""CLI entrypoint for automated membrane / GPCR preparation (`qmem_prep`)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ..logger import logger, setup_logger
from ..pipeline.membrane_prep import (
    MembranePrepConfig,
    render_qmem_prep_slurm,
    run_membrane_prep,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="qmem_prep",
        description="Prepare lipid-embedded GPCR/membrane receptor PDBs for QligFEP / QABFE / QresFEP.",
    )
    parser.add_argument(
        "--backend",
        choices=["openmm", "pymemdyn"],
        default="openmm",
        help="Preparation backend: 'openmm' (orient+embed+equilibrate) or 'pymemdyn' (import archive/dir).",
    )
    parser.add_argument("-p", "--protein", type=Path, default=None, help="Input receptor PDB path.")
    parser.add_argument(
        "--pymemdyn-input",
        type=Path,
        default=None,
        help="PyMemDyn MDoutput.tgz archive or unpacked output directory.",
    )
    parser.add_argument("-o", "--out", type=Path, default=Path("membrane_prep"), help="Output directory.")
    parser.add_argument("--ligand", type=Path, default=None, help="Optional holo ligand (.sdf/.pdb).")
    parser.add_argument("--cofactor", type=Path, default=None, help="Optional cofactor PDB.")
    parser.add_argument(
        "--orient",
        choices=["auto", "opm", "principal_axis", "none"],
        default="auto",
        help="Receptor orientation mode (auto detects OPM metadata or runs principal-axis Z-alignment).",
    )
    parser.add_argument(
        "--tmd-selection",
        type=str,
        default=None,
        help="Optional residue ranges (e.g. '10-40,55-85') used for principal-axis alignment.",
    )
    parser.add_argument("--lipid", type=str, default="POPC", help="Bilayer lipid species (default: POPC).")
    parser.add_argument(
        "--water-model",
        choices=["TIP3P", "OPC3"],
        default="TIP3P",
        help="Water model for solvation (TIP3P or OPC3).",
    )
    parser.add_argument("--ionic-strength", type=float, default=0.15, help="NaCl molarity in M (default: 0.15).")
    parser.add_argument("--padding-nm", type=float, default=1.0, help="Membrane/solvent box padding in nm.")
    parser.add_argument("--ff-protein", type=str, default="amber14/protein.ff14SB.xml", help="OpenMM protein FF XML.")
    parser.add_argument(
        "--ff-lipid",
        type=str,
        default=None,
        help="OpenMM lipid FF XML (omit to auto-detect Lipid21 or amber14/lipid17.xml).",
    )
    parser.add_argument(
        "--ff-water",
        type=str,
        default=None,
        help="OpenMM water FF XML (omit to resolve from --water-model).",
    )
    parser.add_argument(
        "--equil-ns",
        type=float,
        default=5.0,
        help="Restrained NPT equilibration length in ns (0 disables equilibration; embed-only).",
    )
    parser.add_argument("--dt-fs", type=float, default=2.0, help="Equilibration timestep in fs (default: 2.0).")
    parser.add_argument("-T", "--temperature", type=float, default=298.15, help="Temperature in K.")
    parser.add_argument("--pressure-bar", type=float, default=1.0, help="NPT pressure in bar.")
    parser.add_argument(
        "--gpcr-restraints",
        action="store_true",
        help="Apply inter-helical C-alpha distance restraints during OpenMM membrane equilibration.",
    )
    parser.add_argument(
        "--no-normalize-lipids",
        action="store_true",
        help="Keep raw lipid residue/atom names instead of normalizing to Q6 unified POP naming.",
    )
    parser.add_argument("--write-slurm", action="store_true", help="Emit submit_qmem_prep.sh SLURM script.")
    parser.add_argument("--slurm-partition", type=str, default="gpu", help="SLURM partition for --write-slurm.")
    parser.add_argument("--slurm-account", type=str, default=None, help="Optional SLURM account.")
    parser.add_argument("--platform", type=str, default=None, help="OpenMM platform (CUDA/OpenCL/CPU).")
    parser.add_argument("--seed", type=int, default=42, help="RNG seed.")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate configuration and emit SLURM script without running OpenMM/import.",
    )
    parser.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    return parser


def main_exe(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    setup_logger(level=args.log_level)

    cfg = MembranePrepConfig(
        protein_pdb=args.protein,
        out_dir=args.out,
        backend=args.backend,
        ligand_sdf=args.ligand,
        cofactor_pdb=args.cofactor,
        orient_mode=args.orient,
        tmd_selection=args.tmd_selection,
        lipid=args.lipid,
        water_model=args.water_model,
        ionic_strength=args.ionic_strength,
        padding_nm=args.padding_nm,
        ff_protein=args.ff_protein,
        ff_lipid=args.ff_lipid,
        ff_water=args.ff_water,
        equil_ns=args.equil_ns,
        dt_fs=args.dt_fs,
        temperature_k=args.temperature,
        pressure_bar=args.pressure_bar,
        gpcr_distance_restraints=args.gpcr_restraints,
        pymemdyn_input=args.pymemdyn_input,
        normalize_lipids=not args.no_normalize_lipids,
        write_slurm=args.write_slurm,
        slurm_partition=args.slurm_partition,
        slurm_account=args.slurm_account,
        platform=args.platform,
        seed=args.seed,
    )

    if args.dry_run:
        cfg.out_dir.mkdir(parents=True, exist_ok=True)
        out: dict[str, object] = {
            "dry_run": True,
            "backend": cfg.backend,
            "out_dir": str(cfg.out_dir),
            "water_model": cfg.water_model,
            "equil_ns": cfg.equil_ns,
        }
        if cfg.write_slurm:
            slurm_path = cfg.out_dir / "submit_qmem_prep.sh"
            slurm_path.write_text(render_qmem_prep_slurm(cfg))
            out["slurm_script"] = str(slurm_path)
        logger.info("qmem_prep dry-run completed.")
        print(json.dumps(out, indent=2))
        return 0

    result = run_membrane_prep(cfg)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main_exe())
