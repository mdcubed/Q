"""Modern Python 3 CLI and planner for QresFEP alanine scanning (``qalascan``).

Replaces/wraps the legacy ``scripts/alascan.py`` workflow with direct PDB
parsing (no ``protPREP.log`` requirement unless explicitly requested), ligand or
site/selection anchoring, chain filtering, exclusion of ``ALA``/``GLY``/``PRO``/
``CYX`` (and disulfide-bonded cysteines when declared in ``SSBOND`` records),
and writes ``mutations.txt`` ready for ``qresfep_setup --mutations-file`` or
``setup_resFEP -M``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from ..amino_acids import SIDE_CHAINS
from ..logger import logger, setup_logger

DEFAULT_SKIP_RESIDUES = frozenset({"ALA", "GLY", "PRO", "CYX"})
PROTEIN_RESIDUES = frozenset(SIDE_CHAINS) | {"HIS", "PRO", "CYX", "CYS2", "MSE"}
SOLVENT_AND_ION_RESIDUES = frozenset(
    {
        "HOH",
        "WAT",
        "SOL",
        "TIP3",
        "T3P",
        "OPC",
        "SOD",
        "NA",
        "CLA",
        "CHL",
        "CL",
        "K",
        "POT",
        "MG",
        "CA",
        "ZN",
        "FE",
    }
)


def _parse_pdb_atoms(pdb_path: Path) -> tuple[list[dict[str, Any]], set[tuple[str, int]]]:
    """Parse ATOM/HETATM records and SSBOND disulfide pairs from ``pdb_path``."""
    atoms: list[dict[str, Any]] = []
    disulfides: set[tuple[str, int]] = set()
    for line in pdb_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        if line.startswith("SSBOND") and len(line) >= 35:
            c1 = line[15].strip() or "A"
            c2 = line[29].strip() or "A"
            try:
                r1 = int(line[17:21])
                r2 = int(line[31:35])
                disulfides.add((c1, r1))
                disulfides.add((c2, r2))
            except ValueError:
                pass
            continue
        if not line.startswith(("ATOM", "HETATM")):
            continue
        if len(line) < 54:
            continue
        try:
            x = float(line[30:38])
            y = float(line[38:46])
            z = float(line[46:54])
            resnum = int(line[22:26])
        except ValueError:
            continue
        atoms.append(
            {
                "record": line[:6].strip(),
                "atom_name": line[12:16].strip(),
                "resname": line[17:21].strip().upper(),
                "chain": line[21].strip() or "A",
                "resnum": resnum,
                "xyz": (x, y, z),
            }
        )
    return atoms, disulfides


def _resolve_anchor_points(
    atoms: list[dict[str, Any]],
    *,
    chain: str | None,
    ligand: str | Path | None,
    ligand_resname: str | None,
    selection_center: Sequence[float] | None,
    selection_positions: Sequence[int] | None,
) -> tuple[np.ndarray, str]:
    """Resolve 3-D anchor points from explicit center, ligand PDB/resname, selection, or auto HETATM."""
    if selection_center is not None:
        pts = np.asarray(selection_center, dtype=np.float64).reshape(1, 3)
        return pts, f"center({pts[0, 0]:.2f}, {pts[0, 1]:.2f}, {pts[0, 2]:.2f})"

    if ligand is not None:
        lig_path = Path(ligand)
        if lig_path.is_file():
            lig_atoms, _ = _parse_pdb_atoms(lig_path)
            if not lig_atoms:
                raise ValueError(f"Ligand PDB {lig_path} contains no ATOM/HETATM coordinates")
            pts = np.asarray([a["xyz"] for a in lig_atoms], dtype=np.float64)
            return pts, f"ligand_pdb:{lig_path.name}"
        if ligand_resname is None:
            ligand_resname = str(ligand)

    if ligand_resname is not None:
        target = ligand_resname.strip().upper()
        pts_list = [
            a["xyz"]
            for a in atoms
            if a["resname"] == target and (chain is None or a["record"] == "HETATM" or a["chain"] == chain)
        ]
        if not pts_list:
            raise ValueError(f"Ligand residue {ligand_resname!r} not found in PDB")
        return np.asarray(pts_list, dtype=np.float64), f"ligand_resname:{target}"

    if selection_positions is not None:
        pos_set = {int(p) for p in selection_positions}
        pts_list = [
            a["xyz"]
            for a in atoms
            if a["resnum"] in pos_set and (chain is None or a["chain"] == chain)
        ]
        if not pts_list:
            raise ValueError(f"No atoms matched selection residues {sorted(pos_set)}")
        return np.asarray(pts_list, dtype=np.float64), f"residues:{','.join(str(p) for p in sorted(pos_set))}"

    # Auto-detect non-protein, non-solvent HETATM ligand
    het_resnames = sorted(
        {
            a["resname"]
            for a in atoms
            if a["record"] == "HETATM"
            and a["resname"] not in SOLVENT_AND_ION_RESIDUES
            and a["resname"] not in PROTEIN_RESIDUES
        }
    )
    if len(het_resnames) == 1:
        target = het_resnames[0]
        pts_list = [a["xyz"] for a in atoms if a["resname"] == target]
        return np.asarray(pts_list, dtype=np.float64), f"auto_ligand:{target}"
    if len(het_resnames) > 1:
        raise ValueError(
            f"Multiple candidate HETATM ligands found ({', '.join(het_resnames)}); "
            "specify --ligand or --center"
        )
    raise ValueError(
        "No anchor specified and no non-solvent HETATM ligand found; pass --ligand, --center, or --residues"
    )


def write_mutations_file(mutations: Sequence[str], output_path: str | Path, *, header: str | None = None) -> Path:
    """Write ``mutations.txt`` formatted for ``qresfep_setup --mutations-file`` / ``setup_resFEP -M``."""
    dest = Path(output_path)
    lines: list[str] = []
    if header:
        for hline in header.splitlines():
            lines.append(f"# {hline}")
    lines.extend(mutations)
    dest.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return dest


def plan_alanine_scan(
    pdb_path: str | Path,
    *,
    chain: str | None = None,
    cutoff: float = 5.0,
    ligand: str | Path | None = None,
    ligand_resname: str | None = None,
    selection_center: Sequence[float] | None = None,
    selection_positions: Sequence[int] | None = None,
    skip_residues: Sequence[str] = tuple(sorted(DEFAULT_SKIP_RESIDUES)),
    include_disulfides: bool = False,
    output_path: str | Path | None = None,
) -> dict[str, Any]:
    """Identify mutatable protein residues within ``cutoff`` Å of a ligand or selection.

    By default skips ``ALA``, ``GLY``, ``PRO``, and ``CYX`` (plus ``SSBOND``
    disulfide cysteines when present), applies optional ``chain`` filtering, and
    returns candidates sorted by ``(chain, position)`` plus an optional written
    ``mutations.txt`` path.
    """
    pdb_file = Path(pdb_path)
    if not pdb_file.is_file():
        raise FileNotFoundError(f"Input PDB not found: {pdb_file}")
    if cutoff <= 0.0:
        raise ValueError(f"cutoff must be > 0, got {cutoff}")

    atoms, disulfides = _parse_pdb_atoms(pdb_file)
    if not atoms:
        raise ValueError(f"No ATOM/HETATM records parsed from {pdb_file}")

    anchor_pts, anchor_label = _resolve_anchor_points(
        atoms,
        chain=chain,
        ligand=ligand,
        ligand_resname=ligand_resname,
        selection_center=selection_center,
        selection_positions=selection_positions,
    )

    skip_set = {r.strip().upper() for r in skip_residues}
    grouped: dict[tuple[str, int, str], list[tuple[float, float, float]]] = {}
    for atom in atoms:
        if atom["record"] != "ATOM":
            continue
        if chain is not None and atom["chain"] != chain:
            continue
        rname = atom["resname"]
        if rname in SOLVENT_AND_ION_RESIDUES:
            continue
        if rname not in PROTEIN_RESIDUES:
            continue
        grouped.setdefault((atom["chain"], int(atom["resnum"]), rname), []).append(atom["xyz"])

    candidates: list[dict[str, Any]] = []
    skipped: list[str] = []
    for (res_chain, resnum, rname), xyz_list in grouped.items():
        if rname in skip_set:
            skipped.append(f"{rname}{resnum}:{res_chain}")
            continue
        if not include_disulfides and (res_chain, resnum) in disulfides:
            skipped.append(f"{rname}{resnum}:{res_chain}(SSBOND)")
            continue
        coords = np.asarray(xyz_list, dtype=np.float64)
        dists = np.linalg.norm(coords[:, None, :] - anchor_pts[None, :, :], axis=-1)
        min_dist = float(dists.min())
        if min_dist <= float(cutoff):
            mut_name = f"{rname}{resnum}ALA"
            candidates.append(
                {
                    "mutation": mut_name,
                    "wild_type": rname,
                    "position": int(resnum),
                    "mutant": "ALA",
                    "chain": res_chain,
                    "min_distance_A": round(min_dist, 3),
                }
            )

    candidates.sort(key=lambda item: (item["chain"], item["position"]))
    mutations = [c["mutation"] for c in candidates]

    written_path: str | None = None
    if output_path is not None:
        header = (
            f"qalascan plan from {pdb_file.name} | anchor={anchor_label} | "
            f"cutoff={cutoff:.2f} A | chain={chain or '*'}"
        )
        written_path = str(write_mutations_file(mutations, output_path, header=header))

    return {
        "pdb": str(pdb_file),
        "chain": chain,
        "cutoff_A": float(cutoff),
        "anchor_label": anchor_label,
        "anchor_centroid": [round(float(x), 3) for x in anchor_pts.mean(axis=0)],
        "candidates": candidates,
        "mutations": mutations,
        "skipped": skipped,
        "mutations_file": written_path,
    }


def run_legacy_protprep_alascan(ligand: str, distance: float) -> None:
    """Delegate to legacy ``QligFEP.scripts.alascan.Run`` in a ``protPREP.log`` folder."""
    from ..scripts.alascan import Run as LegacyAlaScanRun

    runner = LegacyAlaScanRun(lig=ligand, dist=str(distance))
    runner.readlog()
    runner.get_mutations()
    runner.write_script()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="qalascan",
        description=(
            "Plan an alanine scan around a ligand or selection and emit mutations.txt "
            "for `qresfep_setup --mutations-file` / `setup_resFEP -M`."
        ),
    )
    parser.add_argument("-i", "--pdb", required=True, help="Input PDB (complex or receptor).")
    parser.add_argument(
        "-mc",
        "--chain",
        default=None,
        help="Optional chain ID filter (e.g. A or R). Scans all protein chains if omitted.",
    )
    parser.add_argument(
        "-d",
        "--cutoff",
        "--distance",
        dest="cutoff",
        type=float,
        default=5.0,
        help="Distance cutoff in Angstrom around the anchor (default: 5.0).",
    )
    parser.add_argument(
        "-l",
        "--ligand",
        default=None,
        help="Ligand residue name (e.g. LIG) or path to a ligand PDB file.",
    )
    parser.add_argument(
        "--center",
        type=float,
        nargs=3,
        metavar=("X", "Y", "Z"),
        default=None,
        help="Explicit 3-D center coordinates (x y z) instead of a ligand.",
    )
    parser.add_argument(
        "--residues",
        type=int,
        nargs="+",
        default=None,
        help="Explicit residue sequence number(s) used as the distance anchor.",
    )
    parser.add_argument(
        "--skip",
        nargs="+",
        default=sorted(DEFAULT_SKIP_RESIDUES),
        help="Residue names to exclude (default: ALA CYX GLY PRO).",
    )
    parser.add_argument(
        "--include-disulfides",
        action="store_true",
        help="Include CYS residues referenced in PDB SSBOND records.",
    )
    parser.add_argument(
        "-o",
        "--output",
        default="mutations.txt",
        help="Output mutations.txt path (default: mutations.txt).",
    )
    parser.add_argument(
        "--json",
        dest="json_out",
        default=None,
        help="Optional path to write full JSON scan report.",
    )
    parser.add_argument(
        "--legacy-protprep",
        action="store_true",
        help="Use legacy scripts/alascan.py workflow on a protPREP.log working directory.",
    )
    parser.add_argument(
        "-log",
        "--log-level",
        default="info",
        choices=["trace", "debug", "info", "warning", "error", "critical"],
        help="Log level (default: info).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    setup_logger(level=args.log_level.upper())

    if args.legacy_protprep:
        if not args.ligand:
            raise ValueError("--legacy-protprep requires --ligand")
        run_legacy_protprep_alascan(args.ligand, args.cutoff)
        return 0

    plan = plan_alanine_scan(
        args.pdb,
        chain=args.chain,
        cutoff=args.cutoff,
        ligand=args.ligand,
        selection_center=args.center,
        selection_positions=args.residues,
        skip_residues=args.skip,
        include_disulfides=args.include_disulfides,
        output_path=args.output,
    )
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")

    logger.info(
        f"qalascan: {len(plan['mutations'])} mutation(s) within {plan['cutoff_A']:.1f} A "
        f"of {plan['anchor_label']} -> {plan['mutations_file']}"
    )
    return 0


def main_exe() -> None:
    try:
        raise SystemExit(main())
    except (FileNotFoundError, ValueError) as exc:
        logger.error(str(exc))
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main_exe()
