"""Charge-changing ABFE corrections: co-alchemical ion (coion) and 3D APBS Poisson-Boltzmann (pb)."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

import numpy as np
from scipy.spatial import cKDTree

from ..forcefields import WaterModel, default_forcefield, get_forcefield, get_water_model
from ..logger import logger

def resolve_apbs_bin() -> str:
    """Resolve the APBS binary path from QFEP_APBS_BIN, PATH, or legacy site fallback."""
    return (
        os.environ.get("QFEP_APBS_BIN")
        or shutil.which("apbs")
        or "/projects/ilfgrid/apps/pymol/bin/apbs"
    )


APBS_BIN = resolve_apbs_bin()
COULOMB_KCAL_A_E2 = 332.0637
BORN_DIELECTRIC_DEFAULT = 80.0
KJ_TO_KCAL = 1.0 / 4.184

WATER_RESNAMES = frozenset({"HOH", "WAT", "TIP", "TIP3", "T3P", "SPC", "SOL"})


def is_heavy_atom_record(rec: Sequence[Any]) -> bool:
    """Return True if a `pdb_parse_in` atom record represents a non-hydrogen heavy atom."""
    elem = str(rec[13]).strip().upper() if len(rec) > 13 else ""
    if elem:
        return elem not in {"H", "D"}
    name = str(rec[2]).strip().upper()
    stripped = name.lstrip("0123456789")
    if stripped.startswith(("HG", "HF", "HS")):
        return True
    return not stripped.startswith("H")


def detect_cysbonds(prot_records: Sequence[Sequence[Any]], cysbond_spec: str) -> list[str]:
    """Generate `qprep` addbond commands for CYX disulfides and warn on unbridged close CYS pairs."""
    if not cysbond_spec or cysbond_spec.lower() in {"none", "off"}:
        return []
    if cysbond_spec.lower() != "auto":
        cmds: list[str] = []
        for pair_tok in cysbond_spec.split(","):
            pair_tok = pair_tok.strip()
            if "_" in pair_tok:
                r1, r2 = pair_tok.split("_", 1)
                cmds.append(f"addbond {r1}:SG {r2}:SG y")
        return cmds

    sg_cyx = [
        (int(r[6]), np.array([float(r[8]), float(r[9]), float(r[10])], dtype=float))
        for r in prot_records
        if str(r[4]).strip() == "CYX" and str(r[2]).strip() == "SG"
    ]
    used: set[int] = set()
    cmds = []
    for i in range(len(sg_cyx)):
        if i in used:
            continue
        for j in range(i + 1, len(sg_cyx)):
            if j in used:
                continue
            if float(np.linalg.norm(sg_cyx[i][1] - sg_cyx[j][1])) < 2.5:
                cmds.append(f"addbond {sg_cyx[i][0]}:SG {sg_cyx[j][0]}:SG y")
                used.update({i, j})
                break

    if not cmds:
        sg_cys = [
            (int(r[6]), np.array([float(r[8]), float(r[9]), float(r[10])], dtype=float))
            for r in prot_records
            if str(r[4]).strip() == "CYS" and str(r[2]).strip() == "SG"
        ]
        close_cys: list[str] = []
        for i in range(len(sg_cys)):
            for j in range(i + 1, len(sg_cys)):
                if float(np.linalg.norm(sg_cys[i][1] - sg_cys[j][1])) < 2.5:
                    close_cys.append(f"{sg_cys[i][0]}_{sg_cys[j][0]}")
        if close_cys:
            logger.warning(
                "cysbond='auto' found 0 CYX disulfide bridges, but detected close CYS SG-SG pairs (<2.5 A): "
                f"{', '.join(close_cys)}. Rename disulfide residues to CYX or pass --cysbond {','.join(close_cys)}."
            )
    return cmds
WATER_O_NAMES = frozenset({"O", "OW", "OH2"})
LIPID_RESNAMES = frozenset({"POP", "POPC", "POPE", "DPPC", "DOPC", "DMPC", "PA", "PC", "OL"})

# Hydrophobic bilayer core thickness validation bounds (Angstrom).
MEMBRANE_CORE_MIN_THICKNESS_A = 15.0
MEMBRANE_CORE_MAX_THICKNESS_A = 42.0
MEMBRANE_P_INSET_A = 4.0

# Polar headgroup / glycerol / ester carbonyl carbon names excluded from hydrophobic core.
_LIPID_HEADGROUP_C_LIPID21 = frozenset(
    {"C1", "C2", "C3", "C11", "C12", "C13", "C14", "C15", "C21", "C31", "C32", "C33", "C34", "C35"}
)
_LIPID_HEADGROUP_C_HUGO = frozenset({"C1", "C2", "C3", "C5", "C6", "C12", "C13", "C14", "C15", "C32", "C34"})
_LIPID_HEADGROUP_C_CHARMM = frozenset({"C1", "C2", "C3", "C11", "C12", "C13", "C14", "C15", "C21", "C31"})

# Joung & Cheatham (2008) J. Phys. Chem. B 112, 9020 TIP3P parameters (R* = Rmin/2 in A, eps in kcal/mol)
JOUNG_CHEATHAM_TIP3P = {
    sym: ion.to_jc_dict() for sym, ion in get_water_model("TIP3P_JC").ions.items()
}

# OPLS geometric LJ parameters matching QligFEP OPLS .prm files (Avdw, Bvdw in kcal/mol * A^n)
OPLS_IONS = {
    sym: ion.to_opls_dict() for sym, ion in get_water_model("TIP3P_OPLS").ions.items()
}


def _parse_pdb_records(pdb_path: Path) -> list[dict[str, Any]]:
    atoms: list[dict[str, Any]] = []
    with pdb_path.open() as fh:
        for line in fh:
            if not line.startswith(("ATOM  ", "HETATM")):
                continue
            serial = int(line[6:11])
            name = line[12:16].strip()
            resname = line[17:21].strip()
            chain = line[21].strip()
            resseq = int(line[22:26])
            x = float(line[30:38])
            y = float(line[38:46])
            z = float(line[46:54])
            element = line[76:78].strip() if len(line) >= 78 else ""
            if not element:
                element = name.lstrip("0123456789")[:1]
            elem_up = element.upper()
            is_h = elem_up == "H" or (
                len(name) > 0 and name[0].upper() == "H" and not name.upper().startswith(("HG", "HF", "HS"))
            )
            atoms.append(
                {
                    "serial": serial,
                    "name": name,
                    "resname": resname,
                    "chain": chain,
                    "resseq": resseq,
                    "element": elem_up,
                    "xyz": np.array([x, y, z], dtype=float),
                    "is_heavy": not is_h,
                }
            )
    if not atoms:
        raise ValueError(f"No ATOM/HETATM records found in {pdb_path}")
    return atoms


def select_coion_water(
    pdb_path: str | Path,
    center: Sequence[float],
    sphere_radius: float,
    lig_resname: str = "LIG",
    min_lig_dist: float = 10.0,
    min_solute_dist: float = 5.0,
    min_lipid_dist: float = 5.0,
    boundary_margin: float = 4.0,
    exclude_serials: set[int] | None = None,
    allow_fallback: bool = True,
) -> dict[str, Any]:
    """Select an optimal bulk water molecule to serve as a co-alchemical counter-ion.

    Finds a bulk water oxygen (`HOH/WAT/TIP/SPC`) inside `sphere_radius - boundary_margin`,
    at least `min_lig_dist` A from ligand heavy atoms (or `center` if no ligand atoms exist
    in `pdb_path`), at least `min_solute_dist` A from all protein heavy atoms, and at least
    `min_lipid_dist` A from all lipid (`POP/POPC/...`) heavy atoms, maximizing overall clearance.

    Returns:
        Dictionary with `resid`, `chain`, `atom_indices`, `xyz`, `r_ion`, and `clearances`.
    """
    path = Path(pdb_path)
    if not path.exists():
        raise FileNotFoundError(f"PDB file not found: {path}")
    center_arr = np.asarray(center, dtype=float)
    if center_arr.shape != (3,):
        raise ValueError(f"center must have shape (3,), got {center_arr.shape}")

    atoms = _parse_pdb_records(path)
    excluded_set = set(exclude_serials) if exclude_serials else set()

    # Group water molecules sequentially (resetting on each water oxygen or residue change)
    waters: list[list[dict[str, Any]]] = []
    cur_water: list[dict[str, Any]] = []
    cur_key: tuple[str, int] | None = None
    for atom in atoms:
        if atom["resname"] not in WATER_RESNAMES:
            if cur_water:
                waters.append(cur_water)
                cur_water = []
                cur_key = None
            continue
        key = (atom["chain"], atom["resseq"])
        if cur_water and (key != cur_key or atom["name"] in WATER_O_NAMES):
            waters.append(cur_water)
            cur_water = []
        cur_water.append(atom)
        cur_key = key
    if cur_water:
        waters.append(cur_water)

    if not waters:
        raise ValueError(f"No bulk water molecules found in {path}")

    lig_resnames = {lig_resname, "LID"}
    lig_heavy = np.array(
        [a["xyz"] for a in atoms if a["resname"] in lig_resnames and a["is_heavy"]], dtype=float
    )
    solute_heavy = np.array(
        [
            a["xyz"]
            for a in atoms
            if a["resname"] not in WATER_RESNAMES and a["resname"] not in lig_resnames and a["is_heavy"]
        ],
        dtype=float,
    )
    lipid_heavy = np.array(
        [a["xyz"] for a in atoms if a["resname"] in LIPID_RESNAMES and a["is_heavy"]],
        dtype=float,
    )

    max_r = float(sphere_radius) - float(boundary_margin)
    if max_r <= 0.0:
        raise ValueError(
            f"sphere_radius ({sphere_radius}) must exceed boundary_margin ({boundary_margin})"
        )

    o_records: list[tuple[dict[str, Any], list[dict[str, Any]]]] = []
    for w_atoms in waters:
        o_atom = next((a for a in w_atoms if a["name"] in WATER_O_NAMES), None)
        if o_atom is not None and int(o_atom["serial"]) not in excluded_set:
            o_records.append((o_atom, w_atoms))

    if not o_records:
        raise ValueError(f"No eligible water oxygen atoms found in {path}")

    o_coords = np.array([rec[0]["xyz"] for rec in o_records], dtype=float)
    r_ions = np.linalg.norm(o_coords - center_arr[None, :], axis=1)

    if lig_heavy.size > 0:
        lig_tree = cKDTree(lig_heavy)
        lig_dists, _ = lig_tree.query(o_coords, k=1)
    else:
        lig_dists = r_ions

    if solute_heavy.size > 0:
        solute_tree = cKDTree(solute_heavy)
        solute_dists, _ = solute_tree.query(o_coords, k=1)
    else:
        solute_dists = np.full(len(o_coords), float(sphere_radius), dtype=float)

    has_lipids = lipid_heavy.size > 0
    if has_lipids:
        lipid_tree = cKDTree(lipid_heavy)
        lipid_dists, _ = lipid_tree.query(o_coords, k=1)
    else:
        lipid_dists = np.full(len(o_coords), float(sphere_radius), dtype=float)

    shell_safe_dist = 6.25  # 4.0 A co-ion shell + 2.2 A interior protein/lipid cutoff + margin
    best_idx = -1
    best_score = -float("inf")
    relaxed = False
    for tier_sol, tier_lip in (
        (max(float(min_solute_dist), shell_safe_dist), max(float(min_lipid_dist), shell_safe_dist)),
        (float(min_solute_dist), float(min_lipid_dist)),
    ):
        for idx in range(len(o_records)):
            r_val = float(r_ions[idx])
            d_lig = float(lig_dists[idx])
            d_sol = float(solute_dists[idx])
            d_lip = float(lipid_dists[idx])
            if r_val > max_r or d_lig < min_lig_dist or d_sol < tier_sol or (has_lipids and d_lip < tier_lip):
                continue
            boundary_clear = float(sphere_radius) - r_val
            margin_lip = (d_lip - tier_lip) if has_lipids else (max_r - r_val)
            score = min(d_lig - min_lig_dist, d_sol - tier_sol, margin_lip, max_r - r_val) + 0.1 * min(
                d_lig, d_sol, d_lip, boundary_clear
            )
            if score > best_score:
                best_score = score
                best_idx = idx
        if best_idx >= 0:
            break

    if best_idx < 0:
        if not allow_fallback:
            raise ValueError(
                f"No water oxygen satisfies co-ion clearance thresholds "
                f"(min_lig>={min_lig_dist:.1f}, min_solute>={min_solute_dist:.1f}, "
                f"min_lipid>={min_lipid_dist:.1f} A, r<={max_r:.1f} A) in {path}."
            )
        # Fallback: minimize total threshold violation while keeping water inside
        # sphere_radius - 2.0 A and away from ligand and lipids.
        hard_max_r = float(sphere_radius) - min(2.0, float(boundary_margin))
        best_penalty = float("inf")
        best_tiebreak = -float("inf")
        for idx in range(len(o_records)):
            r_val = float(r_ions[idx])
            if r_val > hard_max_r:
                continue
            d_lig = float(lig_dists[idx])
            d_sol = float(solute_dists[idx])
            d_lip = float(lipid_dists[idx])
            penalty = (
                max(0.0, min_lig_dist - d_lig) * 2.0
                + max(0.0, min_solute_dist - d_sol) * 2.0
                + (max(0.0, min_lipid_dist - d_lip) * 3.0 if has_lipids else 0.0)
                + max(0.0, r_val - max_r)
            )
            tiebreak = min(d_lig, d_sol, d_lip, float(sphere_radius) - r_val)
            if penalty < best_penalty - 1e-9 or (abs(penalty - best_penalty) <= 1e-9 and tiebreak > best_tiebreak):
                best_penalty = penalty
                best_tiebreak = tiebreak
                best_idx = idx
        if best_idx < 0:
            raise ValueError(
                f"No water oxygen inside r <= {hard_max_r:.2f} A in {path}."
            )
        relaxed = True

    o_atom, w_atoms = o_records[best_idx]
    h_atoms = [a for a in w_atoms if a is not o_atom]
    ordered = [o_atom] + h_atoms
    r_val = float(r_ions[best_idx])
    d_lig = float(lig_dists[best_idx])
    d_sol = float(solute_dists[best_idx])
    d_lip = float(lipid_dists[best_idx])
    b_clear = float(sphere_radius) - r_val

    margin_lip = (d_lip - min_lipid_dist) if has_lipids else (max_r - r_val)
    result: dict[str, Any] = {
        "resid": int(o_atom["resseq"]),
        "chain": o_atom["chain"],
        "atom_indices": [int(a["serial"]) for a in ordered],
        "xyz": o_atom["xyz"].tolist(),
        "r_ion": r_val,
        "clearances": {
            "min_lig_dist_A": d_lig,
            "min_solute_dist_A": d_sol,
            "min_lipid_dist_A": d_lip if has_lipids else None,
            "dist_to_boundary_A": b_clear,
            "margin_beyond_thresholds_A": float(min(d_lig - min_lig_dist, d_sol - min_solute_dist, margin_lip, max_r - r_val)),
            "relaxed_thresholds": relaxed,
        },
    }
    if len(h_atoms) >= 2:
        result["h1_xyz"] = h_atoms[0]["xyz"].tolist()
        result["h2_xyz"] = h_atoms[1]["xyz"].tolist()
    return result


def select_shell_safe_coion_water(
    pdb_path: str | Path,
    center: Sequence[float],
    sphere_radius: float,
    *,
    lig_resname: str = "LIG",
    min_lig_dist: float = 10.0,
    min_solute_dist: float = 5.0,
    min_lipid_dist: float = 5.0,
    boundary_margin: float = 4.0,
    shell_outer_radius: float = 4.0,
    interior_protein_radius: float = 2.2,
    interior_lipid_radius: float = 2.2,
    max_attempts: int = 25,
    allow_fallback: bool = True,
) -> dict[str, Any]:
    """Select a co-ion water and verify/re-select via `exclude_serials` so its
    `r <= shell_outer_radius` dielectric shell clears interior protein and hydrophobic
    lipid atoms painted with `interior_protein_radius` / `interior_lipid_radius`.
    """
    prot_xyz, lipid_hydro_xyz, _ = extract_protein_and_lipid_coords(pdb_path)
    prot_tree = cKDTree(prot_xyz) if len(prot_xyz) > 0 else None
    lip_tree = cKDTree(lipid_hydro_xyz) if len(lipid_hydro_xyz) > 0 else None
    min_prot_clear = float(shell_outer_radius) + float(interior_protein_radius) + 0.05
    min_lip_clear = float(shell_outer_radius) + float(interior_lipid_radius) + 0.05

    excluded: set[int] = set()
    first_candidate: dict[str, Any] | None = None
    for _ in range(max(1, int(max_attempts))):
        try:
            cand = select_coion_water(
                pdb_path,
                center=center,
                sphere_radius=sphere_radius,
                lig_resname=lig_resname,
                min_lig_dist=min_lig_dist,
                min_solute_dist=min_solute_dist,
                min_lipid_dist=min_lipid_dist,
                boundary_margin=boundary_margin,
                exclude_serials=excluded or None,
                allow_fallback=allow_fallback,
            )
        except ValueError:
            break
        if first_candidate is None:
            first_candidate = cand
        ion_xyz = np.asarray(cand["xyz"], dtype=float)
        d_p = float(prot_tree.query(ion_xyz, k=1)[0]) if prot_tree is not None else float("inf")
        d_l = float(lip_tree.query(ion_xyz, k=1)[0]) if lip_tree is not None else float("inf")
        if d_p >= min_prot_clear and d_l >= min_lip_clear:
            return cand
        excluded.add(int(cand["atom_indices"][0]))
    if first_candidate is not None:
        if allow_fallback:
            return first_candidate
        raise ValueError(
            f"No shell-safe water oxygen meets co-ion clearances (min_solute>={min_solute_dist:.1f}, "
            f"min_lipid>={min_lipid_dist:.1f} A) in {pdb_path}."
        )
    return select_coion_water(
        pdb_path,
        center=center,
        sphere_radius=sphere_radius,
        lig_resname=lig_resname,
        min_lig_dist=min_lig_dist,
        min_solute_dist=min_solute_dist,
        min_lipid_dist=min_lipid_dist,
        boundary_margin=boundary_margin,
        allow_fallback=allow_fallback,
    )


def _parse_q_top_charges_and_cgs(
    top_path: Path,
) -> tuple[list[float], list[tuple[int, list[int]]]]:
    """Parse atomic charges and solute charge groups ``(iswitch, [serial, ...])`` from a Q ``.top`` file."""
    lines = top_path.read_text().splitlines()
    charges: list[float] = []
    n_expected: int | None = None
    in_charges = False
    charge_end_idx = 0
    for line_idx, ln in enumerate(lines):
        low = ln.lower()
        if not in_charges:
            if "no. of atomic charges" in low or "number of atomic charges" in low:
                m = re.match(r"^\s*(\d+)", ln)
                if m:
                    n_expected = int(m.group(1))
                    in_charges = True
            continue
        for tok in ln.split():
            try:
                charges.append(float(tok))
            except ValueError:
                in_charges = False
                break
            if n_expected is not None and len(charges) >= n_expected:
                in_charges = False
                break
        if not in_charges or (n_expected is not None and len(charges) >= n_expected):
            charge_end_idx = line_idx + 1
            break

    if not charges:
        raise ValueError(f"Could not parse atomic charges from Q topology {top_path}")

    solute_cgs: list[tuple[int, list[int]]] = []
    cg_start_idx: int | None = None
    ncgp = 0
    ncgp_solute = 0
    for line_idx in range(charge_end_idx, len(lines)):
        ln = lines[line_idx]
        low = ln.lower()
        if "charge group" in low:
            prefix = ln.split("=", 1)[0]
            hdr_ints = [int(tok) for tok in prefix.split() if re.fullmatch(r"[-+]?\d+", tok)]
            if hdr_ints:
                ncgp = hdr_ints[0]
                ncgp_solute = hdr_ints[1] if len(hdr_ints) >= 2 else ncgp
                cg_start_idx = line_idx + 1
                break

    if cg_start_idx is not None and ncgp > 0:
        tok_iter = (
            int(tok)
            for ln in lines[cg_start_idx:]
            if "=" not in ln
            for tok in ln.split()
            if re.fullmatch(r"[-+]?\d+", tok)
        )
        try:
            for cg_idx in range(ncgp):
                n_grp = next(tok_iter)
                iswitch = next(tok_iter)
                grp_atoms = [next(tok_iter) for _ in range(n_grp)]
                if cg_idx < ncgp_solute and grp_atoms:
                    solute_cgs.append((iswitch, grp_atoms))
        except StopIteration:
            solute_cgs = []

    return charges, solute_cgs


def extract_interior_solute_pqr(
    top_path: str | Path,
    top_pdb_path: str | Path,
    center: Sequence[float],
    sphere_radius: float,
    *,
    exclude_resnames: Sequence[str] = ("LIG", "LID", "CWT"),
    default_radius: float = 1.7,
    notexcluded_pdb: str | Path | None = None,
) -> np.ndarray:
    """Build `(M, 5)` `[x, y, z, q, r]` distributed PQR records for interior solute atoms
    without splitting neutral charge groups or residues across the sphere boundary.

    Resolution order:
      1. If ``notexcluded_pdb`` (or sibling ``complexnotexcluded.pdb`` next to
         ``top_pdb_path``) exists, use Q's exact ``!excl`` charge-group mask directly.
      2. Otherwise, if ``top_path`` contains a ``charge groups`` table, include whole
         solute charge groups whose switch atom (or group COM) lies within ``sphere_radius``.
      3. Otherwise (minimal test ``.top`` without charge groups), include whole solute
         residues whose center of geometry lies within ``sphere_radius``.
    """
    top_p = Path(top_path)
    pdb_p = Path(top_pdb_path)
    if not top_p.exists():
        raise FileNotFoundError(f"Q topology not found for distributed env charges: {top_p}")
    if not pdb_p.exists():
        raise FileNotFoundError(f"Q topology PDB not found for distributed env charges: {pdb_p}")

    charges, solute_cgs = _parse_q_top_charges_and_cgs(top_p)
    center_arr = np.asarray(center, dtype=float)
    r2_max = float(sphere_radius) * float(sphere_radius)
    excl = {str(r).strip().upper() for r in exclude_resnames} | WATER_RESNAMES
    top_atoms = _parse_pdb_records(pdb_p)
    by_serial: dict[int, dict[str, Any]] = {int(a["serial"]): a for a in top_atoms}

    ne_path = Path(notexcluded_pdb) if notexcluded_pdb is not None else (pdb_p.parent / "complexnotexcluded.pdb")
    rows: list[list[float]] = []

    if ne_path.is_file():
        ne_atoms = _parse_pdb_records(ne_path)
        top_tree: cKDTree | None = None
        for a in ne_atoms:
            if a["resname"] in excl:
                continue
            ser = int(a["serial"])
            cand = by_serial.get(ser)
            if cand is not None and float(np.linalg.norm(cand["xyz"] - a["xyz"])) <= 0.05:
                idx = ser - 1
            else:
                if top_tree is None:
                    top_tree = cKDTree(np.asarray([ta["xyz"] for ta in top_atoms], dtype=float))
                dist, pos = top_tree.query(a["xyz"], k=1)
                if float(dist) > 0.05:
                    continue
                idx = int(top_atoms[int(pos)]["serial"]) - 1
            if idx < 0 or idx >= len(charges):
                continue
            q = float(charges[idx])
            if abs(q) < 1e-12:
                continue
            xyz = a["xyz"]
            rows.append([float(xyz[0]), float(xyz[1]), float(xyz[2]), q, float(default_radius)])
        return np.asarray(rows, dtype=float) if rows else np.empty((0, 5), dtype=float)

    if solute_cgs:
        for iswitch, grp_serials in solute_cgs:
            grp_atoms = [by_serial[s] for s in grp_serials if s in by_serial]
            if not grp_atoms or any(a["resname"] in excl for a in grp_atoms):
                continue
            sw_atom = by_serial.get(int(iswitch))
            ref_xyz = sw_atom["xyz"] if sw_atom is not None else np.mean([a["xyz"] for a in grp_atoms], axis=0)
            if float(np.sum((ref_xyz - center_arr) ** 2)) > r2_max:
                continue
            for a in grp_atoms:
                idx = int(a["serial"]) - 1
                if idx < 0 or idx >= len(charges):
                    continue
                q = float(charges[idx])
                if abs(q) < 1e-12:
                    continue
                xyz = a["xyz"]
                rows.append([float(xyz[0]), float(xyz[1]), float(xyz[2]), q, float(default_radius)])
        return np.asarray(rows, dtype=float) if rows else np.empty((0, 5), dtype=float)

    # Residue-level whole-group fallback when .top lacks charge groups
    residues: dict[tuple[str, int, str], list[dict[str, Any]]] = {}
    for a in top_atoms:
        if a["resname"] in excl:
            continue
        key = (a["chain"], int(a["resseq"]), a["resname"])
        residues.setdefault(key, []).append(a)
    for res_atoms in residues.values():
        com = np.mean([a["xyz"] for a in res_atoms], axis=0)
        if float(np.sum((com - center_arr) ** 2)) > r2_max:
            continue
        for a in res_atoms:
            idx = int(a["serial"]) - 1
            if idx < 0 or idx >= len(charges):
                continue
            q = float(charges[idx])
            if abs(q) < 1e-12:
                continue
            xyz = a["xyz"]
            rows.append([float(xyz[0]), float(xyz[1]), float(xyz[2]), q, float(default_radius)])
    return np.asarray(rows, dtype=float) if rows else np.empty((0, 5), dtype=float)


def build_coion_water_leg_position(
    center: Sequence[float],
    r_ion: float,
    direction: Sequence[float] = (1.0, 0.0, 0.0),
    *,
    water_model: str | WaterModel | None = None,
) -> dict[str, Any]:
    """Place a co-ion water at identical radial distance `r_ion` in the water sphere."""
    wm = (
        water_model
        if isinstance(water_model, WaterModel)
        else get_water_model(water_model or "TIP3P_JC")
    )
    center_arr = np.asarray(center, dtype=float)
    dir_arr = np.asarray(direction, dtype=float)
    norm = float(np.linalg.norm(dir_arr))
    if norm < 1e-12:
        raise ValueError("direction must be non-zero")
    u = dir_arr / norm
    o_pos = center_arr + float(r_ion) * u
    h1_pos, h2_pos = wm.hydrogen_positions(o_pos, dir_arr, perp_axis=(0.0, 0.0, 1.0))

    return {
        "O": o_pos.tolist(),
        "H1": h1_pos.tolist(),
        "H2": h2_pos.tolist(),
        "r_ion": float(r_ion),
    }


def _fmt_cwt_float(val: float, min_decimals: int = 4, max_decimals: int = 6) -> str:
    """Format ``val`` with ``min_decimals`` if exact to 1e-7, else ``max_decimals``."""
    v = float(val)
    if abs(round(v, min_decimals) - v) < 1e-7:
        return f"{v:.{min_decimals}f}"
    return f"{v:.{max_decimals}f}"


_OFFXML_SHA256_RE = re.compile(
    r"^\*\s*OFFXML[_ ]sha256\s*:\s*([0-9a-fA-F]{64})\b",
    re.MULTILINE | re.IGNORECASE,
)


def extract_offxml_sha256(*prm_paths: Path | None) -> str | None:
    """Return the first ``OFFXML_SHA256`` / ``OFFXML sha256`` provenance digest from ``prm_paths``."""
    for raw_p in prm_paths:
        if raw_p is None:
            continue
        p = Path(raw_p)
        if not p.is_file():
            continue
        text = p.read_text(encoding="utf-8", errors="replace")
        match = _OFFXML_SHA256_RE.search(text)
        if match:
            return match.group(1).lower()
    return None


def resolve_born_dielectric(forcefield: str) -> float:
    """Resolve the Born outer-sphere dielectric constant from ``forcefield``'s WaterModel."""
    try:
        spec = get_forcefield(forcefield)
        wm = get_water_model(spec.water_model)
        return float(wm.dielectric)
    except (FileNotFoundError, KeyError):
        return BORN_DIELECTRIC_DEFAULT


def _resolve_lib_water_types(lib_path: Path | None) -> tuple[str, str] | None:
    """Return ``(o_type, h_type)`` from the ``{HOH}`` entry in ``lib_path``, if present."""
    if lib_path is None or not lib_path.is_file():
        return None
    in_hoh = False
    in_atoms = False
    types: list[str] = []
    for raw in lib_path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw.strip()
        if not line or line.startswith("*"):
            continue
        if line.startswith("{"):
            if in_hoh:
                break
            in_hoh = line.split("}", 1)[0][1:].strip() == "HOH"
            in_atoms = False
            continue
        if not in_hoh:
            continue
        if line.startswith("["):
            in_atoms = line.split("]", 1)[0][1:].strip().lower() == "atoms"
            continue
        if in_atoms:
            content = line.split("!", 1)[0].strip()
            parts = content.split()
            if len(parts) >= 3:
                types.append(parts[2])
            if len(types) >= 2:
                return (types[0], types[1])
    return None


def write_cwt_parameters(
    ligand_charge: int | float,
    forcefield: str = default_forcefield("qabfe"),
    output_dir: str | Path | None = None,
    water_model: str | WaterModel | None = None,
) -> dict[str, Any]:
    """Generate Q `.lib` and `.prm` definitions for co-alchemical `CWT` water-to-ion swap.

    State 1 (`lambda1=1, lambda2=0`): ligand has charge `q_L`; `CWT` is water
      (`O: q_O, H1/H2: q_H`).
    State 2 (`lambda1=0, lambda2=1`): ligand is decoupled (`DUM`); `CWT` becomes `Na+`
      (if `q_L > 0`) or `Cl-` (if `q_L < 0`), with `H1/H2 -> DUM` and a gentle oxygen
      position restraint (`k = 2.0 kcal/mol/A^2`).
    """
    q_int = int(round(float(ligand_charge)))
    if q_int == 0 or abs(float(ligand_charge) - q_int) > 1e-4:
        raise ValueError(f"Co-ion CWT requires non-zero integer ligand charge, got {ligand_charge}")

    lib_water_types: tuple[str, str] | None = None
    if water_model is not None:
        try:
            wm = water_model if isinstance(water_model, WaterModel) else get_water_model(water_model)
        except KeyError as exc:
            raise ValueError(f"Unsupported water_model for CWT parameters: {water_model!r}") from exc
    else:
        try:
            spec = get_forcefield(forcefield)
        except FileNotFoundError as exc:
            raise ValueError(f"Unsupported forcefield for CWT parameters: {forcefield!r}") from exc
        wm = get_water_model(spec.water_model)
        lib_water_types = _resolve_lib_water_types(spec.lib)
    if wm.id == "TIP3P_CHARMM":
        raise ValueError(f"Unsupported forcefield for CWT parameters: {forcefield!r}")

    ion_key = "Na+" if q_int > 0 else "Cl-"
    n_cwt = abs(q_int)
    restraint_force = 2.0
    o_type, h_type = lib_water_types or wm.atom_types
    ion_param = wm.ions[ion_key]

    if wm.lj_rule == "arithmetic":
        ion_type = f"CWT_{'NA' if q_int > 0 else 'CL'}"
        r_star = float(ion_param.r_star)
        eps = float(ion_param.eps)
        mass = float(ion_param.mass)
        o_r_star = wm.o_lj["r_star"]
        o_eps = wm.o_lj["eps"]
        o_mass = wm.o_lj["mass"]
        h_r_star = wm.h_lj["r_star"]
        h_eps = wm.h_lj["eps"]
        h_mass = wm.h_lj["mass"]
        o_r_s = _fmt_cwt_float(o_r_star, 4, 6)
        o_e_s = _fmt_cwt_float(o_eps, 4, 8)
        o_e2_s = _fmt_cwt_float(o_eps / 2.0, 4, 8)
        o_m_s = _fmt_cwt_float(o_mass, 4, 6)
        h_r_s = _fmt_cwt_float(h_r_star, 4, 6)
        h_e_s = _fmt_cwt_float(h_eps, 4, 6)
        h_e2_s = _fmt_cwt_float(h_eps / 2.0, 4, 6)
        h_m_s = _fmt_cwt_float(h_mass, 4, 6)
        prm_atom_types = [
            f"{ion_type:<13}{r_star:>10.4f}{0.0:>11.1f}{eps:>11.7f}{r_star:>11.4f}{eps / 2.0:>11.7f}{mass:>11.4f}",
            f"{o_type:<13}{o_r_s:>10s}{0.0:>11.1f}{o_e_s:>11s}{o_r_s:>11s}{o_e2_s:>11s}{o_m_s:>11s}",
            f"{h_type:<13}{h_r_star:>10.1f}{0.0:>11.1f}{h_eps:>11.1f}{h_r_star:>11.1f}{h_eps / 2.0:>11.1f}{h_m_s:>11s}",
            f"{'DUM':<13}{0.0:>10.1f}{0.0:>11.1f}{0.0:>11.1f}{0.0:>11.1f}{0.0:>11.1f}{1.0080:>11.4f}",
        ]
        def _fmt_fep_cols(cols: list[str]) -> str:
            return "".join(f"{v:<10s}" if len(v) < 10 else f"{v} " for v in cols)

        fep_ion_line = _fmt_fep_cols(
            [ion_type, f"{r_star:.4f}", f"{eps:.7f}", "0", "0", f"{r_star:.4f}", f"{eps / 2.0:.7f}", f"{mass:.4f}"]
        )
        fep_water_lines = [
            _fmt_fep_cols([o_type, o_r_s, o_e_s, "0", "0", o_r_s, o_e2_s, o_m_s]),
            _fmt_fep_cols([h_type, h_r_s, h_e_s, "0", "0", h_r_s, h_e2_s, h_m_s]),
        ]
    else:
        ion_type = ion_param.q_name
        avdw1 = float(ion_param.avdw1)
        avdw2 = float(ion_param.avdw2)
        bvdw1 = float(ion_param.bvdw1)
        avdw3 = float(ion_param.avdw3)
        bvdw23 = float(ion_param.bvdw23)
        mass = float(ion_param.mass)
        o_a1 = wm.o_lj["avdw1"]
        o_a2 = wm.o_lj["avdw2"]
        o_b1 = wm.o_lj["bvdw1"]
        o_a3 = wm.o_lj["avdw3"]
        o_b23 = wm.o_lj["bvdw23"]
        o_mass = wm.o_lj["mass"]
        h_a1 = wm.h_lj["avdw1"]
        h_a2 = wm.h_lj["avdw2"]
        h_b1 = wm.h_lj["bvdw1"]
        h_a3 = wm.h_lj["avdw3"]
        h_b23 = wm.h_lj["bvdw23"]
        h_mass = wm.h_lj["mass"]
        prm_atom_types = [
            f"{ion_type:<9}{avdw1:>10.4f}{avdw2:>11.4f}"
            f"{bvdw1:>10.4f}{avdw3:>11.4f}{bvdw23:>10.4f}"
            f"{mass:>11.4f} 1",
            f"{o_type:<9}{o_a1:>10.4f}{o_a2:>11.4f}{o_b1:>10.4f}{o_a3:>11.4f}{o_b23:>10.4f}{o_mass:>11.4f} 1",
            f"{h_type:<9}{h_a1:>10.4f}{h_a2:>11.4f}{h_b1:>10.4f}{h_a3:>11.4f}{h_b23:>10.4f}{h_mass:>11.4f} 1",
            f"{'DUM':<9}{0.0:>10.4f}{0.0:>11.4f}{0.0:>10.4f}{0.0:>11.4f}{0.0:>10.4f}{1.0080:>11.4f} 1",
        ]
        fep_ion_line = (
            f"{ion_type:<10}{avdw1:<10.4f}{avdw2:<10.4f}{bvdw1:<10.4f}"
            f"{avdw3:<10.4f}{bvdw23:<10.4f}{'0':<10}{mass:<10.4f}"
        )
        fep_water_lines = [
            f"{o_type:<10}{f'{o_a1:.2f}':<10}{f'{o_a2:.2f}':<10}{f'{o_b1:.2f}':<10}{f'{o_a3:.2f}':<10}{f'{o_b23:.2f}':<10}{'0':<10}{f'{o_mass:.4f}':<10}",
            f"{h_type:<10}{f'{h_a1:.4f}':<10}{f'{h_a2:.4f}':<10}{f'{h_b1:.4f}':<10}{f'{h_a3:.4f}':<10}{f'{h_b23:.4f}':<10}{'0':<10}{f'{h_mass:.4f}':<10}",
        ]

    q_o_s = _fmt_cwt_float(wm.q_O, 4, 6)
    q_h_s = _fmt_cwt_float(wm.q_H, 4, 6)
    r_hh_s = _fmt_cwt_float(wm.r_HH, 4, 6)
    r_oh_s = _fmt_cwt_float(wm.r_OH, 4, 6)
    ang_hho_s = _fmt_cwt_float(wm.angle_HHO, 2, 6)
    ang_hoh_s = _fmt_cwt_float(wm.angle_HOH, 2, 6)

    lib_text = (
        f"{{CWT}} !Co-alchemical counter-water ({wm.name} geometry); solute residue for Q ABFE\n"
        "    [atoms]\n"
        f"         1 O       {o_type:<8s}   {q_o_s}\n"
        f"         2 H1      {h_type:<8s}    {q_h_s}\n"
        f"         3 H2      {h_type:<8s}    {q_h_s}\n"
        "    [bonds]\n"
        "       O    H1\n"
        "       O    H2\n"
        "       H1   H2 !for shake\n"
        "    [charge_groups]\n"
        "        O  H1  H2\n"
        "*--------------------------------------------------------------------------------\n"
    )
    prm_text = (
        "[atom_types]\n"
        + "\n".join(prm_atom_types)
        + "\n\n[bonds]\n"
        + f"{h_type:<13}{h_type:<13}{wm.k_bond:.1f}     {r_hh_s}\n"
        + f"{h_type:<13}{o_type:<13}{wm.k_bond:.1f}     {r_oh_s}\n"
        + f"{'DUM':<13}{'DUM':<13}{wm.k_bond:.1f}     {r_hh_s}\n"
        + f"{'DUM':<13}{ion_type:<13}{wm.k_bond:.1f}     {r_oh_s}\n"
        + "\n[angles]\n"
        + f"{h_type:<13}{h_type:<13}{o_type:<13}0.0     {ang_hho_s}\n"
        + f"{h_type:<13}{o_type:<13}{h_type:<13}{wm.k_angle:.1f}     {ang_hoh_s}\n"
    )

    if output_dir is not None:
        out_p = Path(output_dir)
        out_p.mkdir(parents=True, exist_ok=True)
        (out_p / "cwt.lib").write_text(lib_text)
        (out_p / "cwt.prm").write_text(prm_text)

    return {
        "ligand_charge": q_int,
        "n_cwt": n_cwt,
        "water_model": wm.id,
        "ion_species": ion_key,
        "ion_type": ion_type,
        "ion_charge": float(ion_param.charge),
        "water_atom_types": (o_type, h_type),
        "restraint_force_kcal_A2": restraint_force,
        "lib_text": lib_text,
        "prm_text": prm_text,
        "fep_atom_types": [fep_ion_line, *fep_water_lines],
        "qatoms_per_cwt": [
            {
                "atom_name": "O",
                "charge_s1": wm.q_O,
                "charge_s2": float(ion_param.charge),
                "type_s1": o_type,
                "type_s2": ion_type,
                "softcore_s1": 0,
                "softcore_s2": 0,
            },
            {
                "atom_name": "H1",
                "charge_s1": wm.q_H,
                "charge_s2": 0.0,
                "type_s1": h_type,
                "type_s2": "DUM",
                "softcore_s1": 0,
                "softcore_s2": 0,
            },
            {
                "atom_name": "H2",
                "charge_s1": wm.q_H,
                "charge_s2": 0.0,
                "type_s1": h_type,
                "type_s2": "DUM",
                "softcore_s1": 0,
                "softcore_s2": 0,
            },
        ],
    }


def analytical_born_sphere(
    charge: float,
    radius_A: float,
    eps_in: float = 1.0,
    eps_out: float = BORN_DIELECTRIC_DEFAULT,
) -> float:
    """Exact Born outer-sphere solvation energy in kcal/mol:

        dG_Born = -q^2 * 332.0637 / (2 * radius_A) * (1/eps_in - 1/eps_out)
    """
    if radius_A <= 0.0:
        raise ValueError(f"radius_A must be positive, got {radius_A}")
    return float(-(charge**2) * COULOMB_KCAL_A_E2 / (2.0 * radius_A) * (1.0 / eps_in - 1.0 / eps_out))


_RWAT_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("born_solvent_radius", re.compile(r"Born\s+solvent\s+radius\s*[:=]\s*([-+]?[0-9]*\.?[0-9]+)", re.IGNORECASE)),
    ("eff_solvent_radius", re.compile(r"Eff\.\s*solvent\s+radius\s*[:=]\s*([-+]?[0-9]*\.?[0-9]+)", re.IGNORECASE)),
    ("effective_water_radius", re.compile(r"Effective\s+water\s+radius\s*[:=]\s*([-+]?[0-9]*\.?[0-9]+)", re.IGNORECASE)),
)
_EPS_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("born_dielectric_log", re.compile(r"Born\s+dielectric\s*[:=]\s*([-+]?[0-9]*\.?[0-9]+)", re.IGNORECASE)),
    (
        "born_dielectric_inp",
        re.compile(r"^\s*born_dielectric\s+([-+]?[0-9]*\.?[0-9]+)", re.IGNORECASE | re.MULTILINE),
    ),
)


def extract_engine_born_params(
    *log_paths: str | Path | None,
    fallback_radius: float | None = None,
    fallback_eps: float = BORN_DIELECTRIC_DEFAULT,
) -> dict[str, Any]:
    """Extract effective solvent radius ``rwat`` and ``born_dielectric`` from qprep/qdyn outputs.

    Recognizes:
      - ``Born solvent radius = <R>`` (qdyn ``init_perstate_born``)
      - ``Eff. solvent radius = <R>`` (qprep ``rt`` / qdyn topology read)
      - ``Effective water radius : <R>`` (qprep ``maketop``)
      - ``Born dielectric = <eps>`` (qdyn ``init_perstate_born``)
      - ``born_dielectric <eps>`` (Q ``.inp`` ``[solvent]`` override)

    Falls back cleanly to ``fallback_radius`` and ``fallback_eps`` (default ``80.0``,
    matching ``md.f90:born_eps``) when absent from the provided files.
    """
    radius_val: float | None = None
    radius_source: str = "fallback"
    eps_val: float | None = None
    eps_source: str = "default"

    texts: list[tuple[str, str]] = []
    for raw_p in log_paths:
        if raw_p is None:
            continue
        p = Path(raw_p)
        if p.is_file():
            texts.append((str(p), p.read_text(encoding="utf-8", errors="replace")))

    for label, pattern in _RWAT_PATTERNS:
        for src_name, text in texts:
            matches = pattern.findall(text)
            if matches:
                cand = float(matches[-1])
                if cand > 0.0 and np.isfinite(cand):
                    radius_val = cand
                    radius_source = f"{label}:{src_name}"
                    break
        if radius_val is not None:
            break

    for label, pattern in _EPS_PATTERNS:
        for src_name, text in texts:
            matches = pattern.findall(text)
            if matches:
                cand = float(matches[-1])
                if cand > 1.0 and np.isfinite(cand):
                    eps_val = cand
                    eps_source = f"{label}:{src_name}"
                    break
        if eps_val is not None:
            break

    if radius_val is None:
        if fallback_radius is None or fallback_radius <= 0.0:
            raise ValueError(
                f"Could not extract effective solvent radius from logs and fallback_radius={fallback_radius!r} is invalid."
            )
        radius_val = float(fallback_radius)
    if eps_val is None:
        if fallback_eps <= 1.0 or not np.isfinite(fallback_eps):
            raise ValueError(f"fallback_eps must be > 1.0, got {fallback_eps!r}")
        eps_val = float(fallback_eps)

    return {
        "sphere_radius_A": float(radius_val),
        "eps_water": float(eps_val),
        "radius_source": radius_source,
        "eps_source": eps_source,
    }


def _lipid_residue_atom_names(atoms: Sequence[dict[str, Any]]) -> dict[tuple[str, int], set[str]]:
    res_names: dict[tuple[str, int], set[str]] = {}
    for a in atoms:
        if a["resname"] in LIPID_RESNAMES:
            key = (a["chain"], int(a["resseq"]))
            res_names.setdefault(key, set()).add(str(a["name"]).upper())
    return res_names


def is_lipid_hydrophobic_atom(
    atom: dict[str, Any],
    residue_atom_names: set[str] | None = None,
) -> bool:
    """Return True if ``atom`` is a low-dielectric hydrophobic lipid acyl-tail carbon.

    Excludes polar heteroatoms (P, N, O, S) and choline/glycerol/ester headgroup
    carbons across Lipid21 (P31/N31), popc_hugo (P8/N4), and CHARMM (P/N).
    """
    if atom["resname"] not in LIPID_RESNAMES or not atom["is_heavy"]:
        return False
    name = str(atom["name"]).upper()
    elem = str(atom.get("element", "")).upper()
    if elem in {"P", "N", "O", "S"} or name.startswith(("P", "N", "O", "S")):
        return False
    if elem and elem != "C":
        return False
    if not elem and not name.startswith("C"):
        return False

    # Lipid21 split-residue acyl tails (PA / OL) are all acyl carbons except carbonyl C11/C21
    if atom["resname"] in {"PA", "OL"}:
        return name not in {"C11", "C21", "C1"}
    if atom["resname"] == "PC":
        return False

    if residue_atom_names is not None:
        if "P31" in residue_atom_names or "N31" in residue_atom_names:
            return name not in _LIPID_HEADGROUP_C_LIPID21
        if "P8" in residue_atom_names or "N4" in residue_atom_names:
            return name not in _LIPID_HEADGROUP_C_HUGO
    return name not in _LIPID_HEADGROUP_C_CHARMM


def extract_lipid_hydrophobic_coords(pdb_path: str | Path) -> np.ndarray:
    """Extract `(M, 3)` coordinates of hydrophobic lipid acyl-tail heavy atoms from ``pdb_path``."""
    path = Path(pdb_path)
    if not path.exists():
        raise FileNotFoundError(f"PDB file not found: {path}")
    atoms = _parse_pdb_records(path)
    res_names = _lipid_residue_atom_names(atoms)
    coords = [
        a["xyz"]
        for a in atoms
        if is_lipid_hydrophobic_atom(a, res_names.get((a["chain"], int(a["resseq"]))))
    ]
    return np.asarray(coords, dtype=float) if coords else np.empty((0, 3), dtype=float)


def extract_protein_and_lipid_coords(pdb_path: str | Path) -> tuple[np.ndarray, np.ndarray, int]:
    """Return `(protein_heavy_xyz, lipid_hydrophobic_xyz, total_lipid_heavy_count)` from ``pdb_path``."""
    path = Path(pdb_path)
    if not path.exists():
        raise FileNotFoundError(f"PDB file not found: {path}")
    atoms = _parse_pdb_records(path)
    res_names = _lipid_residue_atom_names(atoms)
    prot_coords = [
        a["xyz"]
        for a in atoms
        if a["is_heavy"] and a["resname"] not in WATER_RESNAMES and a["resname"] not in LIPID_RESNAMES
    ]
    lipid_hydro = [
        a["xyz"]
        for a in atoms
        if is_lipid_hydrophobic_atom(a, res_names.get((a["chain"], int(a["resseq"]))))
    ]
    n_lipid_heavy = sum(1 for a in atoms if a["is_heavy"] and a["resname"] in LIPID_RESNAMES)
    return (
        np.asarray(prot_coords, dtype=float) if prot_coords else np.empty((0, 3), dtype=float),
        np.asarray(lipid_hydro, dtype=float) if lipid_hydro else np.empty((0, 3), dtype=float),
        int(n_lipid_heavy),
    )


def count_lipid_atoms_in_sphere(
    pdb_path: str | Path,
    center: Sequence[float],
    sphere_radius: float,
) -> int:
    """Count heavy lipid atoms inside ``||x - center|| <= sphere_radius``."""
    path = Path(pdb_path)
    if not path.exists():
        raise FileNotFoundError(f"PDB file not found: {path}")
    center_arr = np.asarray(center, dtype=float)
    atoms = _parse_pdb_records(path)
    r2 = float(sphere_radius) * float(sphere_radius)
    return int(
        sum(
            1
            for a in atoms
            if a["is_heavy"]
            and a["resname"] in LIPID_RESNAMES
            and float(np.sum((a["xyz"] - center_arr) ** 2)) <= r2
        )
    )


def validate_membrane_slab(
    slab: tuple[float, float],
    *,
    clamp: bool = True,
    strict: bool = False,
) -> tuple[float, float]:
    """Validate that a membrane hydrophobic core slab has finite bounds in `[15, 42] A`."""
    z_min, z_max = float(slab[0]), float(slab[1])
    if not (np.isfinite(z_min) and np.isfinite(z_max)) or z_min >= z_max:
        raise ValueError(f"Invalid membrane slab bounds (require finite z_min < z_max): {(z_min, z_max)!r}")
    thickness = z_max - z_min
    if thickness < MEMBRANE_CORE_MIN_THICKNESS_A or thickness > MEMBRANE_CORE_MAX_THICKNESS_A:
        msg = (
            f"Membrane hydrophobic-core thickness {thickness:.2f} A is outside expected range "
            f"[{MEMBRANE_CORE_MIN_THICKNESS_A:.1f}, {MEMBRANE_CORE_MAX_THICKNESS_A:.1f}] A "
            f"(z_min={z_min:.2f}, z_max={z_max:.2f})."
        )
        if strict:
            raise ValueError(msg)
        logger.warning(msg)
        if clamp:
            mid = 0.5 * (z_min + z_max)
            half = 0.5 * min(max(thickness, MEMBRANE_CORE_MIN_THICKNESS_A), MEMBRANE_CORE_MAX_THICKNESS_A)
            z_min, z_max = mid - half, mid + half
    return (float(z_min), float(z_max))


def parse_membrane_slab_override(spec: str | Sequence[float] | None) -> tuple[float, float] | None:
    """Parse `--membrane-slab z_min,z_max` override and validate `[15, 42] A` thickness."""
    if spec is None:
        return None
    if isinstance(spec, str):
        parts = [p.strip() for p in spec.split(",") if p.strip()]
        if len(parts) != 2:
            raise ValueError(f"Invalid --membrane-slab specification {spec!r}; expected 'z_min,z_max'")
        z_min, z_max = float(parts[0]), float(parts[1])
    else:
        vals = list(spec)
        if len(vals) != 2:
            raise ValueError(f"Invalid membrane_slab {spec!r}; expected 2 floats (z_min, z_max)")
        z_min, z_max = float(vals[0]), float(vals[1])
    return validate_membrane_slab((z_min, z_max), clamp=False, strict=True)


def detect_membrane_slab(
    pdb_path: str | Path,
    *,
    method: Literal["auto", "acyl_carbon", "phosphorus"] = "auto",
    percentile_bounds: tuple[float, float] = (5.0, 95.0),
    clamp: bool = True,
) -> tuple[float, float] | None:
    """Auto-detect hydrophobic bilayer core `(z_min, z_max)` bounds for `POP`/`POPC` membranes.

    Excludes polar choline nitrogen, phosphate phosphorus, and headgroup oxygens/carbons:
      1. Preferred: `[5th, 95th]` percentile of acyl-tail carbon `z` (bounded inside any
         detected upper/lower leaflet phosphorus medians), OR
         `[median(P_lower) + 4.0 A, median(P_upper) - 4.0 A]` when two phosphorus leaflets
         are present without acyl-tail carbons.
      2. Fallback for generic lipid atom names: `[5th, 95th]` percentile of lipid heavy atoms
         shrunk inward by `4.5 A` per leaflet when raw width exceeds `36.0 A`.
      3. Validated against `[15.0, 42.0] A` core thickness (warns and clamps if outside).

    Returns `None` for soluble proteins with no lipid residues.
    """
    path = Path(pdb_path)
    if not path.exists():
        raise FileNotFoundError(f"PDB file not found: {path}")
    atoms = _parse_pdb_records(path)
    lipid_atoms = [a for a in atoms if a["resname"] in LIPID_RESNAMES and a["is_heavy"]]
    if not lipid_atoms:
        return None

    res_names = _lipid_residue_atom_names(atoms)
    acyl_z = [
        float(a["xyz"][2])
        for a in lipid_atoms
        if is_lipid_hydrophobic_atom(a, res_names.get((a["chain"], int(a["resseq"]))))
    ]
    p_z = [
        float(a["xyz"][2])
        for a in lipid_atoms
        if a.get("element", "") == "P" or str(a["name"]).upper().startswith("P")
    ]

    p_slab: tuple[float, float] | None = None
    p_lo_med: float | None = None
    p_hi_med: float | None = None
    if len(p_z) >= 2:
        p_arr = np.asarray(p_z, dtype=float)
        z_mid = float(np.median(p_arr))
        p_lo = p_arr[p_arr < z_mid]
        p_hi = p_arr[p_arr > z_mid]
        if p_lo.size >= 1 and p_hi.size >= 1:
            p_lo_med = float(np.median(p_lo))
            p_hi_med = float(np.median(p_hi))
            # True phospholipid bilayer has P-P leaflet separation ~34-44 A (>= 24 A)
            if (p_hi_med - p_lo_med) >= 24.0:
                p_slab = (p_lo_med + MEMBRANE_P_INSET_A, p_hi_med - MEMBRANE_P_INSET_A)

    lo_p, hi_p = float(percentile_bounds[0]), float(percentile_bounds[1])
    slab: tuple[float, float]
    if method == "phosphorus" and p_slab is not None:
        slab = p_slab
    elif method in {"auto", "acyl_carbon"} and len(acyl_z) >= 10:
        acyl_arr = np.asarray(acyl_z, dtype=float)
        z_lo = float(np.percentile(acyl_arr, lo_p))
        z_hi = float(np.percentile(acyl_arr, hi_p))
        if p_slab is not None and p_lo_med is not None and p_hi_med is not None:
            # Guarantee hydrophobic core stays strictly interior to phosphorus headgroup planes
            z_lo = max(z_lo, p_lo_med + 2.0)
            z_hi = min(z_hi, p_hi_med - 2.0)
            if z_lo >= z_hi:
                z_lo, z_hi = p_slab
        slab = (z_lo, z_hi)
    elif p_slab is not None:
        slab = p_slab
    else:
        all_z = np.asarray([float(a["xyz"][2]) for a in lipid_atoms], dtype=float)
        z_lo = float(np.percentile(all_z, lo_p))
        z_hi = float(np.percentile(all_z, hi_p))
        if (z_hi - z_lo) > 36.0:
            z_lo += 4.5
            z_hi -= 4.5
        slab = (z_lo, z_hi)

    return validate_membrane_slab(slab, clamp=clamp)


def _write_opendx(path: Path, arr: np.ndarray, ox: float, oy: float, oz: float, h: float) -> None:
    nx, ny, nz = arr.shape
    header = (
        f"object 1 class gridpositions counts {nx} {ny} {nz}\n"
        f"origin {ox:.6f} {oy:.6f} {oz:.6f}\n"
        f"delta {h:.6f} 0.0 0.0\n"
        f"delta 0.0 {h:.6f} 0.0\n"
        f"delta 0.0 0.0 {h:.6f}\n"
        f"object 2 class gridconnections counts {nx} {ny} {nz}\n"
        f"object 3 class array type double rank 0 items {arr.size} data follows\n"
    )
    footer = (
        'attribute "dep" string "positions"\n'
        'object "regular positions regular connections" class field\n'
        'component "positions" value 1\n'
        'component "connections" value 2\n'
        'component "data" value 3\n'
    )
    flat = arr.ravel()
    pad = (-flat.size) % 3
    with path.open("w") as fh:
        fh.write(header)
        if pad == 0:
            np.savetxt(fh, flat.reshape(-1, 3), fmt="%.6f")
        else:
            if flat.size >= 3:
                np.savetxt(fh, flat[: flat.size - (flat.size % 3)].reshape(-1, 3), fmt="%.6f")
            tail = flat[flat.size - (flat.size % 3) :]
            fh.write(" ".join(f"{v:.6f}" for v in tail) + "\n")
        fh.write(footer)


def _load_pqr_records(pqr_atoms: Sequence[Sequence[float]] | str | Path) -> np.ndarray:
    if isinstance(pqr_atoms, (str, Path)):
        path = Path(pqr_atoms)
        rows = []
        with path.open() as fh:
            for line in fh:
                if line.startswith(("ATOM  ", "HETATM")):
                    parts = line.split()
                    # PQR: record serial name resname [chain] resseq x y z charge radius
                    x, y, z, q, r = (float(v) for v in parts[-5:])
                    rows.append([x, y, z, q, r])
        if not rows:
            raise ValueError(f"No PQR atom records found in {path}")
        return np.asarray(rows, dtype=float)
    arr = np.asarray(pqr_atoms, dtype=float)
    if arr.ndim != 2 or arr.shape[1] != 5:
        raise ValueError(f"pqr_atoms must have shape (N, 5) [x,y,z,q,r], got {arr.shape}")
    return arr


def _write_pqr(path: Path, records: np.ndarray) -> None:
    lines = []
    for i, (x, y, z, q, r) in enumerate(records, start=1):
        lines.append(
            f"ATOM  {i:5d}  AT{i:<2d} LIG     1    {x:8.3f}{y:8.3f}{z:8.3f}{q:8.4f}{r:8.4f}\n"
        )
    path.write_text("".join(lines))


def _eval_diel_map(
    gx: np.ndarray,
    gy: np.ndarray,
    gz: np.ndarray,
    center: np.ndarray,
    sphere_radius: float,
    eps_in: float,
    eps_out_default: float,
    eps_membrane: float,
    eps_protein: float,
    membrane_slab: tuple[float, float] | None,
    prot_tree: cKDTree | None,
    prot_cutoff: float,
    interior_solvent_eps: float | None = None,
    cavity_tree: cKDTree | None = None,
    cavity_radius: float = 2.0,
    lipid_tree: cKDTree | None = None,
    lipid_cutoff: float = 2.2,
    interior_prot_cutoff: float = 2.2,
) -> np.ndarray:
    """Build a 3D dielectric grid strictly separating exterior planar slab (`r > R`)
    from explicit interior cavities (`r <= R`).

    In screened-interior (`interior_solvent_eps` set) mode:
      - Outside `r > R`: background is `eps_out_default`, planar `membrane_slab` sets
        `eps_membrane` ONLY outside `r > R`, and `prot_tree` sets `eps_protein`.
      - Inside `r <= R`: starts at `interior_solvent_eps` (`eps_water`); `eps_membrane`
        is assigned ONLY within `lipid_cutoff` of actual lipid hydrophobic heavy atoms
        (`lipid_tree`), NEVER via a planar z-slab; `prot_tree` assigns `eps_protein`
        near actual protein heavy atoms; `cavity_tree` assigns `eps_in` inside ligand
        and co-ion cavities.
    """
    # Broadcasted distances on (nx, ny, nz)
    dx = gx[:, None, None] - center[0]
    dy = gy[None, :, None] - center[1]
    dz = gz[None, None, :] - center[2]
    r2 = dx * dx + dy * dy + dz * dz
    inside_sphere = r2 <= (sphere_radius * sphere_radius)
    outside_sphere = ~inside_sphere

    eps = np.full((gx.size, gy.size, gz.size), eps_out_default, dtype=float)
    # Fix 2: Planar membrane slab applies ONLY outside the explicit simulation sphere (r > R).
    if membrane_slab is not None:
        z_min, z_max = membrane_slab
        in_mem = (gz >= z_min) & (gz <= z_max)
        eps[:, :, in_mem] = np.where(outside_sphere[:, :, in_mem], eps_membrane, eps[:, :, in_mem])

    if interior_solvent_eps is not None:
        # Screened-interior SBC model: explicit water inside r <= R screens
        # off-center charges (such as a co-ion in the water cap) with eps_water.
        eps[inside_sphere] = interior_solvent_eps
        if lipid_tree is not None or prot_tree is not None or cavity_tree is not None:
            X, Y, Z = np.meshgrid(gx, gy, gz, indexing="ij")
            if lipid_tree is not None:
                pts_in = np.column_stack([X[inside_sphere], Y[inside_sphere], Z[inside_sphere]])
                if pts_in.size > 0:
                    dists, _ = lipid_tree.query(pts_in, k=1, distance_upper_bound=lipid_cutoff)
                    hit = np.isfinite(dists)
                    if np.any(hit):
                        flat_eps = eps[inside_sphere]
                        flat_eps[hit] = eps_membrane
                        eps[inside_sphere] = flat_eps
            if prot_tree is not None:
                # Use fine interior_prot_cutoff (default 2.2 A) inside r <= R so cap waters
                # are not falsely painted with eps_protein, while keeping prot_cutoff (3.2 A) outside.
                pts_in = np.column_stack([X[inside_sphere], Y[inside_sphere], Z[inside_sphere]])
                if pts_in.size > 0 and interior_prot_cutoff > 0.0:
                    dists, _ = prot_tree.query(pts_in, k=1, distance_upper_bound=interior_prot_cutoff)
                    hit = np.isfinite(dists)
                    if np.any(hit):
                        flat_eps = eps[inside_sphere]
                        flat_eps[hit] = eps_protein
                        eps[inside_sphere] = flat_eps
                pts_out = np.column_stack([X[outside_sphere], Y[outside_sphere], Z[outside_sphere]])
                if pts_out.size > 0 and prot_cutoff > 0.0:
                    dists, _ = prot_tree.query(pts_out, k=1, distance_upper_bound=prot_cutoff)
                    hit = np.isfinite(dists)
                    if np.any(hit):
                        flat_eps = eps[outside_sphere]
                        flat_eps[hit] = eps_protein
                        eps[outside_sphere] = flat_eps
            if cavity_tree is not None:
                pts_in = np.column_stack([X[inside_sphere], Y[inside_sphere], Z[inside_sphere]])
                if pts_in.size > 0:
                    dists, _ = cavity_tree.query(pts_in, k=1, distance_upper_bound=cavity_radius)
                    hit = np.isfinite(dists)
                    if np.any(hit):
                        flat_eps = eps[inside_sphere]
                        flat_eps[hit] = eps_in
                        eps[inside_sphere] = flat_eps
        return eps

    if prot_tree is not None:
        # Query only grid points outside the SBC sphere for speed
        X, Y, Z = np.meshgrid(gx, gy, gz, indexing="ij")
        pts = np.column_stack([X[outside_sphere], Y[outside_sphere], Z[outside_sphere]])
        if pts.size > 0:
            dists, _ = prot_tree.query(pts, k=1, distance_upper_bound=prot_cutoff)
            hit = np.isfinite(dists)
            if np.any(hit):
                flat_eps = eps[outside_sphere]
                flat_eps[hit] = eps_protein
                eps[outside_sphere] = flat_eps

    eps[inside_sphere] = eps_in
    return eps


def validate_coion_dielectric_shell(
    eps_arr: np.ndarray,
    gx: np.ndarray,
    gy: np.ndarray,
    gz: np.ndarray,
    center: np.ndarray,
    sphere_radius: float,
    coion_xyz: Sequence[float],
    eps_water: float,
    *,
    inner_radius: float = 1.5,
    outer_radius: float = 4.0,
    cavity_radius: float = 2.0,
    tol: float = 1e-6,
) -> dict[str, Any]:
    """Assert that the solvation shell `r in [max(inner_radius, cavity_radius), outer_radius]`
    around `coion_xyz` (inside `r <= sphere_radius`) is purely `eps_water` (never
    `eps_membrane` or `eps_protein`).

    Raises:
        ValueError: If any shell grid point sits in low-dielectric membrane or protein.
    """
    ion = np.asarray(coion_xyz, dtype=float)
    r_lo = max(float(inner_radius), float(cavity_radius) + 1e-6)
    r_hi = float(outer_radius)

    dx_i = gx[:, None, None] - ion[0]
    dy_i = gy[None, :, None] - ion[1]
    dz_i = gz[None, None, :] - ion[2]
    d2_ion = dx_i * dx_i + dy_i * dy_i + dz_i * dz_i

    dx_c = gx[:, None, None] - center[0]
    dy_c = gy[None, :, None] - center[1]
    dz_c = gz[None, None, :] - center[2]
    d2_cen = dx_c * dx_c + dy_c * dy_c + dz_c * dz_c

    shell_mask = (d2_ion >= r_lo * r_lo) & (d2_ion <= r_hi * r_hi) & (d2_cen <= sphere_radius * sphere_radius)
    n_shell = int(np.count_nonzero(shell_mask))
    if n_shell == 0:
        return {"n_shell_points": 0, "n_low_eps_points": 0, "min_eps": float(eps_water)}

    shell_vals = eps_arr[shell_mask]
    bad_mask = np.abs(shell_vals - float(eps_water)) > tol
    n_bad = int(np.count_nonzero(bad_mask))
    min_eps = float(np.min(shell_vals))
    if n_bad > 0:
        raise ValueError(
            f"Co-ion solvation shell check failed around coion_xyz={ion.tolist()}: "
            f"{n_bad}/{n_shell} shell grid points in r in [{r_lo:.2f}, {r_hi:.2f}] A have "
            f"eps != eps_water ({eps_water:.2f}, min_eps={min_eps:.2f}; likely membrane or protein overlap)."
        )
    return {"n_shell_points": n_shell, "n_low_eps_points": 0, "min_eps": min_eps}


def _run_apbs_pair(
    apbs_bin: Path,
    run_dir: Path,
    pqr_path: Path,
    dime: int,
    glen: float,
    center: np.ndarray,
    eps_in: float,
    eps_water: float,
    dx_fin_paths: tuple[Path, Path, Path],
    dx_inf_paths: tuple[Path, Path, Path],
    temperature: float,
) -> tuple[float, float]:
    apbs_in = f"""read
    mol pqr {pqr_path}
    diel dx {dx_fin_paths[0]} {dx_fin_paths[1]} {dx_fin_paths[2]}
    diel dx {dx_inf_paths[0]} {dx_inf_paths[1]} {dx_inf_paths[2]}
end
elec name fin
    mg-manual
    dime {dime} {dime} {dime}
    glen {glen:.6f} {glen:.6f} {glen:.6f}
    gcent {center[0]:.6f} {center[1]:.6f} {center[2]:.6f}
    mol 1
    lpbe
    bcfl mdh
    pdie {eps_in:.6f}
    sdie 1.000000
    chgm spl2
    srfm mol
    srad 1.4
    swin 0.3
    sdens 10.0
    usemap diel 1
    temp {temperature:.2f}
    calcenergy total
    calcforce no
end
elec name inf
    mg-manual
    dime {dime} {dime} {dime}
    glen {glen:.6f} {glen:.6f} {glen:.6f}
    gcent {center[0]:.6f} {center[1]:.6f} {center[2]:.6f}
    mol 1
    lpbe
    bcfl mdh
    pdie {eps_in:.6f}
    sdie {eps_water:.6f}
    chgm spl2
    srfm mol
    srad 1.4
    swin 0.3
    sdens 10.0
    usemap diel 2
    temp {temperature:.2f}
    calcenergy total
    calcforce no
end
print elecEnergy inf - fin end
quit
"""
    inp_path = run_dir / "apbs.in"
    inp_path.write_text(apbs_in)
    env = dict(os.environ)
    env.setdefault("OMP_NUM_THREADS", "1")
    proc = subprocess.run(
        [str(apbs_bin), str(inp_path)],
        cwd=str(run_dir),
        capture_output=True,
        text=True,
        env=env,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"APBS exited with code {proc.returncode}:\n{proc.stdout}\n{proc.stderr}")

    energies: list[float] = []
    diff_kj: float | None = None
    for line in proc.stdout.splitlines():
        if "Total electrostatic energy =" in line:
            match = re.search(r"=\s*([-+0-9.Ee]+)\s*kJ/mol", line)
            if match:
                energies.append(float(match.group(1)))
        elif "Global net ELEC energy =" in line:
            match = re.search(r"=\s*([-+0-9.Ee]+)\s*kJ/mol", line)
            if match:
                diff_kj = float(match.group(1))
    if len(energies) < 2 or diff_kj is None:
        raise RuntimeError(f"Failed to parse APBS energies from output:\n{proc.stdout}")
    return float(energies[0] * KJ_TO_KCAL), float(energies[1] * KJ_TO_KCAL)


def _filter_interior_env_pqr(
    env_distributed_pqr: Sequence[Sequence[float]] | np.ndarray,
    center_arr: np.ndarray,
    sphere_radius: float,
    *,
    filter_by_radius: bool = False,
) -> np.ndarray:
    """Return `(K, 5)` distributed environment records, preserving whole charge groups by default."""
    env_arr = _load_pqr_records(env_distributed_pqr)
    if not filter_by_radius or len(env_arr) == 0:
        return env_arr
    dists_env = np.linalg.norm(env_arr[:, :3] - center_arr[None, :], axis=1)
    return env_arr[dists_env <= float(sphere_radius)]


def compute_pb_outer_sphere_correction(
    pqr_atoms: Sequence[Sequence[float]] | str | Path,
    center: Sequence[float],
    sphere_radius: float,
    eps_in: float = 1.0,
    eps_water: float = BORN_DIELECTRIC_DEFAULT,
    eps_membrane: float = 2.0,
    eps_protein: float = 4.0,
    membrane_slab: tuple[float, float] | None = None,
    exterior_protein_coords: np.ndarray | None = None,
    exterior_protein_radius: float = 3.2,
    interior_protein_radius: float = 2.2,
    interior_lipid_coords: np.ndarray | None = None,
    interior_lipid_radius: float = 2.2,
    coion_atom_index: int | None = None,
    coion_charge: float | None = None,
    env_net_charge: float = 0.0,
    env_charge_mode: Literal["none", "distributed"] = "none",
    env_distributed_pqr: Sequence[Sequence[float]] | np.ndarray | None = None,
    filter_env_by_radius: bool = False,
    subtract_isotropic_born: bool = False,
    grid_dim: int = 97,
    box_scale: float = 5.0,
    temperature: float = 298.15,
    apbs_bin: str | Path | None = None,
    work_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Compute 3D APBS 1.5 Poisson-Boltzmann outer-sphere dielectric correction.

    Builds OpenDX dielectric maps (`dielx/diely/dielz`) comparing:
      - Finite SBC sphere (`eps = eps_in` or screened `eps_water` inside `r <= R`,
        `eps = 1.0` outside `R`)
      - Infinite continuum (`eps = eps_water` outside `R`, with optional planar membrane
        slab `eps_membrane` strictly outside `r > R` for `z in [z_min, z_max]`, exterior
        protein cavity `eps_protein`, and inside `r <= R` explicit `eps_membrane` ONLY
        within `interior_lipid_radius` of `interior_lipid_coords`).

    Supports BOTH:
      - Direct decoupling (`coion_atom_index=None`): `dG_PB_outer = dG_PB_state1 - dG_PB_state2`.
        Supports both `env_charge_mode="none"` and `env_charge_mode="distributed"` (with
        `env_distributed_pqr` adding interior `r <= R` protein/lipid partial charges identically
        in both end-states, including when interior `Q_env == 0` net).
      - Co-ion residual dipole correction (`coion_atom_index` set): compares State 1 (ligand
        charged, co-ion neutral) vs State 2 (ligand neutral, co-ion charged), returning
        `dG_PB_state1`, `dG_PB_state2`, and `dG_PB_outer = dG_PB_state1 - dG_PB_state2`.
        In `coion_residual` mode, monolithic `r = 0` `env_net_charge` point charges are
        prohibited: `env_charge_mode="none"` (default) sets `env_net_charge = 0.0` in APBS
        PQR, while `env_charge_mode="distributed"` adds actual interior (`r <= R`) protein/
        lipid partial charges from `env_distributed_pqr` identically in both end-states.

    In either mode, the corrected decoupling free energy (State 1 -> State 2) is:
        ``dG_decouple_corrected = dG_decouple_finite - dG_PB_outer``.
    """
    apbs_path = Path(apbs_bin if apbs_bin is not None else resolve_apbs_bin())
    if not apbs_path.exists():
        raise FileNotFoundError(f"APBS binary not found: {apbs_path}")
    if sphere_radius <= 0.0:
        raise ValueError(f"sphere_radius must be positive, got {sphere_radius}")
    if env_charge_mode not in {"none", "distributed"}:
        raise ValueError(f"Unsupported env_charge_mode={env_charge_mode!r}; expected 'none' or 'distributed'")
    if env_charge_mode == "distributed" and env_distributed_pqr is None:
        raise ValueError(
            "env_charge_mode='distributed' requires env_distributed_pqr (interior solute atom coordinates and "
            "partial charges); pass env_distributed_pqr or use env_charge_mode='none'."
        )

    center_arr = np.asarray(center, dtype=float)
    if center_arr.shape != (3,):
        raise ValueError(f"center must have shape (3,), got {center_arr.shape}")

    records = _load_pqr_records(pqr_atoms)
    glen = max(float(box_scale) * float(sphere_radius), 120.0)
    h = glen / float(grid_dim - 1)
    half_len = 0.5 * glen
    ox, oy, oz = center_arr - half_len
    gx = ox + np.arange(grid_dim) * h
    gy = oy + np.arange(grid_dim) * h
    gz = oz + np.arange(grid_dim) * h

    prot_tree = None
    if exterior_protein_coords is not None and len(exterior_protein_coords) > 0:
        prot_arr = np.asarray(exterior_protein_coords, dtype=float)
        if coion_atom_index is not None:
            prot_tree = cKDTree(prot_arr)
        else:
            dists_center = np.linalg.norm(prot_arr - center_arr[None, :], axis=1)
            ext = prot_arr[dists_center > float(sphere_radius) - exterior_protein_radius]
            if len(ext) > 0:
                prot_tree = cKDTree(ext)

    lipid_tree = None
    if interior_lipid_coords is not None and len(interior_lipid_coords) > 0:
        lip_arr = np.asarray(interior_lipid_coords, dtype=float)
        dists_lip = np.linalg.norm(lip_arr - center_arr[None, :], axis=1)
        near_lip = lip_arr[dists_lip <= float(sphere_radius) + float(interior_lipid_radius)]
        if len(near_lip) > 0:
            lipid_tree = cKDTree(near_lip)

    # For co-ion residual mode, the off-center ion in the water cap is screened by
    # explicit interior water (eps_water) inside r <= R; keep charged-atom cavities at eps_in.
    interior_solvent_eps = float(eps_water) if coion_atom_index is not None else None
    cavity_tree = cKDTree(records[:, :3]) if coion_atom_index is not None else None
    cavity_radius = 2.0

    def _run_in_dir(d: Path) -> dict[str, Any]:
        # Build finite and infinite dielectric maps once and reuse across state1/state2
        dx_fin_paths = (d / "dielx_fin.dx", d / "diely_fin.dx", d / "dielz_fin.dx")
        dx_inf_paths = (d / "dielx_inf.dx", d / "diely_inf.dx", d / "dielz_inf.dx")
        shell_diag: dict[str, Any] | None = None

        for axis, fin_p, inf_p, shift in (
            ("x", dx_fin_paths[0], dx_inf_paths[0], (0.5 * h, 0.0, 0.0)),
            ("y", dx_fin_paths[1], dx_inf_paths[1], (0.0, 0.5 * h, 0.0)),
            ("z", dx_fin_paths[2], dx_inf_paths[2], (0.0, 0.0, 0.5 * h)),
        ):
            sx, sy, sz = shift
            gx_s, gy_s, gz_s = gx + sx, gy + sy, gz + sz
            arr_fin = _eval_diel_map(
                gx_s,
                gy_s,
                gz_s,
                center_arr,
                sphere_radius,
                eps_in,
                1.0,
                1.0 if interior_solvent_eps is None else eps_membrane,
                1.0 if interior_solvent_eps is None else eps_protein,
                None,  # planar membrane slab never applies outside r > R in finite vacuum map
                None if interior_solvent_eps is None else prot_tree,
                0.0 if interior_solvent_eps is None else exterior_protein_radius,
                interior_solvent_eps=interior_solvent_eps,
                cavity_tree=cavity_tree,
                cavity_radius=cavity_radius,
                lipid_tree=None if interior_solvent_eps is None else lipid_tree,
                lipid_cutoff=interior_lipid_radius,
                interior_prot_cutoff=interior_protein_radius,
            )
            if interior_solvent_eps is not None:
                # Ensure outside r > R is strictly vacuum (eps=1.0) for the finite SBC map
                dx_g = gx_s[:, None, None] - center_arr[0]
                dy_g = gy_s[None, :, None] - center_arr[1]
                dz_g = gz_s[None, None, :] - center_arr[2]
                outside_fin = (dx_g * dx_g + dy_g * dy_g + dz_g * dz_g) > (sphere_radius * sphere_radius)
                arr_fin[outside_fin] = 1.0
            arr_inf = _eval_diel_map(
                gx_s,
                gy_s,
                gz_s,
                center_arr,
                sphere_radius,
                eps_in,
                eps_water,
                eps_membrane,
                eps_protein,
                membrane_slab,
                prot_tree,
                exterior_protein_radius,
                interior_solvent_eps=interior_solvent_eps,
                cavity_tree=cavity_tree,
                cavity_radius=cavity_radius,
                lipid_tree=None if interior_solvent_eps is None else lipid_tree,
                lipid_cutoff=interior_lipid_radius,
                interior_prot_cutoff=interior_protein_radius,
            )
            if coion_atom_index is not None:
                if not (0 <= coion_atom_index < len(records)):
                    raise IndexError(
                        f"coion_atom_index={coion_atom_index} out of bounds for {len(records)} atoms"
                    )
                shell_diag = validate_coion_dielectric_shell(
                    arr_inf,
                    gx_s,
                    gy_s,
                    gz_s,
                    center_arr,
                    sphere_radius,
                    records[coion_atom_index, :3],
                    eps_water,
                    cavity_radius=cavity_radius,
                )
            _write_opendx(fin_p, arr_fin, ox + sx, oy + sy, oz + sz, h)
            _write_opendx(inf_p, arr_inf, ox + sx, oy + sy, oz + sz, h)

        effective_env_q = float(env_net_charge)
        if coion_atom_index is None:
            if env_charge_mode == "distributed":
                assert env_distributed_pqr is not None
                env_interior = _filter_interior_env_pqr(
                    env_distributed_pqr, center_arr, sphere_radius, filter_by_radius=filter_env_by_radius
                )
                has_env_charges = len(env_interior) > 0 and bool(np.any(np.abs(env_interior[:, 3]) > 1e-12))
                if has_env_charges:
                    rec_s1 = np.vstack([records, env_interior])
                    rec_s2_lig = records.copy()
                    rec_s2_lig[:, 3] = 0.0
                    rec_s2: np.ndarray | None = np.vstack([rec_s2_lig, env_interior])
                    effective_env_q = float(env_interior[:, 3].sum())
                else:
                    rec_s1 = records.copy()
                    rec_s2 = None
                    effective_env_q = 0.0
            else:
                has_env_q = abs(effective_env_q) > 1e-6
                if has_env_q:
                    env_row = np.array(
                        [[center_arr[0], center_arr[1], center_arr[2], effective_env_q, 2.0]],
                        dtype=float,
                    )
                    rec_s1 = np.vstack([records, env_row])
                    rec_s2 = rec_s1.copy()
                    rec_s2[:-1, 3] = 0.0
                else:
                    rec_s1 = records.copy()
                    rec_s2 = None

            q_s1 = float(rec_s1[:, 3].sum())
            q_s2 = float(rec_s2[:, 3].sum()) if rec_s2 is not None else 0.0

            if bool(np.any(np.abs(rec_s1[:, 3]) > 1e-12)) or rec_s2 is None:
                pqr_s1 = d / "state1.pqr"
                _write_pqr(pqr_s1, rec_s1)
                e_fin_1, e_inf_1 = _run_apbs_pair(
                    apbs_path, d, pqr_s1, grid_dim, glen, center_arr, eps_in, eps_water, dx_fin_paths, dx_inf_paths, temperature
                )
                dg_pb_s1 = float(e_inf_1 - e_fin_1)
            else:
                e_fin_1, e_inf_1, dg_pb_s1 = 0.0, 0.0, 0.0

            if rec_s2 is not None:
                pqr_s2 = d / "state2.pqr"
                _write_pqr(pqr_s2, rec_s2)
                e_fin_2, e_inf_2 = _run_apbs_pair(
                    apbs_path, d, pqr_s2, grid_dim, glen, center_arr, eps_in, eps_water, dx_fin_paths, dx_inf_paths, temperature
                )
                dg_pb_s2 = float(e_inf_2 - e_fin_2)
            else:
                dg_pb_s2 = 0.0

            q_net = float(records[:, 3].sum())
            mode = "direct"
        else:
            if not (0 <= coion_atom_index < len(records)):
                raise IndexError(f"coion_atom_index={coion_atom_index} out of bounds for {len(records)} atoms")
            rec_s1_base = records.copy()
            rec_s1_base[coion_atom_index, 3] = 0.0
            rec_s2_base = records.copy()
            mask = np.ones(len(records), dtype=bool)
            mask[coion_atom_index] = False
            rec_s2_base[mask, 3] = 0.0
            if coion_charge is not None:
                rec_s2_base[coion_atom_index, 3] = float(coion_charge)

            # Fix 3: Never collapse env_net_charge into a monolithic point charge at r = 0
            # in coion_residual mode. Default env_charge_mode="none" uses env_net_charge=0.0;
            # optional env_charge_mode="distributed" appends actual interior (r <= R) charges.
            if env_charge_mode == "distributed" and env_distributed_pqr is not None:
                env_interior = _filter_interior_env_pqr(
                    env_distributed_pqr, center_arr, sphere_radius, filter_by_radius=filter_env_by_radius
                )
                if len(env_interior) > 0:
                    rec_s1 = np.vstack([rec_s1_base, env_interior])
                    rec_s2 = np.vstack([rec_s2_base, env_interior])
                    effective_env_q = float(env_interior[:, 3].sum())
                else:
                    rec_s1 = rec_s1_base
                    rec_s2 = rec_s2_base
                    effective_env_q = 0.0
            else:
                rec_s1 = rec_s1_base
                rec_s2 = rec_s2_base
                effective_env_q = 0.0

            q_s1 = float(rec_s1[:, 3].sum())
            q_s2 = float(rec_s2[:, 3].sum())

            pqr_s1 = d / "state1.pqr"
            pqr_s2 = d / "state2.pqr"
            _write_pqr(pqr_s1, rec_s1)
            _write_pqr(pqr_s2, rec_s2)

            e_fin_1, e_inf_1 = _run_apbs_pair(
                apbs_path, d, pqr_s1, grid_dim, glen, center_arr, eps_in, eps_water, dx_fin_paths, dx_inf_paths, temperature
            )
            e_fin_2, e_inf_2 = _run_apbs_pair(
                apbs_path, d, pqr_s2, grid_dim, glen, center_arr, eps_in, eps_water, dx_fin_paths, dx_inf_paths, temperature
            )
            dg_pb_s1 = float(e_inf_1 - e_fin_1)
            dg_pb_s2 = float(e_inf_2 - e_fin_2)
            q_net = float(rec_s1_base[:, 3].sum())
            mode = "coion_residual"

        dg_pb_raw = float(dg_pb_s1 - dg_pb_s2)
        born_iso_diff = float(
            analytical_born_sphere(q_s1, sphere_radius, eps_in=1.0, eps_out=eps_water)
            - analytical_born_sphere(q_s2, sphere_radius, eps_in=1.0, eps_out=eps_water)
        )
        dg_pb_iso_grid = 0.0
        if subtract_isotropic_born and abs(q_s1 - q_s2) > 1e-12:
            # Compute the isotropic sphere reference (eps_in inside R, uniform eps_water
            # outside R, no membrane slab, no protein cavity) on the exact same grid
            # (grid_dim, glen, center) so coarse-grid sphere discretization error cancels.
            if interior_solvent_eps is not None:
                dx_fin_iso_paths = (
                    d / "dielx_fin_iso.dx",
                    d / "diely_fin_iso.dx",
                    d / "dielz_fin_iso.dx",
                )
            else:
                dx_fin_iso_paths = dx_fin_paths

            if membrane_slab is not None or prot_tree is not None or interior_solvent_eps is not None:
                dx_inf_iso_paths = (
                    d / "dielx_inf_iso.dx",
                    d / "diely_inf_iso.dx",
                    d / "dielz_inf_iso.dx",
                )
                for _axis, fin_iso_p, inf_iso_p, shift in (
                    ("x", dx_fin_iso_paths[0], dx_inf_iso_paths[0], (0.5 * h, 0.0, 0.0)),
                    ("y", dx_fin_iso_paths[1], dx_inf_iso_paths[1], (0.0, 0.5 * h, 0.0)),
                    ("z", dx_fin_iso_paths[2], dx_inf_iso_paths[2], (0.0, 0.0, 0.5 * h)),
                ):
                    sx, sy, sz = shift
                    gx_s, gy_s, gz_s = gx + sx, gy + sy, gz + sz
                    if interior_solvent_eps is not None:
                        arr_fin_iso = _eval_diel_map(
                            gx_s,
                            gy_s,
                            gz_s,
                            center_arr,
                            sphere_radius,
                            eps_in,
                            1.0,
                            1.0,
                            1.0,
                            None,
                            None,
                            0.0,
                        )
                        _write_opendx(fin_iso_p, arr_fin_iso, ox + sx, oy + sy, oz + sz, h)
                    arr_inf_iso = _eval_diel_map(
                        gx_s,
                        gy_s,
                        gz_s,
                        center_arr,
                        sphere_radius,
                        eps_in,
                        eps_water,
                        eps_water,
                        eps_water,
                        None,
                        None,
                        0.0,
                    )
                    _write_opendx(inf_iso_p, arr_inf_iso, ox + sx, oy + sy, oz + sz, h)
            else:
                dx_inf_iso_paths = dx_inf_paths

            if abs(q_s1) > 1e-12:
                iso_pqr_s1 = d / "iso_state1.pqr"
                _write_pqr(
                    iso_pqr_s1,
                    np.array([[center_arr[0], center_arr[1], center_arr[2], q_s1, 2.0]], dtype=float),
                )
                e_fin_iso_1, e_inf_iso_1 = _run_apbs_pair(
                    apbs_path,
                    d,
                    iso_pqr_s1,
                    grid_dim,
                    glen,
                    center_arr,
                    eps_in,
                    eps_water,
                    dx_fin_iso_paths,
                    dx_inf_iso_paths,
                    temperature,
                )
                dg_pb_iso_s1 = float(e_inf_iso_1 - e_fin_iso_1)
            else:
                dg_pb_iso_s1 = 0.0

            if abs(q_s2) > 1e-12:
                iso_pqr_s2 = d / "iso_state2.pqr"
                _write_pqr(
                    iso_pqr_s2,
                    np.array([[center_arr[0], center_arr[1], center_arr[2], q_s2, 2.0]], dtype=float),
                )
                e_fin_iso_2, e_inf_iso_2 = _run_apbs_pair(
                    apbs_path,
                    d,
                    iso_pqr_s2,
                    grid_dim,
                    glen,
                    center_arr,
                    eps_in,
                    eps_water,
                    dx_fin_iso_paths,
                    dx_inf_iso_paths,
                    temperature,
                )
                dg_pb_iso_s2 = float(e_inf_iso_2 - e_fin_iso_2)
            else:
                dg_pb_iso_s2 = 0.0

            dg_pb_iso_grid = float(dg_pb_iso_s1 - dg_pb_iso_s2)

        # When Q6 runs with perstate_born_correction on, isotropic sphere Born is already
        # included in the MD energies; subtract the same-grid isotropic Born reference so
        # APBS contributes only the anisotropic membrane/protein/off-center outer-sphere
        # residual without double-counting or grid-discretization mismatch.
        dg_pb_outer = float(dg_pb_raw - dg_pb_iso_grid) if subtract_isotropic_born else dg_pb_raw
        ana_born = analytical_born_sphere(q_net, sphere_radius, eps_in=eps_in, eps_out=eps_water)
        return {
            "mode": mode,
            "env_charge_mode": env_charge_mode,
            "dg_pb_outer_kcal": dg_pb_outer,
            "dg_pb_outer_raw_kcal": dg_pb_raw,
            "dg_pb_iso_grid_kcal": dg_pb_iso_grid if subtract_isotropic_born else 0.0,
            "dg_born_iso_subtracted_kcal": dg_pb_iso_grid if subtract_isotropic_born else 0.0,
            "dg_born_iso_analytic_kcal": born_iso_diff if subtract_isotropic_born else 0.0,
            "born_iso_diff_kcal": born_iso_diff,
            "dg_decouple_correction_kcal": float(-dg_pb_outer),
            "dg_pb_state1_kcal": dg_pb_s1,
            "dg_pb_state2_kcal": dg_pb_s2,
            "dg_elec_finite_kcal": e_fin_1,
            "dg_elec_inf_kcal": e_inf_1,
            "analytical_born_kcal": ana_born,
            "net_charge": q_net,
            "env_net_charge": float(effective_env_q),
            "q_total_state1": q_s1,
            "q_total_state2": q_s2,
            "sphere_radius_A": float(sphere_radius),
            "eps_water": float(eps_water),
            "grid_dim": int(grid_dim),
            "grid_spacing_A": float(h),
            "membrane_slab_A": list(membrane_slab) if membrane_slab is not None else None,
            "coion_shell_check": shell_diag,
        }

    if work_dir is not None:
        wd = Path(work_dir)
        wd.mkdir(parents=True, exist_ok=True)
        return _run_in_dir(wd)
    with tempfile.TemporaryDirectory(prefix="qabfe_apbs_") as tmp:
        return _run_in_dir(Path(tmp))


# ---------------------------------------------------------------------------
# WP-P2 & WP-P3: Membrane Preset, Co-Ion Guard & Sphere Neutralization Helpers
# ---------------------------------------------------------------------------

_MONOATOMIC_ION_RESNAMES = frozenset({"SOD", "CHL", "NA", "CL", "NA+", "CL-", "K", "MG", "ZN", "CA", "CLA"})
_PROTEIN_BACKBONE_NAMES = frozenset({"N", "CA", "C", "O", "OXT"})
_TITRATE_NEG_TO_NEUTRAL: dict[str, str] = {"ASP": "ASH", "GLU": "GLH"}
_TITRATE_POS_TO_NEUTRAL: dict[str, str] = {"LYS": "LYN", "ARG": "ARN", "HIP": "HID"}
_RES_CG_ATOMS: dict[str, tuple[str, ...]] = {
    "ASP": ("CG",),
    "GLU": ("CD",),
    "LYS": ("NZ",),
    "ARG": ("CZ",),
    "HIP": ("CG", "ND1", "CE1", "NE2", "CD2"),
}


def has_membrane_lipids(pdb_path: str | Path) -> bool:
    """Return True if ``pdb_path`` contains at least one residue in ``LIPID_RESNAMES``."""
    path = Path(pdb_path)
    if not path.is_file():
        return False
    for raw in path.read_text(errors="replace").splitlines():
        if raw.startswith(("ATOM  ", "HETATM")):
            if raw[17:21].strip().upper() in LIPID_RESNAMES:
                return True
    return False


def _fibonacci_sphere_directions(n_points: int) -> np.ndarray:
    """Return deterministic unit vectors roughly uniformly distributed on S^2."""
    idx = np.arange(n_points, dtype=float) + 0.5
    phi = np.arccos(1.0 - 2.0 * idx / float(n_points))
    theta = np.pi * (1.0 + np.sqrt(5.0)) * idx
    return np.column_stack([np.sin(phi) * np.cos(theta), np.sin(phi) * np.sin(theta), np.cos(phi)])


def compute_coion_shell_water_fraction(
    pdb_path: str | Path,
    coion_xyz: Sequence[float],
    center: Sequence[float],
    sphere_radius: float,
    *,
    lig_resname: str = "LIG",
    inner_radius: float = 2.0,
    outer_radius: float = 4.0,
    solute_exclusion_radius: float = 2.2,
    n_radial: int = 5,
    n_angular: int = 64,
) -> float:
    """Estimate aqueous volume fraction in the solvation shell around ``coion_xyz``.

    Samples spherical shell layers in ``[inner_radius, outer_radius]`` around ``coion_xyz``
    clipped to ``||p - center|| <= sphere_radius`` and computes the fraction of points
    strictly outside ``solute_exclusion_radius`` of all protein, lipid, and ligand heavy atoms.
    """
    path = Path(pdb_path)
    if not path.is_file():
        raise FileNotFoundError(f"PDB file not found: {path}")
    ion = np.asarray(coion_xyz, dtype=float)
    cen = np.asarray(center, dtype=float)
    atoms = _parse_pdb_records(path)
    excl_res = WATER_RESNAMES | {"CWT"}
    heavy_xyz = np.asarray(
        [
            a["xyz"]
            for a in atoms
            if a["is_heavy"]
            and a["resname"] not in excl_res
            and float(np.linalg.norm(a["xyz"] - ion)) > 0.25
        ],
        dtype=float,
    )
    if heavy_xyz.size == 0:
        return 1.0

    dirs = _fibonacci_sphere_directions(max(8, int(n_angular)))
    radii = np.linspace(float(inner_radius), float(outer_radius), max(2, int(n_radial)))
    pts_list = [ion[None, :] + r * dirs for r in radii]
    pts = np.vstack(pts_list)
    in_sphere = np.linalg.norm(pts - cen[None, :], axis=1) <= float(sphere_radius)
    pts = pts[in_sphere]
    if pts.size == 0:
        return 1.0

    tree = cKDTree(heavy_xyz)
    dists, _ = tree.query(pts, k=1)
    n_water = int(np.count_nonzero(dists > float(solute_exclusion_radius)))
    return float(n_water / len(pts))


def validate_coion_shell_water_fraction(
    fraction: float,
    min_fraction: float = 0.95,
    *,
    strict: bool = False,
) -> bool:
    """Validate that ``coion_shell_water_fraction >= min_fraction`` (warn or raise)."""
    ok = bool(np.isfinite(fraction) and float(fraction) >= float(min_fraction))
    if not ok:
        msg = (
            f"Co-ion solvation shell water fraction {fraction:.3f} is below "
            f"required threshold {min_fraction:.2f} (protein or lipid intruding into co-ion shell)."
        )
        if strict:
            raise ValueError(msg)
        logger.warning(msg)
    return ok


def select_coion_env_restraint_atoms(
    prot_solute_records: Sequence[Sequence[Any]],
    coion_xyz: Sequence[float],
    *,
    radius_A: float = 8.0,
    lig_resname: str = "LIG",
) -> list[int]:
    """Return 1-based serials of heavy mobile lipid headgroup / protein sidechain atoms within ``radius_A`` of ``coion_xyz``."""
    ion = np.asarray(coion_xyz, dtype=float)
    r_cut = float(radius_A)
    skip_res = WATER_RESNAMES | {"CWT", str(lig_resname).strip().upper(), "LID"} | _MONOATOMIC_ION_RESNAMES

    # Precompute lipid residue atom-name sets for Lipid21/HUGO/CHARMM headgroup discrimination
    lipid_res_atoms: dict[tuple[str, int], set[str]] = {}
    for rec in prot_solute_records:
        rname = str(rec[4]).strip().upper()
        if rname in LIPID_RESNAMES:
            key = (str(rec[5]).strip(), int(rec[6]))
            lipid_res_atoms.setdefault(key, set()).add(str(rec[2]).strip().upper())

    selected: list[int] = []
    for rec in prot_solute_records:
        if not is_heavy_atom_record(rec):
            continue
        rname = str(rec[4]).strip().upper()
        if rname in skip_res:
            continue
        aname = str(rec[2]).strip().upper()
        xyz = np.array([float(rec[8]), float(rec[9]), float(rec[10])], dtype=float)
        if float(np.linalg.norm(xyz - ion)) > r_cut:
            continue
        if rname in LIPID_RESNAMES:
            atom_dict = {
                "resname": rname,
                "name": aname,
                "element": str(rec[13]).strip().upper() if len(rec) > 13 else aname[:1],
                "is_heavy": True,
            }
            res_set = lipid_res_atoms.get((str(rec[5]).strip(), int(rec[6])))
            if is_lipid_hydrophobic_atom(atom_dict, res_set):
                continue
        else:
            if aname in _PROTEIN_BACKBONE_NAMES:
                continue
        selected.append(int(rec[1]))
    return selected


def parse_ff_lib_residues(lib_path: str | Path) -> dict[str, dict[str, Any]]:
    """Parse residue atom/charge/bond/charge_group definitions from a Q ``.lib`` file."""
    path = Path(lib_path)
    if not path.is_file():
        raise FileNotFoundError(f"Force-field library not found: {path}")

    residues: dict[str, dict[str, Any]] = {}
    cur_res: str | None = None
    cur_sec: str | None = None

    for raw in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw.split("!", 1)[0].strip()
        if not line or line.startswith("*"):
            continue
        if line.startswith("{") and "}" in line:
            cur_res = line[1 : line.index("}")].strip()
            cur_sec = None
            residues[cur_res] = {
                "atoms": [],
                "charge_by_name": {},
                "bonds": [],
                "charge_groups": [],
                "total_charge": 0.0,
            }
            continue
        if cur_res is None:
            continue
        if line.startswith("[") and "]" in line:
            cur_sec = line[1 : line.index("]")].strip().lower()
            continue

        entry = residues[cur_res]
        if cur_sec == "atoms":
            parts = line.split()
            if len(parts) >= 4:
                aname = parts[1]
                atype = parts[2]
                q = float(parts[3])
                entry["atoms"].append((aname, atype, q))
                entry["charge_by_name"][aname] = q
        elif cur_sec == "bonds":
            parts = line.split()
            if len(parts) >= 2:
                entry["bonds"].append((parts[0], parts[1]))
        elif cur_sec == "charge_groups":
            tokens = [tok.lstrip("*") for tok in line.split()]
            if tokens:
                entry["charge_groups"].append(tokens)

    for entry in residues.values():
        entry["total_charge"] = float(sum(q for _, _, q in entry["atoms"]))
        if not entry["charge_groups"] and entry["atoms"]:
            entry["charge_groups"] = [[a[0] for a in entry["atoms"]]]

    return residues


def parse_ff_prm_switch_atoms(prm_path: Path) -> bool:
    """Parse ``[options]`` ``switch_atoms`` setting from a Q force-field parameter file.

    Matches Q6 ``qprep`` ``get_prm_options`` default (``True`` when unset, ``False`` when ``off``).
    """
    in_options = False
    for raw in Path(prm_path).read_text(errors="replace").splitlines():
        line = raw.split("!", 1)[0].split("#", 1)[0].strip()
        if not line:
            continue
        if line.startswith("[") and line.endswith("]"):
            in_options = line.lower() == "[options]"
            continue
        if not in_options:
            continue
        toks = line.split()
        if toks and toks[0].lower() == "switch_atoms" and len(toks) >= 2:
            val = toks[1].lower()
            return val not in {"off", "false", "0", "f", ".false."}
    return True


def _group_records_by_residue(records: Sequence[Sequence[Any]]) -> list[tuple[tuple[str, int, str], list[list[Any]]]]:
    """Group `pdb_parse_in` records into contiguous residues `(chain, resseq, resname)`."""
    grouped: list[tuple[tuple[str, int, str], list[list[Any]]]] = []
    cur_key: tuple[str, int, str] | None = None
    cur_list: list[list[Any]] = []
    for rec in records:
        key = (str(rec[5]).strip(), int(rec[6]), str(rec[4]).strip())
        if cur_key is not None and key != cur_key:
            grouped.append((cur_key, cur_list))
            cur_list = []
        cur_key = key
        cur_list.append(list(rec))
    if cur_key is not None and cur_list:
        grouped.append((cur_key, cur_list))
    return grouped


def compute_interior_env_charge(
    prot_solute_records: Sequence[Sequence[Any]],
    lib_defs: Mapping[str, Mapping[str, Any]],
    center: Sequence[float],
    sphere_radius: float,
    *,
    use_switch_atom: bool = True,
) -> tuple[float, list[dict[str, Any]]]:
    """Compute interior non-ligand environment net charge matching Q6 ``qprep`` ``set_cgp`` rules.

    When ``use_switch_atom`` is ``True`` (``switch_atoms on`` or omitted), each charge group is
    included if its switching atom lies strictly inside ``sphere_radius``. When ``False``
    (``switch_atoms off``), it uses the charge-group geometric centroid matching ``qprep``.
    """
    cen = np.asarray(center, dtype=float)
    r2_max = float(sphere_radius) * float(sphere_radius)
    total_q = 0.0
    per_res: list[dict[str, Any]] = []

    for (chain, resseq, resname), recs in _group_records_by_residue(prot_solute_records):
        lib_entry = lib_defs.get(resname)
        if lib_entry is None:
            continue
        name_to_xyz = {
            str(r[2]).strip(): np.array([float(r[8]), float(r[9]), float(r[10])], dtype=float)
            for r in recs
        }
        q_map: Mapping[str, float] = lib_entry["charge_by_name"]
        res_q = 0.0
        for cg_names in lib_entry["charge_groups"]:
            probe_xyz: np.ndarray | None = None
            if use_switch_atom:
                probe_xyz = name_to_xyz.get(cg_names[0])
                if probe_xyz is None:
                    for cand_name in cg_names:
                        if cand_name in name_to_xyz:
                            probe_xyz = name_to_xyz[cand_name]
                            break
            else:
                grp_pts = [name_to_xyz[aname] for aname in cg_names if aname in name_to_xyz]
                if grp_pts:
                    probe_xyz = np.mean(np.asarray(grp_pts, dtype=float), axis=0)
            if probe_xyz is None:
                continue
            d2 = float(np.sum((probe_xyz - cen) ** 2))
            if d2 < r2_max:
                res_q += sum(float(q_map.get(aname, 0.0)) for aname in cg_names)
        total_q += res_q
        per_res.append(
            {
                "chain": chain,
                "resseq": int(resseq),
                "resname": resname,
                "interior_charge": float(res_q),
            }
        )
    return float(total_q), per_res


def _residue_cg_distance(recs: Sequence[Sequence[Any]], resname: str, center: np.ndarray) -> float:
    by_name = {
        str(r[2]).strip().upper(): np.array([float(r[8]), float(r[9]), float(r[10])], dtype=float)
        for r in recs
    }
    target_names = _RES_CG_ATOMS.get(resname, ())
    pts = [by_name[n] for n in target_names if n in by_name]
    if not pts:
        pts = [
            np.array([float(r[8]), float(r[9]), float(r[10])], dtype=float)
            for r in recs
            if is_heavy_atom_record(r) and str(r[2]).strip().upper() not in _PROTEIN_BACKBONE_NAMES
        ]
    if not pts:
        pts = [np.array([float(r[8]), float(r[9]), float(r[10])], dtype=float) for r in recs]
    cg_xyz = np.mean(np.asarray(pts, dtype=float), axis=0)
    return float(np.linalg.norm(cg_xyz - center))


def _place_acidic_proton_xyz(
    recs: Sequence[Sequence[Any]],
    new_lib_entry: Mapping[str, Any],
    h_name: str,
) -> np.ndarray:
    """Compute a clean geometric position for a proton added to a carboxylate oxygen."""
    name_to_xyz = {
        str(r[2]).strip(): np.array([float(r[8]), float(r[9]), float(r[10])], dtype=float)
        for r in recs
    }
    bonds: list[tuple[str, str]] = list(new_lib_entry.get("bonds", []))
    neighbors: dict[str, list[str]] = {}
    for a1, a2 in bonds:
        neighbors.setdefault(a1, []).append(a2)
        neighbors.setdefault(a2, []).append(a1)

    o_name = next((n for n in neighbors.get(h_name, ()) if n in name_to_xyz), None)
    if o_name is None:
        return np.array([float(recs[-1][8]), float(recs[-1][9]), float(recs[-1][10])], dtype=float) + np.array([0.97, 0.0, 0.0])
    o_xyz = name_to_xyz[o_name]
    c_name = next((n for n in neighbors.get(o_name, ()) if n != h_name and n in name_to_xyz), None)
    if c_name is None:
        return o_xyz + np.array([0.97, 0.0, 0.0])
    c_xyz = name_to_xyz[c_name]
    u = o_xyz - c_xyz
    norm_u = float(np.linalg.norm(u))
    u = u / norm_u if norm_u > 1e-8 else np.array([1.0, 0.0, 0.0])

    # Choose a perpendicular vector in the carboxylate plane (pointing away from the other oxygen)
    other_o = next(
        (n for n in neighbors.get(c_name, ()) if n != o_name and n in name_to_xyz and n.startswith("O")),
        None,
    )
    if other_o is not None:
        v_raw = -(name_to_xyz[other_o] - c_xyz)
    else:
        v_raw = np.array([0.0, 1.0, 0.0]) if abs(u[0]) > 0.9 else np.array([1.0, 0.0, 0.0])
    v_perp = v_raw - float(np.dot(v_raw, u)) * u
    norm_v = float(np.linalg.norm(v_perp))
    if norm_v < 1e-8:
        trial = np.array([0.0, 0.0, 1.0]) if abs(u[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
        v_perp = trial - float(np.dot(trial, u)) * u
        norm_v = float(np.linalg.norm(v_perp))
    v_perp = v_perp / norm_v

    # ~109.5 deg C-O-H angle -> deflection from u is 70.5 deg
    ang = np.deg2rad(70.5)
    return o_xyz + 0.97 * (np.cos(ang) * u + np.sin(ang) * v_perp)


def _remap_residue_records(
    recs: list[list[Any]],
    new_resname: str,
    new_lib_entry: Mapping[str, Any],
) -> list[list[Any]]:
    """Remap PDB records of one residue to ``new_resname``, stripping/adding protons to match ``new_lib_entry``."""
    target_atoms: list[tuple[str, str, float]] = list(new_lib_entry["atoms"])
    target_names = [a[0] for a in target_atoms]
    target_set = set(target_names)

    by_name: dict[str, list[Any]] = {}
    extras: list[list[Any]] = []
    template = list(recs[0])
    for rec in recs:
        aname = str(rec[2]).strip()
        if aname in target_set:
            rc = list(rec)
            rc[4] = new_resname
            by_name[aname] = rc
        elif aname in {"OXT"}:
            rc = list(rec)
            rc[4] = new_resname
            extras.append(rc)
        # Other old atoms not in target_set (e.g. removed acidic/basic protons) are stripped.

    out_recs: list[list[Any]] = []
    for aname in target_names:
        if aname in by_name:
            out_recs.append(by_name[aname])
        elif aname.lstrip("0123456789").upper().startswith("H"):
            h_xyz = _place_acidic_proton_xyz(recs, new_lib_entry, aname)
            h_rec = list(template)
            h_rec[0] = "ATOM  "
            h_rec[2] = aname
            h_rec[4] = new_resname
            h_rec[8], h_rec[9], h_rec[10] = float(h_xyz[0]), float(h_xyz[1]), float(h_xyz[2])
            if len(h_rec) > 13:
                h_rec[13] = " H"
            out_recs.append(h_rec)
    out_recs.extend(extras)
    return out_recs


def neutralize_sphere_boundary_titrate(
    prot_solute_records: Sequence[Sequence[Any]],
    lig_heavy_coords: np.ndarray,
    lib_defs: Mapping[str, Mapping[str, Any]],
    center: Sequence[float],
    sphere_radius: float,
    *,
    protect_radius_A: float = 16.0,
    min_lig_dist_A: float = 12.0,
    boundary_margin_A: float = 1.5,
    protected_resseqs: set[int] | None = None,
    use_switch_atom: bool = True,
    fixed_titration_residues: Sequence[tuple[str, int, str] | tuple[str, int] | Mapping[str, Any]] | None = None,
) -> tuple[list[list[Any]], dict[str, Any]]:
    """Neutralize interior sphere environment via outermost boundary residue titration.

    Ranks ionizable protein residues (``ASP``/``GLU`` when ``Q_env < 0``,
    ``LYS``/``ARG``/``HIP`` when ``Q_env > 0``) strictly satisfying:
      - ``protect_radius_A <= r_CG < sphere_radius - boundary_margin_A``
      - minimum distance to any ligand heavy atom ``>= min_lig_dist_A``
      - not in ``protected_resseqs``
      - charged group contributes to the interior sphere charge
    Remaps outermost residues step-by-step until ``Q_env == 0`` (raises ``ValueError``
    if insufficient eligible residues exist).
    """
    cen = np.asarray(center, dtype=float)
    r_max_cg = float(sphere_radius) - float(boundary_margin_A)
    r_min_cg = float(protect_radius_A)
    prot_set = set(protected_resseqs) if protected_resseqs else set()

    initial_q, per_res = compute_interior_env_charge(
        prot_solute_records, lib_defs, cen, sphere_radius, use_switch_atom=use_switch_atom
    )
    q_int = int(round(initial_q))
    if (abs(initial_q) < 0.5 or q_int == 0) and fixed_titration_residues is None:
        return [list(r) for r in prot_solute_records], {
            "mode": "boundary_titrate",
            "protect_radius_A": float(protect_radius_A),
            "min_lig_dist_A": float(min_lig_dist_A),
            "initial_env_net_charge": float(initial_q),
            "final_env_net_charge": float(initial_q),
            "neutralized_residues": [],
            "neutralizing_ions": [],
        }

    remap_all = {**_TITRATE_NEG_TO_NEUTRAL, **_TITRATE_POS_TO_NEUTRAL}
    groups = _group_records_by_residue(prot_solute_records)
    lig_arr = np.asarray(lig_heavy_coords, dtype=float)
    lig_tree = cKDTree(lig_arr) if lig_arr.size > 0 else None

    if fixed_titration_residues is not None:
        fixed_keys: set[tuple[str, int]] = set()
        for item in fixed_titration_residues:
            if isinstance(item, Mapping):
                fixed_keys.add((str(item.get("chain", "")).strip(), int(item["resseq"])))
            else:
                fixed_keys.add((str(item[0]).strip(), int(item[1])))
        chosen = []
        for grp_idx, ((chain, resseq, resname), recs) in enumerate(groups):
            if (str(chain).strip(), int(resseq)) not in fixed_keys:
                continue
            new_resname = remap_all.get(resname)
            if new_resname is None or new_resname not in lib_defs:
                continue
            r_cg = _residue_cg_distance(recs, resname, cen)
            heavy_pts = np.asarray(
                [[float(r[8]), float(r[9]), float(r[10])] for r in recs if is_heavy_atom_record(r)],
                dtype=float,
            )
            d_lig = float(np.min(lig_tree.query(heavy_pts, k=1)[0])) if (lig_tree is not None and heavy_pts.size > 0) else float("inf")
            chosen.append((r_cg, resseq, grp_idx, resname, new_resname, d_lig))
        chosen_by_idx = {item[2]: item for item in chosen}
    else:
        remap_table = _TITRATE_NEG_TO_NEUTRAL if q_int < 0 else _TITRATE_POS_TO_NEUTRAL
        n_needed = abs(q_int)

        candidates: list[tuple[float, int, int, str, str, float]] = []
        for grp_idx, ((chain, resseq, resname), recs) in enumerate(groups):
            if resname not in remap_table:
                continue
            new_resname = remap_table[resname]
            if new_resname not in lib_defs:
                continue
            if resseq in prot_set:
                continue
            # Must actually contribute non-zero interior charge inside sphere_radius
            if abs(float(per_res[grp_idx]["interior_charge"])) < 0.5:
                continue
            r_cg = _residue_cg_distance(recs, resname, cen)
            if not (r_min_cg <= r_cg < r_max_cg):
                continue
            heavy_pts = np.asarray(
                [
                    [float(r[8]), float(r[9]), float(r[10])]
                    for r in recs
                    if is_heavy_atom_record(r)
                ],
                dtype=float,
            )
            if lig_tree is not None and heavy_pts.size > 0:
                d_lig = float(np.min(lig_tree.query(heavy_pts, k=1)[0]))
            else:
                d_lig = float("inf")
            if d_lig < float(min_lig_dist_A):
                continue
            candidates.append((r_cg, resseq, grp_idx, resname, new_resname, d_lig))

        # Outermost first (largest r_CG), deterministic tie-break on resseq
        candidates.sort(key=lambda item: (-item[0], item[1], item[2]))
        if len(candidates) < n_needed:
            raise ValueError(
                f"Insufficient outer ionizable residues for boundary_titrate: need {n_needed} "
                f"({'ASP/GLU' if q_int < 0 else 'LYS/ARG/HIP'}) in [{r_min_cg:.1f}, {r_max_cg:.1f}) A "
                f"with ligand distance >= {min_lig_dist_A:.1f} A, found {len(candidates)} "
                f"(initial env_net_charge={initial_q:+.2f})."
            )

        chosen = candidates[:n_needed]
        chosen_by_idx = {item[2]: item for item in chosen}

    new_records: list[list[Any]] = []
    neutralized_log: list[dict[str, Any]] = []
    for grp_idx, ((chain, resseq, resname), recs) in enumerate(groups):
        if grp_idx in chosen_by_idx:
            r_cg, _, _, old_rn, new_rn, d_lig = chosen_by_idx[grp_idx]
            remapped = _remap_residue_records(recs, new_rn, lib_defs[new_rn])
            new_records.extend(remapped)
            neutralized_log.append(
                {
                    "chain": chain,
                    "resseq": int(resseq),
                    "old_resname": old_rn,
                    "new_resname": new_rn,
                    "r_CG_A": float(r_cg),
                    "min_lig_dist_A": float(d_lig) if np.isfinite(d_lig) else None,
                }
            )
        else:
            new_records.extend(recs)

    final_q, _ = compute_interior_env_charge(
        new_records, lib_defs, cen, sphere_radius, use_switch_atom=use_switch_atom
    )
    neutralized_log.sort(key=lambda entry: (-float(entry["r_CG_A"]), int(entry["resseq"])))
    return new_records, {
        "mode": "boundary_titrate",
        "protect_radius_A": float(protect_radius_A),
        "min_lig_dist_A": float(min_lig_dist_A),
        "initial_env_net_charge": float(initial_q),
        "final_env_net_charge": float(final_q),
        "neutralized_residues": neutralized_log,
        "neutralizing_ions": [],
    }


def _resolve_counterion_lib_entry(
    lib_defs: Mapping[str, Mapping[str, Any]],
    positive: bool,
) -> tuple[str, str]:
    candidates = ("SOD", "NA", "Na+") if positive else ("CHL", "CL", "Cl-")
    for resname in candidates:
        if resname in lib_defs and lib_defs[resname]["atoms"]:
            atom_name = lib_defs[resname]["atoms"][0][0]
            return resname, atom_name
    raise ValueError(
        f"Could not find {'cation' if positive else 'anion'} entry ({candidates}) in force-field library"
    )


def place_sphere_counterions(
    prot_solute_records: Sequence[Sequence[Any]],
    lig_coords: np.ndarray,
    lib_defs: Mapping[str, Mapping[str, Any]],
    center: Sequence[float],
    sphere_radius: float,
    *,
    water_records: Sequence[Sequence[Any]] | None = None,
    coion_xyz: Sequence[float] | None = None,
    exclude_water_serials: set[int] | None = None,
    min_clearance_A: float = 6.0,
    restraint_k: float = 2.0,
    use_switch_atom: bool = True,
) -> dict[str, Any]:
    """Place restrained neutralizing ``Na+`` / ``Cl-`` counterions in the outer aqueous cap (``0.78-0.88 R``).

    Prefers replacing bulk waters in ``water_records`` inside ``[0.78 R, 0.88 R]`` satisfying
    ``>= 6.0 A`` clearance from solute, lipid, ligand, and co-ion; falls back to Fibonacci shell
    sampling in ``[0.78 R, 0.88 R]`` when no explicit waters exist in that shell.
    """
    cen = np.asarray(center, dtype=float)
    initial_q, _ = compute_interior_env_charge(
        prot_solute_records, lib_defs, cen, sphere_radius, use_switch_atom=use_switch_atom
    )
    q_int = int(round(initial_q))
    if abs(initial_q) < 0.5 or q_int == 0:
        return {
            "ions": [],
            "replaced_water_serials": set(),
            "report": {
                "mode": "counterions",
                "initial_env_net_charge": float(initial_q),
                "final_env_net_charge": float(initial_q),
                "neutralized_residues": [],
                "neutralizing_ions": [],
            },
        }

    positive = q_int < 0
    n_needed = abs(q_int)
    ion_resname, ion_atom_name = _resolve_counterion_lib_entry(lib_defs, positive=positive)

    solute_heavy = np.asarray(
        [
            [float(r[8]), float(r[9]), float(r[10])]
            for r in prot_solute_records
            if is_heavy_atom_record(r) and str(r[4]).strip().upper() not in WATER_RESNAMES
        ],
        dtype=float,
    )
    lig_arr = np.asarray(lig_coords, dtype=float)
    obstacles_list = [arr for arr in (solute_heavy, lig_arr) if arr.size > 0]
    if coion_xyz is not None:
        obstacles_list.append(np.asarray(coion_xyz, dtype=float).reshape(1, 3))
    obstacles = np.vstack(obstacles_list) if obstacles_list else np.empty((0, 3), dtype=float)

    r_lo = 0.78 * float(sphere_radius)
    r_hi = 0.88 * float(sphere_radius)
    excl_wat = set(exclude_water_serials) if exclude_water_serials else set()

    # Build candidate water oxygens (with full residue serials to strip if replaced)
    water_candidates: list[tuple[np.ndarray, set[int], int]] = []
    if water_records:
        cur_wat: list[Sequence[Any]] = []
        cur_key: tuple[str, int] | None = None
        for r in water_records:
            key = (str(r[5]).strip(), int(r[6]))
            aname = str(r[2]).strip().upper()
            if cur_wat and (key != cur_key or aname in WATER_O_NAMES):
                o_rec = next((x for x in cur_wat if str(x[2]).strip().upper() in WATER_O_NAMES), None)
                if o_rec is not None and not any(int(x[1]) in excl_wat for x in cur_wat):
                    o_xyz = np.array([float(o_rec[8]), float(o_rec[9]), float(o_rec[10])], dtype=float)
                    r_val = float(np.linalg.norm(o_xyz - cen))
                    if r_lo <= r_val <= r_hi:
                        water_candidates.append((o_xyz, {int(x[1]) for x in cur_wat}, int(o_rec[6])))
                cur_wat = []
            cur_wat.append(r)
            cur_key = key
        if cur_wat:
            o_rec = next((x for x in cur_wat if str(x[2]).strip().upper() in WATER_O_NAMES), None)
            if o_rec is not None and not any(int(x[1]) in excl_wat for x in cur_wat):
                o_xyz = np.array([float(o_rec[8]), float(o_rec[9]), float(o_rec[10])], dtype=float)
                r_val = float(np.linalg.norm(o_xyz - cen))
                if r_lo <= r_val <= r_hi:
                    water_candidates.append((o_xyz, {int(x[1]) for x in cur_wat}, int(o_rec[6])))

    # Fallback Fibonacci shell positions in [0.78 R, 0.88 R] when explicit waters are absent/exhausted
    dirs = _fibonacci_sphere_directions(128)
    shell_candidates: list[np.ndarray] = []
    for frac in (0.83, 0.80, 0.86):
        pts = cen[None, :] + (frac * float(sphere_radius)) * dirs
        shell_candidates.extend(pts)

    placed_ions: list[dict[str, Any]] = []
    replaced_serials: set[int] = set()
    placed_coords: list[np.ndarray] = []

    for _ in range(n_needed):
        cur_obs = (
            np.vstack([obstacles, np.asarray(placed_coords, dtype=float)])
            if placed_coords and obstacles.size > 0
            else (np.asarray(placed_coords, dtype=float) if placed_coords else obstacles)
        )
        obs_tree = cKDTree(cur_obs) if cur_obs.size > 0 else None

        best_xyz: np.ndarray | None = None
        best_clear = -1.0
        best_wat_serials: set[int] = set()
        best_wat_resid: int | None = None

        for cand_xyz, w_serials, w_resid in water_candidates:
            if w_serials & replaced_serials:
                continue
            d_min = float(obs_tree.query(cand_xyz, k=1)[0]) if obs_tree is not None else float("inf")
            if d_min >= float(min_clearance_A) and d_min > best_clear:
                best_clear = d_min
                best_xyz = cand_xyz
                best_wat_serials = w_serials
                best_wat_resid = w_resid

        if best_xyz is None:
            for cand_xyz in shell_candidates:
                d_min = float(obs_tree.query(cand_xyz, k=1)[0]) if obs_tree is not None else float("inf")
                if d_min >= float(min_clearance_A) and d_min > best_clear:
                    best_clear = d_min
                    best_xyz = cand_xyz
                    best_wat_serials = set()
                    best_wat_resid = None

        if best_xyz is None:
            raise ValueError(
                f"Could not place neutralizing {ion_resname} counterion in outer shell "
                f"[{r_lo:.1f}, {r_hi:.1f}] A with >= {min_clearance_A:.1f} A clearance from solute/lipid/co-ion."
            )

        placed_coords.append(best_xyz)
        replaced_serials.update(best_wat_serials)
        placed_ions.append(
            {
                "resname": ion_resname,
                "atom_name": ion_atom_name,
                "xyz": [float(v) for v in best_xyz],
                "r_A": float(np.linalg.norm(best_xyz - cen)),
                "min_clearance_A": float(best_clear) if np.isfinite(best_clear) else None,
                "replaced_water_resid": best_wat_resid,
                "restraint_k": float(restraint_k),
            }
        )

    final_q = float(initial_q + n_needed * (1.0 if positive else -1.0))
    return {
        "ions": placed_ions,
        "replaced_water_serials": replaced_serials,
        "report": {
            "mode": "counterions",
            "initial_env_net_charge": float(initial_q),
            "final_env_net_charge": final_q,
            "neutralized_residues": [],
            "neutralizing_ions": placed_ions,
        },
    }


_NEUTRALIZE_REEXPORTS = {
    "DEFAULT_PROTECT_RADIUS_A",
    "NeutralizationResult",
    "NeutralizeMode",
    "VALID_NEUTRALIZE_MODES",
    "compute_interior_env_charge",
    "compute_shared_sphere_center",
    "neutralize_sphere",
}


def __getattr__(name: str) -> Any:
    if name in _NEUTRALIZE_REEXPORTS:
        from . import neutralize as _neutralize

        return getattr(_neutralize, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
