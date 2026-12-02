"""Charge-changing ABFE corrections: co-alchemical ion (coion) and 3D APBS Poisson-Boltzmann (pb)."""

from __future__ import annotations

import math
import os
import re
import subprocess
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial import cKDTree

from ..forcefields import WaterModel, default_forcefield, get_forcefield, get_water_model
from ..logger import logger

APBS_BIN = "/projects/ilfgrid/apps/pymol/bin/apbs"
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
LIPID_RESNAMES = frozenset({"POP", "POPC", "POPE", "DOPC", "DPPC", "DMPC", "POPS"})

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
            is_h = element.upper() == "H" or (
                len(name) > 0 and name[0].upper() == "H" and not name.upper().startswith(("HG", "HF", "HS"))
            )
            atoms.append(
                {
                    "serial": serial,
                    "name": name,
                    "resname": resname,
                    "chain": chain,
                    "resseq": resseq,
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
    boundary_margin: float = 4.0,
) -> dict[str, Any]:
    """Select an optimal bulk water molecule to serve as a co-alchemical counter-ion.

    Finds a bulk water oxygen (`HOH/WAT/TIP/SPC`) inside `sphere_radius - boundary_margin`,
    at least `min_lig_dist` A from ligand heavy atoms (or `center` if no ligand atoms exist
    in `pdb_path`) and at least `min_solute_dist` A from all protein/lipid (`POP/POPC`)
    heavy atoms, maximizing overall clearance.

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

    max_r = float(sphere_radius) - float(boundary_margin)
    if max_r <= 0.0:
        raise ValueError(
            f"sphere_radius ({sphere_radius}) must exceed boundary_margin ({boundary_margin})"
        )

    o_records: list[tuple[dict[str, Any], list[dict[str, Any]]]] = []
    for w_atoms in waters:
        o_atom = next((a for a in w_atoms if a["name"] in WATER_O_NAMES), None)
        if o_atom is not None:
            o_records.append((o_atom, w_atoms))

    if not o_records:
        raise ValueError(f"No water oxygen atoms found in {path}")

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

    lipid_heavy = np.array(
        [a["xyz"] for a in atoms if a["resname"] in LIPID_RESNAMES and a["is_heavy"]],
        dtype=float,
    )
    if lipid_heavy.size > 0:
        lipid_tree = cKDTree(lipid_heavy)
        lipid_dists, _ = lipid_tree.query(o_coords, k=1)
    else:
        lipid_dists = np.full(len(o_coords), float(sphere_radius), dtype=float)

    best_idx = -1
    best_score = -float("inf")
    relaxed = False
    for idx in range(len(o_records)):
        r_val = float(r_ions[idx])
        d_lig = float(lig_dists[idx])
        d_sol = float(solute_dists[idx])
        if r_val > max_r or d_lig < min_lig_dist or d_sol < min_solute_dist:
            continue
        boundary_clear = float(sphere_radius) - r_val
        score = min(d_lig - min_lig_dist, d_sol - min_solute_dist, max_r - r_val) + 0.1 * min(
            d_lig, d_sol, boundary_clear
        )
        if score > best_score:
            best_score = score
            best_idx = idx

    if best_idx < 0:
        # Fallback: minimize total threshold violation while keeping water inside
        # sphere_radius - 2.0 A and away from ligand.
        hard_max_r = float(sphere_radius) - min(2.0, float(boundary_margin))
        best_penalty = float("inf")
        best_tiebreak = -float("inf")
        for idx in range(len(o_records)):
            r_val = float(r_ions[idx])
            if r_val > hard_max_r:
                continue
            d_lig = float(lig_dists[idx])
            d_sol = float(solute_dists[idx])
            penalty = (
                max(0.0, min_lig_dist - d_lig) * 2.0
                + max(0.0, min_solute_dist - d_sol) * 2.0
                + max(0.0, r_val - max_r)
            )
            tiebreak = min(d_lig, d_sol, float(sphere_radius) - r_val)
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

    result: dict[str, Any] = {
        "resid": int(o_atom["resseq"]),
        "chain": o_atom["chain"],
        "atom_indices": [int(a["serial"]) for a in ordered],
        "xyz": o_atom["xyz"].tolist(),
        "r_ion": r_val,
        "clearances": {
            "min_lig_dist_A": d_lig,
            "min_solute_dist_A": d_sol,
            "min_lipid_dist_A": d_lip,
            "dist_to_boundary_A": b_clear,
            "margin_beyond_thresholds_A": float(min(d_lig - min_lig_dist, d_sol - min_solute_dist, max_r - r_val)),
            "relaxed_thresholds": relaxed,
        },
    }
    if len(h_atoms) >= 2:
        result["h1_xyz"] = h_atoms[0]["xyz"].tolist()
        result["h2_xyz"] = h_atoms[1]["xyz"].tolist()
    return result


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


def validate_membrane_slab(slab: Sequence[float] | None) -> tuple[float, float] | None:
    """Validate an explicit ``(z_min, z_max)`` membrane slab override."""
    if slab is None:
        return None
    if len(slab) != 2:
        raise ValueError(f"membrane_slab must have 2 elements (z_min, z_max), got {slab!r}")
    z_min, z_max = float(slab[0]), float(slab[1])
    if not (math.isfinite(z_min) and math.isfinite(z_max)) or z_max <= z_min:
        raise ValueError(f"membrane_slab must satisfy finite z_min < z_max, got {(z_min, z_max)!r}")
    return (z_min, z_max)


def split_receptor_heavy_coords(pdb_path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(protein_heavy_xyz, lipid_heavy_xyz)`` arrays for heavy atoms in a receptor PDB."""
    path = Path(pdb_path)
    if not path.exists():
        raise FileNotFoundError(f"PDB file not found: {path}")
    atoms = _parse_pdb_records(path)
    prot_xyz = [
        a["xyz"]
        for a in atoms
        if a["is_heavy"] and a["resname"] not in WATER_RESNAMES and a["resname"] not in LIPID_RESNAMES
    ]
    lipid_xyz = [a["xyz"] for a in atoms if a["is_heavy"] and a["resname"] in LIPID_RESNAMES]
    prot_arr = np.asarray(prot_xyz, dtype=float) if prot_xyz else np.empty((0, 3), dtype=float)
    lipid_arr = np.asarray(lipid_xyz, dtype=float) if lipid_xyz else np.empty((0, 3), dtype=float)
    return prot_arr, lipid_arr


def detect_membrane_slab(pdb_path: str | Path) -> tuple[float, float] | None:
    """Auto-detect low-dielectric lipid hydrocarbon-core ``(z_min, z_max)`` slab bounds.

    Excludes protruding polar headgroups (via phosphorus leaflet medians inset by 4.0 A, or
    10th–90th percentile of lipid carbons when leaflet phosphorus atoms are absent) so polar
    choline/phosphate groups remain solvent-exposed rather than inflating slab thickness.
    Returns ``None`` for soluble proteins with no lipid residues.
    """
    path = Path(pdb_path)
    if not path.exists():
        raise FileNotFoundError(f"PDB file not found: {path}")
    atoms = _parse_pdb_records(path)
    lipid_heavy = [a for a in atoms if a["resname"] in LIPID_RESNAMES and a["is_heavy"]]
    if not lipid_heavy:
        return None

    z_all = [float(a["xyz"][2]) for a in lipid_heavy]
    z_p = [float(a["xyz"][2]) for a in lipid_heavy if str(a["name"]).upper().startswith("P")]
    z_c = [float(a["xyz"][2]) for a in lipid_heavy if str(a["name"]).upper().startswith("C")]

    if len(z_p) >= 4 and len(z_c) >= 20:
        z_mid = float(np.median(z_c))
        lower_p = [z for z in z_p if z < z_mid]
        upper_p = [z for z in z_p if z >= z_mid]
        if len(lower_p) >= 2 and len(upper_p) >= 2:
            z_min = float(np.median(lower_p)) + 4.0
            z_max = float(np.median(upper_p)) - 4.0
            if (z_max - z_min) >= 15.0:
                return (z_min, z_max)

    if len(z_c) >= 20:
        z_min = float(np.percentile(z_c, 10.0))
        z_max = float(np.percentile(z_c, 90.0))
        if z_max > z_min:
            return (z_min, z_max)

    return (min(z_all), max(z_all))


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
    lipid_cutoff: float = 2.5,
) -> np.ndarray:
    # Broadcasted distances on (nx, ny, nz)
    dx = gx[:, None, None] - center[0]
    dy = gy[None, :, None] - center[1]
    dz = gz[None, None, :] - center[2]
    r2 = dx * dx + dy * dy + dz * dz
    inside_sphere = r2 <= (sphere_radius * sphere_radius)

    eps = np.full((gx.size, gy.size, gz.size), eps_out_default, dtype=float)
    if membrane_slab is not None:
        z_min, z_max = membrane_slab
        in_mem = (gz >= z_min) & (gz <= z_max)
        eps[:, :, in_mem] = eps_membrane

    if interior_solvent_eps is not None:
        # Screened-interior SBC model: explicit water inside r <= R screens
        # off-center charges (such as a co-ion in the water cap) with eps_water.
        # NEVER apply the planar z-slab inside r <= R (it would turn the aqueous cap
        # into eps_membrane oil); assign eps_membrane strictly by spatial proximity
        # to actual lipid heavy atoms inside r <= R.
        eps[inside_sphere] = interior_solvent_eps
        if lipid_tree is not None or prot_tree is not None or cavity_tree is not None:
            X, Y, Z = np.meshgrid(gx, gy, gz, indexing="ij")
            if lipid_tree is not None:
                pts_in_lip = np.column_stack([X[inside_sphere], Y[inside_sphere], Z[inside_sphere]])
                if pts_in_lip.size > 0:
                    dists, _ = lipid_tree.query(pts_in_lip, k=1, distance_upper_bound=lipid_cutoff)
                    hit = np.isfinite(dists)
                    if np.any(hit):
                        flat_eps = eps[inside_sphere]
                        flat_eps[hit] = eps_membrane
                        eps[inside_sphere] = flat_eps
            if prot_tree is not None:
                pts_all = np.column_stack([X.ravel(), Y.ravel(), Z.ravel()])
                dists, _ = prot_tree.query(pts_all, k=1, distance_upper_bound=prot_cutoff)
                hit = np.isfinite(dists).reshape(eps.shape)
                eps[hit] = eps_protein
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
        outside_mask = ~inside_sphere
        pts = np.column_stack([X[outside_mask], Y[outside_mask], Z[outside_mask]])
        if pts.size > 0:
            dists, _ = prot_tree.query(pts, k=1, distance_upper_bound=prot_cutoff)
            hit = np.isfinite(dists)
            if np.any(hit):
                flat_eps = eps[outside_mask]
                flat_eps[hit] = eps_protein
                eps[outside_mask] = flat_eps

    eps[inside_sphere] = eps_in
    return eps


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


def compute_pb_outer_sphere_correction(
    pqr_atoms: Sequence[Sequence[float]] | str | Path,
    center: Sequence[float],
    sphere_radius: float,
    eps_in: float = 1.0,
    eps_water: float = BORN_DIELECTRIC_DEFAULT,
    eps_membrane: float = 2.0,
    eps_protein: float = 2.0,
    membrane_slab: tuple[float, float] | None = None,
    exterior_protein_coords: np.ndarray | None = None,
    exterior_protein_radius: float = 3.2,
    coion_atom_index: int | None = None,
    coion_charge: float | None = None,
    env_net_charge: float = 0.0,
    subtract_isotropic_born: bool = False,
    grid_dim: int = 97,
    box_scale: float = 5.0,
    temperature: float = 298.15,
    apbs_bin: str | Path = APBS_BIN,
    work_dir: str | Path | None = None,
    lipid_coords: np.ndarray | None = None,
    lipid_radius: float = 2.5,
) -> dict[str, Any]:
    """Compute 3D APBS 1.5 Poisson-Boltzmann outer-sphere dielectric correction.

    Builds OpenDX dielectric maps (`dielx/diely/dielz`) comparing:
      - Finite SBC sphere (`eps = eps_in` inside `r <= R`, `eps = 1.0` outside `R`)
      - Infinite continuum (`eps = eps_in` inside `r <= R`, `eps = eps_water` outside `R`,
        with optional planar membrane slab `eps_membrane` for `z in [z_min, z_max]` and
        exterior protein cavity `eps_protein` around `exterior_protein_coords`).

    Supports BOTH:
      - Direct decoupling (`coion_atom_index=None`): `dG_PB_outer = dG_elec(inf) - dG_elec(finite)`.
      - Co-ion residual dipole correction (`coion_atom_index` set): compares State 1 (ligand
        charged, co-ion neutral) vs State 2 (ligand neutral, co-ion charged), returning
        `dG_PB_state1`, `dG_PB_state2`, and `dG_PB_outer = dG_PB_state1 - dG_PB_state2`.

    In either mode, the corrected decoupling free energy (State 1 -> State 2) is:
        ``dG_decouple_corrected = dG_decouple_finite - dG_PB_outer``.
    """
    apbs_path = Path(apbs_bin)
    if not apbs_path.exists():
        raise FileNotFoundError(f"APBS binary not found: {apbs_path}")
    if sphere_radius <= 0.0:
        raise ValueError(f"sphere_radius must be positive, got {sphere_radius}")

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

    # For co-ion residual mode, the off-center ion in the water cap is screened by
    # explicit interior water (eps_water) inside r <= R; keep charged-atom cavities at eps_in.
    interior_solvent_eps = float(eps_water) if coion_atom_index is not None else None
    cavity_tree = cKDTree(records[:, :3]) if coion_atom_index is not None else None
    lipid_tree = None
    if coion_atom_index is not None and lipid_coords is not None and len(lipid_coords) > 0:
        lipid_arr = np.asarray(lipid_coords, dtype=float)
        if membrane_slab is not None:
            z_min, z_max = membrane_slab
            lipid_arr = lipid_arr[(lipid_arr[:, 2] >= z_min) & (lipid_arr[:, 2] <= z_max)]
        if len(lipid_arr) > 0:
            lipid_tree = cKDTree(lipid_arr)

    def _run_in_dir(d: Path) -> dict[str, Any]:
        # Build finite and infinite dielectric maps once and reuse across state1/state2
        dx_fin_paths = (d / "dielx_fin.dx", d / "diely_fin.dx", d / "dielz_fin.dx")
        dx_inf_paths = (d / "dielx_inf.dx", d / "diely_inf.dx", d / "dielz_inf.dx")
        last_inf_map: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None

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
                None if interior_solvent_eps is None else membrane_slab,
                None if interior_solvent_eps is None else prot_tree,
                0.0 if interior_solvent_eps is None else exterior_protein_radius,
                interior_solvent_eps=interior_solvent_eps,
                cavity_tree=cavity_tree,
                lipid_tree=lipid_tree,
                lipid_cutoff=lipid_radius,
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
                lipid_tree=lipid_tree,
                lipid_cutoff=lipid_radius,
            )
            last_inf_map = (gx_s, gy_s, gz_s, arr_inf)
            _write_opendx(fin_p, arr_fin, ox + sx, oy + sy, oz + sz, h)
            _write_opendx(inf_p, arr_inf, ox + sx, oy + sy, oz + sz, h)

        coion_shell_water_fraction: float | None = None
        if coion_atom_index is not None and last_inf_map is not None:
            gxs, gys, gzs, inf_arr = last_inf_map
            cx, cy, cz = records[coion_atom_index, :3]
            d2 = (
                (gxs[:, None, None] - cx) ** 2
                + (gys[None, :, None] - cy) ** 2
                + (gzs[None, None, :] - cz) ** 2
            )
            shell = (d2 > 4.0) & (d2 <= 16.0)
            if np.any(shell):
                shell_vals = inf_arr[shell]
                coion_shell_water_fraction = float(np.mean(np.isclose(shell_vals, eps_water, rtol=1e-2)))
                if coion_shell_water_fraction < 0.5:
                    logger.warning(
                        f"Co-ion water shell is only {coion_shell_water_fraction * 100.0:.1f}% aqueous "
                        f"(eps={eps_water:.1f}); check co-ion clearance from lipid/protein cavities."
                    )

        # Optional sphere environment net charge (e.g., Q_prot = -1 for holo-neutralized GPCR
        # binding pocket with Asp3.32) placed at sphere center in both State 1 and State 2 so
        # APBS evaluates the true net sphere monopole/dipole in each end-state.
        has_env_q = abs(float(env_net_charge)) > 1e-6
        env_row = np.array([[center_arr[0], center_arr[1], center_arr[2], float(env_net_charge), 2.0]], dtype=float)

        if coion_atom_index is None:
            rec_s1 = np.vstack([records, env_row]) if has_env_q else records.copy()
            q_s1 = float(rec_s1[:, 3].sum())
            q_s2 = float(env_net_charge) if has_env_q else 0.0

            if bool(np.any(np.abs(rec_s1[:, 3]) > 1e-6)) or not has_env_q:
                pqr_s1 = d / "state1.pqr"
                _write_pqr(pqr_s1, rec_s1)
                e_fin_1, e_inf_1 = _run_apbs_pair(
                    apbs_path, d, pqr_s1, grid_dim, glen, center_arr, eps_in, eps_water, dx_fin_paths, dx_inf_paths, temperature
                )
                dg_pb_s1 = float(e_inf_1 - e_fin_1)
            else:
                e_fin_1, e_inf_1, dg_pb_s1 = 0.0, 0.0, 0.0

            if has_env_q:
                rec_s2 = rec_s1.copy()
                rec_s2[:-1, 3] = 0.0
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

            rec_s1 = np.vstack([rec_s1_base, env_row]) if has_env_q else rec_s1_base
            rec_s2 = np.vstack([rec_s2_base, env_row]) if has_env_q else rec_s2_base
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
        # When Q6 runs with perstate_born_correction on, isotropic sphere Born is already
        # included in the MD energies; subtract it so APBS contributes only the anisotropic
        # membrane/protein/off-center outer-sphere residual without double-counting.
        dg_pb_outer = float(dg_pb_raw - born_iso_diff) if subtract_isotropic_born else dg_pb_raw
        ana_born = analytical_born_sphere(q_net, sphere_radius, eps_in=eps_in, eps_out=eps_water)
        return {
            "mode": mode,
            "dg_pb_outer_kcal": dg_pb_outer,
            "dg_pb_outer_raw_kcal": dg_pb_raw,
            "dg_born_iso_subtracted_kcal": born_iso_diff if subtract_isotropic_born else 0.0,
            "dg_decouple_correction_kcal": float(-dg_pb_outer),
            "dg_pb_state1_kcal": dg_pb_s1,
            "dg_pb_state2_kcal": dg_pb_s2,
            "dg_elec_finite_kcal": e_fin_1,
            "dg_elec_inf_kcal": e_inf_1,
            "analytical_born_kcal": ana_born,
            "net_charge": q_net,
            "env_net_charge": float(env_net_charge),
            "q_total_state1": q_s1,
            "q_total_state2": q_s2,
            "sphere_radius_A": float(sphere_radius),
            "eps_water": float(eps_water),
            "grid_dim": int(grid_dim),
            "grid_spacing_A": float(h),
            "membrane_slab_A": list(membrane_slab) if membrane_slab is not None else None,
            "coion_shell_water_fraction": coion_shell_water_fraction,
        }

    if work_dir is not None:
        wd = Path(work_dir)
        wd.mkdir(parents=True, exist_ok=True)
        return _run_in_dir(wd)
    with tempfile.TemporaryDirectory(prefix="qabfe_apbs_") as tmp:
        return _run_in_dir(Path(tmp))
