"""Spherical boundary neutralization and shared ligand-ensemble centering for QABFE."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np
from rdkit import Chem
from scipy.spatial import cKDTree

from ..IO import parse_lib, parse_prm_options
from ..forcefields.registry import default_forcefield, get_forcefield
from ..logger import logger
from ..pdb_utils import pdb_parse_in, pdb_parse_out
from .charge_correction import LIPID_RESNAMES, WATER_O_NAMES, WATER_RESNAMES, detect_membrane_slab, is_heavy_atom_record

NeutralizeMode = Literal["off", "boundary_titrate", "counterions"]
VALID_NEUTRALIZE_MODES: frozenset[str] = frozenset({"off", "boundary_titrate", "counterions"})

DEFAULT_PROTECT_RADIUS_A: float = 16.0
ACTIVE_SITE_EXCLUSION_A: float = 12.0
OUTER_BOUNDARY_MARGIN_A: float = 1.5
COUNTERION_R_MIN_FRAC: float = 0.78
COUNTERION_R_MAX_FRAC: float = 0.88
COUNTERION_MIN_CLEARANCE_A: float = 6.0
COUNTERION_RESTRAINT_K_DEFAULT: float = 10.0

# Titratable charged protein residues -> neutral forms supported across Q FF libraries.
TITRATABLE_RESIDUES: dict[str, tuple[str, int, int]] = {
    "ASP": ("ASH", -1, +1),
    "GLU": ("GLH", -1, +1),
    "LYS": ("LYN", +1, -1),
    "ARG": ("ARN", +1, -1),
}


@dataclass
class NeutralizationResult:
    """Result of spherical boundary neutralization."""

    mode: NeutralizeMode
    applied: bool
    protect_radius_A: float
    active_site_exclusion_A: float
    outer_margin_A: float
    sphere_radius_A: float
    center: list[float]
    initial_env_charge: float
    final_env_charge: float
    net_charge_delta: float
    neutralized_completely: bool
    records: list[list[Any]] = field(default_factory=list)
    counterion_records: list[list[Any]] = field(default_factory=list)
    modified_residues: list[dict[str, Any]] = field(default_factory=list)
    counterions_placed: list[dict[str, Any]] = field(default_factory=list)
    restraints: list[dict[str, Any]] = field(default_factory=list)

    def to_metadata_dict(self) -> dict[str, Any]:
        """Serialize neutralization diagnostics and decisions for ``run_manifest.json``."""
        return {
            "mode": self.mode,
            "applied": bool(self.applied),
            "protect_radius_A": float(self.protect_radius_A),
            "active_site_exclusion_A": float(self.active_site_exclusion_A),
            "outer_margin_A": float(self.outer_margin_A),
            "sphere_radius_A": float(self.sphere_radius_A),
            "center": [float(v) for v in self.center],
            "initial_env_charge": float(self.initial_env_charge),
            "final_env_charge": float(self.final_env_charge),
            "net_charge_delta": float(self.net_charge_delta),
            "neutralized_completely": bool(self.neutralized_completely),
            "n_modified_residues": len(self.modified_residues),
            "modified_residues": list(self.modified_residues),
            "n_counterions_placed": len(self.counterions_placed),
            "counterions_placed": list(self.counterions_placed),
            "restraints": list(self.restraints),
        }


def _extract_ligand_centroids_from_file(path: Path) -> list[np.ndarray]:
    if not path.exists():
        raise FileNotFoundError(f"Ligand structure file not found: {path}")
    suffix = path.suffix.lower()
    centroids: list[np.ndarray] = []

    if suffix == ".pdb":
        coords: list[list[float]] = []
        for raw in path.read_text(encoding="utf-8", errors="replace").splitlines():
            if raw.startswith(("ATOM  ", "HETATM")):
                line = raw.ljust(80)
                if not line[54:60].strip():
                    line = line[:54] + "  1.00" + line[60:]
                if not line[60:66].strip():
                    line = line[:60] + "  0.00" + line[66:]
                rec = pdb_parse_in(line)
                if isinstance(rec, list):
                    coords.append([float(rec[8]), float(rec[9]), float(rec[10])])
        if coords:
            centroids.append(np.asarray(coords, dtype=float).mean(axis=0))
    elif suffix in {".sdf", ".mol"}:
        sup = Chem.SDMolSupplier(str(path), removeHs=False, sanitize=True)
        mols = [m for m in sup if m is not None]
        if not mols:
            sup = Chem.SDMolSupplier(str(path), removeHs=False, sanitize=False)
            mols = [m for m in sup if m is not None]
        for mol in mols:
            if mol.GetNumConformers() > 0 and mol.GetNumAtoms() > 0:
                pos = mol.GetConformer().GetPositions()
                centroids.append(np.asarray(pos, dtype=float).mean(axis=0))
    elif suffix == ".mol2":
        mol = Chem.MolFromMol2File(str(path), removeHs=False, sanitize=True)
        if mol is None:
            mol = Chem.MolFromMol2File(str(path), removeHs=False, sanitize=False)
        if mol is not None and mol.GetNumConformers() > 0 and mol.GetNumAtoms() > 0:
            pos = mol.GetConformer().GetPositions()
            centroids.append(np.asarray(pos, dtype=float).mean(axis=0))
    else:
        raise ValueError(f"Unsupported ligand file format for shared center calculation: {path}")

    if not centroids:
        raise ValueError(f"No 3D ligand coordinates found in {path}")
    return centroids


def compute_shared_sphere_center(ligand_paths: Sequence[str | Path]) -> tuple[float, float, float]:
    """Compute a single shared centroid across an input ligand ensemble.

    Each ligand contributes equally via its geometric centroid so that every
    congeneric ligand in a batch shares identical excluded environment atoms
    and ``Q_env``.
    """
    paths = [Path(p) for p in ligand_paths]
    if not paths:
        raise ValueError("ligand_paths must contain at least one ligand file")

    centroids: list[np.ndarray] = []
    for p in paths:
        centroids.extend(_extract_ligand_centroids_from_file(p))
    shared = np.mean(np.asarray(centroids, dtype=float), axis=0)
    return (float(shared[0]), float(shared[1]), float(shared[2]))


def _parse_pdb_records_for_neutralize(pdb_path: Path) -> list[list[Any]]:
    if not pdb_path.exists():
        raise FileNotFoundError(f"PDB file not found: {pdb_path}")
    records: list[list[Any]] = []
    for raw in pdb_path.read_text(encoding="utf-8", errors="replace").splitlines():
        if raw.startswith(("ATOM  ", "HETATM")):
            line = raw.ljust(80)
            if not line[54:60].strip():
                line = line[:54] + "  1.00" + line[60:]
            if not line[60:66].strip():
                line = line[:60] + "  0.00" + line[66:]
            parsed = pdb_parse_in(line)
            if isinstance(parsed, list):
                records.append(parsed)
    if not records:
        raise ValueError(f"No ATOM/HETATM records found in {pdb_path}")
    return records


def _group_residues(records: Sequence[Sequence[Any]]) -> list[list[list[Any]]]:
    """Group contiguous PDB atom records into residues by (chain, resseq, icode)."""
    groups: list[list[list[Any]]] = []
    cur_group: list[list[Any]] = []
    cur_key: tuple[str, int, str] | None = None
    for rec in records:
        key = (str(rec[5]), int(rec[6]), str(rec[7]))
        if cur_group and key != cur_key:
            groups.append(cur_group)
            cur_group = []
        cur_group.append(list(rec))
        cur_key = key
    if cur_group:
        groups.append(cur_group)
    return groups


def _residue_charge_groups(
    res_entry: dict[str, Any],
) -> tuple[list[list[str]], dict[str, float]]:
    atom_charges = {str(a["name"]): float(a["charge"]) for a in res_entry["atoms"]}
    cgs = res_entry.get("charge_groups") or [[str(a["name"]) for a in res_entry["atoms"]]]
    return cgs, atom_charges


def _charge_group_distance(
    res_records: Sequence[Sequence[Any]],
    cg_atom_names: Sequence[str],
    center: np.ndarray,
    *,
    switch_atoms: bool,
) -> float | None:
    by_name = {str(r[2]).strip(): np.array([float(r[8]), float(r[9]), float(r[10])], dtype=float) for r in res_records}
    if switch_atoms and cg_atom_names:
        sw = cg_atom_names[0]
        if sw in by_name:
            return float(np.linalg.norm(by_name[sw] - center))
    pts = [by_name[n] for n in cg_atom_names if n in by_name]
    if not pts:
        # Fallback to all atoms present in residue
        pts = [np.array([float(r[8]), float(r[9]), float(r[10])], dtype=float) for r in res_records]
    if not pts:
        return None
    cg_center = np.mean(np.asarray(pts, dtype=float), axis=0)
    return float(np.linalg.norm(cg_center - center))


def compute_interior_env_charge(
    records: Sequence[Sequence[Any]],
    center: Sequence[float],
    sphere_radius: float,
    *,
    forcefield: str | None = None,
    lig_resname: str = "LIG",
    exclude_resnames: Sequence[str] = ("LID", "CWT"),
) -> float:
    """Compute interior (``r_CG < sphere_radius``) non-ligand, non-water solute charge."""
    ff_name = forcefield or default_forcefield("qabfe")
    lib = parse_lib(ff_name)
    switch_atoms = parse_prm_options(ff_name).get("switch_atoms", "off").lower() == "on"
    center_arr = np.asarray(center, dtype=float)
    excl = {str(r).strip().upper() for r in exclude_resnames} | {lig_resname.strip().upper()} | WATER_RESNAMES

    q_total = 0.0
    for grp in _group_residues(records):
        resname = str(grp[0][4]).strip()
        if resname.upper() in excl:
            continue
        entry = lib.get(resname)
        if entry is None:
            continue
        cgs, atom_charges = _residue_charge_groups(entry)
        for cg in cgs:
            r_cg = _charge_group_distance(grp, cg, center_arr, switch_atoms=switch_atoms)
            if r_cg is not None and r_cg < float(sphere_radius):
                q_total += sum(atom_charges.get(name, 0.0) for name in cg)
    return float(q_total)


def _select_ion_group_r_cg(
    res_records: Sequence[Sequence[Any]],
    res_entry: dict[str, Any],
    expected_charge: int,
    center: np.ndarray,
    *,
    switch_atoms: bool,
) -> float:
    """Return distance from sphere center to the ionizable charge group of a residue."""
    cgs, atom_charges = _residue_charge_groups(res_entry)
    target_cg = cgs[0]
    if len(cgs) > 1:
        for cg in cgs:
            q_cg = sum(atom_charges.get(name, 0.0) for name in cg)
            if abs(q_cg - float(expected_charge)) <= 1e-3:
                target_cg = cg
                break
    dist = _charge_group_distance(res_records, target_cg, center, switch_atoms=switch_atoms)
    if dist is None:
        pts = np.array([[float(r[8]), float(r[9]), float(r[10])] for r in res_records], dtype=float)
        return float(np.linalg.norm(pts.mean(axis=0) - center))
    return dist


def _extract_ligand_heavy_coords(
    ligand_coords: np.ndarray | Sequence[Sequence[float]] | None,
    records: Sequence[Sequence[Any]],
    lig_resname: str,
) -> np.ndarray:
    pts: list[np.ndarray] = []
    if ligand_coords is not None:
        arr = np.asarray(ligand_coords, dtype=float)
        if arr.size > 0:
            pts.append(arr.reshape(-1, 3))
    lig_names = {lig_resname.strip().upper(), "LID"}
    rec_lig = [
        [float(r[8]), float(r[9]), float(r[10])]
        for r in records
        if str(r[4]).strip().upper() in lig_names and is_heavy_atom_record(r)
    ]
    if not rec_lig:
        rec_lig = [
            [float(r[8]), float(r[9]), float(r[10])]
            for r in records
            if str(r[4]).strip().upper() in lig_names
        ]
    if rec_lig:
        pts.append(np.asarray(rec_lig, dtype=float))
    if not pts:
        return np.empty((0, 3), dtype=float)
    return np.vstack(pts)


def _fibonacci_sphere_directions(n_points: int) -> np.ndarray:
    """Generate deterministic quasi-uniform unit vectors on the unit sphere."""
    indices = np.arange(0, n_points, dtype=float) + 0.5
    phi = np.arccos(1.0 - 2.0 * indices / float(n_points))
    theta = np.pi * (1.0 + 5.0**0.5) * indices
    x = np.cos(theta) * np.sin(phi)
    y = np.sin(theta) * np.sin(phi)
    z = np.cos(phi)
    return np.column_stack([x, y, z])


def _resolve_counterion_spec(
    ion_key: Literal["Na+", "Cl-"],
    forcefield: str,
    lib: dict[str, Any],
) -> tuple[str, str, str, float]:
    """Return ``(resname, atom_name, element, charge)`` verified against ``lib``."""
    ff_spec = get_forcefield(forcefield)
    resname = ff_spec.ion_names.get(ion_key)
    if not resname or resname not in lib:
        fallbacks = ("SOD", "Na+") if ion_key == "Na+" else ("CHL", "CLA", "Cl-")
        resname = next((cand for cand in fallbacks if cand in lib), None)
    if not resname or resname not in lib:
        raise ValueError(
            f"Force field {forcefield!r} residue library lacks counterion template for {ion_key!r}"
        )
    entry = lib[resname]
    atoms = entry.get("atoms") or []
    if not atoms:
        raise ValueError(f"Counterion template {resname!r} in {forcefield!r} has no atoms")
    atom_name = str(atoms[0]["name"])
    charge = float(sum(float(a["charge"]) for a in atoms))
    element = "NA" if ion_key == "Na+" else "CL"
    return resname, atom_name, element, charge


def _parse_water_oxygens(water_pdb: Path | None, prot_records: Sequence[Sequence[Any]]) -> np.ndarray:
    oxy: list[list[float]] = []
    for r in prot_records:
        if str(r[4]).strip().upper() in WATER_RESNAMES and str(r[2]).strip().upper() in WATER_O_NAMES:
            oxy.append([float(r[8]), float(r[9]), float(r[10])])
    if water_pdb is not None and Path(water_pdb).is_file():
        for raw in Path(water_pdb).read_text(encoding="utf-8", errors="replace").splitlines():
            if raw.startswith(("ATOM  ", "HETATM")):
                rec = pdb_parse_in(raw.ljust(80))
                if (
                    isinstance(rec, list)
                    and str(rec[4]).strip().upper() in WATER_RESNAMES
                    and str(rec[2]).strip().upper() in WATER_O_NAMES
                ):
                    oxy.append([float(rec[8]), float(rec[9]), float(rec[10])])
    return np.asarray(oxy, dtype=float) if oxy else np.empty((0, 3), dtype=float)


def neutralize_sphere(
    pdb_or_records: str | Path | Sequence[Sequence[Any]],
    center: Sequence[float],
    sphere_radius: float,
    *,
    mode: NeutralizeMode = "boundary_titrate",
    protect_radius_A: float = DEFAULT_PROTECT_RADIUS_A,
    active_site_exclusion_A: float = ACTIVE_SITE_EXCLUSION_A,
    outer_margin_A: float = OUTER_BOUNDARY_MARGIN_A,
    forcefield: str | None = None,
    ligand_coords: np.ndarray | Sequence[Sequence[float]] | None = None,
    ligand_pdb: str | Path | None = None,
    water_pdb: str | Path | None = None,
    lig_resname: str = "LIG",
    counterion_restraint_k: float = COUNTERION_RESTRAINT_K_DEFAULT,
    min_counterion_clearance_A: float = COUNTERION_MIN_CLEARANCE_A,
    fixed_titration_residues: Sequence[tuple[str, int, str] | Mapping[str, Any]] | None = None,
) -> NeutralizationResult:
    """Neutralize excess interior sphere charge via boundary titration or outer-cap counterions.

    Modes:
      - ``"off"``: leave residues and composition unchanged; still computes ``initial_env_charge``.
      - ``"boundary_titrate"``: neutralize outermost excess charged protein residues
        (``ASP->ASH``, ``GLU->GLH``, ``LYS->LYN``, ``ARG->ARN``) in
        ``protect_radius_A <= r_CG < sphere_radius - outer_margin_A`` with strict
        ``dist_to_ligand >= active_site_exclusion_A`` (default 12.0 A) until interior
        ``Q_env == 0``. Strips atoms absent from the target FF library entry (e.g.
        ``HZ1``/``HZ3`` on ``LYN``, ``HH22``/``HH12`` on ``ARN``); missing titratable
        protons (``HD2``/``HE2``) are built cleanly by ``qprep``.
      - ``"counterions"``: place position-restrained ``Na+``/``Cl-`` ions (FF-resolved
        residue/atom names such as ``SOD``/``CHL``) in the outer water cap
        (``0.78-0.88 * sphere_radius``, ``>= 6.0 A`` clearance from protein/lipid/ligand/other ions).
    """
    if mode not in VALID_NEUTRALIZE_MODES:
        raise ValueError(f"Unsupported neutralize_sphere mode {mode!r}; expected one of {sorted(VALID_NEUTRALIZE_MODES)}")
    protect_r = float(protect_radius_A)
    if not np.isfinite(protect_r) or protect_r < 0.0:
        raise ValueError(f"neutralize_protect_radius_A must be >= 0, got {protect_radius_A!r}")
    radius = float(sphere_radius)
    if not np.isfinite(radius) or radius <= 0.0:
        raise ValueError(f"sphere_radius must be > 0, got {sphere_radius!r}")
    center_arr = np.asarray(center, dtype=float)
    if center_arr.shape != (3,):
        raise ValueError(f"center must have shape (3,), got {center_arr.shape}")

    ff_name = forcefield or default_forcefield("qabfe")
    lib = parse_lib(ff_name)
    switch_atoms = parse_prm_options(ff_name).get("switch_atoms", "off").lower() == "on"

    if isinstance(pdb_or_records, (str, Path)):
        raw_records = _parse_pdb_records_for_neutralize(Path(pdb_or_records))
    else:
        raw_records = [list(r) for r in pdb_or_records]

    if ligand_coords is None and ligand_pdb is not None:
        lig_recs = _parse_pdb_records_for_neutralize(Path(ligand_pdb))
        lig_heavy = np.array(
            [[float(r[8]), float(r[9]), float(r[10])] for r in lig_recs if is_heavy_atom_record(r)],
            dtype=float,
        )
        if lig_heavy.size == 0:
            lig_heavy = np.array([[float(r[8]), float(r[9]), float(r[10])] for r in lig_recs], dtype=float)
    else:
        lig_heavy = _extract_ligand_heavy_coords(ligand_coords, raw_records, lig_resname)

    initial_q = compute_interior_env_charge(
        raw_records,
        center_arr,
        radius,
        forcefield=ff_name,
        lig_resname=lig_resname,
    )
    q_int = int(round(initial_q))

    if mode == "off" or (q_int == 0 and fixed_titration_residues is None):
        return NeutralizationResult(
            mode=mode,
            applied=False,
            protect_radius_A=protect_r,
            active_site_exclusion_A=float(active_site_exclusion_A),
            outer_margin_A=float(outer_margin_A),
            sphere_radius_A=radius,
            center=center_arr.tolist(),
            initial_env_charge=float(initial_q),
            final_env_charge=float(initial_q),
            net_charge_delta=0.0,
            neutralized_completely=(q_int == 0),
            records=[list(r) for r in raw_records],
        )

    if mode == "boundary_titrate":
        upper_r = radius - float(outer_margin_A)
        res_groups = _group_residues(raw_records)

        if fixed_titration_residues is not None:
            fixed_keys: set[tuple[str, int, str]] = set()
            for item in fixed_titration_residues:
                if isinstance(item, Mapping):
                    fixed_keys.add(
                        (
                            str(item.get("chain", "")).strip(),
                            int(item["resseq"]),
                            str(item.get("icode", "")).strip(),
                        )
                    )
                else:
                    ch = str(item[0]).strip()
                    rs = int(item[1])
                    ic = str(item[2]).strip() if len(item) > 2 else ""
                    fixed_keys.add((ch, rs, ic))
            chosen = []
            matched_keys: set[tuple[str, int, str]] = set()
            for g_idx, grp in enumerate(res_groups):
                key = (str(grp[0][5]).strip(), int(grp[0][6]), str(grp[0][7]).strip())
                if key not in fixed_keys:
                    continue
                resname = str(grp[0][4]).strip()
                spec = TITRATABLE_RESIDUES.get(resname)
                if spec is None or resname not in lib or spec[0] not in lib:
                    logger.warning(f"Skipping fixed titration residue {key} ({resname}): not titratable in {ff_name}.lib")
                    continue
                new_name, formal_q, q_delta = spec
                r_cg = _select_ion_group_r_cg(grp, lib[resname], formal_q, center_arr, switch_atoms=switch_atoms)
                res_pts = np.array(
                    [[float(r[8]), float(r[9]), float(r[10])] for r in grp if is_heavy_atom_record(r)],
                    dtype=float,
                )
                if res_pts.size == 0:
                    res_pts = np.array([[float(r[8]), float(r[9]), float(r[10])] for r in grp], dtype=float)
                if lig_heavy.size > 0:
                    dist_to_lig = float(np.linalg.norm(res_pts[:, None, :] - lig_heavy[None, :, :], axis=2).min())
                else:
                    dist_to_lig = float(np.linalg.norm(res_pts - center_arr[None, :], axis=1).min())
                matched_keys.add(key)
                chosen.append(
                    {
                        "group_idx": g_idx,
                        "chain": key[0],
                        "resseq": key[1],
                        "icode": key[2],
                        "original_resname": resname,
                        "new_resname": new_name,
                        "r_cg_A": float(r_cg),
                        "dist_to_ligand_A": float(dist_to_lig),
                        "charge_delta": float(q_delta),
                    }
                )
            missing_fixed = sorted(fixed_keys - matched_keys)
            if missing_fixed:
                logger.warning(f"Fixed titration residue(s) not found in receptor PDB: {missing_fixed}")
            chosen_by_idx = {c["group_idx"]: c for c in chosen}
        else:
            target_sign = -1 if q_int < 0 else +1
            n_needed = abs(q_int)
            candidates: list[dict[str, Any]] = []
            for g_idx, grp in enumerate(res_groups):
                resname = str(grp[0][4]).strip()
                spec = TITRATABLE_RESIDUES.get(resname)
                if spec is None:
                    continue
                new_name, formal_q, q_delta = spec
                if formal_q != target_sign:
                    continue
                if resname not in lib or new_name not in lib:
                    logger.warning(
                        f"Skipping titration candidate {resname} -> {new_name}: missing in {ff_name}.lib"
                    )
                    continue
                r_cg = _select_ion_group_r_cg(grp, lib[resname], formal_q, center_arr, switch_atoms=switch_atoms)
                if not (protect_r <= r_cg < upper_r):
                    continue

                res_pts = np.array(
                    [[float(r[8]), float(r[9]), float(r[10])] for r in grp if is_heavy_atom_record(r)],
                    dtype=float,
                )
                if res_pts.size == 0:
                    res_pts = np.array([[float(r[8]), float(r[9]), float(r[10])] for r in grp], dtype=float)
                if lig_heavy.size > 0:
                    d_mat = np.linalg.norm(res_pts[:, None, :] - lig_heavy[None, :, :], axis=2)
                    dist_to_lig = float(d_mat.min())
                else:
                    dist_to_lig = float(np.linalg.norm(res_pts - center_arr[None, :], axis=1).min())
                if dist_to_lig < float(active_site_exclusion_A):
                    continue

                candidates.append(
                    {
                        "group_idx": g_idx,
                        "chain": str(grp[0][5]).strip(),
                        "resseq": int(grp[0][6]),
                        "icode": str(grp[0][7]).strip(),
                        "original_resname": resname,
                        "new_resname": new_name,
                        "r_cg_A": float(r_cg),
                        "dist_to_ligand_A": float(dist_to_lig),
                        "charge_delta": float(q_delta),
                    }
                )

            # Neutralize outermost excess residues first
            candidates.sort(
                key=lambda c: (-c["r_cg_A"], -c["dist_to_ligand_A"], c["chain"], c["resseq"], c["icode"])
            )
            chosen = candidates[:n_needed]
            chosen_by_idx = {c["group_idx"]: c for c in chosen}

        out_records: list[list[Any]] = []
        modified_meta: list[dict[str, Any]] = []
        for g_idx, grp in enumerate(res_groups):
            if g_idx not in chosen_by_idx:
                out_records.extend(list(r) for r in grp)
                continue
            meta = dict(chosen_by_idx[g_idx])
            new_name = meta["new_resname"]
            allowed_atoms = {str(a["name"]) for a in lib[new_name]["atoms"]}
            atoms_removed: list[str] = []
            for rec in grp:
                aname = str(rec[2]).strip()
                if aname not in allowed_atoms:
                    atoms_removed.append(aname)
                    continue
                rc = list(rec)
                rc[4] = new_name
                out_records.append(rc)
            meta["atoms_removed"] = atoms_removed
            modified_meta.append(meta)

        # Renumber atom serials cleanly
        for idx_s, rec in enumerate(out_records, start=1):
            rec[1] = idx_s

        final_q = compute_interior_env_charge(
            out_records,
            center_arr,
            radius,
            forcefield=ff_name,
            lig_resname=lig_resname,
        )
        completely_neutral = abs(round(final_q)) == 0
        if not completely_neutral:
            logger.warning(
                f"boundary_titrate could not fully neutralize sphere (initial Q_env={initial_q:+.2f}, "
                f"final Q_env={final_q:+.2f}); insufficient eligible residues in "
                f"[{protect_r:.1f}, {upper_r:.1f}) A with dist_to_ligand >= {active_site_exclusion_A:.1f} A."
            )

        return NeutralizationResult(
            mode=mode,
            applied=bool(modified_meta),
            protect_radius_A=protect_r,
            active_site_exclusion_A=float(active_site_exclusion_A),
            outer_margin_A=float(outer_margin_A),
            sphere_radius_A=radius,
            center=center_arr.tolist(),
            initial_env_charge=float(initial_q),
            final_env_charge=float(final_q),
            net_charge_delta=float(final_q - initial_q),
            neutralized_completely=completely_neutral,
            records=out_records,
            modified_residues=modified_meta,
        )

    # mode == "counterions"
    ion_key: Literal["Na+", "Cl-"] = "Na+" if q_int < 0 else "Cl-"
    n_ions = abs(q_int)
    resname, atom_name, element, ion_charge = _resolve_counterion_spec(ion_key, ff_name, lib)

    # Collect obstacle coordinates for >= 6.0 A clearance checks
    lig_names = {lig_resname.strip().upper(), "LID"}
    ion_names_all = {str(v).strip().upper() for v in get_forcefield(ff_name).ion_names.values()} | {
        "SOD",
        "CHL",
        "CLA",
        "NA+",
        "CL-",
        "NA",
        "CL",
        "K+",
        "K",
        "MG",
        "MAG",
        "ZN",
        "ZIN",
        "CAL",
    }

    prot_heavy: list[list[float]] = []
    lipid_heavy: list[list[float]] = []
    existing_ions: list[list[float]] = []
    for r in raw_records:
        rn = str(r[4]).strip().upper()
        if rn in WATER_RESNAMES or rn in lig_names:
            continue
        xyz = [float(r[8]), float(r[9]), float(r[10])]
        if rn in ion_names_all:
            existing_ions.append(xyz)
        elif rn in LIPID_RESNAMES:
            if is_heavy_atom_record(r):
                lipid_heavy.append(xyz)
        else:
            if is_heavy_atom_record(r):
                prot_heavy.append(xyz)

    prot_arr = np.asarray(prot_heavy, dtype=float) if prot_heavy else np.empty((0, 3), dtype=float)
    lip_arr = np.asarray(lipid_heavy, dtype=float) if lipid_heavy else np.empty((0, 3), dtype=float)
    exist_ion_arr = np.asarray(existing_ions, dtype=float) if existing_ions else np.empty((0, 3), dtype=float)

    prot_tree = cKDTree(prot_arr) if prot_arr.size > 0 else None
    lip_tree = cKDTree(lip_arr) if lip_arr.size > 0 else None
    lig_tree = cKDTree(lig_heavy) if lig_heavy.size > 0 else None

    r_min = COUNTERION_R_MIN_FRAC * radius
    r_max = COUNTERION_R_MAX_FRAC * radius
    dirs = _fibonacci_sphere_directions(256)
    radii = np.linspace(r_min + 0.05, r_max - 0.05, 5)
    grid_pts = np.vstack([center_arr[None, :] + r_shell * dirs for r_shell in radii])

    wat_oxy = _parse_water_oxygens(Path(water_pdb) if water_pdb is not None else None, raw_records)
    if wat_oxy.size > 0:
        wat_r = np.linalg.norm(wat_oxy - center_arr[None, :], axis=1)
        wat_shell = wat_oxy[(wat_r >= r_min) & (wat_r <= r_max)]
        cand_pts = np.vstack([wat_shell, grid_pts]) if wat_shell.size > 0 else grid_pts
        n_wat_cands = len(wat_shell)
    else:
        cand_pts = grid_pts
        n_wat_cands = 0

    cand_r = np.linalg.norm(cand_pts - center_arr[None, :], axis=1)
    d_prot = prot_tree.query(cand_pts, k=1)[0] if prot_tree is not None else np.full(len(cand_pts), radius)
    d_lip = lip_tree.query(cand_pts, k=1)[0] if lip_tree is not None else np.full(len(cand_pts), radius)
    d_lig = lig_tree.query(cand_pts, k=1)[0] if lig_tree is not None else cand_r
    base_clear = np.minimum(np.minimum(d_prot, d_lip), d_lig)

    if exist_ion_arr.size > 0:
        d_ex_ion = cKDTree(exist_ion_arr).query(cand_pts, k=1)[0]
        base_clear = np.minimum(base_clear, d_ex_ion)

    # Prefer bulk aqueous cap outside membrane slab if lipids are present
    membrane_slab: tuple[float, float] | None = None
    if isinstance(pdb_or_records, (str, Path)) and lip_arr.size > 0:
        membrane_slab = detect_membrane_slab(pdb_or_records)
    elif lip_arr.size > 0:
        z_lip = lip_arr[:, 2]
        membrane_slab = (float(np.percentile(z_lip, 10)), float(np.percentile(z_lip, 90)))

    placed_coords: list[np.ndarray] = []
    counterion_records: list[list[Any]] = []
    counterions_meta: list[dict[str, Any]] = []
    restraints_meta: list[dict[str, Any]] = []

    max_existing_serial = max((int(r[1]) for r in raw_records), default=0)
    max_existing_resseq = max((int(r[6]) for r in raw_records), default=0)

    min_clear_req = float(min_counterion_clearance_A)
    for ion_idx in range(n_ions):
        cur_clear = base_clear.copy()
        if placed_coords:
            d_placed = cKDTree(np.asarray(placed_coords, dtype=float)).query(cand_pts, k=1)[0]
            cur_clear = np.minimum(cur_clear, d_placed)

        eligible = np.where((cand_r >= r_min) & (cand_r <= r_max) & (cur_clear >= min_clear_req))[0]
        if eligible.size == 0:
            raise ValueError(
                f"Cannot place counterion {ion_idx + 1}/{n_ions} ({resname}) in "
                f"[{r_min:.2f}, {r_max:.2f}] A shell with >= {min_clear_req:.1f} A clearance "
                f"(best available clearance: {float(cur_clear.max()):.2f} A)"
            )

        # Score: prioritize outside hydrophobic slab if membrane, slight bonus for existing water site,
        # and maximize minimum clearance.
        best_idx = -1
        best_score = -float("inf")
        for idx in eligible:
            score = float(cur_clear[idx])
            if membrane_slab is not None:
                z_val = float(cand_pts[idx, 2])
                if membrane_slab[0] <= z_val <= membrane_slab[1]:
                    score -= 100.0
            if idx < n_wat_cands:
                score += 0.25
            if score > best_score:
                best_score = score
                best_idx = int(idx)

        xyz = cand_pts[best_idx]
        r_val = float(cand_r[best_idx])
        clear_val = float(cur_clear[best_idx])
        placed_coords.append(xyz)

        serial = max_existing_serial + ion_idx + 1
        resseq = max_existing_resseq + ion_idx + 1
        rec = [
            "HETATM",
            serial,
            atom_name,
            " ",
            resname,
            " ",
            resseq,
            " ",
            float(xyz[0]),
            float(xyz[1]),
            float(xyz[2]),
            1.0,
            0.0,
            f"{element:>2s}",
            "  ",
        ]
        counterion_records.append(rec)
        counterions_meta.append(
            {
                "resname": resname,
                "atom_name": atom_name,
                "element": element,
                "charge": float(ion_charge),
                "xyz": [float(xyz[0]), float(xyz[1]), float(xyz[2])],
                "r_A": r_val,
                "min_clearance_A": clear_val,
                "restraint_k_kcal_A2": float(counterion_restraint_k),
                "restraint_kind": "sequence_restraint",
                "pdb_line": pdb_parse_out(rec),
            }
        )
        restraints_meta.append(
            {
                "kind": "sequence_restraint",
                "resname": resname,
                "atom_name": atom_name,
                "xyz": [float(xyz[0]), float(xyz[1]), float(xyz[2])],
                "force_constant_kcal_A2": float(counterion_restraint_k),
                "ih": 0,
                "to_center": 0,
                "serial_hint": serial,
            }
        )

    out_records = [list(r) for r in raw_records] + [list(r) for r in counterion_records]
    final_q = compute_interior_env_charge(
        out_records,
        center_arr,
        radius,
        forcefield=ff_name,
        lig_resname=lig_resname,
    )
    return NeutralizationResult(
        mode=mode,
        applied=bool(counterion_records),
        protect_radius_A=protect_r,
        active_site_exclusion_A=float(active_site_exclusion_A),
        outer_margin_A=float(outer_margin_A),
        sphere_radius_A=radius,
        center=center_arr.tolist(),
        initial_env_charge=float(initial_q),
        final_env_charge=float(final_q),
        net_charge_delta=float(final_q - initial_q),
        neutralized_completely=(abs(round(final_q)) == 0),
        records=out_records,
        counterion_records=counterion_records,
        counterions_placed=counterions_meta,
        restraints=restraints_meta,
    )


def audit_batch_neutralization_consistency(
    ligand_neutralizations: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    """Audit whether all ligands in a batch share identical initial Q_env and neutralized residues."""
    initial_q_by_lig: dict[str, int] = {}
    modified_by_lig: dict[str, list[str]] = {}
    res_keys_by_lig: dict[str, tuple[tuple[str, int, str, str, str], ...]] = {}

    for lig, neut in sorted(ligand_neutralizations.items()):
        if not isinstance(neut, Mapping):
            continue
        raw_q = neut.get("initial_env_charge", neut.get("initial_env_net_charge", 0.0))
        initial_q_by_lig[str(lig)] = int(round(float(raw_q)))
        mods = neut.get("modified_residues") or neut.get("neutralized_residues") or []
        norm_tuples = tuple(
            sorted(
                (
                    str(m.get("chain", "")).strip(),
                    int(m["resseq"]),
                    str(m.get("icode", "")).strip(),
                    str(m.get("original_resname", m.get("old_resname", ""))).strip(),
                    str(m.get("new_resname", "")).strip(),
                )
                for m in mods
                if isinstance(m, Mapping) and "resseq" in m
            )
        )
        res_keys_by_lig[str(lig)] = norm_tuples
        modified_by_lig[str(lig)] = [
            f"{t[0]}:{t[3]}{t[1]}{t[2]}->{t[4]}" for t in norm_tuples
        ]

    distinct_initial_q = sorted(set(initial_q_by_lig.values()))
    distinct_sets = sorted(set(res_keys_by_lig.values()))
    warnings: list[str] = []
    if len(distinct_initial_q) > 1:
        warnings.append(
            f"Inconsistent initial_env_charge across batch ligands ({initial_q_by_lig}); "
            "use a shared apo receptor conformation (--apo-ref) so interior protein/lipid atoms match."
        )
    if len(distinct_sets) > 1:
        warnings.append(
            f"Inconsistent boundary-titrated residues across batch ligands ({modified_by_lig}); "
            "pass neutralize_fixed_residues or a shared receptor frame to keep electrostatic backgrounds identical."
        )
    return {
        "consistent": len(distinct_initial_q) <= 1 and len(distinct_sets) <= 1,
        "n_ligands_audited": len(initial_q_by_lig),
        "initial_env_charge_by_ligand": initial_q_by_lig,
        "modified_residues_by_ligand": modified_by_lig,
        "distinct_initial_env_charges": distinct_initial_q,
        "warnings": warnings,
    }
