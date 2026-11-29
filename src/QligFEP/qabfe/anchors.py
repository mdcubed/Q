"""Automatic selection of protein-ligand Boresch restraint anchors."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from .restraint_math import (
    BoreschParams,
    analytical_dg_restr,
    compute_boresch_coords,
)

PROTEIN_RESIDUES = frozenset(
    {
        "ALA",
        "ARG",
        "ARN",
        "ASN",
        "ASP",
        "ASH",
        "CYS",
        "CYX",
        "CYM",
        "GLN",
        "GLU",
        "GLH",
        "GLY",
        "HID",
        "HIE",
        "HIP",
        "HIS",
        "HSD",
        "HSE",
        "HSP",
        "ILE",
        "LEU",
        "LYS",
        "LYN",
        "MET",
        "PHE",
        "PRO",
        "SER",
        "THR",
        "TRP",
        "TYR",
        "VAL",
    }
)
BACKBONE_ANCHOR_ATOMS = frozenset({"CA", "C", "N"})


def _parse_pdb_atoms(pdb_path: Path) -> list[dict[str, Any]]:
    atoms: list[dict[str, Any]] = []
    with pdb_path.open() as fh:
        for line in fh:
            if not line.startswith(("ATOM  ", "HETATM")):
                continue
            serial = int(line[6:11])
            name = line[12:16].strip()
            resname = line[17:20].strip()
            chain = line[21].strip()
            resseq = int(line[22:26])
            x = float(line[30:38])
            y = float(line[38:46])
            z = float(line[46:54])
            element = line[76:78].strip() if len(line) >= 78 else ""
            if not element:
                stripped = name.lstrip("0123456789")
                element = stripped[:1]
            is_h = element.upper() == "H" or (
                len(name) > 0 and name[0].upper() == "H" and not name.upper().startswith(("HG", "HF", "HS"))
            )
            atoms.append(
                {
                    "row": len(atoms),
                    "serial": serial,
                    "name": name,
                    "resname": resname,
                    "chain": chain,
                    "resseq": resseq,
                    "xyz": np.array([x, y, z], dtype=float),
                    "element": element,
                    "is_heavy": not is_h,
                }
            )
    if not atoms:
        raise ValueError(f"No ATOM/HETATM records found in {pdb_path}")
    return atoms


def _load_trajectory_angstrom(
    topology_pdb: Path,
    trajectory_path: str | Path | Sequence[str | Path] | None,
    n_atoms: int,
    ref_xyz: np.ndarray,
) -> np.ndarray:
    if trajectory_path is None:
        return ref_xyz[None, :, :]

    if isinstance(trajectory_path, (list, tuple)):
        frames = []
        for frame_pdb in trajectory_path:
            frame_atoms = _parse_pdb_atoms(Path(frame_pdb))
            if len(frame_atoms) != n_atoms:
                raise ValueError(
                    f"Frame {frame_pdb} has {len(frame_atoms)} atoms, expected {n_atoms}"
                )
            frames.append(np.array([a["xyz"] for a in frame_atoms], dtype=float))
        return np.stack(frames, axis=0)

    traj_p = Path(trajectory_path)
    if not traj_p.exists():
        raise FileNotFoundError(f"Trajectory file not found: {traj_p}")

    # Multi-model PDB or single PDB
    if traj_p.suffix.lower() == ".pdb":
        frames = []
        cur: list[list[float]] = []
        with traj_p.open() as fh:
            for line in fh:
                if line.startswith(("ATOM  ", "HETATM")):
                    cur.append([float(line[30:38]), float(line[38:46]), float(line[46:54])])
                elif line.startswith("ENDMDL") and cur:
                    if len(cur) != n_atoms:
                        raise ValueError(f"MODEL in {traj_p} has {len(cur)} atoms, expected {n_atoms}")
                    frames.append(np.asarray(cur, dtype=float))
                    cur = []
        if cur:
            if len(cur) != n_atoms:
                raise ValueError(f"{traj_p} has {len(cur)} atoms, expected {n_atoms}")
            frames.append(np.asarray(cur, dtype=float))
        if frames:
            return np.stack(frames, axis=0)

    import mdtraj as md

    traj = md.load(str(traj_p), top=str(topology_pdb))
    if traj.n_atoms != n_atoms:
        raise ValueError(
            f"Trajectory {traj_p} has {traj.n_atoms} atoms, while topology {topology_pdb} has {n_atoms}"
        )
    # mdtraj stores coordinates in nm; convert to Angstrom
    return np.asarray(traj.xyz * 10.0, dtype=float)


def _kabsch_align(coords: np.ndarray, align_indices: np.ndarray) -> np.ndarray:
    """Superpose each frame onto frame 0 using `align_indices` via Kabsch SVD."""
    if coords.shape[0] <= 1 or align_indices.size < 3:
        return coords.copy()
    aligned = coords.copy()
    ref = coords[0, align_indices, :]
    ref_center = ref.mean(axis=0)
    ref_centered = ref - ref_center
    for t in range(1, coords.shape[0]):
        mob = coords[t, align_indices, :]
        mob_center = mob.mean(axis=0)
        mob_centered = mob - mob_center
        cov = mob_centered.T @ ref_centered
        u, _, vt = np.linalg.svd(cov)
        d = np.linalg.det(vt.T @ u.T)
        diag = np.diag([1.0, 1.0, 1.0 if d >= 0 else -1.0])
        rot = vt.T @ diag @ u.T
        aligned[t] = (coords[t] - mob_center) @ rot.T + ref_center
    return aligned


def _non_terminal_protein_backbone_rows(atoms: list[dict[str, Any]]) -> list[int]:
    """Return 0-based row indices of non-terminal protein CA/C/N atoms."""
    # Group protein atoms into contiguous residue segments, breaking chains on
    # chain change or large C->N peptide distance (> 2.5 A).
    residues: list[dict[str, Any]] = []
    cur_key = None
    for a in atoms:
        if a["resname"] not in PROTEIN_RESIDUES:
            cur_key = None
            continue
        key = (a["chain"], a["resseq"])
        if key != cur_key:
            residues.append({"chain": a["chain"], "resseq": a["resseq"], "atoms": []})
            cur_key = key
        residues[-1]["atoms"].append(a)

    if len(residues) < 3:
        return []

    def _find_atom(res: dict[str, Any], name: str) -> np.ndarray | None:
        for a in res["atoms"]:
            if a["name"] == name:
                return a["xyz"]
        return None

    segments: list[list[dict[str, Any]]] = [[residues[0]]]
    for prev, curr in zip(residues, residues[1:]):
        same_chain = prev["chain"] == curr["chain"]
        c_xyz = _find_atom(prev, "C")
        n_xyz = _find_atom(curr, "N")
        bonded = (
            c_xyz is not None and n_xyz is not None and float(np.linalg.norm(n_xyz - c_xyz)) < 2.5
        )
        if same_chain and (bonded or curr["resseq"] == prev["resseq"] + 1):
            segments[-1].append(curr)
        else:
            segments.append([curr])

    eligible_rows: list[int] = []
    for seg in segments:
        if len(seg) <= 2:
            continue
        for res in seg[1:-1]:
            for a in res["atoms"]:
                if a["name"] in BACKBONE_ANCHOR_ATOMS:
                    eligible_rows.append(a["row"])
    return eligible_rows


def _circular_mean_deg(angles_deg: np.ndarray) -> float:
    rad = np.radians(angles_deg)
    return float(np.degrees(np.arctan2(np.mean(np.sin(rad)), np.mean(np.cos(rad)))))


def _circular_std_deg(angles_deg: np.ndarray) -> float:
    rad = np.radians(angles_deg)
    r_bar = float(np.hypot(np.mean(np.sin(rad)), np.mean(np.cos(rad))))
    r_bar = min(max(r_bar, 1e-12), 1.0)
    return float(np.degrees(np.sqrt(-2.0 * np.log(r_bar))))


def _angle_deg(p1: np.ndarray, p2: np.ndarray, p3: np.ndarray) -> float:
    v1 = p1 - p2
    v2 = p3 - p2
    n1 = np.linalg.norm(v1)
    n2 = np.linalg.norm(v2)
    if n1 < 1e-8 or n2 < 1e-8:
        return 0.0
    return float(np.degrees(np.arccos(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))))


def select_boresch_anchors(
    topology_pdb: str | Path,
    trajectory_path: str | Path | Sequence[str | Path] | None = None,
    lig_resname: str = "LIG",
    r_bounds: tuple[float, float] = (3.0, 12.0),
    theta_bounds: tuple[float, float] = (45.0, 135.0),
    min_sigma_collinear: float = 10.0,
    default_kr: float = 10.0,
    default_kangle: float = 10.0,
    default_kdihedral: float = 10.0,
    temperature: float = 298.15,
) -> tuple[BoreschParams, dict[str, Any]]:
    """Select optimal Boresch anchor atoms `(A, B, C, a, b, c)` from a frame or trajectory.

    Picks 3 low-RMSF non-terminal protein backbone heavy atoms (`CA`, `C`, `N`) and
    3 rigid non-collinear ligand heavy atoms satisfying:
      - `r0` in `r_bounds` (Angstrom)
      - `thA0_deg`, `thB0_deg` in `theta_bounds` (degrees)
      - For multi-frame trajectories, both `theta_A` and `theta_B` are separated from
        collinearity (0 or 180 deg) by at least `min_sigma_collinear * sigma_theta`.
      - Lowest bound-state variance (multi-frame) or optimal geometric conditioning
        (single frame).

    Returns:
        `(BoreschParams, diagnostics_dict)`.
    """
    topo_path = Path(topology_pdb)
    if not topo_path.exists():
        raise FileNotFoundError(f"Topology PDB not found: {topo_path}")

    atoms = _parse_pdb_atoms(topo_path)
    ref_xyz = np.array([a["xyz"] for a in atoms], dtype=float)
    coords = _load_trajectory_angstrom(topo_path, trajectory_path, len(atoms), ref_xyz)
    n_frames = coords.shape[0]

    prot_rows = _non_terminal_protein_backbone_rows(atoms)
    if len(prot_rows) < 3:
        raise ValueError(
            f"Found fewer than 3 non-terminal protein backbone (CA/C/N) atoms in {topo_path}"
        )
    lig_rows = [a["row"] for a in atoms if a["resname"] == lig_resname and a["is_heavy"]]
    if len(lig_rows) < 3:
        raise ValueError(
            f"Found fewer than 3 heavy atoms for ligand residue {lig_resname!r} in {topo_path}"
        )

    ca_rows = np.array([r for r in prot_rows if atoms[r]["name"] == "CA"], dtype=int)
    align_rows = ca_rows if ca_rows.size >= 3 else np.array(prot_rows, dtype=int)
    aligned = _kabsch_align(coords, align_rows)

    mean_xyz = aligned.mean(axis=0)
    rmsf = np.sqrt(np.mean(np.sum((aligned - mean_xyz[None, :, :]) ** 2, axis=-1), axis=0))

    lig_com = mean_xyz[lig_rows].mean(axis=0)
    prot_dists = np.linalg.norm(mean_xyz[prot_rows] - lig_com[None, :], axis=1)

    # Filter protein anchors reasonably close to the binding site so A-a distances
    # naturally span r_bounds without huge lever arms.
    max_prot_dist = max(r_bounds[1] + 8.0, 16.0)
    near_prot = [r for r, d in zip(prot_rows, prot_dists) if d <= max_prot_dist]
    if len(near_prot) < 3:
        order = np.argsort(prot_dists)
        near_prot = [prot_rows[i] for i in order[: min(30, len(prot_rows))]]

    # Sort protein atoms by RMSF (ascending), keeping top pool
    near_prot_sorted = sorted(near_prot, key=lambda r: (float(rmsf[r]), float(np.linalg.norm(mean_xyz[r] - lig_com))))
    prot_a_pool = near_prot_sorted[: min(24, len(near_prot_sorted))]

    # Build rigid protein triples (A, B, C) around each A using close backbone neighbors
    prot_triples: list[tuple[int, int, int]] = []
    for rA in prot_a_pool:
        neighbors = sorted(
            [r for r in near_prot_sorted if r != rA and 1.0 <= np.linalg.norm(mean_xyz[r] - mean_xyz[rA]) <= 6.0],
            key=lambda r: (
                0 if atoms[r]["resseq"] == atoms[rA]["resseq"] else 1,
                float(rmsf[r]),
                float(np.linalg.norm(mean_xyz[r] - mean_xyz[rA])),
            ),
        )[:8]
        for idx_b, rB in enumerate(neighbors):
            for rC in neighbors[idx_b + 1 :]:
                ang_prot = _angle_deg(mean_xyz[rC], mean_xyz[rB], mean_xyz[rA])
                if 30.0 <= ang_prot <= 150.0:
                    prot_triples.append((rA, rB, rC))
                ang_prot_rev = _angle_deg(mean_xyz[rB], mean_xyz[rC], mean_xyz[rA])
                if 30.0 <= ang_prot_rev <= 150.0:
                    prot_triples.append((rA, rC, rB))

    if not prot_triples:
        raise ValueError("Could not construct any non-collinear protein backbone anchor triple")

    # Build rigid ligand triples (a, b, c) sorted by low RMSF and bonded/near neighbors
    lig_sorted = sorted(lig_rows, key=lambda r: (float(rmsf[r]), float(np.linalg.norm(mean_xyz[r] - lig_com))))
    lig_a_pool = lig_sorted[: min(16, len(lig_sorted))]
    lig_triples: list[tuple[int, int, int]] = []
    for ra in lig_a_pool:
        l_neighbors = sorted(
            [r for r in lig_rows if r != ra and np.linalg.norm(mean_xyz[r] - mean_xyz[ra]) >= 1.1],
            key=lambda r: (float(rmsf[r]), float(np.linalg.norm(mean_xyz[r] - mean_xyz[ra]))),
        )[:8]
        for idx_b, rb in enumerate(l_neighbors):
            for rc in l_neighbors:
                if rc == rb or np.linalg.norm(mean_xyz[rc] - mean_xyz[rb]) < 1.1:
                    continue
                ang_lig = _angle_deg(mean_xyz[ra], mean_xyz[rb], mean_xyz[rc])
                if 30.0 <= ang_lig <= 150.0:
                    lig_triples.append((ra, rb, rc))

    if not lig_triples:
        raise ValueError(f"Could not construct any non-collinear ligand heavy-atom triple for {lig_resname!r}")

    # Fast pre-screening on mean coordinates
    r_mid = 0.5 * (r_bounds[0] + r_bounds[1])
    candidates: list[tuple[float, tuple[int, int, int, int, int, int]]] = []
    for rA, rB, rC in prot_triples:
        for ra, rb, rc in lig_triples:
            r_mean = float(np.linalg.norm(mean_xyz[ra] - mean_xyz[rA]))
            if not (r_bounds[0] <= r_mean <= r_bounds[1]):
                continue
            thA_mean = _angle_deg(mean_xyz[rB], mean_xyz[rA], mean_xyz[ra])
            thB_mean = _angle_deg(mean_xyz[rA], mean_xyz[ra], mean_xyz[rb])
            if not (theta_bounds[0] <= thA_mean <= theta_bounds[1]):
                continue
            if not (theta_bounds[0] <= thB_mean <= theta_bounds[1]):
                continue
            geom_score = (
                abs(thA_mean - 90.0) / 45.0
                + abs(thB_mean - 90.0) / 45.0
                + 0.25 * abs(r_mean - r_mid) / max(1.0, r_bounds[1] - r_bounds[0])
                + float(rmsf[rA] + rmsf[rB] + rmsf[rC] + rmsf[ra] + rmsf[rb] + rmsf[rc])
            )
            candidates.append((geom_score, (rA, rB, rC, ra, rb, rc)))

    if not candidates:
        raise ValueError(
            f"No Boresch anchor candidates satisfy r in {r_bounds} A and "
            f"theta in {theta_bounds} deg for {lig_resname!r} in {topo_path}"
        )

    candidates.sort(key=lambda item: item[0])
    top_candidates = candidates[: min(250, len(candidates))]

    best_score = float("inf")
    best_result: tuple[BoreschParams, dict[str, Any]] | None = None

    for geom_score, six_rows in top_candidates:
        ts = compute_boresch_coords(aligned, six_rows, one_based=False)  # (T, 6)
        r_vals = ts[:, 0]
        thA_vals = ts[:, 1]
        thB_vals = ts[:, 2]
        phA_vals = ts[:, 3]
        phB_vals = ts[:, 4]
        phC_vals = ts[:, 5]

        r0 = float(np.mean(r_vals))
        thA0 = float(np.mean(thA_vals))
        thB0 = float(np.mean(thB_vals))
        phA0 = _circular_mean_deg(phA_vals)
        phB0 = _circular_mean_deg(phB_vals)
        phC0 = _circular_mean_deg(phC_vals)

        if not (r_bounds[0] <= r0 <= r_bounds[1]):
            continue
        if not (theta_bounds[0] <= thA0 <= theta_bounds[1]):
            continue
        if not (theta_bounds[0] <= thB0 <= theta_bounds[1]):
            continue

        sig_r = float(np.std(r_vals, ddof=1)) if n_frames > 1 else 0.0
        sig_thA = float(np.std(thA_vals, ddof=1)) if n_frames > 1 else 0.0
        sig_thB = float(np.std(thB_vals, ddof=1)) if n_frames > 1 else 0.0
        sig_phA = _circular_std_deg(phA_vals) if n_frames > 1 else 0.0
        sig_phB = _circular_std_deg(phB_vals) if n_frames > 1 else 0.0
        sig_phC = _circular_std_deg(phC_vals) if n_frames > 1 else 0.0

        margin_A = min(thA0, 180.0 - thA0)
        margin_B = min(thB0, 180.0 - thB0)
        if n_frames > 1:
            if sig_thA > 1e-8 and margin_A <= min_sigma_collinear * sig_thA:
                continue
            if sig_thB > 1e-8 and margin_B <= min_sigma_collinear * sig_thB:
                continue

        bound_var = float(
            sig_r**2
            + np.radians(sig_thA) ** 2
            + np.radians(sig_thB) ** 2
            + np.radians(sig_phA) ** 2
            + np.radians(sig_phB) ** 2
            + np.radians(sig_phC) ** 2
        )
        score = bound_var + 1e-3 * geom_score if n_frames > 1 else geom_score
        if score < best_score:
            best_score = score
            rA, rB, rC, ra, rb, rc = six_rows
            params = BoreschParams(
                iA=int(atoms[rA]["serial"]),
                iB=int(atoms[rB]["serial"]),
                iC=int(atoms[rC]["serial"]),
                ia=int(atoms[ra]["serial"]),
                ib=int(atoms[rb]["serial"]),
                ic=int(atoms[rc]["serial"]),
                r0=r0,
                thA0_deg=thA0,
                thB0_deg=thB0,
                phA0_deg=phA0,
                phB0_deg=phB0,
                phC0_deg=phC0,
                kr=float(default_kr),
                kthA=float(default_kangle),
                kthB=float(default_kangle),
                kphA=float(default_kdihedral),
                kphB=float(default_kdihedral),
                kphC=float(default_kdihedral),
            )
            col_A_sig = float(margin_A / sig_thA) if sig_thA > 1e-8 else float("inf")
            col_B_sig = float(margin_B / sig_thB) if sig_thB > 1e-8 else float("inf")
            diagnostics = {
                "n_frames": int(n_frames),
                "r0_A": r0,
                "thA0_deg": thA0,
                "thB0_deg": thB0,
                "phA0_deg": phA0,
                "phB0_deg": phB0,
                "phC0_deg": phC0,
                "sigma_r_A": sig_r,
                "sigma_thA_deg": sig_thA,
                "sigma_thB_deg": sig_thB,
                "sigma_phA_deg": sig_phA,
                "sigma_phB_deg": sig_phB,
                "sigma_phC_deg": sig_phC,
                "collinear_margin_sigma_A": col_A_sig,
                "collinear_margin_sigma_B": col_B_sig,
                "bound_variance": bound_var,
                "protein_rmsf_A": [float(rmsf[rA]), float(rmsf[rB]), float(rmsf[rC])],
                "ligand_rmsf_A": [float(rmsf[ra]), float(rmsf[rb]), float(rmsf[rc])],
                "anchor_atoms": {
                    label: {
                        "serial": int(atoms[row]["serial"]),
                        "name": atoms[row]["name"],
                        "resname": atoms[row]["resname"],
                        "resseq": int(atoms[row]["resseq"]),
                        "chain": atoms[row]["chain"],
                    }
                    for label, row in zip(("A", "B", "C", "a", "b", "c"), six_rows)
                },
                "dg_restr_on_bulk_kcal": analytical_dg_restr(params, temperature=temperature),
            }
            best_result = (params, diagnostics)

    if best_result is None:
        raise ValueError(
            f"All Boresch anchor candidates failed collinearity ({min_sigma_collinear}*sigma) "
            f"or geometric bounds in {topo_path}"
        )
    return best_result
