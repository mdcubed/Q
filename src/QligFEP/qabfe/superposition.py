"""Apo/holo spherical boundary superposition and Khalak et al. (2021) Boresch decorrelation.

Implements the non-equilibrium ABFE end-state superposition protocol described in
Khalak et al., J. Chem. Theory Comput. 2021, 17, 6343-6360 (Section 5.1):
  1. Verify spherical boundary outer-region consistency (`check_sbc_outer_consistency`).
  2. Exact Kabsch SVD rigid-body alignment with reflection guard (`kabsch_align`).
  3. Two-stage decoupled frame superposition: holo -> apo via inner-sphere protein CA,
     then decoupled water-leg ligand -> aligned holo ligand heavy atoms (`superpose_decoupled_frame`).
  4. Post-hoc Boresch decorrelation / importance reweighting (`posthoc_decorrelation_correction`)
     and exact a priori 6-DOF Boresch Boltzmann sampling + 3D pose reconstruction
     (`apriori_boresch_sample_reweight`).
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from .restraint_math import (
    KB_KCAL,
    BoreschParams,
    analytical_dg_restr,
    compute_boresch_coords,
)

WATER_RESNAMES = frozenset({"HOH", "WAT", "TIP", "TIP3", "SPC", "SOL"})


def _parse_pdb_atoms_minimal(pdb_path: str | Path) -> list[dict[str, Any]]:
    path = Path(pdb_path)
    if not path.exists():
        raise FileNotFoundError(f"PDB file not found: {path}")
    atoms: list[dict[str, Any]] = []
    with path.open() as fh:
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
            atoms.append(
                {
                    "serial": serial,
                    "name": name,
                    "resname": resname,
                    "chain": chain,
                    "resseq": resseq,
                    "xyz": np.array([x, y, z], dtype=float),
                }
            )
    if not atoms:
        raise ValueError(f"No ATOM/HETATM records found in {path}")
    return atoms


def _match_protein_atoms(
    apo_atoms: list[dict[str, Any]],
    holo_atoms: list[dict[str, Any]],
    lig_resname: str,
) -> tuple[list[dict[str, Any]], np.ndarray, np.ndarray]:
    """Match shared non-water, non-ligand protein atoms between apo and holo PDBs."""
    skip_res = WATER_RESNAMES | {lig_resname, "CWT", "DUM"}

    def _index_atoms(atom_list: list[dict[str, Any]]) -> dict[tuple[str, int, str, str, int], dict[str, Any]]:
        counts: dict[tuple[str, int, str, str], int] = {}
        indexed: dict[tuple[str, int, str, str, int], dict[str, Any]] = {}
        for a in atom_list:
            if a["resname"] in skip_res:
                continue
            base_key = (a["chain"], a["resseq"], a["resname"], a["name"])
            occ = counts.get(base_key, 0)
            counts[base_key] = occ + 1
            indexed[(*base_key, occ)] = a
        return indexed

    apo_map = _index_atoms(apo_atoms)
    holo_map = _index_atoms(holo_atoms)

    shared_keys = [k for k in apo_map if k in holo_map]
    # Fallback without chain ID if chain labels were stripped on one structure
    if not shared_keys:
        apo_no_chain: dict[tuple[int, str, str, int], dict[str, Any]] = {}
        holo_no_chain: dict[tuple[int, str, str, int], dict[str, Any]] = {}
        for (_, rseq, rname, aname, occ), val in apo_map.items():
            apo_no_chain[(rseq, rname, aname, occ)] = val
        for (_, rseq, rname, aname, occ), val in holo_map.items():
            holo_no_chain[(rseq, rname, aname, occ)] = val
        shared_nc = [k for k in apo_no_chain if k in holo_no_chain]
        if not shared_nc:
            raise ValueError("No matching protein atoms found between apo and holo PDBs")
        meta = [apo_no_chain[k] for k in shared_nc]
        apo_xyz = np.asarray([apo_no_chain[k]["xyz"] for k in shared_nc], dtype=float)
        holo_xyz = np.asarray([holo_no_chain[k]["xyz"] for k in shared_nc], dtype=float)
        return meta, apo_xyz, holo_xyz

    meta = [apo_map[k] for k in shared_keys]
    apo_xyz = np.asarray([apo_map[k]["xyz"] for k in shared_keys], dtype=float)
    holo_xyz = np.asarray([holo_map[k]["xyz"] for k in shared_keys], dtype=float)
    return meta, apo_xyz, holo_xyz


def check_sbc_outer_consistency(
    apo_pdb: str | Path,
    holo_pdb: str | Path,
    center: Sequence[float],
    r_free: float,
    tol_A: float = 0.25,
    lig_resname: str = "LIG",
    raise_on_mismatch: bool = False,
) -> dict[str, Any]:
    """Verify frozen/excluded outer protein atoms (``r > r_free``) match between apo and holo spheres.

    In Q spherical boundary condition (SBC) simulations, atoms outside ``r_free``
    (or restrained/excluded outer shell) remain fixed across apo and holo trajectories,
    providing a common laboratory reference frame for superposition.

    Args:
        apo_pdb: Path to apo protein/sphere PDB file.
        holo_pdb: Path to holo complex/sphere PDB file.
        center: Sphere center ``(x, y, z)`` in Angstrom.
        r_free: Mobile inner-sphere radius in Angstrom; atoms with ``r > r_free`` are checked.
        tol_A: Maximum allowed displacement in Angstrom before flagging/raising.
        lig_resname: Ligand residue name to exclude from protein comparison.
        raise_on_mismatch: If True, raise ``ValueError`` when max deviation exceeds ``tol_A``.

    Returns:
        Dictionary with ``consistent``, ``flagged``, ``n_outer_atoms``, ``max_deviation_A``,
        ``rmsd_A``, ``tol_A``, and up to 20 ``mismatched_atoms`` details.
    """
    if r_free < 0 or not np.isfinite(r_free):
        raise ValueError(f"r_free must be non-negative and finite, got {r_free}")
    if tol_A <= 0 or not np.isfinite(tol_A):
        raise ValueError(f"tol_A must be positive and finite, got {tol_A}")
    center_arr = np.asarray(center, dtype=float)
    if center_arr.shape != (3,):
        raise ValueError(f"center must have shape (3,), got {center_arr.shape}")

    apo_atoms = _parse_pdb_atoms_minimal(apo_pdb)
    holo_atoms = _parse_pdb_atoms_minimal(holo_pdb)
    meta, apo_xyz, holo_xyz = _match_protein_atoms(apo_atoms, holo_atoms, lig_resname=lig_resname)

    r_apo = np.linalg.norm(apo_xyz - center_arr, axis=-1)
    outer_mask = r_apo > float(r_free)

    n_outer = int(np.sum(outer_mask))
    if n_outer == 0:
        return {
            "consistent": True,
            "flagged": False,
            "n_outer_atoms": 0,
            "max_deviation_A": 0.0,
            "rmsd_A": 0.0,
            "tol_A": float(tol_A),
            "mismatched_atoms": [],
        }

    dists = np.linalg.norm(apo_xyz[outer_mask] - holo_xyz[outer_mask], axis=-1)
    max_dev = float(np.max(dists))
    rmsd = float(np.sqrt(np.mean(dists**2)))
    consistent = bool(max_dev <= float(tol_A))

    outer_indices = np.flatnonzero(outer_mask)
    bad_order = np.argsort(-dists)
    mismatched: list[dict[str, Any]] = []
    for k in bad_order:
        if dists[k] <= float(tol_A) or len(mismatched) >= 20:
            break
        atom = meta[int(outer_indices[k])]
        mismatched.append(
            {
                "serial": int(atom["serial"]),
                "name": atom["name"],
                "resname": atom["resname"],
                "resseq": int(atom["resseq"]),
                "deviation_A": float(dists[k]),
            }
        )

    if not consistent and raise_on_mismatch:
        raise ValueError(
            f"SBC outer-sphere mismatch: max deviation {max_dev:.4f} A > tol_A={tol_A:.4f} A "
            f"across {n_outer} outer protein atoms"
        )

    return {
        "consistent": consistent,
        "flagged": not consistent,
        "n_outer_atoms": n_outer,
        "max_deviation_A": max_dev,
        "rmsd_A": rmsd,
        "tol_A": float(tol_A),
        "mismatched_atoms": mismatched,
    }


def kabsch_align(
    mobile_xyz: np.ndarray,
    ref_xyz: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Compute exact Kabsch SVD rigid-body alignment mapping ``mobile_xyz`` onto ``ref_xyz``.

    Finds proper rotation ``R`` (``det(R) = +1``) and translation ``t`` minimizing RMSD of
    ``mobile_xyz @ R.T + t`` against ``ref_xyz``.

    Args:
        mobile_xyz: Coordinates of shape ``(N, 3)`` to align.
        ref_xyz: Reference coordinates of shape ``(N, 3)``.

    Returns:
        ``(R, t, rmsd)`` where ``R`` has shape ``(3, 3)``, ``t`` has shape ``(3,)``,
        and ``rmsd`` is the post-alignment RMSD in Angstrom.
    """
    mob = np.asarray(mobile_xyz, dtype=float)
    ref = np.asarray(ref_xyz, dtype=float)
    if mob.ndim != 2 or mob.shape[1] != 3:
        raise ValueError(f"mobile_xyz must have shape (N, 3), got {mob.shape}")
    if ref.shape != mob.shape:
        raise ValueError(f"ref_xyz shape {ref.shape} does not match mobile_xyz shape {mob.shape}")
    if mob.shape[0] == 0:
        raise ValueError("kabsch_align requires at least 1 coordinate pair")
    if not (np.isfinite(mob).all() and np.isfinite(ref).all()):
        raise ValueError("Non-finite coordinates passed to kabsch_align")

    c_mob = np.mean(mob, axis=0)
    c_ref = np.mean(ref, axis=0)
    p = mob - c_mob
    q = ref - c_ref

    h = p.T @ q
    u, _, vt = np.linalg.svd(h)
    d = 1.0 if np.linalg.det(vt.T @ u.T) >= 0.0 else -1.0
    r_mat = vt.T @ np.diag([1.0, 1.0, d]) @ u.T
    t_vec = c_ref - (c_mob @ r_mat.T)

    aligned = mob @ r_mat.T + t_vec
    rmsd = float(np.sqrt(np.mean(np.sum((aligned - ref) ** 2, axis=-1))))
    return r_mat, t_vec, rmsd


def apply_rigid_transform(xyz: np.ndarray, r_mat: np.ndarray, t_vec: np.ndarray) -> np.ndarray:
    """Apply Kabsch rotation ``r_mat`` and translation ``t_vec`` to ``xyz`` of shape ``(N, 3)``."""
    arr = np.asarray(xyz, dtype=float)
    return arr @ np.asarray(r_mat, dtype=float).T + np.asarray(t_vec, dtype=float)


def superpose_decoupled_frame(
    apo_xyz: np.ndarray,
    holo_xyz: np.ndarray,
    lig_decoupled_xyz: np.ndarray,
    ca_indices: Sequence[int] | tuple[Sequence[int], Sequence[int]],
    holo_lig_heavy_indices: Sequence[int],
    lig_heavy_indices: Sequence[int],
    center: Sequence[float],
    r_free: float,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Superpose a decoupled water-leg ligand onto an apo frame via aligned holo coordinates.

    Two-step Khalak et al. (2021) alignment:
      1. Align ``holo_xyz`` onto ``apo_xyz`` using inner-sphere (``r <= r_free``) protein CA atoms.
      2. Align ``lig_decoupled_xyz`` onto the aligned holo ligand heavy atoms.

    Args:
        apo_xyz: Apo coordinates ``(N_apo, 3)``.
        holo_xyz: Holo coordinates ``(N_holo, 3)``.
        lig_decoupled_xyz: Decoupled ligand coordinates ``(N_lig, 3)``.
        ca_indices: 0-based protein CA indices shared by apo and holo, or a 2-tuple
            ``(apo_ca_indices, holo_ca_indices)``.
        holo_lig_heavy_indices: 0-based ligand heavy-atom indices in ``holo_xyz``.
        lig_heavy_indices: 0-based ligand heavy-atom indices in ``lig_decoupled_xyz``.
        center: Spherical boundary center ``(x, y, z)``.
        r_free: Inner-sphere radius in Angstrom for CA selection.

    Returns:
        ``(apo_xyz_out, superposed_lig_xyz, rmsds)`` where ``rmsds`` contains
        ``ca_rmsd_A``, ``lig_rmsd_A``, and ``n_inner_ca``.
    """
    apo = np.asarray(apo_xyz, dtype=float)
    holo = np.asarray(holo_xyz, dtype=float)
    lig_dec = np.asarray(lig_decoupled_xyz, dtype=float)
    center_arr = np.asarray(center, dtype=float)
    if center_arr.shape != (3,):
        raise ValueError(f"center must have shape (3,), got {center_arr.shape}")

    if (
        isinstance(ca_indices, tuple)
        and len(ca_indices) == 2
        and isinstance(ca_indices[0], (Sequence, np.ndarray))
        and isinstance(ca_indices[1], (Sequence, np.ndarray))
    ):
        apo_ca_idx = np.asarray(ca_indices[0], dtype=int)
        holo_ca_idx = np.asarray(ca_indices[1], dtype=int)
    else:
        apo_ca_idx = np.asarray(ca_indices, dtype=int)
        holo_ca_idx = apo_ca_idx

    if apo_ca_idx.shape != holo_ca_idx.shape or apo_ca_idx.size == 0:
        raise ValueError("ca_indices must provide matching non-empty apo and holo CA index arrays")

    inner_mask = np.linalg.norm(apo[apo_ca_idx] - center_arr, axis=-1) <= float(r_free)
    if int(np.sum(inner_mask)) < 3:
        raise ValueError(
            f"Need at least 3 inner-sphere CA atoms within r_free={r_free} A, got {int(np.sum(inner_mask))}"
        )

    r_prot, t_prot, ca_rmsd = kabsch_align(holo[holo_ca_idx[inner_mask]], apo[apo_ca_idx[inner_mask]])
    holo_aligned = apply_rigid_transform(holo, r_prot, t_prot)

    h_lig_idx = np.asarray(holo_lig_heavy_indices, dtype=int)
    l_lig_idx = np.asarray(lig_heavy_indices, dtype=int)
    if h_lig_idx.shape != l_lig_idx.shape or h_lig_idx.size < 3:
        raise ValueError("holo_lig_heavy_indices and lig_heavy_indices must have equal length >= 3")

    r_lig, t_lig, lig_rmsd = kabsch_align(lig_dec[l_lig_idx], holo_aligned[h_lig_idx])
    superposed_lig = apply_rigid_transform(lig_dec, r_lig, t_lig)

    rmsds = {
        "ca_rmsd_A": float(ca_rmsd),
        "lig_rmsd_A": float(lig_rmsd),
        "n_inner_ca": int(np.sum(inner_mask)),
    }
    return apo.copy(), superposed_lig, rmsds


def _wrap_diff_rad(angle_deg: np.ndarray, ref_deg: float) -> np.ndarray:
    diff_deg = ((angle_deg - ref_deg + 180.0) % 360.0) - 180.0
    return np.radians(diff_deg)


def _boresch_energy_from_coords(coords: np.ndarray, params: BoreschParams) -> np.ndarray:
    """Evaluate 6-DOF harmonic Boresch restraint energy (kcal/mol) from internal coordinates."""
    arr = np.asarray(coords, dtype=float)
    single = arr.ndim == 1
    if single:
        arr = arr[None, :]
    dr = arr[:, 0] - params.r0
    dtha = np.radians(arr[:, 1] - params.thA0_deg)
    dthb = np.radians(arr[:, 2] - params.thB0_deg)
    dpha = _wrap_diff_rad(arr[:, 3], params.phA0_deg)
    dphb = _wrap_diff_rad(arr[:, 4], params.phB0_deg)
    dphc = _wrap_diff_rad(arr[:, 5], params.phC0_deg)
    u = 0.5 * (
        params.kr * dr**2
        + params.kthA * dtha**2
        + params.kthB * dthb**2
        + params.kphA * dpha**2
        + params.kphB * dphb**2
        + params.kphC * dphc**2
    )
    return u[0] if single else u


def posthoc_decorrelation_correction(
    boresch_params: BoreschParams,
    decoupled_coords_list: Sequence[np.ndarray] | np.ndarray,
    work_rev_raw: Sequence[float] | np.ndarray,
    temperature: float = 298.15,
    one_based: bool | None = None,
    anchor_indices: Sequence[int] | None = None,
) -> dict[str, Any]:
    """Compute Khalak et al. (2021, sec. 5.1) post-hoc Boresch decorrelation correction.

    Evaluates exact Boresch restraint energy ``U_Boresch(x_i)`` on each superposed decoupled
    starting frame via ``restraint_math.compute_boresch_coords``, computes importance
    reweighting weights ``w_i ~ exp(-beta * U_Boresch(x_i))`` and the Zwanzig work shift
    ``U_Boresch(x_i) - dF_insert``, and compares against the exact analytical/Boltzmann
    reference (``<U_Boresch>_Boltz = 3 * k_B * T`` and ``analytical_dg_restr``).

    Args:
        boresch_params: 6-DOF Boresch restraint parameters.
        decoupled_coords_list: Sequence or ``(N, M, 3)`` array of superposed decoupled frames.
        work_rev_raw: Raw reverse switching work values (kcal/mol) of length ``N``.
        temperature: Temperature in Kelvin.
        one_based: Whether anchor indices are 1-based; auto-detected if None.
        anchor_indices: Optional 6-element override for ``(iA, iB, iC, ia, ib, ic)``.

    Returns:
        Dictionary containing ``boresch_energies_kcal``, ``weights``, ``work_rev_shifted_kcal``,
        ``dg_insert_zwanzig_kcal``, ``dg_rev_jarzynski_raw_kcal``,
        ``dg_rev_jarzynski_corrected_kcal``, ``dg_shift_kcal``,
        ``mean_boresch_energy_kcal``, ``analytical_equipartition_energy_kcal``,
        ``analytical_dg_restr_kcal``, and ``effective_sample_size``.
    """
    if temperature <= 0 or not np.isfinite(temperature):
        raise ValueError(f"temperature must be positive and finite, got {temperature}")
    wr = np.asarray(work_rev_raw, dtype=float).ravel()
    frames = [np.asarray(f, dtype=float) for f in decoupled_coords_list]
    if len(frames) == 0 or wr.size == 0:
        raise ValueError("decoupled_coords_list and work_rev_raw must be non-empty")
    if len(frames) != wr.size:
        raise ValueError(
            f"Frame count ({len(frames)}) does not match work_rev_raw length ({wr.size})"
        )

    idx = tuple(
        anchor_indices
        if anchor_indices is not None
        else (
            boresch_params.iA,
            boresch_params.iB,
            boresch_params.iC,
            boresch_params.ia,
            boresch_params.ib,
            boresch_params.ic,
        )
    )
    if one_based is None:
        use_one_based = (0 not in idx) and (max(idx) <= frames[0].shape[0])
    else:
        use_one_based = bool(one_based)

    dofs = np.vstack([compute_boresch_coords(frame, idx, one_based=use_one_based) for frame in frames])
    u_boresch = _boresch_energy_from_coords(dofs, boresch_params)

    kt = KB_KCAL * float(temperature)
    beta = 1.0 / kt

    # Importance weights w_i = exp(-beta * U_i) / sum_j exp(-beta * U_j)
    log_w_unnorm = -beta * u_boresch
    log_z = float(np.logaddexp.reduce(log_w_unnorm))
    log_w = log_w_unnorm - log_z
    weights = np.exp(log_w)

    # Zwanzig free energy to insert restraint on the starting distribution: -kT ln <exp(-beta U)>
    dg_insert = float(-kt * (log_z - np.log(float(u_boresch.size))))

    # Reverse Jarzynski free energies (in forward 0->1 sign convention: +kT ln <exp(-beta W_rev)>)
    log_mean_exp_raw = float(np.logaddexp.reduce(-beta * wr) - np.log(float(wr.size)))
    dg_rev_jar_raw = float(kt * log_mean_exp_raw)

    log_weighted_exp_corr = float(np.logaddexp.reduce(log_w - beta * wr))
    dg_rev_jar_corr = float(kt * log_weighted_exp_corr)
    dg_shift = float(dg_rev_jar_corr - dg_rev_jar_raw)

    # Shifted reverse work array whose unweighted Jarzynski average matches dg_rev_jar_corr
    work_rev_shifted = wr + u_boresch - dg_insert

    ess = float(1.0 / np.sum(weights**2))
    dg_ana_restr = analytical_dg_restr(boresch_params, temperature=temperature)
    equipartition_ref = 3.0 * kt  # 6 harmonic DOFs -> (6/2) * k_B * T

    return {
        "n_frames": int(wr.size),
        "temperature_K": float(temperature),
        "dofs": dofs,
        "boresch_energies_kcal": u_boresch,
        "mean_boresch_energy_kcal": float(np.mean(u_boresch)),
        "weighted_mean_boresch_energy_kcal": float(np.sum(weights * u_boresch)),
        "analytical_equipartition_energy_kcal": float(equipartition_ref),
        "equipartition_deviation_kcal": float(np.mean(u_boresch) - equipartition_ref),
        "analytical_dg_restr_kcal": float(dg_ana_restr),
        "dg_insert_zwanzig_kcal": dg_insert,
        "weights": weights,
        "effective_sample_size": ess,
        "ess_fraction": float(ess / wr.size),
        "work_rev_raw_kcal": wr,
        "work_rev_shifted_kcal": work_rev_shifted,
        "dg_rev_jarzynski_raw_kcal": dg_rev_jar_raw,
        "dg_rev_jarzynski_corrected_kcal": dg_rev_jar_corr,
        "dg_shift_kcal": dg_shift,
    }


def _sample_radial_exact(
    r0: float,
    kr: float,
    beta: float,
    n_samples: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Exact rejection sampler for p(r) ~ r^2 * exp(-0.5 * beta * kr * (r - r0)^2) on r > 0."""
    sigma = 1.0 / np.sqrt(beta * kr)
    # Envelope: q(x) = N(0, 2 * sigma^2), where x = (r - r0) / sigma -> ratio = (r0 + sigma*x)^2 * exp(-x^2 / 4)
    # Maximum for r > 0 occurs at sigma*x^2 + r0*x - 4*sigma = 0
    x_star = (-r0 + np.sqrt(r0**2 + 16.0 * sigma**2)) / (2.0 * sigma)
    max_ratio = ((r0 + sigma * x_star) ** 2) * np.exp(-0.25 * x_star**2)

    out: list[np.ndarray] = []
    collected = 0
    batch = max(256, int(n_samples * 2))
    while collected < n_samples:
        x = rng.normal(0.0, np.sqrt(2.0), size=batch)
        r = r0 + sigma * x
        valid = r > 0.0
        ratio = np.zeros_like(r)
        ratio[valid] = (r[valid] ** 2) * np.exp(-0.25 * x[valid] ** 2)
        acc = valid & (rng.uniform(0.0, 1.0, size=batch) * max_ratio <= ratio)
        kept = r[acc]
        out.append(kept)
        collected += kept.size
    return np.concatenate(out)[:n_samples]


def _sample_angle_exact(
    th0_rad: float,
    kth: float,
    beta: float,
    n_samples: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Exact rejection sampler for p(th) ~ sin(th) * exp(-0.5 * beta * kth * (th - th0)^2) on (0, pi)."""
    sigma = 1.0 / np.sqrt(beta * kth)
    out: list[np.ndarray] = []
    collected = 0
    batch = max(256, int(n_samples * 2 / max(0.05, np.sin(th0_rad))))
    while collected < n_samples:
        th = rng.normal(th0_rad, sigma, size=batch)
        valid = (th > 0.0) & (th < np.pi)
        acc = np.zeros(batch, dtype=bool)
        acc[valid] = rng.uniform(0.0, 1.0, size=int(np.sum(valid))) <= np.sin(th[valid])
        kept = th[acc]
        out.append(kept)
        collected += kept.size
    return np.concatenate(out)[:n_samples]


def _sample_dihedral_exact(
    ph0_rad: float,
    kph: float,
    beta: float,
    n_samples: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Exact rejection sampler for wrapped dihedral distribution on [-pi, pi)."""
    sigma = 1.0 / np.sqrt(beta * kph)
    out: list[np.ndarray] = []
    collected = 0
    batch = max(256, int(n_samples * 1.2))
    while collected < n_samples:
        dph = rng.normal(0.0, sigma, size=batch)
        kept = dph[np.abs(dph) <= np.pi]
        out.append(kept)
        collected += kept.size
    delta = np.concatenate(out)[:n_samples]
    return ((ph0_rad + delta + np.pi) % (2.0 * np.pi)) - np.pi


def _nerf_place_atom(
    p1: np.ndarray,
    p2: np.ndarray,
    p3: np.ndarray,
    bond_len: float,
    angle_rad: float,
    dihedral_rad: float,
) -> np.ndarray:
    """Place atom ``p4`` via NeRF so ``|p4-p3|=bond_len``, ``angle(p2,p3,p4)=angle_rad``,
    and ``dihedral(p1,p2,p3,p4)=dihedral_rad`` (IUPAC convention).
    """
    b2 = p3 - p2
    e1 = b2 / np.linalg.norm(b2)
    b1 = p2 - p1
    n1 = np.cross(b1, e1)
    n1_norm = np.linalg.norm(n1)
    if n1_norm < 1e-12:
        raise ValueError("Collinear reference triple (p1, p2, p3) encountered during NeRF placement")
    e3 = n1 / n1_norm
    e2 = np.cross(e3, e1)

    d_vec = bond_len * (
        -np.cos(angle_rad) * e1
        + np.sin(angle_rad) * np.cos(dihedral_rad) * e2
        + np.sin(angle_rad) * np.sin(dihedral_rad) * e3
    )
    return p3 + d_vec


def _resolve_lig_anchor_indices(
    params: BoreschParams,
    n_lig: int,
    lig_anchor_indices: Sequence[int] | None,
) -> tuple[int, int, int]:
    if lig_anchor_indices is not None:
        if len(lig_anchor_indices) != 3:
            raise ValueError(f"Expected 3 lig_anchor_indices, got {len(lig_anchor_indices)}")
        idx = tuple(int(i) for i in lig_anchor_indices)
        if any(i < 0 or i >= n_lig for i in idx):
            raise IndexError(f"lig_anchor_indices {idx} out of bounds for N_lig={n_lig}")
        return idx

    raw = (int(params.ia), int(params.ib), int(params.ic))
    if 0 not in raw and max(raw) <= n_lig:
        return (raw[0] - 1, raw[1] - 1, raw[2] - 1)
    if min(raw) >= 0 and max(raw) < n_lig:
        return raw
    if n_lig >= 3:
        return (0, 1, 2)
    raise ValueError(f"Ligand conformer must contain at least 3 atoms, got {n_lig}")


def apriori_boresch_sample_reweight(
    boresch_params: BoreschParams,
    lig_conformer_xyz: np.ndarray,
    apo_anchor_xyz: np.ndarray,
    n_samples: int,
    temperature: float = 298.15,
    rng: np.random.Generator | None = None,
    lig_anchor_indices: Sequence[int] | None = None,
) -> dict[str, Any]:
    """Boltzmann-sample 6 Boresch DOFs and reconstruct exact 3D ligand poses relative to apo anchors.

    Samples ``(r, theta_A, theta_B, phi_A, phi_B, phi_C)`` from the exact Boresch-restrained
    distribution including the spherical/Euler Jacobian ``r^2 sin(theta_A) sin(theta_B)``,
    reconstructs each 3D ligand pose relative to apo anchors ``(A, B, C)``, and verifies
    internal coordinates via ``restraint_math.compute_boresch_coords``.

    Args:
        boresch_params: 6-DOF Boresch restraint parameters.
        lig_conformer_xyz: Ligand conformer ``(N_lig, 3)`` or conformer pool ``(K, N_lig, 3)``.
        apo_anchor_xyz: Apo protein anchor coordinates ``(3, 3)`` ordered ``[pA, pB, pC]``.
        n_samples: Number of Boltzmann poses to generate.
        temperature: Temperature in Kelvin.
        rng: Optional NumPy random generator.
        lig_anchor_indices: Optional 0-based ``(ia, ib, ic)`` indices within ``lig_conformer_xyz``.

    Returns:
        Dictionary with ``poses_xyz`` ``(n_samples, N_lig, 3)``, ``sampled_dofs``,
        ``reconstructed_dofs``, ``boresch_energies_kcal``, ``weights``, ``jacobian``,
        ``max_dof_reconstruction_error``, and ``analytical_dg_restr_kcal``.
    """
    if n_samples < 1:
        raise ValueError(f"n_samples must be >= 1, got {n_samples}")
    if temperature <= 0 or not np.isfinite(temperature):
        raise ValueError(f"temperature must be positive and finite, got {temperature}")

    anchors = np.asarray(apo_anchor_xyz, dtype=float)
    if anchors.shape != (3, 3):
        raise ValueError(f"apo_anchor_xyz must have shape (3, 3) for [pA, pB, pC], got {anchors.shape}")
    p_a, p_b, p_c = anchors[0], anchors[1], anchors[2]

    conf_arr = np.asarray(lig_conformer_xyz, dtype=float)
    if conf_arr.ndim == 2:
        conf_pool = conf_arr[None, :, :]
    elif conf_arr.ndim == 3:
        conf_pool = conf_arr
    else:
        raise ValueError(f"lig_conformer_xyz must have shape (N_lig, 3) or (K, N_lig, 3), got {conf_arr.shape}")
    if conf_pool.shape[2] != 3:
        raise ValueError(f"Expected 3D coordinates, got shape {conf_arr.shape}")

    n_conf, n_lig, _ = conf_pool.shape
    la, lb, lc = _resolve_lig_anchor_indices(boresch_params, n_lig, lig_anchor_indices)

    gen = rng if rng is not None else np.random.default_rng()
    kt = KB_KCAL * float(temperature)
    beta = 1.0 / kt

    r_s = _sample_radial_exact(boresch_params.r0, boresch_params.kr, beta, n_samples, gen)
    tha_s = _sample_angle_exact(np.radians(boresch_params.thA0_deg), boresch_params.kthA, beta, n_samples, gen)
    thb_s = _sample_angle_exact(np.radians(boresch_params.thB0_deg), boresch_params.kthB, beta, n_samples, gen)
    pha_s = _sample_dihedral_exact(np.radians(boresch_params.phA0_deg), boresch_params.kphA, beta, n_samples, gen)
    phb_s = _sample_dihedral_exact(np.radians(boresch_params.phB0_deg), boresch_params.kphB, beta, n_samples, gen)
    phc_s = _sample_dihedral_exact(np.radians(boresch_params.phC0_deg), boresch_params.kphC, beta, n_samples, gen)

    sampled_dofs = np.stack(
        [
            r_s,
            np.degrees(tha_s),
            np.degrees(thb_s),
            np.degrees(pha_s),
            np.degrees(phb_s),
            np.degrees(phc_s),
        ],
        axis=-1,
    )

    conf_choices = gen.integers(0, n_conf, size=n_samples) if n_conf > 1 else np.zeros(n_samples, dtype=int)
    poses = np.empty((n_samples, n_lig, 3), dtype=float)
    recon_dofs = np.empty((n_samples, 6), dtype=float)

    for i in range(n_samples):
        conf = conf_pool[int(conf_choices[i])]
        qa, qb, qc = conf[la], conf[lb], conf[lc]
        d_ab = float(np.linalg.norm(qb - qa))
        d_bc = float(np.linalg.norm(qc - qb))
        v_ba = qa - qb
        v_bc = qc - qb
        cos_abc = float(np.dot(v_ba, v_bc) / (np.linalg.norm(v_ba) * np.linalg.norm(v_bc)))
        th_abc = float(np.arccos(np.clip(cos_abc, -1.0, 1.0)))

        pa_pos = _nerf_place_atom(p_c, p_b, p_a, float(r_s[i]), float(tha_s[i]), float(pha_s[i]))
        pb_pos = _nerf_place_atom(p_b, p_a, pa_pos, d_ab, float(thb_s[i]), float(phb_s[i]))
        pc_pos = _nerf_place_atom(p_a, pa_pos, pb_pos, d_bc, th_abc, float(phc_s[i]))

        r_mat, t_vec, _ = kabsch_align(np.vstack([qa, qb, qc]), np.vstack([pa_pos, pb_pos, pc_pos]))
        pose = apply_rigid_transform(conf, r_mat, t_vec)
        poses[i] = pose

        combined = np.vstack([p_a, p_b, p_c, pose])
        recon_dofs[i] = compute_boresch_coords(combined, (0, 1, 2, 3 + la, 3 + lb, 3 + lc), one_based=False)

    # Compute periodic angular error across all 6 DOFs
    diff = recon_dofs - sampled_dofs
    diff[:, 3:] = ((diff[:, 3:] + 180.0) % 360.0) - 180.0
    max_err = float(np.max(np.abs(diff)))

    u_boresch = _boresch_energy_from_coords(sampled_dofs, boresch_params)
    jacobian = (r_s**2) * np.sin(tha_s) * np.sin(thb_s)
    weights = np.full(n_samples, 1.0 / float(n_samples), dtype=float)

    return {
        "n_samples": int(n_samples),
        "temperature_K": float(temperature),
        "poses_xyz": poses,
        "sampled_dofs": sampled_dofs,
        "reconstructed_dofs": recon_dofs,
        "max_dof_reconstruction_error": max_err,
        "boresch_energies_kcal": u_boresch,
        "mean_boresch_energy_kcal": float(np.mean(u_boresch)),
        "analytical_equipartition_energy_kcal": float(3.0 * kt),
        "jacobian": jacobian,
        "weights": weights,
        "analytical_dg_restr_kcal": float(analytical_dg_restr(boresch_params, temperature=temperature)),
    }
