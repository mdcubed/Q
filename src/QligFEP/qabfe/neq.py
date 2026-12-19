"""Non-equilibrium Thermodynamic Integration (NEQ-TI) ABFE setup, estimators, and analysis.

Implements the Q6 ``[neq_abfe]`` fast-switching ABFE workflow:
  - `.work` file parser (`parse_neq_work_file`) matching ``# Q_NEQ_ABFE_WORK_V1``
  - Hahn & Then (2009) / Gapsys et al. (2021) overlap & convergence (`hahn_then_overlap`)
  - Crooks fluctuation-theorem slope diagnostic (`fit_crooks_slope`, `crooks_slope_diagnostic`)
  - Bidirectional Crooks/BAR + Jarzynski + CGI estimator (`solve_crooks_bar`)
  - Complete NEQ-TI ABFE & hydration setup (`QNEQABFEConfig`, `QNEQABFESetup`) with
    ``[neq_abfe]`` schedules, ``decouple_only on``, ``[boresch_restraints]``,
    ``coion``/``pb`` charge corrections, snapshot extraction script, and ILFGrid
    embarrassingly parallel serial-``qdyn`` Slurm array scripts
  - Full cycle aggregator & QC analyzer (`analyze_neq_abfe`)
"""

from __future__ import annotations

import json
import math
import os
import stat
import struct
import subprocess
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np
from scipy.special import logsumexp
from scipy.stats import gaussian_kde

from ..forcefields.registry import default_forcefield, get_forcefield
from ..forcefields.water_models import get_water_model
from ..IO import get_force_field_paths
from ..logger import logger
from ..pdb_utils import pdb_parse_out
from ..settings.settings import CLUSTER_DICT, format_slurm_time_block
from .analysis import solve_bar
from .anchors import select_boresch_anchors
from .charge_correction import (
    APBS_BIN,
    BORN_DIELECTRIC_DEFAULT,
    WATER_RESNAMES,
    _fmt_cwt_float,
    analytical_born_sphere,
    build_coion_water_leg_position,
    compute_coion_shell_water_fraction,
    compute_pb_outer_sphere_correction,
    count_lipid_atoms_in_sphere,
    detect_cysbonds,
    detect_membrane_slab,
    extract_engine_born_params,
    extract_interior_solute_pqr,
    extract_offxml_sha256,
    extract_protein_and_lipid_coords,
    has_membrane_lipids,
    is_heavy_atom_record,
    neutralize_sphere_boundary_titrate,
    parse_ff_lib_residues,
    parse_ff_prm_switch_atoms,
    parse_membrane_slab_override,
    place_sphere_counterions,
    resolve_apbs_bin,
    resolve_born_dielectric,
    select_coion_env_restraint_atoms,
    select_coion_water,
    select_shell_safe_coion_water,
    write_cwt_parameters,
)
from .setup import (
    TIMESTEP_FS,
    VALID_GCMC_STAGES,
    default_polarization_window_steps,
    pad_ghost_waters_pdb,
    render_scratch_enter,
    render_scratch_preamble,
    render_scratch_sync,
    resolve_eq_stage_md_params,
    resolve_gcmc_water_model,
    validate_gcmc_options,
    validate_polarization_window_steps,
    validate_thermostat_options,
    validate_timestep_and_perf,
)
from ..templates.md_template import derive_window_seed, format_gcmc_section
from .restraint_math import (
    KB_KCAL,
    BoreschParams,
    analytical_dg_restr,
    ligand_symmetry_correction,
    ligand_symmetry_number,
    resolve_ligand_symmetry,
    resolve_posthoc_project_symmetry,
    symmetry_correction_kcal,
)
from .setup import _merge_prm_files, _parse_lib_atoms, _parse_pdb_coords
from .superposition import posthoc_decorrelation_correction

DEFAULT_OVERLAP_THRESHOLD = 0.15
DEFAULT_HAHN_THEN_A_THRESHOLD = 0.15


def parse_neq_work_file(work_path: str | Path, strict: bool = True) -> dict[str, Any]:
    """Parse a Q6 ``[neq_abfe]`` ``.work`` output file.

    Expected format (``# Q_NEQ_ABFE_WORK_V1``):
      - Header comment lines starting with ``#`` (including ``# direction <forward|reverse>``)
      - Data rows: ``step u lam_restr lam_elec lam_vdw dW W_total``
      - Final line: ``# FINAL_WORK <float>`` (kcal/mol)

    Args:
        work_path: Path to `.work` file.
        strict: If True, raise ``ValueError`` if ``# FINAL_WORK`` or data rows are missing.

    Returns:
        Dictionary with ``version``, ``direction``, ``final_work_kcal``, ``n_points``,
        and NumPy arrays ``step``, ``u``, ``lam_restr``, ``lam_elec``, ``lam_vdw``,
        ``dW``, ``W_total``.
    """
    path = Path(work_path)
    if not path.exists():
        raise FileNotFoundError(f"NEQ work file not found: {path}")

    version: str | None = None
    direction: str | None = None
    final_work: float | None = None
    rows: list[list[float]] = []

    for raw in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith("#"):
            body = line.lstrip("#").strip()
            if body.startswith("Q_NEQ_ABFE_WORK"):
                version = body.split()[0]
            elif body.lower().startswith("direction"):
                parts = body.split()
                if len(parts) >= 2:
                    direction = parts[1].lower()
            elif body.upper().startswith("FINAL_WORK"):
                parts = body.split()
                if len(parts) >= 2:
                    try:
                        final_work = float(parts[1])
                    except ValueError as exc:
                        if strict:
                            raise ValueError(f"Invalid FINAL_WORK value in {path}: {line}") from exc
            continue
        if line.startswith("!"):
            continue
        parts = line.split()
        if len(parts) < 7:
            continue
        try:
            vals = [float(tok) for tok in parts[:7]]
        except ValueError:
            continue
        rows.append(vals)

    if strict and final_work is None:
        raise ValueError(f"Missing '# FINAL_WORK <float>' in {path} (incomplete switch)")
    if final_work is not None and not np.isfinite(final_work):
        raise ValueError(f"Non-finite FINAL_WORK in {path}: {final_work}")
    if strict and not rows:
        raise ValueError(f"No data rows parsed from {path}")

    arr = np.asarray(rows, dtype=float) if rows else np.empty((0, 7), dtype=float)
    if final_work is None and arr.shape[0] > 0:
        final_work = float(arr[-1, 6])

    return {
        "path": str(path),
        "version": version or "Q_NEQ_ABFE_WORK_V1",
        "direction": direction,
        "final_work_kcal": float(final_work) if final_work is not None else float("nan"),
        "n_points": int(arr.shape[0]),
        "step": arr[:, 0].astype(int) if arr.shape[0] else np.empty(0, dtype=int),
        "u": arr[:, 1],
        "lam_restr": arr[:, 2],
        "lam_elec": arr[:, 3],
        "lam_vdw": arr[:, 4],
        "dW": arr[:, 5],
        "W_total": arr[:, 6],
    }


def _trapezoid(y: np.ndarray, x: np.ndarray) -> float:
    fn = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
    return float(fn(y, x))


def hahn_then_overlap(
    w_fwd: Sequence[float] | np.ndarray,
    w_rev: Sequence[float] | np.ndarray,
    temperature: float = 298.15,
    overlap_threshold: float = DEFAULT_OVERLAP_THRESHOLD,
    a_threshold: float = DEFAULT_HAHN_THEN_A_THRESHOLD,
    n_grid: int = 2000,
) -> dict[str, Any]:
    """Compute Hahn & Then (2009) / Gapsys et al. (2021) phase-space overlap & convergence.

    Evaluates:
      - Distribution overlap integral ``O = integral min(P_F(W), P_R(-W)) dW``
      - Hahn-Then (2009) harmonic overlap metric
        ``A = integral (P_F(W) * P_R(-W)) / (w_R * P_F(W) + w_F * P_R(-W)) dW``
        where ``w_F = N_F / (N_F + N_R)`` and ``w_R = N_R / (N_F + N_R)``
      - Mean dissipation ``W_diss = 0.5 * (<W_F> + <W_R>)``

    Flags ``extend_switching_time = True`` when ``overlap_O < overlap_threshold`` (default 0.15)
    or ``hahn_then_A < a_threshold`` (default 0.15).
    """
    if temperature <= 0 or not np.isfinite(temperature):
        raise ValueError(f"temperature must be positive and finite, got {temperature}")
    wf = np.asarray(w_fwd, dtype=float).ravel()
    wr = np.asarray(w_rev, dtype=float).ravel()
    if wf.size == 0 or wr.size == 0:
        raise ValueError("hahn_then_overlap requires non-empty forward and reverse work arrays")
    if not (np.isfinite(wf).all() and np.isfinite(wr).all()):
        raise ValueError("Non-finite work values encountered in hahn_then_overlap")

    wr_neg = -wr
    w_diss = 0.5 * (float(np.mean(wf)) + float(np.mean(wr)))

    if wf.size < 2 or wr_neg.size < 2 or np.ptp(wf) <= 1e-12 or np.ptp(wr_neg) <= 1e-12:
        overlap_o = 1.0 if np.allclose(wf.mean(), wr_neg.mean(), atol=1e-6) else 0.0
        hahn_a = overlap_o
    else:
        kde_f = gaussian_kde(wf)
        kde_r = gaussian_kde(wr_neg)
        pad = 3.0 * max(float(np.std(wf, ddof=1)), float(np.std(wr_neg, ddof=1)), 0.5)
        lo = min(float(wf.min()), float(wr_neg.min())) - pad
        hi = max(float(wf.max()), float(wr_neg.max())) + pad
        grid = np.linspace(lo, hi, int(n_grid))
        pf = np.maximum(kde_f(grid), 0.0)
        pr = np.maximum(kde_r(grid), 0.0)

        overlap_o = float(np.clip(_trapezoid(np.minimum(pf, pr), grid), 0.0, 1.0))

        n_tot = float(wf.size + wr.size)
        frac_f = float(wf.size) / n_tot
        frac_r = float(wr.size) / n_tot
        denom = frac_r * pf + frac_f * pr
        integrand_a = np.zeros_like(denom)
        np.divide(pf * pr, denom, out=integrand_a, where=denom > 1e-300)
        hahn_a = float(np.clip(_trapezoid(integrand_a, grid), 0.0, 1.0))

    converged = bool(
        np.isfinite(overlap_o)
        and np.isfinite(hahn_a)
        and overlap_o >= float(overlap_threshold)
        and hahn_a >= float(a_threshold)
    )
    recommendation = (
        "Converged: phase-space overlap satisfies Hahn-Then criteria"
        if converged
        else (
            f"Extend switching time (e.g. 500 ps -> 1000 ps): "
            f"overlap_O={overlap_o:.3f} (thr={overlap_threshold:.2f}), "
            f"hahn_then_A={hahn_a:.3f} (thr={a_threshold:.2f})"
        )
    )
    return {
        "overlap_O": overlap_o,
        "hahn_then_A": hahn_a,
        "w_diss_kcal": float(w_diss),
        "mean_w_fwd_kcal": float(np.mean(wf)),
        "mean_w_rev_kcal": float(np.mean(wr)),
        "std_w_fwd_kcal": float(np.std(wf, ddof=1)) if wf.size > 1 else 0.0,
        "std_w_rev_kcal": float(np.std(wr, ddof=1)) if wr.size > 1 else 0.0,
        "converged": converged,
        "extend_switching_time": not converged,
        "recommendation": recommendation,
    }


def crooks_slope_diagnostic(
    w_fwd: Sequence[float] | np.ndarray,
    w_rev: Sequence[float] | np.ndarray,
    temperature: float = 298.15,
    n_bins: int = 25,
    min_count_per_bin: int = 3,
) -> dict[str, Any]:
    """Bin overlapping ``P_F(W)`` and ``P_R(-W)`` and fit Crooks fluctuation theorem slope.

    Fits ``ln[P_F(W) / P_R(-W)] = slope * W + intercept`` over overlapping bins using
    inverse-variance Poisson weights ``1 / (1/c_F + 1/c_R)``. Ideally ``slope / beta == 1.0``.
    """
    if temperature <= 0 or not np.isfinite(temperature):
        raise ValueError(f"temperature must be positive and finite, got {temperature}")
    wf = np.asarray(w_fwd, dtype=float).ravel()
    wr = np.asarray(w_rev, dtype=float).ravel()
    if wf.size == 0 or wr.size == 0:
        raise ValueError("crooks_slope_diagnostic requires non-empty work arrays")

    wr_neg = -wr
    beta = 1.0 / (KB_KCAL * float(temperature))

    lo = max(float(wf.min()), float(wr_neg.min()))
    hi = min(float(wf.max()), float(wr_neg.max()))
    if hi <= lo:
        return {
            "slope_over_beta": float("nan"),
            "slope": float("nan"),
            "beta": float(beta),
            "intercept": float("nan"),
            "dg_crossing_kcal": float("nan"),
            "r2": float("nan"),
            "n_bins_used": 0,
        }

    edges = np.linspace(lo, hi, int(n_bins) + 1)
    cf, _ = np.histogram(wf, bins=edges)
    cr, _ = np.histogram(wr_neg, bins=edges)
    centers = 0.5 * (edges[:-1] + edges[1:])

    mask = (cf >= int(min_count_per_bin)) & (cr >= int(min_count_per_bin))
    if int(np.sum(mask)) < 3:
        mask = (cf >= 1) & (cr >= 1)
    if int(np.sum(mask)) < 2:
        return {
            "slope_over_beta": float("nan"),
            "slope": float("nan"),
            "beta": float(beta),
            "intercept": float("nan"),
            "dg_crossing_kcal": float("nan"),
            "r2": float("nan"),
            "n_bins_used": int(np.sum(mask)),
        }

    x = centers[mask]
    pf = cf[mask] / float(wf.size)
    pr = cr[mask] / float(wr.size)
    y = np.log(pf / pr)
    weights = 1.0 / (1.0 / cf[mask] + 1.0 / cr[mask])

    w_sum = float(np.sum(weights))
    x_bar = float(np.sum(weights * x) / w_sum)
    y_bar = float(np.sum(weights * y) / w_sum)
    dx = x - x_bar
    dy = y - y_bar
    denom = float(np.sum(weights * dx * dx))
    if denom <= 1e-18:
        return {
            "slope_over_beta": float("nan"),
            "slope": float("nan"),
            "beta": float(beta),
            "intercept": float("nan"),
            "dg_crossing_kcal": float("nan"),
            "r2": float("nan"),
            "n_bins_used": int(x.size),
        }

    slope = float(np.sum(weights * dx * dy) / denom)
    intercept = float(y_bar - slope * x_bar)
    y_hat = slope * x + intercept
    ss_res = float(np.sum(weights * (y - y_hat) ** 2))
    ss_tot = float(np.sum(weights * dy**2))
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 1e-18 else 1.0
    dg_crossing = float(-intercept / slope) if abs(slope) > 1e-12 else float("nan")

    return {
        "slope_over_beta": float(slope / beta),
        "slope": slope,
        "beta": float(beta),
        "intercept": intercept,
        "dg_crossing_kcal": dg_crossing,
        "r2": r2,
        "n_bins_used": int(x.size),
    }


def fit_crooks_slope(
    w_fwd: Sequence[float] | np.ndarray,
    w_rev: Sequence[float] | np.ndarray,
    temperature: float = 298.15,
    n_bins: int = 25,
    min_count_per_bin: int = 3,
) -> float:
    """Return Crooks fluctuation-theorem ``slope / beta`` (ideal = 1.0)."""
    return float(
        crooks_slope_diagnostic(
            w_fwd,
            w_rev,
            temperature=temperature,
            n_bins=n_bins,
            min_count_per_bin=min_count_per_bin,
        )["slope_over_beta"]
    )


def _crooks_gaussian_intersection(wf: np.ndarray, wr: np.ndarray) -> float:
    """Estimate dG from the intersection of Gaussian fits to P_F(W) and P_R(-W)."""
    mu_f = float(np.mean(wf))
    mu_neg_r = float(-np.mean(wr))
    sig_f = float(np.std(wf, ddof=1)) if wf.size > 1 else 0.0
    sig_r = float(np.std(wr, ddof=1)) if wr.size > 1 else 0.0
    mid = 0.5 * (mu_f + mu_neg_r)
    if sig_f <= 1e-12 or sig_r <= 1e-12:
        return mid
    if abs(sig_f - sig_r) <= 1e-8 * max(sig_f, sig_r):
        return mid

    a = 0.5 / (sig_f**2) - 0.5 / (sig_r**2)
    b = -mu_f / (sig_f**2) + mu_neg_r / (sig_r**2)
    c = (mu_f**2) / (2.0 * sig_f**2) - (mu_neg_r**2) / (2.0 * sig_r**2) + np.log(sig_f / sig_r)
    disc = b * b - 4.0 * a * c
    if disc < 0.0 or abs(a) <= 1e-15:
        return mid
    sqrt_d = float(np.sqrt(disc))
    roots = [(-b - sqrt_d) / (2.0 * a), (-b + sqrt_d) / (2.0 * a)]
    return float(min(roots, key=lambda r: abs(r - mid)))


def solve_crooks_bar(
    w_fwd: Sequence[float] | np.ndarray,
    w_rev: Sequence[float] | np.ndarray,
    temperature: float = 298.15,
    n_boot: int = 200,
    seed: int = 42,
) -> dict[str, Any]:
    """Solve bidirectional Crooks/BAR free energy with bootstrap, Jarzynski, CGI, and diagnostics.

    Args:
        w_fwd: Forward switching work values (kcal/mol).
        w_rev: Reverse switching work values (kcal/mol).
        temperature: Temperature in Kelvin.
        n_boot: Number of bootstrap resamples for uncertainty (0 skips bootstrap).
        seed: Random seed for bootstrap resampling.

    Returns:
        Dictionary with ``dg_bar_kcal``, ``err_bar_asymptotic_kcal``, ``err_bar_boot_kcal``,
        ``err_kcal``, ``dg_jar_fwd_kcal``, ``dg_jar_rev_kcal``, ``dg_cgi_kcal``,
        ``crooks_slope_over_beta``, ``crooks_slope_details``, and ``overlap``.
    """
    if temperature <= 0 or not np.isfinite(temperature):
        raise ValueError(f"temperature must be positive and finite, got {temperature}")
    wf = np.asarray(w_fwd, dtype=float).ravel()
    wr = np.asarray(w_rev, dtype=float).ravel()
    if wf.size == 0 or wr.size == 0:
        raise ValueError("solve_crooks_bar requires non-empty forward and reverse work arrays")
    if not (np.isfinite(wf).all() and np.isfinite(wr).all()):
        raise ValueError("Non-finite work values encountered in solve_crooks_bar")

    dg_bar, err_asymp = solve_bar(wf, wr, temperature=temperature)

    beta = 1.0 / (KB_KCAL * float(temperature))
    dg_jar_fwd = float(-(logsumexp(-beta * wf) - np.log(float(wf.size))) / beta)
    dg_jar_rev = float(+(logsumexp(-beta * wr) - np.log(float(wr.size))) / beta)
    dg_cgi = _crooks_gaussian_intersection(wf, wr)

    err_boot = 0.0
    if int(n_boot) > 0:
        rng = np.random.default_rng(seed)
        boots = np.empty(int(n_boot), dtype=float)
        n_f = wf.size
        n_r = wr.size
        for b in range(int(n_boot)):
            idx_f = rng.integers(0, n_f, size=n_f)
            idx_r = rng.integers(0, n_r, size=n_r)
            boots[b], _ = solve_bar(wf[idx_f], wr[idx_r], temperature=temperature)
        err_boot = float(np.std(boots, ddof=1)) if int(n_boot) > 1 else 0.0

    slope_diag = crooks_slope_diagnostic(wf, wr, temperature=temperature)
    overlap_diag = hahn_then_overlap(wf, wr, temperature=temperature)
    err_kcal = float(max(err_asymp, err_boot)) if int(n_boot) > 0 else float(err_asymp)

    return {
        "n_fwd": int(wf.size),
        "n_rev": int(wr.size),
        "temperature_K": float(temperature),
        "dg_bar_kcal": float(dg_bar),
        "err_bar_asymptotic_kcal": float(err_asymp),
        "err_bar_boot_kcal": float(err_boot),
        "err_kcal": err_kcal,
        "dg_jar_fwd_kcal": dg_jar_fwd,
        "dg_jar_rev_kcal": dg_jar_rev,
        "dg_cgi_kcal": float(dg_cgi),
        "crooks_slope_over_beta": float(slope_diag["slope_over_beta"]),
        "crooks_slope_details": slope_diag,
        "overlap": overlap_diag,
    }


def _reverse_schedule(sched: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
    """Time-reverse a ``(lam_start, lam_end, u_start, u_end)`` schedule."""
    l0, l1, u0, u1 = sched
    return (float(l1), float(l0), round(1.0 - float(u1), 6), round(1.0 - float(u0), 6))


def _format_schedule(sched: tuple[float, float, float, float]) -> str:
    return f"{sched[0]:.4f} {sched[1]:.4f} {sched[2]:.4f} {sched[3]:.4f}"


def write_q6_restart(path: Path, coords_angstrom: np.ndarray) -> None:
    """Write a Q6 unformatted Fortran binary .re file (coordinates + zero velocities).

    Q6 switch.inp supplies ``initial_temperature`` + ``random_seed`` so qdyn generates
    fresh constraint-projected Maxwell-Boltzmann velocities from these exact coordinates.
    """
    xyz = np.asarray(coords_angstrom, dtype=np.float64).reshape(-1)
    nat3 = int(xyz.size)
    vel = np.zeros(nat3, dtype=np.float64)
    reclen = 4 + 8 * nat3
    with path.open("wb") as fh:
        fh.write(struct.pack("<ii", reclen, nat3))
        fh.write(xyz.tobytes())
        fh.write(struct.pack("<i", reclen))
        fh.write(struct.pack("<ii", reclen, nat3))
        fh.write(vel.tobytes())
        fh.write(struct.pack("<i", reclen))


def extract_eq_snapshots(
    eq_dir: Path,
    temp_str: str,
    n_replicates: int,
    n_switches: int,
    burnin_frac: float = 0.2,
) -> int:
    """Extract ``n_switches`` distinct evenly spaced frames per replicate from ``eq_prod.dcd``.

    Raises:
        ValueError: If fewer post-burnin frames than ``n_switches`` are available,
            preventing silent duplication of starting coordinates across switches.
    """
    try:
        import mdtraj as md  # type: ignore
    except ImportError:
        md = None
        import MDAnalysis as mda  # type: ignore

    top_pdb = eq_dir / "inputfiles" / "top_p.pdb"
    if not top_pdb.exists():
        raise FileNotFoundError(f"Missing topology PDB for snapshot extraction: {top_pdb}")
    if n_switches < 1:
        raise ValueError(f"n_switches must be >= 1, got {n_switches}")
    written = 0
    for rep in range(1, n_replicates + 1):
        rep_dir = eq_dir / temp_str / str(rep)
        dcd_path = rep_dir / "eq_prod.dcd"
        if not dcd_path.exists():
            raise FileNotFoundError(f"Missing equilibrium trajectory: {dcd_path}")
        if md is not None:
            traj = md.load_dcd(str(dcd_path), top=str(top_pdb))
            n_frames = int(traj.n_frames)
        else:
            u = mda.Universe(str(top_pdb), str(dcd_path))
            n_frames = int(len(u.trajectory))
        if n_frames < 1:
            raise RuntimeError(f"Trajectory {dcd_path} contains 0 frames")
        start_idx = min(int(n_frames * burnin_frac), max(0, n_frames - 1))
        avail = n_frames - start_idx
        if avail < n_switches:
            raise ValueError(
                f"Insufficient post-burnin frames in {dcd_path}: available={avail} "
                f"(n_frames={n_frames}, burnin_start={start_idx}) < n_switches={n_switches}. "
                "Reduce n_switches, increase eq_prod_steps, or reduce interval_trajectory "
                "(or burnin_frac) so every NEQ switch starts from a distinct equilibrium frame."
            )
        indices = np.linspace(start_idx, n_frames - 1, n_switches, dtype=int)
        snap_dir = rep_dir / "snapshots"
        snap_dir.mkdir(parents=True, exist_ok=True)
        for sw_idx, frame_idx in enumerate(indices, start=1):
            if md is not None:
                coords_A = np.asarray(traj.xyz[int(frame_idx)], dtype=np.float64) * 10.0
            else:
                u.trajectory[int(frame_idx)]
                # MDAnalysis coordinates are already in Angstroms.
                coords_A = np.asarray(u.atoms.positions, dtype=np.float64)
            write_q6_restart(snap_dir / f"snap_{sw_idx}.re", coords_A)
            written += 1
    return written


@dataclass
class QNEQABFEConfig:
    """Configuration for NEQ-TI ABFE or hydration setup using Q6 ``[neq_abfe]``."""

    ligand_sdf: Path | None = None
    ligand_pdb: Path | None = None
    ligand_lib: Path | None = None
    ligand_prm: Path | None = None
    protein_pdb: Path | None = None
    water_pdb: Path | None = None
    trajectory_path: Path | None = None
    out_dir: Path = Path("qabfe_neq_run")

    mode: Literal["abfe", "hydration"] = "abfe"
    forcefield: str = default_forcefield("qabfe")
    charge_mode: Literal["auto", "coion", "pb", "none"] = "auto"
    softcore_method: Literal["beutler", "gapsys"] = "beutler"
    sphere_radius: float | None = None
    center: tuple[float, float, float] | None = None
    membrane_slab: tuple[float, float] | None = None
    membrane_preset: Literal["auto", "on", "off"] = "off"
    membrane: bool = False
    env_charge_mode: Literal["none", "distributed"] = "none"
    neutralize_sphere: Literal["off", "boundary_titrate", "counterions"] = "off"
    neutralize_protect_radius_A: float = 16.0
    coion_env_restraint_k: float = 0.0
    gcmc: bool = False
    gcmc_stages: tuple[str, ...] | list[str] = ("complex/1.restr", "complex/2.elec", "complex/3.vdw")
    gcmc_radius_A: float = 6.0
    gcmc_ghost_waters: int = 64
    gcmc_interval: int = 250
    gcmc_trials: int = 5
    gcmc_adams_b: float | None = None
    gcmc_center: tuple[float, float, float] | None = None

    cluster: str = "ILF"
    q_bin: Path | None = None
    apbs_bin: Path = field(default_factory=lambda: Path(resolve_apbs_bin()))
    replicates: int = 5
    temperature: float = 298.15
    timestep: Literal["1fs", "2fs", "3fs", "4fs"] = "2fs"
    hmr_mass: float = 0.0
    hmr_qatoms: bool = False
    fast_nonbond: Literal["on", "off"] | None = None
    nb_precision: Literal["double", "mixed"] | None = None
    thermostat: Literal["berendsen", "csvr"] | None = None
    tau_t: float | None = None
    polarization_adaptation: bool = False
    polarization_window_steps: int | None = None
    compact_outputs: bool | None = None
    scratch_dir: str | None = None
    random_seed: int = 42

    # End-state equilibrium MD steps
    eq_steps: int = 5000
    eq_final_steps: int = 25000
    eq_prod_steps: int = 250000
    interval_output: int = 50
    interval_energy: int = 50
    interval_trajectory: int = 2000
    interval_non_bond: int | None = None

    # NEQ switching parameters (default: 100 switches x 0.5 ns at 2 fs)
    n_switches: int = 100
    switch_steps: int = 250000
    work_interval: int = 100
    restr_schedule_fwd: tuple[float, float, float, float] = (0.0, 1.0, 0.0, 0.2)
    elec_schedule_fwd: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.45)
    vdw_schedule_fwd: tuple[float, float, float, float] = (1.0, 0.0, 0.45, 1.0)

    # Boresch parameters
    kr: float = 10.0
    kangle: float = 10.0
    kdihedral: float = 10.0
    symmetry_correction: Literal["off", "anchor"] = "off"
    ligand_sigma: int | None = None
    born_dielectric: float | None = None
    lig_resname: str = "LIG"
    cysbond: str = "auto"
    smoke: bool = False
    dry_run: bool = False
    run_pb: bool = True
    include_restr_stage: bool = False
    restr_lambdas: list[float] = field(
        default_factory=lambda: [0.0, 0.05, 0.15, 0.3, 0.5, 0.75, 1.0]
    )

    def __post_init__(self) -> None:
        if self.membrane and self.membrane_preset == "off":
            self.membrane_preset = "on"
        if self.membrane_preset not in {"auto", "on", "off"}:
            raise ValueError(
                f"Unsupported membrane_preset: {self.membrane_preset!r}; expected 'auto', 'on', or 'off'"
            )
        sphere_radius_explicit = self.sphere_radius is not None
        object.__setattr__(self, "_sphere_radius_explicit", sphere_radius_explicit)
        if self.sphere_radius is None:
            self.sphere_radius = 28.0 if self.membrane_preset == "on" else 25.0
        else:
            self.sphere_radius = float(self.sphere_radius)
        if not np.isfinite(self.sphere_radius) or self.sphere_radius <= 0.0:
            raise ValueError(f"sphere_radius must be positive, got {self.sphere_radius!r}")

        if self.neutralize_sphere not in {"off", "boundary_titrate", "counterions"}:
            raise ValueError(
                f"Unsupported neutralize_sphere: {self.neutralize_sphere!r}; "
                "expected 'off', 'boundary_titrate', or 'counterions'"
            )
        self.neutralize_protect_radius_A = float(self.neutralize_protect_radius_A)
        if not np.isfinite(self.neutralize_protect_radius_A) or self.neutralize_protect_radius_A < 0.0:
            raise ValueError(
                f"neutralize_protect_radius_A must be >= 0, got {self.neutralize_protect_radius_A!r}"
            )
        self.coion_env_restraint_k = float(self.coion_env_restraint_k)
        if not np.isfinite(self.coion_env_restraint_k) or self.coion_env_restraint_k < 0.0:
            raise ValueError(
                f"coion_env_restraint_k must be >= 0, got {self.coion_env_restraint_k!r}"
            )

        valid_neq_gcmc_stages = VALID_GCMC_STAGES | {
            "complex/holo_eq",
            "complex/decoupled_eq",
            "complex/forward",
            "complex/reverse",
            "water/water_coupled_eq",
            "water/water_decoupled_eq",
            "water/forward",
            "water/reverse",
        }
        self.gcmc = bool(self.gcmc)
        (
            self.gcmc_stages,
            self.gcmc_radius_A,
            self.gcmc_ghost_waters,
            self.gcmc_interval,
            self.gcmc_trials,
            self.gcmc_adams_b,
        ) = validate_gcmc_options(
            gcmc=self.gcmc,
            gcmc_stages=self.gcmc_stages,
            gcmc_radius_A=self.gcmc_radius_A,
            gcmc_ghost_waters=self.gcmc_ghost_waters,
            gcmc_interval=self.gcmc_interval,
            gcmc_trials=self.gcmc_trials,
            gcmc_adams_b=self.gcmc_adams_b,
            valid_stages=valid_neq_gcmc_stages,
        )
        if self.gcmc_center is not None:
            if len(self.gcmc_center) != 3:
                raise ValueError(f"gcmc_center must have 3 coordinates, got {self.gcmc_center!r}")
            self.gcmc_center = tuple(float(v) for v in self.gcmc_center)

        if self.born_dielectric is None:
            self.born_dielectric = resolve_born_dielectric(self.forcefield)
        else:
            self.born_dielectric = float(self.born_dielectric)
        if self.mode not in {"abfe", "hydration"}:
            raise ValueError(f"Unsupported mode: {self.mode!r}")
        if self.charge_mode not in {"auto", "coion", "pb", "none"}:
            raise ValueError(f"Unsupported charge_mode: {self.charge_mode!r}")
        if self.softcore_method not in {"beutler", "gapsys"}:
            raise ValueError(f"Unsupported softcore_method: {self.softcore_method!r}")
        if self.symmetry_correction not in {"off", "anchor"}:
            raise ValueError(
                f"Unsupported symmetry_correction: {self.symmetry_correction!r}; expected 'off' or 'anchor'"
            )
        if self.ligand_sigma is not None and (
            isinstance(self.ligand_sigma, bool) or int(self.ligand_sigma) < 1 or int(self.ligand_sigma) != self.ligand_sigma
        ):
            raise ValueError(f"ligand_sigma must be an integer >= 1, got {self.ligand_sigma!r}")
        if self.born_dielectric <= 1.0 or not np.isfinite(self.born_dielectric):
            raise ValueError(f"born_dielectric must be > 1.0, got {self.born_dielectric!r}")
        if self.env_charge_mode not in {"none", "distributed"}:
            raise ValueError(
                f"Unsupported env_charge_mode: {self.env_charge_mode!r}; expected 'none' or 'distributed'"
            )
        if self.membrane_slab is not None:
            self.membrane_slab = parse_membrane_slab_override(self.membrane_slab)
        self.nb_precision, self.interval_non_bond = validate_timestep_and_perf(
            self.timestep,
            self.hmr_mass,
            self.fast_nonbond,
            self.nb_precision,
            self.interval_non_bond,
        )
        self.thermostat, self.tau_t = validate_thermostat_options(self.thermostat, self.tau_t)
        self.polarization_adaptation = bool(self.polarization_adaptation)
        self.polarization_window_steps = validate_polarization_window_steps(self.polarization_window_steps)
        if self.cluster not in CLUSTER_DICT:
            raise ValueError(f"Unknown cluster {self.cluster!r}; expected one of {sorted(CLUSTER_DICT)}")
        if self.n_switches < 1:
            raise ValueError(f"n_switches must be >= 1, got {self.n_switches}")
        if self.switch_steps < 1 or self.work_interval < 1:
            raise ValueError("switch_steps and work_interval must be positive")
        if self.smoke:
            self.eq_steps = 200
            self.eq_final_steps = 500
            self.eq_prod_steps = 500
            self.n_switches = min(self.n_switches, 5)
            self.switch_steps = 500
            self.work_interval = 10
            self.interval_output = 10
            self.interval_energy = 5
            self.interval_trajectory = 50
            self.replicates = min(self.replicates, 2)
            self.restr_lambdas = [0.0, 0.5, 1.0]
        if self.interval_trajectory > 0 and self.eq_prod_steps >= self.n_switches:
            n_frames = self.eq_prod_steps // self.interval_trajectory
            avail = n_frames - int(n_frames * 0.2)
            if avail < self.n_switches:
                target_frames = math.ceil(self.n_switches / 0.8) + 1
                self.interval_trajectory = max(1, self.eq_prod_steps // target_frames)


class QNEQABFESetup:
    """Build NEQ-TI ABFE (``complex`` + ``water``) or ``hydration`` directory tree and scripts."""

    def __init__(self, config: QNEQABFEConfig) -> None:
        self.cfg = config
        self._resolve_paths()
        self.ff_spec = get_forcefield(self.cfg.forcefield)
        self.ff_lib, self.ff_prm = (Path(p) for p in get_force_field_paths(self.cfg.forcefield))
        self.water_model = get_water_model(self.ff_spec.water_model)

    def _resolve_paths(self) -> None:
        anchor = self.cfg.ligand_sdf or self.cfg.ligand_pdb or self.cfg.ligand_lib
        if anchor is None:
            raise ValueError("At least one of ligand_sdf, ligand_pdb, or ligand_lib must be provided")
        stem = anchor.with_suffix("")
        if self.cfg.ligand_sdf is None and stem.with_suffix(".sdf").exists():
            self.cfg.ligand_sdf = stem.with_suffix(".sdf")
        if self.cfg.ligand_pdb is None:
            self.cfg.ligand_pdb = stem.with_suffix(".pdb")
        if self.cfg.ligand_lib is None:
            self.cfg.ligand_lib = stem.with_suffix(".lib")
        if self.cfg.ligand_prm is None:
            self.cfg.ligand_prm = stem.with_suffix(".prm")
        for p in (self.cfg.ligand_pdb, self.cfg.ligand_lib, self.cfg.ligand_prm):
            if not p.exists():
                raise FileNotFoundError(f"Required ligand file not found: {p}")
        if self.cfg.mode == "abfe":
            if self.cfg.protein_pdb is None or not self.cfg.protein_pdb.exists():
                raise FileNotFoundError(f"protein_pdb required for mode='abfe', got {self.cfg.protein_pdb}")

    def _q_binaries(self) -> dict[str, str]:
        cluster_cfg = dict(CLUSTER_DICT[self.cfg.cluster])
        use_mpi = bool(cluster_cfg.get("USE_MPI", self.cfg.cluster != "LOCAL"))
        if self.cfg.q_bin is not None:
            qb = Path(self.cfg.q_bin)
            qdyn_eq_name = "qdynp" if use_mpi else "qdyn"
            return {
                "QDYN": str(qb / "qdyn"),
                "QDYNP": str(qb / qdyn_eq_name),
                "QPREP": str(qb / "qprep"),
                "QFEP": str(qb / "qfep"),
            }
        qdyn_serial = cluster_cfg.get("QDYN_NEQ", cluster_cfg["QDYN"])
        if "=" in qdyn_serial:
            qdyn_serial = qdyn_serial.split("=", 1)[1]
        qdynp = cluster_cfg.get("QDYNP" if use_mpi else "QDYN", cluster_cfg["QDYN"])
        if "=" in qdynp:
            qdynp = qdynp.split("=", 1)[1]
        return {
            "QDYN": qdyn_serial,
            "QDYNP": qdynp,
            "QPREP": cluster_cfg["QPREP"],
            "QFEP": cluster_cfg["QFEP"],
        }

    def _write_neq_fep_file(
        self,
        out_path: Path,
        lig_atoms: list[dict[str, Any]],
        lig_serials: list[int],
        fep_vdw_lines: list[str],
        cwt_serials: list[list[int]] | None = None,
        cwt_info: dict[str, Any] | None = None,
        stage_mode: Literal["combined", "restr"] = "combined",
    ) -> None:
        """Write FEP file with ``decouple_only on`` for combined elec+vdW NEQ switching."""
        lines = [
            f"! QNEQ-ABFE stage={stage_mode} softcore={self.cfg.softcore_method}",
            "[FEP]",
            "states 2",
            "decouple_only on",
            "softcore_use_max_potential off",
        ]
        if stage_mode == "combined":
            lines.append("decouple_intra_charges    library")
            lines.append(f"softcore_method {self.cfg.softcore_method}")
        lines.append("")

        lines.append("[atoms]")
        q_idx = 0
        lig_q_indices: list[int] = []
        for s in lig_serials:
            q_idx += 1
            lines.append(f"{q_idx:<5d}{s:<6d}")
            lig_q_indices.append(q_idx)
        cwt_q_indices: list[list[int]] = []
        if cwt_serials:
            for triple in cwt_serials:
                grp = []
                for s in triple:
                    q_idx += 1
                    lines.append(f"{q_idx:<5d}{s:<6d}")
                    grp.append(q_idx)
                cwt_q_indices.append(grp)
        lines.append("")

        if cwt_q_indices:
            lines.append("[decouple_groups]")
            for qi in lig_q_indices:
                lines.append(f"{qi:<5d} 1")
            for g_num, grp in enumerate(cwt_q_indices, start=2):
                for qi in grp:
                    lines.append(f"{qi:<5d} {g_num}")
            lines.append("")

        lines.append("[change_charges]")
        for qi, atom in zip(lig_q_indices, lig_atoms):
            q = atom["charge"]
            q1, q2 = (q, q) if stage_mode == "restr" else (q, 0.0)
            lines.append(f"{qi:<5d}{q1:>10.4f}{q2:>10.4f}")
        if cwt_q_indices and cwt_info is not None:
            for grp in cwt_q_indices:
                for qi, qa in zip(grp, cwt_info["qatoms_per_cwt"]):
                    q1 = qa["charge_s1"]
                    q2 = qa["charge_s1"] if stage_mode == "restr" else qa["charge_s2"]
                    q1_s = _fmt_cwt_float(q1, 4, 6)
                    q2_s = _fmt_cwt_float(q2, 4, 6)
                    lines.append(f"{qi:<5d}{q1_s:>10s}{q2_s:>10s}")
        lines.append("")

        lines.append("[atom_types]")
        lines.extend(fep_vdw_lines)
        if cwt_info is not None:
            lines.extend(cwt_info["fep_atom_types"])
        lines.append("DUM       0.0000    0.0000    0         0         0.0000    0.0000    1.0080")
        lines.append("")

        lines.append("[softcore]")
        for qi in lig_q_indices:
            lines.append(f"{qi:<5d}{'0' if stage_mode == 'restr' else '1':>10}{'0':>10}")
        if cwt_q_indices and cwt_info is not None:
            for grp in cwt_q_indices:
                for qi, qa in zip(grp, cwt_info["qatoms_per_cwt"]):
                    # Real->DUM atoms (CWT H1/H2) require real-state softcore activation under Beutler/Gapsys
                    sc1 = "1" if (stage_mode == "combined" and qa["type_s2"] == "DUM") else "0"
                    lines.append(f"{qi:<5d}{sc1:>10}{'0':>10}")
        lines.append("")

        lines.append("[change_atoms]")
        for qi, atom in zip(lig_q_indices, lig_atoms):
            t = atom["type"]
            t1, t2 = (t, t) if stage_mode == "restr" else (t, "DUM")
            lines.append(f"{qi:<5d}{t1:>10s}{t2:>10s}")
        if cwt_q_indices and cwt_info is not None:
            for grp in cwt_q_indices:
                for qi, qa in zip(grp, cwt_info["qatoms_per_cwt"]):
                    t1 = qa["type_s1"]
                    t2 = qa["type_s1"] if stage_mode == "restr" else qa["type_s2"]
                    lines.append(f"{qi:<5d}{t1:>10s}{t2:>10s}")
        lines.append("")

        out_path.write_text("\n".join(lines))

    def _render_md_inp(
        self,
        *,
        steps: int,
        stepsize: float,
        temperature: str | float,
        bath_coupling: float,
        lambda1: str,
        lambda2: str,
        final_file: str,
        fep_file: str | None = "FEP_VAR",
        restart_file: str | None = None,
        energy_file: str | None = None,
        trajectory_file: str | None = None,
        is_eq1: bool = False,
        initial_temp: str | float | None = None,
        traj_atoms: str = "not excluded",
        boresch_line: str = "",
        seq_restraints: str = "",
        neq_abfe_block: str = "",
        charge_changing_solvent: bool = True,
        interval_non_bond: int | None = None,
        thermostat: str | None = None,
        random_seed: int | str | None = None,
        polarization_adaptation: bool | None = None,
        polarization_window_steps: int | None = None,
        gcmc_section: str | None = None,
    ) -> str:
        constrain_h = "on" if self.cfg.timestep != "1fs" and not is_eq1 else "off"
        thermo_line = f"thermostat                {thermostat}\n" if thermostat is not None else ""
        if float(stepsize) > 2.0:
            excl_mode = "separate" if thermostat == "csvr" else "none"
            excl_thermo_line = f"excluded_thermostat       {excl_mode}\n"
        else:
            excl_thermo_line = ""
        hmr_qatoms_line = "hmr_qatoms                on\n" if self.cfg.hmr_qatoms else ""
        hmr_line = (
            f"hmr_mass                  {self.cfg.hmr_mass}\n"
            f"{hmr_qatoms_line}"
            if self.cfg.hmr_mass > 0.0
            else ""
        )
        fast_nb_line = (
            f"fast_nonbond              {self.cfg.fast_nonbond}\n"
            if self.cfg.fast_nonbond is not None
            else ""
        )
        nb_prec_line = (
            f"nb_precision              {self.cfg.nb_precision}\n"
            if self.cfg.nb_precision is not None
            else ""
        )
        if is_eq1:
            seed_tok = random_seed if random_seed is not None else "SEED_VAR"
            eq_start = f"random_seed               {seed_tok}\ninitial_temperature       1\n"
        elif initial_temp is not None:
            seed_tok = random_seed if random_seed is not None else "SEED_VAR"
            eq_start = f"random_seed               {seed_tok}\ninitial_temperature       {initial_temp}\n"
        elif random_seed is not None:
            eq_start = f"random_seed               {random_seed}\n"
        else:
            eq_start = ""
        ene_int = f"energy                    {self.cfg.interval_energy}\n" if energy_file else ""
        traj_int = self.cfg.interval_trajectory if trajectory_file else 0
        rst_line = f"restart                   {restart_file}\n" if restart_file else ""
        ene_line = f"energy                    {energy_file}\n" if energy_file else ""
        traj_line = f"trajectory                {trajectory_file}\n" if trajectory_file else ""
        fep_line = f"fep                       {fep_file}\n" if fep_file else ""
        boresch_sec = f"\n[boresch_restraints]\n{boresch_line}\n" if boresch_line else ""
        neq_sec = f"\n[neq_abfe]\n{neq_abfe_block}\n" if neq_abfe_block else ""
        gcmc_sec = f"\n{gcmc_section.rstrip()}\n" if gcmc_section else ""
        emit_born_eps = (
            self.ff_spec.ligand_offxml is not None
            or abs(float(self.cfg.born_dielectric) - BORN_DIELECTRIC_DEFAULT) > 1e-6
        )
        born_eps_line = (
            f"born_dielectric           {self.cfg.born_dielectric:.2f}\n"
            if charge_changing_solvent and emit_born_eps
            else ""
        )
        pol_adapt = (
            self.cfg.polarization_adaptation
            if polarization_adaptation is None
            else bool(polarization_adaptation)
        )
        pol_win = (
            self.cfg.polarization_window_steps
            if polarization_window_steps is None
            else validate_polarization_window_steps(polarization_window_steps)
        )
        if pol_win is None and pol_adapt:
            pol_win = default_polarization_window_steps(stepsize)
        pol_win_line = f"polarization_window_steps {pol_win}\n" if pol_win is not None else ""
        pol_adapt_str = "on" if pol_adapt else "off"
        if charge_changing_solvent:
            solvent_extra = (
                "charge_correction         off\n"
                "perstate_born_correction  on\n"
                f"{born_eps_line}"
                f"polarization_adaptation   {pol_adapt_str}\n"
                f"{pol_win_line}"
                "polarization_zero_offsets on\n"
            )
        else:
            solvent_extra = (
                ("polarization_adaptation   on\n" if pol_adapt else "")
                + pol_win_line
            )

        sphere_4fs_extra = (
            "freeze_exterior_excluded  on\n"
            "excluded_force            50.0\n"
            if float(stepsize) >= 4.0
            else ""
        )

        return (
            f"[MD]\n"
            f"steps                     {steps}\n"
            f"stepsize                  {stepsize}\n"
            f"temperature               {temperature}\n"
            f"bath_coupling             {bath_coupling}\n"
            f"{eq_start}"
            f"constrain_solvent         on\n"
            f"constrain_hydrogens       {constrain_h}\n"
            f"constrain_solute          off\n"
            f"constraint_algorithm      lincs settle\n"
            f"lrf                       on\n"
            f"separate_scaling          on\n"
            f"{thermo_line}{excl_thermo_line}{hmr_line}{fast_nb_line}{nb_prec_line}\n"
            f"[cut-offs]\n"
            f"solute_solvent            10\n"
            f"solute_solute             10\n"
            f"solvent_solvent           10\n"
            f"q_atom                    99\n"
            f"lrf                       99\n\n"
            f"[sphere]\n"
            f"shell_force               10.0\n"
            f"shell_radius              {0.85 * self.cfg.sphere_radius:.2f}\n"
            f"{sphere_4fs_extra}\n"
            f"[solvent]\n"
            f"radial_force              60.0\n"
            f"polarization              on\n"
            f"polarization_force        20.0\n"
            f"{solvent_extra}\n"
            f"[intervals]\n"
            f"output                    {self.cfg.interval_output}\n"
            f"{ene_int}"
            f"trajectory                {traj_int}\n"
            f"non_bond                  {self.cfg.interval_non_bond if interval_non_bond is None else interval_non_bond}\n\n"
            f"[files]\n"
            f"topology                  dualtop.top\n"
            f"{traj_line}{rst_line}{ene_line}"
            f"final                     {final_file}\n"
            f"{fep_line}\n"
            f"[trajectory_atoms]\n"
            f"{traj_atoms}\n\n"
            f"[lambdas]\n"
            f"{lambda1} {lambda2}\n"
            f"{neq_sec}"
            f"\n[sequence_restraints]\n"
            f"{seq_restraints}\n"
            f"{boresch_sec}{gcmc_sec}"
        )

    def _run_qprep(
        self,
        inputdir: Path,
        pdb_path: Path,
        prm_path: Path,
        center: np.ndarray,
        solvate_cmd: str,
        solute_density: float,
        include_ligand_lib: bool,
        include_cwt: bool,
        cwt_info: dict[str, Any] | None,
        water_pdb_src: Path | None,
        cysbonds: str = "",
        pad_gcmc_ghost_waters: int = 0,
    ) -> None:
        if include_ligand_lib:
            dest_lib = inputdir / self.cfg.ligand_lib.name
            if not dest_lib.exists():
                dest_lib.write_bytes(self.cfg.ligand_lib.read_bytes())
        (inputdir / "system_abfe.pdb").write_bytes(pdb_path.read_bytes())
        (inputdir / "abfe_merged.prm").write_bytes(prm_path.read_bytes())
        if water_pdb_src is not None and water_pdb_src.exists():
            raw_wat = water_pdb_src.read_text().splitlines()
            first = raw_wat[0].strip() if raw_wat else ""
            has_qprep_sphere_hdr = (
                bool(first)
                and first.upper().endswith("SPHERE")
                and not first.upper().startswith(("TITLE", "REMARK", "ATOM", "HETATM"))
            )
            if has_qprep_sphere_hdr:
                wat_out_lines = raw_wat
            else:
                wat_atom_lines = [ln for ln in raw_wat if ln.startswith(("ATOM  ", "HETATM"))]
                wat_out_lines = [f"{self.cfg.sphere_radius:.1f} SPHERE", *wat_atom_lines]
            (inputdir / "water.pdb").write_text("\n".join(wat_out_lines) + "\n")
        if include_cwt and cwt_info is not None:
            (inputdir / "cwt.lib").write_text(cwt_info["lib_text"])

        qprep_lines = [f"rl {self.ff_lib}"]
        if include_cwt and cwt_info is not None:
            qprep_lines.append("rl cwt.lib")
        if include_ligand_lib:
            qprep_lines.append(f"rl {self.cfg.ligand_lib.name}")
        qprep_lines.extend(
            [
                "rprm abfe_merged.prm",
                "rp system_abfe.pdb",
                "set solvent_pack 2.3",
                f"set solute_density {solute_density:.5f}",
                f"boundary 1 {center[0]:.3f} {center[1]:.3f} {center[2]:.3f} {self.cfg.sphere_radius:.1f}",
                f"solvate {center[0]:.3f} {center[1]:.3f} {center[2]:.3f} {self.cfg.sphere_radius:.1f} {solvate_cmd}",
            ]
        )
        if cysbonds:
            qprep_lines.append(cysbonds.rstrip())
        qprep_lines.extend(
            [
                "maketop ABFE_p",
                "writetop dualtop.top",
                "wp top_p.pdb y",
                "rt dualtop.top",
                "mask none",
                "mask not excluded",
                "wp complexnotexcluded.pdb y",
                "q",
            ]
        )
        (inputdir / "qprep.inp").write_text("\n".join(qprep_lines) + "\n")

        if not self.cfg.dry_run:
            qprep_exe = Path(self._q_binaries()["QPREP"])
            if not qprep_exe.exists():
                raise FileNotFoundError(f"qprep binary not found: {qprep_exe}")
            if int(pad_gcmc_ghost_waters) > 0:
                pass1_lines = [f"rl {self.ff_lib}"]
                if include_cwt and cwt_info is not None:
                    pass1_lines.append("rl cwt.lib")
                if include_ligand_lib:
                    pass1_lines.append(f"rl {self.cfg.ligand_lib.name}")
                pass1_lines.extend(
                    [
                        "rprm abfe_merged.prm",
                        "rp system_abfe.pdb",
                        "set solvent_pack 2.3",
                        f"set solute_density {solute_density:.5f}",
                        f"boundary 1 {center[0]:.3f} {center[1]:.3f} {center[2]:.3f} {self.cfg.sphere_radius:.1f}",
                        f"solvate {center[0]:.3f} {center[1]:.3f} {center[2]:.3f} {self.cfg.sphere_radius:.1f} {solvate_cmd}",
                    ]
                )
                if cysbonds:
                    pass1_lines.append(cysbonds.rstrip())
                pass1_lines.extend(["maketop ABFE_p", "wp _solvated_base.pdb y", "q"])
                (inputdir / "_qprep_pass1.inp").write_text("\n".join(pass1_lines) + "\n")
                with (inputdir / "_qprep_pass1.inp").open() as fin, (inputdir / "_qprep_pass1.out").open("w") as fout:
                    proc1 = subprocess.run(
                        [str(qprep_exe)], stdin=fin, stdout=fout, stderr=subprocess.STDOUT, cwd=str(inputdir)
                    )
                if proc1.returncode != 0 or not (inputdir / "_solvated_base.pdb").exists():
                    raise RuntimeError(
                        f"qprep pass 1 failed while building GCMC reservoir in {inputdir} (rc={proc1.returncode})"
                    )
                pad_ghost_waters_pdb(
                    inputdir / "_solvated_base.pdb",
                    inputdir / "system_abfe.pdb",
                    n_ghost=int(pad_gcmc_ghost_waters),
                    center=center,
                    sphere_radius=self.cfg.sphere_radius,
                )
                pass2_lines = [f"rl {self.ff_lib}"]
                if include_cwt and cwt_info is not None:
                    pass2_lines.append("rl cwt.lib")
                if include_ligand_lib:
                    pass2_lines.append(f"rl {self.cfg.ligand_lib.name}")
                pass2_lines.extend(
                    [
                        "rprm abfe_merged.prm",
                        "rp system_abfe.pdb",
                        f"boundary 1 {center[0]:.3f} {center[1]:.3f} {center[2]:.3f} {self.cfg.sphere_radius:.1f}",
                    ]
                )
                if cysbonds:
                    pass2_lines.append(cysbonds.rstrip())
                pass2_lines.extend(
                    [
                        "maketop ABFE_p",
                        "writetop dualtop.top",
                        "wp top_p.pdb y",
                        "rt dualtop.top",
                        "mask none",
                        "mask not excluded",
                        "wp complexnotexcluded.pdb y",
                        "q",
                    ]
                )
                (inputdir / "qprep.inp").write_text("\n".join(pass2_lines) + "\n")
            with (inputdir / "qprep.inp").open() as fin, (inputdir / "qprep.out").open("w") as fout:
                proc = subprocess.run([str(qprep_exe)], stdin=fin, stdout=fout, stderr=subprocess.STDOUT, cwd=str(inputdir))
            if proc.returncode != 0:
                raise RuntimeError(f"qprep failed in {inputdir} (rc={proc.returncode})")

    def _write_eq_run_script(self, stage_dir: Path, job_name: str, steps: list[str]) -> Path:
        cluster_cfg = dict(CLUSTER_DICT[self.cfg.cluster])
        bins = self._q_binaries()
        rng = np.random.default_rng(self.cfg.random_seed)
        seeds = rng.integers(0, 32767, size=int(self.cfg.replicates)).tolist()
        seeds_str = " ".join(str(s) for s in seeds)
        temp_str = f"{self.cfg.temperature:.2f}"
        is_local = self.cfg.cluster in {"LOCAL", "LOCALP"}
        use_mpi = bool(cluster_cfg.get("USE_MPI", not is_local))
        runner = (
            "$qdynp"
            if is_local
            else ("time mpirun -n $SLURM_NTASKS --map-by core --bind-to core $qdynp" if use_mpi else "time $qdynp")
        )

        lines = ["#!/bin/bash"]
        if not is_local:
            lines.extend(
                [
                    f"#SBATCH --nodes={cluster_cfg['NODES']}",
                    f"#SBATCH --ntasks-per-node={cluster_cfg['NTASKS']}",
                    "#SBATCH --mem-per-cpu=512",
                    f"#SBATCH --time={format_slurm_time_block(cluster_cfg)}",
                    f"#SBATCH -J {job_name}",
                    f"#SBATCH --array=1-{self.cfg.replicates}",
                    "#SBATCH -o slurm.eq%a.%N.%j.out",
                ]
            )
            if "ACCOUNT" in cluster_cfg:
                lines.append(f"#SBATCH -A {cluster_cfg['ACCOUNT']}")

        lines.extend(
            [
                "",
                cluster_cfg.get("MODULES", "").rstrip(),
                f"qdynp={bins['QDYNP']}",
                "export OMP_NUM_THREADS=1",
                "set -eo pipefail",
                "",
                f"seeds=({seeds_str})",
                f"temperature={temp_str}",
                "run_num=${SLURM_ARRAY_TASK_ID:-1}",
                "seed=${seeds[$((run_num - 1))]}",
                f'workdir="{stage_dir.resolve()}"',
                'inputfiles="$workdir/inputfiles"',
                'rundir="$workdir/$temperature/$run_num"',
                *render_scratch_preamble(
                    cluster_cfg,
                    compact_outputs=self.cfg.compact_outputs,
                    scratch_dir=self.cfg.scratch_dir,
                ),
                *render_scratch_enter(f"neqeq_{job_name}"),
                'cp "$inputfiles"/*.inp "$inputfiles"/*.top . 2>/dev/null || true',
                'if [ -f "$inputfiles/FEP1.fep" ]; then cp "$inputfiles/FEP1.fep" .; fi',
                'sed -i "s/T_VAR/$temperature/g" *.inp',
                'sed -i "s/FEP_VAR/FEP1.fep/g" *.inp',
                'sed -i "s/SEED_VAR/$seed/g" eq1.inp',
                'for inp_f in *.inp; do',
                '    [ "$inp_f" = "eq1.inp" ] && continue',
                '    if grep -q \'^random_seed[[:space:]]\' "$inp_f" 2>/dev/null; then',
                '        awk -v rep="$run_num" -v rseed="$seed" \'/^random_seed[[:space:]]+/ { if (rep > 1) { val = (($2 + (rep - 1) * 1000003 + rseed * 7919) % 2147483646) + 1; printf "random_seed               %d\\n", val; next } } {print}\' "$inp_f" > "$inp_f.tmp" && mv "$inp_f.tmp" "$inp_f"',
                '    fi',
                '    if grep -q \'^gcmc_seed[[:space:]]\' "$inp_f" 2>/dev/null; then',
                '        awk -v rep="$run_num" -v rseed="$seed" \'/^gcmc_seed[[:space:]]+/ { if (rep > 1) { val = (($2 + (rep - 1) * 1000003 + rseed * 7919) % 2147483646) + 1; printf "gcmc_seed                 %d\\n", val; next } } {print}\' "$inp_f" > "$inp_f.tmp" && mv "$inp_f.tmp" "$inp_f"',
                '    fi',
                'done',
                "",
            ]
        )
        for st in steps:
            lines.append(f"{runner} {st}.inp > {st}.log")
        final_eq_re = f"{steps[-1]}.re" if steps else "eq_prod.re"
        lines.extend(
            [
                "",
                "incomplete_eq=()",
                f"for st in {' '.join(steps)}; do",
                '    if ! grep -q "terminated normally" "${st}.log" 2>/dev/null; then incomplete_eq+=("${st}.log"); fi',
                "done",
                'if [ ${#incomplete_eq[@]} -gt 0 ]; then',
                '    echo "ERROR: NEQ end-state eq logs incomplete: ${incomplete_eq[*]}" >&2',
                "    exit 1",
                "fi",
                f'final_re_keep="{final_eq_re}"',
                'if [ "${COMPACT_OUTPUTS:-0}" -eq 1 ]; then',
                '    if [ "${ARCHIVE_LOGS:-0}" -eq 1 ]; then',
                "        eq_logs=()",
                "        for lf in eq*.log; do",
                '            if [ -f "$lf" ]; then eq_logs+=("$lf"); fi',
                "        done",
                '        if [ ${#eq_logs[@]} -gt 0 ]; then',
                '            tar -czf "logs_eq_rep${run_num}.tar.gz" "${eq_logs[@]}"',
                '            rm -f -- "${eq_logs[@]}"',
                "        fi",
                "    fi",
                "    for gf in *.en *.top *.inp *.fep; do",
                '        if [ -e "$gf" ]; then rm -f -- "$gf"; fi',
                "    done",
                "    for df in *.dcd; do",
                '        if [ ! -e "$df" ]; then continue; fi',
                '        if [ "$df" = "eq_prod.dcd" ] || [ "$df" = "prod.dcd" ]; then continue; fi',
                '        rm -f -- "$df"',
                "    done",
                "    for rf in *.re; do",
                '        if [ ! -e "$rf" ]; then continue; fi',
                '        if [ "$rf" = "$final_re_keep" ]; then continue; fi',
                '        rm -f -- "$rf"',
                "    done",
                "fi",
                *render_scratch_sync(),
                "",
            ]
        )

        script_path = stage_dir / f"run{self.cfg.cluster}.sh"
        script_path.write_text("\n".join(lines))
        os.chmod(script_path, os.stat(script_path).st_mode | stat.S_IEXEC)
        return script_path

    def _write_neq_array_script(
        self,
        switch_dir: Path,
        leg_name: str,
        direction: Literal["forward", "reverse"],
        eq_source_dir: Path,
    ) -> Path:
        """Write ILFGrid embarrassingly parallel serial-``qdyn`` Slurm job-array script."""
        cluster_cfg = dict(CLUSTER_DICT[self.cfg.cluster])
        bins = self._q_binaries()
        temp_str = f"{self.cfg.temperature:.2f}"
        n_rep = int(self.cfg.replicates)
        n_sw = int(self.cfg.n_switches)
        total_tasks = n_rep * n_sw
        is_local = self.cfg.cluster in {"LOCAL", "LOCALP"}

        lines = ["#!/bin/bash"]
        if not is_local:
            # Explicit ILFGrid embarrassingly parallel directives: 1 serial qdyn task per array index,
            # --cpus-per-task=2 (CR_CPU_MEMORY hardware thread mapping), zero MPI overhead.
            if self.cfg.cluster == "ILF":
                lines.extend(
                    [
                        "#SBATCH --partition=cpu_jobs",
                        "#SBATCH --qos=cpu",
                        "#SBATCH --cpus-per-task=2",
                        "#SBATCH --nodes=1",
                        "#SBATCH --ntasks-per-node=1",
                        "#SBATCH --mem-per-cpu=512",
                        "#SBATCH --time=UNLIMITED",
                    ]
                )
            else:
                lines.extend(
                    [
                        f"#SBATCH --nodes=1",
                        f"#SBATCH --ntasks-per-node=1",
                        "#SBATCH --cpus-per-task=2",
                        "#SBATCH --mem-per-cpu=512",
                        f"#SBATCH --time={cluster_cfg['TIME']}",
                    ]
                )
            lines.extend(
                [
                    f"#SBATCH -J qneq_{leg_name}_{direction}",
                    f"#SBATCH --array=1-{total_tasks}",
                    "#SBATCH -o slurm.neq%a.%N.%j.out",
                ]
            )
            if "ACCOUNT" in cluster_cfg:
                lines.append(f"#SBATCH -A {cluster_cfg['ACCOUNT']}")

        lines.extend(
            [
                "",
                cluster_cfg.get("MODULES", "").rstrip(),
                f"qdyn={bins['QDYN']}",
                "export OMP_NUM_THREADS=1",
                "set -eo pipefail",
                "",
                f"temperature={temp_str}",
                f"n_switches={n_sw}",
                "task_id=${SLURM_ARRAY_TASK_ID:-1}",
                "rep=$(( (task_id - 1) / n_switches + 1 ))",
                "sw=$(( (task_id - 1) % n_switches + 1 ))",
                f'workdir="{switch_dir.resolve()}"',
                'inputfiles="$workdir/inputfiles"',
                f'snapdir="{eq_source_dir.resolve()}/$temperature/$rep/snapshots"',
                'rundir="$workdir/$temperature/$rep/$sw"',
                *render_scratch_preamble(
                    cluster_cfg,
                    compact_outputs=self.cfg.compact_outputs,
                    scratch_dir=self.cfg.scratch_dir,
                ),
                *render_scratch_enter(f"qneq_{leg_name}_{direction}"),
                'cp "$inputfiles/switch.inp" "$inputfiles/dualtop.top" "$inputfiles/FEP1.fep" .',
                'if [ -f "$snapdir/snap_${sw}.re" ]; then cp "$snapdir/snap_${sw}.re" start.re; else echo "ERROR: Missing snapshot $snapdir/snap_${sw}.re" >&2; exit 1; fi',
                f"seed=$(( ({int(self.cfg.random_seed)} + task_id * 17) % 32000 + 1 ))",
                'sed -i "s/T_VAR/$temperature/g" switch.inp',
                'sed -i "s/FEP_VAR/FEP1.fep/g" switch.inp',
                'sed -i "s/SEED_VAR/$seed/g" switch.inp',
                'if grep -q \'^gcmc_seed[[:space:]]\' switch.inp 2>/dev/null; then',
                '    awk -v rep="$rep" -v sw="$sw" -v rseed="$seed" \'/^gcmc_seed[[:space:]]+/ { if (rep > 1 || sw > 1) { val = (($2 + (rep - 1) * 1000003 + rseed * 7919) % 2147483646) + 1; printf "gcmc_seed                 %d\\n", val; next } } {print}\' switch.inp > switch.inp.tmp && mv switch.inp.tmp switch.inp',
                'fi',
                "",
                "# Run serial qdyn with zero MPI overhead",
                "$qdyn switch.inp > switch.log",
                'grep -q "terminated normally" switch.log 2>/dev/null || { echo "ERROR: switch $sw incomplete" >&2; exit 1; }',
                'if [ "${COMPACT_OUTPUTS:-0}" -eq 1 ]; then',
                '    if [ "${ARCHIVE_LOGS:-0}" -eq 1 ] && [ -f switch.log ]; then',
                "        gzip -f switch.log",
                "    fi",
                "    for gf in *.dcd *.en *.re *.top *.inp *.fep start.re; do",
                '        if [ -e "$gf" ]; then rm -f -- "$gf"; fi',
                "    done",
                "fi",
                *render_scratch_sync(),
                "",
            ]
        )

        script_path = switch_dir / f"run{self.cfg.cluster}.sh"
        script_path.write_text("\n".join(lines))
        os.chmod(script_path, os.stat(script_path).st_mode | stat.S_IEXEC)
        return script_path

    def _setup_endstate_eq(
        self,
        eq_dir: Path,
        job_name: str,
        pdb_path: Path,
        prm_path: Path,
        center: np.ndarray,
        solvate_cmd: str,
        solute_density: float,
        lambda1: str,
        lambda2: str,
        has_ligand: bool,
        lig_atoms: list[dict[str, Any]],
        lig_serials: list[int],
        fep_vdw_lines: list[str],
        cwt_serials: list[list[int]] | None,
        cwt_info: dict[str, Any] | None,
        boresch_params: BoreschParams | None,
        boresch_on: bool,
        seq_restraints: str,
        water_pdb_src: Path | None,
        cysbonds: str = "",
        reuse_top_from: Path | None = None,
        extra_seq_restraints: list[tuple[int, float]] | None = None,
        pad_gcmc_ghost_waters: int = 0,
        gcmc_enabled: bool = False,
        gcmc_center: Sequence[float] | None = None,
    ) -> dict[str, Any]:
        inputdir = eq_dir / "inputfiles"
        inputdir.mkdir(parents=True, exist_ok=True)
        resolved_extra_seq = list(extra_seq_restraints) if extra_seq_restraints else []
        if reuse_top_from is not None and (reuse_top_from / "dualtop.top").exists():
            for fname in ("dualtop.top", "top_p.pdb", "complexnotexcluded.pdb"):
                src_f = reuse_top_from / fname
                if src_f.exists():
                    (inputdir / fname).write_bytes(src_f.read_bytes())
        else:
            self._run_qprep(
                inputdir=inputdir,
                pdb_path=pdb_path,
                prm_path=prm_path,
                center=center,
                solvate_cmd=solvate_cmd,
                solute_density=solute_density,
                include_ligand_lib=has_ligand,
                include_cwt=cwt_info is not None,
                cwt_info=cwt_info,
                water_pdb_src=water_pdb_src,
                cysbonds=cysbonds,
                pad_gcmc_ghost_waters=pad_gcmc_ghost_waters,
            )

        # Refresh atom serials and Boresch anchors from qprep top_p.pdb
        top_p = inputdir / "top_p.pdb"
        remapped_boresch = boresch_params
        if top_p.exists() and not self.cfg.dry_run:
            recs, top_coords = _parse_pdb_coords(top_p)
            if has_ligand:
                lig_serials = [int(r[1]) for r in recs if r[4] == self.cfg.lig_resname]
            if cwt_serials is not None:
                cwt_atoms_top = [int(r[1]) for r in recs if r[4] == "CWT"]
                cwt_serials = [cwt_atoms_top[i : i + 3] for i in range(0, len(cwt_atoms_top), 3)]
            if boresch_params is not None or resolved_extra_seq:
                merged_recs, merged_coords = _parse_pdb_coords(pdb_path)
                merged_serial_to_xyz = {int(r[1]): xyz for r, xyz in zip(merged_recs, merged_coords)}
            if boresch_params is not None:
                remapped: list[int] = []
                for old_idx in (
                    boresch_params.iA,
                    boresch_params.iB,
                    boresch_params.iC,
                    boresch_params.ia,
                    boresch_params.ib,
                    boresch_params.ic,
                ):
                    target_xyz = merged_serial_to_xyz[old_idx]
                    dists = np.linalg.norm(top_coords - target_xyz[None, :], axis=1)
                    best = int(np.argmin(dists))
                    if dists[best] > 0.05:
                        raise RuntimeError(
                            f"Failed to remap Boresch anchor {old_idx} into top_p.pdb (min dist {dists[best]:.3f} A)"
                        )
                    remapped.append(int(recs[best][1]))
                remapped_boresch = BoreschParams(
                    iA=remapped[0],
                    iB=remapped[1],
                    iC=remapped[2],
                    ia=remapped[3],
                    ib=remapped[4],
                    ic=remapped[5],
                    r0=boresch_params.r0,
                    thA0_deg=boresch_params.thA0_deg,
                    thB0_deg=boresch_params.thB0_deg,
                    phA0_deg=boresch_params.phA0_deg,
                    phB0_deg=boresch_params.phB0_deg,
                    phC0_deg=boresch_params.phC0_deg,
                    kr=boresch_params.kr,
                    kthA=boresch_params.kthA,
                    kthB=boresch_params.kthB,
                    kphA=boresch_params.kphA,
                    kphB=boresch_params.kphB,
                    kphC=boresch_params.kphC,
                )
            if resolved_extra_seq:
                remapped_seq: list[tuple[int, float]] = []
                for old_idx, k_val in resolved_extra_seq:
                    target_xyz = merged_serial_to_xyz[old_idx]
                    dists = np.linalg.norm(top_coords - target_xyz[None, :], axis=1)
                    best = int(np.argmin(dists))
                    if dists[best] <= 0.05:
                        remapped_seq.append((int(recs[best][1]), float(k_val)))
                resolved_extra_seq = remapped_seq

        # Rebuild sequence restraints using refreshed topology serials
        eff_seq_lines: list[str] = []
        if seq_restraints == "__WATER_LEG__":
            if lig_serials:
                eff_seq_lines.append(f"{lig_serials[0]:<7d}{lig_serials[-1]:<7d} 1.0 0 1")
            if cwt_serials and cwt_info is not None:
                k_cwt = cwt_info["restraint_force_kcal_A2"]
                for grp in cwt_serials:
                    eff_seq_lines.append(f"{grp[0]:<6d} {grp[0]:<6d} {k_cwt:>4.1f} 0  0")
            for s_idx, k_val in resolved_extra_seq:
                eff_seq_lines.append(f"{s_idx:<6d} {s_idx:<6d} {k_val:>5.2f} 0  0")
            eff_seq = "\n".join(eff_seq_lines)
        elif seq_restraints == "__COMPLEX_LEG__":
            if cwt_serials and cwt_info is not None:
                k_cwt = cwt_info["restraint_force_kcal_A2"]
                for grp in cwt_serials:
                    eff_seq_lines.append(f"{grp[0]:<6d} {grp[0]:<6d} {k_cwt:>4.1f} 0  0")
            for s_idx, k_val in resolved_extra_seq:
                eff_seq_lines.append(f"{s_idx:<6d} {s_idx:<6d} {k_val:>5.2f} 0  0")
            eff_seq = "\n".join(eff_seq_lines)
        else:
            eff_seq = seq_restraints

        boresch_line = (
            remapped_boresch.to_q_line(ipsi=0, lambda_restr=1.0)
            if (boresch_on and remapped_boresch is not None)
            else ""
        )

        if has_ligand:
            self._write_neq_fep_file(
                inputdir / "FEP1.fep",
                lig_atoms=lig_atoms,
                lig_serials=lig_serials,
                fep_vdw_lines=fep_vdw_lines,
                cwt_serials=cwt_serials,
                cwt_info=cwt_info,
                stage_mode="combined",
            )

        stepsize = TIMESTEP_FS[self.cfg.timestep]
        eq_temps = [1, 50, 150, 275, "T_VAR"]
        eq_steps = [self.cfg.eq_steps] * 4 + [self.cfg.eq_final_steps]
        fep_arg = "FEP_VAR" if has_ligand else None

        eq_stems: list[str] = []
        for idx_eq, (t_eq, s_eq) in enumerate(zip(eq_temps, eq_steps), start=1):
            eq_seq = eff_seq
            if has_ligand and idx_eq <= 4 and lig_serials:
                eq_seq = f"{lig_serials[0]:<6d} {lig_serials[-1]:<6d} 10.0 0  0"
                if eff_seq:
                    eq_seq = f"{eq_seq}\n{eff_seq}"
            eq_dt, eq_bc, eq_nb = resolve_eq_stage_md_params(
                self.cfg.timestep,
                idx_eq,
                thermostat=self.cfg.thermostat if idx_eq == 5 else None,
                tau_t=self.cfg.tau_t if idx_eq == 5 else None,
            )
            eq_thermo = (
                self.cfg.thermostat
                if idx_eq == 5
                else ("berendsen" if self.cfg.thermostat is not None else None)
            )
            eq_seed = (
                derive_window_seed(1, 0, self.cfg.random_seed)
                if (idx_eq == 5 and self.cfg.thermostat == "csvr")
                else None
            )
            txt = self._render_md_inp(
                steps=s_eq,
                stepsize=eq_dt,
                temperature=t_eq,
                bath_coupling=eq_bc,
                interval_non_bond=eq_nb,
                lambda1=lambda1,
                lambda2=lambda2,
                final_file=f"eq{idx_eq}.re",
                fep_file=fep_arg,
                restart_file=f"eq{idx_eq - 1}.re" if idx_eq > 1 else None,
                trajectory_file=f"eq{idx_eq}.dcd",
                is_eq1=(idx_eq == 1),
                boresch_line=boresch_line,
                seq_restraints=eq_seq,
                charge_changing_solvent=has_ligand,
                thermostat=eq_thermo,
                random_seed=eq_seed,
            )
            (inputdir / f"eq{idx_eq}.inp").write_text(txt)
            eq_stems.append(f"eq{idx_eq}")

        prod_thermo = self.cfg.thermostat if self.cfg.thermostat is not None else "csvr"
        prod_bc = (
            self.cfg.tau_t
            if self.cfg.tau_t is not None
            else (100.0 if prod_thermo == "csvr" else 10.0)
        )
        prod_seed = (
            derive_window_seed(1, 1, self.cfg.random_seed)
            if prod_thermo == "csvr"
            else None
        )
        gcmc_sec_eq: str | None = None
        if gcmc_enabled:
            eff_gcmc_c = (
                self.cfg.gcmc_center
                if self.cfg.gcmc_center is not None
                else (gcmc_center if gcmc_center is not None else center)
            )
            gcmc_sec_eq = format_gcmc_section(
                center=eff_gcmc_c,
                radius_A=self.cfg.gcmc_radius_A,
                water_model=resolve_gcmc_water_model(self.cfg.forcefield, self.ff_spec.water_model),
                adams_b=self.cfg.gcmc_adams_b,
                cycle_interval=self.cfg.gcmc_interval,
                trials_per_cycle=self.cfg.gcmc_trials,
                n_ghost=self.cfg.gcmc_ghost_waters,
                n_init_active=0,
                gcmc_seed=derive_window_seed(1, 1, self.cfg.random_seed),
            )
        prod_txt = self._render_md_inp(
            steps=self.cfg.eq_prod_steps,
            stepsize=stepsize,
            temperature="T_VAR",
            bath_coupling=prod_bc,
            lambda1=lambda1,
            lambda2=lambda2,
            final_file="eq_prod.re",
            fep_file=fep_arg,
            restart_file="eq5.re",
            energy_file=None,
            trajectory_file="eq_prod.dcd",
            traj_atoms="all",
            is_eq1=False,
            boresch_line=boresch_line,
            seq_restraints=eff_seq,
            charge_changing_solvent=has_ligand,
            thermostat=prod_thermo,
            random_seed=prod_seed,
            gcmc_section=gcmc_sec_eq,
        )
        (inputdir / "eq_prod.inp").write_text(prod_txt)
        eq_stems.append("eq_prod")

        script_path = self._write_eq_run_script(eq_dir, job_name, eq_stems)
        return {
            "dir": str(eq_dir),
            "script": str(script_path),
            "steps": eq_stems,
            "lig_serials": lig_serials,
            "cwt_serials": cwt_serials,
            "remapped_boresch": remapped_boresch,
            "seq_restraints": eff_seq,
        }

    def _setup_switch_direction(
        self,
        switch_dir: Path,
        leg_name: str,
        direction: Literal["forward", "reverse"],
        eq_source_dir: Path,
        lig_atoms: list[dict[str, Any]],
        lig_serials: list[int],
        fep_vdw_lines: list[str],
        cwt_serials: list[list[int]] | None,
        cwt_info: dict[str, Any] | None,
        boresch_line: str,
        seq_restraints: str,
        gcmc_enabled: bool = False,
        gcmc_center: Sequence[float] | None = None,
    ) -> dict[str, Any]:
        inputdir = switch_dir / "inputfiles"
        inputdir.mkdir(parents=True, exist_ok=True)

        self._write_neq_fep_file(
            inputdir / "FEP1.fep",
            lig_atoms=lig_atoms,
            lig_serials=lig_serials,
            fep_vdw_lines=fep_vdw_lines,
            cwt_serials=cwt_serials,
            cwt_info=cwt_info,
            stage_mode="combined",
        )

        # Stage topology from equilibrium run if already built
        eq_top = eq_source_dir / "inputfiles" / "dualtop.top"
        if eq_top.exists():
            (inputdir / "dualtop.top").write_bytes(eq_top.read_bytes())

        # Q6 [neq_abfe] natively traverses u_eff = 1 - u when direction='reverse',
        # so both forward and reverse switch.inp MUST use the identical forward schedule
        # to guarantee bit-for-bit time-reversal symmetry!
        r_sched = self.cfg.restr_schedule_fwd if boresch_line else (0.0, 0.0, 0.0, 1.0)
        e_sched = self.cfg.elec_schedule_fwd
        v_sched = self.cfg.vdw_schedule_fwd
        l1, l2 = ("1.000", "0.000") if direction == "forward" else ("0.000", "1.000")

        neq_block = "\n".join(
            [
                f"direction       {direction}",
                "work_file       neq.work",
                f"work_interval   {self.cfg.work_interval}",
                f"restr_schedule  {_format_schedule(r_sched)}",
                f"elec_schedule   {_format_schedule(e_sched)}",
                f"vdw_schedule    {_format_schedule(v_sched)}",
            ]
        )

        stepsize = TIMESTEP_FS[self.cfg.timestep]
        switch_thermo = self.cfg.thermostat if self.cfg.thermostat is not None else "csvr"
        switch_bc = (
            self.cfg.tau_t
            if self.cfg.tau_t is not None
            else (100.0 if switch_thermo == "csvr" else 10.0)
        )
        gcmc_sec_sw: str | None = None
        if gcmc_enabled and gcmc_center is not None:
            gcmc_sec_sw = format_gcmc_section(
                center=gcmc_center,
                radius_A=self.cfg.gcmc_radius_A,
                water_model=resolve_gcmc_water_model(self.cfg.forcefield, self.ff_spec.water_model),
                adams_b=self.cfg.gcmc_adams_b,
                cycle_interval=self.cfg.gcmc_interval,
                trials_per_cycle=self.cfg.gcmc_trials,
                n_ghost=self.cfg.gcmc_ghost_waters,
                n_init_active=0,
                gcmc_seed=derive_window_seed(1, 1 if direction == "forward" else 2, self.cfg.random_seed),
            )
        inp_txt = self._render_md_inp(
            steps=self.cfg.switch_steps,
            stepsize=stepsize,
            temperature="T_VAR",
            bath_coupling=switch_bc,
            lambda1=l1,
            lambda2=l2,
            final_file="switch.re",
            fep_file="FEP_VAR",
            restart_file="start.re",
            energy_file=None,
            trajectory_file=None,
            is_eq1=False,
            initial_temp="T_VAR",
            boresch_line=boresch_line,
            seq_restraints=seq_restraints,
            neq_abfe_block=neq_block,
            charge_changing_solvent=True,
            thermostat=switch_thermo,
            gcmc_section=gcmc_sec_sw,
        )
        (inputdir / "switch.inp").write_text(inp_txt)
        script_path = self._write_neq_array_script(switch_dir, leg_name, direction, eq_source_dir)
        return {
            "dir": str(switch_dir),
            "direction": direction,
            "n_switches_per_rep": int(self.cfg.n_switches),
            "total_array_tasks": int(self.cfg.replicates * self.cfg.n_switches),
            "script": str(script_path),
            "restr_schedule": list(r_sched),
            "elec_schedule": list(e_sched),
            "vdw_schedule": list(v_sched),
        }

    def _write_snapshot_extraction_script(self, out_dir: Path) -> Path:
        script_path = out_dir / "extract_snapshots.py"
        script_text = '''#!/usr/bin/env python3
"""Extract end-state equilibrium snapshots from Q6 .dcd trajectories into binary .re files for NEQ-TI."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from QligFEP.qabfe.neq import extract_eq_snapshots
from QligFEP.qabfe.superposition import check_sbc_outer_consistency


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract Q6 .re snapshots from NEQ-TI end-state equilibrium runs.")
    parser.add_argument("--project-dir", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--burnin-frac", type=float, default=0.2)
    parser.add_argument("--tol-A", type=float, default=0.25)
    args = parser.parse_args()

    manifest = json.loads((args.project_dir / "run_manifest.json").read_text())
    center = np.asarray(manifest["center"], dtype=float)
    r_free = float(manifest["sphere_radius_A"])
    temp_str = f"{float(manifest['temperature_K']):.2f}"
    n_rep = int(manifest["replicates"])
    n_sw = int(manifest["n_switches_per_rep"])

    if manifest["mode"] == "abfe":
        apo_pdb = args.project_dir / "complex" / "apo_merged.pdb"
        holo_pdb = args.project_dir / "complex" / "complex_merged.pdb"
        if apo_pdb.exists() and holo_pdb.exists():
            sbc = check_sbc_outer_consistency(
                apo_pdb,
                holo_pdb,
                center=center,
                r_free=r_free,
                tol_A=args.tol_A,
                lig_resname=manifest["config"].get("lig_resname", "LIG"),
            )
            print(
                f"SBC outer consistency: consistent={sbc['consistent']}, "
                f"n_outer={sbc['n_outer_atoms']}, max_dev={sbc['max_deviation_A']:.4f} A"
            )
            if not sbc["consistent"]:
                raise RuntimeError(f"SBC outer-sphere mismatch exceeds {args.tol_A} A")

    eq_dirs: list[Path] = []
    if "water" in manifest.get("legs", {}):
        eq_dirs.append(Path(manifest["legs"]["water"]["water_coupled_eq"]["dir"]))
        eq_dirs.append(Path(manifest["legs"]["water"]["water_decoupled_eq"]["dir"]))
    if manifest["mode"] == "abfe" and "complex" in manifest.get("legs", {}):
        eq_dirs.append(Path(manifest["legs"]["complex"]["holo_eq"]["dir"]))
        eq_dirs.append(Path(manifest["legs"]["complex"]["decoupled_eq"]["dir"]))

    total = 0
    for eq_d in eq_dirs:
        n_w = extract_eq_snapshots(eq_d, temp_str, n_rep, n_sw, burnin_frac=args.burnin_frac)
        print(f"Extracted {n_w} snapshots from {eq_d}")
        total += n_w
    print(f"Done: extracted {total} total Q6 .re snapshots for {args.project_dir}")


if __name__ == "__main__":
    main()
'''
        script_path.write_text(script_text)
        os.chmod(script_path, os.stat(script_path).st_mode | stat.S_IEXEC)
        return script_path

    def run(self) -> dict[str, Any]:
        """Generate the complete NEQ-TI ABFE project tree and ``run_manifest.json``."""
        out_dir = self.cfg.out_dir
        out_dir.mkdir(parents=True, exist_ok=True)

        lig_atoms = _parse_lib_atoms(self.cfg.ligand_lib)
        lig_charge = float(sum(a["charge"] for a in lig_atoms))
        lig_records, lig_coords = _parse_pdb_coords(self.cfg.ligand_pdb)
        center = (
            np.asarray(self.cfg.center, dtype=float)
            if self.cfg.center is not None
            else lig_coords.mean(axis=0)
        )

        has_lipids = self.cfg.mode == "abfe" and has_membrane_lipids(self.cfg.protein_pdb)
        membrane_active = (
            self.cfg.membrane_preset == "on"
            or (self.cfg.membrane_preset == "auto" and has_lipids)
        )
        if membrane_active and not getattr(self.cfg, "_sphere_radius_explicit", False):
            self.cfg.sphere_radius = 28.0

        effective_charge_mode = self.cfg.charge_mode
        if effective_charge_mode == "auto":
            effective_charge_mode = "coion" if abs(lig_charge) > 0.01 else "none"

        cwt_info = (
            write_cwt_parameters(lig_charge, forcefield=self.cfg.forcefield)
            if effective_charge_mode == "coion" and abs(lig_charge) > 0.01
            else None
        )

        merged_prm_path = out_dir / "abfe_merged.prm"
        fep_vdw_lines = _merge_prm_files(
            self.ff_prm,
            self.cfg.ligand_prm,
            merged_prm_path,
            cwt_prm_text=cwt_info["prm_text"] if cwt_info is not None else None,
        )

        sigma_lig, dg_sym, sigma_method = resolve_ligand_symmetry(
            None,
            method=self.cfg.symmetry_correction,
            ligand_sigma=self.cfg.ligand_sigma,
            temperature=self.cfg.temperature,
        )

        dt_ps = round(TIMESTEP_FS[self.cfg.timestep] * 0.001, 6)
        neutralization_report: dict[str, Any] = {
            "mode": self.cfg.neutralize_sphere,
            "protect_radius_A": float(self.cfg.neutralize_protect_radius_A),
            "initial_env_net_charge": 0.0,
            "final_env_net_charge": 0.0,
            "neutralized_residues": [],
            "neutralizing_ions": [],
        }
        if self.cfg.mode == "hydration":
            neutralization_report["skipped_reason"] = "hydration_mode"
        manifest: dict[str, Any] = {
            "protocol": "neq",
            "mode": self.cfg.mode,
            "forcefield": self.cfg.forcefield,
            "charge_mode": effective_charge_mode,
            "env_charge_mode": self.cfg.env_charge_mode,
            "softcore_method": self.cfg.softcore_method,
            "sphere_radius_A": float(self.cfg.sphere_radius),
            "apbs_sphere_radius_A": float(self.cfg.sphere_radius),
            "apbs_eps_water": float(self.cfg.born_dielectric),
            "eps_water": float(self.cfg.born_dielectric),
            "center": center.tolist(),
            "sphere_center": center.tolist(),
            "membrane_slab_A": list(self.cfg.membrane_slab) if self.cfg.membrane_slab is not None else None,
            "membrane_core_slab_A": list(self.cfg.membrane_slab) if self.cfg.membrane_slab is not None else None,
            "lipid_atom_count_in_sphere": 0,
            "coion_xyz": None,
            "min_coion_lipid_dist_A": None,
            "ligand_charge": lig_charge,
            "ligand_sigma": int(sigma_lig),
            "sigma_lig": int(sigma_lig),
            "sigma_method": sigma_method,
            "dg_sym_kcal": float(dg_sym),
            "temperature_K": float(self.cfg.temperature),
            "cluster": self.cfg.cluster,
            "q_bin": str(self.cfg.q_bin) if self.cfg.q_bin else None,
            "n_switches_per_rep": int(self.cfg.n_switches),
            "replicates": int(self.cfg.replicates),
            "switch_steps": int(self.cfg.switch_steps),
            "switch_time_ps": float(self.cfg.switch_steps * dt_ps),
            "work_interval": int(self.cfg.work_interval),
            "dg_restr_on_bulk_kcal": 0.0,
            "dg_charge_water_kcal": 0.0,
            "dg_charge_complex_kcal": 0.0,
            "dg_charge_kcal": 0.0,
            "legs": {},
        }
        if self.cfg.membrane_preset != "off" or membrane_active:
            manifest["membrane_preset"] = self.cfg.membrane_preset
            manifest["membrane_preset_active"] = bool(membrane_active)
        if self.cfg.coion_env_restraint_k > 0.0:
            manifest["coion_env_restraint_k"] = float(self.cfg.coion_env_restraint_k)
        if self.cfg.neutralize_sphere != "off":
            manifest["neutralize_sphere"] = self.cfg.neutralize_sphere
            manifest["neutralization_report"] = neutralization_report
        if self.cfg.gcmc:
            eff_gcmc_center = (
                list(self.cfg.gcmc_center) if self.cfg.gcmc_center is not None else center.tolist()
            )
            manifest["gcmc"] = True
            manifest["gcmc_stages"] = list(self.cfg.gcmc_stages)
            manifest["gcmc_center"] = [float(v) for v in eff_gcmc_center]
            manifest["gcmc_radius_A"] = float(self.cfg.gcmc_radius_A)
            manifest["gcmc_water_model"] = resolve_gcmc_water_model(
                self.cfg.forcefield, self.ff_spec.water_model
            )
            manifest["gcmc_ghost_waters"] = int(self.cfg.gcmc_ghost_waters)
            manifest["gcmc_interval"] = int(self.cfg.gcmc_interval)
            manifest["gcmc_trials"] = int(self.cfg.gcmc_trials)
            manifest["gcmc_adams_b"] = (
                float(self.cfg.gcmc_adams_b) if self.cfg.gcmc_adams_b is not None else None
            )

        complex_cwt_info: dict[str, Any] | None = None
        r_ion_matched: float | None = None
        membrane_slab = None

        if self.cfg.mode == "abfe":
            complex_dir = out_dir / "complex"
            complex_dir.mkdir(parents=True, exist_ok=True)
            prot_records, _ = _parse_pdb_coords(self.cfg.protein_pdb)
            membrane_slab = (
                self.cfg.membrane_slab
                if self.cfg.membrane_slab is not None
                else detect_membrane_slab(self.cfg.protein_pdb)
            )
            manifest["membrane_slab_A"] = list(membrane_slab) if membrane_slab else None
            manifest["membrane_core_slab_A"] = list(membrane_slab) if membrane_slab else None
            manifest["lipid_atom_count_in_sphere"] = count_lipid_atoms_in_sphere(
                self.cfg.protein_pdb,
                center=center,
                sphere_radius=self.cfg.sphere_radius,
            )

            prot_solute_records = [r for r in prot_records if str(r[4]).strip() not in WATER_RESNAMES]
            prot_water_records = [r for r in prot_records if str(r[4]).strip() in WATER_RESNAMES]

            cysbond_cmds = detect_cysbonds(prot_records, self.cfg.cysbond)
            cysbond_str = "\n".join(cysbond_cmds)
            protected_resseqs: set[int] = set()
            for cmd in cysbond_cmds:
                for tok in cmd.split():
                    if ":SG" in tok:
                        try:
                            protected_resseqs.add(int(tok.split(":", 1)[0]))
                        except ValueError:
                            pass

            lib_defs = parse_ff_lib_residues(self.ff_lib)
            use_switch_atom = parse_ff_prm_switch_atoms(self.ff_prm)
            lig_heavy_coords = np.asarray(
                [
                    [float(r[8]), float(r[9]), float(r[10])]
                    for r in lig_records
                    if is_heavy_atom_record(r)
                ],
                dtype=float,
            )

            if self.cfg.neutralize_sphere == "boundary_titrate":
                prot_solute_records, neutralization_report = neutralize_sphere_boundary_titrate(
                    prot_solute_records,
                    lig_heavy_coords,
                    lib_defs,
                    center,
                    self.cfg.sphere_radius,
                    protect_radius_A=self.cfg.neutralize_protect_radius_A,
                    min_lig_dist_A=12.0,
                    protected_resseqs=protected_resseqs,
                    use_switch_atom=use_switch_atom,
                )
                manifest["neutralization_report"] = neutralization_report

            water_pdb_for_stages = self.cfg.water_pdb
            cwt_from_water_pdb: list[list[Any]] = []
            coion_relaxed_clearance = False
            if cwt_info is not None:
                min_sol_dist = 7.0 if membrane_active else 5.0
                min_lip_dist = 7.0 if membrane_active else 5.0
                if self.cfg.water_pdb is None:
                    if membrane_active:
                        try:
                            coion_sel = select_shell_safe_coion_water(
                                self.cfg.protein_pdb,
                                center=center,
                                sphere_radius=self.cfg.sphere_radius,
                                lig_resname=self.cfg.lig_resname,
                                min_solute_dist=min_sol_dist,
                                min_lipid_dist=min_lip_dist,
                                allow_fallback=False,
                            )
                        except ValueError:
                            coion_relaxed_clearance = True
                            coion_sel = select_shell_safe_coion_water(
                                self.cfg.protein_pdb,
                                center=center,
                                sphere_radius=self.cfg.sphere_radius,
                                lig_resname=self.cfg.lig_resname,
                                min_solute_dist=5.0,
                                min_lipid_dist=5.0,
                                allow_fallback=True,
                            )
                    else:
                        coion_sel = select_shell_safe_coion_water(
                            self.cfg.protein_pdb,
                            center=center,
                            sphere_radius=self.cfg.sphere_radius,
                            lig_resname=self.cfg.lig_resname,
                        )
                else:
                    wat_records, _ = _parse_pdb_coords(self.cfg.water_pdb)
                    comb_pdb = complex_dir / "_coion_search.pdb"
                    comb_lines: list[str] = []
                    ser_tmp = 0
                    wat_map: dict[int, list[Any]] = {}
                    for r in prot_solute_records:
                        ser_tmp += 1
                        rc = list(r)
                        rc[1] = ser_tmp
                        comb_lines.append(pdb_parse_out(rc))
                    for r in lig_records:
                        ser_tmp += 1
                        rc = list(r)
                        rc[1] = ser_tmp
                        rc[4] = self.cfg.lig_resname
                        comb_lines.append(pdb_parse_out(rc))
                    for r in wat_records:
                        ser_tmp += 1
                        rc = list(r)
                        rc[1] = ser_tmp
                        wat_map[ser_tmp] = r
                        comb_lines.append(pdb_parse_out(rc))
                    comb_pdb.write_text("\n".join(comb_lines) + "\n")
                    if membrane_active:
                        try:
                            coion_sel = select_shell_safe_coion_water(
                                comb_pdb,
                                center=center,
                                sphere_radius=self.cfg.sphere_radius,
                                lig_resname=self.cfg.lig_resname,
                                min_solute_dist=min_sol_dist,
                                min_lipid_dist=min_lip_dist,
                                allow_fallback=False,
                            )
                        except ValueError:
                            coion_relaxed_clearance = True
                            coion_sel = select_shell_safe_coion_water(
                                comb_pdb,
                                center=center,
                                sphere_radius=self.cfg.sphere_radius,
                                lig_resname=self.cfg.lig_resname,
                                min_solute_dist=5.0,
                                min_lipid_dist=5.0,
                                allow_fallback=True,
                            )
                    else:
                        coion_sel = select_shell_safe_coion_water(
                            comb_pdb,
                            center=center,
                            sphere_radius=self.cfg.sphere_radius,
                            lig_resname=self.cfg.lig_resname,
                        )
                    chosen_orig_serials = {int(wat_map[s][1]) for s in coion_sel["atom_indices"] if s in wat_map}
                    cwt_from_water_pdb = [wat_map[s] for s in coion_sel["atom_indices"] if s in wat_map]
                    filtered_wat_pdb = complex_dir / "water_without_coion.pdb"
                    filt_lines: list[str] = []
                    for raw_w in self.cfg.water_pdb.read_text().splitlines():
                        if raw_w.startswith(("ATOM  ", "HETATM")):
                            try:
                                ser_w = int(raw_w[6:11].strip())
                            except ValueError:
                                ser_w = -1
                            if ser_w in chosen_orig_serials:
                                continue
                        filt_lines.append(raw_w)
                    filtered_wat_pdb.write_text("\n".join(filt_lines) + "\n")
                    water_pdb_for_stages = filtered_wat_pdb
                    comb_pdb.unlink(missing_ok=True)
                r_ion_matched = float(coion_sel["r_ion"])
                manifest["complex_coion_water"] = coion_sel
                manifest["coion_xyz"] = [float(v) for v in coion_sel["xyz"]]
                manifest["min_coion_lipid_dist_A"] = coion_sel.get("clearances", {}).get("min_lipid_dist_A")
                if coion_relaxed_clearance:
                    manifest["coion_relaxed_clearance"] = True
                complex_cwt_info = cwt_info

            cwt_target_serials = (
                set(manifest["complex_coion_water"]["atom_indices"])
                if ("complex_coion_water" in manifest and not cwt_from_water_pdb)
                else set()
            )
            placed_counterions: list[dict[str, Any]] = []
            counterion_replaced_wat_serials: set[int] = set()
            if self.cfg.neutralize_sphere == "counterions":
                wat_recs_ci = (
                    _parse_pdb_coords(water_pdb_for_stages)[0]
                    if water_pdb_for_stages is not None and water_pdb_for_stages.exists()
                    else prot_water_records
                )
                ci_res = place_sphere_counterions(
                    prot_solute_records,
                    lig_coords,
                    lib_defs,
                    center,
                    self.cfg.sphere_radius,
                    water_records=wat_recs_ci,
                    coion_xyz=manifest.get("coion_xyz"),
                    exclude_water_serials=cwt_target_serials if water_pdb_for_stages is None else None,
                    min_clearance_A=6.0,
                    restraint_k=2.0,
                    use_switch_atom=use_switch_atom,
                )
                placed_counterions = ci_res["ions"]
                counterion_replaced_wat_serials = set(ci_res["replaced_water_serials"])
                neutralization_report = ci_res["report"]
                manifest["neutralization_report"] = neutralization_report
                if water_pdb_for_stages is not None and counterion_replaced_wat_serials:
                    filtered_ci_wat = complex_dir / "water_without_counterions.pdb"
                    filt_ci_lines: list[str] = []
                    for raw_w in water_pdb_for_stages.read_text().splitlines():
                        if raw_w.startswith(("ATOM  ", "HETATM")):
                            try:
                                ser_w = int(raw_w[6:11].strip())
                            except ValueError:
                                ser_w = -1
                            if ser_w in counterion_replaced_wat_serials:
                                continue
                        filt_ci_lines.append(raw_w)
                    filtered_ci_wat.write_text("\n".join(filt_ci_lines) + "\n")
                    water_pdb_for_stages = filtered_ci_wat

            complex_merged_pdb = complex_dir / "complex_merged.pdb"
            apo_merged_pdb = complex_dir / "apo_merged.pdb"
            serial = 0
            resseq = 0
            holo_lines: list[str] = []
            apo_lines: list[str] = []
            merged_prot_records: list[list[Any]] = []
            complex_cwt_serials_list: list[int] = []
            extra_seq_restraints: list[tuple[int, float]] = []
            for rec in prot_solute_records:
                serial += 1
                rec_copy = list(rec)
                rec_copy[1] = serial
                merged_prot_records.append(rec_copy)
                line_out = pdb_parse_out(rec_copy)
                holo_lines.append(line_out)
                apo_lines.append(line_out)
                resseq = max(resseq, int(rec[6]))

            resseq += 1
            lig_serials_complex: list[int] = []
            for rec in lig_records:
                serial += 1
                rec_copy = list(rec)
                rec_copy[1] = serial
                rec_copy[4] = self.cfg.lig_resname
                rec_copy[6] = resseq
                lig_serials_complex.append(serial)
                holo_lines.append(pdb_parse_out(rec_copy))

            cwt_source_recs = (
                cwt_from_water_pdb
                if cwt_from_water_pdb
                else [rec for rec in prot_water_records if rec[1] in cwt_target_serials]
            )
            if cwt_source_recs:
                resseq += 1
                for aname, rec in zip(("O", "H1", "H2"), cwt_source_recs):
                    serial += 1
                    rec_copy = list(rec)
                    rec_copy[1] = serial
                    rec_copy[2] = aname
                    rec_copy[4] = "CWT"
                    rec_copy[6] = resseq
                    complex_cwt_serials_list.append(serial)
                    line_out = pdb_parse_out(rec_copy)
                    holo_lines.append(line_out)
                    apo_lines.append(line_out)

            for ci in placed_counterions:
                resseq += 1
                serial += 1
                ci_elem = "Na" if "NA" in ci["resname"].upper() or "SOD" in ci["resname"].upper() else "Cl"
                ci_rec = [
                    "ATOM  ",
                    serial,
                    ci["atom_name"],
                    " ",
                    ci["resname"],
                    " ",
                    resseq,
                    " ",
                    ci["xyz"][0],
                    ci["xyz"][1],
                    ci["xyz"][2],
                    1.0,
                    0.0,
                    f"{ci_elem:>2s}",
                    "  ",
                ]
                extra_seq_restraints.append((serial, float(ci.get("restraint_k", 2.0))))
                line_out = pdb_parse_out(ci_rec)
                holo_lines.append(line_out)
                apo_lines.append(line_out)

            if self.cfg.coion_env_restraint_k > 0.0 and manifest.get("coion_xyz") is not None:
                env_restr_serials = select_coion_env_restraint_atoms(
                    merged_prot_records,
                    manifest["coion_xyz"],
                    radius_A=8.0,
                    lig_resname=self.cfg.lig_resname,
                )
                for s_env in env_restr_serials:
                    extra_seq_restraints.append((s_env, float(self.cfg.coion_env_restraint_k)))
                manifest["coion_env_restraint_atom_count"] = len(env_restr_serials)

            skip_wat_serials = cwt_target_serials | counterion_replaced_wat_serials
            if self.cfg.water_pdb is None:
                for rec in prot_water_records:
                    if rec[1] in skip_wat_serials:
                        continue
                    serial += 1
                    rec_copy = list(rec)
                    rec_copy[1] = serial
                    line_out = pdb_parse_out(rec_copy)
                    holo_lines.append(line_out)
                    apo_lines.append(line_out)

            complex_merged_pdb.write_text("\n".join(holo_lines) + "\n")
            apo_merged_pdb.write_text("\n".join(apo_lines) + "\n")

            boresch_params, boresch_diag = select_boresch_anchors(
                complex_merged_pdb,
                trajectory_path=self.cfg.trajectory_path,
                lig_resname=self.cfg.lig_resname,
                default_kr=self.cfg.kr,
                default_kangle=self.cfg.kangle,
                default_kdihedral=self.cfg.kdihedral,
                temperature=self.cfg.temperature,
            )
            dg_restr_bulk = analytical_dg_restr(boresch_params, temperature=self.cfg.temperature)
            manifest["dg_restr_on_bulk_kcal"] = float(dg_restr_bulk)
            manifest["boresch_diagnostics"] = boresch_diag
            (out_dir / "boresch_params.json").write_text(json.dumps(boresch_params.to_dict(), indent=2) + "\n")

            if self.cfg.ligand_sigma is None and self.cfg.symmetry_correction == "anchor":
                sym_source = self.cfg.ligand_sdf or self.cfg.ligand_pdb
                if sym_source is not None and sym_source.exists():
                    try:
                        serial_to_idx = {s: idx for idx, s in enumerate(lig_serials_complex)}
                        anchor_xyz = [
                            lig_coords[serial_to_idx[s]]
                            for s in (boresch_params.ia, boresch_params.ib, boresch_params.ic)
                        ]
                        sigma_lig, dg_sym, sigma_method = resolve_ligand_symmetry(
                            sym_source,
                            method="anchor",
                            anchor_coords=anchor_xyz,
                            temperature=self.cfg.temperature,
                        )
                    except Exception as exc:
                        logger.warning(f"Anchor symmetry analysis skipped for {sym_source}: {exc}")
                        sigma_lig, dg_sym, sigma_method = 1, 0.0, "anchor"
                    manifest["ligand_sigma"] = int(sigma_lig)
                    manifest["sigma_lig"] = int(sigma_lig)
                    manifest["sigma_method"] = sigma_method
                    manifest["dg_sym_kcal"] = float(dg_sym)

            solvate_complex = "4 water.pdb" if self.cfg.water_pdb is not None else "1 HOH"
            complex_cwt_triples = (
                [complex_cwt_serials_list[i : i + 3] for i in range(0, len(complex_cwt_serials_list), 3)]
                if complex_cwt_serials_list
                else None
            )
            solute_density = 0.045 if membrane_slab is not None else 0.05794

            cysbond_cmds = detect_cysbonds(prot_records, self.cfg.cysbond)
            cysbond_str = "\n".join(cysbond_cmds)

            cpx_gcmc = bool(self.cfg.gcmc and any(s.startswith("complex/") for s in self.cfg.gcmc_stages))
            cpx_pad = int(self.cfg.gcmc_ghost_waters) if cpx_gcmc else 0
            eff_gcmc_c = tuple(self.cfg.gcmc_center) if self.cfg.gcmc_center is not None else tuple(center.tolist())

            holo_restr_on = bool(self.cfg.restr_schedule_fwd[0] > 0.5)
            holo_eq_info = self._setup_endstate_eq(
                complex_dir / "holo_eq",
                job_name="qneq_holo_eq",
                pdb_path=complex_merged_pdb,
                prm_path=merged_prm_path,
                center=center,
                solvate_cmd=solvate_complex,
                solute_density=solute_density,
                lambda1="1.000",
                lambda2="0.000",
                has_ligand=True,
                lig_atoms=lig_atoms,
                lig_serials=lig_serials_complex,
                fep_vdw_lines=fep_vdw_lines,
                cwt_serials=complex_cwt_triples,
                cwt_info=complex_cwt_info,
                boresch_params=boresch_params,
                boresch_on=holo_restr_on,
                seq_restraints="__COMPLEX_LEG__",
                water_pdb_src=water_pdb_for_stages,
                cysbonds=cysbond_str,
                extra_seq_restraints=extra_seq_restraints,
                pad_gcmc_ghost_waters=cpx_pad,
                gcmc_enabled=cpx_gcmc,
                gcmc_center=eff_gcmc_c,
            )
            cpx_lig_ser = holo_eq_info["lig_serials"]
            cpx_cwt_ser = holo_eq_info["cwt_serials"]
            cpx_boresch = holo_eq_info["remapped_boresch"] or boresch_params
            cpx_seq = holo_eq_info["seq_restraints"]
            b_line_on = cpx_boresch.to_q_line(ipsi=0, lambda_restr=1.0)

            decoupled_eq_info = self._setup_endstate_eq(
                complex_dir / "decoupled_eq",
                job_name="qneq_dec_eq",
                pdb_path=complex_merged_pdb,
                prm_path=merged_prm_path,
                center=center,
                solvate_cmd=solvate_complex,
                solute_density=solute_density,
                lambda1="0.000",
                lambda2="1.000",
                has_ligand=True,
                lig_atoms=lig_atoms,
                lig_serials=cpx_lig_ser,
                fep_vdw_lines=fep_vdw_lines,
                cwt_serials=cpx_cwt_ser,
                cwt_info=complex_cwt_info,
                boresch_params=boresch_params,
                boresch_on=True,
                seq_restraints="__COMPLEX_LEG__",
                water_pdb_src=water_pdb_for_stages,
                cysbonds=cysbond_str,
                reuse_top_from=complex_dir / "holo_eq" / "inputfiles",
                extra_seq_restraints=extra_seq_restraints,
                pad_gcmc_ghost_waters=cpx_pad,
                gcmc_enabled=cpx_gcmc,
                gcmc_center=eff_gcmc_c,
            )
            cpx_fwd_info = self._setup_switch_direction(
                complex_dir / "forward",
                leg_name="complex",
                direction="forward",
                eq_source_dir=complex_dir / "holo_eq",
                lig_atoms=lig_atoms,
                lig_serials=cpx_lig_ser,
                fep_vdw_lines=fep_vdw_lines,
                cwt_serials=cpx_cwt_ser,
                cwt_info=complex_cwt_info,
                boresch_line=b_line_on,
                seq_restraints=cpx_seq,
                gcmc_enabled=cpx_gcmc,
                gcmc_center=eff_gcmc_c,
            )
            cpx_rev_info = self._setup_switch_direction(
                complex_dir / "reverse",
                leg_name="complex",
                direction="reverse",
                eq_source_dir=complex_dir / "decoupled_eq",
                lig_atoms=lig_atoms,
                lig_serials=cpx_lig_ser,
                fep_vdw_lines=fep_vdw_lines,
                cwt_serials=cpx_cwt_ser,
                cwt_info=complex_cwt_info,
                boresch_line=b_line_on,
                seq_restraints=cpx_seq,
                gcmc_enabled=cpx_gcmc,
                gcmc_center=eff_gcmc_c,
            )
            manifest["legs"]["complex"] = {
                "holo_eq": {k: holo_eq_info[k] for k in ("dir", "script", "steps")},
                "decoupled_eq": {k: decoupled_eq_info[k] for k in ("dir", "script", "steps")},
                "forward": cpx_fwd_info,
                "reverse": cpx_rev_info,
            }

        # Water leg
        water_dir = out_dir / "water"
        water_dir.mkdir(parents=True, exist_ok=True)
        water_merged_pdb = water_dir / "water_merged.pdb"
        serial = 0
        lig_serials_water: list[int] = []
        water_lines: list[str] = []
        for rec in lig_records:
            serial += 1
            rec_copy = list(rec)
            rec_copy[1] = serial
            rec_copy[4] = self.cfg.lig_resname
            rec_copy[6] = 1
            lig_serials_water.append(serial)
            water_lines.append(pdb_parse_out(rec_copy))

        water_cwt_serials: list[list[int]] | None = None
        water_cwt_o_xyz: list[float] | None = None
        if cwt_info is not None:
            r_ion = r_ion_matched if r_ion_matched is not None else max(10.0, self.cfg.sphere_radius - 10.0)
            water_cwt_serials = []
            for i_cwt in range(cwt_info["n_cwt"]):
                ang = 2.0 * np.pi * i_cwt / max(1, cwt_info["n_cwt"])
                cwt_pos = build_coion_water_leg_position(
                    center,
                    r_ion,
                    direction=(np.cos(ang), np.sin(ang), 0.0),
                    water_model=self.water_model,
                )
                if water_cwt_o_xyz is None:
                    water_cwt_o_xyz = [float(v) for v in cwt_pos["O"]]
                resseq_cwt = 2 + i_cwt
                grp_serials = []
                for aname, elem in (("O", " O"), ("H1", " H"), ("H2", " H")):
                    serial += 1
                    grp_serials.append(serial)
                    water_lines.append(
                        pdb_parse_out(
                            ["ATOM  ", serial, aname, " ", "CWT", " ", resseq_cwt, " ", *cwt_pos[aname], 1.0, 0.0, elem, "  "]
                        )
                    )
                water_cwt_serials.append(grp_serials)
            manifest["water_coion_r_ion_A"] = float(r_ion)
            if manifest["coion_xyz"] is None and water_cwt_o_xyz is not None:
                manifest["coion_xyz"] = list(water_cwt_o_xyz)

        water_merged_pdb.write_text("\n".join(water_lines) + "\n")

        wat_gcmc = bool(self.cfg.gcmc and any(s.startswith("water/") for s in self.cfg.gcmc_stages))
        wat_pad = int(self.cfg.gcmc_ghost_waters) if wat_gcmc else 0
        eff_gcmc_c_wat = tuple(self.cfg.gcmc_center) if self.cfg.gcmc_center is not None else tuple(center.tolist())
        wat_coupled_info = self._setup_endstate_eq(
            water_dir / "water_coupled_eq",
            job_name="qneq_wat_cpl_eq",
            pdb_path=water_merged_pdb,
            prm_path=merged_prm_path,
            center=center,
            solvate_cmd="1 HOH",
            solute_density=0.05794,
            lambda1="1.000",
            lambda2="0.000",
            has_ligand=True,
            lig_atoms=lig_atoms,
            lig_serials=lig_serials_water,
            fep_vdw_lines=fep_vdw_lines,
            cwt_serials=water_cwt_serials,
            cwt_info=cwt_info,
            boresch_params=None,
            boresch_on=False,
            seq_restraints="__WATER_LEG__",
            water_pdb_src=None,
            pad_gcmc_ghost_waters=wat_pad,
            gcmc_enabled=wat_gcmc,
            gcmc_center=eff_gcmc_c_wat,
        )
        wat_lig_ser = wat_coupled_info["lig_serials"]
        wat_cwt_ser = wat_coupled_info["cwt_serials"]
        wat_seq = wat_coupled_info["seq_restraints"]

        wat_decoupled_info = self._setup_endstate_eq(
            water_dir / "water_decoupled_eq",
            job_name="qneq_wat_dec_eq",
            pdb_path=water_merged_pdb,
            prm_path=merged_prm_path,
            center=center,
            solvate_cmd="1 HOH",
            solute_density=0.05794,
            lambda1="0.000",
            lambda2="1.000",
            has_ligand=True,
            lig_atoms=lig_atoms,
            lig_serials=wat_lig_ser,
            fep_vdw_lines=fep_vdw_lines,
            cwt_serials=wat_cwt_ser,
            cwt_info=cwt_info,
            boresch_params=None,
            boresch_on=False,
            seq_restraints="__WATER_LEG__",
            water_pdb_src=None,
            reuse_top_from=water_dir / "water_coupled_eq" / "inputfiles",
            pad_gcmc_ghost_waters=wat_pad,
            gcmc_enabled=wat_gcmc,
            gcmc_center=eff_gcmc_c_wat,
        )
        wat_fwd_info = self._setup_switch_direction(
            water_dir / "forward",
            leg_name="water",
            direction="forward",
            eq_source_dir=water_dir / "water_coupled_eq",
            lig_atoms=lig_atoms,
            lig_serials=wat_lig_ser,
            fep_vdw_lines=fep_vdw_lines,
            cwt_serials=wat_cwt_ser,
            cwt_info=cwt_info,
            boresch_line="",
            seq_restraints=wat_seq,
            gcmc_enabled=wat_gcmc,
            gcmc_center=eff_gcmc_c_wat,
        )
        wat_rev_info = self._setup_switch_direction(
            water_dir / "reverse",
            leg_name="water",
            direction="reverse",
            eq_source_dir=water_dir / "water_decoupled_eq",
            lig_atoms=lig_atoms,
            lig_serials=wat_lig_ser,
            fep_vdw_lines=fep_vdw_lines,
            cwt_serials=wat_cwt_ser,
            cwt_info=cwt_info,
            boresch_line="",
            seq_restraints=wat_seq,
            gcmc_enabled=wat_gcmc,
            gcmc_center=eff_gcmc_c_wat,
        )
        manifest["legs"]["water"] = {
            "water_coupled_eq": {k: wat_coupled_info[k] for k in ("dir", "script", "steps")},
            "water_decoupled_eq": {k: wat_decoupled_info[k] for k in ("dir", "script", "steps")},
            "forward": wat_fwd_info,
            "reverse": wat_rev_info,
        }

        # Charge correction (analytical Born / APBS PB, Q_prot & perstate_born aware)
        water_qprep_out = out_dir / "water" / "water_coupled_eq" / "inputfiles" / "qprep.out"
        complex_qprep_out = out_dir / "complex" / "holo_eq" / "inputfiles" / "qprep.out"
        water_born = extract_engine_born_params(
            water_qprep_out,
            fallback_radius=self.cfg.sphere_radius,
            fallback_eps=self.cfg.born_dielectric,
        )
        complex_born = (
            extract_engine_born_params(
                complex_qprep_out,
                fallback_radius=self.cfg.sphere_radius,
                fallback_eps=self.cfg.born_dielectric,
            )
            if self.cfg.mode == "abfe"
            else None
        )
        apbs_r_water = float(water_born["sphere_radius_A"])
        apbs_eps_water = float(water_born["eps_water"])
        apbs_r_complex = float(complex_born["sphere_radius_A"]) if complex_born is not None else apbs_r_water
        apbs_eps_complex = float(complex_born["eps_water"]) if complex_born is not None else apbs_eps_water
        manifest["apbs_sphere_radius_water_A"] = apbs_r_water
        if self.cfg.mode == "abfe":
            manifest["apbs_sphere_radius_complex_A"] = apbs_r_complex
            manifest["apbs_sphere_radius_A"] = apbs_r_complex
            manifest["apbs_eps_water"] = apbs_eps_complex
            manifest["eps_water"] = apbs_eps_complex
        else:
            manifest["apbs_sphere_radius_A"] = apbs_r_water
            manifest["apbs_eps_water"] = apbs_eps_water
            manifest["eps_water"] = apbs_eps_water
        if (
            self.ff_spec.ligand_offxml is not None
            or abs(float(manifest["apbs_eps_water"]) - BORN_DIELECTRIC_DEFAULT) > 1e-6
        ):
            manifest["forcefield_id"] = self.ff_spec.id
            manifest["offxml_sha256"] = extract_offxml_sha256(self.cfg.ligand_prm, self.ff_prm)

        complex_env_charge = 0.0
        if self.cfg.mode == "abfe" and not self.cfg.dry_run:
            if complex_qprep_out.exists():
                import re as _re

                m_q = _re.search(r"total charge of not excluded:\s*([-+0-9.]+)", complex_qprep_out.read_text())
                if m_q:
                    complex_env_charge = float(m_q.group(1)) - lig_charge
                    if self.cfg.neutralize_sphere != "off":
                        neutralization_report["final_env_net_charge"] = float(complex_env_charge)
                        manifest["neutralization_report"] = neutralization_report
        elif self.cfg.mode == "abfe" and self.cfg.neutralize_sphere != "off":
            complex_env_charge = float(neutralization_report.get("final_env_net_charge", 0.0))
        manifest["complex_env_net_charge"] = float(complex_env_charge)

        if abs(lig_charge) > 0.01:
            if self.cfg.dry_run:
                if effective_charge_mode in {"pb", "coion"} and self.cfg.run_pb:
                    logger.warning(
                        "Deferring APBS outer-sphere charge correction in --dry-run mode "
                        "(complex_env_net_charge requires qprep.out from a live setup)."
                    )
                    manifest["apbs_deferred_dry_run"] = True
                manifest["dg_charge_water_kcal"] = 0.0
                manifest["dg_charge_complex_kcal"] = 0.0
                manifest["dg_charge_kcal"] = 0.0
            elif effective_charge_mode == "pb":
                pqr_rows = [
                    [float(c[0]), float(c[1]), float(c[2]), float(a["charge"]), 2.0]
                    for c, a in zip(lig_coords, lig_atoms)
                ]
                if self.cfg.run_pb and self.cfg.apbs_bin.exists():
                    pb_wat = compute_pb_outer_sphere_correction(
                        pqr_rows,
                        center=center,
                        sphere_radius=apbs_r_water,
                        eps_water=apbs_eps_water,
                        env_net_charge=0.0,
                        subtract_isotropic_born=True,
                        temperature=self.cfg.temperature,
                        apbs_bin=self.cfg.apbs_bin,
                    )
                    manifest["pb_water"] = pb_wat
                    manifest["dg_charge_water_kcal"] = pb_wat["dg_pb_outer_kcal"]
                    if self.cfg.mode == "abfe":
                        prot_heavy, lipid_hydro, _ = extract_protein_and_lipid_coords(self.cfg.protein_pdb)
                        dist_pdb = (
                            complex_qprep_out.parent / "complexnotexcluded.pdb"
                            if (complex_qprep_out.parent / "complexnotexcluded.pdb").exists()
                            else complex_qprep_out.parent / "top_p.pdb"
                        )
                        env_dist_pqr = (
                            extract_interior_solute_pqr(
                                complex_qprep_out.parent / "dualtop.top",
                                dist_pdb,
                                center=center,
                                sphere_radius=apbs_r_complex,
                                exclude_resnames=(self.cfg.lig_resname, "LID", "CWT"),
                                notexcluded_pdb=(
                                    complex_qprep_out.parent / "complexnotexcluded.pdb"
                                    if (complex_qprep_out.parent / "complexnotexcluded.pdb").exists()
                                    else None
                                ),
                            )
                            if self.cfg.env_charge_mode == "distributed"
                            else None
                        )
                        pb_cpx = compute_pb_outer_sphere_correction(
                            pqr_rows,
                            center=center,
                            sphere_radius=apbs_r_complex,
                            eps_water=apbs_eps_complex,
                            eps_protein=4.0,
                            membrane_slab=membrane_slab,
                            exterior_protein_coords=prot_heavy,
                            interior_lipid_coords=lipid_hydro,
                            env_net_charge=0.0 if self.cfg.env_charge_mode == "distributed" else complex_env_charge,
                            env_charge_mode=self.cfg.env_charge_mode,
                            env_distributed_pqr=env_dist_pqr,
                            filter_env_by_radius=False,
                            subtract_isotropic_born=True,
                            temperature=self.cfg.temperature,
                            apbs_bin=self.cfg.apbs_bin,
                        )
                        manifest["pb_complex"] = pb_cpx
                        manifest["dg_charge_complex_kcal"] = pb_cpx["dg_pb_outer_kcal"]
                        manifest["dg_charge_kcal"] = float(
                            pb_cpx["dg_pb_outer_kcal"] - pb_wat["dg_pb_outer_kcal"]
                        )
                else:
                    manifest["dg_charge_water_kcal"] = 0.0
                    manifest["dg_charge_complex_kcal"] = 0.0
                    manifest["dg_charge_kcal"] = 0.0
            elif effective_charge_mode == "coion":
                if self.cfg.run_pb and self.cfg.apbs_bin.exists() and water_cwt_o_xyz is not None:
                    pqr_lig = [
                        [float(c[0]), float(c[1]), float(c[2]), float(a["charge"]), 2.0]
                        for c, a in zip(lig_coords, lig_atoms)
                    ]
                    coion_idx = len(pqr_lig)
                    pqr_wat = [*pqr_lig, [water_cwt_o_xyz[0], water_cwt_o_xyz[1], water_cwt_o_xyz[2], 0.0, 2.0]]
                    pb_wat = compute_pb_outer_sphere_correction(
                        pqr_wat,
                        center=center,
                        sphere_radius=apbs_r_water,
                        eps_water=apbs_eps_water,
                        coion_atom_index=coion_idx,
                        coion_charge=lig_charge,
                        env_net_charge=0.0,
                        subtract_isotropic_born=True,
                        temperature=self.cfg.temperature,
                        apbs_bin=self.cfg.apbs_bin,
                    )
                    manifest["pb_water"] = pb_wat
                    manifest["dg_charge_water_kcal"] = float(pb_wat["dg_pb_outer_kcal"])
                    if self.cfg.mode == "abfe" and "complex_coion_water" in manifest:
                        cpx_ion_xyz = manifest["complex_coion_water"]["xyz"]
                        pqr_cpx = [*pqr_lig, [float(cpx_ion_xyz[0]), float(cpx_ion_xyz[1]), float(cpx_ion_xyz[2]), 0.0, 2.0]]
                        prot_heavy, lipid_hydro, _ = extract_protein_and_lipid_coords(self.cfg.protein_pdb)
                        dist_pdb = (
                            complex_qprep_out.parent / "complexnotexcluded.pdb"
                            if (complex_qprep_out.parent / "complexnotexcluded.pdb").exists()
                            else complex_qprep_out.parent / "top_p.pdb"
                        )
                        env_dist_pqr = (
                            extract_interior_solute_pqr(
                                complex_qprep_out.parent / "dualtop.top",
                                dist_pdb,
                                center=center,
                                sphere_radius=apbs_r_complex,
                                exclude_resnames=(self.cfg.lig_resname, "LID", "CWT"),
                                notexcluded_pdb=(
                                    complex_qprep_out.parent / "complexnotexcluded.pdb"
                                    if (complex_qprep_out.parent / "complexnotexcluded.pdb").exists()
                                    else None
                                ),
                            )
                            if self.cfg.env_charge_mode == "distributed"
                            else None
                        )
                        pb_cpx = compute_pb_outer_sphere_correction(
                            pqr_cpx,
                            center=center,
                            sphere_radius=apbs_r_complex,
                            eps_water=apbs_eps_complex,
                            eps_protein=4.0,
                            membrane_slab=membrane_slab,
                            exterior_protein_coords=prot_heavy,
                            interior_lipid_coords=lipid_hydro,
                            coion_atom_index=coion_idx,
                            coion_charge=lig_charge,
                            env_net_charge=0.0 if self.cfg.env_charge_mode == "distributed" else (0.0 if self.cfg.env_charge_mode == "none" else complex_env_charge),
                            env_charge_mode=self.cfg.env_charge_mode,
                            env_distributed_pqr=env_dist_pqr,
                            filter_env_by_radius=False,
                            subtract_isotropic_born=True,
                            temperature=self.cfg.temperature,
                            apbs_bin=self.cfg.apbs_bin,
                        )
                        manifest["pb_complex"] = pb_cpx
                        manifest["dg_charge_complex_kcal"] = float(pb_cpx["dg_pb_outer_kcal"])
                        manifest["dg_charge_kcal"] = float(
                            pb_cpx["dg_pb_outer_kcal"] - pb_wat["dg_pb_outer_kcal"]
                        )
                    else:
                        manifest["dg_charge_complex_kcal"] = 0.0
                        manifest["dg_charge_kcal"] = 0.0
                else:
                    manifest["dg_charge_water_kcal"] = 0.0
                    manifest["dg_charge_complex_kcal"] = 0.0
                    manifest["dg_charge_kcal"] = 0.0

        snap_script = self._write_snapshot_extraction_script(out_dir)
        manifest["snapshot_script"] = str(snap_script)
        if self.cfg.cluster not in {"LOCAL", "LOCALP"}:
            import sys as _sys

            py_exe = _sys.executable
            src_root = str(Path(__file__).resolve().parents[2])
            run_sh = f"run{self.cfg.cluster}.sh"
            ext_sh = out_dir / "run_extract_snapshots.sh"
            ext_lines = [
                "#!/bin/bash",
                "#SBATCH --partition=cpu_jobs" if self.cfg.cluster == "ILF" else "#SBATCH --nodes=1",
                "#SBATCH --qos=cpu" if self.cfg.cluster == "ILF" else "#SBATCH --ntasks-per-node=1",
                "#SBATCH --cpus-per-task=2",
                "#SBATCH --mem=2G",
                "#SBATCH -J qneq_extract",
                "#SBATCH -o slurm.extract.%j.out",
                "set -euo pipefail",
                f'PYTHONPATH="{src_root}:${{PYTHONPATH:-}}" "{py_exe}" "{snap_script.resolve()}" --project-dir "{out_dir.resolve()}"',
            ]
            ext_sh.write_text("\n".join(ext_lines) + "\n")
            os.chmod(ext_sh, os.stat(ext_sh).st_mode | stat.S_IEXEC)

            sub_lines = ["#!/bin/bash", "set -euo pipefail", f'root="{out_dir.resolve()}"']
            sub_lines.append(f'jid_wc=$(sbatch --parsable "$root/water/water_coupled_eq/{run_sh}")')
            sub_lines.append(f'jid_wd=$(sbatch --parsable "$root/water/water_decoupled_eq/{run_sh}")')
            eq_deps = ["$jid_wc", "$jid_wd"]
            if self.cfg.mode == "abfe":
                sub_lines.append(f'jid_ch=$(sbatch --parsable "$root/complex/holo_eq/{run_sh}")')
                sub_lines.append(f'jid_cd=$(sbatch --parsable "$root/complex/decoupled_eq/{run_sh}")')
                eq_deps.extend(["$jid_ch", "$jid_cd"])
            dep_str = ":".join(eq_deps)
            sub_lines.append(f'jid_ext=$(sbatch --parsable --dependency=afterok:{dep_str} "$root/run_extract_snapshots.sh")')
            sub_lines.append(f'jid_wf=$(sbatch --parsable --dependency=afterok:$jid_ext "$root/water/forward/{run_sh}")')
            sub_lines.append(f'jid_wr=$(sbatch --parsable --dependency=afterok:$jid_ext "$root/water/reverse/{run_sh}")')
            if self.cfg.mode == "abfe":
                sub_lines.append(f'jid_cf=$(sbatch --parsable --dependency=afterok:$jid_ext "$root/complex/forward/{run_sh}")')
                sub_lines.append(f'jid_cr=$(sbatch --parsable --dependency=afterok:$jid_ext "$root/complex/reverse/{run_sh}")')
                sub_lines.append('echo "Submitted NEQ-ABFE: eq=($jid_wc,$jid_wd,$jid_ch,$jid_cd) -> extract=$jid_ext -> switches=($jid_wf,$jid_wr,$jid_cf,$jid_cr)"')
            else:
                sub_lines.append('echo "Submitted NEQ-Hydration: eq=($jid_wc,$jid_wd) -> extract=$jid_ext -> switches=($jid_wf,$jid_wr)"')
            sub_path = out_dir / "submit_all.sh"
            sub_path.write_text("\n".join(sub_lines) + "\n")
            os.chmod(sub_path, os.stat(sub_path).st_mode | stat.S_IEXEC)
            manifest["submit_script"] = str(sub_path)
        manifest["config"] = {
            k: str(v) if isinstance(v, Path) else (list(v) if isinstance(v, tuple) else v)
            for k, v in asdict(self.cfg).items()
        }
        (out_dir / "run_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        return manifest


def _collect_work_values_by_rep(direction_dir: Path) -> tuple[dict[str, list[float]], int]:
    """Scan ``*.work`` files under ``direction_dir`` grouped by replicate ID."""
    by_rep: dict[str, list[float]] = defaultdict(list)
    n_failed = 0
    if not direction_dir.is_dir():
        return by_rep, n_failed

    work_files = sorted(direction_dir.rglob("*.work"))
    for wp in work_files:
        try:
            parsed = parse_neq_work_file(wp, strict=True)
            val = float(parsed["final_work_kcal"])
        except (ValueError, OSError):
            n_failed += 1
            continue

        rel_parts = wp.relative_to(direction_dir).parts
        # Layout variants:
        #   <temp>/<rep>/<sw>/neq.work -> rep is rel_parts[-3]
        #   <rep>/<sw>/neq.work -> rep is rel_parts[-3] or rel_parts[0]
        #   <rep>/neq_1.work -> rep is rel_parts[0]
        #   neq_1.work -> rep is "pooled"
        rep_id = "pooled"
        for part in rel_parts[:-1]:
            if part.isdigit():
                rep_id = part
                break
        by_rep[rep_id].append(val)
    return by_rep, n_failed


def _analyze_neq_leg(
    leg_dir: Path,
    temperature: float,
    n_boot: int,
    seed: int,
    boresch_params: BoreschParams | None = None,
    decoupled_coords_list: Sequence[np.ndarray] | np.ndarray | None = None,
) -> dict[str, Any]:
    fwd_dir = leg_dir / "forward"
    rev_dir = leg_dir / "reverse"
    fwd_by_rep, n_failed_fwd = _collect_work_values_by_rep(fwd_dir)
    rev_by_rep, n_failed_rev = _collect_work_values_by_rep(rev_dir)

    all_fwd = np.asarray([w for ws in fwd_by_rep.values() for w in ws], dtype=float)
    all_rev_raw = np.asarray([w for ws in rev_by_rep.values() for w in ws], dtype=float)
    if all_fwd.size == 0 or all_rev_raw.size == 0:
        raise FileNotFoundError(
            f"Missing completed forward ({all_fwd.size}) or reverse ({all_rev_raw.size}) .work files under {leg_dir}"
        )

    decorr_info: dict[str, Any] | None = None
    all_rev = all_rev_raw
    if boresch_params is not None and decoupled_coords_list is not None:
        decorr_info = posthoc_decorrelation_correction(
            boresch_params,
            decoupled_coords_list,
            all_rev_raw,
            temperature=temperature,
        )
        all_rev = np.asarray(decorr_info["work_rev_shifted_kcal"], dtype=float)

    pooled = solve_crooks_bar(all_fwd, all_rev, temperature=temperature, n_boot=n_boot, seed=seed)

    # Per-replicate BAR if replicates exist and both forward/reverse have samples
    rep_dgs: list[float] = []
    per_rep: dict[str, dict[str, Any]] = {}
    all_rep_keys = (set(fwd_by_rep) | set(rev_by_rep)) - {"pooled"}
    unmatched_reps = (set(fwd_by_rep) ^ set(rev_by_rep)) - {"pooled"}
    incomplete_replicates = bool(unmatched_reps)
    unreliable_per_rep = False

    shared_reps = sorted(set(fwd_by_rep) & set(rev_by_rep), key=lambda r: int(r) if r.isdigit() else r)
    if len(shared_reps) > 1 or (len(shared_reps) == 1 and shared_reps[0] != "pooled"):
        for rep in shared_reps:
            wf_r = np.asarray(fwd_by_rep[rep], dtype=float)
            wr_r = np.asarray(rev_by_rep[rep], dtype=float)
            if wf_r.size == 0 or wr_r.size == 0:
                incomplete_replicates = True
                continue
            try:
                dg_r, err_r = solve_bar(wf_r, wr_r, temperature=temperature)
                ov_r = hahn_then_overlap(wf_r, wr_r, temperature=temperature)
                rep_unreliable = (
                    not np.isfinite(dg_r)
                    or not np.isfinite(err_r)
                    or err_r > 10.0
                    or wf_r.size < 3
                    or wr_r.size < 3
                    or bool(ov_r["extend_switching_time"])
                )
            except (ValueError, RuntimeError):
                dg_r, err_r = float("nan"), float("nan")
                rep_unreliable = True
            if rep_unreliable:
                unreliable_per_rep = True
            per_rep[rep] = {
                "dg_bar_kcal": float(dg_r),
                "err_bar_kcal": float(err_r),
                "n_fwd": int(wf_r.size),
                "n_rev": int(wr_r.size),
                "reliable": not rep_unreliable,
            }
            if not rep_unreliable:
                rep_dgs.append(float(dg_r))

    if all_rep_keys:
        max_fwd = max((len(fwd_by_rep.get(r, ())) for r in all_rep_keys), default=0)
        max_rev = max((len(rev_by_rep.get(r, ())) for r in all_rep_keys), default=0)
        for rep in all_rep_keys:
            if len(fwd_by_rep.get(rep, ())) < max(1, max_fwd // 2) or len(rev_by_rep.get(rep, ())) < max(1, max_rev // 2):
                incomplete_replicates = True

    if len(rep_dgs) > 1 and decorr_info is None and not incomplete_replicates and not unreliable_per_rep:
        dg_mean = float(np.mean(rep_dgs))
        sem = float(np.std(rep_dgs, ddof=1) / np.sqrt(len(rep_dgs)))
    else:
        dg_mean = float(pooled["dg_bar_kcal"])
        sem = float(pooled["err_kcal"])

    qc_flags: list[str] = []
    if pooled["overlap"]["extend_switching_time"]:
        qc_flags.append("EXTEND_SWITCHING_TIME")
    if n_failed_fwd > 0 or n_failed_rev > 0:
        qc_flags.append("FAILED_SWITCHES")
    if incomplete_replicates:
        qc_flags.append("INCOMPLETE_REPLICATES")
    slope_ratio = pooled["crooks_slope_over_beta"]
    if np.isfinite(slope_ratio) and abs(slope_ratio - 1.0) > 0.25:
        qc_flags.append("CROOKS_SLOPE_DEVIATION")

    out: dict[str, Any] = {
        "leg": leg_dir.name,
        "dg_kcal": dg_mean,
        "sem_kcal": sem,
        "n_replicates": len(rep_dgs) if rep_dgs else 1,
        "n_failed_fwd": int(n_failed_fwd),
        "n_failed_rev": int(n_failed_rev),
        "pooled": pooled,
        "per_replicate": per_rep,
        "qc_flags": qc_flags,
    }
    if decorr_info is not None:
        out["posthoc_decorrelation"] = {
            "dg_shift_kcal": float(decorr_info["dg_shift_kcal"]),
            "dg_insert_zwanzig_kcal": float(decorr_info["dg_insert_zwanzig_kcal"]),
            "mean_boresch_energy_kcal": float(decorr_info["mean_boresch_energy_kcal"]),
            "effective_sample_size": float(decorr_info["effective_sample_size"]),
        }
    return out


def analyze_neq_abfe(
    project_dir: str | Path,
    temperature: float = 298.15,
    n_boot: int = 200,
    seed: int = 42,
    decoupled_coords_list: Sequence[np.ndarray] | np.ndarray | None = None,
    output_dir: str | Path | None = None,
    symmetry_correction: Literal["off", "anchor"] | None = None,
    ligand_sigma: int | None = None,
) -> dict[str, Any]:
    """Aggregate NEQ-TI forward/reverse ``.work`` results across complex & water legs.

    Applies Boresch standard-state ``dG_restr_on_bulk``, ligand symmetry ``dG_sym``,
    PB/co-ion charge correction ``dG_charge``, and optional Khalak et al. (2021)
    post-hoc decorrelation (when ``decoupled_coords_list`` is supplied alongside
    ``boresch_params.json``), and reports Hahn-Then convergence + auto-extension
    recommendations.
    """
    pdir = Path(project_dir)
    if not pdir.exists():
        raise FileNotFoundError(f"Project directory not found: {pdir}")

    manifest: dict[str, Any] = {}
    manifest_path = pdir / "run_manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())

    mode = manifest.get("mode", "abfe")
    complex_dir = pdir / "complex" if (pdir / "complex").is_dir() else None
    water_dir = pdir / "water" if (pdir / "water").is_dir() else None
    if complex_dir is None and water_dir is not None:
        mode = "hydration"
    if water_dir is None and complex_dir is None:
        raise FileNotFoundError(f"Neither 'water' nor 'complex' directory found under {pdir}")

    boresch_params: BoreschParams | None = None
    boresch_path = pdir / "boresch_params.json"
    if boresch_path.exists():
        boresch_params = BoreschParams.from_dict(json.loads(boresch_path.read_text()))

    leg_results: dict[str, dict[str, Any]] = {}
    all_flags: set[str] = set()
    recommendations: list[str] = []

    if water_dir is not None:
        wat_res = _analyze_neq_leg(
            water_dir,
            temperature=temperature,
            n_boot=n_boot,
            seed=seed,
        )
        leg_results["water"] = wat_res
        all_flags.update(wat_res["qc_flags"])
        if wat_res["pooled"]["overlap"]["extend_switching_time"]:
            recommendations.append(f"water: {wat_res['pooled']['overlap']['recommendation']}")

    if mode == "abfe" and complex_dir is not None:
        cpx_res = _analyze_neq_leg(
            complex_dir,
            temperature=temperature,
            n_boot=n_boot,
            seed=seed,
            boresch_params=boresch_params if decoupled_coords_list is not None else None,
            decoupled_coords_list=decoupled_coords_list,
        )
        leg_results["complex"] = cpx_res
        all_flags.update(cpx_res["qc_flags"])
        if cpx_res["pooled"]["overlap"]["extend_switching_time"]:
            recommendations.append(f"complex: {cpx_res['pooled']['overlap']['recommendation']}")

    dg_restr_bulk = float(manifest.get("dg_restr_on_bulk_kcal", 0.0))
    if dg_restr_bulk == 0.0 and boresch_params is not None:
        dg_restr_bulk = analytical_dg_restr(boresch_params, temperature=temperature)
    dg_complex_restr = float(manifest.get("dg_complex_restr_kcal", 0.0))
    eff_sigma, dg_sym, sigma_method = resolve_posthoc_project_symmetry(
        pdir,
        manifest,
        mode=mode,
        boresch_params=boresch_params,
        temperature=temperature,
        symmetry_correction=symmetry_correction,
        ligand_sigma=ligand_sigma,
    )
    dg_charge_water = float(manifest.get("dg_charge_water_kcal", 0.0))
    dg_charge_complex = float(manifest.get("dg_charge_complex_kcal", 0.0))
    dg_charge = float(manifest.get("dg_charge_kcal", dg_charge_complex - dg_charge_water))

    dg_water = leg_results["water"]["dg_kcal"] if "water" in leg_results else 0.0
    sem_water = leg_results["water"]["sem_kcal"] if "water" in leg_results else 0.0

    if mode == "hydration":
        dg_total = -dg_water + dg_charge_water
        sem_total = sem_water
        result_label = "dG_hyd_kcal"
    else:
        dg_complex = leg_results["complex"]["dg_kcal"] if "complex" in leg_results else 0.0
        sem_complex = leg_results["complex"]["sem_kcal"] if "complex" in leg_results else 0.0
        dg_total = dg_water - dg_complex - dg_complex_restr + dg_restr_bulk + dg_sym + dg_charge
        sem_total = float(np.sqrt(sem_water**2 + sem_complex**2))
        result_label = "dG_bind_kcal"

    summary_lines = [
        f"QNEQ-ABFE Analysis Summary ({pdir})",
        f"Protocol: neq | Mode: {mode} | T = {temperature:.2f} K",
        "-" * 68,
    ]
    for k, res in leg_results.items():
        ov = res["pooled"]["overlap"]
        slope_b = res["pooled"]["crooks_slope_over_beta"]
        flags_str = ",".join(res["qc_flags"]) if res["qc_flags"] else "PASS"
        summary_lines.append(
            f"  {k:<12s} {res['dg_kcal']:+9.3f} +/- {res['sem_kcal']:.3f} kcal/mol "
            f"(O={ov['overlap_O']:.3f}, A={ov['hahn_then_A']:.3f}, "
            f"W_diss={ov['w_diss_kcal']:.2f}, slope/beta={slope_b:.2f}) [{flags_str}]"
        )
    if mode != "hydration":
        summary_lines.append(f"  {'dG_restr_bulk':<12s} {dg_restr_bulk:+9.3f} kcal/mol")
        if dg_complex_restr != 0.0:
            summary_lines.append(f"  {'dG_restr_cpx':<12s} {-dg_complex_restr:+9.3f} kcal/mol")
        summary_lines.append(f"  {'dG_sym':<12s} {dg_sym:+9.3f} kcal/mol")
        summary_lines.append(f"  {'dG_charge':<12s} {dg_charge:+9.3f} kcal/mol")
    else:
        summary_lines.append(f"  {'dG_charge_w':<12s} {dg_charge_water:+9.3f} kcal/mol")

    summary_lines.append("-" * 68)
    summary_lines.append(f"  {result_label:<12s} {dg_total:+9.3f} +/- {sem_total:.3f} kcal/mol")
    summary_lines.append(f"  QC flags: {', '.join(sorted(all_flags)) if all_flags else 'NONE'}")
    if recommendations:
        summary_lines.append("  Recommendations:")
        for rec in recommendations:
            summary_lines.append(f"    - {rec}")
    formatted_summary = "\n".join(summary_lines)

    payload: dict[str, Any] = {
        "protocol": "neq",
        "project_dir": str(pdir),
        "mode": mode,
        "temperature_K": float(temperature),
        result_label: float(dg_total),
        "sem_kcal": float(sem_total),
        "dg_water_decouple_kcal": float(dg_water),
        "dg_restr_on_bulk_kcal": float(dg_restr_bulk),
        "dg_complex_restr_kcal": float(dg_complex_restr),
        "ligand_sigma": int(eff_sigma),
        "sigma_method": sigma_method,
        "dg_sym_kcal": float(dg_sym),
        "dg_charge_kcal": float(dg_charge),
        "dg_charge_water_kcal": float(dg_charge_water),
        "dg_charge_complex_kcal": float(dg_charge_complex),
        "extend_switching_time": bool(recommendations),
        "recommendations": recommendations,
        "qc_flags": sorted(all_flags),
        "legs": leg_results,
        "formatted_summary": formatted_summary,
    }
    if mode != "hydration" and "complex" in leg_results:
        payload["dg_complex_decouple_kcal"] = float(leg_results["complex"]["dg_kcal"])

    out_dir = Path(output_dir) if output_dir is not None else pdir
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "neq_abfe_results.json").write_text(json.dumps(payload, indent=2) + "\n")
    (out_dir / "neq_abfe_summary.txt").write_text(formatted_summary + "\n")
    return payload
