"""Thermodynamic-length-based adaptive lambda schedule generator (WP-06b).

Computes per-window fluctuations ``sigma(lambda)`` of ``dU/dlambda = E_1 - E_2``
over the full post-equilibration series (reporting statistical inefficiency ``g``
for diagnostics), fits a monotone PCHIP interpolant, integrates thermodynamic
length ``L(lambda)``, and places target ``n`` points at equal intervals of ``L``
(rounded to 0.001, deduplicated, forcing 0.000, 0.500, 1.000).
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Sequence

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.optimize import brentq

from QligFEP.estimators import detect_equilibration, load_replicate_windows
from QligFEP.qabfe.analysis import statistical_inefficiency


def decorrelated_dudl_sigma(
    lams: np.ndarray | Sequence[float],
    E_windows: Sequence[np.ndarray],
    *,
    skip: int = 0,
    equil: str = "fixed",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute per-window ``sigma(lambda)`` of ``dU/dlambda = E_1 - E_2`` on the full post-equilibration series.

    Args:
        lams: Window lambdas, shape ``(W,)`` or ``(W, n_states)`` (state-1 lambda in col 0).
        E_windows: Sequence of ``W`` energy arrays of shape ``(N_w, n_states)``.
        skip: Fixed equilibration frames to discard when ``equil="fixed"``.
        equil: ``"fixed"`` or ``"auto"`` equilibration truncation.

    Returns:
        ``(lam1_sorted, sigma_sorted, g_sorted)`` sorted ascending by ``lam1``,
        where ``sigma_sorted`` uses all post-equilibration frames (lower variance
        than thinning by ``g``) and ``g_sorted`` reports the statistical
        inefficiency for diagnostics.
    """
    lams_arr = np.asarray(lams, dtype=np.float64)
    lam1 = lams_arr[:, 0] if lams_arr.ndim == 2 else lams_arr
    if len(E_windows) != lam1.size:
        raise ValueError(f"len(E_windows)={len(E_windows)} does not match len(lams)={lam1.size}")

    sigmas: list[float] = []
    gs: list[float] = []
    for blk in E_windows:
        arr = np.asarray(blk, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] < 2:
            raise ValueError(f"Expected 2D energy array with >=2 states, got shape {arr.shape}")
        de_raw = arr[:, 0] - arr[:, 1]
        if equil == "auto":
            t0, _, _ = detect_equilibration(de_raw)
        elif equil == "fixed":
            t0 = min(max(0, int(skip)), max(0, de_raw.size - 4))
        else:
            raise ValueError(f"Unsupported equil mode {equil!r}; expected 'fixed' or 'auto'")
        de = de_raw[t0:]
        if de.size < 2:
            raise ValueError(f"Too few frames ({de.size}) remaining after equilibration skip={t0}")
        g = float(statistical_inefficiency(de))
        sigma = float(np.std(de, ddof=1))
        sigmas.append(max(sigma, 1e-8))
        gs.append(g)

    order = np.argsort(lam1)
    return lam1[order], np.asarray(sigmas, dtype=np.float64)[order], np.asarray(gs, dtype=np.float64)[order]


def aggregate_replicate_sigma(
    replicates: Sequence[tuple[np.ndarray, Sequence[np.ndarray], int]],
    *,
    equil: str = "fixed",
) -> tuple[np.ndarray, np.ndarray]:
    """Pool per-window ``sigma(lambda)`` across replicates via RMS at matching ``lambda``."""
    if not replicates:
        raise ValueError("Need at least one replicate to estimate sigma(lambda)")
    by_lam: dict[float, list[float]] = {}
    for lams, e_wins, skip in replicates:
        lam_s, sig_s, _ = decorrelated_dudl_sigma(lams, e_wins, skip=skip, equil=equil)
        for lv, sv in zip(lam_s, sig_s):
            key = round(float(lv), 6)
            by_lam.setdefault(key, []).append(float(sv))
    lam_unique = np.asarray(sorted(by_lam.keys()), dtype=np.float64)
    sigma_rms = np.asarray(
        [math.sqrt(float(np.mean(np.square(by_lam[k])))) for k in lam_unique],
        dtype=np.float64,
    )
    return lam_unique, np.maximum(sigma_rms, 1e-8)


def thermodynamic_length_interpolant(
    lam_asc: np.ndarray,
    sigma_asc: np.ndarray,
) -> tuple[PchipInterpolator, PchipInterpolator]:
    """Build PCHIP ``sigma(lambda)`` and its antiderivative ``L(lambda)`` (with ``L(lam[0]) == 0``)."""
    lam_arr = np.asarray(lam_asc, dtype=np.float64)
    sig_arr = np.maximum(np.asarray(sigma_asc, dtype=np.float64), 1e-8)
    if lam_arr.ndim != 1 or sig_arr.ndim != 1 or lam_arr.size != sig_arr.size:
        raise ValueError("lam_asc and sigma_asc must be 1D arrays of equal length")
    if lam_arr.size < 2 or not np.all(np.diff(lam_arr) > 0):
        raise ValueError("lam_asc must be strictly increasing with at least 2 points")

    sigma_pchip = PchipInterpolator(lam_arr, sig_arr)
    l_antideriv = sigma_pchip.antiderivative()
    return sigma_pchip, l_antideriv


def _format_lambda(val: float) -> str:
    rounded = round(float(val), 3)
    if abs(rounded) < 0.0005:
        return "0.000"
    if abs(rounded - 1.0) < 0.0005:
        return "1.000"
    return f"{rounded:.3f}"


def schedule_from_sigma(
    lam_asc: np.ndarray,
    sigma_asc: np.ndarray,
    n_windows: int,
    *,
    force_points: Sequence[str] = ("0.000", "0.500", "1.000"),
) -> tuple[list[str], dict[str, np.ndarray]]:
    """Place target ``n_windows`` points at equal thermodynamic length ``L(lambda)``.

    Rounds to ``0.001``, deduplicates, forces ``0.000``, ``0.500``, and ``1.000``,
    and returns lambdas sorted descending from ``1.000`` to ``0.000`` (matching
    :func:`QligFEP.IO.get_lambdas`). Because of 3-decimal rounding, deduplication,
    and forced points, ``len(schedule)`` can differ from ``n_windows``.
    """
    if n_windows < 3:
        raise ValueError(f"n_windows must be >= 3 to accommodate endpoints and 0.500, got {n_windows}")

    sigma_pchip, l_poly = thermodynamic_length_interpolant(lam_asc, sigma_asc)
    l_min = float(lam_asc[0])
    l_max = float(lam_asc[-1])
    total_l = float(l_poly(l_max) - l_poly(l_min))
    if total_l <= 0.0 or not np.isfinite(total_l):
        raise ValueError(f"Non-positive thermodynamic length {total_l}")

    targets = np.linspace(0.0, total_l, n_windows)
    raw_lams = np.empty(n_windows, dtype=np.float64)
    raw_lams[0] = l_min
    raw_lams[-1] = l_max
    l0_offset = float(l_poly(l_min))
    for i in range(1, n_windows - 1):
        tgt = targets[i]
        raw_lams[i] = float(
            brentq(lambda x: float(l_poly(x)) - l0_offset - tgt, l_min, l_max, xtol=1e-9, maxiter=100)
        )

    formatted_set = {_format_lambda(v) for v in raw_lams}
    formatted_set.update(force_points)
    schedule = sorted(formatted_set, key=float, reverse=True)

    lam_f = np.asarray([float(x) for x in schedule], dtype=np.float64)
    # Predicted per-interval std_dl = |d_lam| * sigma(midpoint), proportional to sqrt(BAR variance)
    mids = 0.5 * (lam_f[:-1] + lam_f[1:])
    dl = np.abs(np.diff(lam_f))
    sig_mid = np.maximum(sigma_pchip(mids), 1e-8)
    pred_interval_std = dl * sig_mid

    diag = {
        "lam_grid_asc": np.asarray(lam_asc, dtype=np.float64),
        "sigma_grid_asc": np.asarray(sigma_asc, dtype=np.float64),
        "total_L": np.asarray([total_l], dtype=np.float64),
        "raw_lambdas": raw_lams,
        "schedule_floats": lam_f,
        "pred_interval_std": pred_interval_std,
    }
    return schedule, diag


def design_lambda_schedule(
    rep_dirs: Sequence[str | Path],
    n_windows: int,
    *,
    equil: str = "fixed",
) -> tuple[list[str], dict[str, np.ndarray]]:
    """Estimate thermodynamic length from replicate directories and return an equal-``L`` schedule."""
    reps = []
    for rdir in rep_dirs:
        lams, e_raw, _, skip = load_replicate_windows(rdir)
        reps.append((lams, e_raw, skip))
    lam_asc, sigma_asc = aggregate_replicate_sigma(reps, equil=equil)
    return schedule_from_sigma(lam_asc, sigma_asc, n_windows)


def write_lambda_file(path: str | Path, lambdas: Sequence[str]) -> Path:
    """Write a lambda schedule (one value per line) for ``--sampling custom --lambda-file``."""
    out = Path(path)
    out.write_text("\n".join(str(x) for x in lambdas) + "\n")
    return out


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Derive an equal-thermodynamic-length lambda schedule from existing FEP replicates. "
            "Points are rounded to 0.001, deduplicated, and forced to include 0.000, 0.500, "
            "and 1.000, so the actual output count may differ from -n/--n-windows."
        )
    )
    parser.add_argument(
        "rep_dirs",
        nargs="+",
        help="Replicate directories containing energies.npz or qfep.inp + *.en",
    )
    parser.add_argument(
        "-n",
        "--n-windows",
        type=int,
        required=True,
        help=(
            "Target number of lambda points (actual output count may differ after 0.001 "
            "rounding, deduplication, and forced 0.000/0.500/1.000 points)"
        ),
    )
    parser.add_argument("-o", "--output", required=True, help="Output lambda file path")
    parser.add_argument(
        "--equil",
        choices=["fixed", "auto"],
        default="fixed",
        help="Equilibration truncation mode before computing sigma and g (default: fixed)",
    )
    args = parser.parse_args(argv)
    sched, diag = design_lambda_schedule(args.rep_dirs, args.n_windows, equil=args.equil)
    out = write_lambda_file(args.output, sched)
    pred = diag["pred_interval_std"]
    cv = float(np.std(pred) / np.mean(pred)) if pred.size else 0.0
    note = f" (requested -n {args.n_windows})" if len(sched) != args.n_windows else ""
    print(f"wrote {len(sched)} lambdas{note} to {out} (L={diag['total_L'][0]:.2f}, interval_std CV={cv:.3f})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
