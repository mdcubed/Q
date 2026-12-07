"""Statistical mechanics estimators (BAR, MBAR), autocorrelation, parsers, and ABFE QC analysis."""

from __future__ import annotations

import csv
import json
import math
import re
import tarfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import brentq, minimize
from scipy.special import logsumexp

from ..analyze_fhe import (
    LAMBDA_ATOL,
    ForeignHamiltonianSamples,
    discover_foreign_work_inputs,
    read_fhe,
)
from ..logger import logger
from .restraint_math import (
    KB_KCAL,
    BoreschParams,
    analytical_dg_restr,
    resolve_posthoc_project_symmetry,
)

LOW_OVERLAP_THRESHOLD = 0.03
HIGH_HYSTERESIS_KCAL = 1.0
HIGH_SEM_KCAL = 0.5
COLLINEAR_MIN_ANGLE_DEG = 20.0
COLLINEAR_MIN_SIGMA = 4.0
#: Minimum BAR Fisher information (sum of f(1-f) over all work samples) below which
#: the forward/reverse work distributions are treated as disconnected and the BAR
#: uncertainty is reported as unresolved (+inf) rather than a number.
BAR_MIN_INFORMATION = 1e-8
#: Tolerance (K) when comparing temperatures from manifests, CLI overrides and folders.
TEMPERATURE_ATOL_K = 0.01


def statistical_inefficiency(x: np.ndarray) -> float:
    """Compute statistical inefficiency `g >= 1` via FFT autocorrelation (Chodera 2016)."""
    arr = np.asarray(x, dtype=float).ravel()
    n = arr.size
    if n < 4:
        return 1.0
    dx = arr - float(np.mean(arr))
    var = float(np.dot(dx, dx)) / float(n)
    if var <= 1e-30 or not np.isfinite(var):
        return 1.0

    nfft = 1 << (2 * n - 1).bit_length()
    spec = np.fft.rfft(dx, n=nfft)
    acf_raw = np.fft.irfft(spec * np.conjugate(spec), n=nfft)[:n]
    # Normalize by C(0) = n * var; acf_raw[t] / (n * var) = (1 - t/n) * rho(t)
    weighted_rho = acf_raw / (float(n) * var)
    lags = np.arange(n, dtype=float)
    rho = weighted_rho / np.maximum(1.0 - lags / float(n), 1e-12)

    g = 1.0
    t = 1
    # Geyer's initial positive sequence / first negative crossing
    while t < n - 1:
        if rho[t] <= 0.0:
            break
        if t + 1 < n and (rho[t] + rho[t + 1]) <= 0.0:
            break
        g += 2.0 * float(weighted_rho[t])
        t += 1
    return float(max(1.0, g))


def _fermi(x: np.ndarray) -> np.ndarray:
    out = np.empty_like(x, dtype=float)
    pos = x >= 0.0
    out[pos] = np.exp(-x[pos]) / (1.0 + np.exp(-x[pos]))
    out[~pos] = 1.0 / (1.0 + np.exp(x[~pos]))
    return out


_GCMC_SUMMARY_RE = re.compile(
    r"GCMC summary:\s*<N_in>=\s*([-+0-9.eEdD]+)\s+"
    r"final_active_ghost=\s*(\d+)\s+"
    r"ins=\s*(\d+)\s*/\s*(\d+)\s+"
    r"del=\s*(\d+)\s*/\s*(\d+)"
)
_GCMC_STEP_RE = re.compile(
    r"GCMC step\s+(\d+):\s*N_in=\s*(\d+)\s+"
    r"N_active_ghost=\s*(\d+)\s+"
    r"ins=\s*(\d+)\s*/\s*(\d+)\s+"
    r"del=\s*(\d+)\s*/\s*(\d+)"
)


def _parse_gcmc_text(text: str, label: str = "<text>") -> dict[str, Any] | None:
    sum_matches = _GCMC_SUMMARY_RE.findall(text)
    step_matches = _GCMC_STEP_RE.findall(text)
    if not sum_matches and not step_matches:
        return None

    if sum_matches:
        mean_nin_s, final_act_s, ia_s, it_s, da_s, dt_s = sum_matches[-1]
        mean_n_in = float(mean_nin_s.replace("D", "e").replace("d", "e"))
        final_active_ghost = int(final_act_s)
        ins_acc, ins_tries = int(ia_s), int(it_s)
        del_acc, del_tries = int(da_s), int(dt_s)
    else:
        n_ins = [int(m[1]) for m in step_matches]
        _, _, last_act, ia_s, it_s, da_s, dt_s = step_matches[-1]
        mean_n_in = float(np.mean(n_ins))
        final_active_ghost = int(last_act)
        ins_acc, ins_tries = int(ia_s), int(it_s)
        del_acc, del_tries = int(da_s), int(dt_s)

    return {
        "log": label,
        "n_cycles": int(len(step_matches)),
        "mean_n_in": float(mean_n_in),
        "final_active_ghost": int(final_active_ghost),
        "ins_acc": int(ins_acc),
        "ins_tries": int(ins_tries),
        "ins_acceptance_rate": float(ins_acc / ins_tries) if ins_tries > 0 else 0.0,
        "del_acc": int(del_acc),
        "del_tries": int(del_tries),
        "del_acceptance_rate": float(del_acc / del_tries) if del_tries > 0 else 0.0,
    }


def parse_gcmc_log(log_path: str | Path) -> dict[str, Any] | None:
    """Parse GCMC water occupancy and insertion/deletion acceptance from a Q6 ``.log`` file or text."""
    if isinstance(log_path, str) and ("\n" in log_path or "GCMC " in log_path):
        return _parse_gcmc_text(log_path, label="<text>")
    lp = Path(log_path)
    if not lp.is_file():
        return None
    text = lp.read_text(encoding="utf-8", errors="replace")
    return _parse_gcmc_text(text, label=str(lp))


def _aggregate_gcmc_entries(parsed: list[dict[str, Any]], source: str) -> dict[str, Any]:
    ins_acc = sum(int(e["ins_acc"]) for e in parsed)
    ins_tries = sum(int(e["ins_tries"]) for e in parsed)
    del_acc = sum(int(e["del_acc"]) for e in parsed)
    del_tries = sum(int(e["del_tries"]) for e in parsed)
    mean_vals = [float(e["mean_n_in"]) for e in parsed]
    return {
        "n_logs": int(len(parsed)),
        "source": source,
        "mean_n_in": float(np.mean(mean_vals)),
        "std_n_in": float(np.std(mean_vals, ddof=1)) if len(mean_vals) > 1 else 0.0,
        "final_active_ghost_mean": float(np.mean([e["final_active_ghost"] for e in parsed])),
        "ins_acc": int(ins_acc),
        "ins_tries": int(ins_tries),
        "ins_acceptance_rate": float(ins_acc / ins_tries) if ins_tries > 0 else 0.0,
        "del_acc": int(del_acc),
        "del_tries": int(del_tries),
        "del_acceptance_rate": float(del_acc / del_tries) if del_tries > 0 else 0.0,
        "logs": parsed,
    }


def _parse_gcmc_from_tar(archive_path: Path) -> list[dict[str, Any]]:
    parsed_wins: list[dict[str, Any]] = []
    try:
        with tarfile.open(archive_path, "r:gz") as tf:
            log_members = [
                m for m in tf.getmembers()
                if m.isfile() and Path(m.name).name.endswith(".log")
            ]
            non_eq = [m for m in log_members if not Path(m.name).name.startswith("eq")]
            selected = sorted(non_eq or log_members, key=lambda m: Path(m.name).name)
            for member in selected:
                fobj = tf.extractfile(member)
                if fobj is None:
                    continue
                text = fobj.read().decode("utf-8", errors="replace")
                parsed = _parse_gcmc_text(text, label=Path(member.name).name)
                if parsed is not None:
                    parsed_wins.append(parsed)
    except (tarfile.TarError, OSError):
        return []
    return parsed_wins


def summarize_replicate_gcmc(rep_dir: str | Path) -> dict[str, Any] | None:
    """Aggregate GCMC occupancy and MC move statistics across logs or ``.tar.gz`` archives in ``rep_dir``."""
    rdir = Path(rep_dir)
    logs = sorted(rdir.glob("*.log"))
    if not logs:
        logs = sorted(rdir.glob("hrex_win_*/seg_*.log"))
    else:
        logs = sorted({*logs, *rdir.glob("hrex_win_*/seg_*.log")})
    parsed = [entry for lp in logs if (entry := parse_gcmc_log(lp)) is not None]
    if parsed:
        return _aggregate_gcmc_entries(parsed, "md_logs")

    # Fall back to compacted log archives (e.g. logs_rep1.tar.gz)
    archives: list[Path] = []
    seen_arch: set[Path] = set()
    cand_archives = [
        *sorted(rdir.glob("logs_rep*.tar.gz")),
        rdir.parent / f"logs_rep{rdir.name}.tar.gz",
        *sorted(rdir.glob("*.tar.gz")),
    ]
    for cand in cand_archives:
        if cand.is_file() and cand not in seen_arch:
            seen_arch.add(cand)
            archives.append(cand)
    for arch in archives:
        arch_parsed = _parse_gcmc_from_tar(arch)
        if arch_parsed:
            return _aggregate_gcmc_entries(arch_parsed, f"archive:{arch.name}")
    return None


def solve_bar(
    w_fwd: np.ndarray,
    w_rev: np.ndarray,
    temperature: float = 298.15,
) -> tuple[float, float]:
    """Solve log-space Bennett Acceptance Ratio (BAR) for `dG` and asymptotic SEM.

    Args:
        w_fwd: Forward work values `U_1 - U_0` sampled in state 0 (kcal/mol).
        w_rev: Reverse work values `U_0 - U_1` sampled in state 1 (kcal/mol).
        temperature: Temperature in Kelvin.

    Returns:
        `(dg_kcal, dg_err_kcal)` in kcal/mol. `dg_err_kcal` is `+inf` (unresolved)
        when the work distributions have effectively zero overlap; it is exactly
        0.0 only for the reversible constant-work case (`w_fwd == -w_rev == const`).
    """
    if temperature <= 0 or not np.isfinite(temperature):
        raise ValueError(f"temperature must be positive, got {temperature}")
    wf_arr = np.asarray(w_fwd, dtype=float).ravel()
    wr_arr = np.asarray(w_rev, dtype=float).ravel()
    if wf_arr.size == 0 or wr_arr.size == 0:
        raise ValueError("solve_bar requires non-empty forward and reverse work arrays")
    if not np.isfinite(wf_arr).all() or not np.isfinite(wr_arr).all():
        raise ValueError("Non-finite work values encountered in solve_bar")

    beta = 1.0 / (KB_KCAL * temperature)
    wf = beta * wf_arr
    wr = beta * wr_arr
    n_f = float(wf.size)
    n_r = float(wr.size)
    count_offset = float(np.log(n_f / n_r))

    def objective(df: float) -> float:
        return float(
            logsumexp(-np.logaddexp(0.0, wf - df + count_offset))
            - logsumexp(-np.logaddexp(0.0, wr + df - count_offset))
        )

    lo = min(float(wf.min()), float(-wr.max())) - 1.0
    hi = max(float(wf.max()), float(-wr.min())) + 1.0
    if np.allclose(wf, wf[0]) and np.allclose(wr, -wf[0]):
        df_star = float(wf[0])
    else:
        step = max(1.0, hi - lo)
        for _ in range(40):
            if objective(lo) <= 0.0:
                break
            lo -= step
            step *= 2.0
        step = max(1.0, hi - lo)
        for _ in range(40):
            if objective(hi) >= 0.0:
                break
            hi += step
            step *= 2.0
        df_star = float(brentq(objective, lo, hi, xtol=1e-12, rtol=1e-12, maxiter=200))

    ff = _fermi(wf - df_star + count_offset)
    fr = _fermi(wr + df_star - count_offset)
    denom = float(np.sum(ff * (1.0 - ff)) + np.sum(fr * (1.0 - fr)))
    if not np.isfinite(denom) or denom <= BAR_MIN_INFORMATION:
        # The forward and reverse work distributions do not overlap: the Fisher
        # information for dF vanishes and the asymptotic variance is unbounded.
        # Report the uncertainty as unresolved (+inf) instead of 0.0, so callers
        # never treat a disconnected estimate as exact. The exactly reversible
        # constant-work case (w_f == -w_r == const) has full overlap (f = n_f/N)
        # and is handled by the regular branch, where var_red evaluates to 0.
        err_red = float("inf")
    else:
        var_red = (1.0 / denom) - (n_f + n_r) / (n_f * n_r)
        err_red = float(np.sqrt(max(0.0, var_red)))

    return float(df_star / beta), float(err_red / beta)


def bar_uncertainty_resolved(err_kcal: float | None) -> bool:
    """Return True when a BAR/MBAR uncertainty is a usable finite number.

    ``solve_bar`` returns ``+inf`` when the forward/reverse work distributions do
    not overlap (vanishing information denominator). Such estimates must not be
    used in precision-weighted combinations or reported as exact.
    """
    return err_kcal is not None and bool(np.isfinite(float(err_kcal))) and float(err_kcal) >= 0.0


def precision_weighted_combine(
    values: Sequence[float | None],
    errors: Sequence[float | None],
) -> tuple[float | None, float | None, str, int]:
    """Optional utility for inverse-variance combination excluding unresolved errors.

    Note: ``analyze_stage`` intentionally reports replicate sample mean and SEM
    (via :func:`summarize_replicates`) rather than inverse-variance weighting,
    because finite-sample variance estimates can down-weight noisy-but-unbiased
    replicates and bias correlated MD averages. This helper is retained for
    independent-measurement summary diagnostics.

    Any entry whose value is missing/non-finite or whose uncertainty fails
    :func:`bar_uncertainty_resolved` (``None``, ``inf``, ``nan``, or negative) is
    excluded rather than assigned infinite weight or propagating ``NaN``.

    Returns:
        ``(mean, sem, uncertainty_status, n_used)`` where ``uncertainty_status`` is
        ``"resolved"`` when at least one finite-uncertainty entry was combined and
        ``"unresolved"`` (with ``(None, None, "unresolved", 0)``) otherwise.
    """
    if len(values) != len(errors):
        raise ValueError(f"values ({len(values)}) and errors ({len(errors)}) must have the same length")
    valid_pos: list[tuple[float, float]] = []
    exact_zero: list[float] = []
    for v, e in zip(values, errors):
        if v is None or not np.isfinite(float(v)) or not bar_uncertainty_resolved(e):
            continue
        vf, ef = float(v), float(e)
        if ef == 0.0:
            exact_zero.append(vf)
        else:
            valid_pos.append((vf, ef))

    if exact_zero:
        arr = np.asarray(exact_zero, dtype=float)
        mean_z = float(np.mean(arr))
        if arr.size == 1 or float(np.ptp(arr)) <= 1e-12:
            return mean_z, 0.0, "resolved", int(arr.size)
        sem_z = float(np.std(arr, ddof=1) / np.sqrt(arr.size))
        return mean_z, sem_z, "resolved", int(arr.size)

    if not valid_pos:
        return None, None, "unresolved", 0

    weights = np.asarray([1.0 / (e * e) for _, e in valid_pos], dtype=float)
    vals = np.asarray([v for v, _ in valid_pos], dtype=float)
    w_sum = float(np.sum(weights))
    return float(np.dot(weights, vals) / w_sum), float(1.0 / np.sqrt(w_sum)), "resolved", len(valid_pos)


def solve_mbar(
    u_kn: np.ndarray,
    N_k: np.ndarray,
    temperature: float = 298.15,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Solve multi-state MBAR in log space via convex dual minimization.

    Args:
        u_kn: Potential energy matrix of shape `(K, N_tot)` in **kcal/mol**, where
            `N_tot = sum(N_k)` and samples are ordered state-by-state (`0 .. K-1`).
        N_k: Array of sample counts per state of shape `(K,)`.
        temperature: Temperature in Kelvin.

    Returns:
        `(f_k, df_k, overlap_matrix)`:
          - `f_k`: `(K,)` free energies in kcal/mol (`f_k[0] == 0.0`).
          - `df_k`: `(K,)` uncertainties in kcal/mol relative to state 0 (`df_k[0] == 0.0`).
          - `overlap_matrix`: `(K, K)` Klimovich/Shirts overlap matrix (rows sum to 1).
    """
    if temperature <= 0 or not np.isfinite(temperature):
        raise ValueError(f"temperature must be positive, got {temperature}")
    u_arr = np.asarray(u_kn, dtype=float)
    n_arr = np.asarray(N_k, dtype=float).ravel()
    if u_arr.ndim != 2:
        raise ValueError(f"u_kn must be 2D (K, N_tot), got shape {u_arr.shape}")
    k_states, n_tot = u_arr.shape
    if n_arr.size != k_states:
        raise ValueError(f"len(N_k)={n_arr.size} does not match u_kn.shape[0]={k_states}")
    if int(round(np.sum(n_arr))) != n_tot:
        raise ValueError(f"sum(N_k)={np.sum(n_arr)} does not match u_kn.shape[1]={n_tot}")
    if np.any(n_arr <= 0):
        raise ValueError("All states in N_k must have positive sample counts")
    if not np.isfinite(u_arr).all():
        raise ValueError("Non-finite energies encountered in solve_mbar")

    beta = 1.0 / (KB_KCAL * temperature)
    # Shift each sample's energies by min_k u_kn to prevent overflow/underflow;
    # subtracting a per-sample constant leaves all free energy differences invariant.
    u_red = beta * u_arr
    u_red = u_red - np.min(u_red, axis=0, keepdims=True)
    log_n = np.log(n_arr)

    # Quick self-consistent warm start (25 iterations)
    f = np.zeros(k_states, dtype=float)
    for _ in range(25):
        log_arg = (f + log_n)[:, None] - u_red
        log_denom = logsumexp(log_arg, axis=0)
        f_new = -logsumexp(-u_red - log_denom[None, :], axis=1)
        f = f_new - f_new[0]

    if k_states > 1:
        n_tot_f = float(n_tot)

        def obj_and_grad(f_free: np.ndarray) -> tuple[float, np.ndarray]:
            f_full = np.concatenate([[0.0], f_free])
            log_arg = (f_full + log_n)[:, None] - u_red
            log_denom = logsumexp(log_arg, axis=0)
            loss = float(
                (np.sum(log_denom) - np.dot(n_arr, f_full)) / n_tot_f
            )
            p_kn = np.exp(log_arg - log_denom[None, :])
            grad = (np.sum(p_kn, axis=1) - n_arr) / n_tot_f
            return loss, grad[1:]

        res = minimize(
            obj_and_grad,
            f[1:],
            method="BFGS",
            jac=True,
            options={"gtol": 1e-12, "maxiter": 500},
        )
        f = np.concatenate([[0.0], res.x])

    # Weights W_ni = exp(f_i - u_in) / sum_j N_j exp(f_j - u_jn)
    log_arg = (f + log_n)[:, None] - u_red
    log_denom = logsumexp(log_arg, axis=0)
    p_kn = np.exp(log_arg - log_denom[None, :])  # (K, N_tot), sum_k P_kn = 1
    w_nk = (p_kn / n_arr[:, None]).T  # (N_tot, K), sum_n W_nk = 1

    # Klimovich / Shirts overlap matrix: O_ij = sum_n W_ni * P_jn = (W^T W diag(N_k))_ij
    m_mat = w_nk.T @ w_nk
    overlap_matrix = m_mat * n_arr[None, :]

    # Shirts & Chodera (2008) asymptotic covariance via O(K^3) eigendecomposition of N^{1/2} M N^{1/2}
    sqrt_n = np.sqrt(n_arr)
    inv_sqrt_n = 1.0 / sqrt_n
    s_mat = (sqrt_n[:, None] * m_mat) * sqrt_n[None, :]
    s_mat = 0.5 * (s_mat + s_mat.T)
    eigvals, eigvecs = np.linalg.eigh(s_mat)
    inv_eig = np.zeros_like(eigvals)
    # Largest eigenvalue ~ 1 corresponds to the constant mode; suppress it.
    for idx in range(eigvals.size - 1):
        ev = float(np.clip(eigvals[idx], 0.0, 1.0 - 1e-14))
        inv_eig[idx] = ev / (1.0 - ev)
    theta_scaled = (eigvecs * inv_eig[None, :]) @ eigvecs.T
    theta = (inv_sqrt_n[:, None] * theta_scaled) * inv_sqrt_n[None, :]

    var_rel = np.maximum(0.0, np.diag(theta) + theta[0, 0] - 2.0 * theta[:, 0])
    var_rel[0] = 0.0
    df_k = np.sqrt(var_rel) / beta
    f_k = (f - f[0]) / beta
    return f_k, df_k, overlap_matrix


def read_boresch_log(path: str | Path) -> dict[str, Any]:
    """Parse a `<ene_file>.boresch` restraint coordinate log produced by Q.

    Expected columns:
        `step idx r thA_deg thB_deg phA_deg phB_deg phC_deg U_raw lambda_eff U_scaled`
    """
    log_path = Path(path)
    if not log_path.exists():
        raise FileNotFoundError(f"Boresch log not found: {log_path}")

    rows: list[list[float]] = []
    with log_path.open() as fh:
        for line in fh:
            stripped = line.strip()
            if not stripped or stripped.startswith(("#", "!", "step")):
                continue
            parts = stripped.split()
            if len(parts) < 11:
                continue
            rows.append([float(v) for v in parts[:11]])

    if not rows:
        raise ValueError(f"No data rows parsed from {log_path}")

    data = np.asarray(rows, dtype=float)
    r = data[:, 2]
    thA = data[:, 3]
    thB = data[:, 4]
    phA = data[:, 5]
    phB = data[:, 6]
    phC = data[:, 7]
    u_raw = data[:, 8]
    lambda_eff = data[:, 9]
    u_scaled = data[:, 10]

    sig_thA = float(np.std(thA, ddof=1)) if thA.size > 1 else 0.0
    sig_thB = float(np.std(thB, ddof=1)) if thB.size > 1 else 0.0
    margin_A = float(min(np.min(thA), 180.0 - np.max(thA)))
    margin_B = float(min(np.min(thB), 180.0 - np.max(thB)))
    collinear_risk = (
        margin_A < COLLINEAR_MIN_ANGLE_DEG
        or margin_B < COLLINEAR_MIN_ANGLE_DEG
        or (sig_thA > 1e-8 and float(min(np.mean(thA), 180.0 - np.mean(thA))) < COLLINEAR_MIN_SIGMA * sig_thA)
        or (sig_thB > 1e-8 and float(min(np.mean(thB), 180.0 - np.mean(thB))) < COLLINEAR_MIN_SIGMA * sig_thB)
    )

    return {
        "path": str(log_path),
        "n_frames": int(data.shape[0]),
        "step": data[:, 0],
        "idx": data[:, 1],
        "r": r,
        "thA_deg": thA,
        "thB_deg": thB,
        "phA_deg": phA,
        "phB_deg": phB,
        "phC_deg": phC,
        "U_raw": u_raw,
        "lambda_eff": lambda_eff,
        "U_scaled": u_scaled,
        "summary": {
            "mean_r_A": float(np.mean(r)),
            "std_r_A": float(np.std(r, ddof=1)) if r.size > 1 else 0.0,
            "mean_thA_deg": float(np.mean(thA)),
            "std_thA_deg": sig_thA,
            "mean_thB_deg": float(np.mean(thB)),
            "std_thB_deg": sig_thB,
            "min_collinear_margin_deg": float(min(margin_A, margin_B)),
            "mean_U_raw_kcal": float(np.mean(u_raw)),
            "mean_U_scaled_kcal": float(np.mean(u_scaled)),
            "lambda_eff": float(np.mean(lambda_eff)),
            "collinear_risk": bool(collinear_risk),
        },
    }


def read_q_energy_file(path: str | Path) -> dict[str, Any]:
    """Parse a Q text energy output (`qfep.out` or ASCII energy table)."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Energy file not found: {p}")
    raw = p.read_bytes()
    if b"\x00" in raw[:1024]:
        raise ValueError(
            f"{p} appears to be a Fortran unformatted binary .en file; use .fhe or qfep.out text output"
        )
    text = raw.decode("utf-8", errors="replace")

    # Parse qfep.out summary rows if present
    summary_values: dict[str, float] = {}
    for key, pat in (
        ("dGf", r"dGf\s*=\s*([-+0-9.]+)"),
        ("dGr", r"dGr\s*=\s*([-+0-9.]+)"),
        ("dG", r"(?<![fr])dG\s*=\s*([-+0-9.]+)"),
        ("dGbar", r"dGbar\s*=\s*([-+0-9.]+)"),
    ):
        matches = re.findall(pat, text)
        if matches:
            summary_values[key] = float(matches[-1])

    numeric_rows: list[list[float]] = []
    for line in text.splitlines():
        s = line.strip()
        if not s or s.startswith(("#", "!", ">", "=")):
            continue
        parts = s.split()
        try:
            vals = [float(x) for x in parts]
        except ValueError:
            continue
        if len(vals) >= 2:
            numeric_rows.append(vals)

    return {
        "path": str(p),
        "summary": summary_values,
        "rows": np.asarray(numeric_rows, dtype=float) if numeric_rows else np.empty((0, 0)),
    }


class QABFEAnalysisContextError(ValueError):
    """Protocol / mode / temperature of a QABFE project cannot be resolved unambiguously.

    Raised for explicit overrides that conflict with ``run_manifest.json``, for legacy
    trees whose replicate folders span several temperatures without a manifest or an
    explicit temperature, and when no replicate folder exists for the resolved
    temperature. It is never swallowed as a "missing stage".
    """


def _parse_temperature_dir(name: str) -> float | None:
    try:
        val = float(name)
    except ValueError:
        return None
    return val if np.isfinite(val) and val > 0 else None


def _temperature_dir_matches(name: str, temperature: float) -> bool:
    """Match a ``FEP1/<T>`` folder name against a temperature in K.

    ``298.15`` matches ``298.15``/``298.150``; integer folder names (``298``, as written
    by older run scripts) match any temperature that rounds to that integer.
    """
    val = _parse_temperature_dir(name)
    if val is None:
        return False
    if abs(val - float(temperature)) <= TEMPERATURE_ATOL_K:
        return True
    return "." not in name and int(round(float(temperature))) == int(val) and abs(val - temperature) < 0.5


def _list_temperature_dirs(stage_dir: Path) -> list[Path]:
    """Return ``FEP1/<T>`` folders that contain at least one numeric replicate folder."""
    fep1 = Path(stage_dir) / "FEP1"
    if not fep1.is_dir():
        return []
    out: list[Path] = []
    for td in sorted(p for p in fep1.iterdir() if p.is_dir()):
        if any(p.is_dir() and p.name.isdigit() for p in td.iterdir()):
            out.append(td)
    return out


def _discover_replicate_dirs(stage_dir: Path, temperature: float | None = None) -> list[Path]:
    """Return the replicate folders of ONE temperature for a stage.

    For the ``FEP1/<T>/<rep>`` layout, replicates are taken only from the folder
    matching ``temperature``. With ``temperature=None`` a single temperature folder is
    used; several folders raise :class:`QABFEAnalysisContextError` instead of pooling
    different ensembles under one beta.
    """
    temp_dirs = _list_temperature_dirs(stage_dir)
    if temp_dirs:
        if temperature is None:
            if len(temp_dirs) > 1:
                raise QABFEAnalysisContextError(
                    f"{stage_dir}: replicate folders exist for several temperatures "
                    f"({', '.join(td.name for td in temp_dirs)}); pass the temperature explicitly "
                    "or provide run_manifest.json with temperature_K"
                )
            selected = temp_dirs
        else:
            selected = [td for td in temp_dirs if _temperature_dir_matches(td.name, temperature)]
            if not selected:
                raise QABFEAnalysisContextError(
                    f"{stage_dir}: no replicate folder for T = {float(temperature):.2f} K "
                    f"(found: {', '.join(td.name for td in temp_dirs)})"
                )
            if len(selected) > 1:
                raise QABFEAnalysisContextError(
                    f"{stage_dir}: several replicate folders match T = {float(temperature):.2f} K "
                    f"({', '.join(td.name for td in selected)})"
                )
        td = selected[0]
        return sorted((p for p in td.iterdir() if p.is_dir() and p.name.isdigit()), key=lambda p: int(p.name))

    numeric_reps = sorted(
        (p for p in stage_dir.iterdir() if p.is_dir() and p.name.isdigit()),
        key=lambda p: int(p.name),
    )
    if numeric_reps:
        return numeric_reps

    if list(stage_dir.glob("*.fhe")) or list(stage_dir.glob("*.boresch")) or (stage_dir / "energies.npz").is_file():
        return [stage_dir]

    return []


EQ_BINDING_STAGE_KEYS: tuple[tuple[str, str], ...] = (
    ("water", "1.elec"),
    ("water", "2.vdw"),
    ("complex", "1.restr"),
    ("complex", "2.elec"),
    ("complex", "3.vdw"),
)
EQ_HYDRATION_STAGE_KEYS: tuple[tuple[str, str], ...] = (("water", "1.elec"), ("water", "2.vdw"))
_NEQ_STAGE_NAMES = ("water_coupled_eq", "water_decoupled_eq", "holo_eq", "decoupled_eq")


def _normalize_protocol(value: Any) -> str | None:
    if value is None:
        return None
    v = str(value).strip().lower()
    if v in {"eq", "equilibrium", "mbar", "bar"}:
        return "eq"
    if v in {"neq", "nonequilibrium", "non-equilibrium", "neq-ti", "neq_ti"}:
        return "neq"
    raise QABFEAnalysisContextError(f"Unknown QABFE protocol {value!r} (expected 'eq' or 'neq')")


def _leg_dir(pdir: Path, leg: str) -> Path | None:
    for name in ((leg, "1.water") if leg == "water" else (leg, "2.complex")):
        if (pdir / name).is_dir():
            return pdir / name
    return None


def _read_manifest(pdir: Path) -> dict[str, Any]:
    manifest_path = pdir / "run_manifest.json"
    if not manifest_path.is_file():
        return {}
    data = json.loads(manifest_path.read_text())
    return data if isinstance(data, dict) else {}


def resolve_qabfe_analysis_context(
    project_dir: str | Path,
    *,
    protocol: str | None = None,
    temperature: float | None = None,
    mode: str | None = None,
) -> dict[str, Any]:
    """Resolve protocol (eq/neq), thermodynamic mode and temperature ONCE for a QABFE project.

    Sources, in order of authority: ``run_manifest.json`` (``protocol``/``mode``/
    ``temperature_K``, also under ``config``), explicit overrides, run metadata on disk
    (NEQ stage folders / result files, ``FEP1/<T>`` replicate folders), then defaults
    (``eq``, ``abfe`` if a complex leg exists, 298.15 K).

    An explicit override that disagrees with the manifest raises
    :class:`QABFEAnalysisContextError` (it is never silently applied or ignored). A
    water-only tree does not turn an explicit binding manifest into hydration: the
    manifest mode wins, and the missing complex stages make the result incomplete.

    Returns:
        dict with ``protocol``, ``mode``, ``temperature_K`` and the ``*_source`` of each
        (``manifest`` | ``override`` | ``folders`` | ``tree`` | ``default``), plus
        ``folder_temperatures`` (sorted folder names seen under ``*/FEP1``) and ``manifest``.
    """
    pdir = Path(project_dir)
    if not pdir.exists():
        raise FileNotFoundError(f"Project directory not found: {pdir}")
    manifest = _read_manifest(pdir)
    cfg = manifest.get("config") if isinstance(manifest.get("config"), dict) else {}

    # ---- protocol -------------------------------------------------------------
    man_proto = _normalize_protocol(manifest.get("protocol") or cfg.get("protocol"))
    if man_proto is None and manifest:
        if isinstance(manifest.get("legs"), dict) and manifest.get("legs"):
            man_proto = "neq"
        elif isinstance(manifest.get("stages"), dict) and manifest.get("stages"):
            man_proto = "eq"
    req_proto = _normalize_protocol(protocol)
    tree_proto: str | None = None
    for leg in ("water", "complex"):
        ldir = _leg_dir(pdir, leg)
        if ldir is None:
            continue
        names = {p.name for p in ldir.iterdir() if p.is_dir()}
        if names & set(_NEQ_STAGE_NAMES):
            tree_proto = "neq"
            break
        if names & {s for _, s in EQ_BINDING_STAGE_KEYS}:
            tree_proto = tree_proto or "eq"
    if tree_proto is None:
        if (pdir / "neq_abfe_results.json").is_file():
            tree_proto = "neq"
        elif (pdir / "abfe_results.json").is_file():
            tree_proto = "eq"
    if man_proto is not None:
        if req_proto is not None and req_proto != man_proto:
            raise QABFEAnalysisContextError(
                f"{pdir}: requested protocol {req_proto!r} conflicts with run_manifest.json protocol {man_proto!r}"
            )
        res_proto, proto_src = man_proto, "manifest"
    elif req_proto is not None:
        res_proto, proto_src = req_proto, "override"
    elif tree_proto is not None:
        res_proto, proto_src = tree_proto, "tree"
    else:
        res_proto, proto_src = "eq", "default"

    # ---- mode -----------------------------------------------------------------
    man_mode = manifest.get("mode") or cfg.get("mode")
    if man_mode is not None and str(man_mode) not in {"abfe", "hydration"}:
        raise QABFEAnalysisContextError(f"{pdir}: unknown mode {man_mode!r} in run_manifest.json")
    if mode is not None and mode not in {"abfe", "hydration"}:
        raise QABFEAnalysisContextError(f"Unknown QABFE mode {mode!r} (expected 'abfe' or 'hydration')")
    if man_mode is not None:
        if mode is not None and mode != man_mode:
            raise QABFEAnalysisContextError(
                f"{pdir}: requested mode {mode!r} conflicts with run_manifest.json mode {man_mode!r}"
            )
        res_mode, mode_src = str(man_mode), "manifest"
    elif mode is not None:
        res_mode, mode_src = mode, "override"
    else:
        has_complex = _leg_dir(pdir, "complex") is not None
        has_water = _leg_dir(pdir, "water") is not None
        if has_complex:
            res_mode, mode_src = "abfe", "tree"
        elif has_water:
            res_mode, mode_src = "hydration", "tree"
        else:
            cached_mode: str | None = None
            for fname in ("abfe_results.json", "neq_abfe_results.json"):
                fp = pdir / fname
                if fp.is_file():
                    try:
                        cdata = json.loads(fp.read_text())
                    except (OSError, ValueError):
                        continue
                    if isinstance(cdata, dict):
                        if cdata.get("mode") in {"abfe", "hydration"}:
                            cached_mode = str(cdata["mode"])
                        elif "dG_hyd_kcal" in cdata and "dG_bind_kcal" not in cdata:
                            cached_mode = "hydration"
                        elif "dG_bind_kcal" in cdata:
                            cached_mode = "abfe"
                    break
            res_mode = cached_mode or "abfe"
            mode_src = "tree" if cached_mode is not None else "default"

    # ---- temperature ----------------------------------------------------------
    raw_t = manifest.get("temperature_K", cfg.get("temperature_K", cfg.get("temperature")))
    man_t = float(raw_t) if raw_t is not None else None
    if man_t is not None and (not np.isfinite(man_t) or man_t <= 0):
        raise QABFEAnalysisContextError(f"{pdir}: invalid temperature_K {raw_t!r} in run_manifest.json")
    if temperature is not None and (not np.isfinite(float(temperature)) or float(temperature) <= 0):
        raise QABFEAnalysisContextError(f"temperature must be positive, got {temperature}")
    folder_names: set[str] = set()
    for leg, sname in EQ_BINDING_STAGE_KEYS:
        ldir = _leg_dir(pdir, leg)
        if ldir is not None and (ldir / sname).is_dir():
            folder_names.update(td.name for td in _list_temperature_dirs(ldir / sname))
    folder_temps = sorted(folder_names, key=lambda n: _parse_temperature_dir(n) or 0.0)

    if man_t is not None:
        if temperature is not None and abs(float(temperature) - man_t) > TEMPERATURE_ATOL_K:
            raise QABFEAnalysisContextError(
                f"{pdir}: requested temperature {float(temperature):.2f} K conflicts with "
                f"run_manifest.json temperature_K = {man_t:.2f} K"
            )
        res_t, t_src = man_t, "manifest"
    elif temperature is not None:
        res_t, t_src = float(temperature), "override"
    elif folder_temps:
        parsed = [_parse_temperature_dir(n) for n in folder_temps]
        distinct = sorted({round(v, 2) for v in parsed if v is not None})
        if len(distinct) != 1:
            raise QABFEAnalysisContextError(
                f"{pdir}: legacy tree contains replicate folders for several temperatures "
                f"({', '.join(folder_temps)}) and no run_manifest.json temperature_K; "
                "pass --temperature to select one"
            )
        res_t, t_src = float(distinct[0]), "folders"
    else:
        res_t, t_src = 298.15, "default"

    if folder_temps and res_proto == "eq":
        if not any(_temperature_dir_matches(n, res_t) for n in folder_temps):
            raise QABFEAnalysisContextError(
                f"{pdir}: no replicate folders for the resolved temperature {res_t:.2f} K "
                f"({t_src}); folders present: {', '.join(folder_temps)}"
            )

    return {
        "project_dir": str(pdir),
        "protocol": res_proto,
        "protocol_source": proto_src,
        "mode": res_mode,
        "mode_source": mode_src,
        "temperature_K": float(res_t),
        "temperature_source": t_src,
        "folder_temperatures": folder_temps,
        "manifest": manifest,
    }


def _analyze_grouped_fhe_samples(
    grouped: Mapping[float, list[ForeignHamiltonianSamples]],
    temperature: float,
) -> dict[str, Any]:
    if len(grouped) < 2:
        raise ValueError("Need at least two lambda windows to estimate stage free energy")

    windows = sorted(grouped)
    k_states = len(windows)

    # Check whether all windows share the full target grid (required for full multi-state MBAR)
    full_mbar_possible = all(
        all(any(np.isclose(sample.targets, w, atol=LAMBDA_ATOL, rtol=0.0)) for w in windows)
        for samples in grouped.values()
        for sample in samples
    )

    beta = 1.0 / (KB_KCAL * temperature)
    adjacent_rows: list[dict[str, Any]] = []
    cum_bar = 0.0
    var_bar = 0.0
    max_half_hyst = 0.0
    min_adj_overlap = 1.0
    g_by_state = [1.0] * k_states

    for idx_pair, (li, lj) in enumerate(zip(windows, windows[1:])):
        wf = np.concatenate([s.work_to(lj) for s in grouped[li]])
        wr = np.concatenate([s.work_to(li) for s in grouped[lj]])
        dg_ij, err_ij = solve_bar(wf, wr, temperature=temperature)
        cum_bar += dg_ij

        # Half-split convergence check for hysteresis within the window pair
        if wf.size >= 4 and wr.size >= 4:
            dg_h1, _ = solve_bar(wf[: wf.size // 2], wr[: wr.size // 2], temperature=temperature)
            dg_h2, _ = solve_bar(wf[wf.size // 2 :], wr[wr.size // 2 :], temperature=temperature)
            half_hyst = abs(dg_h1 - dg_h2)
        else:
            half_hyst = 0.0
        max_half_hyst = max(max_half_hyst, half_hyst)

        # Pairwise 2-state MBAR overlap & statistical inefficiency
        u2 = np.zeros((2, wf.size + wr.size), dtype=float)
        u2[1, : wf.size] = wf
        u2[0, wf.size :] = wr
        _, _, ov2 = solve_mbar(u2, np.array([wf.size, wr.size]), temperature=temperature)
        adj_ov = float(min(ov2[0, 1], ov2[1, 0]))
        min_adj_overlap = min(min_adj_overlap, adj_ov)

        gap_kt = float(beta * (np.mean(wf) + np.mean(wr)))
        g_fwd = statistical_inefficiency(wf)
        g_rev = statistical_inefficiency(wr)
        g_by_state[idx_pair] = max(g_by_state[idx_pair], g_fwd)
        g_by_state[idx_pair + 1] = max(g_by_state[idx_pair + 1], g_rev)

        # Account for autocorrelation in single-replicate BAR uncertainty (without altering point estimate)
        err_ij_eff = err_ij
        if bar_uncertainty_resolved(err_ij) and err_ij > 0.0:
            step_f = max(1, int(round(g_fwd)))
            step_r = max(1, int(round(g_rev)))
            if step_f > 1 or step_r > 1:
                wf_dec = wf[::step_f]
                wr_dec = wr[::step_r]
                if wf_dec.size >= 2 and wr_dec.size >= 2:
                    _, err_dec = solve_bar(wf_dec, wr_dec, temperature=temperature)
                    if bar_uncertainty_resolved(err_dec):
                        err_ij_eff = max(err_ij, err_dec)
                    else:
                        err_ij_eff = float(err_ij * np.sqrt(max(1.0, 0.5 * (g_fwd + g_rev))))
                else:
                    err_ij_eff = float(err_ij * np.sqrt(max(1.0, 0.5 * (g_fwd + g_rev))))
        var_bar += err_ij_eff**2

        adjacent_rows.append(
            {
                "lambda_i": float(li),
                "lambda_j": float(lj),
                "dg_bar_kcal": dg_ij,
                "err_bar_kcal": err_ij_eff,
                "overlap_2state": adj_ov,
                "gap_kT": gap_kt,
                "g_fwd": g_fwd,
                "g_rev": g_rev,
                "half_split_hysteresis_kcal": half_hyst,
            }
        )

    unresolved_pairs = [
        (row["lambda_i"], row["lambda_j"]) for row in adjacent_rows if not bar_uncertainty_resolved(row["err_bar_kcal"])
    ]
    result: dict[str, Any] = {
        "estimator": "BAR",
        "windows": [float(w) for w in windows],
        "dg_bar_kcal": float(cum_bar),
        "err_bar_kcal": float(np.sqrt(var_bar)),
        "min_adjacent_overlap": float(min_adj_overlap),
        "max_half_split_hysteresis_kcal": float(max_half_hyst),
        "adjacent": adjacent_rows,
        "g_by_state": [float(g) for g in g_by_state],
        "no_overlap_pairs": [list(p) for p in unresolved_pairs],
        "uncertainty_status": "unresolved" if unresolved_pairs else "resolved",
    }

    if full_mbar_possible:
        cols: list[np.ndarray] = []
        n_k: list[int] = []
        for w_src in windows:
            src_samples = grouped[w_src]
            # For work sidecars, U(target) - U(source) shifted by 0 gives exact relative energies
            block = np.vstack(
                [np.concatenate([s.work_to(w_tgt) for s in src_samples]) for w_tgt in windows]
            )
            cols.append(block)
            n_k.append(block.shape[1])
        u_kn = np.hstack(cols)
        f_k, df_k, ov_mat = solve_mbar(u_kn, np.asarray(n_k), temperature=temperature)
        # Estimate single-replicate MBAR covariance on decorrelated samples so autocorrelated
        # trajectories do not under-report uncertainty (point estimate stays on all samples).
        if not unresolved_pairs and max(g_by_state) > 1.2:
            dec_cols: list[np.ndarray] = []
            dec_n_k: list[int] = []
            for block, g_val in zip(cols, g_by_state):
                n_s = block.shape[1]
                step = min(max(1, int(round(g_val))), max(1, n_s // 2))
                sub = block[:, ::step]
                dec_cols.append(sub)
                dec_n_k.append(sub.shape[1])
            if all(cnt >= 2 for cnt in dec_n_k):
                _, df_k_dec, _ = solve_mbar(np.hstack(dec_cols), np.asarray(dec_n_k), temperature=temperature)
                if np.isfinite(df_k_dec).all():
                    df_k = np.maximum(df_k, df_k_dec)
        adj_ov_mbar = [float(min(ov_mat[i, i + 1], ov_mat[i + 1, i])) for i in range(k_states - 1)]
        result.update(
            {
                "estimator": "MBAR",
                "dg_kcal": float(f_k[-1]),
                "err_kcal": float(df_k[-1]),
                "f_k_kcal": f_k.tolist(),
                "df_k_kcal": df_k.tolist(),
                "overlap_matrix": ov_mat.tolist(),
                "min_adjacent_overlap": float(min(adj_ov_mbar)) if adj_ov_mbar else 1.0,
            }
        )
    else:
        result["dg_kcal"] = float(cum_bar)
        result["err_kcal"] = float(np.sqrt(var_bar))

    if unresolved_pairs:
        # A disconnected adjacent pair leaves the whole path's uncertainty unbounded;
        # the MBAR asymptotic covariance is not meaningful there either.
        result["err_kcal"] = float("inf")
        result["err_bar_kcal"] = float("inf")

    return result


def _analyze_fhe_replicate(
    fhe_paths: list[Path],
    temperature: float,
    skip: int,
    stride: int,
) -> dict[str, Any]:
    grouped: dict[float, list[ForeignHamiltonianSamples]] = {}
    for p in fhe_paths:
        for sample in (read_fhe(p),):
            sample.values = sample.values[skip::stride]
            if sample.values.shape[0] == 0:
                label = f"{p} ({sample.run})" if sample.run else str(p)
                raise ValueError(f"{label}: no frames remain after skip={skip}, stride={stride}")
            grouped.setdefault(sample.source_lambda2, []).append(sample)
    return _analyze_grouped_fhe_samples(grouped, temperature=temperature)


def _analyze_npz_replicate(
    npz_path: Path,
    temperature: float,
    skip: int,
    stride: int,
) -> dict[str, Any]:
    """Analyze a linear-lambda ``energies.npz`` archive (e.g., from ``hrex_driver``)."""
    with np.load(npz_path, allow_pickle=False) as data:
        lams = np.asarray(data["lambdas"], dtype=np.float64)
        eqtot = np.asarray(data["EQtot"], dtype=np.float64)
        n_k = np.asarray(data["N_k"], dtype=np.int64)
    if lams.ndim != 2 or lams.shape[1] < 2:
        raise ValueError(f"{npz_path}: invalid lambdas shape {lams.shape}")

    order = sorted(range(lams.shape[0]), key=lambda idx: (float(lams[idx, 1]), -float(lams[idx, 0])))
    targets_l2 = np.asarray([float(lams[idx, 1]) for idx in order], dtype=np.float64)
    grouped: dict[float, list[ForeignHamiltonianSamples]] = {}
    for idx in order:
        n_frames = int(n_k[idx])
        eq_k = eqtot[idx, :n_frames, :][skip::stride, :]
        if eq_k.shape[0] == 0:
            raise ValueError(f"{npz_path}: window {idx} has no frames after skip={skip}, stride={stride}")
        # Work W(idx -> t) = E_Q . (lam_t - lam_idx) for each target window t
        vals = np.column_stack([eq_k @ (lams[t] - lams[idx]) for t in order])
        src_l2 = float(lams[idx, 1])
        grouped.setdefault(src_l2, []).append(
            ForeignHamiltonianSamples(
                path=npz_path,
                format="Q_FOREIGN_WORKS_V2",
                source_lambda1=float(lams[idx, 0]),
                source_lambda2=src_l2,
                targets=targets_l2,
                values=vals,
            )
        )
    res = _analyze_grouped_fhe_samples(grouped, temperature=temperature)
    res["source_format"] = "energies_npz"
    return res


_Q_INTERACTION_LINE_RE = re.compile(
    r"^\s*(Q-prot|Q-wat)\s+(\d+)\s+([-+0-9.Ee]+)\s+([-+0-9.Ee]+)(?:\s+([-+0-9.Ee]+))?",
    re.MULTILINE,
)


def parse_md_log_q_interactions(log_path: str | Path) -> dict[str, Any]:
    """Parse ``Q-prot`` and ``Q-wat`` per-state interaction lines from a Q6 MD log."""
    path = Path(log_path)
    if not path.is_file():
        raise FileNotFoundError(f"MD log not found: {path}")
    text = path.read_text(encoding="utf-8", errors="replace")
    raw: dict[tuple[str, int], list[tuple[float, float, float]]] = {}
    for kind, state_s, _lam_s, el_s, vdw_s in _Q_INTERACTION_LINE_RE.findall(text):
        state = int(state_s)
        el = float(el_s)
        vdw = float(vdw_s) if vdw_s else 0.0
        raw.setdefault((kind, state), []).append((el, vdw, el + vdw))

    stats: dict[str, Any] = {}
    for (kind, state), vals in raw.items():
        arr = np.asarray(vals, dtype=float)
        key = f"{kind}_{state}"
        stats[key] = {
            "n": int(arr.shape[0]),
            "mean_el_kcal": float(np.mean(arr[:, 0])),
            "mean_vdw_kcal": float(np.mean(arr[:, 1])),
            "mean_total_kcal": float(np.mean(arr[:, 2])),
            "std_total_kcal": float(np.std(arr[:, 2], ddof=1)) if arr.shape[0] > 1 else 0.0,
        }
    return stats


def summarize_replicate_q_interactions(rep_dir: str | Path) -> dict[str, Any] | None:
    """Aggregate ``Q-prot`` / ``Q-wat`` state-1 & state-2 stats across MD logs in ``rep_dir``."""
    rdir = Path(rep_dir)
    logs = sorted(rdir.glob("md_*.log"))
    if not logs:
        logs = sorted(rdir.glob("hrex_win_*/seg_*.log"))
    if not logs:
        return None

    combined: dict[str, list[tuple[float, float, float]]] = {}
    for log_p in logs:
        text = log_p.read_text(encoding="utf-8", errors="replace")
        for kind, state_s, _lam_s, el_s, vdw_s in _Q_INTERACTION_LINE_RE.findall(text):
            key = f"{kind}_{int(state_s)}"
            el = float(el_s)
            vdw = float(vdw_s) if vdw_s else 0.0
            combined.setdefault(key, []).append((el, vdw, el + vdw))
    if not combined:
        return None

    out: dict[str, Any] = {}
    for key, rows in combined.items():
        arr = np.asarray(rows, dtype=float)
        out[key] = {
            "n": int(arr.shape[0]),
            "mean_el_kcal": float(np.mean(arr[:, 0])),
            "mean_vdw_kcal": float(np.mean(arr[:, 1])),
            "mean_total_kcal": float(np.mean(arr[:, 2])),
            "std_total_kcal": float(np.std(arr[:, 2], ddof=1)) if arr.shape[0] > 1 else 0.0,
        }
    return out


def compute_pocket_hydration_diagnostic(
    stage_dir: str | Path,
    *,
    temperature: float | None = None,
    cutoff_A: float = 6.0,
    topology: str | Path | None = None,
    start: int = 0,
    stride: int = 1,
    large_ligand_heavy_atoms: int = 15,
    min_delta_wat: float = 2.0,
) -> dict[str, Any] | None:
    """Compare pocket water count ``N_wat(r < cutoff_A around ligand COM)`` at ``lambda=0`` vs ``lambda=1``.

    Hooks :mod:`QligFEP.pipeline.buried_water` topology/selection helpers when endpoint
    ``.dcd`` trajectories and a topology PDB are present; returns ``None`` if no endpoint
    trajectories are found on disk.
    """
    sdir = Path(stage_dir)
    if not sdir.is_dir():
        return None
    rep_dirs = _discover_replicate_dirs(sdir, temperature=temperature)
    if not rep_dirs:
        return None

    from ..pipeline import buried_water as bw
    import MDAnalysis as mda
    from MDAnalysis.lib.distances import distance_array

    explicit_top = Path(topology) if topology is not None else None
    rep_rows: list[dict[str, Any]] = []
    n_lig_heavy = 0

    for rdir in rep_dirs:
        dcds = sorted(rdir.glob("md_*.dcd"))
        if not dcds:
            continue
        top_path = bw._discover_topology_for_replicate(rdir, sdir, explicit_top)
        if top_path is None:
            continue

        lam_dcds: list[tuple[float, Path]] = []
        for dcd in dcds:
            _, l2 = bw._parse_window_lambdas(dcd.name)
            if l2 is not None:
                lam_dcds.append((float(l2), dcd))
        if len(lam_dcds) < 2:
            continue
        lam_dcds.sort(key=lambda item: item[0])
        l0, dcd_l0 = lam_dcds[0]
        l1, dcd_l1 = lam_dcds[-1]
        if abs(l0 - l1) < 0.5:
            continue

        counts_by_end: dict[str, float] = {}
        for label, dcd_p in (("lambda0", dcd_l0), ("lambda1", dcd_l1)):
            u = mda.Universe(str(top_path), str(dcd_p))
            lig_sel = bw._resolve_ligand_selection(u)
            wat_sel = bw._resolve_water_selection(u)
            lig_atoms = u.select_atoms(lig_sel)
            wat_atoms = u.select_atoms(wat_sel)
            n_lig_heavy = max(n_lig_heavy, int(len(lig_atoms)))
            frame_counts: list[int] = []
            for ts in u.trajectory[start::stride]:
                box = ts.dimensions if (ts.dimensions is not None and np.all(ts.dimensions[:3] > 0.0)) else None
                com = np.mean(lig_atoms.positions, axis=0, keepdims=True)
                dists = distance_array(com, wat_atoms.positions, box=box)[0]
                frame_counts.append(int(np.count_nonzero(dists <= float(cutoff_A))))
            if frame_counts:
                counts_by_end[label] = float(np.mean(frame_counts))

        if "lambda0" in counts_by_end and "lambda1" in counts_by_end:
            delta_rep = float(counts_by_end["lambda1"] - counts_by_end["lambda0"])
            rep_rows.append(
                {
                    "replicate": rdir.name,
                    "n_wat_lambda0": counts_by_end["lambda0"],
                    "n_wat_lambda1": counts_by_end["lambda1"],
                    "delta_n_wat": delta_rep,
                }
            )

    if not rep_rows:
        return None

    mean_l0 = float(np.mean([r["n_wat_lambda0"] for r in rep_rows]))
    mean_l1 = float(np.mean([r["n_wat_lambda1"] for r in rep_rows]))
    delta = float(mean_l1 - mean_l0)
    stalled = bool(n_lig_heavy >= int(large_ligand_heavy_atoms) and delta < float(min_delta_wat))
    if stalled:
        logger.warning(
            f"Stalled dry cavity detected in {sdir}: N_wat(r<{cutoff_A:.1f} A) at lambda=0 is "
            f"{mean_l0:.2f} vs lambda=1 is {mean_l1:.2f} (delta={delta:+.2f} < {min_delta_wat:.1f} "
            f"for {n_lig_heavy}-heavy-atom ligand)."
        )
    return {
        "cutoff_A": float(cutoff_A),
        "n_replicates": int(len(rep_rows)),
        "n_ligand_heavy": int(n_lig_heavy),
        "mean_n_wat_lambda0": mean_l0,
        "mean_n_wat_lambda1": mean_l1,
        "delta_n_wat": delta,
        "stalled_dry_cavity": stalled,
        "replicates": rep_rows,
    }


def _analyze_boresch_restraint_replicate(
    boresch_paths: list[Path],
    temperature: float,
    skip: int,
    stride: int,
) -> dict[str, Any]:
    parsed = [read_boresch_log(p) for p in boresch_paths]
    grouped: dict[float, list[np.ndarray]] = {}
    for entry in parsed:
        lam = round(float(entry["summary"]["lambda_eff"]), 8)
        u_raw = entry["U_raw"][skip::stride]
        if u_raw.size == 0:
            raise ValueError(f"{entry['path']}: no frames remain after skip={skip}, stride={stride}")
        grouped.setdefault(lam, []).append(u_raw)

    windows = sorted(grouped)
    if len(windows) < 2:
        raise ValueError("Need at least two lambda_restr windows to compute restraint free energy")

    u_blocks = []
    n_k = []
    for w_src in windows:
        u_src = np.concatenate(grouped[w_src])
        u_blocks.append(np.vstack([w_tgt * u_src for w_tgt in windows]))
        n_k.append(u_src.size)
    u_kn = np.hstack(u_blocks)
    f_k, df_k, ov_mat = solve_mbar(u_kn, np.asarray(n_k), temperature=temperature)
    adj_ov = [float(min(ov_mat[i, i + 1], ov_mat[i + 1, i])) for i in range(len(windows) - 1)]
    max_half_hyst = 0.0
    for wi, wj in zip(windows, windows[1:]):
        ui = np.concatenate(grouped[wi])
        uj = np.concatenate(grouped[wj])
        if ui.size >= 4 and uj.size >= 4:
            wf_1 = (wj - wi) * ui[: ui.size // 2]
            wr_1 = (wi - wj) * uj[: uj.size // 2]
            wf_2 = (wj - wi) * ui[ui.size // 2 :]
            wr_2 = (wi - wj) * uj[uj.size // 2 :]
            dg_h1, _ = solve_bar(wf_1, wr_1, temperature=temperature)
            dg_h2, _ = solve_bar(wf_2, wr_2, temperature=temperature)
            max_half_hyst = max(max_half_hyst, abs(dg_h1 - dg_h2))
    boresch_resolved = bool(np.isfinite(df_k[-1])) and (min(adj_ov) if adj_ov else 1.0) > 1e-12
    return {
        "uncertainty_status": "resolved" if boresch_resolved else "unresolved",
        "estimator": "MBAR_BORESCH",
        "windows": windows,
        "dg_kcal": float(f_k[-1]),
        "err_kcal": float(df_k[-1]) if boresch_resolved else float("inf"),
        "f_k_kcal": f_k.tolist(),
        "df_k_kcal": df_k.tolist(),
        "overlap_matrix": ov_mat.tolist(),
        "min_adjacent_overlap": float(min(adj_ov)) if adj_ov else 1.0,
        "max_half_split_hysteresis_kcal": float(max_half_hyst),
    }


def _find_missing_expected_windows(
    expected: Sequence[float],
    observed: Sequence[float],
) -> list[float]:
    """Return expected lambdas missing from ``observed`` using one-to-one matching.

    Exact matches within ``LAMBDA_ATOL`` are paired first; remaining unmatched
    interior windows may match ``round(ew, 3)`` when unambiguous (to tolerate legacy
    4-decimal manifests paired with ``:.3f``-formatted ``.inp`` schedules).
    """
    exp_list = [float(w) for w in expected]
    obs_list = [float(w) for w in observed]
    if not exp_list:
        return []

    unique_sorted: list[float] = []
    for val in sorted(exp_list):
        if not unique_sorted or (val - unique_sorted[-1]) > LAMBDA_ATOL:
            unique_sorted.append(val)
    min_gap = float(np.min(np.diff(unique_sorted))) if len(unique_sorted) >= 2 else float("inf")

    matched_exp: set[int] = set()
    used_obs: set[int] = set()
    for i, ew in enumerate(exp_list):
        for j, ow in enumerate(obs_list):
            if j in used_obs:
                continue
            if abs(ow - ew) <= LAMBDA_ATOL:
                matched_exp.add(i)
                used_obs.add(j)
                break

    for i, ew in enumerate(exp_list):
        if i in matched_exp:
            continue
        if abs(ew) <= LAMBDA_ATOL or abs(ew - 1.0) <= LAMBDA_ATOL:
            continue
        ew_3 = round(ew, 3)
        if abs(ew_3 - ew) >= 0.49 * min_gap:
            continue
        for j, ow in enumerate(obs_list):
            if j in used_obs:
                continue
            if abs(ow - ew_3) <= LAMBDA_ATOL:
                matched_exp.add(i)
                used_obs.add(j)
                break

    return [exp_list[i] for i in range(len(exp_list)) if i not in matched_exp]


def _load_precomputed_foreign_bar_replicate(
    rdir: Path,
    temperature: float,
    skip: int,
    stride: int,
) -> dict[str, Any] | None:
    """Return a replicate BAR summary from fresh ``foreign_bar.json`` if valid, else ``None``."""
    fb_path = rdir / "foreign_bar.json"
    if not fb_path.is_file():
        return None
    try:
        fb_mtime = fb_path.stat().st_mtime
        table_path = rdir / "energy_table.csv"
        if table_path.is_file() and table_path.stat().st_mtime > fb_mtime + 1.0:
            return None
        for fhe_p in rdir.glob("*.fhe"):
            if fhe_p.is_file() and fhe_p.stat().st_mtime > fb_mtime + 1.0:
                return None
        data = json.loads(fb_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(data, Mapping):
        return None
    raw_temp = data.get("temperature_K")
    if raw_temp is not None:
        try:
            if abs(float(raw_temp) - float(temperature)) > TEMPERATURE_ATOL_K:
                return None
        except (TypeError, ValueError):
            return None
    fs = data.get("frame_selection")
    if isinstance(fs, Mapping):
        try:
            if int(fs.get("skip", 0)) != int(skip) or int(fs.get("stride", 1)) != int(stride):
                return None
        except (TypeError, ValueError):
            return None
    elif int(skip) != 0 or int(stride) != 1:
        return None

    windows_raw = data.get("windows")
    total_dg_raw = data.get("total_delta_g_kcal")
    if not isinstance(windows_raw, list) or len(windows_raw) < 2 or total_dg_raw is None:
        return None
    try:
        windows = [float(w) for w in windows_raw]
        total_dg = float(total_dg_raw)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(total_dg):
        return None

    raw_sem = data.get("total_delta_g_sem_kcal")
    try:
        total_sem = float(raw_sem) if raw_sem is not None else float("inf")
    except (TypeError, ValueError):
        total_sem = float("inf")

    adjacent_raw = data.get("adjacent") or []
    adjacent_rows: list[dict[str, Any]] = []
    min_ov = 1.0
    unresolved_pairs: list[list[float]] = []
    for pair in adjacent_raw:
        if not isinstance(pair, Mapping):
            continue
        li = float(pair.get("lambda2_i", pair.get("lambda_i", 0.0)))
        lj = float(pair.get("lambda2_j", pair.get("lambda_j", 0.0)))
        pair_dg = float(pair.get("delta_g_kcal", 0.0))
        pair_sem_raw = pair.get("delta_g_sem_kcal")
        pair_sem = float(pair_sem_raw) if pair_sem_raw is not None else float("inf")
        fwd_acc = pair.get("fermi_acceptance_forward")
        rev_acc = pair.get("fermi_acceptance_reverse")
        pair_ov = 1.0
        if fwd_acc is not None and rev_acc is not None:
            pair_ov = float(min(float(fwd_acc), float(rev_acc)))
            min_ov = min(min_ov, pair_ov)
        if not math.isfinite(pair_sem):
            unresolved_pairs.append([li, lj])
        adjacent_rows.append(
            {
                "lambda_i": li,
                "lambda_j": lj,
                "dg_bar_kcal": pair_dg,
                "err_bar_kcal": pair_sem,
                "overlap_2state": pair_ov,
                "gap_kT": float(pair.get("overlap_gap_kT", 0.0)),
                "half_split_hysteresis_kcal": 0.0,
            }
        )

    unresolved = (not math.isfinite(total_sem)) or bool(unresolved_pairs)
    return {
        "estimator": "BAR_PRECOMPUTED",
        "source": "foreign_bar.json",
        "windows": windows,
        "dg_kcal": total_dg,
        "dg_bar_kcal": total_dg,
        "err_kcal": float("inf") if unresolved else total_sem,
        "err_bar_kcal": float("inf") if unresolved else total_sem,
        "min_adjacent_overlap": float(min_ov),
        "max_half_split_hysteresis_kcal": 0.0,
        "adjacent": adjacent_rows,
        "no_overlap_pairs": unresolved_pairs,
        "uncertainty_status": "unresolved" if unresolved else "resolved",
    }


def analyze_stage(
    stage_dir: str | Path,
    temperature: float | None = 298.15,
    skip: int = 0,
    stride: int = 1,
    expected_windows: Sequence[float] | None = None,
    expected_replicates: int | None = None,
    charge_mode: str | None = None,
    prefer_precomputed: bool = False,
) -> dict[str, Any]:
    """Analyze a single ABFE stage directory across replicates with BAR/MBAR and QC flags.

    Replicates are read from ONE temperature: for the ``FEP1/<T>/<rep>`` layout only the
    folder matching ``temperature`` is used (``temperature=None`` accepts a single
    temperature folder and takes beta from its name). Mismatches and multi-temperature
    trees raise :class:`QABFEAnalysisContextError`.

    The result carries ``complete`` (all expected windows incl. endpoints and all
    expected replicates present), ``incomplete_reasons`` and ``uncertainty_status``
    (``unresolved`` with ``sem_dg_kcal = inf`` and the ``NO_OVERLAP`` flag when any
    replicate has a disconnected adjacent window pair).
    """
    sdir = Path(stage_dir)
    if not sdir.exists():
        raise FileNotFoundError(f"Stage directory not found: {sdir}")

    rep_dirs = _discover_replicate_dirs(sdir, temperature=temperature)
    if not rep_dirs:
        raise FileNotFoundError(f"No replicate data (.fhe or .boresch) found under {sdir}")

    if temperature is None:
        parent_t = _parse_temperature_dir(rep_dirs[0].parent.name) if rep_dirs[0] != sdir else None
        if parent_t is None or rep_dirs[0].parent.parent.name != "FEP1":
            raise QABFEAnalysisContextError(
                f"{sdir}: temperature not given and not encoded in a FEP1/<T> folder"
            )
        temperature = float(parent_t)
    temperature = float(temperature)

    rep_results: list[dict[str, Any]] = []
    qc_flags: set[str] = set()
    incomplete_reasons: list[str] = []
    boresch_summaries: list[dict[str, Any]] = []
    exp_win_list = [float(w) for w in expected_windows] if expected_windows is not None else None
    empty_reps: list[str] = []

    for rdir in rep_dirs:
        fhe_paths = discover_foreign_work_inputs(rdir)
        boresch_paths = sorted(rdir.glob("*.boresch"))
        for bp in boresch_paths:
            b_parsed = read_boresch_log(bp)
            boresch_summaries.append(b_parsed["summary"])
            if b_parsed["summary"]["collinear_risk"]:
                qc_flags.add("COLLINEAR_RISK")

        try:
            npz_path = rdir / "energies.npz"
            precomp = (
                _load_precomputed_foreign_bar_replicate(rdir, temperature=temperature, skip=skip, stride=stride)
                if (prefer_precomputed and not boresch_paths)
                else None
            )
            if precomp is not None:
                res = precomp
            elif fhe_paths:
                res = _analyze_fhe_replicate(fhe_paths, temperature=temperature, skip=skip, stride=stride)
            elif boresch_paths:
                res = _analyze_boresch_restraint_replicate(
                    boresch_paths, temperature=temperature, skip=skip, stride=stride
                )
            elif npz_path.is_file():
                res = _analyze_npz_replicate(npz_path, temperature=temperature, skip=skip, stride=stride)
            else:
                empty_reps.append(rdir.name)
                continue
        except (FileNotFoundError, ValueError) as exc:
            qc_flags.add("MISSING_REPLICATES")
            incomplete_reasons.append(f"replicate {rdir.name}: {exc}")
            continue

        if res.get("source") != "foreign_bar.json":
            q_stats = summarize_replicate_q_interactions(rdir)
            if q_stats is not None:
                res["q_interactions"] = q_stats
                if "Q-prot_2" in q_stats:
                    res["q_prot_2_mean_kcal"] = float(q_stats["Q-prot_2"]["mean_total_kcal"])
                if "Q-wat_2" in q_stats:
                    res["q_wat_2_mean_kcal"] = float(q_stats["Q-wat_2"]["mean_total_kcal"])

        gcmc_stats = summarize_replicate_gcmc(rdir)
        if gcmc_stats is not None:
            res["gcmc"] = gcmc_stats

        hrex_sum_p = rdir / "hrex_summary.json"
        if hrex_sum_p.is_file():
            try:
                h_data = json.loads(hrex_sum_p.read_text())
                res["hrex_overall_acceptance"] = h_data.get("overall_acceptance")
                res["hrex_total_round_trips"] = h_data.get("total_round_trips")
            except (OSError, ValueError):
                pass

        if res["min_adjacent_overlap"] < LOW_OVERLAP_THRESHOLD:
            qc_flags.add("LOW_OVERLAP")
        if res.get("uncertainty_status") == "unresolved":
            qc_flags.add("NO_OVERLAP")
        if res["max_half_split_hysteresis_kcal"] > HIGH_HYSTERESIS_KCAL:
            qc_flags.add("HIGH_HYSTERESIS")
        if exp_win_list is not None:
            obs_wins = [float(w) for w in res.get("windows", [])]
            missing_w = _find_missing_expected_windows(exp_win_list, obs_wins)
            if len(obs_wins) < len(exp_win_list) or missing_w:
                qc_flags.add("INCOMPLETE_WINDOWS")
                if missing_w:
                    incomplete_reasons.append(
                        f"replicate {rdir.name}: missing lambda windows {', '.join(f'{w:g}' for w in missing_w)}"
                    )
                else:
                    incomplete_reasons.append(
                        f"replicate {rdir.name}: observed {len(obs_wins)}/{len(exp_win_list)} lambda windows"
                    )
        else:
            # Without a manifest schedule, still require both alchemical endpoints.
            obs_wins = [float(w) for w in res.get("windows", [])]
            missing_end = [
                e for e in (0.0, 1.0) if not any(np.isclose(ow, e, atol=LAMBDA_ATOL, rtol=0.0) for ow in obs_wins)
            ]
            if missing_end:
                qc_flags.add("MISSING_ENDPOINT")
                incomplete_reasons.append(
                    f"replicate {rdir.name}: missing endpoint lambda {', '.join(f'{e:g}' for e in missing_end)}"
                )

        res["replicate_dir"] = str(rdir)
        rep_results.append(res)

    if not rep_results:
        raise ValueError(f"No analyzable replicate outputs found under {sdir}")

    if empty_reps:
        qc_flags.add("MISSING_REPLICATES")
        incomplete_reasons.append(f"replicate folder(s) without outputs: {', '.join(empty_reps)}")
    if expected_replicates is not None and len(rep_results) < int(expected_replicates):
        qc_flags.add("MISSING_REPLICATES")
        incomplete_reasons.append(f"{len(rep_results)}/{int(expected_replicates)} replicates analyzable")

    unresolved = any(r.get("uncertainty_status") == "unresolved" for r in rep_results)
    dgs = np.array([r["dg_kcal"] for r in rep_results], dtype=float)
    mean_dg = float(np.mean(dgs))
    if dgs.size > 1:
        std_dg = float(np.std(dgs, ddof=1))
        sem_dg = float(std_dg / np.sqrt(dgs.size))
        if sem_dg > HIGH_SEM_KCAL or float(np.ptp(dgs)) > 2.0 * HIGH_HYSTERESIS_KCAL:
            qc_flags.add("HIGH_HYSTERESIS")
    else:
        std_dg = 0.0
        sem_dg = float(rep_results[0]["err_kcal"])
    if unresolved:
        # Replicate scatter of disconnected estimates is not an uncertainty (it can be 0).
        sem_dg = float("inf")

    min_ov = float(min(r["min_adjacent_overlap"] for r in rep_results))

    q_prot_2_vals = [float(r["q_prot_2_mean_kcal"]) for r in rep_results if "q_prot_2_mean_kcal" in r]
    q_wat_2_vals = [float(r["q_wat_2_mean_kcal"]) for r in rep_results if "q_wat_2_mean_kcal" in r]
    std_q_prot_2: float | None = None
    if len(q_prot_2_vals) > 1:
        std_q_prot_2 = float(np.std(np.asarray(q_prot_2_vals, dtype=float), ddof=1))
        eff_charge_mode = charge_mode
        if eff_charge_mode is None:
            input_feps = list((sdir / "inputfiles").glob("*.fep")) if (sdir / "inputfiles").is_dir() else []
            if any("CWT" in p.read_text(errors="replace") for p in input_feps):
                eff_charge_mode = "coion"
            elif len(sdir.parents) >= 2 and (sdir.parents[1] / "run_manifest.json").is_file():
                try:
                    eff_charge_mode = json.loads((sdir.parents[1] / "run_manifest.json").read_text()).get("charge_mode")
                except (OSError, ValueError):
                    pass
        if eff_charge_mode == "coion" and std_q_prot_2 > 5.0:
            qc_flags.add("HIGH_Q_PROT_2_SCATTER")
            logger.warning(
                f"{sdir.name}: replicate std(Q-prot_2) = {std_q_prot_2:.2f} kcal/mol (> 5.0 kcal/mol) "
                "on co-ion run; mobile lipid/sidechain interactions may be perturbing the co-ion."
            )

    stage_payload: dict[str, Any] = {
        "stage": sdir.name,
        "stage_dir": str(sdir),
        "temperature_K": temperature,
        "n_replicates": int(len(rep_results)),
        "mean_dg_kcal": mean_dg,
        "std_dg_kcal": std_dg,
        "sem_dg_kcal": sem_dg,
        "uncertainty_status": "unresolved" if unresolved else "resolved",
        "complete": not incomplete_reasons,
        "incomplete_reasons": incomplete_reasons,
        "min_adjacent_overlap": min_ov,
        "qc_flags": sorted(qc_flags),
        "replicates": rep_results,
        "boresch_summaries": boresch_summaries,
    }
    if q_prot_2_vals or q_wat_2_vals:
        stage_payload["q_interactions"] = {
            "q_prot_2_replicate_means_kcal": q_prot_2_vals,
            "q_prot_2_std_kcal": std_q_prot_2,
            "q_wat_2_replicate_means_kcal": q_wat_2_vals,
        }
    rep_gcmc = [r["gcmc"] for r in rep_results if "gcmc" in r]
    if rep_gcmc:
        tot_ia = sum(int(g["ins_acc"]) for g in rep_gcmc)
        tot_it = sum(int(g["ins_tries"]) for g in rep_gcmc)
        tot_da = sum(int(g["del_acc"]) for g in rep_gcmc)
        tot_dt = sum(int(g["del_tries"]) for g in rep_gcmc)
        stage_payload["gcmc"] = {
            "n_replicates": int(len(rep_gcmc)),
            "mean_n_in": float(np.mean([g["mean_n_in"] for g in rep_gcmc])),
            "final_active_ghost_mean": float(np.mean([g["final_active_ghost_mean"] for g in rep_gcmc])),
            "ins_acc": int(tot_ia),
            "ins_tries": int(tot_it),
            "ins_acceptance_rate": float(tot_ia / tot_it) if tot_it > 0 else 0.0,
            "del_acc": int(tot_da),
            "del_tries": int(tot_dt),
            "del_acceptance_rate": float(tot_da / tot_dt) if tot_dt > 0 else 0.0,
        }
    return stage_payload


def _quadrature(values: Sequence[float]) -> float:
    vals = [float(v) for v in values]
    if any(not np.isfinite(v) for v in vals):
        return float("inf")
    return float(np.sqrt(sum(v * v for v in vals)))


def analyze_abfe(
    project_dir: str | Path,
    temperature: float | None = None,
    skip: int = 0,
    stride: int = 1,
    output_dir: str | Path | None = None,
    symmetry_correction: str | None = None,
    ligand_sigma: int | None = None,
    mode: str | None = None,
    prefer_precomputed: bool = False,
) -> dict[str, Any]:
    """Aggregate all equilibrium ABFE (or hydration) stages, standard-state/symmetry/charge terms, and QC.

    Protocol, mode and temperature are resolved once by
    :func:`resolve_qabfe_analysis_context`; ``temperature``/``mode`` are optional
    overrides that must agree with ``run_manifest.json`` (conflicts raise
    :class:`QABFEAnalysisContextError`).

    Per-stage estimates are always reported under ``stages``. The final
    ``dG_bind_kcal`` / ``dG_hyd_kcal`` and ``sem_kcal`` are published only when every
    required stage is present with all expected lambda windows (incl. endpoints) and
    replicates; otherwise they are ``None`` with ``status = "incomplete"`` and the
    missing/incomplete stages listed. When a complete cycle contains a stage whose
    uncertainty is unresolved (zero overlap), ``sem_kcal`` is ``None`` and
    ``uncertainty_status = "unresolved"``.

    Writes `abfe_results.json`, `abfe_results.csv`, and `abfe_summary.txt` into
    `output_dir` (defaults to `project_dir`).
    """
    pdir = Path(project_dir)
    if not pdir.exists():
        raise FileNotFoundError(f"Project directory not found: {pdir}")

    ctx = resolve_qabfe_analysis_context(pdir, temperature=temperature, mode=mode)
    if ctx["protocol"] == "neq":
        raise QABFEAnalysisContextError(
            f"{pdir} is a non-equilibrium (NEQ) QABFE project (protocol from {ctx['protocol_source']}); "
            "analyze it with analyze_neq_abfe / `qabfe_analyze --protocol neq`"
        )
    manifest: dict[str, Any] = ctx["manifest"]
    mode = ctx["mode"]
    temperature = float(ctx["temperature_K"])
    complex_dir = _leg_dir(pdir, "complex")
    water_dir = _leg_dir(pdir, "water")

    stage_results: dict[str, dict[str, Any]] = {}
    all_flags: set[str] = set()
    missing_stages: list[str] = []
    incomplete_stages: dict[str, list[str]] = {}

    stages_meta = manifest.get("stages", {}) if isinstance(manifest.get("stages"), dict) else {}
    raw_reps = manifest.get("config", {}).get("replicates") if isinstance(manifest.get("config"), dict) else None
    if raw_reps is None:
        raw_reps = manifest.get("replicates")
    expected_replicates = int(raw_reps) if raw_reps is not None else None

    expected_stage_keys = EQ_HYDRATION_STAGE_KEYS if mode == "hydration" else EQ_BINDING_STAGE_KEYS
    required_stages = [f"{leg}/{s}" for leg, s in expected_stage_keys]
    for leg_kind, sname in expected_stage_keys:
        base_dir = water_dir if leg_kind == "water" else complex_dir
        key = f"{leg_kind}/{sname}"
        sdir = (base_dir / sname) if base_dir is not None else None
        st_meta = stages_meta.get(key, {}) if isinstance(stages_meta.get(key), dict) else {}
        exp_win = st_meta.get("lambdas")
        if sdir is not None and sdir.is_dir():
            try:
                st = analyze_stage(
                    sdir,
                    temperature=temperature,
                    skip=skip,
                    stride=stride,
                    expected_windows=exp_win,
                    expected_replicates=expected_replicates,
                    charge_mode=manifest.get("charge_mode"),
                    prefer_precomputed=prefer_precomputed,
                )
            except QABFEAnalysisContextError:
                raise
            except (FileNotFoundError, ValueError) as exc:
                missing_stages.append(key)
                incomplete_stages[key] = [f"not analyzable: {exc}"]
                all_flags.add("MISSING_STAGES")
            else:
                stage_results[key] = st
                all_flags.update(st["qc_flags"])
                if not st.get("complete", True):
                    incomplete_stages[key] = list(st.get("incomplete_reasons", []))
        else:
            missing_stages.append(key)
            incomplete_stages[key] = ["stage directory missing"]
            all_flags.add("MISSING_STAGES")

    if not stage_results:
        raise FileNotFoundError(f"No analyzable stage outputs found under {pdir}")

    cycle_complete = not incomplete_stages
    if not cycle_complete:
        all_flags.add("INCOMPLETE_CYCLE")

    # Standard-state restraint correction
    boresch_params_obj: BoreschParams | None = None
    if (pdir / "boresch_params.json").exists():
        b_data = json.loads((pdir / "boresch_params.json").read_text())
        boresch_params_obj = BoreschParams.from_dict(b_data)
    dg_restr_bulk = float(manifest.get("dg_restr_on_bulk_kcal", 0.0))
    if dg_restr_bulk == 0.0 and boresch_params_obj is not None:
        dg_restr_bulk = analytical_dg_restr(boresch_params_obj, temperature=temperature)

    eff_sigma, dg_sym, sigma_method = resolve_posthoc_project_symmetry(
        pdir,
        manifest,
        mode=mode,
        boresch_params=boresch_params_obj,
        temperature=temperature,
        symmetry_correction=symmetry_correction,
        ligand_sigma=ligand_sigma,
    )
    dg_charge_water = float(manifest.get("dg_charge_water_kcal", 0.0))
    dg_charge_complex = float(manifest.get("dg_charge_complex_kcal", 0.0))
    dg_charge = float(manifest.get("dg_charge_kcal", dg_charge_complex - dg_charge_water))

    def _complete(keys: Sequence[str]) -> bool:
        return all(k in stage_results and k not in incomplete_stages for k in keys)

    water_keys = ("water/1.elec", "water/2.vdw")
    complex_keys = ("complex/2.elec", "complex/3.vdw")
    dg_water_decouple: float | None = None
    sem_water: float | None = None
    if _complete(water_keys):
        dg_water_decouple = float(sum(stage_results[k]["mean_dg_kcal"] for k in water_keys))
        sem_water = _quadrature([stage_results[k]["sem_dg_kcal"] for k in water_keys])

    dg_complex_restr: float | None = None
    dg_complex_decouple: float | None = None
    sem_complex: float | None = None
    if mode != "hydration":
        if _complete(("complex/1.restr",)):
            dg_complex_restr = float(stage_results["complex/1.restr"]["mean_dg_kcal"])
        if _complete(complex_keys):
            dg_complex_decouple = float(sum(stage_results[k]["mean_dg_kcal"] for k in complex_keys))
        if _complete(("complex/1.restr",) + complex_keys):
            sem_complex = _quadrature(
                [stage_results[k]["sem_dg_kcal"] for k in ("complex/1.restr",) + complex_keys]
            )

    result_label = "dG_hyd_kcal" if mode == "hydration" else "dG_bind_kcal"
    dg_total: float | None = None
    sem_total: float | None = None
    if cycle_complete:
        assert dg_water_decouple is not None and sem_water is not None
        if mode == "hydration":
            # Hydration free energy: Lig(vac) -> Lig(solv) = -dG_decouple_water + dG_charge_water
            dg_total = -dg_water_decouple + dg_charge_water
            sem_total = sem_water
        else:
            assert dg_complex_decouple is not None and dg_complex_restr is not None and sem_complex is not None
            # dG_bind^0 = dG_water_decouple - dG_complex_decouple - dG_complex_restr + dG_restr_on_bulk + dG_sym + dG_charge
            dg_total = (
                dg_water_decouple
                - dg_complex_decouple
                - dg_complex_restr
                + dg_restr_bulk
                + dg_sym
                + dg_charge
            )
            sem_total = _quadrature([sem_water, sem_complex])

    unresolved_stages = sorted(
        k for k, st in stage_results.items() if st.get("uncertainty_status") == "unresolved"
    )
    uncertainty_status = "unresolved" if unresolved_stages else "resolved"
    if sem_total is not None and not np.isfinite(sem_total):
        sem_total = None
        uncertainty_status = "unresolved"
    if unresolved_stages:
        all_flags.add("UNRESOLVED_UNCERTAINTY")
    status = "complete" if cycle_complete else "incomplete"

    summary_lines = [
        f"QABFE Analysis Summary ({pdir})",
        f"Protocol: eq | Mode: {mode} ({ctx['mode_source']}) | T = {temperature:.2f} K ({ctx['temperature_source']})",
        "-" * 60,
    ]
    csv_rows: list[dict[str, Any]] = []
    for key, st in stage_results.items():
        flags_str = ",".join(st["qc_flags"]) if st["qc_flags"] else "PASS"
        sem_val = st["sem_dg_kcal"]
        sem_str = f"{sem_val:.3f}" if np.isfinite(sem_val) else "unresolved"
        summary_lines.append(
            f"  {key:<18s} {st['mean_dg_kcal']:+9.3f} +/- {sem_str} kcal/mol "
            f"(n={st['n_replicates']}, min_ov={st['min_adjacent_overlap']:.3f}) [{flags_str}]"
        )
        csv_rows.append(
            {
                "component": key,
                "dg_kcal": st["mean_dg_kcal"],
                "sem_kcal": st["sem_dg_kcal"],
                "std_kcal": st["std_dg_kcal"],
                "n_replicates": st["n_replicates"],
                "min_adjacent_overlap": st["min_adjacent_overlap"],
                "qc_flags": flags_str,
            }
        )

    if mode != "hydration":
        for label, val in (
            ("analytical_dG_restr_on_bulk", dg_restr_bulk),
            ("dG_sym", dg_sym),
            ("dG_charge", dg_charge),
        ):
            summary_lines.append(f"  {label:<18s} {val:+9.3f} kcal/mol")
            csv_rows.append(
                {
                    "component": label,
                    "dg_kcal": val,
                    "sem_kcal": 0.0,
                    "std_kcal": 0.0,
                    "n_replicates": 0,
                    "min_adjacent_overlap": "",
                    "qc_flags": "ANALYTICAL",
                }
            )
    else:
        summary_lines.append(f"  {'dG_charge_water':<18s} {dg_charge_water:+9.3f} kcal/mol")
        csv_rows.append(
            {
                "component": "dG_charge_water",
                "dg_kcal": dg_charge_water,
                "sem_kcal": 0.0,
                "std_kcal": 0.0,
                "n_replicates": 0,
                "min_adjacent_overlap": "",
                "qc_flags": "ANALYTICAL",
            }
        )

    summary_lines.append("-" * 60)
    if dg_total is None:
        summary_lines.append(
            f"  {result_label:<18s}       N/A  (INCOMPLETE cycle: {', '.join(sorted(incomplete_stages))})"
        )
    elif sem_total is None:
        summary_lines.append(
            f"  {result_label:<18s} {dg_total:+9.3f} +/- unresolved kcal/mol "
            f"(no overlap in: {', '.join(unresolved_stages)})"
        )
    else:
        summary_lines.append(f"  {result_label:<18s} {dg_total:+9.3f} +/- {sem_total:.3f} kcal/mol")
    summary_lines.append(f"  Status: {status} | uncertainty: {uncertainty_status}")
    summary_lines.append(f"  QC flags: {', '.join(sorted(all_flags)) if all_flags else 'NONE'}")
    formatted_summary = "\n".join(summary_lines)

    pocket_hydration: dict[str, Any] | None = None
    if mode != "hydration" and complex_dir is not None and (complex_dir / "3.vdw").is_dir():
        try:
            pocket_hydration = compute_pocket_hydration_diagnostic(
                complex_dir / "3.vdw",
                temperature=temperature,
            )
        except Exception as exc:
            logger.debug(f"Pocket hydration diagnostic skipped for {complex_dir / '3.vdw'}: {exc}")
        if pocket_hydration is not None and pocket_hydration.get("stalled_dry_cavity"):
            all_flags.add("STALLED_DRY_CAVITY")

    payload: dict[str, Any] = {
        "project_dir": str(pdir),
        "protocol": "eq",
        "mode": mode,
        "mode_source": ctx["mode_source"],
        "temperature_K": float(temperature),
        "temperature_source": ctx["temperature_source"],
        "status": status,
        "complete": cycle_complete,
        result_label: (float(dg_total) if dg_total is not None else None),
        "sem_kcal": (float(sem_total) if sem_total is not None else None),
        "uncertainty_status": uncertainty_status,
        "unresolved_uncertainty_stages": unresolved_stages,
        "required_stages": required_stages,
        "missing_stages": missing_stages,
        "incomplete_stages": incomplete_stages,
        "dg_water_decouple_kcal": dg_water_decouple,
        "dg_restr_on_bulk_kcal": float(dg_restr_bulk),
        "ligand_sigma": int(eff_sigma),
        "sigma_method": sigma_method,
        "dg_sym_kcal": float(dg_sym),
        "dg_charge_kcal": float(dg_charge),
        "dg_charge_water_kcal": float(dg_charge_water),
        "dg_charge_complex_kcal": float(dg_charge_complex),
        "qc_flags": sorted(all_flags),
        "stages": stage_results,
        "formatted_summary": formatted_summary,
    }
    if mode != "hydration":
        payload["dg_complex_restr_kcal"] = dg_complex_restr
        payload["dg_complex_decouple_kcal"] = dg_complex_decouple
    if pocket_hydration is not None:
        payload["pocket_hydration"] = pocket_hydration

    out_dir = Path(output_dir) if output_dir is not None else pdir
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "abfe_results.json").write_text(json.dumps(payload, indent=2) + "\n")
    with (out_dir / "abfe_results.csv").open("w", newline="") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=[
                "component",
                "dg_kcal",
                "sem_kcal",
                "std_kcal",
                "n_replicates",
                "min_adjacent_overlap",
                "qc_flags",
            ],
        )
        writer.writeheader()
        writer.writerows(csv_rows)
    (out_dir / "abfe_summary.txt").write_text(formatted_summary + "\n")

    return payload


def result_is_publishable(data: Mapping[str, Any]) -> bool:
    """Return True when a QABFE result payload carries a complete, publishable final total.

    Works for current payloads (``status``/``complete``) and legacy cached JSON (no
    ``status``: incomplete if ``missing_stages``/``incomplete_stages``/``INCOMPLETE_CYCLE``/
    ``MISSING_STAGES`` are present, or the total is absent).
    """
    mode = str(data.get("mode", "abfe"))
    key = "dG_hyd_kcal" if mode == "hydration" else "dG_bind_kcal"
    if data.get(key) is None:
        return False
    status = data.get("status")
    if status is not None:
        return status == "complete" and data.get("complete", True) is not False
    flags = set(data.get("qc_flags") or [])
    if data.get("missing_stages") or data.get("incomplete_stages") or data.get("missing_legs"):
        return False
    return not (flags & {"MISSING_STAGES", "INCOMPLETE_CYCLE", "INCOMPLETE_REPLICATES"})


def enforce_neq_cycle_completeness(
    payload: dict[str, Any],
    context: Mapping[str, Any],
    output_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Gate an ``analyze_neq_abfe`` payload on thermodynamic-cycle completeness.

    Required legs: ``water`` (hydration) or ``water`` + ``complex`` (binding), with the
    mode taken from the resolved context (manifest wins over a water-only tree). Legs
    flagged ``INCOMPLETE_REPLICATES`` are incomplete. Incomplete cycles get
    ``dG_*_kcal = None``, ``sem_kcal = None`` and ``status = "incomplete"``; per-leg
    estimates stay under ``legs``. A non-finite leg SEM marks the uncertainty
    unresolved (``sem_kcal = None``). If ``output_dir`` is given,
    ``neq_abfe_results.json`` there is rewritten with the gated payload.
    """
    mode = str(context.get("mode") or payload.get("mode") or "abfe")
    legs = payload.get("legs") or {}
    required = ["water"] if mode == "hydration" else ["water", "complex"]
    missing_legs = [leg for leg in required if leg not in legs]
    incomplete_legs = {
        leg: list(legs[leg].get("qc_flags", []))
        for leg in required
        if leg in legs and "INCOMPLETE_REPLICATES" in (legs[leg].get("qc_flags") or [])
    }
    flags = set(payload.get("qc_flags") or [])
    complete = not missing_legs and not incomplete_legs
    result_label = "dG_hyd_kcal" if mode == "hydration" else "dG_bind_kcal"
    other_label = "dG_bind_kcal" if mode == "hydration" else "dG_hyd_kcal"
    dg_total = payload.get(result_label)
    if payload.get("mode") != mode:
        # neq.py relabelled a water-only binding tree as hydration; the manifest wins.
        dg_total = None
        payload.pop(other_label, None)
        if "water" in legs:
            payload["dg_water_decouple_kcal"] = float(legs["water"]["dg_kcal"])
    sem_total = payload.get("sem_kcal")
    leg_sems = [float(legs[leg].get("sem_kcal", float("nan"))) for leg in required if leg in legs]
    unresolved = any(not np.isfinite(s) for s in leg_sems)
    if not complete:
        dg_total = None
        sem_total = None
        flags.add("INCOMPLETE_CYCLE")
    elif unresolved:
        sem_total = None
        flags.add("UNRESOLVED_UNCERTAINTY")
    payload.update(
        {
            "mode": mode,
            "temperature_K": float(context.get("temperature_K", payload.get("temperature_K", 298.15))),
            "temperature_source": context.get("temperature_source"),
            "status": "complete" if complete else "incomplete",
            "complete": complete,
            result_label: (float(dg_total) if dg_total is not None else None),
            "sem_kcal": (float(sem_total) if sem_total is not None else None),
            "uncertainty_status": "unresolved" if unresolved else "resolved",
            "required_legs": required,
            "missing_legs": missing_legs,
            "incomplete_legs": incomplete_legs,
            "qc_flags": sorted(flags),
        }
    )
    if not complete:
        summary = str(payload.get("formatted_summary", ""))
        payload["formatted_summary"] = (
            summary
            + f"\n  STATUS: INCOMPLETE cycle (missing legs: {', '.join(missing_legs) or 'none'}; "
            + f"incomplete legs: {', '.join(incomplete_legs) or 'none'}) -> no final {result_label}"
        )
    if output_dir is not None:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        (out / "neq_abfe_results.json").write_text(json.dumps(payload, indent=2) + "\n")
        (out / "neq_abfe_summary.txt").write_text(str(payload["formatted_summary"]) + "\n")
    return payload
