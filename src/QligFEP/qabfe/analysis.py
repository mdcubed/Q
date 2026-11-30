"""Statistical mechanics estimators (BAR, MBAR), autocorrelation, parsers, and ABFE QC analysis."""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import brentq, minimize
from scipy.special import logsumexp

from ..analyze_fhe import LAMBDA_ATOL, ForeignHamiltonianSamples, read_fhe
from .restraint_math import KB_KCAL, BoreschParams, analytical_dg_restr, resolve_ligand_symmetry

LOW_OVERLAP_THRESHOLD = 0.03
HIGH_HYSTERESIS_KCAL = 1.0
HIGH_SEM_KCAL = 0.5
COLLINEAR_MIN_ANGLE_DEG = 20.0
COLLINEAR_MIN_SIGMA = 4.0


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
        `(dg_kcal, dg_err_kcal)` in kcal/mol.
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
    if denom <= 1e-15:
        err_red = 0.0
    else:
        var_red = (1.0 / denom) - (n_f + n_r) / (n_f * n_r)
        err_red = float(np.sqrt(max(0.0, var_red)))

    return float(df_star / beta), float(err_red / beta)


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


def _discover_replicate_dirs(stage_dir: Path) -> list[Path]:
    fep1 = stage_dir / "FEP1"
    if fep1.is_dir():
        temp_dirs = sorted(p for p in fep1.iterdir() if p.is_dir())
        rep_dirs: list[Path] = []
        for td in temp_dirs:
            reps = sorted((p for p in td.iterdir() if p.is_dir() and p.name.isdigit()), key=lambda p: int(p.name))
            rep_dirs.extend(reps)
        if rep_dirs:
            return rep_dirs

    numeric_reps = sorted(
        (p for p in stage_dir.iterdir() if p.is_dir() and p.name.isdigit()),
        key=lambda p: int(p.name),
    )
    if numeric_reps:
        return numeric_reps

    if list(stage_dir.glob("*.fhe")) or list(stage_dir.glob("*.boresch")):
        return [stage_dir]

    return []


def _analyze_fhe_replicate(
    fhe_paths: list[Path],
    temperature: float,
    skip: int,
    stride: int,
) -> dict[str, Any]:
    grouped: dict[float, list[ForeignHamiltonianSamples]] = {}
    for p in fhe_paths:
        sample = read_fhe(p)
        sample.values = sample.values[skip::stride]
        if sample.values.shape[0] == 0:
            raise ValueError(f"{p}: no frames remain after skip={skip}, stride={stride}")
        grouped.setdefault(sample.source_lambda2, []).append(sample)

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

    for li, lj in zip(windows, windows[1:]):
        wf = np.concatenate([s.work_to(lj) for s in grouped[li]])
        wr = np.concatenate([s.work_to(li) for s in grouped[lj]])
        dg_ij, err_ij = solve_bar(wf, wr, temperature=temperature)
        cum_bar += dg_ij
        var_bar += err_ij**2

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
        adjacent_rows.append(
            {
                "lambda_i": float(li),
                "lambda_j": float(lj),
                "dg_bar_kcal": dg_ij,
                "err_bar_kcal": err_ij,
                "overlap_2state": adj_ov,
                "gap_kT": gap_kt,
                "g_fwd": g_fwd,
                "g_rev": g_rev,
                "half_split_hysteresis_kcal": half_hyst,
            }
        )

    result: dict[str, Any] = {
        "estimator": "BAR",
        "windows": [float(w) for w in windows],
        "dg_bar_kcal": float(cum_bar),
        "err_bar_kcal": float(np.sqrt(var_bar)),
        "min_adjacent_overlap": float(min_adj_overlap),
        "max_half_split_hysteresis_kcal": float(max_half_hyst),
        "adjacent": adjacent_rows,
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

    return result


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
    return {
        "estimator": "MBAR_BORESCH",
        "windows": windows,
        "dg_kcal": float(f_k[-1]),
        "err_kcal": float(df_k[-1]),
        "f_k_kcal": f_k.tolist(),
        "df_k_kcal": df_k.tolist(),
        "overlap_matrix": ov_mat.tolist(),
        "min_adjacent_overlap": float(min(adj_ov)) if adj_ov else 1.0,
        "max_half_split_hysteresis_kcal": float(max_half_hyst),
    }


def analyze_stage(
    stage_dir: str | Path,
    temperature: float = 298.15,
    skip: int = 0,
    stride: int = 1,
    expected_windows: Sequence[float] | None = None,
    expected_replicates: int | None = None,
) -> dict[str, Any]:
    """Analyze a single ABFE stage directory across replicates with BAR/MBAR and QC flags."""
    sdir = Path(stage_dir)
    if not sdir.exists():
        raise FileNotFoundError(f"Stage directory not found: {sdir}")

    rep_dirs = _discover_replicate_dirs(sdir)
    if not rep_dirs:
        raise FileNotFoundError(f"No replicate data (.fhe or .boresch) found under {sdir}")

    rep_results: list[dict[str, Any]] = []
    qc_flags: set[str] = set()
    boresch_summaries: list[dict[str, Any]] = []
    exp_win_list = [float(w) for w in expected_windows] if expected_windows is not None else None

    for rdir in rep_dirs:
        fhe_paths = sorted(rdir.glob("*.fhe"))
        boresch_paths = sorted(rdir.glob("*.boresch"))
        for bp in boresch_paths:
            b_parsed = read_boresch_log(bp)
            boresch_summaries.append(b_parsed["summary"])
            if b_parsed["summary"]["collinear_risk"]:
                qc_flags.add("COLLINEAR_RISK")

        if fhe_paths:
            res = _analyze_fhe_replicate(fhe_paths, temperature=temperature, skip=skip, stride=stride)
        elif boresch_paths:
            res = _analyze_boresch_restraint_replicate(
                boresch_paths, temperature=temperature, skip=skip, stride=stride
            )
        else:
            continue

        if res["min_adjacent_overlap"] < LOW_OVERLAP_THRESHOLD:
            qc_flags.add("LOW_OVERLAP")
        if res["max_half_split_hysteresis_kcal"] > HIGH_HYSTERESIS_KCAL:
            qc_flags.add("HIGH_HYSTERESIS")
        if exp_win_list is not None:
            obs_wins = [float(w) for w in res.get("windows", [])]
            if len(obs_wins) < len(exp_win_list) or any(
                not any(np.isclose(ow, ew, atol=LAMBDA_ATOL, rtol=0.0) for ow in obs_wins)
                for ew in exp_win_list
            ):
                qc_flags.add("INCOMPLETE_WINDOWS")

        res["replicate_dir"] = str(rdir)
        rep_results.append(res)

    if not rep_results:
        raise ValueError(f"No analyzable replicate outputs found under {sdir}")

    if expected_replicates is not None and len(rep_results) < int(expected_replicates):
        qc_flags.add("MISSING_REPLICATES")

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

    min_ov = float(min(r["min_adjacent_overlap"] for r in rep_results))

    return {
        "stage": sdir.name,
        "stage_dir": str(sdir),
        "n_replicates": int(len(rep_results)),
        "mean_dg_kcal": mean_dg,
        "std_dg_kcal": std_dg,
        "sem_dg_kcal": sem_dg,
        "min_adjacent_overlap": min_ov,
        "qc_flags": sorted(qc_flags),
        "replicates": rep_results,
        "boresch_summaries": boresch_summaries,
    }


def analyze_abfe(
    project_dir: str | Path,
    temperature: float = 298.15,
    skip: int = 0,
    stride: int = 1,
    output_dir: str | Path | None = None,
    symmetry_correction: str | None = None,
    ligand_sigma: int | None = None,
) -> dict[str, Any]:
    """Aggregate all ABFE (or hydration) stages, standard-state/symmetry/charge terms, and QC.

    Writes `abfe_results.json`, `abfe_results.csv`, and `abfe_summary.txt` into
    `output_dir` (defaults to `project_dir`).
    """
    pdir = Path(project_dir)
    if not pdir.exists():
        raise FileNotFoundError(f"Project directory not found: {pdir}")

    manifest: dict[str, Any] = {}
    manifest_path = pdir / "run_manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())

    mode = manifest.get("mode", "abfe")
    if (pdir / "complex").is_dir():
        complex_dir = pdir / "complex"
    elif (pdir / "2.complex").is_dir():
        complex_dir = pdir / "2.complex"
    else:
        complex_dir = None

    if (pdir / "water").is_dir():
        water_dir = pdir / "water"
    elif (pdir / "1.water").is_dir():
        water_dir = pdir / "1.water"
    else:
        water_dir = None

    if complex_dir is None and water_dir is not None:
        mode = "hydration"

    stage_results: dict[str, dict[str, Any]] = {}
    all_flags: set[str] = set()
    missing_stages: list[str] = []

    stages_meta = manifest.get("stages", {}) if isinstance(manifest.get("stages"), dict) else {}
    raw_reps = manifest.get("config", {}).get("replicates") if isinstance(manifest.get("config"), dict) else None
    expected_replicates = int(raw_reps) if raw_reps is not None else None

    expected_stage_keys = (
        [("water", "1.elec"), ("water", "2.vdw")]
        if mode == "hydration"
        else [
            ("water", "1.elec"),
            ("water", "2.vdw"),
            ("complex", "1.restr"),
            ("complex", "2.elec"),
            ("complex", "3.vdw"),
        ]
    )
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
                )
            except (FileNotFoundError, ValueError):
                missing_stages.append(key)
                all_flags.add("MISSING_STAGES")
            else:
                stage_results[key] = st
                all_flags.update(st["qc_flags"])
        else:
            missing_stages.append(key)
            all_flags.add("MISSING_STAGES")

    if not stage_results:
        raise FileNotFoundError(f"No analyzable stage outputs found under {pdir}")

    # Standard-state restraint correction
    dg_restr_bulk = float(manifest.get("dg_restr_on_bulk_kcal", 0.0))
    if dg_restr_bulk == 0.0 and (pdir / "boresch_params.json").exists():
        b_data = json.loads((pdir / "boresch_params.json").read_text())
        dg_restr_bulk = analytical_dg_restr(BoreschParams.from_dict(b_data), temperature=temperature)

    if ligand_sigma is not None:
        eff_sigma, dg_sym, sigma_method = resolve_ligand_symmetry(
            None,
            ligand_sigma=ligand_sigma,
            temperature=temperature,
        )
    elif symmetry_correction == "off":
        eff_sigma, dg_sym, sigma_method = 1, 0.0, "off"
    else:
        dg_sym = float(manifest.get("dg_sym_kcal", 0.0))
        eff_sigma = int(manifest.get("ligand_sigma", manifest.get("sigma_lig", 1)))
        sigma_method = str(manifest.get("sigma_method", "off" if dg_sym == 0.0 else "legacy"))
    dg_charge_water = float(manifest.get("dg_charge_water_kcal", 0.0))
    dg_charge_complex = float(manifest.get("dg_charge_complex_kcal", 0.0))
    dg_charge = float(manifest.get("dg_charge_kcal", dg_charge_complex - dg_charge_water))

    dg_water_decouple = sum(
        stage_results[k]["mean_dg_kcal"] for k in ("water/1.elec", "water/2.vdw") if k in stage_results
    )
    sem_water = float(
        np.sqrt(sum(stage_results[k]["sem_dg_kcal"] ** 2 for k in ("water/1.elec", "water/2.vdw") if k in stage_results))
    )

    if mode == "hydration":
        # Hydration free energy: Lig(vac) -> Lig(solv) = -dG_decouple_water + dG_charge_water
        dg_total = -dg_water_decouple + dg_charge_water
        sem_total = sem_water
        result_label = "dG_hyd_kcal"
    else:
        dg_complex_restr = stage_results["complex/1.restr"]["mean_dg_kcal"] if "complex/1.restr" in stage_results else 0.0
        dg_complex_decouple = sum(
            stage_results[k]["mean_dg_kcal"] for k in ("complex/2.elec", "complex/3.vdw") if k in stage_results
        )
        sem_complex = float(
            np.sqrt(
                sum(
                    stage_results[k]["sem_dg_kcal"] ** 2
                    for k in ("complex/1.restr", "complex/2.elec", "complex/3.vdw")
                    if k in stage_results
                )
            )
        )
        # dG_bind^0 = dG_water_decouple - dG_complex_decouple - dG_complex_restr + dG_restr_on_bulk + dG_sym + dG_charge
        dg_total = (
            dg_water_decouple
            - dg_complex_decouple
            - dg_complex_restr
            + dg_restr_bulk
            + dg_sym
            + dg_charge
        )
        sem_total = float(np.sqrt(sem_water**2 + sem_complex**2))
        result_label = "dG_bind_kcal"

    summary_lines = [
        f"QABFE Analysis Summary ({pdir})",
        f"Mode: {mode} | T = {temperature:.2f} K",
        "-" * 60,
    ]
    csv_rows: list[dict[str, Any]] = []
    for key, st in stage_results.items():
        flags_str = ",".join(st["qc_flags"]) if st["qc_flags"] else "PASS"
        summary_lines.append(
            f"  {key:<18s} {st['mean_dg_kcal']:+9.3f} +/- {st['sem_dg_kcal']:.3f} kcal/mol "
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
    summary_lines.append(f"  {result_label:<18s} {dg_total:+9.3f} +/- {sem_total:.3f} kcal/mol")
    summary_lines.append(f"  QC flags: {', '.join(sorted(all_flags)) if all_flags else 'NONE'}")
    formatted_summary = "\n".join(summary_lines)

    payload: dict[str, Any] = {
        "project_dir": str(pdir),
        "mode": mode,
        "temperature_K": float(temperature),
        result_label: float(dg_total),
        "sem_kcal": float(sem_total),
        "dg_water_decouple_kcal": float(dg_water_decouple),
        "dg_restr_on_bulk_kcal": float(dg_restr_bulk),
        "ligand_sigma": int(eff_sigma),
        "sigma_method": sigma_method,
        "dg_sym_kcal": float(dg_sym),
        "dg_charge_kcal": float(dg_charge),
        "dg_charge_water_kcal": float(dg_charge_water),
        "dg_charge_complex_kcal": float(dg_charge_complex),
        "qc_flags": sorted(all_flags),
        "missing_stages": missing_stages,
        "stages": stage_results,
        "formatted_summary": formatted_summary,
    }
    if mode != "hydration":
        payload["dg_complex_restr_kcal"] = (
            float(stage_results["complex/1.restr"]["mean_dg_kcal"])
            if "complex/1.restr" in stage_results
            else 0.0
        )
        payload["dg_complex_decouple_kcal"] = float(dg_complex_decouple)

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
