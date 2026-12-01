"""Shared free-energy estimators, raw `.en` / `energies.npz` I/O, and equilibration helpers."""

from __future__ import annotations

import math
import os
import struct
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from scipy.special import expit, logsumexp

from .qabfe.analysis import solve_bar, solve_mbar, statistical_inefficiency
from .qabfe.restraint_math import KB_KCAL


def parse_qfep_inp(path: str | Path) -> tuple[int, float, int, list[str]]:
    """Return ``(n_states, kT, points_skipped, energy_files)`` from a ``qfep.inp`` file."""
    with open(path) as fh:
        lines = [line.split("!")[0].strip() for line in fh]
    lines = [line for line in lines if line]
    if len(lines) < 3:
        raise ValueError(f"{path}: malformed qfep.inp (expected at least 3 non-empty lines)")
    nfiles = int(lines[0].split()[0])
    nstates = int(lines[1].split()[0])
    kt, skip = float(lines[2].split()[0]), int(lines[2].split()[1])
    files = [line.split()[0] for line in lines if line.split()[0].endswith(".en")]
    return nstates, kt, skip, files[:nfiles]


def read_en(path: str | Path, nstates: int) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Read ``(lambda_per_state, EQtot[frame, state])`` from a Q binary ``.en`` file.

    Each frame holds one Fortran unformatted record per state (int32 state,
    float64 lambda, float64 energies; the first energy is EQtot) followed by an
    empty record.
    """
    with open(path, "rb") as fh:
        b = fh.read()
    lam: list[float | None] = [None] * nstates
    rows: list[list[float | None]] = []
    cur: list[float | None] = [None] * nstates
    i = 0
    while i + 4 <= len(b):
        n = struct.unpack_from("<i", b, i)[0]
        if i + 8 + n > len(b):
            break  # truncated last record (killed run)
        if n >= 20:
            st = struct.unpack_from("<i", b, i + 4)[0]
            lm, etot = struct.unpack_from("<2d", b, i + 8)
            if 1 <= st <= nstates:
                lam[st - 1] = lm
                cur[st - 1] = etot
                if st == nstates:
                    if None not in cur:
                        rows.append(cur)
                    cur = [None] * nstates
        i += 8 + n
    if not rows or None in lam:
        return None, None
    return np.asarray(lam, dtype=np.float64), np.asarray(rows, dtype=np.float64)


def write_energies_npz(
    rep_dir: str | Path,
    out_path: str | Path | None = None,
) -> Path | None:
    """Consolidate per-window Q ``.en`` files into a single ``energies.npz`` archive.

    Stores ``lambdas`` (``(W, S)`` float64), ``EQtot`` (``(W, F_max, S)`` float64,
    unskipped so equilibration methods can inspect all frames), ``N_k`` (``(W,)``
    int64), plus ``kT``, ``skip``, and ``files`` metadata.

    Returns the written path, or ``None`` if ``qfep.inp`` / valid ``.en`` frames
    are absent (for instance in mock shell tests).
    """
    rep_path = Path(rep_dir)
    qfep_inp = rep_path / "qfep.inp"
    if not qfep_inp.is_file():
        return None
    try:
        nstates, kt, skip, files = parse_qfep_inp(qfep_inp)
    except (OSError, ValueError, IndexError):
        return None
    if not files:
        return None

    parsed: list[tuple[np.ndarray, np.ndarray]] = []
    valid_files: list[str] = []
    for fname in files:
        en_path = rep_path / fname
        if not en_path.is_file():
            continue
        lam, e = read_en(en_path, nstates)
        if lam is None or e is None:
            continue
        parsed.append((lam, e))
        valid_files.append(fname)

    if not parsed:
        return None

    n_win = len(parsed)
    n_k = np.asarray([e.shape[0] for _, e in parsed], dtype=np.int64)
    max_f = int(n_k.max())
    lambdas = np.vstack([lam for lam, _ in parsed]).astype(np.float64)
    eqtot = np.full((n_win, max_f, nstates), np.nan, dtype=np.float64)
    for idx, (_, e) in enumerate(parsed):
        eqtot[idx, : e.shape[0], :] = e

    dest = Path(out_path) if out_path is not None else (rep_path / "energies.npz")
    tmp_dest = dest.with_name(f".tmp_{os.getpid()}_{dest.name}")
    np.savez_compressed(
        tmp_dest,
        lambdas=lambdas,
        EQtot=eqtot,
        N_k=n_k,
        kT=np.float64(kt),
        skip=np.int64(skip),
        files=np.asarray(valid_files),
    )
    os.replace(tmp_dest, dest)
    return dest


def load_energies_npz(path: str | Path) -> dict[str, Any]:
    """Load a replicate ``energies.npz`` archive written by :func:`write_energies_npz`."""
    with np.load(path, allow_pickle=False) as data:
        lambdas = np.asarray(data["lambdas"], dtype=np.float64)
        eqtot = np.asarray(data["EQtot"], dtype=np.float64)
        n_k = np.asarray(data["N_k"], dtype=np.int64)
        kt = float(data["kT"]) if "kT" in data else None
        skip = int(data["skip"]) if "skip" in data else None
        files = [str(f) for f in data["files"]] if "files" in data else []
    windows = [
        (lambdas[idx], eqtot[idx, : int(n_k[idx]), :].copy())
        for idx in range(lambdas.shape[0])
    ]
    return {
        "lambdas": lambdas,
        "EQtot": eqtot,
        "N_k": n_k,
        "kT": kt,
        "skip": skip,
        "files": files,
        "windows": windows,
    }


def load_replicate_windows(
    rep_dir: str | Path,
) -> tuple[np.ndarray, list[np.ndarray], float, int]:
    """Load raw (unskipped) ``(lambdas, E_list, kT, skip)`` from ``energies.npz`` or ``*.en``."""
    rep_path = Path(rep_dir)
    npz_path = rep_path / "energies.npz"
    qfep_inp = rep_path / "qfep.inp"

    if npz_path.is_file():
        loaded = load_energies_npz(npz_path)
        kt = loaded["kT"]
        skip = loaded["skip"]
        if (kt is None or skip is None) and qfep_inp.is_file():
            _, q_kt, q_skip, _ = parse_qfep_inp(qfep_inp)
            kt = q_kt if kt is None else kt
            skip = q_skip if skip is None else skip
        if kt is None:
            raise ValueError(f"{npz_path}: missing kT metadata and no qfep.inp found")
        skip_val = 0 if skip is None else int(skip)
        lams = loaded["lambdas"]
        e_list = [e for _, e in loaded["windows"]]
        return lams, e_list, float(kt), skip_val

    if not qfep_inp.is_file():
        raise FileNotFoundError(f"Neither energies.npz nor qfep.inp found in {rep_path}")
    nstates, kt, skip, files = parse_qfep_inp(qfep_inp)
    lams_rows: list[np.ndarray] = []
    e_list = []
    for fname in files:
        en_path = rep_path / fname
        if not en_path.is_file():
            raise FileNotFoundError(f"Missing energy file {en_path} and no energies.npz archive")
        lam, e = read_en(en_path, nstates)
        if lam is None or e is None:
            raise ValueError(f"Empty or corrupt energy file {en_path}")
        lams_rows.append(lam)
        e_list.append(e)
    return np.vstack(lams_rows).astype(np.float64), e_list, float(kt), int(skip)


def _normalize_lambdas_and_energies(
    lams: Sequence[float] | Sequence[Sequence[float]] | np.ndarray,
    E: Sequence[np.ndarray] | np.ndarray,
) -> tuple[np.ndarray, list[np.ndarray]]:
    lams_arr = np.asarray(lams, dtype=np.float64)
    if lams_arr.ndim == 1:
        lams_2d = np.column_stack([lams_arr, 1.0 - lams_arr])
    elif lams_arr.ndim == 2:
        lams_2d = lams_arr
    else:
        raise ValueError(f"lams must be 1D or 2D, got shape {lams_arr.shape}")

    k_states, n_states = lams_2d.shape
    if k_states < 2:
        raise ValueError(f"Need at least 2 lambda windows, got {k_states}")

    if isinstance(E, np.ndarray) and E.ndim == 3:
        if E.shape[0] != k_states or E.shape[2] != n_states:
            raise ValueError(
                f"E shape {E.shape} does not match lams shape {lams_2d.shape}"
            )
        e_list = []
        for idx in range(k_states):
            rows = E[idx]
            valid = np.all(np.isfinite(rows), axis=1)
            arr = np.asarray(rows[valid], dtype=np.float64)
            if arr.shape[0] == 0:
                raise ValueError(f"Window {idx} has zero finite energy frames")
            e_list.append(arr)
    else:
        if len(E) != k_states:
            raise ValueError(f"len(E)={len(E)} does not match len(lams)={k_states}")
        e_list = []
        for idx, blk in enumerate(E):
            arr = np.asarray(blk, dtype=np.float64)
            if arr.ndim != 2 or arr.shape[1] != n_states:
                raise ValueError(
                    f"Window {idx} energy block must have shape (N_k, {n_states}), got {arr.shape}"
                )
            if arr.shape[0] == 0:
                raise ValueError(f"Window {idx} has zero energy frames")
            e_list.append(arr)

    return lams_2d, e_list


def bar_many(pairs: Sequence[tuple[np.ndarray, np.ndarray]], beta: float) -> np.ndarray:
    """Vectorised Bennett Acceptance Ratio (BAR) dF across window pairs."""
    p = len(pairs)
    nf = np.array([len(f) for f, _ in pairs], float)
    nr = np.array([len(r) for _, r in pairs], float)
    width = int(max(nf.max(), nr.max()))
    wf = np.full((p, width), np.nan)
    wr = np.full((p, width), np.nan)
    for i, (f, r) in enumerate(pairs):
        wf[i, : len(f)] = f
        wr[i, : len(r)] = r
    mf, mr = np.isfinite(wf), np.isfinite(wr)
    wf0, wr0 = np.where(mf, wf, 0.0), np.where(mr, wr, 0.0)
    m = np.log(nf / nr)[:, None]
    lo = np.minimum(np.nanmin(wf, 1), np.nanmin(-wr, 1)) - 50.0
    hi = np.maximum(np.nanmax(wf, 1), np.nanmax(-wr, 1)) + 50.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)[:, None]
        left = np.where(mf, expit(-(m + beta * (wf0 - mid))), 0.0).sum(1)
        right = np.where(mr, expit(-(-m + beta * (wr0 + mid))), 0.0).sum(1)
        up = left - right > 0
        hi = np.where(up, mid[:, 0], hi)
        lo = np.where(up, lo, mid[:, 0])
    return 0.5 * (lo + hi)


def zwanzig(w: np.ndarray, beta: float) -> float:
    w_arr = np.asarray(w, dtype=float)
    return float(-(logsumexp(-beta * w_arr) - math.log(w_arr.size)) / beta)


def orientation_sign(lams: np.ndarray) -> float:
    """Return +1 if state-1 lambda runs 1 -> 0 (QligFEP reported direction), else -1."""
    lams_arr = np.asarray(lams, dtype=np.float64)
    first = float(lams_arr[0, 0]) if lams_arr.ndim == 2 else float(lams_arr[0])
    last = float(lams_arr[-1, 0]) if lams_arr.ndim == 2 else float(lams_arr[-1])
    return 1.0 if first >= last else -1.0


def bar_dg(
    lams: Sequence[float] | Sequence[Sequence[float]] | np.ndarray,
    E: Sequence[np.ndarray] | np.ndarray,
    kT: float,
) -> tuple[float, float]:
    """Compute cumulative neighbour-pair BAR dG and asymptotic SEM from ``lams[0]`` to ``lams[-1]``."""
    if kT <= 0 or not np.isfinite(kT):
        raise ValueError(f"kT must be positive, got {kT}")
    lams_2d, e_list = _normalize_lambdas_and_energies(lams, E)
    temperature = float(kT) / KB_KCAL
    dg_sum = 0.0
    var_sum = 0.0
    for idx in range(lams_2d.shape[0] - 1):
        dl = lams_2d[idx + 1] - lams_2d[idx]
        w_fwd = e_list[idx] @ dl
        w_rev = -(e_list[idx + 1] @ dl)
        dg_ij, err_ij = solve_bar(w_fwd, w_rev, temperature=temperature)
        dg_sum += dg_ij
        var_sum += err_ij**2
    return float(dg_sum), float(math.sqrt(var_sum))


def mbar_profile(
    lams: Sequence[float] | Sequence[Sequence[float]] | np.ndarray,
    E: Sequence[np.ndarray] | np.ndarray,
    kT: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build ``u_kn`` and solve multi-state MBAR via :func:`QligFEP.qabfe.analysis.solve_mbar`."""
    if kT <= 0 or not np.isfinite(kT):
        raise ValueError(f"kT must be positive, got {kT}")
    lams_2d, e_list = _normalize_lambdas_and_energies(lams, E)
    n_k = np.asarray([blk.shape[0] for blk in e_list], dtype=np.int64)
    e_all = np.vstack(e_list)  # (N_tot, n_states)
    u_kn = lams_2d @ e_all.T  # (K, N_tot) in kcal/mol
    temperature = float(kT) / KB_KCAL
    return solve_mbar(u_kn, n_k, temperature=temperature)


def mbar_dg(
    lams: Sequence[float] | Sequence[Sequence[float]] | np.ndarray,
    E: Sequence[np.ndarray] | np.ndarray,
    kT: float,
) -> tuple[float, float]:
    """Compute MBAR free energy difference and uncertainty from ``lams[0]`` to ``lams[-1]``."""
    f_k, df_k, _ = mbar_profile(lams, E, kT)
    return float(f_k[-1]), float(df_k[-1])


def detect_equilibration(
    x: np.ndarray,
    min_samples: int = 10,
) -> tuple[int, float, float]:
    """Automated equilibration detection (Chodera 2016) maximizing ``N_eff = (N - t0) / g``.

    Reuses :func:`QligFEP.qabfe.analysis.statistical_inefficiency` to avoid any
    ``pymbar`` dependency.

    Returns:
        ``(t0, g, n_eff)`` where ``t0`` is the number of initial frames to discard,
        ``g`` is the statistical inefficiency of ``x[t0:]``, and ``n_eff`` is the
        effective number of uncorrelated samples ``(len(x) - t0) / g``.
    """
    arr = np.asarray(x, dtype=np.float64).ravel()
    n = arr.size
    if n < 4:
        return 0, 1.0, float(n)
    min_prod = min(max(4, min_samples), max(4, n // 5))
    max_t0 = n - min_prod
    if max_t0 <= 0:
        g0 = statistical_inefficiency(arr)
        return 0, float(g0), float(n / g0)

    if max_t0 <= 250:
        candidates = list(range(0, max_t0 + 1))
    else:
        step = max(1, max_t0 // 100)
        candidates = list(range(0, max_t0 + 1, step))
        if candidates[-1] != max_t0:
            candidates.append(max_t0)

    best_t0 = 0
    best_g = 1.0
    best_neff = -1.0

    def _eval(t0: int) -> tuple[float, float]:
        g_val = statistical_inefficiency(arr[t0:])
        neff_val = float(n - t0) / g_val
        return g_val, neff_val

    for t0 in candidates:
        g_val, neff_val = _eval(t0)
        if neff_val > best_neff + 1e-12:
            best_t0, best_g, best_neff = t0, g_val, neff_val

    if max_t0 > 250:
        step = max(1, max_t0 // 100)
        lo = max(0, best_t0 - step)
        hi = min(max_t0, best_t0 + step)
        for t0 in range(lo, hi + 1):
            g_val, neff_val = _eval(t0)
            if neff_val > best_neff + 1e-12 or (
                abs(neff_val - best_neff) <= 1e-12 and t0 < best_t0
            ):
                best_t0, best_g, best_neff = t0, g_val, neff_val

    return int(best_t0), float(best_g), float(best_neff)


def window_autocorrelation_summary(
    lams: np.ndarray,
    E_raw: Sequence[np.ndarray],
    fixed_skip: int = 100,
) -> list[dict[str, Any]]:
    """Compute per-window ``g(dE)`` and auto-equilibration ``t0`` vs fixed skip."""
    lams_2d = np.asarray(lams, dtype=np.float64)
    if lams_2d.ndim == 1:
        lams_2d = np.column_stack([lams_2d, 1.0 - lams_2d])
    rows: list[dict[str, Any]] = []
    for idx, blk in enumerate(E_raw):
        arr = np.asarray(blk, dtype=np.float64)
        de = arr[:, 0] - arr[:, 1] if arr.shape[1] >= 2 else arr[:, 0]
        n_raw = int(de.size)
        t0_auto, g_auto, n_eff_auto = detect_equilibration(de)
        if n_raw > fixed_skip + 3:
            de_fixed = de[fixed_skip:]
            g_fixed = float(statistical_inefficiency(de_fixed))
            n_eff_fixed = float(de_fixed.size) / g_fixed
        else:
            g_fixed = float("nan")
            n_eff_fixed = float("nan")
        rows.append(
            {
                "window": idx + 1,
                "lambda_1": float(lams_2d[idx, 0]),
                "n_raw": n_raw,
                "fixed_skip": int(fixed_skip),
                "g_fixed": g_fixed,
                "n_eff_fixed": n_eff_fixed,
                "t0_auto": int(t0_auto),
                "g_auto": float(g_auto),
                "n_eff_auto": float(n_eff_auto),
            }
        )
    return rows


def thin_indices(n_windows: int, stride: int) -> list[int]:
    """Return thinned window indices keeping both endpoints ``0`` and ``n_windows - 1``."""
    if n_windows < 2:
        raise ValueError(f"n_windows must be >= 2, got {n_windows}")
    if stride < 1:
        raise ValueError(f"stride must be >= 1, got {stride}")
    idx = list(range(0, n_windows, stride))
    if idx[-1] != n_windows - 1:
        idx.append(n_windows - 1)
    return idx


def thin_replicates_dg(
    replicates: Sequence[tuple[np.ndarray, Sequence[np.ndarray], float]],
    strides: Sequence[int] = (1, 2, 3, 4),
) -> list[dict[str, Any]]:
    """Recompute BAR and MBAR dG and inter-replicate SD/SEM across window-thinning strides.

    Args:
        replicates: Sequence of ``(lams, E_windows, kT)`` for each replicate.
        strides: Stride values to evaluate (``1`` = all windows, ``2`` = every 2nd, etc.).
    """
    if not replicates:
        return []
    out: list[dict[str, Any]] = []
    for stride in strides:
        bar_vals: list[float] = []
        mbar_vals: list[float] = []
        n_win_used: int | None = None
        for lams, e_wins, kt in replicates:
            lams_2d, e_list = _normalize_lambdas_and_energies(lams, e_wins)
            idx = thin_indices(lams_2d.shape[0], stride)
            if len(idx) < 2:
                continue
            n_win_used = len(idx)
            sub_lams = lams_2d[idx]
            sub_e = [e_list[i] for i in idx]
            sign = orientation_sign(sub_lams)
            dg_b, _ = bar_dg(sub_lams, sub_e, kt)
            dg_m, _ = mbar_dg(sub_lams, sub_e, kt)
            bar_vals.append(sign * dg_b)
            mbar_vals.append(sign * dg_m)

        if n_win_used is None:
            continue
        b_arr = np.asarray(bar_vals, dtype=np.float64)
        m_arr = np.asarray(mbar_vals, dtype=np.float64)
        n_rep = b_arr.size
        out.append(
            {
                "stride": int(stride),
                "n_windows": int(n_win_used),
                "n_replicates": int(n_rep),
                "dG_bar_mean": float(np.mean(b_arr)),
                "dG_bar_sd": float(np.std(b_arr, ddof=1)) if n_rep > 1 else float("nan"),
                "dG_bar_sem": float(np.std(b_arr, ddof=1) / math.sqrt(n_rep))
                if n_rep > 1
                else float("nan"),
                "dG_mbar_mean": float(np.mean(m_arr)),
                "dG_mbar_sd": float(np.std(m_arr, ddof=1)) if n_rep > 1 else float("nan"),
                "dG_mbar_sem": float(np.std(m_arr, ddof=1) / math.sqrt(n_rep))
                if n_rep > 1
                else float("nan"),
                "bar_per_rep": bar_vals,
                "mbar_per_rep": mbar_vals,
            }
        )
    return out
