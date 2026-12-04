"""Shared free-energy estimators, raw `.en` / `energies.npz` I/O, and equilibration helpers.

:func:`compute_replicate_dg` is the single entry point that every consumer (GUI,
convergence analysis, CLI) should use to recompute one replicate's free energy. It
detects whether the replicate's Hamiltonian is linear in lambda and routes:

* **linear** (Q6 ``.en``, ``energies.npz``): work between neighbouring windows is
  ``E @ dλ`` from the per-state energies (``bar_linear`` / ``mbar_linear``, identical
  to :func:`bar_dg` / :func:`mbar_dg`);
* **nonlinear** (soft-core ``gapsys`` / ``beutler``): the measured foreign work
  ``W_k = H(λ_target) - H(λ_source)`` of the same frames (``foreign_bar``, matching
  :func:`QligFEP.analyze_fhe.analyze_fhe`). MBAR (``foreign_mbar``) is offered only
  when every window carries foreign work to every window of the grid. ``SUM_k``-based
  reconstruction is never used for nonlinear runs.
"""

from __future__ import annotations

import json
import math
import os
import struct
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from scipy.special import expit, logsumexp

from . import analyze_fhe as _fhe
from .logger import logger
class IncompleteReplicateError(FileNotFoundError):
    """A required lambda window (run label or endpoint) is missing from a replicate."""


class UnsupportedHamiltonianError(ValueError):
    """The requested analysis is not valid for the replicate's Hamiltonian."""


def check_endpoints(lambdas: np.ndarray, *, source: str | Path = "replicate") -> None:
    """Raise :class:`IncompleteReplicateError` unless both two-state endpoints are present."""
    lams = np.asarray(lambdas, dtype=np.float64)
    if lams.ndim != 2 or lams.shape[1] != 2:
        return
    lam1 = lams[:, 0]
    missing = [
        label for label, val in (("lambda_1=1 (state 1)", 1.0), ("lambda_1=0 (state 2)", 0.0))
        if not np.any(np.abs(lam1 - val) <= 1e-9)
    ]
    if missing:
        raise IncompleteReplicateError(f"{source}: missing endpoint window(s) {', '.join(missing)}")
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
    """Consolidate per-window Q ``.en`` files into ``energies.npz``.

    Stores ``lambdas`` (``(W, S)`` float64), ``EQtot`` (``(W, F_max, S)`` float64,
    unskipped so equilibration methods can inspect all frames), ``N_k`` (``(W,)``
    int64), plus ``kT``, ``skip``, and ``files`` metadata.

    Returns the written path, or ``None`` if neither valid ``.en`` frames nor a
    files are present.
    """
    rep_path = Path(rep_dir)
    qfep_inp = rep_path / "qfep.inp"

    nstates: int | None = None
    kt: float | None = None
    skip: int | None = None
    files: list[str] = []
    if qfep_inp.is_file():
        try:
            nstates, kt, skip, files = parse_qfep_inp(qfep_inp)
        except (OSError, ValueError, IndexError):
            files = []

    parsed: list[tuple[np.ndarray, np.ndarray]] = []
    valid_files: list[str] = []
    if nstates is not None and files:
        for fname in files:
            en_path = rep_path / fname
            if not en_path.is_file():
                break
            lam, e = read_en(en_path, nstates)
            if lam is None or e is None:
                break
            parsed.append((lam, e))
            valid_files.append(fname)
        if len(parsed) != len(files):
            # Never archive a partial window set: a missing/corrupt window must stay visible.
            parsed, valid_files = [], []

    if not parsed or nstates is None or kt is None:
        return None
    skip_val = 100 if skip is None else int(skip)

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
        skip=np.int64(skip_val),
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


def replicate_hamiltonian(rep_dir: str | Path) -> str | None:
    """Return ``"nonlinear"``, ``"linear"`` or ``None`` (no energy data) for a replicate directory.

    Nonlinear (soft-core ``gapsys``/``beutler``) runs are recognised from ``*.fhe`` sidecars,
    a ``foreign_bar.json``, or a ``*.fep`` (in the replicate or the shared ``inputfiles``)
    declaring a nonlinear ``softcore_method``.
    """
    rep_path = Path(rep_dir)
    if any(rep_path.glob("*.fhe")) or (rep_path / "foreign_bar.json").is_file():
        return "nonlinear"
    for inputs in (rep_path, rep_path.parent.parent.parent / "inputfiles"):
        try:
            feps = list(inputs.glob("*.fep"))
        except OSError:
            feps = []
        for fep in feps:
            try:
                lines = fep.read_text(errors="replace").splitlines()
            except OSError:
                continue
            for line in lines:
                toks = line.split("!")[0].split()
                if len(toks) >= 2 and toks[0].lower() == "softcore_method" and toks[1].lower() in (
                    "gapsys",
                    "beutler",
                ):
                    return "nonlinear"
    if (
        (rep_path / "energies.npz").is_file()
        or (rep_path / "qfep.inp").is_file()
        or any(rep_path.glob("*.en"))
    ):
        return "linear"
    return None


def load_replicate_windows(
    rep_dir: str | Path,
) -> tuple[np.ndarray, list[np.ndarray], float, int]:
    """Load raw (unskipped) ``(lambdas, E_list, kT, skip)`` from ``energies.npz`` or ``*.en``.

    Only valid for Hamiltonians linear in lambda. Raises
    :class:`UnsupportedHamiltonianError` for nonlinear soft-core replicates (use
    :func:`compute_replicate_dg`) and :class:`IncompleteReplicateError` when a window listed
    in ``qfep.inp`` or a two-state endpoint is missing. Windows are matched by identity;
    there is no fallback to an unordered window set.
    """
    rep_path = Path(rep_dir)
    npz_path = rep_path / "energies.npz"
    qfep_inp = rep_path / "qfep.inp"

    if replicate_hamiltonian(rep_path) == "nonlinear":
        raise UnsupportedHamiltonianError(
            f"{rep_path}: nonlinear soft-core replicate; SUM_k/E·dλ work reconstruction is "
            "invalid, use estimators.compute_replicate_dg (measured foreign work)"
        )

    if npz_path.is_file():
        loaded = load_energies_npz(npz_path)
        kt = loaded["kT"]
        skip = loaded["skip"]
        q_files: list[str] = []
        if qfep_inp.is_file():
            _, q_kt, q_skip, q_files = parse_qfep_inp(qfep_inp)
            kt = q_kt if kt is None else kt
            skip = q_skip if skip is None else skip
        if kt is None:
            raise ValueError(f"{npz_path}: missing kT metadata and no qfep.inp found")
        skip_val = 0 if skip is None else int(skip)
        lams = loaded["lambdas"]
        e_list = [e for _, e in loaded["windows"]]
        if q_files and loaded["files"]:
            have = [Path(f).stem for f in loaded["files"]]
            want = [Path(f).stem for f in q_files]
            if have != want:
                missing = [w for w in want if w not in have]
                raise IncompleteReplicateError(
                    f"{npz_path}: windows {have} do not match qfep.inp {want}"
                    + (f" (missing {missing})" if missing else "")
                )
        check_endpoints(lams, source=npz_path)
        return lams, e_list, float(kt), skip_val

    if not qfep_inp.is_file():
        raise FileNotFoundError(
            f"Neither energies.npz nor qfep.inp found in {rep_path}"
        )
    nstates, kt, skip, files = parse_qfep_inp(qfep_inp)
    lams_rows: list[np.ndarray] = []
    e_list = []
    for fname in files:
        en_path = rep_path / fname
        if not en_path.is_file():
            raise IncompleteReplicateError(
                f"Missing energy file {en_path} and no energies.npz archive"
            )
        lam, e = read_en(en_path, nstates)
        if lam is None or e is None:
            raise ValueError(f"Empty or corrupt energy file {en_path}")
        lams_rows.append(lam)
        e_list.append(e)
    if not lams_rows:
        raise IncompleteReplicateError(f"{qfep_inp}: lists no energy files")
    lams_out = np.vstack(lams_rows).astype(np.float64)
    check_endpoints(lams_out, source=qfep_inp)
    return lams_out, e_list, float(kt), int(skip)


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
    series: Sequence[np.ndarray] | None = None,
) -> list[dict[str, Any]]:
    """Compute per-window ``g(dE)`` and auto-equilibration ``t0`` vs fixed skip.

    ``series`` optionally supplies the per-window scalar series directly (e.g. measured
    foreign work for nonlinear runs, see :func:`replicate_equilibration_series`); by
    default ``E_1 - E_2`` is used.
    """
    lams_2d = np.asarray(lams, dtype=np.float64)
    if lams_2d.ndim == 1:
        lams_2d = np.column_stack([lams_2d, 1.0 - lams_2d])
    rows: list[dict[str, Any]] = []
    blocks = series if series is not None else E_raw
    for idx, blk in enumerate(blocks):
        arr = np.asarray(blk, dtype=np.float64)
        if series is not None:
            de = arr.ravel()
        else:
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



# ---------------------------------------------------------------------------
# Shared replicate analysis, routed by Hamiltonian (linear vs nonlinear in λ)
# ---------------------------------------------------------------------------

DEFAULT_SKIP = 100
# A neighbour pair whose mean Fermi acceptance (either direction) falls below this has
# effectively no phase-space overlap: the point estimate is not trustworthy.
NO_OVERLAP_ACCEPTANCE = 1e-6
# Legacy rule shared by analyze_FEP / analyze_resfep / GUI: need > skip + 2 frames.
MIN_FRAMES_AFTER_TRIM = 3
ESTIMATOR_ALIASES = {
    "bar": "bar",
    "pybar": "bar",
    "bar_python": "bar",
    "bar_qfep": "bar",
    "mbar": "mbar",
}


@dataclass
class WindowBlock:
    """Frames of one run at a window's source lambda (a window may hold several runs)."""

    label: str
    n_frames: int
    energies: np.ndarray | None = None  # linear: (n, n_states) per-state energies (EQtot / SUM_k)
    targets: np.ndarray | None = None  # nonlinear: (M,) target lambda_2 values
    works: np.ndarray | None = None  # nonlinear: (n, M) measured H(target) - H(source), kcal/mol

    def target_column(self, target_lambda2: float) -> int | None:
        if self.targets is None:
            return None
        hits = np.flatnonzero(np.isclose(self.targets, target_lambda2, atol=_fhe.LAMBDA_ATOL, rtol=0.0))
        return int(hits[0]) if hits.size == 1 else None


@dataclass
class ReplicateData:
    """Raw (untrimmed) windows of one replicate plus the metadata needed to analyse it.

    ``lambdas`` and ``blocks`` are in analysis order: for linear data the order of
    ``qfep.inp`` / the archive (the reported sign is :attr:`sign`); for nonlinear data
    ascending ``lambda_2`` (= state-1 lambda 1 -> 0, the reported direction).
    """

    rep_dir: Path
    hamiltonian: str  # "linear" | "nonlinear"
    source: str  # "en" | "npz" | "fhe"
    temperature: float
    kT: float
    skip: int
    lambdas: np.ndarray
    blocks: list[list[WindowBlock]]
    softcore_method: str | None = None
    softcore_parameters: tuple[float, ...] | None = None
    labels: list[str] = field(default_factory=list)
    temperature_assumed: bool = False

    @property
    def n_windows(self) -> int:
        return int(self.lambdas.shape[0])

    @property
    def sign(self) -> float:
        return orientation_sign(self.lambdas)

    @property
    def beta(self) -> float:
        return 1.0 / self.kT


def _read_foreign_bar_meta(rep_path: Path) -> tuple[float | None, int | None]:
    """Return ``(temperature_K, skip)`` recorded in a replicate's ``foreign_bar.json``."""
    path = rep_path / "foreign_bar.json"
    if not path.is_file():
        return None, None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None, None
    temp = data.get("temperature_K")
    sel = data.get("frame_selection") or {}
    skip = sel.get("skip") if isinstance(sel, dict) else None
    try:
        temp_f = float(temp) if temp is not None else None
    except (TypeError, ValueError):
        temp_f = None
    if temp_f is not None and not (math.isfinite(temp_f) and temp_f > 0):
        temp_f = None
    skip_i = int(skip) if isinstance(skip, (int, float)) and not isinstance(skip, bool) and skip >= 0 else None
    return temp_f, skip_i


def _folder_temperature(rep_path: Path) -> float | None:
    try:
        val = float(rep_path.parent.name)
    except ValueError:
        return None
    return val if math.isfinite(val) and val > 0 else None


def _load_linear_data(rep_path: Path, temperature: float | None, skip: int | None) -> ReplicateData:
    lams, e_list, kt_meta, skip_meta = load_replicate_windows(rep_path)
    source = "npz" if (rep_path / "energies.npz").is_file() else "en"
    if temperature is not None:
        temp = float(temperature)
        kt = float(KB_KCAL * temp)
    else:
        kt = float(kt_meta)
        temp = kt / KB_KCAL
    labels = [f"window_{i + 1}" for i in range(len(e_list))]
    blocks = [[WindowBlock(label=labels[i], n_frames=int(e.shape[0]), energies=e)] for i, e in enumerate(e_list)]
    return ReplicateData(
        rep_dir=rep_path,
        hamiltonian="linear",
        source=source,
        temperature=temp,
        kT=kt,
        skip=int(skip_meta if skip is None else skip),
        lambdas=np.asarray(lams, dtype=np.float64),
        blocks=blocks,
        labels=labels,
    )


def _load_nonlinear_data(rep_path: Path, temperature: float | None, skip: int | None) -> ReplicateData:
    qfep_inp = rep_path / "qfep.inp"
    q_kt: float | None = None
    q_skip: int | None = None
    run_order: list[str] | None = None
    if qfep_inp.is_file():
        try:
            _, q_kt, q_skip, run_order = parse_qfep_inp(qfep_inp)
        except (OSError, ValueError, IndexError):
            q_kt, q_skip, run_order = None, None, None
        run_order = run_order or None

    # (label, lambdas, targets, works, method, params)
    samples: list[tuple[str, np.ndarray, np.ndarray, np.ndarray, str | None, tuple | None]] = []
    if any(rep_path.glob("*.fhe")):
        by_stem: dict[str, Path] = {}
        for path in sorted(rep_path.glob("*.fhe")):
            stem = path.name[: -len(".fhe")]
            by_stem[Path(stem).stem if stem.endswith(".en") else stem] = path
        if run_order is not None:
            missing = [Path(n).stem for n in run_order if Path(n).stem not in by_stem]
            if missing:
                raise IncompleteReplicateError(
                    f"{rep_path}: foreign-work sidecar(s) missing for run(s) {missing}"
                )
            paths = [by_stem[Path(n).stem] for n in run_order]
        else:
            paths = list(by_stem.values())
        for path in paths:
            s = _fhe.read_fhe(path)
            works = np.column_stack([s.work_to(float(t)) for t in s.targets])
            samples.append(
                (
                    path.stem,
                    np.asarray([s.source_lambda1, s.source_lambda2], dtype=np.float64),
                    np.asarray(s.targets, dtype=np.float64),
                    works,
                    s.method,
                    s.softcore_parameters,
                )
            )
        source = "fhe"
    else:
        raise UnsupportedHamiltonianError(
            f"{rep_path}: nonlinear soft-core replicate without measured foreign work "
            "(no *.fhe sidecars); linear SUM_k/dλ reconstruction is invalid"
        )

    if not samples:
        raise IncompleteReplicateError(f"{rep_path}: no foreign-work windows")
    meta = {(m, p) for *_, m, p in samples}
    if len(meta) > 1:
        raise UnsupportedHamiltonianError(
            f"{rep_path}: cannot combine different soft-core methods/parameters {sorted(map(str, meta))}"
        )

    lam_clusters: list[float] = []
    grouped: dict[int, list[tuple]] = {}
    for smp in samples:
        lam_val = float(smp[1][1])
        idx = next(
            (i for i, existing in enumerate(lam_clusters) if abs(lam_val - existing) <= _fhe.LAMBDA_ATOL),
            None,
        )
        if idx is None:
            idx = len(lam_clusters)
            lam_clusters.append(lam_val)
        grouped.setdefault(idx, []).append(smp)
    ordered_clusters = sorted(grouped.items(), key=lambda kv: lam_clusters[kv[0]])
    keys = [lam_clusters[idx] for idx, _ in ordered_clusters]
    lambdas = np.vstack([np.asarray(items[0][1], dtype=np.float64) for _, items in ordered_clusters])
    key_arr = np.asarray(keys, dtype=np.float64)

    for smp in samples:
        for t in smp[2]:
            if not np.any(np.isclose(key_arr, float(t), atol=_fhe.LAMBDA_ATOL, rtol=0.0)):
                raise IncompleteReplicateError(
                    f"{rep_path}: run {smp[0]} has foreign work to lambda_2={float(t):g} but that "
                    "window is missing"
                )
    check_endpoints(lambdas, source=rep_path)

    blocks: list[list[WindowBlock]] = []
    for _, items in ordered_clusters:
        blocks.append(
            [
                WindowBlock(
                    label=str(smp[0]),
                    n_frames=int(np.asarray(smp[3]).shape[0]),
                    targets=np.asarray(smp[2], dtype=np.float64),
                    works=np.asarray(smp[3], dtype=np.float64),
                )
                for smp in items
            ]
        )
    for i, k in enumerate(keys):
        neighbours = [keys[j] for j in (i - 1, i + 1) if 0 <= j < len(keys)]
        for blk in blocks[i]:
            for nb in neighbours:
                if blk.target_column(nb) is None:
                    raise UnsupportedHamiltonianError(
                        f"{rep_path}: run {blk.label} (lambda_2={k:g}) has no foreign work to the "
                        f"adjacent window lambda_2={nb:g}; adjacent BAR is impossible"
                    )

    fb_temp, fb_skip = _read_foreign_bar_meta(rep_path)
    temp_assumed = False
    if temperature is not None:
        temp = float(temperature)
    elif q_kt is not None and q_kt > 0:
        temp = float(q_kt) / KB_KCAL
    else:
        resolved_temp = _folder_temperature(rep_path) or fb_temp
        if resolved_temp is not None:
            temp = resolved_temp
        else:
            temp = 298.0
            temp_assumed = True
            msg = (
                f"{rep_path}: temperature not found in .fhe headers, folder path, or foreign_bar metadata; "
                "assuming 298.0 K (pass temperature=... explicitly to suppress)"
            )
            logger.warning(msg)
            warnings.warn(msg, UserWarning, stacklevel=2)
    if skip is not None:
        skip_val = int(skip)
    elif q_skip is not None:
        skip_val = int(q_skip)
    elif fb_skip is not None:
        skip_val = int(fb_skip)
    else:
        skip_val = DEFAULT_SKIP
    method, params = next(iter(meta))
    return ReplicateData(
        rep_dir=rep_path,
        hamiltonian="nonlinear",
        source=source,
        temperature=float(temp),
        kT=float(_fhe.KB_KCAL * temp),  # same Boltzmann constant as analyze_fhe
        skip=skip_val,
        lambdas=lambdas,
        blocks=blocks,
        softcore_method=method,
        softcore_parameters=params,
        labels=["+".join(b.label for b in win) for win in blocks],
        temperature_assumed=temp_assumed,
    )


def load_replicate_data(
    rep_dir: str | Path,
    *,
    temperature: float | None = None,
    skip: int | None = None,
) -> ReplicateData:
    """Load one replicate's raw windows, routed by Hamiltonian.

    Raises:
        IncompleteReplicateError: no energy data, or a required window/endpoint is missing.
        UnsupportedHamiltonianError: a nonlinear run without usable measured foreign work.
        ValueError: malformed/corrupt energy data.
    """
    rep_path = Path(rep_dir)
    ham = replicate_hamiltonian(rep_path)
    if ham is None:
        raise IncompleteReplicateError(f"{rep_path}: no energy data (energies.npz, *.en, *.fhe)")
    if ham == "linear":
        return _load_linear_data(rep_path, temperature, skip)
    return _load_nonlinear_data(rep_path, temperature, skip)


def replicate_equilibration_series(data: ReplicateData, window: int, block: int = 0) -> np.ndarray:
    """Scalar per-frame series used for automated equilibration detection of one run.

    Linear: ``E_1 - E_2`` (as before). Nonlinear: the mean measured work to the adjacent
    window(s) actually used by BAR.
    """
    blk = data.blocks[window][block]
    if data.hamiltonian == "linear":
        arr = blk.energies
        assert arr is not None
        return arr[:, 0] - arr[:, 1] if arr.shape[1] >= 2 else arr[:, 0]
    assert blk.works is not None
    keys = [float(data.lambdas[j, 1]) for j in (window - 1, window + 1) if 0 <= j < data.n_windows]
    cols = [c for c in (blk.target_column(k) for k in keys) if c is not None]
    if not cols:
        src = blk.target_column(float(data.lambdas[window, 1]))
        cols = [c for c in range(blk.works.shape[1]) if c != src] or [0]
    return blk.works[:, cols].mean(axis=1)


def replicate_trim_offsets(
    data: ReplicateData,
    *,
    skip: int | None = None,
    auto_equil: bool = False,
) -> list[list[int]]:
    """Per-run burn-in offsets ``t0[window][block]``.

    The same offset is applied to every work column of a run, so a window's forward and
    reverse samples always come from the same frames.
    """
    out: list[list[int]] = []
    for w, win in enumerate(data.blocks):
        row: list[int] = []
        for b, _blk in enumerate(win):
            if auto_equil:
                t0, _, _ = detect_equilibration(replicate_equilibration_series(data, w, b))
            else:
                t0 = data.skip if skip is None else int(skip)
            row.append(int(t0))
        out.append(row)
    return out


def _select_frames(arr: np.ndarray, t0: int, frac: tuple[float, float]) -> np.ndarray:
    kept = arr[t0:]
    n = kept.shape[0]
    lo = int(frac[0] * n)
    hi = max(int(frac[1] * n), lo + 2)
    return kept[lo:hi]


def replicate_adjacent_works(
    data: ReplicateData,
    t0s: Sequence[Sequence[int]],
    frac: tuple[float, float] = (0.0, 1.0),
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Forward/reverse works ``(w_fwd, w_rev)`` for each neighbour pair in analysis order.

    Linear: ``E_i @ dλ`` / ``-(E_{i+1} @ dλ)``. Nonlinear: measured ``W_i(λ_{i+1})`` /
    ``W_{i+1}(λ_i)``; never reconstructed from ``SUM_k``.
    """
    pairs: list[tuple[np.ndarray, np.ndarray]] = []
    for i in range(data.n_windows - 1):
        if data.hamiltonian == "linear":
            e0 = _select_frames(data.blocks[i][0].energies, t0s[i][0], frac)  # type: ignore[arg-type]
            e1 = _select_frames(data.blocks[i + 1][0].energies, t0s[i + 1][0], frac)  # type: ignore[arg-type]
            dl = data.lambdas[i + 1] - data.lambdas[i]
            pairs.append((e0 @ dl, -(e1 @ dl)))
            continue
        lam_i = float(data.lambdas[i, 1])
        lam_j = float(data.lambdas[i + 1, 1])
        fwd = []
        for b, blk in enumerate(data.blocks[i]):
            col = blk.target_column(lam_j)
            assert col is not None and blk.works is not None
            fwd.append(_select_frames(blk.works, t0s[i][b], frac)[:, col])
        rev = []
        for b, blk in enumerate(data.blocks[i + 1]):
            col = blk.target_column(lam_i)
            assert col is not None and blk.works is not None
            rev.append(_select_frames(blk.works, t0s[i + 1][b], frac)[:, col])
        pairs.append((np.concatenate(fwd), np.concatenate(rev)))
    return pairs


def _pair_acceptance(w_fwd: np.ndarray, w_rev: np.ndarray, dg: float, beta: float) -> float:
    count_offset = math.log(w_fwd.size / w_rev.size)
    wf = _fhe._fermi_weights(beta * (w_fwd - dg) + count_offset)
    wr = _fhe._fermi_weights(beta * (w_rev + dg) - count_offset)
    return float(min(wf.mean(), wr.mean()))


def _full_target_grid_missing(data: ReplicateData) -> list[str]:
    """Describe runs lacking foreign work to some window of the grid (empty = complete grid)."""
    keys = [float(v) for v in data.lambdas[:, 1]]
    out = []
    for win in data.blocks:
        for blk in win:
            missing = [k for k in keys if blk.target_column(k) is None]
            if missing:
                out.append(f"{blk.label} lacks lambda_2 {', '.join(f'{m:g}' for m in missing)}")
    return out


def replicate_estimate(
    data: ReplicateData,
    t0s: Sequence[Sequence[int]],
    *,
    estimator: str = "bar",
    frac: tuple[float, float] = (0.0, 1.0),
) -> dict[str, Any]:
    """Estimate dG for already-loaded data with given burn-in offsets and frame fraction.

    Returns ``dg`` / ``sem`` (reported direction; ``None`` unless ``status == "ok"``),
    ``status``, ``reason``, ``estimator_used``, ``frames_used`` (per window) and ``pairs``
    (per neighbour pair, analysis order: ``dg`` raw, ``sem``, ``acceptance``,
    ``lambda_from`` / ``lambda_to`` as state-1 lambda).
    """
    est = ESTIMATOR_ALIASES.get(str(estimator).lower())
    if est is None:
        raise ValueError(f"unknown estimator {estimator!r}; expected 'bar' or 'mbar'")
    nonlinear = data.hamiltonian == "nonlinear"
    used = {
        ("bar", False): "bar_linear",
        ("mbar", False): "mbar_linear",
        ("bar", True): "foreign_bar",
        ("mbar", True): "foreign_mbar",
    }[(est, nonlinear)]
    out: dict[str, Any] = {
        "dg": None,
        "sem": None,
        "status": "ok",
        "reason": None,
        "estimator_used": used,
        "frames_used": [],
        "pairs": [],
    }

    for w, win in enumerate(data.blocks):
        for b, blk in enumerate(win):
            if blk.n_frames - t0s[w][b] < MIN_FRAMES_AFTER_TRIM:
                out.update(
                    status="incomplete",
                    reason=(
                        f"window {w + 1} ({blk.label}): {blk.n_frames} frames, too few after "
                        f"discarding {t0s[w][b]} (need >= {MIN_FRAMES_AFTER_TRIM} remaining)"
                    ),
                    estimator_used=None,
                )
                return out
    out["frames_used"] = [
        int(sum(_select_frames(np.empty(blk.n_frames), t0s[w][b], frac).size for b, blk in enumerate(win)))
        for w, win in enumerate(data.blocks)
    ]
    sign = data.sign
    beta = data.beta

    if est == "mbar":
        if nonlinear:
            missing = _full_target_grid_missing(data)
            if missing:
                out.update(
                    status="unsupported",
                    estimator_used=None,
                    reason=(
                        "MBAR for a nonlinear Hamiltonian needs foreign energies from every window "
                        "to every window lambda (complete target grid); " + "; ".join(missing[:4])
                    ),
                )
                return out
            keys = [float(v) for v in data.lambdas[:, 1]]
            cols, n_k = [], []
            for w, win in enumerate(data.blocks):
                n_w = 0
                for b, blk in enumerate(win):
                    sel = _select_frames(blk.works, t0s[w][b], frac)  # type: ignore[arg-type]
                    cols.append(np.vstack([sel[:, blk.target_column(k)] for k in keys]))
                    n_w += sel.shape[0]
                n_k.append(n_w)
            u_kn = np.hstack(cols)  # (K, N_tot), kcal/mol relative to each sample's source H
            try:
                f_k, df_k, _ = solve_mbar(u_kn, np.asarray(n_k, dtype=np.int64), temperature=data.temperature)
                dg_raw, sem = float(f_k[-1]), float(df_k[-1])
                out["pairs"] = [
                    {"dg": float(f_k[i + 1] - f_k[i]), "sem": None, "acceptance": None}
                    for i in range(len(keys) - 1)
                ]
            except (ValueError, FloatingPointError, RuntimeError, np.linalg.LinAlgError) as exc:
                out.update(status="no_overlap", reason=f"MBAR failed: {exc}")
                return out
        else:
            e_wins = [
                _select_frames(win[0].energies, t0s[w][0], frac)  # type: ignore[arg-type]
                for w, win in enumerate(data.blocks)
            ]
            try:
                f_k, df_k, _ = mbar_profile(data.lambdas, e_wins, data.kT)
                dg_raw, sem = float(f_k[-1]), float(df_k[-1])
                out["pairs"] = [
                    {"dg": float(f_k[i + 1] - f_k[i]), "sem": None, "acceptance": None}
                    for i in range(data.n_windows - 1)
                ]
            except (ValueError, FloatingPointError, RuntimeError, np.linalg.LinAlgError) as exc:
                out.update(status="no_overlap", reason=f"MBAR failed: {exc}")
                return out
        if not (math.isfinite(dg_raw) and math.isfinite(sem)):
            out.update(status="no_overlap", reason="MBAR estimate or uncertainty is not finite")
            return out
        for i, p in enumerate(out["pairs"]):
            p["lambda_from"] = float(data.lambdas[i, 0])
            p["lambda_to"] = float(data.lambdas[i + 1, 0])
        out.update(dg=sign * dg_raw, sem=sem)
        return out

    works = replicate_adjacent_works(data, t0s, frac)
    dg_sum = 0.0
    var_sum = 0.0
    bad: list[str] = []
    pairs = []
    for i, (w_fwd, w_rev) in enumerate(works):
        try:
            if nonlinear:
                dg_ij = _fhe._bar_delta_f(w_fwd, w_rev, beta)
                c_off = math.log(w_fwd.size / w_rev.size)
                err_ij = _fhe._bar_sem_kcal(
                    _fhe._fermi_weights(beta * (w_fwd - dg_ij) + c_off),
                    _fhe._fermi_weights(beta * (w_rev + dg_ij) - c_off),
                    beta,
                    work_forward=w_fwd,
                    work_reverse=w_rev,
                )
            else:
                dg_ij, err_ij = solve_bar(w_fwd, w_rev, temperature=data.kT / KB_KCAL)
            acc = _pair_acceptance(w_fwd, w_rev, dg_ij, beta)
        except (ValueError, FloatingPointError, RuntimeError) as exc:
            dg_ij, err_ij, acc = float("nan"), float("nan"), 0.0
            bad.append(f"pair {i + 1}: BAR failed ({exc})")
        lam_from, lam_to = float(data.lambdas[i, 0]), float(data.lambdas[i + 1, 0])
        pairs.append(
            {
                "lambda_from": lam_from,
                "lambda_to": lam_to,
                "dg": float(dg_ij),
                "sem": float(err_ij),
                "acceptance": acc,
                "n_forward": int(w_fwd.size),
                "n_reverse": int(w_rev.size),
            }
        )
        if not (math.isfinite(dg_ij) and math.isfinite(err_ij)) or acc < NO_OVERLAP_ACCEPTANCE:
            if not bad or not bad[-1].startswith(f"pair {i + 1}:"):
                bad.append(
                    f"pair {i + 1} (lambda_1 {lam_from:g}->{lam_to:g}): acceptance {acc:.3g}, "
                    f"sem {err_ij:.3g}"
                )
        dg_sum += dg_ij
        var_sum += err_ij**2
    out["pairs"] = pairs
    if bad:
        out.update(status="no_overlap", reason="no phase-space overlap: " + "; ".join(bad[:4]))
        return out
    out.update(dg=float(sign * dg_sum), sem=float(math.sqrt(var_sum)))
    return out


def compute_replicate_dg(
    rep_dir: str | Path,
    *,
    estimator: str = "bar",
    temperature: float | None = None,
    skip: int | None = None,
    auto_equil: bool = False,
    frac: tuple[float, float] = (0.0, 1.0),
) -> dict[str, Any]:
    """Recompute one replicate's free energy, routed by Hamiltonian. Shared by GUI, convergence and CLI.

    Args:
        rep_dir: Replicate directory (``.../FEP<n>/<T>/<rep>``).
        estimator: ``"bar"`` or ``"mbar"`` (aliases ``"pybar"``, ``"bar_python"``, ``"bar_qfep"``).
        temperature: Kelvin. ``None``: ``qfep.inp`` kT, else numeric parent folder name, else
            ``foreign_bar.json`` ``temperature_K`` (nonlinear), else 298.0.
        skip: Burn-in frames discarded from the start of every run. ``None``: ``qfep.inp``
            skip, else ``foreign_bar.json`` ``frame_selection.skip`` (nonlinear), else 100.
        auto_equil: Replace ``skip`` with a per-run automated equilibration offset.
        frac: ``(a, b)`` fraction of each run's post-burn-in frames to use
            (``x[int(a*n):max(int(b*n), int(a*n)+2)]``), the same frames for forward and
            reverse samples of that run.

    Returns:
        dict with ``dg`` and ``sem`` (kcal/mol, reported direction state-1 lambda 1 -> 0;
        ``None`` unless ``status == "ok"``), ``estimator_used`` (``bar_linear`` /
        ``mbar_linear`` / ``foreign_bar`` / ``foreign_mbar`` / ``None``), ``hamiltonian``
        (``linear`` / ``nonlinear`` / ``None``), ``temperature`` (K used),
        ``n_frames_discarded`` (burn-in frames summed over runs), ``status``
        (``ok`` / ``unsupported`` / ``incomplete`` / ``no_overlap``), ``reason``, and extras
        ``n_windows``, ``frames_used``, ``source``, ``pairs``.

    Raises:
        ValueError: only for invalid arguments; data problems are reported via ``status``.
    """
    est = ESTIMATOR_ALIASES.get(str(estimator).lower())
    if est is None:
        raise ValueError(f"unknown estimator {estimator!r}; expected 'bar' or 'mbar'")
    if temperature is not None and not (math.isfinite(float(temperature)) and float(temperature) > 0):
        raise ValueError(f"temperature must be positive, got {temperature}")
    if skip is not None and int(skip) < 0:
        raise ValueError(f"skip must be non-negative, got {skip}")
    try:
        a, b = float(frac[0]), float(frac[1])
    except (TypeError, IndexError, ValueError) as exc:
        raise ValueError(f"frac must be a (start, end) pair, got {frac!r}") from exc
    if not (0.0 <= a < b <= 1.0):
        raise ValueError(f"frac must satisfy 0 <= start < end <= 1, got {frac!r}")

    rep_path = Path(rep_dir)
    result: dict[str, Any] = {
        "dg": None,
        "sem": None,
        "estimator_used": None,
        "hamiltonian": None,
        "temperature": float(temperature) if temperature is not None else None,
        "temperature_assumed": False,
        "n_frames_discarded": 0,
        "status": "incomplete",
        "reason": None,
        "n_windows": 0,
        "frames_used": [],
        "source": None,
        "pairs": [],
    }
    try:
        result["hamiltonian"] = replicate_hamiltonian(rep_path)
    except OSError:
        result["hamiltonian"] = None
    try:
        data = load_replicate_data(rep_path, temperature=temperature, skip=skip)
    except UnsupportedHamiltonianError as exc:
        result.update(status="unsupported", reason=str(exc))
        return result
    except IncompleteReplicateError as exc:
        result.update(status="incomplete", reason=str(exc))
        return result
    except (OSError, ValueError, KeyError, IndexError) as exc:
        result.update(status="incomplete", reason=f"unreadable energy data: {exc}")
        return result

    result.update(
        hamiltonian=data.hamiltonian,
        temperature=float(data.temperature),
        temperature_assumed=bool(data.temperature_assumed),
        n_windows=data.n_windows,
        source=data.source,
    )
    t0s = replicate_trim_offsets(data, auto_equil=auto_equil)
    result["n_frames_discarded"] = int(
        sum(min(t0s[w][k], blk.n_frames) for w, win in enumerate(data.blocks) for k, blk in enumerate(win))
    )
    est_res = replicate_estimate(data, t0s, estimator=est, frac=(a, b))
    result.update(
        dg=est_res["dg"],
        sem=est_res["sem"],
        status=est_res["status"],
        reason=est_res["reason"],
        estimator_used=est_res["estimator_used"],
        frames_used=est_res["frames_used"],
        pairs=est_res["pairs"],
    )
    return result
