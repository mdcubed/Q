"""Unit and integration tests for WP-06 estimators, energies.npz, equilibration, and CLI."""

from __future__ import annotations

import json
import math
import os
import shutil
import struct
import subprocess
from pathlib import Path

import numpy as np
import pytest

from QligFEP.analyze_FEP import FepReader, main as analyze_main, parse_arguments
from QligFEP.estimators import (
    bar_dg,
    detect_equilibration,
    load_energies_npz,
    load_replicate_windows,
    mbar_dg,
    mbar_profile,
    thin_indices,
    thin_replicates_dg,
    window_autocorrelation_summary,
    write_energies_npz,
)
from QligFEP.IO import read_qfep
from QligFEP.pipeline import windowed_convergence as wc
from QligFEP.qabfe.analysis import solve_bar, statistical_inefficiency
from QligFEP.qabfe.restraint_math import KB_KCAL
from QligFEP.qligfep import QligFEP

PROJECT_ROOT = Path(__file__).resolve().parents[1]
QFEP_BIN = Path(os.environ.get("QFEP", str(PROJECT_ROOT / "src" / "q6" / "qfep")))
RUN_SH = PROJECT_ROOT / "src" / "QligFEP" / "INPUTS" / "run.sh"


def _write_q_en(path: Path, lambdas: np.ndarray, eqtot: np.ndarray) -> None:
    """Write a Q6 Fortran unformatted binary ``.en`` file for ``nstates=2``."""
    nframes, nstates = eqtot.shape
    chunks: list[bytes] = []
    zeros13 = (0.0,) * 13
    for f in range(nframes):
        for s in range(nstates):
            payload = struct.pack("<i15d", s + 1, float(lambdas[s]), float(eqtot[f, s]), *zeros13)
            reclen = struct.pack("<i", len(payload))
            chunks.append(reclen + payload + reclen)
        # Empty offdiag record (noffd == 0)
        chunks.append(struct.pack("<2i", 0, 0))
    path.write_bytes(b"".join(chunks))


def _write_qfep_inp(path: Path, en_files: list[str], kt: float, skip: int = 100, nstates: int = 2) -> None:
    lines = [
        f"{len(en_files)}",
        f"{nstates} 0",
        f"{kt:.6f} {skip}",
        "20",
        "10",
        "0",
        "0",
        "1 0",
        *en_files,
        "stop",
    ]
    path.write_text("\n".join(lines) + "\n")


def _sample_two_state_harmonic(
    *,
    n_windows: int = 11,
    n_frames: int = 2000,
    k1: float = 2.0,
    k2: float = 5.0,
    x1: float = -0.8,
    x2: float = 0.7,
    du0: float = 1.5,
    temperature: float = 300.0,
    seed: int = 42,
) -> tuple[np.ndarray, list[np.ndarray], float, float]:
    """Sample exact Boltzmann configurations from U_lam = lam1*U1 + lam2*U2 and return analytic dG."""
    rng = np.random.default_rng(seed)
    kt = KB_KCAL * temperature
    beta = 1.0 / kt

    lam1 = np.linspace(1.0, 0.0, n_windows)
    lams = np.column_stack([lam1, 1.0 - lam1])
    e_list: list[np.ndarray] = []
    for l1, l2 in lams:
        k_eff = l1 * k1 + l2 * k2
        x_eff = (l1 * k1 * x1 + l2 * k2 * x2) / k_eff
        sigma = math.sqrt(1.0 / (beta * k_eff))
        x = rng.normal(loc=x_eff, scale=sigma, size=n_frames)
        u1 = 0.5 * k1 * (x - x1) ** 2
        u2 = 0.5 * k2 * (x - x2) ** 2 + du0
        e_list.append(np.column_stack([u1, u2]))

    # F_s = const_s - (1/beta) * ln(sqrt(2*pi/(beta*k_s)))
    # dG(state 1 -> state 2) = F2 - F1 = du0 + 0.5 * kT * ln(k2 / k1)
    analytic_dg = du0 + 0.5 * kt * math.log(k2 / k1)
    return lams, e_list, kt, analytic_dg


def test_synthetic_gaussian_two_state_analytic_dg():
    lams, e_list, kt, analytic_dg = _sample_two_state_harmonic(
        n_windows=11,
        n_frames=3000,
        k1=2.0,
        k2=5.0,
        x1=-0.6,
        x2=0.8,
        du0=1.25,
        seed=123,
    )
    dg_bar, err_bar = bar_dg(lams, e_list, kt)
    dg_mbar, err_mbar = mbar_dg(lams, e_list, kt)

    assert abs(dg_bar - analytic_dg) < max(4.0 * err_bar, 0.05)
    assert abs(dg_mbar - analytic_dg) < max(4.0 * err_mbar, 0.05)
    assert abs(dg_mbar - dg_bar) < 0.03
    assert err_bar > 0.0 and err_mbar > 0.0

    # Verify 1D lambda input and 3D array E input produce identical result
    e_3d = np.stack(e_list, axis=0)
    dg_mbar_1d, err_mbar_1d = mbar_dg(lams[:, 0], e_3d, kt)
    assert dg_mbar_1d == pytest.approx(dg_mbar, abs=1e-12)
    assert err_mbar_1d == pytest.approx(err_mbar, abs=1e-12)


def test_mbar_restricted_to_neighbor_pairs_reproduces_bar():
    lams, e_list, kt, _ = _sample_two_state_harmonic(
        n_windows=9,
        n_frames=800,
        k1=1.5,
        k2=3.5,
        x1=-0.5,
        x2=0.6,
        du0=-0.75,
        seed=7,
    )
    temperature = kt / KB_KCAL
    dg_pair_mbar_sum = 0.0
    dg_bar_sum = 0.0
    for idx in range(lams.shape[0] - 1):
        dg_2state_mbar, err_2state_mbar = mbar_dg(lams[idx : idx + 2], e_list[idx : idx + 2], kt)
        dl = lams[idx + 1] - lams[idx]
        dg_2state_bar, err_2state_bar = solve_bar(
            e_list[idx] @ dl, -(e_list[idx + 1] @ dl), temperature=temperature
        )
        assert dg_2state_mbar == pytest.approx(dg_2state_bar, abs=1e-8)
        assert err_2state_mbar == pytest.approx(err_2state_bar, abs=1e-6)
        dg_pair_mbar_sum += dg_2state_mbar
        dg_bar_sum += dg_2state_bar

    dg_bar_total, _ = bar_dg(lams, e_list, kt)
    assert dg_pair_mbar_sum == pytest.approx(dg_bar_sum, abs=1e-8)
    assert dg_pair_mbar_sum == pytest.approx(dg_bar_total, abs=1e-8)

    # Also check mbar_profile returns consistent overlap matrix
    f_k, df_k, ov = mbar_profile(lams, e_list, kt)
    assert f_k[0] == 0.0
    assert df_k[0] == 0.0
    assert ov.shape == (lams.shape[0], lams.shape[0])
    assert np.allclose(ov.sum(axis=1), 1.0, atol=1e-10)


def test_python_bar_reproduces_qfep_binary(tmp_path):
    if not QFEP_BIN.is_file():
        pytest.skip(f"qfep binary not compiled at {QFEP_BIN}")

    lams, e_list, kt, _ = _sample_two_state_harmonic(
        n_windows=11,
        n_frames=600,
        k1=2.0,
        k2=4.0,
        x1=-0.4,
        x2=0.5,
        du0=1.0,
        seed=99,
    )
    skip = 100
    en_names = []
    for idx in range(lams.shape[0]):
        fname = f"md_{int(round(lams[idx, 0] * 1000)):04d}_{int(round(lams[idx, 1] * 1000)):04d}.en"
        en_names.append(fname)
        _write_q_en(tmp_path / fname, lams[idx], e_list[idx])
    _write_qfep_inp(tmp_path / "qfep.inp", en_names, kt=kt, skip=skip)

    proc = subprocess.run(
        [str(QFEP_BIN)],
        input=(tmp_path / "qfep.inp").read_text(),
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=True,
    )
    (tmp_path / "qfep.out").write_text(proc.stdout)
    qfep_vals = read_qfep(tmp_path / "qfep.out")
    qfep_bar = qfep_vals[4]

    e_skipped = [e[skip:] for e in e_list]
    py_bar, _ = bar_dg(lams, e_skipped, kt)
    assert abs(py_bar - qfep_bar) <= 0.01

    # Also verify windowed_convergence.read_en reads the exact same arrays
    lam0, e0 = wc.read_en(tmp_path / en_names[0], 2)
    assert np.allclose(lam0, lams[0])
    assert np.allclose(e0, e_list[0])


def test_equilibration_detection_and_statistical_inefficiency():
    rng = np.random.default_rng(2026)
    # Correlated AR(1) stationary process with phi = 0.6 -> g_theory = (1+0.6)/(1-0.6) = 4.0
    phi = 0.6
    n_eq = 250
    n_prod = 1000
    n_tot = n_eq + n_prod
    x = np.zeros(n_tot, dtype=np.float64)
    eps = rng.normal(0.0, math.sqrt(1.0 - phi**2), size=n_tot)
    for t in range(1, n_tot):
        x[t] = phi * x[t - 1] + eps[t]
    # Add strong initial transient over first 250 frames (well past fixed skip=100)
    transient = np.zeros(n_tot, dtype=np.float64)
    transient[:n_eq] = np.linspace(12.0, 0.0, n_eq)
    series = x + transient

    g_prod = statistical_inefficiency(x[n_eq:])
    assert 2.5 < g_prod < 6.0

    t0_auto, g_auto, n_eff_auto = detect_equilibration(series)
    assert 180 <= t0_auto <= 320
    g_fixed = statistical_inefficiency(series[100:])
    n_eff_fixed = len(series[100:]) / g_fixed
    assert n_eff_auto > n_eff_fixed
    assert g_auto < g_fixed

    # Per-window autocorrelation summary helper
    e_raw = [np.column_stack([series, np.zeros_like(series)]), np.column_stack([x, np.zeros_like(x)])]
    summary = window_autocorrelation_summary(np.array([1.0, 0.0]), e_raw, fixed_skip=100)
    assert len(summary) == 2
    assert summary[0]["t0_auto"] >= 180
    assert summary[1]["t0_auto"] < 150


def test_energies_npz_roundtrip_and_thinning(tmp_path):
    lams, e_list, kt, _ = _sample_two_state_harmonic(
        n_windows=13,
        n_frames=300,
        k1=2.0,
        k2=3.0,
        x1=-0.3,
        x2=0.4,
        du0=0.5,
        seed=55,
    )
    rep_dir = tmp_path / "1"
    rep_dir.mkdir()
    en_names = []
    for idx in range(lams.shape[0]):
        fname = f"md_{idx:02d}.en"
        en_names.append(fname)
        _write_q_en(rep_dir / fname, lams[idx], e_list[idx])
    _write_qfep_inp(rep_dir / "qfep.inp", en_names, kt=kt, skip=50)

    npz_path = write_energies_npz(rep_dir)
    assert npz_path is not None and npz_path.is_file()
    loaded = load_energies_npz(npz_path)
    assert loaded["EQtot"].dtype == np.float64
    assert loaded["EQtot"].shape == (13, 300, 2)
    assert np.array_equal(loaded["N_k"], np.full(13, 300))
    assert np.allclose(loaded["lambdas"], lams)

    # Remove .en files to simulate post-compaction state, verify load_replicate_windows still works
    for fname in en_names:
        (rep_dir / fname).unlink()
    lams2, e2, kt2, skip2 = load_replicate_windows(rep_dir)
    assert np.allclose(lams2, lams)
    assert len(e2) == 13 and all(arr.shape == (300, 2) for arr in e2)
    assert kt2 == pytest.approx(kt)
    assert skip2 == 50

    # Thinning helper keeps endpoints and computes BAR/MBAR mean & SD
    assert thin_indices(13, 2) == [0, 2, 4, 6, 8, 10, 12]
    assert thin_indices(13, 3) == [0, 3, 6, 9, 12]
    assert thin_indices(13, 4) == [0, 4, 8, 12]
    assert thin_indices(11, 3) == [0, 3, 6, 9, 10]

    reps = [(lams, [e[50:] for e in e_list], kt), (lams, [e[50:] for e in e_list], kt)]
    thin_rows = thin_replicates_dg(reps, strides=(1, 2, 3, 4))
    assert [r["n_windows"] for r in thin_rows] == [13, 7, 5, 4]
    assert all(np.isfinite(r["dG_mbar_mean"]) and np.isfinite(r["dG_bar_mean"]) for r in thin_rows)


def test_run_sh_writes_energies_npz_before_compaction_and_valid_syntax(tmp_path):
    txt = RUN_SH.read_text()
    pos_npz = txt.index("write_energies_npz")
    pos_rm = txt.index("for gf in *.dcd *.en")
    pos_scratch_sync = txt.index('cp -f -- "${sync_files[@]}" "$rundir/"')
    assert pos_npz < pos_rm < pos_scratch_sync
    assert '"$active_scratch_dir"/energies.npz' in txt

    qlig = QligFEP(lig1="ligA", lig2="ligB", FF="AMBER14sb", system="water", cluster="ILF_SERIAL", replicates=2)
    qlig.write_runfile(str(tmp_path), [["eq1.inp", "md_1000_0000.inp"], ["md_0000_1000.inp"]])
    sh_path = tmp_path / "runILF_SERIAL.sh"
    subprocess.run(["bash", "-n", str(sh_path)], check=True)


def test_windowed_convergence_cli_with_mbar_equil_and_thinning(tmp_path):
    lams_w, e_w1, kt, _ = _sample_two_state_harmonic(
        n_windows=7, n_frames=300, k1=2.0, k2=3.0, x1=-0.2, x2=0.3, du0=0.4, seed=31
    )
    _, e_w2, _, _ = _sample_two_state_harmonic(
        n_windows=7, n_frames=300, k1=2.0, k2=3.0, x1=-0.2, x2=0.3, du0=0.4, seed=32
    )
    lams_p, e_p1, _, _ = _sample_two_state_harmonic(
        n_windows=7, n_frames=300, k1=2.0, k2=4.0, x1=-0.4, x2=0.5, du0=-0.6, seed=41
    )
    _, e_p2, _, _ = _sample_two_state_harmonic(
        n_windows=7, n_frames=300, k1=2.0, k2=4.0, x1=-0.4, x2=0.5, du0=-0.6, seed=42
    )
    for leg_name, lams, reps_e in (("1.water", lams_w, (e_w1, e_w2)), ("2.protein", lams_p, (e_p1, e_p2))):
        for rep_idx, rep_e in enumerate(reps_e, start=1):
            rdir = tmp_path / leg_name / "FEP_ligA_ligB" / "FEP1" / "298" / str(rep_idx)
            rdir.mkdir(parents=True)
            en_names = [f"md_{i:02d}.en" for i in range(lams.shape[0])]
            _write_qfep_inp(rdir / "qfep.inp", en_names, kt=kt, skip=30)
            for idx, (fname, arr) in enumerate(zip(en_names, rep_e)):
                _write_q_en(rdir / fname, lams[idx], arr)
            assert write_energies_npz(rdir) is not None
            for fname in en_names:
                (rdir / fname).unlink()

    outdir = tmp_path / "conv_out"
    rc = wc.main([str(tmp_path), "-o", str(outdir), "--estimator", "mbar", "--equil", "auto"])
    assert rc == 0
    assert (outdir / "FEP_ligA_ligB_replicates.csv").is_file()
    assert (outdir / "FEP_ligA_ligB_windows.csv").is_file()
    assert (outdir / "FEP_ligA_ligB_thinning.csv").is_file()
    assert (outdir / "summary.csv").is_file()
    assert (outdir / "ddG.csv").is_file()


def test_analyze_fep_cli_mbar_and_auto_equil_from_energies_npz(tmp_path, monkeypatch):
    # Create minimal water & protein FEP tree using energies.npz only (no qfep.out or *.en)
    lams_w, e_w1, kt, dg_w_true = _sample_two_state_harmonic(
        n_windows=7, n_frames=500, k1=2.0, k2=3.0, x1=-0.2, x2=0.3, du0=0.4, seed=11
    )
    _, e_w2, _, _ = _sample_two_state_harmonic(
        n_windows=7, n_frames=500, k1=2.0, k2=3.0, x1=-0.2, x2=0.3, du0=0.4, seed=12
    )
    lams_p, e_p1, _, dg_p_true = _sample_two_state_harmonic(
        n_windows=7, n_frames=500, k1=2.0, k2=4.0, x1=-0.4, x2=0.5, du0=-0.6, seed=21
    )
    _, e_p2, _, _ = _sample_two_state_harmonic(
        n_windows=7, n_frames=500, k1=2.0, k2=4.0, x1=-0.4, x2=0.5, du0=-0.6, seed=22
    )

    for leg_name, lams, reps_e in (("1.water", lams_w, (e_w1, e_w2)), ("2.protein", lams_p, (e_p1, e_p2))):
        fep_dir = tmp_path / leg_name / "FEP_ligA_ligB"
        (fep_dir / "inputfiles").mkdir(parents=True)
        for i in range(lams.shape[0]):
            (fep_dir / "inputfiles" / f"md_{i:02d}.inp").write_text("dummy\n")
        for rep_idx, rep_e in enumerate(reps_e, start=1):
            rdir = fep_dir / "FEP1" / "298" / str(rep_idx)
            rdir.mkdir(parents=True)
            en_names = [f"md_{i:02d}.en" for i in range(lams.shape[0])]
            _write_qfep_inp(rdir / "qfep.inp", en_names, kt=kt, skip=50)
            for fname, arr in zip(en_names, rep_e):
                _write_q_en(rdir / fname, lams[0], arr)
            # Re-write with per-window lambdas then compact .en
            for idx, (fname, arr) in enumerate(zip(en_names, rep_e)):
                _write_q_en(rdir / fname, lams[idx], arr)
            assert write_energies_npz(rdir) is not None
            for fname in en_names:
                (rdir / fname).unlink()

    mapping = {
        "edges": [
            {"from": "ligA", "to": "ligB"},
        ]
    }
    map_path = tmp_path / "mapping.json"
    map_path.write_text(json.dumps(mapping))

    monkeypatch.chdir(tmp_path)
    args = parse_arguments(
        [
            "-w", "1.water",
            "-p", "2.protein",
            "-j", str(map_path),
            "-t", "test_target",
            "--estimator", "mbar",
            "--equil", "auto",
            "-norun",
        ]
    )
    assert args.estimator == "mbar"
    assert args.equil == "auto"
    analyze_main(args)

    ddg_out = json.loads((tmp_path / "mapping_ddG.json").read_text())
    calc_ddg = ddg_out["edges"][0]["Q_ddG_avg"]
    assert calc_ddg == pytest.approx(dg_p_true - dg_w_true, abs=0.15)
