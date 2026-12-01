"""Unit tests for WP-06b: unified get_lambdas, custom lambda file, and thermodynamic-length schedule."""

from __future__ import annotations

import math
import subprocess
import warnings
from pathlib import Path

import numpy as np
import pytest

from QligFEP.CLI.parser_base import parse_arguments
from QligFEP.estimators import bar_dg, mbar_dg, write_energies_npz
from QligFEP.IO import get_lambdas, load_lambda_file
from QligFEP.pipeline.lambda_schedule import (
    decorrelated_dudl_sigma,
    design_lambda_schedule,
    main as schedule_main,
    schedule_from_sigma,
    write_lambda_file,
)
from QligFEP.qabfe.restraint_math import KB_KCAL
from QligFEP.qligfep import QligFEP
from QligFEP.templates.qfep import format_energy_files


def test_unified_get_lambdas_matches_qligfep_and_io(tmp_path):
    qlig = QligFEP(lig1="ligA", lig2="ligB", FF="AMBER14sb", system="water", cluster="ILF_SERIAL")
    for scheme in ("sigmoidal", "linear", "exponential", "reverse_exponential"):
        assert qlig.get_lambdas(20, scheme) == get_lambdas(20, scheme)

    with pytest.raises(ValueError, match="lambda_file"):
        get_lambdas(20, "custom")
    with pytest.raises(ValueError, match="lambda_file"):
        QligFEP(
            lig1="ligA",
            lig2="ligB",
            FF="AMBER14sb",
            system="water",
            cluster="ILF_SERIAL",
            sampling="custom",
        )


def test_custom_lambda_file_roundtrip_and_asymmetric_setup(tmp_path):
    # Deliberately asymmetric schedule with unsorted/commented/duplicate values
    lam_file = tmp_path / "custom_lambdas.txt"
    lam_file.write_text(
        "# Thermodynamic-length schedule\n"
        "0.0000\n"
        "0.1234\n"
        "0.1231\n"  # rounds to 0.123 (deduplicated)
        "0.250\n"
        "0.500\n"
        "0.620\n"
        "0.780\n"
        "0.910\n"
        "1.000\n"
    )
    with pytest.warns(UserWarning, match="merged 9 input lambda values into 8 unique values"):
        loaded = load_lambda_file(lam_file)
    assert loaded == ["1.000", "0.910", "0.780", "0.620", "0.500", "0.250", "0.123", "0.000"]

    args = parse_arguments(
        "QligFEP",
        [
            "-l1", "A", "-l2", "B", "-FF", "AMBER14sb", "-s", "water", "-c", "ILF_SERIAL",
            "-S", "custom", "--lambda-file", str(lam_file),
        ],
    )
    assert args.sampling == "custom"
    assert args.lambda_file == str(lam_file)

    qlig = QligFEP(
        lig1="A",
        lig2="B",
        FF="AMBER14sb",
        system="water",
        cluster="ILF_SERIAL",
        start="0.5",
        sampling="custom",
        lambda_file=str(lam_file),
        replicates="2",
    )
    with pytest.warns(UserWarning, match="merged 9 input lambda values into 8 unique values"):
        lambdas = qlig.get_lambdas(100, "custom")
    assert lambdas == loaded

    # Verify asymmetric branch counts work cleanly in write_md_files, write_runfile, write_qfep
    inp_dir = tmp_path / "FEP_A_B" / "inputfiles"
    inp_dir.mkdir(parents=True)
    qlig.write_dir = str(tmp_path / "FEP_A_B")
    qlig.seeds = [101, 202]
    file_list = qlig.write_md_files(lambdas, str(inp_dir), 2, 2, [])
    # 4 points > 0.500 and 3 points < 0.500 -> asymmetric branches!
    assert len(file_list[1]) == 4
    assert len(file_list[2]) == 3
    for fname in file_list[1] + file_list[2]:
        assert (inp_dir / fname).is_file()

    # Every energy filename in qfep.inp must have l1 + l2 = 1.000 and match written md_*.inp
    en_files = format_energy_files(lambdas)
    assert len(en_files) == len(lambdas)
    for en in en_files:
        stem = en[:-3]
        assert (inp_dir / f"{stem}.inp").is_file()
        parts = stem.split("_")
        assert int(parts[1]) + int(parts[2]) == 1000

    qlig.write_runfile(str(inp_dir), file_list)
    sh = inp_dir / "runILF_SERIAL.sh"
    sh_txt = sh.read_text()
    for fname in file_list[1] + file_list[2]:
        assert fname in sh_txt
    subprocess.run(["bash", "-n", str(sh)], check=True)


def test_lambda_schedule_uniform_predicted_bar_variance_and_roundtrip(tmp_path):
    # Synthetic strongly peaked sigma(lambda) near lambda = 0.15 (like electrostatic/softcore turn-on)
    rng = np.random.default_rng(2026)
    lams_pilot = np.linspace(1.0, 0.0, 21)
    phi = 0.5  # AR(1) correlation to exercise decorrelation
    n_frames = 600
    skip = 50
    e_wins = []
    true_sigma = lambda lam: 2.0 + 18.0 * math.exp(-((lam - 0.15) ** 2) / (2.0 * 0.08**2))
    for lam in lams_pilot:
        sig = true_sigma(float(lam))
        de = np.zeros(n_frames, dtype=np.float64)
        eps = rng.normal(0.0, sig * math.sqrt(1.0 - phi**2), size=n_frames)
        for t in range(1, n_frames):
            de[t] = phi * de[t - 1] + eps[t]
        e_wins.append(np.column_stack([de, np.zeros_like(de)]))

    lam_asc, sig_asc, g_asc = decorrelated_dudl_sigma(lams_pilot, e_wins, skip=skip, equil="fixed")
    assert np.all(g_asc > 1.5)
    assert sig_asc[np.argmin(np.abs(lam_asc - 0.15))] > 3.0 * sig_asc[-1]

    sched, diag = schedule_from_sigma(lam_asc, sig_asc, n_windows=25)
    assert "0.000" in sched
    assert "0.500" in sched
    assert "1.000" in sched
    assert len(sched) == len(set(sched))
    assert sched == sorted(sched, key=float, reverse=True)

    # More windows must be placed in [0.0, 0.4] (where peak lives) than [0.6, 1.0]
    floats = [float(x) for x in sched]
    n_low = sum(1 for x in floats if 0.0 <= x <= 0.4)
    n_high = sum(1 for x in floats if 0.6 <= x <= 1.0)
    assert n_low > n_high

    # Predicted interval std (= |d_lam| * sigma(mid), sqrt of BAR variance proxy) must be much
    # more uniform than a linear 25-point grid
    pred_std = diag["pred_interval_std"]
    cv_sched = float(np.std(pred_std) / np.mean(pred_std))

    lin = np.linspace(1.0, 0.0, len(sched))
    from scipy.interpolate import PchipInterpolator

    pchip = PchipInterpolator(lam_asc, sig_asc)
    lin_pred = np.abs(np.diff(lin)) * pchip(0.5 * (lin[:-1] + lin[1:]))
    cv_lin = float(np.std(lin_pred) / np.mean(lin_pred))
    assert cv_sched < 0.35
    assert cv_sched < 0.5 * cv_lin

    # Round-trip through write_lambda_file and get_lambdas(sampling="custom")
    out_file = write_lambda_file(tmp_path / "opt_lambdas.txt", sched)
    assert get_lambdas(len(sched) - 1, "custom", lambda_file=out_file) == sched

    # Also test design_lambda_schedule & CLI main via energies.npz
    rep_dir = tmp_path / "rep1"
    rep_dir.mkdir()
    np.savez_compressed(
        rep_dir / "energies.npz",
        lambdas=np.column_stack([lams_pilot, 1.0 - lams_pilot]),
        EQtot=np.stack(e_wins, axis=0),
        N_k=np.full(len(lams_pilot), n_frames, dtype=np.int64),
        kT=np.float64(KB_KCAL * 300.0),
        skip=np.int64(skip),
    )
    cli_out = tmp_path / "cli_lambdas.txt"
    rc = schedule_main([str(rep_dir), "-n", "25", "-o", str(cli_out)])
    assert rc == 0
    assert load_lambda_file(cli_out) == sched

    # Verify MBAR & BAR on an actual synthetic harmonic simulation along the designed schedule
    kt = KB_KCAL * 300.0
    beta = 1.0 / kt
    k1, k2, x1, x2, du0 = 2.0, 8.0, -0.5, 0.5, 1.0
    analytic_dg = du0 + 0.5 * kt * math.log(k2 / k1)
    sched_f = np.asarray([float(x) for x in sched], dtype=np.float64)
    lams_2d = np.column_stack([sched_f, 1.0 - sched_f])
    e_sim = []
    for l1, l2 in lams_2d:
        ke = l1 * k1 + l2 * k2
        xe = (l1 * k1 * x1 + l2 * k2 * x2) / ke
        x = rng.normal(xe, math.sqrt(1.0 / (beta * ke)), size=800)
        e_sim.append(np.column_stack([0.5 * k1 * (x - x1) ** 2, 0.5 * k2 * (x - x2) ** 2 + du0]))
    dg_m, err_m = mbar_dg(lams_2d, e_sim, kt)
    dg_b, _ = bar_dg(lams_2d, e_sim, kt)
    assert abs(dg_m - analytic_dg) < max(4.0 * err_m, 0.05)
    assert abs(dg_m - dg_b) < 0.03


def test_load_lambda_file_requires_endpoints(tmp_path):
    missing_one = tmp_path / "missing_1.txt"
    missing_one.write_text("0.000\n0.500\n0.900\n")
    with pytest.raises(ValueError, match=r"1\.000"):
        load_lambda_file(missing_one)

    missing_zero = tmp_path / "missing_0.txt"
    missing_zero.write_text("0.100\n0.500\n1.000\n")
    with pytest.raises(ValueError, match=r"0\.000"):
        load_lambda_file(missing_zero)

    missing_both = tmp_path / "missing_both.txt"
    missing_both.write_text("0.200\n0.500\n0.800\n")
    with pytest.raises(ValueError, match=r"1\.000.*0\.000"):
        load_lambda_file(missing_both)


def test_load_lambda_file_warns_on_rounding_merge(tmp_path):
    merged_file = tmp_path / "merged.txt"
    merged_file.write_text("0.0\n0.0004\n0.5\n1.0\n")
    with pytest.warns(UserWarning, match="merged 4 input lambda values into 3 unique values"):
        loaded = load_lambda_file(merged_file)
    assert loaded == ["1.000", "0.500", "0.000"]

    clean_file = tmp_path / "clean.txt"
    clean_file.write_text("0.000\n0.500\n1.000\n")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        clean_loaded = load_lambda_file(clean_file)
    assert clean_loaded == ["1.000", "0.500", "0.000"]
    assert not [w for w in caught if issubclass(w.category, UserWarning)]


def test_decorrelated_dudl_sigma_uses_full_post_equil_series():
    rng = np.random.default_rng(12345)
    phi = 0.75
    n_frames = 300
    skip = 30
    de = np.zeros(n_frames, dtype=np.float64)
    eps = rng.normal(0.0, 2.5, size=n_frames)
    for t in range(1, n_frames):
        de[t] = phi * de[t - 1] + eps[t]
    e_win = np.column_stack([de, np.zeros_like(de)])

    lam_asc, sig_asc, g_asc = decorrelated_dudl_sigma([0.5], [e_win], skip=skip, equil="fixed")
    assert lam_asc.tolist() == [0.5]
    assert g_asc[0] > 2.0

    post_eq = de[skip:]
    expected_full_sigma = float(np.std(post_eq, ddof=1))
    stride = max(1, int(round(float(g_asc[0]))))
    thinned_sigma = float(np.std(post_eq[::stride], ddof=1))
    assert not math.isclose(expected_full_sigma, thinned_sigma, rel_tol=1e-4)
    assert math.isclose(sig_asc[0], expected_full_sigma, rel_tol=1e-12, abs_tol=1e-12)


def test_lambda_schedule_cli_help_and_actual_count_output(tmp_path, capsys):
    with pytest.raises(SystemExit) as excinfo:
        schedule_main(["--help"])
    assert excinfo.value.code == 0
    help_out = capsys.readouterr().out
    assert "0.000" in help_out and "0.500" in help_out and "1.000" in help_out
    assert "differ" in help_out.lower()

    # Even -n=4 on uniform sigma produces {1.000, 0.667, 0.333, 0.000} + forced 0.500 -> 5 lambdas
    rng = np.random.default_rng(99)
    lams = np.array([1.0, 0.5, 0.0])
    e_wins = [np.column_stack([rng.normal(0.0, 3.0, size=100), np.zeros(100)]) for _ in lams]
    rep_dir = tmp_path / "rep_uniform"
    rep_dir.mkdir()
    np.savez_compressed(
        rep_dir / "energies.npz",
        lambdas=np.column_stack([lams, 1.0 - lams]),
        EQtot=np.stack(e_wins, axis=0),
        N_k=np.full(len(lams), 100, dtype=np.int64),
        kT=np.float64(KB_KCAL * 300.0),
        skip=np.int64(10),
    )
    out_path = tmp_path / "sched.txt"
    rc = schedule_main([str(rep_dir), "-n", "4", "-o", str(out_path)])
    assert rc == 0
    out_txt = capsys.readouterr().out
    loaded = load_lambda_file(out_path)
    assert len(loaded) == 5
    assert "wrote 5 lambdas" in out_txt
    assert "requested -n 4" in out_txt
