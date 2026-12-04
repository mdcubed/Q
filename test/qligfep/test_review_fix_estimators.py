"""Regression tests for Gate 10 Q6 estimator routing and completeness gating.

Covers ``QligFEP.estimators.compute_replicate_dg`` (routing by Hamiltonian, measured
foreign-work BAR on ``*.fhe``, MBAR only with a complete target grid, identity window
matching on ``*.en`` / ``energies.npz`` / ``*.fhe``) and ``QligFEP.pipeline.windowed_convergence``.
"""

from __future__ import annotations

import argparse
import json
import math
import struct
from pathlib import Path

import numpy as np
import pytest

from QligFEP import analyze_fhe, estimators
from QligFEP.estimators import (
    IncompleteReplicateError,
    UnsupportedHamiltonianError,
    compute_replicate_dg,
)
from QligFEP.pipeline import windowed_convergence as wc

CONTRACT_KEYS = {
    "dg",
    "sem",
    "estimator_used",
    "hamiltonian",
    "temperature",
    "n_frames_discarded",
    "status",
    "reason",
}


def _rep(tmp_path: Path, temp: str = "298", rep: str = "1") -> Path:
    d = tmp_path / "FEP_a_b" / "FEP1" / temp / rep
    d.mkdir(parents=True)
    return d


def _write_q_en(path: Path, lambdas, eqtot: np.ndarray) -> None:
    chunks = []
    zeros13 = (0.0,) * 13
    for f in range(eqtot.shape[0]):
        for s in range(eqtot.shape[1]):
            payload = struct.pack("<i15d", s + 1, float(lambdas[s]), float(eqtot[f, s]), *zeros13)
            reclen = struct.pack("<i", len(payload))
            chunks.append(reclen + payload + reclen)
        chunks.append(struct.pack("<2i", 0, 0))
    path.write_bytes(b"".join(chunks))


def _write_qfep_inp(path: Path, files, kt: float, skip: int) -> None:
    lines = [f"{len(files)}", "2 0", f"{kt:.6f} {skip}", "20", "0", "1 0", "0 1", "0", "0"]
    path.write_text("\n".join(lines + list(files)) + "\n", encoding="utf-8")


def _write_foreign_fhe_window(
    path: Path,
    src_lam2: float,
    targets: list[float],
    works_per_frame: list[list[float]],
    *,
    method: str = "gapsys",
    softcore_params: tuple[float, ...] = (0.85, 6.0, 0.5),
) -> Path:
    lines = [
        "# Q_FOREIGN_WORKS_V2",
        f"# method {method}",
        "# softcore_parameters " + " ".join(f"{v:g}" for v in softcore_params),
        "# target_state2_weights " + " ".join(f"{t:.6f}" for t in targets),
        "# units kcal/mol",
    ]
    for idx, works in enumerate(works_per_frame, start=1):
        w_str = " ".join(f"{w:.10f}" for w in works)
        lines.append(f"{idx * 100:8d} {1.0 - src_lam2:8.4f} {src_lam2:8.4f} {w_str}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _write_three_window_gapsys_fhe(rep_dir: Path, method: str = "gapsys") -> list[Path]:
    rep_dir.mkdir(parents=True, exist_ok=True)
    f0 = _write_foreign_fhe_window(
        rep_dir / "md_1000_0000.fhe",
        0.0,
        [0.0, 0.5],
        [[0.0, 1.20], [0.0, 1.35], [0.0, 1.15], [0.0, 1.30]],
        method=method,
    )
    f1 = _write_foreign_fhe_window(
        rep_dir / "md_0500_0500.fhe",
        0.5,
        [0.0, 0.5, 1.0],
        [[-1.10, 0.0, 0.85], [-1.05, 0.0, 0.90], [-1.25, 0.0, 0.80], [-1.15, 0.0, 0.95]],
        method=method,
    )
    f2 = _write_foreign_fhe_window(
        rep_dir / "md_0000_1000.fhe",
        1.0,
        [0.5, 1.0],
        [[-0.75, 0.0], [-0.80, 0.0], [-0.70, 0.0], [-0.85, 0.0]],
        method=method,
    )
    return [f0, f1, f2]


def _legacy_linear_dg(rep_dir: Path, estimator: str = "bar") -> float:
    lams, e_raw, kt, skip = estimators.load_replicate_windows(rep_dir)
    e_wins = [arr[skip:] for arr in e_raw]
    fn = estimators.mbar_dg if estimator == "mbar" else estimators.bar_dg
    dg, _ = fn(lams, e_wins, kt)
    return estimators.orientation_sign(lams) * dg


@pytest.mark.parametrize("method", ["gapsys", "beutler"])
@pytest.mark.parametrize("skip", [0, 1])
def test_foreign_fhe_bar_matches_analyze_fhe(tmp_path: Path, method: str, skip: int):
    rep_dir = _rep(tmp_path)
    fhes = _write_three_window_gapsys_fhe(rep_dir, method=method)
    ref = analyze_fhe.analyze_fhe(fhes, temperature=298.0, skip=skip)
    res = compute_replicate_dg(rep_dir, estimator="bar", temperature=298.0, skip=skip)
    assert set(res) >= CONTRACT_KEYS
    assert res["status"] == "ok"
    assert res["estimator_used"] == "foreign_bar"
    assert res["hamiltonian"] == "nonlinear"
    assert res["dg"] == pytest.approx(ref["total_delta_g_kcal"], abs=1e-12)
    assert res["sem"] == pytest.approx(ref["total_delta_g_sem_kcal"], abs=1e-12)


def test_nonlinear_mbar_unsupported_without_full_grid(tmp_path: Path):
    rep_dir = _rep(tmp_path)
    _write_three_window_gapsys_fhe(rep_dir)
    res = compute_replicate_dg(rep_dir, estimator="mbar", skip=0)
    assert res["status"] == "unsupported"
    assert res["dg"] is None
    assert "foreign" in (res["reason"] or "").lower()
    with pytest.raises(UnsupportedHamiltonianError):
        estimators.load_replicate_windows(rep_dir)


def test_nonlinear_mbar_with_full_grid_equals_bar_for_two_states(tmp_path: Path):
    rep_dir = _rep(tmp_path)
    f0 = _write_foreign_fhe_window(
        rep_dir / "md_1000_0000.fhe", 0.0, [0.0, 1.0], [[0.0, 1.2], [0.0, 1.4], [0.0, 1.3]]
    )
    f1 = _write_foreign_fhe_window(
        rep_dir / "md_0000_1000.fhe", 1.0, [0.0, 1.0], [[-1.1, 0.0], [-1.3, 0.0], [-1.2, 0.0]]
    )
    bar_res = compute_replicate_dg(rep_dir, estimator="bar", temperature=298.0, skip=0)
    mbar_res = compute_replicate_dg(rep_dir, estimator="mbar", temperature=298.0, skip=0)
    ref = analyze_fhe.analyze_fhe([f0, f1], temperature=298.0, skip=0)
    assert mbar_res["status"] == "ok"
    assert mbar_res["estimator_used"] == "foreign_mbar"
    assert mbar_res["dg"] == pytest.approx(ref["total_delta_g_kcal"], abs=1e-10)
    assert mbar_res["dg"] == pytest.approx(bar_res["dg"], abs=1e-8)


def test_nonlinear_missing_endpoint_is_incomplete(tmp_path: Path):
    rep_dir = _rep(tmp_path)
    fhes = _write_three_window_gapsys_fhe(rep_dir)
    fhes[-1].unlink()
    res = compute_replicate_dg(rep_dir, skip=0)
    assert res["status"] == "incomplete"
    assert res["dg"] is None


def test_no_overlap_reports_status_not_value(tmp_path: Path):
    rep_dir = _rep(tmp_path)
    _write_foreign_fhe_window(
        rep_dir / "md_1000_0000.fhe", 0.0, [0.0, 1.0], [[0.0, 1200.0 + i] for i in range(6)]
    )
    _write_foreign_fhe_window(
        rep_dir / "md_0000_1000.fhe", 1.0, [0.0, 1.0], [[1200.0 + i, 0.0] for i in range(6)]
    )
    res = compute_replicate_dg(rep_dir, skip=0)
    assert res["status"] == "no_overlap"
    assert res["dg"] is None


@pytest.mark.parametrize("estimator", ["bar", "mbar"])
def test_q6_en_legacy_unchanged_and_auto_equil(tmp_path: Path, estimator: str):
    rep_dir = _rep(tmp_path)
    rng = np.random.default_rng(3)
    kt = 0.5921868
    lam1 = [1.0, 0.75, 0.5, 0.25, 0.0]
    files = []
    for lam in lam1:
        name = f"md_{int(round(lam * 1000)):04d}_{int(round((1 - lam) * 1000)):04d}.en"
        e1 = -10.0 + 0.4 * rng.standard_normal(60)
        e2 = -8.0 - 2.5 * (1 - lam) + 0.4 * rng.standard_normal(60)
        _write_q_en(rep_dir / name, [lam, 1 - lam], np.column_stack([e1, e2]))
        files.append(name)
    _write_qfep_inp(rep_dir / "qfep.inp", files, kt=kt, skip=10)

    res = compute_replicate_dg(rep_dir, estimator=estimator)
    assert res["status"] == "ok"
    assert res["source"] == "en"
    assert res["n_frames_discarded"] == 50
    assert res["dg"] == _legacy_linear_dg(rep_dir, estimator)
    assert res["temperature"] == pytest.approx(kt / estimators.KB_KCAL)

    lams, e_raw, kt_l, _ = estimators.load_replicate_windows(rep_dir)
    t0s = [estimators.detect_equilibration(a[:, 0] - a[:, 1])[0] for a in e_raw]
    fn = estimators.mbar_dg if estimator == "mbar" else estimators.bar_dg
    legacy_auto = estimators.orientation_sign(lams) * fn(lams, [a[t:] for a, t in zip(e_raw, t0s)], kt_l)[0]
    res_auto = compute_replicate_dg(rep_dir, estimator=estimator, auto_equil=True)
    assert res_auto["dg"] == legacy_auto
    assert res_auto["n_frames_discarded"] == sum(t0s)


def test_missing_en_window_not_archived_partially(tmp_path: Path):
    rep_dir = _rep(tmp_path)
    files = []
    for lam in (1.0, 0.5, 0.0):
        name = f"md_{int(lam * 1000):04d}_{int((1 - lam) * 1000):04d}.en"
        _write_q_en(rep_dir / name, [lam, 1 - lam], np.full((10, 2), -5.0) + np.arange(10)[:, None] * 0.01)
        files.append(name)
    _write_qfep_inp(rep_dir / "qfep.inp", files, kt=0.592, skip=0)
    (rep_dir / files[-1]).unlink()
    with pytest.raises(IncompleteReplicateError):
        estimators.load_replicate_windows(rep_dir)
    assert estimators.write_energies_npz(rep_dir) is None
    res = compute_replicate_dg(rep_dir)
    assert res["status"] == "incomplete"


def test_bad_arguments_raise(tmp_path: Path):
    rep_dir = _rep(tmp_path)
    _write_three_window_gapsys_fhe(rep_dir)
    with pytest.raises(ValueError):
        compute_replicate_dg(rep_dir, estimator="ti")
    with pytest.raises(ValueError):
        compute_replicate_dg(rep_dir, frac=(0.6, 0.4))
    with pytest.raises(ValueError):
        compute_replicate_dg(rep_dir, temperature=-1.0)
    empty = _rep(tmp_path, rep="2")
    assert compute_replicate_dg(empty)["status"] == "incomplete"


def _wc_args(blocks: int = 2, estimator: str = "bar"):
    return argparse.Namespace(blocks=blocks, estimator=estimator)


def test_windowed_convergence_nonlinear_fhe_and_missing_window(tmp_path: Path):
    rep_dir = tmp_path / "1.water" / "FEP_a_b" / "FEP1" / "298" / "1"
    fhes = _write_three_window_gapsys_fhe(rep_dir)
    ref = analyze_fhe.analyze_fhe(fhes, temperature=298.0, skip=0)
    (rep_dir / "foreign_bar.json").write_text(json.dumps(ref), encoding="utf-8")

    assert wc.find_legs(tmp_path)
    reps, n_stages = wc.load_replicates(tmp_path / "1.water" / "FEP_a_b", temperature=298.0)
    assert n_stages == 1 and reps["1"][0]["missing"] == []
    stage = reps["1"][0]
    assert stage["hamiltonian"] == "nonlinear"

    res = wc.analyse_replicate(reps["1"], _wc_args(blocks=2))
    assert res["dG_bar"] == pytest.approx(ref["total_delta_g_kcal"], abs=1e-8)
    assert math.isnan(res["dG_mbar"])
    assert res["time_fwd"][-1] == pytest.approx(res["dG_bar"], abs=1e-12)
    assert len(res["windows"]) == 2
    assert sum(w["dG_bar"] for w in res["windows"]) == pytest.approx(res["dG_bar"], abs=1e-12)

    first = compute_replicate_dg(rep_dir, frac=(0.0, 0.5))
    second = compute_replicate_dg(rep_dir, frac=(0.5, 1.0))
    assert res["dG_first_half"] == pytest.approx(first["dg"], abs=1e-12)
    assert res["dG_second_half"] == pytest.approx(second["dg"], abs=1e-12)

    works = wc.pair_works(stage)
    np.testing.assert_allclose(works[0][0], [1.20, 1.35, 1.15, 1.30])
    np.testing.assert_allclose(works[0][1], [-1.10, -1.05, -1.25, -1.15])
    assert wc.compute_leg_thinning(reps, n_stages) == []

    # Missing endpoint window flags replicate as no_data
    fhes[-1].unlink()
    reps_miss, n_miss = wc.load_replicates(tmp_path / "1.water" / "FEP_a_b", temperature=298.0)
    assert reps_miss["1"][0]["missing"]
    rows, results, _ = wc.analyse_leg(
        reps_miss,
        n_miss,
        argparse.Namespace(
            blocks=2, estimator="bar", z_max=3.0, dev_min=1.0, max_hysteresis=1.5, max_drift=1.0, window_hysteresis=0.3
        ),
    )
    assert rows[0]["flags"] == "no_data" and not results
