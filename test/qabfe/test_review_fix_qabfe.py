"""Regression tests for Gate 10 QABFE analysis completeness and uncertainty propagation.

* P0  partial thermodynamic cycles must not produce final numbers (CLI, batch, NEQ).
* P1  analysis temperature / protocol are resolved once from run_manifest.json.
* P1  BAR at effectively zero overlap reports an unresolved uncertainty, not 0.
* QresFEP two-stage completeness is exposed as a reusable function.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from QligFEP.qabfe.analysis import (
    QABFEAnalysisContextError,
    analyze_abfe,
    analyze_stage,
    bar_uncertainty_resolved,
    enforce_neq_cycle_completeness,
    precision_weighted_combine,
    resolve_qabfe_analysis_context,
    solve_bar,
)
from QligFEP.qabfe.restraint_math import KB_KCAL

LAMBDAS = [0.0, 0.5, 1.0]
STAGE_DG = {  # per-window-pair work slope -> stage dG ~= slope (kcal/mol)
    "water/1.elec": 2.0,
    "water/2.vdw": 1.0,
    "complex/2.elec": 3.0,
    "complex/3.vdw": 1.5,
}


# ---------------------------------------------------------------------------
# fixture writers
# ---------------------------------------------------------------------------


def _write_fhe(path: Path, src_l2: float, targets: list[float], rng: np.random.Generator, slope: float,
               n_frames: int = 40, noise: float = 0.2) -> None:
    lines = [
        "# Q_FOREIGN_WORKS_V2",
        f"# target_state2_weights {' '.join(f'{w:.4f}' for w in targets)}",
        "# units kcal/mol",
    ]
    for step in range(1, n_frames + 1):
        vals = [
            0.0 if math.isclose(t, src_l2, abs_tol=1e-6) else float((t - src_l2) * slope + rng.normal(0.0, noise))
            for t in targets
        ]
        lines.append(f"{step * 100:8d} {1.0 - src_l2:8.4f} {src_l2:8.4f} " + " ".join(f"{v:12.6f}" for v in vals))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")


def _write_boresch(path: Path, lam_eff: float, u_raw: np.ndarray) -> None:
    lines = ["# step idx r thA_deg thB_deg phA_deg phB_deg phC_deg U_raw lambda_eff U_scaled"]
    for idx, u in enumerate(u_raw, start=1):
        lines.append(
            f"{idx * 100:6d} 1 5.000 90.000 90.000 0.000 0.000 0.000 {float(u):12.6f} {lam_eff:8.4f} {lam_eff * float(u):12.6f}"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")


def _write_fhe_stage(stage_dir: Path, temp_folder: str, slope: float, rng: np.random.Generator,
                     reps: tuple[str, ...] = ("1", "2"), windows: list[float] = LAMBDAS) -> None:
    for rep in reps:
        rdir = stage_dir / "FEP1" / temp_folder / rep
        for l2 in windows:
            stem = f"md_{int(round((1 - l2) * 1000)):04d}_{int(round(l2 * 1000)):04d}"
            _write_fhe(rdir / f"{stem}.fhe", l2, windows, rng, slope)


def _write_restr_stage(stage_dir: Path, temp_folder: str, rng: np.random.Generator,
                       reps: tuple[str, ...] = ("1", "2")) -> None:
    for rep in reps:
        rdir = stage_dir / "FEP1" / temp_folder / rep
        _write_boresch(rdir / "md_1000_0000.boresch", 0.0, rng.normal(1.0, 0.2, size=40))
        _write_boresch(rdir / "md_0500_0500.boresch", 0.5, rng.normal(0.8, 0.2, size=40))
        _write_boresch(rdir / "md_0000_1000.boresch", 1.0, rng.normal(0.6, 0.2, size=40))


def _manifest(mode: str = "abfe", temperature: float | None = 298.15, **extra) -> dict:
    stages = {k: {"lambdas": LAMBDAS} for k in STAGE_DG}
    stages["complex/1.restr"] = {"lambdas": LAMBDAS}
    if mode == "hydration":
        stages = {k: v for k, v in stages.items() if k.startswith("water/")}
    man = {"mode": mode, "config": {"replicates": 2}, "stages": stages}
    if temperature is not None:
        man["temperature_K"] = float(temperature)
    man.update(extra)
    return man


def _build_project(root: Path, *, stages: tuple[str, ...], temp_folder: str = "298.15",
                   manifest: dict | None = None, seed: int = 11) -> Path:
    rng = np.random.default_rng(seed)
    root.mkdir(parents=True, exist_ok=True)
    if manifest is not None:
        (root / "run_manifest.json").write_text(json.dumps(manifest))
    for key in stages:
        sdir = root / key
        if key == "complex/1.restr":
            _write_restr_stage(sdir, temp_folder, rng)
        else:
            _write_fhe_stage(sdir, temp_folder, STAGE_DG[key], rng)
    return root


ALL_STAGES = ("water/1.elec", "water/2.vdw", "complex/1.restr", "complex/2.elec", "complex/3.vdw")


# ---------------------------------------------------------------------------
# P0: completeness gating
# ---------------------------------------------------------------------------


def test_water_elec_only_binding_project_publishes_no_total(tmp_path: Path):
    proj = _build_project(tmp_path / "lig", stages=("water/1.elec",), manifest=_manifest("abfe"))
    res = analyze_abfe(proj)

    # manifest mode wins over the water-only tree
    assert res["mode"] == "abfe"
    assert res["status"] == "incomplete" and res["complete"] is False
    assert res["dG_bind_kcal"] is None and res["sem_kcal"] is None
    assert "dG_hyd_kcal" not in res
    assert set(res["missing_stages"]) == {"water/2.vdw", "complex/1.restr", "complex/2.elec", "complex/3.vdw"}
    assert "INCOMPLETE_CYCLE" in res["qc_flags"]
    # per-component estimate stays inspectable
    assert res["stages"]["water/1.elec"]["mean_dg_kcal"] == pytest.approx(2.0, abs=0.3)
    on_disk = json.loads((proj / "abfe_results.json").read_text())
    assert on_disk["dG_bind_kcal"] is None and on_disk["status"] == "incomplete"
    assert "INCOMPLETE" in res["formatted_summary"]


def test_water_only_tree_without_manifest_is_incomplete_hydration(tmp_path: Path):
    proj = _build_project(tmp_path / "lig", stages=("water/1.elec",), manifest=None)
    res = analyze_abfe(proj)
    assert res["mode"] == "hydration"
    assert res["status"] == "incomplete"
    assert res["dG_hyd_kcal"] is None


def test_missing_replicate_or_endpoint_blocks_total(tmp_path: Path):
    proj = _build_project(tmp_path / "lig", stages=ALL_STAGES, manifest=_manifest("abfe"))
    # remove the lambda=1 endpoint of one replicate of complex/3.vdw
    (proj / "complex/3.vdw/FEP1/298.15/2/md_0000_1000.fhe").unlink()
    res = analyze_abfe(proj)
    assert res["status"] == "incomplete"
    assert res["dG_bind_kcal"] is None
    assert "complex/3.vdw" in res["incomplete_stages"]
    assert res["stages"]["complex/3.vdw"]["complete"] is False


def test_full_five_stage_tree_publishes_total(tmp_path: Path):
    proj = _build_project(tmp_path / "lig", stages=ALL_STAGES, manifest=_manifest("abfe"))
    res = analyze_abfe(proj)
    assert res["status"] == "complete" and res["complete"] is True
    assert res["missing_stages"] == [] and res["incomplete_stages"] == {}
    assert res["uncertainty_status"] == "resolved"
    expected = (
        res["dg_water_decouple_kcal"]
        - res["dg_complex_decouple_kcal"]
        - res["dg_complex_restr_kcal"]
        + res["dg_restr_on_bulk_kcal"]
        + res["dg_sym_kcal"]
        + res["dg_charge_kcal"]
    )
    assert res["dG_bind_kcal"] == pytest.approx(expected, abs=1e-12)
    assert res["dg_water_decouple_kcal"] == pytest.approx(3.0, abs=0.4)
    assert math.isfinite(res["sem_kcal"]) and res["sem_kcal"] > 0.0


def test_batch_excludes_incomplete_ligands_from_metrics(tmp_path: Path):
    from QligFEP.pipeline.qabfe_batch import analyze_qabfe_batch

    batch = tmp_path / "batch"
    _build_project(batch / "ligA", stages=ALL_STAGES, manifest=_manifest("abfe"), seed=1)
    _build_project(batch / "ligB", stages=ALL_STAGES, manifest=_manifest("abfe"), seed=2)
    _build_project(batch / "ligC", stages=("water/1.elec",), manifest=_manifest("abfe"), seed=3)
    res = analyze_qabfe_batch(batch, exp_data={"ligA": -5.0, "ligB": -6.0, "ligC": -7.0}, n_bench_boot=50)
    rows = {r["name"]: r for r in res["targets"]}
    assert rows["ligA"]["status"] == "complete" and rows["ligA"]["dg_calc_kcal"] is not None
    assert rows["ligC"]["status"] == "incomplete"
    assert rows["ligC"]["dg_calc_kcal"] is None and rows["ligC"]["residual_kcal"] is None
    assert res["n_complete"] == 2 and res["n_incomplete"] == 1
    assert res["n_with_exp"] == 2 and res["metrics"]["n"] == 2

    # A stale legacy result (pre-fix schema) with a partial total must not be counted either
    legacy = {"mode": "abfe", "dG_bind_kcal": 1.97, "sem_kcal": 0.1, "missing_stages": ["water/2.vdw"],
              "qc_flags": ["MISSING_STAGES"], "temperature_K": 298.15}
    (batch / "ligC" / "abfe_results.json").write_text(json.dumps(legacy))
    res2 = analyze_qabfe_batch(batch, exp_data={"ligA": -5.0, "ligB": -6.0, "ligC": -7.0}, n_bench_boot=50)
    rows2 = {r["name"]: r for r in res2["targets"]}
    assert rows2["ligC"]["status"] == "incomplete" and rows2["ligC"]["dg_calc_kcal"] is None
    assert res2["n_with_exp"] == 2


def test_neq_water_only_binding_payload_is_gated(tmp_path: Path):
    proj = tmp_path / "neq"
    (proj / "water").mkdir(parents=True)
    (proj / "run_manifest.json").write_text(json.dumps({"protocol": "neq", "mode": "abfe", "temperature_K": 310.0}))
    ctx = resolve_qabfe_analysis_context(proj)
    assert ctx["protocol"] == "neq" and ctx["mode"] == "abfe" and ctx["temperature_K"] == 310.0
    # what analyze_neq_abfe returns for a water-only tree (it relabels it hydration)
    payload = {
        "protocol": "neq", "mode": "hydration", "temperature_K": 310.0, "dG_hyd_kcal": -2.0, "sem_kcal": 0.1,
        "legs": {"water": {"dg_kcal": 2.0, "sem_kcal": 0.1, "qc_flags": []}}, "qc_flags": [],
        "formatted_summary": "x",
    }
    out = enforce_neq_cycle_completeness(payload, ctx, output_dir=proj)
    assert out["mode"] == "abfe" and out["status"] == "incomplete"
    assert out["dG_bind_kcal"] is None and "dG_hyd_kcal" not in out
    assert out["missing_legs"] == ["complex"]
    assert json.loads((proj / "neq_abfe_results.json").read_text())["dG_bind_kcal"] is None


# ---------------------------------------------------------------------------
# P1: temperature / protocol resolution
# ---------------------------------------------------------------------------


def test_manifest_310K_is_used_and_conflicting_override_rejected(tmp_path: Path):
    proj = _build_project(tmp_path / "lig", stages=ALL_STAGES, temp_folder="310.00",
                          manifest=_manifest("abfe", temperature=310.0))
    res = analyze_abfe(proj)
    assert res["temperature_K"] == pytest.approx(310.0)
    assert res["temperature_source"] == "manifest"
    assert all(st["temperature_K"] == pytest.approx(310.0) for st in res["stages"].values())
    assert "T = 310.00 K" in res["formatted_summary"]
    assert res["status"] == "complete"

    with pytest.raises(QABFEAnalysisContextError, match="conflicts"):
        analyze_abfe(proj, temperature=298.15)

    from QligFEP.CLI import qabfe_cli

    with pytest.raises(SystemExit):
        qabfe_cli.main_analyze([str(proj), "-T", "298.15"])
    # no -T: the CLI must not inject 298.15 K
    qabfe_cli.main_analyze([str(proj), "--json"])
    assert json.loads((proj / "abfe_results.json").read_text())["temperature_K"] == pytest.approx(310.0)


def test_neq_manifest_routes_cli_to_neq_path(tmp_path: Path, monkeypatch):
    from QligFEP.CLI import qabfe_cli

    proj = tmp_path / "neq"
    (proj / "water" / "forward").mkdir(parents=True)
    (proj / "run_manifest.json").write_text(
        json.dumps({"protocol": "neq", "mode": "hydration", "temperature_K": 310.0, "legs": {"water": {}}})
    )
    calls: dict = {}

    def fake_neq(project_dir, temperature, **kw):
        calls["temperature"] = temperature
        return {
            "protocol": "neq", "mode": "hydration", "temperature_K": temperature, "dG_hyd_kcal": -1.0,
            "sem_kcal": 0.2, "legs": {"water": {"dg_kcal": 1.0, "sem_kcal": 0.2, "qc_flags": []}},
            "qc_flags": [], "formatted_summary": "neq summary",
        }

    def eq_must_not_run(*a, **kw):
        raise AssertionError("equilibrium analysis must not run for an NEQ manifest")

    monkeypatch.setattr(qabfe_cli, "analyze_neq_abfe", fake_neq)
    monkeypatch.setattr(qabfe_cli, "analyze_abfe", eq_must_not_run)
    qabfe_cli.main_analyze([str(proj)])  # no --protocol, no -T
    assert calls["temperature"] == pytest.approx(310.0)
    assert json.loads((proj / "neq_abfe_results.json").read_text())["status"] == "complete"

    with pytest.raises(SystemExit):
        qabfe_cli.main_analyze([str(proj), "--protocol", "eq"])
    with pytest.raises(QABFEAnalysisContextError):
        analyze_abfe(proj)


def test_mixed_temperature_folders_are_ambiguous_not_pooled(tmp_path: Path):
    rng = np.random.default_rng(5)
    proj = tmp_path / "legacy"
    for key in ("water/1.elec", "water/2.vdw"):
        _write_fhe_stage(proj / key, "298.15", STAGE_DG[key], rng)
        _write_fhe_stage(proj / key, "310.00", STAGE_DG[key], rng, reps=("1",))

    with pytest.raises(QABFEAnalysisContextError, match="several temperatures"):
        analyze_abfe(proj)
    with pytest.raises(QABFEAnalysisContextError, match="several temperatures"):
        analyze_stage(proj / "water/1.elec", temperature=None)

    res = analyze_abfe(proj, temperature=310.0)
    assert res["temperature_K"] == pytest.approx(310.0)
    st = res["stages"]["water/1.elec"]
    assert st["n_replicates"] == 1
    assert all("/310.00/" in r["replicate_dir"] for r in st["replicates"])

    res298 = analyze_abfe(proj, temperature=298.15)
    assert res298["stages"]["water/1.elec"]["n_replicates"] == 2
    with pytest.raises(QABFEAnalysisContextError, match="no replicate folders"):
        analyze_abfe(proj, temperature=300.0)


# ---------------------------------------------------------------------------
# P1: BAR uncertainty at zero overlap
# ---------------------------------------------------------------------------


def test_bar_disconnected_works_report_unresolved_uncertainty():
    w = np.full(20, 100.0)
    dg, err = solve_bar(w, w, temperature=298.15)
    assert dg == pytest.approx(0.0, abs=1e-9)
    assert (dg, err) != (0.0, 0.0)
    assert math.isinf(err)

    # exactly reversible constant work keeps a genuine zero error
    dg_rev, err_rev = solve_bar(np.full(20, 1.3), np.full(20, -1.3), temperature=298.15)
    assert dg_rev == pytest.approx(1.3, abs=1e-9)
    assert err_rev == pytest.approx(0.0, abs=1e-9)

    # ordinary overlapping Gaussian works still give a finite, positive error
    rng = np.random.default_rng(0)
    kt = KB_KCAL * 298.15
    wf = rng.normal(1.0 + 0.5 * kt, math.sqrt(kt), 500)
    wr = rng.normal(-1.0 + 0.5 * kt, math.sqrt(kt), 500)
    _, err_ok = solve_bar(wf, wr, temperature=298.15)
    assert 0.0 < err_ok < 0.2


def test_stage_with_disconnected_windows_flags_no_overlap(tmp_path: Path):
    stage = tmp_path / "1.elec"
    for rep in ("1", "2"):
        rdir = stage / "FEP1" / "298.15" / rep
        for l2, stem in ((0.0, "md_1000_0000"), (1.0, "md_0000_1000")):
            lines = ["# Q_FOREIGN_WORKS_V2", "# target_state2_weights 0.0000 1.0000", "# units kcal/mol"]
            for step in range(1, 21):
                vals = (0.0, 100.0) if l2 == 0.0 else (100.0, 0.0)
                lines.append(f"{step * 100:8d} {1 - l2:8.4f} {l2:8.4f} {vals[0]:12.6f} {vals[1]:12.6f}")
            (rdir).mkdir(parents=True, exist_ok=True)
            (rdir / f"{stem}.fhe").write_text("\n".join(lines) + "\n")

    st = analyze_stage(stage, temperature=298.15)
    assert "NO_OVERLAP" in st["qc_flags"]
    assert st["uncertainty_status"] == "unresolved"
    # two identical replicates would give replicate-SEM 0; it must not be reported as exact
    assert math.isinf(st["sem_dg_kcal"])
    assert all(math.isinf(r["err_kcal"]) for r in st["replicates"])


def test_precision_weighted_combine_excludes_unresolved_and_preserves_reversible():
    w = np.full(20, 100.0)
    dg_bad, err_bad = solve_bar(w, w, temperature=298.15)
    assert not bar_uncertainty_resolved(err_bad)

    # Disconnected estimate (dg_bad=0, err_bad=inf) must be excluded, not given infinite weight
    mean, sem, status, n_used = precision_weighted_combine([dg_bad, 2.0, 4.0], [err_bad, 0.5, 0.5])
    assert status == "resolved" and n_used == 2
    assert mean == pytest.approx(3.0, abs=1e-12)
    assert sem == pytest.approx(0.5 / math.sqrt(2.0), abs=1e-12)

    # All unresolved -> explicit unresolved status
    mean_u, sem_u, status_u, n_u = precision_weighted_combine([dg_bad, 1.0], [err_bad, None])
    assert (mean_u, sem_u, status_u, n_u) == (None, None, "unresolved", 0)

    # Reversible constant-work case keeps 0.0 error
    dg_rev, err_rev = solve_bar(np.full(20, 1.3), np.full(20, -1.3), temperature=298.15)
    assert bar_uncertainty_resolved(err_rev) and err_rev == 0.0
    mean_r, sem_r, status_r, n_r = precision_weighted_combine([dg_rev], [err_rev])
    assert (mean_r, sem_r, status_r, n_r) == (pytest.approx(1.3), 0.0, "resolved", 1)


def test_single_replicate_autocorrelated_mbar_inflates_error(tmp_path: Path):
    """Correlated single-replicate trajectories should report larger SEM than i.i.d. of same length."""
    rng = np.random.default_rng(42)
    n = 400
    rho = 0.85

    def _ar1(mu: float, sd: float) -> np.ndarray:
        x = np.empty(n)
        x[0] = rng.normal(0.0, sd)
        eps = rng.normal(0.0, sd * math.sqrt(1.0 - rho**2), size=n)
        for i in range(1, n):
            x[i] = rho * x[i - 1] + eps[i]
        return mu + x

    def _write_pair(stage_dir: Path, w01: np.ndarray, w10: np.ndarray) -> None:
        rdir = stage_dir / "FEP1" / "298.15" / "1"
        rdir.mkdir(parents=True, exist_ok=True)
        for l2, stem, vals in ((0.0, "md_1000_0000", w01), (1.0, "md_0000_1000", w10)):
            lines = ["# Q_FOREIGN_WORKS_V2", "# target_state2_weights 0.0000 1.0000", "# units kcal/mol"]
            for step, v in enumerate(vals, start=1):
                c0, c1 = (0.0, float(v)) if l2 == 0.0 else (float(v), 0.0)
                lines.append(f"{step * 100:8d} {1 - l2:8.4f} {l2:8.4f} {c0:12.6f} {c1:12.6f}")
            (rdir / f"{stem}.fhe").write_text("\n".join(lines) + "\n")

    s_iid = tmp_path / "iid"
    s_cor = tmp_path / "cor"
    _write_pair(s_iid, rng.normal(1.2, 0.5, size=n), rng.normal(-0.8, 0.5, size=n))
    _write_pair(s_cor, _ar1(1.2, 0.5), _ar1(-0.8, 0.5))

    st_iid = analyze_stage(s_iid, temperature=298.15)
    st_cor = analyze_stage(s_cor, temperature=298.15)
    assert max(st_cor["replicates"][0]["g_by_state"]) > 4.0
    assert st_cor["sem_dg_kcal"] > 1.8 * st_iid["sem_dg_kcal"]


# ---------------------------------------------------------------------------
# QresFEP: shared two-stage completeness
# ---------------------------------------------------------------------------


def test_count_complete_mutation_replicates_requires_both_stages(tmp_path: Path):
    from QligFEP.analyze_resfep import count_complete_mutation_replicates

    fep = tmp_path / "FEP_ALA10GLY"
    run1 = fep / "FEP1" / "298" / "1"
    run1.mkdir(parents=True)
    (run1 / "foreign_bar.json").write_text(json.dumps({"temperature_K": 298.0, "total_delta_g_kcal": 0.094909}))
    n, leg = count_complete_mutation_replicates(fep, "298")
    assert n == 0 and leg.complete_replicates == []
    assert leg.crashed and "FEP2" in leg.crashed[0]

    run2 = fep / "FEP2" / "298" / "1"
    run2.mkdir(parents=True)
    (run2 / "foreign_bar.json").write_text(json.dumps({"temperature_K": 298.0, "total_delta_g_kcal": 1.0}))
    n, leg = count_complete_mutation_replicates(fep, 298.0)
    assert n == 1 and leg.complete_replicates == ["1"]
    assert leg.replicates["dG_bar"][0] == pytest.approx(1.094909)
