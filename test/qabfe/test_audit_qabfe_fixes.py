"""Batch 4 regression tests for QABFE Phase 3 audit fixes (AUD-002..032)."""

from __future__ import annotations

from contextlib import contextmanager
import math
import subprocess
from pathlib import Path

import numpy as np
import pytest


@contextmanager
def _capture_warnings():
    from QligFEP.logger import logger

    messages: list[str] = []
    sink = logger.add(messages.append, level="WARNING")
    try:
        yield messages
    finally:
        logger.remove(sink)

ROOT = Path(__file__).resolve().parents[2]
TYK2_DIR = ROOT / "test" / "qligfep" / "resources" / "tyk2_ejm_31_ejm_45"


@pytest.fixture
def qabfe_pkg():
    return pytest.importorskip("QligFEP.qabfe")


def _require_tyk2() -> tuple[Path, Path]:
    lig = TYK2_DIR / "ejm_31.sdf"
    prot = TYK2_DIR / "protein_neutralized.pdb"
    if not lig.is_file() or not prot.is_file():
        pytest.skip("Tyk2 test fixtures unavailable")
    return lig, prot


def _write_fhe(path: Path, src_l2: float, targets: list[float], rng: np.random.Generator, n_frames: int = 30) -> None:
    src_l1 = 1.0 - src_l2
    lines = [
        "# Q_FOREIGN_WORKS_V2",
        f"# target_state2_weights {' '.join(f'{w:.4f}' for w in targets)}",
        "# units kcal/mol",
    ]
    for step in range(1, n_frames + 1):
        vals = [0.0 if math.isclose(t, src_l2, abs_tol=1e-6) else float((t - src_l2) * 2.0 + rng.normal(0.0, 0.25)) for t in targets]
        vals_str = " ".join(f"{v:12.6f}" for v in vals)
        lines.append(f"{step * 100:8d} {src_l1:8.4f} {src_l2:8.4f} {vals_str}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")


def _write_boresch_log(path: Path, lam_eff: float, u_raw_values: np.ndarray) -> None:
    lines = ["# step idx r thA_deg thB_deg phA_deg phB_deg phC_deg U_raw lambda_eff U_scaled"]
    for idx, u_raw in enumerate(u_raw_values, start=1):
        lines.append(
            f"{idx * 100:6d} 1 5.000 90.000 90.000 0.000 0.000 0.000 "
            f"{float(u_raw):12.6f} {lam_eff:8.4f} {lam_eff * float(u_raw):12.6f}"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")


def _write_work_file(path: Path, direction: str, final_work: float) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        f"# Q_NEQ_ABFE_WORK_V1\n"
        f"# direction {direction}\n"
        f"# columns: step u lam_restr lam_elec lam_vdw dW W_total\n"
        f"   100  1.000000000000E+00  1.000000000000E+00  0.000000000000E+00  0.000000000000E+00 "
        f"{final_work: .12E} {final_work: .12E}\n"
        f"# FINAL_WORK  {final_work: .12E}\n"
    )


def test_aud002_stage_handoff_copies_final_window_restart(tmp_path: Path, qabfe_pkg):
    from QligFEP.qabfe.setup import QABFEConfig, QABFESetup

    lig, prot = _require_tyk2()
    out = tmp_path / "eq_abfe"
    cfg = QABFEConfig(
        ligand_sdf=lig,
        protein_pdb=prot,
        out_dir=out,
        mode="abfe",
        charge_mode="none",
        smoke=True,
        dry_run=True,
        run_pb=False,
    )
    manifest = QABFESetup(cfg).run()

    assert manifest["stages"]["complex/1.restr"]["final_re"] == "md_0000_1000.re"
    celec_sh = next((out / "complex" / "2.elec").glob("run*.sh")).read_text()
    cvdw_sh = next((out / "complex" / "3.vdw").glob("run*.sh")).read_text()
    wvdw_sh = next((out / "water" / "2.vdw").glob("run*.sh")).read_text()

    for sh in (celec_sh, cvdw_sh, wvdw_sh):
        assert "/FEP1/$temperature/$run_num/md_0000_1000.re" in sh
        assert "/eq5.re" not in sh
        assert 'if [ -s "$prev_re" ]; then cp "$prev_re" eq5.re && touch eq5.done; fi' in sh


def test_aud003_config_guards_and_vdw_window_warning(tmp_path: Path, monkeypatch, qabfe_pkg):
    from QligFEP.CLI import qabfe_cli
    from QligFEP.qabfe.neq import QNEQABFEConfig
    from QligFEP.qabfe.setup import QABFEConfig

    lig, prot = _require_tyk2()

    for bad_dt in ("3fs", "4fs"):
        with pytest.raises(ValueError, match="HMR"):
            QABFEConfig(ligand_sdf=lig, out_dir=tmp_path / f"eq_bad_{bad_dt}", mode="hydration", timestep=bad_dt)
        with pytest.raises(ValueError, match="HMR"):
            QNEQABFEConfig(ligand_sdf=lig, out_dir=tmp_path / f"neq_bad_{bad_dt}", mode="hydration", timestep=bad_dt)
    eq_3fs = QABFEConfig(
        ligand_sdf=lig, out_dir=tmp_path / "eq_3fs", mode="hydration",
        timestep="3fs", hmr_mass=2.5, fast_nonbond="on",
    )
    assert eq_3fs.nb_precision is None and eq_3fs.interval_non_bond == 16

    eq_cfg = QABFEConfig(
        ligand_sdf=lig,
        out_dir=tmp_path / "eq_ok",
        mode="hydration",
        timestep="4fs",
        hmr_mass=3.024,
        fast_nonbond="on",
        nb_precision="double",
    )
    assert eq_cfg.nb_precision == "double"
    assert eq_cfg.interval_non_bond == 12

    neq_cfg = QNEQABFEConfig(
        ligand_sdf=lig,
        out_dir=tmp_path / "neq_ok",
        mode="hydration",
        timestep="4fs",
        hmr_mass=3.024,
        fast_nonbond="on",
    )
    assert neq_cfg.nb_precision is None
    assert neq_cfg.interval_non_bond == 12

    eq_override = QABFEConfig(
        ligand_sdf=lig,
        out_dir=tmp_path / "eq_ov",
        mode="hydration",
        timestep="4fs",
        hmr_mass=3.024,
        interval_non_bond=25,
    )
    assert eq_override.interval_non_bond == 25

    monkeypatch.setattr(qabfe_cli, "setup_logger", lambda *a, **kw: None)
    with _capture_warnings() as messages:
        qabfe_cli.main_setup(
            [
                "--protocol", "eq",
                "--mode", "hydration",
                "--ligand", str(lig),
                "--n-vdw-windows", "21",
                "--dry-run",
                "--skip-pb",
                "-o", str(tmp_path / "cli_vdw21"),
            ]
        )
    assert any("tail-dense" in msg for msg in messages), messages


def test_aud004_t3p_water_order_and_cysbond_warning(tmp_path: Path, qabfe_pkg):
    from QligFEP.qabfe.charge_correction import WATER_RESNAMES, detect_cysbonds
    from QligFEP.qabfe.setup import QABFEConfig, QABFESetup
    from QligFEP.qabfe.superposition import WATER_RESNAMES as SUP_WATER_RESNAMES

    assert "T3P" in WATER_RESNAMES
    assert "T3P" in SUP_WATER_RESNAMES

    lig, prot = _require_tyk2()
    prot_t3p = tmp_path / "prot_t3p.pdb"
    t3p_lines = (
        "ATOM   9001  O   T3P A 999      12.700  22.500 -29.500  1.00  0.00           O  \n"
        "ATOM   9002  H1  T3P A 999      13.460  23.080 -29.500  1.00  0.00           H  \n"
        "ATOM   9003  H2  T3P A 999      11.940  23.080 -29.500  1.00  0.00           H  \n"
    )
    prot_t3p.write_text(prot.read_text().rstrip() + "\n" + t3p_lines)

    out = tmp_path / "t3p_abfe"
    QABFESetup(
        QABFEConfig(
            ligand_sdf=lig,
            protein_pdb=prot_t3p,
            out_dir=out,
            mode="abfe",
            charge_mode="none",
            smoke=True,
            dry_run=True,
            run_pb=False,
        )
    ).run()

    merged = (out / "complex" / "complex_merged.pdb").read_text().splitlines()
    lig_idxs = [i for i, ln in enumerate(merged) if " LIG " in ln]
    t3p_idxs = [i for i, ln in enumerate(merged) if " T3P " in ln]
    assert lig_idxs and t3p_idxs
    assert max(lig_idxs) < min(t3p_idxs)

    # CYS pair < 2.5 A without CYX emits warning; CYX pair < 2.5 A produces addbond
    cys_records = [
        ["ATOM  ", 1, "SG", " ", "CYS", "A", 10, " ", 0.0, 0.0, 0.0, 1.0, 0.0, " S"],
        ["ATOM  ", 2, "SG", " ", "CYS", "A", 20, " ", 2.03, 0.0, 0.0, 1.0, 0.0, " S"],
    ]
    with _capture_warnings() as messages:
        assert detect_cysbonds(cys_records, "auto") == []
    assert any("CYS SG-SG" in msg for msg in messages), messages

    cyx_records = [
        ["ATOM  ", 1, "SG", " ", "CYX", "A", 10, " ", 0.0, 0.0, 0.0, 1.0, 0.0, " S"],
        ["ATOM  ", 2, "SG", " ", "CYX", "A", 20, " ", 2.03, 0.0, 0.0, 1.0, 0.0, " S"],
    ]
    assert detect_cysbonds(cyx_records, "auto") == ["addbond 10:SG 20:SG y"]


def test_aud005_and_coion_env_net_charge_perstate_born(tmp_path: Path, monkeypatch, qabfe_pkg):
    from QligFEP.qabfe import charge_correction as cc

    fake_apbs = tmp_path / "apbs"
    fake_apbs.write_text("#!/bin/sh\n")

    seen: list[tuple[str, float, float]] = []

    def fake_run_apbs_pair(apbs_path, workdir, pqr_path, *args, **kwargs):
        charges = [
            float(ln.split()[-2])
            for ln in pqr_path.read_text().splitlines()
            if ln.startswith(("ATOM", "HETATM"))
        ]
        seen.append((pqr_path.name, float(sum(charges)), float(max((abs(q) for q in charges), default=0.0))))
        if pqr_path.name == "state1.pqr":
            return -10.0, -15.0  # dg_pb_s1 = -5.0
        if pqr_path.name == "iso_state2.pqr":
            return -2.0, -8.5  # dg_pb_iso_s2 = -6.5
        return -4.0, -7.0  # dg_pb_s2 = -3.0

    monkeypatch.setattr(cc, "_run_apbs_pair", fake_run_apbs_pair)

    pqr_lig = np.array([[0.0, 0.0, 0.0, 1.0, 2.0]], dtype=float)
    res_pb = cc.compute_pb_outer_sphere_correction(
        pqr_lig,
        center=(0.0, 0.0, 0.0),
        sphere_radius=25.0,
        env_net_charge=-1.0,
        subtract_isotropic_born=True,
        apbs_bin=fake_apbs,
    )
    # AUD-005: State 1 is evaluated even though q_s1 = +1 + (-1) = 0; C5 runs same-grid iso_state2.pqr
    assert [name for name, _, _ in seen] == ["state1.pqr", "state2.pqr", "iso_state2.pqr"]
    assert res_pb["q_total_state1"] == pytest.approx(0.0, abs=1e-9)
    assert res_pb["q_total_state2"] == pytest.approx(-1.0, abs=1e-9)
    assert res_pb["dg_pb_state1_kcal"] == pytest.approx(-5.0, abs=1e-9)
    assert res_pb["dg_pb_state2_kcal"] == pytest.approx(-3.0, abs=1e-9)
    expected_iso_pb = cc.analytical_born_sphere(0.0, 25.0) - cc.analytical_born_sphere(-1.0, 25.0)
    assert res_pb["dg_born_iso_analytic_kcal"] == pytest.approx(expected_iso_pb, abs=1e-9)
    assert res_pb["dg_pb_iso_grid_kcal"] == pytest.approx(6.5, abs=1e-9)
    assert res_pb["dg_born_iso_subtracted_kcal"] == pytest.approx(6.5, abs=1e-9)
    assert res_pb["dg_pb_outer_kcal"] == pytest.approx(res_pb["dg_pb_outer_raw_kcal"] - 6.5)

    # coion + Fix 3: coion_residual defaults to env_charge_mode="none" (never injects monolithic r=0 charge)
    seen.clear()
    pqr_coion = np.array([[0.0, 0.0, 0.0, 1.0, 2.0], [15.0, 0.0, 0.0, 0.0, 2.0]], dtype=float)
    res_coion = cc.compute_pb_outer_sphere_correction(
        pqr_coion,
        center=(0.0, 0.0, 0.0),
        sphere_radius=25.0,
        coion_atom_index=1,
        coion_charge=1.0,
        env_net_charge=-1.0,
        subtract_isotropic_born=True,
        apbs_bin=fake_apbs,
    )
    assert [name for name, _, _ in seen] == ["state1.pqr", "state2.pqr"]
    assert res_coion["env_charge_mode"] == "none"
    assert res_coion["env_net_charge"] == pytest.approx(0.0, abs=1e-9)
    assert res_coion["q_total_state1"] == pytest.approx(1.0, abs=1e-9)
    assert res_coion["q_total_state2"] == pytest.approx(1.0, abs=1e-9)
    assert res_coion["dg_born_iso_subtracted_kcal"] == pytest.approx(0.0, abs=1e-9)
    assert res_coion["dg_pb_outer_kcal"] == pytest.approx(res_coion["dg_pb_outer_raw_kcal"])

    # Opt-in env_charge_mode="distributed" uses actual interior atoms (never r=0 monopole)
    seen.clear()
    env_pqr = np.array([[8.0, 0.0, 0.0, -0.5, 1.7], [-8.0, 0.0, 0.0, -0.5, 1.7]], dtype=float)
    res_coion_dist = cc.compute_pb_outer_sphere_correction(
        pqr_coion,
        center=(0.0, 0.0, 0.0),
        sphere_radius=25.0,
        coion_atom_index=1,
        coion_charge=1.0,
        env_charge_mode="distributed",
        env_distributed_pqr=env_pqr,
        subtract_isotropic_born=True,
        apbs_bin=fake_apbs,
    )
    assert [name for name, _, _ in seen] == ["state1.pqr", "state2.pqr"]
    assert res_coion_dist["env_charge_mode"] == "distributed"
    assert res_coion_dist["env_net_charge"] == pytest.approx(-1.0, abs=1e-9)
    assert res_coion_dist["q_total_state1"] == pytest.approx(0.0, abs=1e-9)
    assert res_coion_dist["q_total_state2"] == pytest.approx(0.0, abs=1e-9)
    assert res_coion_dist["dg_born_iso_subtracted_kcal"] == pytest.approx(0.0, abs=1e-9)


def test_aud019_omp_threads_and_neq_missing_snapshot_fails_nonzero(tmp_path: Path, qabfe_pkg):
    from QligFEP.qabfe.neq import QNEQABFEConfig, QNEQABFESetup
    from QligFEP.qabfe.setup import QABFEConfig, QABFESetup

    lig, _ = _require_tyk2()
    eq_out = tmp_path / "eq_omp"
    QABFESetup(
        QABFEConfig(ligand_sdf=lig, out_dir=eq_out, mode="hydration", smoke=True, dry_run=True, run_pb=False)
    ).run()
    eq_sh = next((eq_out / "water" / "1.elec").glob("run*.sh")).read_text()
    assert "export OMP_NUM_THREADS=1" in eq_sh

    neq_out = tmp_path / "neq_omp"
    neq_manifest = QNEQABFESetup(
        QNEQABFEConfig(ligand_sdf=lig, out_dir=neq_out, mode="hydration", smoke=True, dry_run=True, run_pb=False)
    ).run()
    eq_dir = Path(neq_manifest["legs"]["water"]["water_coupled_eq"]["dir"])
    neq_eq_sh = next(eq_dir.glob("run*.sh")).read_text()
    neq_sw_sh_path = next((neq_out / "water" / "forward").glob("run*.sh"))
    neq_sw_sh = neq_sw_sh_path.read_text()
    assert "export OMP_NUM_THREADS=1" in neq_eq_sh
    assert "export OMP_NUM_THREADS=1" in neq_sw_sh
    assert 'exit 1; fi' in neq_sw_sh

    # Verify missing snapshot check actually exits non-zero in bash
    # Extract the snapshot check line and run against a non-existent snapdir
    snap_line = next(ln for ln in neq_sw_sh.splitlines() if "snap_${sw}.re" in ln)
    proc = subprocess.run(
        ["bash", "-c", f'set -eo pipefail; snapdir="{tmp_path / "missing"}"; sw=1; {snap_line}'],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode != 0
    assert "Missing snapshot" in proc.stderr


def test_aud020_analysis_flags_incomplete_windows_replicates_and_stages(tmp_path: Path, qabfe_pkg):
    import json

    from QligFEP.qabfe.analysis import analyze_abfe

    rng = np.random.default_rng(123)
    proj = tmp_path / "proj"
    proj.mkdir()
    manifest = {
        "mode": "abfe",
        "config": {"replicates": 2},
        "stages": {
            "water/1.elec": {"lambdas": [0.0, 0.5, 1.0]},
            "water/2.vdw": {"lambdas": [0.0, 0.5, 1.0]},
            "complex/1.restr": {"lambdas": [0.0, 1.0]},
            "complex/2.elec": {"lambdas": [0.0, 0.5, 1.0]},
            "complex/3.vdw": {"lambdas": [0.0, 0.5, 1.0]},
        },
    }
    (proj / "run_manifest.json").write_text(json.dumps(manifest))

    # water/1.elec: rep 1 missing lambda 0.5 -> INCOMPLETE_WINDOWS; only 1 rep -> MISSING_REPLICATES
    w_elec_r1 = proj / "water" / "1.elec" / "FEP1" / "298.15" / "1"
    _write_fhe(w_elec_r1 / "md_1000_0000.fhe", 0.0, [0.0, 0.5, 1.0], rng)
    _write_fhe(w_elec_r1 / "md_0000_1000.fhe", 1.0, [0.0, 0.5, 1.0], rng)

    # water/2.vdw: complete 2 reps x 3 windows
    for rep in ("1", "2"):
        rdir = proj / "water" / "2.vdw" / "FEP1" / "298.15" / rep
        for l2, stem in ((0.0, "md_1000_0000"), (0.5, "md_0500_0500"), (1.0, "md_0000_1000")):
            _write_fhe(rdir / f"{stem}.fhe", l2, [0.0, 0.5, 1.0], rng)

    # complex/1.restr & 2.elec present (1 rep each), complex/3.vdw missing -> MISSING_STAGES
    c_restr = proj / "complex" / "1.restr" / "FEP1" / "298.15" / "1"
    _write_boresch_log(c_restr / "md_1000_0000.boresch", 0.0, rng.normal(1.0, 0.2, size=20))
    _write_boresch_log(c_restr / "md_0000_1000.boresch", 1.0, rng.normal(1.0, 0.2, size=20))

    c_elec = proj / "complex" / "2.elec" / "FEP1" / "298.15" / "1"
    for l2, stem in ((0.0, "md_1000_0000"), (0.5, "md_0500_0500"), (1.0, "md_0000_1000")):
        _write_fhe(c_elec / f"{stem}.fhe", l2, [0.0, 0.5, 1.0], rng)

    res = analyze_abfe(proj)
    assert "INCOMPLETE_WINDOWS" in res["stages"]["water/1.elec"]["qc_flags"]
    assert "MISSING_REPLICATES" in res["stages"]["water/1.elec"]["qc_flags"]
    assert "MISSING_REPLICATES" not in res["stages"]["water/2.vdw"]["qc_flags"]
    assert "MISSING_STAGES" in res["qc_flags"]
    assert res["missing_stages"] == ["complex/3.vdw"]


def test_aud021_dry_run_defers_apbs_and_is_heavy_atom_record(tmp_path: Path, monkeypatch, qabfe_pkg):
    from QligFEP.qabfe import charge_correction as cc
    from QligFEP.qabfe import setup as setup_mod

    assert cc.is_heavy_atom_record(["ATOM  ", 1, "1HB2", " ", "ALA", "A", 1, " ", 0, 0, 0, 1, 0, ""]) is False
    assert cc.is_heavy_atom_record(["ATOM  ", 2, "HG", " ", "MET", "A", 1, " ", 0, 0, 0, 1, 0, "HG"]) is True
    assert cc.is_heavy_atom_record(["ATOM  ", 3, "H", " ", "ALA", "A", 1, " ", 0, 0, 0, 1, 0, "H"]) is False
    assert cc.is_heavy_atom_record(["ATOM  ", 4, "CA", " ", "ALA", "A", 1, " ", 0, 0, 0, 1, 0, "C"]) is True

    lig_dir = tmp_path / "lig"
    lig_dir.mkdir()
    for ext in (".pdb", ".prm", ".sdf"):
        (lig_dir / f"ejm_31{ext}").write_text((TYK2_DIR / f"ejm_31{ext}").read_text())
    # Shift first charge by +1 so charge_mode='coion' triggers charge correction path
    lib_lines = (TYK2_DIR / "ejm_31.lib").read_text().splitlines()
    out_lib = []
    in_atoms = False
    shifted = False
    for ln in lib_lines:
        s = ln.strip()
        if s.startswith("["):
            in_atoms = s.lower() == "[atoms]"
            out_lib.append(ln)
        elif in_atoms and not shifted and s and not s.startswith(("!", "*")):
            parts = ln.split()
            out_lib.append(f"   {parts[0]:<4s}{parts[1]:<10s}{parts[2]:<15s}{float(parts[3]) + 1.0:>7.3f}")
            shifted = True
        else:
            out_lib.append(ln)
    (lig_dir / "ejm_31.lib").write_text("\n".join(out_lib) + "\n")

    out = tmp_path / "dry_apbs"
    stale_qprep = out / "complex" / "1.restr" / "inputfiles" / "qprep.out"
    stale_qprep.parent.mkdir(parents=True, exist_ok=True)
    stale_qprep.write_text("total charge of not excluded:  -5.000\n")

    fake_apbs = tmp_path / "apbs"
    fake_apbs.write_text("#!/bin/sh\n")
    monkeypatch.setattr(
        setup_mod,
        "compute_pb_outer_sphere_correction",
        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("APBS must not run under --dry-run")),
    )

    with _capture_warnings() as messages:
        manifest = setup_mod.QABFESetup(
            setup_mod.QABFEConfig(
                ligand_sdf=lig_dir / "ejm_31.sdf",
                protein_pdb=TYK2_DIR / "protein_neutralized.pdb",
                out_dir=out,
                mode="abfe",
                charge_mode="pb",
                apbs_bin=fake_apbs,
                smoke=True,
                dry_run=True,
                run_pb=True,
            )
        ).run()
    assert manifest["complex_env_net_charge"] == 0.0
    assert manifest["apbs_deferred_dry_run"] is True
    assert manifest["dg_charge_kcal"] == 0.0
    assert any("Deferring APBS" in msg for msg in messages), messages


def test_aud022_neq_incomplete_replicates_uses_pooled_bar(tmp_path: Path, qabfe_pkg):
    from QligFEP.qabfe.neq import _analyze_neq_leg

    rng = np.random.default_rng(7)
    leg = tmp_path / "water"
    dg_true = 2.0
    # Rep 1: 12 forward & 12 reverse well-overlapping switches
    for sw in range(1, 13):
        _write_work_file(leg / "forward" / "298.15" / "1" / str(sw) / "switch.work", "forward", float(rng.normal(dg_true + 0.5, 0.4)))
        _write_work_file(leg / "reverse" / "298.15" / "1" / str(sw) / "switch.work", "reverse", float(rng.normal(-dg_true + 0.5, 0.4)))
    # Rep 2: 12 forward switches, only 2 extreme reverse switches (triggers INCOMPLETE_REPLICATES + fallback to pooled)
    for sw in range(1, 13):
        _write_work_file(leg / "forward" / "298.15" / "2" / str(sw) / "switch.work", "forward", float(rng.normal(dg_true + 0.5, 0.4)))
    for sw in range(1, 3):
        _write_work_file(leg / "reverse" / "298.15" / "2" / str(sw) / "switch.work", "reverse", 15.0 + sw)

    res = _analyze_neq_leg(leg, temperature=298.15, n_boot=20, seed=42)
    assert "INCOMPLETE_REPLICATES" in res["qc_flags"]
    assert res["dg_kcal"] == pytest.approx(res["pooled"]["dg_bar_kcal"], abs=1e-12)
    assert res["sem_kcal"] == pytest.approx(res["pooled"]["err_kcal"], abs=1e-12)


def test_aud032_boresch_temperature_and_half_split_hysteresis(tmp_path: Path, qabfe_pkg):
    from QligFEP.qabfe.analysis import HIGH_HYSTERESIS_KCAL, analyze_stage
    from QligFEP.qabfe.anchors import select_boresch_anchors
    from QligFEP.qabfe.restraint_math import analytical_dg_restr

    lig, prot = _require_tyk2()
    # Write a minimal complex PDB for anchor selection
    from QligFEP.qabfe.setup import QABFEConfig, QABFESetup

    out = tmp_path / "temp_test"
    QABFESetup(
        QABFEConfig(ligand_sdf=lig, protein_pdb=prot, out_dir=out, mode="abfe", charge_mode="none", smoke=True, dry_run=True, run_pb=False)
    ).run()
    merged = out / "complex" / "complex_merged.pdb"

    params, diag_310 = select_boresch_anchors(merged, lig_resname="LIG", temperature=310.0)
    assert diag_310["dg_restr_on_bulk_kcal"] == pytest.approx(analytical_dg_restr(params, temperature=310.0), abs=1e-9)
    assert abs(diag_310["dg_restr_on_bulk_kcal"] - analytical_dg_restr(params, temperature=298.15)) > 0.05

    # Half-split hysteresis on .boresch logs (first half ~ 0.5 kcal/mol, second half ~ 6.5 kcal/mol)
    stage_dir = tmp_path / "1.restr"
    rdir = stage_dir / "FEP1" / "298.15" / "1"
    u0 = np.concatenate([np.full(20, 0.5), np.full(20, 6.5)])
    u1 = np.concatenate([np.full(20, 0.5), np.full(20, 6.5)])
    _write_boresch_log(rdir / "md_1000_0000.boresch", 0.0, u0)
    _write_boresch_log(rdir / "md_0000_1000.boresch", 1.0, u1)

    st = analyze_stage(stage_dir)
    assert st["replicates"][0]["max_half_split_hysteresis_kcal"] > HIGH_HYSTERESIS_KCAL
    assert "HIGH_HYSTERESIS" in st["qc_flags"]
def test_aud036_ilf_serial_uses_serial_qdyn_without_mpirun(tmp_path: Path, qabfe_pkg):
    from QligFEP.CLI import qabfe_cli
    from QligFEP.qabfe.neq import QNEQABFEConfig, QNEQABFESetup

    lig, _ = _require_tyk2()
    q_bin_dir = tmp_path / "qbin"
    q_bin_dir.mkdir()
    for b in ("qdyn", "qdynp", "qprep", "qfep"):
        (q_bin_dir / b).write_text("#!/bin/sh\n")

    out_eq = tmp_path / "eq_ilf_serial"
    qabfe_cli.main_setup(
        [
            "--protocol", "eq",
            "--mode", "hydration",
            "--ligand", str(lig),
            "--cluster", "ILF_SERIAL",
            "--q-bin", str(q_bin_dir),
            "--smoke",
            "--dry-run",
            "--skip-pb",
            "-o", str(out_eq),
        ]
    )
    eq_sh = (out_eq / "water" / "1.elec" / "runILF_SERIAL.sh").read_text()
    assert f"qdyn={q_bin_dir / 'qdyn'}" in eq_sh
    assert "qdynp" not in eq_sh
    assert "mpirun" not in eq_sh
    assert "time $qdyn " in eq_sh

    out_neq = tmp_path / "neq_ilf_serial"
    neq_manifest = QNEQABFESetup(
        QNEQABFEConfig(
            ligand_sdf=lig,
            out_dir=out_neq,
            mode="hydration",
            cluster="ILF_SERIAL",
            q_bin=q_bin_dir,
            smoke=True,
            dry_run=True,
            run_pb=False,
        )
    ).run()
    eq_dir = Path(neq_manifest["legs"]["water"]["water_coupled_eq"]["dir"])
    neq_eq_sh = (eq_dir / "runILF_SERIAL.sh").read_text()
    assert f"qdynp={q_bin_dir / 'qdyn'}" in neq_eq_sh
    assert not str(q_bin_dir / "qdynp") in neq_eq_sh
    assert "mpirun" not in neq_eq_sh
    assert "time $qdynp " in neq_eq_sh
def test_aud040_and_aud041_4fs_ramping_hmr_qatoms_and_modules_source(tmp_path: Path, qabfe_pkg):
    from QligFEP.qabfe.neq import QNEQABFEConfig, QNEQABFESetup
    from QligFEP.qabfe.setup import QABFEConfig, QABFESetup
    from QligFEP.settings.settings import CLUSTER_DICT

    for cname in ("ILF", "ILF_SERIAL"):
        mods = CLUSTER_DICT[cname]["MODULES"]
        assert "source /etc/profile.d/2-modulepath.sh" in mods
        assert "source /etc/profile.d/modules.sh" in mods
        assert mods.index("modules.sh") < mods.index("module purge")

    lig, _ = _require_tyk2()
    out_eq = tmp_path / "eq_ramp"
    QABFESetup(
        QABFEConfig(
            ligand_sdf=lig,
            out_dir=out_eq,
            mode="hydration",
            cluster="ILF_SERIAL",
            timestep="4fs",
            hmr_mass=3.024,
            fast_nonbond="on",
            smoke=True,
            dry_run=True,
            run_pb=False,
        )
    ).run()
    sh_eq = (out_eq / "water" / "1.elec" / "runILF_SERIAL.sh").read_text()
    assert "source /etc/profile.d/modules.sh" in sh_eq
    eq_in = out_eq / "water" / "1.elec" / "inputfiles"
    for fname, exp_dt, exp_nb in (
        ("eq1.inp", "0.1", "25"),
        ("eq2.inp", "1.0", "25"),
        ("eq3.inp", "2.0", "25"),
        ("eq4.inp", "2.0", "25"),
        ("eq5.inp", "2.0", "25"),
    ):
        txt = (eq_in / fname).read_text()
        assert f"stepsize                  {exp_dt}" in txt
        assert f"non_bond                  {exp_nb}" in txt
        assert "hmr_qatoms" not in txt

    out_neq = tmp_path / "neq_ramp"
    neq_m = QNEQABFESetup(
        QNEQABFEConfig(
            ligand_sdf=lig,
            out_dir=out_neq,
            mode="hydration",
            cluster="ILF_SERIAL",
            timestep="4fs",
            hmr_mass=3.024,
            fast_nonbond="on",
            smoke=True,
            dry_run=True,
            run_pb=False,
        )
    ).run()
    neq_eq_in = Path(neq_m["legs"]["water"]["water_coupled_eq"]["dir"]) / "inputfiles"
    assert "stepsize                  1.0" in (neq_eq_in / "eq2.inp").read_text()
    assert "stepsize                  2.0" in (neq_eq_in / "eq5.inp").read_text()
    assert "non_bond                  25" in (neq_eq_in / "eq5.inp").read_text()
    assert "hmr_qatoms" not in (neq_eq_in / "eq5.inp").read_text()

    # Opt-in hmr_qatoms=True emits hmr_qatoms on explicitly
    out_optin = tmp_path / "eq_ramp_optin"
    QABFESetup(
        QABFEConfig(
            ligand_sdf=lig,
            out_dir=out_optin,
            mode="hydration",
            cluster="ILF_SERIAL",
            timestep="4fs",
            hmr_mass=3.024,
            hmr_qatoms=True,
            fast_nonbond="on",
            smoke=True,
            dry_run=True,
            run_pb=False,
        )
    ).run()
    assert "hmr_qatoms                on" in (out_optin / "water" / "1.elec" / "inputfiles" / "eq5.inp").read_text()


def test_qabfe_legacy_4dec_manifest_3dec_windows_matching_and_guards(tmp_path: Path, qabfe_pkg):
    from QligFEP.qabfe.analysis import _find_missing_expected_windows, analyze_stage
    from QligFEP.qabfe.setup import _default_windows

    # 1. Legacy 4-decimal expected_windows vs 3-decimal observed windows -> complete, no INCOMPLETE_WINDOWS
    legacy_4dec = [round(float(x), 4) for x in np.linspace(0.0, 1.0, 15)]
    obs_3dec = [round(float(x), 3) for x in np.linspace(0.0, 1.0, 15)]
    assert _find_missing_expected_windows(legacy_4dec, obs_3dec) == []

    rng = np.random.default_rng(77)
    sdir = tmp_path / "water_1_elec"
    rdir = sdir / "FEP1" / "298.15" / "1"
    for w in obs_3dec:
        stem = f"md_{round(1.0 - w, 3):.3f}".replace(".", "") + "_" + f"{w:.3f}".replace(".", "")
        _write_fhe(rdir / f"{stem}.fhe", w, obs_3dec, rng)

    res = analyze_stage(sdir, temperature=298.15, skip=0, expected_windows=legacy_4dec, expected_replicates=1)
    assert res["complete"] is True
    assert "INCOMPLETE_WINDOWS" not in res["qc_flags"]

    # 2. Missing window (0.071), shifted interior window (0.501 vs 0.5), and missing 0.0 endpoint
    missing_one = [w for w in obs_3dec if w != 0.071]
    assert _find_missing_expected_windows(legacy_4dec, missing_one) == [0.0714]

    sdir_missing = tmp_path / "water_1_elec_missing"
    rdir_m = sdir_missing / "FEP1" / "298.15" / "1"
    for w in missing_one:
        stem = f"md_{round(1.0 - w, 3):.3f}".replace(".", "") + "_" + f"{w:.3f}".replace(".", "")
        _write_fhe(rdir_m / f"{stem}.fhe", w, missing_one, rng)
    res_m = analyze_stage(sdir_missing, temperature=298.15, skip=0, expected_windows=legacy_4dec, expected_replicates=1)
    assert res_m["complete"] is False
    assert "INCOMPLETE_WINDOWS" in res_m["qc_flags"]

    shifted = [0.501 if w == 0.5 else w for w in obs_3dec]
    assert _find_missing_expected_windows(legacy_4dec, shifted) == [0.5]

    assert _find_missing_expected_windows([0.0, 0.5, 1.0], [0.0004, 0.5, 1.0]) == [0.0]

    # 3. Close expected windows cannot cross-match 0.0 twice (one-to-one enforcement)
    assert _find_missing_expected_windows([0.0, 0.0004, 0.5, 1.0], [0.0, 0.5, 1.0]) == [0.0004]

    # 4. _default_windows(15) matches 3-decimal formatting identically
    w15 = _default_windows(15)
    assert w15 == [float(f"{w:.3f}") for w in w15]


def test_qabfe_precomputed_foreign_bar_and_gui_guard(tmp_path: Path, qabfe_pkg):
    import json
    import time
    from QligFEP.gui.services.qabfe_service import load_qabfe_run
    from QligFEP.qabfe.analysis import analyze_abfe, analyze_stage

    hyd = tmp_path / "hyd_gui_guard"
    manifest = {
        "mode": "hydration",
        "protocol": "eq",
        "temperature_K": 298.15,
        "dg_charge_water_kcal": 0.0,
        "config": {"replicates": 1},
        "stages": {
            "water/1.elec": {"lambdas": [0.0, 1.0]},
            "water/2.vdw": {"lambdas": [0.0, 1.0]},
        },
    }
    hyd.mkdir(parents=True, exist_ok=True)
    (hyd / "run_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    rng = np.random.default_rng(11)
    for st in ("1.elec", "2.vdw"):
        rdir = hyd / "water" / st / "FEP1" / "298.15" / "1"
        _write_fhe(rdir / "md_1000_0000.fhe", 0.0, [0.0, 1.0], rng, n_frames=24)
        _write_fhe(rdir / "md_0000_1000.fhe", 1.0, [0.0, 1.0], rng, n_frames=24)

    # Exceeding auto_compute_max_mb triggers needs_compute guard instead of heavy raw-.fhe MBAR
    guarded = load_qabfe_run(hyd, cache=False, recompute=False, auto_compute_max_mb=0.0001)
    assert guarded["status"] == "needs_compute"
    assert guarded["needs_recompute"] is True
    assert "NEEDS_COMPUTE" in guarded["qc_flags"]
    assert guarded["dg_total_kcal"] is None

    # Adding fresh foreign_bar.json enables instant BAR_PRECOMPUTED analysis & bypasses raw guard
    time.sleep(0.02)
    for st, dg_val in (("1.elec", -4.0), ("2.vdw", 1.5)):
        rdir = hyd / "water" / st / "FEP1" / "298.15" / "1"
        fb_payload = {
            "temperature_K": 298.15,
            "frame_selection": {"skip": 0, "stride": 1},
            "windows": [0.0, 1.0],
            "total_delta_g_kcal": dg_val,
            "total_delta_g_sem_kcal": 0.12,
            "adjacent": [
                {
                    "lambda2_i": 0.0,
                    "lambda2_j": 1.0,
                    "delta_g_kcal": dg_val,
                    "delta_g_sem_kcal": 0.12,
                    "overlap_gap_kT": 0.25,
                    "fermi_acceptance_forward": 0.41,
                    "fermi_acceptance_reverse": 0.40,
                }
            ],
        }
        (rdir / "foreign_bar.json").write_text(json.dumps(fb_payload), encoding="utf-8")

    st_res = analyze_stage(
        hyd / "water" / "1.elec",
        temperature=298.15,
        skip=0,
        expected_windows=[0.0, 1.0],
        expected_replicates=1,
        prefer_precomputed=True,
    )
    assert st_res["replicates"][0]["estimator"] == "BAR_PRECOMPUTED"
    assert st_res["replicates"][0]["source"] == "foreign_bar.json"
    assert st_res["mean_dg_kcal"] == pytest.approx(-4.0)

    loaded = load_qabfe_run(hyd, cache=False, recompute=False, auto_compute_max_mb=0.0001)
    assert loaded["status"] == "complete"
    assert loaded["needs_recompute"] is False
    assert loaded["dg_total_kcal"] == pytest.approx(2.5)

    # Full analyze_abfe with prefer_precomputed=True works directly as well
    abfe_pre = analyze_abfe(hyd, temperature=298.15, prefer_precomputed=True)
    assert abfe_pre["dG_hyd_kcal"] == pytest.approx(2.5)
