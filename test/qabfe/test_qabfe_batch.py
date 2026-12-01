"""Tests for multi-ligand QABFE batch setup (`qabfe_batch`, `qabfe --sdf-batch`) and analysis (`qabfe_analyze --batch`)."""

from __future__ import annotations

import csv
import json
import shutil
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from rdkit import Chem

from QligFEP.CLI import qabfe_cli
from QligFEP.gui.services.qabfe_service import load_qabfe_batch
from QligFEP.pipeline.qabfe_batch import (
    BatchLigandSpec,
    analyze_qabfe_batch,
    extract_batch_ligands,
    run_qabfe_batch,
)
from QligFEP.restraints.hydrogen_utils import are_hydrogens_at_end

ROOT = Path(__file__).resolve().parents[2]
RESOURCES = ROOT / "test" / "qligfep" / "resources"
TYK2_DIR = RESOURCES / "tyk2_ejm_31_ejm_45"
TYK2_PROTEIN = TYK2_DIR / "protein_neutralized.pdb"
TYK2_SDF = RESOURCES / "tyk2_ligands.sdf"


def _copy_preparam_batch(dest: Path, *, exp_values: dict[str, float] | None = None) -> Path:
    """Create a 2-ligand directory backed by pre-parameterized ejm_31 / ejm_45 fixtures."""
    dest.mkdir(parents=True, exist_ok=True)
    exp_map = exp_values or {"ejm_31": -9.54, "ejm_45": -9.59}
    for name in ("ejm_31", "ejm_45"):
        for ext in (".pdb", ".lib", ".prm"):
            shutil.copy2(TYK2_DIR / f"{name}{ext}", dest / f"{name}{ext}")
        sup = Chem.SDMolSupplier(str(TYK2_DIR / f"{name}.sdf"), removeHs=False, sanitize=True)
        mol = sup[0]
        assert mol is not None
        mol.SetProp("_Name", name)
        if name in exp_map:
            mol.SetProp("r_exp_dg", f"{exp_map[name]:.3f}")
        writer = Chem.SDWriter(str(dest / f"{name}.sdf"))
        writer.SetKekulize(False)
        writer.write(mol)
        writer.close()
    return dest


def test_extract_batch_ligands_from_multimol_sdf_and_dir(tmp_path: Path) -> None:
    out_multi = tmp_path / "extracted_multi"
    specs_multi = extract_batch_ligands(TYK2_SDF, out_multi, exp_key="r_exp_dg")
    assert len(specs_multi) >= 10
    first = specs_multi[0]
    assert first.sdf_path.is_file()
    assert first.exp_dg_kcal is not None
    mol = Chem.SDMolSupplier(str(first.sdf_path), removeHs=False, sanitize=False)[0]
    assert mol is not None
    assert are_hydrogens_at_end(mol)

    lig_dir = _copy_preparam_batch(tmp_path / "lig_dir")
    specs_dir = extract_batch_ligands(lig_dir, tmp_path / "extracted_dir", exp_key="r_exp_dg")
    assert [s.name for s in specs_dir] == ["ejm_31", "ejm_45"]
    assert specs_dir[0].pdb_path is not None and specs_dir[0].lib_path is not None
    assert specs_dir[0].exp_dg_kcal == pytest.approx(-9.54, abs=1e-3)
    assert specs_dir[1].exp_dg_kcal == pytest.approx(-9.59, abs=1e-3)


def test_run_qabfe_batch_parallel_qparams_and_resume(tmp_path: Path) -> None:
    # Build a 2-ligand SDF (no pre-existing .lib/.prm) to exercise parallel qparams + resume
    sup = Chem.SDMolSupplier(str(TYK2_SDF), removeHs=False, sanitize=True)
    subset_mols = [m for m in sup if m is not None][:2]
    multi_sdf = tmp_path / "two_tyk2.sdf"
    writer = Chem.SDWriter(str(multi_sdf))
    writer.SetKekulize(False)
    for mol in subset_mols:
        writer.write(mol)
    writer.close()

    qparams_calls: list[str] = []

    def fake_qparams(spec: BatchLigandSpec, out_dir: Path) -> None:
        qparams_calls.append(spec.name)
        src_name = "ejm_31" if len(qparams_calls) % 2 == 1 else "ejm_45"
        for ext in (".pdb", ".lib", ".prm"):
            shutil.copy2(TYK2_DIR / f"{src_name}{ext}", out_dir / f"{spec.name}{ext}")

    batch_out = tmp_path / "batch_eq"
    manifest = run_qabfe_batch(
        ligands=multi_sdf,
        out_dir=batch_out,
        protein_pdb=TYK2_PROTEIN,
        protocol="eq",
        mode="abfe",
        timestep="3fs",
        hmr_mass=2.5,
        thermostat="csvr",
        tau_t=100.0,
        water_radius=22.0,
        charge_mode="coion",
        replicates=1,
        workers=2,
        smoke=True,
        dry_run=True,
        run_pb=False,
        qparams_fn=fake_qparams,
    )

    assert len(qparams_calls) == 2
    assert manifest["n_total"] == 2
    assert manifest["n_prepared"] == 2
    assert manifest["n_failed"] == 0
    assert (batch_out / "batch_manifest.json").is_file()
    assert (batch_out / "_shared_protein" / "receptor_prep.json").is_file()
    assert (batch_out / "exp_dg.json").is_file()
    assert (batch_out / "experimental.csv").is_file()
    assert (batch_out / "submit_batch.sh").is_file()

    # Validate submit_batch.sh syntax
    bash_check = subprocess.run(["bash", "-n", str(batch_out / "submit_batch.sh")], capture_output=True, text=True)
    assert bash_check.returncode == 0, bash_check.stderr

    # Verify forwarding into batch_manifest.json and per-ligand run_manifest.json
    assert manifest["water_radius_A"] == pytest.approx(22.0)
    lig_dirs = [batch_out / entry["name"] for entry in manifest["targets"]]
    for ldir in lig_dirs:
        rm = json.loads((ldir / "run_manifest.json").read_text(encoding="utf-8"))
        cfg = rm["config"]
        assert cfg["timestep"] == "3fs"
        assert cfg["hmr_mass"] == pytest.approx(2.5)
        assert cfg["thermostat"] == "csvr"
        assert cfg["tau_t"] == pytest.approx(100.0)
        assert cfg["charge_mode"] == "coion"
        assert cfg["sphere_radius"] == pytest.approx(25.0)

    # Check GUI service compatibility (`load_qabfe_batch`)
    gui_batch = load_qabfe_batch(batch_out)
    assert len(gui_batch["targets"]) == 2
    assert all(row["dg_exp_kcal"] is not None for row in gui_batch["targets"])

    # Re-run with resume=True: must NOT call fake_qparams again and must skip both ligands
    qparams_calls.clear()
    manifest_resumed = run_qabfe_batch(
        ligands=multi_sdf,
        out_dir=batch_out,
        protein_pdb=TYK2_PROTEIN,
        protocol="eq",
        mode="abfe",
        replicates=1,
        workers=2,
        resume=True,
        smoke=True,
        dry_run=True,
        run_pb=False,
        qparams_fn=fake_qparams,
    )
    assert qparams_calls == []
    assert manifest_resumed["n_resumed"] == 2
    assert manifest_resumed["n_skipped"] == 2
    assert manifest_resumed["n_prepared"] == 0


def test_cli_qabfe_batch_and_sdf_batch_eq_and_neq(tmp_path: Path) -> None:
    lig_dir = _copy_preparam_batch(tmp_path / "preparam_ligs")
    out_eq = tmp_path / "cli_eq"
    qabfe_cli.main_setup(
        [
            "--sdf-batch",
            str(lig_dir),
            "--protein",
            str(TYK2_PROTEIN),
            "-o",
            str(out_eq),
            "--mode",
            "abfe",
            "--timestep",
            "3fs",
            "--hmr-mass",
            "2.5",
            "--thermostat",
            "csvr",
            "--tau-t",
            "100",
            "--water-radius",
            "21",
            "--charge-correction",
            "pb",
            "-r",
            "1",
            "--smoke",
            "--dry-run",
            "--skip-pb",
        ]
    )
    m_eq = json.loads((out_eq / "batch_manifest.json").read_text(encoding="utf-8"))
    assert m_eq["protocol"] == "eq"
    assert m_eq["n_prepared"] == 2
    assert m_eq["charge_mode"] == "pb"
    assert m_eq["water_radius_A"] == pytest.approx(21.0)

    out_neq = tmp_path / "cli_neq"
    qabfe_cli.main_batch(
        [
            "--ligands",
            str(lig_dir),
            "--protein",
            str(TYK2_PROTEIN),
            "-o",
            str(out_neq),
            "--protocol",
            "neq",
            "--timestep",
            "4fs",
            "--hmr-mass",
            "3.024",
            "--charge-correction",
            "coion",
            "-r",
            "1",
            "--smoke",
            "--dry-run",
            "--skip-pb",
        ]
    )
    m_neq = json.loads((out_neq / "batch_manifest.json").read_text(encoding="utf-8"))
    assert m_neq["protocol"] == "neq"
    assert m_neq["n_prepared"] == 2
    rm_neq = json.loads((out_neq / "ejm_31" / "run_manifest.json").read_text(encoding="utf-8"))
    assert rm_neq["protocol"] == "neq"
    assert rm_neq["config"]["timestep"] == "4fs"
    assert rm_neq["config"]["hmr_mass"] == pytest.approx(3.024)


def test_analyze_qabfe_batch_and_cli_aggregation(tmp_path: Path) -> None:
    batch_dir = tmp_path / "finished_batch"
    batch_dir.mkdir()
    exp_map = {"lig_a": -9.0, "lig_b": -10.5, "lig_c": -7.5, "lig_d": -8.2}
    pred_map = {"lig_a": -9.3, "lig_b": -10.1, "lig_c": -7.2, "lig_d": -8.6}
    (batch_dir / "exp_dg.json").write_text(json.dumps(exp_map, indent=2), encoding="utf-8")

    for name, pred in pred_map.items():
        ldir = batch_dir / name
        ldir.mkdir()
        (ldir / "run_manifest.json").write_text(json.dumps({"protocol": "eq", "charge_mode": "coion"}), encoding="utf-8")
        (ldir / "abfe_results.json").write_text(
            json.dumps(
                {
                    "protocol": "eq",
                    "dG_bind_kcal": pred,
                    "dG_bind_sem_kcal": 0.25,
                    "dG_complex_kcal": -20.0,
                    "dG_water_kcal": -11.0,
                    "dG_boresch_kcal": 1.2,
                    "dG_symmetry_kcal": 0.0,
                    "dG_charge_kcal": 0.0,
                }
            ),
            encoding="utf-8",
        )

    # First run with fallback metrics (simulate QligFEP.benchmark_metrics unavailable)
    with patch.dict(sys.modules, {"QligFEP.benchmark_metrics": None}):
        summary = analyze_qabfe_batch(batch_dir, n_bench_boot=1000, seed=7)

    assert summary["n_total"] == 4
    assert summary["n_complete"] == 4
    assert summary["n_with_exp"] == 4
    assert summary["metrics"] is not None
    assert summary["metrics"]["rmse_kcal"] == pytest.approx(0.35, abs=0.05)
    assert summary["metrics"]["mue_kcal"] == pytest.approx(0.35, abs=0.05)
    assert "ci95" in summary["metrics"]
    assert len(summary["metrics"]["ci95"]["rmse_kcal"]) == 2
    assert (batch_dir / "abfe_benchmark_summary.csv").is_file()
    assert (batch_dir / "abfe_benchmark_summary.json").is_file()

    with (batch_dir / "abfe_benchmark_summary.csv").open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 4
    assert rows[0]["name"] == "lig_a"
    assert float(rows[0]["dg_calc_kcal"]) == pytest.approx(-9.3, abs=1e-4)

    # Second run via CLI (`qabfe_analyze --batch`) with JSON output
    with patch("builtins.print") as mock_print:
        qabfe_cli.main_analyze(["--batch", str(batch_dir), "--json"])
    printed = json.loads(mock_print.call_args[0][0])
    assert printed["n_complete"] == 4
    assert printed["metrics"]["pearson_r"] > 0.9


def test_analyze_qabfe_batch_delegates_to_benchmark_metrics_when_available(tmp_path: Path) -> None:
    batch_dir = tmp_path / "neq_batch"
    batch_dir.mkdir()
    (batch_dir / "exp_dg.json").write_text(json.dumps({"lig_1": -8.0, "lig_2": -9.5, "lig_3": -11.0}), encoding="utf-8")
    for name, val in [("lig_1", -8.1), ("lig_2", -9.2), ("lig_3", -10.8)]:
        ldir = batch_dir / name
        ldir.mkdir()
        (ldir / "neq_abfe_results.json").write_text(
            json.dumps(
                {
                    "protocol": "neq",
                    "dG_bind_kcal": val,
                    "dG_bind_err_kcal": 0.30,
                }
            ),
            encoding="utf-8",
        )

    called: dict[str, object] = {}

    class FakeBenchMod:
        @staticmethod
        def compute_benchmark_metrics(y_true, y_pred, *, n_bootstrap=1000, seed=42):
            called["exp"] = list(y_true)
            called["pred"] = list(y_pred)
            called["n_bootstrap"] = n_bootstrap
            called["seed"] = seed
            rmse = float(np.sqrt(np.mean((np.asarray(y_pred) - np.asarray(y_true)) ** 2)))
            return {
                "n": len(y_true),
                "n_bootstrap": n_bootstrap,
                "metrics": {
                    "mue": {"value": 0.2, "ci_low": 0.1, "ci_high": 0.3, "sd": 0.05},
                    "rmse": {"value": rmse, "ci_low": 0.1, "ci_high": 0.4, "sd": 0.05},
                    "pearson_r": {"value": 0.99, "ci_low": 0.9, "ci_high": 1.0, "sd": 0.02},
                    "kendall_tau": {"value": 1.0, "ci_low": 1.0, "ci_high": 1.0, "sd": 0.0},
                },
                "source": "mock_benchmark_metrics",
            }

    with patch.dict(sys.modules, {"QligFEP.benchmark_metrics": FakeBenchMod()}):
        res = analyze_qabfe_batch(batch_dir, n_bench_boot=1000, seed=123)

    assert called["n_bootstrap"] == 1000
    assert called["seed"] == 123
    assert res["protocol"] == "neq"
    assert res["metrics"]["source"] == "mock_benchmark_metrics"
    assert res["metrics"]["mue_kcal"] == pytest.approx(0.2)
    assert res["metrics"]["ci95"]["rmse_kcal"] == [0.1, 0.4]
