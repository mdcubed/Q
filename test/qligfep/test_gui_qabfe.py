"""Unit and integration tests for Q-FEP GUI Phase 5 (QABFE service & Dash tab)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

from QligFEP.gui import GuiDependencyError, has_dash
from QligFEP.gui.hpc import OfflineBundleBackend
from QligFEP.gui.services import qabfe_service as svc
from QligFEP.gui.tabs import qabfe_tab


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _tyk2_resources() -> Path:
    return _repo_root() / "test" / "qligfep" / "resources" / "tyk2_ejm_31_ejm_45"


def _write_fhe(path: Path, src_lam2: float, targets: np.ndarray, values: np.ndarray) -> None:
    tgt_str = " ".join(f"{float(t):.4f}" for t in targets)
    lines = [
        "# Q_FOREIGN_WORKS_V2\n",
        "# units kcal/mol\n",
        f"# target_state2_weights {tgt_str}\n",
    ]
    lam1 = 1.0 - float(src_lam2)
    src_idx = int(np.flatnonzero(np.isclose(targets, float(src_lam2), atol=1e-9))[0])
    arr = np.asarray(values, dtype=float).copy()
    arr[:, src_idx] = 0.0
    for step_idx, row in enumerate(arr, start=1):
        vals_str = " ".join(f"{float(v):.6f}" for v in row)
        lines.append(f"{step_idx} {lam1:.6f} {float(src_lam2):.6f} {vals_str}\n")
    path.write_text("".join(lines), encoding="utf-8")


def _write_dummy_qdyn_stage(stage_dir: Path, reps: int = 2, ok_reps: tuple[int, ...] = (1,)) -> None:
    in_dir = stage_dir / "inputfiles"
    in_dir.mkdir(parents=True, exist_ok=True)
    run_sh = stage_dir / "runILF_SERIAL.sh"
    seeds = " ".join(str(1000 + i) for i in range(reps))
    run_sh.write_text(
        f"#!/bin/bash\n#SBATCH --array=1-{reps}\nseeds=({seeds})\ntemperature=298\n",
        encoding="utf-8",
    )
    fep_dir = stage_dir / "FEP1" / "298"
    for r in range(1, reps + 1):
        rdir = fep_dir / str(r)
        rdir.mkdir(parents=True, exist_ok=True)
        if r in ok_reps:
            _write_fhe(
                rdir / "md_0000_1000.fhe",
                0.0,
                np.array([0.0, 1.0]),
                np.zeros((5, 2)),
            )
            _write_fhe(
                rdir / "md_1000_0000.fhe",
                1.0,
                np.array([0.0, 1.0]),
                np.zeros((5, 2)),
            )


def _write_boresch_log(
    path: Path,
    *,
    thA_vals: np.ndarray,
    thB_vals: np.ndarray,
    lambda_eff: float = 1.0,
    r0: float = 7.43,
) -> None:
    lines = ["# step idx r thA_deg thB_deg phA_deg phB_deg phC_deg U_raw lambda_eff U_scaled\n"]
    for idx, (ta, tb) in enumerate(zip(thA_vals, thB_vals), start=1):
        r_val = r0 + 0.05 * np.sin(idx * 0.2)
        u_raw = 0.5 * 10.0 * ((r_val - r0) ** 2 + np.radians(ta - 90.0) ** 2 + np.radians(tb - 90.0) ** 2)
        u_scaled = lambda_eff * u_raw
        lines.append(
            f"{idx * 10} 1 {r_val:.4f} {ta:.4f} {tb:.4f} 12.5000 -97.4000 114.2000 "
            f"{u_raw:.5f} {lambda_eff:.6f} {u_scaled:.5f}\n"
        )
    path.write_text("".join(lines), encoding="utf-8")


def _write_work_file(path: Path, work_kcal: float) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "# Q_NEQ_ABFE_WORK_V1\n"
        "# step u lam_restr lam_elec lam_vdw dW W_total\n"
        f"100 0.5000 0.0000 0.5000 0.0000 {work_kcal * 0.5:.6f} {work_kcal * 0.5:.6f}\n"
        f"200 1.0000 0.0000 0.0000 1.0000 {work_kcal * 0.5:.6f} {work_kcal:.6f}\n"
        f"# FINAL_WORK {work_kcal:.6f}\n",
        encoding="utf-8",
    )


def _create_synthetic_eq_abfe_run(
    root: Path,
    *,
    mode: str = "abfe",
    low_overlap_vdw: bool = False,
    collinear_boresch: bool = False,
    drop_complex_vdw: bool = False,
    dg_offset: float = 0.0,
) -> None:
    root.mkdir(parents=True, exist_ok=True)
    manifest = {
        "mode": mode,
        "protocol": "eq",
        "temperature_K": 298.15,
        "dg_restr_on_bulk_kcal": 6.20 if mode == "abfe" else 0.0,
        "dg_sym_kcal": -0.41067927249252284,
        "dg_charge_water_kcal": -1.20 if mode == "hydration" else 0.0,
        "dg_charge_complex_kcal": 0.0,
        "dg_charge_kcal": 0.25 if mode == "abfe" else -1.20,
        "config": {"replicates": 2},
        "stages": {
            "water/1.elec": {"lambdas": [0.0, 0.5, 1.0]},
            "water/2.vdw": {"lambdas": [0.0, 0.5, 1.0]},
        },
    }
    if mode == "abfe":
        manifest["stages"]["complex/1.restr"] = {"lambdas": [0.0, 1.0]}
        manifest["stages"]["complex/2.elec"] = {"lambdas": [0.0, 0.5, 1.0]}
        manifest["stages"]["complex/3.vdw"] = {"lambdas": [0.0, 0.5, 1.0]}
    (root / "run_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    rng = np.random.default_rng(7)
    n_samples = 40
    targets3 = np.array([0.0, 0.5, 1.0])

    def _populate_fhe_stage(stage_path: Path, shift_per_lam: float, spread: float = 0.25) -> None:
        for rep in (1, 2):
            rdir = stage_path / "FEP1" / "298" / str(rep)
            rdir.mkdir(parents=True, exist_ok=True)
            for src_lam, fname in ((0.0, "md_1000_0000.fhe"), (0.5, "md_0500_0500.fhe"), (1.0, "md_0000_1000.fhe")):
                noise = rng.normal(0.0, spread, size=n_samples)
                vals = np.column_stack([(t - src_lam) * shift_per_lam + noise for t in targets3])
                _write_fhe(rdir / fname, src_lam, targets3, vals)

    _populate_fhe_stage(root / "water" / "1.elec", -4.0)
    if low_overlap_vdw:
        # Huge energy gap + tiny thermal variance forces adjacent overlap O_01 << 0.03
        for rep in (1, 2):
            rdir = root / "water" / "2.vdw" / "FEP1" / "298" / str(rep)
            rdir.mkdir(parents=True, exist_ok=True)
            for src_lam, fname in ((0.0, "md_1000_0000.fhe"), (0.5, "md_0500_0500.fhe"), (1.0, "md_0000_1000.fhe")):
                base = rng.normal(0.0, 0.05, size=n_samples)
                vals = np.column_stack([(t - src_lam) * (18.0 if t > 0.0 else 0.0) + base for t in targets3])
                _write_fhe(rdir / fname, src_lam, targets3, vals)
    else:
        _populate_fhe_stage(root / "water" / "2.vdw", 1.2)

    if mode == "abfe":
        # Complex 1.restr via .boresch logs
        for rep in (1, 2):
            rdir = root / "complex" / "1.restr" / "FEP1" / "298" / str(rep)
            rdir.mkdir(parents=True, exist_ok=True)
            if collinear_boresch:
                thA = np.linspace(14.0, 26.0, 30)
                thB = np.linspace(155.0, 168.0, 30)
            else:
                thA = 90.0 + 3.0 * np.sin(np.linspace(0.0, 6.0, 30))
                thB = 92.0 + 2.5 * np.cos(np.linspace(0.0, 6.0, 30))
            _write_boresch_log(rdir / "md_1000_0000.boresch", thA_vals=thA, thB_vals=thB, lambda_eff=0.0)
            _write_boresch_log(rdir / "md_0000_1000.boresch", thA_vals=thA, thB_vals=thB, lambda_eff=1.0)

        _populate_fhe_stage(root / "complex" / "2.elec", -3.0 + dg_offset)
        if not drop_complex_vdw:
            _populate_fhe_stage(root / "complex" / "3.vdw", 8.0)


class TestDashOptionalSafety:
    def test_service_runs_without_dash_and_tab_raises_helpful_error(self, monkeypatch):
        monkeypatch.setitem(sys.modules, "dash", None)
        assert has_dash() is False
        fig = svc.build_cycle_waterfall_figure({"mode": "hydration", "protocol": "eq", "status": "empty"})
        assert fig.data[0].type == "waterfall"
        with pytest.raises(GuiDependencyError, match=r"pip install -e \"\.\[gui\]\""):
            qabfe_tab.build_qabfe_tab()


class TestModeASetupAndBoreschPreview:
    def test_eq_3fs_hmr_cluster_export_and_cli_parity(self, tmp_path: Path):
        res_dir = _tyk2_resources()
        out_dir = tmp_path / "eq_3fs_bundle"
        backend = OfflineBundleBackend()
        result = svc.export_qabfe_cluster_bundle(
            {
                "protocol": "eq",
                "mode": "hydration",
                "ligand_path": str(res_dir / "ejm_31.sdf"),
                "charge_mode": "none",
                "softcore_method": "beutler",
                "sphere_radius": 25.0,
                "n_elec_windows": 15,
                "n_vdw_windows": 11,
                "timestep": "3fs",
                "hmr_mass": 2.5,
                "hmr_qatoms": True,
                "fast_nonbond": "on",
                "nb_precision": "double",
                "prod_steps": 33333,
                "cluster": "ILF_SERIAL",
                "replicates": 2,
                "dry_run": True,
                "run_pb": False,
                "out_dir": str(out_dir),
            },
            hpc_backend=backend,
        )
        assert result["timestep"] == "3fs"
        assert result["hmr_mass"] == pytest.approx(2.5)
        assert result["hmr_qatoms"] is True
        assert result["interval_non_bond"] == 16
        assert result["nb_precision"] == "double"
        assert (out_dir / "run_manifest.json").is_file()
        assert (out_dir / "qfep_project.json").is_file()
        assert (out_dir / ".offline_submit_plan.json").is_file()

        md_inps = sorted((out_dir / "water" / "1.elec" / "inputfiles").glob("md_*.inp"))
        assert len(md_inps) == 15
        md_txt = md_inps[0].read_text(encoding="utf-8")
        assert "stepsize                  3.0" in md_txt
        assert "non_bond                  16" in md_txt
        assert "hmr_mass                  2.5" in md_txt
        assert "hmr_qatoms                on" in md_txt
        assert "fast_nonbond              on" in md_txt
        assert "nb_precision              double" in md_txt

    def test_neq_3fs_hmr_dry_run_setup(self, tmp_path: Path):
        res_dir = _tyk2_resources()
        out_dir = tmp_path / "neq_3fs_bundle"
        result = svc.export_qabfe_cluster_bundle(
            {
                "protocol": "neq",
                "mode": "abfe",
                "ligand_path": str(res_dir / "ejm_31.sdf"),
                "protein_pdb": str(res_dir / "protein_neutralized.pdb"),
                "charge_mode": "coion",
                "softcore_method": "gapsys",
                "timestep": "3fs",
                "hmr_mass": 2.5,
                "fast_nonbond": "on",
                "n_switches": 8,
                "switch_steps": 1000,
                "cluster": "ILF_SERIAL",
                "replicates": 2,
                "dry_run": True,
                "run_pb": False,
                "out_dir": str(out_dir),
            }
        )
        assert result["protocol"] == "neq"
        assert result["mode"] == "abfe"
        sw_txt = (out_dir / "complex" / "forward" / "inputfiles" / "switch.inp").read_text(encoding="utf-8")
        assert "stepsize                  3.0" in sw_txt
        assert "non_bond                  16" in sw_txt
        assert "hmr_qatoms" not in sw_txt

    def test_3fs_requires_positive_hmr_mass(self, tmp_path: Path):
        res_dir = _tyk2_resources()
        with pytest.raises(ValueError, match="HMR"):
            svc.build_qabfe_config(
                {
                    "protocol": "eq",
                    "mode": "hydration",
                    "ligand_path": str(res_dir / "ejm_31.sdf"),
                    "timestep": "3fs",
                    "hmr_mass": 0.0,
                    "out_dir": str(tmp_path / "bad"),
                }
            )

    def test_3d_boresch_anchor_preview_selects_six_anchors(self):
        res_dir = _tyk2_resources()
        preview = svc.preview_boresch_anchors(
            res_dir / "protein_neutralized.pdb",
            ligand_pdb=res_dir / "ejm_31.pdb",
            ligand_sdf=res_dir / "ejm_31.sdf",
            lig_resname="LIG",
            sphere_radius=25.0,
            theme="light",
        )
        assert len(preview["protein_anchors"]) == 3
        assert len(preview["ligand_anchors"]) == 3
        bp = preview["boresch_params"]
        assert 3.0 <= bp["r0"] <= 12.0
        assert 20.0 <= bp["thA0_deg"] <= 160.0
        assert 20.0 <= bp["thB0_deg"] <= 160.0
        assert preview["collinearity_check"]["ok"] is True
        assert preview["collinearity_check"]["danger_threshold_deg"] == pytest.approx(20.0)
        assert preview["dg_restr_on_bulk_kcal"] > 0.0
        spec = preview["viewer_spec"]
        assert len(spec["restraint_atoms"]) == 6
        assert spec["boresch_anchors"]["p1"] == bp["iA"]
        assert spec["boresch_anchors"]["l1"] == bp["ia"]
        assert spec["palette"]["background"] == "#FBF9F3"


class TestModeBManifestCompatibilityAndFigures:
    def test_qabfe_run_manifest_fixture_loads_safely(self, tmp_path: Path):
        # Exact schema matching a live qabfe_run/run_manifest.json
        run_dir = tmp_path / "qabfe_run_fixture"
        (run_dir / "water" / "1.elec").mkdir(parents=True)
        (run_dir / "water" / "2.vdw").mkdir(parents=True)
        manifest = {
            "mode": "hydration",
            "forcefield": "AMBER14sb",
            "charge_mode": "none",
            "softcore_method": "beutler",
            "sphere_radius_A": 25.0,
            "center": [-4.68009375, 25.1906875, -30.59728125],
            "ligand_charge": -1.42e-16,
            "sigma_lig": 2,
            "dg_sym_kcal": -0.41067927249252284,
            "temperature_K": 298.15,
            "cluster": "ILF",
            "stages": {
                "water/1.elec": {"stage_dir": str(run_dir / "water" / "1.elec"), "n_windows": 11, "lambdas": np.linspace(0, 1, 11).tolist()},
                "water/2.vdw": {"stage_dir": str(run_dir / "water" / "2.vdw"), "n_windows": 21},
            },
            "config": {"mode": "hydration", "replicates": 5, "timestep": "2fs", "dry_run": True},
        }
        boresch = {
            "iA": 1519, "iB": 1526, "iC": 1525,
            "ia": 4660, "ib": 4657, "ic": 4652,
            "r0": 7.429542247002839,
            "thA0_deg": 89.79516779964379,
            "thB0_deg": 90.15775131973932,
            "phA0_deg": 12.493597794408718,
            "phB0_deg": -97.4668690206238,
            "phC0_deg": 114.24822803147549,
            "kr": 10.0, "kthA": 10.0, "kthB": 10.0, "kphA": 10.0, "kphB": 10.0, "kphC": 10.0,
        }
        (run_dir / "run_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        (run_dir / "boresch_params.json").write_text(json.dumps(boresch, indent=2), encoding="utf-8")

        loaded = svc.load_qabfe_run(run_dir)
        assert loaded["exists"] is True
        assert loaded["mode"] == "hydration"
        assert loaded["status"] == "setup_only"
        assert loaded["dg_sym_kcal"] == pytest.approx(-0.41067927249252284)
        fig = svc.build_cycle_waterfall_figure(loaded)
        assert fig.data[0].type == "waterfall"

    def test_live_qabfe_run_dir_if_present(self):
        live_dir = Path(__import__("os").environ.get("QABFE_LIVE_RUN_DIR", str(Path(__file__).resolve().parents[3] / "qabfe_run")))
        manifest_path = live_dir / "run_manifest.json"
        if not manifest_path.is_file():
            pytest.skip("Local qabfe_run directory not present")
        raw_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        loaded = svc.load_qabfe_run(live_dir, cache=False)
        assert loaded["mode"] == raw_manifest.get("mode", "hydration")
        assert loaded["dg_sym_kcal"] == pytest.approx(float(raw_manifest.get("dg_sym_kcal", 0.0)))

    def test_eq_abfe_analysis_waterfall_mbar_low_overlap_and_boresch_danger_zones(self, tmp_path: Path):
        run_dir = tmp_path / "eq_abfe"
        _create_synthetic_eq_abfe_run(run_dir, mode="abfe", low_overlap_vdw=True, collinear_boresch=True)

        loaded = svc.load_qabfe_run(run_dir, cache=True)
        assert loaded["status"] == "complete"
        assert loaded["protocol"] == "eq"
        assert loaded["mode"] == "abfe"
        assert "LOW_OVERLAP" in loaded["qc_flags"]
        assert "COLLINEAR_RISK" in loaded["qc_flags"]
        assert loaded["grade"] == "bad"
        # Cache hit on second load
        assert (run_dir / ".qfep_gui_cache").is_dir()
        cached = svc.load_qabfe_run(run_dir, cache=True)
        assert cached["dg_total_kcal"] == pytest.approx(loaded["dg_total_kcal"])

        table = svc.build_cycle_component_table(loaded)
        comp_names = [r["component"] for r in table]
        assert "water/1.elec" in comp_names
        assert "complex/3.vdw" in comp_names
        assert "dg_restr_bulk" in comp_names
        assert "\u0394G_bind\u00b0" in comp_names

        wf_fig = svc.build_cycle_waterfall_figure(loaded, theme="dark")
        assert wf_fig.data[0].type == "waterfall"
        assert wf_fig.layout.paper_bgcolor == "#112A52"

        # Plot 2: MBAR Overlap Heatmap flags < 0.03 adjacent pair
        ov_fig = svc.build_mbar_overlap_figure(loaded, stage_key="water/2.vdw", theme="light")
        assert ov_fig.data[0].type == "heatmap"
        assert "LOW_OVERLAP" in ov_fig.layout.title.text
        assert any(tr.type == "scatter" and "LOW_OVERLAP" in (tr.name or "") for tr in ov_fig.data)
        assert len(ov_fig.layout.shapes) >= 2

        # Plot 3: Eq Stage Convergence ΔG(λ)
        conv_fig = svc.build_stage_convergence_figure(loaded, stage_key="water/1.elec")
        assert len(conv_fig.data) >= 3
        assert any(tr.type == "bar" for tr in conv_fig.data)

        # Plot 4: Boresch diagnostics shades < 20° and > 160° danger zones
        b_fig = svc.build_boresch_diagnostics_figure(loaded["boresch_logs"])
        assert "COLLINEAR_RISK" in b_fig.layout.title.text
        hrect_ys = {(float(s.y0), float(s.y1)) for s in b_fig.layout.shapes if getattr(s, "type", "") == "rect"}
        assert (0.0, 20.0) in hrect_ys
        assert (160.0, 180.0) in hrect_ys

    def test_neq_abfe_work_curves_and_waterfall(self, tmp_path: Path):
        run_dir = tmp_path / "neq_abfe"
        manifest = {
            "protocol": "neq",
            "mode": "abfe",
            "temperature_K": 298.15,
            "dg_restr_on_bulk_kcal": 6.5,
            "dg_complex_restr_kcal": 1.1,
            "dg_sym_kcal": -0.41,
            "dg_charge_kcal": 0.2,
            "config": {"replicates": 2},
        }
        (run_dir / "run_manifest.json").parent.mkdir(parents=True, exist_ok=True)
        (run_dir / "run_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        rng = np.random.default_rng(11)
        for leg, center in (("water", -3.5), ("complex", -9.2)):
            for rep in (1, 2):
                for idx in range(6):
                    _write_work_file(
                        run_dir / leg / "forward" / str(rep) / f"sw_{idx}" / "neq.work",
                        center + float(rng.normal(0.0, 0.5)),
                    )
                    _write_work_file(
                        run_dir / leg / "reverse" / str(rep) / f"sw_{idx}" / "neq.work",
                        -center + float(rng.normal(0.0, 0.5)),
                    )

        loaded = svc.load_qabfe_run(run_dir, cache=False)
        assert loaded["protocol"] == "neq"
        assert loaded["status"] == "complete"
        assert "water" in loaded["neq_work_traces"]
        fig = svc.build_stage_convergence_figure(loaded, leg="complex")
        assert any(tr.type == "histogram" for tr in fig.data)
        assert "NEQ Switching Work Curves" in fig.layout.title.text
        wf_fig = svc.build_cycle_waterfall_figure(loaded)
        assert wf_fig.data[0].type == "waterfall"

    def test_batch_loader_partial_safety_correlation_and_resubmission(self, tmp_path: Path):
        batch_dir = tmp_path / "batch_ligands"
        _create_synthetic_eq_abfe_run(batch_dir / "lig_A", mode="abfe", dg_offset=-1.0)
        _create_synthetic_eq_abfe_run(batch_dir / "lig_B", mode="abfe", dg_offset=2.0)
        _create_synthetic_eq_abfe_run(batch_dir / "lig_partial", mode="abfe", drop_complex_vdw=True)
        (batch_dir / "lig_empty").mkdir(parents=True)
        (batch_dir / "lig_empty" / "water").mkdir()

        exp_csv = batch_dir / "experimental.csv"
        exp_csv.write_text(
            "ligand,dg_exp_kcal,err_exp_kcal\n"
            "lig_A,-8.2,0.3\n"
            "lig_B,-5.4,0.3\n"
            "lig_partial,-7.0,0.4\n",
            encoding="utf-8",
        )

        batch = svc.load_qabfe_batch(batch_dir)
        assert batch["exists"] is True
        by_name = {r["name"]: r for r in batch["targets"]}
        assert by_name["lig_A"]["status"] == "complete"
        assert by_name["lig_B"]["status"] == "complete"
        assert by_name["lig_partial"]["status"] == "partial"
        assert "MISSING_STAGES" in by_name["lig_partial"]["qc_flags"]
        assert by_name["lig_empty"]["status"] == "empty"
        assert batch["metrics"]["n_complete"] == 2
        assert batch["metrics"]["n_with_exp"] == 2
        assert batch["metrics"]["rmse_kcal"] is not None

        corr_fig = svc.build_batch_correlation_figure(batch, theme="light")
        assert "RMSE=" in corr_fig.layout.annotations[0].text
        assert any(tr.mode == "markers+text" for tr in corr_fig.data)

        # Resubmit script builder for incomplete replicate in lig_A/water/1.elec
        stage_dir = batch_dir / "lig_A" / "water" / "1.elec"
        _write_dummy_qdyn_stage(stage_dir, reps=2, ok_reps=(1,))
        (stage_dir / "FEP1" / "298" / "2" / "FAILED.log").write_text("LINCS failed\n", encoding="utf-8")
        plan = svc.build_qabfe_resubmit_plan(
            batch_dir / "lig_A",
            ["water/1.elec"],
            strategy="failed",
            mode="slurm",
            apply_changes=True,
        )
        resub_sh = batch_dir / "lig_A" / "resubmit_selected.sh"
        assert resub_sh.is_file()
        assert "--array=2" in plan["script_text"]


class TestMD3ComplianceAndDashSmoke:
    @staticmethod
    def _collect_ids(comp) -> set:
        ids = set()
        stack = [comp]
        while stack:
            cur = stack.pop()
            if cur is None:
                continue
            cid = getattr(cur, "id", None)
            if isinstance(cid, str):
                ids.add(cid)
            children = getattr(cur, "children", None)
            if isinstance(children, (list, tuple)):
                stack.extend(children)
            elif children is not None:
                stack.append(children)
        return ids

    def test_no_external_cdns_or_gold_in_light_theme(self):
        repo = _repo_root()
        for rel in (
            "src/QligFEP/gui/services/qabfe_service.py",
            "src/QligFEP/gui/tabs/qabfe_tab.py",
        ):
            txt = (repo / rel).read_text(encoding="utf-8")
            assert "http://" not in txt
            assert "https://" not in txt
        light_dict = svc._PLOTLY_THEME["light"]
        assert "#D4AF5A" not in json.dumps(light_dict).upper()
        assert light_dict["plot_bgcolor"] == "#FFFFFF"

    def test_phase4_qabfe_service_and_table_helpers(self):
        assert svc.format_qabfe_status_reason({"grade": "good", "qc_flags": []}) == "All QC checks passed"
        assert svc.format_qabfe_status_reason({"grade": "good", "qc_flags": []}, short=True) == ""
        assert (
            svc.format_qabfe_status_reason(
                {"grade": "bad", "qc_flags": ["MISSING_STAGES", "LOW_OVERLAP"], "n_stages_present": 3, "n_stages_expected": 5},
                short=True,
            )
            == "missing stages (3/5)"
        )
        assert "low MBAR overlap" in svc.format_qabfe_status_reason(
            {"grade": "fair", "qc_flags": ["LOW_OVERLAP"]}
        )

        run_with_overlap = {
            "stages": {
                "complex/2.elec": {"min_adjacent_overlap": 0.08},
                "water/1.elec": {"min_adjacent_overlap": 0.24},
            }
        }
        assert svc.compute_run_min_overlap(run_with_overlap) == pytest.approx(0.08)

        t_good = {
            "name": "lig_a",
            "status": "complete",
            "grade": "good",
            "qc_flags": [],
            "dg_calc_kcal": -9.2,
            "sem_kcal": 0.3,
            "dg_exp_kcal": -8.9,
            "residual_kcal": -0.3,
            "n_stages_present": 5,
            "n_stages_expected": 5,
        }
        t_bad = {
            "name": "lig_b",
            "status": "partial",
            "grade": "bad",
            "qc_flags": ["MISSING_STAGES", "LOW_OVERLAP", "HIGH_HYSTERESIS"],
            "dg_calc_kcal": -6.1,
            "sem_kcal": 1.1,
            "dg_exp_kcal": -7.5,
            "residual_kcal": 1.4,
            "n_stages_present": 3,
            "n_stages_expected": 5,
        }
        assert svc.qabfe_target_flags(t_bad) == ["missing_stages", "low_overlap", "high_hyst"]
        batch_stub = {
            "targets": [t_good, t_bad],
            "runs": {
                "lig_a": {"stages": {"water/1.elec": {"min_adjacent_overlap": 0.22}}},
                "lig_b": {"stages": {"water/1.elec": {"min_adjacent_overlap": 0.01}}},
            },
        }
        stats = svc.compute_qabfe_batch_summary_stats(batch_stub)
        assert stats["total"] == 2
        assert stats["good"] == 1
        assert stats["bad"] == 1
        assert stats["metrics"]["n_with_exp"] == 1
        assert stats["metrics"]["mue_kcal"] is not None

        status_counts, flag_opts = qabfe_tab.qabfe_status_and_flag_counts([t_good, t_bad])
        assert status_counts == {"all": 2, "bad": 1, "fair": 0, "good": 1}
        flag_map = {opt["value"]: opt["count"] for opt in flag_opts}
        assert flag_map["low_overlap"] == 1
        assert flag_map["missing_stages"] == 1
        assert flag_map["excluded"] == 0

        assert [r["name"] for r in qabfe_tab.filter_qabfe_targets([t_good, t_bad], status_filter="bad")] == ["lig_b"]
        assert [r["name"] for r in qabfe_tab.filter_qabfe_targets([t_good, t_bad], search_query="lig_a")] == ["lig_a"]
        assert [
            r["name"]
            for r in qabfe_tab.filter_qabfe_targets(
                [t_good, t_bad], excluded_targets=["lig_b"], show_excluded_only=True
            )
        ] == ["lig_b"]

        rows = qabfe_tab.format_qabfe_batch_table_rows(
            batch_stub,
            selected_target="lig_a",
            excluded_targets=["lig_b"],
        )
        assert rows[0]["dg_calc_sem"] == "\u22129.20 \u00b1 0.30"
        assert rows[0]["stages"] == "5/5"
        assert rows[0]["min_overlap"] == "0.22"
        assert rows[0]["status_display"] == "● Good"
        assert rows[0]["selected"] is True
        assert rows[1]["status_display"] == "✕ Bad"
        assert "missing stages (3/5)" in rows[1]["status_reason_full"]
        assert rows[1]["excluded"] is True

        cols = qabfe_tab.build_qabfe_ag_grid_columns()
        assert [c["field"] for c in cols] == [
            "name",
            "dg_calc_sem",
            "dg_exp",
            "error",
            "stages",
            "min_overlap",
            "status_display",
        ]

        fig = svc.build_batch_dg_bar_figure(
            batch_stub,
            selected_target="lig_a",
            theme="light",
            show_title=False,
        )
        assert len(fig["data"]) >= 1
        assert fig.layout.plot_bgcolor == "#FFFFFF"

    @pytest.mark.skipif(not has_dash(), reason="Dash not installed in base Python environment")
    def test_dash_layout_and_callback_registration_smoke(self, tmp_path: Path):
        import dash

        run_dir = tmp_path / "dash_eq"
        _create_synthetic_eq_abfe_run(run_dir, mode="abfe")

        app = dash.Dash(__name__, suppress_callback_exceptions=True)
        layout = qabfe_tab.build_qabfe_tab(
            theme="light",
            project_state={"exists": True, "path": str(run_dir), "workflow": "qabfe"},
            mode="analyze",
        )
        app.layout = layout
        qabfe_tab.register_qabfe_callbacks(app, hpc_backend=OfflineBundleBackend())

        ids = self._collect_ids(layout)
        # Single Run (<=1 target): summary strip + Cycle/Overlap/Convergence/Boresch tabs directly, NO split table
        assert "qabfe-summary-strip" in ids
        assert "qabfe-single-tabs" in ids
        assert "qabfe-results-split" not in ids
        for deleted_id in (
            "md3-qabfe-project-dir",
            "md3-qabfe-exp-path",
            "md3-qabfe-load-btn",
            "md3-qabfe-recompute-btn",
            "md3-qabfe-batch-target-select",
            "md3-qabfe-analysis-shell",
            "md3-qabfe-sec-resubmit",
        ):
            assert deleted_id not in ids, f"Deleted v2 ID still present: {deleted_id}"

        assert len(app.callback_map) == 16
        resp = app.server.test_client().get("/")
        assert resp.status_code == 200

    @pytest.mark.skipif(not has_dash(), reason="Dash not installed in base Python environment")
    def test_dash_batch_layout_autoselects_first_target(self, tmp_path: Path):
        batch_dir = tmp_path / "dash_batch"
        _create_synthetic_eq_abfe_run(batch_dir / "lig_01", mode="abfe")
        _create_synthetic_eq_abfe_run(batch_dir / "lig_02", mode="abfe")

        layout = qabfe_tab.build_qabfe_tab(
            theme="light",
            project_state={"exists": True, "path": str(batch_dir), "workflow": "qabfe_batch"},
            mode="analyze",
        )
        ids = self._collect_ids(layout)
        for expected_id in (
            "qabfe-summary-strip",
            "qabfe-results-split",
            "qabfe-add-exp-csv-btn",
            "qabfe-detail-drawer",
            "qabfe-resub-modal",
            "qabfe-recompute-btn",
            "md3-selected-target-store",
            "md3-qabfe-run-store",
        ):
            assert expected_id in ids, f"Missing expected batch v3 ID: {expected_id}"
        assert "qabfe-correlation-card" not in ids

        # Walk stores to confirm auto-selection of first valid target
        stack = [layout]
        selected_store = None
        while stack:
            cur = stack.pop()
            if getattr(cur, "id", None) == "md3-selected-target-store":
                selected_store = cur
                break
            ch = getattr(cur, "children", None)
            if isinstance(ch, (list, tuple)):
                stack.extend(ch)
            elif ch is not None:
                stack.append(ch)
        assert selected_store is not None
        assert selected_store.data in ("lig_01", "lig_02")

    @pytest.mark.skipif(not has_dash(), reason="Dash not installed in base Python environment")
    def test_dash_neq_single_run_uses_empty_states_without_empty_axes(self, tmp_path: Path):
        neq_dir = tmp_path / "dash_neq"
        manifest = {
            "protocol": "neq",
            "mode": "abfe",
            "temperature_K": 298.15,
            "dg_restr_on_bulk_kcal": 6.5,
            "dg_complex_restr_kcal": 1.1,
            "dg_sym_kcal": -0.41,
            "dg_charge_kcal": 0.2,
            "config": {"replicates": 2},
        }
        neq_dir.mkdir(parents=True, exist_ok=True)
        (neq_dir / "run_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        rng = np.random.default_rng(11)
        for leg, center in (("water", -3.5), ("complex", -9.2)):
            for rep in (1, 2):
                for idx in range(4):
                    _write_work_file(
                        neq_dir / leg / "forward" / str(rep) / f"sw_{idx}" / "neq.work",
                        center + float(rng.normal(0.0, 0.5)),
                    )
                    _write_work_file(
                        neq_dir / leg / "reverse" / str(rep) / f"sw_{idx}" / "neq.work",
                        -center + float(rng.normal(0.0, 0.5)),
                    )

        layout = qabfe_tab.build_qabfe_tab(
            theme="light",
            project_state={"exists": True, "path": str(neq_dir), "workflow": "qabfe"},
            mode="analyze",
        )
        ids = self._collect_ids(layout)
        assert "qabfe-summary-strip" in ids
        assert "qabfe-single-tabs" in ids
        assert "qabfe-results-split" not in ids

        from dash import dcc, html

        run_data = svc.load_qabfe_run(neq_dir, cache=False)
        overlap_body = qabfe_tab._render_qabfe_diagnostic_tab(
            html, dcc, "overlap", run_data, theme="light", in_drawer=False
        )
        boresch_body = qabfe_tab._render_qabfe_diagnostic_tab(
            html, dcc, "boresch", run_data, theme="light", in_drawer=False
        )
        # Overlap & Boresch not populated in pure hydration/NEQ run without .boresch -> clean empty-state instead of blank axes
        assert "md3-empty-state" in repr(overlap_body)
        assert "md3-empty-state" in repr(boresch_body)

    @pytest.mark.skipif(not has_dash(), reason="Dash not installed in base Python environment")
    def test_dash_qabfe_phase5_setup_stepper_and_review_card(self):
        layout = qabfe_tab.build_qabfe_tab(theme="light", mode="setup")
        ids = self._collect_ids(layout)
        for expected_id in (
            "qabfe-setup-shell",
            "qabfe-step-inputs",
            "qabfe-step-boresch",
            "qabfe-step-sim",
            "qabfe-step-cluster",
            "qabfe-optional-files-group",
            "qabfe-perf-group",
            "qabfe-advanced-group",
            "md3-qabfe-mol-placeholder",
            "md3-qabfe-review-card",
            "md3-qabfe-export-btn",
            "md3-qabfe-review-cli",
        ):
            assert expected_id in ids, f"Missing Phase 5 Q-ABFE Setup ID: {expected_id}"

        assert "md3-qabfe-submit-guide" not in ids

        review_state = qabfe_tab._compute_qabfe_review_and_steps(
            ligand_path="",
            protein_pdb="",
            out_dir="qabfe_run",
            lig_resname="LIG",
            center_str="",
            sphere_radius=25.0,
            mode_val="abfe",
            protocol_val="eq",
            charge_mode="auto",
            softcore="beutler",
            ff_val="AMBER14sb",
            timestep="auto",
            hmr_mass="",
            fast_nonbond_toggle=["on"],
            nb_precision="double",
            cluster_val="ILF_SERIAL",
            replicates=5,
            temperature=298.15,
            n_restr="",
            n_elec="",
            n_vdw="",
            prod_steps=33333,
            n_switches=100,
            switch_steps=250000,
            setup_flags=[],
            scratch_dir="",
            hmr_toggle=["on"],
            hmr_qatoms_toggle=["on"],
            boresch_state={},
        )
        assert review_state["cli_command"].startswith("qabfe ")
        assert len(review_state["issues"]) >= 2
        assert review_state["issues"][0]["target_id"] == "md3-qabfe-ligand-path"

    @pytest.mark.skipif(not has_dash(), reason="Dash not installed in base Python environment")
    def test_wp5_qabfe_gui_physics_controls_cli_and_provenance(self, tmp_path: Path):
        import shlex

        layout = qabfe_tab.build_qabfe_tab(theme="light", mode="setup")
        ids = self._collect_ids(layout)
        for expected_id in (
            "md3-qabfe-membrane",
            "md3-qabfe-neutralize-sphere",
            "md3-qabfe-coion-env-restraint-k",
            "md3-qabfe-vdw-complex-ns",
            "md3-qabfe-hrex-toggle",
            "md3-qabfe-hrex-stages",
            "md3-qabfe-gcmc-toggle",
            "md3-qabfe-gcmc-radius",
            "md3-qabfe-gcmc-ghost-waters",
        ):
            assert expected_id in ids, f"Missing WP-5 Q-ABFE Setup ID: {expected_id}"

        lig = tmp_path / "lig.pdb"
        prot = tmp_path / "prot.pdb"
        lig.write_text("HETATM    1  C1  LIG L   1       0.000   0.000   0.000  1.00  0.00           C\n", encoding="utf-8")
        prot.write_text("ATOM      1  CA  ALA A   1       5.000   0.000   0.000  1.00  0.00           C\n", encoding="utf-8")

        review = qabfe_tab._compute_qabfe_review_and_steps(
            ligand_path=str(lig),
            protein_pdb=str(prot),
            out_dir=str(tmp_path / "out"),
            lig_resname="LIG",
            center_str="",
            sphere_radius=28.0,
            mode_val="abfe",
            protocol_val="eq",
            charge_mode="auto",
            softcore="beutler",
            ff_val="AMBER14sb",
            timestep="2fs",
            hmr_mass="",
            fast_nonbond_toggle=[],
            nb_precision="double",
            cluster_val="ILF_SERIAL",
            replicates=3,
            temperature=298.15,
            n_restr="",
            n_elec="",
            n_vdw="",
            prod_steps=50000,
            n_switches=100,
            switch_steps=250000,
            setup_flags=[],
            scratch_dir="",
            hmr_toggle=[],
            hmr_qatoms_toggle=[],
            boresch_state={},
            membrane_preset="on",
            neutralize_sphere="counterions",
            coion_env_restraint_k=2.5,
            vdw_complex_ns=0.75,
            hrex_toggle=["on"],
            hrex_stages="complex/3.vdw complex/2.elec",
            gcmc_toggle=["on"],
            gcmc_radius=8.5,
            gcmc_ghost_waters=32,
        )
        assert review["issues"] == []
        toks = shlex.split(review["cli_command"])
        for flag in (
            "--membrane",
            "--neutralize-sphere",
            "--coion-env-restraint-k",
            "--vdw-complex-ns",
            "--hrex",
            "--hrex-stages",
            "--gcmc",
            "--gcmc-radius",
            "--gcmc-ghost-waters",
        ):
            assert flag in toks, f"Expected {flag} in exported CLI: {review['cli_command']}"

        from QligFEP.CLI import qabfe_cli

        parser = qabfe_cli.build_setup_parser()
        opt_strings = {opt for act in parser._actions for opt in act.option_strings}
        non_gcmc_review = qabfe_tab._compute_qabfe_review_and_steps(
            ligand_path=str(lig),
            protein_pdb=str(prot),
            out_dir=str(tmp_path / "out2"),
            lig_resname="LIG",
            center_str="",
            sphere_radius=28.0,
            mode_val="abfe",
            protocol_val="eq",
            charge_mode="auto",
            softcore="beutler",
            ff_val="AMBER14sb",
            timestep="2fs",
            hmr_mass="",
            fast_nonbond_toggle=[],
            nb_precision="double",
            cluster_val="ILF_SERIAL",
            replicates=3,
            temperature=298.15,
            n_restr="",
            n_elec="",
            n_vdw="",
            prod_steps=50000,
            n_switches=100,
            switch_steps=250000,
            setup_flags=[],
            scratch_dir="",
            hmr_toggle=[],
            hmr_qatoms_toggle=[],
            boresch_state={},
            membrane_preset="on",
            neutralize_sphere="counterions",
            coion_env_restraint_k=2.5,
            vdw_complex_ns=0.75,
            hrex_toggle=["on"],
            hrex_stages="complex/3.vdw",
        )
        parsed = parser.parse_args(shlex.split(non_gcmc_review["cli_command"])[1:])
        assert parsed.membrane == "on"
        assert parsed.neutralize_sphere == "counterions"
        assert parsed.coion_env_restraint_k == pytest.approx(2.5)
        assert parsed.vdw_complex_ns == pytest.approx(0.75)
        assert parsed.hrex is True
        assert parsed.hrex_stages == ["complex/3.vdw"]
        if "--gcmc" in opt_strings:
            parsed_all = parser.parse_args(toks[1:])
            assert parsed_all.gcmc is True

        cfg, extra = svc.build_qabfe_config(
            {
                "ligand_path": str(lig),
                "protein_pdb": str(prot),
                "out_dir": str(tmp_path / "cfg_out"),
                "membrane_preset": "on",
                "neutralize_sphere": "counterions",
                "coion_env_restraint_k": 2.5,
                "vdw_complex_ns": 0.75,
                "hrex": True,
                "hrex_stages": "complex/3.vdw,complex/2.elec",
                "gcmc": True,
                "gcmc_radius_A": 8.5,
                "gcmc_ghost_waters": 32,
            }
        )
        assert cfg.membrane_preset == "on"
        assert cfg.neutralize_sphere == "counterions"
        assert cfg.coion_env_restraint_k == pytest.approx(2.5)
        assert cfg.vdw_complex_ns == pytest.approx(0.75)
        assert cfg.hrex_stages == ("complex/3.vdw", "complex/2.elec")
        assert getattr(cfg, "gcmc", extra["gcmc"]) is True
        assert getattr(cfg, "gcmc_radius_A", extra["gcmc_radius_A"]) == pytest.approx(8.5)
        assert getattr(cfg, "gcmc_ghost_waters", extra["gcmc_ghost_waters"]) == 32

        asrun_dir = tmp_path / "asrun_proj"
        asrun_dir.mkdir()
        (asrun_dir / "qfep_project.json").write_text(
            json.dumps(
                {
                    "workflow": "qabfe",
                    "setup_params": {
                        "membrane_preset": "on",
                        "neutralize_sphere": "counterions",
                        "coion_env_restraint_k": 2.5,
                        "vdw_complex_ns": 0.75,
                        "hrex": True,
                        "hrex_stages": ["complex/3.vdw"],
                        "gcmc": True,
                        "gcmc_radius_A": 8.5,
                        "gcmc_ghost_waters": 32,
                    },
                }
            ),
            encoding="utf-8",
        )
        from dash import dcc, html

        asrun_ui = qabfe_tab._build_qabfe_asrun(
            html,
            dcc,
            theme="light",
            project_dir=str(asrun_dir),
            provenance={"fields": {}, "_meta": {}},
        )
        rendered_txt = repr(asrun_ui)
        for label in (
            "Membrane Preset",
            "Sphere Neutralization",
            "Co-ion Env Restraint k",
            "complex/3.vdw Length",
            "HREX",
            "HREX Stages",
            "Active-Site GCMC",
            "GCMC Radius",
            "GCMC Ghost Waters",
        ):
            assert label in rendered_txt

    @pytest.mark.skipif(not has_dash(), reason="Dash not installed in base Python environment")
    def test_wp5_cytoscape_notify_guard_and_narrow_results_overflow(self):
        from dash import dcc, html
        from QligFEP.gui import app as gui_app
        from QligFEP.gui.components import graph_view

        html_doc = gui_app._build_index_string("/*base*/", "data:image/svg+xml,", "Q")
        assert "_patchCytoscapeLifecycle" in html_doc
        assert "origEndBatch" in html_doc
        assert "origResize" in html_doc
        assert "origLayout" in html_doc
        assert ".md3-qabfe-cycle-grid" in html_doc
        assert "@media (max-width: 1099px)" in html_doc

        payload = {
            "nodes": [{"id": "A"}, {"id": "B"}],
            "edges": [{"id": "A~B", "from": "A", "to": "B", "ddg_bar": 0.5}],
        }
        comp = graph_view.build_perturbation_graph_component(payload, layout_name="cose", mode="analyze")
        if graph_view.cyto is not None:
            cyto_el = comp.children[1]
            assert cyto_el.layout.get("animate") is False

        cycle_div = qabfe_tab._render_qabfe_diagnostic_tab(
            html,
            dcc,
            "cycle",
            {"protocol": "eq", "mode": "abfe", "stages": {"water/1.elec": {"ddg_mbar": -1.0}}, "dg_total_kcal": -1.0},
            theme="light",
            in_drawer=False,
        )
        assert cycle_div.className == "md3-qabfe-cycle-grid"
