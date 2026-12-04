"""Regression tests for Gate 10 GUI export, submit wrappers, completeness gating, and caching."""

from __future__ import annotations

import json
import os
import shlex
import stat
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest

from QligFEP import analyze_fhe
from QligFEP.CLI.parser_base import parse_arguments
from QligFEP.gui.cache import ProjectCache
from QligFEP.gui.components.project_bar import project_has_results
from QligFEP.gui.services import qabfe_service, qligfep_service, qresfep_service
from QligFEP.gui.services.run_config import SUBMIT_STATUS_FILE, parse_submit_status
from QligFEP.gui.tabs import qligfep_tab


def _write_foreign_fhe_window(
    path: Path,
    src_lam2: float,
    targets: list[float],
    works_per_frame: list[list[float]],
    *,
    method: str = "gapsys",
) -> Path:
    lines = [
        "# Q_FOREIGN_WORKS_V2",
        f"# method {method}",
        "# softcore_parameters 0.85 6 0.5",
        "# target_state2_weights " + " ".join(f"{t:.6f}" for t in targets),
        "# units kcal/mol",
    ]
    for idx, works in enumerate(works_per_frame, start=1):
        w_str = " ".join(f"{w:.10f}" for w in works)
        lines.append(f"{idx * 100:8d} {1.0 - src_lam2:8.4f} {src_lam2:8.4f} {w_str}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _write_three_window_gapsys_fhe(rep_dir: Path) -> list[Path]:
    rep_dir.mkdir(parents=True, exist_ok=True)
    f0 = _write_foreign_fhe_window(
        rep_dir / "md_1000_0000.fhe", 0.0, [0.0, 0.5], [[0.0, 1.20], [0.0, 1.35], [0.0, 1.15], [0.0, 1.30]]
    )
    f1 = _write_foreign_fhe_window(
        rep_dir / "md_0500_0500.fhe",
        0.5,
        [0.0, 0.5, 1.0],
        [[-1.10, 0.0, 0.85], [-1.05, 0.0, 0.90], [-1.25, 0.0, 0.80], [-1.15, 0.0, 0.95]],
    )
    f2 = _write_foreign_fhe_window(
        rep_dir / "md_0000_1000.fhe", 1.0, [0.5, 1.0], [[-0.75, 0.0], [-0.80, 0.0], [-0.70, 0.0], [-0.85, 0.0]]
    )
    return [f0, f1, f2]


def _write_linear_npz_replicate(rep_dir: Path, delta_g: float = 0.5) -> None:
    rep_dir.mkdir(parents=True, exist_ok=True)
    lams = np.array([[1.0, 0.0], [0.5, 0.5], [0.0, 1.0]], dtype=float)
    rng = np.random.default_rng(7)
    n = 60
    energies = np.zeros((3, n, 2), dtype=float)
    for w in range(3):
        e0 = rng.normal(0.0, 0.3, size=n)
        energies[w, :, 0] = e0
        energies[w, :, 1] = e0 + delta_g
    np.savez(rep_dir / "energies.npz", lambdas=lams, energies=energies, kT=0.5921868, skip=5)


def test_qligfep_export_parses_in_real_cli_and_rejects_hrex(tmp_path: Path):
    """Exported commands include -s protein / -s water, parse in parser_base, and forward 310 K."""
    net = {
        "nodes": [{"id": "ligA", "smiles": "c1ccccc1"}, {"id": "ligB", "smiles": "Cc1ccccc1"}],
        "edges": [{"from": "ligA", "to": "ligB"}],
    }
    proj = tmp_path / "proj_310"
    out = qligfep_service.export_qligfep_bundle(
        proj,
        net,
        {
            "force_field": "OPLS2015",
            "protocol": "eq",
            "cluster": "ILF_SERIAL",
            "replicates": 3,
            "windows": 11,
            "temperature": 310,
        },
        dry_run=True,
    )

    plan = out["plan"]
    assert len(plan["legs"]) == 2
    assert len(plan["cli_commands"]) == 2
    assert plan["temperature"] == pytest.approx(310.0)

    parsed_systems = set()
    for leg in plan["legs"]:
        tokens = shlex.split(leg["command"])
        assert tokens[0] == "qligfep"
        args = parse_arguments("QligFEP", tokens[1:])
        parsed_systems.add(args.system)
        assert args.lig1 == "ligA"
        assert args.lig2 == "ligB"
        assert args.FF == "OPLS2015"
        assert args.cluster == "ILF_SERIAL"
        assert float(args.temperature) == pytest.approx(310.0)
        assert int(args.replicates) == 3
        assert int(args.windows) == 11

    assert parsed_systems == {"protein", "water"}

    setup_txt = Path(out["setup_script"]).read_text(encoding="utf-8")
    assert " -s protein " in setup_txt
    assert " -s water " in setup_txt
    assert " -T 310 " in setup_txt

    submit_txt = Path(out["submit_all"]).read_text(encoding="utf-8")
    assert "|| true" not in submit_txt
    assert SUBMIT_STATUS_FILE in submit_txt

    manifest = json.loads(Path(out["qfep_project_json"]).read_text(encoding="utf-8"))
    assert manifest["temperature"] == pytest.approx(310.0)
    assert manifest["cli_commands"] == plan["cli_commands"]

    with pytest.raises(ValueError, match="HREX"):
        qligfep_service.build_qligfep_setup_plan(tmp_path / "bad_hrex", net, cluster="LOCAL", hrex=True)


def test_submit_wrapper_fails_on_missing_launcher_and_failing_scheduler(tmp_path: Path):
    net = {"nodes": [{"id": "A"}, {"id": "B"}], "edges": [{"from": "A", "to": "B"}]}
    proj = tmp_path / "wrap_proj"
    out = qligfep_service.export_qligfep_bundle(
        proj,
        net,
        {"cluster": "ILF_SERIAL", "temperature": 310},
        dry_run=True,
    )
    submit_sh = Path(out["submit_all"])

    r_missing = subprocess.run(["bash", str(submit_sh)], capture_output=True, text=True)
    assert r_missing.returncode != 0
    rows_missing = parse_submit_status((proj / SUBMIT_STATUS_FILE).read_text(encoding="utf-8"))
    assert len(rows_missing) == 2
    assert all(row["status"] in ("MISSING_DIR", "MISSING_LAUNCHER") for row in rows_missing)

    for leg in out["plan"]["legs"]:
        launcher = proj / leg["workdir"] / leg["launcher"]
        launcher.parent.mkdir(parents=True, exist_ok=True)
        launcher.write_text("#!/bin/bash\necho run\n", encoding="utf-8")

    stub_fail = tmp_path / "sbatch_fail.sh"
    stub_fail.write_text(
        "#!/bin/bash\n"
        'case "$PWD" in\n'
        "  *1.water*) echo 'sbatch: error: invalid qos' >&2; exit 2 ;;\n"
        "  *) echo '55101' ;;\n"
        "esac\n",
        encoding="utf-8",
    )
    os.chmod(stub_fail, os.stat(stub_fail).st_mode | stat.S_IEXEC)
    r_fail = subprocess.run(
        ["bash", str(submit_sh)], env={**os.environ, "QFEP_SBATCH": str(stub_fail)}, capture_output=True, text=True
    )
    assert r_fail.returncode != 0
    rows_fail = {r["leg"]: r for r in parse_submit_status((proj / SUBMIT_STATUS_FILE).read_text(encoding="utf-8"))}
    assert rows_fail["2.protein/FEP_A_B"]["status"] == "OK"
    assert rows_fail["2.protein/FEP_A_B"]["job_id"] == "55101"
    assert rows_fail["1.water/FEP_A_B"]["status"] == "FAILED"

    stub_ok = tmp_path / "sbatch_ok.sh"
    stub_ok.write_text(
        "#!/bin/bash\n"
        'case "$PWD" in\n'
        "  *2.protein*) echo '70001' ;;\n"
        "  *) echo '70002' ;;\n"
        "esac\n",
        encoding="utf-8",
    )
    os.chmod(stub_ok, os.stat(stub_ok).st_mode | stat.S_IEXEC)
    r_ok = subprocess.run(
        ["bash", str(submit_sh)], env={**os.environ, "QFEP_SBATCH": str(stub_ok)}, capture_output=True, text=True
    )
    assert r_ok.returncode == 0
    rows_ok = {r["leg"]: r for r in parse_submit_status((proj / SUBMIT_STATUS_FILE).read_text(encoding="utf-8"))}
    assert rows_ok["2.protein/FEP_A_B"]["job_id"] == "70001"
    assert rows_ok["1.water/FEP_A_B"]["job_id"] == "70002"


def test_gapsys_fhe_gui_service_gates_mbar_and_caches(tmp_path: Path):
    proj = tmp_path / "gapsys_fhe_proj"
    proj.mkdir()
    (proj / "mapping.json").write_text(
        json.dumps({"nodes": [{"id": "A"}, {"id": "B"}], "edges": [{"from": "A", "to": "B"}]}),
        encoding="utf-8",
    )
    water_rep = proj / "1.water" / "FEP_A_B" / "FEP1" / "298" / "1"
    prot_rep = proj / "2.protein" / "FEP_A_B" / "FEP1" / "298" / "1"
    fhes_w = _write_three_window_gapsys_fhe(water_rep)
    fhes_p = _write_three_window_gapsys_fhe(prot_rep)

    ref_w = analyze_fhe.analyze_fhe(fhes_w, temperature=298.0, skip=0)
    ref_p = analyze_fhe.analyze_fhe(fhes_p, temperature=298.0, skip=0)
    analyze_fhe.write_results(ref_w, water_rep / "foreign_bar")
    analyze_fhe.write_results(ref_p, prot_rep / "foreign_bar")
    assert project_has_results(proj) is True

    payload = qligfep_service.load_qligfep_project(proj, use_cache=True)
    recomp_bar = qligfep_service.recompute_with_exclusions(payload, estimator="bar_python")
    edge_bar = recomp_bar["edges"][0]
    assert edge_bar["estimator_used"] == "foreign_bar"
    assert edge_bar["estimator_status"] == "ok"
    assert edge_bar["ddg_bar"] == pytest.approx(0.0, abs=1e-8)

    recomp_mbar = qligfep_service.recompute_with_exclusions(payload, estimator="mbar")
    edge_mbar = recomp_mbar["edges"][0]
    assert edge_mbar["estimator_status"] == "unsupported"
    assert edge_mbar["ddg_bar"] is None
    assert payload["estimator_support"]["mbar"] is False

    modeb_opts, _val, _auto_opts, _auto_val = qligfep_tab._modeb_estimator_controls(payload)
    assert all(opt["value"] != "mbar" for opt in modeb_opts)

    (prot_rep / "FAILED.log").write_text("MD exploded\n", encoding="utf-8")
    warm2 = qligfep_service.load_qligfep_project(proj, use_cache=True)
    assert warm2["edges"][0]["ddg_bar"] is None


def test_incomplete_qresfep_fep1_only_returns_no_value(tmp_path: Path):
    proj = tmp_path / "qres_fep1_only"
    for leg in ("protein", "tripeptide"):
        _write_linear_npz_replicate(proj / leg / "FEP_PHE10ALA" / "FEP1" / "298" / "1", delta_g=0.4)

    assert qresfep_service._compute_resfep_leg_mbar(proj / "protein" / "FEP_PHE10ALA", "298") is None

    for est in ("mbar", "dG_bar"):
        loaded = qresfep_service.load_qresfep_project(proj, temperature="298", estimator=est, use_cache=False)
        assert len(loaded["triage_rows"]) == 1
        row = loaded["triage_rows"][0]
        assert row["ddg"] is None
        assert row["dg_protein"] is None
        assert row["dg_tripeptide"] is None


def test_incomplete_qabfe_eq_and_neq_publish_no_final_total(tmp_path: Path):
    batch_root = tmp_path / "batch"
    proj = batch_root / "qabfe_partial"
    proj.mkdir(parents=True)
    (batch_root / "qabfe_empty" / "water").mkdir(parents=True)
    (proj / "run_manifest.json").write_text(
        json.dumps(
            {
                "mode": "abfe",
                "protocol": "eq",
                "temperature_K": 310.0,
                "config": {"mode": "abfe", "replicates": 1, "temperature": 310.0},
            }
        ),
        encoding="utf-8",
    )
    rep_dir = proj / "water" / "1.elec" / "FEP1" / "310" / "1"
    _write_three_window_gapsys_fhe(rep_dir)

    run = qabfe_service.load_qabfe_run(proj, cache=False)
    assert run["mode"] == "abfe"
    assert run["temperature_K"] == pytest.approx(310.0)
    assert run["status"] != "complete"
    assert run["complete"] is False
    assert run["dg_total_kcal"] is None
    assert run["sem_kcal"] is None

    table = qabfe_service.build_cycle_component_table(run)
    assert table[-1]["raw_dg_kcal"] is None
    assert table[-1]["signed_dg_kcal"] is None

    wf = qabfe_service.build_cycle_waterfall_figure(run)
    assert "total" not in list(wf.data[0].measure)

    (proj / "abfe_results.json").write_text(
        json.dumps(
            {
                "mode": "abfe",
                "dG_bind_kcal": 1.968714,
                "sem_kcal": 0.04,
                "missing_stages": ["water/2.vdw", "complex/1.restr", "complex/2.elec", "complex/3.vdw"],
                "qc_flags": ["MISSING_STAGES"],
                "stages": {"water/1.elec": {"mean_dg_kcal": 1.968714, "sem_dg_kcal": 0.04, "n_replicates": 1}},
            }
        ),
        encoding="utf-8",
    )
    run_legacy = qabfe_service.load_qabfe_run(proj, cache=False)
    assert run_legacy["status"] != "complete"
    assert run_legacy["dg_total_kcal"] is None

    batch = qabfe_service.load_qabfe_batch(batch_root, cache=False)
    by_name = {t["name"]: t for t in batch["targets"]}
    assert by_name["qabfe_partial"]["dg_calc_kcal"] is None

    run_conflict = qabfe_service.load_qabfe_run(proj, temperature=298.15, cache=False, recompute=True)
    assert "CONTEXT_CONFLICT" in run_conflict["qc_flags"]
    assert run_conflict["dg_total_kcal"] is None

    wf_unres = qabfe_service.build_cycle_waterfall_figure(
        {
            "mode": "hydration",
            "protocol": "eq",
            "status": "complete",
            "dg_total_kcal": -4.25,
            "sem_kcal": None,
            "stages": {
                "water/1.elec": {"mean_dg_kcal": 2.0, "sem_dg_kcal": 0.1, "n_replicates": 1, "qc_flags": []},
                "water/2.vdw": {"mean_dg_kcal": 2.25, "sem_dg_kcal": 0.1, "n_replicates": 1, "qc_flags": []},
            },
        }
    )
    assert "unresolved" in list(wf_unres.data[0].text)[-1]


def test_project_cache_concurrent_writes_and_force_refresh(tmp_path: Path):
    src = tmp_path / "data.txt"
    src.write_text("v1", encoding="utf-8")
    cache = ProjectCache(tmp_path)

    def _writer(i: int) -> None:
        cache.set("shared_key", [src], {"writer": i})

    with ThreadPoolExecutor(max_workers=8) as pool:
        for f in [pool.submit(_writer, i) for i in range(24)]:
            f.result()

    val = cache.get("shared_key", [src])
    assert isinstance(val, dict) and "writer" in val
    assert list(cache.cache_dir.glob("*.tmp")) == []

    calls = [0]

    def _compute():
        calls[0] += 1
        return {"fresh": calls[0]}

    res1 = cache.get_or_compute("shared_key", [src], _compute, force=True)
    assert res1 == {"fresh": 1}
    assert cache.get("shared_key", [src]) == {"fresh": 1}
