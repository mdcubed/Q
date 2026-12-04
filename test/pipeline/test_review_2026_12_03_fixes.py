"""Regression tests for sphere-center validation, parallel chains, BAR SEM, templates, GUI, and legacy tools."""

from __future__ import annotations

import importlib
import json
import math
import os
import stat
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from QligFEP.CLI import parser_base
from QligFEP.analyze_fhe import analyze_fhe, statistical_inefficiency, write_results as write_fhe_results
from QligFEP.gui.services.qligfep_service import (
    _read_leg_directory,
    build_qligfep_setup_plan,
    recompute_with_exclusions,
)
from QligFEP.gui.tabs import qligfep_tab
from QligFEP.qligfep import QligFEP
from QligFEP.templates import (
    get_equilibration_configs,
    get_neq_endpoint_config,
    get_production_config,
    render_md_input,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def _simple_network(proj_dir: Path) -> dict:
    return {
        "nodes": [
            {"id": "ligA", "name": "ligA", "smiles": "c1ccccc1", "path": str(proj_dir / "ligA.pdb")},
            {"id": "ligB", "name": "ligB", "smiles": "c1ccc(C)cc1", "path": str(proj_dir / "ligB.pdb")},
        ],
        "edges": [
            {"from": "ligA", "to": "ligB", "same_charge": True},
        ],
    }


def _write_minimal_pdb(path: Path, coords: list[tuple[float, float, float]], resname: str = "LIG") -> None:
    lines = []
    for idx, (x, y, z) in enumerate(coords, start=1):
        lines.append(
            f"ATOM  {idx:5d}  C{idx:<2d} {resname:<3s} A   1    {x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00           C\n"
        )
    lines.append("END\n")
    path.write_text("".join(lines), encoding="utf-8")


# ---------------------------------------------------------------------------
# 1. Sphere-center CLI forwarding & R - 3 A shell validation
# ---------------------------------------------------------------------------


def test_sphere_center_cli_plan_and_qprep_validation(tmp_path: Path):
    assert parser_base.parse_sphere_center(None) is None
    assert parser_base.parse_sphere_center("ligand") is None
    assert parser_base.parse_sphere_center("1.5, -2.0, 3.25") == pytest.approx((1.5, -2.0, 3.25))
    assert parser_base.parse_sphere_center("1.5 -2.0 3.25") == pytest.approx((1.5, -2.0, 3.25))
    with pytest.raises(ValueError):
        parser_base.parse_sphere_center("1.0, 2.0")
    with pytest.raises(ValueError):
        parser_base.parse_sphere_center("nan, 0, 0")

    proj = tmp_path / "proj_center"
    proj.mkdir()
    _write_minimal_pdb(proj / "ligA.pdb", [(1.0, 2.0, 3.0), (2.0, 2.0, 3.0)])
    _write_minimal_pdb(proj / "ligB.pdb", [(1.0, 2.0, 3.0), (1.0, 3.5, 3.0)])

    plan = build_qligfep_setup_plan(
        proj,
        _simple_network(proj),
        cluster="LOCAL",
        sphere_radius=25.0,
        sphere_center=[1.0, 2.0, 3.0],
        timestep="2fs",
    )
    assert plan["sphere_center"] == pytest.approx([1.0, 2.0, 3.0])
    for leg in plan["legs"]:
        assert "--sphere-center" in leg["argv"]
        idx = leg["argv"].index("--sphere-center")
        assert leg["argv"][idx + 1] == "1,2,3"

    with pytest.raises(ValueError, match="R - 3 A"):
        build_qligfep_setup_plan(
            proj,
            _simple_network(proj),
            cluster="LOCAL",
            sphere_radius=25.0,
            sphere_center=[30.0, 2.0, 3.0],
            timestep="2fs",
        )

    old_cwd = os.getcwd()
    try:
        os.chdir(proj)
        inp_dir = proj / "FEP_ligA_ligB" / "inputfiles"
        inp_dir.mkdir(parents=True)
        _write_minimal_pdb(inp_dir / "ligA_ligB.pdb", [(1.25, -2.5, 3.75), (2.0, -2.5, 3.75)], resname="LIG")
        ql = QligFEP(
            lig1="ligA",
            lig2="ligB",
            FF="AMBER14sb",
            system="water",
            cluster="LOCAL",
            sphereradius=25,
            sphere_center="1.25,-2.5,3.75",
        )
        ql.write_qprep(str(inp_dir))
        qprep_txt = (inp_dir / "qprep.inp").read_text()
        assert ql.cog == pytest.approx([1.25, -2.5, 3.75], abs=1e-6)
        assert "1.25 -2.5 3.75" in qprep_txt

        ql_bad = QligFEP(
            lig1="ligA",
            lig2="ligB",
            FF="AMBER14sb",
            system="water",
            cluster="LOCAL",
            sphereradius=25,
            sphere_center="25.0, -2.5, 3.75",
        )
        with pytest.raises(ValueError, match="R - 3 A"):
            ql_bad.write_qprep(str(inp_dir))
    finally:
        os.chdir(old_cwd)


# ---------------------------------------------------------------------------
# 2. Disjoint parallel-chain CPU pinning in QligFEP._format_parallel_05_block
# ---------------------------------------------------------------------------


_EXPAND_CPULIST_FN = (
    "_expand_cpulist() {\n"
    "    local IFS=, tok lo hi i\n"
    "    for tok in $1; do\n"
    "        if [[ \"$tok\" == *-* ]]; then\n"
    "            lo=\"${tok%-*}\"; hi=\"${tok#*-}\"\n"
    "            for ((i=lo; i<=hi; i++)); do echo \"$i\"; done\n"
    "        else\n"
    "            echo \"$tok\"\n"
    "        fi\n"
    "    done\n"
    "}\n"
)


def test_parallel_chains_serial_and_mpi_disjoint_cpu_pinning(tmp_path: Path):
    stub_dir = tmp_dir = tmp_path / "stubs"
    stub_dir.mkdir()
    log_file = tmp_path / "chain_exec.log"

    (stub_dir / "taskset").write_text(
        "#!/bin/bash\n"
        "cpuset=\"\"\n"
        "if [ \"$1\" = \"-c\" ]; then cpuset=\"$2\"; shift 2; fi\n"
        f"echo \"TASKSET=$cpuset CMD=$*\" >> \"{log_file}\"\n"
        "exec \"$@\"\n",
        encoding="utf-8",
    )
    (stub_dir / "qdyn").write_text(
        f"#!/bin/bash\necho \"QDYN ARGS=$*\" >> \"{log_file}\"\n",
        encoding="utf-8",
    )
    (stub_dir / "mpirun").write_text(
        f"#!/bin/bash\necho \"MPIRUN ARGS=$*\" >> \"{log_file}\"\n",
        encoding="utf-8",
    )
    for exe in (stub_dir / "taskset", stub_dir / "qdyn", stub_dir / "mpirun"):
        exe.chmod(exe.stat().st_mode | stat.S_IXUSR)

    # Serial mode: taskset pins chain 1 and chain 2 to disjoint CPUs 0 and 1
    serial_block = QligFEP._format_parallel_05_block(
        ["md_0600_0400.inp"],
        ["md_0400_0600.inp"],
        mpirun="qdyn",
        use_mpi=False,
        default_ntasks=1,
    )
    serial_script = tmp_path / "run_serial.sh"
    serial_script.write_text(
        f"#!/bin/bash\nset -euo pipefail\n{_EXPAND_CPULIST_FN}\nqdyn=\"{tmp_dir / 'qdyn'}\"\n{serial_block}\n",
        encoding="utf-8",
    )
    env = {
        **os.environ,
        "PATH": f"{stub_dir}:{os.environ.get('PATH', '')}",
        "cpu_list": "0-7",
    }
    subprocess.run(["bash", str(serial_script)], env=env, cwd=tmp_path, check=True)
    serial_text = log_file.read_text(encoding="utf-8")
    assert "TASKSET=0 CMD=" in serial_text
    assert "TASKSET=1 CMD=" in serial_text

    # MPI mode: mpirun pins chain 1 and chain 2 to disjoint CPU sets 0,1 and 2,3
    log_file.unlink()
    mpi_block = QligFEP._format_parallel_05_block(
        ["md_0600_0400.inp"],
        ["md_0400_0600.inp"],
        mpirun="mpirun -n 4 qdynp",
        use_mpi=True,
        default_ntasks=4,
    )
    mpi_script = tmp_path / "run_mpi.sh"
    mpi_script.write_text(
        f"#!/bin/bash\nset -euo pipefail\n{_EXPAND_CPULIST_FN}\nqdyn=\"qdynp\"\n{mpi_block}\n",
        encoding="utf-8",
    )
    env_mpi = {
        **os.environ,
        "PATH": f"{stub_dir}:{os.environ.get('PATH', '')}",
        "SLURM_NTASKS": "4",
        "cpu_list": "0-7",
    }
    env_mpi.pop("SLURM_JOB_ID", None)
    subprocess.run(["bash", str(mpi_script)], env=env_mpi, cwd=tmp_path, check=True)
    mpi_text = log_file.read_text(encoding="utf-8")
    assert "MPIRUN ARGS=-n 2 --cpu-set 0,1 --bind-to core qdynp md_0600_0400.inp" in mpi_text
    assert "MPIRUN ARGS=-n 2 --cpu-set 2,3 --bind-to core qdynp md_0400_0600.inp" in mpi_text


# ---------------------------------------------------------------------------
# 3. Geyer statistical_inefficiency, BAR SEM propagation & edge_drawer SEM UI
# ---------------------------------------------------------------------------


def _write_fhe(path: Path, src2: float, targets: list[float], cols: list[np.ndarray]) -> Path:
    lines = [
        "# Q_FOREIGN_WORKS_V2",
        "# method gapsys",
        "# softcore_parameters 0.85 6 0.5",
        "# target_state2_weights " + " ".join(f"{t:.17g}" for t in targets),
        "# units kcal/mol",
    ]
    for i in range(cols[0].shape[0]):
        vals = " ".join(f"{col[i]:.15e}" for col in cols)
        lines.append(f"{i + 1} {1.0 - src2:.17g} {src2:.17g} {vals}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def test_statistical_inefficiency_bar_sem_and_edge_drawer_display(tmp_path: Path):
    rng = np.random.default_rng(12345)
    n = 300
    phi = 0.7

    def ar1(mean: float, sd: float) -> np.ndarray:
        z = rng.normal(0.0, sd * math.sqrt(1.0 - phi * phi), size=n)
        x = np.empty(n, dtype=float)
        x[0] = mean + rng.normal(0.0, sd)
        for i in range(1, n):
            x[i] = mean + phi * (x[i - 1] - mean) + z[i]
        return x

    w01 = ar1(1.2, 0.7)
    assert statistical_inefficiency(np.array([1.0, 2.0])) == 1.0
    assert statistical_inefficiency(w01) > 1.5

    w10 = ar1(-0.8, 0.7)
    w12 = ar1(1.4, 0.65)
    w21 = ar1(-1.0, 0.65)

    half = n // 2
    lam_mid_b2 = 0.5 + 1e-15
    f_list = [
        _write_fhe(tmp_path / "md_1000_0000.fhe", 0.0, [0.0, 0.5], [np.zeros(n), w01]),
        _write_fhe(tmp_path / "md_0500_0500_a.fhe", 0.5, [0.0, 0.5, 1.0], [w10[:half], np.zeros(half), w12[:half]]),
        _write_fhe(
            tmp_path / "md_0500_0500_b.fhe",
            lam_mid_b2,
            [0.0, 0.5, 1.0],
            [w10[half:], np.zeros(n - half), w12[half:]],
        ),
        _write_fhe(tmp_path / "md_0000_1000.fhe", 1.0, [0.5, 1.0], [w21, np.zeros(n)]),
    ]
    py_res = analyze_fhe(f_list, temperature=298.0, skip=0, stride=1)
    assert len(py_res["windows"]) == 3
    assert len(py_res["adjacent"]) == 2
    assert py_res["adjacent"][0]["g_forward"] > 1.5
    assert py_res["adjacent"][0]["g_reverse"] > 1.5

    # Vanishing overlap -> inf in Python, null in serialized JSON, poor_overlap=True
    disjoint_files = [
        _write_fhe(tmp_path / "disj_0.fhe", 0.0, [0.0, 1.0], [np.zeros(40), 1000.0 + 0.01 * np.arange(40)]),
        _write_fhe(tmp_path / "disj_1.fhe", 1.0, [0.0, 1.0], [1000.0 + 0.01 * np.arange(40), np.zeros(40)]),
    ]
    disjoint_res = analyze_fhe(disjoint_files, temperature=298.0, skip=0, stride=1)
    assert math.isinf(disjoint_res["adjacent"][0]["delta_g_sem_kcal"])
    assert math.isinf(disjoint_res["total_delta_g_sem_kcal"])
    assert disjoint_res["adjacent"][0]["poor_overlap"] is True
    write_fhe_results(disjoint_res, tmp_path / "disjoint_bar")
    written = json.loads((tmp_path / "disjoint_bar.json").read_text(encoding="utf-8"))
    assert written["total_delta_g_sem_kcal"] is None
    assert written["adjacent"][0]["delta_g_sem_kcal"] is None

    # GUI ingestion propagates bar_sem_kcal and ddg_bar_analytical_sem
    leg_proj = tmp_path / "gui_leg_proj"
    for leg in ("1.water", "2.protein"):
        rep_dir = leg_proj / leg / "FEP_ligA_ligB" / "FEP1" / "298" / "1"
        rep_dir.mkdir(parents=True)
        write_fhe_results(py_res, rep_dir / "foreign_bar")
    w_leg = _read_leg_directory(leg_proj / "1.water" / "FEP_ligA_ligB", "1.water")
    p_leg = _read_leg_directory(leg_proj / "2.protein" / "FEP_ligA_ligB", "2.protein")
    expected_sem = py_res["total_delta_g_sem_kcal"]
    assert w_leg["replicates"][0]["bar_sem_kcal"] == pytest.approx(expected_sem, rel=1e-9)

    recomp = recompute_with_exclusions(
        {
            "project_root": str(leg_proj),
            "nodes": [{"node_id": "ligA"}, {"node_id": "ligB"}],
            "edges": [],
            "raw_edges": {
                "FEP_ligA_ligB": {
                    "edge_id": "FEP_ligA_ligB",
                    "from": "ligA",
                    "to": "ligB",
                    "protocol": "eq",
                    "1.water": w_leg,
                    "2.protein": p_leg,
                }
            },
            "nodes_meta": {"ligA": {}, "ligB": {}},
        }
    )
    edge_rec = recomp["edges"][0]
    assert edge_rec["ddg_bar_analytical_sem"] == pytest.approx(math.sqrt(2.0) * expected_sem, rel=1e-9)

    # Edge drawer replicates tab displays "± bar_sem" when bar_sem_kcal is present
    pytest.importorskip("dash")
    from QligFEP.gui.components.edge_drawer import build_qlig_replicates_tab

    bundle = {
        "edge_id": "FEP_ligA_ligB",
        "from": "ligA",
        "to": "ligB",
        "1.water": {
            "replicates": [
                {"replicate": 1, "status": "SUCCESS", "dGbar": -1.25, "bar_sem_kcal": 0.17, "runtime": "12s", "seed": 1}
            ]
        },
        "2.protein": {
            "replicates": [
                {"replicate": 1, "status": "SUCCESS", "dGbar": 0.50, "bar_sem_kcal": None, "runtime": "15s", "seed": 2}
            ]
        },
    }
    children = build_qlig_replicates_tab(bundle)
    rendered_text = repr(children)
    assert "\u22121.25 \u00b1 0.17" in rendered_text
    assert "+0.50" in rendered_text
    assert "+0.50 \u00b1" not in rendered_text


# ---------------------------------------------------------------------------
# 4. csvr defaults, hmr_qatoms binding, 3fs GUI preset & LRU cache key
# ---------------------------------------------------------------------------


def test_csvr_defaults_hmr_qatoms_binding_3fs_preset_and_lru_cache(tmp_path: Path, monkeypatch):
    for ts, hmr in (("1fs", 0.0), ("2fs", 0.0), ("3fs", 2.5), ("4fs", 3.024)):
        cfg = get_production_config(ts, shell_radius=25, hmr_mass=hmr)
        assert cfg.params.thermostat == "csvr"
        assert cfg.params.bath_coupling == pytest.approx(100.0)
        prod_inp = render_md_input(
            params=cfg.params,
            lambda1=1.0,
            lambda2=0.0,
            trajectory_file="md.dcd",
            final_file="md.re",
            restart_file="eq5.re",
        )
        assert "thermostat                csvr" in prod_inp
        assert "bath_coupling             100.0" in prod_inp

    neq_cfg = get_neq_endpoint_config("2fs", shell_radius=25, steps=1000)
    assert neq_cfg.thermostat == "csvr"
    assert neq_cfg.bath_coupling == pytest.approx(100.0)
    neq_inp = render_md_input(
        params=neq_cfg,
        lambda1=1.0,
        lambda2=0.0,
        trajectory_file="neq.dcd",
        final_file="FINALFILE",
        restart_file="RESTARTFILE",
    )
    assert "thermostat                csvr" in neq_inp

    eq_cfgs = get_equilibration_configs("2fs", shell_radius=25)
    assert all(stage.params.thermostat is None for stage in eq_cfgs)

    # QligFEP(hmr_qatoms=True) binds self.hmr_qatoms and propagates to templates
    ql_qatoms = QligFEP(
        lig1="ligA",
        lig2="ligB",
        FF="AMBER14sb",
        system="water",
        cluster="LOCAL",
        timestep="3fs",
        hmr_mass=2.5,
        hmr_qatoms=True,
    )
    assert ql_qatoms.hmr_qatoms is True
    assert ql_qatoms.hmr_mass == pytest.approx(2.5)
    ql_qatoms.atomoffset = 0
    ql_qatoms.write_md_files(["1.000", "0.500", "0.000"], str(tmp_path), 1, 1, [[1, 2]])
    md_txt = (tmp_path / "md_0500_0500.inp").read_text(encoding="utf-8")
    assert "hmr_mass                  2.5" in md_txt
    assert "hmr_qatoms                on" in md_txt

    ql_default = QligFEP(
        lig1="ligA",
        lig2="ligB",
        FF="AMBER14sb",
        system="water",
        cluster="LOCAL",
        timestep="3fs",
        hmr_mass=2.5,
    )
    assert ql_default.hmr_qatoms is False

    # GUI 3fs fast preset
    fast_preset = qligfep_tab.resolve_md_settings(hmr=["on"], timestep_override="auto")
    assert fast_preset["timestep"] == "3fs"
    assert fast_preset["hmr_mass"] == pytest.approx(2.5)

    # GUI LRU cache key behavior: single recompute per action, zero on edge selection
    dash_pkg = pytest.importorskip("dash")
    app = dash_pkg.Dash(__name__)
    qligfep_tab.register_qligfep_callbacks(app)
    qligfep_tab.clear_recomputed_results_cache()

    calls = {"count": 0}
    real_recompute = recompute_with_exclusions

    def counted_recompute(*args, **kwargs):
        calls["count"] += 1
        return real_recompute(*args, **kwargs)

    monkeypatch.setattr(qligfep_tab, "recompute_with_exclusions", counted_recompute)

    payload = {
        "project_root": "/tmp/review_lru_mock",
        "nodes": [
            {"node_id": "ligA", "label": "ligA", "dg_pred": -1.0, "dg_exp": -1.2},
            {"node_id": "ligB", "label": "ligB", "dg_pred": 0.5, "dg_exp": 0.3},
        ],
        "edges": [
            {
                "edge_id": "FEP_ligA_ligB",
                "from": "ligA",
                "to": "ligB",
                "active": True,
                "grade": "GOOD",
                "ddg_bar": 1.5,
                "ddg_bar_sem": 0.1,
                "ddg_ccc": 1.5,
                "ddg_ccc_sem": 0.1,
                "ddg_exp": 1.5,
                "estimator_used": "bar_qfep",
                "estimator_status": "ok",
                "water_n_valid": 3,
                "water_n_expected": 3,
                "protein_n_valid": 3,
                "protein_n_expected": 3,
            }
        ],
        "cycles": [],
        "raw_edges": {
            "FEP_ligA_ligB": {
                "edge_id": "FEP_ligA_ligB",
                "from": "ligA",
                "to": "ligB",
                "protocol": "eq",
                "1.water": {
                    "exists": True,
                    "has_inputs": True,
                    "fep_stage": "lambda",
                    "temperature": 298,
                    "input_n_lambdas": 11,
                    "n_expected": 3,
                    "is_neq": False,
                    "FEP_result": {m: {"energies": [1.0, 1.1, 0.9]} for m in ("dG", "dGf", "dGr", "dGos", "dGbar")},
                    "replicates": [],
                },
                "2.protein": {
                    "exists": True,
                    "has_inputs": True,
                    "fep_stage": "lambda",
                    "temperature": 298,
                    "input_n_lambdas": 11,
                    "n_expected": 3,
                    "is_neq": False,
                    "FEP_result": {m: {"energies": [2.5, 2.6, 2.4]} for m in ("dG", "dGf", "dGr", "dGos", "dGbar")},
                    "replicates": [],
                },
            }
        },
        "nodes_meta": {"ligA": {"exp_dg": -1.2}, "ligB": {"exp_dg": 0.3}},
    }

    def _cb(out_id: str):
        key = next(k for k in app.callback_map if out_id in k)
        return app.callback_map[key]["callback"].__wrapped__

    compute_cb = _cb("qlig-result-key-store.data")
    drawer_cb = _cb("qlig-drawer-title.children")
    corr_cb = _cb("qlig-corr-ddg-plot.figure")

    excl = {"edges": [], "nodes": [], "show_only_excluded": False}
    result_key = compute_cb(payload, excl, "bar_qfep", [], "mle")
    assert calls["count"] == 1
    drawer_cb("FEP_ligA_ligB", result_key, "CCC-BAR", payload)
    corr_cb("CCC-BAR", "both", [], result_key, "FEP_ligA_ligB", excl, payload)
    assert calls["count"] == 1


# ---------------------------------------------------------------------------
# 5. Legacy Python 3 fixes & [project.scripts] CLI smoke tests
# ---------------------------------------------------------------------------


def test_legacy_imports_charmm2q_qmapfep_renumber_and_cli_help(tmp_path: Path):
    for mod_name in (
        "QligFEP.qmapfep",
        "QligFEP.charmm2Q",
        "QligFEP.scripts.generate_charmm",
        "QligFEP.scripts.generate_opls",
        "QligFEP.scripts.renumber",
    ):
        importlib.import_module(mod_name)

    from QligFEP.charmm2Q import Run as Charmm2QRun
    from QligFEP.qmapfep import _linplot, compute_point_metrics
    from QligFEP.scripts import generate_charmm, generate_opls, renumber

    metrics_res = compute_point_metrics([-8.0, -7.0, -6.0], [-7.9, -7.2, -5.8])
    assert metrics_res["rmse"] < 0.25
    plot_path = _linplot([-8.0, -7.0], [-7.9, -7.2], d="ddG", error=[0.1, 0.2], storedir=tmp_path)
    assert plot_path is not None and Path(plot_path).is_file()

    old_cwd = os.getcwd()
    try:
        os.chdir(tmp_path)
        (tmp_path / "mini.rtf").write_text(
            "* Minimal CGenFF topology\n"
            "MASS   1 CG2O1  12.01100\n"
            "RESI MIN          0.00\n"
            "GROUP\n"
            "ATOM C1   CG2O1   0.10 !\n"
            "END\n",
            encoding="utf-8",
        )
        (tmp_path / "mini.prm").write_text(
            "* Minimal CGenFF parameter file\n"
            "BONDS\n"
            "CG2O1  X      300.000   1.500 ! test wildcard\n"
            "ANGLES\n"
            "CG2O1  CG2O1  X   50.00  109.5  0.0  0.0!\n"
            "NONBONDED\n"
            "CG2O1  0.0  -0.11  2.00\n"
            "END\n",
            encoding="utf-8",
        )
        Charmm2QRun(lig="mini", merge=False, forcefield="CHARMM36").toplevel()
        assert (tmp_path / "Qmini.prm").is_file()
        assert (tmp_path / "Qmini.lib").is_file()
        assert "?" in (tmp_path / "Qmini.prm").read_text(encoding="utf-8")
    finally:
        os.chdir(old_cwd)

    pdb_in = tmp_path / "res_in.pdb"
    pdb_in.write_text(
        "ATOM      1  CA  ALA A   5       1.000   2.000   3.000  1.00  0.00           C\n"
        "ATOM      2  CA  GLY A   8       4.000   5.000   6.000  1.00  0.00           C\n",
        encoding="utf-8",
    )
    renumber.main(["-i", str(pdb_in), "10"])
    renum_out = tmp_path / "res_in_renumber.pdb"
    assert renum_out.is_file()
    out_lines = renum_out.read_text(encoding="utf-8").splitlines()
    assert len(out_lines) == 2
    assert "11" in out_lines[0] and "12" in out_lines[1]

    for mod in (generate_charmm, generate_opls, renumber):
        with pytest.raises(SystemExit) as exc_info:
            mod.main(["--help"])
        assert exc_info.value.code == 0

    pyproject = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    in_scripts = False
    scripts = {}
    for raw_ln in pyproject.splitlines():
        ln = raw_ln.strip()
        if ln == "[project.scripts]":
            in_scripts = True
            continue
        if in_scripts and ln.startswith("["):
            break
        if in_scripts and "=" in ln and not ln.startswith("#"):
            k, v = ln.split("=", 1)
            scripts[k.strip()] = v.strip().strip('"').strip("'")
    assert len(scripts) >= 10

    env = {**os.environ, "PYTHONPATH": str(REPO_ROOT / "src")}
    optional_env_markers = ("parallel_config", "openff", "lomap", "kartograf", "gufe", "openmm")
    for name, target in scripts.items():
        mod_path, attr = target.split(":", 1)
        code = (
            "import importlib, sys\n"
            f"sys.argv = [{name!r}, '--help']\n"
            f"fn = getattr(importlib.import_module({mod_path!r}), {attr!r})\n"
            "fn()\n"
        )
        proc = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=False)
        if proc.returncode != 0 and any(m in proc.stderr for m in optional_env_markers):
            continue
        assert proc.returncode == 0, f"{name} ({target}) --help failed:\n{proc.stderr}\n{proc.stdout}"
