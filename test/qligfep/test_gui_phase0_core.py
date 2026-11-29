"""Unit tests for Q-FEP GUI Phase 0 pure-Python backend extensions."""

from __future__ import annotations

import json
import math
import stat
from pathlib import Path

import numpy as np
import pytest

from QligFEP.analysis_qc import (
    CONVERGENCE_STYLES,
    QCThresholds,
    compute_edge_hysteresis,
    compute_leg_hysteresis,
    grade_convergence,
    grade_fep_edge,
    solve_cycle_closure_mle,
)
from QligFEP.analyze_resfep import (
    read_mutation_leg,
    read_qfep_stage,
    read_qfep_stage_profile,
    read_resfep_stage_profiles,
)
from QligFEP.IO import read_qfep_profiles, read_qfep_verbose
from QligFEP.project import (
    discover_project,
    load_or_discover_project,
    load_project_manifest,
    save_project_manifest,
)
from QligFEP.resubmit import (
    ResubmitTarget,
    build_resubmit_script,
    detect_failed_replicates,
    extend_run_script_replicates,
    format_slurm_array,
    modify_md_protocol,
)


def _write_qfep_out(
    path: Path,
    *,
    lambdas: list[float] | None = None,
    dgf_steps: list[float] | None = None,
    dgr_steps: list[float] | None = None,
    os_steps: list[float] | None = None,
    bar_steps: list[float] | None = None,
    include_overflow: bool = False,
) -> None:
    """Write a synthetic qfep.out following src/q6/qfep.f90 formatting."""
    if lambdas is None:
        lambdas = [1.0, 0.5, 0.0]
    n = len(lambdas)
    if dgf_steps is None:
        dgf_steps = [1.2, 0.8]
    if dgr_steps is None:
        dgr_steps = [-1.1, -0.7]
    if os_steps is None:
        os_steps = [1.15, 0.75]
    if bar_steps is None:
        bar_steps = [1.16, 0.74]

    dgf_full = [0.0] + list(dgf_steps)
    dgr_full = list(dgr_steps) + [0.0]

    dgfsum = [0.0] * n
    for i in range(1, n):
        dgfsum[i] = dgfsum[i - 1] + dgf_full[i]

    dgrsum = [0.0] * n
    for i in range(n - 2, -1, -1):
        dgrsum[i] = dgrsum[i + 1] + dgr_full[i]

    dg_mid = [0.0] * n
    for i in range(1, n):
        dg_mid[i] = dg_mid[i - 1] + 0.5 * (dgf_full[i] - dgr_full[i - 1])

    ossum = [0.0] * n
    barsum = [0.0] * n
    for i in range(1, n):
        ossum[i] = ossum[i - 1] + os_steps[i - 1]
        barsum[i] = barsum[i - 1] + bar_steps[i - 1]

    lines = [
        "# Part 0: Average energies for all states in all files",
        "--> Name of file number 1: md_1.en",
    ]
    for idx, lam in enumerate(lambdas):
        eqrstr = "********" if (include_overflow and idx == 1) else "0.10"
        lines.append(
            f"md_{idx + 1}.en  1  1000  {lam:.6f}  -10.0  1.0  2.0  3.0  0.5  -5.0  -2.0  "
            f"-1.0  -0.5  -2.0  -0.4  -3.0  -1.0  {eqrstr}"
        )

    lines.extend(
        [
            "",
            "# Part 1: Free energy perturbation summary:",
            "# lambda(1)      dGf sum(dGf)      dGr sum(dGr)     <dG>",
        ]
    )
    for idx, lam in enumerate(lambdas):
        if include_overflow and idx == n - 1:
            lines.append(
                f"   {lam:.6f}  -Infinity  {dgfsum[idx]:8.3f}  {dgr_full[idx]:8.3f}  {dgrsum[idx]:8.3f}  {dg_mid[idx]:8.3f}"
            )
        else:
            lines.append(
                f"   {lam:.6f}  {dgf_full[idx]:8.3f}  {dgfsum[idx]:8.3f}  {dgr_full[idx]:8.3f}  {dgrsum[idx]:8.3f}  {dg_mid[idx]:8.3f}"
            )

    lines.extend(
        [
            "",
            "# Part 4: Termodynamic integration:",
            "# lambda(1)      dGti    sum(dGti)",
            f"   {lambdas[0]:.6f}     0.000     0.000",
            "",
            "# Part 5: Overlap sampling Lu et al:",
            "# lambda(1)      dG    sum(dG)",
        ]
    )
    os_col = [0.0] + list(os_steps)
    for idx, lam in enumerate(lambdas):
        lines.append(f"   {lam:.6f}  {os_col[idx]:8.3f}  {ossum[idx]:8.3f}")

    lines.extend(
        [
            "",
            "# Part 6: BAR Bennet:",
            "# lambda(1)      dG    sum(dG)",
        ]
    )
    bar_col = [0.0] + list(bar_steps)
    for idx, lam in enumerate(lambdas):
        lines.append(f"   {lam:.6f}  {bar_col[idx]:8.3f}  {barsum[idx]:8.3f}")

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# 1. IO.py Part 0/1/5/6 profile tests
# ---------------------------------------------------------------------------


def test_read_qfep_verbose_backward_compat_and_profiles(tmp_path):
    qfep_out = tmp_path / "qfep.out"
    _write_qfep_out(qfep_out, include_overflow=True)

    # Default call keeps exact 2-tuple signature for analyze_FEP.py callers
    part0, part6 = read_qfep_verbose(str(qfep_out))
    assert part0 is not None and part6 is not None
    assert len(part0) == 3
    assert math.isnan(part0.loc[1, "Eqrstr"])
    assert pytest.approx(part6["sum_dG"].iloc[-1], abs=1e-6) == 1.9

    # Extended 4-tuple mode
    p0, p1, p5, p6 = read_qfep_verbose(str(qfep_out), include_profiles=True)
    assert p0 is not None and p1 is not None and p5 is not None and p6 is not None
    assert list(p1.columns) == ["lambda_val", "dGf", "sum_dGf", "dGr", "sum_dGr", "dG"]
    assert math.isnan(p1["dGf"].iloc[-1])
    assert pytest.approx(p1["sum_dGf"].iloc[-1], abs=1e-6) == 2.0
    assert pytest.approx(p1["sum_dGr"].iloc[0], abs=1e-6) == -1.8
    assert list(p5.columns) == ["lambda_val", "dG", "sum_dG"]
    assert pytest.approx(p5["sum_dG"].iloc[-1], abs=1e-6) == 1.9

    profiles = read_qfep_profiles(qfep_out)
    assert profiles["error"] is None
    assert profiles["part1"].equals(p1)
    assert profiles["part5"].equals(p5)


def test_read_qfep_profiles_handles_missing_and_error_files(tmp_path):
    missing = read_qfep_profiles(tmp_path / "does_not_exist.out")
    assert missing["part0"] is None
    assert missing["part1"] is None
    assert "not found" in (missing["error"] or "").lower()

    errored = tmp_path / "err_qfep.out"
    errored.write_text("ERROR: insufficient samples\n", encoding="utf-8")
    res = read_qfep_profiles(errored)
    assert res["part1"] is None
    assert "ERROR:" in (res["error"] or "")


# ---------------------------------------------------------------------------
# 2. analyze_resfep.py stage-aware profile normalization
# ---------------------------------------------------------------------------


def test_resfep_stage_profiles_normal_gly_and_midlambda(tmp_path):
    # Case A: Normal (ALA20VAL, start=1) -> both stages run 1.0 -> 0.0
    ala_dir = tmp_path / "protein" / "FEP_ALA20VAL"
    for stage, vals in ((1, (1.0, 0.5)), (2, (0.4, 0.2))):
        _write_qfep_out(
            ala_dir / f"FEP{stage}" / "298" / "1" / "qfep.out",
            lambdas=[1.0, 0.5, 0.0],
            dgf_steps=[vals[0], vals[1]],
            dgr_steps=[-vals[0] - 0.1, -vals[1]],
            bar_steps=[vals[0] + 0.05, vals[1]],
        )
    prof_ala = read_resfep_stage_profiles(ala_dir, leg="protein", temperature="298")
    assert prof_ala["stages"]["FEP1"]["reverse_direction"] is False
    assert prof_ala["stages"]["FEP2"]["reverse_direction"] is False
    s1 = prof_ala["stages"]["FEP1"]["replicates"]["1"]
    assert list(s1["profile"]["progress"]) == pytest.approx([0.0, 0.5, 1.0])
    assert s1["profile"]["fwd_dG"].iloc[0] == pytest.approx(0.0)
    assert s1["profile"]["rev_dG"].iloc[0] == pytest.approx(0.0)
    assert s1["profile"]["fwd_dG"].iloc[-1] == pytest.approx(1.5)
    assert s1["profile"]["rev_dG"].iloc[-1] == pytest.approx(1.6)
    assert s1["hysteresis"] == pytest.approx(0.1)

    # Case B: GLY15ALA -> BOTH stages run 0.0 -> 1.0; normalized curve signs negate to match WT->MUT
    gly_dir = tmp_path / "protein" / "FEP_GLY15ALA"
    for stage in (1, 2):
        _write_qfep_out(
            gly_dir / f"FEP{stage}" / "298" / "1" / "qfep.out",
            lambdas=[0.0, 0.5, 1.0],
            dgf_steps=[-2.0, -1.0],  # MUT -> GLY negative in raw file
            dgr_steps=[+1.9, +0.9],
            bar_steps=[-1.95, -0.95],
        )
    leg_scalar = read_mutation_leg(gly_dir, "protein", "298")
    prof_gly = read_resfep_stage_profiles(gly_dir, leg="protein", temperature="298")
    for sname in ("FEP1", "FEP2"):
        st = prof_gly["stages"][sname]
        assert st["reverse_direction"] is True
        p = st["replicates"]["1"]["profile"]
        assert list(p["progress"]) == pytest.approx([0.0, 0.5, 1.0])
        assert p["fwd_dG"].iloc[0] == pytest.approx(0.0)
        assert p["rev_dG"].iloc[0] == pytest.approx(0.0)
        assert p["bar_dG"].iloc[0] == pytest.approx(0.0)
        assert p["fwd_dG"].iloc[-1] == pytest.approx(+3.0)
        assert p["rev_dG"].iloc[-1] == pytest.approx(+2.8)
        assert p["bar_dG"].iloc[-1] == pytest.approx(+2.9)
    assert leg_scalar.mean("dG_forward") == pytest.approx(6.0)
    assert leg_scalar.mean("dG_bar") == pytest.approx(5.8)

    # Case C: start=0.5 split run -> FEP1 reversed (0->1), FEP2 normal (1->0)
    mid_dir = tmp_path / "protein" / "FEP_TYR30PHE"
    (mid_dir / "inputfiles").mkdir(parents=True, exist_ok=True)
    (mid_dir / "inputfiles" / "resfep_config.json").write_text(
        json.dumps({"start": "0.5"}), encoding="utf-8"
    )
    _write_qfep_out(
        mid_dir / "FEP1" / "298" / "1" / "qfep.out",
        lambdas=[0.0, 0.5, 1.0],
        dgf_steps=[-0.5, -0.5],
        dgr_steps=[0.5, 0.5],
        bar_steps=[-0.5, -0.5],
    )
    _write_qfep_out(
        mid_dir / "FEP2" / "298" / "1" / "qfep.out",
        lambdas=[1.0, 0.5, 0.0],
        dgf_steps=[0.6, 0.4],
        dgr_steps=[-0.6, -0.4],
        bar_steps=[0.6, 0.4],
    )
    prof_mid = read_resfep_stage_profiles(mid_dir, leg="protein", temperature="298")
    assert prof_mid["start"] == "0.5"
    assert prof_mid["stages"]["FEP1"]["reverse_direction"] is True
    assert prof_mid["stages"]["FEP2"]["reverse_direction"] is False
    assert prof_mid["stages"]["FEP1"]["replicates"]["1"]["dG_bar"] == pytest.approx(1.0)
    assert prof_mid["stages"]["FEP2"]["replicates"]["1"]["dG_bar"] == pytest.approx(1.0)
    assert prof_mid["stages"]["FEP1"]["replicates"]["1"]["hysteresis"] == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# 3. analysis_qc.py hysteresis, grader, and WLS/MLE CCC solver
# ---------------------------------------------------------------------------


def test_hysteresis_and_convergence_grader():
    h = compute_leg_hysteresis([1.0, 1.2], [-1.3, -1.5])
    assert h["n_pairs"] == 2
    assert h["signed_mean"] == pytest.approx(-0.3)
    assert h["abs_mean"] == pytest.approx(0.3)
    assert h["max_abs"] == pytest.approx(0.3)

    g_good = grade_convergence(
        has_outputs=True,
        n_valid_water=5,
        n_expected_water=5,
        n_valid_protein=5,
        n_expected_protein=5,
        max_hysteresis=0.3,
        sem=0.15,
        abs_cycle_error=0.4,
        consistent=True,
    )
    assert g_good["grade"] == "GOOD"
    assert g_good["color"] == "#028E99"
    assert g_good["line_style"] == "solid"
    assert g_good["needs_resubmit"] is False

    g_fair = grade_convergence(
        has_outputs=True,
        n_valid_water=4,
        n_expected_water=5,
        n_valid_protein=5,
        n_expected_protein=5,
        max_hysteresis=0.75,
        sem=0.25,
    )
    assert g_fair["grade"] == "FAIR"
    assert g_fair["color"] == "#EA6302"
    assert g_fair["line_style"] == "dashed"
    assert g_fair["needs_resubmit"] is True
    assert any("moderate_hysteresis" in r for r in g_fair["reasons"])

    g_bad = grade_convergence(
        has_outputs=True,
        n_valid_water=5,
        n_expected_water=5,
        n_valid_protein=5,
        n_expected_protein=5,
        max_hysteresis=1.4,
        consistent=False,
    )
    assert g_bad["grade"] == "BAD"
    assert g_bad["color"] == "#C13536"
    assert "input_mismatch" in g_bad["reasons"]

    g_failed = grade_convergence(has_outputs=True, n_valid_water=1, n_valid_protein=5)
    assert g_failed["grade"] == "FAILED"
    assert g_failed["color"] == CONVERGENCE_STYLES["FAILED"]["color"]

    g_missing = grade_convergence(has_outputs=False)
    assert g_missing["grade"] == "MISSING"
    assert g_missing["color"] == "#8C97A9"
    assert g_missing["line_style"] == "thin-dashed"

    # Integration with FepReader-like dict via grade_fep_edge
    fake_data = {
        "1.water": {
            "FEP_L1_L2": {
                "fep_stage": "FEP1",
                "temperature": "298",
                "input_n_lambdas": 11,
                "FEP_result": {
                    "dGbar": {"energies": [1.0, 1.1, 0.9]},
                    "dGf": {"energies": [1.0, 1.1, 0.9]},
                    "dGr": {"energies": [-1.05, -1.0, -0.95]},
                },
            }
        },
        "2.protein": {
            "FEP_L1_L2": {
                "fep_stage": "FEP1",
                "temperature": "298",
                "input_n_lambdas": 11,
                "FEP_result": {
                    "dGbar": {"energies": [2.0, 2.1, 1.9]},
                    "dGf": {"energies": [2.0, 2.1, 1.9]},
                    "dGr": {"energies": [-2.0, -2.15, -1.85]},
                },
            }
        },
        "result": {
            "ddGbar": {
                "FEP_L1_L2": {
                    "from": "L1",
                    "to": "L2",
                    "ddGbar_avg": 1.0,
                    "ddGbar_sem": 0.1,
                    "ddGbar_std": 0.17,
                }
            }
        },
    }
    graded = grade_fep_edge(fake_data, "FEP_L1_L2", abs_cycle_error=0.2)
    assert graded["grade"] == "GOOD"
    assert graded["max_hysteresis"] < 0.5


def test_solve_cycle_closure_mle_closed_filtered_and_disconnected():
    # Closed triangle with closure error = (1.2 + 1.5 - 2.1) = +0.6 kcal/mol
    # Equal SEMs = 0.3 -> each edge absorbs -0.2 adjustment; edge SEMs shrink by sqrt(2/3)
    edges = [
        {"edge_id": "eAB", "from": "A", "to": "B", "ddg": 1.2, "sem": 0.3},
        {"edge_id": "eBC", "from": "B", "to": "C", "ddg": 1.5, "sem": 0.3},
        {"edge_id": "eAC", "from": "A", "to": "C", "ddg": 2.1, "sem": 0.3},
    ]
    res = solve_cycle_closure_mle(edges, anchors={"A": -9.0})
    by_id = {e["edge_id"]: e for e in res["edges"]}
    assert by_id["eAB"]["ddg_ccc"] == pytest.approx(1.0, abs=1e-10)
    assert by_id["eBC"]["ddg_ccc"] == pytest.approx(1.3, abs=1e-10)
    assert by_id["eAC"]["ddg_ccc"] == pytest.approx(2.3, abs=1e-10)
    # Exact closure
    assert (
        by_id["eAB"]["ddg_ccc"] + by_id["eBC"]["ddg_ccc"] - by_id["eAC"]["ddg_ccc"]
    ) == pytest.approx(0.0, abs=1e-12)
    assert by_id["eAB"]["sem_ccc"] == pytest.approx(0.3 * math.sqrt(2.0 / 3.0), abs=1e-10)
    assert res["nodes"]["A"]["dg"] == pytest.approx(-9.0)
    assert res["nodes"]["A"]["sem"] == pytest.approx(0.0)
    assert res["nodes"]["B"]["dg"] == pytest.approx(-8.0)

    # Disconnected network + excluded bad edge + multiple anchors
    edges_multi = edges + [
        {"edge_id": "eBC_bad", "from": "B", "to": "C", "ddg": 9.9, "sem": 0.1},
        {"edge_id": "eDE", "from": "D", "to": "E", "ddg": -0.8, "sem": 0.25},
    ]
    solved = solve_cycle_closure_mle(
        edges_multi,
        anchors={"A": -10.0, "C": -7.5},
        active_edges={"eAB", "eBC", "eAC", "eDE"},
    )
    assert len(solved["components"]) == 2
    assert solved["nodes"]["A"]["anchored"] is True
    assert solved["nodes"]["D"]["anchored"] is False
    # Relative ddG_ccc preserved across multi-anchor shift; mean anchor aligns to exp mean (-8.75)
    assert (solved["nodes"]["C"]["dg"] - solved["nodes"]["A"]["dg"]) == pytest.approx(2.3, abs=1e-10)
    assert 0.5 * (solved["nodes"]["A"]["dg"] + solved["nodes"]["C"]["dg"]) == pytest.approx(-8.75, abs=1e-10)
    # Disconnected tree edge keeps original ddG and SEM
    edge_map = {e["edge_id"]: e for e in solved["edges"]}
    assert edge_map["eBC_bad"]["active"] is False
    assert edge_map["eBC_bad"]["ddg_ccc"] is None
    assert edge_map["eDE"]["ddg_ccc"] == pytest.approx(-0.8, abs=1e-10)
    assert edge_map["eDE"]["sem_ccc"] == pytest.approx(0.25, abs=1e-10)


# ---------------------------------------------------------------------------
# 4. resubmit.py across QligFEP, QresFEP, QABFE
# ---------------------------------------------------------------------------


def _make_run_script(path: Path, seeds: list[int], temps: list[str] | None = None, md_cmds: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temps_line = f"temperatures=({' '.join(temps)})\n" if temps else "temperature=298.15\n"
    n_jobs = len(seeds) * (len(temps) if temps else 1)
    body = [
        "#!/bin/bash",
        "#SBATCH --time=06:00:00",
        f"#SBATCH --array=1-{n_jobs}",
        temps_line.rstrip(),
        f"seeds=({' '.join(str(s) for s in seeds)})",
    ]
    for cmd in (md_cmds or ["md_1000_0000.inp > md_1000_0000.log"]):
        body.append(f"mpirun $qdyn {cmd}")
    path.write_text("\n".join(body) + "\n", encoding="utf-8")


def test_resubmit_failed_extend_reps_and_extend_md(tmp_path):
    assert format_slurm_array([3, 1, 2, 5, 8, 7, 2]) == "1-3,5,7-8"

    # QligFEP edge with 4 reps: 1 OK, 2 CRASHED in slurm, 3 empty qfep.out, 4 missing
    qlig_edge = tmp_path / "qlig" / "2.protein" / "FEP_lig1_lig2"
    _make_run_script(qlig_edge / "inputfiles" / "runILF.sh", [101, 102, 103, 104], temps=["298"])
    _write_qfep_out(qlig_edge / "FEP1" / "298" / "1" / "qfep.out")
    (qlig_edge / "FEP1" / "298" / "2").mkdir(parents=True, exist_ok=True)
    _write_qfep_out(qlig_edge / "FEP1" / "298" / "2" / "qfep.out")
    (qlig_edge / "slurm.run2.100.out").write_text(
        "qdyn ended abnormally\n#    Replicate Number: 2\n#    Exit status: 1\n",
        encoding="utf-8",
    )
    (qlig_edge / "FEP1" / "298" / "3").mkdir(parents=True, exist_ok=True)
    (qlig_edge / "FEP1" / "298" / "3" / "qfep.out").write_text("", encoding="utf-8")

    # QresFEP mutation with 2 reps: rep 1 OK in both FEP1+FEP2, rep 2 failed in FEP2
    qres_mut = tmp_path / "qres" / "protein" / "FEP_ALA10VAL"
    _make_run_script(qres_mut / "inputfiles" / "runILF.sh", [201, 202], temps=["298"])
    _write_qfep_out(qres_mut / "FEP1" / "298" / "1" / "qfep.out")
    _write_qfep_out(qres_mut / "FEP2" / "298" / "1" / "qfep.out")
    _write_qfep_out(qres_mut / "FEP1" / "298" / "2" / "qfep.out")
    (qres_mut / "FEP2" / "298" / "2").mkdir(parents=True, exist_ok=True)

    # QABFE stage: 3 reps, rep 1 has .fhe, rep 2 has FAILED.log, rep 3 missing
    abfe_stage = tmp_path / "abfe" / "water" / "1.elec"
    _make_run_script(
        abfe_stage / "runILF.sh",
        [301, 302, 303],
        md_cmds=["md_01.inp > md_01.log", "md_02.inp > md_02.log", "md_03.inp > md_03.log"],
    )
    (abfe_stage / "FEP1" / "298.15" / "1").mkdir(parents=True, exist_ok=True)
    (abfe_stage / "FEP1" / "298.15" / "1" / "md_01.fhe").write_text("# fhe", encoding="utf-8")
    (abfe_stage / "FEP1" / "298.15" / "2").mkdir(parents=True, exist_ok=True)
    (abfe_stage / "FEP1" / "298.15" / "2" / "FAILED.log").write_text("boom", encoding="utf-8")
    (abfe_stage / "inputfiles").mkdir(parents=True, exist_ok=True)
    for idx, lam1 in enumerate((1.0, 0.5, 0.0), start=1):
        (abfe_stage / "inputfiles" / f"md_0{idx}.inp").write_text(
            f"[MD]\nsteps                     50000\n\n[files]\nrestart                   eq5.re\ntrajectory                md_0{idx}.dcd\nenergy                    md_0{idx}.en\nfinal                     md_0{idx}.re\n\n[lambdas]\n{lam1:.6f}    {1.0 - lam1:.6f}\n",
            encoding="utf-8",
        )
    (abfe_stage / "inputfiles" / "qfep.inp").write_text("3\n2 0\n3 0\n", encoding="utf-8")

    # Failed detection check
    d_lig = detect_failed_replicates("qligfep", qlig_edge)
    assert d_lig["failed_array"] == "2-4"
    d_res = detect_failed_replicates("qresfep", qres_mut)
    assert d_res["failed_array"] == "2"
    d_abfe = detect_failed_replicates("qabfe", abfe_stage)
    assert d_abfe["failed_array"] == "2-3"

    # Build resubmit_selected.sh for SLURM + local
    out_sh = tmp_path / "resubmit_selected.sh"
    res = build_resubmit_script(
        [
            ResubmitTarget("qligfep", qlig_edge, label="lig1_lig2"),
            ResubmitTarget("qresfep", qres_mut, label="ALA10VAL"),
            ResubmitTarget("qabfe", abfe_stage, label="water/1.elec"),
        ],
        strategy="failed",
        mode="slurm",
        output_path=out_sh,
    )
    assert out_sh.exists() and (out_sh.stat().st_mode & stat.S_IEXEC)
    assert "sbatch --array=2-4" in res["script_text"]
    assert "sbatch --array=2" in res["script_text"]
    assert "sbatch --array=2-3" in res["script_text"]

    local_res = build_resubmit_script(
        [{"workflow": "qligfep", "directory": qlig_edge}],
        strategy="failed",
        mode="local",
    )
    assert "for tid in 2 3 4;" in local_res["script_text"]

    # Strategy: extend_reps with fresh seeds
    ext = build_resubmit_script(
        [ResubmitTarget("qligfep", qlig_edge)],
        strategy="extend_reps",
        extra_replicates=2,
        rng_seed=99,
    )
    assert ext["plans"][0]["new_array"] == "5-6"
    assert len(ext["plans"][0]["new_seeds"]) == 2
    assert set(ext["plans"][0]["new_seeds"]).isdisjoint({101, 102, 103, 104})
    updated_run = (qlig_edge / "inputfiles" / "runILF.sh").read_text()
    assert "#SBATCH --array=1-6" in updated_run

    # Strategy: extend_md (steps, n_windows resampling, walltime)
    mod = build_resubmit_script(
        [ResubmitTarget("qabfe", abfe_stage)],
        strategy="extend_md",
        step_multiplier=2.0,
        n_windows=5,
        walltime="12:00:00",
    )
    assert (abfe_stage / "inputfiles" / "md_05.inp").exists()
    assert "steps                     100000" in (abfe_stage / "inputfiles" / "md_05.inp").read_text()
    assert "5 0" in (abfe_stage / "inputfiles" / "qfep.inp").read_text()
    assert "md_05.inp > md_05.log" in (abfe_stage / "runILF.sh").read_text()
    assert "#SBATCH --time=12:00:00" in (abfe_stage / "runILF.sh").read_text()


# ---------------------------------------------------------------------------
# 5. project.py manifest I/O and directory auto-discovery
# ---------------------------------------------------------------------------


def test_project_manifest_and_autodiscovery(tmp_path):
    # Partial QligFEP (only 1.water present, plus mapping JSON)
    qlig = tmp_path / "proj_qlig"
    (qlig / "1.water" / "FEP_a_b" / "FEP1" / "298" / "1").mkdir(parents=True)
    (qlig / "map.json").write_text(json.dumps({"edges": [{"from": "a", "to": "b"}]}), encoding="utf-8")
    d_lig = discover_project(qlig)
    assert d_lig["workflow"] == "qligfep"
    assert d_lig["partial"] is True
    assert d_lig["legs_present"] == ["1.water"]
    assert d_lig["missing_legs"] == ["2.protein"]
    assert len(d_lig["mapping_jsons"]) == 1

    # QresFEP
    qres = tmp_path / "proj_qres"
    for leg in ("protein", "tripeptide"):
        for stage in ("FEP1", "FEP2"):
            (qres / leg / "FEP_LEU39ALA" / stage / "298" / "1").mkdir(parents=True)
    d_res = load_or_discover_project(qres, save_manifest=True)
    assert d_res["workflow"] == "qresfep"
    assert d_res["partial"] is False
    assert d_res["mutations"][0]["mutation"] == "LEU39ALA"
    loaded_manifest = load_project_manifest(qres)
    assert loaded_manifest is not None and loaded_manifest["workflow"] == "qresfep"

    # QABFE single & batch parent dir
    batch = tmp_path / "abfe_batch"
    for lig in ("ligA", "ligB"):
        p = batch / lig
        (p / "water" / "1.elec").mkdir(parents=True)
        (p / "water" / "2.vdw").mkdir(parents=True)
        (p / "run_manifest.json").write_text(
            json.dumps({"mode": "hydration", "protocol": "eq"}), encoding="utf-8"
        )
    d_single = discover_project(batch / "ligA")
    assert d_single["workflow"] == "qabfe"
    assert d_single["mode"] == "hydration"
    assert d_single["partial"] is False

    d_batch = discover_project(batch)
    assert d_batch["workflow"] == "qabfe_batch"
    assert len(d_batch["targets"]) == 2

    # Missing directory and corrupt JSON never raise uncaught exceptions
    missing = discover_project(tmp_path / "nonexistent")
    assert missing["exists"] is False
    assert missing["workflow"] == "unknown"

    corrupt = tmp_path / "corrupt"
    corrupt.mkdir()
    (corrupt / "qfep_project.json").write_text("{not valid json", encoding="utf-8")
    save_project_manifest(corrupt, {"workflow": "qligfep", "custom": Path("/tmp/x")})
    assert load_project_manifest(corrupt)["custom"] == "/tmp/x"
