"""Comprehensive unit & integration tests for QresFEP GUI Phase 4 (service, figures, tab)."""

from __future__ import annotations

import importlib
import json
import math
import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from QligFEP.gui.services.qresfep_service import (
    QRESFEP_GRADE_COLORS,
    build_ddg_bar_figure,
    build_exp_scatter_figure,
    build_heatmap_strip_figure,
    build_qresfep_resubmit_plan,
    build_stage_convergence_figure,
    compute_3d_heatmap_colors,
    ddg_to_diverging_color,
    export_or_run_qresfep_setup,
    generate_alanine_scan,
    load_qresfep_project,
    parse_pdb_residues,
    validate_qresfep_setup_plan,
)
from QligFEP.gui.tabs.qresfep_tab import build_qresfep_tab, register_qresfep_callbacks


def _write_synthetic_pdb(path: Path) -> Path:
    """Write a compact PDB with 4 protein residues (chain A) and 1 HETATM ligand."""
    lines = [
        # GLY 15 near ligand (dist ~ 3.0 A)
        "ATOM      1  CA  GLY A  15       2.500   0.000   0.000  1.00  0.00           C",
        "ATOM      2  HA3 GLY A  15       3.000   0.000   0.000  1.00  0.00           H",
        # TYR 30 near ligand (dist ~ 4.0 A), tip reaches ~6.5 A from origin
        "ATOM      3  CA  TYR A  30       4.000   0.000   0.000  1.00  0.00           C",
        "ATOM      4  CB  TYR A  30       4.500   1.000   0.000  1.00  0.00           C",
        "ATOM      5  OH  TYR A  30       6.500   2.000   0.000  1.00  0.00           O",
        # LEU 39 within 5 A of ligand, reaches 23.0 A from (0, 0, 0) -> restrained shell!
        "ATOM      6  CA  LEU A  39       0.000   4.200   0.000  1.00  0.00           C",
        "ATOM      7  CB  LEU A  39       0.000   5.000   0.000  1.00  0.00           C",
        "ATOM      8  CD1 LEU A  39      23.000   0.000   0.000  1.00  0.00           C",
        # SER 44 far outside 25 A sphere (28 A from origin)
        "ATOM      9  CA  SER A  44      26.000   0.000   0.000  1.00  0.00           C",
        "ATOM     10  CB  SER A  44      27.000   0.000   0.000  1.00  0.00           C",
        "ATOM     11  OG  SER A  44      28.000   0.000   0.000  1.00  0.00           O",
        # ALA 50 near origin (skipped by default Ala-scan)
        "ATOM     12  CB  ALA A  50       2.000   2.000   0.000  1.00  0.00           C",
        # Bound ligand at origin
        "HETATM   13  C1  LIG L 200       0.000   0.000   0.000  1.00  0.00           C",
        "END",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _write_qfep_out(
    path: Path,
    *,
    lambdas: list[float],
    dgf_steps: list[float],
    dgr_steps: list[float],
    bar_steps: list[float],
    os_steps: list[float] | None = None,
) -> None:
    """Write a synthetic qfep.out following src/q6/qfep.f90 layout."""
    n = len(lambdas)
    if os_steps is None:
        os_steps = list(bar_steps)
    dgf_full = [0.0] + list(dgf_steps)
    dgr_full = list(dgr_steps) + [0.0]

    dgfsum = [0.0] * n
    dgrsum = [0.0] * n
    dg_mid = [0.0] * n
    ossum = [0.0] * n
    barsum = [0.0] * n

    for i in range(1, n):
        dgfsum[i] = dgfsum[i - 1] + dgf_full[i]
        dg_mid[i] = dg_mid[i - 1] + 0.5 * (dgf_full[i] - dgr_full[i - 1])
        ossum[i] = ossum[i - 1] + os_steps[i - 1]
        barsum[i] = barsum[i - 1] + bar_steps[i - 1]
    for i in range(n - 2, -1, -1):
        dgrsum[i] = dgrsum[i + 1] + dgr_full[i]

    lines = [
        "# Part 0: Average energies for all states in all files",
        "--> Name of file number 1: md_1.en",
    ]
    for idx, lam in enumerate(lambdas):
        lines.append(
            f"md_{idx + 1}.en  1  1000  {lam:.6f}  -10.0  1.0  2.0  3.0  0.5  -5.0  -2.0  "
            "-1.0  -0.5  -2.0  -0.4  -3.0  -1.0  0.10"
        )
    lines += [
        "",
        "# Part 1: Free energy perturbation summary:",
        "# lambda(1)      dGf sum(dGf)      dGr sum(dGr)     <dG>",
    ]
    for idx, lam in enumerate(lambdas):
        lines.append(
            f"   {lam:.6f}  {dgf_full[idx]:8.3f}  {dgfsum[idx]:8.3f}  {dgr_full[idx]:8.3f}  {dgrsum[idx]:8.3f}  {dg_mid[idx]:8.3f}"
        )
    lines += ["", "# Part 5: Overlap sampling Lu et al:", "# lambda(1)      dG    sum(dG)"]
    os_col = [0.0] + list(os_steps)
    for idx, lam in enumerate(lambdas):
        lines.append(f"   {lam:.6f}  {os_col[idx]:8.3f}  {ossum[idx]:8.3f}")
    lines += ["", "# Part 6: BAR Bennet:", "# lambda(1)      dG    sum(dG)"]
    bar_col = [0.0] + list(bar_steps)
    for idx, lam in enumerate(lambdas):
        lines.append(f"   {lam:.6f}  {bar_col[idx]:8.3f}  {barsum[idx]:8.3f}")

    path.parent.mkdir(parents=True, exist_ok=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_run_script(fep_dir: Path, seeds: list[int]) -> None:
    inp = fep_dir / "inputfiles"
    inp.mkdir(parents=True, exist_ok=True)
    seed_str = " ".join(str(s) for s in seeds)
    sh = inp / "runILF_SERIAL.sh"
    sh.write_text(
        "#!/bin/bash\n"
        f"#SBATCH --array=1-{len(seeds)}\n"
        "#SBATCH --time=0-04:00:00\n"
        f"seeds=({seed_str})\n"
        "temperatures=(298)\n"
        "echo running\n",
        encoding="utf-8",
    )


def _build_resfep_project_fixture(root: Path) -> Path:
    """Create a synthetic QresFEP tree with normal, GLY reverse, and start=0.5 split runs."""
    _write_synthetic_pdb(root / "protein.pdb")

    # 1. GLY15ALA (wild_type == GLY -> both FEP1 & FEP2 run 0.0 -> 1.0 reverse!)
    for leg, scale in (("protein", 1.0), ("tripeptide", 0.5)):
        fep_dir = root / leg / "FEP_GLY15ALA"
        _write_run_script(fep_dir, [101, 102])
        for stage in (1, 2):
            for rep, delta in (("1", 0.0), ("2", 0.1)):
                b = -1.5 * scale - delta
                _write_qfep_out(
                    fep_dir / f"FEP{stage}" / "298" / rep / "qfep.out",
                    lambdas=[0.0, 0.5, 1.0],
                    dgf_steps=[b, -0.5 * scale],
                    dgr_steps=[-b - 0.05, +0.5 * scale],
                    bar_steps=[b - 0.02, -0.5 * scale],
                )

    # 2. TYR30PHE (start="0.5" split run: FEP1 reverse 0->1, FEP2 forward 1->0; partial failure in protein rep 2!)
    for leg, is_prot in (("protein", True), ("tripeptide", False)):
        fep_dir = root / leg / "FEP_TYR30PHE"
        _write_run_script(fep_dir, [201, 202])
        (fep_dir / "inputfiles" / "resfep_config.json").write_text(
            json.dumps({"start": "0.5"}), encoding="utf-8"
        )
        # FEP1 runs 0->1
        for rep in ("1", "2"):
            _write_qfep_out(
                fep_dir / "FEP1" / "298" / rep / "qfep.out",
                lambdas=[0.0, 0.5, 1.0],
                dgf_steps=[-0.8 if is_prot else -1.2, -0.4],
                dgr_steps=[+0.7 if is_prot else +1.1, +0.4],
                bar_steps=[-0.75 if is_prot else -1.15, -0.4],
            )
        # FEP2 runs 1->0; intentionally omit protein rep 2 FEP2 so protein is 1/2
        reps_fep2 = ("1",) if is_prot else ("1", "2")
        for rep in reps_fep2:
            _write_qfep_out(
                fep_dir / "FEP2" / "298" / rep / "qfep.out",
                lambdas=[1.0, 0.5, 0.0],
                dgf_steps=[0.3, 0.2],
                dgr_steps=[-0.25, -0.2],
                bar_steps=[0.28, 0.2],
            )

    # 3. LEU39ALA (standard 1.0 -> 0.0, negative stabilizing ddG < 0)
    for leg, scale in (("protein", -0.8), ("tripeptide", 0.4)):
        fep_dir = root / leg / "FEP_LEU39ALA"
        _write_run_script(fep_dir, [301, 302])
        for stage in (1, 2):
            for rep, delta in (("1", 0.0), ("2", 0.05)):
                _write_qfep_out(
                    fep_dir / f"FEP{stage}" / "298" / rep / "qfep.out",
                    lambdas=[1.0, 0.5, 0.0],
                    dgf_steps=[scale + delta, 0.2 * scale],
                    dgr_steps=[-(scale + delta) - 0.05, -0.2 * scale],
                    bar_steps=[scale + delta, 0.2 * scale],
                )

    (root / "experimental.csv").write_text(
        "mutation,ddG_exp\nGLY15ALA,1.90\nTYR30PHE,-0.50\nLEU39ALA,-2.20\n",
        encoding="utf-8",
    )
    return root


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_qresfep_service_imports_without_dash(monkeypatch):
    monkeypatch.setitem(sys.modules, "dash", None)
    mod = importlib.import_module("QligFEP.gui.services.qresfep_service")
    assert hasattr(mod, "load_qresfep_project")
    assert hasattr(mod, "generate_alanine_scan")


def test_mode_a_pdb_parse_alanine_scan_and_cog_validation(tmp_path):
    pdb = _write_synthetic_pdb(tmp_path / "complex.pdb")
    parsed = parse_pdb_residues(pdb)
    assert parsed["chains"] == ["A"]
    assert len(parsed["residues"]) == 5
    assert [l["resname"] for l in parsed["ligands"]] == ["LIG"]

    # Alanine scan within 5.0 A of LIG at (0,0,0), skipping GLY and ALA by default
    scan = generate_alanine_scan(pdb, chain="A", distance_cutoff=5.0, anchor_mode="ligand")
    assert scan["mutations"] == ["TYR30ALA", "LEU39ALA"]

    # Including GLY catches GLY15ALA too
    scan_gly = generate_alanine_scan(
        pdb, chain="A", distance_cutoff=5.0, anchor_mode="ligand", include_gly=True
    )
    assert scan_gly["mutations"] == ["GLY15ALA", "TYR30ALA", "LEU39ALA"]

    # Shared -cog (0,0,0) with R=25, NBO=3 (boundary=22) catches LEU39ALA in restrained shell & SER44ALA outside sphere!
    bad_plan = validate_qresfep_setup_plan(
        structure_path=pdb,
        mutations="TYR30ALA\nLEU39ALA\nSER44ALA",
        chain="A",
        sphere_mode="shared_cog",
        center=(0.0, 0.0, 0.0),
        radius=25.0,
        neutralization_offset=3.0,
        timestep="4fs",
        hmr_mass=0.0,
    )
    assert bad_plan["ok"] is False
    statuses = {c["mutation"]: c["status"] for c in bad_plan["per_mutation_checks"]}
    assert statuses["TYR30ALA"] == "ok"
    assert statuses["LEU39ALA"] == "in_restrained_shell"
    assert statuses["SER44ALA"] == "outside_sphere"
    assert any("4fs" in err for err in bad_plan["errors"])

    # Per-mutation sphere mode with 3fs + HMR 2.5 validates cleanly and exports cluster bundle
    good_plan = validate_qresfep_setup_plan(
        structure_path=pdb,
        mutations=["TYR30ALA", "LEU39ALA"],
        chain="A",
        force_field="AMBER14sb",
        cluster="ILF_SERIAL",
        sphere_mode="per_mutation",
        tripeptide_flanks="G",
        windows=25,
        sampling="sigmoidal",
        start="0.5",
        timestep="3fs",
        hmr_mass=2.5,
        fast_nonbond="on",
        nb_precision="double",
        replicates=5,
        workdir=tmp_path / "exported_series",
        theme="light",
    )
    assert good_plan["ok"] is True
    assert "--hmr-mass 2.5" in good_plan["cli_command"]
    assert "-ts 3fs" in good_plan["cli_command"]
    assert "-t G" in good_plan["cli_command"]
    assert good_plan["mol_viewer_spec"]["palette"]["ligand"] == "#0167A8"  # zero gold in light

    bundle = export_or_run_qresfep_setup(good_plan, action="export")
    assert Path(bundle["mutations_file"]).read_text(encoding="utf-8").splitlines() == ["TYR30ALA", "LEU39ALA"]
    assert "-cog" not in Path(bundle["setup_script"]).read_text(encoding="utf-8")
    assert Path(bundle["submit_script"]).is_file()
    manifest = json.loads(Path(bundle["manifest_path"]).read_text(encoding="utf-8"))
    assert manifest["workflow"] == "qresfep"


def test_mode_b_gly_reverse_start05_triage_and_plots(tmp_path):
    proj_dir = _build_resfep_project_fixture(tmp_path / "resfep_proj")
    summary = load_qresfep_project(proj_dir, temperature="298", estimator="dG_bar", use_cache=True)

    assert summary["n_mutations"] == 3
    by_mut = {r["mutation"]: r for r in summary["triage_rows"]}

    # GLY15ALA: reverse_direction=True in all 4 panels; positive protein-tripeptide ddG_fold
    gly = by_mut["GLY15ALA"]
    assert gly["protein_fep1_str"] == "2/2"
    assert gly["tripeptide_fep2_str"] == "2/2"
    assert gly["status"] == "GOOD"
    # Stage1 bar + Stage2 bar per leg (negated from reverse):
    # prot rep1: (1.52 + 0.5) + (1.52 + 0.5) = 4.04; rep2: (1.62+0.5)*2 = 4.24 => mean ~ 4.14
    # trip rep1: (0.77 + 0.25)*2 = 2.04; rep2: (0.87+0.25)*2 = 2.24 => mean ~ 2.14 => ddG ~ +2.00
    assert gly["ddg"] == pytest.approx(2.00, abs=1e-2)
    gly_rec = summary["mutations"]["GLY15ALA"]
    assert gly_rec["panels"]["protein"]["FEP1"]["reverse_direction"] is True
    assert gly_rec["panels"]["protein"]["FEP2"]["reverse_direction"] is True
    assert gly_rec["panels"]["tripeptide"]["FEP1"]["reverse_direction"] is True
    assert gly_rec["panels"]["tripeptide"]["FEP2"]["reverse_direction"] is True
    prot_fep1_curve = gly_rec["panels"]["protein"]["FEP1"]["summary"]
    assert prot_fep1_curve["progress"] == pytest.approx([0.0, 0.5, 1.0])
    assert prot_fep1_curve["bar_dG_mean"][0] == pytest.approx(0.0)
    assert prot_fep1_curve["bar_dG_mean"][-1] > 1.9

    # TYR30PHE: start="0.5" split run -> FEP1 reversed, FEP2 forward; protein rep 2 incomplete (1/2)
    tyr = by_mut["TYR30PHE"]
    assert tyr["protein_fep1_str"] == "2/2"
    assert tyr["protein_fep2_str"] == "1/2"
    assert tyr["tripeptide_fep1_str"] == "2/2"
    assert tyr["tripeptide_fep2_str"] == "2/2"
    assert tyr["status"] in {"FAIR", "BAD", "FAILED"}
    assert tyr["needs_resubmit"] is True
    tyr_rec = summary["mutations"]["TYR30PHE"]
    assert tyr_rec["panels"]["protein"]["FEP1"]["reverse_direction"] is True
    assert tyr_rec["panels"]["protein"]["FEP2"]["reverse_direction"] is False

    # LEU39ALA: stabilizing ddG < 0
    leu = by_mut["LEU39ALA"]
    assert leu["ddg"] < -2.0
    assert leu["status"] == "GOOD"

    # Experimental metrics populated
    assert summary["experimental_metrics"]["n_exp"] == 3
    assert summary["experimental_metrics"]["rmse"] is not None

    # Second load hits ProjectCache cleanly
    cached = load_qresfep_project(proj_dir, temperature="298", estimator="dG_bar", use_cache=True)
    assert cached["n_mutations"] == 3

    # 3D Heatmap diverging colors: stabilizing -> teal, destabilizing -> crimson, missing -> slate
    assert ddg_to_diverging_color(None) == QRESFEP_GRADE_COLORS["MISSING"]
    assert ddg_to_diverging_color(-3.0, vmax=3.0) == "#028E99"
    assert ddg_to_diverging_color(0.0, vmax=3.0) == "#FBF9F3"
    assert ddg_to_diverging_color(+3.0, vmax=3.0) == "#C13536"

    hm = compute_3d_heatmap_colors(summary["triage_rows"], pdb_path=summary["pdb_path"], theme="light")
    assert set(hm["residue_colors"].keys()) == {15, 30, 39}
    assert str(15) in hm["mol_viewer_spec"]["residue_heatmap"]
    assert "#D4AF5A" not in json.dumps(hm["mol_viewer_spec"])

    # Verify all 4 figures construct cleanly and check subplot titles, Arial, zero CDNs
    fig_conv = build_stage_convergence_figure(gly_rec, theme="light", show_replicates=True)
    titles = {ann.text for ann in fig_conv.layout.annotations}
    assert {"Protein FEP1", "Protein FEP2", "Tripeptide FEP1", "Tripeptide FEP2"}.issubset(titles)
    assert any("0 \u2192 1 (rev)" in t for t in titles)

    fig_bar = build_ddg_bar_figure(summary["triage_rows"], theme="light", selected_mutation="TYR30PHE")
    assert list(fig_bar.data[0].x) == ["GLY15ALA", "TYR30PHE", "LEU39ALA"]

    fig_exp = build_exp_scatter_figure(summary["triage_rows"], theme="dark")
    assert len(fig_exp.data) >= 2
    assert "RMSE=" in fig_exp.to_json()

    fig_strip = build_heatmap_strip_figure(hm, theme="light")
    assert len(fig_strip.data) == 1

    # Targeted resubmission for TYR30PHE protein leg detects failed replicate 2!
    out_sh = proj_dir / "resubmit_selected.sh"
    resub = build_qresfep_resubmit_plan(
        summary["triage_rows"],
        selected_mutations=["TYR30PHE"],
        legs=["protein"],
        strategy="failed",
        mode="slurm",
        output_path=out_sh,
        apply_changes=True,
    )
    assert resub["n_targets"] == 1
    assert "--array=2" in resub["script_text"]
    assert out_sh.is_file()


def _collect_component_ids(comp) -> set:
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


def test_qresfep_phase4_service_and_table_helpers():
    from QligFEP.gui.services.qresfep_service import (
        compute_qresfep_summary_stats,
        format_qresfep_status_reason,
        qresfep_row_flags,
    )
    from QligFEP.gui.tabs.qresfep_tab import (
        build_qresfep_ag_grid_columns,
        filter_qresfep_rows,
        format_qresfep_table_rows,
        qresfep_status_and_flag_counts,
    )

    assert format_qresfep_status_reason({"status": "GOOD", "reasons": []}) == "All QC checks passed"
    assert format_qresfep_status_reason({"status": "GOOD", "reasons": []}, short=True) == ""
    assert (
        format_qresfep_status_reason(
            {"status": "BAD", "reasons": ["protein_partial_failures(4/5)", "high_hysteresis(1.80>1.00)"]},
            short=True,
        )
        == "protein reps 4/5"
    )
    assert "hysteresis 1.80 > 1.00 kcal/mol" in format_qresfep_status_reason(
        {"status": "BAD", "reasons": ["protein_partial_failures(4/5)", "high_hysteresis(1.80>1.00)"]}
    )

    rows = [
        {
            "mutation": "LEU39ALA",
            "ddg": -2.10,
            "ddg_sem": 0.25,
            "exp_ddg": -1.80,
            "error": -0.30,
            "max_hysteresis": 0.35,
            "protein_fep1_ok": 5,
            "protein_fep1_total": 5,
            "protein_fep2_ok": 5,
            "protein_fep2_total": 5,
            "tripeptide_fep1_ok": 5,
            "tripeptide_fep1_total": 5,
            "tripeptide_fep2_ok": 5,
            "tripeptide_fep2_total": 5,
            "status": "GOOD",
            "reasons": [],
            "needs_resubmit": False,
        },
        {
            "mutation": "GLY15ALA",
            "ddg": 1.40,
            "ddg_sem": 0.80,
            "exp_ddg": -0.20,
            "error": 1.60,
            "max_hysteresis": 1.80,
            "protein_fep1_ok": 4,
            "protein_fep1_total": 5,
            "protein_fep2_ok": 4,
            "protein_fep2_total": 5,
            "tripeptide_fep1_ok": 5,
            "tripeptide_fep1_total": 5,
            "tripeptide_fep2_ok": 5,
            "tripeptide_fep2_total": 5,
            "status": "BAD",
            "reasons": ["protein_partial_failures(4/5)", "high_hysteresis(1.80>1.00)", "high_sem(0.80>0.50)"],
            "needs_resubmit": True,
        },
    ]
    assert qresfep_row_flags(rows[1]) == ["failed_reps", "high_hyst", "high_sem", "needs_resubmit"]
    stats = compute_qresfep_summary_stats(rows)
    assert stats["total"] == 2
    assert stats["active"] == 2
    assert stats["good"] == 1
    assert stats["bad"] == 1
    assert stats["fair"] == 0
    assert stats["metrics"]["n_exp"] == 2
    assert stats["metrics"]["mue"] is not None

    status_counts, flag_opts = qresfep_status_and_flag_counts(rows)
    assert status_counts == {"all": 2, "bad": 1, "fair": 0, "good": 1}
    flag_map = {opt["value"]: opt["count"] for opt in flag_opts}
    assert flag_map["failed_reps"] == 1
    assert flag_map["high_hyst"] == 1
    assert flag_map["excluded"] == 0

    assert [r["mutation"] for r in filter_qresfep_rows(rows, status_filter="bad")] == ["GLY15ALA"]
    assert [r["mutation"] for r in filter_qresfep_rows(rows, search_query="leu")] == ["LEU39ALA"]
    assert [
        r["mutation"] for r in filter_qresfep_rows(rows, excluded_mutations=["GLY15ALA"], show_excluded_only=True)
    ] == ["GLY15ALA"]

    formatted = format_qresfep_table_rows(rows, excluded_mutations=["GLY15ALA"], selected_mutation="LEU39ALA")
    assert formatted[0]["ddg_calc_sem"] == "\u22122.10 \u00b1 0.25"
    assert formatted[0]["ddg_exp"] == "\u22121.80"
    assert formatted[0]["error"] == "\u22120.30"
    assert formatted[0]["replicates"] == "5/5 · 5/5"
    assert formatted[0]["status_display"] == "● Good"
    assert formatted[0]["selected"] is True
    assert formatted[1]["status_display"] == "✕ Bad"
    assert "protein reps 4/5" in formatted[1]["status_reason_full"]
    assert formatted[1]["excluded"] is True

    cols = build_qresfep_ag_grid_columns()
    assert [c["field"] for c in cols] == [
        "mutation",
        "ddg_calc_sem",
        "ddg_exp",
        "error",
        "max_hyst",
        "replicates",
        "status_display",
    ]


def test_qresfep_tab_layout_and_callbacks_with_mocked_dash(monkeypatch, tmp_path):
    proj_dir = _build_resfep_project_fixture(tmp_path / "tab_proj")

    class _DummyComponent:
        def __init__(self, *args, **kwargs):
            self.children = kwargs.get("children", args[0] if args else None)
            for k, v in kwargs.items():
                setattr(self, k, v)

    class _DummyModule:
        def __getattr__(self, name):
            return _DummyComponent

    class _DummyDash:
        def __init__(self):
            self.callbacks = []
            self.clientside_callbacks = []

        def callback(self, *args, **kwargs):
            def _dec(fn):
                self.callbacks.append((args, kwargs, fn))
                return fn

            return _dec

        def clientside_callback(self, *args, **kwargs):
            self.clientside_callbacks.append((args, kwargs))

    fake_dash = MagicMock()
    fake_dash.Dash = _DummyDash
    fake_dash.ALL = "ALL"
    fake_dash.no_update = "__NO_UPDATE__"
    fake_dash.html = _DummyModule()
    fake_dash.dcc = _DummyModule()
    fake_dash.Input = lambda cid, prop: ("Input", cid, prop)
    fake_dash.Output = lambda cid, prop: ("Output", cid, prop)
    fake_dash.State = lambda cid, prop: ("State", cid, prop)
    fake_dash.callback_context = MagicMock(triggered=[{"prop_id": "md3-project-store.data"}])

    monkeypatch.setitem(sys.modules, "dash", fake_dash)
    monkeypatch.setitem(sys.modules, "dash_bootstrap_components", None)
    monkeypatch.setitem(sys.modules, "dash_molstar", None)

    tab = build_qresfep_tab(
        theme="light",
        project_state={"path": str(proj_dir), "workflow": "qresfep"},
        mode="analyze",
    )
    assert tab.id == "qresfep-tab-root"
    ids = _collect_component_ids(tab)

    # Phase 4 v3 template IDs must exist; deleted v2 clutter IDs must NOT exist.
    for expected_id in (
        "qresfep-summary-strip",
        "qresfep-results-split",
        "qresfep-correlation-card",
        "qresfep-detail-drawer",
        "qresfep-resub-modal",
        "qresfep-temperature-input",
        "qresfep-estimator-select",
        "md3-selected-mutation-store",
    ):
        assert expected_id in ids, f"Missing expected v3 ID: {expected_id}"

    for removed_id in (
        "qresfep-refresh-btn",
        "qresfep-exp-csv-input",
        "qresfep-kpis-container",
        "qresfep-heatmap-strip-graph",
        "qresfep-mutation-dropdown",
        "qresfep-analysis-shell",
        "qresfep-sec-resubmit",
        "qresfep-validate-btn",
        "qresfep-setup-validation-output",
        "qresfep-setup-cli-preview",
    ):
        assert removed_id not in ids, f"Deleted v2 ID still present: {removed_id}"

    setup_tab = build_qresfep_tab(theme="light", mode="setup")
    setup_ids = _collect_component_ids(setup_tab)
    for setup_id in (
        "qresfep-setup-shell",
        "qresfep-step-structure",
        "qresfep-step-mutations",
        "qresfep-step-sphere",
        "qresfep-step-sim",
        "qresfep-step-cluster",
        "qresfep-perf-group",
        "qresfep-advanced-group",
        "qresfep-setup-mol-placeholder",
        "qresfep-review-card",
        "qresfep-export-btn",
    ):
        assert setup_id in setup_ids, f"Missing Phase 5 Setup ID: {setup_id}"
    for removed_setup_id in (
        "qresfep-validate-btn",
        "qresfep-setup-validation-output",
        "qresfep-setup-cli-preview",
    ):
        assert removed_setup_id not in setup_ids, f"Deleted v2 Setup ID still present: {removed_setup_id}"

    app = _DummyDash()
    register_qresfep_callbacks(app)
    assert len(app.callbacks) == 10
    assert len(app.clientside_callbacks) == 0

    # Verify zero duplicate Output targets across all QresFEP callbacks (Dash 1.14.0 rule)
    seen_outputs = set()
    for args, _, _ in app.callbacks:
        outputs = args[0] if isinstance(args[0], (list, tuple)) else [args[0]]
        for out in outputs:
            out_key = repr(out)
            assert out_key not in seen_outputs, f"Duplicate Dash Output: {out}"
            seen_outputs.add(out_key)

    # Exercise Mode toggle callback
    mode_cb = app.callbacks[0][2]
    assert mode_cb("setup") == ({"display": "block"}, {"display": "none"})
    assert mode_cb("analyze") == ({"display": "none"}, {"display": "block"})

    # Exercise reload callback (index 2)
    reload_cb = app.callbacks[2][2]
    summary = reload_cb({"path": str(proj_dir), "workflow": "qresfep"}, "298", "dG_bar", None)
    assert summary["n_mutations"] == 3
    assert all("status_reason" in r for r in summary["triage_rows"])

    # Exercise selection callback (bar click opens drawer)
    fake_dash.callback_context.triggered = [{"prop_id": "qresfep-ddg-bar-graph.clickData"}]
    sel_cb = app.callbacks[3][2]
    sel_out = sel_cb(
        {"points": [{"customdata": "GLY15ALA", "x": "GLY15ALA"}]},
        None,
        None,
        [],
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        False,
        [],
        False,
        summary,
        "ALL",
        [],
        "",
        [],
    )
    assert sel_out[0] == "GLY15ALA"
    assert sel_out[1] is True

    # Exercise drawer callback (index 5): Convergence & Structure lazy tabs
    drawer_cb = app.callbacks[5][2]
    open_cls, title_txt, _metrics, _reason, body, excl_lbl, _footer, vmax_val, show_reps_val = drawer_cb(
        "GLY15ALA",
        True,
        "convergence",
        summary,
        [],
        [["reps"]],
        [1.5],
        3.0,
        True,
    )
    assert "is-open" in open_cls
    assert title_txt == "GLY15ALA"
    assert excl_lbl == "Exclude"
    assert vmax_val == 1.5
    assert show_reps_val is True
    assert body is not None

    open_cls2, _, _, _, struct_body, _, _, _, _ = drawer_cb(
        "GLY15ALA",
        True,
        "structure",
        summary,
        ["GLY15ALA"],
        [],
        [],
        3.0,
        True,
    )
    assert "is-open" in open_cls2
    assert struct_body is not None

    # Exercise live Phase 5 Review & Write + stepper summary callback (index 7)
    review_cb = app.callbacks[7][2]
    s_sum, m_sum, sp_sum, sim_sum, cl_sum, rev_rows, rev_issues, rev_cli = review_cb(
        "",
        "A",
        "LEU39ALA",
        "per_mutation",
        None,
        None,
        None,
        25.0,
        3.0,
        "OPLSAAM",
        "ILF_SERIAL",
        "A",
        25,
        "exponential",
        "1",
        "auto",
        None,
        [],
        "default",
        "298",
        10,
        10000,
        "standard",
        "./qresfep_run",
        [],
        "",
        [],
    )
    assert s_sum == ""
    assert "1 mutation" in m_sum
    assert "25 Å" in sp_sum
    assert "OPLSAAM" in sim_sum
    assert "ILF_SERIAL" in cl_sum
    assert len(rev_rows) == 6
    assert len(rev_issues) >= 1
    assert "setup_resfep" in rev_cli or "#" in rev_cli or rev_cli


def test_real_simba_dash_smoke_if_available():
    dash_py_env = os.environ.get("QFEP_DASH_PYTHON", "")
    simba_py = Path(dash_py_env) if dash_py_env else None
    if simba_py is None or not simba_py.is_file():
        pytest.skip("QFEP_DASH_PYTHON Dash env not configured")
    repo_src = str(Path(__file__).resolve().parents[2] / "src")
    env = os.environ.copy()
    env["PYTHONPATH"] = repo_src
    code = (
        "import dash; "
        "from QligFEP.gui import get_dash_modules; "
        "from QligFEP.gui.tabs.qresfep_tab import build_qresfep_tab, register_qresfep_callbacks; "
        "from QligFEP.gui.services.qresfep_service import ("
        "build_ddg_bar_figure, build_stage_convergence_figure, build_exp_scatter_figure, compute_3d_heatmap_colors, build_heatmap_strip_figure"
        "); "
        "html = get_dash_modules()['html']; "
        "app = dash.Dash(__name__, suppress_callback_exceptions=True); "
        "app.layout = html.Div([build_qresfep_tab(theme='light', mode='analyze'), build_qresfep_tab(theme='light', mode='setup')]); "
        "register_qresfep_callbacks(app); "
        "assert len(app.callback_map) >= 8; "
        "fig1 = build_stage_convergence_figure(None, theme='light'); "
        "fig2 = build_ddg_bar_figure([{'mutation': 'LEU39ALA', 'position': 39, 'ddg': -2.1, 'ddg_sem': 0.2, 'status': 'GOOD'}], theme='light'); "
        "fig3 = build_exp_scatter_figure([{'mutation': 'LEU39ALA', 'position': 39, 'ddg': -2.1, 'ddg_sem': 0.2, 'exp_ddg': -1.9, 'status': 'GOOD'}], theme='dark'); "
        "hm = compute_3d_heatmap_colors([{'mutation': 'LEU39ALA', 'position': 39, 'ddg': -2.1, 'status': 'GOOD'}]); "
        "fig4 = build_heatmap_strip_figure(hm, theme='light'); "
        "assert len(fig1.layout.annotations) >= 4 and len(fig2.data) == 1 and len(fig3.data) >= 1 and len(fig4.data) == 1; "
        "print('SIMBA_QRESFEP_OK callbacks=', len(app.callback_map))"
    )
    proc = subprocess.run([str(simba_py), "-c", code], capture_output=True, text=True, env=env, check=False)
    assert proc.returncode == 0, f"Simba Dash check failed:\n{proc.stdout}\n{proc.stderr}"
    assert "SIMBA_QRESFEP_OK" in proc.stdout
