"""Unit tests for ``qalascan`` ``protPREP.log`` import and legacy retirement (Package 13 / F6)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from QligFEP.CLI import alascan_cli


REPO_ROOT = Path(__file__).resolve().parents[2]


def _write_test_pdb_and_protprep(tmp_path: Path) -> tuple[Path, Path]:
    pdb = tmp_path / "protein_complex.pdb"
    pdb.write_text(
        "ATOM      1  CA  LEU A   1       2.000   0.000   0.000  1.00  0.00           C\n"
        "ATOM      2  CA  CYS A   2       2.200   0.000   0.000  1.00  0.00           C\n"
        "ATOM      3  CA  ASP A   3       4.000   0.000   0.000  1.00  0.00           C\n"
        "ATOM      4  CA  GLY A   4       2.000   0.000   0.000  1.00  0.00           C\n"
        "ATOM      5  CA  PHE A   5      25.000   0.000   0.000  1.00  0.00           C\n"
        "HETATM    6  C1  LIG L   1       0.000   0.000   0.000  1.00  0.00           C\n",
        encoding="utf-8",
    )
    protprep_log = tmp_path / "protPREP.log"
    protprep_log.write_text(
        "--------------------------------------------------------------------------------\n"
        "protPREP summary\n"
        "mapping (Q_res -> PDB_res):\n"
        "1 101 A\n"
        "2 102 A\n"
        "3 103 A\n"
        "4 104 A\n"
        "5 105 A\n"
        "--------------------------------------------------------------------------------\n"
        "S-S bridges:\n"
        "2 18 CYS CYS\n"
        "--------------------------------------------------------------------------------\n",
        encoding="utf-8",
    )
    return pdb, protprep_log


def test_parse_protprep_log_extracts_mapping_and_disulfides(tmp_path: Path) -> None:
    _, log_path = _write_test_pdb_and_protprep(tmp_path)
    parsed = alascan_cli.parse_protprep_log(log_path)
    assert parsed["mapping"] == {1: 101, 2: 102, 3: 103, 4: 104, 5: 105}
    assert parsed["disulfides"] == {2, 18}
    assert parsed["ss_pairs"] == [(2, 18)]


def test_qalascan_protprep_log_maps_resnums_and_excludes_ss_pairs(tmp_path: Path) -> None:
    pdb, log_path = _write_test_pdb_and_protprep(tmp_path)
    mut_out = tmp_path / "mutations.txt"
    json_out = tmp_path / "scan.json"

    rc = alascan_cli.main(
        [
            "-i",
            str(pdb),
            "-mc",
            "A",
            "-d",
            "5.0",
            "--protprep-log",
            str(log_path),
            "-o",
            str(mut_out),
            "--json",
            str(json_out),
        ]
    )
    assert rc == 0

    muts = [
        line.strip()
        for line in mut_out.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.startswith("#")
    ]
    # LEU 1 -> 101, ASP 3 -> 103; CYS 2 excluded by S-S; GLY 4 excluded by skip list; PHE 5 > 5 A.
    assert muts == ["LEU101ALA", "ASP103ALA"]

    report = json.loads(json_out.read_text(encoding="utf-8"))
    assert report["protprep_log"] == str(log_path)
    assert [c["pdb_position"] for c in report["candidates"]] == [1, 3]
    assert any("CYS102:A(protPREP_S-S)" in entry for entry in report["skipped"])

    # Including disulfides keeps CYS102ALA as well.
    with_ss = alascan_cli.plan_alanine_scan(
        pdb,
        chain="A",
        cutoff=5.0,
        include_disulfides=True,
        protprep_log=log_path,
    )
    assert with_ss["mutations"] == ["LEU101ALA", "CYS102ALA", "ASP103ALA"]


def test_legacy_protprep_flag_and_scripts_retired() -> None:
    parser = alascan_cli.build_parser()
    option_strings = {opt for act in parser._actions for opt in act.option_strings}
    assert "--protprep-log" in option_strings
    assert "--legacy-protprep" not in option_strings
    assert not hasattr(alascan_cli, "run_legacy_protprep_alascan")

    assert not (REPO_ROOT / "src" / "QligFEP" / "scripts" / "alascan.py").exists()
    assert not (REPO_ROOT / "src" / "QligFEP" / "INPUTS" / "alaSCAN.py").exists()

    with pytest.raises(FileNotFoundError):
        alascan_cli.parse_protprep_log(REPO_ROOT / "nonexistent_protPREP.log")
