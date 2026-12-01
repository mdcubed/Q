"""Unit tests for WP-09a: --water-radius per-leg flag and ligand-shell clearance guard."""

from __future__ import annotations

import json
import types
from pathlib import Path

import numpy as np
import pytest

from QligFEP.CLI import qligfep_cli, setupFEP
from QligFEP.CLI.parser_base import parse_arguments
from QligFEP.pipeline import qligfep_setup
from QligFEP.qligfep import (
    QligFEP,
    extract_ligand_heavy_coords,
    validate_ligand_shell_clearance,
    validate_per_leg_radii,
)


def _write_minimal_pdb(path: Path, resname: str, heavy_coords, h_coords=()) -> None:
    lines = []
    idx = 1
    for i, (x, y, z) in enumerate(heavy_coords, start=1):
        lines.append(
            f"ATOM  {idx:5d}  C{i:<2d} {resname:<3s} L   1    {x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00           C\n"
        )
        idx += 1
    for i, (x, y, z) in enumerate(h_coords, start=1):
        lines.append(
            f"ATOM  {idx:5d}  H{i:<2d} {resname:<3s} L   1    {x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00           H\n"
        )
        idx += 1
    lines.append("END\n")
    path.write_text("".join(lines))


def _write_fake_ligand_pair(tmp_path: Path, q1: float, q2: float) -> None:
    """Write minimal lig1/lig2 .lib/.prm/.map files so QligFEP.read_files() succeeds."""
    n1, n2 = 2, 2
    for name, q in (("lig1", q1), ("lig2", q2)):
        (tmp_path / f"{name}.lib").write_text(
            "{LIG}\n[atoms]\n"
            f"  1  C1  C1  {q / 2.0:.4f}\n"
            f"  2  C2  C2  {q / 2.0:.4f}\n"
            "[bonds]\n  C1  C2\n"
        )
        (tmp_path / f"{name}.prm").write_text(
            "[atom_types]\n"
            "C1 1.908 1.908 0.1094 0.1094 0.1094 12.01 0.0\n"
            "C2 1.908 1.908 0.1094 0.1094 0.1094 12.01 0.0\n"
        )
    _write_minimal_pdb(tmp_path / "lig1.pdb", "LIG", [(0.0, 0.0, 0.0), (1.5, 0.0, 0.0)])
    _write_minimal_pdb(tmp_path / "lig2.pdb", "LIG", [(0.0, 0.0, 0.0), (1.5, 0.0, 0.0)])
    (tmp_path / "lig1_lig2.map").write_text(
        "[atoms]\n"
        "C1 C1\n"
        "C2 C2\n"
    )
    (tmp_path / "protein.pdb").write_text(
        "ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00  0.00           C\nEND\n"
    )
    (tmp_path / "water.pdb").write_text("TITLE 0.000 0.000 0.000\nEND\n")


def test_cli_parsers_accept_water_radius():
    args_setup = parse_arguments(
        "setupFEP",
        ["-FF", "AMBER14sb", "-c", "LOCAL", "-r", "25", "--water-radius", "20"],
    )
    assert args_setup.sphereradius == "25"
    assert args_setup.water_radius == "20"

    args_qlig = parse_arguments(
        "QligFEP",
        ["-l1", "a", "-l2", "b", "-FF", "AMBER14sb", "-s", "water", "-c", "LOCAL", "-r", "25", "--water-radius", "20"],
    )
    assert args_qlig.sphereradius == "25"
    assert args_qlig.water_radius == "20"

    args_pipe = qligfep_setup.parser().parse_args(
        ["--system", "sys.pdb", "--out", "out", "-c", "LOCAL", "--radius", "25", "--water-radius", "20"]
    )
    assert args_pipe.radius == 25.0
    assert args_pipe.water_radius == 20.0


def test_qligfep_water_radius_applies_only_to_water_leg(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _write_minimal_pdb(tmp_path / "protein.pdb", "ALA", [(0.0, 0.0, 0.0)])
    (tmp_path / "water.pdb").write_text("TITLE 0.000 0.000 0.000\nEND\n")

    run_water = QligFEP(
        "lig1", "lig2", "AMBER14sb", "water", cluster="LOCAL", sphereradius="25", water_radius="20"
    )
    assert run_water.sphereradius == "20"
    assert run_water.protein_radius == "25"
    assert run_water.water_radius == "20"

    run_prot = QligFEP(
        "lig1", "lig2", "AMBER14sb", "protein", cluster="LOCAL", sphereradius="25", water_radius="20"
    )
    assert run_prot.sphereradius == "25"


def test_charge_changing_edge_rejects_mismatched_water_radius(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="charge-changing"):
        validate_per_leg_radii("25", "20", same_charge=False, edge_label="a->b")

    # Matching radii are allowed on charge-changing edges
    assert validate_per_leg_radii("25", "25.0", same_charge=False, edge_label="a->b") == "25"

    # Neutral edges allow smaller water radius
    assert validate_per_leg_radii("25", "20", same_charge=True, edge_label="a->b") == "20"

    # End-to-end check inside QligFEP.read_files()
    monkeypatch.chdir(tmp_path)
    _write_fake_ligand_pair(tmp_path, q1=0.0, q2=1.0)
    run_bad = QligFEP(
        "lig1", "lig2", "AMBER14sb", "water", cluster="LOCAL", sphereradius="25", water_radius="20"
    )
    with pytest.raises(ValueError, match="charge-changing"):
        run_bad.read_files()


def test_setupfep_create_call_and_main_per_leg_radii(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    mapping = {"edges": [{"from": "a", "to": "b", "same_charge": True}]}
    (tmp_path / "mapping.json").write_text(json.dumps(mapping))

    recorded = []

    def fake_system(cmd):
        recorded.append(cmd)
        # create temp dir expected by shutil.move
        (tmp_path / "FEP_a_b").mkdir(exist_ok=True)
        return 0

    monkeypatch.setattr(setupFEP.os, "system", fake_system)
    args = parse_arguments(
        "setupFEP",
        ["-FF", "AMBER14sb", "-c", "LOCAL", "-r", "25", "--water-radius", "20"],
    )
    setupFEP.main(args)

    assert len(recorded) == 2
    prot_cmd, water_cmd = recorded
    assert "-s protein" in prot_cmd
    assert "-r 25" in prot_cmd
    assert "--water-radius" not in prot_cmd

    assert "-s water" in water_cmd
    assert "-r 25" in water_cmd
    assert "--water-radius 20" in water_cmd

    # Charge-changing edge in mapping.json must fail before os.system runs
    recorded.clear()
    (tmp_path / "mapping.json").write_text(
        json.dumps({"edges": [{"from": "a", "to": "b", "same_charge": False}]})
    )
    with pytest.raises(ValueError, match="charge-changing"):
        setupFEP.main(args)
    assert recorded == []


def test_qligfep_cli_param_dict_and_fep_config_include_water_radius(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _write_fake_ligand_pair(tmp_path, q1=0.0, q2=0.0)
    args = parse_arguments(
        "QligFEP",
        [
            "-l1", "lig1", "-l2", "lig2", "-FF", "AMBER14sb", "-s", "water",
            "-c", "LOCAL", "-r", "25", "--water-radius", "20", "-w", "5", "-R", "1",
        ],
    )
    # Stub downstream steps after fep_config.json + read_files/qprep check
    called_radii = []

    def stop_early(self, writedir):
        called_radii.append(self.sphereradius)
        raise RuntimeError("stop-after-water-pdb")

    monkeypatch.setattr(QligFEP, "write_water_pdb", stop_early)
    with pytest.raises(RuntimeError, match="stop-after-water-pdb"):
        qligfep_cli.main(args=args)

    assert called_radii == ["20"]
    cfg = json.loads((tmp_path / "FEP_lig1_lig2" / "inputfiles" / "fep_config.json").read_text())
    assert cfg["water_radius"] == "20"
    assert "--water-radius 20" in cfg["command_str"]


def test_geometric_shell_clearance_assertion():
    cog = [0.0, 0.0, 0.0]
    # Heavy atom at 8.0 A -> clearance = 20 - 8 = 12.0 A == cutoff (10) + margin (2) -> passes
    coords_ok = np.array([[0.0, 0.0, 0.0], [8.0, 0.0, 0.0]])
    assert validate_ligand_shell_clearance(coords_ok, cog, shell_radius=20.0, cutoff=10.0, margin=2.0) == pytest.approx(12.0)

    # Heavy atom at 8.5 A -> clearance = 11.5 A < 12.0 A -> fails at 20 A, passes at 25 A
    coords_far = np.array([[0.0, 0.0, 0.0], [8.5, 0.0, 0.0]])
    with pytest.raises(ValueError, match="restrained water shell"):
        validate_ligand_shell_clearance(coords_far, cog, shell_radius=20.0, cutoff=10.0, margin=2.0)
    assert validate_ligand_shell_clearance(coords_far, cog, shell_radius=25.0, cutoff=10.0, margin=2.0) == pytest.approx(16.5)


def test_extract_ligand_heavy_coords_ignores_hydrogens(tmp_path):
    pdb = tmp_path / "lig_pair.pdb"
    _write_minimal_pdb(
        pdb,
        "LIG",
        heavy_coords=[(0.0, 0.0, 0.0), (7.5, 0.0, 0.0)],
        h_coords=[(11.0, 0.0, 0.0)],
    )
    heavy = extract_ligand_heavy_coords(pdb)
    assert heavy.shape == (2, 3)
    clearance = validate_ligand_shell_clearance(heavy, [0.0, 0.0, 0.0], shell_radius=20.0)
    assert clearance == pytest.approx(12.5)


def test_qligfep_write_qprep_enforces_shell_clearance(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "water.pdb").write_text("TITLE 0.000 0.000 0.000\nEND\n")
    run = QligFEP(
        "lig1", "lig2", "AMBER14sb", "water", cluster="LOCAL", sphereradius="25", water_radius="20"
    )
    writedir = tmp_path / "FEP_lig1_lig2" / "inputfiles"
    writedir.mkdir(parents=True)
    # Heavy atom at 9.0 A from COG -> 11.0 A clearance < 12.0 A at 20 A shell_radius
    _write_minimal_pdb(writedir / "lig1_lig2.pdb", "LIG", heavy_coords=[(0.0, 0.0, 0.0), (9.0, 0.0, 0.0)])

    with pytest.raises(ValueError, match="restrained water shell"):
        run.write_qprep(str(writedir))


def test_qligfep_setup_stage_fep_validates_radii_and_clearance(tmp_path, monkeypatch):
    out = tmp_path / "work"
    for d in ("2_sphere", "3_ligands", "4_fep"):
        (out / d).mkdir(parents=True)
    (out / "2_sphere" / "protein.pdb").write_text("END\n")
    (out / "2_sphere" / "water.pdb").write_text("TITLE 0.000 0.000 0.000\nEND\n")
    _write_minimal_pdb(out / "3_ligands" / "a.pdb", "LIG", heavy_coords=[(0.0, 0.0, 0.0), (9.0, 0.0, 0.0)])
    _write_minimal_pdb(out / "3_ligands" / "b.pdb", "LIG", heavy_coords=[(0.0, 0.0, 0.0), (2.0, 0.0, 0.0)])
    for name in ("a", "b"):
        for ext in (".lib", ".prm", ".sdf"):
            (out / "3_ligands" / f"{name}{ext}").write_text("")

    ligands = [{"name": "a", "charge": 0}, {"name": "b", "charge": 0}]
    base_args = types.SimpleNamespace(
        ff="AMBER14sb",
        cluster="LOCAL",
        radius=25.0,
        water_radius=20.0,
        replicates=1,
        windows=10,
        sampling="sigmoidal",
        timestep="2fs",
        temperature="298",
        seed=42,
        restraint="heavyatom_p",
        clean=["dcd"],
        setupfep_args="",
        neq=False,
        center=[0.0, 0.0, 0.0],
    )

    # 1. Neutral edge with heavy atom at 9.0 A fails shell clearance at 20 A water radius
    (out / "4_fep" / "mapping.json").write_text(
        json.dumps({"edges": [{"from": "a", "to": "b", "same_charge": True}]})
    )
    with pytest.raises(ValueError, match="restrained water shell"):
        qligfep_setup.stage_fep(base_args, out, ligands)

    # 2. Charge-changing edge fails per-leg radius check before running setupFEP
    _write_minimal_pdb(out / "3_ligands" / "a.pdb", "LIG", heavy_coords=[(0.0, 0.0, 0.0), (5.0, 0.0, 0.0)])
    (out / "4_fep" / "mapping.json").write_text(
        json.dumps({"edges": [{"from": "a", "to": "b", "same_charge": False}]})
    )
    with pytest.raises(ValueError, match="charge-changing"):
        qligfep_setup.stage_fep(base_args, out, ligands)

    # 3. Neutral edge within clearance passes and forwards --water-radius 20 to setupFEP
    (out / "4_fep" / "mapping.json").write_text(
        json.dumps({"edges": [{"from": "a", "to": "b", "same_charge": True}]})
    )
    commands = []

    def fake_run(command, cwd, log_path):
        commands.append(command)
        for leg in ("1.water", "2.protein"):
            inputs = Path(cwd) / leg / "FEP_a_b" / "inputfiles"
            inputs.mkdir(parents=True, exist_ok=True)
            (inputs / "eq1.inp").write_text("")
            (inputs / "dualtop.top").write_text("")
            (inputs / "complexnotexcluded.pdb").write_text("")
            (inputs / "qprep.out").write_text("qprep ended normally")
        return ""

    monkeypatch.setattr(qligfep_setup, "run", fake_run)
    qligfep_setup.stage_fep(base_args, out, ligands)
    assert len(commands) == 1
    assert "--water-radius" in commands[0]
    idx = commands[0].index("--water-radius")
    assert commands[0][idx + 1] == "20"
