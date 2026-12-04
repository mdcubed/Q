"""Unit tests for Q6 CPU-opt, HMR, and timestep CLI flags in QligFEP.CLI.qabfe_cli."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
TYK2_DIR = ROOT / "test" / "qligfep" / "resources" / "tyk2_ejm_31_ejm_45"


@pytest.fixture
def cli_mod():
    """Import QligFEP.CLI.qabfe_cli or skip when QligFEP runtime deps are absent."""
    return pytest.importorskip("QligFEP.CLI.qabfe_cli")


def _require_tyk2() -> Path:
    lig = TYK2_DIR / "ejm_31.sdf"
    if not lig.is_file():
        pytest.skip("Tyk2 test fixtures unavailable")
    return lig


def _kv_map(inp_text: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for line in inp_text.splitlines():
        s = line.strip()
        if not s or s.startswith("["):
            continue
        parts = re.split(r"\s+", s, maxsplit=1)
        if len(parts) == 2:
            out[parts[0]] = parts[1]
    return out


def test_qabfe_cli_preserves_existing_defaults(tmp_path: Path, cli_mod):
    lig = _require_tyk2()
    out = tmp_path / "eq_default"
    cli_mod.main_setup(
        [
            "--protocol", "eq",
            "--mode", "hydration",
            "--ligand", str(lig),
            "--smoke",
            "--dry-run",
            "--skip-pb",
            "-o", str(out),
        ]
    )

    md_inps = sorted((out / "water" / "1.elec" / "inputfiles").glob("md_*.inp"))
    assert len(md_inps) == 3  # --smoke default
    kv = _kv_map(md_inps[0].read_text())
    assert kv["stepsize"] == "2.0"
    assert kv["constrain_hydrogens"] == "on"
    assert "excluded_thermostat" not in kv
    assert "hmr_mass" not in kv
    assert "fast_nonbond" not in kv
    assert "nb_precision" not in kv
    assert "verlet_skin" not in kv

    eq2 = _kv_map((out / "water" / "1.elec" / "inputfiles" / "eq2.inp").read_text())
    assert eq2["stepsize"] == "2.0"
    assert eq2["bath_coupling"] == "2.0"


def test_qabfe_cli_eq_4fs_hmr_cpu_opt_and_15_elec_windows(tmp_path: Path, cli_mod):
    lig = _require_tyk2()
    out = tmp_path / "eq_opt"
    cli_mod.main_setup(
        [
            "--protocol", "eq",
            "--mode", "hydration",
            "--ligand", str(lig),
            "--timestep", "4fs",
            "--hmr-mass", "3.024",
            "--fast-nonbond", "on",
            "--nb-precision", "double",
            "--n-elec-windows", "15",
            "--dry-run",
            "--skip-pb",
            "-o", str(out),
        ]
    )

    manifest = json.loads((out / "run_manifest.json").read_text())
    assert len(manifest["config"]["elec_lambdas"]) == 15

    md_inps = sorted((out / "water" / "1.elec" / "inputfiles").glob("md_*.inp"))
    assert len(md_inps) == 15
    kv = _kv_map(md_inps[0].read_text())
    assert kv["stepsize"] == "4.0"
    assert kv["thermostat"] == "csvr"
    assert kv["bath_coupling"] == "100.0"
    assert kv["constrain_hydrogens"] == "on"
    assert kv["excluded_thermostat"] == "separate"
    assert "verlet_skin" not in kv
    assert kv["lincs_tol"] == "0.0001"
    assert "random_seed" in kv
    assert kv["hmr_mass"] == "3.024"
    assert "hmr_qatoms" not in kv
    assert kv["fast_nonbond"] == "on"
    assert kv["nb_precision"] == "double"

    eq1 = _kv_map((out / "water" / "1.elec" / "inputfiles" / "eq1.inp").read_text())
    assert eq1["stepsize"] == "0.1"
    assert eq1["bath_coupling"] == "0.2"
    assert eq1["non_bond"] == "25"
    assert eq1["constrain_hydrogens"] == "off"
    assert eq1["hmr_mass"] == "3.024"
    assert "hmr_qatoms" not in eq1

    eq2 = _kv_map((out / "water" / "1.elec" / "inputfiles" / "eq2.inp").read_text())
    assert eq2["stepsize"] == "1.0"
    assert eq2["bath_coupling"] == "2.0"
    assert eq2["non_bond"] == "25"
    assert eq2["constrain_hydrogens"] == "on"

    eq3 = _kv_map((out / "water" / "1.elec" / "inputfiles" / "eq3.inp").read_text())
    assert eq3["stepsize"] == "2.0"
    assert eq3["bath_coupling"] == "2.0"
    assert eq3["non_bond"] == "25"
    assert "excluded_thermostat" not in eq3

    eq5 = _kv_map((out / "water" / "1.elec" / "inputfiles" / "eq5.inp").read_text())
    assert eq5["stepsize"] == "2.0"
    assert eq5["bath_coupling"] == "10.0"
    assert eq5["non_bond"] == "25"
    assert "excluded_thermostat" not in eq5


def test_qabfe_cli_eq_fast_nonbond_off_control(tmp_path: Path, cli_mod):
    lig = _require_tyk2()
    out = tmp_path / "eq_ctrl"
    cli_mod.main_setup(
        [
            "--protocol", "eq",
            "--mode", "hydration",
            "--ligand", str(lig),
            "--timestep", "2fs",
            "--fast-nonbond", "off",
            "--smoke",
            "--dry-run",
            "--skip-pb",
            "-o", str(out),
        ]
    )

    md_inps = sorted((out / "water" / "1.elec" / "inputfiles").glob("md_*.inp"))
    kv = _kv_map(md_inps[0].read_text())
    assert kv["stepsize"] == "2.0"
    assert kv["fast_nonbond"] == "off"
    assert "hmr_mass" not in kv
    assert "nb_precision" not in kv


def test_qabfe_cli_neq_4fs_hmr_and_cpu_opt(tmp_path: Path, cli_mod):
    lig = _require_tyk2()
    out = tmp_path / "neq_opt"
    cli_mod.main_setup(
        [
            "--protocol", "neq",
            "--mode", "hydration",
            "--ligand", str(lig),
            "--timestep", "4fs",
            "--hmr-mass", "3.024",
            "--fast-nonbond", "on",
            "--nb-precision", "double",
            "--switch-steps", "1000",
            "--smoke",
            "--dry-run",
            "--skip-pb",
            "-o", str(out),
        ]
    )

    manifest = json.loads((out / "run_manifest.json").read_text())
    assert manifest["switch_steps"] == 500  # --smoke overrides switch_steps
    assert manifest["switch_time_ps"] == pytest.approx(2.0)

    sw = _kv_map((out / "water" / "forward" / "inputfiles" / "switch.inp").read_text())
    assert sw["stepsize"] == "4.0"
    assert sw["constrain_hydrogens"] == "on"
    assert sw["thermostat"] == "csvr"
    assert sw["excluded_thermostat"] == "separate"
    assert sw["hmr_mass"] == "3.024"
    assert "hmr_qatoms" not in sw
    assert sw["fast_nonbond"] == "on"
    assert sw["nb_precision"] == "double"

    eq_dir = Path(manifest["legs"]["water"]["water_coupled_eq"]["dir"])
    eq1 = _kv_map((eq_dir / "inputfiles" / "eq1.inp").read_text())
    assert eq1["stepsize"] == "0.1"
    assert eq1["non_bond"] == "25"
    eq2 = _kv_map((eq_dir / "inputfiles" / "eq2.inp").read_text())
    assert eq2["stepsize"] == "1.0"
    assert eq2["bath_coupling"] == "2.0"
    assert eq2["non_bond"] == "25"
    assert "excluded_thermostat" not in eq2
    eq5 = _kv_map((eq_dir / "inputfiles" / "eq5.inp").read_text())
    assert eq5["stepsize"] == "2.0"
    assert eq5["bath_coupling"] == "10.0"
    assert eq5["non_bond"] == "25"
    assert "excluded_thermostat" not in eq5


def test_qabfe_cli_rejects_negative_hmr_mass(tmp_path: Path, cli_mod):
    lig = _require_tyk2()
    with pytest.raises(ValueError, match="hmr_mass"):
        cli_mod.main_setup(
            [
                "--protocol", "eq",
                "--mode", "hydration",
                "--ligand", str(lig),
                "--hmr-mass", "-0.5",
                "--dry-run",
                "--skip-pb",
                "-o", str(tmp_path / "bad"),
            ]
        )


@pytest.mark.parametrize("protocol", ["eq", "neq"])
@pytest.mark.parametrize("timestep", ["3fs", "4fs"])
def test_qabfe_cli_rejects_hmr_timesteps_without_hmr(tmp_path: Path, cli_mod, protocol: str, timestep: str):
    lig = _require_tyk2()
    with pytest.raises(ValueError, match="HMR"):
        cli_mod.main_setup(
            [
                "--protocol", protocol,
                "--mode", "hydration",
                "--ligand", str(lig),
                "--timestep", timestep,
                "--dry-run",
                "--skip-pb",
                "-o", str(tmp_path / f"bad_{timestep}_{protocol}"),
            ]
        )


def test_qabfe_cli_eq_and_neq_3fs_hmr_defaults_nonbond_16(tmp_path: Path, cli_mod):
    lig = _require_tyk2()
    out_eq = tmp_path / "eq_3fs"
    cli_mod.main_setup(
        [
            "--protocol", "eq",
            "--mode", "hydration",
            "--ligand", str(lig),
            "--timestep", "3fs",
            "--hmr-mass", "2.5",
            "--fast-nonbond", "on",
            "--prod-steps", "33333",
            "--smoke",
            "--dry-run",
            "--skip-pb",
            "-o", str(out_eq),
        ]
    )
    eq_in = out_eq / "water" / "1.elec" / "inputfiles"
    kv_prod = _kv_map(sorted(eq_in.glob("md_*.inp"))[0].read_text())
    assert kv_prod["steps"] == "33333"
    assert kv_prod["stepsize"] == "3.0"
    assert kv_prod["thermostat"] == "csvr"
    assert kv_prod["bath_coupling"] == "100.0"
    assert kv_prod["non_bond"] == "16"
    assert kv_prod["hmr_mass"] == "2.5"
    assert "hmr_qatoms" not in kv_prod
    assert "nb_precision" not in kv_prod
    eq1 = _kv_map((eq_in / "eq1.inp").read_text())
    eq5 = _kv_map((eq_in / "eq5.inp").read_text())
    assert eq1["stepsize"] == "0.1" and eq1["bath_coupling"] == "0.2" and eq1["non_bond"] == "25"
    assert eq5["stepsize"] == "3.0" and eq5["bath_coupling"] == "10.0" and eq5["non_bond"] == "16"

    out_neq = tmp_path / "neq_3fs"
    cli_mod.main_setup(
        [
            "--protocol", "neq",
            "--mode", "hydration",
            "--ligand", str(lig),
            "--timestep", "3fs",
            "--hmr-mass", "2.5",
            "--fast-nonbond", "on",
            "--smoke",
            "--dry-run",
            "--skip-pb",
            "-o", str(out_neq),
        ]
    )
    manifest = json.loads((out_neq / "run_manifest.json").read_text())
    assert manifest["switch_time_ps"] == pytest.approx(1.5)
    kv_sw = _kv_map((out_neq / "water" / "forward" / "inputfiles" / "switch.inp").read_text())
    assert kv_sw["stepsize"] == "3.0"
    assert kv_sw["non_bond"] == "16"
    assert kv_sw["hmr_mass"] == "2.5"
    assert "hmr_qatoms" not in kv_sw


def test_qabfe_cli_fast_nonbond_omits_nb_precision_by_default_and_4fs_nonbond_12(tmp_path: Path, cli_mod):
    lig = _require_tyk2()
    out_eq = tmp_path / "eq_auto"
    cli_mod.main_setup(
        [
            "--protocol", "eq",
            "--mode", "hydration",
            "--ligand", str(lig),
            "--timestep", "4fs",
            "--hmr-mass", "3.024",
            "--fast-nonbond", "on",
            "--smoke",
            "--dry-run",
            "--skip-pb",
            "-o", str(out_eq),
        ]
    )
    kv_eq = _kv_map(sorted((out_eq / "water" / "1.elec" / "inputfiles").glob("md_*.inp"))[0].read_text())
    assert kv_eq["fast_nonbond"] == "on"
    assert "nb_precision" not in kv_eq
    assert "verlet_skin" not in kv_eq
    assert kv_eq["non_bond"] == "12"

    out_neq = tmp_path / "neq_auto"
    cli_mod.main_setup(
        [
            "--protocol", "neq",
            "--mode", "hydration",
            "--ligand", str(lig),
            "--timestep", "4fs",
            "--hmr-mass", "3.024",
            "--fast-nonbond", "on",
            "--smoke",
            "--dry-run",
            "--skip-pb",
            "-o", str(out_neq),
        ]
    )
    kv_neq = _kv_map((out_neq / "water" / "forward" / "inputfiles" / "switch.inp").read_text())
    assert kv_neq["fast_nonbond"] == "on"
    assert "nb_precision" not in kv_neq
    assert kv_neq["non_bond"] == "12"

