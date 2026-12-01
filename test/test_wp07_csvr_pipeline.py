"""Unit and pipeline tests for WP-07: CSVR thermostat plumbing and per-window deterministic seeds."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from pathlib import Path
from statistics import mean

import pytest

from QligFEP.CLI import parser_base, qabfe_cli, setupFEP
from QligFEP.gui.services import qabfe_service, qligfep_service
from QligFEP.qligfep import QligFEP
from QligFEP.templates import (
    MDParameters,
    derive_window_seed,
    get_equilibration_configs,
    get_neq_endpoint_config,
    get_production_config,
    get_resfep_equilibration_configs,
    render_md_input,
)

ROOT = Path(__file__).resolve().parent.parent
TYK2_LIG = ROOT / "test" / "qligfep" / "resources" / "tyk2_ejm_31_ejm_45" / "ejm_31.sdf"
QDYN = Path(os.environ.get("QDYN", ROOT / "src" / "q6" / "qdyn"))
ALA_TOP = ROOT / "test" / "data" / "topology" / "ala_wat.top"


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


# ---------------------------------------------------------------------------
# 1. md_template.py & derive_window_seed
# ---------------------------------------------------------------------------


def test_md_template_thermostat_validation_and_rendering():
    p_default = MDParameters(steps=100, stepsize=2.0, temperature=298, bath_coupling=10.0)
    assert p_default.thermostat is None
    rendered_default = render_md_input(
        p_default, lambda1="0.500", lambda2="0.500", trajectory_file=None, final_file="md.re"
    )
    assert "thermostat" not in rendered_default
    assert "random_seed" not in rendered_default

    p_csvr = MDParameters(
        steps=100,
        stepsize=3.0,
        temperature=298,
        bath_coupling=100.0,
        thermostat=" CSVR ",
        random_seed=4242,
    )
    assert p_csvr.thermostat == "csvr"
    rendered_csvr = render_md_input(
        p_csvr, lambda1="0.500", lambda2="0.500", trajectory_file=None, final_file="md.re"
    )
    kv = _kv_map(rendered_csvr)
    assert kv["thermostat"] == "csvr"
    assert kv["bath_coupling"] == "100.0"
    assert kv["random_seed"] == "4242"
    assert "initial_temperature" not in kv
    # Under CSVR, stepsize > 2.0 defaults excluded_thermostat to 'separate' (not 'none')
    assert kv["excluded_thermostat"] == "separate"

    # Under Berendsen (or None), stepsize > 2.0 still defaults excluded_thermostat to 'none'
    p_ber = MDParameters(
        steps=100, stepsize=3.0, temperature=298, bath_coupling=10.0, thermostat="berendsen"
    )
    kv_ber = _kv_map(
        render_md_input(p_ber, lambda1="0.500", lambda2="0.500", trajectory_file=None, final_file="md.re")
    )
    assert kv_ber["thermostat"] == "berendsen"
    assert kv_ber["excluded_thermostat"] == "none"

    with pytest.raises(ValueError, match="Unsupported thermostat"):
        MDParameters(steps=100, stepsize=2.0, temperature=298, bath_coupling=10.0, thermostat="langevin")


def test_derive_window_seed_deterministic_and_distinct():
    seeds_a = [
        derive_window_seed(rep, win, base_seed=42)
        for rep in range(1, 6)
        for win in range(0, 21)
    ]
    seeds_b = [
        derive_window_seed(rep, win, base_seed=42)
        for rep in range(1, 6)
        for win in range(0, 21)
    ]
    assert seeds_a == seeds_b
    assert len(set(seeds_a)) == len(seeds_a)
    assert all(1 <= s <= 2147483646 for s in seeds_a)
    assert derive_window_seed(1, 0, base_seed=42) != derive_window_seed(1, 0, base_seed=99)


# ---------------------------------------------------------------------------
# 2. CLI parser_base & setupFEP
# ---------------------------------------------------------------------------


def test_parser_base_and_setupfep_thermostat_and_tau_t(monkeypatch):
    for prog, base_argv in [
        ("QligFEP", ["qligfep", "-l1", "a", "-l2", "b", "-FF", "AMBER14sb", "-s", "water", "-c", "ILF"]),
        ("setupFEP", ["setupFEP", "-FF", "AMBER14sb", "-c", "ILF"]),
    ]:
        monkeypatch.setattr("sys.argv", base_argv)
        default_args = parser_base.parse_arguments(prog)
        assert default_args.thermostat is None
        assert default_args.tau_t is None

        monkeypatch.setattr("sys.argv", [*base_argv, "--thermostat", "csvr", "--tau-t", "1000"])
        csvr_args = parser_base.parse_arguments(prog)
        assert csvr_args.thermostat == "csvr"
        assert csvr_args.tau_t == 1000.0

        monkeypatch.setattr("sys.argv", [*base_argv, "--thermostat", "invalid"])
        with pytest.raises(SystemExit):
            parser_base.parse_arguments(prog)

    cmd = setupFEP.create_call(
        lig1="a",
        lig2="b",
        FF="AMBER14sb",
        system="water",
        cluster="ILF",
        replicates="5",
        sampling="sigmoidal",
        sphereradius="25",
        start="0.5",
        windows="11",
        temperature="298",
        timestep="3fs",
        rest="heavyatom_p",
        dr_force=0.5,
        log="info",
        hmr_mass=2.5,
        thermostat="csvr",
        tau_t=100.0,
    )
    assert "--thermostat csvr" in cmd
    assert "--tau-t 100.0" in cmd


# ---------------------------------------------------------------------------
# 3. templates/{production,equilibration,neq}.py
# ---------------------------------------------------------------------------


def test_templates_keep_berendsen_eq1_eq4_and_use_csvr_in_eq5_prod_neq():
    eq_cfg = get_equilibration_configs("3fs", shell_radius=25, hmr_mass=2.5, thermostat="csvr")
    assert [c.params.thermostat for c in eq_cfg[:4]] == ["berendsen"] * 4
    assert [c.params.bath_coupling for c in eq_cfg[:4]] == [0.2, 2.0, 2.0, 2.0]
    assert eq_cfg[4].params.thermostat == "csvr"
    assert eq_cfg[4].params.bath_coupling == 100.0

    eq5_kv = _kv_map(
        render_md_input(eq_cfg[4].params, lambda1="0.500", lambda2="0.500", trajectory_file=None, final_file="eq5.re")
    )
    assert eq5_kv["thermostat"] == "csvr"
    assert eq5_kv["bath_coupling"] == "100.0"
    assert eq5_kv["excluded_thermostat"] == "separate"

    res_eq = get_resfep_equilibration_configs(
        "3fs", shell_radius=25, hmr_mass=2.5, thermostat="csvr", tau_t=1000.0
    )
    assert [c.params.thermostat for c in res_eq[:4]] == ["berendsen"] * 4
    assert res_eq[4].params.thermostat == "csvr"
    assert res_eq[4].params.bath_coupling == 1000.0

    prod_100 = get_production_config("3fs", shell_radius=25, hmr_mass=2.5, thermostat="csvr")
    assert prod_100.params.thermostat == "csvr"
    assert prod_100.params.bath_coupling == 100.0
    prod_kv = _kv_map(
        render_md_input(
            prod_100.params, lambda1="0.500", lambda2="0.500", trajectory_file=None, final_file="md.re"
        )
    )
    assert prod_kv["thermostat"] == "csvr"
    assert prod_kv["bath_coupling"] == "100.0"
    assert prod_kv["excluded_thermostat"] == "separate"

    prod_1ps = get_production_config("2fs", shell_radius=25, thermostat="csvr", tau_t=1000.0)
    assert prod_1ps.params.thermostat == "csvr"
    assert prod_1ps.params.bath_coupling == 1000.0

    neq_ep = get_neq_endpoint_config("3fs", shell_radius=25, steps=5000, hmr_mass=2.5, thermostat="csvr")
    assert neq_ep.thermostat == "csvr"
    assert neq_ep.bath_coupling == 100.0
    neq_1ps = get_neq_endpoint_config(
        "3fs", shell_radius=25, steps=5000, hmr_mass=2.5, thermostat="csvr", tau_t=1000.0
    )
    assert neq_1ps.bath_coupling == 1000.0


# ---------------------------------------------------------------------------
# 4. QligFEP pipeline: eq/prod/neq inputs, distinct seeds, run scripts
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("start_mode", ["0.5", "0.0"])
def test_qligfep_emits_csvr_and_distinct_per_window_seeds(tmp_path: Path, start_mode: str):
    ql = QligFEP(
        lig1="ligA",
        lig2="ligB",
        FF="AMBER14sb",
        system="water",
        cluster="ILF",
        start=start_mode,
        timestep="3fs",
        hmr_mass=2.5,
        fast_nonbond="on",
        thermostat="csvr",
        random_state=42,
    )
    ql.atomoffset = 0
    inputdir = tmp_path / f"inputfiles_{start_mode}"
    inputdir.mkdir(parents=True)
    lambdas = ["1.000", "0.750", "0.500", "0.250", "0.000"]
    file_list = ql.write_md_files(lambdas, str(inputdir), lig_size1=10, lig_size2=10, overlapping_atoms=[[1, 11]])

    # eq1..eq4 stay Berendsen
    for stage in ("eq1", "eq2", "eq3", "eq4"):
        kv = _kv_map((inputdir / f"{stage}.inp").read_text())
        assert kv["thermostat"] == "berendsen"
    eq5_kv = _kv_map((inputdir / "eq5.inp").read_text())
    assert eq5_kv["thermostat"] == "csvr"
    assert eq5_kv["bath_coupling"] == "100.0"
    assert eq5_kv["excluded_thermostat"] == "separate"
    eq5_seed = int(eq5_kv["random_seed"])

    md_inps = sorted(inputdir.glob("md_*.inp"))
    assert len(md_inps) == len(lambdas)
    window_seeds = []
    for p in md_inps:
        kv = _kv_map(p.read_text())
        assert kv["thermostat"] == "csvr"
        assert kv["bath_coupling"] == "100.0"
        assert kv["excluded_thermostat"] == "separate"
        assert "initial_temperature" not in kv
        window_seeds.append(int(kv["random_seed"]))
    assert len(set(window_seeds)) == len(lambdas)
    assert eq5_seed not in window_seeds

    # Determinism: second instance with same random_state produces identical window seeds
    ql2 = QligFEP(
        lig1="ligA",
        lig2="ligB",
        FF="AMBER14sb",
        system="water",
        cluster="ILF",
        start=start_mode,
        timestep="3fs",
        hmr_mass=2.5,
        fast_nonbond="on",
        thermostat="csvr",
        random_state=42,
    )
    inputdir2 = tmp_path / f"inputfiles2_{start_mode}"
    inputdir2.mkdir(parents=True)
    ql2.write_md_files(lambdas, str(inputdir2), lig_size1=10, lig_size2=10, overlapping_atoms=[[1, 11]])
    window_seeds2 = [int(_kv_map(p.read_text())["random_seed"]) for p in sorted(inputdir2.glob("md_*.inp"))]
    assert window_seeds2 == window_seeds

    # Generated run script passes bash -n and updates random_seed across replicates
    ql.write_runfile(str(inputdir), file_list)
    run_sh = inputdir / "runILF.sh"
    res = subprocess.run(["bash", "-n", str(run_sh)], capture_output=True, text=True)
    assert res.returncode == 0, res.stderr
    assert "random_seed" in run_sh.read_text()

    # LOCAL run script also passes bash -n
    ql.cluster = "LOCAL"
    ql._write_local_runfile(str(inputdir), file_list)
    run_local_sh = inputdir / "runLOCAL.sh"
    res_loc = subprocess.run(["bash", "-n", str(run_local_sh)], capture_output=True, text=True)
    assert res_loc.returncode == 0, res_loc.stderr
    assert "random_seed" in run_local_sh.read_text()


def test_qligfep_neq_emits_csvr_and_distinct_segment_seeds(tmp_path: Path):
    ql = QligFEP(
        lig1="ligA",
        lig2="ligB",
        FF="AMBER14sb",
        system="water",
        cluster="ILF",
        timestep="2fs",
        thermostat="csvr",
        tau_t=1000.0,
        neq=True,
        random_state=7,
    )
    inputdir = tmp_path / "neq_inputfiles"
    inputdir.mkdir(parents=True)
    ql.write_MD_neq(str(inputdir), lig_size1=10, lig_size2=10, overlapping_atoms=[[1, 11]])
    seg_seeds = []
    for name in ("eq5.inp", "relax_0.inp", "eq6_0.inp", "neq_0.inp", "relax_1.inp", "eq6_1.inp", "neq_1.inp"):
        kv = _kv_map((inputdir / name).read_text())
        assert kv["thermostat"] == "csvr"
        assert kv["bath_coupling"] == "1000.0"
        seg_seeds.append(int(kv["random_seed"]))
    assert len(set(seg_seeds)) == 7


# ---------------------------------------------------------------------------
# 5. QABFE CLI + setup.py + neq.py
# ---------------------------------------------------------------------------


def test_qabfe_cli_eq_and_neq_csvr_plumbing(tmp_path: Path):
    if not TYK2_LIG.is_file():
        pytest.skip("Tyk2 test fixture unavailable")

    out_eq = tmp_path / "qabfe_eq_csvr"
    qabfe_cli.main_setup(
        [
            "--protocol", "eq",
            "--mode", "hydration",
            "--ligand", str(TYK2_LIG),
            "--timestep", "3fs",
            "--hmr-mass", "2.5",
            "--thermostat", "csvr",
            "--smoke",
            "--dry-run",
            "--skip-pb",
            "-o", str(out_eq),
        ]
    )
    inp_dir = out_eq / "water" / "1.elec" / "inputfiles"
    for stage in ("eq1", "eq2", "eq3", "eq4"):
        kv = _kv_map((inp_dir / f"{stage}.inp").read_text())
        assert kv["thermostat"] == "berendsen"
    eq5_kv = _kv_map((inp_dir / "eq5.inp").read_text())
    assert eq5_kv["thermostat"] == "csvr"
    assert eq5_kv["bath_coupling"] == "100.0"
    assert eq5_kv["excluded_thermostat"] == "separate"
    eq5_seed = int(eq5_kv["random_seed"])

    md_inps = sorted(inp_dir.glob("md_*.inp"))
    assert len(md_inps) == 3
    md_seeds = []
    for p in md_inps:
        kv = _kv_map(p.read_text())
        assert kv["thermostat"] == "csvr"
        assert kv["bath_coupling"] == "100.0"
        assert kv["excluded_thermostat"] == "separate"
        md_seeds.append(int(kv["random_seed"]))
    assert len(set(md_seeds)) == 3
    assert eq5_seed not in md_seeds

    run_sh = out_eq / "water" / "1.elec" / "runILF.sh"
    res = subprocess.run(["bash", "-n", str(run_sh)], capture_output=True, text=True)
    assert res.returncode == 0, res.stderr

    # NEQ ABFE with explicit --tau-t 1000
    out_neq = tmp_path / "qabfe_neq_csvr"
    qabfe_cli.main_setup(
        [
            "--protocol", "neq",
            "--mode", "hydration",
            "--ligand", str(TYK2_LIG),
            "--timestep", "3fs",
            "--hmr-mass", "2.5",
            "--thermostat", "csvr",
            "--tau-t", "1000",
            "--smoke",
            "--dry-run",
            "--skip-pb",
            "-o", str(out_neq),
        ]
    )
    neq_manifest = json.loads((out_neq / "run_manifest.json").read_text())
    eq_dir = Path(neq_manifest["legs"]["water"]["water_coupled_eq"]["dir"]) / "inputfiles"
    assert _kv_map((eq_dir / "eq1.inp").read_text())["thermostat"] == "berendsen"
    neq_eq5 = _kv_map((eq_dir / "eq5.inp").read_text())
    neq_prod = _kv_map((eq_dir / "eq_prod.inp").read_text())
    assert neq_eq5["thermostat"] == "csvr" and neq_eq5["bath_coupling"] == "1000.0"
    assert neq_prod["thermostat"] == "csvr" and neq_prod["bath_coupling"] == "1000.0"
    assert int(neq_eq5["random_seed"]) != int(neq_prod["random_seed"])

    sw_kv = _kv_map((out_neq / "water" / "forward" / "inputfiles" / "switch.inp").read_text())
    assert sw_kv["thermostat"] == "csvr"
    assert sw_kv["bath_coupling"] == "1000.0"
    assert sw_kv["excluded_thermostat"] == "separate"
    assert sw_kv["random_seed"] == "SEED_VAR"


# ---------------------------------------------------------------------------
# 6. gui/services/ threading
# ---------------------------------------------------------------------------


def test_gui_services_forward_thermostat_and_tau_t(tmp_path: Path):
    plan = qligfep_service.build_qligfep_setup_plan(
        tmp_path,
        {"edges": [{"from": "ligA", "to": "ligB"}]},
        thermostat="csvr",
        tau_t=100.0,
    )
    assert plan["thermostat"] == "csvr"
    assert plan["tau_t"] == 100.0
    assert "--thermostat csvr" in plan["cli_commands"][0]
    assert "--tau-t 100" in plan["cli_commands"][0]

    if TYK2_LIG.is_file():
        cfg, _ = qabfe_service.build_qabfe_config(
            {
                "ligand_path": str(TYK2_LIG),
                "mode": "hydration",
                "thermostat": "csvr",
                "tau_t": 1000.0,
                "out_dir": str(tmp_path / "qabfe_gui"),
            }
        )
        assert cfg.thermostat == "csvr"
        assert cfg.tau_t == 1000.0


# ---------------------------------------------------------------------------
# 7. Physics integration check: template-rendered 3.0 fs HMR + CSVR + separate
# ---------------------------------------------------------------------------


@pytest.mark.integration
@pytest.mark.skipif(not QDYN.is_file(), reason="qdyn binary not built")
def test_pipeline_rendered_3fs_hmr_csvr_excluded_separate_calm_in_qdyn(tmp_path: Path):
    """Render a 3.0 fs HMR production input via QligFEP templates and verify T_excl stays calm."""
    prod_cfg = get_production_config(
        "3fs",
        shell_radius=12,
        hmr_mass=2.5,
        thermostat="csvr",
        tau_t=100.0,
        steps=4000,
        interval_output=1000,
        interval_energy=0,
        topology=ALA_TOP.name,
        fep_file="FEP1.fep",
    )
    # Render a standalone input (using shake_solvent/shake_hydrogens compatibility via
    # template-generated settings + explicit temperature stride in [intervals]).
    inp = render_md_input(
        prod_cfg.params,
        lambda1="1.000",
        lambda2="0.000",
        trajectory_file=None,
        final_file="final.re",
    )
    assert "thermostat                csvr" in inp
    assert "excluded_thermostat       separate" in inp

    # Adapt minimally for standalone ala_wat.top (no FEP, temperature stride 25, initial_temperature)
    wdir = tmp_path / "qdyn_3fs_csvr"
    wdir.mkdir()
    shutil.copy(ALA_TOP, wdir / ALA_TOP.name)
    standalone = (
        inp.replace("bath_coupling             100.0", "bath_coupling             100.0\nrandom_seed               12345\ninitial_temperature       298.0")
        .replace("temperature               T_VAR", "temperature               298.0")
        .replace("constraint_algorithm      lincs settle", "shake_solvent             on\nshake_hydrogens           on")
        .replace("constrain_solvent         on\nconstrain_hydrogens       on\nconstrain_solute          off\n", "")
        .replace("output                    25\n", "output                    1000\ntemperature               25\n")
        .replace("fep                       FEP1.fep\n", "")
        .replace("[lambdas]\n1.000 0.000\n", "")
    )
    (wdir / "md.inp").write_text(standalone)
    res = subprocess.run([str(QDYN), "md.inp"], cwd=wdir, text=True, capture_output=True, timeout=180)
    log = res.stdout + res.stderr
    assert "terminated normally" in log, log[-1500:]
    assert "Thermostat          = CSVR (Bussi-Donadio-Parrinello)" in log
    assert "Excluded atoms coupled to their own heat bath." in log

    t_excl = [
        float(m.group(1))
        for m in re.finditer(r"T_excl=\s*([-\d.]+)", log)
    ]
    assert len(t_excl) >= 100
    assert abs(mean(t_excl[20:]) - 298.0) < 25.0
    assert max(t_excl[20:]) < 2.0 * 298.0
