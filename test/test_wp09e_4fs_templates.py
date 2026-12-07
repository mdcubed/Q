"""WP-09e unit tests for 4.0 fs HMR Python templates and LINCS/Verlet [MD] keys."""

from __future__ import annotations

from pathlib import Path

import pytest

from QligFEP.qabfe.setup import QABFEConfig, QABFESetup, resolve_eq_stage_md_params
from QligFEP.qligfep import QligFEP
from QligFEP.qresfep import QresFEP
from QligFEP.templates.equilibration import (
    EQ5_4FS_PARAMS,
    get_equilibration_configs,
    get_resfep_equilibration_configs,
)
from QligFEP.templates.md_template import MDParameters, render_md_input
from QligFEP.templates.production import PRODUCTION_4FS_PARAMS, get_production_config

TYK2_LIG = (
    Path(__file__).resolve().parent
    / "qligfep"
    / "resources"
    / "tyk2_ejm_31_ejm_45"
    / "ejm_31.sdf"
)


def _kv_map(inp_text: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for line in inp_text.splitlines():
        s = line.strip()
        if not s or s.startswith("["):
            continue
        parts = s.split(None, 1)
        if len(parts) == 2:
            out[parts[0]] = parts[1]
    return out


# ---------------------------------------------------------------------------
# 1. MDParameters optional LINCS & Verlet keys + validation
# ---------------------------------------------------------------------------


def test_md_template_omits_optional_lincs_verlet_when_none():
    params = MDParameters(
        steps=1000,
        stepsize=2.0,
        temperature=298.0,
        bath_coupling=10.0,
        shell_radius=25.0,
    )
    rendered = render_md_input(
        params,
        lambda1="1.000",
        lambda2="0.000",
        trajectory_file="md.dcd",
        final_file="md.re",
    )
    kv = _kv_map(rendered)
    for key in ("lincs_order", "lincs_iter", "lincs_max_iter", "lincs_tol", "verlet_skin"):
        assert key not in kv


def test_md_template_renders_lincs_and_verlet_overrides():
    params = MDParameters(
        steps=1000,
        stepsize=4.0,
        temperature=298.0,
        bath_coupling=100.0,
        shell_radius=25.0,
        thermostat="csvr",
        hmr_mass=3.024,
        lincs_order=6,
        lincs_iter=2,
        lincs_max_iter=8,
        lincs_tol=1e-4,
        verlet_skin=1.5,
    )
    rendered = render_md_input(
        params,
        lambda1="0.500",
        lambda2="0.500",
        trajectory_file="md.dcd",
        final_file="md.re",
    )
    kv = _kv_map(rendered)
    assert kv["lincs_order"] == "6"
    assert kv["lincs_iter"] == "2"
    assert kv["lincs_max_iter"] == "8"
    assert float(kv["lincs_tol"]) == pytest.approx(1e-4)
    assert float(kv["verlet_skin"]) == pytest.approx(1.5)

    # Zero Verlet skin is allowed and rendered explicitly.
    zero_skin = render_md_input(
        MDParameters(
            steps=100,
            stepsize=2.0,
            temperature=298.0,
            bath_coupling=10.0,
            shell_radius=25.0,
            verlet_skin=0.0,
        ),
        lambda1="1.000",
        lambda2="0.000",
        trajectory_file=None,
        final_file="md.re",
    )
    assert _kv_map(zero_skin)["verlet_skin"] == "0.0"


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"lincs_order": 0}, "lincs_order"),
        ({"lincs_order": True}, "lincs_order"),
        ({"lincs_iter": -1}, "lincs_iter"),
        ({"lincs_max_iter": 0}, "lincs_max_iter"),
        ({"lincs_iter": 4, "lincs_max_iter": 2}, "lincs_max_iter"),
        ({"lincs_tol": 0.0}, "lincs_tol"),
        ({"lincs_tol": -1e-4}, "lincs_tol"),
        ({"lincs_tol": float("nan")}, "lincs_tol"),
        ({"lincs_tol": True}, "lincs_tol"),
        ({"verlet_skin": -0.1}, "verlet_skin"),
        ({"verlet_skin": float("inf")}, "verlet_skin"),
        ({"verlet_skin": False}, "verlet_skin"),
    ],
)
def test_md_parameters_reject_invalid_lincs_and_verlet(kwargs, match):
    base = dict(steps=100, stepsize=2.0, temperature=298.0, bath_coupling=10.0, shell_radius=25.0)
    with pytest.raises(ValueError, match=match):
        MDParameters(**base, **kwargs)


# ---------------------------------------------------------------------------
# 2. 4fs presets: eq5 at dt=2.0 + production CSVR + verlet_skin=1.5 + lincs_tol=1e-4
# ---------------------------------------------------------------------------


def test_4fs_equilibration_keeps_eq5_at_2fs_with_nonbond_25():
    assert EQ5_4FS_PARAMS["steps"] == 50000
    assert EQ5_4FS_PARAMS["stepsize"] == 2.0
    assert EQ5_4FS_PARAMS["interval_non_bond"] == 25
    assert EQ5_4FS_PARAMS["bath_coupling"] == 10.0

    for configs in (
        get_equilibration_configs("4fs", shell_radius=25.0, hmr_mass=3.024),
        get_resfep_equilibration_configs("4fs", shell_radius=25.0, hmr_mass=3.024),
    ):
        eq5 = configs[4]
        assert eq5.name == "eq5"
        assert eq5.params.steps == 50000
        assert eq5.params.stepsize == 2.0
        assert eq5.params.bath_coupling == 10.0
        assert eq5.params.interval_non_bond == 25
        kv = _kv_map(
            render_md_input(eq5.params, lambda1="1.000", lambda2="0.000", trajectory_file=None, final_file="eq5.re")
        )
        assert kv["stepsize"] == "2.0"
        assert kv["non_bond"] == "25"
        assert "excluded_thermostat" not in kv


def test_4fs_production_defaults_to_csvr_verlet_skin_and_lincs_tol():
    assert PRODUCTION_4FS_PARAMS["bath_coupling"] == 100.0
    assert "verlet_skin" not in PRODUCTION_4FS_PARAMS
    assert PRODUCTION_4FS_PARAMS["lincs_tol"] == pytest.approx(1e-4)

    prod_default = get_production_config("4fs", shell_radius=25.0, hmr_mass=3.024)
    assert prod_default.params.stepsize == 4.0
    assert prod_default.params.thermostat == "csvr"
    assert prod_default.params.bath_coupling == 100.0
    assert prod_default.params.verlet_skin is None
    assert prod_default.params.lincs_tol == pytest.approx(1e-4)

    kv = _kv_map(
        render_md_input(
            prod_default.params,
            lambda1="0.500",
            lambda2="0.500",
            trajectory_file="md.dcd",
            final_file="md.re",
        )
    )
    assert kv["thermostat"] == "csvr"
    assert kv["bath_coupling"] == "100.0"
    assert kv["excluded_thermostat"] == "separate"
    assert "verlet_skin" not in kv
    assert float(kv["lincs_tol"]) == pytest.approx(1e-4)

    # Explicit Berendsen override respects user thermostat and tau_t=10.0 fs
    prod_ber = get_production_config("4fs", shell_radius=25.0, hmr_mass=3.024, thermostat="berendsen")
    assert prod_ber.params.thermostat == "berendsen"
    assert prod_ber.params.bath_coupling == 10.0
    assert prod_ber.params.excluded_thermostat == "none"
    assert prod_ber.params.verlet_skin is None
    assert prod_ber.params.lincs_tol == pytest.approx(1e-4)

    # 2fs and 3fs production default to CSVR (tau_t=100 fs) without 4fs skin/LINCS overrides
    for ts, hmr in (("2fs", 0.0), ("3fs", 2.5)):
        prod_other = get_production_config(ts, shell_radius=25.0, hmr_mass=hmr)
        assert prod_other.params.thermostat == "csvr"
        assert prod_other.params.bath_coupling == 100.0
        assert prod_other.params.verlet_skin is None
        assert prod_other.params.lincs_tol is None


# ---------------------------------------------------------------------------
# 3. Pipeline wiring: QligFEP, QresFEP, QABFESetup
# ---------------------------------------------------------------------------


def test_qligfep_4fs_writes_2fs_eq5_and_csvr_verlet_lincs_prod(tmp_path: Path):
    ql = QligFEP(
        lig1="ligA",
        lig2="ligB",
        FF="AMBER14sb",
        system="water",
        cluster="ILF",
        timestep="4fs",
        hmr_mass=3.024,
        fast_nonbond="on",
        random_state=42,
    )
    ql.atomoffset = 0
    inputdir = tmp_path / "ql_4fs"
    inputdir.mkdir(parents=True)
    lambdas = ["1.000", "0.500", "0.000"]
    ql.write_md_files(lambdas, str(inputdir), lig_size1=10, lig_size2=10, overlapping_atoms=[[1, 11]])

    eq5 = _kv_map((inputdir / "eq5.inp").read_text())
    assert eq5["stepsize"] == "2.0"
    assert eq5["non_bond"] == "25"
    assert eq5["bath_coupling"] == "10.0"
    assert "excluded_thermostat" not in eq5

    seeds = []
    for p in sorted(inputdir.glob("md_*.inp")):
        kv = _kv_map(p.read_text())
        assert kv["stepsize"] == "4.0"
        assert kv["thermostat"] == "csvr"
        assert kv["bath_coupling"] == "100.0"
        assert kv["excluded_thermostat"] == "separate"
        assert "verlet_skin" not in kv
        assert float(kv["lincs_tol"]) == pytest.approx(1e-4)
        seeds.append(int(kv["random_seed"]))
    assert len(set(seeds)) == len(lambdas)


def test_qresfep_4fs_writes_2fs_eq5_and_csvr_verlet_lincs_prod(tmp_path: Path):
    qr = QresFEP(
        mutation="SER242ALA",
        chain="R",
        system="water",
        force_field="AMBER14sb",
        cluster="ILF",
        timestep="4fs",
        hmr_mass=3.024,
        fast_nonbond="on",
        replicates=1,
        workdir=tmp_path,
    )
    qr.inputfiles.mkdir(parents=True)
    qr.pdb = {1: []}
    qr.q_position = 1
    qr.atom_ids = {}
    qr.radius = 25.0
    qr.shell_radius = 25.0
    qr.write_equilibration()
    qr.write_production()

    eq5 = _kv_map((qr.inputfiles / "eq5.inp").read_text())
    assert eq5["stepsize"] == "2.0"
    assert eq5["non_bond"] == "25"
    assert eq5["bath_coupling"] == "10.0"

    md_files = sorted(qr.inputfiles.glob("md_*.inp"))
    assert md_files
    kv = _kv_map(md_files[0].read_text())
    assert kv["stepsize"] == "4.0"
    assert kv["thermostat"] == "csvr"
    assert kv["bath_coupling"] == "100.0"
    assert kv["excluded_thermostat"] == "separate"
    assert "verlet_skin" not in kv
    assert float(kv["lincs_tol"]) == pytest.approx(1e-4)
    assert "random_seed" in kv


def test_qabfe_4fs_defaults_and_explicit_lincs_verlet_overrides(tmp_path: Path):
    assert resolve_eq_stage_md_params("4fs", 5) == (2.0, 10.0, 25)
    assert resolve_eq_stage_md_params("4fs", 5, thermostat="csvr") == (2.0, 100.0, 25)

    with pytest.raises(ValueError, match="verlet_skin"):
        QABFEConfig(ligand_sdf=TYK2_LIG, out_dir=tmp_path / "bad", verlet_skin=-0.2)
    with pytest.raises(ValueError, match="lincs_max_iter"):
        QABFEConfig(ligand_sdf=TYK2_LIG, out_dir=tmp_path / "bad2", lincs_iter=4, lincs_max_iter=2)

    assert TYK2_LIG.is_file(), f"Missing fixture: {TYK2_LIG}"

    out_override = tmp_path / "qabfe_override"
    QABFESetup(
        QABFEConfig(
            ligand_sdf=TYK2_LIG,
            out_dir=out_override,
            mode="hydration",
            timestep="4fs",
            hmr_mass=3.024,
            fast_nonbond="on",
            lincs_order=6,
            lincs_iter=2,
            lincs_max_iter=8,
            lincs_tol=1e-5,
            verlet_skin=0.5,
            smoke=True,
            dry_run=True,
            run_pb=False,
        )
    ).run()
    md_inp = sorted((out_override / "water" / "1.elec" / "inputfiles").glob("md_*.inp"))[0]
    kv = _kv_map(md_inp.read_text())
    assert kv["thermostat"] == "csvr"
    assert kv["bath_coupling"] == "100.0"
    assert kv["lincs_order"] == "6"
    assert kv["lincs_iter"] == "2"
    assert kv["lincs_max_iter"] == "8"
    assert float(kv["lincs_tol"]) == pytest.approx(1e-5)
    assert kv["verlet_skin"] == "0.5"


def test_qligfep_write_qprep_forwards_hmr_mass_for_3fs_and_4fs(tmp_path: Path):
    """QligFEP.write_qprep must pass hmr_mass to get_production_config for 3fs/4fs."""
    for ts, hmr in (("3fs", 2.5), ("4fs", 3.024)):
        wdir = tmp_path / ts
        wdir.mkdir(parents=True)
        merged_pdb = wdir / "ligA_ligB.pdb"
        merged_pdb.write_text(
            "ATOM      1  C1  LIG     1       0.000   0.000   0.000  1.00  0.00           C\n"
            "ATOM      2  C1  LID     2       0.500   0.000   0.000  1.00  0.00           C\n"
            "END\n"
        )
        ql = QligFEP(
            lig1="ligA",
            lig2="ligB",
            FF="AMBER14sb",
            system="water",
            cluster="ILF",
            timestep=ts,
            hmr_mass=hmr,
            hmr_qatoms=True,
            thermostat="csvr",
            tau_t=100.0,
        )
        ql.pdb_fname = "ligA_ligB.pdb"
        ql.merged_prm = "ligA_ligB.prm"
        ql.merged_lib = "ligA_ligB.lib"
        ql._get_cog_from_water = lambda _wdir: [0.0, 0.0, 0.0]
        ql.write_qprep(str(wdir))
        assert (wdir / "qprep.inp").is_file()
