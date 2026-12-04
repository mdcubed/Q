"""Regression tests for Phase 4 QligFEP / QresFEP / Analysis / SLURM template fixes."""

from __future__ import annotations

import json
import math
import subprocess
from pathlib import Path

import numpy as np
import pytest

from QligFEP.analyze_fhe import analyze_fhe
from QligFEP.templates import (
    MDParameters,
    get_equilibration_configs,
    get_neq_endpoint_config,
    get_production_config,
    get_resfep_equilibration_configs,
    render_md_input,
)
from QligFEP.templates.run_local import LocalRunConfig, render_local_run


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
# AUD-001: templates + CLIs + pipelines support 4fs, hmr_mass, fast_nonbond, nb_precision
# ---------------------------------------------------------------------------


def test_templates_preserve_2fs_defaults_and_support_4fs_hmr_cpu_opt():
    eq_default = get_equilibration_configs("2fs", shell_radius=25)
    prod_default = get_production_config("2fs", shell_radius=25)
    rendered = render_md_input(
        prod_default.params,
        lambda1="0.500",
        lambda2="0.500",
        trajectory_file=None,
        final_file="md.re",
    )
    assert "hmr_mass" not in rendered
    assert "hmr_qatoms" not in rendered
    assert "fast_nonbond" not in rendered
    assert "nb_precision" not in rendered
    assert "excluded_thermostat" not in rendered
    assert eq_default[1].params.stepsize == 2.0

    with pytest.raises(ValueError, match="hmr_mass > 0.0"):
        get_equilibration_configs("4fs", shell_radius=25, hmr_mass=0.0)
    with pytest.raises(ValueError, match="hmr_mass > 0.0"):
        get_production_config("4fs", shell_radius=25, hmr_mass=0.0)
    with pytest.raises(ValueError, match="hmr_mass > 0.0"):
        get_neq_endpoint_config("4fs", shell_radius=25, steps=1000, hmr_mass=0.0)
    with pytest.raises(ValueError, match="hmr_mass > 0.0"):
        get_resfep_equilibration_configs("4fs", shell_radius=25, hmr_mass=0.0)

    eq_4fs = get_equilibration_configs("4fs", shell_radius=25, hmr_mass=3.024, fast_nonbond="on")
    assert [s.params.stepsize for s in eq_4fs] == [0.1, 1.0, 2.0, 2.0, 2.0]
    assert [s.params.bath_coupling for s in eq_4fs] == [0.2, 2.0, 2.0, 2.0, 10.0]
    assert [s.params.interval_non_bond for s in eq_4fs] == [25, 25, 25, 25, 25]
    assert eq_4fs[0].params.constrain_hydrogens is False
    for stage in eq_4fs:
        assert stage.params.hmr_mass == 3.024
        assert stage.params.hmr_qatoms is False
        assert stage.params.fast_nonbond == "on"
        assert stage.params.nb_precision is None
    for stage in eq_4fs[1:]:
        assert stage.params.constrain_hydrogens is True

    eq_3fs = get_equilibration_configs("3fs", shell_radius=25, hmr_mass=2.5, fast_nonbond="on")
    assert [s.params.stepsize for s in eq_3fs] == [0.1, 1.0, 2.0, 2.0, 3.0]
    assert [s.params.bath_coupling for s in eq_3fs] == [0.2, 2.0, 2.0, 2.0, 10.0]
    assert [s.params.interval_non_bond for s in eq_3fs] == [25, 25, 25, 25, 16]
    assert eq_3fs[4].params.steps == 33333
    assert eq_3fs[4].params.hmr_qatoms is False
    prod_3fs = get_production_config("3fs", shell_radius=25, hmr_mass=2.5, fast_nonbond="on")
    assert prod_3fs.params.steps == 3333
    assert prod_3fs.params.stepsize == 3.0
    assert prod_3fs.params.interval_non_bond == 16
    assert prod_3fs.params.hmr_qatoms is False
    neq_3fs = get_neq_endpoint_config("3fs", shell_radius=25, steps=33333, hmr_mass=2.5, fast_nonbond="on")
    assert neq_3fs.stepsize == 3.0
    assert neq_3fs.interval_non_bond == 16
    assert neq_3fs.hmr_qatoms is False
    resfep_eq_3fs = get_resfep_equilibration_configs("3fs", shell_radius=25, hmr_mass=2.5, fast_nonbond="on")
    assert resfep_eq_3fs[4].params.stepsize == 3.0
    assert resfep_eq_3fs[4].params.steps == 33333
    assert resfep_eq_3fs[4].params.interval_non_bond == 16
    assert resfep_eq_3fs[4].params.hmr_qatoms is False

    prod_4fs = get_production_config("4fs", shell_radius=25, hmr_mass=3.024, fast_nonbond="on")
    prod_text = render_md_input(
        prod_4fs.params,
        lambda1="0.500",
        lambda2="0.500",
        trajectory_file=None,
        final_file="md.re",
    )
    kv = _kv_map(prod_text)
    assert kv["stepsize"] == "4.0"
    assert kv["thermostat"] == "csvr"
    assert kv["bath_coupling"] == "100.0"
    assert kv["constrain_hydrogens"] == "on"
    assert kv["excluded_thermostat"] == "separate"
    assert "verlet_skin" not in kv
    assert kv["lincs_tol"] == "0.0001"
    assert kv["hmr_mass"] == "3.024"
    assert "hmr_qatoms" not in kv
    assert kv["fast_nonbond"] == "on"
    assert "nb_precision" not in kv
    assert kv["non_bond"] == "12"

    # Explicit opt-in hmr_qatoms=True emits hmr_qatoms on
    prod_4fs_optin = get_production_config("4fs", shell_radius=25, hmr_mass=3.024, hmr_qatoms=True, fast_nonbond="on")
    assert prod_4fs_optin.params.hmr_qatoms is True
    kv_optin = _kv_map(
        render_md_input(
            prod_4fs_optin.params,
            lambda1="0.500",
            lambda2="0.500",
            trajectory_file=None,
            final_file="md.re",
        )
    )
    assert kv_optin["hmr_qatoms"] == "on"

    # eq1..eq4 at <= 2.0 fs omit excluded_thermostat; eq5 at > 2.0 fs emits none.
    for stage in eq_3fs[:4]:
        stage_kv = _kv_map(
            render_md_input(stage.params, lambda1="0.500", lambda2="0.500", trajectory_file=None, final_file="eq.re")
        )
        assert "excluded_thermostat" not in stage_kv
    eq5_3fs_kv = _kv_map(
        render_md_input(eq_3fs[4].params, lambda1="0.500", lambda2="0.500", trajectory_file=None, final_file="eq5.re")
    )
    assert eq5_3fs_kv["excluded_thermostat"] == "none"

    neq_4fs = get_neq_endpoint_config("4fs", shell_radius=25, steps=2500, hmr_mass=3.024, fast_nonbond="off")
    assert neq_4fs.stepsize == 4.0
    assert neq_4fs.interval_non_bond == 12
    assert neq_4fs.fast_nonbond == "off"
    assert neq_4fs.nb_precision is None

    resfep_eq_4fs = get_resfep_equilibration_configs("4fs", shell_radius=25, hmr_mass=3.024, fast_nonbond="on")
    assert resfep_eq_4fs[4].params.stepsize == 2.0
    assert resfep_eq_4fs[4].params.constrain_hydrogens is True
    assert resfep_eq_4fs[4].params.interval_non_bond == 25


def test_part_c_clis_and_pipelines_accept_4fs_hmr_cpu_opt(monkeypatch):
    from QligFEP.CLI import parser_base, qresfep_cli, setupFEP, setup_resfep_cli
    from QligFEP.pipeline import qligfep_setup, qresfep_setup

    monkeypatch.setattr(
        "sys.argv",
        [
            "qligfep",
            "-l1", "a", "-l2", "b", "-FF", "AMBER14sb", "-s", "water", "-c", "ILF",
            "-ts", "4fs", "--hmr-mass", "3.024", "--fast-nonbond", "on", "--nb-precision", "double",
        ],
    )
    ql_args = parser_base.parse_arguments("QligFEP")
    assert (ql_args.timestep, ql_args.hmr_mass, ql_args.fast_nonbond, ql_args.nb_precision) == (
        "4fs", 3.024, "on", "double"
    )

    cmd = setupFEP.create_call(
        lig1="a", lig2="b", FF="AMBER14sb", system="water", cluster="ILF",
        replicates="5", sampling="sigmoidal", sphereradius="25", start="0.5",
        windows="50", temperature="298", timestep="4fs", rest="heavyatom_p",
        dr_force=0.5, log="info", hmr_mass=3.024, fast_nonbond="on", nb_precision="double",
    )
    assert "-ts 4fs" in cmd
    assert "--hmr-mass 3.024" in cmd
    assert "--fast-nonbond on" in cmd
    assert "--nb-precision double" in cmd

    monkeypatch.setattr(
        "sys.argv",
        [
            "qresfep", "-m", "SER242ALA", "-mc", "A", "-S", "protein", "-c", "ILF",
            "-ts", "4fs", "--hmr-mass", "3.024", "--fast-nonbond", "on", "--nb-precision", "mixed",
        ],
    )
    qr_args = qresfep_cli.parse_arguments()
    assert (qr_args.timestep, qr_args.hmr_mass, qr_args.fast_nonbond, qr_args.nb_precision) == (
        "4fs", 3.024, "on", "mixed"
    )

    monkeypatch.setattr(
        "sys.argv",
        [
            "setup_resFEP", "-i", "prot.pdb", "-m", "SER242ALA", "-mc", "A", "-c", "ILF",
            "-ts", "4fs", "--hmr-mass", "3.024", "--fast-nonbond", "on", "--nb-precision", "double",
        ],
    )
    sr_args = setup_resfep_cli.parse_arguments()
    opts = setup_resfep_cli._qresfep_options(sr_args)
    assert "--hmr-mass" in opts and "3.024" in opts
    assert "--fast-nonbond" in opts and "double" in opts

    monkeypatch.setattr(
        "sys.argv",
        [
            "qligfep_setup", "--system", "s.pdb", "--ligands", "l.sdf", "--out", "out",
            "-c", "ILF", "--timestep", "4fs", "--hmr-mass", "3.024", "--fast-nonbond", "on",
            "--nb-precision", "double",
        ],
    )
    qs_args = qligfep_setup.parser().parse_args()
    assert (qs_args.timestep, qs_args.hmr_mass, qs_args.fast_nonbond, qs_args.nb_precision) == (
        "4fs", 3.024, "on", "double"
    )

    qrs_args = qresfep_setup.parse_args(
        [
            "--system", "s.pdb", "--mutations", "S242A", "--chain", "R", "--ff", "AMBER14sb",
            "-c", "ILF", "--out", "out", "--timestep", "4fs", "--hmr-mass", "3.024",
            "--fast-nonbond", "on", "--nb-precision", "double",
        ]
    )
    opts_pipe = qresfep_setup.resfep_options(qrs_args, "4fs", [0.0, 0.0, 0.0])
    assert "--hmr-mass" in opts_pipe and "3.024" in opts_pipe
    assert "--fast-nonbond" in opts_pipe and "--nb-precision" in opts_pipe


# ---------------------------------------------------------------------------
# AUD-014 + AUD-030: QresFEP S242A AMBER14sb standard softcore + tripeptide density
# ---------------------------------------------------------------------------


def test_qresfep_amber14sb_s242a_standard_works_and_tripeptide_density_ignores_lipids(tmp_path):
    from QligFEP.qresfep import MutationError, QresFEP

    run = QresFEP(
        mutation="SER242ALA",
        chain="R",
        system="tripeptide",
        force_field="AMBER14sb",
        cluster="ILF_SERIAL",
        timestep="4fs",
        hmr_mass=3.024,
        fast_nonbond="on",
        softcore_method="standard",
        replicates=1,
        workdir=tmp_path,
    )
    run.inputfiles.mkdir(parents=True)
    run.write_hybrid_lib()
    run.pdb = {1: []}
    run.q_position = 1
    run.atom_ids = {}
    fep1 = run._render_fep_file(True, ["CX  1.908  0.0  0.1094  1.908  0.0547  12.01\n"])
    assert "softcore_use_max_potential on" in fep1

    # Tripeptide leg must not inherit membrane lipid density from protein.pdb (AUD-030)
    protein_pdb = tmp_path / "protein_processed.pdb"
    protein_pdb.write_text(
        "ATOM      1  C11 POP A   1       0.000   0.000   0.000  1.00  0.00           C\n"
        "ATOM      2  O12 POP A   1       1.000   0.000   0.000  1.00  0.00           O\n"
    )
    run.protein_pdb = protein_pdb
    run.center = [0.0, 0.0, 0.0]
    run.radius = 25.0
    run.shell_radius = 25.0
    run.prm_name = "AMBER14sb_merged.prm"
    run.hybrid_lib_name = "S2A.lib"
    run.ff_lib_name = "AMBER14sb.lib"
    run.write_qprep()
    assert "set solute_density 0.05794" in (run.inputfiles / "qprep.inp").read_text()

    # P1.1: Nonlinear softcore succeeds on AMBER14sb neutral S242A (CA/HA charge mismatch)
    # with shared backbone un-softcored (0, 0) and perstate_born_correction on.
    run_nl = QresFEP(
        mutation="SER242ALA",
        chain="R",
        system="protein",
        force_field="AMBER14sb",
        cluster="ILF",
        softcore_method="gapsys",
        replicates=1,
        workdir=tmp_path / "nl",
    )
    run_nl.inputfiles.mkdir(parents=True)
    run_nl.write_hybrid_lib()
    run_nl.pdb = {1: []}
    run_nl.q_position = 1
    run_nl.atom_ids = {}
    from QligFEP.IO import get_force_field_paths, read_prm
    vdw_amber = read_prm([str(get_force_field_paths("AMBER14sb")[1])])["[atom_types]"]
    fep_nl = run_nl._render_fep_file(True, vdw_amber)
    assert "softcore_method gapsys" in fep_nl
    assert run_nl._is_charge_changing_nonlinear() is True
    sc_lines = [ln.split() for ln in fep_nl.split("[softcore]")[1].split("[excluded_pairs]")[0].splitlines() if ln.strip()]
    atom_names = [entry.split()[1] for entry in run_nl.merged_lib["[atoms]"]]
    for name, sc in zip(atom_names, sc_lines):
        if name in run_nl.backbone:
            assert (sc[1], sc[2]) == ("0", "0")


# ---------------------------------------------------------------------------
# AUD-015: QligFEP write_qprep cysbond filtering after reindex
# ---------------------------------------------------------------------------


def test_qligfep_write_qprep_filters_cysbonds_using_reindexed_residues(tmp_path, monkeypatch):
    from QligFEP.qligfep import QligFEP

    monkeypatch.chdir(tmp_path)
    protein_pdb = tmp_path / "protein.pdb"
    # Non-1-based residue numbers (100, 110) outside radius 10 around (0, 0, 0)
    protein_pdb.write_text(
        "ATOM      1  N   CYX A 100      20.000   0.000   0.000  1.00  0.00           N\n"
        "ATOM      2  SG  CYX A 100      20.000   0.000   1.000  1.00  0.00           S\n"
        "ATOM      3  N   CYX A 110      20.000   0.000   3.000  1.00  0.00           N\n"
        "ATOM      4  SG  CYX A 110      20.000   0.000   3.020  1.00  0.00           S\n"
        "END\n"
    )
    water_pdb = tmp_path / "water.pdb"
    water_pdb.write_text("TITLE 0.000 0.000 0.000\n")

    run = QligFEP("a", "b", "AMBER14sb", "protein", cluster="ILF", sphereradius="10", cysbond="auto")
    writedir = tmp_path / "FEP_a_b" / "inputfiles"
    writedir.mkdir(parents=True)
    (writedir / "water.pdb").write_text("10.0 SPHERE\n")
    (writedir / "a_b.pdb").write_text(protein_pdb.read_text())

    run.write_qprep(str(writedir))
    qprep_inp = (writedir / "qprep.inp").read_text()
    assert "addbond" not in qprep_inp


# ---------------------------------------------------------------------------
# AUD-016: templates/run_local.py portable sed & OMP_NUM_THREADS=1
# ---------------------------------------------------------------------------


def test_render_local_run_is_linux_portable_and_sets_omp(tmp_path):
    cfg = LocalRunConfig(
        qdyn_path="/bin/true",
        qfep_path="/bin/true",
        use_mpi=False,
        ntasks=1,
        temperatures=["298"],
        seeds=[42],
        eq_files=["eq1"],
        md_files=["md_1000_0000"],
        fep_files=["FEP1.fep"],
        final_md_restart="md_0000_1000.re",
        cleanup_patterns=None,
    )
    script = render_local_run(cfg)
    assert 'sed -i ""' not in script
    assert "export OMP_NUM_THREADS=1" in script

    script_path = tmp_path / "runLOCAL.sh"
    script_path.write_text(script)
    subprocess.run(["bash", "-n", str(script_path)], check=True)

    # Execute the sed substitution snippet directly to confirm GNU/BSD sed portability
    eq1 = tmp_path / "eq1.inp"
    eq1.write_text("random_seed SEED_VAR\ntemperature T_VAR\nfep FEP_VAR\n")
    subprocess.run(
        [
            "bash",
            "-c",
            (
                'seed=42; temperature=298; fepfile=FEP1.fep; '
                'sed "s/SEED_VAR/$seed/" eq1.inp > eq1.inp.tmp && mv eq1.inp.tmp eq1.inp; '
                'for inp in *.inp; do '
                'sed -e "s/T_VAR/$temperature/" -e "s/FEP_VAR/$fepfile/" "$inp" > "$inp.tmp" && mv "$inp.tmp" "$inp"; '
                'done'
            ),
        ],
        cwd=tmp_path,
        check=True,
    )
    assert eq1.read_text() == "random_seed 42\ntemperature 298\nfep FEP1.fep\n"


# ---------------------------------------------------------------------------
# AUD-017, AUD-018, AUD-019, AUD-035: SLURM scripts, multi-T, ILF_SERIAL, no stale globs
# ---------------------------------------------------------------------------


def test_slurm_scripts_multi_t_ilf_serial_and_no_stale_globs(tmp_path, monkeypatch):
    from QligFEP.qligfep import QligFEP
    from QligFEP.qresfep import QresFEP

    monkeypatch.chdir(tmp_path)
    run = QligFEP(
        "a", "b", "AMBER14sb", "water", cluster="ILF_SERIAL",
        temperature="298,310", replicates="3", random_state=42,
        timestep="4fs", hmr_mass=3.024, fast_nonbond="on",
    )
    run.write_dir = str(tmp_path / "FEP_a_b")
    inputdir = Path(run.write_dir) / "inputfiles"
    inputdir.mkdir(parents=True)

    # Plant a stale md_*.inp that must NOT appear in the generated run script (AUD-035)
    (inputdir / "md_9999_9999.inp").write_text("stale")
    lambdas = ["1.000", "0.500", "0.000"]
    files = run.write_md_files(lambdas, str(inputdir), 2, 2, [])
    run.write_runfile(str(inputdir), files)
    run.write_submitfile(run.write_dir)
    run.write_qfep("3", lambdas)  # must not raise on "298,310" (AUD-018)

    script_path = inputdir / "runILF_SERIAL.sh"
    script = script_path.read_text()
    subprocess.run(["bash", "-n", str(script_path)], check=True)
    assert "$SOURCE" not in script
    assert 'workdir="${SLURM_SUBMIT_DIR%/inputfiles}"' in script
    # Verify runtime resolution stays accurate even if FEP_* is moved after generation (AUD-038)
    probe_dir = tmp_path / 'moved_leg' / 'FEP_a_b'
    (probe_dir / 'inputfiles').mkdir(parents=True)
    snippet = '\n'.join(l for l in script.splitlines()[:28] if not l.startswith('#SBATCH'))
    probe_hdr = probe_dir / 'inputfiles' / 'header.sh'
    probe_hdr.write_text(snippet + '\necho "$workdir"\n')
    for submit_dir in (str(probe_dir), str(probe_dir / 'inputfiles'), ''):
        env_sub = {'PATH': '/usr/bin:/bin', 'SLURM_SUBMIT_DIR': submit_dir}
        res = subprocess.run(
            ['bash', str(probe_hdr)],
            cwd=tmp_path,
            env=env_sub,
            check=True, capture_output=True, text=True,
        )
        assert Path(res.stdout.strip().splitlines()[-1]).resolve() == probe_dir.resolve()
    assert "export OMP_NUM_THREADS=1" in script
    assert "#SBATCH --array=1-6" in script
    assert "temperatures=(298 310)" in script
    assert "time $qdyn" in script and "time mpirun" not in script
    assert "[ $? -eq 124 ]" not in script
    assert "md_9999_9999" not in script
    assert script.index("incomplete=") < script.index("qfep < qfep.inp")

    submit_path = Path(run.write_dir) / "FEP_submit.sh"
    submit = submit_path.read_text()
    subprocess.run(["bash", "-n", str(submit_path)], check=True)
    assert "$SOURCE" not in submit
    assert "$wrkdir" not in submit
    assert "BASH_SOURCE[0]" in submit

    # QligFEP NEQ multi-T script checks
    neq_run = QligFEP(
        "a", "b", "AMBER14sb", "water", cluster="ILF",
        temperature="298,310", replicates="2", neq=True,
    )
    neq_dir = tmp_path / "FEP_neq" / "inputfiles"
    neq_dir.mkdir(parents=True)
    neq_run.write_neq_runfile(str(neq_dir), [])
    neq_script = (neq_dir / "runILF.sh").read_text()
    subprocess.run(["bash", "-n", str(neq_dir / "runILF.sh")], check=True)
    assert "$SOURCE" not in neq_script
    assert "export OMP_NUM_THREADS=1" in neq_script
    assert "#SBATCH --array=1-4" in neq_script
    assert "temperatures=(298 310)" in neq_script
    assert "Temperature index ($temp_idx) out of bounds" in neq_script

    # QresFEP ILF_SERIAL script checks
    qres = QresFEP(
        mutation="SER242ALA", chain="R", system="protein", force_field="AMBER14sb",
        cluster="ILF_SERIAL", replicates=2, workdir=tmp_path / "res",
    )
    qres.inputfiles.mkdir(parents=True)
    qres.write_runfile([["md_1_1000_0000"], ["md_2_1000_0000"]])
    res_script = (qres.inputfiles / "runILF_SERIAL.sh").read_text()
    subprocess.run(["bash", "-n", str(qres.inputfiles / "runILF_SERIAL.sh")], check=True)
    assert "$SOURCE" not in res_script
    assert "export OMP_NUM_THREADS=1" in res_script
    assert "time $qdyn" in res_script and "time mpirun" not in res_script


# ---------------------------------------------------------------------------
# AUD-029: nonlinear_softcore_activation charge check + Delta Q guard + NEQ restraints
# ---------------------------------------------------------------------------


def test_qligfep_softcore_charge_awareness_and_neq_restraints(tmp_path, monkeypatch):
    from QligFEP.qligfep import QligFEP, nonlinear_softcore_activation

    # Zero-LJ & zero-charge non-DUM atom must NOT be activated (would crash qdyn)
    flags = nonlinear_softcore_activation(
        [(1, "HO", "DUM"), (2, "HO", "DUM"), (3, "C", "HO")],
        zero_lj_types={"DUM", "HO"},
        charges=[(1, 0.0, 0.0), (2, 0.42, 0.0), (3, -0.1, 0.42)],
    )
    assert flags == {1: (0, 0), 2: (1, 0), 3: (1, 0)}

    # Charge-changing nonlinear FEP in QligFEP (Track F6) enables per-state Born correction
    run = QligFEP("a", "b", "AMBER14sb", "water", cluster="ILF", softcore_method="gapsys")
    monkeypatch.setattr("QligFEP.qligfep.read_pdb_to_dataframe", lambda _: __import__("pandas").DataFrame({"residue_name": ["LIG"]}))
    run.write_FEP_file(
        [(1, "1.0", "0.0")],
        [(1, "C", "DUM")],
        ["C 1.9 0.1 0 0 1.9 0.05 12.01"],
        str(tmp_path),
        1,
        0,
        softcore_method="gapsys",
    )
    assert run._charge_changing_nonlinear is True
    assert run._requires_perstate_born() is True
    finalized = run._finalize_md_input("[solvent]\npolarization_force 20.0\n")
    assert "perstate_born_correction  on" in finalized
    assert "charge_correction         off" in finalized
    assert "softcore_method gapsys" in (tmp_path / "FEP1.fep").read_text()

    # NEQ receives wall_restraints and cw_restraint
    neq_run = QligFEP("a", "b", "AMBER14sb", "water", cluster="ILF", neq=True)
    neq_run.counter_water_atoms = [{"topology_indices": [10, 11, 12], "qatoms": []}]
    neq_dir = tmp_path / "neq_inps"
    neq_dir.mkdir()
    neq_run.write_MD_neq(str(neq_dir), 2, 2, [], wall_restraints="10 12 20.0 1.0 0 0 0")
    for fname in ("eq1.inp", "relax_0.inp", "eq6_1.inp", "neq_0.inp"):
        text = (neq_dir / fname).read_text()
        assert "10 12 20.0 1.0 0 0 0" in text
        assert "10     10      1.0 0  0" in text


# ---------------------------------------------------------------------------
# AUD-031: analyze_FEP sample SEM + non-contiguous replicates; analyze_fhe BAR SEM
# ---------------------------------------------------------------------------


def test_analyze_fep_sample_sem_and_noncontiguous_replicates(tmp_path, monkeypatch):
    from QligFEP.analyze_FEP import FepReader
    from QligFEP.analyze_fhe import write_results

    monkeypatch.chdir(tmp_path)
    # Non-contiguous replicates 1 and 3 (replicate 2 absent), replicate 3 has FAILED.log
    for rep, val in ((1, 2.0), (2, 4.0), (3, 999.0)):
        rdir = tmp_path / f"water/FEP_a_b/FEP1/298/{rep}"
        rdir.mkdir(parents=True)
        if rep == 3:
            (rdir / "FAILED.log").write_text("crashed")
            (rdir / "FEP1.fep").write_text("[FEP]\nsoftcore_method gapsys\n")
            continue
        write_results(
            {
                "format": "Q_FOREIGN_WORKS_V2",
                "temperature_K": 298.0,
                "total_delta_g_kcal": val,
                "poor_windows": 0,
                "adjacent": [{"delta_g_kcal": val}],
            },
            rdir / "foreign_bar",
        )
    # Remove replicate 2's parent and move rep 2 -> rep 4 so IDs are non-contiguous: 1, 3, 4
    (tmp_path / "water/FEP_a_b/FEP1/298/2").rename(tmp_path / "water/FEP_a_b/FEP1/298/4")

    mapping = tmp_path / "mapping.json"
    mapping.write_text(json.dumps({"edges": [{"from": "a", "to": "b"}]}))
    reader = FepReader("water", "test", str(mapping), n_lambdas=2)
    reader.read_perturbations(add_run_data=False)

    res = reader.data["water"]["FEP_a_b"]["FEP_result"]["dGbar"]
    assert res["avg"] == pytest.approx(3.0)
    # Valid values are [2.0, 4.0]: sample std = sqrt(2), SEM = sqrt(2)/sqrt(2) = 1.0
    assert res["std"] == pytest.approx(math.sqrt(2.0))
    assert res["sem"] == pytest.approx(1.0)


def test_analyze_fhe_reports_bar_sem_and_skip_fraction(tmp_path):
    s0 = tmp_path / "a.fhe"
    s1 = tmp_path / "b.fhe"
    rng = np.random.default_rng(7)
    w0 = 2.0 + 0.3 * rng.standard_normal(40)
    w1 = -2.0 + 0.3 * rng.standard_normal(40)

    def _emit(path: Path, l1: float, l2: float, col0: np.ndarray, col1: np.ndarray):
        lines = [
            "# Q_FOREIGN_WORKS_V2",
            "# units kcal/mol",
            "# method gapsys",
            "# target_state2_weights 0.0000000 1.0000000",
        ]
        for idx, (a, b) in enumerate(zip(col0, col1), start=1):
            lines.append(f"{idx:10d} {l1:10.7f} {l2:10.7f} {a:24.16e} {b:24.16e}")
        path.write_text("\n".join(lines) + "\n")

    _emit(s0, 1.0, 0.0, np.zeros_like(w0), w0)
    _emit(s1, 0.0, 1.0, w1, np.zeros_like(w1))

    res = analyze_fhe([s0, s1], skip_fraction=0.25, temperature=298.0)
    assert res["adjacent"][0]["frames"] == 30
    assert res["total_delta_g_sem_kcal"] > 0.0
    assert res["adjacent"][0]["delta_g_sem_kcal"] == pytest.approx(res["total_delta_g_sem_kcal"])


def test_aud037_qresfep_allows_hybrid_dualtop_charge_while_io_strict_by_default(tmp_path, monkeypatch):
    import pytest
    from QligFEP.IO import QprepError, qprep_error_check
    from QligFEP.qresfep import QresFEP

    qprep_out = tmp_path / "qprep.out"
    qprep_out.write_text("total charge of not excluded:   2.14\n")
    with pytest.raises(QprepError, match="Non-integral included-system charge"):
        qprep_error_check(qprep_out, "AMBER14sb")
    qprep_error_check(qprep_out, "AMBER14sb", allow_fractional_charge=True)

    qres = QresFEP(
        mutation="ASN55GLY", chain="A", system="protein", force_field="AMBER14sb",
        cluster="ILF_SERIAL", replicates=1, workdir=tmp_path / "t4l",
    )
    qres.inputfiles.mkdir(parents=True)
    calls = []
    monkeypatch.setattr("QligFEP.qresfep.QresFEP._read_topology_atom_ids", lambda self: None)
    monkeypatch.setattr("QligFEP.qresfep.QresFEP._read_topology_size", lambda self: None)
    monkeypatch.setattr(
        "QligFEP.qresfep.run_qprep",
        lambda *a, **kw: calls.append(kw.get("allow_fractional_charge", False)),
    )
    qres._run_qprep("probe.inp", "probe.out")
    qres.run_qprep()
    assert calls == [False, True]
