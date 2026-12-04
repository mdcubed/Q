"""Tests for ILFGrid /scratch staging, output compaction, archived log checking, and qfep_compact."""

from __future__ import annotations

import gzip
import importlib.util
import os
import re
import subprocess
import tarfile
from pathlib import Path

from QligFEP.pipeline.compact import compact_tree
from QligFEP.pipeline.compact import main_exe as compact_main
from QligFEP.pipeline.workflow import check_record as q_check_record
from QligFEP.qabfe.neq import QNEQABFEConfig, QNEQABFESetup
from QligFEP.qabfe.setup import QABFEConfig, QABFESetup
from QligFEP.qligfep import QligFEP
from QligFEP.qresfep import QresFEP
from QligFEP.settings.settings import CLUSTER_DICT, ILF, ILF_SERIAL

_SHARED_WORKFLOW_PATH = Path(
    os.environ.get(
        "MDCUBED_SHARED_WORKFLOW",
        str(Path(__file__).resolve().parents[4] / "mdcubed_shared" / "scripts" / "qfep" / "common" / "submission" / "qligfep_workflow.py"),
    )
)


def _load_shared_workflow():
    if not _SHARED_WORKFLOW_PATH.is_file():
        return None
    spec = importlib.util.spec_from_file_location("mdcubed_shared_qligfep_workflow", _SHARED_WORKFLOW_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_cluster_settings_scratch_and_compaction_flags():
    for name in ("ILF", "ILF_SERIAL"):
        cfg = CLUSTER_DICT[name]
        assert cfg["SCRATCH_DIR"] == "/scratch"
        assert cfg["ARCHIVE_LOGS"] is True
        assert cfg["COMPACT_OUTPUTS"] is True

    assert ILF["SCRATCH_DIR"] == "/scratch"
    assert ILF_SERIAL["SCRATCH_DIR"] == "/scratch"

    for non_ilf in ("SNELLIUS", "CSB", "LOCAL", "LOCALP"):
        cfg = CLUSTER_DICT[non_ilf]
        assert not cfg.get("SCRATCH_DIR")
        assert not cfg.get("ARCHIVE_LOGS")
        assert not cfg.get("COMPACT_OUTPUTS")


def test_qabfe_eq_and_neq_scripts_syntax_and_scratch_directives(tmp_path):
    dummy_lib = tmp_path / "lig.lib"
    dummy_pdb = tmp_path / "lig.pdb"
    dummy_prm = tmp_path / "lig.prm"
    dummy_lib.write_text("{LIG}\n[atoms]\n 1 C1 C1 0.0\n")
    dummy_pdb.write_text("ATOM      1  C1  LIG A   1       0.000   0.000   0.000  1.00  0.00           C\nEND\n")
    dummy_prm.write_text("[atom_types]\n")
    for cluster, exp_scratch, exp_flag in (("ILF_SERIAL", "/scratch", "1"), ("SNELLIUS", "", "0")):
        stage_dir = tmp_path / f"abfe_eq_{cluster}" / "1.elec"
        (stage_dir / "inputfiles").mkdir(parents=True)
        cfg = QABFEConfig(
            mode="hydration",
            ligand_lib=dummy_lib,
            ligand_pdb=dummy_pdb,
            ligand_prm=dummy_prm,
            out_dir=stage_dir.parent,
            cluster=cluster,
            replicates=2,
            temperature=298.15,
            dry_run=True,
        )
        setup = QABFESetup(cfg)
        setup._write_run_script(
            stage_dir=stage_dir,
            leg_name="water",
            stage_kind="elec",
            eq_files=["eq1"],
            md_files=["md_01", "md_02"],
            bins={"QDYN": "qdyn=/bin/echo"},
            prev_stage_dir=None,
        )
        sh = stage_dir / f"run{cluster}.sh"
        txt = sh.read_text()
        assert f'SCRATCH_BASE="{exp_scratch}"' in txt
        assert f"ARCHIVE_LOGS={exp_flag}" in txt
        assert f"COMPACT_OUTPUTS={exp_flag}" in txt
        assert "#    EXPRESS LOG for jobid:" in txt
        subprocess.run(["bash", "-n", str(sh)], check=True)

    # NEQ scripts (eq + array)
    eq_dir = tmp_path / "neq_eq"
    sw_dir = tmp_path / "neq_sw"
    (eq_dir / "inputfiles").mkdir(parents=True)
    (sw_dir / "inputfiles").mkdir(parents=True)
    neq_cfg = QNEQABFEConfig(
        mode="hydration",
        ligand_lib=dummy_lib,
        ligand_pdb=dummy_pdb,
        ligand_prm=dummy_prm,
        out_dir=tmp_path / "neq_root",
        cluster="ILF_SERIAL",
        replicates=2,
        n_switches=3,
        dry_run=True,
    )
    neq_setup = QNEQABFESetup(neq_cfg)
    eq_sh = neq_setup._write_eq_run_script(eq_dir, "w_eq", ["eq1", "eq_prod"])
    sw_sh = neq_setup._write_neq_array_script(sw_dir, "water", "forward", eq_dir)
    for sh, expected_piece in ((eq_sh, "logs_eq_rep"), (sw_sh, "gzip -f switch.log")):
        txt = sh.read_text()
        assert 'SCRATCH_BASE="/scratch"' in txt
        assert "ARCHIVE_LOGS=1" in txt
        assert "COMPACT_OUTPUTS=1" in txt
        assert expected_piece in txt
        subprocess.run(["bash", "-n", str(sh)], check=True)


def test_qligfep_eq_neq_and_qresfep_script_syntax_and_scratch_vars(tmp_path):
    # QligFEP Eq + NEQ
    qlig = QligFEP(lig1="ligA", lig2="ligB", FF="AMBER14sb", system="water", cluster="ILF_SERIAL", replicates=2)
    eq_dir = tmp_path / "qlig_eq"
    eq_dir.mkdir()
    qlig.write_runfile(str(eq_dir), [["eq1.inp", "md_1000_0000.inp"], ["md_0000_1000.inp"]])
    eq_sh = eq_dir / "runILF_SERIAL.sh"
    eq_txt = eq_sh.read_text()
    assert 'QFEP_SCRATCH_BASE="/scratch"' in eq_txt
    assert "QFEP_ARCHIVE_LOGS=1" in eq_txt
    assert "QFEP_COMPACT_OUTPUTS=1" in eq_txt
    subprocess.run(["bash", "-n", str(eq_sh)], check=True)

    qlig_nonilf = QligFEP(lig1="ligA", lig2="ligB", FF="AMBER14sb", system="water", cluster="SNELLIUS", replicates=2)
    eq_non_dir = tmp_path / "qlig_snellius"
    eq_non_dir.mkdir()
    qlig_nonilf.write_runfile(str(eq_non_dir), [["eq1.inp", "md_1000_0000.inp"], ["md_0000_1000.inp"]])
    non_txt = (eq_non_dir / "runSNELLIUS.sh").read_text()
    assert 'QFEP_SCRATCH_BASE=""' in non_txt
    assert "QFEP_ARCHIVE_LOGS=0" in non_txt
    assert "QFEP_COMPACT_OUTPUTS=0" in non_txt

    neq_dir = tmp_path / "qlig_neq"
    neq_dir.mkdir()
    qlig_neq = QligFEP(lig1="ligA", lig2="ligB", FF="AMBER14sb", system="water", cluster="ILF", replicates=2, neq=True, neq_reps=2)
    qlig_neq.write_neq_runfile(str(neq_dir), [])
    neq_sh = neq_dir / "runILF.sh"
    neq_txt = neq_sh.read_text()
    assert 'QFEP_SCRATCH_BASE="/scratch"' in neq_txt
    assert "eq_logs_rep" in neq_txt
    subprocess.run(["bash", "-n", str(neq_sh)], check=True)

    # QresFEP
    res_dir = tmp_path / "FEP_LEU39ALA"
    (res_dir / "inputfiles").mkdir(parents=True)
    (res_dir / "inputfiles" / "eq1.inp").write_text("eq1")
    qres = QresFEP(
        mutation="LEU39ALA",
        chain="A",
        system="tripeptide",
        force_field="AMBER14sb",
        cluster="ILF_SERIAL",
        workdir=tmp_path,
        replicates=2,
    )
    qres.write_runfile([["md_1_1000_0000"], ["md_2_0000_1000"]])
    res_sh = res_dir / "inputfiles" / "runILF_SERIAL.sh"
    res_txt = res_sh.read_text()
    assert 'QFEP_SCRATCH_BASE="/scratch"' in res_txt
    assert "logs_rep" in res_txt
    subprocess.run(["bash", "-n", str(res_sh)], check=True)


def _write_mock_binaries(bindir: Path, *, fail_qdyn: bool = False) -> tuple[Path, Path]:
    bindir.mkdir(parents=True, exist_ok=True)
    qdyn = bindir / "mock_qdyn.sh"
    if fail_qdyn:
        qdyn.write_text(
            "#!/bin/bash\n"
            "inp=\"$1\"\n"
            "echo \"Q mock failure on $inp\"\n"
            "echo \"ABNORMAL TERMINATION\"\n"
            "exit 1\n"
        )
    else:
        qdyn.write_text(
            "#!/bin/bash\n"
            "inp=\"$1\"\n"
            "stem=\"${inp%.inp}\"\n"
            "echo \"Q mock log for $inp\"\n"
            "echo \"terminated normally\"\n"
            "echo \"dummy dcd\" > \"${stem}.dcd\"\n"
            "echo \"dummy en\" > \"${stem}.en\"\n"
            "echo \"dummy re\" > \"${stem}.re\"\n"
            "echo \"dummy fhe\" > \"${stem}.en.fhe\"\n"
            "echo \"dummy boresch\" > \"${stem}.en.boresch\"\n"
        )
    qfep = bindir / "mock_qfep.sh"
    qfep.write_text(
        "#!/bin/bash\n"
        "cat > /dev/null\n"
        "echo \"# Part 3: Bin-averaged summary:\"\n"
        "echo \"# lambda E_f E_r dGf dGr dG dG_fwd dG_rev\"\n"
        "echo \" 0.000 -10.0 -10.0 0.0 0.0 0.0 -0.1 0.1\"\n"
    )
    os.chmod(qdyn, 0o755)
    os.chmod(qfep, 0o755)
    return qdyn, qfep


def test_bash_scratch_execution_success_fallback_and_failure_sync(tmp_path):
    qdyn_ok, qfep_ok = _write_mock_binaries(tmp_path / "bin_ok", fail_qdyn=False)

    # Build QligFEP Eq run script and inject mock binaries + TMPDIR fallback from unwritable SCRATCH_BASE
    fep_dir = tmp_path / "FEP_mock"
    inp_dir = fep_dir / "inputfiles"
    inp_dir.mkdir(parents=True)
    (inp_dir / "eq1.inp").write_text("temp=T_VAR\nseed=SEED_VAR\nfep=FEP_VAR\n")
    (inp_dir / "md_0000_1000.inp").write_text("temp=T_VAR\nfep=FEP_VAR\n")
    (inp_dir / "dualtop.top").write_text("top")
    (inp_dir / "FEP1.fep").write_text("fep")
    (inp_dir / "qfep.inp").write_text("2 0\n")

    qlig = QligFEP(lig1="ligA", lig2="ligB", FF="AMBER14sb", system="water", cluster="ILF_SERIAL", replicates=2)
    qlig.write_runfile(str(inp_dir), [["eq1.inp", "md_0000_1000.inp"], []])
    sh_path = inp_dir / "runILF_SERIAL.sh"
    txt = sh_path.read_text()

    # Strip SLURM/module lines and substitute mock binaries + unwritable SCRATCH_BASE -> TMPDIR fallback
    patched_lines = []
    for ln in txt.splitlines():
        if ln.startswith(("[ -f /etc/", "module ")):
            continue
        if ln.startswith("qdyn="):
            ln = f'qdyn="{qdyn_ok}"'
        elif ln.startswith('QFEP_SCRATCH_BASE='):
            ln = 'QFEP_SCRATCH_BASE="/nonexistent_unwritable_scratch_root_xyz/nope"'
        ln = re.sub(r"timeout\s+\S+\s+\S*qfep\b", str(qfep_ok), ln)
        ln = re.sub(r"\bQFEP\b", str(qfep_ok), ln)
        ln = ln.replace("sed -i ", "sed -i.bak ")
        patched_lines.append(ln)
    test_sh = inp_dir / "test_run.sh"
    test_sh.write_text("\n".join(patched_lines) + "\n")
    os.chmod(test_sh, 0o755)

    tmpdir_root = tmp_path / "local_tmp"
    tmpdir_root.mkdir()
    env = os.environ.copy()
    env["SLURM_ARRAY_TASK_ID"] = "1"
    env["SLURM_JOB_ID"] = "99001"
    env["SLURM_SUBMIT_DIR"] = str(inp_dir)
    env["SLURM_NTASKS"] = "1"
    env["TMPDIR"] = str(tmpdir_root)
    env["USER"] = "tester"

    proc = subprocess.run(["bash", str(test_sh)], env=env, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    assert "Exit status: 0" in proc.stdout

    rundir = fep_dir / "FEP1" / "298" / "1"
    assert (rundir / "qfep.out").is_file()
    assert (rundir / "qfep.inp").is_file()
    assert (rundir / "logs_rep1.tar.gz").is_file()
    assert not list(rundir.glob("*.dcd"))
    # C12: mock qdyn wrote non-binary dummy .en so energies.npz failed; raw *.en MUST be kept
    assert list(rundir.glob("*.en"))
    assert not list(rundir.glob("*.re"))
    assert not list(rundir.glob("*.top"))
    assert not list(rundir.glob("eq*.inp"))
    assert not list(rundir.glob("md*.inp"))
    assert not list((tmpdir_root / "tester").glob("qfep_*")), "Scratch directory leaked!"

    with tarfile.open(rundir / "logs_rep1.tar.gz", "r:gz") as tf:
        names = set(tf.getnames())
        assert {"eq1.log", "md_0000_1000.log"}.issubset(names)

    # Now test failure path: non-zero exit must sync diagnostic logs back AND remove scratch dir
    qdyn_bad, _ = _write_mock_binaries(tmp_path / "bin_bad", fail_qdyn=True)
    fail_sh = inp_dir / "test_fail.sh"
    fail_lines = []
    for ln in patched_lines:
        if ln.startswith("qdyn="):
            ln = f'qdyn="{qdyn_bad}"'
        fail_lines.append(ln)
    fail_sh.write_text("\n".join(fail_lines) + "\n")
    os.chmod(fail_sh, 0o755)

    env["SLURM_ARRAY_TASK_ID"] = "2"
    env["SLURM_JOB_ID"] = "99002"
    fail_proc = subprocess.run(["bash", str(fail_sh)], env=env, capture_output=True, text=True, check=False)
    assert fail_proc.returncode != 0
    assert "Exit status: 1" in fail_proc.stdout
    fail_rundir = fep_dir / "FEP1" / "298" / "2"
    assert (fail_rundir / "eq1.log").is_file(), "Diagnostic log was not synced back on failure!"
    assert "ABNORMAL TERMINATION" in (fail_rundir / "eq1.log").read_text()
    assert not list((tmpdir_root / "tester").glob("qfep_*")), "Scratch directory leaked after failure!"


def test_workflow_check_reads_archived_logs_in_both_Q_and_shared(tmp_path):
    shared_wf = _load_shared_workflow()

    # Create a compacted QligFEP Eq edge directory with logs_rep1.tar.gz only
    edge = tmp_path / "1.water" / "FEP_a_b"
    (edge / "inputfiles").mkdir(parents=True)
    (edge / "FEP_submit.sh").write_text("#!/bin/bash\n")
    (edge / "inputfiles" / "FEP1.fep").write_text("fep\n")
    (edge / "inputfiles" / "runILF.sh").write_text(
        "#!/bin/bash\n#SBATCH --array=1-1\ntemperatures=(298)\nseeds=(101)\n"
    )
    rep_dir = edge / "FEP1" / "298" / "1"
    rep_dir.mkdir(parents=True)
    (edge / "slurm.run1.node.12345.out").write_text(
        "#    EXPRESS LOG for jobid: 12345\n"
        "#    Runtime: 0h:0m:5s\n"
        "#    Random seed: 101\n"
        "#    Replicate Number: 1\n"
        "#    Exit status: 0\n"
    )
    (rep_dir / "qfep.out").write_text("# Part 3: Bin-averaged summary:\n 0.0 0 0 0 0 0 0 0\n")
    arc = rep_dir / "logs_rep1.tar.gz"
    md_log = tmp_path / "md_0000_1000.log"
    md_log.write_text(
        "No. of solute atoms    = 100\n"
        "No. of solvent atoms   = 300\n"
        "No. of excluded atoms  = 50\n"
        "Number of shake constraints = 10\n"
        "T_tot=  298.0 T_free=  298.0\n"
        "terminated normally\n"
    )
    with tarfile.open(arc, "w:gz") as tf:
        tf.add(md_log, arcname="md_0000_1000.log")

    check_targets = [(q_check_record, "Q")]
    if shared_wf is not None:
        check_targets.append((shared_wf.check_record, "mdcubed_shared"))
    for mod, label in check_targets:
        rec = mod(edge, active={})
        assert rec["usable"] == [1], f"{label} failed to accept archived logs: {rec}"
        assert rec["per_replicate"][0]["excluded_K"] == 298


def test_qfep_compact_dry_run_and_safe_compaction(tmp_path):
    root = tmp_path / "campaign"

    # 1. Completed QligFEP Eq replicate
    comp_rep = root / "1.water" / "FEP_a_b" / "FEP1" / "298" / "1"
    comp_rep.mkdir(parents=True)
    (comp_rep / "qfep.out").write_text(
        "# Part 3: Bin-averaged summary:\n 0.0 -10.0 -10.0 0.0 0.0 0.0 0.0 0.0\n"
    )
    (comp_rep / "qfep.inp").write_text("2 0\n")
    (comp_rep / "energies.csv").write_text("x,y\n1,2\n")
    (comp_rep / "eq1.log").write_text("terminated normally\n")
    (comp_rep / "md_0000.log").write_text("terminated normally\n")
    (comp_rep / "md_0000.dcd").write_bytes(b"D" * 4096)
    (comp_rep / "md_0000.en").write_bytes(b"E" * 2048)
    (comp_rep / "md_0000.re").write_bytes(b"R" * 1024)
    (comp_rep / "dualtop.top").write_text("top")
    (comp_rep / "md_0000.inp").write_text("inp")

    # 2. Incomplete QligFEP Eq replicate (MUST NOT BE TOUCHED)
    inc_rep = root / "1.water" / "FEP_a_b" / "FEP1" / "298" / "2"
    inc_rep.mkdir(parents=True)
    (inc_rep / "eq1.log").write_text("ABNORMAL CRASH\n")
    (inc_rep / "md_0000.dcd").write_bytes(b"KEEP" * 512)
    (inc_rep / "md_0000.en").write_bytes(b"KEEP" * 512)

    # 3. Completed QABFE Eq replicate
    qabfe_rep = root / "abfe_1" / "complex" / "3.vdw" / "FEP1" / "298.15" / "1"
    qabfe_rep.mkdir(parents=True)
    (qabfe_rep / "md_01.log").write_text("terminated normally\n")
    (qabfe_rep / "md_01.en.fhe").write_text("fhe data\n")
    (qabfe_rep / "md_01.en.boresch").write_text("boresch data\n")
    (qabfe_rep / "md_01.dcd").write_bytes(b"D" * 2048)
    (qabfe_rep / "md_01.en").write_bytes(b"E" * 1024)
    (qabfe_rep / "md_01.re").write_bytes(b"R" * 512)
    (qabfe_rep / "md_01.inp").write_text("inp")

    # 4. Completed QABFE NEQ switch dir
    sw_rep = root / "abfe_neq" / "water" / "forward" / "298.15" / "1" / "1"
    sw_rep.mkdir(parents=True)
    (sw_rep / "neq.work").write_text("# FINAL_WORK -1.23\n")
    (sw_rep / "switch.log").write_text("terminated normally\n")
    (sw_rep / "switch.inp").write_text("inp")
    (sw_rep / "start.re").write_bytes(b"S" * 512)
    (sw_rep / "switch.dcd").write_bytes(b"D" * 1024)

    # Dry run changes nothing
    dry = compact_tree(root, dry_run=True)
    assert dry.dirs_compacted == 3
    assert dry.dirs_skipped_incomplete == 1
    assert dry.bytes_reclaimed > 0
    assert (comp_rep / "md_0000.dcd").is_file()
    assert not (comp_rep / "logs_rep1.tar.gz").exists()

    # Real run (keeping .re): without energies.npz or .fhe, raw *.en MUST stay (C12)
    res = compact_tree(root, dry_run=False, include_re=False, keep_en=False)
    assert res.dirs_compacted == 3
    assert res.dirs_skipped_incomplete == 1
    assert (comp_rep / "logs_rep1.tar.gz").is_file()
    assert (comp_rep / "qfep.out").is_file()
    assert (comp_rep / "energies.csv").is_file()
    assert (comp_rep / "md_0000.re").is_file()  # kept because include_re=False
    assert not (comp_rep / "md_0000.dcd").exists()
    assert (comp_rep / "md_0000.en").is_file()  # preserved until energies.npz exists

    # QABFE has non-empty md_01.en.fhe, so it preserves .en.fhe / .en.boresch and can compact md_01.en
    assert (qabfe_rep / "logs_rep1.tar.gz").is_file()
    assert (qabfe_rep / "md_01.en.fhe").is_file()
    assert (qabfe_rep / "md_01.en.boresch").is_file()
    assert not (qabfe_rep / "md_01.en").exists()
    assert not (qabfe_rep / "md_01.dcd").exists()

    # Once valid energies.npz exists in comp_rep, md_0000.en IS safely removed
    import numpy as np

    np.savez_compressed(
        comp_rep / "energies.npz",
        lambdas=np.array([[1.0, 0.0]], dtype=np.float64),
        EQtot=np.array([[[-10.0, -9.0]]], dtype=np.float64),
        N_k=np.array([1], dtype=np.int64),
        kT=np.float64(0.592),
        skip=np.int64(0),
        files=np.array(["md_0000.en"]),
    )
    res2 = compact_tree(root, dry_run=False, include_re=False, keep_en=False)
    assert res2.dirs_compacted >= 1
    assert not (comp_rep / "md_0000.en").exists()

    assert (sw_rep / "neq.work").is_file()
    assert (sw_rep / "switch.log.gz").is_file()
    assert not (sw_rep / "switch.log").exists()
    assert not (sw_rep / "start.re").exists()
    with gzip.open(sw_rep / "switch.log.gz", "rb") as gz:
        assert b"terminated normally" in gz.read()

    # Incomplete replicate untouched!
    assert (inc_rep / "eq1.log").is_file()
    assert (inc_rep / "md_0000.dcd").is_file()
    assert (inc_rep / "md_0000.en").is_file()

    # CLI exit check with --include-re
    rc = compact_main([str(root), "--include-re"])
    assert rc == 0
    assert not (comp_rep / "md_0000.re").exists()
    assert (inc_rep / "md_0000.dcd").is_file()


def test_resolve_io_options_precedence_and_sentinel():
    from QligFEP.settings.settings import SNELLIUS, resolve_io_options

    assert resolve_io_options(ILF_SERIAL) == {
        "scratch_dir": "/scratch",
        "archive_logs": True,
        "compact_outputs": True,
    }
    assert resolve_io_options(SNELLIUS) == {
        "scratch_dir": "",
        "archive_logs": False,
        "compact_outputs": False,
    }
    # --compact-outputs on non-ILF enables both compact_outputs and archive_logs
    assert resolve_io_options(SNELLIUS, compact_outputs=True, scratch_dir="/tmp/nvme") == {
        "scratch_dir": "/tmp/nvme",
        "archive_logs": True,
        "compact_outputs": True,
    }
    # Explicit archive_logs=False still wins over compact_outputs=True
    assert resolve_io_options(SNELLIUS, compact_outputs=True, archive_logs=False) == {
        "scratch_dir": "",
        "archive_logs": False,
        "compact_outputs": True,
    }
    # --no-compact-outputs and sentinel scratch values disable ILF defaults
    for off_val in ("off", "OFF", "none", "false", ""):
        assert resolve_io_options(ILF_SERIAL, compact_outputs=False, scratch_dir=off_val) == {
            "scratch_dir": "",
            "archive_logs": False,
            "compact_outputs": False,
        }


def test_explicit_io_overrides_across_all_five_slurm_generators(tmp_path):
    dummy_lib = tmp_path / "lig.lib"
    dummy_pdb = tmp_path / "lig.pdb"
    dummy_prm = tmp_path / "lig.prm"
    dummy_lib.write_text("{LIG}\n[atoms]\n 1 C1 C1 0.0\n")
    dummy_pdb.write_text("ATOM      1  C1  LIG A   1       0.000   0.000   0.000  1.00  0.00           C\nEND\n")
    dummy_prm.write_text("[atom_types]\n")

    scenarios = [
        ("SNELLIUS", True, "/tmp/nvme", "/tmp/nvme", "1"),
        ("ILF_SERIAL", False, "off", "", "0"),
    ]
    for cluster, compact_opt, scratch_opt, exp_scratch, exp_flag in scenarios:
        tag = f"{cluster}_{exp_flag}"

        # 1. QligFEP Eq
        qlig = QligFEP(
            lig1="ligA",
            lig2="ligB",
            FF="AMBER14sb",
            system="water",
            cluster=cluster,
            replicates=2,
            compact_outputs=compact_opt,
            scratch_dir=scratch_opt,
        )
        eq_dir = tmp_path / f"qlig_eq_{tag}"
        eq_dir.mkdir()
        qlig.write_runfile(str(eq_dir), [["eq1.inp", "md_1000_0000.inp"], ["md_0000_1000.inp"]])
        eq_sh = eq_dir / f"run{cluster}.sh"
        eq_txt = eq_sh.read_text()
        assert f'QFEP_SCRATCH_BASE="{exp_scratch}"' in eq_txt
        assert f"QFEP_ARCHIVE_LOGS={exp_flag}" in eq_txt
        assert f"QFEP_COMPACT_OUTPUTS={exp_flag}" in eq_txt
        subprocess.run(["bash", "-n", str(eq_sh)], check=True)

        # 2. QligFEP NEQ (exercise TETRA as another non-ILF profile when enabling)
        neq_cluster = "TETRA" if cluster == "SNELLIUS" else cluster
        qlig_neq = QligFEP(
            lig1="ligA",
            lig2="ligB",
            FF="AMBER14sb",
            system="water",
            cluster=neq_cluster,
            replicates=2,
            neq=True,
            neq_reps=2,
            compact_outputs=compact_opt,
            scratch_dir=scratch_opt,
        )
        neq_dir = tmp_path / f"qlig_neq_{tag}"
        neq_dir.mkdir()
        qlig_neq.write_neq_runfile(str(neq_dir), [])
        neq_sh = neq_dir / f"run{neq_cluster}.sh"
        neq_txt = neq_sh.read_text()
        assert f'QFEP_SCRATCH_BASE="{exp_scratch}"' in neq_txt
        assert f"QFEP_ARCHIVE_LOGS={exp_flag}" in neq_txt
        assert f"QFEP_COMPACT_OUTPUTS={exp_flag}" in neq_txt
        subprocess.run(["bash", "-n", str(neq_sh)], check=True)

        # 3. QresFEP
        res_work = tmp_path / f"qres_{tag}"
        res_inp = res_work / "FEP_LEU39ALA" / "inputfiles"
        res_inp.mkdir(parents=True)
        (res_inp / "eq1.inp").write_text("eq1")
        qres = QresFEP(
            mutation="LEU39ALA",
            chain="A",
            system="tripeptide",
            force_field="AMBER14sb",
            cluster=cluster,
            workdir=res_work,
            replicates=2,
            compact_outputs=compact_opt,
            scratch_dir=scratch_opt,
        )
        qres.write_runfile([["md_1_1000_0000"], ["md_2_0000_1000"]])
        res_sh = res_inp / f"run{cluster}.sh"
        res_txt = res_sh.read_text()
        assert f'QFEP_SCRATCH_BASE="{exp_scratch}"' in res_txt
        assert f"QFEP_ARCHIVE_LOGS={exp_flag}" in res_txt
        assert f"QFEP_COMPACT_OUTPUTS={exp_flag}" in res_txt
        subprocess.run(["bash", "-n", str(res_sh)], check=True)

        # 4. QABFE Eq
        abfe_stage = tmp_path / f"abfe_eq_{tag}" / "1.elec"
        (abfe_stage / "inputfiles").mkdir(parents=True)
        abfe_cfg = QABFEConfig(
            mode="hydration",
            ligand_lib=dummy_lib,
            ligand_pdb=dummy_pdb,
            ligand_prm=dummy_prm,
            out_dir=abfe_stage.parent,
            cluster=cluster,
            replicates=2,
            temperature=298.15,
            dry_run=True,
            compact_outputs=compact_opt,
            scratch_dir=scratch_opt,
        )
        QABFESetup(abfe_cfg)._write_run_script(
            stage_dir=abfe_stage,
            leg_name="water",
            stage_kind="elec",
            eq_files=["eq1"],
            md_files=["md_01", "md_02"],
            bins={"QDYN": "qdyn=/bin/echo"},
            prev_stage_dir=None,
        )
        abfe_sh = abfe_stage / f"run{cluster}.sh"
        abfe_txt = abfe_sh.read_text()
        assert f'SCRATCH_BASE="{exp_scratch}"' in abfe_txt
        assert f"ARCHIVE_LOGS={exp_flag}" in abfe_txt
        assert f"COMPACT_OUTPUTS={exp_flag}" in abfe_txt
        subprocess.run(["bash", "-n", str(abfe_sh)], check=True)

        # 5. QABFE NEQ (eq + switch array)
        neq_eq_dir = tmp_path / f"abfe_neq_{tag}" / "eq"
        neq_sw_dir = tmp_path / f"abfe_neq_{tag}" / "sw"
        (neq_eq_dir / "inputfiles").mkdir(parents=True)
        (neq_sw_dir / "inputfiles").mkdir(parents=True)
        neq_cfg = QNEQABFEConfig(
            mode="hydration",
            ligand_lib=dummy_lib,
            ligand_pdb=dummy_pdb,
            ligand_prm=dummy_prm,
            out_dir=tmp_path / f"abfe_neq_root_{tag}",
            cluster=cluster,
            replicates=2,
            n_switches=3,
            dry_run=True,
            compact_outputs=compact_opt,
            scratch_dir=scratch_opt,
        )
        neq_setup = QNEQABFESetup(neq_cfg)
        for sh in (
            neq_setup._write_eq_run_script(neq_eq_dir, "w_eq", ["eq1", "eq_prod"]),
            neq_setup._write_neq_array_script(neq_sw_dir, "water", "forward", neq_eq_dir),
        ):
            txt = sh.read_text()
            assert f'SCRATCH_BASE="{exp_scratch}"' in txt
            assert f"ARCHIVE_LOGS={exp_flag}" in txt
            assert f"COMPACT_OUTPUTS={exp_flag}" in txt
            subprocess.run(["bash", "-n", str(sh)], check=True)


def test_cli_parsers_and_forwarding_for_io_flags(tmp_path, monkeypatch):
    import sys

    from QligFEP.CLI import parser_base, qabfe_cli, qresfep_cli, setup_resfep_cli
    from QligFEP.pipeline import qligfep_setup, qresfep_setup

    def _parse_with_argv(fn, *args, argv):
        monkeypatch.setattr(sys, "argv", ["prog", *argv])
        return fn(*args)

    # 1. QligFEP
    base_qlig = ["-l1", "A", "-l2", "B", "-FF", "AMBER14sb", "-s", "water", "-c", "ILF"]
    assert _parse_with_argv(parser_base.parse_arguments, "QligFEP", argv=base_qlig).compact_outputs is None
    assert _parse_with_argv(parser_base.parse_arguments, "QligFEP", argv=base_qlig).scratch_dir is None
    ns_qlig = _parse_with_argv(
        parser_base.parse_arguments,
        "QligFEP",
        argv=[*base_qlig, "--compact-outputs", "--scratch-dir", "/tmp/nvme"],
    )
    assert ns_qlig.compact_outputs is True
    assert ns_qlig.scratch_dir == "/tmp/nvme"
    assert (
        _parse_with_argv(parser_base.parse_arguments, "QligFEP", argv=[*base_qlig, "--no-compact-outputs"]).compact_outputs
        is False
    )

    # 2. setupFEP
    base_setup = ["-FF", "AMBER14sb", "-c", "SNELLIUS"]
    assert _parse_with_argv(parser_base.parse_arguments, "setupFEP", argv=base_setup).compact_outputs is None
    ns_setup = _parse_with_argv(
        parser_base.parse_arguments,
        "setupFEP",
        argv=[*base_setup, "--no-compact-outputs", "--scratch-dir", "off"],
    )
    assert ns_setup.compact_outputs is False
    assert ns_setup.scratch_dir == "off"

    # 3. qresfep
    base_qres = ["-m", "LEU39ALA", "-mc", "A", "-S", "tripeptide", "-c", "SNELLIUS"]
    assert _parse_with_argv(qresfep_cli.parse_arguments, argv=base_qres).compact_outputs is None
    ns_qres = _parse_with_argv(
        qresfep_cli.parse_arguments,
        argv=[*base_qres, "--compact-outputs", "--scratch-dir", "/tmp/nvme"],
    )
    assert ns_qres.compact_outputs is True
    assert ns_qres.scratch_dir == "/tmp/nvme"

    # 4. setup_resFEP (+ _qresfep_options forwarding)
    base_sres = ["-i", "prot.pdb", "-m", "LEU39ALA", "-mc", "A", "-c", "SNELLIUS"]
    ns_sres_default = _parse_with_argv(setup_resfep_cli.parse_arguments, argv=base_sres)
    assert ns_sres_default.compact_outputs is None
    assert "--compact-outputs" not in setup_resfep_cli._qresfep_options(ns_sres_default)
    assert "--scratch-dir" not in setup_resfep_cli._qresfep_options(ns_sres_default)

    ns_sres_on = _parse_with_argv(
        setup_resfep_cli.parse_arguments,
        argv=[*base_sres, "--compact-outputs", "--scratch-dir", "/tmp/nvme"],
    )
    opts_on = setup_resfep_cli._qresfep_options(ns_sres_on)
    assert "--compact-outputs" in opts_on
    assert "--scratch-dir" in opts_on and opts_on[opts_on.index("--scratch-dir") + 1] == "/tmp/nvme"

    ns_sres_off = _parse_with_argv(
        setup_resfep_cli.parse_arguments,
        argv=[*base_sres, "--no-compact-outputs", "--scratch-dir", "off"],
    )
    assert "--no-compact-outputs" in setup_resfep_cli._qresfep_options(ns_sres_off)

    # 5. qabfe
    p_abfe = qabfe_cli.build_setup_parser()
    ns_abfe = p_abfe.parse_args(
        ["--ligand", "lig.pdb", "-o", str(tmp_path), "--compact-outputs", "--scratch-dir", "/tmp/nvme"]
    )
    assert ns_abfe.compact_outputs is True
    assert ns_abfe.scratch_dir == "/tmp/nvme"
    assert p_abfe.parse_args(["--ligand", "lig.pdb", "-o", str(tmp_path)]).compact_outputs is None
    assert p_abfe.parse_args(["--ligand", "lig.pdb", "-o", str(tmp_path), "--no-compact-outputs"]).compact_outputs is False

    # 6. qligfep_setup
    p_qlig_pipe = qligfep_setup.parser()
    ns_qlig_pipe = p_qlig_pipe.parse_args(
        ["--system", "sys.pdb", "--out", str(tmp_path), "-c", "ILF", "--no-compact-outputs", "--scratch-dir", "off"]
    )
    assert ns_qlig_pipe.compact_outputs is False
    assert ns_qlig_pipe.scratch_dir == "off"
    assert p_qlig_pipe.parse_args(["--system", "sys.pdb", "--out", str(tmp_path), "-c", "ILF"]).compact_outputs is None

    # 7. qresfep_setup (+ resfep_options forwarding)
    base_qres_pipe = ["--system", "sys.pdb", "--out", str(tmp_path), "--chain", "A", "-c", "SNELLIUS"]
    ns_qres_pipe_def = qresfep_setup.parse_args(base_qres_pipe)
    assert ns_qres_pipe_def.compact_outputs is None
    assert "--compact-outputs" not in qresfep_setup.resfep_options(ns_qres_pipe_def, "2fs", "1 2 3")

    ns_qres_pipe_on = qresfep_setup.parse_args(
        [*base_qres_pipe, "--compact-outputs", "--scratch-dir", "/tmp/nvme"]
    )
    pipe_opts = qresfep_setup.resfep_options(ns_qres_pipe_on, "2fs", "1 2 3")
    assert "--compact-outputs" in pipe_opts
    assert "--scratch-dir" in pipe_opts and pipe_opts[pipe_opts.index("--scratch-dir") + 1] == "/tmp/nvme"

    ns_qres_pipe_off = qresfep_setup.parse_args(
        ["--system", "sys.pdb", "--out", str(tmp_path), "--chain", "A", "-c", "ILF_SERIAL", "--no-compact-outputs"]
    )
    assert "--no-compact-outputs" in qresfep_setup.resfep_options(ns_qres_pipe_off, "2fs", "1 2 3")
