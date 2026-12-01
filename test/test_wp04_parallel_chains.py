"""Unit and bash-execution tests for WP-04 concurrent lambda chains (--parallel-chains)."""

from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path

import pytest

from QligFEP.CLI.parser_base import parse_arguments
from QligFEP.CLI.setupFEP import create_call
from QligFEP.qligfep import QligFEP


def test_parallel_chains_cli_defaults_and_validation():
    base_args = ["-l1", "A", "-l2", "B", "-FF", "AMBER14sb", "-s", "water", "-c", "ILF"]
    ns_default = parse_arguments("QligFEP", base_args)
    assert ns_default.parallel_chains is False

    ns_on = parse_arguments("QligFEP", [*base_args, "--parallel-chains"])
    assert ns_on.parallel_chains is True

    call_off = create_call(
        lig1="A", lig2="B", FF="AMBER14sb", system="water", cluster="ILF",
        replicates="2", sampling="sigmoidal", sphereradius="25", start="0.5",
        windows="10", temperature="298", timestep="2fs", rest="heavyatom_p",
        dr_force="0.5", log="info", parallel_chains=False,
    )
    assert "--parallel-chains" not in call_off

    call_on = create_call(
        lig1="A", lig2="B", FF="AMBER14sb", system="water", cluster="ILF",
        replicates="2", sampling="sigmoidal", sphereradius="25", start="0.5",
        windows="10", temperature="298", timestep="2fs", rest="heavyatom_p",
        dr_force="0.5", log="info", parallel_chains=True,
    )
    assert "--parallel-chains" in call_on

    with pytest.raises(ValueError, match="start='0.5'"):
        QligFEP(
            lig1="A",
            lig2="B",
            FF="AMBER14sb",
            system="water",
            cluster="ILF",
            start="0.0",
            parallel_chains=True,
        )


@pytest.mark.parametrize("cluster", ["ILF", "ILF_SERIAL"])
def test_generated_parallel_chains_script_syntax_and_structure(tmp_path, cluster):
    file_list = [
        ["eq1.inp", "md_0500_0500.inp"],
        ["md_0600_0400.inp", "md_1000_0000.inp"],
        ["md_0400_0600.inp", "md_0000_1000.inp"],
    ]

    # Default (off) stays sequential
    qlig_seq = QligFEP(
        lig1="A", lig2="B", FF="AMBER14sb", system="water", cluster=cluster,
        start="0.5", replicates="2", parallel_chains=False,
    )
    seq_dir = tmp_path / f"seq_{cluster}"
    seq_dir.mkdir()
    qlig_seq.write_runfile(str(seq_dir), file_list)
    seq_txt = (seq_dir / f"run{cluster}.sh").read_text()
    assert "_pid_chain_1" not in seq_txt
    subprocess.run(["bash", "-n", str(seq_dir / f"run{cluster}.sh")], check=True)

    # Parallel chains enabled
    qlig_par = QligFEP(
        lig1="A", lig2="B", FF="AMBER14sb", system="water", cluster=cluster,
        start="0.5", replicates="2", parallel_chains=True,
    )
    par_dir = tmp_path / f"par_{cluster}"
    par_dir.mkdir()
    qlig_par.write_runfile(str(par_dir), file_list)
    sh_path = par_dir / f"run{cluster}.sh"
    txt = sh_path.read_text()
    subprocess.run(["bash", "-n", str(sh_path)], check=True)

    # Ordering: md_0500_0500 -> chain_1 & -> chain_2 & -> wait & dual rc check -> log check -> qfep -> npz -> cleanup
    pos_0500 = txt.index("md_0500_0500.inp > md_0500_0500.log")
    pos_c1 = txt.index("_run_chain1 md_0600_0400.inp md_0600_0400.log")
    pos_bg1 = txt.index("_pid_chain_1=$!")
    pos_c2 = txt.index("_run_chain2 md_0400_0600.inp md_0400_0600.log")
    pos_bg2 = txt.index("_pid_chain_2=$!")
    pos_w1 = txt.index('wait "$_pid_chain_1" || _rc_chain_1=$?')
    pos_w2 = txt.index('wait "$_pid_chain_2" || _rc_chain_2=$?')
    pos_rc_chk = txt.index('if [ "$_rc_chain_1" -ne 0 ] || [ "$_rc_chain_2" -ne 0 ]; then')
    pos_logs = txt.index("logs_to_check=(md*.log)")
    pos_qfep = txt.index("< qfep.inp > qfep.out")
    pos_npz = txt.index("write_energies_npz")
    pos_rm = txt.index("for gf in *.dcd *.en")
    assert pos_0500 < pos_c1 < pos_bg1 < pos_c2 < pos_bg2 < pos_w1 < pos_w2 < pos_rc_chk < pos_logs < pos_qfep < pos_npz < pos_rm

    # Accurate A5 documentation
    assert "statistically equivalent" in txt
    assert "bitwise identical only when per-chain rank count is unchanged" in txt

    if cluster == "ILF":
        assert "_chain_tasks=$(( _total_tasks / 2 ))" in txt
        assert 'srun --exact -n "$_chain_tasks" --cpu-bind=cores' in txt
        assert 'mpirun -n "$_chain_tasks" --cpu-set "$_cpuset_1" --bind-to core' in txt
        assert 'mpirun -n "$_chain_tasks" --cpu-set "$_cpuset_2" --bind-to core' in txt
    else:
        assert "#SBATCH --cpus-per-task=2" in txt


def test_parallel_chains_bash_execution_order_and_failure_handling(tmp_path):
    bindir = tmp_path / "bin"
    bindir.mkdir()
    order_log = tmp_path / "exec_order.txt"
    qdyn_mock = bindir / "mock_qdyn.sh"
    qdyn_mock.write_text(
        "#!/bin/bash\n"
        'inp="$1"\n'
        'stem="${inp%.inp}"\n'
        f'echo "START $stem" >> "{order_log}"\n'
        'if [ "${FAIL_STEM:-}" = "$stem" ]; then\n'
        '    echo "ABNORMAL TERMINATION"\n'
        "    exit 2\n"
        "fi\n"
        'echo "terminated normally"\n'
        'echo "dummy en" > "${stem}.en"\n'
        'echo "dummy re" > "${stem}.re"\n'
        f'echo "END $stem" >> "{order_log}"\n'
    )
    qfep_mock = bindir / "mock_qfep.sh"
    qfep_mock.write_text(
        "#!/bin/bash\n"
        "cat > /dev/null\n"
        'echo "# Part 3: Bin-averaged summary:"\n'
        'echo " 0.0 -10.0 -10.0 0.0 0.0 0.0 -0.1 0.1"\n'
    )
    os.chmod(qdyn_mock, 0o755)
    os.chmod(qfep_mock, 0o755)

    fep_dir = tmp_path / "FEP_mock"
    inp_dir = fep_dir / "inputfiles"
    inp_dir.mkdir(parents=True)
    for stem in ("eq1", "md_0500_0500", "md_0600_0400", "md_1000_0000", "md_0400_0600", "md_0000_1000"):
        (inp_dir / f"{stem}.inp").write_text("temp=T_VAR\nseed=SEED_VAR\nfep=FEP_VAR\n")
    (inp_dir / "dualtop.top").write_text("top\n")
    (inp_dir / "FEP1.fep").write_text("fep\n")
    (inp_dir / "qfep.inp").write_text("2 0\n")

    qlig = QligFEP(
        lig1="A", lig2="B", FF="AMBER14sb", system="water", cluster="ILF_SERIAL",
        start="0.5", replicates="2", parallel_chains=True,
    )
    qlig.write_runfile(
        str(inp_dir),
        [
            ["eq1.inp", "md_0500_0500.inp"],
            ["md_0600_0400.inp", "md_1000_0000.inp"],
            ["md_0400_0600.inp", "md_0000_1000.inp"],
        ],
    )
    raw_lines = (inp_dir / "runILF_SERIAL.sh").read_text().splitlines()
    patched = []
    for ln in raw_lines:
        if ln.startswith(("[ -f /etc/", "module ")):
            continue
        if ln.startswith("qdyn="):
            ln = f'qdyn="{qdyn_mock}"'
        elif ln.startswith("QFEP_SCRATCH_BASE="):
            ln = 'QFEP_SCRATCH_BASE=""'
        ln = re.sub(r"timeout\s+\S+\s+\S*qfep\b", str(qfep_mock), ln)
        ln = re.sub(r"\bQFEP\b", str(qfep_mock), ln)
        ln = ln.replace("sed -i ", "sed -i.bak ")
        patched.append(ln)
    test_sh = inp_dir / "test_par.sh"
    test_sh.write_text("\n".join(patched) + "\n")
    os.chmod(test_sh, 0o755)

    env = os.environ.copy()
    env["SLURM_ARRAY_TASK_ID"] = "1"
    env["SLURM_JOB_ID"] = "77001"
    env["SLURM_SUBMIT_DIR"] = str(inp_dir)
    env["SLURM_NTASKS"] = "1"

    proc_ok = subprocess.run(["bash", str(test_sh)], env=env, capture_output=True, text=True, check=False)
    assert proc_ok.returncode == 0, f"stdout:\n{proc_ok.stdout}\nstderr:\n{proc_ok.stderr}"
    assert "Exit status: 0" in proc_ok.stdout
    events = order_log.read_text().splitlines()
    # md_0500_0500 must finish before either chain starts
    idx_0500_end = events.index("END md_0500_0500")
    assert events.index("START md_0600_0400") > idx_0500_end
    assert events.index("START md_0400_0600") > idx_0500_end
    assert (fep_dir / "FEP1" / "298" / "1" / "qfep.out").is_file()

    # Failure in second chain must cause non-zero exit and skip qfep
    env_fail = env.copy()
    env_fail["SLURM_ARRAY_TASK_ID"] = "2"
    env_fail["FAIL_STEM"] = "md_0400_0600"
    proc_fail = subprocess.run(["bash", str(test_sh)], env=env_fail, capture_output=True, text=True, check=False)
    assert proc_fail.returncode != 0
    assert "ERROR: parallel lambda chains failed" in proc_fail.stdout
    assert "Exit status: 1" in proc_fail.stdout
    assert not (fep_dir / "FEP1" / "298" / "2" / "qfep.out").exists()
