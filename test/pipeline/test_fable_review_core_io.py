"""Regression tests for Fortran Q WP-Q2/WP-Q5 core/IO fixes (C7, C12, C14, C16, C17, C19, C20, C21)."""

from __future__ import annotations

import os
import shlex
import subprocess
import sys
from pathlib import Path

from QligFEP import resubmit
from QligFEP.pipeline import compact, workflow
from QligFEP.qligfep import QligFEP
from QligFEP.qresfep import QresFEP
from QligFEP.settings import settings
from QligFEP.templates import (
    MDParameters,
    get_equilibration_configs,
    get_neq_endpoint_config,
    get_production_config,
    get_resfep_equilibration_configs,
    render_md_input,
)


def _kv_map(rendered: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for raw in rendered.splitlines():
        line = raw.strip()
        if not line or line.startswith("[") or line.startswith("#") or line.startswith("!"):
            continue
        parts = line.split(None, 1)
        if len(parts) == 2:
            out[parts[0]] = parts[1]
    return out


# ---------------------------------------------------------------------------
# C19: CPUS_PER_TASK separation, format_slurm_time_block, and space-safe quoting
# ---------------------------------------------------------------------------


def test_c19_ilf_separates_cpus_per_task_and_format_slurm_time_block(tmp_path, monkeypatch):
    for prof in ("ILF", "ILF_SERIAL"):
        cfg = settings.CLUSTER_DICT[prof]
        assert cfg["CPUS_PER_TASK"] == "2"
        assert "--cpus-per-task" not in cfg["TIME"]
        block = settings.format_slurm_time_block(cfg)
        assert "#SBATCH --cpus-per-task=2" in block
        assert "--partition=cpu_jobs" in block
        # Also test (time_val, cpus_per_task=...) positional form
        assert settings.format_slurm_time_block("UNLIMITED", cpus_per_task=2) == (
            "UNLIMITED\n#SBATCH --cpus-per-task=2"
        )
        # Backward compatibility when TIME already embeds --cpus-per-task
        legacy = {"TIME": "UNLIMITED\n#SBATCH --cpus-per-task=4", "CPUS_PER_TASK": "8"}
        assert settings.format_slurm_time_block(legacy).count("--cpus-per-task") == 1

    # Paths with spaces in binaries are safely quoted across QligFEP & QresFEP
    spaced_dir = tmp_path / "dir with spaces"
    spaced_dir.mkdir()
    spaced_qdyn = str(spaced_dir / "qdynp bin")
    spaced_qfep = str(spaced_dir / "qfep bin")

    monkeypatch.setitem(
        settings.CLUSTER_DICT,
        "SPACED_TEST",
        {
            **settings.ILF,
            "QDYN": f"qdyn={spaced_qdyn}",
            "QDYNP": f"qdynp={spaced_qdyn}",
            "QDYN_NEQ": f"qdyn={spaced_qdyn}",
            "QFEP": spaced_qfep,
        },
    )

    ql = QligFEP(lig1="ligA", lig2="ligB", FF="AMBER14sb", system="water", cluster="SPACED_TEST", replicates=1)
    inp_dir = tmp_path / "qlig" / "inputfiles"
    inp_dir.mkdir(parents=True)
    ql.write_runfile(str(inp_dir), [["eq1.inp", "md_1000_0000.inp"], ["md_0000_1000.inp"]])
    sh_txt = (inp_dir / "runSPACED_TEST.sh").read_text(encoding="utf-8")
    assert f"qdyn={shlex.quote(spaced_qdyn)}" in sh_txt
    assert f"{shlex.quote(spaced_qfep)} < qfep.inp" in sh_txt
    assert '"$qdyn" md_1000_0000.inp' in sh_txt
    assert "#SBATCH --cpus-per-task=2" in sh_txt

    qr = QresFEP(
        mutation="SER242ALA",
        chain="A",
        system="water",
        force_field="AMBER14sb",
        cluster="SPACED_TEST",
        replicates=1,
        workdir=tmp_path / "qres_run",
    )
    qr.inputfiles.mkdir(parents=True)
    qr.write_runfile([["md_1_1000_0000"], ["md_2_1000_0000"]])
    res_txt = (qr.inputfiles / "runSPACED_TEST.sh").read_text(encoding="utf-8")
    assert f"qdyn={shlex.quote(spaced_qdyn)}" in res_txt
    assert f"{shlex.quote(spaced_qfep)} < qfep.inp" in res_txt
    assert '"$qdyn" md_1_1000_0000.inp' in res_txt
    assert "#SBATCH --cpus-per-task=2" in res_txt


# ---------------------------------------------------------------------------
# C7 & C12: Strict log validation (reject empty/abnormal/NaN) and .en safety
# ---------------------------------------------------------------------------


def test_c7_compact_and_workflow_reject_empty_abnormal_and_nan(tmp_path):
    rep = tmp_path / "FEP_a" / "FEP1" / "298" / "1"
    rep.mkdir(parents=True)
    (rep / "qfep.out").write_text("# Part 3: Bin-averaged summary:\n 0 0 0 0 0 0 0 0\n")
    log_path = rep / "md_0500_0500.log"

    # Empty log rejected
    log_path.write_text("")
    assert not compact._is_fep_eq_complete(rep)[0]
    assert not workflow.log_finished(log_path)

    # Abnormal termination rejected even if "terminated normally" also appeared
    log_path.write_text("terminated normally\nABNORMAL TERMINATION\n")
    assert not compact._is_fep_eq_complete(rep)[0]
    assert not workflow.log_finished(log_path)

    # Standalone NaN / nan rejected
    log_path.write_text("Temp = NaN\nterminated normally\n")
    assert not compact._is_fep_eq_complete(rep)[0]
    assert not workflow.log_finished(log_path)
    assert "NaN" in workflow.failure_detail(log_path)

    log_path.write_text("Upot = nan\nterminated normally\n")
    assert not workflow.log_finished(log_path)

    # Normal text with substring "methane" is NOT rejected
    log_path.write_text("Solute: methane\nterminated normally\n")
    assert compact._is_fep_eq_complete(rep)[0]
    assert workflow.log_finished(log_path)


def test_c12_run_sh_and_run_resfep_sh_preserve_en_on_npz_failure(tmp_path):
    src_root = str(Path(__file__).resolve().parents[2] / "src")
    run_env = {**os.environ, "PYTHONPATH": src_root}

    for tmpl_name in ("run.sh", "run_resfep.sh"):
        sh_txt = (Path(settings.INPUT_DIR) / tmpl_name).read_text(encoding="utf-8")
        if tmpl_name == "run_resfep.sh":
            assert '"$active_scratch_dir"/energies.npz' in sh_txt
        start_idx = sh_txt.index("_en_safe_to_delete=0")
        end_idx = sh_txt.index('if [ -n "${active_scratch_dir:-}" ]', start_idx)
        snippet = sh_txt[start_idx:end_idx]

        d_bad = tmp_path / f"bad_{tmpl_name}"
        d_bad.mkdir()
        (d_bad / "qfep.inp").write_text("2\n2 0\n0.592 2\n5\n5\n0\n0\n1 0\nmd_1000_0000.en\nmd_0000_1000.en\n")
        (d_bad / "md_1000_0000.en").write_bytes(b"corrupt")
        (d_bad / "md_0000_1000.en").write_bytes(b"corrupt")
        (d_bad / "md_1000_0000.dcd").write_bytes(b"dcd")

        script = (
            "#!/bin/bash\nset -eo pipefail\n"
            "QFEP_COMPACT_OUTPUTS=1\nQFEP_ARCHIVE_LOGS=0\nstage=1\nrun_num=1\nindex=0\nlength=0\n"
            "restartfile=md_0000_1000.re\n"
            + snippet.replace(
                '_py_cmd="$(command -v python3 || command -v python || true)"',
                f"_py_cmd={sys.executable!r}",
            )
        )
        subprocess.run(["bash", "-c", script], cwd=d_bad, env=run_env, check=True)
        assert (d_bad / "md_1000_0000.en").is_file()
        assert (d_bad / "md_0000_1000.en").is_file()
        assert not (d_bad / "md_1000_0000.dcd").exists()


# ---------------------------------------------------------------------------
# C20: qfep_resubmit CLI & pyproject.toml entry point
# ---------------------------------------------------------------------------


def test_c20_qfep_resubmit_cli_entry_point(tmp_path, capsys):
    pyproject = (Path(__file__).resolve().parents[2] / "pyproject.toml").read_text(encoding="utf-8")
    assert 'qfep_resubmit = "QligFEP.resubmit:main"' in pyproject

    edge = tmp_path / "qlig" / "1.water" / "FEP_a_b"
    (edge / "inputfiles").mkdir(parents=True)
    (edge / "inputfiles" / "runILF.sh").write_text(
        "#!/bin/bash\n#SBATCH --time=UNLIMITED\n#SBATCH --array=1-2\ntemperatures=(298)\nseeds=(101 102)\n",
        encoding="utf-8",
    )
    rep1 = edge / "FEP1" / "298" / "1"
    rep1.mkdir(parents=True)
    (rep1 / "qfep.out").write_text(
        "# Part 1: Free energy summary:\n"
        "# lambda dGf sum_dGf dGr sum_dGr dG\n"
        " 1.000 0.0 0.0 0.0 0.0 0.0\n"
        " 0.000 -1.0 -1.0 1.0 1.0 -1.0\n",
        encoding="utf-8",
    )
    rep2 = edge / "FEP1" / "298" / "2"
    rep2.mkdir(parents=True)
    (rep2 / "FAILED.log").write_text("boom\n", encoding="utf-8")

    rc = resubmit.main([str(tmp_path / "qlig"), "--workflow", "qligfep", "--dry-run"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "sbatch --array=2" in out
    assert not (tmp_path / "qlig" / "resubmit_selected.sh").exists()


# ---------------------------------------------------------------------------
# C14, C16, C17, C21: Templates (excluded_thermostat, polarization_window_steps, nb_precision, golden)
# ---------------------------------------------------------------------------


def test_c14_c16_c17_c21_templates_and_golden():
    # C14: Berendsen with stepsize > 2.0 emits excluded_thermostat none explicitly
    eq_3fs = get_equilibration_configs("3fs", shell_radius=25, hmr_mass=2.5, thermostat="berendsen")
    assert eq_3fs[4].params.excluded_thermostat == "none"
    assert eq_3fs[4].params.polarization_window_steps == 67

    prod_3fs_ber = get_production_config("3fs", shell_radius=25, hmr_mass=2.5, thermostat="berendsen")
    assert prod_3fs_ber.params.excluded_thermostat == "none"
    assert prod_3fs_ber.params.polarization_window_steps == 67

    resfep_3fs_ber = get_resfep_equilibration_configs("3fs", shell_radius=25, hmr_mass=2.5, thermostat="berendsen")
    assert resfep_3fs_ber[4].params.excluded_thermostat == "none"
    assert resfep_3fs_ber[4].params.polarization_window_steps == 67

    neq_4fs_ber = get_neq_endpoint_config("4fs", shell_radius=25, steps=1000, hmr_mass=3.024, thermostat="berendsen")
    assert neq_4fs_ber.excluded_thermostat == "none"
    assert neq_4fs_ber.polarization_window_steps == 50

    # C16: nb_precision and verlet_skin omitted unless explicitly requested
    prod_4fs = get_production_config("4fs", shell_radius=25, hmr_mass=3.024, fast_nonbond="on")
    kv_4fs = _kv_map(render_md_input(prod_4fs.params, "0.500", "0.500", "md.dcd", "md.re"))
    assert "nb_precision" not in kv_4fs
    assert "verlet_skin" not in kv_4fs
    assert kv_4fs["polarization_window_steps"] == "50"
    assert kv_4fs["excluded_thermostat"] == "separate"

    # Explicit overrides still honored
    prod_explicit = get_production_config(
        "4fs", shell_radius=25, hmr_mass=3.024, nb_precision="mixed", verlet_skin=1.2, polarization_window_steps=40
    )
    kv_exp = _kv_map(render_md_input(prod_explicit.params, "0.500", "0.500", "md.dcd", "md.re"))
    assert kv_exp["nb_precision"] == "mixed"
    assert kv_exp["verlet_skin"] == "1.2"
    assert kv_exp["polarization_window_steps"] == "40"

    # C17 omitted for 1fs / 2fs
    assert get_production_config("2fs", shell_radius=25).params.polarization_window_steps is None
    assert MDParameters(steps=10, stepsize=2.0, temperature=298, bath_coupling=10.0).polarization_window_steps is None

    # C21 golden md_0500_0500.inp matches Gate 11 csvr / 100.0
    golden_md = (
        Path(__file__).resolve().parents[1]
        / "qligfep"
        / "golden_fep_setup"
        / "tyk2_ejm_31_ejm_45"
        / "md_0500_0500.inp"
    ).read_text(encoding="utf-8")
    kv_gold = _kv_map(golden_md)
    assert kv_gold["thermostat"] == "csvr"
    assert kv_gold["bath_coupling"] == "100.0"
