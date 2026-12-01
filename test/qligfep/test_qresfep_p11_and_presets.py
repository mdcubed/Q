"""Tests for Track F3: P1.1 charge-changing nonlinear softcore, QresFEP-2 presets,
analyze_resfep --estimator/--equil wiring, and qalascan CLI.
"""

from __future__ import annotations

import json
import math
import os
import re
import struct
import subprocess
from dataclasses import replace as dc_replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from QligFEP import analyze_resfep
from QligFEP.CLI import alascan_cli, qresfep_cli, setup_resfep_cli
from QligFEP.IO import get_force_field_paths, read_prm
from QligFEP.pipeline import qresfep_setup
from QligFEP.qresfep import QresFEP, nonlinear_activation_flags
from QligFEP.resfep_protocols import RESFEP_PROTOCOLS, apply_protocol
from QligFEP.settings.settings import CLUSTER_DICT
from QligFEP.sphere_prep import ResidueMapping, SpherePrep

PROJECT_ROOT = Path(__file__).resolve().parents[2]
_DEFAULT_QDYN = Path("/Users/xfk930/01_research/mdcubed/mdcubed_dev/Q_wt_integ/src/q6/bin/q6/qdyn")
QDYN = Path(os.environ.get("QDYN", _DEFAULT_QDYN))
if not QDYN.is_file():
    QDYN = PROJECT_ROOT / "src" / "q6" / "qdyn"
QPREP = QDYN.parent / "qprep"


def _write_mock_en(path: Path, lambdas: list[float], eqtot_rows: list[list[float]]) -> None:
    buf = bytearray()
    for row in eqtot_rows:
        for state_idx, (lm, val) in enumerate(zip(lambdas, row), start=1):
            payload = struct.pack("<i15d", state_idx, float(lm), float(val), *([0.0] * 13))
            marker = struct.pack("<i", len(payload))
            buf.extend(marker)
            buf.extend(payload)
            buf.extend(marker)
    path.write_bytes(bytes(buf))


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
# 1. P1.1: Generic charge-changing nonlinear softcore in QresFEP
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mutation", ["ASP2ALA", "GLU2ALA", "ARG2ALA", "LYS2ALA", "SER2ALA"])
@pytest.mark.parametrize("method", ["beutler", "gapsys"])
def test_p11_charge_changing_nonlinear_fep_and_born_emission(tmp_path: Path, mutation: str, method: str):
    work = tmp_path / f"{mutation}_{method}"
    run = QresFEP(
        mutation=mutation,
        chain="A",
        system="protein",
        force_field="AMBER14sb",
        cluster="ILF_SERIAL",
        windows=2,
        replicates=1,
        production_steps=100,
        softcore_method=method,
        workdir=work,
    )
    run.inputfiles.mkdir(parents=True)
    run.write_hybrid_lib()
    run.pdb = {1: []}
    run.q_position = 1
    run.atom_ids = {}
    run.shell_radius = 25
    run.system_size = 10
    run.counter_ions = 0
    run.anchor_atom = 1
    run._distance_restraints = lambda: ""

    vdw = read_prm([str(get_force_field_paths("AMBER14sb")[1])])["[atom_types]"]
    for first_stage in (True, False):
        fep_txt = run._render_fep_file(first_stage, vdw)
        assert f"softcore_method {method}" in fep_txt
        sc_block = fep_txt.split("[softcore]")[1].split("[excluded_pairs]")[0].splitlines()
        sc_rows = [ln.split() for ln in sc_block if ln.strip()]
        atom_names = [entry.split()[1] for entry in run.merged_lib["[atoms]"]]
        assert len(sc_rows) == len(atom_names)
        for aname, row in zip(atom_names, sc_rows):
            if aname in run.backbone:
                assert (row[1], row[2]) == ("0", "0")

    assert run._is_charge_changing_nonlinear() is True
    run.write_equilibration()
    stage_files = run.write_production()
    for eq_name in ("eq1", "eq2", "eq3", "eq4", "eq5"):
        kv = _kv_map((run.inputfiles / f"{eq_name}.inp").read_text())
        assert kv["perstate_born_correction"] == "on"
        assert kv["charge_correction"] == "off"
    for stage in stage_files:
        for base in stage:
            kv = _kv_map((run.inputfiles / f"{base}.inp").read_text())
            assert kv["perstate_born_correction"] == "on"
            assert kv["charge_correction"] == "off"


def test_p11_nonlinear_activation_flags_generic_backbone():
    # Backbone CA/HA with differing partial charges and non-dummy LJ stays (0, 0)
    assert nonlinear_activation_flags(
        (-0.2637, 0.0337), ((1.908, 0.1094), (1.908, 0.1094)), is_backbone=True
    ) == (0, 0)
    # Even if one state has 0.0 partial charge on shared non-dummy backbone atom
    assert nonlinear_activation_flags(
        (0.0, 0.0823), ((1.387, 0.0157), (1.387, 0.0157)), is_backbone=True
    ) == (0, 0)
    # Side-chain real -> DUM activates state 1
    assert nonlinear_activation_flags(
        (-0.80, 0.0), ((1.66, 0.21), (0.0, 0.0)), is_backbone=False
    ) == (1, 0)


# ---------------------------------------------------------------------------
# 2. QresFEP-2 presets & direct CLI flags (no --resfep-args needed)
# ---------------------------------------------------------------------------


def test_qresfep2_protocol_preset_and_cli_forwarding(tmp_path: Path, monkeypatch):
    assert set(RESFEP_PROTOCOLS) == {"qresfep2", "manuscript", "custom"}
    ns = SimpleNamespace(windows=25, sampling="exponential", tripeptide="A", tripeptide_flanks="A", production_steps=100)
    apply_protocol(ns, "qresfep2")
    assert (ns.windows, ns.sampling, ns.tripeptide, ns.tripeptide_flanks, ns.production_steps) == (
        50,
        "sigmoidal",
        "Z",
        "Z",
        10_000,
    )

    for ts_args in (["--timestep", "2fs"], ["--timestep", "3fs", "--hmr-mass", "2.5"], ["--timestep", "4fs", "--hmr-mass", "3.024"]):
        qrs_args = qresfep_setup.parse_args(
            [
                "--system", "s.pdb", "--mutations", "S242A", "--chain", "R",
                "--ff", "AMBER14sb", "-c", "ILF", "--out", str(tmp_path / "out"),
                "--protocol", "qresfep2",
                "--softcore-method", "beutler",
                "--thermostat", "csvr",
                "--tau-t", "100.0",
                "--mbar",
                *ts_args,
            ]
        )
        assert (qrs_args.windows, qrs_args.sampling, qrs_args.tripeptide, qrs_args.production_steps) == (
            50, "sigmoidal", "Z", 10_000
        )
        opts = qresfep_setup.resfep_options(qrs_args, qrs_args.timestep, None)
        assert ["-w", "50"] == opts[opts.index("-w") : opts.index("-w") + 2]
        assert ["-s", "sigmoidal"] == opts[opts.index("-s") : opts.index("-s") + 2]
        assert ["-t", "Z"] == opts[opts.index("-t") : opts.index("-t") + 2]
        assert ["-ps", "10000"] == opts[opts.index("-ps") : opts.index("-ps") + 2]
        assert ["-sc", "beutler"] == opts[opts.index("-sc") : opts.index("-sc") + 2]
        assert ["--thermostat", "csvr"] == opts[opts.index("--thermostat") : opts.index("--thermostat") + 2]
        assert ["--tau-t", "100.0"] == opts[opts.index("--tau-t") : opts.index("--tau-t") + 2]
        assert "--mbar" in opts

    # setup_resFEP direct --protocol qresfep2 and --mbar forwarding
    monkeypatch.setattr(
        "sys.argv",
        [
            "setup_resFEP", "-i", "prot.pdb", "-m", "SER242ALA", "-mc", "A", "-c", "ILF",
            "--protocol", "qresfep2", "--softcore-method", "gapsys",
            "--thermostat", "csvr", "--tau-t", "100", "--mbar",
        ],
    )
    sr_args = setup_resfep_cli.parse_arguments()
    assert (sr_args.windows, sr_args.sampling, sr_args.tripeptide_flanks, sr_args.production_steps) == (
        50, "sigmoidal", "Z", 10_000
    )
    sr_opts = setup_resfep_cli._qresfep_options(sr_args)
    assert "-sc" in sr_opts and "gapsys" in sr_opts
    assert "--mbar" in sr_opts

    # QresFEP(..., mbar=True) emits write_energies_npz('.') in run script before cleanup
    qr = QresFEP(
        mutation="LEU39ALA",
        chain="A",
        system="protein",
        force_field="OPLSAAM",
        cluster="ILF_SERIAL",
        windows=2,
        replicates=1,
        to_clean=["en", "dcd"],
        mbar=True,
        workdir=tmp_path / "mbar_run",
    )
    qr.inputfiles.mkdir(parents=True)
    qr.write_runfile([["md_1_1000_0000", "md_1_0000_1000"], ["md_2_1000_0000", "md_2_0000_1000"]])
    sh_path = qr.inputfiles / "runILF_SERIAL.sh"
    sh_txt = sh_path.read_text()
    subprocess.run(["bash", "-n", str(sh_path)], check=True)
    assert sh_txt.index("write_energies_npz('.')") < sh_txt.index("rm -f -- *en *dcd")


# ---------------------------------------------------------------------------
# 3. analyze_resfep --estimator {bar,mbar,pybar} and --equil {fixed,auto}
# ---------------------------------------------------------------------------


def test_analyze_resfep_mbar_pybar_and_auto_equil(tmp_path: Path):
    protein = tmp_path / "protein"
    tripeptide = tmp_path / "tripeptide"
    kt = 0.592186  # ~298 K
    rng = np.random.default_rng(2026)

    for leg_dir, dE_shift in ((protein, 1.5), (tripeptide, 0.5)):
        fep_dir = leg_dir / "FEP_LEU39ALA"
        for stage in (1, 2):
            for rep in (1, 2):
                rdir = fep_dir / f"FEP{stage}" / "298" / str(rep)
                rdir.mkdir(parents=True)
                lams = [(1.0, 0.0), (0.5, 0.5), (0.0, 1.0)]
                files = ["w0.en", "w1.en", "w2.en"]
                for idx, (lam_pair, fname) in enumerate(zip(lams, files)):
                    # First 20 frames carry an equilibration bias artifact (+12 kcal/mol in state 2)
                    n_eq, n_prod = 20, 80
                    e1_eq = np.zeros(n_eq)
                    e2_eq = (dE_shift + 12.0) + 0.1 * rng.standard_normal(n_eq)
                    e1_pr = np.zeros(n_prod)
                    e2_pr = (dE_shift + 0.02 * (rep - 1)) + 0.1 * rng.standard_normal(n_prod)
                    rows = [[a, b] for a, b in zip(np.concatenate([e1_eq, e1_pr]), np.concatenate([e2_eq, e2_pr]))]
                    _write_mock_en(rdir / fname, list(lam_pair), rows)
                (rdir / "qfep.inp").write_text(
                    f"3\n2\n{kt:.6f} 0\n" + "\n".join(files) + "\n"
                )

    res_fixed = analyze_resfep.collect(protein, tripeptide, "298", estimator="mbar", equil="fixed")[0]
    res_auto = analyze_resfep.collect(protein, tripeptide, "298", estimator="mbar", equil="auto")[0]
    res_pybar = analyze_resfep.collect(protein, tripeptide, "298", estimator="pybar", equil="auto")[0]

    # After auto-equilibration discards the +12 kcal/mol transient, dG_protein ~ 3.0 and dG_tripeptide ~ 1.0 -> ddG ~ 2.0
    assert math.isfinite(res_fixed.ddG())
    assert res_auto.ddG() == pytest.approx(2.0, abs=0.25)
    assert res_pybar.ddG() == pytest.approx(res_auto.ddG(), abs=0.05)

    out_csv = tmp_path / "resfep_mbar.csv"
    df = analyze_resfep.main(
        SimpleNamespace(
            protein_dir=str(protein),
            tripeptide_dir=str(tripeptide),
            temperature="298",
            estimator="mbar",
            equil="auto",
            experimental=None,
            output=str(out_csv),
            log="warning",
        )
    )
    assert out_csv.is_file()
    assert df["ddG_fold"].iloc[0] == pytest.approx(res_auto.ddG())


# ---------------------------------------------------------------------------
# 4. qalascan CLI + pyproject entry point
# ---------------------------------------------------------------------------


def test_qalascan_cli_filters_and_writes_mutations_txt(tmp_path: Path):
    toml_text = (PROJECT_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert 'qalascan = "QligFEP.CLI.alascan_cli:main_exe"' in toml_text

    pdb = tmp_path / "complex.pdb"
    pdb.write_text(
        "SSBOND   1 CYS A   17    CYS A   30                          1555   1555  2.03\n"
        "ATOM      1  CA  LEU A  10       2.500   0.000   0.000  1.00  0.00           C\n"
        "ATOM      2  CA  ASP A  12       4.500   0.000   0.000  1.00  0.00           C\n"
        "ATOM      3  CA  ALA A  14       2.000   0.000   0.000  1.00  0.00           C\n"
        "ATOM      4  CA  GLY A  15       2.000   0.000   0.000  1.00  0.00           C\n"
        "ATOM      5  CA  PRO A  16       2.000   0.000   0.000  1.00  0.00           C\n"
        "ATOM      6  CA  CYS A  17       2.000   0.000   0.000  1.00  0.00           C\n"
        "ATOM      7  CA  CYX A  18       2.000   0.000   0.000  1.00  0.00           C\n"
        "ATOM      8  CA  SER B  11       1.500   0.000   0.000  1.00  0.00           C\n"
        "ATOM      9  CA  PHE A  90      25.000   0.000   0.000  1.00  0.00           C\n"
        "HETATM   10  C1  LIG L   1       0.000   0.000   0.000  1.00  0.00           C\n"
        "HETATM   11  O   HOH W 200       1.500   0.000   0.000  1.00  0.00           O\n"
    )
    mut_file = tmp_path / "mutations.txt"
    json_out = tmp_path / "scan.json"
    rc = alascan_cli.main(
        ["-i", str(pdb), "-mc", "A", "-d", "5.0", "-o", str(mut_file), "--json", str(json_out)]
    )
    assert rc == 0
    muts = [line.strip() for line in mut_file.read_text().splitlines() if line.strip() and not line.startswith("#")]
    assert muts == ["LEU10ALA", "ASP12ALA"]
    parsed_muts = qresfep_setup.read_mutations(SimpleNamespace(mutations=None, mutations_file=str(mut_file)))
    assert parsed_muts == [("LEU", 10, "ALA"), ("ASP", 12, "ALA")]
    report = json.loads(json_out.read_text())
    assert report["anchor_label"] == "auto_ligand:LIG"


# ---------------------------------------------------------------------------
# 5. Live qdyn integration test: charge-changing beutler mutation in AMBER14sb
# ---------------------------------------------------------------------------


@pytest.mark.integration
@pytest.mark.skipif(not (QDYN.is_file() and QPREP.is_file()), reason="compiled qdyn and qprep required")
def test_qdyn_runs_amber14sb_charge_changing_beutler_with_perstate_born(tmp_path: Path, monkeypatch):
    # Minimal 3-residue Q-named AMBER14sb peptide sphere (ALA1 - ASP2 - ALA3)
    # built from real AMBER14sb residue geometry inside a clean tripeptide sphere.
    amber_pdb = tmp_path / "protein_processed.pdb"
    amber_pdb.write_text(
        "ATOM      1  N   ALA A   1      -3.000   1.200   0.000  1.00  0.00           N\n"
        "ATOM      2  H   ALA A   1      -3.000   2.200   0.000  1.00  0.00           H\n"
        "ATOM      3  CA  ALA A   1      -1.800   0.400   0.000  1.00  0.00           C\n"
        "ATOM      4  HA  ALA A   1      -1.800  -0.200   0.900  1.00  0.00           H\n"
        "ATOM      5  CB  ALA A   1      -1.800  -0.500  -1.200  1.00  0.00           C\n"
        "ATOM      6  HB1 ALA A   1      -0.900  -1.100  -1.200  1.00  0.00           H\n"
        "ATOM      7  HB2 ALA A   1      -1.800   0.100  -2.100  1.00  0.00           H\n"
        "ATOM      8  HB3 ALA A   1      -2.700  -1.100  -1.200  1.00  0.00           H\n"
        "ATOM      9  C   ALA A   1      -0.550   1.250   0.000  1.00  0.00           C\n"
        "ATOM     10  O   ALA A   1      -0.550   2.480   0.000  1.00  0.00           O\n"
        "ATOM     11  N   ASP A   2       0.600   0.580   0.000  1.00  0.00           N\n"
        "ATOM     12  H   ASP A   2       0.600  -0.420   0.000  1.00  0.00           H\n"
        "ATOM     13  CA  ASP A   2       1.850   1.320   0.000  1.00  0.00           C\n"
        "ATOM     14  HA  ASP A   2       1.850   1.950  -0.880  1.00  0.00           H\n"
        "ATOM     15  CB  ASP A   2       2.050   2.200   1.240  1.00  0.00           C\n"
        "ATOM     16  HB2 ASP A   2       1.200   2.850   1.380  1.00  0.00           H\n"
        "ATOM     17  HB3 ASP A   2       2.950   2.800   1.120  1.00  0.00           H\n"
        "ATOM     18  CG  ASP A   2       2.200   1.350   2.480  1.00  0.00           C\n"
        "ATOM     19  OD1 ASP A   2       1.250   0.600   2.800  1.00  0.00           O\n"
        "ATOM     20  OD2 ASP A   2       3.250   1.450   3.150  1.00  0.00           O\n"
        "ATOM     21  C   ASP A   2       3.050   0.380  -0.100  1.00  0.00           C\n"
        "ATOM     22  O   ASP A   2       3.050  -0.800   0.250  1.00  0.00           O\n"
        "ATOM     23  N   ALA A   3       4.150   0.950  -0.600  1.00  0.00           N\n"
        "ATOM     24  H   ALA A   3       4.150   1.950  -0.650  1.00  0.00           H\n"
        "ATOM     25  CA  ALA A   3       5.350   0.150  -0.800  1.00  0.00           C\n"
        "ATOM     26  HA  ALA A   3       5.350  -0.550   0.020  1.00  0.00           H\n"
        "ATOM     27  CB  ALA A   3       5.450  -0.650  -2.090  1.00  0.00           C\n"
        "ATOM     28  HB1 ALA A   3       6.350  -1.260  -2.090  1.00  0.00           H\n"
        "ATOM     29  HB2 ALA A   3       5.450  -0.020  -2.980  1.00  0.00           H\n"
        "ATOM     30  HB3 ALA A   3       4.560  -1.280  -2.120  1.00  0.00           H\n"
        "ATOM     31  C   ALA A   3       6.550   1.050  -0.650  1.00  0.00           C\n"
        "ATOM     32  O   ALA A   3       6.550   2.220  -1.050  1.00  0.00           O\n"
    )
    (tmp_path / "ALA2.pdb").write_text(
        "ATOM     11  N   ALA A   2       0.600   0.580   0.000  1.00  0.00           N\n"
        "ATOM     12  H   ALA A   2       0.600  -0.420   0.000  1.00  0.00           H\n"
        "ATOM     13  CA  ALA A   2       1.850   1.320   0.000  1.00  0.00           C\n"
        "ATOM     14  HA  ALA A   2       1.850   1.950  -0.880  1.00  0.00           H\n"
        "ATOM     15  CB  ALA A   2       2.050   2.200   1.240  1.00  0.00           C\n"
        "ATOM     16  HB1 ALA A   2       1.150   2.800   1.400  1.00  0.00           H\n"
        "ATOM     17  HB2 ALA A   2       2.900   2.860   1.100  1.00  0.00           H\n"
        "ATOM     18  HB3 ALA A   2       2.240   1.580   2.110  1.00  0.00           H\n"
        "ATOM     19  C   ALA A   2       3.050   0.380  -0.100  1.00  0.00           C\n"
        "ATOM     20  O   ALA A   2       3.050  -0.800   0.250  1.00  0.00           O\n"
    )
    (tmp_path / "water.pdb").write_text("18.0 SPHERE\n")
    SpherePrep(
        input_pdb="protein.pdb",
        prepared_pdb="protein_processed.pdb",
        force_field="AMBER14sb",
        center=[2.05, 2.20, 1.24],
        radius=18.0,
        total_charge=-1,
        residues=[
            ResidueMapping(q_number=1, pdb_number=1, chain="A", name="ALA"),
            ResidueMapping(q_number=2, pdb_number=2, chain="A", name="ASP"),
            ResidueMapping(q_number=3, pdb_number=3, chain="A", name="ALA"),
        ],
    ).write(tmp_path)

    # Point LOCAL cluster QPREP to compiled binary
    local_cfg = dict(CLUSTER_DICT["LOCAL"])
    local_cfg["QPREP"] = str(QPREP)
    monkeypatch.setitem(CLUSTER_DICT, "LOCAL", local_cfg)
    # Bypass _LOCAL_CLUSTERS guard in write_runfile for LOCAL or use ILF_SERIAL with patched QPREP
    ilf_cfg = dict(CLUSTER_DICT["ILF_SERIAL"])
    ilf_cfg["QPREP"] = str(QPREP)
    monkeypatch.setitem(CLUSTER_DICT, "ILF_SERIAL", ilf_cfg)

    run = QresFEP(
        mutation="ASP2ALA",
        chain="A",
        system="tripeptide",
        force_field="AMBER14sb",
        cluster="ILF_SERIAL",
        windows=3,
        sampling="linear",
        tripeptide_flanks="X",
        eq5_steps=20,
        production_steps=20,
        write_trajectories=False,
        softcore_method="beutler",
        thermostat="csvr",
        tau_t=100.0,
        replicates=1,
        seeds=[42],
        workdir=tmp_path,
    )
    fep_dir = run.run()
    inp_dir = fep_dir / "inputfiles"

    # Run eq1 (with shortened 20 steps) -> mid-lambda md_1_0500_0500.inp with real qdyn
    eq1_txt = re.sub(r"steps\s+\d+", "steps                     20", (inp_dir / "eq1.inp").read_text())
    eq1_txt = eq1_txt.replace("SEED_VAR", "42").replace("FEP_VAR", "FEP1.fep").replace("T_VAR", "298")
    (inp_dir / "eq1_short.inp").write_text(eq1_txt)
    r_eq = subprocess.run([str(QDYN), "eq1_short.inp"], cwd=inp_dir, capture_output=True, text=True)
    assert r_eq.returncode == 0 and "terminated normally" in r_eq.stdout, r_eq.stdout[-500:]

    md_inp = sorted(inp_dir.glob("md_1_*.inp"))[1]
    md_txt = md_inp.read_text().replace("FEP_VAR", "FEP1.fep").replace("T_VAR", "298")
    md_txt = md_txt.replace("restart                   eq5.re", "restart                   eq1.re")
    md_txt = re.sub(r"restart\s+md_1_\S+\.re", "restart                   eq1.re", md_txt)
    assert "perstate_born_correction  on" in md_txt
    assert "charge_correction         off" in md_txt
    (inp_dir / "test_beutler.inp").write_text(md_txt)

    r_md = subprocess.run([str(QDYN), "test_beutler.inp"], cwd=inp_dir, capture_output=True, text=True)
    assert r_md.returncode == 0 and "terminated normally" in r_md.stdout, r_md.stdout[-600:]
    assert "Nonlinear softcore lambda-dependent SBC dynamics enabled." in r_md.stdout

    # Verify finite foreign work (.fhe) output produced under perstate_born_correction
    fhe_files = list(inp_dir.glob("*.fhe"))
    assert len(fhe_files) == 1
    data_lines = [ln for ln in fhe_files[0].read_text().splitlines() if ln.strip() and not ln.startswith("#")]
    assert len(data_lines) >= 1
    vals = [float(tok) for tok in data_lines[-1].split()[1:]]
    assert all(math.isfinite(v) for v in vals)
