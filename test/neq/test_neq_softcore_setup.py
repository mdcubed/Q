"""Setup & analysis tests for Track F6: NEQ nonlinear softcore, CWT/Born, and Crooks BAR bootstrap."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from QligFEP.analyze_neq import (
    analyze_edge,
    analyze_leg,
    bootstrap_bar_delta_f,
    parse_arguments as parse_analyze_arguments,
)
from QligFEP.CLI.parser_base import parse_arguments as parse_setup_arguments
from QligFEP.qligfep import COUNTER_WATER_RESNAME, QligFEP, nonlinear_softcore_activation


COMPLETE = "qdyn version 6.0.1 terminated normally.\n"


def _write_switch_log(path: Path, work: float) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        f"At step 100, work accumulated was   {work:.16E} and dU and dlambda were 0.1 0.1\n{COMPLETE}"
    )


@pytest.mark.parametrize("method", ["standard", "beutler", "gapsys"])
def test_neq_setup_all_softcore_methods(tmp_path, monkeypatch, method):
    """QligFEP supports NEQ setups with standard, beutler, and gapsys softcore."""
    monkeypatch.setattr(
        "QligFEP.qligfep.read_pdb_to_dataframe",
        lambda _: pd.DataFrame({"residue_name": ["LIG", "HOH"]}),
    )
    run = QligFEP(
        "a",
        "b",
        "AMBER14sb",
        "water",
        cluster="SNELLIUS",
        neq=True,
        softcore_method=method,
        fast_nonbond="on",
    )
    changes = [(1, "C", "DUM"), (2, "H", "DUM"), (3, "DUM", "C"), (4, "DUM", "H")]
    charges = [(1, -0.1, 0.0), (2, 0.1, 0.0), (3, 0.0, -0.1), (4, 0.0, 0.1)]
    run.write_FEP_file(
        charges,
        changes,
        ["C 1.9 0.1 0 0 1.9 0.05 12.011", "H 0 0 0 0 0 0 1.008"],
        str(tmp_path),
        2,
        2,
    )
    fep_text = (tmp_path / "FEP1.fep").read_text()
    if method == "standard":
        assert "softcore_use_max_potential on" in fep_text
        assert "softcore_method" not in fep_text
    else:
        assert "softcore_use_max_potential off" in fep_text
        assert f"softcore_method {method}" in fep_text

    files = run.write_MD_neq(str(tmp_path), 2, 2, [])
    for fname in ("eq1.inp", "eq5.inp", "relax_0.inp", "eq6_0.inp", "neq_0.inp", "neq_1.inp"):
        assert fname in files
        text = (tmp_path / fname).read_text()
        assert "lrf                       on" in text
        assert "nb_precision              double" in text
    assert "perstate_born_correction" not in (tmp_path / "neq_0.inp").read_text()
    assert "[lambda_scaling]" in (tmp_path / "neq_0.inp").read_text()
    assert "[lambda_scaling]" in (tmp_path / "neq_1.inp").read_text()


@pytest.mark.parametrize("method", ["beutler", "gapsys"])
def test_neq_charge_changing_born_and_lrf_emitted(tmp_path, monkeypatch, method):
    """Charge-changing nonlinear NEQ (without CWT) emits perstate_born_correction on + LRF on."""
    monkeypatch.setattr(
        "QligFEP.qligfep.read_pdb_to_dataframe",
        lambda _: pd.DataFrame({"residue_name": ["LIG", "HOH"]}),
    )
    run = QligFEP(
        "a",
        "b",
        "AMBER14sb",
        "water",
        cluster="SNELLIUS",
        neq=True,
        softcore_method=method,
        charge_method="none",
    )
    run.same_charge = False
    changes = [(1, "C", "DUM"), (2, "H", "DUM")]
    charges = [(1, -1.0, 0.0), (2, 0.0, 0.0)]
    run.write_FEP_file(
        charges,
        changes,
        ["C 1.9 0.1 0 0 1.9 0.05 12.011", "H 0 0 0 0 0 0 1.008"],
        str(tmp_path),
        2,
        0,
    )
    assert run._charge_changing_nonlinear is True
    run.write_MD_neq(str(tmp_path), 2, 0, [])
    for fname in ("eq1.inp", "eq5.inp", "relax_0.inp", "eq6_0.inp", "neq_0.inp", "neq_1.inp"):
        text = (tmp_path / fname).read_text()
        assert "lrf                       on" in text
        assert "charge_correction         off" in text
        assert "perstate_born_correction  on" in text
        assert "polarization_adaptation   off" in text
        assert "polarization_zero_offsets on" in text


@pytest.mark.parametrize("method", ["beutler", "gapsys"])
def test_cwt_counter_water_nonlinear_neq_softcore_flags(tmp_path, monkeypatch, method):
    """CWT co-alchemical water activates nonlinear softcore on H <-> DUM and keeps net dQ=0."""
    monkeypatch.setattr(
        "QligFEP.qligfep.read_pdb_to_dataframe",
        lambda _: pd.DataFrame({"residue_name": ["LIG", COUNTER_WATER_RESNAME, "HOH"]}),
    )
    run = QligFEP(
        "a",
        "b",
        "AMBER14sb",
        "water",
        cluster="SNELLIUS",
        neq=True,
        softcore_method=method,
        charge_method="coalchemical_water",
    )
    run.same_charge = False
    # Mock place_counter_water output: state 1 has SOD (+1), state 2 has TIP3P water (0)
    run.counter_water_atoms = [
        {
            "topology_indices": [10, 11, 12],
            "qatoms": [
                {
                    "charge_s1": 1.0,
                    "charge_s2": -0.834,
                    "type_s1": "SOD",
                    "type_s2": "OW",
                    "softcore_s1": "0",
                    "softcore_s2": "0",
                },
                {
                    "charge_s1": 0.0,
                    "charge_s2": 0.417,
                    "type_s1": "DUM",
                    "type_s2": "HW",
                    "softcore_s1": "0",
                    "softcore_s2": "1",
                },
                {
                    "charge_s1": 0.0,
                    "charge_s2": 0.417,
                    "type_s1": "DUM",
                    "type_s2": "HW",
                    "softcore_s1": "0",
                    "softcore_s2": "1",
                },
            ],
        }
    ]
    run.counter_ion_vdw = ["SOD 1.37 0.015 0 0 1.37 0.007 22.99", "OW 1.77 0.152 0 0 1.77 0.076 16.0"]
    changes = [(1, "C", "DUM")]
    charges = [(1, -1.0, 0.0)]  # balanced by CWT (+1.0 -> 0.0)
    run.write_FEP_file(
        charges,
        changes,
        ["C 1.9 0.1 0 0 1.9 0.05 12.011"],
        str(tmp_path),
        1,
        0,
    )
    assert run._charge_changing_nonlinear is False
    fep_text = (tmp_path / "FEP1.fep").read_text()
    sc_rows = [
        line.split() for line in fep_text.split("[softcore]")[1].split("[")[0].splitlines() if line.strip()
    ]
    # Atom 1 (C->DUM): 1 0; Atom 2 (SOD->OW): 0 0; Atoms 3,4 (DUM->HW): 0 1
    assert [r[1:] for r in sc_rows] == [["1", "0"], ["0", "0"], ["0", "1"], ["0", "1"]]

    # Verify non-Born path is taken since total Q-region charge is balanced
    run.write_MD_neq(str(tmp_path), 1, 0, [])
    assert "perstate_born_correction" not in (tmp_path / "neq_0.inp").read_text()


def test_cli_accepts_neq_with_softcore_method(monkeypatch):
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "qligfep",
            "-l1",
            "ligA",
            "-l2",
            "ligB",
            "-FF",
            "AMBER14sb",
            "-s",
            "water",
            "-c",
            "SNELLIUS",
            "--neq",
            "-sc",
            "beutler",
        ],
    )
    args = parse_setup_arguments("QligFEP")
    assert args.neq is True
    assert args.softcore_method == "beutler"


def test_bootstrap_bar_delta_f_10000_crooks_accuracy():
    """Vectorized 10,000-resample BAR bootstrap recovers true Crooks dF and coverage."""
    from scipy.stats import norm

    true_df = 3.4
    sigma = 1.8
    var = sigma**2
    n = 400
    a = true_df + var / 2.0
    q = (np.arange(n) + 0.5) / n
    wf = a + sigma * norm.ppf(q)
    wr = (var - a) + sigma * norm.ppf(q)

    res = bootstrap_bar_delta_f(wf, wr, beta=1.0, n_bootstrap=10000, confidence=0.95, seed=7)
    assert res["n_bootstrap"] == 10000
    assert res["dF"] == pytest.approx(true_df, abs=0.02)
    assert res["bootstrap_mean"] == pytest.approx(true_df, abs=0.05)
    assert res["ci_low"] < res["dF"] < res["ci_high"]
    assert res["ci_low"] <= true_df <= res["ci_high"]
    assert 0.05 < res["bootstrap_std"] < 0.35


def test_analyze_edge_populates_bootstrap_ci_columns(tmp_path, monkeypatch):
    """analyze_leg and analyze_edge compute pooled Crooks BAR dF/ddG + 10,000 bootstrap CIs."""
    prot_dir = tmp_path / "2.protein" / "FEP_a_b"
    wat_dir = tmp_path / "1.water" / "FEP_a_b"
    rng = np.random.default_rng(123)
    # True protein dF = 4.0, water dF = 1.5 -> true ddG = 2.5 (kT units)
    for rep in ("1", "2"):
        for i in range(15):
            _write_switch_log(prot_dir / "298" / rep / f"neq_1_{i}.log", float(rng.normal(4.5, 1.0)))
            _write_switch_log(prot_dir / "298" / rep / f"neq_0_{i}.log", float(rng.normal(-3.5, 1.0)))
            _write_switch_log(wat_dir / "298" / rep / f"neq_1_{i}.log", float(rng.normal(2.0, 1.0)))
            _write_switch_log(wat_dir / "298" / rep / f"neq_0_{i}.log", float(rng.normal(-1.0, 1.0)))

    edge = analyze_edge("FEP_a_b", prot_dir, wat_dir, beta=1.0, work_units="kT", temperature=298.0)
    assert edge["ddG_ci_low_kcal"] < edge["ddG_pooled_kcal"] < edge["ddG_ci_high_kcal"]
    assert np.isfinite(edge["ddG_boot_std_kcal"]) and edge["ddG_boot_std_kcal"] > 0.0

    monkeypatch.setattr(sys, "argv", ["qligfep_neq_analyze", "--bootstrap", "2000", "--confidence", "0.90"])
    parsed = parse_analyze_arguments()
    assert parsed.bootstrap == 2000
    assert parsed.confidence == pytest.approx(0.90)
