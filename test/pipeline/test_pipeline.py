"""Tests for the workflow tools in QligFEP.pipeline.

Unit tests need nothing but Python. The integration tests run on the precomputed tutorial data in
tutorials/ (trimmed finished runs) and need no Q binaries: check, stage and the analysers only read
logs and qfep.out files.
"""

import csv
import math
import shutil
from pathlib import Path

import matplotlib
import pytest

matplotlib.use("Agg")

from QligFEP.pipeline import analysis, qligfep_setup, qresfep_setup, workflow  # noqa: E402

TUTORIALS = Path(__file__).resolve().parents[2] / "tutorials"
SOLUBLE_RESFEP = TUTORIALS / "soluble" / "qresfep" / "precomputed" / "legs"
MEMBRANE_RESFEP = TUTORIALS / "membrane" / "qresfep" / "precomputed" / "legs"
SOLUBLE_WINDOWED = TUTORIALS / "soluble" / "qligfep" / "precomputed" / "4_fep"
SOLUBLE_NEQ = TUTORIALS / "soluble" / "qligfep_neq" / "precomputed" / "4_fep"


# ----------------------------------------------------------------------------------- units
@pytest.mark.parametrize(
    "values, expected",
    [(["1", "2", "3"], [1, 2, 3]), (["1-3"], [1, 2, 3]), (["1,4-6"], [1, 4, 5, 6]), (["3", "1-2"], [1, 2, 3])],
)
def test_replicate_list(values, expected):
    assert workflow.replicate_list(values) == expected


def test_replicate_list_rejects_descending():
    with pytest.raises(ValueError):
        workflow.replicate_list(["3-1"])


def test_compress_for_sbatch_array():
    assert workflow.compress([1, 2, 3, 5, 7, 8]) == "1-3,5,7-8"


def _qdyn_log(tmp_path, head, tail):
    log = tmp_path / "eq5.log"
    log.write_text(
        "No. of solute atoms     =       1000\nNo. of solvent atoms    =       2000\n"
        "No. of excluded atoms   =        500\nNumber of shake constraints =      0\n" + head + "\n" + tail + "\n"
    )
    return log


def test_excluded_temperature_reads_t_excl(tmp_path):
    log = _qdyn_log(
        tmp_path,
        "Excluded atoms coupled to their own heat bath.",
        "Temperature at step    5000:         T_tot=     300.0         T_free=     299.0\n"
        "                             T_excl=     301.5",
    )
    assert workflow.excluded_temperature(log) == pytest.approx(301.5)


def test_excluded_temperature_frozen(tmp_path):
    log = _qdyn_log(tmp_path, "Excluded atoms are frozen at their current positions.", "")
    assert workflow.excluded_temperature(log) == "frozen"


def test_excluded_temperature_estimated_from_t_tot(tmp_path):
    # Older engines print only T_tot and T_free: the excluded atoms make up the difference.
    log = _qdyn_log(tmp_path, "", "Temperature at step    5000:         T_tot=     600.0         T_free=     300.0")
    # 3000 atoms (9000 dof), 500 excluded (1500 dof): T_excl = (600*9000 - 300*7500) / 1500
    assert workflow.excluded_temperature(log) == pytest.approx(2100.0)


def test_lj_to_geometric_matches_opls_ct(tmp_path):
    """sigma 3.5 A, eps 0.066 kcal/mol (OPLS CT) gives Q's geometric A/B, as type C135 in OPLSAAM.prm."""
    r_star = 3.5 * 2 ** (1 / 6) / 2
    prm = tmp_path / "lig.prm"
    prm.write_text(
        "[options]\n\n[atom_types]\n"
        "c1      {0:.6f}     0.0000    0.0660   {0:.6f}    0.0330   12.011\n\n[bonds]\n".format(r_star)
    )
    qligfep_setup.lj_to_geometric(prm)
    fields = [line.split() for line in prm.read_text().splitlines() if line.startswith("c1")][0]
    a, b = float(fields[1]), float(fields[3])
    assert a == pytest.approx(944.5180, abs=0.01)
    assert b == pytest.approx(22.0296, abs=0.001)
    assert (tmp_path / "lig.prm.rstar_eps").exists()


def _atom(name, resname, resid, xyz, el):
    return {"name": name, "resname": resname, "chain": "A", "resid": "{:>4} ".format(resid), "xyz": xyz, "el": el}


def test_split_charmm_caps_makes_ace():
    atoms = [
        _atom("CAY", "ALA", 1, (0.0, 0.0, 0.0), "C"),
        _atom("HY1", "ALA", 1, (1.0, 0.0, 0.0), "H"),
        _atom("CY", "ALA", 1, (0.0, 1.5, 0.0), "C"),
        _atom("OY", "ALA", 1, (0.0, 2.7, 0.0), "O"),
        _atom("N", "ALA", 1, (1.3, 2.0, 0.0), "N"),
        _atom("CA", "ALA", 1, (2.5, 2.5, 0.0), "C"),
    ]
    out, caps = qligfep_setup.split_charmm_caps(atoms)
    assert caps["ACE"] == 1
    ace = [a for a in out if a["resname"] == "ACE"]
    assert {a["name"] for a in ace} == {"CAY", "HY1", "CY", "OY"}
    assert all(a["resid"].strip() == "0" for a in ace)
    assert [a["resname"] for a in out[:4]] == ["ACE"] * 4  # the cap comes before its residue


def test_add_charge_groups(tmp_path):
    lib = tmp_path / "lig.lib"
    lib.write_text(
        "{LIG}\n[atoms]\n 1 C1 c1 -0.1\n 2 O1 o1 -0.5\n 3 H1 h1 0.1\n 4 H2 h2 0.5\n"
        "[bonds]\nC1 O1\nC1 H1\nO1 H2\n"
    )
    assert qresfep_setup.add_charge_groups(str(lib)) == 2
    groups = lib.read_text().split("[charge_groups]")[1].split()
    assert groups == ["C1", "H1", "O1", "H2"]
    assert qresfep_setup.add_charge_groups(str(lib)) == 0  # already present: untouched


def test_parse_mutation():
    assert qresfep_setup.parse_mutation("S242A") == ("SER", 242, "ALA")
    assert qresfep_setup.parse_mutation("LEU39ALA") == ("LEU", 39, "ALA")


# ----------------------------------------------------------------- tutorial data (integration)
needs_tutorials = pytest.mark.skipif(not SOLUBLE_RESFEP.is_dir(), reason="tutorial data not present")


@needs_tutorials
def test_check_reports_ready(capsys):
    assert workflow.main([str(SOLUBLE_RESFEP), "--check"]) == 0
    out = capsys.readouterr().out
    assert "FEP_LEU39ALA" in out and "ready" in out


@needs_tutorials
def test_stage_renumbers_usable_replicates(tmp_path):
    staged = tmp_path / "analysis"
    assert workflow.main([str(MEMBRANE_RESFEP), "--stage", str(staged)]) == 0
    rows = list(csv.DictReader(open(staged / "replicate_map.tsv"), delimiter="\t"))
    assert {r["leg"] for r in rows} == {"holo", "apo", "tripeptide"}
    assert sorted(int(r["analysis_replicate"]) for r in rows if r["leg"] == "holo") == [1, 2, 3]
    assert (staged / "holo" / "FEP_SER242ALA" / "inputfiles").is_symlink()


@needs_tutorials
@pytest.mark.parametrize(
    "method, source, extra, column, expected",
    [
        ("resfep", SOLUBLE_RESFEP, ["--no-convergence"], "ddG_fold", 2.12),
        ("resfep", MEMBRANE_RESFEP, ["--no-convergence"], "ddG_bind", -2.10),
        ("windowed", SOLUBLE_WINDOWED, ["--no-convergence", "--target", "bnz_tol"], "ddG", 1.65),
        ("neq", SOLUBLE_NEQ, [], "ddG", 0.924),
    ],
)
def test_analysis_reproduces_tutorial_results(tmp_path, method, source, extra, column, expected):
    copy = tmp_path / source.name
    shutil.copytree(source, copy, symlinks=True)
    out = tmp_path / "staged"
    assert analysis.main([method, str(copy), "--out", str(out)] + extra) == 0
    rows = list(csv.DictReader(open(out / "analysis_summary.csv")))
    assert len(rows) == 1
    assert math.isclose(float(rows[0][column]), expected, abs_tol=0.006)
