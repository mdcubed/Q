"""Tests for [FEP] softcore_qsolute_offset (last_type default vs atom_type opt-in)."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest

from _qio import read_en_records
from test_foreign_work import ROOT, arithmetic_topology, geometric_carbon

Q6_SRC = ROOT / "src" / "q6"
Q6_BIN = Q6_SRC / "bin" / "q6"
QDYN = Path(os.environ.get("QDYN", str(Q6_BIN / "qdyn")))
if not QDYN.is_file():
    QDYN = Q6_SRC / "qdyn"
QDYNP = Path(os.environ.get("QDYNP", str(Q6_BIN / "qdynp")))
if not QDYNP.is_file():
    QDYNP = Q6_SRC / "qdynp"


def _require_qdyn() -> Path:
    if not QDYN.is_file():
        pytest.skip("qdyn binary not built")
    return QDYN


def _write_qsolute_case(
    workdir: Path,
    *,
    rule: str = "arithmetic",
    offset_mode: str | None = None,
    lib_charges: bool = False,
    softcore_alpha: float = 20.0,
) -> None:
    """Create a 6-Q-atom / 6-non-Q-solute-atom benzene-vacuum fixture.

    Atoms 7..12 (H) are Q-atoms; atoms 1..6 (C, iac != natyps) are non-Q solute
    atoms placed in the Q-Q/Q-solute list (nbqq). Because iac(C) != natyps and
    softcore_use_max_potential=on, last_type (natyps) vs atom_type (iacj)
    produces a distinct soft-core lookup offset on Q-solute pairs.
    """
    top_src = ROOT / "test/data/topology/benzene-vacuum.top"
    if rule == "geometric":
        (workdir / "test.top").write_text(top_src.read_text())
        a, b, a14, b14 = geometric_carbon()
        hydrogen = f"HA {a:.4f} {b:.4f} 0 0 {a14:.4f} {b14:.4f} 1.008"
    else:
        (workdir / "test.top").write_text(arithmetic_topology(top_src))
        hydrogen = "HA 1.9 0.1 0 0 1.9 0.05 1.008"

    offset_line = f"softcore_qsolute_offset {offset_mode}\n" if offset_mode is not None else ""
    lib_line = "qq_use_library_charges on\n" if lib_charges else ""

    (workdir / "test.fep").write_text(
        "[FEP]\n"
        "states 2\n"
        "softcore_method standard\n"
        "softcore_use_max_potential on\n"
        f"{lib_line}"
        f"{offset_line}"
        "[atoms]\n"
        "1 7\n2 8\n3 9\n4 10\n5 11\n6 12\n"
        "[atom_types]\n"
        f"{hydrogen}\n"
        "DUM 0 0 0 0 0 0 1.008\n"
        "[change_atoms]\n"
        "1 HA DUM\n2 HA DUM\n3 HA DUM\n4 HA DUM\n5 HA DUM\n6 HA DUM\n"
        "[change_charges]\n"
        "1 0.115 0.0\n2 0.115 0.0\n3 0.115 0.0\n"
        "4 0.115 0.0\n5 0.115 0.0\n6 0.115 0.0\n"
        "[softcore]\n"
        + "\n".join(f"{i} {softcore_alpha} 0" for i in range(1, 7))
        + "\n"
    )

    (workdir / "test.inp").write_text(
        "[MD]\n"
        "steps 2\n"
        "stepsize 0.5\n"
        "temperature 300.0\n"
        "initial_temperature 300.0\n"
        "random_seed 7\n"
        "bath_coupling 50.0\n"
        "lrf off\n"
        "[cut-offs]\n"
        "solute_solute 10.0\n"
        "solute_solvent 10.0\n"
        "solvent_solvent 10.0\n"
        "q_atom 99.0\n"
        "lrf 99.0\n"
        "[intervals]\n"
        "non_bond 10\n"
        "output 1\n"
        "energy 1\n"
        "[files]\n"
        "topology test.top\n"
        "fep test.fep\n"
        "final test.re\n"
        "energy test.en\n"
        "[lambdas]\n"
        "1.0 0.0\n"
    )


def _run_qdyn(workdir: Path, *, mpi: bool = False, expect_fail: bool = False) -> str:
    if mpi:
        if not QDYNP.is_file() or shutil.which("mpirun") is None:
            pytest.skip("qdynp or mpirun not available")
        cmd = ["mpirun", "-np", "2", str(QDYNP), "test.inp"]
    else:
        cmd = [str(_require_qdyn()), "test.inp"]
    res = subprocess.run(cmd, cwd=workdir, capture_output=True, text=True, timeout=60)
    out = res.stdout + res.stderr
    if expect_fail:
        assert res.returncode != 0 or "terminated normally" not in res.stdout
        return out
    assert res.returncode == 0, out[-3000:]
    assert "terminated normally" in res.stdout, out[-3000:]
    return out


def test_softcore_qsolute_offset_parsing_and_fail_fast(tmp_path: Path):
    """Omitted defaults to last_type; unknown token fails fast."""
    d_def = tmp_path / "def"
    d_last = tmp_path / "last"
    d_atom = tmp_path / "atom"
    d_bad = tmp_path / "bad"
    for d in (d_def, d_last, d_atom, d_bad):
        d.mkdir()

    _write_qsolute_case(d_def, offset_mode=None)
    _write_qsolute_case(d_last, offset_mode="LAST_TYPE")
    _write_qsolute_case(d_atom, offset_mode="ATOM_TYPE")
    _write_qsolute_case(d_bad, offset_mode="invalid_offset")

    _run_qdyn(d_def)
    _run_qdyn(d_last)
    out_atom = _run_qdyn(d_atom)
    assert "Soft-core Q-solute offset: atom_type" in out_atom

    en_def = read_en_records(d_def / "test.en", nstates=2)
    en_last = read_en_records(d_last / "test.en", nstates=2)
    assert en_def["qp_vdw"] == pytest.approx(en_last["qp_vdw"], abs=0.0)
    assert en_def["total"] == pytest.approx(en_last["total"], abs=0.0)

    bad_out = _run_qdyn(d_bad, expect_fail=True)
    assert "softcore_qsolute_offset must be atom_type or last_type" in bad_out


@pytest.mark.parametrize("rule", ["arithmetic", "geometric"])
@pytest.mark.parametrize("lib_charges", [False, True])
def test_softcore_qsolute_offset_energy_delta(tmp_path: Path, rule: str, lib_charges: bool):
    """atom_type vs last_type produces a nonzero Q-protein/Q-solute vdW energy delta."""
    d_last = tmp_path / "last"
    d_atom = tmp_path / "atom"
    d_last.mkdir()
    d_atom.mkdir()

    _write_qsolute_case(d_last, rule=rule, offset_mode="last_type", lib_charges=lib_charges)
    _write_qsolute_case(d_atom, rule=rule, offset_mode="atom_type", lib_charges=lib_charges)

    _run_qdyn(d_last)
    _run_qdyn(d_atom)

    en_last = read_en_records(d_last / "test.en", nstates=2)
    en_atom = read_en_records(d_atom / "test.en", nstates=2)

    # State 1 has alpha=20 (softcore with nonzero LJ) so Q-solute nbqq entries differ between natyps and iac(j);
    # State 2 has alpha=0 (hardcore) so state 2 must match identically.
    assert en_atom["qp_vdw"][0, 1] == pytest.approx(en_last["qp_vdw"][0, 1], abs=1e-12)
    delta_qp_vdw = abs(float(en_atom["qp_vdw"][0, 0] - en_last["qp_vdw"][0, 0]))
    assert delta_qp_vdw > 1e-4, f"Expected nonzero Q-solute softcore delta, got {delta_qp_vdw}"


@pytest.mark.skipif(os.environ.get("Q_TEST_MPI") != "1", reason="set Q_TEST_MPI=1 to run MPI checks")
def test_softcore_qsolute_offset_mpi_broadcast_parity(tmp_path: Path):
    """2-rank qdynp broadcasts softcore_qsolute_atom_type and matches serial energy."""
    d_ser = tmp_path / "ser"
    d_mpi = tmp_path / "mpi"
    d_ser.mkdir()
    d_mpi.mkdir()

    _write_qsolute_case(d_ser, rule="arithmetic", offset_mode="atom_type")
    _write_qsolute_case(d_mpi, rule="arithmetic", offset_mode="atom_type")

    _run_qdyn(d_ser, mpi=False)
    _run_qdyn(d_mpi, mpi=True)

    en_ser = read_en_records(d_ser / "test.en", nstates=2)
    en_mpi = read_en_records(d_mpi / "test.en", nstates=2)
    assert en_mpi["qp_vdw"][0, 0] == pytest.approx(en_ser["qp_vdw"][0, 0], abs=1e-10)
    assert en_mpi["total"][0, 0] == pytest.approx(en_ser["total"][0, 0], abs=1e-10)
