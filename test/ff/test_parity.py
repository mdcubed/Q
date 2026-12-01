"""Offline and live parity tests comparing Q6 vacuum energies/forces/topology vs OpenMM."""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

try:
    import pytest
except ImportError:  # pragma: no cover - allow running standalone in openff_q without pytest
    class _DummyMark:
        def __getattr__(self, _name: str) -> Any:
            def _decorator(*args: Any, **kwargs: Any) -> Any:
                if len(args) == 1 and callable(args[0]) and not kwargs:
                    return args[0]
                return lambda fn: fn

            return _decorator

    class _FallbackPytest:
        mark = _DummyMark()

        @staticmethod
        def skip(msg: str = "") -> None:
            print(f"SKIP: {msg}")

    pytest = _FallbackPytest()  # type: ignore[assignment]
else:
    pytestmark = pytest.mark.filterwarnings("ignore:Unknown pytest\\.mark\\.openff:pytest.PytestUnknownMarkWarning")

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = Path(__file__).resolve().parent / "data"
CACHE_DIR = DATA_DIR / "parity_openff230"
MANIFEST_PATH = CACHE_DIR / "manifest.json"

sys.path.insert(0, str(ROOT / "src"))

from QligFEP.forcefields import parity  # noqa: E402
from QligFEP.forcefields.parity import (  # noqa: E402
    OpenMMReferenceResult,
    compare_q_vs_openmm,
    read_en_records,
    read_q_restart,
    read_q_topology,
    run_q_vacuum,
    write_q_restart,
)


def _has_openff() -> bool:
    try:
        import openff.interchange  # noqa: F401
        import openff.toolkit  # noqa: F401
        import openmm  # noqa: F401

        return True
    except ImportError:
        return False


def _load_manifest() -> dict[str, Any]:
    return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))


_LEGACY_OPTIONS = (
    "[options]\n"
    "name                           legacy_amber_test\n"
    "type                           AMBER\n"
    "vdw_rule                       arithmetic\n"
    "scale_14                       0.8333\n"
    "switch_atoms                   off\n"
    "improper_potential             periodic\n"
    "improper_definition            explicit\n"
    "coulomb_constant               332.0637\n"
)


def _with_legacy_options(prm_path: Path, out_path: Path) -> Path:
    text = prm_path.read_text(encoding="utf-8")
    out_path.write_text(text.replace("[options]", _LEGACY_OPTIONS, 1), encoding="utf-8")
    return out_path


def test_existing_ff_data_topology_reader(tmp_path: Path | None = None) -> None:
    """Ported Q topology reader handles existing test/ff/data/{benzene,toluene,benzylammonium}.* cleanly."""
    with tempfile.TemporaryDirectory() as tmp:
        wdir = Path(tmp)
        for name, expected_n, min_imps in (
            ("benzene", 12, 6),
            ("toluene", 15, 6),
            ("benzylammonium", 18, 6),
        ):
            prm_with_opts = _with_legacy_options(DATA_DIR / f"{name}.prm", wdir / f"{name}_opts.prm")
            res = run_q_vacuum(
                DATA_DIR / f"{name}.lib",
                prm_with_opts,
                DATA_DIR / f"{name}.pdb",
                workdir=wdir / name,
            )
            top = res.topology
            assert top.natoms == expected_n
            assert len(top.impropers) >= min_imps
            assert top.masses.shape == (expected_n,)
            assert np.all(top.masses > 1.0)
            assert top.charges.shape == (expected_n,)
            assert not res.missing_warnings
            assert top.exclusions
            assert top.effective_pair14 == (top.raw_pair14 - top.exclusions)


def test_read_en_records_matches_test_qio() -> None:
    """parity.read_en_records matches test/q6/_qio.py bit-for-bit on real qdyn .en output."""
    qio_dir = ROOT / "test" / "q6"
    sys.path.insert(0, str(qio_dir))
    try:
        import _qio  # type: ignore[import-not-found]
    finally:
        if str(qio_dir) in sys.path:
            sys.path.remove(str(qio_dir))

    with tempfile.TemporaryDirectory() as tmp:
        wdir = Path(tmp)
        run_q_vacuum(
            CACHE_DIR / "ligands" / "benzene.lib",
            CACHE_DIR / "ligands" / "benzene.prm",
            CACHE_DIR / "ligands" / "benzene.pdb",
            workdir=wdir,
        )
        en_path = wdir / "vac.en"
        got = read_en_records(en_path, nstates=1)
        ref = _qio.read_en_records(en_path, nstates=1)
        assert set(got.keys()) == set(ref.keys())
        for field in got:
            np.testing.assert_allclose(got[field], ref[field], rtol=0.0, atol=0.0)


def test_write_and_read_q_restart_roundtrip() -> None:
    """Binary Q6 restart writer/reader roundtrips float64 coordinates and velocities."""
    coords = np.array([[0.125, -1.5, 2.75], [3.0, 4.25, -0.5]], dtype=np.float64)
    vels = np.array([[0.0, 0.01, -0.02], [0.03, 0.0, 0.0]], dtype=np.float64)
    with tempfile.TemporaryDirectory() as tmp:
        re_path = Path(tmp) / "test.re"
        write_q_restart(re_path, coords, vels)
        got_x, got_v = read_q_restart(re_path, natoms=2)
        np.testing.assert_allclose(got_x, coords, rtol=0.0, atol=0.0)
        np.testing.assert_allclose(got_v, vels, rtol=0.0, atol=0.0)


def test_cached_fixture_motif_coverage() -> None:
    """Cached test/ff/data/parity_openff230 fixture covers >=40 public molecules & required motifs."""
    manifest = _load_manifest()
    mols = manifest["molecules"]
    names = {m["name"] for m in mols}
    tags = {t for m in mols for t in m["tags"]}

    assert len(mols) >= 40
    assert {"benzene", "toluene"}.issubset(names)
    assert any(m["has_negative_improper_k"] for m in mols), "Missing i5 negative-k improper motif"
    assert any(m["has_multiterm_torsion"] for m in mols), "Missing multi-term torsion motif"
    assert any(m["natoms"] > 99 and "halogen_cl" in m["tags"] for m in mols), (
        "Missing >99-atom 2-letter element ligand"
    )
    required_tags = {
        "ring3",
        "ring4",
        "ring5",
        "ring6",
        "fused_6_6",
        "fused_6_5",
        "amide_improper",
        "aromatic_n_improper",
        "sulfonamide_improper",
        "nitro_improper",
        "i5_negative_improper",
        "carboxylate",
        "ammonium",
        "amidinium",
        "phosphate",
        "halogen_f",
        "halogen_cl",
        "halogen_br",
        "halogen_i",
        "p_v",
        "svi",
    }
    missing = required_tags - tags
    assert not missing, f"Missing required motif tags in manifest: {sorted(missing)}"


def test_ring_14_and_exclusion_precedence() -> None:
    """Q list14-minus-listex and listex match OpenMM exceptions on 3-, 4-, 5-, and fused rings."""
    manifest = _load_manifest()
    ring_names = {
        "methylcyclopropane",
        "oxirane",
        "cyclopropanecarboxylate",
        "cyclobutane",
        "oxetane",
        "cyclobutanone",
        "cyclopentane",
        "tetrahydrofuran",
        "pyrrole",
        "imidazole",
        "thiophene",
        "naphthalene",
        "indole",
        "indane",
    }
    ring_entries = [m for m in manifest["molecules"] if m["name"] in ring_names]
    assert len(ring_entries) == len(ring_names)

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        for entry in ring_entries:
            name = entry["name"]
            q_res = run_q_vacuum(
                CACHE_DIR / entry["lib"],
                CACHE_DIR / entry["prm"],
                CACHE_DIR / entry["pdb"],
                workdir=tmp_dir / name,
            )
            omm_raw = OpenMMReferenceResult.from_dict(entry["omm_raw"])
            omm_chg = OpenMMReferenceResult.from_dict(entry["omm_charge_injected"])
            omm_top = OpenMMReferenceResult.from_dict(entry["omm_top_readback"])
            rep = compare_q_vs_openmm(name, q_res, omm_raw, omm_chg, omm_top)
            assert rep.topology_check.exclusions_match, f"{name}: exclusions mismatch {rep.topology_check.details}"
            assert rep.topology_check.pair14_match, f"{name}: 1-4 pair mismatch {rep.topology_check.details}"
            assert rep.passed_top_readback, f"{name}: ring parity failed: {rep.failures}"


def test_cached_openff_parity_suite() -> None:
    """All cached public molecules pass FF-03 topology, energy, and force parity without OpenFF."""
    manifest = _load_manifest()
    mols = manifest["molecules"]
    charge_deltas: list[float] = []

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        for entry in mols:
            name = entry["name"]
            q_res = run_q_vacuum(
                CACHE_DIR / entry["lib"],
                CACHE_DIR / entry["prm"],
                CACHE_DIR / entry["pdb"],
                workdir=tmp_dir / name,
            )
            omm_raw = OpenMMReferenceResult.from_dict(entry["omm_raw"])
            omm_chg = OpenMMReferenceResult.from_dict(entry["omm_charge_injected"])
            omm_top = OpenMMReferenceResult.from_dict(entry["omm_top_readback"])
            rep = compare_q_vs_openmm(name, q_res, omm_raw, omm_chg, omm_top)

            assert not q_res.missing_warnings, f"{name}: qprep missing params: {q_res.missing_warnings}"
            assert rep.topology_check.passed, f"{name}: topology check failed: {rep.topology_check.details}"
            assert rep.topology_check.max_abs_charge_diff <= 1.0e-6, (
                f"{name}: max charge diff {rep.topology_check.max_abs_charge_diff}"
            )
            assert rep.passed_top_readback, f"{name}: parity failed: {rep.failures}"

            # Un-injected charge-rounding delta is tracked separately and remains small (~1e-4 kcal/mol)
            charge_deltas.append(rep.charge_rounding_delta_el)
            assert rep.charge_rounding_delta_el < 5.0e-3, (
                f"{name}: unexpectedly large charge rounding delta {rep.charge_rounding_delta_el}"
            )
            # Raw & charge-injected deltas reflect only fixed-width .top formatting (f9.3/f10.4/f7.4)
            assert rep.max_force_diff_charge_injected < 0.25, (
                f"{name}: unexpected raw/qcharge force diff {rep.max_force_diff_charge_injected}"
            )

    assert len(charge_deltas) == len(mols)


def test_broken_v1_improper_fails_harness() -> None:
    """Deliberately broken v1 improper (un-divided k) MUST fail energy and force parity."""
    manifest = _load_manifest()
    broken = manifest["broken_improper_v1"]
    ref_entry = next(m for m in manifest["molecules"] if m["name"] == broken["reference_name"])

    with tempfile.TemporaryDirectory() as tmp:
        q_res = run_q_vacuum(
            CACHE_DIR / broken["lib"],
            CACHE_DIR / broken["prm"],
            CACHE_DIR / broken["pdb"],
            workdir=Path(tmp),
        )
        omm_raw = OpenMMReferenceResult.from_dict(ref_entry["omm_raw"])
        omm_chg = OpenMMReferenceResult.from_dict(ref_entry["omm_charge_injected"])
        omm_top = OpenMMReferenceResult.from_dict(ref_entry["omm_top_readback"])
        rep = compare_q_vs_openmm(f"{broken['reference_name']}_broken_v1", q_res, omm_raw, omm_chg, omm_top)
        assert not rep.passed_top_readback, "Broken v1 improper unexpectedly passed parity!"
        assert any(f.startswith("improper:") for f in rep.failures), f"Expected improper failure, got {rep.failures}"
        assert any(f.startswith("forces:") for f in rep.failures), f"Expected forces failure, got {rep.failures}"


@pytest.mark.openff
@pytest.mark.skipif(not _has_openff(), reason="openff-toolkit/openff-interchange/openmm not installed")
def test_live_openff_parity_representative_subset() -> None:
    """Live OpenFF Sage 2.3.0 -> Q parity across representative motifs (including rings and i5)."""
    from openff.interchange import Interchange
    from openff.toolkit import ForceField, Molecule

    try:
        from QligFEP.forcefields import smirnoff_q  # type: ignore[attr-defined]
    except ImportError:
        smirnoff_q = None

    ff = ForceField("openff_unconstrained-2.3.0.offxml")
    manifest = _load_manifest()
    by_name = {m["name"]: m for m in manifest["molecules"]}
    subset = [
        ("benzene", "c1ccccc1"),
        ("methylcyclopropane", "CC1CC1"),
        ("cyclobutane", "C1CCC1"),
        ("cyclopentane", "C1CCCC1"),
        ("acetone_hydrazone", "CC(=NN)C"),
        ("methanesulfonamide", "CS(=O)(=O)N"),
        ("dimethyl_phosphate", "COP(=O)(OC)[O-]"),
        ("chlorotriacontanamide", "Clc1ccc(C(=O)NCCCCCCCCCCCCCCCCCCCCCCCCCCCCCC)cc1"),
    ]
    with tempfile.TemporaryDirectory() as tmp:
        wdir = Path(tmp)
        for name, smi in subset:
            mol = Molecule.from_smiles(smi)
            mol.generate_conformers(n_conformers=1)
            ic = Interchange.from_smirnoff(ff, [mol])
            if smirnoff_q is not None:
                qp = smirnoff_q.build_q_parameter_set(mol, forcefield=ff, residue_name="LIG", ligand_name=name)
                rep = parity.evaluate_qparameter_set_parity(qp, ic, workdir=wdir / f"ff02_{name}")
            else:
                entry = by_name[name]
                q_res = run_q_vacuum(
                    CACHE_DIR / entry["lib"],
                    CACHE_DIR / entry["prm"],
                    CACHE_DIR / entry["pdb"],
                    workdir=wdir / name,
                )
                omm_raw = parity.evaluate_openmm_reference(ic, coords_angstrom=q_res.topology.coords)
                omm_chg = parity.evaluate_openmm_reference(
                    ic,
                    coords_angstrom=q_res.topology.coords,
                    charge_override=q_res.topology.charges,
                )
                omm_top = parity.evaluate_openmm_reference(ic, q_topology=q_res.topology)
                rep = compare_q_vs_openmm(name, q_res, omm_raw, omm_chg, omm_top)
            assert rep.topology_check.passed, f"{name}: {rep.topology_check.details}"
            assert rep.passed_top_readback, f"{name}: {rep.failures}"
            assert rep.charge_rounding_delta_el < 5.0e-3


@pytest.mark.openff
@pytest.mark.skipif(not _has_openff(), reason="openff-toolkit/openff-interchange/openmm not installed")
def test_live_openff_broken_v1_improper_fails() -> None:
    """Live OpenFF test verifying a corrupted improper (3x k) fails parity."""
    from openff.interchange import Interchange
    from openff.toolkit import ForceField, Molecule

    ff = ForceField("openff_unconstrained-2.3.0.offxml")
    mol = Molecule.from_smiles("CS(=O)(=O)N")
    mol.generate_conformers(n_conformers=1)
    ic = Interchange.from_smirnoff(ff, [mol])
    broken = _load_manifest()["broken_improper_v1"]
    with tempfile.TemporaryDirectory() as tmp:
        q_res = run_q_vacuum(
            CACHE_DIR / broken["lib"],
            CACHE_DIR / broken["prm"],
            CACHE_DIR / broken["pdb"],
            workdir=Path(tmp),
        )
        omm_raw = parity.evaluate_openmm_reference(ic, coords_angstrom=q_res.topology.coords)
        omm_chg = parity.evaluate_openmm_reference(
            ic,
            coords_angstrom=q_res.topology.coords,
            charge_override=q_res.topology.charges,
        )
        omm_top = parity.evaluate_openmm_reference(ic, q_topology=q_res.topology)
        rep = compare_q_vs_openmm("methanesulfonamide_broken_v1", q_res, omm_raw, omm_chg, omm_top)
        assert not rep.passed_top_readback
        assert any(f.startswith("improper:") for f in rep.failures)
        assert any(f.startswith("forces:") for f in rep.failures)


if __name__ == "__main__":
    test_existing_ff_data_topology_reader()
    test_read_en_records_matches_test_qio()
    test_write_and_read_q_restart_roundtrip()
    test_cached_fixture_motif_coverage()
    test_ring_14_and_exclusion_precedence()
    test_cached_openff_parity_suite()
    test_broken_v1_improper_fails_harness()
    if _has_openff():
        test_live_openff_parity_representative_subset()
        test_live_openff_broken_v1_improper_fails()
    print("ALL test_parity.py checks PASSED")
