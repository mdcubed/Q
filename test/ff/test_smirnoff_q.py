"""Unit and integration tests for FF-02 SMIRNOFF -> Q converter v2."""

from __future__ import annotations

import importlib
import math
import re
import shutil
import subprocess
import sys
import types
from pathlib import Path

import numpy as np

try:
    import pytest
except ImportError:  # pragma: no cover - fallback when running directly in openff_q without pytest
    class _Approx:
        def __init__(self, expected, abs=None, rel=None):
            self.expected = expected
            self.abs = abs if abs is not None else 1e-12
            self.rel = rel if rel is not None else 1e-6

        def __eq__(self, actual):
            tol = max(self.abs, self.rel * abs(self.expected))
            return abs(actual - self.expected) <= tol

    class _RaisesCtx:
        def __init__(self, exc_type, match=None):
            self.exc_type = exc_type
            self.match = match

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc_val, exc_tb):
            if exc_type is None:
                raise AssertionError(f"Expected {self.exc_type.__name__} to be raised")
            if not issubclass(exc_type, self.exc_type):
                return False
            if self.match and not re.search(self.match, str(exc_val)):
                raise AssertionError(f"Pattern {self.match!r} did not match {str(exc_val)!r}")
            return True

    class _DummyMark:
        def __getattr__(self, _name):
            return lambda fn: fn

    class _FallbackPytest:
        MonkeyPatch = object
        mark = _DummyMark()

        @staticmethod
        def approx(expected, abs=None, rel=None):
            return _Approx(expected, abs=abs, rel=rel)

        @staticmethod
        def raises(exc_type, match=None):
            return _RaisesCtx(exc_type, match=match)

        @staticmethod
        def importorskip(mod_name):
            return importlib.import_module(mod_name)

        @staticmethod
        def skip(reason=""):
            raise RuntimeError(f"Skipped: {reason}")

    pytest = _FallbackPytest()  # type: ignore[assignment]

from QligFEP.forcefields.smirnoff_q import (
    QAngle,
    QAtom,
    QBond,
    QImproper,
    QOptions,
    QParameterSet,
    QProperTerm,
    QProperTorsion,
    QProvenance,
    build_q_parameter_set,
    format_atom_name,
    format_lib,
    format_pdb,
    format_prm,
    round_charges_preserving_sum,
    write_lib,
    write_pdb,
    write_prm,
)
from QligFEP.settings.settings import BIN

REPO_ROOT = Path(__file__).resolve().parents[2]


def _find_q_binary(name: str) -> Path:
    candidates = [
        Path(BIN) / name,
        REPO_ROOT / "src" / "q6" / "bin" / "q6" / name,
        REPO_ROOT.parent / "Q" / "src" / "q6" / "bin" / "q6" / name,
    ]
    for cand in candidates:
        if cand.exists():
            return cand
    found = shutil.which(name)
    return Path(found) if found else candidates[0]


QPREP_BIN = _find_q_binary("qprep")
QDYN_BIN = _find_q_binary("qdyn")


def _sample_param_set() -> QParameterSet:
    """Build a synthetic QParameterSet covering polar H, multi-term torsion, and trefoil improper."""
    atoms = (
        QAtom(
            index=0,
            name="C1",
            type="c1",
            element="C",
            atomic_number=6,
            charge=0.2500004,
            mass=12.01078,
            rmin_half=1.9080,
            eps=0.08601234,
            eps14=0.04300617,
            sigma=3.3996695,
            coords=(0.0, 0.0, 0.0),
            smirks_id="[#6X3:1]",
        ),
        QAtom(
            index=1,
            name="O2",
            type="o2",
            element="O",
            atomic_number=8,
            charge=-0.5000003,
            mass=15.99943,
            rmin_half=1.6970,
            eps=0.13536087,
            eps14=0.067680435,
            sigma=3.0237213,
            coords=(1.35, 0.0, 0.0),
            smirks_id="[#8X2H1+0:1]",
        ),
        QAtom(
            index=2,
            name="H3",
            type="h3",
            element="H",
            atomic_number=1,
            charge=0.4000002,
            mass=1.007947,
            rmin_half=0.2992,
            eps=1.2320587e-05,
            eps14=6.1602935e-06,
            sigma=0.5330964,
            coords=(1.9, 0.75, 0.0),
            smirks_id="[#1:1]-[#8]",
        ),
        QAtom(
            index=3,
            name="N4",
            type="n4",
            element="N",
            atomic_number=7,
            charge=-0.1500003,
            mass=14.00672,
            rmin_half=1.8240,
            eps=0.170000,
            eps14=0.085000,
            sigma=3.2499985,
            coords=(-1.2, 0.5, 0.0),
            smirks_id="[#7X3:1]",
        ),
    )
    bonds = (
        QBond((0, 1), k=676.2222, r0=1.3576, smirks_id="b1"),
        QBond((1, 2), k=1100.5, r0=0.9712, smirks_id="b2", constrained=True),
        QBond((0, 3), k=820.125, r0=1.3201, smirks_id="b3"),
    )
    angles = (
        QAngle((0, 1, 2), k=98.3284, theta0=109.471, smirks_id="a1"),
        QAngle((1, 0, 3), k=140.25, theta0=122.890, smirks_id="a2"),
    )
    propers = (
        QProperTorsion(
            atoms=(3, 0, 1, 2),
            terms=(
                QProperTerm(k=0.029304, periodicity=3, phase=90.0, idivf=3.0, smirks_id="t151"),
                QProperTerm(k=1.564100, periodicity=2, phase=180.0, idivf=1.0, smirks_id="t151"),
                QProperTerm(k=0.450000, periodicity=1, phase=0.0, idivf=1.0, smirks_id="t151"),
            ),
        ),
    )
    # Trefoil around central atom 0 in OpenMM (central, a, b, c) order with negative k = -2.28497321 / 3
    k_imp = -2.28497321 / 3.0
    impropers = (
        QImproper((0, 1, 2, 3), k=k_imp, periodicity=2, phase=180.0, idivf=3.0, smirks_id="i5"),
        QImproper((0, 2, 3, 1), k=k_imp, periodicity=2, phase=180.0, idivf=3.0, smirks_id="i5"),
        QImproper((0, 3, 1, 2), k=k_imp, periodicity=2, phase=180.0, idivf=3.0, smirks_id="i5"),
    )
    return QParameterSet(
        ligand_name="sample_lig",
        residue_name="LIG",
        net_charge=0,
        atoms=atoms,
        bonds=bonds,
        angles=angles,
        propers=propers,
        impropers=impropers,
        options=QOptions(),
        provenance=QProvenance(
            offxml="openff-2.3.0.offxml",
            offxml_sha256="7a0d7195a4b717e29fe14aa2cf1bc3203e87ce4aef9cc2ef10fb5145b7edcf63",
            charge_method="offxml",
            charge_model="openff-gnn-am1bcc-1.0.0.pt",
        ),
    )


# ---------------------------------------------------------------------------
# Pure unit tests (no openff dependency required)
# ---------------------------------------------------------------------------


def test_qparameterset_dataclasses_and_validation() -> None:
    ps = _sample_param_set()
    assert ps.net_charge == 0
    assert len(ps.atoms) == 4
    assert isinstance(ps.atoms[0].charge, float)
    assert ps.impropers[0].k < 0.0
    assert ps.options.scale_14 == pytest.approx(0.833333)
    assert ps.options.coulomb_constant == pytest.approx(332.0637)
    assert ps.options.vdw_rule == "arithmetic"

    # Reject >4 char atom name
    with pytest.raises(ValueError, match="4-character"):
        QAtom(0, "Cl100", "cl100", "Cl", 17, 0.0, 35.45, 1.9, 0.2, 0.1)

    # Reject >8 char atom type
    with pytest.raises(ValueError, match="8-character"):
        QAtom(0, "Cl1", "Xcl123456", "Cl", 17, 0.0, 35.45, 1.9, 0.2, 0.1)

    # Reject improper periodicity != 2
    with pytest.raises(ValueError, match="periodicity == 2"):
        QImproper((0, 1, 2, 3), k=1.0, periodicity=3)

    # Reject non-integer net charge mismatch
    with pytest.raises(ValueError, match="net_charge"):
        QParameterSet("bad", net_charge=1, atoms=ps.atoms)


def test_format_atom_name_base36_fallback() -> None:
    assert format_atom_name("C", 1) == "C1"
    assert format_atom_name("C", 999) == "C999"
    assert format_atom_name("Cl", 99) == "Cl99"
    assert format_atom_name("Cl", 100) == "ClA0"
    assert format_atom_name("Cl", 101) == "ClA1"
    assert format_atom_name("Cl", 1035) == "ClZZ"
    # Collision check across 1..1035 for 2-letter element
    names = [format_atom_name("Cl", i) for i in range(1, 1036)]
    assert len(set(names)) == 1035
    assert all(len(n) <= 4 for n in names)

    with pytest.raises(ValueError, match="4-char capacity"):
        format_atom_name("Cl", 1036)


def test_round_charges_preserving_sum_6_decimals() -> None:
    for raw, expected_sum in [
        (np.array([0.3333334, 0.3333334, -0.6666664]), 0),
        (np.array([1.0000004, -0.0000004]), 1),
        (np.array([-1.0000003, -0.9999997]), -2),
        (np.array([1e-6, -1e-6]), 0),
    ]:
        rounded = round_charges_preserving_sum(raw, decimals=6)
        assert round(float(rounded.sum()) * 1_000_000) == expected_sum * 1_000_000
        assert np.allclose(rounded, np.round(rounded, 6), atol=1e-12)

    with pytest.raises(ValueError, match="not an integer net charge"):
        round_charges_preserving_sum(np.array([0.1, 0.15]), decimals=6)


def test_format_lib_roundtrip_trefoil_and_charges() -> None:
    ps = _sample_param_set()
    lib_text = format_lib(ps, prefix="X")
    assert "OFFXML sha256: 7a0d7195" in lib_text
    assert "total charge 0.000000" in lib_text

    section = None
    atom_rows = []
    bond_rows = []
    imp_rows = []
    for raw in lib_text.splitlines():
        line = raw.strip()
        if not line or line.startswith(("*", "{")):
            continue
        if line.startswith("[") and line.endswith("]"):
            section = line[1:-1].lower()
            continue
        parts = line.split()
        if section == "atoms":
            atom_rows.append((int(parts[0]), parts[1], parts[2], float(parts[3])))
        elif section == "bonds":
            bond_rows.append(tuple(parts[:2]))
        elif section == "impropers":
            imp_rows.append(tuple(parts[:4]))

    assert len(atom_rows) == 4
    assert [r[2] for r in atom_rows] == ["Xc1", "Xo2", "Xh3", "Xn4"]
    assert sum(r[3] for r in atom_rows) == pytest.approx(0.0, abs=1e-12)
    assert atom_rows[2][3] == pytest.approx(0.400000, abs=1e-9)

    assert len(bond_rows) == 3
    # Exact 3 trefoil lines in OpenMM (central, ...) order
    assert imp_rows == [
        ("C1", "O2", "H3", "N4"),
        ("C1", "H3", "N4", "O2"),
        ("C1", "N4", "O2", "H3"),
    ]


def test_format_prm_roundtrip_multiterm_polar_h_and_negative_improper() -> None:
    ps = _sample_param_set()
    prm_text = format_prm(ps)

    for marker in (
        "! Ligand vdW parameters",
        "! End ligand vdW parameters",
        "! Ligand bond parameters",
        "! Ligand angle parameters",
        "! Ligand torsion parameters",
        "! Ligand improper parameters",
    ):
        assert marker in prm_text

    sections: dict[str, list[list[str]]] = {}
    cur = None
    for raw in prm_text.splitlines():
        s = raw.strip()
        if not s or s.startswith(("!", "*")):
            continue
        if s.startswith("[") and s.endswith("]"):
            cur = s[1:-1].lower()
            sections[cur] = []
            continue
        if cur is not None:
            sections[cur].append(s.split())

    opts = {row[0]: row[1] for row in sections["options"]}
    assert opts["vdw_rule"] == "arithmetic"
    assert float(opts["scale_14"]) == pytest.approx(0.833333)
    assert float(opts["coulomb_constant"]) == pytest.approx(332.0637)

    # Polar H eps >= 6 significant digits (never truncated to 0.000) and rmin_half >= 6 decimals
    vdw_rows_by_type = {row[0]: row[1:] for row in sections["atom_types"]}
    vdw_by_type = {k: [float(x) for x in v] for k, v in vdw_rows_by_type.items()}
    assert vdw_by_type["h3"][2] == pytest.approx(1.2320587e-5, rel=1e-6)
    assert vdw_by_type["h3"][4] == pytest.approx(0.5 * vdw_by_type["h3"][2], rel=1e-6)
    assert vdw_by_type["c1"][0] == pytest.approx(1.9080, abs=1e-6)
    assert len(vdw_rows_by_type["c1"][0].split(".")[1]) >= 6
    assert len(vdw_rows_by_type["c1"][3].split(".")[1]) >= 6

    # Non-round 6-decimal rmin_half roundtrips cleanly in both vdW and 1-4 columns
    ps_hi = QParameterSet(
        ligand_name="hi_prec",
        atoms=(
            QAtom(0, "C1", "c1", "C", 6, 0.0, 12.01078, 1.908123, 0.086, 0.043),
        ),
    )
    prm_hi = format_prm(ps_hi)
    hi_row = next(
        ln.split()
        for ln in prm_hi.splitlines()
        if ln.strip().startswith("c1 ")
    )
    assert hi_row[1] == "1.908123"
    assert hi_row[4] == "1.908123"

    # Bond & angle precision
    assert float(sections["bonds"][0][2]) == pytest.approx(676.2222, abs=1e-4)
    assert float(sections["angles"][0][3]) == pytest.approx(98.3284, abs=1e-4)

    # Multi-term proper torsion: negative-multiplicity continuation + phase preservation
    tors = sections["torsions"]
    assert len(tors) == 3
    assert [float(t[5]) for t in tors] == [-3.0, -2.0, 1.0]
    # Negative continuation for phase=90.0 flips to 270.000 so cos(-3*phi - 270) == cos(3*phi - 90)
    assert float(tors[0][6]) == pytest.approx(270.000, abs=1e-3)
    assert float(tors[1][6]) == pytest.approx(180.000, abs=1e-3)
    assert float(tors[2][6]) == pytest.approx(0.000, abs=1e-3)
    assert [float(t[7]) for t in tors] == [3.0, 1.0, 1.0]
    assert float(tors[0][4]) == pytest.approx(0.029304, abs=1e-6)

    # Single .prm improper line for the trefoil with k/3 (negative preserved, 6 decimals)
    imps = sections["impropers"]
    assert len(imps) == 1
    assert float(imps[0][4]) == pytest.approx(-2.28497321 / 3.0, abs=1e-6)
    assert float(imps[0][5]) == pytest.approx(180.000, abs=1e-3)


def test_format_lib_prm_prefix_limits_and_pdb(tmp_path: Path) -> None:
    ps = _sample_param_set()
    with pytest.raises(ValueError, match="8-character"):
        format_lib(ps, prefix="TOOLONG")

    lib_p = tmp_path / "test.lib"
    prm_p = tmp_path / "test.prm"
    pdb_p = tmp_path / "test.pdb"
    write_lib(ps, lib_p)
    write_prm(ps, prm_p)
    write_pdb(ps, pdb_p)
    assert lib_p.is_file() and prm_p.is_file() and pdb_p.is_file()
    pdb_lines = pdb_p.read_text().splitlines()
    assert len(pdb_lines) == 4
    assert pdb_lines[0].startswith("HETATM")


def test_qparams_cli_flags(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[dict[str, object]] = []

    class _FakeOpenFF2Q:
        def __init__(self, lig, **kwargs):
            calls.append({"lig": lig, **kwargs})

        def process_ligands(self):
            pass

        def write_ligand_files(self):
            pass

        def write_cofactor_plus_ff_files(self, ff):
            pass

    fake_mod = types.ModuleType("QligFEP.openff2Q")
    fake_mod.OpenFF2Q = _FakeOpenFF2Q
    monkeypatch.setitem(sys.modules, "QligFEP.openff2Q", fake_mod)
    sys.modules.pop("QligFEP.CLI.qparams_cli", None)

    from QligFEP.CLI import qparams_cli

    monkeypatch.setattr(sys, "argv", ["qparams", "-i", "ligs.sdf"])
    args_default = qparams_cli.parse_arguments()
    assert args_default.nagl_model is None
    assert args_default.legacy_writer is False
    qparams_cli.main(args_default)
    assert calls[-1]["nagl_model"] is None
    assert calls[-1]["legacy_writer"] is False

    monkeypatch.setattr(
        sys, "argv", ["qparams", "-i", "ligs.sdf", "--legacy-writer", "-nagl-model", "m.pt"]
    )
    args_legacy = qparams_cli.parse_arguments()
    assert args_legacy.legacy_writer is True
    assert args_legacy.nagl_model == "m.pt"
    qparams_cli.main(args_legacy)
    assert calls[-1]["legacy_writer"] is True
    assert calls[-1]["nagl_model"] == "m.pt"


# ---------------------------------------------------------------------------
# Live OpenFF + qprep/qdyn tests (skipped when openff is absent in CI env)
# ---------------------------------------------------------------------------


def _run_qprep(work_dir: Path, lib_p: Path, prm_p: Path, pdb_p: Path, name: str) -> str:
    if not QPREP_BIN.exists():
        pytest.skip(f"qprep binary not found at {QPREP_BIN}")
    top_p = work_dir / f"{name}.top"
    inp = work_dir / f"{name}_qprep.inp"
    inp.write_text(
        f"rl {lib_p}\nrff {prm_p}\nrp {pdb_p}\n"
        f"boundary 1 0.0 0.0 0.0 50.0\nmaketop {name}\nwritetop {top_p}\nquit\n"
    )
    res = subprocess.run([str(QPREP_BIN)], stdin=inp.open(), capture_output=True, text=True)
    out = res.stdout + res.stderr
    assert "Topology successfully generated." in out, out
    for marker in ("Atoms of missing improper", "missing torsion", "MISSING PARAMETERS", "not found", ">>> ERROR"):
        assert marker.lower() not in out.lower(), f"Found {marker!r} in qprep output:\n{out}"
    return out


@pytest.mark.openff
def test_openff_phenol_polar_h_and_qprep(tmp_path: Path) -> None:
    openff_tk = pytest.importorskip("openff.toolkit")
    mol = openff_tk.Molecule.from_smiles("Oc1ccccc1")
    mol.name = "phenol"
    mol.generate_conformers(n_conformers=1)

    ps = build_q_parameter_set(mol, "openff-2.3.0.offxml")
    assert ps.provenance.offxml_sha256.startswith("7a0d7195a4b717e2")
    assert ps.provenance.charge_model == "openff-gnn-am1bcc-1.0.0.pt"

    polar_h = [a for a in ps.atoms if a.element == "H" and 0.0 < a.eps < 1e-4]
    assert len(polar_h) == 1
    assert polar_h[0].eps == pytest.approx(1.2320587e-5, rel=1e-5)
    assert polar_h[0].eps14 == pytest.approx(0.5 * polar_h[0].eps, rel=1e-12)

    lib_p = tmp_path / "phenol.lib"
    prm_p = tmp_path / "phenol.prm"
    pdb_p = tmp_path / "phenol.pdb"
    write_lib(ps, lib_p)
    write_prm(ps, prm_p)
    write_pdb(ps, pdb_p)
    _run_qprep(tmp_path, lib_p, prm_p, pdb_p, "phenol")


@pytest.mark.openff
def test_openff_negative_improper_i5_and_qdyn_parity(tmp_path: Path) -> None:
    openff_tk = pytest.importorskip("openff.toolkit")
    openmm = pytest.importorskip("openmm")
    from openff.interchange import Interchange

    mol = openff_tk.Molecule.from_smiles("O=NN(C)C")
    mol.name = "ndma"
    mol.generate_conformers(n_conformers=1)

    ps = build_q_parameter_set(mol, "openff_unconstrained-2.3.0.offxml")
    assert len(ps.impropers) == 3
    assert all(imp.k == pytest.approx(-2.28497321 / 3.0, rel=1e-6) for imp in ps.impropers)
    # Central atom N (index 2) appears first in all 3 trefoil lines
    assert all(imp.atoms[0] == 2 for imp in ps.impropers)

    lib_p, prm_p, pdb_p = tmp_path / "ndma.lib", tmp_path / "ndma.prm", tmp_path / "ndma.pdb"
    write_lib(ps, lib_p)
    write_prm(ps, prm_p)
    write_pdb(ps, pdb_p)
    _run_qprep(tmp_path, lib_p, prm_p, pdb_p, "ndma")

    if not QDYN_BIN.exists():
        return
    md_inp = tmp_path / "ndma_md.inp"
    md_inp.write_text(
        f"[MD]\nsteps 0\nstepsize 1.0\ntemperature 1.0\ninitial_temperature 1.0\nrandom_seed 42\n"
        f"thermostat berendsen\nbath_coupling 100.0\n"
        f"constrain_all off\nconstrain_solvent off\nconstrain_hydrogens off\n"
        f"lrf off\nnb_precision double\n"
        f"[cut-offs]\nsolute_solute 999.0\nsolute_solvent 999.0\nsolvent_solvent 999.0\nq_atom 999.0\n"
        f"[intervals]\noutput 1\nenergy 1\ntrajectory 0\n"
        f"[files]\ntopology {tmp_path}/ndma.top\nfinal {tmp_path}/ndma_fin.pdb\nenergy {tmp_path}/ndma.en\n"
    )
    res_md = subprocess.run([str(QDYN_BIN), str(md_inp)], cwd=tmp_path, capture_output=True, text=True)
    assert res_md.returncode == 0, res_md.stdout + res_md.stderr

    # Cross-check torsion+improper total against OpenMM PeriodicTorsionForce
    ic = Interchange.from_smirnoff(
        openff_tk.ForceField("openff_unconstrained-2.3.0.offxml"),
        openff_tk.Topology.from_molecules([mol]),
    )
    omm_sys = ic.to_openmm(combine_nonbonded_forces=False)
    tor_group = -1
    for fi in range(omm_sys.getNumForces()):
        f = omm_sys.getForce(fi)
        f.setForceGroup(fi)
        if type(f).__name__ == "PeriodicTorsionForce":
            tor_group = fi
    coords_nm = [
        [float(l[30:38]) * 0.1, float(l[38:46]) * 0.1, float(l[46:54]) * 0.1]
        for l in pdb_p.read_text().splitlines()
        if l.startswith(("ATOM", "HETATM"))
    ]
    ctx = openmm.Context(omm_sys, openmm.VerletIntegrator(0.001), openmm.Platform.getPlatformByName("Reference"))
    ctx.setPositions(coords_nm)
    e_omm = ctx.getState(getEnergy=True, groups={tor_group}).getPotentialEnergy().value_in_unit(
        openmm.unit.kilocalories_per_mole
    )
    # Extract Q torsion + improper printed at F10.2
    for line in res_md.stdout.splitlines():
        if line.strip().startswith("solute "):
            parts = line.split()
            q_tor, q_imp = float(parts[5]), float(parts[6])
            assert abs((q_tor + q_imp) - e_omm) < 0.02
            break


@pytest.mark.openff
def test_openff_multiterm_phase90_qdyn_parity(tmp_path: Path) -> None:
    openff_tk = pytest.importorskip("openff.toolkit")
    openmm = pytest.importorskip("openmm")
    from openff.interchange import Interchange

    mol = openff_tk.Molecule.from_smiles("CS(=O)(=O)NC(=O)C")
    mol.name = "acylsulf"
    mol.generate_conformers(n_conformers=1)
    ps = build_q_parameter_set(mol, "openff_unconstrained-2.3.0.offxml")
    assert any(any(abs(t.phase - 90.0) < 1e-6 for t in p.terms) for p in ps.propers)

    lib_p, prm_p, pdb_p = tmp_path / "m.lib", tmp_path / "m.prm", tmp_path / "m.pdb"
    write_lib(ps, lib_p)
    write_prm(ps, prm_p)
    write_pdb(ps, pdb_p)
    _run_qprep(tmp_path, lib_p, prm_p, pdb_p, "m")

    if not QDYN_BIN.exists():
        return
    md_inp = tmp_path / "m_md.inp"
    md_inp.write_text(
        f"[MD]\nsteps 0\nstepsize 1.0\ntemperature 1.0\ninitial_temperature 1.0\nrandom_seed 42\n"
        f"thermostat berendsen\nbath_coupling 100.0\n"
        f"constrain_all off\nconstrain_solvent off\nconstrain_hydrogens off\n"
        f"lrf off\nnb_precision double\n"
        f"[cut-offs]\nsolute_solute 999.0\nsolute_solvent 999.0\nsolvent_solvent 999.0\nq_atom 999.0\n"
        f"[intervals]\noutput 1\nenergy 1\ntrajectory 0\n"
        f"[files]\ntopology {tmp_path}/m.top\nfinal {tmp_path}/m_fin.pdb\nenergy {tmp_path}/m.en\n"
    )
    res_md = subprocess.run([str(QDYN_BIN), str(md_inp)], cwd=tmp_path, capture_output=True, text=True)
    assert res_md.returncode == 0, res_md.stdout + res_md.stderr

    ic = Interchange.from_smirnoff(
        openff_tk.ForceField("openff_unconstrained-2.3.0.offxml"),
        openff_tk.Topology.from_molecules([mol]),
    )
    omm_sys = ic.to_openmm(combine_nonbonded_forces=False)
    tor_group = -1
    for fi in range(omm_sys.getNumForces()):
        f = omm_sys.getForce(fi)
        f.setForceGroup(fi)
        if type(f).__name__ == "PeriodicTorsionForce":
            tor_group = fi
    coords_nm = [
        [float(l[30:38]) * 0.1, float(l[38:46]) * 0.1, float(l[46:54]) * 0.1]
        for l in pdb_p.read_text().splitlines()
        if l.startswith(("ATOM", "HETATM"))
    ]
    ctx = openmm.Context(omm_sys, openmm.VerletIntegrator(0.001), openmm.Platform.getPlatformByName("Reference"))
    ctx.setPositions(coords_nm)
    e_omm = ctx.getState(getEnergy=True, groups={tor_group}).getPotentialEnergy().value_in_unit(
        openmm.unit.kilocalories_per_mole
    )
    for line in res_md.stdout.splitlines():
        if line.strip().startswith("solute "):
            parts = line.split()
            q_tor, q_imp = float(parts[5]), float(parts[6])
            assert abs((q_tor + q_imp) - e_omm) < 0.02
            break


@pytest.mark.openff
def test_openff_large_ligand_over_99_atoms_with_cl(tmp_path: Path) -> None:
    openff_tk = pytest.importorskip("openff.toolkit")
    # C35H71Cl -> 107 atoms, Cl at atom index > 99 or reordered last heavy atom
    smi = "C" * 35 + "Cl"
    mol = openff_tk.Molecule.from_smiles(smi)
    mol.name = "c35_cl"
    mol.generate_conformers(n_conformers=1)
    assert mol.n_atoms == 107

    ps = build_q_parameter_set(mol, "openff-2.3.0.offxml")
    assert all(len(a.name) <= 4 for a in ps.atoms)
    assert all(len(a.type) <= 8 for a in ps.atoms)
    cl_atoms = [a for a in ps.atoms if a.element == "Cl"]
    assert len(cl_atoms) == 1

    # Also test when Cl is literally past atom index 99 (reordered to index 106)
    rdmol = mol.to_rdkit()
    from rdkit import Chem

    cl_idx = [a.GetIdx() for a in rdmol.GetAtoms() if a.GetSymbol() == "Cl"][0]
    order = [i for i in range(rdmol.GetNumAtoms()) if i != cl_idx] + [cl_idx]
    reordered = Chem.RenumberAtoms(rdmol, order)
    mol_cl_last = openff_tk.Molecule.from_rdkit(reordered, hydrogens_are_explicit=True)
    mol_cl_last.name = "c35_cl_last"
    ps_last = build_q_parameter_set(mol_cl_last, "openff-2.3.0.offxml")
    assert ps_last.atoms[-1].name == "ClA7"
    assert ps_last.atoms[-1].type == "cla7"

    lib_p, prm_p, pdb_p = tmp_path / "big.lib", tmp_path / "big.prm", tmp_path / "big.pdb"
    write_lib(ps_last, lib_p)
    write_prm(ps_last, prm_p)
    write_pdb(ps_last, pdb_p)
    _run_qprep(tmp_path, lib_p, prm_p, pdb_p, "big")


@pytest.mark.openff
def test_openff_nagl_domain_failure_and_am1bcc_override(tmp_path: Path) -> None:
    openff_tk = pytest.importorskip("openff.toolkit")
    from rdkit import Chem

    # Boron is outside openff-gnn-am1bcc-1.0.0.pt domain -> must raise naming the ligand
    boron = openff_tk.Molecule.from_smiles("OB(O)c1ccccc1")
    boron.name = "phenylboronic_acid"
    with pytest.raises(ValueError, match="phenylboronic_acid"):
        build_q_parameter_set(boron, "openff-2.3.0.offxml")

    # V3000 SDF vs Molecule atom coordinates
    mol = openff_tk.Molecule.from_smiles("CCO")
    mol.name = "ethanol"
    mol.generate_conformers(n_conformers=1)
    v3000_path = tmp_path / "ethanol_v3000.sdf"
    rdmol = mol.to_rdkit()
    v3000_block = Chem.MolToV3KMolBlock(rdmol)
    assert "V3000" in v3000_block
    v3000_path.write_text(v3000_block + "$$$$\n")
    mol_loaded = openff_tk.Molecule.from_rdkit(
        next(Chem.SDMolSupplier(str(v3000_path), removeHs=False)),
        hydrogens_are_explicit=True,
    )
    mol_loaded.name = "ethanol_v3000"
    ps_v3k = build_q_parameter_set(mol_loaded, "openff-2.3.0.offxml")
    assert len(ps_v3k.atoms) == 9
    assert math.isfinite(ps_v3k.atoms[0].coords[0])

    # Explicit AM1-BCC override via charge_from_molecules
    ps_am1 = build_q_parameter_set(mol, "openff-2.3.0.offxml", charge_method="am1bcc")
    assert ps_am1.provenance.charge_method == "am1bcc"
    assert ps_am1.provenance.charge_model == "am1bcc"


@pytest.mark.openff
def test_openff_rosemary_300rc1() -> None:
    openff_tk = pytest.importorskip("openff.toolkit")
    mol = openff_tk.Molecule.from_smiles("Oc1ccccc1")
    mol.name = "phenol_r3"
    mol.generate_conformers(n_conformers=1)
    ps = build_q_parameter_set(mol, "openff-3.0.0-rc1.offxml")
    assert ps.provenance.offxml_sha256.startswith("e9fc46e05019ee03")
    polar_h = [a for a in ps.atoms if a.element == "H" and 0.0 < a.eps < 1e-4]
    assert len(polar_h) == 1
    assert polar_h[0].eps == pytest.approx(1.2326000e-5, rel=1e-5)


@pytest.mark.openff
def test_openff2q_v2_legacy_and_cofactor_merge(tmp_path: Path) -> None:
    openff_tk = pytest.importorskip("openff.toolkit")
    from rdkit import Chem

    try:
        from QligFEP.openff2Q import OpenFF2Q
    except ImportError as exc:
        pytest.skip(f"OpenFF2Q optional dependency missing: {exc}")

    v2_dir = tmp_path / "v2"
    v2_dir.mkdir()
    sdf_v2 = v2_dir / "ligs.sdf"
    mol_ph = openff_tk.Molecule.from_smiles("Oc1ccccc1")
    mol_ph.name = "phenol"
    mol_ph.generate_conformers(n_conformers=1)
    mol_nd = openff_tk.Molecule.from_smiles("O=NN(C)C")
    mol_nd.name = "ndma"
    mol_nd.generate_conformers(n_conformers=1)
    writer = Chem.SDWriter(str(sdf_v2))
    writer.write(mol_ph.to_rdkit())
    writer.write(mol_nd.to_rdkit())
    writer.close()

    # v2 mode (default: offxml charge handler)
    conv_v2 = OpenFF2Q(str(sdf_v2), n_jobs=1)
    assert conv_v2.charge_method == "offxml"
    conv_v2.process_ligands()
    conv_v2.write_ligand_files()
    assert (v2_dir / "phenol.lib").is_file()
    assert (v2_dir / "phenol.prm").is_file()
    assert (v2_dir / "phenol.pdb").is_file()
    assert len(conv_v2.param_sets["phenol"].impropers) == 18
    assert conv_v2.total_charges["phenol"] == "0.000000"
    assert "0.000000" in (v2_dir / "phenol.lib").read_text()
    assert "1.2320587e-05" in (v2_dir / "phenol.prm").read_text()

    # _assign_charge must raise naming the ligand on failure
    boron = openff_tk.Molecule.from_smiles("OB(O)c1ccccc1")
    boron.name = "bad_boron_lig"
    conv_v2._set_nagl(nagl=True, nagl_model="openff-gnn-am1bcc-1.0.0.pt")
    with pytest.raises(RuntimeError, match="bad_boron_lig"):
        conv_v2._assign_charge(boron)

    # legacy_writer mode (reproduces 3-decimal / 6-improper v1 format)
    v1_dir = tmp_path / "v1"
    v1_dir.mkdir()
    sdf_v1 = v1_dir / "ligs.sdf"
    sdf_v1.write_text(sdf_v2.read_text())
    conv_v1 = OpenFF2Q(str(sdf_v1), n_jobs=1, legacy_writer=True)
    conv_v1.process_ligands()
    conv_v1.write_ligand_files()
    assert conv_v1.total_charges["phenol"] == "0.000"
    v1_lib_lines = [l for l in (v1_dir / "phenol.lib").read_text().splitlines() if l.strip()]
    imp_start = v1_lib_lines.index("[impropers]")
    assert len(v1_lib_lines[imp_start + 1 :]) == 6  # v1 wrote 6, not 18

    # Cofactor merge with registry FF (AMBER14sb) and qprep verification
    cof_dir = tmp_path / "cof"
    cof_dir.mkdir()
    cof_sdf = cof_dir / "cof.sdf"
    w2 = Chem.SDWriter(str(cof_sdf))
    w2.write(mol_nd.to_rdkit())
    w2.close()
    conv_cof = OpenFF2Q(str(cof_sdf))
    conv_cof.process_ligands()
    conv_cof.write_cofactor_plus_ff_files("AMBER14sb")
    cof_lib = cof_dir / "AMBER14sb_plus_cofactor.lib"
    cof_prm = cof_dir / "AMBER14sb_plus_cofactor.prm"
    cof_pdb = cof_dir / "all_cofactors.pdb"
    assert cof_lib.is_file() and cof_prm.is_file() and cof_pdb.is_file()
    assert "{CFA}" in cof_lib.read_text()
    assert "! Cofactor bonds parameters" in cof_prm.read_text()
    _run_qprep(cof_dir, cof_lib, cof_prm, cof_pdb, "cofactor_check")


if __name__ == "__main__":
    import importlib.machinery
    import logging
    import tempfile

    class _SimpleMonkeyPatch:
        def __init__(self):
            self._undo = []

        def setitem(self, mapping, key, value):
            old = mapping.get(key, _SENTINEL := object())
            mapping[key] = value
            self._undo.append((mapping, key, old, _SENTINEL))

        def setattr(self, target, name, value):
            old = getattr(target, name)
            setattr(target, name, value)
            self._undo.append((target, name, old, None))

        def undo(self):
            for obj, key, old, sentinel in reversed(self._undo):
                if isinstance(obj, dict):
                    if old is sentinel:
                        obj.pop(key, None)
                    else:
                        obj[key] = old
                else:
                    setattr(obj, key, old)

    with tempfile.TemporaryDirectory() as td:
        tp = Path(td)
        if "loguru" not in sys.modules:
            _loguru = types.ModuleType("loguru")
            _loguru.__spec__ = importlib.machinery.ModuleSpec("loguru", None)
            _logger = logging.getLogger("openff_q_test")
            _logger.trace = _logger.debug  # type: ignore[attr-defined]
            _logger.remove = lambda *a, **kw: None  # type: ignore[attr-defined]
            _logger.add = lambda *a, **kw: 0  # type: ignore[attr-defined]
            _loguru.logger = _logger  # type: ignore[attr-defined]
            sys.modules["loguru"] = _loguru
        test_qparameterset_dataclasses_and_validation()
        test_format_atom_name_base36_fallback()
        test_round_charges_preserving_sum_6_decimals()
        test_format_lib_roundtrip_trefoil_and_charges()
        test_format_prm_roundtrip_multiterm_polar_h_and_negative_improper()
        test_format_lib_prm_prefix_limits_and_pdb(tp)
        mp = _SimpleMonkeyPatch()
        try:
            test_qparams_cli_flags(mp)  # type: ignore[arg-type]
        finally:
            mp.undo()
        for sub in ("phenol", "ndma", "acylsulf", "big", "domain", "o2q"):
            (tp / sub).mkdir()
        test_openff_phenol_polar_h_and_qprep(tp / "phenol")
        test_openff_negative_improper_i5_and_qdyn_parity(tp / "ndma")
        test_openff_multiterm_phase90_qdyn_parity(tp / "acylsulf")
        test_openff_large_ligand_over_99_atoms_with_cl(tp / "big")
        test_openff_nagl_domain_failure_and_am1bcc_override(tp / "domain")
        test_openff_rosemary_300rc1()

        # Stub optional GUI/analysis imports only if absent in minimal openff_q env
        for _mod in ("py3Dmol", "MDAnalysis"):
            if _mod not in sys.modules:
                m = types.ModuleType(_mod)
                m.__spec__ = importlib.machinery.ModuleSpec(_mod, None)
                if _mod == "py3Dmol":
                    m.view = object  # type: ignore[attr-defined]
                sys.modules[_mod] = m
        if "kartograf" not in sys.modules:
            _kg = types.ModuleType("kartograf")
            _kg.__spec__ = importlib.machinery.ModuleSpec("kartograf", None)
            _kg.SmallMoleculeComponent = object  # type: ignore[attr-defined]
            _kg.KartografAtomMapper = object  # type: ignore[attr-defined]
            _kg_ams = types.ModuleType("kartograf.atom_mapping_scorer")
            _kg_ams.__spec__ = importlib.machinery.ModuleSpec("kartograf.atom_mapping_scorer", None)
            _kg_ams.MappingVolumeRatioScorer = object  # type: ignore[attr-defined]
            _kg.atom_mapping_scorer = _kg_ams  # type: ignore[attr-defined]
            sys.modules["kartograf"] = _kg
            sys.modules["kartograf.atom_mapping_scorer"] = _kg_ams
        if "sklearn" not in sys.modules:
            _sk = types.ModuleType("sklearn")
            _sk.__spec__ = importlib.machinery.ModuleSpec("sklearn", None)
            _sk_nn = types.ModuleType("sklearn.neighbors")
            _sk_nn.__spec__ = importlib.machinery.ModuleSpec("sklearn.neighbors", None)
            _sk_nn.NearestNeighbors = object  # type: ignore[attr-defined]
            _sk.neighbors = _sk_nn  # type: ignore[attr-defined]
            sys.modules["sklearn"] = _sk
            sys.modules["sklearn.neighbors"] = _sk_nn

        test_openff2q_v2_legacy_and_cofactor_merge(tp / "o2q")
    print("ALL test_smirnoff_q checks PASSED")
