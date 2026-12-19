"""Tests for Track F1: QligFEP.pipeline.membrane_prep and qmem_prep CLI."""

from __future__ import annotations

import json
import subprocess
import sys
import tarfile
import types
from pathlib import Path

import numpy as np
import pytest
from rdkit import Chem
from rdkit.Chem import AllChem

from QligFEP.CLI import qmem_prep_cli
from QligFEP.pdb_utils import read_pdb_to_dataframe
from QligFEP.pipeline.membrane_prep import (
    LIPID17_POPC_TO_Q_POP,
    MembranePrepConfig,
    detect_lipid_ff_xml,
    normalize_membrane_pdb_for_q,
    orient_pdb_coords,
    parse_tmd_selection,
    resolve_water_xml,
    run_membrane_prep,
    select_gpcr_ca_restraint_pairs,
)


def _has_working_openmm() -> bool:
    try:
        import openmm  # noqa: F401
        import openmm.app  # noqa: F401
        return True
    except Exception:
        return False


def _write_tilted_protein_pdb(path: Path) -> None:
    """Create a tilted synthetic helical protein PDB (CA along [1, 1, 1] axis)."""
    lines = []
    serial = 1
    for resi in range(1, 16):
        t = (resi - 8) * 1.5
        base = np.array([10.0, 20.0, 30.0]) + (t / np.sqrt(3.0)) * np.array([1.0, 1.0, 1.0])
        res_atoms = [
            ("N", np.array([0.5, 0.0, 0.0]), "N"),
            ("CA", np.array([0.0, 0.0, 0.0]), "C"),
            ("CB", np.array([0.0, -1.0, 1.0]), "C"),
            ("C", np.array([-0.5, 0.4, 0.0]), "C"),
            ("O", np.array([-0.8, 0.9, 0.0]), "O"),
        ]
        if resi == 15:
            res_atoms.append(("OXT", np.array([-0.8, -0.3, 0.0]), "O"))
        for aname, off, elem in res_atoms:
            xyz = base + off
            lines.append(
                f"ATOM  {serial:5d} {aname:<4s} ALA A{resi:4d}    "
                f"{xyz[0]:8.3f}{xyz[1]:8.3f}{xyz[2]:8.3f}  1.00  0.00          {elem:>2s}"
            )
            serial += 1
    lines.append("END")
    path.write_text("\n".join(lines) + "\n")


def _write_synthetic_sdf(path: Path, shift: tuple[float, float, float]) -> np.ndarray:
    mol = Chem.AddHs(Chem.MolFromSmiles("c1ccccc1"))
    AllChem.EmbedMolecule(mol, randomSeed=42)
    conf = mol.GetConformer()
    pts = []
    for idx in range(mol.GetNumAtoms()):
        p = conf.GetAtomPosition(idx)
        nx, ny, nz = p.x + shift[0], p.y + shift[1], p.z + shift[2]
        conf.SetAtomPosition(idx, (nx, ny, nz))
        pts.append([nx, ny, nz])
    w = Chem.SDWriter(str(path))
    w.write(mol)
    w.close()
    return np.asarray(pts, dtype=float)


# ---------------------------------------------------------------------------
# 1. Config validation & FF/water/selection helpers
# ---------------------------------------------------------------------------


def test_config_validation_and_xml_resolution(tmp_path: Path):
    assert resolve_water_xml("TIP3P") == "amber14/tip3p.xml"
    assert resolve_water_xml("opc3") == "amber14/opc3.xml"
    assert resolve_water_xml("TIP3P", "custom/tip3p.xml") == "custom/tip3p.xml"

    # detect_lipid_ff_xml prefers lipid21 over lipid17 when both exist
    d_both = tmp_path / "ff_both"
    (d_both / "amber14").mkdir(parents=True)
    (d_both / "amber14" / "lipid17.xml").write_text("<ForceField/>")
    (d_both / "amber14" / "lipid21.xml").write_text("<ForceField/>")
    assert detect_lipid_ff_xml(search_dirs=[d_both]) == "amber14/lipid21.xml"

    d_l17 = tmp_path / "ff_l17"
    (d_l17 / "amber14").mkdir(parents=True)
    (d_l17 / "amber14" / "lipid17.xml").write_text("<ForceField/>")
    assert detect_lipid_ff_xml(search_dirs=[d_l17]) == "amber14/lipid17.xml"

    assert parse_tmd_selection("10-12,15") == {10, 11, 12, 15}
    with pytest.raises(ValueError, match="descending"):
        parse_tmd_selection("20-10")

    with pytest.raises(ValueError, match="backend"):
        MembranePrepConfig(backend="gromacs")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="water_model"):
        MembranePrepConfig(water_model="SPC")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="equil_ns"):
        MembranePrepConfig(equil_ns=-1.0)
    with pytest.raises(ValueError, match="ionic_strength"):
        MembranePrepConfig(ionic_strength=-0.1)


def test_lipid17_popc_map_covers_all_134_atoms():
    assert len(LIPID17_POPC_TO_Q_POP) == 134
    assert len(set(LIPID17_POPC_TO_Q_POP.values())) == 134
    assert LIPID17_POPC_TO_Q_POP["N"] == "N31"
    assert LIPID17_POPC_TO_Q_POP["P"] == "P31"
    assert LIPID17_POPC_TO_Q_POP["C316"] == "C116"
    assert LIPID17_POPC_TO_Q_POP["H16Z"] == "H16T"


# ---------------------------------------------------------------------------
# 2. Orientation & lipid/water/ion normalization
# ---------------------------------------------------------------------------


def test_orient_pdb_coords_principal_axis_and_opm_passthrough(tmp_path: Path):
    pdb_path = tmp_path / "tilted.pdb"
    _write_tilted_protein_pdb(pdb_path)
    lines = pdb_path.read_text().splitlines()

    oriented, info = orient_pdb_coords(lines, orient_mode="principal_axis", tmd_selection="2-14")
    assert info["effective_mode"] == "principal_axis"
    tmd_pts = np.asarray(
        [
            [float(ln[30:38]), float(ln[38:46]), float(ln[46:54])]
            for ln in oriented
            if ln.startswith("ATOM  ") and 2 <= int(ln[22:26].strip()) <= 14
        ]
    )
    ca_pts = np.asarray(
        [
            [float(ln[30:38]), float(ln[38:46]), float(ln[46:54])]
            for ln in oriented
            if ln.startswith("ATOM  ") and ln[12:16].strip() == "CA"
        ]
    )
    assert np.allclose(tmd_pts.mean(axis=0), 0.0, atol=1e-2)
    # After Z-alignment, XY variance should collapse near zero vs Z variance
    assert np.var(ca_pts[:, 2]) > 20.0
    assert np.var(ca_pts[:, 0]) + np.var(ca_pts[:, 1]) < 1e-2

    # OPM signature preserves protein coordinates and removes DUM markers
    opm_lines = ["REMARK    OPM oriented receptor"] + lines[:-1] + [
        "HETATM 9999  N   DUM O 999       0.000   0.000  15.000  1.00  0.00           N",
        "END",
    ]
    opm_out, opm_info = orient_pdb_coords(opm_lines, orient_mode="auto")
    assert opm_info["effective_mode"] == "opm"
    assert not any("DUM" in ln for ln in opm_out)
    assert any("10.000" in ln for ln in opm_out)


def test_normalize_membrane_pdb_handles_lipid17_and_pymemdyn(tmp_path: Path):
    # OpenMM lipid17 POPC + NA + CL + SOL -> Q POP + SOD + CHL + HOH
    raw_l17 = tmp_path / "l17.pdb"
    raw_l17.write_text(
        "\n".join(
            [
                "ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00  0.00           C",
                "HETATM    2  N   POPCL   2      1.000   2.000   3.000  1.00  0.00           N",
                "HETATM    3  P   POPCL   2      2.000   2.000   3.000  1.00  0.00           P",
                "HETATM    4 C316 POPCL   2      3.000   2.000   3.000  1.00  0.00           C",
                "HETATM    5 H16Z POPCL   2      3.500   2.000   3.000  1.00  0.00           H",
                "HETATM    6  OW  SOL W   3       5.000   5.000   5.000  1.00  0.00           O",
                "HETATM    7  HW1 SOL W   3       5.900   5.000   5.000  1.00  0.00           H",
                "HETATM    8  HW2 SOL W   3       5.000   5.900   5.000  1.00  0.00           H",
                "HETATM    9  NA  NA+ I   4      -5.000   0.000   0.000  1.00  0.00          Na",
                "HETATM   10  CL  CL- I   5       5.000   0.000   0.000  1.00  0.00          Cl",
                "END",
            ]
        )
        + "\n"
    )
    out_l17 = tmp_path / "l17_q.pdb"
    stats = normalize_membrane_pdb_for_q(raw_l17, out_l17)
    assert stats["lipid_normalization"] == "lipid17_to_unified"
    assert stats["n_lipids"] == 1
    assert stats["n_waters"] == 1

    df = read_pdb_to_dataframe(str(out_l17))
    pop_atoms = list(df.loc[df["residue_name"] == "POP", "atom_name"])
    assert pop_atoms == ["N31", "P31", "C116", "H16T"]
    assert set(df.loc[df["residue_name"] == "HOH", "atom_name"]) == {"O", "H1", "H2"}
    assert "SOD" in set(df["residue_name"])
    assert "CHL" in set(df["residue_name"])


# ---------------------------------------------------------------------------
# 3. PyMemDyn import backend (.tgz + .gro)
# ---------------------------------------------------------------------------


def test_import_pymemdyn_tgz_and_gro_dir(tmp_path: Path):
    src_dir = tmp_path / "MDoutput"
    src_dir.mkdir()
    (src_dir / "coordinate.pdb").write_text(
        "\n".join(
            [
                "ATOM      1  CA  ALA A   1       1.000   2.000   3.000  1.00  0.00           C",
                "ATOM      2  N4  POP L   2       4.000   5.000   6.000  1.00  0.00           N",
                "ATOM      3  P8  POP L   2       4.500   5.000   6.000  1.00  0.00           P",
                "ATOM      4  C5  POP L   2       5.000   5.000   6.000  1.00  0.00           C",
                "ATOM      5  OW  SOL W   3       8.000   8.000   8.000  1.00  0.00           O",
                "END",
            ]
        )
        + "\n"
    )
    (src_dir / "load_gpcr.pml").write_text("pseudoatom sphere_center, pos=[1.0, 2.0, 3.0]\n")

    tgz = tmp_path / "MDoutput.tgz"
    with tarfile.open(tgz, "w:gz") as tf:
        tf.add(src_dir, arcname="MDoutput")

    out_tgz = tmp_path / "out_tgz"
    meta_tgz = run_membrane_prep(
        MembranePrepConfig(
            backend="pymemdyn",
            pymemdyn_input=tgz,
            out_dir=out_tgz,
            write_slurm=True,
        )
    )
    assert meta_tgz["backend"] == "pymemdyn"
    assert meta_tgz["lipid_normalization"] == "pymemdyn_to_unified"
    assert meta_tgz["pml_metadata"]["center"] == [1.0, 2.0, 3.0]
    ready_df = read_pdb_to_dataframe(meta_tgz["ready_pdb"])
    assert set(ready_df.loc[ready_df["residue_name"] == "POP", "atom_name"]) == {"N31", "P31", "C31"}
    assert Path(meta_tgz["metadata_json"]).is_file()
    slurm = Path(meta_tgz["slurm_script"])
    assert slurm.is_file()
    assert subprocess.run(["bash", "-n", str(slurm)], check=False).returncode == 0

    # Also verify unpacked dir with final.gro (nm -> A conversion)
    gro_dir = tmp_path / "gro_dir"
    gro_dir.mkdir()
    (gro_dir / "final.gro").write_text(
        "PyMemDyn frame\n"
        "2\n"
        "    1ALA     CA    1   0.100   0.200   0.300\n"
        "    2POP     N4    2   0.400   0.500   0.600\n"
        "   5.0   5.0   5.0\n"
    )
    meta_gro = run_membrane_prep(
        MembranePrepConfig(backend="pymemdyn", pymemdyn_input=gro_dir, out_dir=tmp_path / "out_gro")
    )
    df_gro = read_pdb_to_dataframe(meta_gro["ready_pdb"])
    assert df_gro.loc[0, "x"] == pytest.approx(1.0, abs=1e-3)
    assert df_gro.loc[1, "atom_name"] == "N31"
    assert df_gro.loc[1, "x"] == pytest.approx(4.0, abs=1e-3)


# ---------------------------------------------------------------------------
# 4. Mocked OpenMM end-to-end backend + CLI + dry-run
# ---------------------------------------------------------------------------


def _install_fake_openmm(monkeypatch: pytest.MonkeyPatch, calls: dict):
    class _Qty:
        def __init__(self, val):
            self.val = val

        def __rmul__(self, other):
            return _Qty(other * self.val)

        def __mul__(self, other):
            return _Qty(self.val * (other.val if isinstance(other, _Qty) else other))

        def __truediv__(self, other):
            return _Qty(self.val / (other.val if isinstance(other, _Qty) else other))

        def __rtruediv__(self, other):
            return _Qty(other / self.val)

        def value_in_unit(self, _u):
            return self.val

    unit_mod = types.ModuleType("openmm.unit")
    unit_mod.nanometer = _Qty(1.0)
    unit_mod.molar = _Qty(1.0)
    unit_mod.bar = _Qty(1.0)
    unit_mod.kelvin = _Qty(1.0)
    unit_mod.picosecond = _Qty(1.0)
    unit_mod.femtoseconds = _Qty(1.0)
    unit_mod.kilojoules_per_mole = _Qty(1.0)

    class _FakeElement:
        def __init__(self, sym):
            self.symbol = sym

    class _FakeRes:
        def __init__(self, name, rid):
            self.name = name
            self.id = str(rid)

    class _FakeAtom:
        def __init__(self, idx, name, elem, res):
            self.index = idx
            self.name = name
            self.element = _FakeElement(elem)
            self.residue = res

    class _FakeTopo:
        def __init__(self, atoms):
            self._atoms = atoms

        def atoms(self):
            return iter(self._atoms)

    class _FakePDBFile:
        def __init__(self, path):
            df = read_pdb_to_dataframe(str(path))
            atoms = []
            pos = []
            for _idx, row in df.iterrows():
                res = _FakeRes(str(row["residue_name"]), int(row["residue_seq_number"]))
                atoms.append(_FakeAtom(len(atoms), str(row["atom_name"]), str(row["element_symbol"]), res))
                pos.append([float(row["x"]) / 10.0, float(row["y"]) / 10.0, float(row["z"]) / 10.0])
            self.topology = _FakeTopo(atoms)
            self.positions = _Qty(np.asarray(pos, dtype=float))

        @staticmethod
        def writeFile(topology, positions, fh, keepIds=True):
            arr = positions.value_in_unit(unit_mod.nanometer) * 10.0
            for atom in topology.atoms():
                x, y, z = arr[atom.index]
                elem = atom.element.symbol
                fh.write(
                    f"ATOM  {atom.index + 1:5d} {atom.name:<4s} {atom.residue.name:<4s}A"
                    f"{int(atom.residue.id):4d}    {x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00          {elem:>2s}\n"
                )
            fh.write("END\n")

    class _FakeFF:
        def __init__(self, *xmls):
            calls["ff_xmls"] = xmls

        def createSystem(self, topology, **kwargs):
            calls["createSystem"] = kwargs
            return types.SimpleNamespace(forces=[], addForce=lambda f: calls.setdefault("forces", []).append(f))

    class _FakeModeller:
        def __init__(self, topo, pos):
            self.topology = topo
            self.positions = pos

        def addHydrogens(self, ff, **kwargs):
            calls["addHydrogens"] = kwargs

        def addMembrane(self, ff, **kwargs):
            calls["addMembrane"] = kwargs
            # Append one POPC molecule + one SOL water molecule
            atoms = list(self.topology.atoms())
            pos_list = list(self.positions.value_in_unit(unit_mod.nanometer))
            lip_res = _FakeRes("POPC", 900)
            wat_res = _FakeRes("SOL", 901)
            atoms.append(_FakeAtom(len(atoms), "N", "N", lip_res))
            pos_list.append([0.5, 0.5, 0.0])
            atoms.append(_FakeAtom(len(atoms), "P", "P", lip_res))
            pos_list.append([0.6, 0.5, 0.0])
            atoms.append(_FakeAtom(len(atoms), "OW", "O", wat_res))
            pos_list.append([0.0, 0.0, 2.0])
            self.topology = _FakeTopo(atoms)
            self.positions = _Qty(np.asarray(pos_list, dtype=float))

    class _FakeForce:
        def __init__(self, expr):
            self.expr = expr
            self.particles = []
            self.bonds = []
            self.params = {}

        def addGlobalParameter(self, name, val):
            self.params[name] = val

        def addPerParticleParameter(self, _name):
            pass

        def addPerBondParameter(self, _name):
            pass

        def addParticle(self, idx, vals):
            self.particles.append((idx, vals))

        def addBond(self, i, j, vals):
            self.bonds.append((i, j, vals))

    class _FakeIntegrator:
        def __init__(self, *args):
            self.steps = 0

        def setRandomNumberSeed(self, seed):
            calls["seed"] = seed

        def step(self, n):
            self.steps += n
            calls.setdefault("step_calls", []).append(n)

    class _FakeContext:
        def __init__(self, system, integrator, *args):
            self.integrator = integrator
            self._pos = None

        def setPositions(self, pos):
            self._pos = pos

        def setVelocitiesToTemperature(self, *args):
            pass

        def setParameter(self, name, val):
            calls.setdefault("k_schedule", []).append((name, val))

        def getState(self, **_kwargs):
            return types.SimpleNamespace(getPositions=lambda: self._pos)

    class _FakePlatform:
        @staticmethod
        def getPlatformByName(name):
            return name

    class _FakeMemBarostat:
        XYIsotropic = 0
        ZFree = 0

        def __init__(self, *args):
            pass

    app_mod = types.ModuleType("openmm.app")
    app_mod.__file__ = "/fake/openmm/app/__init__.py"
    app_mod.PDBFile = _FakePDBFile
    app_mod.ForceField = _FakeFF
    app_mod.Modeller = _FakeModeller
    app_mod.PME = "PME"
    app_mod.HBonds = "HBonds"

    omm_mod = types.ModuleType("openmm")
    omm_mod.app = app_mod
    omm_mod.unit = unit_mod
    omm_mod.CustomExternalForce = _FakeForce
    omm_mod.CustomBondForce = _FakeForce
    omm_mod.LangevinMiddleIntegrator = _FakeIntegrator
    omm_mod.Context = _FakeContext
    omm_mod.Platform = _FakePlatform
    omm_mod.MonteCarloMembraneBarostat = _FakeMemBarostat
    omm_mod.LocalEnergyMinimizer = types.SimpleNamespace(minimize=lambda *a: calls.setdefault("minimized", True))

    monkeypatch.setitem(sys.modules, "openmm", omm_mod)
    monkeypatch.setitem(sys.modules, "openmm.app", app_mod)
    monkeypatch.setitem(sys.modules, "openmm.unit", unit_mod)


def test_openmm_backend_equilibration_opc3_holo_and_cli(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    calls: dict = {}
    _install_fake_openmm(monkeypatch, calls)

    prot_pdb = tmp_path / "gpcr.pdb"
    _write_tilted_protein_pdb(prot_pdb)
    lig_sdf = tmp_path / "lig.sdf"
    _write_synthetic_sdf(lig_sdf, shift=(10.0, 20.0, 30.0))

    out_dir = tmp_path / "openmm_out"
    rc = qmem_prep_cli.main_exe(
        [
            "--backend", "openmm",
            "-p", str(prot_pdb),
            "--ligand", str(lig_sdf),
            "--water-model", "OPC3",
            "--ff-lipid", "amber14/lipid17.xml",
            "--equil-ns", "0.002",
            "--dt-fs", "2.0",
            "--gpcr-restraints",
            "--write-slurm",
            "-o", str(out_dir),
        ]
    )
    assert rc == 0
    assert calls["ff_xmls"] == ("amber14/protein.ff14SB.xml", "amber14/lipid17.xml", "amber14/opc3.xml")
    assert "addHydrogens" in calls
    assert calls["addMembrane"]["lipidType"] == "POPC"
    assert calls["minimized"] is True
    assert [v for _, v in calls["k_schedule"]] == [1000.0, 500.0, 200.0, 50.0]

    meta = json.loads((out_dir / "membrane_prep_metadata.json").read_text())
    assert meta["water_model"] == "OPC3"
    assert meta["lipid_normalization"] == "lipid17_to_unified"
    assert meta["gpcr_restraint_pairs"] > 0
    assert meta["preserved_hetero_atoms"] == 12

    ready_df = read_pdb_to_dataframe(meta["ready_pdb"])
    assert "POP" in set(ready_df["residue_name"])
    assert "N31" in set(ready_df.loc[ready_df["residue_name"] == "POP", "atom_name"])
    assert "LIG" in set(ready_df["residue_name"])
    assert (out_dir / "submit_qmem_prep.sh").is_file()

    # Check embed-only (equil_ns=0) skips minimization/integration cleanly
    calls_zero: dict = {}
    _install_fake_openmm(monkeypatch, calls_zero)
    meta_zero = run_membrane_prep(
        MembranePrepConfig(
            backend="openmm",
            protein_pdb=prot_pdb,
            out_dir=tmp_path / "openmm_zero",
            ff_lipid="amber14/lipid17.xml",
            equil_ns=0.0,
        )
    )
    assert meta_zero["equil_phases"] == []
    assert "minimized" not in calls_zero

    # Dry-run CLI + pyproject.toml registration check
    dry_dir = tmp_path / "dry_cli"
    rc_dry = qmem_prep_cli.main_exe(
        [
            "-p", str(prot_pdb),
            "--water-model", "OPC3",
            "--write-slurm",
            "--dry-run",
            "-o", str(dry_dir),
        ]
    )
    assert rc_dry == 0
    assert (dry_dir / "submit_qmem_prep.sh").is_file()
    assert subprocess.run(["bash", "-n", str(dry_dir / "submit_qmem_prep.sh")], check=False).returncode == 0

    pyproject = (Path(__file__).resolve().parents[2] / "pyproject.toml").read_text()
    assert 'qmem_prep = "QligFEP.CLI.qmem_prep_cli:main_exe"' in pyproject


def test_select_gpcr_ca_restraint_pairs_helper():
    pts = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.9], [0.0, 0.0, 3.0]])
    pairs = select_gpcr_ca_restraint_pairs(pts, [10, 30, 50])
    assert len(pairs) == 1
    assert pairs[0][0] == 0 and pairs[0][1] == 1 and pairs[0][2] == pytest.approx(0.9)


@pytest.mark.skipif(not _has_working_openmm(), reason="Working OpenMM runtime unavailable in this Python environment")
def test_openmm_live_smoke_embed_only(tmp_path: Path):
    prot_pdb = tmp_path / "mini.pdb"
    _write_tilted_protein_pdb(prot_pdb)
    meta = run_membrane_prep(
        MembranePrepConfig(
            backend="openmm",
            protein_pdb=prot_pdb,
            out_dir=tmp_path / "live_omm",
            equil_ns=0.0,
        )
    )
    assert Path(meta["ready_pdb"]).is_file()


def _write_pop_glycerol_pdb(path: Path, *, swapped: bool = False, distorted: bool = False) -> None:
    """Create a minimal POP glycerol PDB fixture (sn-1 O11-C1, sn-3 O31-C3)."""
    c1_name, c3_name = ("C3", "C1") if swapped else ("C1", "C3")
    hr_name, hs_name = ("HA", "HB") if swapped else ("HR", "HS")
    ha_name, hb_name = ("HR", "HS") if swapped else ("HA", "HB")
    c3_x = 8.000 if distorted else 3.800
    lines = [
        f"ATOM      1  O11 POP L   1       0.000   0.000   0.000  1.00  0.00           O",
        f"ATOM      2  {c1_name:<3s} POP L   1       1.430   0.000   0.000  1.00  0.00           C",
        f"ATOM      3  {hr_name:<3s} POP L   1       1.430   1.090   0.000  1.00  0.00           H",
        f"ATOM      4  {hs_name:<3s} POP L   1       1.430  -1.090   0.000  1.00  0.00           H",
        f"ATOM      5  C2  POP L   1       2.600   0.000   0.000  1.00  0.00           C",
        f"ATOM      6  {c3_name:<3s} POP L   1       {c3_x:5.3f}   0.000   0.000  1.00  0.00           C",
        f"ATOM      7  {ha_name:<3s} POP L   1       {c3_x:5.3f}   1.090   0.000  1.00  0.00           H",
        f"ATOM      8  {hb_name:<3s} POP L   1       {c3_x:5.3f}  -1.090   0.000  1.00  0.00           H",
        f"ATOM      9  O31 POP L   1       5.230   0.000   0.000  1.00  0.00           O",
        "END",
    ]
    path.write_text("\n".join(lines) + "\n")


def test_validate_and_fix_pop_glycerol_naming(tmp_path: Path):
    from QligFEP.CLI._popc_utils import validate_and_fix_pop_glycerol_naming

    # (a) Valid Q POP stays untouched
    ok_pdb = tmp_path / "pop_ok.pdb"
    _write_pop_glycerol_pdb(ok_pdb, swapped=False)
    stats_ok = normalize_membrane_pdb_for_q(ok_pdb, tmp_path / "pop_ok_out.pdb")
    assert stats_ok["n_pop_glycerol_fixed"] == 0

    # (b) Swapped memprep -oqc POP auto-repaired in normalize_membrane_pdb_for_q
    sw_pdb = tmp_path / "pop_swap.pdb"
    _write_pop_glycerol_pdb(sw_pdb, swapped=True)
    out_sw = tmp_path / "pop_swap_out.pdb"
    stats_sw = normalize_membrane_pdb_for_q(sw_pdb, out_sw)
    assert stats_sw["n_pop_glycerol_fixed"] == 1
    df_sw = read_pdb_to_dataframe(str(out_sw))
    by_name = {
        str(r["atom_name"]).strip(): np.array([float(r["x"]), float(r["y"]), float(r["z"])])
        for _, r in df_sw.iterrows()
    }
    assert np.linalg.norm(by_name["O11"] - by_name["C1"]) <= 1.9
    assert np.linalg.norm(by_name["O31"] - by_name["C3"]) <= 1.9
    assert np.linalg.norm(by_name["C1"] - by_name["HR"]) <= 1.5
    assert np.linalg.norm(by_name["C1"] - by_name["HS"]) <= 1.5
    assert np.linalg.norm(by_name["C3"] - by_name["HA"]) <= 1.5
    assert np.linalg.norm(by_name["C3"] - by_name["HB"]) <= 1.5

    # (c) auto_fix=False raises ValueError on swapped naming
    with pytest.raises(ValueError, match="swapped glycerol naming"):
        validate_and_fix_pop_glycerol_naming(read_pdb_to_dataframe(str(sw_pdb)), auto_fix=False)

    # (d) Distorted 3.8 A POP geometry raises ValueError regardless of auto_fix
    bad_pdb = tmp_path / "pop_bad.pdb"
    _write_pop_glycerol_pdb(bad_pdb, swapped=False, distorted=True)
    with pytest.raises(ValueError, match="glycerol bond length guard"):
        validate_and_fix_pop_glycerol_naming(read_pdb_to_dataframe(str(bad_pdb)), auto_fix=True)
